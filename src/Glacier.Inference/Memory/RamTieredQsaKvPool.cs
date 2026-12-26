namespace Glacier.Inference.Memory;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Paged, pinned Host-RAM + resident-VRAM ring KV cache pool for Qwen Sparse Attention (QSA) layers.
/// <para>
/// Keeps a configurable resident window of recent KV rows in dedicated GPU VRAM while lazily spilling
/// older/full-context KV pages into locked Host RAM in the exact GPU-native quantized row layout
/// (<see cref="KvCachePrecision.Q8_0"/>, <see cref="KvCachePrecision.Fp16"/>, <see cref="KvCachePrecision.Q4_0"/>,
/// or <see cref="KvCachePrecision.Fp32"/>). During QSA sparse attention, only the Lightning-Indexer-selected
/// non-resident cells (typically &lt;= 2,051 per token) are gathered into a compact GPU staging buffer.
/// </para>
/// </summary>
public sealed unsafe class RamTieredQsaKvPool : IDisposable
{
    public const int DefaultPageSize = 1024;
    public const uint StagedIdBit = 0x8000_0000u;

    private readonly int _layerCount;
    private readonly int _headsKv;
    private readonly int _headDim;
    private readonly int _maxSeqLen;
    private readonly int _residentVramTokens;
    private readonly int _pageSize;
    private readonly int _pagesPerLayer;
    private readonly KvCachePrecision _precision;
    private readonly int _rowUints;
    private readonly long _rowBytes;
    private readonly long _pageHeadBytes;
    private readonly long _pageKvHalfBytes;
    private readonly long _pageTotalBytes;
    private readonly ulong _maxPinnedBytes;

    // [qsaLayer][pageIdx] -> pointer to unmanaged page slab ([K then V][head_kv][slot_in_page][rowBytes])
    private readonly nint[][] _pages;
    private readonly bool[][] _pagePinned;
    private readonly bool[][] _pageVirtualAlloc;
    private readonly int[][] _vramRingLogicalPos;
    private readonly Lock _pageAllocLock = new();

    // Research #10 (Quest + MFlashKV): per-page min/max key bounds & 2-layer async lookahead staging slots
    public const int DefaultLookaheadDepth = 2;
    private readonly float[]?[][] _pageKeyMin;
    private readonly float[]?[][] _pageKeyMax;
    private readonly Lock _lookaheadLock = new();
    private readonly LookaheadSlot[] _lookaheadSlots = new LookaheadSlot[DefaultLookaheadDepth];
    private long _questPagesScored;
    private long _lookaheadPrefetchesIssued;
    private long _lookaheadPrefetchHits;

    private sealed class LookaheadSlot
    {
        public int TargetLayer = -1;
        public int[]? SelectedIds;
        public uint[]? EncodedIds;
        public byte* StageK;
        public byte* StageV;
        public int StageCap;
        public int SpilledCount;
        public Task? PendingTask;
        public bool Valid;
    }

    private long _allocatedPageCount;
    private long _pinnedPageCount;
    private long _allocatedHostBytes;
    private long _pinnedHostBytes;
    private long _vramHitCount;
    private long _hostGatherCount;
    private long _totalGatherCalls;
    private long _totalBytesGathered;
    private bool _disposed;

    public int LayerCount => _layerCount;
    public int HeadsKv => _headsKv;
    public int HeadDim => _headDim;
    public int MaxSeqLen => _maxSeqLen;
    public int ResidentVramTokens => _residentVramTokens;
    public int PageSize => _pageSize;
    public int PagesPerLayer => _pagesPerLayer;
    public KvCachePrecision Precision => _precision;
    public int RowUints => _rowUints;
    public long RowBytes => _rowBytes;
    public long PageTotalBytes => _pageTotalBytes;

    public long AllocatedPageCount => Interlocked.Read(ref _allocatedPageCount);
    public long PinnedPageCount => Interlocked.Read(ref _pinnedPageCount);
    public long AllocatedHostBytes => Interlocked.Read(ref _allocatedHostBytes);
    public long PinnedHostBytes => Interlocked.Read(ref _pinnedHostBytes);
    public long VramHitCount => Interlocked.Read(ref _vramHitCount);
    public long HostGatherCount => Interlocked.Read(ref _hostGatherCount);
    public long TotalGatherCalls => Interlocked.Read(ref _totalGatherCalls);
    public long TotalBytesGathered => Interlocked.Read(ref _totalBytesGathered);
    public long QuestPagesScored => Interlocked.Read(ref _questPagesScored);
    public long LookaheadPrefetchesIssued => Interlocked.Read(ref _lookaheadPrefetchesIssued);
    public long LookaheadPrefetchHits => Interlocked.Read(ref _lookaheadPrefetchHits);

    /// <summary>
    /// Returns a thread-safe snapshot of Quest page pruning and MFlashKV 2-layer lookahead telemetry.
    /// </summary>
    public QuestKvStats GetQuestStats() => new(
        LayerCount: _layerCount,
        PageSize: _pageSize,
        ResidentVramTokens: _residentVramTokens,
        AllocatedPages: AllocatedPageCount,
        PinnedPages: PinnedPageCount,
        AllocatedHostBytes: AllocatedHostBytes,
        VramHits: VramHitCount,
        HostGathers: HostGatherCount,
        QuestPagesScored: QuestPagesScored,
        LookaheadPrefetchesIssued: LookaheadPrefetchesIssued,
        LookaheadPrefetchHits: LookaheadPrefetchHits);

    /// <summary>
    /// Creates a Quest + MFlashKV RAM-tiered KV pool sized for a given model geometry when requested
    /// via <see cref="KvTierMode.RamQuest"/>. Maps unsupported precision requests cleanly to <see cref="KvCachePrecision.Q8_0"/>.
    /// </summary>
    public static RamTieredQsaKvPool? TryCreateForModel(
        int layerCount,
        int headsKv,
        int headDim,
        int maxSeqLen,
        int residentVramTokens = 4096,
        KvCachePrecision precision = KvCachePrecision.Q8_0,
        int pageSize = DefaultPageSize)
    {
        if (layerCount <= 0 || headsKv <= 0 || headDim <= 0 || maxSeqLen <= 0)
            return null;

        KvCachePrecision effective = precision switch
        {
            KvCachePrecision.Fp32 => KvCachePrecision.Fp32,
            KvCachePrecision.Fp16 => KvCachePrecision.Fp16,
            KvCachePrecision.Q4_0 => KvCachePrecision.Q4_0,
            _ => KvCachePrecision.Q8_0
        };
        int clampedResident = Math.Clamp(residentVramTokens, 0, maxSeqLen);
        int effectivePageSize = Math.Clamp(pageSize, 16, Math.Max(16, maxSeqLen));
        return new RamTieredQsaKvPool(layerCount, headsKv, headDim, maxSeqLen, clampedResident, effective, effectivePageSize);
    }

    /// <summary>
    /// Computes the exact 32-bit uint stride and byte size of a single <c>(head_kv, token_pos)</c> row
    /// matching D3D12 KV compute shaders.
    /// </summary>
    public static void GetRowLayout(int headDim, KvCachePrecision precision, out int rowUints, out long rowBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        switch (precision)
        {
            case KvCachePrecision.Q8_0:
            {
                int nb = (headDim + 31) / 32;
                int numPairs = (nb + 1) / 2;
                rowUints = nb * 8 + numPairs;
                break;
            }
            case KvCachePrecision.Q4_0:
            {
                int nb = (headDim + 31) / 32;
                int numPairs = (nb + 1) / 2;
                rowUints = nb * 4 + numPairs;
                break;
            }
            case KvCachePrecision.Fp16:
                rowUints = (headDim + 1) / 2;
                break;
            case KvCachePrecision.Fp32:
                rowUints = headDim;
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(precision), precision, $"Unsupported D3D12 tiered KV precision: {precision}.");
        }
        rowBytes = (long)rowUints * sizeof(uint);
    }

    /// <summary>
    /// Computes the exact VRAM and Host-RAM footprint for a QSA KV configuration.
    /// </summary>
    public static RamTieredKvFootprint EstimateFootprint(
        int qsaLayers,
        int headsKv,
        int headDim,
        int maxSeqLen,
        int residentVramTokens,
        int maxSparseSelectionWidth,
        KvCachePrecision precision)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(qsaLayers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headsKv);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);
        ArgumentOutOfRangeException.ThrowIfNegative(residentVramTokens);
        ArgumentOutOfRangeException.ThrowIfNegative(maxSparseSelectionWidth);

        GetRowLayout(headDim, precision, out _, out long rowBytes);
        long perTokenAllLayersBytes = (long)qsaLayers * 2L * headsKv * rowBytes;
        long fullVramEquivalentBytes = perTokenAllLayersBytes * maxSeqLen;

        int clampedResident = Math.Min(maxSeqLen, residentVramTokens);
        long residentVramBytes = perTokenAllLayersBytes * clampedResident;
        long gpuStagingBytes = 2L * headsKv * maxSparseSelectionWidth * rowBytes;
        long totalVramBytes = residentVramBytes + gpuStagingBytes;
        long fullHostRamBytes = maxSeqLen > clampedResident ? perTokenAllLayersBytes * maxSeqLen : 0L;

        return new RamTieredKvFootprint(
            Precision: precision,
            RowBytes: rowBytes,
            PerTokenAllLayersBytes: perTokenAllLayersBytes,
            ResidentVramBytes: residentVramBytes,
            GpuStagingBytes: gpuStagingBytes,
            TotalVramBytes: totalVramBytes,
            MaxHostRamBytes: fullHostRamBytes,
            FullVramEquivalentBytes: fullVramEquivalentBytes);
    }

    public RamTieredQsaKvPool(
        int layerCount,
        int headsKv,
        int headDim,
        int maxSeqLen,
        int residentVramTokens,
        KvCachePrecision precision = KvCachePrecision.Q8_0,
        int pageSize = DefaultPageSize,
        ulong maxPinnedBytes = ulong.MaxValue)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layerCount);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headsKv);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);
        ArgumentOutOfRangeException.ThrowIfNegative(residentVramTokens);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(pageSize);

        _layerCount = layerCount;
        _headsKv = headsKv;
        _headDim = headDim;
        _maxSeqLen = maxSeqLen;
        _residentVramTokens = Math.Min(maxSeqLen, residentVramTokens);
        _pageSize = Math.Min(pageSize, Math.Max(1, maxSeqLen));
        _pagesPerLayer = (maxSeqLen + _pageSize - 1) / _pageSize;
        _precision = precision == KvCachePrecision.Auto ? KvCachePrecision.Q8_0 : precision;
        _maxPinnedBytes = maxPinnedBytes;

        GetRowLayout(headDim, _precision, out _rowUints, out _rowBytes);
        _pageHeadBytes = (long)_pageSize * _rowBytes;
        _pageKvHalfBytes = (long)_headsKv * _pageHeadBytes;
        _pageTotalBytes = 2L * _pageKvHalfBytes;

        _pages = new nint[_layerCount][];
        _pagePinned = new bool[_layerCount][];
        _pageVirtualAlloc = new bool[_layerCount][];
        _vramRingLogicalPos = new int[_layerCount][];
        _pageKeyMin = new float[]?[_layerCount][];
        _pageKeyMax = new float[]?[_layerCount][];

        for (int i = 0; i < DefaultLookaheadDepth; i++)
            _lookaheadSlots[i] = new LookaheadSlot();

        for (int l = 0; l < _layerCount; l++)
        {
            _pages[l] = new nint[_pagesPerLayer];
            _pagePinned[l] = new bool[_pagesPerLayer];
            _pageVirtualAlloc[l] = new bool[_pagesPerLayer];
            _vramRingLogicalPos[l] = new int[_residentVramTokens];
            _pageKeyMin[l] = new float[]?[_pagesPerLayer];
            _pageKeyMax[l] = new float[]?[_pagesPerLayer];
            Array.Fill(_vramRingLogicalPos[l], -1);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsResidentInVram(int qsaLayer, int logicalPos, out int vramSlot)
    {
        if (_residentVramTokens <= 0 || (uint)logicalPos >= (uint)_maxSeqLen || (uint)qsaLayer >= (uint)_layerCount)
        {
            vramSlot = -1;
            return false;
        }

        int slot = logicalPos % _residentVramTokens;
        if (_vramRingLogicalPos[qsaLayer][slot] == logicalPos)
        {
            vramSlot = slot;
            return true;
        }

        vramSlot = -1;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int MarkVramSlot(int qsaLayer, int logicalPos)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)qsaLayer >= (uint)_layerCount)
            throw new ArgumentOutOfRangeException(nameof(qsaLayer));
        if ((uint)logicalPos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(logicalPos));
        if (_residentVramTokens <= 0)
            return -1;

        int slot = logicalPos % _residentVramTokens;
        _vramRingLogicalPos[qsaLayer][slot] = logicalPos;
        return slot;
    }

    /// <summary>
    /// Invalidates any VRAM ring entries holding logical positions &gt;= <paramref name="minInvalidPos"/>
    /// (for speculative rollback / state restore). Host-RAM backing pages remain intact.
    /// </summary>
    public void InvalidateVramFromPosition(int minInvalidPos)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_residentVramTokens <= 0) return;

        for (int l = 0; l < _layerCount; l++)
        {
            int[] ring = _vramRingLogicalPos[l];
            for (int s = 0; s < ring.Length; s++)
            {
                if (ring[s] >= minInvalidPos)
                {
                    ring[s] = -1;
                }
            }
        }
    }

    /// <summary>
    /// Stores pre-encoded K and V rows for a single token <paramref name="pos"/> from head-major buffers
    /// where head <c>h</c> begins at <c>srcBase + h * srcHeadStrideBytes</c>.
    /// </summary>
    public void StoreEncodedToken(
        int qsaLayer,
        int pos,
        byte* srcKHeadMajor,
        byte* srcVHeadMajor,
        long srcHeadStrideBytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)qsaLayer >= (uint)_layerCount) throw new ArgumentOutOfRangeException(nameof(qsaLayer));
        if ((uint)pos >= (uint)_maxSeqLen) throw new ArgumentOutOfRangeException(nameof(pos));

        int pageIdx = pos / _pageSize;
        int slotInPage = pos % _pageSize;
        byte* pageBase = GetOrAllocatePage(qsaLayer, pageIdx);
        long slotOffset = (long)slotInPage * _rowBytes;

        for (int h = 0; h < _headsKv; h++)
        {
            long headPageOff = (long)h * _pageHeadBytes + slotOffset;
            long srcOff = (long)h * srcHeadStrideBytes;
            Buffer.MemoryCopy(srcKHeadMajor + srcOff, pageBase + headPageOff, _rowBytes, _rowBytes);
            Buffer.MemoryCopy(srcVHeadMajor + srcOff, pageBase + _pageKvHalfBytes + headPageOff, _rowBytes, _rowBytes);
        }
    }

    /// <summary>
    /// Stores <paramref name="count"/> contiguous pre-encoded tokens starting at <paramref name="startPos"/>
    /// from head-major buffers where head <c>h</c> holds <c>count * _rowBytes</c> contiguous bytes at
    /// <c>srcBase + h * srcHeadStrideBytes</c>.
    /// </summary>
    public void StoreEncodedBatch(
        int qsaLayer,
        int startPos,
        int count,
        byte* srcKHeadMajor,
        byte* srcVHeadMajor,
        long srcHeadStrideBytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (count <= 0) return;
        if ((uint)qsaLayer >= (uint)_layerCount) throw new ArgumentOutOfRangeException(nameof(qsaLayer));
        if (startPos < 0 || startPos + count > _maxSeqLen) throw new ArgumentOutOfRangeException(nameof(startPos));

        int remaining = count;
        int curPos = startPos;
        int srcTokenOffset = 0;

        while (remaining > 0)
        {
            int pageIdx = curPos / _pageSize;
            int slotInPage = curPos % _pageSize;
            int take = Math.Min(remaining, _pageSize - slotInPage);

            byte* pageBase = GetOrAllocatePage(qsaLayer, pageIdx);
            long dstSlotOff = (long)slotInPage * _rowBytes;
            long srcTokByteOff = (long)srcTokenOffset * _rowBytes;
            long copyBytes = (long)take * _rowBytes;

            for (int h = 0; h < _headsKv; h++)
            {
                long headPageOff = (long)h * _pageHeadBytes + dstSlotOff;
                long srcOff = (long)h * srcHeadStrideBytes + srcTokByteOff;
                Buffer.MemoryCopy(srcKHeadMajor + srcOff, pageBase + headPageOff, copyBytes, copyBytes);
                Buffer.MemoryCopy(srcVHeadMajor + srcOff, pageBase + _pageKvHalfBytes + headPageOff, copyBytes, copyBytes);
            }

            curPos += take;
            srcTokenOffset += take;
            remaining -= take;
        }
    }

    /// <summary>
    /// Quantizes and stores a single FP32 token <c>(k, v)</c> of layout <c>[headsKv * headDim]</c> into Host RAM.
    /// </summary>
    public void StoreFloatToken(int qsaLayer, int pos, ReadOnlySpan<float> kHeads, ReadOnlySpan<float> vHeads)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expected = _headsKv * _headDim;
        if (kHeads.Length < expected) throw new ArgumentException("Key span too small.", nameof(kHeads));
        if (vHeads.Length < expected) throw new ArgumentException("Value span too small.", nameof(vHeads));
        if ((uint)qsaLayer >= (uint)_layerCount) throw new ArgumentOutOfRangeException(nameof(qsaLayer));
        if ((uint)pos >= (uint)_maxSeqLen) throw new ArgumentOutOfRangeException(nameof(pos));

        int pageIdx = pos / _pageSize;
        int slotInPage = pos % _pageSize;
        byte* pageBase = GetOrAllocatePage(qsaLayer, pageIdx);
        long slotOffset = (long)slotInPage * _rowBytes;

        for (int h = 0; h < _headsKv; h++)
        {
            long headPageOff = (long)h * _pageHeadBytes + slotOffset;
            var dstK = new Span<uint>(pageBase + headPageOff, _rowUints);
            var dstV = new Span<uint>(pageBase + _pageKvHalfBytes + headPageOff, _rowUints);
            EncodeRow(kHeads.Slice(h * _headDim, _headDim), dstK, _precision);
            EncodeRow(vHeads.Slice(h * _headDim, _headDim), dstV, _precision);
        }
        UpdatePageKeyBounds(qsaLayer, pos, kHeads);
    }

    /// <summary>
    /// Updates Quest page-level <c>(k_min, k_max)</c> channel bounds for the page containing <paramref name="pos"/>.
    /// </summary>
    public void UpdatePageKeyBounds(int qsaLayer, int pos, ReadOnlySpan<float> kHeads)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expected = _headsKv * _headDim;
        if ((uint)qsaLayer >= (uint)_layerCount) throw new ArgumentOutOfRangeException(nameof(qsaLayer));
        if ((uint)pos >= (uint)_maxSeqLen) throw new ArgumentOutOfRangeException(nameof(pos));
        if (kHeads.Length < expected) throw new ArgumentException("Key span too small.", nameof(kHeads));

        int pageIdx = pos / _pageSize;
        float[]? mins = _pageKeyMin[qsaLayer][pageIdx];
        float[]? maxs = _pageKeyMax[qsaLayer][pageIdx];
        if (mins == null || maxs == null)
        {
            mins = new float[expected];
            maxs = new float[expected];
            Array.Fill(mins, float.PositiveInfinity);
            Array.Fill(maxs, float.NegativeInfinity);
            _pageKeyMin[qsaLayer][pageIdx] = mins;
            _pageKeyMax[qsaLayer][pageIdx] = maxs;
        }

        for (int i = 0; i < expected; i++)
        {
            float v = kHeads[i];
            if (!float.IsFinite(v)) continue;
            if (v < mins[i]) mins[i] = v;
            if (v > maxs[i]) maxs[i] = v;
        }
    }

    /// <summary>
    /// Computes the exact Quest page-level upper-bound attention score
    /// <c>sum_d max(q[d] * k_min[d], q[d] * k_max[d])</c> for <paramref name="pageIdx"/>.
    /// Guaranteed mathematically to upper-bound <c>max_{t in page} &lt;q, k_t&gt;</c>.
    /// </summary>
    public float ScorePageQuest(int qsaLayer, int pageIdx, int headKv, ReadOnlySpan<float> query)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)qsaLayer >= (uint)_layerCount) throw new ArgumentOutOfRangeException(nameof(qsaLayer));
        if ((uint)pageIdx >= (uint)_pagesPerLayer) throw new ArgumentOutOfRangeException(nameof(pageIdx));
        if ((uint)headKv >= (uint)_headsKv) throw new ArgumentOutOfRangeException(nameof(headKv));
        if (query.Length < _headDim) throw new ArgumentException("Query span too small.", nameof(query));

        float[]? mins = _pageKeyMin[qsaLayer][pageIdx];
        float[]? maxs = _pageKeyMax[qsaLayer][pageIdx];
        if (mins == null || maxs == null)
            return float.NegativeInfinity;

        int baseOff = headKv * _headDim;
        float bound = 0f;
        for (int d = 0; d < _headDim; d++)
        {
            float qv = query[d];
            float pMin = qv * mins[baseOff + d];
            float pMax = qv * maxs[baseOff + d];
            bound += pMin >= pMax ? pMin : pMax;
        }

        Interlocked.Increment(ref _questPagesScored);
        return bound;
    }

    /// <summary>
    /// Selects up to <paramref name="maxPages"/> highest-scoring Host-RAM pages for <paramref name="query"/>
    /// using Quest min/max upper-bound pruning without scanning individual token rows.
    /// </summary>
    public int SelectTopKPagesQuest(
        int qsaLayer,
        int headKv,
        ReadOnlySpan<float> query,
        int maxPages,
        Span<int> selectedPagesOut,
        Span<float> scoresOut = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (maxPages <= 0) return 0;
        int k = Math.Min(maxPages, Math.Min(selectedPagesOut.Length, _pagesPerLayer));
        if (!scoresOut.IsEmpty && scoresOut.Length < k)
            throw new ArgumentException($"scoresOut too small ({scoresOut.Length} < {k}).", nameof(scoresOut));
        int count = 0;

        for (int p = 0; p < _pagesPerLayer; p++)
        {
            if (_pageKeyMin[qsaLayer][p] == null) continue;
            float sc = ScorePageQuest(qsaLayer, p, headKv, query);
            if (!float.IsFinite(sc)) continue;

            if (count < k)
            {
                int ins = count++;
                while (ins > 0 && sc > (scoresOut.IsEmpty ? ScorePageQuestNoStat(qsaLayer, selectedPagesOut[ins - 1], headKv, query) : scoresOut[ins - 1]))
                {
                    selectedPagesOut[ins] = selectedPagesOut[ins - 1];
                    if (!scoresOut.IsEmpty) scoresOut[ins] = scoresOut[ins - 1];
                    ins--;
                }
                selectedPagesOut[ins] = p;
                if (!scoresOut.IsEmpty) scoresOut[ins] = sc;
            }
            else
            {
                float worst = scoresOut.IsEmpty ? ScorePageQuestNoStat(qsaLayer, selectedPagesOut[k - 1], headKv, query) : scoresOut[k - 1];
                if (sc <= worst) continue;
                int ins = k - 1;
                while (ins > 0 && sc > (scoresOut.IsEmpty ? ScorePageQuestNoStat(qsaLayer, selectedPagesOut[ins - 1], headKv, query) : scoresOut[ins - 1]))
                {
                    selectedPagesOut[ins] = selectedPagesOut[ins - 1];
                    if (!scoresOut.IsEmpty) scoresOut[ins] = scoresOut[ins - 1];
                    ins--;
                }
                selectedPagesOut[ins] = p;
                if (!scoresOut.IsEmpty) scoresOut[ins] = sc;
            }
        }
        return count;
    }

    private float ScorePageQuestNoStat(int qsaLayer, int pageIdx, int headKv, ReadOnlySpan<float> query)
    {
        float[]? mins = _pageKeyMin[qsaLayer][pageIdx];
        float[]? maxs = _pageKeyMax[qsaLayer][pageIdx];
        if (mins == null || maxs == null) return float.NegativeInfinity;
        int baseOff = headKv * _headDim;
        float bound = 0f;
        for (int d = 0; d < _headDim; d++)
        {
            float qv = query[d];
            float pMin = qv * mins[baseOff + d];
            float pMax = qv * maxs[baseOff + d];
            bound += pMin >= pMax ? pMin : pMax;
        }
        return bound;
    }

    /// <summary>
    /// MFlashKV 2-layer async lookahead prefetch: schedules an off-critical-path ThreadPool gather for
    /// future layer <paramref name="targetLayer"/> (<c>L+1</c> or <c>L+2</c>) while the GPU computes layer <c>L</c>.
    /// </summary>
    public void ScheduleLookaheadGather(int targetLayer, ReadOnlySpan<int> selectedIds, int stageCap)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)targetLayer >= (uint)_layerCount || selectedIds.IsEmpty || stageCap <= 0) return;

        int slotIdx = targetLayer % DefaultLookaheadDepth;
        int[] idsCopy = selectedIds.ToArray();

        lock (_lookaheadLock)
        {
            var slot = _lookaheadSlots[slotIdx];
            slot.PendingTask?.GetAwaiter().GetResult();
            slot.Valid = false;

            EnsureLookaheadSlotBuffers(slot, stageCap);
            if (slot.EncodedIds == null || slot.EncodedIds.Length < idsCopy.Length)
                slot.EncodedIds = new uint[idsCopy.Length];

            slot.TargetLayer = targetLayer;
            slot.SelectedIds = idsCopy;
            slot.SpilledCount = 0;

            Interlocked.Increment(ref _lookaheadPrefetchesIssued);
            slot.PendingTask = Task.Run(() =>
            {
                if (_disposed) return;
                GatherSparseSelection(
                    targetLayer,
                    idsCopy,
                    slot.EncodedIds.AsSpan(0, idsCopy.Length),
                    slot.StageK,
                    slot.StageV,
                    slot.StageCap,
                    out int spilled);
                slot.SpilledCount = spilled;
                slot.Valid = true;
            });
        }
    }

    /// <summary>
    /// Consumes a completed (or in-flight) MFlashKV 2-layer lookahead gather if its layer and selected IDs match
    /// <paramref name="expectedIds"/>; returns <c>false</c> cleanly on misprediction so callers fall back synchronously.
    /// </summary>
    public bool TryConsumeLookaheadGather(
        int targetLayer,
        ReadOnlySpan<int> expectedIds,
        Span<uint> encodedOutIds,
        byte* dstStageK,
        byte* dstStageV,
        int stageCap,
        out int spilledCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        spilledCount = 0;
        if ((uint)targetLayer >= (uint)_layerCount || expectedIds.IsEmpty) return false;
        if (encodedOutIds.Length < expectedIds.Length)
            throw new ArgumentException("encodedOutIds span too small.", nameof(encodedOutIds));

        int slotIdx = targetLayer % DefaultLookaheadDepth;
        lock (_lookaheadLock)
        {
            var slot = _lookaheadSlots[slotIdx];
            if (slot.TargetLayer != targetLayer || slot.SelectedIds == null) return false;

            slot.PendingTask?.GetAwaiter().GetResult();
            slot.PendingTask = null;

            if (!slot.Valid || slot.SelectedIds.Length != expectedIds.Length) return false;
            if (!slot.SelectedIds.AsSpan().SequenceEqual(expectedIds)) return false;
            if (slot.SpilledCount > stageCap) return false;

            slot.EncodedIds.AsSpan(0, expectedIds.Length).CopyTo(encodedOutIds);
            if (slot.SpilledCount > 0 && dstStageK != null && dstStageV != null)
            {
                long srcHeadStride = (long)slot.StageCap * _rowBytes;
                long dstHeadStride = (long)stageCap * _rowBytes;
                long copyBytes = (long)slot.SpilledCount * _rowBytes;
                for (int h = 0; h < _headsKv; h++)
                {
                    Buffer.MemoryCopy(slot.StageK + (long)h * srcHeadStride, dstStageK + (long)h * dstHeadStride, copyBytes, copyBytes);
                    Buffer.MemoryCopy(slot.StageV + (long)h * srcHeadStride, dstStageV + (long)h * dstHeadStride, copyBytes, copyBytes);
                }
            }

            spilledCount = slot.SpilledCount;
            slot.Valid = false;
            Interlocked.Increment(ref _lookaheadPrefetchHits);
            return true;
        }
    }

    private void EnsureLookaheadSlotBuffers(LookaheadSlot slot, int stageCap)
    {
        if (slot.StageCap >= stageCap && slot.StageK != null && slot.StageV != null) return;
        if (slot.StageK != null) { NativeMemory.AlignedFree(slot.StageK); slot.StageK = null; }
        if (slot.StageV != null) { NativeMemory.AlignedFree(slot.StageV); slot.StageV = null; }
        nuint bytes = checked((nuint)((long)_headsKv * stageCap * _rowBytes));
        slot.StageK = (byte*)NativeMemory.AlignedAlloc(bytes, 64);
        slot.StageV = (byte*)NativeMemory.AlignedAlloc(bytes, 64);
        slot.StageCap = stageCap;
    }

    /// <summary>
    /// Resolves <paramref name="selectedIds"/> against the VRAM resident ring and Host RAM pages:
    /// resident cells encode their VRAM ring slot directly, while spilled cells are gathered into
    /// <paramref name="dstStageK"/> / <paramref name="dstStageV"/> (head-major with stride <paramref name="stageCap"/>)
    /// and encoded with <see cref="StagedIdBit"/>.
    /// </summary>
    public void GatherSparseSelection(
        int qsaLayer,
        ReadOnlySpan<int> selectedIds,
        Span<uint> encodedOutIds,
        byte* dstStageK,
        byte* dstStageV,
        int stageCap,
        out int spilledCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)qsaLayer >= (uint)_layerCount) throw new ArgumentOutOfRangeException(nameof(qsaLayer));
        if (encodedOutIds.Length < selectedIds.Length)
            throw new ArgumentException("encodedOutIds span too small.", nameof(encodedOutIds));

        int count = selectedIds.Length;
        int vramHits = 0;
        int staged = 0;
        long stageHeadStride = (long)stageCap * _rowBytes;
        nint[] layerPages = _pages[qsaLayer];
        int[] vramRing = _vramRingLogicalPos[qsaLayer];
        int resCap = _residentVramTokens;

        for (int i = 0; i < count; i++)
        {
            int pos = selectedIds[i];
            if ((uint)pos >= (uint)_maxSeqLen)
                throw new ArgumentOutOfRangeException(nameof(selectedIds), pos, $"Selected position {pos} out of bounds [0, {_maxSeqLen}).");

            if (resCap > 0)
            {
                int ringSlot = pos % resCap;
                if (vramRing[ringSlot] == pos)
                {
                    encodedOutIds[i] = (uint)ringSlot;
                    vramHits++;
                    continue;
                }
            }

            if (staged >= stageCap || dstStageK == null || dstStageV == null)
                throw new InvalidOperationException($"GPU staging capacity ({stageCap}) exceeded while gathering spilled QSA cells.");

            int pageIdx = pos / _pageSize;
            int slotInPage = pos % _pageSize;
            byte* pageBase = (byte*)layerPages[pageIdx];
            if (pageBase == null)
                throw new InvalidOperationException($"Host-RAM page {pageIdx} for QSA layer {qsaLayer} (pos={pos}) was not populated.");

            long srcSlotOff = (long)slotInPage * _rowBytes;
            long dstSlotOff = (long)staged * _rowBytes;

            for (int h = 0; h < _headsKv; h++)
            {
                long srcOff = (long)h * _pageHeadBytes + srcSlotOff;
                long dstOff = (long)h * stageHeadStride + dstSlotOff;
                Buffer.MemoryCopy(pageBase + srcOff, dstStageK + dstOff, _rowBytes, _rowBytes);
                Buffer.MemoryCopy(pageBase + _pageKvHalfBytes + srcOff, dstStageV + dstOff, _rowBytes, _rowBytes);
            }

            encodedOutIds[i] = StagedIdBit | (uint)staged;
            staged++;
        }

        spilledCount = staged;
        Interlocked.Increment(ref _totalGatherCalls);
        if (vramHits > 0) Interlocked.Add(ref _vramHitCount, vramHits);
        if (staged > 0)
        {
            Interlocked.Add(ref _hostGatherCount, staged);
            Interlocked.Add(ref _totalBytesGathered, (long)staged * 2L * _headsKv * _rowBytes);
        }
    }

    /// <summary>
    /// Reads and decodes a single token row <c>(k, v)</c> from Host RAM for numerical parity tests.
    /// </summary>
    public bool TryReadDecodedToken(int qsaLayer, int pos, Span<float> kHeadsOut, Span<float> vHeadsOut)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)qsaLayer >= (uint)_layerCount || (uint)pos >= (uint)_maxSeqLen)
            return false;

        int pageIdx = pos / _pageSize;
        byte* pageBase = (byte*)_pages[qsaLayer][pageIdx];
        if (pageBase == null)
            return false;

        int slotInPage = pos % _pageSize;
        long slotOffset = (long)slotInPage * _rowBytes;

        for (int h = 0; h < _headsKv; h++)
        {
            long headPageOff = (long)h * _pageHeadBytes + slotOffset;
            DecodeRow(new ReadOnlySpan<uint>(pageBase + headPageOff, _rowUints), kHeadsOut.Slice(h * _headDim, _headDim), _precision);
            DecodeRow(new ReadOnlySpan<uint>(pageBase + _pageKvHalfBytes + headPageOff, _rowUints), vHeadsOut.Slice(h * _headDim, _headDim), _precision);
        }
        return true;
    }

    public void Reset(bool releaseHostPages = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        lock (_lookaheadLock)
        {
            for (int i = 0; i < _lookaheadSlots.Length; i++)
            {
                var slot = _lookaheadSlots[i];
                try { slot.PendingTask?.GetAwaiter().GetResult(); } catch { }
                slot.PendingTask = null;
                slot.Valid = false;
                slot.TargetLayer = -1;
                slot.SelectedIds = null;
                slot.SpilledCount = 0;
            }
        }

        for (int l = 0; l < _layerCount; l++)
        {
            Array.Fill(_vramRingLogicalPos[l], -1);
            Array.Clear(_pageKeyMin[l]);
            Array.Clear(_pageKeyMax[l]);
            if (releaseHostPages)
            {
                for (int p = 0; p < _pagesPerLayer; p++)
                {
                    FreePage(l, p);
                }
            }
            else
            {
                for (int p = 0; p < _pagesPerLayer; p++)
                {
                    byte* ptr = (byte*)_pages[l][p];
                    if (ptr != null)
                    {
                        NativeMemory.Clear(ptr, (nuint)_pageTotalBytes);
                    }
                }
            }
        }
    }

    /// <summary>
    /// Encodes a single head vector <paramref name="src"/> into the exact D3D12 shader <c>uint</c> row layout.
    /// </summary>
    public static void EncodeRow(ReadOnlySpan<float> src, Span<uint> dstRow, KvCachePrecision precision)
    {
        int dim = src.Length;
        GetRowLayout(dim, precision, out int rowUints, out _);
        if (dstRow.Length < rowUints)
            throw new ArgumentException($"dstRow too small ({dstRow.Length} < {rowUints}).", nameof(dstRow));

        switch (precision)
        {
            case KvCachePrecision.Fp32:
                for (int d = 0; d < dim; d++)
                    dstRow[d] = BitConverter.SingleToUInt32Bits(src[d]);
                break;

            case KvCachePrecision.Fp16:
            {
                int pairs = (dim + 1) / 2;
                for (int p = 0; p < pairs; p++)
                {
                    int i0 = p * 2;
                    uint h0 = BitConverter.HalfToUInt16Bits((Half)src[i0]);
                    uint h1 = (i0 + 1 < dim) ? BitConverter.HalfToUInt16Bits((Half)src[i0 + 1]) : 0u;
                    dstRow[p] = h0 | (h1 << 16);
                }
                break;
            }

            case KvCachePrecision.Q8_0:
            {
                const float MaxQ8Abs = 8319008.0f;
                int nb = (dim + 31) / 32;
                int numPairs = (nb + 1) / 2;
                int scaleBase = nb * 8;
                dstRow.Slice(0, rowUints).Clear();

                for (int pair = 0; pair < numPairs; pair++)
                {
                    uint s0 = 0, s1 = 0;
                    for (int sub = 0; sub < 2; sub++)
                    {
                        int blk = pair * 2 + sub;
                        if (blk >= nb) break;

                        int start = blk * 32;
                        int count = Math.Min(32, dim - start);
                        float amax = 0f;
                        for (int i = 0; i < count; i++)
                        {
                            float v = src[start + i];
                            float av = float.IsFinite(v) ? MathF.Abs(v) : (float.IsInfinity(v) ? MaxQ8Abs : 0f);
                            if (av > amax) amax = av;
                        }
                        if (amax > MaxQ8Abs) amax = MaxQ8Abs;

                        float rawScale = Math.Clamp(amax / 127.0f, 0.0f, 65504.0f);
                        Half dh = (Half)rawScale;
                        if (!Half.IsFinite(dh)) dh = Half.MaxValue;
                        float d = (float)dh;
                        float invD = d > 0f ? 1.0f / d : 0f;

                        if (sub == 0) s0 = BitConverter.HalfToUInt16Bits(dh);
                        else s1 = BitConverter.HalfToUInt16Bits(dh);

                        for (int w = 0; w < 8; w++)
                        {
                            uint packed = 0;
                            for (int b = 0; b < 4; b++)
                            {
                                int elem = w * 4 + b;
                                int q = 0;
                                if (elem < count)
                                {
                                    float v = src[start + elem];
                                    if (float.IsNaN(v)) q = 0;
                                    else if (float.IsInfinity(v)) q = v > 0f ? 127 : -127;
                                    else if (d > 0f) q = (int)Math.Clamp(MathF.Round(v * invD), -127f, 127f);
                                }
                                packed |= ((uint)(sbyte)q & 0xFFu) << (b * 8);
                            }
                            dstRow[blk * 8 + w] = packed;
                        }
                    }
                    dstRow[scaleBase + pair] = (s0 & 0xFFFFu) | ((s1 & 0xFFFFu) << 16);
                }
                break;
            }

            case KvCachePrecision.Q4_0:
            {
                const float MaxQ4Abs = 458528.0f;
                int nb = (dim + 31) / 32;
                int numPairs = (nb + 1) / 2;
                int scaleBase = nb * 4;
                dstRow.Slice(0, rowUints).Clear();
                Span<uint> qs = stackalloc uint[32];

                for (int pair = 0; pair < numPairs; pair++)
                {
                    uint s0 = 0, s1 = 0;
                    for (int sub = 0; sub < 2; sub++)
                    {
                        int blk = pair * 2 + sub;
                        if (blk >= nb) break;

                        int start = blk * 32;
                        int count = Math.Min(32, dim - start);
                        float amax = 0f;
                        for (int i = 0; i < count; i++)
                        {
                            float v = src[start + i];
                            float av = float.IsFinite(v) ? MathF.Abs(v) : (float.IsInfinity(v) ? MaxQ4Abs : 0f);
                            if (av > amax) amax = av;
                        }
                        if (amax > MaxQ4Abs) amax = MaxQ4Abs;

                        float rawScale = Math.Clamp(amax / 7.0f, 0.0f, 65504.0f);
                        Half dh = (Half)rawScale;
                        if (!Half.IsFinite(dh)) dh = Half.MaxValue;
                        float d = (float)dh;
                        float invD = d > 0f ? 1.0f / d : 0f;

                        if (sub == 0) s0 = BitConverter.HalfToUInt16Bits(dh);
                        else s1 = BitConverter.HalfToUInt16Bits(dh);

                        for (int i = 0; i < 32; i++)
                        {
                            int q = 8;
                            if (i < count)
                            {
                                float v = src[start + i];
                                if (float.IsNaN(v)) q = 8;
                                else if (float.IsInfinity(v)) q = v > 0f ? 15 : 0;
                                else if (d > 0f) q = (int)Math.Clamp(MathF.Round(v * invD) + 8f, 0f, 15f);
                            }
                            qs[i] = (uint)q;
                        }

                        for (int w = 0; w < 4; w++)
                        {
                            int bBase = w * 4;
                            uint b0 = qs[bBase + 0] | (qs[bBase + 16] << 4);
                            uint b1 = qs[bBase + 1] | (qs[bBase + 17] << 4);
                            uint b2 = qs[bBase + 2] | (qs[bBase + 18] << 4);
                            uint b3 = qs[bBase + 3] | (qs[bBase + 19] << 4);
                            dstRow[blk * 4 + w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        }
                    }
                    dstRow[scaleBase + pair] = (s0 & 0xFFFFu) | ((s1 & 0xFFFFu) << 16);
                }
                break;
            }

            default:
                throw new ArgumentOutOfRangeException(nameof(precision));
        }
    }

    /// <summary>
    /// Decodes a D3D12 shader <c>uint</c> row back into <paramref name="dst"/>.
    /// </summary>
    public static void DecodeRow(ReadOnlySpan<uint> srcRow, Span<float> dst, KvCachePrecision precision)
    {
        int dim = dst.Length;
        GetRowLayout(dim, precision, out int rowUints, out _);
        if (srcRow.Length < rowUints)
            throw new ArgumentException($"srcRow too small ({srcRow.Length} < {rowUints}).", nameof(srcRow));

        switch (precision)
        {
            case KvCachePrecision.Fp32:
                for (int d = 0; d < dim; d++)
                    dst[d] = BitConverter.UInt32BitsToSingle(srcRow[d]);
                break;

            case KvCachePrecision.Fp16:
                for (int d = 0; d < dim; d++)
                {
                    uint p = srcRow[d >> 1];
                    ushort bits = (ushort)((d & 1) == 0 ? (p & 0xFFFFu) : (p >> 16));
                    dst[d] = (float)BitConverter.UInt16BitsToHalf(bits);
                }
                break;

            case KvCachePrecision.Q8_0:
            {
                int nb = (dim + 31) / 32;
                int scaleBase = nb * 8;
                for (int d = 0; d < dim; d++)
                {
                    int blk = d >> 5;
                    int elem = d & 31;
                    uint sw = srcRow[scaleBase + (blk >> 1)];
                    ushort sb = (ushort)((blk & 1) == 0 ? (sw & 0xFFFFu) : (sw >> 16));
                    float scale = (float)BitConverter.UInt16BitsToHalf(sb);
                    uint w = srcRow[blk * 8 + (elem >> 2)];
                    sbyte q = unchecked((sbyte)((w >> ((elem & 3) * 8)) & 0xFFu));
                    dst[d] = scale * q;
                }
                break;
            }

            case KvCachePrecision.Q4_0:
            {
                int nb = (dim + 31) / 32;
                int scaleBase = nb * 4;
                for (int d = 0; d < dim; d++)
                {
                    int blk = d >> 5;
                    int elem = d & 31;
                    int lIdx = elem & 15;
                    uint sw = srcRow[scaleBase + (blk >> 1)];
                    ushort sb = (ushort)((blk & 1) == 0 ? (sw & 0xFFFFu) : (sw >> 16));
                    float scale = (float)BitConverter.UInt16BitsToHalf(sb);
                    uint w = srcRow[blk * 4 + (lIdx >> 2)];
                    int shift = ((lIdx & 3) * 8) + (elem >= 16 ? 4 : 0);
                    int nib = (int)((w >> shift) & 0xFu) - 8;
                    dst[d] = scale * nib;
                }
                break;
            }

            default:
                throw new ArgumentOutOfRangeException(nameof(precision));
        }
    }

    private byte* GetOrAllocatePage(int qsaLayer, int pageIdx)
    {
        nint existing = Volatile.Read(ref _pages[qsaLayer][pageIdx]);
        if (existing != 0)
            return (byte*)existing;

        lock (_pageAllocLock)
        {
            existing = _pages[qsaLayer][pageIdx];
            if (existing != 0)
                return (byte*)existing;

            nuint size = checked((nuint)_pageTotalBytes);
            byte* ptr = null;
            bool pinned = false;
            bool isVirtualAlloc = false;

            if (OperatingSystem.IsWindows())
            {
                void* vp = VirtualMemoryInterop.VirtualAlloc(
                    null,
                    size,
                    VirtualMemoryInterop.MEM_COMMIT | VirtualMemoryInterop.MEM_RESERVE,
                    VirtualMemoryInterop.PAGE_READWRITE);
                if (vp != null)
                {
                    ptr = (byte*)vp;
                    isVirtualAlloc = true;
                    ulong curPinned = (ulong)Interlocked.Read(ref _pinnedHostBytes);
                    if (curPinned + (ulong)_pageTotalBytes <= _maxPinnedBytes)
                    {
                        pinned = VirtualMemoryInterop.VirtualLock(ptr, size);
                    }
                }
            }

            if (ptr == null)
            {
                ptr = (byte*)NativeMemory.AlignedAlloc(size, 64);
                NativeMemory.Clear(ptr, size);
            }

            _pagePinned[qsaLayer][pageIdx] = pinned;
            _pageVirtualAlloc[qsaLayer][pageIdx] = isVirtualAlloc;
            Volatile.Write(ref _pages[qsaLayer][pageIdx], (nint)ptr);
            Interlocked.Increment(ref _allocatedPageCount);
            Interlocked.Add(ref _allocatedHostBytes, _pageTotalBytes);
            if (pinned)
            {
                Interlocked.Increment(ref _pinnedPageCount);
                Interlocked.Add(ref _pinnedHostBytes, _pageTotalBytes);
            }

            return ptr;
        }
    }

    private void FreePage(int qsaLayer, int pageIdx)
    {
        byte* ptr = (byte*)_pages[qsaLayer][pageIdx];
        if (ptr == null) return;

        bool pinned = _pagePinned[qsaLayer][pageIdx];
        bool isVirtualAlloc = _pageVirtualAlloc[qsaLayer][pageIdx];
        _pages[qsaLayer][pageIdx] = 0;
        _pagePinned[qsaLayer][pageIdx] = false;
        _pageVirtualAlloc[qsaLayer][pageIdx] = false;

        if (isVirtualAlloc && OperatingSystem.IsWindows())
        {
            if (pinned)
            {
                VirtualMemoryInterop.VirtualUnlock(ptr, (nuint)_pageTotalBytes);
                Interlocked.Decrement(ref _pinnedPageCount);
                Interlocked.Add(ref _pinnedHostBytes, -_pageTotalBytes);
            }
            VirtualMemoryInterop.VirtualFree(ptr, 0, VirtualMemoryInterop.MEM_RELEASE);
        }
        else
        {
            NativeMemory.AlignedFree(ptr);
        }

        Interlocked.Decrement(ref _allocatedPageCount);
        Interlocked.Add(ref _allocatedHostBytes, -_pageTotalBytes);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        lock (_lookaheadLock)
        {
            for (int i = 0; i < _lookaheadSlots.Length; i++)
            {
                var slot = _lookaheadSlots[i];
                try { slot.PendingTask?.GetAwaiter().GetResult(); } catch { }
                slot.PendingTask = null;
                slot.Valid = false;
                if (slot.StageK != null) { NativeMemory.AlignedFree(slot.StageK); slot.StageK = null; }
                if (slot.StageV != null) { NativeMemory.AlignedFree(slot.StageV); slot.StageV = null; }
                slot.StageCap = 0;
            }
        }

        for (int l = 0; l < _layerCount; l++)
        {
            for (int p = 0; p < _pagesPerLayer; p++)
            {
                FreePage(l, p);
            }
        }
    }
}

public readonly record struct RamTieredKvFootprint(
    KvCachePrecision Precision,
    long RowBytes,
    long PerTokenAllLayersBytes,
    long ResidentVramBytes,
    long GpuStagingBytes,
    long TotalVramBytes,
    long MaxHostRamBytes,
    long FullVramEquivalentBytes)
{
    public double VramSavingsRatio => TotalVramBytes > 0 ? (double)FullVramEquivalentBytes / TotalVramBytes : 0.0;
}

/// <summary>
/// Telemetry snapshot for Quest page-level min/max key-bound pruning and MFlashKV 2-layer async lookahead prefetch.
/// </summary>
public readonly record struct QuestKvStats(
    int LayerCount,
    int PageSize,
    int ResidentVramTokens,
    long AllocatedPages,
    long PinnedPages,
    long AllocatedHostBytes,
    long VramHits,
    long HostGathers,
    long QuestPagesScored,
    long LookaheadPrefetchesIssued,
    long LookaheadPrefetchHits)
{
    public double LookaheadHitRatePercent => LookaheadPrefetchesIssued > 0
        ? (100.0 * LookaheadPrefetchHits) / LookaheadPrefetchesIssued
        : 0.0;
}
