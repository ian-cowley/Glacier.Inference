namespace Glacier.Inference.Memory;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

/// <summary>
/// End-to-end Pillar 24 HorizonKV session coordinator combining:
/// <list type="bullet">
/// <item>Resident hot VRAM tier: pinned attention sinks (<c>4..8</c> tokens) + recent sliding window (<c>1K..4K</c> tokens)</item>
/// <item>Write-once <c>GLCKV2</c> 64-token packed 3-bit TurboQuant cold page spill (global layers only; SWA skipped)</item>
/// <item>Two-level pre-RoPE bounding-box index (<see cref="HorizonBoundingBoxIndex"/>) + SIMD Top-K selector</item>
/// <item>Double-buffered async NVMe prefetch with pinned Host RAM LRU (<see cref="AsyncNvmePagePool"/>) + storage throughput auto-gate</item>
/// <item>LeanAttention Stream-K associative online-softmax merge over sink + recent + retrieved cold pages with single inverse <c>Pi^T</c> FWHT</item>
/// <item>Instant <c>GLCKVS1</c> session resume (<c>&lt; 2 s</c> without re-prefill)</item>
/// </list>
/// </summary>
public sealed class HorizonKvSession : IDisposable
{
    public readonly record struct StreamKPartial(float MaxLogit, float SumExp, float[] AccRot);

    private sealed class LayerState
    {
        public readonly bool IsGlobal;
        public readonly int SlidingWindow;
        public readonly int SlotBytes;
        public readonly int RowBytes; // headsKv * slotBytes

        // Resident sinks [0..sinkCap) in packed 3-bit TurboQuant layout
        public readonly byte[] SinkK;
        public readonly byte[] SinkV;
        public int SinkCount;

        // Resident recent ring buffer [recentCap] in packed 3-bit TurboQuant layout
        public readonly int RecentCapacity;
        public readonly byte[] RecentK;
        public readonly byte[] RecentV;
        public readonly int[] RecentLogicalPos;
        public int RecentCount;

        // Staging buffer for active 64-token block awaiting eviction to NVMe
        public readonly Dictionary<int, StagingBlock> ActiveBlocks = new();
        public readonly HashSet<int> FlushedColdBlocks = new();

        public LayerState(bool isGlobal, int slidingWindow, int sinkCap, int recentCap, int headsKv, int headDim)
        {
            IsGlobal = isGlobal;
            SlidingWindow = slidingWindow;
            SlotBytes = HorizonKvFormat.GetTurboQuant3SlotBytes(headDim);
            RowBytes = headsKv * SlotBytes;
            RecentCapacity = isGlobal ? recentCap : Math.Max(1, slidingWindow);

            SinkK = isGlobal ? new byte[sinkCap * RowBytes] : Array.Empty<byte>();
            SinkV = isGlobal ? new byte[sinkCap * RowBytes] : Array.Empty<byte>();
            RecentK = new byte[RecentCapacity * RowBytes];
            RecentV = new byte[RecentCapacity * RowBytes];
            RecentLogicalPos = new int[RecentCapacity];
            Array.Fill(RecentLogicalPos, -1);
        }
    }

    private sealed class StagingBlock
    {
        public readonly int BlockIndex;
        public readonly byte[] PackedK;
        public readonly byte[] PackedV;
        public readonly float[] PreRopeKMin;
        public readonly float[] PreRopeKMax;
        public int FilledTokens;

        public StagingBlock(int blockIndex, int headsKv, int headDim, int rowBytes)
        {
            BlockIndex = blockIndex;
            PackedK = new byte[HorizonKvConfig.TokensPerBlock * rowBytes];
            PackedV = new byte[HorizonKvConfig.TokensPerBlock * rowBytes];
            PreRopeKMin = new float[headsKv * headDim];
            PreRopeKMax = new float[headsKv * headDim];
            Array.Fill(PreRopeKMin, float.PositiveInfinity);
            Array.Fill(PreRopeKMax, float.NegativeInfinity);
        }
    }

    private readonly string _sessionId;
    private readonly int _numLayers;
    private readonly int _headsKv;
    private readonly int _headDim;
    private readonly int _slotBytes;
    private readonly int _rowBytes;
    private readonly int _expectedAlignedPageBytes;
    private readonly HorizonKvConfig _config;
    private readonly Glckv2PageStore _store;
    private readonly HorizonBoundingBoxIndex _index;
    private readonly AsyncNvmePagePool _pool;
    private readonly bool _ownsPool;
    private readonly LayerState[] _layers;
    private int _seqLen;
    private bool _nvmePagingActive;
    private bool _disposed;

    public string SessionId => _sessionId;
    public int NumLayers => _numLayers;
    public int HeadsKv => _headsKv;
    public int HeadDim => _headDim;
    public int SeqLen => _seqLen;
    public bool NvmePagingActive => _nvmePagingActive;
    public StorageProbeResult? LastStorageProbe { get; private set; }
    public HorizonKvConfig Config => _config;
    public Glckv2PageStore PageStore => _store;
    public HorizonBoundingBoxIndex BoundingBoxIndex => _index;
    public AsyncNvmePagePool PagePool => _pool;

    public HorizonKvSession(
        string sessionId,
        int numLayers,
        int headsKv,
        int headDim,
        HorizonKvConfig config,
        Glckv2PageStore store,
        AsyncNvmePagePool? sharedPool = null,
        StorageProbeResult? precomputedProbe = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(store);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numLayers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headsKv);

        _sessionId = Glckv2PageStore.SanitizeSessionId(sessionId);
        _numLayers = numLayers;
        _headsKv = headsKv;
        _headDim = headDim;
        _config = config;
        _store = store;
        _slotBytes = HorizonKvFormat.GetTurboQuant3SlotBytes(headDim);
        _rowBytes = headsKv * _slotBytes;
        _expectedAlignedPageBytes = (int)HorizonKvFormat.ComputeAlignedPageFileBytes(
            HorizonKvConfig.TokensPerBlock, headsKv, headDim, includeBounds: true);

        _index = new HorizonBoundingBoxIndex(
            numLayers,
            headsKv,
            headDim,
            config.RopeFreqBase,
            config.RopeDimensionCount,
            config.IsNeoxRope,
            config.SlidingWindowPerLayer);

        if (sharedPool != null)
        {
            _pool = sharedPool;
            _ownsPool = false;
        }
        else
        {
            _pool = new AsyncNvmePagePool(config.HostLruCacheBytes);
            _ownsPool = true;
        }

        _layers = new LayerState[numLayers];
        for (int l = 0; l < numLayers; l++)
        {
            int swa = (config.SlidingWindowPerLayer != null && l < config.SlidingWindowPerLayer.Length)
                ? config.SlidingWindowPerLayer[l]
                : 0;
            bool isGlobal = swa <= 0;
            _layers[l] = new LayerState(
                isGlobal,
                swa,
                config.EffectiveSinkTokens,
                config.EffectiveRecentTokens,
                headsKv,
                headDim);
        }

        if (precomputedProbe.HasValue)
        {
            LastStorageProbe = precomputedProbe.Value;
            _nvmePagingActive = precomputedProbe.Value.PassedNvmeFloor;
        }
        else
        {
            _nvmePagingActive = true;
        }
    }

    /// <summary>
    /// Runs the NVMe throughput floor probe and automatically disables sparse NVMe paging
    /// if the storage device is too slow (e.g., SATA SSD or HDD).
    /// </summary>
    public StorageProbeResult ProbeAndApplyStorageGate(int probeFileBytes = 2 * 1024 * 1024)
    {
        var result = StorageThroughputProbe.ProbeDirectory(
            _store.RootDirectory,
            probeFileBytes,
            _config.MinSequentialReadMBps,
            _config.MinRandomReadMBps);
        LastStorageProbe = result;
        _nvmePagingActive = result.PassedNvmeFloor;
        return result;
    }

    /// <summary>Applies a pre-evaluated or mocked storage gate result (e.g., for testing SATA/HDD fallback).</summary>
    public void ApplyStorageGateResult(StorageProbeResult probe)
    {
        LastStorageProbe = probe;
        _nvmePagingActive = probe.PassedNvmeFloor;
    }

    public int GetFlushedColdBlockCount(int layer) => _layers[layer].FlushedColdBlocks.Count;

    /// <summary>
    /// Appends one token's KV pair into layer <paramref name="layer"/> at logical position <paramref name="pos"/>:
    /// encodes post-RoPE <c>(K, V)</c> into packed 3-bit TurboQuant, pins sinks and recent window in resident memory,
    /// updates pre-RoPE bounding-box envelopes, and spills evicted complete 64-token middle blocks write-once to <c>GLCKV2</c>.
    /// SWA layers skip NVMe paging completely and only update their compact local ring.
    /// </summary>
    public void AppendToken(
        int layer,
        int pos,
        ReadOnlySpan<float> preRopeK,
        ReadOnlySpan<float> postRopeK,
        ReadOnlySpan<float> value)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int elems = _headsKv * _headDim;
        if (preRopeK.Length < elems || postRopeK.Length < elems || value.Length < elems)
            throw new ArgumentException("KV spans smaller than headsKv * headDim.");

        var state = _layers[layer];
        if (pos + 1 > _seqLen) _seqLen = pos + 1;

        Span<byte> encK = _rowBytes <= 4096 ? stackalloc byte[_rowBytes] : new byte[_rowBytes];
        Span<byte> encV = _rowBytes <= 4096 ? stackalloc byte[_rowBytes] : new byte[_rowBytes];
        for (int h = 0; h < _headsKv; h++)
        {
            HorizonKvFormat.EncodeTurboQuant3Vector(
                postRopeK.Slice(h * _headDim, _headDim),
                encK.Slice(h * _slotBytes, _slotBytes),
                debiasKeyNorm: true);
            HorizonKvFormat.EncodeTurboQuant3Vector(
                value.Slice(h * _headDim, _headDim),
                encV.Slice(h * _slotBytes, _slotBytes),
                debiasKeyNorm: false);
        }

        AppendEncodedToken(layer, pos, preRopeK, encK, encV);
    }

    /// <summary>
    /// Appends already-packed 3-bit TurboQuant <c>(K, V)</c> bytes plus pre-RoPE key floats (zero decompress/recompress).
    /// </summary>
    public void AppendEncodedToken(
        int layer,
        int pos,
        ReadOnlySpan<float> preRopeK,
        ReadOnlySpan<byte> packedKRow,
        ReadOnlySpan<byte> packedVRow)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var state = _layers[layer];
        if (pos + 1 > _seqLen) _seqLen = pos + 1;

        // SWA local layer: fixed tiny ring, NEVER spill to NVMe.
        if (!state.IsGlobal)
        {
            int ringSlot = pos % state.RecentCapacity;
            packedKRow.Slice(0, _rowBytes).CopyTo(state.RecentK.AsSpan(ringSlot * _rowBytes, _rowBytes));
            packedVRow.Slice(0, _rowBytes).CopyTo(state.RecentV.AsSpan(ringSlot * _rowBytes, _rowBytes));
            state.RecentLogicalPos[ringSlot] = pos;
            state.RecentCount = Math.Min(state.RecentCapacity, state.RecentCount + 1);
            return;
        }

        int sinkCap = _config.EffectiveSinkTokens;
        if (pos < sinkCap)
        {
            packedKRow.Slice(0, _rowBytes).CopyTo(state.SinkK.AsSpan(pos * _rowBytes, _rowBytes));
            packedVRow.Slice(0, _rowBytes).CopyTo(state.SinkV.AsSpan(pos * _rowBytes, _rowBytes));
            if (pos + 1 > state.SinkCount) state.SinkCount = pos + 1;
        }

        // Always update resident recent sliding ring
        int rSlot = pos % state.RecentCapacity;
        packedKRow.Slice(0, _rowBytes).CopyTo(state.RecentK.AsSpan(rSlot * _rowBytes, _rowBytes));
        packedVRow.Slice(0, _rowBytes).CopyTo(state.RecentV.AsSpan(rSlot * _rowBytes, _rowBytes));
        state.RecentLogicalPos[rSlot] = pos;
        if (state.RecentCount < state.RecentCapacity) state.RecentCount++;

        // Stage into 64-token block for cold spill once evicted outside recent window
        int blockIdx = pos / HorizonKvConfig.TokensPerBlock;
        int tokInBlock = pos % HorizonKvConfig.TokensPerBlock;
        if (!state.FlushedColdBlocks.Contains(blockIdx))
        {
            if (!state.ActiveBlocks.TryGetValue(blockIdx, out var blk))
            {
                blk = new StagingBlock(blockIdx, _headsKv, _headDim, _rowBytes);
                state.ActiveBlocks[blockIdx] = blk;
            }
            packedKRow.Slice(0, _rowBytes).CopyTo(blk.PackedK.AsSpan(tokInBlock * _rowBytes, _rowBytes));
            packedVRow.Slice(0, _rowBytes).CopyTo(blk.PackedV.AsSpan(tokInBlock * _rowBytes, _rowBytes));

            int elems = _headsKv * _headDim;
            for (int i = 0; i < elems; i++)
            {
                float v = preRopeK[i];
                if (v < blk.PreRopeKMin[i]) blk.PreRopeKMin[i] = v;
                if (v > blk.PreRopeKMax[i]) blk.PreRopeKMax[i] = v;
            }
            blk.FilledTokens++;

            // Evict any completed block that has fully exited the resident recent window
            if (_nvmePagingActive)
            {
                EvictCompletedColdBlocks(layer, state);
            }
        }
    }

    private void EvictCompletedColdBlocks(int layer, LayerState state)
    {
        int recentStart = Math.Max(_config.EffectiveSinkTokens, _seqLen - state.RecentCapacity);
        // Any completed 64-token block that has at least one token older than recentStart
        // is flushed write-once to NVMe so non-multiple-of-64 boundaries never drop a token.
        int maxEvictableBlock = (recentStart + HorizonKvConfig.TokensPerBlock - 1) / HorizonKvConfig.TokensPerBlock;

        List<int>? toRemove = null;
        foreach (var kv in state.ActiveBlocks)
        {
            int blkIdx = kv.Key;
            var blk = kv.Value;
            if (blkIdx >= maxEvictableBlock) continue;
            if (blk.FilledTokens < HorizonKvConfig.TokensPerBlock) continue;

            _index.StoreBlockEnvelope(layer, blkIdx, blk.PreRopeKMin, blk.PreRopeKMax);
            byte[] boundsBytes = new byte[_headsKv * _headDim * 4];
            _index.TryExportBlockEnvelopeFp16Bytes(layer, blkIdx, boundsBytes);

            bool ok = _store.TryWritePageOnce(
                _sessionId,
                layer,
                blkIdx,
                HorizonKvConfig.TokensPerBlock,
                _headsKv,
                _headDim,
                blk.PackedK,
                blk.PackedV,
                boundsBytes,
                Glckv2PageFlags.KeyBitPlane3Bit);

            if (ok)
            {
                state.FlushedColdBlocks.Add(blkIdx);
                toRemove ??= new List<int>();
                toRemove.Add(blkIdx);
            }
        }

        if (toRemove != null)
        {
            for (int i = 0; i < toRemove.Count; i++)
                state.ActiveBlocks.Remove(toRemove[i]);
        }
    }

    /// <summary>
    /// Issues double-buffered NVMe prefetch for <paramref name="nextLayer"/> while the current layer executes.
    /// </summary>
    public void PrefetchNextLayer(
        int nextLayer,
        ReadOnlySpan<float> queryProxyAllHeads,
        int numQueryHeads,
        bool queryIsPostRope = true)
    {
        if (!_nvmePagingActive || (uint)nextLayer >= (uint)_numLayers)
            return;
        var state = _layers[nextLayer];
        if (!state.IsGlobal || state.FlushedColdBlocks.Count == 0)
            return;

        int recentStart = Math.Max(_config.EffectiveSinkTokens, _seqLen - state.RecentCapacity);
        int maxColdBlock = (recentStart + HorizonKvConfig.TokensPerBlock - 1) / HorizonKvConfig.TokensPerBlock;
        if (maxColdBlock <= 0) return;

        Span<int> topBlocks = stackalloc int[_config.EffectiveTopK];
        int selected = _index.SelectLayerTopKBlocks(
            nextLayer,
            queryProxyAllHeads,
            numQueryHeads,
            _config.EffectiveTopK,
            minColdBlock: 0,
            maxColdBlockExclusive: maxColdBlock,
            topBlocks,
            queryIsPostRope);

        if (selected > 0)
        {
            _pool.IssueLayerPrefetch(_store, _sessionId, nextLayer, topBlocks.Slice(0, selected), _expectedAlignedPageBytes);
        }
    }

    /// <summary>
    /// Computes sparse attention for one decode step at layer <paramref name="layer"/> using
    /// <b>LeanAttention Stream-K associative online-softmax merge</b> over:
    /// (1) resident sinks, (2) resident recent window, and (3) top-K retrieved cold <c>GLCKV2</c> pages,
    /// applying inverse <c>Pi^T</c> FWHT exactly ONCE after merging all partials.
    /// </summary>
    public int ComputeSparseAttentionStreamK(
        int layer,
        ReadOnlySpan<float> queryAllHeads,
        int numQueryHeads,
        Span<float> outputAllHeads,
        float attnScale,
        float softcap = 0f,
        bool queryIsPostRope = true,
        ReadOnlySpan<float> nextLayerQueryProxy = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var state = _layers[layer];
        int groupSize = Math.Max(1, numQueryHeads / _headsKv);

        // Select and fetch top-K cold blocks on global layers when NVMe paging is active.
        List<byte[]> coldPages = new();
        int selectedColdBlocks = 0;

        if (state.IsGlobal && _nvmePagingActive && state.FlushedColdBlocks.Count > 0)
        {
            int recentStart = Math.Max(_config.EffectiveSinkTokens, _seqLen - state.RecentCapacity);
            int maxColdBlock = (recentStart + HorizonKvConfig.TokensPerBlock - 1) / HorizonKvConfig.TokensPerBlock;
            if (maxColdBlock > 0)
            {
                Span<int> topBlocks = stackalloc int[_config.EffectiveTopK];
                selectedColdBlocks = _index.SelectLayerTopKBlocks(
                    layer,
                    queryAllHeads,
                    numQueryHeads,
                    _config.EffectiveTopK,
                    minColdBlock: 0,
                    maxColdBlockExclusive: maxColdBlock,
                    topBlocks,
                    queryIsPostRope);

                if (selectedColdBlocks > 0)
                {
                    coldPages = _pool.CollectLayerPages(
                        _store,
                        _sessionId,
                        layer,
                        topBlocks.Slice(0, selectedColdBlocks),
                        _expectedAlignedPageBytes);
                }
            }
        }

        // Overlap next global layer's NVMe prefetch while we compute this layer's Stream-K attention!
        if (!nextLayerQueryProxy.IsEmpty && layer + 1 < _numLayers)
        {
            for (int nl = layer + 1; nl < _numLayers; nl++)
            {
                if (_layers[nl].IsGlobal)
                {
                    PrefetchNextLayer(nl, nextLayerQueryProxy, numQueryHeads, queryIsPostRope);
                    break;
                }
            }
        }

        // Run LeanAttention Stream-K split-sequence partials + associative online-softmax merge per Q head.
        int sinkCount = state.IsGlobal ? state.SinkCount : 0;
        int recentMinPos = state.IsGlobal
            ? Math.Max(sinkCount, _seqLen - state.RecentCapacity)
            : Math.Max(0, _seqLen - state.RecentCapacity);

        Span<float> qRot = stackalloc float[_headDim];
        var partials = new List<StreamKPartial>(2 + coldPages.Count);

        for (int qh = 0; qh < numQueryHeads; qh++)
        {
            int kvh = qh / groupSize;
            HorizonKvFormat.RotateForwardPi(
                queryAllHeads.Slice(qh * _headDim, _headDim),
                qRot,
                attnScale);

            partials.Clear();

            // Partial 0: Resident Attention Sinks [0..sinkCount)
            if (sinkCount > 0)
            {
                var pSink = RunTurboQuantPartialRange(
                    qRot, state.SinkK, state.SinkV, 0, sinkCount, kvh, _headsKv, _headDim, _slotBytes, softcap);
                if (pSink.SumExp > 0f) partials.Add(pSink);
            }

            // Partial 1: Resident Recent Sliding Window [recentMinPos.._seqLen)
            {
                var pRecent = RunTurboQuantPartialRing(
                    qRot, state.RecentK, state.RecentV, state.RecentLogicalPos,
                    recentMinPos, _seqLen, kvh, _headsKv, _headDim, _slotBytes, softcap);
                if (pRecent.SumExp > 0f) partials.Add(pRecent);
            }

            // Partials 2..N: Retrieved sparse 64-token GLCKV2 cold pages (skip positions already in sink or recent)
            for (int p = 0; p < coldPages.Count; p++)
            {
                byte[] raw = coldPages[p];
                if (!HorizonKvFormat.TryDecodeHeader128(raw, out var hdr))
                    continue;
                HorizonKvFormat.SliceVerifiedPayloads(raw, in hdr, out var kSpan, out var vSpan, out _);

                int blkStartPos = (int)hdr.BlockIndex * HorizonKvConfig.TokensPerBlock;
                int localStart = Math.Max(0, sinkCount - blkStartPos);
                int localEnd = Math.Min((int)hdr.TokenCount, recentMinPos - blkStartPos);
                if (localEnd <= localStart) continue;

                var pCold = RunTurboQuantPartialRange(
                    qRot, kSpan, vSpan, localStart, localEnd, kvh, _headsKv, _headDim, _slotBytes, softcap);
                if (pCold.SumExp > 0f) partials.Add(pCold);
            }

            // Associative Stream-K online-softmax merge + SINGLE inverse Pi^T FWHT!
            MergeStreamKPartialsAndUnrotate(
                partials,
                outputAllHeads.Slice(qh * _headDim, _headDim),
                _headDim);
        }

        return coldPages.Count;
    }

    /// <summary>
    /// Exact LeanAttention Stream-K associative online-softmax merge across arbitrary partial
    /// <c>(m_s, l_s, O_rot_s)</c> tiles followed by a SINGLE inverse <c>Pi^T</c> FWHT rotation.
    /// </summary>
    public static void MergeStreamKPartialsAndUnrotate(
        IReadOnlyList<StreamKPartial> partials,
        Span<float> output,
        int headDim)
    {
        output.Slice(0, headDim).Clear();
        if (partials.Count == 0) return;

        float gMax = float.NegativeInfinity;
        for (int s = 0; s < partials.Count; s++)
        {
            if (partials[s].SumExp > 0f && partials[s].MaxLogit > gMax)
                gMax = partials[s].MaxLogit;
        }
        if (float.IsNegativeInfinity(gMax)) return;

        float gL = 0f;
        Span<float> weights = partials.Count <= 128 ? stackalloc float[partials.Count] : new float[partials.Count];
        for (int s = 0; s < partials.Count; s++)
        {
            float ls = partials[s].SumExp;
            if (ls > 0f)
            {
                float w = MathF.Exp(partials[s].MaxLogit - gMax);
                weights[s] = w;
                gL += ls * w;
            }
        }
        if (gL <= 0f || !float.IsFinite(gL)) return;

        float invL = 1.0f / gL;
        for (int s = 0; s < partials.Count; s++)
        {
            float w = weights[s];
            if (w <= 0f) continue;
            float[] acc = partials[s].AccRot;
            for (int d = 0; d < headDim; d++)
                output[d] += acc[d] * w;
        }
        for (int d = 0; d < headDim; d++)
            output[d] *= invL;

        HorizonKvFormat.RotateInversePiInPlace(output.Slice(0, headDim));
    }

    /// <summary>
    /// Persists the session's cold-page directory, two-level bounding-box index, and compact resident
    /// sink + recent window into <c>GLCKVS1</c> so reopening resumes in <c>&lt; 2 s</c> without re-prefill.
    /// </summary>
    public bool TrySaveForInstantResume()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        // Pack resident sink + recent state for all layers
        int sinkTokens = Math.Min(_seqLen, _config.EffectiveSinkTokens);
        int recentStart = Math.Max(sinkTokens, _seqLen - _config.EffectiveRecentTokens);
        int recentCount = Math.Max(0, _seqLen - recentStart);

        int sinkPerLayerBytes = sinkTokens * _rowBytes * 2;
        byte[] sinkBlob = new byte[_numLayers * sinkPerLayerBytes];
        int sOff = 0;
        for (int l = 0; l < _numLayers; l++)
        {
            var st = _layers[l];
            if (st.IsGlobal && sinkTokens > 0)
            {
                int half = sinkTokens * _rowBytes;
                st.SinkK.AsSpan(0, half).CopyTo(sinkBlob.AsSpan(sOff, half));
                st.SinkV.AsSpan(0, half).CopyTo(sinkBlob.AsSpan(sOff + half, half));
            }
            sOff += sinkPerLayerBytes;
        }

        int recentPerLayerBytes = recentCount * _rowBytes * 2;
        byte[] recentBlob = new byte[_numLayers * recentPerLayerBytes];
        int rOff = 0;
        for (int l = 0; l < _numLayers; l++)
        {
            var st = _layers[l];
            if (recentCount > 0)
            {
                int half = recentCount * _rowBytes;
                for (int i = 0; i < recentCount; i++)
                {
                    int pos = recentStart + i;
                    int rSlot = pos % st.RecentCapacity;
                    if (st.RecentLogicalPos[rSlot] == pos)
                    {
                        st.RecentK.AsSpan(rSlot * _rowBytes, _rowBytes).CopyTo(recentBlob.AsSpan(rOff + i * _rowBytes, _rowBytes));
                        st.RecentV.AsSpan(rSlot * _rowBytes, _rowBytes).CopyTo(recentBlob.AsSpan(rOff + half + i * _rowBytes, _rowBytes));
                    }
                }
            }
            rOff += recentPerLayerBytes;
        }

        return _store.TrySaveSessionManifest(
            _sessionId,
            _numLayers,
            _headsKv,
            _headDim,
            _seqLen,
            sinkTokens,
            recentStart,
            recentCount,
            _index,
            sinkBlob,
            recentBlob);
    }

    /// <summary>
    /// Instantly resumes a persisted <c>GLCKVS1</c> session without re-prefilling historical tokens.
    /// </summary>
    public static bool TryResumeSession(
        string sessionId,
        HorizonKvConfig config,
        Glckv2PageStore store,
        out HorizonKvSession? session,
        out string? error,
        AsyncNvmePagePool? sharedPool = null)
    {
        session = null;
        if (!store.TryLoadSessionManifest(sessionId, out var manifest, out error) || manifest == null)
            return false;

        var resumed = new HorizonKvSession(
            manifest.SessionId,
            manifest.NumLayers,
            manifest.HeadsKv,
            manifest.HeadDim,
            config,
            store,
            sharedPool);

        if (!resumed._index.TryDeserializeIndexBlob(manifest.IndexBlob))
        {
            resumed.Dispose();
            error = "failed to deserialize bounding-box index";
            return false;
        }

        resumed._seqLen = manifest.SeqLen;
        foreach (var (l, b) in manifest.ColdPages)
        {
            if ((uint)l < (uint)resumed._numLayers && resumed._layers[l].IsGlobal)
                resumed._layers[l].FlushedColdBlocks.Add(b);
        }

        // Restore resident sinks
        int sinkTokens = manifest.SinkTokens;
        int sinkPerLayerBytes = sinkTokens * resumed._rowBytes * 2;
        if (sinkTokens > 0 && manifest.ResidentSinkBlob.Length == manifest.NumLayers * sinkPerLayerBytes)
        {
            int sOff = 0;
            for (int l = 0; l < manifest.NumLayers; l++)
            {
                var st = resumed._layers[l];
                if (st.IsGlobal)
                {
                    int half = sinkTokens * resumed._rowBytes;
                    manifest.ResidentSinkBlob.AsSpan(sOff, half).CopyTo(st.SinkK.AsSpan(0, half));
                    manifest.ResidentSinkBlob.AsSpan(sOff + half, half).CopyTo(st.SinkV.AsSpan(0, half));
                    st.SinkCount = sinkTokens;
                }
                sOff += sinkPerLayerBytes;
            }
        }

        // Restore resident recent window (clamped safely if resumed with smaller recent capacity)
        int recentCount = manifest.RecentTokenCount;
        int recentStart = manifest.RecentStartPos;
        int recentPerLayerBytes = recentCount * resumed._rowBytes * 2;
        if (recentCount > 0 && manifest.ResidentRecentBlob.Length == manifest.NumLayers * recentPerLayerBytes)
        {
            int rOff = 0;
            for (int l = 0; l < manifest.NumLayers; l++)
            {
                var st = resumed._layers[l];
                int half = recentCount * resumed._rowBytes;
                int startIdx = Math.Max(0, recentCount - st.RecentCapacity);
                for (int i = startIdx; i < recentCount; i++)
                {
                    int pos = recentStart + i;
                    int rSlot = pos % st.RecentCapacity;
                    manifest.ResidentRecentBlob.AsSpan(rOff + i * resumed._rowBytes, resumed._rowBytes)
                        .CopyTo(st.RecentK.AsSpan(rSlot * resumed._rowBytes, resumed._rowBytes));
                    manifest.ResidentRecentBlob.AsSpan(rOff + half + i * resumed._rowBytes, resumed._rowBytes)
                        .CopyTo(st.RecentV.AsSpan(rSlot * resumed._rowBytes, resumed._rowBytes));
                    st.RecentLogicalPos[rSlot] = pos;
                }
                st.RecentCount = Math.Min(st.RecentCapacity, recentCount);
                rOff += recentPerLayerBytes;
            }
        }

        session = resumed;
        error = null;
        return true;
    }

    private static StreamKPartial RunTurboQuantPartialRange(
        ReadOnlySpan<float> qRot,
        ReadOnlySpan<byte> packedK,
        ReadOnlySpan<byte> packedV,
        int startIdx,
        int endExclusive,
        int kvHead,
        int headsKv,
        int headDim,
        int slotBytes,
        float softcap)
    {
        float mVal = float.NegativeInfinity;
        float lVal = 0f;
        float[] acc = new float[headDim];
        int rowBytes = headsKv * slotBytes;
        int headOff = kvHead * slotBytes;

        for (int t = startIdx; t < endExclusive; t++)
        {
            int off = t * rowBytes + headOff;
            float score = HorizonKvFormat.DotTurboQuant3Key(qRot, packedK.Slice(off, slotBytes), headDim);
            if (softcap > 0f)
                score = ApplySoftcap(score, softcap);

            float mNew = MathF.Max(mVal, score);
            float alpha = float.IsNegativeInfinity(mVal) ? 0f : MathF.Exp(mVal - mNew);
            float w = MathF.Exp(score - mNew);
            if (alpha != 1f)
            {
                for (int d = 0; d < headDim; d++) acc[d] *= alpha;
            }
            lVal = lVal * alpha + w;
            mVal = mNew;

            HorizonKvFormat.AccumulateTurboQuant3Value(packedV.Slice(off, slotBytes), headDim, w, acc);
        }

        return new StreamKPartial(mVal, lVal, acc);
    }

    private static StreamKPartial RunTurboQuantPartialRing(
        ReadOnlySpan<float> qRot,
        ReadOnlySpan<byte> ringK,
        ReadOnlySpan<byte> ringV,
        int[] ringPos,
        int minPosInclusive,
        int maxPosExclusive,
        int kvHead,
        int headsKv,
        int headDim,
        int slotBytes,
        float softcap)
    {
        float mVal = float.NegativeInfinity;
        float lVal = 0f;
        float[] acc = new float[headDim];
        int rowBytes = headsKv * slotBytes;
        int headOff = kvHead * slotBytes;
        int cap = ringPos.Length;

        for (int p = minPosInclusive; p < maxPosExclusive; p++)
        {
            int slot = p % cap;
            if (ringPos[slot] != p) continue;
            int off = slot * rowBytes + headOff;
            float score = HorizonKvFormat.DotTurboQuant3Key(qRot, ringK.Slice(off, slotBytes), headDim);
            if (softcap > 0f)
                score = ApplySoftcap(score, softcap);

            float mNew = MathF.Max(mVal, score);
            float alpha = float.IsNegativeInfinity(mVal) ? 0f : MathF.Exp(mVal - mNew);
            float w = MathF.Exp(score - mNew);
            if (alpha != 1f)
            {
                for (int d = 0; d < headDim; d++) acc[d] *= alpha;
            }
            lVal = lVal * alpha + w;
            mVal = mNew;

            HorizonKvFormat.AccumulateTurboQuant3Value(ringV.Slice(off, slotBytes), headDim, w, acc);
        }

        return new StreamKPartial(mVal, lVal, acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ApplySoftcap(float s, float softcap)
    {
        float r = s / softcap;
        if (r > 15f) return softcap;
        if (r < -15f) return -softcap;
        return softcap * MathF.Tanh(r);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_ownsPool) _pool.Dispose();
    }
}
