namespace Glacier.Inference.Gpu;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;

public sealed unsafe partial class Qwen35VulkanModel
{
    private const int GpuPrefixSlotCount = 4;

    private sealed class VkPrefixSlot
    {
        public int TokenCount;
        public int KvCapTokens;
        public VulkanCompute.GBuf?[]? KCache;
        public VulkanCompute.GBuf?[]? VCache;
        public VulkanCompute.GBuf?[]? Conv;
        public VulkanCompute.GBuf?[]? Rec;
        public VulkanCompute.GBuf?[]? PleHist;
        public byte[]? PlePrevTokens;
        public byte[]? PleHostState;
        public byte[][]? QsaStates;
    }

    private readonly Dictionary<int, VkPrefixSlot> _gpuPrefixSlots = new();

    public int MaxGpuPrefixSlots => GpuPrefixSlotCount;
    internal bool SupportsDiskPrefixSnapshot => !_disposed;
    bool IGpuPrefixCacheCapable.SupportsDiskPrefixSnapshot => SupportsDiskPrefixSnapshot;
    bool IGpuPrefixCacheCapable.TryExportGpuPrefixSlot(int slotId, out GpuPrefixSlotSnapshot snapshot)
        => TryExportGpuPrefixSlot(slotId, out snapshot);
    bool IGpuPrefixCacheCapable.TryImportGpuPrefixSlot(int slotId, in GpuPrefixSlotSnapshot snapshot)
        => TryImportGpuPrefixSlot(slotId, in snapshot);

    public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount)
    {
        if (_disposed || slotId < 0 || slotId >= GpuPrefixSlotCount || tokenCount <= 0 || tokenCount > _maxSeq)
            return false;

        InvalidateAndDrainPlePrefetch();
        FlushPendingTreeWyCommit();

        int nL = _batchMeta.Count;
        int nKv = _w.HeadCountKv;
        long kvElemBytes = _useFp16Kv ? 2L : 4L;
        long headRowBytes = (long)HeadDim * kvElemBytes;

        if (!_gpuPrefixSlots.TryGetValue(slotId, out var slot))
        {
            slot = new VkPrefixSlot();
            _gpuPrefixSlots[slotId] = slot;
        }

        try
        {
            int neededToks = Math.Max(64, ((tokenCount + 63) / 64) * 64);
            if (slot.KCache == null || slot.KvCapTokens < tokenCount)
            {
                ReleaseSlotKvBuffers(slot);
                slot.KCache = new VulkanCompute.GBuf?[nL];
                slot.VCache = new VulkanCompute.GBuf?[nL];
                long slotLayerBytes = (long)nKv * neededToks * headRowBytes;
                for (int l = 0; l < nL; l++)
                {
                    var m = _batchMeta[l];
                    if (m.IsGdn || m.KCache == null || m.VCache == null) continue;
                    slot.KCache[l] = _vk.AllocDeviceOnly(slotLayerBytes, allowArena: false);
                    slot.VCache[l] = _vk.AllocDeviceOnly(slotLayerBytes, allowArena: false);
                }
                slot.KvCapTokens = neededToks;
            }

            if (slot.Conv == null && _states.Count > 0)
            {
                slot.Conv = new VulkanCompute.GBuf?[nL];
                slot.Rec = new VulkanCompute.GBuf?[nL];
                for (int l = 0; l < nL; l++)
                {
                    var m = _batchMeta[l];
                    if (!m.IsGdn || m.ConvState == null || m.RecState == null) continue;
                    slot.Conv[l] = _vk.AllocDeviceOnly((long)m.ConvState.Size, allowArena: false);
                    slot.Rec[l] = _vk.AllocDeviceOnly((long)m.RecState.Size, allowArena: false);
                }
            }

            if (_pleGpuLayers != null && slot.PleHist == null)
            {
                slot.PleHist = new VulkanCompute.GBuf?[_pleGpuLayers.Length];
                for (int i = 0; i < _pleGpuLayers.Length; i++)
                {
                    if (_pleGpuLayers[i] != null)
                        slot.PleHist[i] = _vk.AllocDeviceOnly((long)_pleGpuLayers[i]!.Hist.Size, allowArena: false);
                }
            }

            ulong liveHeadStride = (ulong)_maxSeq * (ulong)headRowBytes;
            ulong slotHeadStride = (ulong)slot.KvCapTokens * (ulong)headRowBytes;
            ulong copyHeadBytes = (ulong)tokenCount * (ulong)headRowBytes;

            _vk.Begin();
            for (int l = 0; l < nL; l++)
            {
                var m = _batchMeta[l];
                if (m.IsGdn)
                {
                    if (m.ConvState != null && slot.Conv?[l] != null)
                        _vk.CopyBuffer(m.ConvState, slot.Conv[l]!);
                    if (m.RecState != null && slot.Rec?[l] != null)
                        _vk.CopyBuffer(m.RecState, slot.Rec[l]!);
                }
                else if (m.KCache != null && m.VCache != null && slot.KCache?[l] != null && slot.VCache?[l] != null)
                {
                    for (int kh = 0; kh < nKv; kh++)
                    {
                        ulong srcOff = (ulong)kh * liveHeadStride;
                        ulong dstOff = (ulong)kh * slotHeadStride;
                        _vk.CopyBuffer(m.KCache, slot.KCache[l]!, srcOff, dstOff, copyHeadBytes);
                        _vk.CopyBuffer(m.VCache, slot.VCache[l]!, srcOff, dstOff, copyHeadBytes);
                    }
                }
            }

            if (_pleGpuLayers != null && slot.PleHist != null)
            {
                for (int i = 0; i < _pleGpuLayers.Length; i++)
                {
                    if (_pleGpuLayers[i] != null && slot.PleHist[i] != null)
                        _vk.CopyBuffer(_pleGpuLayers[i]!.Hist, slot.PleHist[i]!);
                }
            }
            _vk.SubmitAndWait();

            if (_pleProcessor != null)
            {
                if (_pleGpuLayers != null)
                {
                    int prevBytes = _pleProcessor.PreviousTokens.Length * sizeof(int);
                    if (slot.PlePrevTokens == null || slot.PlePrevTokens.Length != prevBytes)
                        slot.PlePrevTokens = new byte[prevBytes];
                    _pleProcessor.SavePreviousTokens(slot.PlePrevTokens);
                    slot.PleHostState = null;
                }
                else
                {
                    int hostBytes = checked((int)_pleProcessor.StateSnapshotBytes);
                    if (slot.PleHostState == null || slot.PleHostState.Length != hostBytes)
                        slot.PleHostState = new byte[hostBytes];
                    _pleProcessor.SaveState(slot.PleHostState);
                    slot.PlePrevTokens = null;
                }
            }
            if (_qsaIndexers != null && _qsaCount > 0)
            {
                slot.QsaStates ??= new byte[_qsaCount][];
                int qSlot = 0;
                for (int i = 0; i < _qsaIndexers.Length; i++)
                {
                    if (_qsaIndexers[i] is { } qsa)
                    {
                        int sz = (int)qsa.StateSnapshotBytes;
                        if (slot.QsaStates[qSlot] == null || slot.QsaStates[qSlot].Length != sz)
                            slot.QsaStates[qSlot] = new byte[sz];
                        qsa.SaveState(slot.QsaStates[qSlot]);
                        qSlot++;
                    }
                }
            }

            slot.TokenCount = tokenCount;
            return true;
        }
        catch
        {
            ReleaseGpuPrefixSlot(slotId);
            return false;
        }
    }

    public bool TryRestoreGpuPrefixSlot(int slotId, int tokenCount)
    {
        if (_disposed || !_gpuPrefixSlots.TryGetValue(slotId, out var slot))
            return false;
        if (tokenCount <= 0 || tokenCount > slot.TokenCount || tokenCount > _maxSeq)
            return false;

        InvalidateAndDrainPlePrefetch();
        _pendingTreeWyCommitSteps = 0;
        _lastVerifyUsedTreeWy = false;
        _mtpFusedGreedyReady = false;

        int nL = _batchMeta.Count;
        int nKv = _w.HeadCountKv;
        long kvElemBytes = _useFp16Kv ? 2L : 4L;
        long headRowBytes = (long)HeadDim * kvElemBytes;
        ulong liveHeadStride = (ulong)_maxSeq * (ulong)headRowBytes;
        ulong slotHeadStride = (ulong)slot.KvCapTokens * (ulong)headRowBytes;
        ulong copyHeadBytes = (ulong)tokenCount * (ulong)headRowBytes;

        _vk.Begin();
        for (int l = 0; l < nL; l++)
        {
            var m = _batchMeta[l];
            if (m.IsGdn)
            {
                if (m.ConvState != null && slot.Conv?[l] != null)
                    _vk.CopyBuffer(slot.Conv[l]!, m.ConvState);
                if (m.RecState != null && slot.Rec?[l] != null)
                    _vk.CopyBuffer(slot.Rec[l]!, m.RecState);
            }
            else if (m.KCache != null && m.VCache != null && slot.KCache?[l] != null && slot.VCache?[l] != null)
            {
                for (int kh = 0; kh < nKv; kh++)
                {
                    ulong srcOff = (ulong)kh * slotHeadStride;
                    ulong dstOff = (ulong)kh * liveHeadStride;
                    _vk.CopyBuffer(slot.KCache[l]!, m.KCache, srcOff, dstOff, copyHeadBytes);
                    _vk.CopyBuffer(slot.VCache[l]!, m.VCache, srcOff, dstOff, copyHeadBytes);
                }
            }
        }

        if (_pleGpuLayers != null && slot.PleHist != null)
        {
            for (int i = 0; i < _pleGpuLayers.Length; i++)
            {
                if (_pleGpuLayers[i] != null && slot.PleHist[i] != null)
                    _vk.CopyBuffer(slot.PleHist[i]!, _pleGpuLayers[i]!.Hist);
            }
        }
        _vk.SubmitAndWait();

        if (_pleProcessor != null)
        {
            if (_pleGpuLayers != null && slot.PlePrevTokens != null)
                _pleProcessor.RestorePreviousTokens(slot.PlePrevTokens);
            else if (_pleGpuLayers == null && slot.PleHostState != null)
                _pleProcessor.RestoreState(slot.PleHostState);
        }
        if (_qsaIndexers != null && slot.QsaStates != null)
        {
            int qSlot = 0;
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                if (_qsaIndexers[i] is { } qsa && qSlot < slot.QsaStates.Length)
                    qsa.RestoreState(slot.QsaStates[qSlot++]);
            }
        }
        _activePleTicket = default;
        _pleEmbReadyForToken = false;
        _pendingQsaDecodeSlots.Clear();
        _pendingBatchQsaSlots.Clear();
        return true;
    }

    internal bool TryExportGpuPrefixSlot(int slotId, out GpuPrefixSlotSnapshot snapshot)
    {
        snapshot = default;
        if (_disposed || !_gpuPrefixSlots.TryGetValue(slotId, out var slot) || slot.TokenCount <= 0)
            return false;

        int tokenCount = slot.TokenCount;
        int nL = _batchMeta.Count;
        int nKv = _w.HeadCountKv;
        long kvElemBytes = _useFp16Kv ? 2L : 4L;
        long headRowBytes = (long)HeadDim * kvElemBytes;
        ulong copyHeadBytes = (ulong)tokenCount * (ulong)headRowBytes;
        ulong slotHeadStride = (ulong)slot.KvCapTokens * (ulong)headRowBytes;

        long kvTotalBytes = 0;
        long gdnTotalBytes = 0;
        for (int l = 0; l < nL; l++)
        {
            var m = _batchMeta[l];
            if (m.IsGdn)
            {
                if (m.ConvState == null || m.RecState == null) continue;
                if (slot.Conv?[l] == null || slot.Rec?[l] == null) return false;
                gdnTotalBytes = checked(gdnTotalBytes + (long)slot.Conv[l]!.Size + (long)slot.Rec[l]!.Size);
            }
            else if (m.KCache != null && m.VCache != null)
            {
                if (slot.KCache?[l] == null || slot.VCache?[l] == null) return false;
                kvTotalBytes = checked(kvTotalBytes + 2L * nKv * (long)copyHeadBytes);
            }
        }

        byte[] kvBlob = kvTotalBytes > 0 ? GC.AllocateUninitializedArray<byte>(checked((int)kvTotalBytes)) : Array.Empty<byte>();
        if (kvTotalBytes > 0)
        {
            fixed (byte* pKv = kvBlob)
            {
                long dstOff = 0;
                for (int l = 0; l < nL; l++)
                {
                    var m = _batchMeta[l];
                    if (m.IsGdn || m.KCache == null || m.VCache == null) continue;
                    var kBuf = slot.KCache![l]!;
                    var vBuf = slot.VCache![l]!;
                    for (int kh = 0; kh < nKv; kh++)
                    {
                        ulong srcOff = (ulong)kh * slotHeadStride;
                        _vk.DownloadDeviceBuffer(kBuf, pKv + dstOff, (long)copyHeadBytes, srcOff);
                        dstOff += (long)copyHeadBytes;
                        _vk.DownloadDeviceBuffer(vBuf, pKv + dstOff, (long)copyHeadBytes, srcOff);
                        dstOff += (long)copyHeadBytes;
                    }
                }
            }
        }

        byte[] gdnBlob = gdnTotalBytes > 0 ? GC.AllocateUninitializedArray<byte>(checked((int)gdnTotalBytes)) : Array.Empty<byte>();
        if (gdnTotalBytes > 0)
        {
            fixed (byte* pGdn = gdnBlob)
            {
                long dstOff = 0;
                for (int l = 0; l < nL; l++)
                {
                    var m = _batchMeta[l];
                    if (!m.IsGdn || m.ConvState == null || m.RecState == null) continue;
                    var cBuf = slot.Conv![l]!;
                    var rBuf = slot.Rec![l]!;
                    _vk.DownloadDeviceBuffer(cBuf, pGdn + dstOff, (long)cBuf.Size);
                    dstOff += (long)cBuf.Size;
                    _vk.DownloadDeviceBuffer(rBuf, pGdn + dstOff, (long)rBuf.Size);
                    dstOff += (long)rBuf.Size;
                }
            }
        }

        byte[] pleBlob = Array.Empty<byte>();
        if (_pleProcessor != null)
        {
            if (_pleGpuLayers != null && slot.PleHist != null)
            {
                int prevLen = slot.PlePrevTokens?.Length ?? 0;
                int layerCount = _pleGpuLayers.Length;
                long histBytes = _pleProcessor.LayerHistoryBytes;
                long pleTotal = checked(4L + prevLen + 4L + 8L + (long)layerCount * histBytes);
                pleBlob = GC.AllocateUninitializedArray<byte>(checked((int)pleTotal));
                Span<byte> pSpan = pleBlob;
                int pOff = 0;
                BinaryPrimitives.WriteInt32LittleEndian(pSpan.Slice(pOff, 4), prevLen);
                pOff += 4;
                if (prevLen > 0)
                {
                    slot.PlePrevTokens!.CopyTo(pSpan.Slice(pOff, prevLen));
                    pOff += prevLen;
                }
                BinaryPrimitives.WriteInt32LittleEndian(pSpan.Slice(pOff, 4), layerCount);
                pOff += 4;
                BinaryPrimitives.WriteInt64LittleEndian(pSpan.Slice(pOff, 8), histBytes);
                pOff += 8;
                fixed (byte* pPle = pleBlob)
                {
                    for (int i = 0; i < layerCount; i++)
                    {
                        var hBuf = slot.PleHist[i];
                        if (hBuf == null) return false;
                        _vk.DownloadDeviceBuffer(hBuf, pPle + pOff, histBytes);
                        pOff += (int)histBytes;
                    }
                }
            }
            else if (slot.PleHostState != null)
            {
                pleBlob = GC.AllocateUninitializedArray<byte>(8 + slot.PleHostState.Length);
                BinaryPrimitives.WriteInt32LittleEndian(pleBlob.AsSpan(0, 4), -1);
                BinaryPrimitives.WriteInt32LittleEndian(pleBlob.AsSpan(4, 4), slot.PleHostState.Length);
                slot.PleHostState.CopyTo(pleBlob.AsSpan(8));
            }
            else
            {
                return false;
            }
        }

        byte[] qsaBlob = Array.Empty<byte>();
        if (_qsaIndexers != null && _qsaCount > 0)
        {
            if (slot.QsaStates == null || slot.QsaStates.Length != _qsaCount)
                return false;
            long qsaTotal = 4L;
            for (int i = 0; i < _qsaCount; i++)
            {
                if (slot.QsaStates[i] == null) return false;
                qsaTotal = checked(qsaTotal + 4L + slot.QsaStates[i].Length);
            }
            qsaBlob = GC.AllocateUninitializedArray<byte>(checked((int)qsaTotal));
            Span<byte> qSpan = qsaBlob;
            int qOff = 0;
            BinaryPrimitives.WriteInt32LittleEndian(qSpan.Slice(qOff, 4), _qsaCount);
            qOff += 4;
            for (int i = 0; i < _qsaCount; i++)
            {
                byte[] qs = slot.QsaStates[i];
                BinaryPrimitives.WriteInt32LittleEndian(qSpan.Slice(qOff, 4), qs.Length);
                qOff += 4;
                qs.CopyTo(qSpan.Slice(qOff, qs.Length));
                qOff += qs.Length;
            }
        }

        snapshot = new GpuPrefixSlotSnapshot
        {
            TokenCount = tokenCount,
            IsFp16Kv = _useFp16Kv,
            KvBlob = kvBlob,
            GdnBlob = gdnBlob,
            PleBlob = pleBlob,
            QsaBlob = qsaBlob,
        };
        return true;
    }

    internal bool TryImportGpuPrefixSlot(int slotId, in GpuPrefixSlotSnapshot snapshot)
    {
        if (_disposed || slotId < 0 || slotId >= GpuPrefixSlotCount)
            return false;
        int tokenCount = snapshot.TokenCount;
        if (tokenCount <= 0 || tokenCount > _maxSeq || snapshot.IsFp16Kv != _useFp16Kv)
            return false;

        InvalidateAndDrainPlePrefetch();

        int nL = _batchMeta.Count;
        int nKv = _w.HeadCountKv;
        long kvElemBytes = _useFp16Kv ? 2L : 4L;
        long headRowBytes = (long)HeadDim * kvElemBytes;
        ulong copyHeadBytes = (ulong)tokenCount * (ulong)headRowBytes;

        // Validate geometry BEFORE mutating any GPU slot.
        long expectedKvBytes = 0;
        long expectedGdnBytes = 0;
        for (int l = 0; l < nL; l++)
        {
            var m = _batchMeta[l];
            if (m.IsGdn)
            {
                if (m.ConvState == null || m.RecState == null) continue;
                expectedGdnBytes = checked(expectedGdnBytes + (long)m.ConvState.Size + (long)m.RecState.Size);
            }
            else if (m.KCache != null && m.VCache != null)
            {
                expectedKvBytes = checked(expectedKvBytes + 2L * nKv * (long)copyHeadBytes);
            }
        }

        if ((snapshot.KvBlob?.Length ?? 0) != expectedKvBytes)
            return false;
        if ((snapshot.GdnBlob?.Length ?? 0) != expectedGdnBytes)
            return false;

        // Validate PLE blob layout.
        byte[]? parsedPrevTokens = null;
        byte[]? parsedHostPleState = null;
        int pleGpuDataOffset = 0;
        long pleHistBytesPerLayer = 0;
        if (_pleProcessor != null)
        {
            if (snapshot.PleBlob == null || snapshot.PleBlob.Length < 8)
                return false;
            ReadOnlySpan<byte> pSpan = snapshot.PleBlob;
            int tag = BinaryPrimitives.ReadInt32LittleEndian(pSpan.Slice(0, 4));
            if (_pleGpuLayers != null)
            {
                if (tag < 0) return false;
                int expectedPrevBytes = _pleProcessor.PreviousTokens.Length * sizeof(int);
                if (tag != expectedPrevBytes || pSpan.Length < 4 + tag + 12)
                    return false;
                parsedPrevTokens = pSpan.Slice(4, tag).ToArray();
                int metaOff = 4 + tag;
                int layerCount = BinaryPrimitives.ReadInt32LittleEndian(pSpan.Slice(metaOff, 4));
                pleHistBytesPerLayer = BinaryPrimitives.ReadInt64LittleEndian(pSpan.Slice(metaOff + 4, 8));
                if (layerCount != _pleGpuLayers.Length || pleHistBytesPerLayer != _pleProcessor.LayerHistoryBytes)
                    return false;
                pleGpuDataOffset = metaOff + 12;
                long expectedTotal = checked((long)pleGpuDataOffset + (long)layerCount * pleHistBytesPerLayer);
                if (pSpan.Length != expectedTotal)
                    return false;
            }
            else
            {
                if (tag != -1) return false;
                int hostLen = BinaryPrimitives.ReadInt32LittleEndian(pSpan.Slice(4, 4));
                if (hostLen != _pleProcessor.StateSnapshotBytes || pSpan.Length != 8 + hostLen)
                    return false;
                parsedHostPleState = pSpan.Slice(8, hostLen).ToArray();
            }
        }
        else if (snapshot.PleBlob is { Length: > 0 })
        {
            return false;
        }

        // Validate QSA blob layout.
        byte[][]? parsedQsaStates = null;
        if (_qsaIndexers != null && _qsaCount > 0)
        {
            if (snapshot.QsaBlob == null || snapshot.QsaBlob.Length < 4)
                return false;
            ReadOnlySpan<byte> qSpan = snapshot.QsaBlob;
            int qCount = BinaryPrimitives.ReadInt32LittleEndian(qSpan.Slice(0, 4));
            if (qCount != _qsaCount)
                return false;
            int qOff = 4;
            parsedQsaStates = new byte[_qsaCount][];
            int qSlot = 0;
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                if (_qsaIndexers[i] is { } qsa)
                {
                    if (qOff + 4 > qSpan.Length) return false;
                    int sz = BinaryPrimitives.ReadInt32LittleEndian(qSpan.Slice(qOff, 4));
                    qOff += 4;
                    if (sz != (int)qsa.StateSnapshotBytes || qOff + sz > qSpan.Length)
                        return false;
                    parsedQsaStates[qSlot++] = qSpan.Slice(qOff, sz).ToArray();
                    qOff += sz;
                }
            }
            if (qOff != qSpan.Length)
                return false;
        }
        else if (snapshot.QsaBlob is { Length: > 0 })
        {
            return false;
        }

        if (!_gpuPrefixSlots.TryGetValue(slotId, out var slot))
        {
            slot = new VkPrefixSlot();
            _gpuPrefixSlots[slotId] = slot;
        }

        VulkanCompute.GBuf? kvStage = null;
        try
        {
            int neededToks = Math.Max(64, ((tokenCount + 63) / 64) * 64);
            if (slot.KCache == null || slot.KvCapTokens < tokenCount)
            {
                ReleaseSlotKvBuffers(slot);
                slot.KCache = new VulkanCompute.GBuf?[nL];
                slot.VCache = new VulkanCompute.GBuf?[nL];
                long slotLayerBytes = (long)nKv * neededToks * headRowBytes;
                for (int l = 0; l < nL; l++)
                {
                    var m = _batchMeta[l];
                    if (m.IsGdn || m.KCache == null || m.VCache == null) continue;
                    slot.KCache[l] = _vk.AllocDeviceOnly(slotLayerBytes, allowArena: false);
                    slot.VCache[l] = _vk.AllocDeviceOnly(slotLayerBytes, allowArena: false);
                }
                slot.KvCapTokens = neededToks;
            }

            if (slot.Conv == null && _states.Count > 0)
            {
                slot.Conv = new VulkanCompute.GBuf?[nL];
                slot.Rec = new VulkanCompute.GBuf?[nL];
                for (int l = 0; l < nL; l++)
                {
                    var m = _batchMeta[l];
                    if (!m.IsGdn || m.ConvState == null || m.RecState == null) continue;
                    slot.Conv[l] = _vk.AllocDeviceOnly((long)m.ConvState.Size, allowArena: false);
                    slot.Rec[l] = _vk.AllocDeviceOnly((long)m.RecState.Size, allowArena: false);
                }
            }

            if (_pleGpuLayers != null && slot.PleHist == null)
            {
                slot.PleHist = new VulkanCompute.GBuf?[_pleGpuLayers.Length];
                for (int i = 0; i < _pleGpuLayers.Length; i++)
                {
                    if (_pleGpuLayers[i] != null)
                        slot.PleHist[i] = _vk.AllocDeviceOnly((long)_pleGpuLayers[i]!.Hist.Size, allowArena: false);
                }
            }

            if (expectedKvBytes > 0)
            {
                kvStage = _vk.Alloc(expectedKvBytes, allowArena: false);
                fixed (byte* pKv = snapshot.KvBlob!)
                {
                    kvStage.UploadFrom(pKv, expectedKvBytes);
                }

                ulong slotHeadStride = (ulong)slot.KvCapTokens * (ulong)headRowBytes;
                ulong srcOff = 0;
                _vk.Begin();
                for (int l = 0; l < nL; l++)
                {
                    var m = _batchMeta[l];
                    if (m.IsGdn || m.KCache == null || m.VCache == null) continue;
                    var kDst = slot.KCache![l]!;
                    var vDst = slot.VCache![l]!;
                    for (int kh = 0; kh < nKv; kh++)
                    {
                        ulong dstOff = (ulong)kh * slotHeadStride;
                        _vk.CopyBuffer(kvStage, kDst, srcOff, dstOff, copyHeadBytes);
                        srcOff += copyHeadBytes;
                        _vk.CopyBuffer(kvStage, vDst, srcOff, dstOff, copyHeadBytes);
                        srcOff += copyHeadBytes;
                    }
                }
                _vk.SubmitAndWait();
            }

            if (expectedGdnBytes > 0)
            {
                fixed (byte* pGdn = snapshot.GdnBlob!)
                {
                    long gOff = 0;
                    for (int l = 0; l < nL; l++)
                    {
                        var m = _batchMeta[l];
                        if (!m.IsGdn || m.ConvState == null || m.RecState == null) continue;
                        var cDst = slot.Conv![l]!;
                        var rDst = slot.Rec![l]!;
                        cDst.UploadFrom(pGdn + gOff, (long)cDst.Size);
                        gOff += (long)cDst.Size;
                        rDst.UploadFrom(pGdn + gOff, (long)rDst.Size);
                        gOff += (long)rDst.Size;
                    }
                }
            }

            if (_pleProcessor != null)
            {
                if (_pleGpuLayers != null && slot.PleHist != null)
                {
                    slot.PlePrevTokens = parsedPrevTokens;
                    slot.PleHostState = null;
                    fixed (byte* pPle = snapshot.PleBlob!)
                    {
                        int off = pleGpuDataOffset;
                        for (int i = 0; i < _pleGpuLayers.Length; i++)
                        {
                            slot.PleHist[i]!.UploadFrom(pPle + off, pleHistBytesPerLayer);
                            off += (int)pleHistBytesPerLayer;
                        }
                    }
                }
                else
                {
                    slot.PleHostState = parsedHostPleState;
                    slot.PlePrevTokens = null;
                }
            }

            if (parsedQsaStates != null)
            {
                slot.QsaStates = parsedQsaStates;
            }

            slot.TokenCount = tokenCount;
            return true;
        }
        catch
        {
            ReleaseGpuPrefixSlot(slotId);
            return false;
        }
        finally
        {
            if (kvStage != null) _vk.Free(kvStage);
        }
    }

    public void ReleaseGpuPrefixSlot(int slotId)
    {
        if (!_gpuPrefixSlots.Remove(slotId, out var slot))
            return;
        ReleaseSlotKvBuffers(slot);
        if (slot.Conv != null) foreach (var b in slot.Conv) _vk.Free(b);
        if (slot.Rec != null) foreach (var b in slot.Rec) _vk.Free(b);
        if (slot.PleHist != null) foreach (var b in slot.PleHist) _vk.Free(b);
    }

    private void ReleaseSlotKvBuffers(VkPrefixSlot slot)
    {
        if (slot.KCache != null) foreach (var b in slot.KCache) _vk.Free(b);
        if (slot.VCache != null) foreach (var b in slot.VCache) _vk.Free(b);
        slot.KCache = null;
        slot.VCache = null;
        slot.KvCapTokens = 0;
    }

    private void DisposeGpuPrefixSlots()
    {
        if (_gpuPrefixSlots.Count == 0) return;
        foreach (var kv in _gpuPrefixSlots.Values)
        {
            ReleaseSlotKvBuffers(kv);
            if (kv.Conv != null) foreach (var b in kv.Conv) _vk.Free(b);
            if (kv.Rec != null) foreach (var b in kv.Rec) _vk.Free(b);
            if (kv.PleHist != null) foreach (var b in kv.PleHist) _vk.Free(b);
        }
        _gpuPrefixSlots.Clear();
    }
}
