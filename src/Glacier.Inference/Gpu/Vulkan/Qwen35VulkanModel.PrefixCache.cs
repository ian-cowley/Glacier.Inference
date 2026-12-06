namespace Glacier.Inference.Gpu;

using System;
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
        public byte[][]? QsaStates;
    }

    private readonly Dictionary<int, VkPrefixSlot> _gpuPrefixSlots = new();

    public int MaxGpuPrefixSlots => GpuPrefixSlotCount;

    public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount)
    {
        if (_disposed || slotId < 0 || slotId >= GpuPrefixSlotCount || tokenCount <= 0 || tokenCount > _maxSeq)
            return false;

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
                int prevBytes = _pleProcessor.PreviousTokens.Length * sizeof(int);
                if (slot.PlePrevTokens == null || slot.PlePrevTokens.Length != prevBytes)
                    slot.PlePrevTokens = new byte[prevBytes];
                _pleProcessor.SavePreviousTokens(slot.PlePrevTokens);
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

        if (_pleProcessor != null && slot.PlePrevTokens != null)
        {
            _pleProcessor.RestorePreviousTokens(slot.PlePrevTokens);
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
