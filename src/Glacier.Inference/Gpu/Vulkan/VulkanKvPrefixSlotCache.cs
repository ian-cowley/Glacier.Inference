namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;

/// <summary>
/// Shared multi-slot device-to-device GPU KV prefix cache for pure-KV Vulkan models
/// whose KV cache buffers use head-major layout <c>[nKv][maxSeq][headRowBytes]</c>.
/// </summary>
internal sealed class VulkanKvPrefixSlotCache : IGpuPrefixCacheCapable, IDisposable
{
    internal readonly record struct LayerKvDesc(
        VulkanCompute.GBuf KCache,
        VulkanCompute.GBuf VCache,
        int HeadsKv,
        long HeadRowBytes);

    private const int GpuPrefixSlotCount = 4;

    private sealed class VkKvSlot
    {
        public int TokenCount;
        public int KvCapTokens;
        public VulkanCompute.GBuf?[]? KCache;
        public VulkanCompute.GBuf?[]? VCache;
    }

    private readonly VulkanCompute _vk;
    private readonly int _maxSeq;
    private readonly LayerKvDesc[] _layers;
    private readonly Dictionary<int, VkKvSlot> _slots = new();
    private bool _disposed;

    public VulkanKvPrefixSlotCache(VulkanCompute vk, int maxSeq, IReadOnlyList<LayerKvDesc> layers)
    {
        _vk = vk;
        _maxSeq = maxSeq;
        _layers = layers is LayerKvDesc[] arr ? arr : [.. layers];
    }

    public int MaxGpuPrefixSlots => _disposed || _layers.Length == 0 ? 0 : GpuPrefixSlotCount;

    public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount)
    {
        if (_disposed || _layers.Length == 0 || slotId < 0 || slotId >= GpuPrefixSlotCount || tokenCount <= 0 || tokenCount > _maxSeq)
            return false;

        if (!_slots.TryGetValue(slotId, out var slot))
        {
            slot = new VkKvSlot();
            _slots[slotId] = slot;
        }

        try
        {
            int nL = _layers.Length;
            int neededToks = Math.Max(64, ((tokenCount + 63) / 64) * 64);
            if (slot.KCache == null || slot.KvCapTokens < tokenCount)
            {
                ReleaseSlotBuffers(slot);
                slot.KCache = new VulkanCompute.GBuf?[nL];
                slot.VCache = new VulkanCompute.GBuf?[nL];
                for (int l = 0; l < nL; l++)
                {
                    var layer = _layers[l];
                    long slotLayerBytes = (long)layer.HeadsKv * neededToks * layer.HeadRowBytes;
                    slot.KCache[l] = _vk.AllocDeviceOnly(slotLayerBytes, allowArena: false);
                    slot.VCache[l] = _vk.AllocDeviceOnly(slotLayerBytes, allowArena: false);
                }
                slot.KvCapTokens = neededToks;
            }

            _vk.Begin();
            for (int l = 0; l < nL; l++)
            {
                var layer = _layers[l];
                ulong liveHeadStride = (ulong)_maxSeq * (ulong)layer.HeadRowBytes;
                ulong slotHeadStride = (ulong)slot.KvCapTokens * (ulong)layer.HeadRowBytes;
                ulong copyHeadBytes = (ulong)tokenCount * (ulong)layer.HeadRowBytes;
                var dstK = slot.KCache![l]!;
                var dstV = slot.VCache![l]!;
                for (int kh = 0; kh < layer.HeadsKv; kh++)
                {
                    ulong srcOff = (ulong)kh * liveHeadStride;
                    ulong dstOff = (ulong)kh * slotHeadStride;
                    _vk.CopyBuffer(layer.KCache, dstK, srcOff, dstOff, copyHeadBytes);
                    _vk.CopyBuffer(layer.VCache, dstV, srcOff, dstOff, copyHeadBytes);
                }
            }
            _vk.SubmitAndWait();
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
        if (_disposed || !_slots.TryGetValue(slotId, out var slot))
            return false;
        if (tokenCount <= 0 || tokenCount > slot.TokenCount || tokenCount > _maxSeq || slot.KCache == null || slot.VCache == null)
            return false;

        _vk.Begin();
        for (int l = 0; l < _layers.Length; l++)
        {
            var layer = _layers[l];
            var srcK = slot.KCache[l];
            var srcV = slot.VCache[l];
            if (srcK == null || srcV == null) continue;
            ulong liveHeadStride = (ulong)_maxSeq * (ulong)layer.HeadRowBytes;
            ulong slotHeadStride = (ulong)slot.KvCapTokens * (ulong)layer.HeadRowBytes;
            ulong copyHeadBytes = (ulong)tokenCount * (ulong)layer.HeadRowBytes;
            for (int kh = 0; kh < layer.HeadsKv; kh++)
            {
                ulong srcOff = (ulong)kh * slotHeadStride;
                ulong dstOff = (ulong)kh * liveHeadStride;
                _vk.CopyBuffer(srcK, layer.KCache, srcOff, dstOff, copyHeadBytes);
                _vk.CopyBuffer(srcV, layer.VCache, srcOff, dstOff, copyHeadBytes);
            }
        }
        _vk.SubmitAndWait();
        return true;
    }

    public void ReleaseGpuPrefixSlot(int slotId)
    {
        if (_slots.Remove(slotId, out var slot))
            ReleaseSlotBuffers(slot);
    }

    private void ReleaseSlotBuffers(VkKvSlot slot)
    {
        if (slot.KCache != null)
        {
            for (int i = 0; i < slot.KCache.Length; i++) { _vk.Free(slot.KCache[i]); slot.KCache[i] = null; }
            slot.KCache = null;
        }
        if (slot.VCache != null)
        {
            for (int i = 0; i < slot.VCache.Length; i++) { _vk.Free(slot.VCache[i]); slot.VCache[i] = null; }
            slot.VCache = null;
        }
        slot.KvCapTokens = 0;
        slot.TokenCount = 0;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var slot in _slots.Values)
            ReleaseSlotBuffers(slot);
        _slots.Clear();
    }
}
