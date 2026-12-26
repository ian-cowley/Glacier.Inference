namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using Glacier.Inference.Memory;

public sealed unsafe partial class Qwen2GpuModel : IGpuPrefixCacheCapable
{
    private const int GpuPrefixSlotCount = 4;

    private sealed class CudaKvPrefixSlot
    {
        public int TokenCount;
        public int KvCapTokens;
        public IntPtr[]? KCache;
        public IntPtr[]? VCache;
    }

    private readonly Dictionary<int, CudaKvPrefixSlot> _gpuPrefixSlots = new();

    public int MaxGpuPrefixSlots => !_disposed && _allocateContiguousKvCache && _kvBytesPerLayer > 0
        ? GpuPrefixSlotCount
        : 0;

    private long GetKvHeadRowBytes() => KvPrecision switch
    {
        KvCachePrecision.TurboQuant3 => GetTurboQuant3SlotBytes(_headDim),
        KvCachePrecision.Q4_0 => ((_headDim + 31L) / 32L) * 18L,
        KvCachePrecision.Fp8 => _headDim,
        KvCachePrecision.Fp16 => (long)_headDim * 2L,
        _ => (long)_headDim * 4L
    };

    public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount)
    {
        if (_disposed || !_allocateContiguousKvCache || _kvBytesPerLayer == 0 ||
            slotId < 0 || slotId >= GpuPrefixSlotCount || tokenCount <= 0 || tokenCount > _maxSeqLen)
            return false;

        _gpu.MakeCurrent();
        if (!_gpuPrefixSlots.TryGetValue(slotId, out var slot))
        {
            slot = new CudaKvPrefixSlot();
            _gpuPrefixSlots[slotId] = slot;
        }

        try
        {
            long headRowBytes = GetKvHeadRowBytes();
            int neededToks = Math.Max(64, ((tokenCount + 63) / 64) * 64);
            if (slot.KCache == null || slot.KvCapTokens < tokenCount)
            {
                ReleaseSlotBuffers(slot);
                slot.KCache = new IntPtr[LayerCount];
                slot.VCache = new IntPtr[LayerCount];
                nuint slotLayerBytes = (nuint)((long)_nHeadsKv * neededToks * headRowBytes);
                for (int l = 0; l < LayerCount; l++)
                {
                    slot.KCache[l] = _gpu.AllocateDevice(slotLayerBytes);
                    slot.VCache[l] = _gpu.AllocateDevice(slotLayerBytes);
                }
                slot.KvCapTokens = neededToks;
            }

            long liveHeadStride = (long)_maxSeqLen * headRowBytes;
            long slotHeadStride = (long)slot.KvCapTokens * headRowBytes;
            nuint copyHeadBytes = (nuint)((long)tokenCount * headRowBytes);

            for (int l = 0; l < LayerCount; l++)
            {
                for (int kh = 0; kh < _nHeadsKv; kh++)
                {
                    nint srcOff = (nint)((long)kh * liveHeadStride);
                    nint dstOff = (nint)((long)kh * slotHeadStride);
                    CuDriver.Check(CuDriver.MemcpyDtoDAsync(slot.KCache[l] + dstOff, _dKeyCache[l] + srcOff, copyHeadBytes, _streamMain), "DtoD(save_qwen2_k)");
                    CuDriver.Check(CuDriver.MemcpyDtoDAsync(slot.VCache![l] + dstOff, _dValCache[l] + srcOff, copyHeadBytes, _streamMain), "DtoD(save_qwen2_v)");
                }
            }
            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(save_qwen2)");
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
        if (_disposed || !_allocateContiguousKvCache || !_gpuPrefixSlots.TryGetValue(slotId, out var slot))
            return false;
        if (tokenCount <= 0 || tokenCount > slot.TokenCount || tokenCount > _maxSeqLen || slot.KCache == null || slot.VCache == null)
            return false;

        _gpu.MakeCurrent();
        long headRowBytes = GetKvHeadRowBytes();
        long liveHeadStride = (long)_maxSeqLen * headRowBytes;
        long slotHeadStride = (long)slot.KvCapTokens * headRowBytes;
        nuint copyHeadBytes = (nuint)((long)tokenCount * headRowBytes);

        for (int l = 0; l < LayerCount; l++)
        {
            if (slot.KCache[l] == IntPtr.Zero || slot.VCache[l] == IntPtr.Zero) continue;
            for (int kh = 0; kh < _nHeadsKv; kh++)
            {
                nint srcOff = (nint)((long)kh * slotHeadStride);
                nint dstOff = (nint)((long)kh * liveHeadStride);
                CuDriver.Check(CuDriver.MemcpyDtoDAsync(_dKeyCache[l] + dstOff, slot.KCache[l] + srcOff, copyHeadBytes, _streamMain), "DtoD(rest_qwen2_k)");
                CuDriver.Check(CuDriver.MemcpyDtoDAsync(_dValCache[l] + dstOff, slot.VCache[l] + srcOff, copyHeadBytes, _streamMain), "DtoD(rest_qwen2_v)");
            }
        }
        CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(rest_qwen2)");
        return true;
    }

    public void ReleaseGpuPrefixSlot(int slotId)
    {
        if (_gpuPrefixSlots.Remove(slotId, out var slot))
            ReleaseSlotBuffers(slot);
    }

    private void ReleaseSlotBuffers(CudaKvPrefixSlot slot)
    {
        if (slot.KCache != null)
        {
            for (int i = 0; i < slot.KCache.Length; i++)
                if (slot.KCache[i] != IntPtr.Zero) { _gpu.FreeDevice(slot.KCache[i]); slot.KCache[i] = IntPtr.Zero; }
            slot.KCache = null;
        }
        if (slot.VCache != null)
        {
            for (int i = 0; i < slot.VCache.Length; i++)
                if (slot.VCache[i] != IntPtr.Zero) { _gpu.FreeDevice(slot.VCache[i]); slot.VCache[i] = IntPtr.Zero; }
            slot.VCache = null;
        }
        slot.KvCapTokens = 0;
        slot.TokenCount = 0;
    }

    private void DisposeGpuPrefixSlots()
    {
        foreach (var slot in _gpuPrefixSlots.Values)
            ReleaseSlotBuffers(slot);
        _gpuPrefixSlots.Clear();
    }
}
