namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;

public sealed unsafe partial class Qwen35CudaModel
{
    private const int GpuPrefixSlotCount = 4;

    private sealed class CudaPrefixSlot
    {
        public int TokenCount;
        public int KvCapTokens;
        public IntPtr[]? KCache;
        public IntPtr[]? VCache;
        public IntPtr[]? KScale;
        public IntPtr[]? VScale;
        public IntPtr[]? Conv;
        public IntPtr[]? Rec;
    }

    private readonly Dictionary<int, CudaPrefixSlot> _gpuPrefixSlots = new();

    public int MaxGpuPrefixSlots => GpuPrefixSlotCount;

    public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount)
    {
        if (_disposed || slotId < 0 || slotId >= GpuPrefixSlotCount || tokenCount <= 0 || tokenCount > _maxSeq)
            return false;

        int nL = _layers.Length;
        long kvElemBytes = _useQ8Kv ? 1L : 2L;
        long headRowBytes = (long)HeadDim * kvElemBytes;

        if (!_gpuPrefixSlots.TryGetValue(slotId, out var slot))
        {
            slot = new CudaPrefixSlot();
            _gpuPrefixSlots[slotId] = slot;
        }

        try
        {
            int neededToks = Math.Max(64, ((tokenCount + 63) / 64) * 64);
            if (slot.KCache == null || slot.KvCapTokens < tokenCount)
            {
                ReleaseSlotKvBuffers(slot);
                slot.KCache = new IntPtr[nL];
                slot.VCache = new IntPtr[nL];
                if (_useQ8Kv)
                {
                    slot.KScale = new IntPtr[nL];
                    slot.VScale = new IntPtr[nL];
                }
                long slotLayerBytes = (long)_nKv * neededToks * headRowBytes;
                long slotScaleBytes = (long)_nKv * neededToks * 2L;
                for (int l = 0; l < nL; l++)
                {
                    var lg = _layers[l];
                    if (lg.IsGdn) continue;
                    slot.KCache[l] = _ctx.AllocateDevice((nuint)slotLayerBytes);
                    slot.VCache[l] = _ctx.AllocateDevice((nuint)slotLayerBytes);
                    if (_useQ8Kv && slot.KScale != null && slot.VScale != null)
                    {
                        slot.KScale[l] = _ctx.AllocateDevice((nuint)slotScaleBytes);
                        slot.VScale[l] = _ctx.AllocateDevice((nuint)slotScaleBytes);
                    }
                }
                slot.KvCapTokens = neededToks;
            }

            if (slot.Conv == null && StateSnapshotBytes > 0)
            {
                slot.Conv = new IntPtr[nL];
                slot.Rec = new IntPtr[nL];
                for (int l = 0; l < nL; l++)
                {
                    var lg = _layers[l];
                    if (!lg.IsGdn) continue;
                    slot.Conv[l] = _ctx.AllocateDevice(Math.Max(lg.ConvStateBytes, (nuint)16));
                    slot.Rec[l] = _ctx.AllocateDevice(Math.Max(lg.RecStateBytes, (nuint)16));
                }
            }

            long liveHeadStride = (long)_maxSeq * headRowBytes;
            long slotHeadStride = (long)slot.KvCapTokens * headRowBytes;
            nuint copyHeadBytes = (nuint)((long)tokenCount * headRowBytes);

            for (int l = 0; l < nL; l++)
            {
                var lg = _layers[l];
                if (lg.IsGdn)
                {
                    if (lg.ConvState != IntPtr.Zero && slot.Conv != null && slot.Conv[l] != IntPtr.Zero)
                        _ctx.Check(_ctx.MemcpyDtoDAsync(slot.Conv[l], lg.ConvState, lg.ConvStateBytes, _stream), "DtoD(save_conv)");
                    if (lg.RecState != IntPtr.Zero && slot.Rec != null && slot.Rec[l] != IntPtr.Zero)
                        _ctx.Check(_ctx.MemcpyDtoDAsync(slot.Rec[l], lg.RecState, lg.RecStateBytes, _stream), "DtoD(save_rec)");
                }
                else if (lg.KCache != IntPtr.Zero && lg.VCache != IntPtr.Zero && slot.KCache != null && slot.VCache != null && slot.KCache[l] != IntPtr.Zero && slot.VCache[l] != IntPtr.Zero)
                {
                    for (int kh = 0; kh < _nKv; kh++)
                    {
                        nint srcOff = (nint)((long)kh * liveHeadStride);
                        nint dstOff = (nint)((long)kh * slotHeadStride);
                        _ctx.Check(_ctx.MemcpyDtoDAsync(slot.KCache[l] + dstOff, lg.KCache + srcOff, copyHeadBytes, _stream), "DtoD(save_k)");
                        _ctx.Check(_ctx.MemcpyDtoDAsync(slot.VCache[l] + dstOff, lg.VCache + srcOff, copyHeadBytes, _stream), "DtoD(save_v)");
                        if (_useQ8Kv && lg.KScale != IntPtr.Zero && lg.VScale != IntPtr.Zero && slot.KScale != null && slot.VScale != null)
                        {
                            nint sSrcOff = (nint)((long)kh * _maxSeq * 2L);
                            nint sDstOff = (nint)((long)kh * slot.KvCapTokens * 2L);
                            nuint sCopyBytes = (nuint)((long)tokenCount * 2L);
                            _ctx.Check(_ctx.MemcpyDtoDAsync(slot.KScale[l] + sDstOff, lg.KScale + sSrcOff, sCopyBytes, _stream), "DtoD(save_ks)");
                            _ctx.Check(_ctx.MemcpyDtoDAsync(slot.VScale[l] + sDstOff, lg.VScale + sSrcOff, sCopyBytes, _stream), "DtoD(save_vs)");
                        }
                    }
                }
            }
            _ctx.StreamSynchronize(_stream);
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

        int nL = _layers.Length;
        long kvElemBytes = _useQ8Kv ? 1L : 2L;
        long headRowBytes = (long)HeadDim * kvElemBytes;
        long liveHeadStride = (long)_maxSeq * headRowBytes;
        long slotHeadStride = (long)slot.KvCapTokens * headRowBytes;
        nuint copyHeadBytes = (nuint)((long)tokenCount * headRowBytes);

        for (int l = 0; l < nL; l++)
        {
            var lg = _layers[l];
            if (lg.IsGdn)
            {
                if (lg.ConvState != IntPtr.Zero && slot.Conv != null && slot.Conv[l] != IntPtr.Zero)
                    _ctx.Check(_ctx.MemcpyDtoDAsync(lg.ConvState, slot.Conv[l], lg.ConvStateBytes, _stream), "DtoD(rest_conv)");
                if (lg.RecState != IntPtr.Zero && slot.Rec != null && slot.Rec[l] != IntPtr.Zero)
                    _ctx.Check(_ctx.MemcpyDtoDAsync(lg.RecState, slot.Rec[l], lg.RecStateBytes, _stream), "DtoD(rest_rec)");
            }
            else if (lg.KCache != IntPtr.Zero && lg.VCache != IntPtr.Zero && slot.KCache != null && slot.VCache != null && slot.KCache[l] != IntPtr.Zero && slot.VCache[l] != IntPtr.Zero)
            {
                for (int kh = 0; kh < _nKv; kh++)
                {
                    nint srcOff = (nint)((long)kh * slotHeadStride);
                    nint dstOff = (nint)((long)kh * liveHeadStride);
                    _ctx.Check(_ctx.MemcpyDtoDAsync(lg.KCache + dstOff, slot.KCache[l] + srcOff, copyHeadBytes, _stream), "DtoD(rest_k)");
                    _ctx.Check(_ctx.MemcpyDtoDAsync(lg.VCache + dstOff, slot.VCache[l] + srcOff, copyHeadBytes, _stream), "DtoD(rest_v)");
                    if (_useQ8Kv && lg.KScale != IntPtr.Zero && lg.VScale != IntPtr.Zero && slot.KScale != null && slot.VScale != null)
                    {
                        nint sSrcOff = (nint)((long)kh * slot.KvCapTokens * 2L);
                        nint sDstOff = (nint)((long)kh * _maxSeq * 2L);
                        nuint sCopyBytes = (nuint)((long)tokenCount * 2L);
                        _ctx.Check(_ctx.MemcpyDtoDAsync(lg.KScale + sDstOff, slot.KScale[l] + sSrcOff, sCopyBytes, _stream), "DtoD(rest_ks)");
                        _ctx.Check(_ctx.MemcpyDtoDAsync(lg.VScale + sDstOff, slot.VScale[l] + sSrcOff, sCopyBytes, _stream), "DtoD(rest_vs)");
                    }
                }
            }
        }
        _ctx.StreamSynchronize(_stream);
        return true;
    }

    public void ReleaseGpuPrefixSlot(int slotId)
    {
        if (!_gpuPrefixSlots.Remove(slotId, out var slot))
            return;
        ReleaseSlotKvBuffers(slot);
        FreePtrArray(slot.Conv);
        FreePtrArray(slot.Rec);
    }

    private void ReleaseSlotKvBuffers(CudaPrefixSlot slot)
    {
        FreePtrArray(slot.KCache);
        FreePtrArray(slot.VCache);
        FreePtrArray(slot.KScale);
        FreePtrArray(slot.VScale);
        slot.KCache = null;
        slot.VCache = null;
        slot.KScale = null;
        slot.VScale = null;
        slot.KvCapTokens = 0;
    }

    private void FreePtrArray(IntPtr[]? arr)
    {
        if (arr == null) return;
        for (int i = 0; i < arr.Length; i++)
        {
            if (arr[i] != IntPtr.Zero)
            {
                _ctx.FreeDevice(arr[i]);
                arr[i] = IntPtr.Zero;
            }
        }
    }

    private void DisposeGpuPrefixSlots()
    {
        if (_gpuPrefixSlots.Count == 0) return;
        foreach (var slot in _gpuPrefixSlots.Values)
        {
            ReleaseSlotKvBuffers(slot);
            FreePtrArray(slot.Conv);
            FreePtrArray(slot.Rec);
        }
        _gpuPrefixSlots.Clear();
    }
}
