#if !ANDROID
namespace Glacier.Inference.Gpu.D3D12;

using System;
using System.Collections.Generic;
using Glacier.Inference.Memory;
using Vortice.Direct3D12;

/// <summary>
/// Shared multi-slot device-to-device Direct3D 12 prefix cache using <c>CopyBufferRegion</c>
/// for head-major <c>[nKv][maxSeq][headRowBytes]</c> KV buffers and optional GDN conv/SSM states.
/// </summary>
internal sealed class D3D12PrefixSlotCache : IGpuPrefixCacheCapable, IDisposable
{
    private const int GpuPrefixSlotCount = 4;

    private sealed class D3D12Slot
    {
        public int TokenCount;
        public int KvCapTokens;
        public ID3D12Resource?[]? KCache;
        public ID3D12Resource?[]? VCache;
        public ID3D12Resource?[]? Conv;
        public ID3D12Resource?[]? Ssm;
    }

    private readonly D3D12Context _ctx;
    private readonly int _maxSeq;
    private readonly int _headsKv;
    private readonly long _headRowBytes;
    private readonly ID3D12Resource?[] _liveK;
    private readonly ID3D12Resource?[] _liveV;
    private readonly ID3D12Resource?[]? _liveConv;
    private readonly ID3D12Resource?[]? _liveSsm;
    private readonly Dictionary<int, D3D12Slot> _slots = new();
    private bool _disposed;

    public D3D12PrefixSlotCache(
        D3D12Context ctx,
        int maxSeq,
        int headsKv,
        int headDim,
        KvCachePrecision kvPrecision,
        ID3D12Resource?[] liveK,
        ID3D12Resource?[] liveV,
        ID3D12Resource?[]? liveConv = null,
        ID3D12Resource?[]? liveSsm = null)
    {
        _ctx = ctx;
        _maxSeq = maxSeq;
        _headsKv = headsKv;
        _headRowBytes = ComputeHeadRowBytes(headDim, kvPrecision);
        _liveK = liveK;
        _liveV = liveV;
        _liveConv = liveConv;
        _liveSsm = liveSsm;
    }

    internal static long ComputeHeadRowBytes(int headDim, KvCachePrecision precision)
    {
        if (precision == KvCachePrecision.Q4_0)
        {
            long nb = (headDim + 31L) / 32L;
            long numPairs = (nb + 1L) / 2L;
            return (nb * 4L + numPairs) * sizeof(uint);
        }
        if (precision == KvCachePrecision.Fp16)
        {
            return (((headDim + 1L) / 2L) * 2L) * sizeof(short);
        }
        return (long)headDim * sizeof(float);
    }

    public int MaxGpuPrefixSlots => _disposed || _liveK.Length == 0 ? 0 : GpuPrefixSlotCount;

    public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount)
    {
        if (_disposed || _liveK.Length == 0 || slotId < 0 || slotId >= GpuPrefixSlotCount || tokenCount <= 0 || tokenCount > _maxSeq)
            return false;

        if (!_slots.TryGetValue(slotId, out var slot))
        {
            slot = new D3D12Slot();
            _slots[slotId] = slot;
        }

        try
        {
            _ctx.Synchronize();
            int nL = _liveK.Length;
            int neededToks = Math.Max(64, ((tokenCount + 63) / 64) * 64);
            if (slot.KCache == null || slot.KvCapTokens < tokenCount)
            {
                ReleaseSlotKvBuffers(slot);
                slot.KCache = new ID3D12Resource?[nL];
                slot.VCache = new ID3D12Resource?[nL];
                ulong slotLayerBytes = (ulong)((long)_headsKv * neededToks * _headRowBytes);
                for (int l = 0; l < nL; l++)
                {
                    if (_liveK[l] == null || _liveV[l] == null) continue;
                    slot.KCache[l] = _ctx.CreateDeviceBuffer(slotLayerBytes, ResourceFlags.None);
                    slot.VCache[l] = _ctx.CreateDeviceBuffer(slotLayerBytes, ResourceFlags.None);
                }
                slot.KvCapTokens = neededToks;
            }

            if (slot.Conv == null && _liveConv != null && _liveSsm != null)
            {
                slot.Conv = new ID3D12Resource?[nL];
                slot.Ssm = new ID3D12Resource?[nL];
                for (int l = 0; l < nL; l++)
                {
                    if (_liveConv[l] != null) slot.Conv[l] = _ctx.CreateDeviceBuffer(_liveConv[l]!.Description.Width, ResourceFlags.None);
                    if (_liveSsm[l] != null) slot.Ssm[l] = _ctx.CreateDeviceBuffer(_liveSsm[l]!.Description.Width, ResourceFlags.None);
                }
            }

            _ctx.BeginCommands();
            var cmd = _ctx.CommandList;
            ulong liveHeadStride = (ulong)_maxSeq * (ulong)_headRowBytes;
            ulong slotHeadStride = (ulong)slot.KvCapTokens * (ulong)_headRowBytes;
            ulong copyHeadBytes = (ulong)tokenCount * (ulong)_headRowBytes;

            for (int l = 0; l < nL; l++)
            {
                if (_liveK[l] != null && _liveV[l] != null && slot.KCache![l] != null && slot.VCache![l] != null)
                {
                    var lk = _liveK[l]!;
                    var lv = _liveV[l]!;
                    var sk = slot.KCache[l]!;
                    var sv = slot.VCache[l]!;
                    cmd.ResourceBarrierTransition(lk, ResourceStates.Common, ResourceStates.CopySource);
                    cmd.ResourceBarrierTransition(lv, ResourceStates.Common, ResourceStates.CopySource);
                    cmd.ResourceBarrierTransition(sk, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.ResourceBarrierTransition(sv, ResourceStates.Common, ResourceStates.CopyDest);
                    for (int kh = 0; kh < _headsKv; kh++)
                    {
                        ulong srcOff = (ulong)kh * liveHeadStride;
                        ulong dstOff = (ulong)kh * slotHeadStride;
                        cmd.CopyBufferRegion(sk, dstOff, lk, srcOff, copyHeadBytes);
                        cmd.CopyBufferRegion(sv, dstOff, lv, srcOff, copyHeadBytes);
                    }
                    cmd.ResourceBarrierTransition(lk, ResourceStates.CopySource, ResourceStates.Common);
                    cmd.ResourceBarrierTransition(lv, ResourceStates.CopySource, ResourceStates.Common);
                    cmd.ResourceBarrierTransition(sk, ResourceStates.CopyDest, ResourceStates.Common);
                    cmd.ResourceBarrierTransition(sv, ResourceStates.CopyDest, ResourceStates.Common);
                }
                if (_liveConv?[l] != null && slot.Conv?[l] != null)
                    CopyFull(cmd, _liveConv[l]!, slot.Conv[l]!);
                if (_liveSsm?[l] != null && slot.Ssm?[l] != null)
                    CopyFull(cmd, _liveSsm[l]!, slot.Ssm[l]!);
            }

            _ctx.EndCommandsAndExecute();
            _ctx.Synchronize();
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

        _ctx.Synchronize();
        _ctx.BeginCommands();
        var cmd = _ctx.CommandList;
        ulong liveHeadStride = (ulong)_maxSeq * (ulong)_headRowBytes;
        ulong slotHeadStride = (ulong)slot.KvCapTokens * (ulong)_headRowBytes;
        ulong copyHeadBytes = (ulong)tokenCount * (ulong)_headRowBytes;

        for (int l = 0; l < _liveK.Length; l++)
        {
            if (_liveK[l] != null && _liveV[l] != null && slot.KCache[l] != null && slot.VCache[l] != null)
            {
                var lk = _liveK[l]!;
                var lv = _liveV[l]!;
                var sk = slot.KCache[l]!;
                var sv = slot.VCache[l]!;
                cmd.ResourceBarrierTransition(sk, ResourceStates.Common, ResourceStates.CopySource);
                cmd.ResourceBarrierTransition(sv, ResourceStates.Common, ResourceStates.CopySource);
                cmd.ResourceBarrierTransition(lk, ResourceStates.Common, ResourceStates.CopyDest);
                cmd.ResourceBarrierTransition(lv, ResourceStates.Common, ResourceStates.CopyDest);
                for (int kh = 0; kh < _headsKv; kh++)
                {
                    ulong srcOff = (ulong)kh * slotHeadStride;
                    ulong dstOff = (ulong)kh * liveHeadStride;
                    cmd.CopyBufferRegion(lk, dstOff, sk, srcOff, copyHeadBytes);
                    cmd.CopyBufferRegion(lv, dstOff, sv, srcOff, copyHeadBytes);
                }
                cmd.ResourceBarrierTransition(sk, ResourceStates.CopySource, ResourceStates.Common);
                cmd.ResourceBarrierTransition(sv, ResourceStates.CopySource, ResourceStates.Common);
                cmd.ResourceBarrierTransition(lk, ResourceStates.CopyDest, ResourceStates.Common);
                cmd.ResourceBarrierTransition(lv, ResourceStates.CopyDest, ResourceStates.Common);
            }
            if (_liveConv?[l] != null && slot.Conv?[l] != null)
                CopyFull(cmd, slot.Conv[l]!, _liveConv[l]!);
            if (_liveSsm?[l] != null && slot.Ssm?[l] != null)
                CopyFull(cmd, slot.Ssm[l]!, _liveSsm[l]!);
        }

        _ctx.EndCommandsAndExecute();
        _ctx.Synchronize();
        return true;
    }

    private static void CopyFull(ID3D12GraphicsCommandList cmd, ID3D12Resource src, ID3D12Resource dst)
    {
        cmd.ResourceBarrierTransition(src, ResourceStates.Common, ResourceStates.CopySource);
        cmd.ResourceBarrierTransition(dst, ResourceStates.Common, ResourceStates.CopyDest);
        cmd.CopyBufferRegion(dst, 0, src, 0, src.Description.Width);
        cmd.ResourceBarrierTransition(src, ResourceStates.CopySource, ResourceStates.Common);
        cmd.ResourceBarrierTransition(dst, ResourceStates.CopyDest, ResourceStates.Common);
    }

    public void ReleaseGpuPrefixSlot(int slotId)
    {
        if (_slots.Remove(slotId, out var slot))
        {
            ReleaseSlotKvBuffers(slot);
            ReleaseSlotArray(slot.Conv); slot.Conv = null;
            ReleaseSlotArray(slot.Ssm); slot.Ssm = null;
        }
    }

    private static void ReleaseSlotKvBuffers(D3D12Slot slot)
    {
        ReleaseSlotArray(slot.KCache); slot.KCache = null;
        ReleaseSlotArray(slot.VCache); slot.VCache = null;
        slot.KvCapTokens = 0;
        slot.TokenCount = 0;
    }

    private static void ReleaseSlotArray(ID3D12Resource?[]? arr)
    {
        if (arr == null) return;
        for (int i = 0; i < arr.Length; i++) { arr[i]?.Dispose(); arr[i] = null; }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var slot in _slots.Values)
        {
            ReleaseSlotKvBuffers(slot);
            ReleaseSlotArray(slot.Conv);
            ReleaseSlotArray(slot.Ssm);
        }
        _slots.Clear();
    }
}
#endif
