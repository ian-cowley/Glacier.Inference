namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.CompilerServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Model;

/// <summary>
/// Snapshot of dynamic per-expert VRAM slab cache telemetry.
/// </summary>
public readonly record struct ExpertSlabCacheStats(
    int TotalSlabs,
    int UsedSlabs,
    long Hits,
    long Misses,
    long Promotions,
    long Evictions)
{
    public long TotalAccesses => Hits + Misses;
    public double HitRatePercent => TotalAccesses > 0 ? (100.0 * Hits) / TotalAccesses : 0.0;
}

internal readonly struct ExpertSlabPointers
{
    public readonly int SlabIndex;
    public readonly IntPtr GatePtr;
    public readonly IntPtr UpPtr;
    public readonly IntPtr DownPtr;
    public readonly IntPtr GateBiasPtr;
    public readonly IntPtr UpBiasPtr;
    public readonly IntPtr DownBiasPtr;

    public ExpertSlabPointers(
        int slabIndex,
        IntPtr gatePtr,
        IntPtr upPtr,
        IntPtr downPtr,
        IntPtr gateBiasPtr,
        IntPtr upBiasPtr,
        IntPtr downBiasPtr)
    {
        SlabIndex = slabIndex;
        GatePtr = gatePtr;
        UpPtr = upPtr;
        DownPtr = downPtr;
        GateBiasPtr = gateBiasPtr;
        UpBiasPtr = upBiasPtr;
        DownBiasPtr = downBiasPtr;
    }
}

/// <summary>
/// Strata-style unified per-expert dynamic LFU+LRU VRAM slab cache for MoE models whose routed experts
/// exceed available GPU VRAM (e.g. Qwen3-Coder-30B-A3B on 8-12 GB GPUs).
/// Keeps hot (layer, expertId) triples across ALL MoE layers resident in fixed-size VRAM slabs,
/// executing hits directly on GPU and routing only cold misses to CPU-SIMD.
/// </summary>
internal sealed unsafe class CudaExpertSlabCache : IDisposable
{
    private const long AlignmentBytes = 256L;
    private const int EvictSampleCount = 64;
    private const long DecayAccessInterval = 8192L;
    private const long FirstLogAccessThreshold = 1024L;
    private const long PeriodicLogInterval = 16384L;

    private readonly GpuContext _gpu;
    private readonly int _layerCount;
    private readonly int _expertCount;
    private readonly int _totalSlabs;
    private readonly long _slabBytes;
    private readonly long _offGate;
    private readonly long _offUp;
    private readonly long _offDown;
    private readonly long _offGateBias;
    private readonly long _offUpBias;
    private readonly long _offDownBias;

    private readonly long[] _gateSliceBytes;
    private readonly long[] _upSliceBytes;
    private readonly long[] _downSliceBytes;
    private readonly long[] _gateBiasBytes;
    private readonly long[] _upBiasBytes;
    private readonly long[] _downBiasBytes;
    private readonly long[] _layerCopyBytes;

    private IntPtr _dPool;
    private IntPtr _hStagingPool;
    private readonly int _stagingSlotCount;
    private int _stagingSlotCursor;

    private readonly int[] _keyToSlab;
    private readonly uint[] _keyFreq;
    private readonly int[] _slabToKey;
    private readonly ulong[] _slabLastUsed;
    private readonly ulong[] _slabPinEpoch;

    private readonly ulong _staleAgeSteps;
    private ulong _currentPinEpoch;
    private ulong _step;
    private int _usedSlabs;
    private int _evictClock;

    private long _hits;
    private long _misses;
    private long _promotions;
    private long _evictions;
    private long _nextLogAccess;
    private bool _disposed;

    public int TotalSlabs => _totalSlabs;
    public int UsedSlabs => _usedSlabs;
    public long SlabBytes => _slabBytes;
    public long TotalPoolBytes => (long)_totalSlabs * _slabBytes;
    public IntPtr GatePoolBase => _dPool + (nint)_offGate;
    public IntPtr UpPoolBase => _dPool + (nint)_offUp;
    public IntPtr DownPoolBase => _dPool + (nint)_offDown;
    public IntPtr GetGateBiasPoolBase(int localLayer) => _gateBiasBytes[localLayer] > 0 ? _dPool + (nint)_offGateBias : IntPtr.Zero;
    public IntPtr GetUpBiasPoolBase(int localLayer) => _upBiasBytes[localLayer] > 0 ? _dPool + (nint)_offUpBias : IntPtr.Zero;
    public IntPtr GetDownBiasPoolBase(int localLayer) => _downBiasBytes[localLayer] > 0 ? _dPool + (nint)_offDownBias : IntPtr.Zero;

    private CudaExpertSlabCache(
        GpuContext gpu,
        int layerCount,
        int expertCount,
        int totalSlabs,
        long slabBytes,
        long offGate,
        long offUp,
        long offDown,
        long offGateBias,
        long offUpBias,
        long offDownBias,
        long[] gateSliceBytes,
        long[] upSliceBytes,
        long[] downSliceBytes,
        long[] gateBiasBytes,
        long[] upBiasBytes,
        long[] downBiasBytes,
        long[] layerCopyBytes,
        IntPtr dPool,
        IntPtr hStagingPool,
        int stagingSlotCount)
    {
        _gpu = gpu;
        _layerCount = layerCount;
        _expertCount = expertCount;
        _totalSlabs = totalSlabs;
        _slabBytes = slabBytes;
        _offGate = offGate;
        _offUp = offUp;
        _offDown = offDown;
        _offGateBias = offGateBias;
        _offUpBias = offUpBias;
        _offDownBias = offDownBias;

        _gateSliceBytes = gateSliceBytes;
        _upSliceBytes = upSliceBytes;
        _downSliceBytes = downSliceBytes;
        _gateBiasBytes = gateBiasBytes;
        _upBiasBytes = upBiasBytes;
        _downBiasBytes = downBiasBytes;
        _layerCopyBytes = layerCopyBytes;

        _dPool = dPool;
        _hStagingPool = hStagingPool;
        _stagingSlotCount = stagingSlotCount;

        int totalKeys = checked(layerCount * expertCount);
        _keyToSlab = new int[totalKeys];
        Array.Fill(_keyToSlab, -1);
        _keyFreq = new uint[totalKeys];
        _slabToKey = new int[totalSlabs];
        Array.Fill(_slabToKey, -1);
        _slabLastUsed = new ulong[totalSlabs];
        _slabPinEpoch = new ulong[totalSlabs];

        _staleAgeSteps = (ulong)Math.Max(16, totalSlabs * 2);
        _nextLogAccess = FirstLogAccessThreshold;
    }

    public static CudaExpertSlabCache? TryCreate(
        GpuContext gpu,
        ModelWeights weights,
        int startLayer,
        int layerCount,
        ulong usableBudgetBytes,
        int explicitSlabCount = 0)
    {
        int dim = weights.EmbeddingLength;
        int expFfn = weights.ExpertFeedForwardLength;
        int experts = weights.ExpertCount;
        int topK = Math.Max(1, weights.ExpertUsedCount);
        if (experts <= 0 || expFfn <= 0 || layerCount <= 0)
            return null;

        var gateSlice = new long[layerCount];
        var upSlice = new long[layerCount];
        var downSlice = new long[layerCount];
        var gateBias = new long[layerCount];
        var upBias = new long[layerCount];
        var downBias = new long[layerCount];

        long maxGate = 0, maxUp = 0, maxDown = 0;
        long maxGateBias = 0, maxUpBias = 0, maxDownBias = 0;
        int moeLayerCount = 0;

        for (int l = 0; l < layerCount; l++)
        {
            var src = weights.Layers[startLayer + l];
            if (!src.IsMoe) continue;
            if (src.FfnGateExpsWeight == null || src.FfnUpExpsWeight == null || src.FfnDownExpsWeight == null)
                return null;

            moeLayerCount++;
            long gs = (long)expFfn * GgufTypes.GetRowBytes(src.FfnGateExpsType, dim);
            long us = (long)expFfn * GgufTypes.GetRowBytes(src.FfnUpExpsType, dim);
            long ds = (long)dim * GgufTypes.GetRowBytes(src.FfnDownExpsType, expFfn);
            long gbs = src.FfnGateExpsBias != null ? (long)expFfn * sizeof(float) : 0L;
            long ubs = src.FfnUpExpsBias != null ? (long)expFfn * sizeof(float) : 0L;
            long dbs = src.FfnDownExpsBias != null ? (long)dim * sizeof(float) : 0L;

            gateSlice[l] = gs;
            upSlice[l] = us;
            downSlice[l] = ds;
            gateBias[l] = gbs;
            upBias[l] = ubs;
            downBias[l] = dbs;

            if (gs > maxGate) maxGate = gs;
            if (us > maxUp) maxUp = us;
            if (ds > maxDown) maxDown = ds;
            if (gbs > maxGateBias) maxGateBias = gbs;
            if (ubs > maxUpBias) maxUpBias = ubs;
            if (dbs > maxDownBias) maxDownBias = dbs;
        }

        if (moeLayerCount == 0)
            return null;

        long offGate = 0L;
        long offUp = Align256(maxGate);
        long offDown = offUp + Align256(maxUp);
        long offGateBias = offDown + Align256(maxDown);
        long offUpBias = offGateBias + Align256(maxGateBias);
        long offDownBias = offUpBias + Align256(maxUpBias);
        long slabBytes = offDownBias + Align256(maxDownBias);
        if (slabBytes <= 0)
            return null;

        var layerCopyBytes = new long[layerCount];
        for (int l = 0; l < layerCount; l++)
        {
            if (gateSlice[l] == 0) continue;
            long end = offDown + downSlice[l];
            if (gateBias[l] > 0) end = Math.Max(end, offGateBias + gateBias[l]);
            if (upBias[l] > 0) end = Math.Max(end, offUpBias + upBias[l]);
            if (downBias[l] > 0) end = Math.Max(end, offDownBias + downBias[l]);
            layerCopyBytes[l] = end;
        }

        long maxPossibleSlabs = (long)moeLayerCount * experts;
        int minViableSlabs = Math.Max(topK + 1, 2);
        int targetSlabs;
        if (explicitSlabCount > 0)
        {
            targetSlabs = (int)Math.Min(maxPossibleSlabs, explicitSlabCount);
        }
        else
        {
            // Keep a modest 32 MiB cushion inside usableBudget to prevent WDDM spillover
            ulong poolBudget = usableBudgetBytes > 32UL * 1024 * 1024
                ? usableBudgetBytes - 32UL * 1024 * 1024
                : usableBudgetBytes;
            long fitSlabs = (long)(poolBudget / (ulong)slabBytes);
            targetSlabs = (int)Math.Min(maxPossibleSlabs, Math.Max(0L, fitSlabs));
        }

        if (targetSlabs < minViableSlabs)
            return null;

        // Allocate single contiguous device slab pool with graceful step-down if VRAM is slightly fragmented
        IntPtr dPool = IntPtr.Zero;
        int allocatedSlabs = targetSlabs;
        while (allocatedSlabs >= minViableSlabs)
        {
            nuint allocBytes = checked((nuint)((long)allocatedSlabs * slabBytes));
            int err = CuDriver.MemAlloc(out dPool, allocBytes);
            if (err == 0 && dPool != IntPtr.Zero)
                break;

            dPool = IntPtr.Zero;
            if (explicitSlabCount > 0)
                return null;

            int next = (int)(allocatedSlabs * 0.94);
            if (next >= allocatedSlabs) next = allocatedSlabs - 1;
            allocatedSlabs = next;
        }

        if (dPool == IntPtr.Zero)
            return null;

        // Allocate pinned host staging ring so multiple misses in the same layer pipeline asynchronously
        int stagingSlots = Math.Clamp(topK, 1, 8);
        IntPtr hStaging = IntPtr.Zero;
        while (stagingSlots >= 1)
        {
            nuint stageBytes = checked((nuint)((long)stagingSlots * slabBytes));
            int err = CuDriver.MemHostAlloc(out hStaging, stageBytes, 0);
            if (err == 0 && hStaging != IntPtr.Zero)
                break;
            hStaging = IntPtr.Zero;
            stagingSlots = stagingSlots > 1 ? 1 : 0;
        }

        if (hStaging == IntPtr.Zero)
        {
            gpu.FreeDevice(dPool);
            return null;
        }

        double poolMiB = (double)((long)allocatedSlabs * slabBytes) / (1024.0 * 1024.0);
        double slabMiB = (double)slabBytes / (1024.0 * 1024.0);
        double coveragePct = (100.0 * allocatedSlabs) / maxPossibleSlabs;
        GlacierDiagnostics.LogInformation(
            $"[CUDA ExpertSlabCache] Initialized unified LFU+LRU pool: {allocatedSlabs}/{maxPossibleSlabs} expert slabs ({coveragePct:F1}% capacity, {slabMiB:F2} MiB/slab, {poolMiB:F0} MiB VRAM, {stagingSlots} pinned staging slots).");

        return new CudaExpertSlabCache(
            gpu,
            layerCount,
            experts,
            allocatedSlabs,
            slabBytes,
            offGate,
            offUp,
            offDown,
            offGateBias,
            offUpBias,
            offDownBias,
            gateSlice,
            upSlice,
            downSlice,
            gateBias,
            upBias,
            downBias,
            layerCopyBytes,
            dPool,
            hStaging,
            stagingSlots);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void BeginLayerPinEpoch()
    {
        _currentPinEpoch++;
        if (_currentPinEpoch == 0)
        {
            Array.Clear(_slabPinEpoch);
            _currentPinEpoch = 1;
        }
        _stagingSlotCursor = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool TryGetHit(int localLayer, int expertId, out ExpertSlabPointers ptrs)
    {
        int key = localLayer * _expertCount + expertId;
        int slab = _keyToSlab[key];
        if (slab < 0)
        {
            ptrs = default;
            return false;
        }

        _hits++;
        _step++;
        _keyFreq[key]++;
        _slabLastUsed[slab] = _step;
        _slabPinEpoch[slab] = _currentPinEpoch;
        MaybeDecayAndLog();

        ptrs = GetSlabPointers(localLayer, slab);
        return true;
    }

    /// <summary>
    /// Handles a cache miss for <c>(localLayer, expertId)</c>.
    /// Immediately promotes when free slabs exist; once full, promotes warm misses into the coldest
    /// unpinned LFU+LRU victim slab when <paramref name="allowEviction"/> is true.
    /// Caller must ensure any prior GPU work reading an evictable slab has already completed
    /// (satisfied automatically on single-token decode after router sync).
    /// </summary>
    public bool TryPromoteMiss(
        int localLayer,
        int expertId,
        LayerWeights hostLayer,
        bool allowEviction,
        int accessWeight,
        IntPtr stream,
        out ExpertSlabPointers ptrs)
    {
        int key = localLayer * _expertCount + expertId;
        _misses++;
        _step++;
        _keyFreq[key] += (uint)Math.Max(1, accessWeight);
        MaybeDecayAndLog();

        int targetSlab = -1;
        if (_usedSlabs < _totalSlabs)
        {
            targetSlab = _usedSlabs++;
        }
        else if (allowEviction)
        {
            int victim = SelectColdestUnpinnedSlab();
            if (victim >= 0)
            {
                int victimKey = _slabToKey[victim];
                uint victimFreq = victimKey >= 0 ? _keyFreq[victimKey] : 0u;
                ulong victimAge = _step - _slabLastUsed[victim];
                uint candidateFreq = _keyFreq[key];

                // Thrash-proof admission: reject one-shot cold noise unless the victim is genuinely stale
                if (candidateFreq >= 2u && (candidateFreq >= victimFreq || victimAge > _staleAgeSteps))
                {
                    if (victimKey >= 0)
                    {
                        _keyToSlab[victimKey] = -1;
                    }
                    _evictions++;
                    targetSlab = victim;
                }
            }
        }

        if (targetSlab < 0)
        {
            ptrs = default;
            return false;
        }

        UploadExpertToSlab(localLayer, expertId, targetSlab, hostLayer, stream);

        _keyToSlab[key] = targetSlab;
        _slabToKey[targetSlab] = key;
        _slabLastUsed[targetSlab] = _step;
        _slabPinEpoch[targetSlab] = _currentPinEpoch;
        _promotions++;

        ptrs = GetSlabPointers(localLayer, targetSlab);
        return true;
    }

    public ExpertSlabCacheStats GetStats() =>
        new(_totalSlabs, _usedSlabs, _hits, _misses, _promotions, _evictions);

    private int SelectColdestUnpinnedSlab()
    {
        int sampleCount = Math.Min(_totalSlabs, EvictSampleCount);
        int bestSlab = -1;
        uint bestFreq = uint.MaxValue;
        ulong bestLastUsed = ulong.MaxValue;

        int cursor = _evictClock;
        for (int i = 0; i < sampleCount; i++)
        {
            int s = cursor;
            cursor++;
            if (cursor >= _totalSlabs) cursor = 0;

            if (_slabPinEpoch[s] == _currentPinEpoch)
                continue;

            int ownerKey = _slabToKey[s];
            uint freq = ownerKey >= 0 ? _keyFreq[ownerKey] : 0u;
            ulong lastUsed = _slabLastUsed[s];

            if (bestSlab < 0 || freq < bestFreq || (freq == bestFreq && lastUsed < bestLastUsed))
            {
                bestSlab = s;
                bestFreq = freq;
                bestLastUsed = lastUsed;
                if (freq == 0u)
                    break;
            }
        }

        _evictClock = cursor;
        return bestSlab;
    }

    private void UploadExpertToSlab(
        int localLayer,
        int expertId,
        int slabIndex,
        LayerWeights hostLayer,
        IntPtr stream)
    {
        if (_stagingSlotCursor >= _stagingSlotCount)
        {
            // Wrap staging ring safely when a single layer promotes more than _stagingSlotCount experts (e.g. warmup prefill)
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "StreamSynchronize(slabStagingWrap)");
            _stagingSlotCursor = 0;
        }

        int slot = _stagingSlotCursor++;
        byte* stagingBase = (byte*)_hStagingPool + (nint)((long)slot * _slabBytes);

        long gBytes = _gateSliceBytes[localLayer];
        long uBytes = _upSliceBytes[localLayer];
        long dBytes = _downSliceBytes[localLayer];
        long gbBytes = _gateBiasBytes[localLayer];
        long ubBytes = _upBiasBytes[localLayer];
        long dbBytes = _downBiasBytes[localLayer];

        Buffer.MemoryCopy(hostLayer.FfnGateExpsWeight + (long)expertId * gBytes, stagingBase + _offGate, gBytes, gBytes);
        Buffer.MemoryCopy(hostLayer.FfnUpExpsWeight + (long)expertId * uBytes, stagingBase + _offUp, uBytes, uBytes);
        Buffer.MemoryCopy(hostLayer.FfnDownExpsWeight + (long)expertId * dBytes, stagingBase + _offDown, dBytes, dBytes);

        if (gbBytes > 0 && hostLayer.FfnGateExpsBias != null)
        {
            Buffer.MemoryCopy((byte*)hostLayer.FfnGateExpsBias + (long)expertId * gbBytes, stagingBase + _offGateBias, gbBytes, gbBytes);
        }
        if (ubBytes > 0 && hostLayer.FfnUpExpsBias != null)
        {
            Buffer.MemoryCopy((byte*)hostLayer.FfnUpExpsBias + (long)expertId * ubBytes, stagingBase + _offUpBias, ubBytes, ubBytes);
        }
        if (dbBytes > 0 && hostLayer.FfnDownExpsBias != null)
        {
            Buffer.MemoryCopy((byte*)hostLayer.FfnDownExpsBias + (long)expertId * dbBytes, stagingBase + _offDownBias, dbBytes, dbBytes);
        }

        IntPtr dSlabBase = _dPool + (nint)((long)slabIndex * _slabBytes);
        nuint copyBytes = (nuint)_layerCopyBytes[localLayer];
        CuDriver.Check(CuDriver.MemcpyHtoDAsync(dSlabBase, (IntPtr)stagingBase, copyBytes, stream), "MemcpyHtoDAsync(expertSlab)");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private ExpertSlabPointers GetSlabPointers(int localLayer, int slabIndex)
    {
        IntPtr basePtr = _dPool + (nint)((long)slabIndex * _slabBytes);
        return new ExpertSlabPointers(
            slabIndex: slabIndex,
            gatePtr: basePtr + (nint)_offGate,
            upPtr: basePtr + (nint)_offUp,
            downPtr: basePtr + (nint)_offDown,
            gateBiasPtr: _gateBiasBytes[localLayer] > 0 ? basePtr + (nint)_offGateBias : IntPtr.Zero,
            upBiasPtr: _upBiasBytes[localLayer] > 0 ? basePtr + (nint)_offUpBias : IntPtr.Zero,
            downBiasPtr: _downBiasBytes[localLayer] > 0 ? basePtr + (nint)_offDownBias : IntPtr.Zero);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void MaybeDecayAndLog()
    {
        long total = _hits + _misses;
        if ((total & (DecayAccessInterval - 1)) == 0)
        {
            for (int i = 0; i < _keyFreq.Length; i++)
            {
                _keyFreq[i] >>= 1;
            }
        }

        if (total >= _nextLogAccess)
        {
            _nextLogAccess = total + PeriodicLogInterval;
            double hitPct = (100.0 * _hits) / total;
            GlacierDiagnostics.LogInformation(
                $"[CUDA ExpertSlabCache] hits={_hits}/{total} ({hitPct:F1}%), slabs={_usedSlabs}/{_totalSlabs}, promotions={_promotions}, evictions={_evictions}.");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long Align256(long bytes) =>
        bytes <= 0 ? 0L : ((bytes + AlignmentBytes - 1) & ~(AlignmentBytes - 1));

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        long total = _hits + _misses;
        if (total > 0)
        {
            double hitPct = (100.0 * _hits) / total;
            GlacierDiagnostics.LogInformation(
                $"[CUDA ExpertSlabCache] Final session telemetry: hits={_hits}/{total} ({hitPct:F1}%), slabs={_usedSlabs}/{_totalSlabs}, promotions={_promotions}, evictions={_evictions}.");
        }

        if (_dPool != IntPtr.Zero && _gpu.Handle != IntPtr.Zero)
        {
            _gpu.FreeDevice(_dPool);
            _dPool = IntPtr.Zero;
        }

        if (_hStagingPool != IntPtr.Zero)
        {
            CuDriver.MemFreeHost(_hStagingPool);
            _hStagingPool = IntPtr.Zero;
        }
    }
}
