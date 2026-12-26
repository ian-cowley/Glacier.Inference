namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.CompilerServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Model;

/// <summary>
/// Quantization payload format stored inside a dynamic <see cref="CudaExpertSlabCache"/> VRAM slab.
/// </summary>
public enum ExpertSlabQuantTag : byte
{
    /// <summary>Native GGUF quantized expert weight slices (<c>Q4_K</c>, <c>Q8_0</c>, <c>MXFP4</c>, etc.).</summary>
    NativeGguf = 0,

    /// <summary>Frozen <c>#304</c> <c>STRIXE2</c> SoA <c>HTQ2</c> (<c>2.25 bpw</c>) cold-expert payload.</summary>
    Strixe2Htq2 = 1
}

/// <summary>
/// Snapshot of dynamic per-expert VRAM slab cache telemetry (including Fate cross-layer prefetch recall
/// and mixed-bit <c>STRIXE2</c> <c>HTQ2</c> cold-expert slab activity).
/// </summary>
public readonly record struct ExpertSlabCacheStats(
    int TotalSlabs,
    int UsedSlabs,
    long Hits,
    long Misses,
    long Promotions,
    long Evictions,
    long FatePrefetchesIssued = 0,
    long FatePrefetchHits = 0,
    long FateRouterEvals = 0,
    long FateRouterHits = 0,
    int Strixe2ColdLayersRegistered = 0,
    long Strixe2Htq2SlabHits = 0)
{
    public long TotalAccesses => Hits + Misses;
    public double HitRatePercent => TotalAccesses > 0 ? (100.0 * Hits) / TotalAccesses : 0.0;
    public double FateRecallPercent => FateRouterEvals > 0 ? (100.0 * FateRouterHits) / FateRouterEvals : 0.0;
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
    public readonly ExpertSlabQuantTag QuantTag;
    public readonly IntPtr GateScalesPtr;
    public readonly IntPtr UpScalesPtr;
    public readonly IntPtr DownScalesPtr;

    public ExpertSlabPointers(
        int slabIndex,
        IntPtr gatePtr,
        IntPtr upPtr,
        IntPtr downPtr,
        IntPtr gateBiasPtr,
        IntPtr upBiasPtr,
        IntPtr downBiasPtr,
        ExpertSlabQuantTag quantTag = ExpertSlabQuantTag.NativeGguf,
        IntPtr gateScalesPtr = default,
        IntPtr upScalesPtr = default,
        IntPtr downScalesPtr = default)
    {
        SlabIndex = slabIndex;
        GatePtr = gatePtr;
        UpPtr = upPtr;
        DownPtr = downPtr;
        GateBiasPtr = gateBiasPtr;
        UpBiasPtr = upBiasPtr;
        DownBiasPtr = downBiasPtr;
        QuantTag = quantTag;
        GateScalesPtr = gateScalesPtr;
        UpScalesPtr = upScalesPtr;
        DownScalesPtr = downScalesPtr;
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
    private const long DecayAccessInterval = 65536L;
    private const int MaxEvictionsPerLayer = 1;
    private const int MaxFatePrefetchesPerLayer = 2;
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
    private IntPtr _copyStream;
    private IntPtr _eventCopyDone;
    private readonly int _stagingSlotCount;
    private int _stagingSlotCursor;

    private readonly int[] _keyToSlab;
    private readonly uint[] _keyFreq;
    private readonly int[] _slabToKey;
    private readonly ulong[] _slabLastUsed;
    private readonly ulong[] _slabPinEpoch;
    private readonly ulong[] _slabInFlightToken;
    private readonly bool[] _slabIsFatePrefetched;
    private readonly ExpertSlabQuantTag[] _slabQuantTag;
    private readonly Strixe2Container?[] _strixe2Layers;
    private readonly int[] _lastFatePredicted;
    private readonly int[] _lastFateCount;
    private readonly int _topK;
    private int _strixe2ColdLayersRegistered;
    private long _strixe2Htq2SlabHits;

    private readonly ulong _staleAgeSteps;
    private ulong _currentPinEpoch;
    private ulong _tokenEpoch = 1;
    private bool _hasPendingAsyncUploads;
    private int _layerEvictions;
    private int _fatePrefetchesThisLayer;
    private ulong _step;
    private int _usedSlabs;
    private int _evictClock;

    private long _hits;
    private long _misses;
    private long _promotions;
    private long _evictions;
    private long _fatePrefetchesIssued;
    private long _fatePrefetchHits;
    private long _fateRouterEvals;
    private long _fateRouterHits;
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
        IntPtr copyStream,
        IntPtr eventCopyDone,
        int stagingSlotCount,
        int topK)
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
        _copyStream = copyStream;
        _eventCopyDone = eventCopyDone;
        _stagingSlotCount = stagingSlotCount;
        _topK = Math.Max(1, topK);

        int totalKeys = checked(layerCount * expertCount);
        _keyToSlab = new int[totalKeys];
        Array.Fill(_keyToSlab, -1);
        _keyFreq = new uint[totalKeys];
        _slabToKey = new int[totalSlabs];
        Array.Fill(_slabToKey, -1);
        _slabLastUsed = new ulong[totalSlabs];
        _slabPinEpoch = new ulong[totalSlabs];
        _slabInFlightToken = new ulong[totalSlabs];
        _slabIsFatePrefetched = new bool[totalSlabs];
        _slabQuantTag = new ExpertSlabQuantTag[totalSlabs];
        _strixe2Layers = new Strixe2Container?[layerCount];
        _lastFatePredicted = new int[checked(layerCount * _topK)];
        _lastFateCount = new int[layerCount];

        _staleAgeSteps = (ulong)Math.Max(64, totalSlabs * 4);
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

        // Allocate pinned host staging ring + dedicated async H2D copy stream so promotions overlap GPU compute
        int stagingSlots = Math.Clamp(topK * 2, 4, 16);
        IntPtr hStaging = IntPtr.Zero;
        while (stagingSlots >= 1)
        {
            nuint stageBytes = checked((nuint)((long)stagingSlots * slabBytes));
            int err = CuDriver.MemHostAlloc(out hStaging, stageBytes, 0);
            if (err == 0 && hStaging != IntPtr.Zero)
                break;
            hStaging = IntPtr.Zero;
            stagingSlots = stagingSlots > 2 ? stagingSlots / 2 : (stagingSlots == 2 ? 1 : 0);
        }

        if (hStaging == IntPtr.Zero)
        {
            gpu.FreeDevice(dPool);
            return null;
        }

        IntPtr copyStream = IntPtr.Zero;
        IntPtr eventCopyDone = IntPtr.Zero;
        // CU_STREAM_NON_BLOCKING = 1u, CU_EVENT_DISABLE_TIMING = 2u
        if (CuDriver.StreamCreate(out copyStream, 1u) != 0
            || CuDriver.EventCreate(out eventCopyDone, 2u) != 0)
        {
            if (eventCopyDone != IntPtr.Zero) CuDriver.EventDestroy(eventCopyDone);
            if (copyStream != IntPtr.Zero) CuDriver.StreamDestroy(copyStream);
            CuDriver.MemFreeHost(hStaging);
            gpu.FreeDevice(dPool);
            return null;
        }

        double poolMiB = (double)((long)allocatedSlabs * slabBytes) / (1024.0 * 1024.0);
        double slabMiB = (double)slabBytes / (1024.0 * 1024.0);
        double coveragePct = (100.0 * allocatedSlabs) / maxPossibleSlabs;
        GlacierDiagnostics.LogInformation(
            $"[CUDA ExpertSlabCache] Initialized unified LFU+LRU pool: {allocatedSlabs}/{maxPossibleSlabs} expert slabs ({coveragePct:F1}% capacity, {slabMiB:F2} MiB/slab, {poolMiB:F0} MiB VRAM, {stagingSlots} async staging slots).");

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
            copyStream,
            eventCopyDone,
            stagingSlots,
            topK);
    }

    /// <summary>
    /// Synchronizes any prior token's asynchronous H2D slab promotions onto <paramref name="computeStream"/>
    /// via a GPU-side event wait (zero CPU stall!) and advances the token epoch.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void BeginTokenEpoch(IntPtr computeStream)
    {
        if (_hasPendingAsyncUploads)
        {
            CuDriver.Check(CuDriver.EventRecord(_eventCopyDone, _copyStream), "EventRecord(slabCopyDone)");
            CuDriver.Check(CuDriver.StreamWaitEvent(computeStream, _eventCopyDone, 0), "StreamWaitEvent(slabCopyDone)");
            _hasPendingAsyncUploads = false;
        }
        _tokenEpoch++;
        if (_tokenEpoch == 0)
        {
            Array.Clear(_slabInFlightToken);
            _tokenEpoch = 1;
        }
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
        _layerEvictions = 0;
        _fatePrefetchesThisLayer = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void RecordFatePredictions(int targetLocalLayer, int* predictedIndices, int count)
    {
        if ((uint)targetLocalLayer >= (uint)_layerCount || count <= 0) return;
        int n = Math.Min(count, _topK);
        int baseOff = targetLocalLayer * _topK;
        for (int i = 0; i < n; i++)
            _lastFatePredicted[baseOff + i] = predictedIndices[i];
        _lastFateCount[targetLocalLayer] = n;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void RecordActualExpertsForFateRecall(int localLayer, int* actualIndices, int count)
    {
        if ((uint)localLayer >= (uint)_layerCount || count <= 0) return;
        int predCount = _lastFateCount[localLayer];
        if (predCount <= 0) return;
        _lastFateCount[localLayer] = 0;

        int baseOff = localLayer * _topK;
        int hits = 0;
        for (int a = 0; a < count; a++)
        {
            int act = actualIndices[a];
            for (int p = 0; p < predCount; p++)
            {
                if (_lastFatePredicted[baseOff + p] == act)
                {
                    hits++;
                    break;
                }
            }
        }
        _fateRouterEvals += count;
        _fateRouterHits += hits;
    }

    /// <summary>
    /// Speculative Fate cross-layer async H2D prefetch onto the dedicated copy stream.
    /// Fills free slabs immediately; once full, enforces strict 2x shallow-weighted victim hysteresis
    /// and a per-layer cap so router mispredictions never thrash hot resident experts.
    /// </summary>
    public bool TryScheduleFatePrefetch(
        int targetLocalLayer,
        int expertId,
        LayerWeights targetHostLayer)
    {
        if ((uint)targetLocalLayer >= (uint)_layerCount || (uint)expertId >= (uint)_expertCount)
            return false;
        if (_fatePrefetchesThisLayer >= MaxFatePrefetchesPerLayer)
            return false;

        int key = targetLocalLayer * _expertCount + expertId;
        if (_keyToSlab[key] >= 0)
            return false; // Already VRAM resident!

        int targetSlab = -1;
        if (_usedSlabs < _totalSlabs)
        {
            targetSlab = _usedSlabs++;
        }
        else
        {
            int victim = SelectColdestUnpinnedSlab();
            if (victim >= 0)
            {
                int victimKey = _slabToKey[victim];
                uint victimEffFreq = GetEffectiveFrequency(victimKey);
                uint candidateEffFreq = GetEffectiveFrequency(key);

                // Strict 2x shallow-weighted victim hysteresis prevents speculative thrashing
                if (_keyFreq[key] >= 2u && candidateEffFreq >= victimEffFreq * 2u)
                {
                    if (victimKey >= 0)
                        _keyToSlab[victimKey] = -1;
                    _evictions++;
                    targetSlab = victim;
                }
            }
        }

        if (targetSlab < 0)
            return false;

        UploadExpertToSlab(targetLocalLayer, expertId, targetSlab, targetHostLayer, _copyStream);

        _keyToSlab[key] = targetSlab;
        _slabToKey[targetSlab] = key;
        _slabLastUsed[targetSlab] = _step;
        _slabInFlightToken[targetSlab] = _tokenEpoch;
        _slabIsFatePrefetched[targetSlab] = true;
        _hasPendingAsyncUploads = true;
        _promotions++;
        _fatePrefetchesIssued++;
        _fatePrefetchesThisLayer++;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool TryGetHit(int localLayer, int expertId, IntPtr computeStream, out ExpertSlabPointers ptrs)
    {
        int key = localLayer * _expertCount + expertId;
        int slab = _keyToSlab[key];
        if (slab < 0)
        {
            ptrs = default;
            return false;
        }

        // Race-free guard: if this slab was promoted asynchronously within the same token epoch (e.g. Fate prefetch or 1-layer model),
        // order computeStream after the async copy stream via GPU-side event wait.
        if (_slabInFlightToken[slab] == _tokenEpoch)
        {
            BeginTokenEpoch(computeStream);
        }

        if (_slabIsFatePrefetched[slab])
        {
            _fatePrefetchHits++;
            _slabIsFatePrefetched[slab] = false;
        }
        if (_slabQuantTag[slab] == ExpertSlabQuantTag.Strixe2Htq2)
        {
            _strixe2Htq2SlabHits++;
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
    /// Records a cache miss during single-token decode and opportunistically schedules an asynchronous
    /// H2D promotion on the dedicated copy stream (overlapped with GPU compute — zero stall on current token!).
    /// Strict hysteresis + per-layer eviction cap + shallow-layer retention eliminate thrashing.
    /// </summary>
    public bool TryScheduleAsyncPromoteMiss(
        int localLayer,
        int expertId,
        LayerWeights hostLayer,
        bool allowEviction,
        int accessWeight = 1)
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
        else if (allowEviction && _layerEvictions < MaxEvictionsPerLayer)
        {
            int victim = SelectColdestUnpinnedSlab();
            if (victim >= 0)
            {
                int victimKey = _slabToKey[victim];
                uint victimEffFreq = GetEffectiveFrequency(victimKey);
                ulong victimAge = _step - _slabLastUsed[victim];
                uint candidateEffFreq = GetEffectiveFrequency(key);

                // Strict hysteresis + thrash-proof admission: reject cold noise and avoid ping-pong evictions
                if (_keyFreq[key] >= 3u
                    && (candidateEffFreq >= victimEffFreq + 3u
                        || (victimAge > _staleAgeSteps && candidateEffFreq >= victimEffFreq + 1u)))
                {
                    if (victimKey >= 0)
                    {
                        _keyToSlab[victimKey] = -1;
                    }
                    _evictions++;
                    _layerEvictions++;
                    targetSlab = victim;
                }
            }
        }

        if (targetSlab < 0)
            return false;

        UploadExpertToSlab(localLayer, expertId, targetSlab, hostLayer, _copyStream);

        _keyToSlab[key] = targetSlab;
        _slabToKey[targetSlab] = key;
        _slabLastUsed[targetSlab] = _step;
        _slabInFlightToken[targetSlab] = _tokenEpoch;
        _slabIsFatePrefetched[targetSlab] = false;
        _hasPendingAsyncUploads = true;
        _promotions++;
        return true;
    }

    /// <summary>
    /// Synchronous-stream free-slab warmup promotion (used by batched prefill for hot multi-token experts).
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
        else if (allowEviction && _layerEvictions < MaxEvictionsPerLayer)
        {
            int victim = SelectColdestUnpinnedSlab();
            if (victim >= 0)
            {
                int victimKey = _slabToKey[victim];
                uint victimEffFreq = GetEffectiveFrequency(victimKey);
                ulong victimAge = _step - _slabLastUsed[victim];
                uint candidateEffFreq = GetEffectiveFrequency(key);

                if (_keyFreq[key] >= 3u
                    && (candidateEffFreq >= victimEffFreq + 2u
                        || (victimAge > _staleAgeSteps && candidateEffFreq >= victimEffFreq)))
                {
                    if (victimKey >= 0)
                    {
                        _keyToSlab[victimKey] = -1;
                    }
                    _evictions++;
                    _layerEvictions++;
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
        _slabIsFatePrefetched[targetSlab] = false;
        _promotions++;

        ptrs = GetSlabPointers(localLayer, targetSlab);
        return true;
    }

    public ExpertSlabCacheStats GetStats() =>
        new(_totalSlabs, _usedSlabs, _hits, _misses, _promotions, _evictions,
            _fatePrefetchesIssued, _fatePrefetchHits, _fateRouterEvals, _fateRouterHits,
            _strixe2ColdLayersRegistered, _strixe2Htq2SlabHits);

    /// <summary>
    /// Registers a frozen <c>#304</c> <c>STRIXE2</c> cold-expert <c>HTQ2</c> (<c>2.25 bpw</c>) container for
    /// <paramref name="localLayer"/>. Cold experts listed in <paramref name="container"/> upload directly into
    /// VRAM slabs tagged <see cref="ExpertSlabQuantTag.Strixe2Htq2"/> and execute via <c>gemv_strixe2_htq2_kernel</c>.
    /// </summary>
    public bool RegisterStrixe2ColdLayer(int localLayer, Strixe2Container container)
    {
        ArgumentNullException.ThrowIfNull(container);
        if ((uint)localLayer >= (uint)_layerCount)
            throw new ArgumentOutOfRangeException(nameof(localLayer));

        int gateHtq2Bytes = Strixe2Container.ComputeMatrixPayloadBytes((int)container.InterDim, (int)container.Dim);
        int downHtq2Bytes = Strixe2Container.ComputeMatrixPayloadBytes((int)container.Dim, (int)container.InterDim);
        if (gateHtq2Bytes > _gateSliceBytes[localLayer]
            || gateHtq2Bytes > _upSliceBytes[localLayer]
            || downHtq2Bytes > _downSliceBytes[localLayer])
        {
            return false;
        }

        if (_hasPendingAsyncUploads && _copyStream != IntPtr.Zero)
        {
            CuDriver.Check(CuDriver.StreamSynchronize(_copyStream), "StreamSynchronize(registerStrixe2)");
            _hasPendingAsyncUploads = false;
        }

        if (_strixe2Layers[localLayer] == null)
            _strixe2ColdLayersRegistered++;
        _strixe2Layers[localLayer] = container;

        // Invalidate any already-resident slabs for cold experts in this layer so the next promotion loads HTQ2 planes.
        foreach (uint coldId in container.ColdExpertIds)
        {
            if (coldId < (uint)_expertCount)
            {
                int key = localLayer * _expertCount + (int)coldId;
                int existingSlab = _keyToSlab[key];
                if (existingSlab >= 0)
                {
                    _keyToSlab[key] = -1;
                    _slabToKey[existingSlab] = -1;
                    _slabQuantTag[existingSlab] = ExpertSlabQuantTag.NativeGguf;
                    _slabInFlightToken[existingSlab] = 0;
                    _slabIsFatePrefetched[existingSlab] = false;
                    _slabLastUsed[existingSlab] = 0;
                }
            }
        }
        return true;
    }

    /// <summary>
    /// Returns <c>true</c> if <paramref name="localLayer"/> has a registered <c>STRIXE2</c> cold container whose
    /// weights have FlatQuant orthogonal Kronecker rotation absorbed (<c>flags &amp; 0x2</c>).
    /// </summary>
    public bool IsStrixe2LayerFlatQuantAbsorbed(int localLayer) =>
        (uint)localLayer < (uint)_layerCount && _strixe2Layers[localLayer]?.IsFlatQuantAbsorbed == true;

    /// <summary>
    /// Checks whether <c>(localLayer, expertId)</c> is registered as a <c>STRIXE2</c> cold <c>HTQ2</c> expert.
    /// </summary>
    public bool TryGetStrixe2ColdExpert(int localLayer, int expertId, out Strixe2Container? container, out int coldSlot)
    {
        if ((uint)localLayer < (uint)_layerCount)
        {
            Strixe2Container? c = _strixe2Layers[localLayer];
            if (c != null && c.TryFindColdSlot(expertId, out coldSlot))
            {
                container = c;
                return true;
            }
        }
        container = null;
        coldSlot = -1;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private uint GetEffectiveFrequency(int key)
    {
        if (key < 0) return 0u;
        uint freq = _keyFreq[key];
        // Fate/Strata shallow-layer retention priority: shallow MoE layers exhibit stronger routing skewness
        int layer = key / _expertCount;
        uint depthBonus = layer < (_layerCount / 3) ? 2u : (layer < ((2 * _layerCount) / 3) ? 1u : 0u);
        return freq + depthBonus;
    }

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

            if (_slabPinEpoch[s] == _currentPinEpoch || _slabInFlightToken[s] == _tokenEpoch)
                continue;

            int ownerKey = _slabToKey[s];
            uint effFreq = GetEffectiveFrequency(ownerKey);
            ulong lastUsed = _slabLastUsed[s];

            if (bestSlab < 0 || effFreq < bestFreq || (effFreq == bestFreq && lastUsed < bestLastUsed))
            {
                bestSlab = s;
                bestFreq = effFreq;
                bestLastUsed = lastUsed;
                if (effFreq == 0u)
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
            // Wrap staging ring safely: synchronize BOTH async copy stream and target stream before reusing slot 0
            if (_copyStream != IntPtr.Zero)
                CuDriver.Check(CuDriver.StreamSynchronize(_copyStream), "StreamSynchronize(slabStagingWrapCopy)");
            if (stream != _copyStream)
                CuDriver.Check(CuDriver.StreamSynchronize(stream), "StreamSynchronize(slabStagingWrap)");
            _stagingSlotCursor = 0;
        }

        int slot = _stagingSlotCursor++;
        byte* stagingBase = (byte*)_hStagingPool + (nint)((long)slot * _slabBytes);

        if (TryGetStrixe2ColdExpert(localLayer, expertId, out Strixe2Container? strixe2, out int coldSlot) && strixe2 != null)
        {
            strixe2.GetColdMatrixPlanes(coldSlot, 0, out var gQ2, out var gSc, out _, out _);
            strixe2.GetColdMatrixPlanes(coldSlot, 1, out var uQ2, out var uSc, out _, out _);
            strixe2.GetColdMatrixPlanes(coldSlot, 2, out var dQ2, out var dSc, out _, out _);

            CopySpanToPtr(gQ2, stagingBase + _offGate);
            CopyUShortSpanToPtr(gSc, stagingBase + _offGate + gQ2.Length);
            CopySpanToPtr(uQ2, stagingBase + _offUp);
            CopyUShortSpanToPtr(uSc, stagingBase + _offUp + uQ2.Length);
            CopySpanToPtr(dQ2, stagingBase + _offDown);
            CopyUShortSpanToPtr(dSc, stagingBase + _offDown + dQ2.Length);

            _slabQuantTag[slabIndex] = ExpertSlabQuantTag.Strixe2Htq2;
            IntPtr dSlabBaseStrixe = _dPool + (nint)((long)slabIndex * _slabBytes);
            nuint strixeCopyBytes = (nuint)(_offDown + dQ2.Length + dSc.Length * sizeof(ushort));
            CuDriver.Check(CuDriver.MemcpyHtoDAsync(dSlabBaseStrixe, (IntPtr)stagingBase, strixeCopyBytes, stream), "MemcpyHtoDAsync(expertSlabStrixe2)");
            return;
        }

        _slabQuantTag[slabIndex] = ExpertSlabQuantTag.NativeGguf;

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

    private static void CopySpanToPtr(ReadOnlySpan<byte> src, byte* dst)
    {
        if (src.IsEmpty) return;
        fixed (byte* pSrc = src)
            Buffer.MemoryCopy(pSrc, dst, src.Length, src.Length);
    }

    private static void CopyUShortSpanToPtr(ReadOnlySpan<ushort> src, byte* dst)
    {
        if (src.IsEmpty) return;
        long bytes = (long)src.Length * sizeof(ushort);
        fixed (ushort* pSrc = src)
            Buffer.MemoryCopy(pSrc, dst, bytes, bytes);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private ExpertSlabPointers GetSlabPointers(int localLayer, int slabIndex)
    {
        IntPtr basePtr = _dPool + (nint)((long)slabIndex * _slabBytes);
        ExpertSlabQuantTag tag = _slabQuantTag[slabIndex];
        if (tag == ExpertSlabQuantTag.Strixe2Htq2 && _strixe2Layers[localLayer] is Strixe2Container c)
        {
            int gateQ2Bytes = checked((int)c.InterDim * ((int)c.Dim >> 2));
            int downQ2Bytes = checked((int)c.Dim * ((int)c.InterDim >> 2));
            return new ExpertSlabPointers(
                slabIndex: slabIndex,
                gatePtr: basePtr + (nint)_offGate,
                upPtr: basePtr + (nint)_offUp,
                downPtr: basePtr + (nint)_offDown,
                gateBiasPtr: IntPtr.Zero,
                upBiasPtr: IntPtr.Zero,
                downBiasPtr: IntPtr.Zero,
                quantTag: ExpertSlabQuantTag.Strixe2Htq2,
                gateScalesPtr: basePtr + (nint)(_offGate + gateQ2Bytes),
                upScalesPtr: basePtr + (nint)(_offUp + gateQ2Bytes),
                downScalesPtr: basePtr + (nint)(_offDown + downQ2Bytes));
        }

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
            string fateSuffix = _fateRouterEvals > 0
                ? $", fate_recall={(100.0 * _fateRouterHits) / _fateRouterEvals:F1}% ({_fatePrefetchHits}/{_fatePrefetchesIssued} prefetches)"
                : "";
            string msg = $"[CUDA ExpertSlabCache] hits={_hits}/{total} ({hitPct:F1}%), slabs={_usedSlabs}/{_totalSlabs}, promotions={_promotions}, evictions={_evictions}{fateSuffix}.";
            GlacierDiagnostics.LogInformation(msg);
            if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_TRACE"), "1", StringComparison.Ordinal))
                Console.Error.WriteLine(msg);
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

        if (_copyStream != IntPtr.Zero)
        {
            CuDriver.StreamSynchronize(_copyStream);
            CuDriver.StreamDestroy(_copyStream);
            _copyStream = IntPtr.Zero;
        }

        if (_eventCopyDone != IntPtr.Zero)
        {
            CuDriver.EventDestroy(_eventCopyDone);
            _eventCopyDone = IntPtr.Zero;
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
