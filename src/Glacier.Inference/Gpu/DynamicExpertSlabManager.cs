namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.CompilerServices;
using Glacier.Inference.Model;

/// <summary>
/// Backend-specific device slab memory transport for <see cref="DynamicExpertSlabManager"/>
/// across AMD ROCm/HIP (<see cref="HipExpertSlabTransport"/>), Vulkan, and Direct3D 12
/// (<see cref="DelegateExpertSlabTransport"/>).
/// </summary>
public interface IExpertSlabTransport : IDisposable
{
    /// <summary>Backend display name (e.g. <c>"HIP"</c>, <c>"Vulkan"</c>, <c>"D3D12"</c>).</summary>
    string BackendName { get; }

    /// <summary>Total fixed-size expert slabs allocated on the accelerator.</summary>
    int TotalSlabs { get; }

    /// <summary>Fixed byte stride per expert slab slot.</summary>
    long SlabBytes { get; }

    /// <summary>
    /// Uploads expert <c>(localLayer, expertId)</c> into accelerator slab <paramref name="slabIndex"/>.
    /// When <paramref name="strixe2Container"/> is non-null, uploads the frozen <c>#304</c> <c>STRIXE2</c>
    /// <c>HTQ2</c> (<c>2.25 bpw</c>) planes from <paramref name="strixe2ColdSlot"/>; otherwise uploads native GGUF slices.
    /// </summary>
    void UploadExpertSlab(
        int localLayer,
        int expertId,
        int slabIndex,
        ExpertSlabQuantTag quantTag,
        Strixe2Container? strixe2Container,
        int strixe2ColdSlot,
        bool isAsyncPrefetch);

    /// <summary>
    /// Inserts a lightweight stream/command-queue barrier before compute reads slabs uploaded asynchronously
    /// during the prior token epoch.
    /// </summary>
    void WaitPendingAsyncUploads();
}

/// <summary>
/// Cross-backend Strata-style dynamic per-expert LFU+LRU VRAM slab cache + Fate zero-weight cross-layer
/// MoE gate prefetch manager + frozen <c>#304</c> <c>STRIXE2</c> cold-expert <c>HTQ2</c> coordinator.
/// <para>
/// Propagates the exact CUDA <c>CudaExpertSlabCache</c> eviction, hysteresis, shallow-layer retention priority,
/// Fate recall tracking, and <c>STRIXE2</c> tag lifecycle identically across AMD HIP, Vulkan, and Direct3D 12.
/// </para>
/// </summary>
public sealed class DynamicExpertSlabManager : IDisposable
{
    private const int EvictSampleCount = 64;
    private const long DecayAccessInterval = 65536L;
    private const int MaxEvictionsPerLayer = 1;
    private const int MaxFatePrefetchesPerLayer = 2;

    private readonly IExpertSlabTransport _transport;
    private readonly int _layerCount;
    private readonly int _expertCount;
    private readonly int _totalSlabs;
    private readonly int _topK;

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
    private int _strixe2ColdLayersRegistered;
    private long _strixe2Htq2SlabHits;
    private bool _disposed;

    public string BackendName => _transport.BackendName;
    public int TotalSlabs => _totalSlabs;
    public int UsedSlabs => _usedSlabs;
    public long SlabBytes => _transport.SlabBytes;

    public DynamicExpertSlabManager(
        IExpertSlabTransport transport,
        int layerCount,
        int expertCount,
        int topK)
    {
        _transport = transport ?? throw new ArgumentNullException(nameof(transport));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layerCount);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(expertCount);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(topK);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(transport.TotalSlabs);

        _layerCount = layerCount;
        _expertCount = expertCount;
        _totalSlabs = transport.TotalSlabs;
        _topK = topK;

        int totalKeys = checked(layerCount * expertCount);
        _keyToSlab = new int[totalKeys];
        Array.Fill(_keyToSlab, -1);
        _keyFreq = new uint[totalKeys];
        _slabToKey = new int[_totalSlabs];
        Array.Fill(_slabToKey, -1);
        _slabLastUsed = new ulong[_totalSlabs];
        _slabPinEpoch = new ulong[_totalSlabs];
        _slabInFlightToken = new ulong[_totalSlabs];
        _slabIsFatePrefetched = new bool[_totalSlabs];
        _slabQuantTag = new ExpertSlabQuantTag[_totalSlabs];
        _strixe2Layers = new Strixe2Container?[layerCount];
        _lastFatePredicted = new int[checked(layerCount * _topK)];
        _lastFateCount = new int[layerCount];
        _staleAgeSteps = (ulong)Math.Max(64, _totalSlabs * 4);
    }

    public void BeginTokenEpoch()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_hasPendingAsyncUploads)
        {
            _transport.WaitPendingAsyncUploads();
            _hasPendingAsyncUploads = false;
        }
        _tokenEpoch++;
    }

    public void BeginLayerPinEpoch()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _currentPinEpoch++;
        _layerEvictions = 0;
        _fatePrefetchesThisLayer = 0;
    }

    public bool RegisterStrixe2ColdLayer(int localLayer, Strixe2Container container)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(container);
        if ((uint)localLayer >= (uint)_layerCount)
            throw new ArgumentOutOfRangeException(nameof(localLayer));

        if (_hasPendingAsyncUploads)
        {
            _transport.WaitPendingAsyncUploads();
            _hasPendingAsyncUploads = false;
        }

        if (_strixe2Layers[localLayer] == null)
            _strixe2ColdLayersRegistered++;
        _strixe2Layers[localLayer] = container;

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

    public bool IsStrixe2LayerFlatQuantAbsorbed(int localLayer) =>
        (uint)localLayer < (uint)_layerCount && _strixe2Layers[localLayer]?.IsFlatQuantAbsorbed == true;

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

    public bool TryGetHit(int localLayer, int expertId, out int slabIndex, out ExpertSlabQuantTag quantTag)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int key = localLayer * _expertCount + expertId;
        int slab = _keyToSlab[key];
        if (slab < 0 || _slabInFlightToken[slab] == _tokenEpoch)
        {
            slabIndex = -1;
            quantTag = ExpertSlabQuantTag.NativeGguf;
            return false;
        }

        if (_slabIsFatePrefetched[slab])
        {
            _fatePrefetchHits++;
            _slabIsFatePrefetched[slab] = false;
        }
        quantTag = _slabQuantTag[slab];
        if (quantTag == ExpertSlabQuantTag.Strixe2Htq2)
            _strixe2Htq2SlabHits++;

        _hits++;
        _step++;
        _keyFreq[key]++;
        _slabLastUsed[slab] = _step;
        _slabPinEpoch[slab] = _currentPinEpoch;
        MaybeDecay();

        slabIndex = slab;
        return true;
    }

    public bool TryScheduleAsyncPromoteMiss(int localLayer, int expertId, bool allowEviction = true, int accessWeight = 1)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int key = localLayer * _expertCount + expertId;
        _misses++;
        _step++;
        _keyFreq[key] += (uint)Math.Max(1, accessWeight);
        MaybeDecay();

        // Guard against duplicate in-flight promotions in the same epoch (which would orphan an already-allocated slab).
        if (_keyToSlab[key] >= 0)
            return false;

        int targetSlab = AcquireSlabForPromotion(key, allowEviction, hysteresisGap: 3u);
        if (targetSlab < 0)
            return false;

        bool isStrixe2 = TryGetStrixe2ColdExpert(localLayer, expertId, out var container, out int coldSlot);
        ExpertSlabQuantTag tag = isStrixe2 ? ExpertSlabQuantTag.Strixe2Htq2 : ExpertSlabQuantTag.NativeGguf;
        _transport.UploadExpertSlab(localLayer, expertId, targetSlab, tag, container, coldSlot, isAsyncPrefetch: true);

        _keyToSlab[key] = targetSlab;
        _slabToKey[targetSlab] = key;
        _slabQuantTag[targetSlab] = tag;
        _slabLastUsed[targetSlab] = _step;
        _slabInFlightToken[targetSlab] = _tokenEpoch;
        _slabIsFatePrefetched[targetSlab] = false;
        _hasPendingAsyncUploads = true;
        _promotions++;
        return true;
    }

    public void RecordFatePredictions(int targetLocalLayer, ReadOnlySpan<int> predictedExperts)
    {
        if ((uint)targetLocalLayer >= (uint)_layerCount) return;
        int n = Math.Min(predictedExperts.Length, _topK);
        int baseIdx = targetLocalLayer * _topK;
        for (int i = 0; i < n; i++)
            _lastFatePredicted[baseIdx + i] = predictedExperts[i];
        _lastFateCount[targetLocalLayer] = n;
    }

    public void RecordActualExpertsForFateRecall(int localLayer, ReadOnlySpan<int> actualExperts)
    {
        if ((uint)localLayer >= (uint)_layerCount) return;
        int predCount = _lastFateCount[localLayer];
        if (predCount <= 0) return;

        int baseIdx = localLayer * _topK;
        int actualCount = Math.Min(actualExperts.Length, _topK);
        for (int a = 0; a < actualCount; a++)
        {
            int act = actualExperts[a];
            _fateRouterEvals++;
            for (int p = 0; p < predCount; p++)
            {
                if (_lastFatePredicted[baseIdx + p] == act)
                {
                    _fateRouterHits++;
                    break;
                }
            }
        }
        _lastFateCount[localLayer] = 0;
    }

    public bool TryScheduleFatePrefetch(int targetLocalLayer, int expertId)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)targetLocalLayer >= (uint)_layerCount || (uint)expertId >= (uint)_expertCount)
            return false;
        if (_fatePrefetchesThisLayer >= MaxFatePrefetchesPerLayer)
            return false;

        int key = targetLocalLayer * _expertCount + expertId;
        if (_keyToSlab[key] >= 0)
            return false;

        int targetSlab = AcquireSlabForPromotion(key, allowEviction: true, hysteresisGap: 2u, minCandidateFreq: 2u);
        if (targetSlab < 0)
            return false;

        bool isStrixe2 = TryGetStrixe2ColdExpert(targetLocalLayer, expertId, out var container, out int coldSlot);
        ExpertSlabQuantTag tag = isStrixe2 ? ExpertSlabQuantTag.Strixe2Htq2 : ExpertSlabQuantTag.NativeGguf;
        _transport.UploadExpertSlab(targetLocalLayer, expertId, targetSlab, tag, container, coldSlot, isAsyncPrefetch: true);

        _keyToSlab[key] = targetSlab;
        _slabToKey[targetSlab] = key;
        _slabQuantTag[targetSlab] = tag;
        _slabLastUsed[targetSlab] = _step;
        _slabInFlightToken[targetSlab] = _tokenEpoch;
        _slabIsFatePrefetched[targetSlab] = true;
        _hasPendingAsyncUploads = true;
        _fatePrefetchesIssued++;
        _fatePrefetchesThisLayer++;
        _promotions++;
        return true;
    }

    public ExpertSlabCacheStats GetStats() => new(
        _totalSlabs, _usedSlabs, _hits, _misses, _promotions, _evictions,
        _fatePrefetchesIssued, _fatePrefetchHits, _fateRouterEvals, _fateRouterHits,
        _strixe2ColdLayersRegistered, _strixe2Htq2SlabHits);

    private int AcquireSlabForPromotion(int key, bool allowEviction, uint hysteresisGap, uint minCandidateFreq = 3u)
    {
        if (_usedSlabs < _totalSlabs)
            return _usedSlabs++;

        if (!allowEviction || _layerEvictions >= MaxEvictionsPerLayer)
            return -1;

        int victim = SelectColdestUnpinnedSlab();
        if (victim < 0)
            return -1;

        int victimKey = _slabToKey[victim];
        if (victimKey < 0)
            return victim;

        uint victimEffFreq = GetEffectiveFrequency(victimKey);
        ulong victimAge = _step - _slabLastUsed[victim];
        uint candidateEffFreq = GetEffectiveFrequency(key);

        if (_keyFreq[key] >= minCandidateFreq
            && (candidateEffFreq >= victimEffFreq + hysteresisGap
                || (victimAge > _staleAgeSteps && candidateEffFreq >= victimEffFreq + 1u)))
        {
            if (victimKey >= 0)
                _keyToSlab[victimKey] = -1;
            _evictions++;
            _layerEvictions++;
            return victim;
        }
        return -1;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private uint GetEffectiveFrequency(int key)
    {
        if (key < 0) return 0u;
        uint freq = _keyFreq[key];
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
            int s = cursor++;
            if (cursor >= _totalSlabs) cursor = 0;
            if (_slabPinEpoch[s] == _currentPinEpoch || _slabInFlightToken[s] == _tokenEpoch)
                continue;

            uint effFreq = GetEffectiveFrequency(_slabToKey[s]);
            ulong lastUsed = _slabLastUsed[s];
            if (bestSlab < 0 || effFreq < bestFreq || (effFreq == bestFreq && lastUsed < bestLastUsed))
            {
                bestSlab = s;
                bestFreq = effFreq;
                bestLastUsed = lastUsed;
                if (effFreq == 0u) break;
            }
        }
        _evictClock = cursor;
        return bestSlab;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void MaybeDecay()
    {
        long total = _hits + _misses;
        if ((total & (DecayAccessInterval - 1)) == 0)
        {
            for (int i = 0; i < _keyFreq.Length; i++)
                _keyFreq[i] >>= 1;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _transport.Dispose();
    }
}

/// <summary>
/// AMD ROCm/HIP transport adapter for <see cref="DynamicExpertSlabManager"/> backed by <see cref="NativeGpuDriver"/>.
/// </summary>
public sealed unsafe class HipExpertSlabTransport : IExpertSlabTransport
{
    private readonly NativeGpuDriver _driver;
    private readonly Func<int, int, IntPtr> _hostExpertPtrResolver;
    private IntPtr _dPool;
    private bool _disposed;

    public string BackendName => "HIP";
    public int TotalSlabs { get; }
    public long SlabBytes { get; }
    public IntPtr DevicePoolPtr => _dPool;

    public HipExpertSlabTransport(
        NativeGpuDriver hipDriver,
        int totalSlabs,
        long slabBytes,
        Func<int, int, IntPtr> hostExpertPtrResolver)
    {
        _driver = hipDriver ?? throw new ArgumentNullException(nameof(hipDriver));
        _hostExpertPtrResolver = hostExpertPtrResolver ?? throw new ArgumentNullException(nameof(hostExpertPtrResolver));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(totalSlabs);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(slabBytes);

        TotalSlabs = totalSlabs;
        SlabBytes = slabBytes;
        _dPool = _driver.AllocateDevice(checked((nuint)((long)totalSlabs * slabBytes)));
    }

    public void UploadExpertSlab(
        int localLayer,
        int expertId,
        int slabIndex,
        ExpertSlabQuantTag quantTag,
        Strixe2Container? strixe2Container,
        int strixe2ColdSlot,
        bool isAsyncPrefetch)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)slabIndex >= (uint)TotalSlabs)
            throw new ArgumentOutOfRangeException(nameof(slabIndex), $"Slab index {slabIndex} out of range [0, {TotalSlabs}).");

        IntPtr dst = _dPool + (nint)((long)slabIndex * SlabBytes);

        if (quantTag == ExpertSlabQuantTag.Strixe2Htq2 && strixe2Container != null && strixe2ColdSlot >= 0)
        {
            ReadOnlySpan<byte> payload = strixe2Container.GetColdExpertSpan(strixe2ColdSlot);
            if (payload.Length > SlabBytes)
                throw new InvalidOperationException(
                    $"STRIXE2 cold expert payload ({payload.Length} B) exceeds HIP slab capacity ({SlabBytes} B).");

            if (!payload.IsEmpty)
            {
                fixed (byte* pSrc = payload)
                {
                    _driver.CopyToDevice(dst, (IntPtr)pSrc, (nuint)payload.Length);
                }
            }
            return;
        }

        IntPtr src = _hostExpertPtrResolver(localLayer, expertId);
        if (src != IntPtr.Zero)
        {
            _driver.CopyToDevice(dst, src, (nuint)SlabBytes);
        }
    }

    public void WaitPendingAsyncUploads()
    {
        if (!_disposed)
            _driver.Synchronize();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_dPool != IntPtr.Zero)
        {
            _driver.FreeDevice(_dPool);
            _dPool = IntPtr.Zero;
        }
    }
}

/// <summary>
/// Delegate-backed transport adapter for Vulkan / Direct3D 12 command-list expert slab pools
/// (<see cref="DynamicExpertSlabManager"/>).
/// </summary>
public sealed class DelegateExpertSlabTransport : IExpertSlabTransport
{
    private readonly Action<int, int, int, ExpertSlabQuantTag, Strixe2Container?, int, bool> _uploadAction;
    private readonly Action? _waitAction;
    private readonly Action? _disposeAction;
    private bool _disposed;

    public string BackendName { get; }
    public int TotalSlabs { get; }
    public long SlabBytes { get; }

    public DelegateExpertSlabTransport(
        string backendName,
        int totalSlabs,
        long slabBytes,
        Action<int, int, int, ExpertSlabQuantTag, Strixe2Container?, int, bool> uploadAction,
        Action? waitAction = null,
        Action? disposeAction = null)
    {
        BackendName = string.IsNullOrWhiteSpace(backendName) ? "Custom" : backendName;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(totalSlabs);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(slabBytes);
        _uploadAction = uploadAction ?? throw new ArgumentNullException(nameof(uploadAction));
        _waitAction = waitAction;
        _disposeAction = disposeAction;
        TotalSlabs = totalSlabs;
        SlabBytes = slabBytes;
    }

    public void UploadExpertSlab(
        int localLayer,
        int expertId,
        int slabIndex,
        ExpertSlabQuantTag quantTag,
        Strixe2Container? strixe2Container,
        int strixe2ColdSlot,
        bool isAsyncPrefetch)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _uploadAction(localLayer, expertId, slabIndex, quantTag, strixe2Container, strixe2ColdSlot, isAsyncPrefetch);
    }

    public void WaitPendingAsyncUploads()
    {
        if (!_disposed)
            _waitAction?.Invoke();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _disposeAction?.Invoke();
    }
}
