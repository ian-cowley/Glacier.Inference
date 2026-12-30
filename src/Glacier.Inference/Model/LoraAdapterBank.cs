namespace Glacier.Inference.Model;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

/// <summary>
/// Immutable binding and telemetry metadata for a cached adapter in <see cref="LoraAdapterBank"/>.
/// </summary>
public sealed record LoraAdapterMetadata(
    string AdapterId,
    string BaseModelSha256,
    string RepoCommitSha,
    string CacheKey,
    long ByteSize,
    int LayerCount,
    int Rank,
    float Alpha,
    DateTimeOffset LoadedAtUtc,
    string Source);

/// <summary>
/// Snapshot telemetry for <see cref="LoraAdapterBank"/>.
/// </summary>
public readonly record struct LoraAdapterBankStats(
    int Capacity,
    int Count,
    long ResidentBytes,
    long MaxTotalBytes,
    long HitCount,
    long MissCount,
    long EvictionCount,
    long StaleInvalidationCount,
    long SwapCount,
    long LastSwapNanoseconds,
    string? ActiveAdapterId)
{
    public double LastSwapMs => LastSwapNanoseconds / 1_000_000.0;
}

/// <summary>
/// Bounded LRU hot-swappable bank of <see cref="LoraAdapterWeights"/> instances.
/// Supports sub-millisecond pointer swaps (&lt; 5 ms gate) with zero base-weight reloads,
/// zero managed allocations during steady-state lookups/swaps, and strict
/// <c>(base_model_sha, repo_commit_sha)</c> binding with automatic stale invalidation.
/// </summary>
public sealed class LoraAdapterBank
{
    public const int DefaultCapacity = 8;
    public const double SwapLatencyGateMs = 5.0;

    private struct Slot
    {
        public bool Occupied;
        public int Prev;
        public int Next;
        public string? AdapterId;
        public LoraAdapterWeights? Weights;
        public LoraAdapterMetadata? Metadata;
        public ulong InstanceId;
    }

    private readonly Lock _sync = new();
    private readonly int _capacity;
    private readonly long _maxTotalBytes;
    private readonly Slot[] _slots;
    private readonly int[] _freeStack;
    private readonly Dictionary<string, int> _indexById;
    private readonly Dictionary<string, int>.AlternateLookup<ReadOnlySpan<char>> _spanLookup;

    private int _freeTop;
    private int _head = -1; // Most recently used
    private int _tail = -1; // Least recently used
    private int _count;
    private long _residentBytes;
    private string _baseModelSha256;
    private long _instanceEpoch;

    // Lock-free active adapter fast path for steady-state decode
    private volatile LoraAdapterWeights? _activeWeights;
    private volatile string? _activeAdapterId;

    // Telemetry counters
    private long _hitCount;
    private long _missCount;
    private long _evictionCount;
    private long _staleInvalidationCount;
    private long _swapCount;
    private long _lastSwapTicks;

    public int Capacity => _capacity;
    public long MaxTotalBytes => _maxTotalBytes;
    public string BaseModelSha256 => Volatile.Read(ref _baseModelSha256);
    public int Count
    {
        get { lock (_sync) return _count; }
    }
    public long ResidentBytes
    {
        get { lock (_sync) return _residentBytes; }
    }
    public LoraAdapterWeights? ActiveWeights => _activeWeights;
    public string? ActiveAdapterId => _activeAdapterId;

    public LoraAdapterBank(
        int capacity = DefaultCapacity,
        string baseModelSha256 = "",
        long maxTotalBytes = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        ArgumentOutOfRangeException.ThrowIfNegative(maxTotalBytes);

        _capacity = capacity;
        _maxTotalBytes = maxTotalBytes;
        _baseModelSha256 = NormalizeSha(baseModelSha256);
        _slots = new Slot[capacity];
        _freeStack = new int[capacity];
        _freeTop = capacity;
        for (int i = 0; i < capacity; i++)
        {
            _freeStack[i] = capacity - 1 - i;
            _slots[i].Prev = -1;
            _slots[i].Next = -1;
        }

        _indexById = new Dictionary<string, int>(capacity, StringComparer.Ordinal);
        _spanLookup = _indexById.GetAlternateLookup<ReadOnlySpan<char>>();
    }

    /// <summary>
    /// Computes the canonical Pillar 26 adapter cache key:
    /// <c>lowercase_hex(SHA256(UTF8(baseModelId + ":" + repoCommitSha)))</c>.
    /// </summary>
    public static string ComputeCacheKey(string baseModelId, string repoCommitSha)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseModelId);
        ArgumentException.ThrowIfNullOrWhiteSpace(repoCommitSha);

        string material = string.Concat(baseModelId.Trim(), ":", repoCommitSha.Trim());
        Span<byte> hash = stackalloc byte[SHA256.HashSizeInBytes];
        int maxBytes = Encoding.UTF8.GetMaxByteCount(material.Length);
        byte[]? rented = null;
        Span<byte> utf8 = maxBytes <= 512
            ? stackalloc byte[maxBytes]
            : (rented = System.Buffers.ArrayPool<byte>.Shared.Rent(maxBytes));
        try
        {
            int written = Encoding.UTF8.GetBytes(material.AsSpan(), utf8);
            SHA256.HashData(utf8[..written], hash);
            return Convert.ToHexStringLower(hash);
        }
        finally
        {
            if (rented is not null)
                System.Buffers.ArrayPool<byte>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Estimates total managed float buffer bytes held by a <see cref="LoraAdapterWeights"/> instance.
    /// </summary>
    public static long ComputeAdapterBytes(LoraAdapterWeights weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        long bytes = 0;
        for (int l = 0; l < weights.LayerCount; l++)
        {
            var lp = weights.GetProjections(l);
            bytes += SlotBytes(lp.Q);
            bytes += SlotBytes(lp.K);
            bytes += SlotBytes(lp.V);
            bytes += SlotBytes(lp.AttnOut);
            bytes += SlotBytes(lp.Gate);
            bytes += SlotBytes(lp.Up);
            bytes += SlotBytes(lp.Down);
        }
        return bytes;
    }

    /// <summary>
    /// Validates that every populated LoRA tensor contains strictly finite values and valid shapes.
    /// </summary>
    public static void ValidateFiniteAndShapes(LoraAdapterWeights weights, string context = "LoraAdapterWeights")
    {
        ArgumentNullException.ThrowIfNull(weights);
        if (!float.IsFinite(weights.Alpha) || !float.IsFinite(weights.Scaling))
            throw new InvalidDataException($"{context}: non-finite alpha/scaling.");

        int rank = weights.Rank;
        for (int l = 0; l < weights.LayerCount; l++)
        {
            var lp = weights.GetProjections(l);
            ValidateSlot(lp.Q, l, LoraProjection.Q, rank, context);
            ValidateSlot(lp.K, l, LoraProjection.K, rank, context);
            ValidateSlot(lp.V, l, LoraProjection.V, rank, context);
            ValidateSlot(lp.AttnOut, l, LoraProjection.AttnOut, rank, context);
            ValidateSlot(lp.Gate, l, LoraProjection.Gate, rank, context);
            ValidateSlot(lp.Up, l, LoraProjection.Up, rank, context);
            ValidateSlot(lp.Down, l, LoraProjection.Down, rank, context);
        }
    }

    /// <summary>
    /// Registers or atomically replaces an already-loaded adapter in the bounded LRU bank.
    /// Enforces finite values and strict <c>base_model_sha256</c> binding when configured.
    /// </summary>
    public LoraAdapterMetadata Register(
        string adapterId,
        LoraAdapterWeights weights,
        string baseModelSha256,
        string repoCommitSha,
        string source,
        out ulong instanceId)
    {
        ValidateAdapterId(adapterId);
        ArgumentNullException.ThrowIfNull(weights);

        string normBaseSha = NormalizeSha(baseModelSha256);
        string normCommitSha = NormalizeSha(repoCommitSha);
        ValidateFiniteAndShapes(weights, $"adapter '{adapterId}'");

        long byteSize = ComputeAdapterBytes(weights);
        if (_maxTotalBytes > 0 && byteSize > _maxTotalBytes)
        {
            throw new InvalidOperationException(
                $"Adapter '{adapterId}' ({byteSize:N0} bytes) exceeds bank max byte budget ({_maxTotalBytes:N0} bytes).");
        }

        string trimmedId = adapterId.Trim();
        string effectiveBaseSha = normBaseSha.Length > 0 ? normBaseSha : _baseModelSha256;
        string cacheKey = effectiveBaseSha.Length > 0 && normCommitSha.Length > 0
            ? ComputeCacheKey(effectiveBaseSha, normCommitSha)
            : string.Empty;

        lock (_sync)
        {
            if (_baseModelSha256.Length > 0 && normBaseSha.Length > 0 &&
                !string.Equals(_baseModelSha256, normBaseSha, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"Adapter '{trimmedId}' base_model_sha256 '{normBaseSha}' does not match bank binding '{_baseModelSha256}'.");
            }

            instanceId = (ulong)Interlocked.Increment(ref _instanceEpoch);
            var metadata = new LoraAdapterMetadata(
                trimmedId,
                effectiveBaseSha,
                normCommitSha,
                cacheKey,
                byteSize,
                weights.LayerCount,
                weights.Rank,
                weights.Alpha,
                DateTimeOffset.UtcNow,
                source);

            if (_indexById.TryGetValue(trimmedId, out int existingSlot))
            {
                _residentBytes -= _slots[existingSlot].Metadata?.ByteSize ?? 0;
                EvictUntilByteBudgetFits(byteSize, excludeSlot: existingSlot);
                _slots[existingSlot].Weights = weights;
                _slots[existingSlot].Metadata = metadata;
                _slots[existingSlot].InstanceId = instanceId;
                _residentBytes += byteSize;
                MoveToHead(existingSlot);
                if (string.Equals(_activeAdapterId, trimmedId, StringComparison.Ordinal))
                {
                    _activeWeights = weights;
                }
                return metadata;
            }

            EvictUntilByteBudgetFits(byteSize, excludeSlot: -1);
            if (_count == _capacity)
            {
                EvictTailLocked();
            }

            int slotIdx = _freeStack[--_freeTop];
            _slots[slotIdx] = new Slot
            {
                Occupied = true,
                Prev = -1,
                Next = -1,
                AdapterId = trimmedId,
                Weights = weights,
                Metadata = metadata,
                InstanceId = instanceId
            };
            _indexById[trimmedId] = slotIdx;
            _count++;
            _residentBytes += byteSize;
            InsertAtHead(slotIdx);
            return metadata;
        }
    }

    public LoraAdapterMetadata Register(
        string adapterId,
        LoraAdapterWeights weights,
        string baseModelSha256 = "",
        string repoCommitSha = "",
        string source = "memory")
        => Register(adapterId, weights, baseModelSha256, repoCommitSha, source, out _);

    /// <summary>
    /// Loads a <c>0x41524F4C</c> binary adapter from disk and registers it in the LRU bank.
    /// </summary>
    public LoraAdapterMetadata LoadAndRegister(
        string adapterId,
        string path,
        string baseModelSha256 = "",
        string repoCommitSha = "")
        => LoadAndRegister(adapterId, path, baseModelSha256, repoCommitSha, out _);

    public LoraAdapterMetadata LoadAndRegister(
        string adapterId,
        string path,
        string baseModelSha256,
        string repoCommitSha,
        out ulong instanceId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string resolvedPath = Directory.Exists(path) ? Path.Combine(path, "adapter_model.bin") : path;
        var weights = LoraAdapterWeights.Load(resolvedPath);
        return Register(adapterId, weights, baseModelSha256, repoCommitSha, "disk", out instanceId);
    }

    /// <summary>
    /// Zero-allocation steady-state lookup by span ID. Promotes the entry to MRU on hit.
    /// If <paramref name="expectedRepoCommitSha"/> is non-empty and differs from the cached entry's
    /// bound commit SHA, the stale adapter is automatically invalidated and <c>false</c> is returned.
    /// </summary>
    public bool TryGet(
        ReadOnlySpan<char> adapterId,
        out LoraAdapterWeights? weights,
        out ulong instanceId,
        ReadOnlySpan<char> expectedRepoCommitSha = default)
        => TryGetInternal(adapterId, expectedRepoCommitSha, out weights, out instanceId, out _);

    public bool TryGet(
        ReadOnlySpan<char> adapterId,
        out LoraAdapterWeights? weights,
        out ulong instanceId,
        out bool wasStaleInvalidated,
        ReadOnlySpan<char> expectedRepoCommitSha = default)
        => TryGetInternal(adapterId, expectedRepoCommitSha, out weights, out instanceId, out wasStaleInvalidated);

    private bool TryGetInternal(
        ReadOnlySpan<char> adapterId,
        ReadOnlySpan<char> expectedRepoCommitSha,
        out LoraAdapterWeights? weights,
        out ulong instanceId,
        out bool wasStaleInvalidated)
    {
        wasStaleInvalidated = false;
        expectedRepoCommitSha = expectedRepoCommitSha.Trim();
        if (adapterId.IsEmpty)
        {
            weights = null;
            instanceId = 0;
            return false;
        }

        lock (_sync)
        {
            if (!_spanLookup.TryGetValue(adapterId, out int slotIdx))
            {
                weights = null;
                instanceId = 0;
                _missCount++;
                return false;
            }

            ref Slot slot = ref _slots[slotIdx];
            if (!expectedRepoCommitSha.IsEmpty && slot.Metadata is { RepoCommitSha.Length: > 0 } meta)
            {
                if (!expectedRepoCommitSha.Equals(meta.RepoCommitSha.AsSpan(), StringComparison.OrdinalIgnoreCase))
                {
                    RemoveSlotLocked(slotIdx, countAsStale: true);
                    weights = null;
                    instanceId = 0;
                    wasStaleInvalidated = true;
                    _missCount++;
                    return false;
                }
            }

            MoveToHead(slotIdx);
            weights = slot.Weights;
            instanceId = slot.InstanceId;
            _hitCount++;
            return true;
        }
    }

    /// <summary>
    /// Hot-swaps the active adapter pointer to <paramref name="adapterId"/> (or clears to base model when empty)
    /// without reloading base weights. Zero managed allocation on steady-state hit.
    /// </summary>
    public bool TryActivate(ReadOnlySpan<char> adapterId, out LoraAdapterWeights? weights)
    {
        long t0 = Stopwatch.GetTimestamp();
        if (adapterId.IsEmpty)
        {
            lock (_sync)
            {
                _activeWeights = null;
                _activeAdapterId = null;
                _swapCount++;
                _lastSwapTicks = Stopwatch.GetTimestamp() - t0;
            }
            weights = null;
            return true;
        }

        lock (_sync)
        {
            if (!_spanLookup.TryGetValue(adapterId, out int slotIdx))
            {
                weights = null;
                _missCount++;
                return false;
            }

            ref Slot slot = ref _slots[slotIdx];
            MoveToHead(slotIdx);
            _activeWeights = slot.Weights;
            _activeAdapterId = slot.AdapterId;
            _hitCount++;
            _swapCount++;
            _lastSwapTicks = Stopwatch.GetTimestamp() - t0;
            weights = slot.Weights;
            return true;
        }
    }

    /// <summary>
    /// Returns metadata for a resident adapter without allocating.
    /// </summary>
    public bool TryGetMetadata(ReadOnlySpan<char> adapterId, out LoraAdapterMetadata? metadata)
    {
        lock (_sync)
        {
            if (_spanLookup.TryGetValue(adapterId, out int slotIdx))
            {
                metadata = _slots[slotIdx].Metadata;
                return true;
            }
            metadata = null;
            return false;
        }
    }

    /// <summary>
    /// Invalidates a specific adapter only if its bound <c>repo_commit_sha</c> differs from <paramref name="currentRepoCommitSha"/>.
    /// </summary>
    public bool InvalidateIfCommitChanged(string adapterId, string currentRepoCommitSha)
    {
        if (string.IsNullOrWhiteSpace(adapterId) || string.IsNullOrWhiteSpace(currentRepoCommitSha))
            return false;

        string normCurrent = NormalizeSha(currentRepoCommitSha);
        lock (_sync)
        {
            if (!_indexById.TryGetValue(adapterId.Trim(), out int slotIdx))
                return false;

            string? bound = _slots[slotIdx].Metadata?.RepoCommitSha;
            if (!string.IsNullOrEmpty(bound) &&
                !string.Equals(bound, normCurrent, StringComparison.Ordinal))
            {
                RemoveSlotLocked(slotIdx, countAsStale: true);
                return true;
            }
            return false;
        }
    }

    /// <summary>
    /// Invalidates all adapters bound to the specified <paramref name="repoCommitSha"/>.
    /// </summary>
    public int InvalidateByCommit(string repoCommitSha)
    {
        if (string.IsNullOrWhiteSpace(repoCommitSha))
            return 0;

        string norm = NormalizeSha(repoCommitSha);
        int removed = 0;
        lock (_sync)
        {
            int cur = _head;
            while (cur != -1)
            {
                int next = _slots[cur].Next;
                if (string.Equals(_slots[cur].Metadata?.RepoCommitSha, norm, StringComparison.Ordinal))
                {
                    RemoveSlotLocked(cur, countAsStale: true);
                    removed++;
                }
                cur = next;
            }
        }
        return removed;
    }

    /// <summary>
    /// Updates the bank's bound <c>base_model_sha256</c> and invalidates every resident adapter
    /// bound to a different base checkpoint.
    /// </summary>
    public int RebindBaseModel(string newBaseModelSha256)
    {
        string norm = NormalizeSha(newBaseModelSha256);
        int removed = 0;
        lock (_sync)
        {
            Volatile.Write(ref _baseModelSha256, norm);
            if (norm.Length == 0)
                return 0;

            int cur = _head;
            while (cur != -1)
            {
                int next = _slots[cur].Next;
                string? bound = _slots[cur].Metadata?.BaseModelSha256;
                if (!string.IsNullOrEmpty(bound) && !string.Equals(bound, norm, StringComparison.Ordinal))
                {
                    RemoveSlotLocked(cur, countAsStale: true);
                    removed++;
                }
                cur = next;
            }
        }
        return removed;
    }

    /// <summary>
    /// Explicitly evicts a single adapter by ID. In-flight requests retain their captured reference.
    /// </summary>
    public bool Evict(string adapterId)
    {
        if (string.IsNullOrWhiteSpace(adapterId))
            return false;

        lock (_sync)
        {
            if (!_indexById.TryGetValue(adapterId.Trim(), out int slotIdx))
                return false;
            RemoveSlotLocked(slotIdx, countAsStale: false);
            return true;
        }
    }

    /// <summary>
    /// Clears all cached adapters and resets the active pointer to base model.
    /// </summary>
    public void Clear()
    {
        lock (_sync)
        {
            int cur = _head;
            while (cur != -1)
            {
                int next = _slots[cur].Next;
                RemoveSlotLocked(cur, countAsStale: false);
                cur = next;
            }
            _activeWeights = null;
            _activeAdapterId = null;
        }
    }

    /// <summary>
    /// Returns a deterministic sorted snapshot of resident adapter IDs.
    /// </summary>
    public IReadOnlyList<string> GetLoadedAdapterIds()
    {
        lock (_sync)
        {
            if (_count == 0) return Array.Empty<string>();
            var list = new string[_count];
            int idx = 0;
            foreach (var key in _indexById.Keys)
                list[idx++] = key;
            Array.Sort(list, StringComparer.Ordinal);
            return list;
        }
    }

    public LoraAdapterBankStats GetStats()
    {
        lock (_sync)
        {
            long ticks = _lastSwapTicks;
            long ns = (long)(ticks * (1_000_000_000.0 / Stopwatch.Frequency));
            return new LoraAdapterBankStats(
                _capacity,
                _count,
                _residentBytes,
                _maxTotalBytes,
                _hitCount,
                _missCount,
                _evictionCount,
                _staleInvalidationCount,
                _swapCount,
                ns,
                _activeAdapterId);
        }
    }

    private void EvictUntilByteBudgetFits(long incomingBytes, int excludeSlot)
    {
        if (_maxTotalBytes <= 0) return;

        while (_count > 0 && _residentBytes + incomingBytes > _maxTotalBytes)
        {
            int victim = _tail;
            if (victim == excludeSlot)
            {
                victim = _slots[victim].Prev;
            }
            if (victim == -1)
                break;
            RemoveSlotLocked(victim, countAsStale: false);
            _evictionCount++;
        }
    }

    private void EvictTailLocked()
    {
        if (_tail == -1) return;
        RemoveSlotLocked(_tail, countAsStale: false);
        _evictionCount++;
    }

    private void RemoveSlotLocked(int slotIdx, bool countAsStale)
    {
        ref Slot slot = ref _slots[slotIdx];
        if (!slot.Occupied) return;

        Unlink(slotIdx);
        if (slot.AdapterId is not null)
        {
            _indexById.Remove(slot.AdapterId);
            if (string.Equals(_activeAdapterId, slot.AdapterId, StringComparison.Ordinal))
            {
                _activeWeights = null;
                _activeAdapterId = null;
            }
        }

        _residentBytes -= slot.Metadata?.ByteSize ?? 0;
        slot = new Slot { Prev = -1, Next = -1 };
        _freeStack[_freeTop++] = slotIdx;
        _count--;
        if (countAsStale)
            _staleInvalidationCount++;
    }

    private void MoveToHead(int slotIdx)
    {
        if (_head == slotIdx) return;
        Unlink(slotIdx);
        InsertAtHead(slotIdx);
    }

    private void InsertAtHead(int slotIdx)
    {
        _slots[slotIdx].Prev = -1;
        _slots[slotIdx].Next = _head;
        if (_head != -1)
            _slots[_head].Prev = slotIdx;
        _head = slotIdx;
        if (_tail == -1)
            _tail = slotIdx;
    }

    private void Unlink(int slotIdx)
    {
        int prev = _slots[slotIdx].Prev;
        int next = _slots[slotIdx].Next;
        if (prev != -1) _slots[prev].Next = next;
        else _head = next;
        if (next != -1) _slots[next].Prev = prev;
        else _tail = prev;
        _slots[slotIdx].Prev = -1;
        _slots[slotIdx].Next = -1;
    }

    private static void ValidateAdapterId(string adapterId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(adapterId);
        if (adapterId.Contains(':', StringComparison.Ordinal))
            throw new ArgumentException("Adapter ID cannot contain ':'.", nameof(adapterId));
    }

    private static string NormalizeSha(string sha)
        => string.IsNullOrWhiteSpace(sha) ? string.Empty : sha.Trim().ToLowerInvariant();

    private static long SlotBytes((float[]? A, float[]? B, int inDim, int outDim) slot)
    {
        long n = 0;
        if (slot.A is not null) n += slot.A.LongLength * sizeof(float);
        if (slot.B is not null) n += slot.B.LongLength * sizeof(float);
        return n;
    }

    private static void ValidateSlot(
        (float[]? A, float[]? B, int inDim, int outDim) slot,
        int layer,
        LoraProjection proj,
        int rank,
        string context)
    {
        if (slot.A is null && slot.B is null) return;
        if (slot.A is null || slot.B is null)
            throw new InvalidDataException($"{context}: layer {layer} projection {proj} must provide both A and B matrices.");
        if (slot.inDim <= 0 || slot.outDim <= 0 || rank <= 0)
            throw new InvalidDataException($"{context}: layer {layer} projection {proj} has invalid dims [{slot.inDim}, {slot.outDim}] rank={rank}.");
        if (slot.A.LongLength != (long)slot.inDim * rank || slot.B.LongLength != (long)rank * slot.outDim)
            throw new InvalidDataException($"{context}: layer {layer} projection {proj} tensor length mismatch for dims [{slot.inDim}, {slot.outDim}] rank={rank}.");

        for (int i = 0; i < slot.A.Length; i++)
        {
            if (!float.IsFinite(slot.A[i]))
                throw new InvalidDataException($"{context}: non-finite float in layer {layer} {proj}.A at index {i}.");
        }
        for (int i = 0; i < slot.B.Length; i++)
        {
            if (!float.IsFinite(slot.B[i]))
                throw new InvalidDataException($"{context}: non-finite float in layer {layer} {proj}.B at index {i}.");
        }
    }
}
