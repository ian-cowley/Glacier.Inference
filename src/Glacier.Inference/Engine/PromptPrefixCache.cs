namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Glacier.Inference.Gpu;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Single-session KV/recurrent prefix cache that tracks live KV token IDs and bounded LRU
/// recurrent/SSM state snapshots so repeated system prompts and multi-turn chat histories skip
/// redundant prompt prefill with zero numerical or quality change.
/// </summary>
internal sealed class PromptPrefixCache
{
    public const long DefaultMaxBytes = 512L * 1024 * 1024;

    internal sealed class PrefixCheckpoint
    {
        public required int[] Tokens { get; init; }
        public required byte[] RecurrentState { get; set; }
        public int GpuSlotId { get; set; } = -1;
        public long LastUsedTick { get; set; }
        public bool DiskBacked { get; set; }
    }

    private readonly long _maxBytes;
    private readonly List<int> _liveKvTokens = new();
    private readonly List<PrefixCheckpoint> _checkpoints = new();
    private IGpuPrefixCacheCapable? _gpuCache;
    private DiskPrefixCacheStore? _diskStore;
    private long _cachedBytes;
    private long _tick;

    public PromptPrefixCache(long maxBytes = DefaultMaxBytes)
    {
        _maxBytes = Math.Max(0L, maxBytes);
    }

    public IReadOnlyList<int> LiveTokens => _liveKvTokens;
    public int LiveTokenCount => _liveKvTokens.Count;
    public int CheckpointCount => _checkpoints.Count;
    public long CachedBytes => _cachedBytes;
    public long MaxBytes => _maxBytes;
    internal IGpuPrefixCacheCapable? GpuCache => _gpuCache;
    internal DiskPrefixCacheStore? DiskStore => _diskStore;

    internal void AttachGpuPrefixCache(IGpuPrefixCacheCapable? gpuCache) => _gpuCache = gpuCache;
    internal void AttachDiskStore(DiskPrefixCacheStore? diskStore) => _diskStore = diskStore;

    public void ClearLiveTokens() => _liveKvTokens.Clear();

    public void ClearAll()
    {
        if (_gpuCache != null)
        {
            for (int i = 0; i < _checkpoints.Count; i++)
            {
                if (_checkpoints[i].GpuSlotId >= 0)
                    _gpuCache.ReleaseGpuPrefixSlot(_checkpoints[i].GpuSlotId);
            }
        }
        _liveKvTokens.Clear();
        _checkpoints.Clear();
        _cachedBytes = 0;
    }

    public void SetLiveTokens(ReadOnlySpan<int> tokens)
    {
        _liveKvTokens.Clear();
        for (int i = 0; i < tokens.Length; i++)
            _liveKvTokens.Add(tokens[i]);
    }

    public void TruncateLiveTokens(int count)
    {
        if (count < 0) count = 0;
        if (count < _liveKvTokens.Count)
        {
            _liveKvTokens.RemoveRange(count, _liveKvTokens.Count - count);
        }
    }

    public void RecordLiveTokens(int startPos, ReadOnlySpan<int> tokens)
    {
        if (startPos < 0)
            return;

        if (startPos < _liveKvTokens.Count)
        {
            _liveKvTokens.RemoveRange(startPos, _liveKvTokens.Count - startPos);
        }
        else if (startPos > _liveKvTokens.Count)
        {
            // Non-contiguous write leaves a gap in tracked live prefix; restart tracking cleanly.
            _liveKvTokens.Clear();
            return;
        }

        for (int i = 0; i < tokens.Length; i++)
        {
            _liveKvTokens.Add(tokens[i]);
        }
    }

    /// <summary>
    /// Computes the longest reusable prefix length in <paramref name="promptTokens"/> (always leaving
    /// at least the final prompt token to evaluate for next-token logits). For Hybrid SSM models
    /// (<paramref name="stateSnapshotBytes"/> &gt; 0), selects the longest LRU recurrent checkpoint that
    /// falls within the live KV longest common prefix.
    /// </summary>
    public int ComputeReusePlan(ReadOnlySpan<int> promptTokens, long stateSnapshotBytes, out PrefixCheckpoint? matchedCheckpoint)
        => ComputeReusePlan(promptTokens, stateSnapshotBytes, out matchedCheckpoint, out _);

    public int ComputeReusePlan(
        ReadOnlySpan<int> promptTokens,
        long stateSnapshotBytes,
        out PrefixCheckpoint? matchedCheckpoint,
        out bool requiresGpuSlotRestore)
    {
        matchedCheckpoint = null;
        requiresGpuSlotRestore = false;
        if (promptTokens.Length < 2)
            return 0;

        int maxReuseAllowed = promptTokens.Length - 1;
        int liveReuseLen = 0;
        PrefixCheckpoint? liveCkpt = null;

        if (_liveKvTokens.Count > 0)
        {
            int maxLive = Math.Min(_liveKvTokens.Count, maxReuseAllowed);
            int lcp = 0;
            while (lcp < maxLive && _liveKvTokens[lcp] == promptTokens[lcp])
                lcp++;

            if (lcp > 0)
            {
                if (stateSnapshotBytes == 0)
                {
                    liveReuseLen = lcp;
                }
                else
                {
                    PrefixCheckpoint? best = null;
                    for (int i = 0; i < _checkpoints.Count; i++)
                    {
                        var ckpt = _checkpoints[i];
                        int len = ckpt.Tokens.Length;
                        if (len == 0 || len > lcp)
                            continue;
                        if (best != null && len <= best.Tokens.Length)
                            continue;
                        if (ckpt.Tokens.AsSpan().SequenceEqual(promptTokens.Slice(0, len)))
                            best = ckpt;
                    }
                    if (best != null)
                    {
                        liveReuseLen = best.Tokens.Length;
                        liveCkpt = best;
                    }
                }
            }
        }

        int bestGpuLen = 0;
        PrefixCheckpoint? bestGpuCkpt = null;
        if (_gpuCache != null && _gpuCache.MaxGpuPrefixSlots > 0)
        {
            for (int i = 0; i < _checkpoints.Count; i++)
            {
                var ckpt = _checkpoints[i];
                if (ckpt.GpuSlotId < 0 || ckpt.Tokens.Length == 0)
                    continue;

                int candLen;
                if (stateSnapshotBytes == 0)
                {
                    int maxCand = Math.Min(ckpt.Tokens.Length, maxReuseAllowed);
                    int lcpC = 0;
                    while (lcpC < maxCand && ckpt.Tokens[lcpC] == promptTokens[lcpC])
                        lcpC++;
                    candLen = lcpC;
                }
                else
                {
                    int len = ckpt.Tokens.Length;
                    candLen = (len <= maxReuseAllowed && ckpt.Tokens.AsSpan().SequenceEqual(promptTokens.Slice(0, len)))
                        ? len
                        : 0;
                }

                if (candLen > bestGpuLen)
                {
                    bestGpuLen = candLen;
                    bestGpuCkpt = ckpt;
                }
            }
        }

        if (bestGpuCkpt != null && bestGpuLen > liveReuseLen)
        {
            bestGpuCkpt.LastUsedTick = ++_tick;
            matchedCheckpoint = bestGpuCkpt;
            requiresGpuSlotRestore = true;
            return bestGpuLen;
        }

        int bestRamLen = Math.Max(liveReuseLen, bestGpuLen);
        if (_diskStore != null)
        {
            int maxDiskLen = _diskStore.FindLongestMatchLength(promptTokens, maxReuseAllowed);
            if (maxDiskLen > bestRamLen)
            {
                if (_gpuCache != null && _gpuCache.MaxGpuPrefixSlots > 0 && _gpuCache.SupportsDiskPrefixSnapshot)
                {
                    while (_diskStore.TryLoadLongestMatch(promptTokens, maxReuseAllowed, minLengthExclusive: bestRamLen, out var diskPayload))
                    {
                        int slotId = AcquireFreeOrEvictGpuSlot(_gpuCache, _gpuCache.MaxGpuPrefixSlots);
                        if (slotId < 0)
                            break;

                        var gpuSnap = new GpuPrefixSlotSnapshot
                        {
                            TokenCount = diskPayload.Tokens.Length,
                            IsFp16Kv = (diskPayload.Header.Flags & DiskPrefixCacheStore.DiskCheckpointFlags.Fp16Kv) != 0,
                            KvBlob = diskPayload.KvBlob,
                            GdnBlob = diskPayload.GdnBlob,
                            PleBlob = diskPayload.PleBlob,
                            QsaBlob = diskPayload.QsaBlob,
                        };

                        if (_gpuCache.TryImportGpuPrefixSlot(slotId, in gpuSnap))
                        {
                            var promoted = new PrefixCheckpoint
                            {
                                Tokens = diskPayload.Tokens,
                                RecurrentState = Array.Empty<byte>(),
                                GpuSlotId = slotId,
                                LastUsedTick = ++_tick,
                                DiskBacked = true
                            };
                            _checkpoints.Add(promoted);
                            matchedCheckpoint = promoted;
                            requiresGpuSlotRestore = true;
                            return promoted.Tokens.Length;
                        }

                        _gpuCache.ReleaseGpuPrefixSlot(slotId);
                        _diskStore.InvalidateEntry(diskPayload.FileName, deleteFile: true);
                    }
                }
                else if (_gpuCache == null && stateSnapshotBytes > 0)
                {
                    while (_diskStore.TryLoadLongestMatch(promptTokens, maxReuseAllowed, minLengthExclusive: bestRamLen, out var diskPayload))
                    {
                        if (diskPayload.RecurrentBlob.Length == stateSnapshotBytes && diskPayload.RecurrentBlob.LongLength <= _maxBytes)
                        {
                            while (_cachedBytes + diskPayload.RecurrentBlob.LongLength > _maxBytes && _checkpoints.Count > 0)
                            {
                                int victim = FindLruVictimIndex();
                                if (_checkpoints[victim].GpuSlotId >= 0)
                                    _gpuCache?.ReleaseGpuPrefixSlot(_checkpoints[victim].GpuSlotId);
                                _cachedBytes -= _checkpoints[victim].RecurrentState.LongLength;
                                _checkpoints.RemoveAt(victim);
                            }

                            var promoted = new PrefixCheckpoint
                            {
                                Tokens = diskPayload.Tokens,
                                RecurrentState = diskPayload.RecurrentBlob,
                                GpuSlotId = -1,
                                LastUsedTick = ++_tick,
                                DiskBacked = true
                            };
                            _checkpoints.Add(promoted);
                            _cachedBytes += promoted.RecurrentState.LongLength;
                            matchedCheckpoint = promoted;
                            requiresGpuSlotRestore = false;
                            return promoted.Tokens.Length;
                        }

                        _diskStore.InvalidateEntry(diskPayload.FileName, deleteFile: true);
                    }
                }
            }
        }

        if (liveReuseLen > 0)
        {
            if (liveCkpt != null)
            {
                liveCkpt.LastUsedTick = ++_tick;
                matchedCheckpoint = liveCkpt;
                if (liveCkpt.RecurrentState.Length == 0 && liveCkpt.GpuSlotId >= 0)
                    requiresGpuSlotRestore = true;
            }
            return liveReuseLen;
        }

        return 0;
    }

    internal bool SaveGpuCheckpoint(IGpuPrefixCacheCapable gpuCache, int tokenCount)
    {
        int maxSlots = gpuCache.MaxGpuPrefixSlots;
        if (maxSlots <= 0 || tokenCount <= 0 || tokenCount > _liveKvTokens.Count)
            return false;

        for (int i = 0; i < _checkpoints.Count; i++)
        {
            var existing = _checkpoints[i];
            if (existing.Tokens.Length != tokenCount)
                continue;
            bool eq = true;
            for (int k = 0; k < tokenCount; k++)
            {
                if (existing.Tokens[k] != _liveKvTokens[k]) { eq = false; break; }
            }
            if (eq)
            {
                if (existing.GpuSlotId >= 0)
                {
                    if (!gpuCache.TrySaveGpuPrefixSlot(existing.GpuSlotId, tokenCount))
                        return false;
                    existing.LastUsedTick = ++_tick;
                    TryPersistGpuSlotToDisk(gpuCache, existing.GpuSlotId, existing);
                    return true;
                }
                int allocSlot = AcquireFreeOrEvictGpuSlot(gpuCache, maxSlots);
                if (allocSlot < 0 || !gpuCache.TrySaveGpuPrefixSlot(allocSlot, tokenCount))
                    return false;
                existing.GpuSlotId = allocSlot;
                existing.LastUsedTick = ++_tick;
                TryPersistGpuSlotToDisk(gpuCache, allocSlot, existing);
                return true;
            }
        }

        int slotId = AcquireFreeOrEvictGpuSlot(gpuCache, maxSlots);
        if (slotId < 0 || !gpuCache.TrySaveGpuPrefixSlot(slotId, tokenCount))
            return false;

        var added = new PrefixCheckpoint
        {
            Tokens = _liveKvTokens.GetRange(0, tokenCount).ToArray(),
            RecurrentState = Array.Empty<byte>(),
            GpuSlotId = slotId,
            LastUsedTick = ++_tick
        };
        _checkpoints.Add(added);
        TryPersistGpuSlotToDisk(gpuCache, slotId, added);
        return true;
    }

    private void TryPersistGpuSlotToDisk(IGpuPrefixCacheCapable gpuCache, int slotId, PrefixCheckpoint ckpt)
    {
        if (_diskStore == null || !gpuCache.SupportsDiskPrefixSnapshot)
            return;
        if (ckpt.DiskBacked && _diskStore.ContainsExact(ckpt.Tokens))
            return;
        if (!gpuCache.TryExportGpuPrefixSlot(slotId, out var snap) || snap.TokenCount != ckpt.Tokens.Length)
            return;

        var flags = snap.IsFp16Kv
            ? DiskPrefixCacheStore.DiskCheckpointFlags.Fp16Kv
            : DiskPrefixCacheStore.DiskCheckpointFlags.None;
        if (_diskStore.TrySave(
                ckpt.Tokens,
                flags,
                snap.KvBlob,
                snap.GdnBlob,
                snap.PleBlob,
                snap.QsaBlob,
                ReadOnlySpan<byte>.Empty))
        {
            ckpt.DiskBacked = true;
        }
    }

    private int AcquireFreeOrEvictGpuSlot(IGpuPrefixCacheCapable gpuCache, int maxSlots)
    {
        Span<bool> used = maxSlots <= 64 ? stackalloc bool[maxSlots] : new bool[maxSlots];
        int victimIdx = -1;
        long victimTick = long.MaxValue;
        for (int i = 0; i < _checkpoints.Count; i++)
        {
            int sid = _checkpoints[i].GpuSlotId;
            if (sid >= 0 && sid < maxSlots)
            {
                used[sid] = true;
                if (_checkpoints[i].LastUsedTick < victimTick)
                {
                    victimTick = _checkpoints[i].LastUsedTick;
                    victimIdx = i;
                }
            }
        }
        for (int s = 0; s < maxSlots; s++)
        {
            if (!used[s]) return s;
        }
        if (victimIdx < 0) return -1;
        int reusedSlot = _checkpoints[victimIdx].GpuSlotId;
        gpuCache.ReleaseGpuPrefixSlot(reusedSlot);
        if (_checkpoints[victimIdx].RecurrentState.Length == 0)
        {
            _checkpoints.RemoveAt(victimIdx);
        }
        else
        {
            _checkpoints[victimIdx].GpuSlotId = -1;
        }
        return reusedSlot;
    }

    public bool SaveCheckpoint(byte[] stateSnapshot)
    {
        if (stateSnapshot == null || stateSnapshot.Length == 0 || _liveKvTokens.Count == 0 || stateSnapshot.LongLength > _maxBytes)
            return false;

        int n = _liveKvTokens.Count;
        for (int i = 0; i < _checkpoints.Count; i++)
        {
            var existing = _checkpoints[i];
            if (existing.Tokens.Length != n)
                continue;
            bool eq = true;
            for (int k = 0; k < n; k++)
            {
                if (existing.Tokens[k] != _liveKvTokens[k])
                {
                    eq = false;
                    break;
                }
            }
            if (eq)
            {
                _cachedBytes += stateSnapshot.LongLength - existing.RecurrentState.LongLength;
                existing.RecurrentState = stateSnapshot;
                existing.LastUsedTick = ++_tick;
                return true;
            }
        }

        while (_cachedBytes + stateSnapshot.LongLength > _maxBytes && _checkpoints.Count > 0)
        {
            int victim = FindLruVictimIndex();
            if (_checkpoints[victim].GpuSlotId >= 0)
                _gpuCache?.ReleaseGpuPrefixSlot(_checkpoints[victim].GpuSlotId);
            _cachedBytes -= _checkpoints[victim].RecurrentState.LongLength;
            _checkpoints.RemoveAt(victim);
        }

        var added = new PrefixCheckpoint
        {
            Tokens = _liveKvTokens.ToArray(),
            RecurrentState = stateSnapshot,
            LastUsedTick = ++_tick
        };
        _checkpoints.Add(added);
        _cachedBytes += stateSnapshot.LongLength;

        if (_diskStore != null && _gpuCache == null && !_diskStore.ContainsExact(added.Tokens))
        {
            if (_diskStore.TrySave(
                    added.Tokens,
                    DiskPrefixCacheStore.DiskCheckpointFlags.None,
                    ReadOnlySpan<byte>.Empty,
                    ReadOnlySpan<byte>.Empty,
                    ReadOnlySpan<byte>.Empty,
                    ReadOnlySpan<byte>.Empty,
                    stateSnapshot))
            {
                added.DiskBacked = true;
            }
        }
        return true;
    }

    public byte[] AcquireSnapshotBuffer(long stateSnapshotBytes)
    {
        int len = checked((int)stateSnapshotBytes);
        int n = _liveKvTokens.Count;
        for (int i = 0; i < _checkpoints.Count; i++)
        {
            var existing = _checkpoints[i];
            if (existing.Tokens.Length == n && existing.RecurrentState.Length == len)
            {
                bool eq = true;
                for (int k = 0; k < n; k++)
                {
                    if (existing.Tokens[k] != _liveKvTokens[k]) { eq = false; break; }
                }
                if (eq) return existing.RecurrentState;
            }
        }

        if (_cachedBytes + len > _maxBytes && _checkpoints.Count > 0)
        {
            int victim = FindLruVictimIndex();
            byte[] reused = _checkpoints[victim].RecurrentState;
            _cachedBytes -= reused.LongLength;
            _checkpoints.RemoveAt(victim);
            if (reused.Length == len) return reused;
        }

        return new byte[len];
    }

    private int FindLruVictimIndex()
    {
        int victim = 0;
        for (int i = 1; i < _checkpoints.Count; i++)
        {
            if (_checkpoints[i].LastUsedTick < _checkpoints[victim].LastUsedTick)
                victim = i;
        }
        return victim;
    }

    /// <summary>
    /// Finds the end of the first ChatML/Llama turn delimiter (<c>&lt;|im_end|&gt;</c> or <c>&lt;|eot_id|&gt;</c>,
    /// including a single trailing newline token if present) so Hybrid SSM sessions can checkpoint the
    /// static system-prompt state on Turn 1.
    /// </summary>
    public static int FindSystemBoundary(ReadOnlySpan<int> promptTokens, BpeTokenizer tokenizer)
    {
        int imEndId = tokenizer.TryGetTokenId("<|im_end|>", out int id1) ? id1 : -1;
        int eotId = tokenizer.TryGetTokenId("<|eot_id|>", out int id2) ? id2 : -1;
        int gemma4TurnId = tokenizer.TryGetTokenId("<turn|>", out int id3) ? id3 : -1;
        int gemma2TurnId = tokenizer.TryGetTokenId("<end_of_turn>", out int id4) ? id4 : -1;
        if (imEndId < 0 && eotId < 0 && gemma4TurnId < 0 && gemma2TurnId < 0)
            return -1;

        int nlToken = -1;
        if (tokenizer.TryGetTokenId("\n", out int nlDirect))
        {
            nlToken = nlDirect;
        }
        else
        {
            int[] nlEncoded = tokenizer.Encode("\n");
            if (nlEncoded.Length == 1) nlToken = nlEncoded[0];
        }

        for (int i = 0; i < promptTokens.Length; i++)
        {
            int tok = promptTokens[i];
            if (i >= 8 && (tok == imEndId || tok == eotId || tok == gemma4TurnId || tok == gemma2TurnId))
            {
                int boundary = i + 1;
                if (nlToken >= 0 && boundary < promptTokens.Length && promptTokens[boundary] == nlToken)
                {
                    boundary++;
                }
                return boundary < promptTokens.Length ? boundary : -1;
            }
        }

        return -1;
    }
}
