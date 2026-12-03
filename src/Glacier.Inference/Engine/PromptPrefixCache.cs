namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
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
        public long LastUsedTick { get; set; }
    }

    private readonly long _maxBytes;
    private readonly List<int> _liveKvTokens = new();
    private readonly List<PrefixCheckpoint> _checkpoints = new();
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

    public void ClearLiveTokens() => _liveKvTokens.Clear();

    public void ClearAll()
    {
        _liveKvTokens.Clear();
        _checkpoints.Clear();
        _cachedBytes = 0;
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
    {
        matchedCheckpoint = null;
        if (promptTokens.Length < 2 || _liveKvTokens.Count == 0)
            return 0;

        int maxReuse = Math.Min(_liveKvTokens.Count, promptTokens.Length - 1);
        int lcp = 0;
        while (lcp < maxReuse && _liveKvTokens[lcp] == promptTokens[lcp])
        {
            lcp++;
        }

        if (lcp == 0)
            return 0;

        if (stateSnapshotBytes == 0)
            return lcp;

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
            {
                best = ckpt;
            }
        }

        if (best == null)
            return 0;

        best.LastUsedTick = ++_tick;
        matchedCheckpoint = best;
        return best.Tokens.Length;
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
            _cachedBytes -= _checkpoints[victim].RecurrentState.LongLength;
            _checkpoints.RemoveAt(victim);
        }

        _checkpoints.Add(new PrefixCheckpoint
        {
            Tokens = _liveKvTokens.ToArray(),
            RecurrentState = stateSnapshot,
            LastUsedTick = ++_tick
        });
        _cachedBytes += stateSnapshot.LongLength;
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
