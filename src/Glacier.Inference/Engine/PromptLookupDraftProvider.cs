namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

/// <summary>
/// High-speed O(1) LZ77 hash-chain prompt-lookup draft provider modeled after Strix's <c>PromptLookupIndex</c>
/// (<c>mtp_speculator.cpp</c>). Maintains 4-gram, 3-gram, and optional 2-gram backward-linked hash chains with
/// incremental append sync, bounded chain probes, backward match extension, stop-token boundary guards, and
/// Strix-compatible streak/cold-probe helpers.
/// </summary>
public sealed class PromptLookupDraftProvider : IDraftProvider
{
    private const int HashBits = 17;
    private const int HashSize = 1 << HashBits;
    private const int HashMask = HashSize - 1;
    private const int MaxChainWalk = 32;
    private const int MaxBackwardExtension = 12;

    private readonly int _minMatchLength;
    private readonly int _maxMatchLength;

    private readonly int[] _head4 = new int[HashSize];
    private readonly int[] _head3 = new int[HashSize];
    private readonly int[]? _head2;

    private int[] _tokens = new int[4096];
    private int[] _prev4 = new int[4096];
    private int[] _prev3 = new int[4096];
    private int[]? _prev2;
    private int _indexedLen;

    private HashSet<int>? _stopTokens;

    public int MinMatchLength => _minMatchLength;
    public int MaxMatchLength => _maxMatchLength;

    /// <summary>Current number of indexed tokens in the hash chains.</summary>
    public int IndexedLength => _indexedLen;

    /// <summary>Consecutive verification rounds where lookup produced >= 1 accepted token.</summary>
    public int LookupHitStreak { get; private set; }

    /// <summary>Consecutive verification rounds where lookup failed or yielded 0 accepted tokens.</summary>
    public int LookupMissStreak { get; private set; }

    /// <summary>
    /// Initializes a new instance of <see cref="PromptLookupDraftProvider"/>.
    /// </summary>
    public PromptLookupDraftProvider(int minMatchLength = 2, int maxMatchLength = 4)
    {
        if (minMatchLength < 1)
            throw new ArgumentOutOfRangeException(nameof(minMatchLength), "Min match length must be >= 1");
        if (maxMatchLength < minMatchLength)
            throw new ArgumentOutOfRangeException(nameof(maxMatchLength), "Max match length must be >= min match length");

        _minMatchLength = minMatchLength;
        _maxMatchLength = maxMatchLength;

        Array.Fill(_head4, -1);
        Array.Fill(_head3, -1);
        if (_minMatchLength <= 2)
        {
            _head2 = new int[HashSize];
            _prev2 = new int[4096];
            Array.Fill(_head2, -1);
        }
    }

    /// <summary>Configures optional stop/EOS token IDs that terminate copied continuations.</summary>
    public void SetStopTokens(ReadOnlySpan<int> stopTokenIds)
    {
        if (stopTokenIds.IsEmpty)
        {
            _stopTokens = null;
            return;
        }
        _stopTokens ??= new HashSet<int>(stopTokenIds.Length);
        _stopTokens.Clear();
        for (int i = 0; i < stopTokenIds.Length; i++)
        {
            _stopTokens.Add(stopTokenIds[i]);
        }
    }

    public void Reset()
    {
        _indexedLen = 0;
        LookupHitStreak = 0;
        LookupMissStreak = 0;
        Array.Fill(_head4, -1);
        Array.Fill(_head3, -1);
        if (_head2 != null)
        {
            Array.Fill(_head2, -1);
        }
    }

    /// <summary>Appends a single token incrementally into the O(1) hash chains.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void PushToken(int token)
    {
        int n = _indexedLen;
        if (n >= _tokens.Length)
        {
            GrowBuffers(Math.Max(_tokens.Length * 2, n + 1));
        }

        _tokens[n] = token;
        _prev4[n] = -1;
        _prev3[n] = -1;
        if (_prev2 != null) _prev2[n] = -1;

        if (n >= 3)
        {
            uint h4 = Hash4(_tokens[n - 3], _tokens[n - 2], _tokens[n - 1], token);
            _prev4[n] = _head4[h4];
            _head4[h4] = n;
        }
        if (n >= 2)
        {
            uint h3 = Hash3(_tokens[n - 2], _tokens[n - 1], token);
            _prev3[n] = _head3[h3];
            _head3[h3] = n;
        }
        if (_head2 != null && _prev2 != null && n >= 1)
        {
            uint h2 = Hash2(_tokens[n - 1], token);
            _prev2[n] = _head2[h2];
            _head2[h2] = n;
        }

        _indexedLen = n + 1;
    }

    /// <summary>Appends a span of tokens incrementally into the O(1) hash chains.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void PushTokens(ReadOnlySpan<int> tokens)
    {
        if (tokens.IsEmpty) return;
        int needed = _indexedLen + tokens.Length;
        if (needed > _tokens.Length)
        {
            GrowBuffers(Math.Max(_tokens.Length * 2, needed));
        }

        int n = _indexedLen;
        for (int i = 0; i < tokens.Length; i++, n++)
        {
            int tok = tokens[i];
            _tokens[n] = tok;
            _prev4[n] = -1;
            _prev3[n] = -1;
            if (_prev2 != null) _prev2[n] = -1;

            if (n >= 3)
            {
                uint h4 = Hash4(_tokens[n - 3], _tokens[n - 2], _tokens[n - 1], tok);
                _prev4[n] = _head4[h4];
                _head4[h4] = n;
            }
            if (n >= 2)
            {
                uint h3 = Hash3(_tokens[n - 2], _tokens[n - 1], tok);
                _prev3[n] = _head3[h3];
                _head3[h3] = n;
            }
            if (_head2 != null && _prev2 != null && n >= 1)
            {
                uint h2 = Hash2(_tokens[n - 1], tok);
                _prev2[n] = _head2[h2];
                _head2[h2] = n;
            }
        }
        _indexedLen = n;
    }

    /// <summary>
    /// Ensures the internal hash index mirrors <paramref name="tokens"/> without re-indexing an already-cached prefix.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void SyncHistory(ReadOnlySpan<int> tokens)
    {
        if (_indexedLen > 0 && tokens.Length >= _indexedLen)
        {
            if (tokens.Slice(0, _indexedLen).SequenceEqual(_tokens.AsSpan(0, _indexedLen)))
            {
                if (tokens.Length > _indexedLen)
                {
                    PushTokens(tokens.Slice(_indexedLen));
                }
                return;
            }
        }

        // Context changed or rewound: rebuild cleanly while preserving streak telemetry.
        _indexedLen = 0;
        Array.Fill(_head4, -1);
        Array.Fill(_head3, -1);
        if (_head2 != null) Array.Fill(_head2, -1);
        PushTokens(tokens);
    }

    public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens) =>
        DraftWithMatchLength(tokens, maxDraftTokens, draftTokens, out _);

    /// <summary>
    /// Searches for the longest/most-recent matching n-gram suffix using O(1) LZ77 hash chains,
    /// writes continuation candidate tokens to <paramref name="draftTokens"/>, and outputs the matched N-gram length.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int DraftWithMatchLength(
        ReadOnlySpan<int> tokens,
        int maxDraftTokens,
        Span<int> draftTokens,
        out int matchedNgramLength)
    {
        return DraftWithPolicy(
            tokens,
            maxDraftTokens,
            draftTokens,
            allow3Gram: _minMatchLength <= 3,
            allow2Gram: _minMatchLength <= 2,
            syncHistory: true,
            out matchedNgramLength);
    }

    /// <summary>
    /// Queries already-indexed tokens (<see cref="PushToken"/>/<see cref="PushTokens"/>) in strict O(1) time
    /// without scanning <paramref name="maxDraftTokens"/> history.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int LookupIncremental(
        int maxDraftTokens,
        Span<int> draftTokens,
        bool allow3Gram,
        bool allow2Gram,
        out int matchedNgramLength)
    {
        return DraftWithPolicy(
            _tokens.AsSpan(0, _indexedLen),
            maxDraftTokens,
            draftTokens,
            allow3Gram,
            allow2Gram,
            syncHistory: false,
            out matchedNgramLength);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal int DraftWithPolicy(
        ReadOnlySpan<int> tokens,
        int maxDraftTokens,
        Span<int> draftTokens,
        bool allow3Gram,
        bool allow2Gram,
        bool syncHistory,
        out int matchedNgramLength)
    {
        matchedNgramLength = 0;
        if (tokens.Length <= _minMatchLength || maxDraftTokens <= 0 || draftTokens.IsEmpty)
            return 0;

        if (syncHistory)
        {
            SyncHistory(tokens);
        }

        int n = _indexedLen;
        if (n <= _minMatchLength)
            return 0;

        int maxAllowedMatch = Math.Min(Math.Max(MaxBackwardExtension, _maxMatchLength), n / 2);
        if (maxAllowedMatch < _minMatchLength)
            return 0;

        int bestEnd = -1;
        int bestLen = 0;

        // 1. Primary 4-gram hash chain + backward match extension up to maxAllowedMatch (Strix PromptLookupIndex).
        if (maxAllowedMatch >= 4 && n >= 8)
        {
            int t0 = _tokens[n - 4];
            int t1 = _tokens[n - 3];
            int t2 = _tokens[n - 2];
            int t3 = _tokens[n - 1];
            uint h4 = Hash4(t0, t1, t2, t3);

            int steps = 0;
            for (int c = _head4[h4]; c >= 3 && steps < MaxChainWalk; c = _prev4[c], steps++)
            {
                if (c + 4 >= n)
                    continue; // Avoid matching self or overlapping suffix

                if (_tokens[c - 3] != t0 || _tokens[c - 2] != t1 || _tokens[c - 1] != t2 || _tokens[c] != t3)
                    continue;

                int ext = 4;
                int limit = Math.Min(maxAllowedMatch, Math.Min(c + 1, n - 1 - c));
                while (ext < limit && _tokens[c - ext] == _tokens[n - 1 - ext])
                {
                    ext++;
                }

                // Only accept match if non-overlapping continuation exists (followStart < n - ext)
                int availableCheck = (n - ext) - (c + 1);
                while (ext > 4 && availableCheck <= 0)
                {
                    ext--;
                    availableCheck = (n - ext) - (c + 1);
                }

                if (availableCheck > 0 && ext > bestLen)
                {
                    bestLen = ext;
                    bestEnd = c;
                    if (bestLen >= 8 && bestLen >= _maxMatchLength)
                        break;
                }
            }
        }

        // 2. Fallback 3-gram hash chain when no >=4-gram match found and 3-gram allowed.
        if (bestEnd < 0 && allow3Gram && _minMatchLength <= 3 && maxAllowedMatch >= 3 && n >= 6)
        {
            int t0 = _tokens[n - 3];
            int t1 = _tokens[n - 2];
            int t2 = _tokens[n - 1];
            uint h3 = Hash3(t0, t1, t2);

            int steps = 0;
            for (int c = _head3[h3]; c >= 2 && steps < MaxChainWalk; c = _prev3[c], steps++)
            {
                if ((n - 3) - (c + 1) <= 0)
                    continue;

                if (_tokens[c - 2] == t0 && _tokens[c - 1] == t1 && _tokens[c] == t2)
                {
                    bestEnd = c;
                    bestLen = 3;
                    break;
                }
            }
        }

        // 3. Optional 2-gram hash chain when minMatchLength <= 2.
        if (bestEnd < 0 && allow2Gram && _minMatchLength <= 2 && _head2 != null && _prev2 != null && maxAllowedMatch >= 2 && n >= 4)
        {
            int t0 = _tokens[n - 2];
            int t1 = _tokens[n - 1];
            uint h2 = Hash2(t0, t1);

            int steps = 0;
            for (int c = _head2[h2]; c >= 1 && steps < MaxChainWalk; c = _prev2[c], steps++)
            {
                if ((n - 2) - (c + 1) <= 0)
                    continue;

                if (_tokens[c - 1] == t0 && _tokens[c] == t1)
                {
                    bestEnd = c;
                    bestLen = 2;
                    break;
                }
            }
        }

        // 4. Optional 1-gram fallback only if explicitly requested via minMatchLength == 1.
        if (bestEnd < 0 && _minMatchLength == 1 && n >= 3)
        {
            int t0 = _tokens[n - 1];
            for (int c = n - 3; c >= 0; c--)
            {
                if (_tokens[c] == t0)
                {
                    bestEnd = c;
                    bestLen = 1;
                    break;
                }
            }
        }

        if (bestEnd < 0 || bestLen < _minMatchLength)
            return 0;

        int followStart = bestEnd + 1;
        int available = (n - bestLen) - followStart;
        if (available <= 0)
            return 0;

        int cap = Math.Min(maxDraftTokens, Math.Min(available, draftTokens.Length));
        int written = 0;
        if (_stopTokens == null || _stopTokens.Count == 0)
        {
            _tokens.AsSpan(followStart, cap).CopyTo(draftTokens);
            written = cap;
        }
        else
        {
            for (int i = 0; i < cap; i++)
            {
                int tok = _tokens[followStart + i];
                if (_stopTokens.Contains(tok))
                    break;
                draftTokens[written++] = tok;
            }
        }

        if (written == 0)
            return 0;

        matchedNgramLength = bestLen;
        return written;
    }

    public void OnVerificationResult(int draftedCount, int acceptedCount, double roundElapsedMs)
    {
        if (draftedCount <= 0)
            return;

        if (acceptedCount > 0)
        {
            LookupHitStreak++;
            LookupMissStreak = 0;
        }
        else
        {
            LookupHitStreak = 0;
            LookupMissStreak++;
        }
    }

    private void GrowBuffers(int newCap)
    {
        Array.Resize(ref _tokens, newCap);
        Array.Resize(ref _prev4, newCap);
        Array.Resize(ref _prev3, newCap);
        if (_prev2 != null)
        {
            Array.Resize(ref _prev2, newCap);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Hash4(int a, int b, int c, int d)
    {
        unchecked
        {
            uint h = (uint)a * 2654435761u;
            h = (h ^ (uint)b) * 2246822519u;
            h = (h ^ (uint)c) * 3266489917u;
            h = (h ^ (uint)d) * 668265263u;
            h ^= h >> 15;
            return h & HashMask;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Hash3(int a, int b, int c)
    {
        unchecked
        {
            uint h = (uint)a * 2654435761u;
            h = (h ^ (uint)b) * 2246822519u;
            h = (h ^ (uint)c) * 3266489917u;
            h ^= h >> 15;
            return h & HashMask;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Hash2(int a, int b)
    {
        unchecked
        {
            uint h = (uint)a * 2654435761u;
            h = (h ^ (uint)b) * 2246822519u;
            h ^= h >> 15;
            return h & HashMask;
        }
    }

    public void Dispose()
    {
        // Pure managed buffers
    }
}
