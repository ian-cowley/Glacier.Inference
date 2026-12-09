namespace Glacier.Inference.Sampling;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

/// <summary>
/// Configurable sampling parameters for autoregressive generation.
/// </summary>
public sealed class SamplingOptions
{
    public float Temperature { get; set; } = 0.7f;
    public float TopP { get; set; } = 0.9f;
    public int TopK { get; set; } = 40;
    public float RepetitionPenalty { get; set; } = 1.1f;
    public int MaxTokens { get; set; } = 512;
    public bool EnableReasoningLoopGuard { get; set; } = true;
    public float LoopRecoveryRepetitionPenalty { get; set; } = 1.35f;
    public int MaxReasoningTokens { get; set; } = 0;
    public int ThinkTokenId { get; set; } = -1;
    public int EndThinkTokenId { get; set; } = -1;

    /// <summary>
    /// Minimum period length checked by the periodic reasoning-loop detector.
    /// Defaults to 1 (detects single-token loops and multi-token cycles).
    /// Set to 2 as an explicit opt-in to ignore single-token punctuation artifacts (e.g. "...", "---").
    /// </summary>
    public int ReasoningLoopMinPeriod { get; set; } = 1;

    /// <summary>
    /// Alias for <see cref="ReasoningLoopMinPeriod"/>.
    /// </summary>
    public int LoopMinPeriod
    {
        get => ReasoningLoopMinPeriod;
        set => ReasoningLoopMinPeriod = value;
    }

    public static SamplingOptions Greedy => new()
    {
        Temperature = 0.0f,
        TopP = 1.0f,
        TopK = 1,
        RepetitionPenalty = 1.0f
    };
}

/// <summary>
/// High-performance token sampler supporting Greedy, Temperature, Top-K, Top-P, Repetition Penalty,
/// NaN/Inf Logit Sanitization, and Periodic Reasoning Loop Detection &amp; Recovery.
/// Instances are NOT thread-safe (they own a <see cref="Random"/>); use one sampler per generation stream.
/// </summary>
public sealed class Sampler
{
    /// <summary>Temperatures at or below this value are treated as greedy decoding.</summary>
    public const float GreedyTemperatureThreshold = 0.001f;

    private readonly Random _random;
    private bool _hasGumbelContext;
    private int _gumbelSeed;
    private int _gumbelBasePos;

    public Random Rng => _random;
    public bool HasGumbelContext => _hasGumbelContext;
    public int GumbelSeed => _gumbelSeed;
    public int GumbelBasePos => _gumbelBasePos;

    public Sampler(int? seed = null)
    {
        _random = seed.HasValue ? new Random(seed.Value) : new Random();
    }

    public void SetGumbelContext(int seed, int basePos)
    {
        _hasGumbelContext = true;
        _gumbelSeed = seed;
        _gumbelBasePos = basePos;
    }

    public void ClearGumbelContext()
    {
        _hasGumbelContext = false;
    }

    /// <summary>
    /// Samples a token index from a normalized probability distribution, using deterministic coupled Gumbel-max
    /// when a Gumbel context is active on this sampler, or standard RNG otherwise.
    /// </summary>
    public int SampleDistribution(ReadOnlySpan<float> probs, int slotOffset = 0)
    {
        if (_hasGumbelContext)
            return SampleGumbelMaxFromDistribution(probs, _gumbelSeed, _gumbelBasePos + slotOffset);
        return SampleFromDistribution(probs, _random);
    }

    /// <summary>
    /// Computes a deterministic uniform draw strictly in (0, 1) using 23 hash bits keyed by (seed, pos, tokenId).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DeterministicUniform23(int seed, int pos, int tokenId)
    {
        unchecked
        {
            ulong h = ((ulong)(uint)seed << 32) | (uint)pos;
            h ^= (ulong)(uint)tokenId * 0x9E3779B97F4A7C15UL;
            h += 0x9E3779B97F4A7C15UL;
            h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9UL;
            h = (h ^ (h >> 27)) * 0x94D049BB133111EBUL;
            h ^= h >> 31;
            uint mant23 = (uint)(h >> 41);
            return BitConverter.UInt32BitsToSingle(0x3F800000u | mant23) - (1.0f - (0.5f / 8388608.0f));
        }
    }

    /// <summary>
    /// Computes a deterministic standard Gumbel(0, 1) variate keyed by (seed, pos, tokenId) using 23 hash bits.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DeterministicGumbel(int seed, int pos, int tokenId)
    {
        unchecked
        {
            ulong h = ((ulong)(uint)seed << 32) | (uint)pos;
            h ^= (ulong)(uint)tokenId * 0x9E3779B97F4A7C15UL;
            h += 0x9E3779B97F4A7C15UL;
            h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9UL;
            h = (h ^ (h >> 27)) * 0x94D049BB133111EBUL;
            h ^= h >> 31;
            uint mant23 = (uint)(h >> 41);
            double u = (mant23 + 0.5) / 8388608.0;
            return (float)(-Math.Log(-Math.Log(u)));
        }
    }

    /// <summary>
    /// Sanitizes raw logits in-place against NaN and +/-Infinity (which can arise in extreme sub-3-bit
    /// MoE quantizations or uninitialized residual lanes). Returns the number of non-finite entries repaired.
    /// </summary>
    public static int SanitizeLogits(Span<float> logits)
    {
        int repaired = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            float v = logits[i];
            if (!float.IsFinite(v))
            {
                logits[i] = float.IsPositiveInfinity(v) ? 1e4f : -1e9f;
                repaired++;
            }
        }
        return repaired;
    }

    /// <summary>
    /// Clamps logits to enforce a reasoning token budget: penalizes continuation tokens
    /// by 50.0 and biases the closing thinking tag by +20.0 to force transition to final answer.
    /// </summary>
    public static void ClampReasoningLogits(Span<float> logits, int endThinkTokenId, float penalty = 50.0f, float bias = 20.0f)
    {
        if ((uint)endThinkTokenId >= (uint)logits.Length) return;
        for (int i = 0; i < logits.Length; i++)
        {
            if (i != endThinkTokenId)
                logits[i] -= penalty;
        }
        logits[endThinkTokenId] += bias;
    }

    /// <summary>
    /// Detects periodic reasoning / code-generation loops in the tail of <paramref name="recentTokens"/>
    /// (e.g., a sequence of period <c>P in [minPeriod, maxPeriod]</c> repeating at least <paramref name="minRepeats"/> times).
    /// Returns the detected period length, or <c>0</c> if no periodic loop is present.
    /// </summary>
    public static int DetectPeriodicReasoningLoop(
        ReadOnlySpan<int> recentTokens,
        int minPeriod = 1,
        int maxPeriod = 64,
        int minRepeats = 3)
    {
        if (minPeriod < 1 || maxPeriod < minPeriod || minRepeats < 2)
            return 0;

        int n = recentTokens.Length;
        int maxCheckPeriod = Math.Min(maxPeriod, n / minRepeats);
        for (int p = minPeriod; p <= maxCheckPeriod; p++)
        {
            int requiredLen = p * minRepeats;
            int start = n - requiredLen;
            bool matches = true;
            for (int r = 1; r < minRepeats && matches; r++)
            {
                int baseOffset = n - p;
                int repOffset = start + (r - 1) * p;
                for (int k = 0; k < p; k++)
                {
                    if (recentTokens[repOffset + k] != recentTokens[baseOffset + k])
                    {
                        matches = false;
                        break;
                    }
                }
            }

            if (matches)
                return p;
        }

        return 0;
    }

    internal static void ValidateOptions(SamplingOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.Temperature < 0f || float.IsNaN(options.Temperature))
            throw new ArgumentOutOfRangeException(nameof(options), options.Temperature, "Temperature must be non-negative.");
        if (options.TopP < 0f || options.TopP > 1f || float.IsNaN(options.TopP))
            throw new ArgumentOutOfRangeException(nameof(options), options.TopP, "TopP must be between 0.0 and 1.0.");
        if (options.RepetitionPenalty <= 0f || float.IsNaN(options.RepetitionPenalty))
            throw new ArgumentOutOfRangeException(nameof(options), options.RepetitionPenalty, "RepetitionPenalty must be greater than zero.");
    }

    internal static void PrepareRepetitionPenaltyWindow(
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        int vocabSize,
        out float effectivePenalty,
        Span<int> uniqueIdsOut,
        out int uniqueCount)
    {
        effectivePenalty = options.RepetitionPenalty;
        ReadOnlySpan<int> penaltyWindow = recentTokens;

        if (options.EnableReasoningLoopGuard && !recentTokens.IsEmpty)
        {
            int loopPeriod = DetectPeriodicReasoningLoop(recentTokens, minPeriod: options.ReasoningLoopMinPeriod);
            if (loopPeriod > 0)
            {
                effectivePenalty = Math.Max(effectivePenalty, options.LoopRecoveryRepetitionPenalty);
                int windowLen = Math.Min(recentTokens.Length, loopPeriod * 3);
                penaltyWindow = recentTokens.Slice(recentTokens.Length - windowLen, windowLen);
            }
        }

        uniqueCount = 0;
        if (effectivePenalty == 1.0f || penaltyWindow.IsEmpty || uniqueIdsOut.IsEmpty)
            return;

        if (penaltyWindow.Length <= 128)
        {
            for (int i = 0; i < penaltyWindow.Length && uniqueCount < uniqueIdsOut.Length; i++)
            {
                int tid = penaltyWindow[i];
                if ((uint)tid >= (uint)vocabSize) continue;
                bool seen = false;
                for (int j = 0; j < uniqueCount; j++)
                {
                    if (uniqueIdsOut[j] == tid)
                    {
                        seen = true;
                        break;
                    }
                }
                if (!seen) uniqueIdsOut[uniqueCount++] = tid;
            }
            return;
        }

        int bitSetWords = (vocabSize + 63) / 64;
        ulong[]? rentedBitSet = null;
        Span<ulong> bitSet = bitSetWords <= 512
            ? stackalloc ulong[bitSetWords]
            : (rentedBitSet = ArrayPool<ulong>.Shared.Rent(bitSetWords)).AsSpan(0, bitSetWords);
        bitSet.Clear();
        try
        {
            for (int i = 0; i < penaltyWindow.Length && uniqueCount < uniqueIdsOut.Length; i++)
            {
                int tid = penaltyWindow[i];
                if ((uint)tid >= (uint)vocabSize) continue;
                int wordIdx = tid >> 6;
                ulong bitMask = 1UL << (tid & 63);
                if ((bitSet[wordIdx] & bitMask) == 0)
                {
                    bitSet[wordIdx] |= bitMask;
                    uniqueIdsOut[uniqueCount++] = tid;
                }
            }
        }
        finally
        {
            if (rentedBitSet != null) ArrayPool<ulong>.Shared.Return(rentedBitSet);
        }
    }

    internal int SampleFromShortlist(
        ReadOnlySpan<int> candidateIds,
        ReadOnlySpan<float> candidateLogits,
        SamplingOptions options)
    {
        int count = Math.Min(candidateIds.Length, candidateLogits.Length);
        if (count <= 0) throw new ArgumentException("Shortlist must not be empty.", nameof(candidateIds));

        (int Id, float Logit)[]? rented = null;
        Span<(int Id, float Logit)> candidates = count <= 256
            ? stackalloc (int, float)[count]
            : (rented = ArrayPool<(int Id, float Logit)>.Shared.Rent(count)).AsSpan(0, count);
        try
        {
            for (int i = 0; i < count; i++)
            {
                candidates[i] = (candidateIds[i], candidateLogits[i]);
            }
            candidates.Sort(default(LogitDescendingIdAscendingComparer));

            int k = options.TopK <= 0 ? count : Math.Min(options.TopK, count);
            float invTemp = 1.0f / options.Temperature;
            for (int i = 0; i < k; i++)
            {
                candidates[i].Logit *= invTemp;
            }

            float maxLogit = candidates[0].Logit;
            float sumExp = 0f;
            for (int i = 0; i < k; i++)
            {
                float exp = MathF.Exp(candidates[i].Logit - maxLogit);
                candidates[i].Logit = exp;
                sumExp += exp;
            }

            if (!(sumExp > 0f) || !float.IsFinite(sumExp))
                return candidates[0].Id;

            float invSum = 1.0f / sumExp;
            float cumProb = 0f;
            int activeCount = 0;
            for (int i = 0; i < k; i++)
            {
                float prob = candidates[i].Logit * invSum;
                candidates[i].Logit = prob;
                cumProb += prob;
                activeCount++;
                if (cumProb >= options.TopP) break;
            }

            float r = (float)_random.NextDouble() * cumProb;
            float acc = 0f;
            for (int i = 0; i < activeCount; i++)
            {
                acc += candidates[i].Logit;
                if (r <= acc) return candidates[i].Id;
            }
            return candidates[0].Id;
        }
        finally
        {
            if (rented != null) ArrayPool<(int Id, float Logit)>.Shared.Return(rented);
        }
    }

    private readonly struct LogitDescendingIdAscendingComparer : IComparer<(int Id, float Logit)>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int Compare((int Id, float Logit) x, (int Id, float Logit) y)
        {
            int cmp = y.Logit.CompareTo(x.Logit);
            return cmp != 0 ? cmp : x.Id.CompareTo(y.Id);
        }
    }

    /// <summary>
    /// Samples a next token from raw logits.
    /// NOTE: when a repetition penalty applies, <paramref name="logits"/> is modified in place.
    /// A <c>TopK</c> of 0 or less disables top-K filtering.
    /// </summary>
    public int Sample(Span<float> logits, SamplingOptions options, ReadOnlySpan<int> recentTokens = default)
    {
        ValidateOptions(options);
        if (logits.IsEmpty) throw new ArgumentException("Logits must not be empty.", nameof(logits));

        int vocabSize = logits.Length;

        // Guard against NaN/Inf logits before top-K / greedy selection
        SanitizeLogits(logits);

        float effectivePenalty = options.RepetitionPenalty;
        ReadOnlySpan<int> penaltyWindow = recentTokens;

        if (options.EnableReasoningLoopGuard && !recentTokens.IsEmpty)
        {
            int loopPeriod = DetectPeriodicReasoningLoop(recentTokens, minPeriod: options.ReasoningLoopMinPeriod);
            if (loopPeriod > 0)
            {
                effectivePenalty = Math.Max(effectivePenalty, options.LoopRecoveryRepetitionPenalty);
                int windowLen = Math.Min(recentTokens.Length, loopPeriod * 3);
                penaltyWindow = recentTokens.Slice(recentTokens.Length - windowLen, windowLen);
            }
        }

        // Apply repetition penalty (each token in penaltyWindow is penalized at most once)
        if (effectivePenalty != 1.0f && !penaltyWindow.IsEmpty)
        {
            ApplyRepetitionPenalty(logits, penaltyWindow, effectivePenalty);
        }

        // Greedy sampling if temperature is (near) zero or TopK == 1
        if (options.Temperature <= GreedyTemperatureThreshold || options.TopK == 1)
        {
            int bestId = 0;
            float bestLogit = float.NegativeInfinity;
            for (int i = 0; i < vocabSize; i++)
            {
                // NaN compares false, so NaN logits are never selected.
                if (logits[i] > bestLogit)
                {
                    bestLogit = logits[i];
                    bestId = i;
                }
            }
            return bestId;
        }

        // TopK <= 0 means "disabled": consider the full vocabulary.
        int k = options.TopK <= 0 ? vocabSize : Math.Min(options.TopK, vocabSize);
        (int Id, float Logit)[]? rented = null;
        Span<(int Id, float Logit)> candidates = k <= 128
            ? stackalloc (int, float)[k]
            : (rented = ArrayPool<(int Id, float Logit)>.Shared.Rent(k)).AsSpan(0, k);

        try
        {
            SelectTopK(logits, k, candidates);

            // Apply temperature only to top-K candidates
            float invTemp = 1.0f / options.Temperature;
            for (int i = 0; i < k; i++)
            {
                candidates[i].Logit *= invTemp;
            }

            // Softmax over top-K candidates (candidates[0] is maxLogit)
            float maxLogit = candidates[0].Logit;
            float sumExp = 0f;
            for (int i = 0; i < k; i++)
            {
                float exp = MathF.Exp(candidates[i].Logit - maxLogit);
                candidates[i].Logit = exp;
                sumExp += exp;
            }

            // Degenerate distribution (NaN/Inf logits): fall back to the best candidate.
            if (!(sumExp > 0f) || !float.IsFinite(sumExp))
                return candidates[0].Id;

            // Top-P filtering (always keeps at least one token)
            float invSum = 1.0f / sumExp;
            float cumProb = 0f;
            int activeCount = 0;

            for (int i = 0; i < k; i++)
            {
                float prob = candidates[i].Logit * invSum;
                candidates[i].Logit = prob;
                cumProb += prob;
                activeCount++;
                if (cumProb >= options.TopP) break;
            }

            // Random categorical sampling
            float r = (float)_random.NextDouble() * cumProb;
            float acc = 0f;
            for (int i = 0; i < activeCount; i++)
            {
                acc += candidates[i].Logit;
                if (r <= acc)
                {
                    return candidates[i].Id;
                }
            }

            return candidates[0].Id;
        }
        finally
        {
            if (rented != null)
            {
                ArrayPool<(int Id, float Logit)>.Shared.Return(rented);
            }
        }
    }

    private static void SelectTopK(ReadOnlySpan<float> logits, int k, Span<(int Id, float Logit)> heap)
    {
        for (int i = 0; i < k; i++)
        {
            heap[i] = (i, logits[i]);
        }

        // Build min-heap in place: heap[0] has lowest logit
        for (int i = (k / 2) - 1; i >= 0; i--)
        {
            SiftDown(heap, i, k);
        }

        float minLogit = heap[0].Logit;
        int vocabSize = logits.Length;

        for (int i = k; i < vocabSize; i++)
        {
            float val = logits[i];
            if (val > minLogit)
            {
                heap[0] = (i, val);
                SiftDown(heap, 0, k);
                minLogit = heap[0].Logit;
            }
        }

        // Sort descending: highest logit first
        heap.Sort(default(LogitDescendingComparer));
    }

    private readonly struct LogitDescendingComparer : IComparer<(int Id, float Logit)>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int Compare((int Id, float Logit) x, (int Id, float Logit) y) => y.Logit.CompareTo(x.Logit);
    }

    private static void SiftDown(Span<(int Id, float Logit)> heap, int i, int n)
    {
        while (true)
        {
            int left = 2 * i + 1;
            int right = 2 * i + 2;
            int smallest = i;

            if (left < n && heap[left].Logit < heap[smallest].Logit)
                smallest = left;
            if (right < n && heap[right].Logit < heap[smallest].Logit)
                smallest = right;

            if (smallest != i)
            {
                var temp = heap[i];
                heap[i] = heap[smallest];
                heap[smallest] = temp;
                i = smallest;
            }
            else
            {
                break;
            }
        }
    }

    /// <summary>
    /// Applies repetition penalty to logits in place with zero heap allocations.
    /// Each unique token ID in <paramref name="recentTokens"/> is penalized at most once.
    /// Uses stackalloc or pooled bitsets to eliminate dynamic HashSet allocations on hot decoding loops.
    /// </summary>
    public static void ApplyRepetitionPenalty(Span<float> logits, ReadOnlySpan<int> recentTokens, float penalty)
    {
        if (penalty == 1.0f || recentTokens.IsEmpty || logits.IsEmpty)
            return;

        int vocabSize = logits.Length;
        if (recentTokens.Length <= 128)
        {
            for (int i = 0; i < recentTokens.Length; i++)
            {
                int tid = recentTokens[i];
                if ((uint)tid >= (uint)vocabSize) continue;

                bool seen = false;
                for (int j = 0; j < i; j++)
                {
                    if (recentTokens[j] == tid)
                    {
                        seen = true;
                        break;
                    }
                }
                if (seen) continue;

                if (logits[tid] > 0)
                    logits[tid] /= penalty;
                else
                    logits[tid] *= penalty;
            }
        }
        else
        {
            int bitSetWords = (vocabSize + 63) / 64;
            ulong[]? rentedBitSet = null;
            Span<ulong> bitSet = bitSetWords <= 512
                ? stackalloc ulong[bitSetWords]
                : (rentedBitSet = ArrayPool<ulong>.Shared.Rent(bitSetWords)).AsSpan(0, bitSetWords);

            bitSet.Clear();

            try
            {
                for (int i = 0; i < recentTokens.Length; i++)
                {
                    int tid = recentTokens[i];
                    if ((uint)tid >= (uint)vocabSize) continue;

                    int wordIdx = tid >> 6;
                    ulong bitMask = 1UL << (tid & 63);

                    if ((bitSet[wordIdx] & bitMask) == 0)
                    {
                        bitSet[wordIdx] |= bitMask;

                        if (logits[tid] > 0)
                            logits[tid] /= penalty;
                        else
                            logits[tid] *= penalty;
                    }
                }
            }
            finally
            {
                if (rentedBitSet != null)
                {
                    ArrayPool<ulong>.Shared.Return(rentedBitSet);
                }
            }
        }
    }

    /// <summary>
    /// Computes the exact filtered categorical probability distribution over <paramref name="rawLogits"/>
    /// after NaN/Inf sanitization, periodic-loop-aware repetition penalty, temperature scaling,
    /// Top-K selection, and Top-P nucleus truncation with renormalization.
    /// Used by Leviathan et al. speculative rejection sampling so draft/target distributions match <see cref="Sample"/>.
    /// </summary>
    public static void ComputeFilteredDistribution(
        ReadOnlySpan<float> rawLogits,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Span<float> probsOut)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (rawLogits.IsEmpty) throw new ArgumentException("Logits must not be empty.", nameof(rawLogits));
        if (probsOut.Length < rawLogits.Length)
            throw new ArgumentException("probsOut must have at least rawLogits.Length elements.", nameof(probsOut));
        if (options.Temperature < 0f || float.IsNaN(options.Temperature))
            throw new ArgumentOutOfRangeException(nameof(options), options.Temperature, "Temperature must be non-negative.");
        if (options.TopP < 0f || options.TopP > 1f || float.IsNaN(options.TopP))
            throw new ArgumentOutOfRangeException(nameof(options), options.TopP, "TopP must be between 0.0 and 1.0.");
        if (options.RepetitionPenalty <= 0f || float.IsNaN(options.RepetitionPenalty))
            throw new ArgumentOutOfRangeException(nameof(options), options.RepetitionPenalty, "RepetitionPenalty must be greater than zero.");

        int vocabSize = rawLogits.Length;
        Span<float> dst = probsOut.Slice(0, vocabSize);

        float[]? rentedLogits = null;
        Span<float> logits = vocabSize <= 1024
            ? stackalloc float[vocabSize]
            : (rentedLogits = ArrayPool<float>.Shared.Rent(vocabSize)).AsSpan(0, vocabSize);

        (int Id, float Logit)[]? rentedCandidates = null;
        try
        {
            rawLogits.CopyTo(logits);
            SanitizeLogits(logits);

            float effectivePenalty = options.RepetitionPenalty;
            ReadOnlySpan<int> penaltyWindow = recentTokens;

            if (options.EnableReasoningLoopGuard && !recentTokens.IsEmpty)
            {
                int loopPeriod = DetectPeriodicReasoningLoop(recentTokens, minPeriod: options.ReasoningLoopMinPeriod);
                if (loopPeriod > 0)
                {
                    effectivePenalty = Math.Max(effectivePenalty, options.LoopRecoveryRepetitionPenalty);
                    int windowLen = Math.Min(recentTokens.Length, loopPeriod * 3);
                    penaltyWindow = recentTokens.Slice(recentTokens.Length - windowLen, windowLen);
                }
            }

            if (effectivePenalty != 1.0f && !penaltyWindow.IsEmpty)
            {
                ApplyRepetitionPenalty(logits, penaltyWindow, effectivePenalty);
            }

            dst.Clear();

            if (options.Temperature <= GreedyTemperatureThreshold || options.TopK == 1)
            {
                int bestId = 0;
                float bestLogit = float.NegativeInfinity;
                for (int i = 0; i < vocabSize; i++)
                {
                    if (logits[i] > bestLogit)
                    {
                        bestLogit = logits[i];
                        bestId = i;
                    }
                }
                dst[bestId] = 1.0f;
                return;
            }

            int k = options.TopK <= 0 ? vocabSize : Math.Min(options.TopK, vocabSize);
            Span<(int Id, float Logit)> candidates = k <= 128
                ? stackalloc (int, float)[k]
                : (rentedCandidates = ArrayPool<(int Id, float Logit)>.Shared.Rent(k)).AsSpan(0, k);

            SelectTopK(logits, k, candidates);

            float invTemp = 1.0f / options.Temperature;
            for (int i = 0; i < k; i++)
            {
                candidates[i].Logit *= invTemp;
            }

            float maxLogit = candidates[0].Logit;
            float sumExp = 0f;
            for (int i = 0; i < k; i++)
            {
                float exp = MathF.Exp(candidates[i].Logit - maxLogit);
                candidates[i].Logit = exp;
                sumExp += exp;
            }

            if (!(sumExp > 0f) || !float.IsFinite(sumExp))
            {
                dst[candidates[0].Id] = 1.0f;
                return;
            }

            float invSum = 1.0f / sumExp;
            float cumProb = 0f;
            int activeCount = 0;
            for (int i = 0; i < k; i++)
            {
                float prob = candidates[i].Logit * invSum;
                candidates[i].Logit = prob;
                cumProb += prob;
                activeCount++;
                if (cumProb >= options.TopP) break;
            }

            if (!(cumProb > 0f) || !float.IsFinite(cumProb))
            {
                dst[candidates[0].Id] = 1.0f;
                return;
            }

            float invTruncated = 1.0f / cumProb;
            for (int i = 0; i < activeCount; i++)
            {
                dst[candidates[i].Id] = candidates[i].Logit * invTruncated;
            }
        }
        finally
        {
            if (rentedCandidates != null) ArrayPool<(int Id, float Logit)>.Shared.Return(rentedCandidates);
            if (rentedLogits != null) ArrayPool<float>.Shared.Return(rentedLogits);
        }
    }

    /// <summary>
    /// Samples a token index from a normalized probability distribution.
    /// </summary>
    public static int SampleFromDistribution(ReadOnlySpan<float> probs, Random rng)
    {
        ArgumentNullException.ThrowIfNull(rng);
        if (probs.IsEmpty) throw new ArgumentException("Distribution must not be empty.", nameof(probs));

        float r = (float)rng.NextDouble();
        float acc = 0f;
        int lastNonZero = 0;
        for (int i = 0; i < probs.Length; i++)
        {
            float p = probs[i];
            if (p <= 0f) continue;
            lastNonZero = i;
            acc += p;
            if (r <= acc)
            {
                return i;
            }
        }
        return lastNonZero;
    }

    /// <summary>
    /// Order-invariant Gumbel-max sampling over a probability distribution keyed deterministically by (seed, pos, tokenId).
    /// </summary>
    public static int SampleGumbelMaxFromDistribution(ReadOnlySpan<float> probs, int seed, int pos)
    {
        if (probs.IsEmpty) throw new ArgumentException("Distribution must not be empty.", nameof(probs));

        int bestId = -1;
        float bestScore = float.NegativeInfinity;
        for (int i = 0; i < probs.Length; i++)
        {
            float p = probs[i];
            if (p <= 0f || !float.IsFinite(p)) continue;
            float score = MathF.Log(p) + DeterministicGumbel(seed, pos, i);
            if (score > bestScore || (score == bestScore && (bestId < 0 || i < bestId)))
            {
                bestScore = score;
                bestId = i;
            }
        }
        return bestId >= 0 ? bestId : 0;
    }

    /// <summary>
    /// Order-invariant Gumbel-max sampling over a sparse shortlist of (tokenId, prob) pairs keyed by (seed, pos, tokenId).
    /// </summary>
    public static int SampleGumbelMaxFromShortlist(
        ReadOnlySpan<int> candidateIds,
        ReadOnlySpan<float> candidateProbs,
        int seed,
        int pos)
    {
        int count = Math.Min(candidateIds.Length, candidateProbs.Length);
        if (count <= 0) throw new ArgumentException("Shortlist must not be empty.", nameof(candidateIds));

        int bestId = -1;
        float bestScore = float.NegativeInfinity;
        for (int i = 0; i < count; i++)
        {
            int id = candidateIds[i];
            float p = candidateProbs[i];
            if (id < 0 || p <= 0f || !float.IsFinite(p)) continue;
            float score = MathF.Log(p) + DeterministicGumbel(seed, pos, id);
            if (score > bestScore || (score == bestScore && (bestId < 0 || id < bestId)))
            {
                bestScore = score;
                bestId = id;
            }
        }
        return bestId >= 0 ? bestId : Math.Max(0, candidateIds[0]);
    }

    /// <summary>
    /// Samples directly from raw logits using exact TopK/TopP/RepetitionPenalty filtering followed by
    /// order-invariant deterministic Gumbel-max keyed by (seed, pos, tokenId).
    /// </summary>
    public static int SampleGumbelMax(
        ReadOnlySpan<float> rawLogits,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        int seed,
        int pos)
    {
        ValidateOptions(options);
        if (rawLogits.IsEmpty) throw new ArgumentException("Logits must not be empty.", nameof(rawLogits));

        int vocabSize = rawLogits.Length;
        float[]? rentedProbs = null;
        Span<float> probs = vocabSize <= 1024
            ? stackalloc float[vocabSize]
            : (rentedProbs = ArrayPool<float>.Shared.Rent(vocabSize)).AsSpan(0, vocabSize);
        try
        {
            ComputeFilteredDistribution(rawLogits, options, recentTokens, probs);
            return SampleGumbelMaxFromDistribution(probs, seed, pos);
        }
        finally
        {
            if (rentedProbs != null) ArrayPool<float>.Shared.Return(rentedProbs);
        }
    }
}
