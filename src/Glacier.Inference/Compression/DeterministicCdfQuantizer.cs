namespace Glacier.Inference.Compression;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;

/// <summary>
/// Strictly deterministic fixed-point CDF quantizer for neural next-token probability distributions.
/// Guarantees bit-identical quantized CDFs across encode and decode paths using fixed-order
/// IEEE-754 double accumulation, strict floor >= 1 per vocabulary symbol, and exact power-of-two total mass.
/// Designed for zero-allocation hot paths and 100% Native AOT compatibility.
/// </summary>
public static class DeterministicCdfQuantizer
{
    /// <summary>Minimum supported CDF precision in bits (total mass = 256).</summary>
    public const int MinPrecisionBits = 8;

    /// <summary>Maximum supported CDF precision in bits (total mass = 1,073,741,824; compatible with 32-bit/56-bit range coders).</summary>
    public const int MaxPrecisionBits = 30;

    private const double InvLn2 = 1.442695040888963407359924681001892137;

    /// <summary>
    /// Computes a recommended power-of-two precision bit width for a given vocabulary size
    /// such that the per-symbol floor of 1 consumes at most ~0.4% of total probability mass
    /// (at least 256x headroom over <paramref name="vocabSize"/> whenever possible, capped at <paramref name="maxPrecisionBits"/>).
    /// </summary>
    public static int ComputeRecommendedPrecisionBits(
        int vocabSize,
        int minPrecisionBits = 16,
        int maxPrecisionBits = 28)
    {
        if (vocabSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(vocabSize), vocabSize, "Vocabulary size must be positive.");
        if (minPrecisionBits < MinPrecisionBits || minPrecisionBits > MaxPrecisionBits)
            throw new ArgumentOutOfRangeException(nameof(minPrecisionBits), minPrecisionBits, $"Must be in [{MinPrecisionBits}, {MaxPrecisionBits}].");
        if (maxPrecisionBits < minPrecisionBits || maxPrecisionBits > MaxPrecisionBits)
            throw new ArgumentOutOfRangeException(nameof(maxPrecisionBits), maxPrecisionBits, $"Must be in [{minPrecisionBits}, {MaxPrecisionBits}].");

        ulong maxTotal = 1UL << maxPrecisionBits;
        if (maxTotal < (ulong)vocabSize)
        {
            throw new ArgumentOutOfRangeException(
                nameof(maxPrecisionBits),
                maxPrecisionBits,
                $"Total mass 2^{maxPrecisionBits} ({maxTotal}) is smaller than vocabSize ({vocabSize}); every symbol requires frequency >= 1.");
        }

        ulong targetMass = (ulong)vocabSize * 256UL;
        int bits = minPrecisionBits;
        while (bits < maxPrecisionBits && (1UL << bits) < targetMass)
        {
            bits++;
        }

        while (bits < maxPrecisionBits && (1UL << bits) < (ulong)vocabSize)
        {
            bits++;
        }

        return bits;
    }

    /// <summary>
    /// Sanitizes a raw logit deterministically against NaN and infinities.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float SanitizeLogit(float value)
    {
        if (float.IsFinite(value))
            return value;
        return float.IsPositiveInfinity(value) ? 1e4f : -1e9f;
    }

    /// <summary>
    /// Computes strictly deterministic fixed-order softmax probabilities in IEEE-754 double precision
    /// into <paramref name="probabilitiesOut"/> and returns the exact expected logit E_p[z] (useful for online temperature calibration).
    /// </summary>
    public static double ComputeSoftmaxProbabilities(
        ReadOnlySpan<float> logits,
        Span<double> probabilitiesOut,
        double temperature = 1.0)
    {
        int vocabSize = logits.Length;
        if (vocabSize <= 0)
            throw new ArgumentException("Logits span must not be empty.", nameof(logits));
        if (probabilitiesOut.Length < vocabSize)
            throw new ArgumentException($"Probability destination length ({probabilitiesOut.Length}) is smaller than vocabSize ({vocabSize}).", nameof(probabilitiesOut));
        if (!double.IsFinite(temperature) || temperature <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "Temperature must be finite and positive.");

        double maxLogit = double.NegativeInfinity;
        for (int i = 0; i < vocabSize; i++)
        {
            double v = SanitizeLogit(logits[i]);
            if (v > maxLogit)
                maxLogit = v;
        }

        double invTemp = 1.0 / temperature;
        double sumExp = 0.0;
        for (int i = 0; i < vocabSize; i++)
        {
            double scaled = (SanitizeLogit(logits[i]) - maxLogit) * invTemp;
            double e = scaled < -745.0 ? 0.0 : Math.Exp(scaled);
            probabilitiesOut[i] = e;
            sumExp += e;
        }

        if (sumExp <= 0.0 || !double.IsFinite(sumExp))
        {
            double uniform = 1.0 / vocabSize;
            double uniformExpectedLogit = 0.0;
            for (int i = 0; i < vocabSize; i++)
            {
                probabilitiesOut[i] = uniform;
                uniformExpectedLogit += uniform * SanitizeLogit(logits[i]);
            }
            return uniformExpectedLogit;
        }

        double invSum = 1.0 / sumExp;
        double expectedLogit = 0.0;
        for (int i = 0; i < vocabSize; i++)
        {
            double p = probabilitiesOut[i] * invSum;
            probabilitiesOut[i] = p;
            expectedLogit += p * SanitizeLogit(logits[i]);
        }

        return expectedLogit;
    }

    /// <summary>
    /// Quantizes raw logits directly into a strictly deterministic fixed-point CDF of length <c>logits.Length + 1</c>
    /// with total mass <c>1u &lt;&lt; precisionBits</c> and minimum frequency 1 per symbol.
    /// </summary>
    public static void QuantizeLogitsToCdf(
        ReadOnlySpan<float> logits,
        Span<uint> cdfDestination,
        int precisionBits,
        double temperature = 1.0,
        Span<double> probabilityWorkspace = default)
    {
        int vocabSize = logits.Length;
        ValidateCdfParameters(vocabSize, cdfDestination.Length, precisionBits);

        double[]? rented = null;
        Span<double> probs = probabilityWorkspace.Length >= vocabSize
            ? probabilityWorkspace.Slice(0, vocabSize)
            : (rented = ArrayPool<double>.Shared.Rent(vocabSize)).AsSpan(0, vocabSize);

        try
        {
            ComputeSoftmaxProbabilities(logits, probs, temperature);
            QuantizeProbabilitiesToCdf(probs, cdfDestination, precisionBits);
        }
        finally
        {
            if (rented != null)
            {
                ArrayPool<double>.Shared.Return(rented);
            }
        }
    }

    /// <summary>
    /// Quantizes a probability distribution into a strictly deterministic fixed-point CDF of length
    /// <c>probabilities.Length + 1</c> with exact total mass <c>1u &lt;&lt; precisionBits</c> and floor &gt;= 1 per symbol.
    /// Any rounding remainder is deterministically assigned to the highest-probability symbol (first on tie).
    /// </summary>
    public static void QuantizeProbabilitiesToCdf(
        ReadOnlySpan<double> probabilities,
        Span<uint> cdfDestination,
        int precisionBits)
    {
        int vocabSize = probabilities.Length;
        ValidateCdfParameters(vocabSize, cdfDestination.Length, precisionBits);

        ulong totalFreq = 1UL << precisionBits;
        ulong distributable = totalFreq - (ulong)vocabSize;

        double sum = 0.0;
        int argMaxIdx = 0;
        double maxProb = -1.0;
        for (int i = 0; i < vocabSize; i++)
        {
            double p = probabilities[i];
            if (!double.IsFinite(p) || p < 0.0)
                p = 0.0;
            sum += p;
            if (p > maxProb)
            {
                maxProb = p;
                argMaxIdx = i;
            }
        }

        if (sum <= 0.0 || !double.IsFinite(sum))
        {
            BuildUniformCdf(vocabSize, cdfDestination, precisionBits);
            return;
        }

        double scale = distributable / sum;
        ulong assigned = 0;

        // First pass: store per-symbol frequencies in cdfDestination[1..vocabSize]
        for (int i = 0; i < vocabSize; i++)
        {
            double p = probabilities[i];
            if (!double.IsFinite(p) || p <= 0.0)
            {
                cdfDestination[i + 1] = 1u;
                continue;
            }

            double scaled = p * scale;
            ulong extra = scaled <= 0.0 ? 0UL : (ulong)Math.Floor(scaled);
            ulong remainingCapacity = distributable - assigned;
            if (extra > remainingCapacity)
                extra = remainingCapacity;

            assigned += extra;
            cdfDestination[i + 1] = (uint)(1UL + extra);
        }

        // Assign deterministic rounding remainder to the mode symbol (guarantees exact total mass, O(1))
        ulong remainder = distributable - assigned;
        if (remainder > 0)
        {
            cdfDestination[argMaxIdx + 1] += (uint)remainder;
        }

        // Second pass: prefix sum into strictly monotonic CDF
        cdfDestination[0] = 0u;
        uint running = 0u;
        for (int i = 0; i < vocabSize; i++)
        {
            running += cdfDestination[i + 1];
            cdfDestination[i + 1] = running;
        }
    }

    /// <summary>
    /// Builds a strictly deterministic uniform CDF over <paramref name="vocabSize"/> symbols
    /// with total mass <c>1u &lt;&lt; precisionBits</c> and every symbol having frequency &gt;= 1.
    /// </summary>
    public static void BuildUniformCdf(int vocabSize, Span<uint> cdfDestination, int precisionBits)
    {
        ValidateCdfParameters(vocabSize, cdfDestination.Length, precisionBits);

        ulong totalFreq = 1UL << precisionBits;
        uint baseFreq = (uint)(totalFreq / (ulong)vocabSize);
        uint remainder = (uint)(totalFreq % (ulong)vocabSize);

        cdfDestination[0] = 0u;
        uint running = 0u;
        for (int i = 0; i < vocabSize; i++)
        {
            uint freq = baseFreq + ((uint)i < remainder ? 1u : 0u);
            running += freq;
            cdfDestination[i + 1] = running;
        }
    }

    /// <summary>
    /// Binary-searches a strictly monotonic CDF to find the unique symbol <c>s</c> in <c>[0, vocabSize - 1]</c>
    /// such that <c>cdf[s] &lt;= scaledValue &lt; cdf[s + 1]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int LookupSymbol(ReadOnlySpan<uint> cdf, int vocabSize, uint scaledValue)
    {
        if (vocabSize <= 0 || cdf.Length < vocabSize + 1)
            throw new ArgumentException("Invalid CDF or vocabSize.", nameof(cdf));
        if (scaledValue >= cdf[vocabSize])
            throw new ArgumentOutOfRangeException(nameof(scaledValue), scaledValue, $"Scaled value must be < total frequency ({cdf[vocabSize]}).");

        int lo = 0;
        int hi = vocabSize - 1;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (cdf[mid + 1] <= scaledValue)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    /// <summary>
    /// Computes exact Shannon surprisal in bits (<c>-log2 P(targetTokenId)</c>) from raw logits
    /// using deterministic fixed-order log-sum-exp in IEEE-754 double precision.
    /// </summary>
    public static double ComputeExactSurprisalBits(
        ReadOnlySpan<float> logits,
        int targetTokenId,
        double temperature = 1.0)
    {
        int vocabSize = logits.Length;
        if (vocabSize <= 0)
            throw new ArgumentException("Logits span must not be empty.", nameof(logits));
        if ((uint)targetTokenId >= (uint)vocabSize)
            throw new ArgumentOutOfRangeException(nameof(targetTokenId), targetTokenId, $"Must be in [0, {vocabSize - 1}].");
        if (!double.IsFinite(temperature) || temperature <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "Temperature must be finite and positive.");

        double maxLogit = double.NegativeInfinity;
        for (int i = 0; i < vocabSize; i++)
        {
            double v = SanitizeLogit(logits[i]);
            if (v > maxLogit)
                maxLogit = v;
        }

        double invTemp = 1.0 / temperature;
        double sumExp = 0.0;
        for (int i = 0; i < vocabSize; i++)
        {
            double scaled = (SanitizeLogit(logits[i]) - maxLogit) * invTemp;
            if (scaled >= -745.0)
                sumExp += Math.Exp(scaled);
        }

        if (sumExp <= 0.0 || !double.IsFinite(sumExp))
            return Math.Log2(vocabSize);

        double targetScaled = (SanitizeLogit(logits[targetTokenId]) - maxLogit) * invTemp;
        double negLogProbNats = Math.Log(sumExp) - targetScaled;
        return Math.Max(0.0, negLogProbNats * InvLn2);
    }

    /// <summary>
    /// Computes exact surprisal in bits from an already-normalized probability distribution.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double ComputeExactSurprisalBits(ReadOnlySpan<double> probabilities, int targetTokenId)
    {
        if ((uint)targetTokenId >= (uint)probabilities.Length)
            throw new ArgumentOutOfRangeException(nameof(targetTokenId), targetTokenId, $"Must be in [0, {probabilities.Length - 1}].");

        double p = probabilities[targetTokenId];
        if (!double.IsFinite(p) || p <= 0.0)
            return double.PositiveInfinity;
        return Math.Max(0.0, -Math.Log2(p));
    }

    /// <summary>
    /// Computes actual quantized code length in bits (<c>-log2(freq / 2^precisionBits)</c>)
    /// that an ideal range/arithmetic coder emits for <paramref name="targetTokenId"/> under <paramref name="cdf"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double ComputeQuantizedSurprisalBits(ReadOnlySpan<uint> cdf, int targetTokenId, int precisionBits)
    {
        if (precisionBits < MinPrecisionBits || precisionBits > MaxPrecisionBits)
            throw new ArgumentOutOfRangeException(nameof(precisionBits), precisionBits, $"Must be in [{MinPrecisionBits}, {MaxPrecisionBits}].");
        if ((uint)(targetTokenId + 1) >= (uint)cdf.Length)
            throw new ArgumentOutOfRangeException(nameof(targetTokenId), targetTokenId, $"Must be in [0, {cdf.Length - 2}].");

        uint freq = cdf[targetTokenId + 1] - cdf[targetTokenId];
        if (freq == 0)
            throw new InvalidOperationException($"CDF symbol {targetTokenId} has zero frequency.");

        return precisionBits - Math.Log2(freq);
    }

    private static void ValidateCdfParameters(int vocabSize, int cdfLength, int precisionBits)
    {
        if (vocabSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(vocabSize), vocabSize, "Vocabulary size must be positive.");
        if (precisionBits < MinPrecisionBits || precisionBits > MaxPrecisionBits)
            throw new ArgumentOutOfRangeException(nameof(precisionBits), precisionBits, $"Precision bits must be in [{MinPrecisionBits}, {MaxPrecisionBits}].");
        if (cdfLength < vocabSize + 1)
            throw new ArgumentException($"CDF destination length ({cdfLength}) must be at least vocabSize + 1 ({vocabSize + 1}).", nameof(cdfLength));

        ulong totalFreq = 1UL << precisionBits;
        if (totalFreq < (ulong)vocabSize)
        {
            throw new ArgumentOutOfRangeException(
                nameof(precisionBits),
                precisionBits,
                $"Total frequency 2^{precisionBits} ({totalFreq}) is smaller than vocabSize ({vocabSize}); floor >= 1 per symbol is impossible.");
        }
    }
}
