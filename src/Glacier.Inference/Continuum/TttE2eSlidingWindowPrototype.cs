namespace Glacier.Inference.Continuum;

using System;
using System.IO;
using System.Numerics;

/// <summary>
/// Configuration for the Pillar 26 Phase 3 <c>TTT-E2E</c> sliding-window online adaptation prototype.
/// Targets small local checkpoints (&lt;= 4B params) pairing a fixed 2K–4K sliding-window attention (SWA)
/// ring buffer with chunked online next-token gradient updates over a mutable low-rank LoRA subset.
/// </summary>
public sealed record TttE2eConfig
{
    public const long DefaultMaxModelParams = 4_500_000_000L;

    public int HiddenDim { get; init; } = 64;
    public int LoraRank { get; init; } = 8;
    public float LoraAlpha { get; init; } = 16.0f;
    public int SlidingWindowSize { get; init; } = 2048;
    public int ChunkSize { get; init; } = 64;
    public float LearningRate { get; init; } = 0.05f;
    public float MaxGradNorm { get; init; } = 5.0f;
    public long TargetModelParamCount { get; init; } = 4_000_000_000L;
    public bool EnforceMaxModelParams { get; init; } = true;
    public bool EnableActivationCheckpointing { get; init; } = false;
    public int Seed { get; init; } = 42;
}

/// <summary>
/// Diagnostics returned after ingesting a token chunk through <see cref="TttE2eSlidingWindowPrototype"/>.
/// </summary>
public readonly record struct TttE2eChunkReport(
    int TokensIngested,
    float LossBefore,
    float LossAfter,
    float GradientNorm,
    long ActivationBytes,
    long SwaRingBytes,
    long TotalTokensSeen);

/// <summary>
/// Pure-C# prototype of <c>TTT-E2E</c> (chunked Test-Time Training with fixed 2K–4K SWA ring buffer).
/// Maintains bounded KV memory independent of total sequence length while continuously updating a
/// mutable low-rank adapter <c>y = x + (alpha/r) * (x * A) * B</c> via online next-token SGD.
/// </summary>
public sealed class TttE2eSlidingWindowPrototype
{
    private readonly TttE2eConfig _config;
    private readonly int _dim;
    private readonly int _rank;
    private readonly float _scaling;

    // Mutable low-rank MLP/LoRA subset: A [dim, rank], B [rank, dim]
    private readonly float[] _a;
    private readonly float[] _b;
    private readonly float[] _gradA;
    private readonly float[] _gradB;

    // Fixed-size sliding-window attention (SWA) ring buffer [window, dim]
    private readonly float[] _swaKeys;
    private readonly float[] _swaValues;
    private int _swaWritePos;
    private int _swaCount;
    private long _totalTokensSeen;
    private long _peakActivationBytes;

    // Reusable scratch buffers (zero steady-state alloc per token)
    private readonly float[] _lowRankScratch;
    private readonly float[] _attnScratch;
    private readonly float[] _deltaScratch;

    public TttE2eConfig Config => _config;
    public int SlidingWindowOccupancy => _swaCount;
    public long TotalTokensSeen => _totalTokensSeen;
    public long SwaRingBytes => (long)_swaKeys.Length * sizeof(float) + (long)_swaValues.Length * sizeof(float);
    public long MutableParameterBytes => ((long)_a.Length + _b.Length + _gradA.Length + _gradB.Length) * sizeof(float);
    public long PeakActivationBytes => _peakActivationBytes;

    /// <summary>
    /// Total resident state bytes excluding temporary backprop activations.
    /// </summary>
    public long ResidentStateBytes => SwaRingBytes + MutableParameterBytes;

    public TttE2eSlidingWindowPrototype(TttE2eConfig? config = null)
    {
        _config = config ?? new TttE2eConfig();
        ValidateConfig(_config);

        _dim = _config.HiddenDim;
        _rank = _config.LoraRank;
        _scaling = _config.LoraAlpha / _rank;

        _a = new float[_dim * _rank];
        _b = new float[_rank * _dim];
        _gradA = new float[_dim * _rank];
        _gradB = new float[_rank * _dim];

        _swaKeys = new float[_config.SlidingWindowSize * _dim];
        _swaValues = new float[_config.SlidingWindowSize * _dim];
        _lowRankScratch = new float[_rank];
        _attnScratch = new float[_dim];
        _deltaScratch = new float[_dim];

        InitializeWeights();
    }

    public void Reset()
    {
        Array.Clear(_swaKeys);
        Array.Clear(_swaValues);
        Array.Clear(_gradA);
        Array.Clear(_gradB);
        _swaWritePos = 0;
        _swaCount = 0;
        _totalTokensSeen = 0;
        _peakActivationBytes = 0;
        InitializeWeights();
    }

    /// <summary>
    /// Evaluates one token: residual + mutable LoRA projection + fixed-window SWA blend.
    /// Zero heap allocations in steady state.
    /// </summary>
    public void ForwardToken(ReadOnlySpan<float> input, Span<float> output)
    {
        if (input.Length < _dim) throw new ArgumentException($"Input length {input.Length} < HiddenDim {_dim}.", nameof(input));
        if (output.Length < _dim) throw new ArgumentException($"Output length {output.Length} < HiddenDim {_dim}.", nameof(output));

        ReadOnlySpan<float> x = input[.._dim];
        ComputeLoraDelta(x, _deltaScratch);

        // Compute bounded sliding-window dot-product attention summary (capped at 2K-4K ring)
        float maxScore = float.NegativeInfinity;
        int windowCount = _swaCount;
        Span<float> attnOut = _attnScratch;
        attnOut.Clear();

        if (windowCount > 0)
        {
            float invSqrtD = 1.0f / MathF.Sqrt(_dim);
            // Online softmax over the ring buffer (zero temp array alloc)
            float sumExp = 0.0f;
            for (int i = 0; i < windowCount; i++)
            {
                int slot = GetRingSlot(i);
                var k = _swaKeys.AsSpan(slot * _dim, _dim);
                var v = _swaValues.AsSpan(slot * _dim, _dim);
                float score = DotSimd(x, k) * invSqrtD;
                if (score > maxScore)
                {
                    float rescale = MathF.Exp(maxScore - score);
                    if (float.IsNaN(rescale)) rescale = 0f;
                    sumExp *= rescale;
                    for (int d = 0; d < _dim; d++) attnOut[d] *= rescale;
                    maxScore = score;
                }
                float w = MathF.Exp(score - maxScore);
                sumExp += w;
                for (int d = 0; d < _dim; d++) attnOut[d] += w * v[d];
            }
            if (sumExp > 0f)
            {
                float invSum = 1.0f / sumExp;
                for (int d = 0; d < _dim; d++) attnOut[d] *= invSum;
            }
        }

        // Combined residual: input + mutable LoRA delta + tiny SWA context blend
        for (int d = 0; d < _dim; d++)
        {
            float val = x[d] + _deltaScratch[d] + (windowCount > 0 ? 0.15f * attnOut[d] : 0f);
            output[d] = val;
        }
    }

    /// <summary>
    /// Appends a token (key/value) into the fixed-size SWA ring buffer without growing memory.
    /// </summary>
    public void PushSwaToken(ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        int offset = _swaWritePos * _dim;
        key[.._dim].CopyTo(_swaKeys.AsSpan(offset, _dim));
        value[.._dim].CopyTo(_swaValues.AsSpan(offset, _dim));
        _swaWritePos = (_swaWritePos + 1) % _config.SlidingWindowSize;
        if (_swaCount < _config.SlidingWindowSize) _swaCount++;
        _totalTokensSeen++;
    }

    /// <summary>
    /// Performs one chunked online next-token gradient update over the mutable LoRA subset
    /// <c>(A, B)</c> using MSE surrogate loss <c>0.5 * ||(x + scaling * x*A*B) - target||^2</c>.
    /// </summary>
    public TttE2eChunkReport IngestChunk(ReadOnlySpan<float> chunkInputs, ReadOnlySpan<float> chunkTargets)
    {
        if (chunkInputs.Length == 0 || chunkInputs.Length % _dim != 0)
            throw new InvalidDataException($"chunkInputs length {chunkInputs.Length} must be a positive multiple of HiddenDim {_dim}.");
        if (chunkTargets.Length != chunkInputs.Length)
            throw new InvalidDataException("chunkTargets length must match chunkInputs length.");

        int tokens = chunkInputs.Length / _dim;
        // Activation memory accounting: uncheckpointed stores ~3x chunk activations (input + lowRank + output/err)
        long rawActivationBytes = ((long)tokens * _dim * 3L + (long)tokens * _rank) * sizeof(float);
        long activationBytes = _config.EnableActivationCheckpointing
            ? Math.Max((long)_dim * sizeof(float) * 4L, rawActivationBytes / 3L)
            : rawActivationBytes;
        if (activationBytes > _peakActivationBytes) _peakActivationBytes = activationBytes;

        float lossBefore = ComputeChunkMseLoss(chunkInputs, chunkTargets, tokens);

        Array.Clear(_gradA);
        Array.Clear(_gradB);
        float[] err = new float[_dim];
        float[] dLowRank = new float[_rank];
        float invTokens = 1.0f / tokens;

        for (int t = 0; t < tokens; t++)
        {
            var x = chunkInputs.Slice(t * _dim, _dim);
            var target = chunkTargets.Slice(t * _dim, _dim);
            if (!AllFinite(x) || !AllFinite(target))
                throw new InvalidDataException($"Non-finite value detected in TTT-E2E chunk token {t}.");

            // Record into SWA ring buffer (bounded memory)
            PushSwaToken(x, target);

            // Forward lowRank = x * A
            ComputeLowRank(x, _lowRankScratch);
            // Prediction y = x + scaling * lowRank * B
            for (int d = 0; d < _dim; d++)
            {
                float delta = 0f;
                for (int r = 0; r < _rank; r++) delta += _lowRankScratch[r] * _b[r * _dim + d];
                err[d] = (x[d] + _scaling * delta - target[d]) * invTokens;
            }

            // dB += scaling * lowRank^T * err
            for (int r = 0; r < _rank; r++)
            {
                float lrScale = _scaling * _lowRankScratch[r];
                int row = r * _dim;
                for (int d = 0; d < _dim; d++) _gradB[row + d] += lrScale * err[d];
            }

            // dLowRank = scaling * err * B^T
            for (int r = 0; r < _rank; r++)
            {
                dLowRank[r] = _scaling * DotSimd(err, _b.AsSpan(r * _dim, _dim));
            }

            // dA += x^T * dLowRank
            for (int i = 0; i < _dim; i++)
            {
                float xi = x[i];
                int row = i * _rank;
                for (int r = 0; r < _rank; r++) _gradA[row + r] += xi * dLowRank[r];
            }
        }

        // Gradient norm + clipping
        float normSq = 0f;
        for (int i = 0; i < _gradA.Length; i++) normSq += _gradA[i] * _gradA[i];
        for (int i = 0; i < _gradB.Length; i++) normSq += _gradB[i] * _gradB[i];
        float gradNorm = MathF.Sqrt(normSq);
        if (!float.IsFinite(gradNorm))
            throw new InvalidDataException("TTT-E2E gradient norm became non-finite.");

        float clipScale = gradNorm > _config.MaxGradNorm && gradNorm > 0f ? _config.MaxGradNorm / gradNorm : 1.0f;
        float step = _config.LearningRate * clipScale;
        for (int i = 0; i < _a.Length; i++) _a[i] -= step * _gradA[i];
        for (int i = 0; i < _b.Length; i++) _b[i] -= step * _gradB[i];

        float lossAfter = ComputeChunkMseLoss(chunkInputs, chunkTargets, tokens);
        return new TttE2eChunkReport(tokens, lossBefore, lossAfter, gradNorm, activationBytes, SwaRingBytes, _totalTokensSeen);
    }

    private float ComputeChunkMseLoss(ReadOnlySpan<float> inputs, ReadOnlySpan<float> targets, int tokens)
    {
        double total = 0.0;
        for (int t = 0; t < tokens; t++)
        {
            var x = inputs.Slice(t * _dim, _dim);
            var target = targets.Slice(t * _dim, _dim);
            ComputeLoraDelta(x, _deltaScratch);
            double sample = 0.0;
            for (int d = 0; d < _dim; d++)
            {
                double diff = (x[d] + _deltaScratch[d]) - target[d];
                sample += diff * diff;
            }
            total += 0.5 * sample;
        }
        return (float)(total / tokens);
    }

    private void ComputeLoraDelta(ReadOnlySpan<float> x, Span<float> deltaOut)
    {
        ComputeLowRank(x, _lowRankScratch);
        deltaOut.Clear();
        for (int r = 0; r < _rank; r++)
        {
            float lr = _lowRankScratch[r] * _scaling;
            if (lr == 0f) continue;
            var bRow = _b.AsSpan(r * _dim, _dim);
            for (int d = 0; d < _dim; d++) deltaOut[d] += lr * bRow[d];
        }
    }

    private void ComputeLowRank(ReadOnlySpan<float> x, Span<float> lowRank)
    {
        lowRank.Clear();
        for (int i = 0; i < _dim; i++)
        {
            float xi = x[i];
            if (xi == 0f) continue;
            var aRow = _a.AsSpan(i * _rank, _rank);
            for (int r = 0; r < _rank; r++) lowRank[r] += xi * aRow[r];
        }
    }

    private int GetRingSlot(int logicalIndex)
    {
        if (_swaCount < _config.SlidingWindowSize) return logicalIndex;
        return (_swaWritePos + logicalIndex) % _config.SlidingWindowSize;
    }

    private void InitializeWeights()
    {
        var rng = new Random(_config.Seed);
        float std = 1.0f / MathF.Sqrt(_dim);
        for (int i = 0; i < _a.Length; i++) _a[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * std;
        Array.Clear(_b);
    }

    private static float DotSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = a.Length;
        int vecLen = Vector<float>.Count;
        float sum = 0f;
        int i = 0;
        if (Vector.IsHardwareAccelerated && len >= vecLen)
        {
            Vector<float> acc = Vector<float>.Zero;
            for (; i <= len - vecLen; i += vecLen)
                acc += new Vector<float>(a.Slice(i, vecLen)) * new Vector<float>(b.Slice(i, vecLen));
            sum = Vector.Sum(acc);
        }
        for (; i < len; i++) sum += a[i] * b[i];
        return sum;
    }

    private static bool AllFinite(ReadOnlySpan<float> values)
    {
        for (int i = 0; i < values.Length; i++)
            if (!float.IsFinite(values[i])) return false;
        return true;
    }

    private static void ValidateConfig(TttE2eConfig cfg)
    {
        if (cfg.HiddenDim <= 0) throw new ArgumentOutOfRangeException(nameof(cfg.HiddenDim));
        if (cfg.LoraRank <= 0 || cfg.LoraRank > 256) throw new ArgumentOutOfRangeException(nameof(cfg.LoraRank));
        if (!float.IsFinite(cfg.LoraAlpha) || cfg.LoraAlpha <= 0f) throw new ArgumentOutOfRangeException(nameof(cfg.LoraAlpha));
        if (cfg.SlidingWindowSize < 16 || cfg.SlidingWindowSize > 8192)
            throw new ArgumentOutOfRangeException(nameof(cfg.SlidingWindowSize), "SWA ring size must be in 16..8192.");
        if (cfg.ChunkSize <= 0) throw new ArgumentOutOfRangeException(nameof(cfg.ChunkSize));
        if (!float.IsFinite(cfg.LearningRate) || cfg.LearningRate <= 0f) throw new ArgumentOutOfRangeException(nameof(cfg.LearningRate));
        if (!float.IsFinite(cfg.MaxGradNorm) || cfg.MaxGradNorm <= 0f) throw new ArgumentOutOfRangeException(nameof(cfg.MaxGradNorm));
        if (cfg.EnforceMaxModelParams && cfg.TargetModelParamCount > TttE2eConfig.DefaultMaxModelParams)
        {
            throw new InvalidOperationException(
                $"TTT-E2E prototype targets <= 4B parameter models (configured {cfg.TargetModelParamCount:N0} > {TttE2eConfig.DefaultMaxModelParams:N0}). " +
                "Prefill activation memory (2x-4x) exceeds 32 GiB UMA budget on larger checkpoints.");
        }
    }
}
