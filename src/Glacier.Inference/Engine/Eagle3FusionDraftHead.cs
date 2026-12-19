namespace Glacier.Inference.Engine;

using System;

/// <summary>Outcome of an exact speculative verification round.</summary>
/// <param name="AcceptedCount">Number of draft tokens accepted (<c>0..k</c>).</param>
/// <param name="NextToken">Residual-corrected token on rejection, or the bonus token when all <c>k</c> drafts were accepted.</param>
public readonly record struct LeviathanResult(int AcceptedCount, int NextToken);

/// <summary>
/// EAGLE-3 style fusion draft head (RFC #6): fuses low / mid / high target hidden states
/// (<c>concat -&gt; linear(3H -&gt; H) -&gt; RMSNorm</c>), projects to vocabulary logits, and provides exact Leviathan
/// speculative-sampling verification with residual <c>norm(max(0, p - q))</c> resampling.
/// </summary>
public sealed class Eagle3FusionDraftHead
{
    private readonly int _hidden;
    private readonly int _vocab;
    private readonly float[] _fusionWeight; // [H, 3H] row-major
    private readonly float[] _fusionBias;   // [H] or empty
    private readonly float[] _lmHead;       // [V, H] row-major
    private readonly float _rmsEps;

    public Eagle3FusionDraftHead(
        int hiddenSize,
        int vocabSize,
        float[] fusionWeight,
        float[] lmHead,
        float[]? fusionBias = null,
        float rmsEps = 1e-6f)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        ArgumentNullException.ThrowIfNull(fusionWeight);
        ArgumentNullException.ThrowIfNull(lmHead);
        if (!float.IsFinite(rmsEps) || rmsEps <= 0f)
            throw new ArgumentOutOfRangeException(nameof(rmsEps), rmsEps, "rmsEps must be finite and positive.");

        long fusionCount = checked(3L * hiddenSize * hiddenSize);
        long headCount = checked((long)vocabSize * hiddenSize);
        if (fusionWeight.LongLength != fusionCount)
            throw new ArgumentException($"fusionWeight must hold 3*H*H = {fusionCount} elements.", nameof(fusionWeight));
        if (lmHead.LongLength != headCount)
            throw new ArgumentException($"lmHead must hold V*H = {headCount} elements.", nameof(lmHead));
        if (fusionBias != null && fusionBias.Length != hiddenSize)
            throw new ArgumentException($"fusionBias must hold {hiddenSize} elements.", nameof(fusionBias));

        _hidden = hiddenSize;
        _vocab = vocabSize;
        _fusionWeight = fusionWeight;
        _lmHead = lmHead;
        _fusionBias = fusionBias ?? [];
        _rmsEps = rmsEps;
    }

    public int HiddenSize => _hidden;
    public int VocabSize => _vocab;

    /// <summary>Fuses low/mid/high hidden states into the draft hidden state.</summary>
    public void Fuse(ReadOnlySpan<float> low, ReadOnlySpan<float> mid, ReadOnlySpan<float> high, Span<float> fused)
    {
        if (low.Length != _hidden || mid.Length != _hidden || high.Length != _hidden)
            throw new ArgumentException($"Each hidden state must hold {_hidden} elements.");
        if (fused.Length < _hidden)
            throw new ArgumentException($"fused must hold {_hidden} elements.", nameof(fused));

        int stride = 3 * _hidden;
        double sumSq = 0;
        for (int r = 0; r < _hidden; r++)
        {
            ReadOnlySpan<float> row = _fusionWeight.AsSpan(r * stride, stride);
            float acc = _fusionBias.Length > 0 ? _fusionBias[r] : 0f;
            for (int i = 0; i < _hidden; i++) acc += row[i] * low[i];
            for (int i = 0; i < _hidden; i++) acc += row[_hidden + i] * mid[i];
            for (int i = 0; i < _hidden; i++) acc += row[2 * _hidden + i] * high[i];
            fused[r] = acc;
            sumSq += (double)acc * acc;
        }

        float inv = 1f / MathF.Sqrt((float)(sumSq / _hidden) + _rmsEps);
        for (int r = 0; r < _hidden; r++) fused[r] *= inv;
    }

    /// <summary>Projects a fused hidden state to vocabulary logits.</summary>
    public void ComputeLogits(ReadOnlySpan<float> fused, Span<float> logits)
    {
        if (fused.Length < _hidden)
            throw new ArgumentException($"fused must hold {_hidden} elements.", nameof(fused));
        if (logits.Length < _vocab)
            throw new ArgumentException($"logits must hold {_vocab} elements.", nameof(logits));

        for (int v = 0; v < _vocab; v++)
        {
            ReadOnlySpan<float> row = _lmHead.AsSpan(v * _hidden, _hidden);
            float acc = 0f;
            for (int i = 0; i < _hidden; i++) acc += row[i] * fused[i];
            logits[v] = acc;
        }
    }

    /// <summary>Numerically stable softmax with temperature (<c>temperature &gt; 0</c>).</summary>
    public static void Softmax(ReadOnlySpan<float> logits, Span<float> probs, float temperature = 1f)
    {
        if (probs.Length < logits.Length)
            throw new ArgumentException("probs buffer too small.", nameof(probs));
        if (!float.IsFinite(temperature) || temperature <= 0f)
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "Temperature must be finite and positive.");
        if (logits.IsEmpty) return;

        float max = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
            if (float.IsFinite(logits[i]) && logits[i] > max) max = logits[i];

        if (!float.IsFinite(max))
        {
            probs.Slice(0, logits.Length).Fill(1f / logits.Length);
            return;
        }

        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            float e = float.IsFinite(logits[i]) ? MathF.Exp((logits[i] - max) / temperature) : 0f;
            probs[i] = e;
            sum += e;
        }

        float inv = (float)(1.0 / sum);
        for (int i = 0; i < logits.Length; i++) probs[i] *= inv;
    }

    /// <summary>
    /// Exact Leviathan et al. speculative verification.
    /// </summary>
    /// <param name="draftTokens">Proposed tokens <c>x_1..x_k</c>.</param>
    /// <param name="draftProbs"><c>k x V</c> draft distributions <c>q_i</c> that <c>x_i</c> was sampled from.</param>
    /// <param name="targetProbs"><c>(k+1) x V</c> target distributions <c>p_i</c> (last row is used for the bonus token).</param>
    /// <param name="vocabSize">Vocabulary size <c>V</c>.</param>
    /// <param name="uniform">Uniform <c>[0,1)</c> source (deterministic injection for tests).</param>
    public static LeviathanResult VerifyLeviathan(
        ReadOnlySpan<int> draftTokens,
        ReadOnlySpan<float> draftProbs,
        ReadOnlySpan<float> targetProbs,
        int vocabSize,
        Func<double> uniform)
    {
        ArgumentNullException.ThrowIfNull(uniform);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        int k = draftTokens.Length;
        long expectedDraft = checked((long)k * vocabSize);
        long expectedTarget = checked((long)(k + 1) * vocabSize);
        if (draftProbs.Length < expectedDraft)
            throw new ArgumentException($"draftProbs must hold k*V = {expectedDraft} elements.", nameof(draftProbs));
        if (targetProbs.Length < expectedTarget)
            throw new ArgumentException($"targetProbs must hold (k+1)*V = {expectedTarget} elements.", nameof(targetProbs));

        for (int i = 0; i < k; i++)
        {
            int x = draftTokens[i];
            if ((uint)x >= (uint)vocabSize)
                throw new ArgumentOutOfRangeException(nameof(draftTokens), x, "Draft token outside vocabulary.");

            ReadOnlySpan<float> q = draftProbs.Slice(i * vocabSize, vocabSize);
            ReadOnlySpan<float> p = targetProbs.Slice(i * vocabSize, vocabSize);
            float qx = q[x];
            float px = p[x];

            double accept = qx > 0f && float.IsFinite(qx) && float.IsFinite(px)
                ? Math.Min(1.0, (double)px / qx)
                : 0.0;
            if (uniform() < accept)
                continue;

            return new LeviathanResult(i, SampleResidual(p, q, uniform()));
        }

        ReadOnlySpan<float> bonus = targetProbs.Slice(k * vocabSize, vocabSize);
        return new LeviathanResult(k, SampleCategorical(bonus, uniform()));
    }

    private static int SampleResidual(ReadOnlySpan<float> p, ReadOnlySpan<float> q, double u)
    {
        double z = 0;
        for (int v = 0; v < p.Length; v++)
        {
            float d = p[v] - q[v];
            if (d > 0f && float.IsFinite(d)) z += d;
        }

        if (z <= 0)
            return SampleCategorical(p, u);

        double target = u * z;
        double cum = 0;
        int last = 0;
        for (int v = 0; v < p.Length; v++)
        {
            float d = p[v] - q[v];
            if (d <= 0f || !float.IsFinite(d)) continue;
            cum += d;
            last = v;
            if (target < cum) return v;
        }
        return last;
    }

    private static int SampleCategorical(ReadOnlySpan<float> probs, double u)
    {
        double total = 0;
        for (int v = 0; v < probs.Length; v++)
            if (probs[v] > 0f && float.IsFinite(probs[v])) total += probs[v];
        if (total <= 0) return 0;

        double target = u * total;
        double cum = 0;
        int last = 0;
        for (int v = 0; v < probs.Length; v++)
        {
            if (probs[v] <= 0f || !float.IsFinite(probs[v])) continue;
            cum += probs[v];
            last = v;
            if (target < cum) return v;
        }
        return last;
    }
}
