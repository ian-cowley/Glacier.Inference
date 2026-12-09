namespace Glacier.Inference.Compression;

using System;
using Glacier.Inference.Engine;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Minimal, Native AOT-compatible contract for a causal next-token logit source used by
/// <see cref="NeuralProbabilityProvider"/> and <see cref="TokenSurprisalScorer"/>.
/// Running strictly token-by-token via <see cref="ForwardToken"/> ensures bit-identical
/// encoder and decoder state across KV caches and recurrent SSM layers.
/// </summary>
public interface INextTokenLogitProvider
{
    /// <summary>Vocabulary size (number of logits emitted per step).</summary>
    int VocabSize { get; }

    /// <summary>Maximum sequence length supported before a KV/state reset is required.</summary>
    int MaxSeqLen { get; }

    /// <summary>Optional Beginning-Of-Sequence token ID (<c>&lt; 0</c> if none).</summary>
    int BosTokenId { get; }

    /// <summary>Resets all KV caches and recurrent state to an empty context.</summary>
    void Reset();

    /// <summary>
    /// Evaluates a single token at <paramref name="position"/> and writes the resulting
    /// next-token logits into <paramref name="logitsOut"/> (length &gt;= <see cref="VocabSize"/>).
    /// </summary>
    void ForwardToken(int tokenId, int position, Span<float> logitsOut);
}

/// <summary>
/// Adapts any <see cref="ISpeculativeTarget"/> (including <see cref="InferenceSession"/>)
/// to <see cref="INextTokenLogitProvider"/> for deterministic token-by-token neural compression and surprisal scoring.
/// </summary>
public sealed class InferenceSessionLogitProvider : INextTokenLogitProvider
{
    private readonly ISpeculativeTarget _target;

    public InferenceSessionLogitProvider(ISpeculativeTarget target)
    {
        _target = target ?? throw new ArgumentNullException(nameof(target));
        if (!target.SupportsLogitVerification)
            throw new NotSupportedException("The supplied inference target does not expose raw logits.");
    }

    public ISpeculativeTarget Target => _target;
    public BpeTokenizer Tokenizer => _target.Tokenizer;
    public int VocabSize => _target.VocabSize;
    public int MaxSeqLen => _target.MaxSeqLen;
    public int BosTokenId => _target.Tokenizer.BosTokenId;

    public void Reset() => _target.ResetKvCache();

    public void ForwardToken(int tokenId, int position, Span<float> logitsOut)
    {
        if ((uint)tokenId >= (uint)VocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId), tokenId, $"Token ID must be in [0, {VocabSize - 1}].");
        if (logitsOut.Length < VocabSize)
            throw new ArgumentException($"Logits buffer length ({logitsOut.Length}) is smaller than VocabSize ({VocabSize}).", nameof(logitsOut));

        _target.ForwardToken(tokenId, position, computeLogits: true);
        _target.CopyCurrentLogits(logitsOut);
    }
}
