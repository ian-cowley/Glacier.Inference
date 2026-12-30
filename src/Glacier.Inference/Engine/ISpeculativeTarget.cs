namespace Glacier.Inference.Engine;

using System;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Target model interface for speculative decoding verification.
/// Implemented by <see cref="InferenceSession"/> and test harnesses.
/// </summary>
public interface ISpeculativeTarget : IDisposable
{
    int MaxSeqLen { get; }
    BpeTokenizer Tokenizer { get; }

    int VocabSize => Tokenizer.VocabSize;
    bool SupportsLogitVerification => false;
    bool SupportsPerStepVerificationSnapshots => false;
    bool SupportsDeviceVerificationSnapshots => false;
    int MaxDeviceVerificationBatch => int.MaxValue;
    bool IsRingBufferEnabled => false;
    long StateSnapshotBytes => 0;

    /// <summary>
    /// True when the target holds recurrent/SSM state that cannot be saved and restored on draft rejection.
    /// </summary>
    bool HasUnsnapshottableRecurrentState => false;

    /// <summary>
    /// True when the target executes Mixture-of-Experts layers with routed experts offloaded to host RAM/CPU.
    /// </summary>
    bool IsRamOffloadedMoe => false;

    /// <summary>
    /// Observed or estimated fraction (0.0..1.0) of MoE expert lookups hitting GPU VRAM.
    /// </summary>
    double ExpertVramHitRate => 1.0;

    /// <summary>
    /// True when the target uses a pure positional causal KV cache where stale entries at positions &gt;= pos
    /// are causally masked out and safely overwritten without requiring a full <see cref="Prefill"/>.
    /// </summary>
    bool CanOverwriteKvFromPrefix => false;

    void ResetKvCache();
    void Prefill(ReadOnlySpan<int> promptTokens);
    int SampleNextToken(SamplingOptions options, ReadOnlySpan<int> recentTokens = default);

    int SampleNextTokenWithBitmask(
        SamplingOptions options,
        ReadOnlySpan<uint> grammarBitmask,
        ReadOnlySpan<int> recentTokens = default,
        Sampler? sampler = null)
    {
        if (grammarBitmask.IsEmpty)
            return SampleNextToken(options, recentTokens);

        int vocab = VocabSize;
        float[] rented = System.Buffers.ArrayPool<float>.Shared.Rent(vocab);
        try
        {
            Span<float> logits = rented.AsSpan(0, vocab);
            CopyCurrentLogits(logits);
            return (sampler ?? new Sampler(0)).Sample(logits, options, recentTokens, grammarBitmask);
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(rented);
        }
    }
    void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens);
    void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens, byte[][]? perStepSnapshots)
        => VerifyBatch(tokens, startPos, predictedTokens);

    void ForwardToken(int token, int pos, bool computeLogits);

    void CopyCurrentLogits(Span<float> destination) => throw new NotSupportedException("Target does not expose raw logits.");

    void VerifyBatchLogits(ReadOnlySpan<int> tokens, int startPos, Span<float> batchLogitsOut)
    {
        int vocabSize = VocabSize;
        for (int i = 0; i < tokens.Length; i++)
        {
            ForwardToken(tokens[i], startPos + i, computeLogits: true);
            CopyCurrentLogits(batchLogitsOut.Slice(i * vocabSize, vocabSize));
        }
    }

    void VerifyBatchLogits(ReadOnlySpan<int> tokens, int startPos, Span<float> batchLogitsOut, byte[][]? perStepSnapshots)
        => VerifyBatchLogits(tokens, startPos, batchLogitsOut);

    void SaveRecurrentState(Span<byte> destination) { }
    void RestoreRecurrentState(ReadOnlySpan<byte> snapshot) { }
    void RestoreVerificationSnapshot(int stepIndex)
        => throw new NotSupportedException("Target does not support device verification snapshots.");
}
