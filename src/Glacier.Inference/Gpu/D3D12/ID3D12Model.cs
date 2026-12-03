namespace Glacier.Inference.Gpu.D3D12;

using System;

/// <summary>
/// Common interface for Direct3D 12 GPU compute LLM inference models.
/// </summary>
public interface ID3D12Model : IDisposable
{
    Glacier.Inference.Memory.KvCachePrecision KvPrecision => Glacier.Inference.Memory.KvCachePrecision.Fp32;
    void Forward(int token, int pos, Span<float> logits, bool computeLogits = true);
    void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true);
    void ForwardStage(int token, int pos, ReadOnlySpan<float> inputX, Span<float> outputX, Span<float> logits, bool computeLogits)
        => Forward(token, pos, logits, computeLogits);
    void ForwardBatchStage(ReadOnlySpan<int> tokens, int startPos, ReadOnlySpan<float> inputXBatch, Span<float> outputXBatch, Span<float> logits, bool computeLogits)
    {
        int dim = tokens.Length > 0 ? Math.Max(inputXBatch.Length, outputXBatch.Length) / tokens.Length : 0;
        for (int i = 0; i < tokens.Length; i++)
        {
            bool isLast = i == tokens.Length - 1;
            var inSlice = !inputXBatch.IsEmpty && dim > 0 ? inputXBatch.Slice(i * dim, dim) : ReadOnlySpan<float>.Empty;
            var outSlice = !outputXBatch.IsEmpty && dim > 0 ? outputXBatch.Slice(i * dim, dim) : Span<float>.Empty;
            ForwardStage(tokens[i], startPos + i, inSlice, outSlice, isLast && computeLogits ? logits : Span<float>.Empty, isLast && computeLogits);
        }
    }
    void ResetKvCache();

    /// <summary>
    /// True when this backend keeps logits in device memory and can perform repetition-penalty,
    /// argmax, and candidate shortlisting on GPU without copying the full vocabulary to host memory.
    /// </summary>
    bool SupportsDeviceSampling => false;

    void ForwardDeviceOnly(int token, int pos, bool computeLogits = true)
        => throw new NotSupportedException("Backend does not support device-resident sampling.");

    void ForwardBatchDeviceOnly(ReadOnlySpan<int> tokens, int startPos, bool computeLogits = true)
        => throw new NotSupportedException("Backend does not support device-resident sampling.");

    int SampleDeviceToken(
        Glacier.Inference.Sampling.SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Glacier.Inference.Sampling.Sampler fallbackSampler)
        => throw new NotSupportedException("Backend does not support device-resident sampling.");

    int ForwardAndSampleDevice(
        int token,
        int pos,
        Glacier.Inference.Sampling.SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Glacier.Inference.Sampling.Sampler fallbackSampler)
    {
        ForwardDeviceOnly(token, pos, computeLogits: true);
        return SampleDeviceToken(options, recentTokens, fallbackSampler);
    }

    void CopyDeviceLogitsToHost(Span<float> destination)
        => throw new NotSupportedException("Backend does not support device-resident logits copy.");
}
