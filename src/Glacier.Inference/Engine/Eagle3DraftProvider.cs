namespace Glacier.Inference.Engine;

using System;
using System.Buffers;
using System.IO;
using System.Runtime.CompilerServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

/// <summary>
/// Snapshot of EAGLE-3 / P-EAGLE speculative draft provider telemetry.
/// </summary>
public readonly record struct Eagle3DraftMetrics(
    bool IsGpuAccelerated,
    int HiddenSize,
    int VocabSize,
    long DraftRounds,
    long DraftedTokens,
    long AcceptedTokens)
{
    public double AcceptanceRate => DraftedTokens > 0 ? (double)AcceptedTokens / DraftedTokens : 0.0;
}

/// <summary>
/// Milestone A3 / Research #6: First-class <see cref="IDraftProvider"/> bridging GPU <see cref="CudaEagle3DraftHead"/>
/// (with automatic CPU <see cref="Eagle3FusionDraftHead"/> fallback) directly into <see cref="SpeculativeEngine"/>
/// and <c>ContinuousBatchEngine</c>.
/// <para>
/// Supports loading Phase C Colab <c>P-EAGLE</c> / <c>EAGLE-3</c> GGUF sidecars (<c>eagle3.fc.weight</c> /
/// <c>blk.0.nextn.eh_proj.weight</c>, optional <c>eagle3.fc.bias</c>, and either sidecar <c>lm_head.weight</c> or
/// the target model's shared output head) as well as direct in-memory weights for deterministic parity verification.
/// </para>
/// </summary>
public sealed unsafe class Eagle3DraftProvider : IDraftProvider
{
    private readonly IHiddenStateSource _trunk;
    private readonly int _hiddenSize;
    private readonly int _vocabSize;
    private readonly CudaEagle3DraftHead? _cudaHead;
    private readonly Eagle3FusionDraftHead? _cpuHead;
    private readonly GpuContext? _ownedGpu;

    private readonly float[] _lowScratch;
    private readonly float[] _midScratch;
    private readonly float[] _highScratch;
    private readonly float[] _fusedScratch;
    private readonly float[] _logitsScratch;
    private readonly float[] _probsScratch;

    private long _draftRounds;
    private long _draftedTokens;
    private long _acceptedTokens;
    private bool _disposed;

    public bool IsGpuAccelerated => _cudaHead != null;
    public int HiddenSize => _hiddenSize;
    public int VocabSize => _vocabSize;

    private Eagle3DraftProvider(
        IHiddenStateSource trunk,
        int hiddenSize,
        int vocabSize,
        CudaEagle3DraftHead? cudaHead,
        Eagle3FusionDraftHead? cpuHead,
        GpuContext? ownedGpu)
    {
        _trunk = trunk ?? throw new ArgumentNullException(nameof(trunk));
        _hiddenSize = hiddenSize;
        _vocabSize = vocabSize;
        _cudaHead = cudaHead;
        _cpuHead = cpuHead;
        _ownedGpu = ownedGpu;

        _trunk.EnablePositionHistory();

        _lowScratch = new float[hiddenSize];
        _midScratch = new float[hiddenSize];
        _highScratch = new float[hiddenSize];
        _fusedScratch = new float[hiddenSize];
        _logitsScratch = new float[vocabSize];
        _probsScratch = new float[vocabSize];
    }

    /// <summary>
    /// Creates an <see cref="Eagle3DraftProvider"/> from in-memory FP32 fusion and LM-head weights,
    /// using bare-metal <see cref="CudaEagle3DraftHead"/> when CUDA is available and requested.
    /// </summary>
    public static Eagle3DraftProvider FromWeights(
        IHiddenStateSource trunk,
        int hiddenSize,
        int vocabSize,
        float[] fusionWeight,
        float[] lmHead,
        float[]? fusionBias = null,
        float rmsEps = 1e-6f,
        bool preferGpu = true,
        GpuContext? gpu = null)
    {
        ArgumentNullException.ThrowIfNull(trunk);
        ArgumentNullException.ThrowIfNull(fusionWeight);
        ArgumentNullException.ThrowIfNull(lmHead);

        GpuContext? ownedGpu = null;
        CudaEagle3DraftHead? cudaHead = null;
        Eagle3FusionDraftHead? cpuHead = null;

        if (preferGpu && (gpu != null || GpuContext.IsSupported))
        {
            try
            {
                GpuContext activeGpu = gpu ?? (ownedGpu = new GpuContext(0));
                cudaHead = new CudaEagle3DraftHead(
                    activeGpu,
                    hiddenSize,
                    vocabSize,
                    fusionWeight,
                    lmHead,
                    fusionBias != null ? fusionBias.AsSpan() : ReadOnlySpan<float>.Empty,
                    rmsEps);
            }
            catch
            {
                ownedGpu?.Dispose();
                ownedGpu = null;
                cudaHead = null;
            }
        }

        if (cudaHead == null)
        {
            cpuHead = new Eagle3FusionDraftHead(hiddenSize, vocabSize, fusionWeight, lmHead, fusionBias, rmsEps);
        }

        return new Eagle3DraftProvider(trunk, hiddenSize, vocabSize, cudaHead, cpuHead, ownedGpu);
    }

    /// <summary>
    /// Loads a <c>P-EAGLE</c> / <c>EAGLE-3</c> GGUF sidecar (<c>eagle3.fc.weight</c> or <c>blk.0.nextn.eh_proj.weight</c>,
    /// optional bias, and optional <c>lm_head.weight</c> falling back to <paramref name="targetWeights"/>'s output head).
    /// </summary>
    public static Eagle3DraftProvider LoadFromSidecar(
        IHiddenStateSource trunk,
        ModelWeights targetWeights,
        string sidecarPath,
        bool preferGpu = true,
        GpuContext? gpu = null)
    {
        ArgumentNullException.ThrowIfNull(trunk);
        ArgumentNullException.ThrowIfNull(targetWeights);
        if (string.IsNullOrWhiteSpace(sidecarPath))
            throw new ArgumentException("Sidecar path cannot be empty.", nameof(sidecarPath));
        if (!File.Exists(sidecarPath))
            throw new FileNotFoundException($"P-EAGLE/EAGLE-3 sidecar GGUF not found: '{sidecarPath}'.", sidecarPath);

        using var gguf = GgufFile.Open(sidecarPath);
        int hiddenSize = targetWeights.EmbeddingLength;
        int vocabSize = targetWeights.VocabSize;

        GgufTensorInfo? fcTensor = null;
        string[] fcCandidates = ["eagle3.fc.weight", "blk.0.nextn.fc.weight", "blk.0.nextn.eh_proj.weight", "fc.weight"];
        foreach (string name in fcCandidates)
        {
            if (gguf.TryGetTensor(name, out fcTensor) && fcTensor != null)
                break;
        }

        if (fcTensor == null)
            throw new InvalidDataException($"EAGLE-3 sidecar '{sidecarPath}' missing fusion weight tensor (expected one of: {string.Join(", ", fcCandidates)}).");

        long expectedFusionElems = checked(3L * hiddenSize * hiddenSize);
        float[] fusionWeight = ExtractTensorAsF32(gguf, fcTensor, expectedFusionElems);

        float[]? fusionBias = null;
        string[] biasCandidates = ["eagle3.fc.bias", "blk.0.nextn.fc.bias", "blk.0.nextn.eh_proj.bias", "fc.bias"];
        foreach (string name in biasCandidates)
        {
            if (gguf.TryGetTensor(name, out var biasTensor) && biasTensor != null)
            {
                fusionBias = ExtractTensorAsF32(gguf, biasTensor, hiddenSize);
                break;
            }
        }

        long expectedLmHeadElems = checked((long)vocabSize * hiddenSize);
        float[] lmHead;
        if (gguf.TryGetTensor("blk.0.nextn.lm_head.weight", out var nextnLmTensor) && nextnLmTensor != null)
        {
            lmHead = ExtractTensorAsF32(gguf, nextnLmTensor, expectedLmHeadElems);
        }
        else if (gguf.TryGetTensor("lm_head.weight", out var lmTensor) && lmTensor != null)
        {
            lmHead = ExtractTensorAsF32(gguf, lmTensor, expectedLmHeadElems);
        }
        else if (gguf.TryGetTensor("output.weight", out var outTensor) && outTensor != null)
        {
            lmHead = ExtractTensorAsF32(gguf, outTensor, expectedLmHeadElems);
        }
        else if (targetWeights.OutWeight != null)
        {
            lmHead = ExtractModelPointerAsF32(targetWeights.OutType, targetWeights.OutWeight, vocabSize, hiddenSize);
        }
        else
        {
            throw new InvalidDataException($"EAGLE-3 sidecar '{sidecarPath}' has no lm_head.weight/output.weight and target model has no OutWeight.");
        }

        return FromWeights(
            trunk,
            hiddenSize,
            vocabSize,
            fusionWeight,
            lmHead,
            fusionBias,
            targetWeights.RmsNormEps,
            preferGpu,
            gpu);
    }

    public Eagle3DraftMetrics GetMetrics() =>
        new(IsGpuAccelerated, _hiddenSize, _vocabSize, _draftRounds, _draftedTokens, _acceptedTokens);

    public void Reset()
    {
        // Stateless per-step fusion over trunk position history; nothing to clear.
    }

    public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty || maxDraftTokens <= 0 || draftTokens.IsEmpty)
            return 0;

        int count = Math.Min(maxDraftTokens, draftTokens.Length);
        int lastPos = tokens.Length - 1;
        if (!PopulateTripleHiddenContext(lastPos, tokens[lastPos]))
            return 0;

        _draftRounds++;
        for (int step = 0; step < count; step++)
        {
            RunFuseAndProject(_lowScratch, _midScratch, _highScratch, _logitsScratch, _fusedScratch);
            int nextTok = ArgMax(_logitsScratch);
            draftTokens[step] = nextTok;

            if (step + 1 < count)
            {
                // Advance autoregressive P-EAGLE context: shift hidden window and inject next token embedding as low feature.
                Buffer.BlockCopy(_midScratch, 0, _lowScratch, 0, _hiddenSize * sizeof(float));
                Buffer.BlockCopy(_highScratch, 0, _midScratch, 0, _hiddenSize * sizeof(float));
                Buffer.BlockCopy(_fusedScratch, 0, _highScratch, 0, _hiddenSize * sizeof(float));
                _trunk.CopyTokenEmbedding(nextTok, _lowScratch);
            }
        }

        return count;
    }

    public int DraftWithProbabilities(
        ReadOnlySpan<int> tokens,
        ReadOnlySpan<int> recentTokens,
        int maxDraftTokens,
        SamplingOptions sampling,
        Sampler sampler,
        int targetVocabSize,
        Span<int> draftTokens,
        Span<float> draftProbs)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty || maxDraftTokens <= 0 || draftTokens.IsEmpty || targetVocabSize != _vocabSize)
            return 0;

        int count = Math.Min(maxDraftTokens, draftTokens.Length);
        if (draftProbs.Length < checked(count * _vocabSize))
            return 0;

        int lastPos = tokens.Length - 1;
        if (!PopulateTripleHiddenContext(lastPos, tokens[lastPos]))
            return 0;

        _draftRounds++;
        int recentCapacity = recentTokens.Length + count;
        int[]? rentedRecent = null;
        Span<int> recentBuf = recentCapacity <= 256
            ? stackalloc int[recentCapacity]
            : (rentedRecent = ArrayPool<int>.Shared.Rent(recentCapacity)).AsSpan(0, recentCapacity);

        try
        {
            recentTokens.CopyTo(recentBuf);
            int recentLen = recentTokens.Length;

            for (int step = 0; step < count; step++)
            {
                RunFuseAndProject(_lowScratch, _midScratch, _highScratch, _logitsScratch, _fusedScratch);

                Span<float> rowProbs = draftProbs.Slice(step * _vocabSize, _vocabSize);
                Sampler.ComputeFilteredDistribution(_logitsScratch, sampling, recentBuf.Slice(0, recentLen), rowProbs);
                int nextTok = Sampler.SampleFromDistribution(rowProbs, sampler.Rng);
                if ((uint)nextTok >= (uint)_vocabSize)
                    nextTok = ArgMax(_logitsScratch);
                draftTokens[step] = nextTok;
                recentBuf[recentLen++] = nextTok;

                if (step + 1 < count)
                {
                    Buffer.BlockCopy(_midScratch, 0, _lowScratch, 0, _hiddenSize * sizeof(float));
                    Buffer.BlockCopy(_highScratch, 0, _midScratch, 0, _hiddenSize * sizeof(float));
                    Buffer.BlockCopy(_fusedScratch, 0, _highScratch, 0, _hiddenSize * sizeof(float));
                    _trunk.CopyTokenEmbedding(nextTok, _lowScratch);
                }
            }

            return count;
        }
        finally
        {
            if (rentedRecent != null)
                ArrayPool<int>.Shared.Return(rentedRecent);
        }
    }

    public void OnFeedback(int draftedCount, int acceptedCount, double roundLatencyMs)
    {
        if (draftedCount > 0)
            _draftedTokens += draftedCount;
        if (acceptedCount > 0)
            _acceptedTokens += acceptedCount;
    }

    private bool PopulateTripleHiddenContext(int lastPos, int lastToken)
    {
        // Use the most recent trunk hidden state as high, previous position (or current) as mid,
        // and token embedding of lastToken as low (matching EAGLE-3 feature + embedding fusion).
        bool hasHigh = _trunk.TryGetHiddenStateAt(lastPos, _highScratch);
        if (!hasHigh)
        {
            ReadOnlySpan<float> latest = _trunk.GetLastHiddenState();
            if (latest.Length < _hiddenSize)
                return false;
            latest.Slice(0, _hiddenSize).CopyTo(_highScratch);
        }

        if (lastPos > 0 && _trunk.TryGetHiddenStateAt(lastPos - 1, _midScratch))
        {
            // populated
        }
        else
        {
            Buffer.BlockCopy(_highScratch, 0, _midScratch, 0, _hiddenSize * sizeof(float));
        }

        _trunk.CopyTokenEmbedding(lastToken, _lowScratch);
        return true;
    }

    private void RunFuseAndProject(
        ReadOnlySpan<float> low,
        ReadOnlySpan<float> mid,
        ReadOnlySpan<float> high,
        Span<float> logitsOut,
        Span<float> fusedOut)
    {
        if (_cudaHead != null)
        {
            _cudaHead.FuseAndProjectParallel(low, mid, high, batchK: 1, logitsOut, fusedOut);
        }
        else
        {
            _cpuHead!.Fuse(low, mid, high, fusedOut);
            _cpuHead.ComputeLogits(fusedOut, logitsOut);
        }
    }

    private static float[] ExtractTensorAsF32(GgufFile gguf, GgufTensorInfo tensor, long expectedElems)
    {
        long totalElems = 1;
        for (int i = 0; i < tensor.Dimensions.Length; i++)
            totalElems = checked(totalElems * (long)tensor.Dimensions[i]);
        if (totalElems != expectedElems)
            throw new InvalidDataException($"Tensor '{tensor.Name}' element count {totalElems} != expected {expectedElems}.");

        byte* ptr = gguf.GetTensorPointer(tensor.Name);
        if (ptr == null)
            throw new InvalidDataException($"Tensor '{tensor.Name}' has null pointer in GGUF.");

        int rows = tensor.Dimensions.Length >= 2 ? checked((int)tensor.Dimensions[1]) : 1;
        int cols = checked((int)tensor.Dimensions[0]);
        return ExtractModelPointerAsF32(tensor.Type, ptr, rows, cols);
    }

    private static float[] ExtractModelPointerAsF32(GgufType type, byte* ptr, int rows, int cols)
    {
        var result = new float[checked(rows * cols)];
        fixed (float* pDst = result)
        {
            if (type == GgufType.F32)
            {
                Buffer.MemoryCopy(ptr, pDst, (long)result.Length * sizeof(float), (long)result.Length * sizeof(float));
            }
            else
            {
                for (int r = 0; r < rows; r++)
                {
                    QuantKernels.ExtractEmbedding(type, ptr, r, pDst + (long)r * cols, cols);
                }
            }
        }
        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ArgMax(ReadOnlySpan<float> logits)
    {
        int bestIdx = 0;
        float bestVal = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            float v = logits[i];
            if (v > bestVal)
            {
                bestVal = v;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _cudaHead?.Dispose();
        _ownedGpu?.Dispose();
    }
}
