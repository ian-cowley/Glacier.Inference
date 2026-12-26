namespace Glacier.Inference.Model;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Quant;

/// <summary>
/// Contiguous unmanaged Key-Value Cache tailored specifically for Gemma 4's
/// alternating Sliding Window Attention (SWA) and full-attention dense layers.
/// SWA layers: 8 KV heads x 256 head dimension = 2048 floats per token
/// Dense layers: 2 KV heads x 512 head dimension = 1024 floats per token
/// </summary>
public sealed unsafe class Gemma4KvCache : IDisposable
{
    private readonly int _layers;
    private readonly int _maxSeqLen;
    private readonly KvCachePrecision _precision;
    private readonly int[] _layerHeadsKv;
    private readonly int[] _layerHeadDims;
    private readonly long[] _layerSlotBytes;
    private readonly long[] _layerByteOffsetsK;
    private readonly long[] _layerByteOffsetsV;
    private readonly long _totalBytes;

    private byte* _kBuffer;
    private byte* _vBuffer;
    private bool _disposed;

    public int MaxSeqLen => _maxSeqLen;
    public int Layers => _layers;
    public KvCachePrecision Precision => _precision;
    public long TotalBytes => _totalBytes * 2L;

    public Gemma4KvCache(
        int layers,
        int maxSeqLen,
        bool[]? swaPattern,
        int[]? headsKvPattern,
        int defaultHeadDim,
        KvCachePrecision precision = KvCachePrecision.Fp32,
        int[]? headDimsPattern = null)
    {
        _layers = layers;
        _maxSeqLen = maxSeqLen;
        _precision = precision switch
        {
            KvCachePrecision.Auto => KvCachePrecision.Fp32,
            KvCachePrecision.TurboQuant3 => KvCachePrecision.Q4_0,
            _ => precision
        };

        _layerHeadsKv = new int[layers];
        _layerHeadDims = new int[layers];
        _layerSlotBytes = new long[layers];
        _layerByteOffsetsK = new long[layers];
        _layerByteOffsetsV = new long[layers];

        long runningByteOffset = 0;
        for (int l = 0; l < layers; l++)
        {
            bool isSwa = swaPattern != null && l < swaPattern.Length ? swaPattern[l] : ((l + 1) % 6 != 0);
            int headsKv = headsKvPattern != null && l < headsKvPattern.Length ? headsKvPattern[l] : (isSwa ? 8 : 2);
            int headDim = (headDimsPattern != null && l < headDimsPattern.Length && headDimsPattern[l] > 0)
                ? headDimsPattern[l]
                : (isSwa ? 256 : (defaultHeadDim > 0 ? defaultHeadDim : 512));
            long slotBytes = KVCache.GetSlotByteSize(headDim, _precision);

            _layerHeadsKv[l] = headsKv;
            _layerHeadDims[l] = headDim;
            _layerSlotBytes[l] = slotBytes;
            _layerByteOffsetsK[l] = runningByteOffset;
            _layerByteOffsetsV[l] = runningByteOffset;

            runningByteOffset += (long)headsKv * maxSeqLen * slotBytes;
        }

        _totalBytes = runningByteOffset;
        _kBuffer = (byte*)NativeMemory.AllocZeroed((nuint)_totalBytes);
        _vBuffer = (byte*)NativeMemory.AllocZeroed((nuint)_totalBytes);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private byte* GetKeySlotPtr(int layer, int headKv, int pos)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position {pos} is out of range [0, {_maxSeqLen}).");

        long slotBytes = _layerSlotBytes[layer];
        long offset = _layerByteOffsetsK[layer] + ((long)headKv * _maxSeqLen + pos) * slotBytes;
        return _kBuffer + offset;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private byte* GetValSlotPtr(int layer, int headKv, int pos)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position {pos} is out of range [0, {_maxSeqLen}).");

        long slotBytes = _layerSlotBytes[layer];
        long offset = _layerByteOffsetsV[layer] + ((long)headKv * _maxSeqLen + pos) * slotBytes;
        return _vBuffer + offset;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float* GetKeyPtr(int layer, int headKv, int pos)
    {
        if (_precision != KvCachePrecision.Fp32)
            throw new InvalidOperationException("Direct float* pointer access requires KvCachePrecision.Fp32.");
        return (float*)GetKeySlotPtr(layer, headKv, pos);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float* GetValPtr(int layer, int headKv, int pos)
    {
        if (_precision != KvCachePrecision.Fp32)
            throw new InvalidOperationException("Direct float* pointer access requires KvCachePrecision.Fp32.");
        return (float*)GetValSlotPtr(layer, headKv, pos);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void StoreHead(int layer, int headKv, int pos, float* kSrc, float* vSrc)
    {
        int headDim = _layerHeadDims[layer];
        long slotBytes = _layerSlotBytes[layer];
        byte* kDst = GetKeySlotPtr(layer, headKv, pos);
        byte* vDst = GetValSlotPtr(layer, headKv, pos);

        switch (_precision)
        {
            case KvCachePrecision.Fp32:
                Buffer.MemoryCopy(kSrc, kDst, slotBytes, slotBytes);
                Buffer.MemoryCopy(vSrc, vDst, slotBytes, slotBytes);
                break;
            case KvCachePrecision.Fp16:
                QuantKernels.QuantizeF16(kSrc, (Half*)kDst, headDim);
                QuantKernels.QuantizeF16(vSrc, (Half*)vDst, headDim);
                break;
            case KvCachePrecision.Fp8:
                QuantKernels.QuantizeFp8E4M3(kSrc, kDst, headDim);
                QuantKernels.QuantizeFp8E4M3(vSrc, vDst, headDim);
                break;
            case KvCachePrecision.Q4_0:
                QuantKernels.QuantizeQ4_0(kSrc, (BlockQ4_0*)kDst, headDim);
                QuantKernels.QuantizeQ4_0(vSrc, (BlockQ4_0*)vDst, headDim);
                break;
            case KvCachePrecision.Q8_0:
                QuantKernels.QuantizeQ8_0(kSrc, (BlockQ8_0*)kDst, headDim);
                QuantKernels.QuantizeQ8_0(vSrc, (BlockQ8_0*)vDst, headDim);
                break;
            default:
                throw new NotSupportedException($"Unsupported KV cache precision: {_precision}.");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public float DotKey(int layer, int headKv, int pos, float* query)
    {
        int headDim = _layerHeadDims[layer];
        byte* src = GetKeySlotPtr(layer, headKv, pos);
        return _precision switch
        {
            KvCachePrecision.Fp32 => QuantKernels.VecDotF32(query, (float*)src, headDim),
            KvCachePrecision.Fp16 => QuantKernels.VecDotF16((Half*)src, query, headDim),
            KvCachePrecision.Fp8 => QuantKernels.VecDotFp8E4M3(src, query, headDim),
            KvCachePrecision.Q4_0 => QuantKernels.VecDotQ4_0Any((BlockQ4_0*)src, query, headDim),
            KvCachePrecision.Q8_0 => QuantKernels.VecDotQ8_0Any((BlockQ8_0*)src, query, headDim),
            _ => throw new NotSupportedException($"Unsupported KV cache precision: {_precision}.")
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public void AccumulateValue(int layer, int headKv, int pos, float weight, float* outHead)
    {
        if (weight == 0f) return;

        int headDim = _layerHeadDims[layer];
        byte* src = GetValSlotPtr(layer, headKv, pos);
        switch (_precision)
        {
            case KvCachePrecision.Fp32:
                float* vPtr = (float*)src;
                int d = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    var vProb = Vector256.Create(weight);
                    int vecLimit = headDim - 8;
                    for (; d <= vecLimit; d += 8)
                    {
                        var vAttn = Vector256.Load(outHead + d);
                        var vVal = Vector256.Load(vPtr + d);
                        (vAttn + vVal * vProb).Store(outHead + d);
                    }
                }
                for (; d < headDim; d++)
                {
                    outHead[d] += vPtr[d] * weight;
                }
                break;
            case KvCachePrecision.Fp16:
                QuantKernels.AccumulateScaledF16((Half*)src, weight, outHead, headDim);
                break;
            case KvCachePrecision.Fp8:
                QuantKernels.AccumulateScaledFp8E4M3(src, weight, outHead, headDim);
                break;
            case KvCachePrecision.Q4_0:
                QuantKernels.AccumulateScaledQ4_0((BlockQ4_0*)src, weight, outHead, headDim);
                break;
            case KvCachePrecision.Q8_0:
                QuantKernels.AccumulateScaledQ8_0((BlockQ8_0*)src, weight, outHead, headDim);
                break;
            default:
                throw new NotSupportedException($"Unsupported KV cache precision: {_precision}.");
        }
    }

    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_kBuffer != null) NativeMemory.Clear(_kBuffer, (nuint)_totalBytes);
        if (_vBuffer != null) NativeMemory.Clear(_vBuffer, (nuint)_totalBytes);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            if (_kBuffer != null)
            {
                NativeMemory.Free(_kBuffer);
                _kBuffer = null;
            }
            if (_vBuffer != null)
            {
                NativeMemory.Free(_vBuffer);
                _vBuffer = null;
            }
            _disposed = true;
        }
    }
}

/// <summary>
/// Dedicated high-performance CPU inference runtime for Google Gemma 4 models.
/// Implements interleaved Sliding Window Attention (ISWA), dual shared+MoE FFN,
/// GeLU-GLU activations, and output logit softcapping with zero heap allocations on hot paths.
/// </summary>
public sealed unsafe class Gemma4Model : CpuModelBase
{
    public override bool SupportsClaspSelfSpeculation => false;

    private readonly Gemma4KvCache _gemmaKvCache;
    private readonly int _sharedFfnDim;
    private readonly int _expertFfnDim;
    private readonly int _expertCount;
    private readonly int _expertUsedCount;
    private readonly int _slidingWindow;
    private readonly float _finalLogitSoftcapping;
    private readonly float _attnLogitSoftcapping;
    private readonly float _embeddingScale;
    private readonly int _pleDim;
    private readonly int _totalPleDim;

    // Attention scratch buffers
    private float* _attnIn;
    private float* _attnNormSums;
    private float* _q;
    private float* _k;
    private float* _v;
    private float* _attnOut;
    private float* _attnOutSums;
    private float* _attnProjOut;
    private float* _attnOutResidual;
    private float* _headScores;

    // Shared MLP scratch buffers
    private float* _mlpNorm;
    private float* _mlpNormSums;
    private float* _sharedGate;
    private float* _sharedUp;
    private float* _mlpAct;
    private float* _mlpActSums;
    private float* _mlpOut;

    // MoE scratch buffers
    private readonly int _maxTopK;
    private float* _moeNorm;
    private float* _moeNormSums;
    private float* _routerIn;
    private float* _routerLogits;
    private float* _expertScratchFused;
    private float* _expertScratchAct;
    private float* _expertScratchActSums;
    private float* _expertOutputs;
    private float* _moeOut;

    // Combined FFN scratch buffers
    private float* _combinedFfn;

    // Output scratch buffers
    private float* _outNorm;
    private float* _outNormSums;

    // Direct Per-Layer Embedding (PLE) scratch buffers
    private float* _x0;
    private float* _x0Sums;
    private float* _xSums;
    private float* _projPleAll;
    private float* _tokPleAll;
    private float* _pleLayer;
    private float* _pleGate;
    private float* _pleGateSums;
    private float* _pleOut;

    public Gemma4KvCache GemmaCache => _gemmaKvCache;

    public Gemma4Model(
        ModelWeights weights,
        int maxSeqLen = 4096,
        int startLayer = 0,
        int layerCount = -1,
        bool isLastStage = true,
        KvCachePrecision kvPrecision = KvCachePrecision.Fp32)
        : base(weights, maxSeqLen, startLayer, layerCount, isLastStage)
    {
        _sharedFfnDim = weights.FeedForwardLength; // 2112
        _expertFfnDim = weights.ExpertFeedForwardLength > 0 ? weights.ExpertFeedForwardLength : 704;
        _expertCount = weights.ExpertCount > 0 ? weights.ExpertCount : 128;
        _expertUsedCount = weights.ExpertUsedCount > 0 ? weights.ExpertUsedCount : 8;
        _maxTopK = Math.Max(16, _expertUsedCount);
        _slidingWindow = weights.SlidingWindow > 0 ? weights.SlidingWindow : 1024;
        _finalLogitSoftcapping = weights.FinalLogitSoftcapping;
        _attnLogitSoftcapping = weights.AttnLogitSoftcapping;
        _embeddingScale = MathF.Sqrt(_dim);
        _pleDim = weights.HasDirectPle ? weights.EmbeddingLengthPerLayerInput : 0;
        _totalPleDim = _pleDim > 0 ? weights.BlockCount * _pleDim : 0;

        // Preallocate unmanaged attention buffers
        int maxHeadDim = 0;
        int maxHeadsKv = 0;
        for (int l = 0; l < weights.BlockCount; l++)
        {
            if (weights.Layers[l].HeadDim > maxHeadDim) maxHeadDim = weights.Layers[l].HeadDim;
            if (weights.Layers[l].HeadsKv > maxHeadsKv) maxHeadsKv = weights.Layers[l].HeadsKv;
        }
        int maxQDim = Math.Max(16 * 512, _nHeads * Math.Max(1, maxHeadDim));
        int maxKvDim = Math.Max(8 * 256, Math.Max(1, maxHeadsKv) * Math.Max(1, maxHeadDim));
        int dimBlockCount = (_dim + 31) / 32;
        int sharedBufDim = Math.Max(1, _sharedFfnDim);

        _attnIn = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
        _attnNormSums = (float*)NativeMemory.AllocZeroed((nuint)(dimBlockCount * sizeof(float)));
        _q = (float*)NativeMemory.AllocZeroed((nuint)(maxQDim * sizeof(float)));
        _k = (float*)NativeMemory.AllocZeroed((nuint)(maxKvDim * sizeof(float)));
        _v = (float*)NativeMemory.AllocZeroed((nuint)(maxKvDim * sizeof(float)));
        _attnOut = (float*)NativeMemory.AllocZeroed((nuint)(maxQDim * sizeof(float)));
        _attnOutSums = (float*)NativeMemory.AllocZeroed((nuint)(((maxQDim + 31) / 32) * sizeof(float)));
        _attnProjOut = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
        _attnOutResidual = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
        _headScores = (float*)NativeMemory.AllocZeroed((nuint)(maxSeqLen * sizeof(float)));

        // Preallocate unmanaged shared MLP buffers
        _mlpNorm = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
        _mlpNormSums = (float*)NativeMemory.AllocZeroed((nuint)(dimBlockCount * sizeof(float)));
        _sharedGate = (float*)NativeMemory.AllocZeroed((nuint)(sharedBufDim * sizeof(float)));
        _sharedUp = (float*)NativeMemory.AllocZeroed((nuint)(sharedBufDim * sizeof(float)));
        _mlpAct = (float*)NativeMemory.AllocZeroed((nuint)(sharedBufDim * sizeof(float)));
        _mlpActSums = (float*)NativeMemory.AllocZeroed((nuint)(((sharedBufDim + 31) / 32) * sizeof(float)));
        _mlpOut = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));

        // Preallocate unmanaged MoE buffers (sized for multithreaded concurrent expert execution)
        _moeNorm = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
        _moeNormSums = (float*)NativeMemory.AllocZeroed((nuint)(dimBlockCount * sizeof(float)));
        _routerIn = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
        _routerLogits = (float*)NativeMemory.AllocZeroed((nuint)(_expertCount * sizeof(float)));
        _expertScratchFused = (float*)NativeMemory.AllocZeroed((nuint)(_maxTopK * 2 * _expertFfnDim * sizeof(float)));
        _expertScratchAct = (float*)NativeMemory.AllocZeroed((nuint)(_maxTopK * _expertFfnDim * sizeof(float)));
        _expertScratchActSums = (float*)NativeMemory.AllocZeroed((nuint)(_maxTopK * (((_expertFfnDim + 31) / 32) * sizeof(float))));
        _expertOutputs = (float*)NativeMemory.AllocZeroed((nuint)(_maxTopK * _dim * sizeof(float)));
        _moeOut = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));

        // Combined FFN buffer
        _combinedFfn = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));

        // Output buffers
        _outNorm = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
        _outNormSums = (float*)NativeMemory.AllocZeroed((nuint)(dimBlockCount * sizeof(float)));

        if (_pleDim > 0)
        {
            int pleBlockCount = (_pleDim + 31) / 32;
            _x0 = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
            _x0Sums = (float*)NativeMemory.AllocZeroed((nuint)(dimBlockCount * sizeof(float)));
            _xSums = (float*)NativeMemory.AllocZeroed((nuint)(dimBlockCount * sizeof(float)));
            _projPleAll = (float*)NativeMemory.AllocZeroed((nuint)(_totalPleDim * sizeof(float)));
            if (weights.PerLayerTokenEmbdWeight != null)
            {
                _tokPleAll = (float*)NativeMemory.AllocZeroed((nuint)(_totalPleDim * sizeof(float)));
            }
            _pleLayer = (float*)NativeMemory.AllocZeroed((nuint)(_pleDim * sizeof(float)));
            _pleGate = (float*)NativeMemory.AllocZeroed((nuint)(_pleDim * sizeof(float)));
            _pleGateSums = (float*)NativeMemory.AllocZeroed((nuint)(pleBlockCount * sizeof(float)));
            _pleOut = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
        }

        // Dedicated Gemma4 KV cache
        int[] headDimsPattern = new int[weights.BlockCount];
        int[] headsKvPattern = new int[weights.BlockCount];
        for (int l = 0; l < weights.BlockCount; l++)
        {
            headDimsPattern[l] = weights.Layers[l].HeadDim;
            headsKvPattern[l] = weights.Layers[l].HeadsKv;
        }
        _gemmaKvCache = new Gemma4KvCache(
            weights.BlockCount,
            maxSeqLen,
            weights.SlidingWindowPattern,
            weights.HeadCountKvPattern ?? headsKvPattern,
            weights.HeadDim,
            kvPrecision,
            headDimsPattern);
    }

    /// <summary>
    /// Executes forward pass for a single token at position pos.
    /// </summary>
    public override void Forward(int token, int pos, KVCache kvCache, Span<float> logits, bool computeLogits = true)
    {
        ForwardStage(token, pos, default, default, logits, computeLogits, kvCache);
    }

    /// <summary>
    /// Executes layers assigned to this stage for a single token forward step.
    /// </summary>
    public override void ForwardStage(
        int token,
        int pos,
        ReadOnlySpan<float> inputX,
        Span<float> outputX,
        Span<float> logits,
        bool computeLogits,
        KVCache? kvCache = null)
    {
        // 1. Embedding lookup or intermediate activation copy
        if (StartLayer == 0)
        {
            QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, token, _x, _dim);

            // Gemma embeds are scaled by sqrt(dim)
            int d = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                var vScale = Vector256.Create(_embeddingScale);
                int vecLimit = _dim - 8;
                for (; d <= vecLimit; d += 8)
                {
                    var v = Vector256.Load(_x + d);
                    (v * vScale).Store(_x + d);
                }
            }
            for (; d < _dim; d++)
            {
                _x[d] *= _embeddingScale;
            }
        }
        else
        {
            fixed (float* pInput = inputX)
            {
                Buffer.MemoryCopy(pInput, _x, (ulong)(_dim * sizeof(float)), (ulong)(_dim * sizeof(float)));
            }
        }

        int maxTopK = _expertUsedCount > 0 ? _expertUsedCount : 8;
        int* selectedIndices = stackalloc int[maxTopK];
        float* selectedWeights = stackalloc float[maxTopK];

        // Compute Direct Per-Layer Embedding (PLE) inputs once from x0
        if (_pleDim > 0 && _weights.PerLayerModelProjWeight != null)
        {
            Buffer.MemoryCopy(_x, _x0, (ulong)(_dim * sizeof(float)), (ulong)(_dim * sizeof(float)));
            QuantKernels.ComputeBlockSums32(_x0, _x0Sums, _dim);
            QuantKernels.MatVecMul(_weights.PerLayerModelProjType, _weights.PerLayerModelProjWeight, _x0, _projPleAll, _dim, _totalPleDim, _x0Sums);

            float invSqrtDModel = 1.0f / _embeddingScale;
            for (int l = 0; l < _weights.BlockCount; l++)
            {
                float* slice = _projPleAll + (long)l * _pleDim;
                for (int p = 0; p < _pleDim; p++)
                {
                    slice[p] *= invSqrtDModel;
                }
                if (_weights.PerLayerProjNormWeight != null)
                {
                    QuantKernels.RMSNorm(slice, _weights.PerLayerProjNormWeight, slice, _pleDim, _weights.RmsNormEps);
                }
            }

            if (_tokPleAll != null && _weights.PerLayerTokenEmbdWeight != null)
            {
                QuantKernels.ExtractEmbedding(_weights.PerLayerTokenEmbdType, _weights.PerLayerTokenEmbdWeight, token, _tokPleAll, _totalPleDim);
                float sqrtPle = MathF.Sqrt(_pleDim);
                for (int p = 0; p < _totalPleDim; p++)
                {
                    _tokPleAll[p] *= sqrtPle;
                }
            }
        }

        // 2. Transformer layers execution
        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            var layer = _weights.Layers[modelLayer];

            // Attention pre-norm
            QuantKernels.RMSNorm(_x, layer.AttnNormWeight, _attnIn, _dim, _weights.RmsNormEps);
            QuantKernels.ComputeBlockSums32(_attnIn, _attnNormSums, _dim);

            // Forward Attention
            ForwardGemma4Attention(l, modelLayer, pos);

            // Post-attention norm and residual connection
            if (layer.AttnPostNormWeight != null)
            {
                QuantKernels.RMSNorm(_attnProjOut, layer.AttnPostNormWeight, _attnProjOut, _dim, _weights.RmsNormEps);
            }
            for (int i = 0; i < _dim; i++)
            {
                _attnOutResidual[i] = _x[i] + _attnProjOut[i];
            }

            // Forward Dual FFN (Shared MLP + Sparse MoE)
            ForwardGemma4DualFfn(modelLayer, selectedIndices, selectedWeights);

            // Post-FFN norm and residual connection
            if (layer.FfnPostNormWeight != null)
            {
                QuantKernels.RMSNorm(_combinedFfn, layer.FfnPostNormWeight, _combinedFfn, _dim, _weights.RmsNormEps);
            }
            for (int i = 0; i < _dim; i++)
            {
                _x[i] = _attnOutResidual[i] + _combinedFfn[i];
            }

            // Direct Per-Layer Embedding (PLE) residual injection
            if (_pleDim > 0 && layer.PleInpGateWeight != null && layer.PleProjWeight != null)
            {
                float* projSlice = _projPleAll + (long)modelLayer * _pleDim;
                if (_tokPleAll != null)
                {
                    float* tokSlice = _tokPleAll + (long)modelLayer * _pleDim;
                    const float invSqrt2 = 0.7071067811865475f;
                    for (int p = 0; p < _pleDim; p++)
                    {
                        _pleLayer[p] = (tokSlice[p] + projSlice[p]) * invSqrt2;
                    }
                }
                else
                {
                    Buffer.MemoryCopy(projSlice, _pleLayer, (ulong)(_pleDim * sizeof(float)), (ulong)(_pleDim * sizeof(float)));
                }

                QuantKernels.ComputeBlockSums32(_x, _xSums, _dim);
                QuantKernels.MatVecMul(layer.PleInpGateType, layer.PleInpGateWeight, _x, _pleGate, _dim, _pleDim, _xSums);
                QuantKernels.GeluGLU(_pleGate, _pleLayer, _pleGate, _pleDim);
                QuantKernels.ComputeBlockSums32(_pleGate, _pleGateSums, _pleDim);
                QuantKernels.MatVecMul(layer.PleProjType, layer.PleProjWeight, _pleGate, _pleOut, _pleDim, _dim, _pleGateSums);
                if (layer.PlePostNormWeight != null)
                {
                    QuantKernels.RMSNorm(_pleOut, layer.PlePostNormWeight, _pleOut, _dim, _weights.RmsNormEps);
                }
                for (int i = 0; i < _dim; i++)
                {
                    _x[i] += _pleOut[i];
                }
            }

            // Layer output scalar
            if (layer.LayerOutputScaleWeight != null)
            {
                float outScale = layer.LayerOutputScaleWeight[0];
                int i = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    var vScale = Vector256.Create(outScale);
                    int vecLimit = _dim - 8;
                    for (; i <= vecLimit; i += 8)
                    {
                        var vx = Vector256.Load(_x + i);
                        (vx * vScale).Store(_x + i);
                    }
                }
                for (; i < _dim; i++)
                {
                    _x[i] *= outScale;
                }
            }
        }

        // 3. Final normalization and output logits
        if (IsLastStage)
        {
            if (computeLogits && logits.Length > 0)
            {
                QuantKernels.RMSNorm(_x, _weights.OutNormWeight, _outNorm, _dim, _weights.RmsNormEps);
                QuantKernels.ComputeBlockSums32(_outNorm, _outNormSums, _dim);

                fixed (float* pLogits = logits)
                {
                    QuantKernels.MatVecMul(_weights.OutType, _weights.OutWeight, _outNorm, pLogits, _dim, _weights.VocabSize, _outNormSums);

                    // Final logit softcapping (30.0 * tanh(logits / 30.0))
                    if (_finalLogitSoftcapping > 0f)
                    {
                        QuantKernels.SoftcapLogits(pLogits, _weights.VocabSize, _finalLogitSoftcapping);
                    }
                }
            }
            else if (outputX.Length >= _dim)
            {
                fixed (float* pOut = outputX)
                {
                    Buffer.MemoryCopy(_x, pOut, (ulong)(_dim * sizeof(float)), (ulong)(_dim * sizeof(float)));
                }
            }
        }
        else if (outputX.Length >= _dim)
        {
            fixed (float* pOut = outputX)
            {
                Buffer.MemoryCopy(_x, pOut, (ulong)(_dim * sizeof(float)), (ulong)(_dim * sizeof(float)));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ForwardGemma4Attention(int stageLayer, int modelLayer, int pos)
    {
        var layer = _weights.Layers[modelLayer];
        bool isSwa = layer.IsSwa;
        int headDim = layer.HeadDim;
        int headsKv = layer.HeadsKv;
        int nHeads = _nHeads;

        int totalQDim = nHeads * headDim;
        int totalKvDim = headsKv * headDim;

        // 1. Q projection
        QuantKernels.MatVecMul(layer.QType, layer.QWeight, _attnIn, _q, _dim, totalQDim, _attnNormSums);

        // Q-norm per head
        for (int h = 0; h < nHeads; h++)
        {
            QuantKernels.RMSNorm(_q + h * headDim, layer.AttnQNormWeight, _q + h * headDim, headDim, _weights.RmsNormEps);
        }

        // Q RoPE
        float freqBase = isSwa ? _weights.RopeFreqBaseSwa : _weights.RopeFreqBase;
        float* ropeFreqs = !isSwa ? _weights.RopeFreqsWeight : null;
        QuantKernels.RoPE(_q, null, nHeads, 0, headDim, pos, freqBase, ropeFreqs: ropeFreqs);

        // 2. K & V projections (unless cross-layer KV sharing omits K & V)
        bool isSharedKv = layer.KWeight == null && layer.VWeight == null;
        int kvCacheLayer = modelLayer;
        int kvHeadsForCache = headsKv;

        if (!isSharedKv)
        {
            QuantKernels.MatVecMul(layer.KType, layer.KWeight, _attnIn, _k, _dim, totalKvDim, _attnNormSums);

            if (layer.VWeight != null)
            {
                QuantKernels.MatVecMul(layer.VType, layer.VWeight, _attnIn, _v, _dim, totalKvDim, _attnNormSums);
            }
            else
            {
                // Intra-layer K=V: reuse un-normalized K projection as V
                Buffer.MemoryCopy(_k, _v, (ulong)(totalKvDim * sizeof(float)), (ulong)(totalKvDim * sizeof(float)));
            }

            // K-norm per KV head
            for (int h = 0; h < headsKv; h++)
            {
                QuantKernels.RMSNorm(_k + h * headDim, layer.AttnKNormWeight, _k + h * headDim, headDim, _weights.RmsNormEps);
            }

            // V-norm per KV head (unweighted RMSNorm)
            for (int h = 0; h < headsKv; h++)
            {
                QuantKernels.RMSNorm(_v + h * headDim, null, _v + h * headDim, headDim, _weights.RmsNormEps);
            }

            // K RoPE
            QuantKernels.RoPE(null, _k, 0, headsKv, headDim, pos, freqBase, ropeFreqs: ropeFreqs);

            // 3. Write K and V to Gemma4 KV Cache
            for (int hKv = 0; hKv < headsKv; hKv++)
            {
                _gemmaKvCache.StoreHead(modelLayer, hKv, pos, _k + hKv * headDim, _v + hKv * headDim);
            }
        }
        else
        {
            if (layer.SharedKvSourceLayerIndex < 0)
            {
                throw new InvalidOperationException($"Gemma 4 layer {modelLayer} has shared KV (no K/V weights) without a valid prior source layer.");
            }
            kvCacheLayer = layer.SharedKvSourceLayerIndex;
            kvHeadsForCache = _weights.Layers[kvCacheLayer].HeadsKv;
        }

        // 4. Attention Context Calculation
        int windowStart = isSwa ? Math.Max(0, pos - _slidingWindow + 1) : 0;
        int seqLen = pos - windowStart + 1;
        int groupRatio = nHeads / kvHeadsForCache;

        new Span<float>(_attnOut, totalQDim).Clear();

        for (int h = 0; h < nHeads; h++)
        {
            int kvHead = h / groupRatio;
            float* qHead = _q + h * headDim;
            float* attnOutHead = _attnOut + h * headDim;

            // Attention scores: Gemma 4 uses f_attention_scale = 1.0 (QK-norm already normalizes scale)
            float attnScale = 1.0f;
            for (int p = windowStart; p <= pos; p++)
            {
                float score = _gemmaKvCache.DotKey(kvCacheLayer, kvHead, p, qHead) * attnScale;
                if (_attnLogitSoftcapping > 0f)
                {
                    score = _attnLogitSoftcapping * MathF.Tanh(score / _attnLogitSoftcapping);
                }
                _headScores[p - windowStart] = score;
            }

            // Softmax over valid window positions
            QuantKernels.Softmax(_headScores, seqLen);

            // Accumulate V vectors weighted by attention probabilities
            for (int p = windowStart; p <= pos; p++)
            {
                float prob = _headScores[p - windowStart];
                if (prob == 0.0f) continue;
                _gemmaKvCache.AccumulateValue(kvCacheLayer, kvHead, p, prob, attnOutHead);
            }
        }

        // 5. Output projection
        QuantKernels.ComputeBlockSums32(_attnOut, _attnOutSums, totalQDim);
        QuantKernels.MatVecMul(layer.AttnOutType, layer.AttnOutWeight, _attnOut, _attnProjOut, totalQDim, _dim, _attnOutSums);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ForwardGemma4DualFfn(int modelLayer, int* selectedIndices, float* selectedWeights)
    {
        var layer = _weights.Layers[modelLayer];

        // ---------------------------------------------------------------------
        // Part 1: Shared MLP (Dense GeLU SwiGLU)
        // ---------------------------------------------------------------------
        if (layer.FfnGateWeight != null && layer.FfnUpWeight != null && layer.FfnDownWeight != null && _sharedFfnDim > 0)
        {
            QuantKernels.RMSNorm(_attnOutResidual, layer.FfnNormWeight, _mlpNorm, _dim, _weights.RmsNormEps);
            QuantKernels.ComputeBlockSums32(_mlpNorm, _mlpNormSums, _dim);

            QuantKernels.MatVecMul(layer.FfnGateType, layer.FfnGateWeight, _mlpNorm, _sharedGate, _dim, _sharedFfnDim, _mlpNormSums);
            QuantKernels.MatVecMul(layer.FfnUpType, layer.FfnUpWeight, _mlpNorm, _sharedUp, _dim, _sharedFfnDim, _mlpNormSums);

            QuantKernels.GeluGLU(_sharedGate, _sharedUp, _mlpAct, _sharedFfnDim);
            QuantKernels.ComputeBlockSums32(_mlpAct, _mlpActSums, _sharedFfnDim);

            QuantKernels.MatVecMul(layer.FfnDownType, layer.FfnDownWeight, _mlpAct, _mlpOut, _sharedFfnDim, _dim, _mlpActSums);
            if (layer.FfnPostNorm1Weight != null)
            {
                QuantKernels.RMSNorm(_mlpOut, layer.FfnPostNorm1Weight, _mlpOut, _dim, _weights.RmsNormEps);
            }
        }
        else
        {
            new Span<float>(_mlpOut, _dim).Clear();
        }

        // ---------------------------------------------------------------------
        // Part 2: Sparse MoE (128 Experts, Top-8 routing)
        // ---------------------------------------------------------------------
        if (layer.FfnGateInpWeight != null && _expertCount > 0)
        {
            QuantKernels.RMSNorm(_attnOutResidual, layer.FfnPreNorm2Weight != null ? layer.FfnPreNorm2Weight : layer.FfnNormWeight, _moeNorm, _dim, _weights.RmsNormEps);
            QuantKernels.ComputeBlockSums32(_moeNorm, _moeNormSums, _dim);

            // Custom router input: RMSNorm(attn_out) / sqrt(dim) * ffn_gate_inp.scale
            QuantKernels.RMSNorm(_attnOutResidual, null, _routerIn, _dim, _weights.RmsNormEps);
            QuantKernels.ScaleAndMul(_routerIn, layer.FfnGateInpScaleWeight, 1.0f / _embeddingScale, _routerIn, _dim);

            // Router logits
            for (int e = 0; e < _expertCount; e++)
            {
                float* row = layer.FfnGateInpWeight + (long)e * _dim;
                _routerLogits[e] = QuantKernels.VecDotF32(row, _routerIn, _dim);
            }

            // Softmax & Top-8 selection with renormalization
            QuantKernels.SoftmaxTopK(_routerLogits, _expertCount, _expertUsedCount, selectedIndices, selectedWeights, normTopK: true);

            // Execute active experts concurrently across CPU cores
            Parallel.For(0, _expertUsedCount, k =>
            {
                int expertIdx = selectedIndices[k];
                float weight = selectedWeights[k];

                float* scratchFused = _expertScratchFused + (long)k * (2 * _expertFfnDim);
                float* scratchAct = _expertScratchAct + (long)k * _expertFfnDim;
                float* scratchActSums = _expertScratchActSums + (long)k * (((_expertFfnDim + 31) / 32));
                float* expertOut = _expertOutputs + (long)k * _dim;

                QuantKernels.ExecuteGemma4Expert(
                    expertIdx,
                    weight,
                    _moeNorm,
                    _moeNormSums,
                    layer.FfnGateUpExpsWeight,
                    layer.FfnGateUpExpsType,
                    layer.FfnDownExpsWeight,
                    layer.FfnDownExpsType,
                    layer.FfnDownExpsScaleWeight,
                    _dim,
                    _expertFfnDim,
                    scratchFused,
                    scratchAct,
                    scratchActSums,
                    expertOut);
            });

            // Reduce expert outputs into _moeOut
            new Span<float>(_moeOut, _dim).Clear();
            for (int k = 0; k < _expertUsedCount; k++)
            {
                float* expertOut = _expertOutputs + (long)k * _dim;
                int i = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    int vecLimit = _dim - 8;
                    for (; i <= vecLimit; i += 8)
                    {
                        var vm = Vector256.Load(_moeOut + i);
                        var ve = Vector256.Load(expertOut + i);
                        (vm + ve).Store(_moeOut + i);
                    }
                }
                for (; i < _dim; i++)
                {
                    _moeOut[i] += expertOut[i];
                }
            }

            if (layer.FfnPostNorm2Weight != null)
            {
                QuantKernels.RMSNorm(_moeOut, layer.FfnPostNorm2Weight, _moeOut, _dim, _weights.RmsNormEps);
            }

            // ---------------------------------------------------------------------
            // Part 3: Combine Shared MLP + Sparse MoE
            // ---------------------------------------------------------------------
            for (int i = 0; i < _dim; i++)
            {
                _combinedFfn[i] = _mlpOut[i] + _moeOut[i];
            }
        }
        else
        {
            Buffer.MemoryCopy(_mlpOut, _combinedFfn, (ulong)(_dim * sizeof(float)), (ulong)(_dim * sizeof(float)));
        }
    }

    /// <summary>
    /// Evaluates prompt tokens sequentially to populate Gemma4 KV Cache.
    /// </summary>
    public override void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, KVCache kvCache, bool computeLogits = true)
    {
        for (int i = 0; i < tokens.Length; i++)
        {
            bool isLast = (i == tokens.Length - 1);
            ForwardStage(tokens[i], startPos + i, default, default, isLast && computeLogits ? logits : Span<float>.Empty, isLast && computeLogits, kvCache);
        }
    }

    public override void VerifyBatch(
        ReadOnlySpan<int> tokens,
        int startPos,
        Span<int> greedyTokens,
        KVCache? kvCache = null,
        byte[][]? perStepSnapshots = null)
    {
        int vocabSize = _weights.VocabSize;
        float* logitsBuf = EnsureVerifyLogitsBuffer(1);
        var tokenLogits = new Span<float>(logitsBuf, vocabSize);
        for (int i = 0; i < tokens.Length; i++)
        {
            ForwardStage(tokens[i], startPos + i, default, default, tokenLogits, computeLogits: true, kvCache);
            greedyTokens[i] = ComputeGreedyArgmax(logitsBuf, vocabSize);
        }
    }

    public override void VerifyBatchLogits(
        ReadOnlySpan<int> tokens,
        int startPos,
        Span<float> logitsOut,
        int vocabStride,
        KVCache? kvCache = null,
        byte[][]? perStepSnapshots = null)
    {
        int vocabSize = _weights.VocabSize;
        for (int i = 0; i < tokens.Length; i++)
        {
            ForwardStage(tokens[i], startPos + i, default, default, logitsOut.Slice(i * vocabStride, vocabSize), computeLogits: true, kvCache);
        }
    }

    public override void ResetState() => _gemmaKvCache.Reset();

    protected override void ForwardAttention(int stageLayer, int modelLayer, int pos, float* x, KVCache? kvCache)
    {
        // Unused directly as ForwardStage implements complete Gemma4 layer graph
    }

    protected override void ForwardBatchChunkAttention(int stageLayer, int modelLayer, int chunkStartPos, int batchSize, KVCache? kvCache)
    {
        // Unused directly as ForwardBatch routes through ForwardStage
    }

    protected override void Dispose(bool disposing)
    {
        if (!_disposed)
        {
            if (disposing)
            {
                _gemmaKvCache.Dispose();
            }

            if (_attnIn != null) { NativeMemory.Free(_attnIn); _attnIn = null; }
            if (_attnNormSums != null) { NativeMemory.Free(_attnNormSums); _attnNormSums = null; }
            if (_q != null) { NativeMemory.Free(_q); _q = null; }
            if (_k != null) { NativeMemory.Free(_k); _k = null; }
            if (_v != null) { NativeMemory.Free(_v); _v = null; }
            if (_attnOut != null) { NativeMemory.Free(_attnOut); _attnOut = null; }
            if (_attnOutSums != null) { NativeMemory.Free(_attnOutSums); _attnOutSums = null; }
            if (_attnProjOut != null) { NativeMemory.Free(_attnProjOut); _attnProjOut = null; }
            if (_attnOutResidual != null) { NativeMemory.Free(_attnOutResidual); _attnOutResidual = null; }
            if (_headScores != null) { NativeMemory.Free(_headScores); _headScores = null; }

            if (_mlpNorm != null) { NativeMemory.Free(_mlpNorm); _mlpNorm = null; }
            if (_mlpNormSums != null) { NativeMemory.Free(_mlpNormSums); _mlpNormSums = null; }
            if (_sharedGate != null) { NativeMemory.Free(_sharedGate); _sharedGate = null; }
            if (_sharedUp != null) { NativeMemory.Free(_sharedUp); _sharedUp = null; }
            if (_mlpAct != null) { NativeMemory.Free(_mlpAct); _mlpAct = null; }
            if (_mlpActSums != null) { NativeMemory.Free(_mlpActSums); _mlpActSums = null; }
            if (_mlpOut != null) { NativeMemory.Free(_mlpOut); _mlpOut = null; }

            if (_moeNorm != null) { NativeMemory.Free(_moeNorm); _moeNorm = null; }
            if (_moeNormSums != null) { NativeMemory.Free(_moeNormSums); _moeNormSums = null; }
            if (_routerIn != null) { NativeMemory.Free(_routerIn); _routerIn = null; }
            if (_routerLogits != null) { NativeMemory.Free(_routerLogits); _routerLogits = null; }
            if (_expertScratchFused != null) { NativeMemory.Free(_expertScratchFused); _expertScratchFused = null; }
            if (_expertScratchAct != null) { NativeMemory.Free(_expertScratchAct); _expertScratchAct = null; }
            if (_expertScratchActSums != null) { NativeMemory.Free(_expertScratchActSums); _expertScratchActSums = null; }
            if (_expertOutputs != null) { NativeMemory.Free(_expertOutputs); _expertOutputs = null; }
            if (_moeOut != null) { NativeMemory.Free(_moeOut); _moeOut = null; }

            if (_combinedFfn != null) { NativeMemory.Free(_combinedFfn); _combinedFfn = null; }
            if (_outNorm != null) { NativeMemory.Free(_outNorm); _outNorm = null; }
            if (_outNormSums != null) { NativeMemory.Free(_outNormSums); _outNormSums = null; }

            if (_x0 != null) { NativeMemory.Free(_x0); _x0 = null; }
            if (_x0Sums != null) { NativeMemory.Free(_x0Sums); _x0Sums = null; }
            if (_xSums != null) { NativeMemory.Free(_xSums); _xSums = null; }
            if (_projPleAll != null) { NativeMemory.Free(_projPleAll); _projPleAll = null; }
            if (_tokPleAll != null) { NativeMemory.Free(_tokPleAll); _tokPleAll = null; }
            if (_pleLayer != null) { NativeMemory.Free(_pleLayer); _pleLayer = null; }
            if (_pleGate != null) { NativeMemory.Free(_pleGate); _pleGate = null; }
            if (_pleGateSums != null) { NativeMemory.Free(_pleGateSums); _pleGateSums = null; }
            if (_pleOut != null) { NativeMemory.Free(_pleOut); _pleOut = null; }

            base.Dispose(disposing);
            _disposed = true;
        }
    }
}
