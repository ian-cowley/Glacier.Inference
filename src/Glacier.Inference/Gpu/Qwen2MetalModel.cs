// <copyright file="Qwen2MetalModel.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

/// <summary>
/// Bare-metal Apple Silicon Metal 3/4 UMA transformer runtime for dense <c>qwen2</c>, <c>qwen3</c>,
/// <c>llama</c>, <c>mistral</c>, and <c>phi</c> GGUF models.
/// Packs model weights into 64-byte-aligned zero-copy <c>MTLResourceStorageModeShared</c> slabs once at load,
/// keeps FP16/FP32 KV caches and activations in unified memory, and encodes an entire transformer forward pass
/// (+ LM head + deterministic device argmax) into a single <c>MTLCommandBuffer</c>.
/// </summary>
public sealed unsafe class Qwen2MetalModel : ID3D12Model, IHiddenStateSource
{
    public const int MaxBatchSize = 128;
    private const uint MaxSlabChunkBytes32 = 1024u * 1024u * 1024u; // 1 GiB max per MTLBuffer chunk
    private static nuint MaxSlabChunkBytes => MaxSlabChunkBytes32;

    private struct LayerGpuSlices
    {
        public MetalBufferSlice AttnNorm;
        public MetalBufferSlice FfnNorm;

        public MetalBufferSlice QWeight;
        public GgufType QType;
        public MetalBufferSlice QBias;
        public bool HasQBias;

        public MetalBufferSlice KWeight;
        public GgufType KType;
        public MetalBufferSlice KBias;
        public bool HasKBias;

        public MetalBufferSlice VWeight;
        public GgufType VType;
        public MetalBufferSlice VBias;
        public bool HasVBias;

        public MetalBufferSlice AttnQNorm;
        public bool HasQNorm;
        public MetalBufferSlice AttnKNorm;
        public bool HasKNorm;

        public MetalBufferSlice AttnOutWeight;
        public GgufType AttnOutType;
        public MetalBufferSlice AttnOutBias;
        public bool HasAttnOutBias;

        public MetalBufferSlice FfnGateWeight;
        public GgufType FfnGateType;
        public MetalBufferSlice FfnGateBias;
        public bool HasFfnGateBias;

        public MetalBufferSlice FfnUpWeight;
        public GgufType FfnUpType;
        public MetalBufferSlice FfnUpBias;
        public bool HasFfnUpBias;

        public MetalBufferSlice FfnDownWeight;
        public GgufType FfnDownType;

        public MetalBufferSlice KCache;
        public MetalBufferSlice VCache;
    }

    private readonly MetalContext _ctx;
    private readonly bool _ownsContext;
    private readonly MetalInferenceKernels _kernels;
    private readonly ModelWeights _weights;
    private readonly List<IntPtr> _ownedSlabPtrs = [];

    private readonly int _blockCount;
    private readonly int _dim;
    private readonly int _ffnDim;
    private readonly int _headDim;
    private readonly int _ropeDim;
    private readonly int _nHeads;
    private readonly int _nHeadsKv;
    private readonly int _qDim;
    private readonly int _kvDim;
    private readonly int _vocabSize;
    private readonly int _maxSeqLen;
    private readonly int _slidingWindow;
    private readonly float _eps;
    private readonly float _ropeFreqBase;
    private readonly float _attnScale;
    private readonly float _embeddingScale;
    private readonly bool _useEmbeddingScale;
    private readonly float _residualScale;
    private readonly bool _useResidualScale;
    private readonly float _outLogitScale;
    private readonly bool _isNeox;
    private readonly bool _fp16Kv;
    private readonly bool _supportsDeviceSampling;

    private readonly LayerGpuSlices[] _layers;
    private readonly MetalBufferSlice _sOutNormWeight;
    private readonly bool _hasOutNorm;
    private readonly MetalBufferSlice _sOutWeight;

    private readonly MetalBufferSlice _sXBatch;
    private readonly MetalBufferSlice _sNormXBatch;
    private readonly MetalBufferSlice _sQBatch;
    private readonly MetalBufferSlice _sKBatch;
    private readonly MetalBufferSlice _sVBatch;
    private readonly MetalBufferSlice _sAttnOutBatch;
    private readonly MetalBufferSlice _sGateBatch;
    private readonly MetalBufferSlice _sUpBatch;
    private readonly MetalBufferSlice _sFfnActBatch;
    private readonly MetalBufferSlice _sLogits;
    private readonly MetalBufferSlice _sBestToken;

    private readonly float[] _samplingScratch;
    private float* _hiddenHistory;
    private int _lastHiddenTokenOffset;
    private bool _bestTokenValid;
    private bool _logitsValid;
    private bool _disposed;

    public string DeviceName => _ctx.DeviceName;
    public string ArchString => _ctx.ArchString;
    public bool SupportsMetal4 => _ctx.SupportsMetal4;
    public KvCachePrecision KvPrecision { get; }
    public ulong TotalWeightBytes { get; }
    public ulong TotalKvCacheBytes { get; }
    public int LastBatchDispatchCount => _ctx.ActiveBatchDispatchCount;

    public bool SupportsDeviceSampling => _supportsDeviceSampling;
    public int HiddenDim => _dim;
    public int VocabSize => _vocabSize;

    public static bool IsSupported(ModelWeights w, out string reason)
    {
        reason = string.Empty;
        if (w == null) { reason = "null ModelWeights"; return false; }
        if (w.BlockCount <= 0 || w.Layers.Length < w.BlockCount) { reason = "invalid block count"; return false; }
        if (w.EmbeddingLength <= 0 || w.FeedForwardLength <= 0 || w.VocabSize <= 0) { reason = "invalid model dimensions"; return false; }

        if (w.ArchitectureFamily is UniversalArchitecture.Inkling2
            or UniversalArchitecture.Mamba2
            or UniversalArchitecture.Gemma4
            or UniversalArchitecture.Lfm2
            or UniversalArchitecture.LoopedTransformer)
        {
            reason = $"architecture family '{w.ArchitectureFamily}' uses a specialized execution pipeline";
            return false;
        }
        if (w.IsHybridSsm) { reason = "hybrid Gated DeltaNet / SSM models are not dense GQA transformers"; return false; }
        if (w.IsMoe) { reason = "MoE models are not yet supported on Qwen2MetalModel"; return false; }
        if (w.IsMla || w.IsDsa) { reason = "DeepSeek MLA/DSA models are not supported on Qwen2MetalModel"; return false; }
        if (w.HasTrellisWeights || w.PrismHadamard != null || w.HyperConnectionCount > 0 || w.PleHashConfig != null)
        {
            reason = "Trellis / PrismHadamard / HyperConnection / PLE extensions are not supported on Metal";
            return false;
        }
        if (w.HasRopeFreqs || w.Gguf.RopeScalingType.Equals("yarn", StringComparison.OrdinalIgnoreCase) || w.Gguf.RopeScalingFactor > 1.0f)
        {
            reason = "custom RoPE frequency tables / YaRN scaling are not supported on Qwen2MetalModel";
            return false;
        }
        if (w.AttnLogitSoftcapping > 0f || w.FinalLogitSoftcapping > 0f)
        {
            reason = "logit soft-capping is not supported on Qwen2MetalModel";
            return false;
        }
        if (w.HeadDim <= 0 || w.HeadDim > 256 || w.ValueDim != w.HeadDim)
        {
            reason = $"unsupported head dimensions (HeadDim={w.HeadDim}, ValueDim={w.ValueDim})";
            return false;
        }
        if (w.HeadCount <= 0 || w.HeadCountKv <= 0 || (w.HeadCount % w.HeadCountKv) != 0)
        {
            reason = $"invalid GQA head counts ({w.HeadCount}/{w.HeadCountKv})";
            return false;
        }
        int ropeDim = (w.RopeDimensionCount > 0 && w.RopeDimensionCount <= w.HeadDim) ? w.RopeDimensionCount : w.HeadDim;
        if ((ropeDim & 1) != 0)
        {
            reason = $"odd RoPE dimension ({ropeDim})";
            return false;
        }
        if (w.EmbdWeight == null || w.OutWeight == null)
        {
            reason = "missing token_embd.weight or output.weight";
            return false;
        }
        if (!IsSupportedEmbeddingType(w.EmbdType, w.EmbeddingLength))
        {
            reason = $"unsupported embedding quantization type {w.EmbdType}";
            return false;
        }
        if (!MetalInferenceKernels.IsSupportedLinearType(w.OutType, w.EmbeddingLength))
        {
            reason = $"output head uses unsupported quantization type {w.OutType}";
            return false;
        }

        int dim = w.EmbeddingLength;
        int qDim = w.HeadCount * w.HeadDim;
        int ffnDim = w.FeedForwardLength;

        for (int i = 0; i < w.BlockCount; i++)
        {
            var l = w.Layers[i];
            if (l == null) { reason = $"missing layer {i}"; return false; }
            if (l.IsGdn || l.IsMla || l.IsMoe || l.IsDsa || l.IsQsa || l.HasPle || l.HasHyperConnections || l.HasQGate)
            {
                reason = $"layer {i} uses non-dense attention/FFN extensions";
                return false;
            }
            if (l.AttnSinksWeight != null || l.AttnPostNormWeight != null || l.FfnPostNormWeight != null)
            {
                reason = $"layer {i} uses post-norm or attention sink weights";
                return false;
            }
            if (l.AttnNormWeight == null || l.FfnNormWeight == null || l.AttnOutWeight == null || l.FfnDownWeight == null)
            {
                reason = $"layer {i} is missing required norm or projection weights";
                return false;
            }

            if (l.HasFusedQkv)
            {
                if (l.QkvWeight == null || !MetalInferenceKernels.IsSupportedLinearType(l.QkvType, dim))
                {
                    reason = $"layer {i} attn_qkv uses unsupported quantization type {l.QkvType}";
                    return false;
                }
            }
            else
            {
                if (l.QWeight == null || !MetalInferenceKernels.IsSupportedLinearType(l.QType, dim))
                {
                    reason = $"layer {i} attn_q uses unsupported quantization type {l.QType}";
                    return false;
                }
                if (l.KWeight == null || !MetalInferenceKernels.IsSupportedLinearType(l.KType, dim))
                {
                    reason = $"layer {i} attn_k uses unsupported quantization type {l.KType}";
                    return false;
                }
                if (l.VWeight == null || !MetalInferenceKernels.IsSupportedLinearType(l.VType, dim))
                {
                    reason = $"layer {i} attn_v uses unsupported quantization type {l.VType}";
                    return false;
                }
            }

            if (!MetalInferenceKernels.IsSupportedLinearType(l.AttnOutType, qDim))
            {
                reason = $"layer {i} attn_output uses unsupported quantization type {l.AttnOutType}";
                return false;
            }

            if (l.HasFusedGateUp)
            {
                if (l.FfnUpWeight == null || !MetalInferenceKernels.IsSupportedLinearType(l.FfnUpType, dim))
                {
                    reason = $"layer {i} fused ffn_up uses unsupported quantization type {l.FfnUpType}";
                    return false;
                }
            }
            else
            {
                if (l.FfnGateWeight == null || !MetalInferenceKernels.IsSupportedLinearType(l.FfnGateType, dim))
                {
                    reason = $"layer {i} ffn_gate uses unsupported quantization type {l.FfnGateType}";
                    return false;
                }
                if (l.FfnUpWeight == null || !MetalInferenceKernels.IsSupportedLinearType(l.FfnUpType, dim))
                {
                    reason = $"layer {i} ffn_up uses unsupported quantization type {l.FfnUpType}";
                    return false;
                }
            }

            if (!MetalInferenceKernels.IsSupportedLinearType(l.FfnDownType, ffnDim))
            {
                reason = $"layer {i} ffn_down uses unsupported quantization type {l.FfnDownType}";
                return false;
            }
        }

        return true;
    }

    private static bool IsSupportedEmbeddingType(GgufType type, int dim)
    {
        if (GgufTypes.IsTrellis(type)) return false;
        if (!GgufTypes.TryGetBlockInfo(type, out int blockSize, out _)) return false;
        return blockSize <= 1 || (dim % blockSize) == 0;
    }

    public Qwen2MetalModel(
        ModelWeights weights,
        int maxSeqLen = 4096,
        int deviceOrdinal = 0,
        KvCachePrecision kvPrecision = KvCachePrecision.Auto)
        : this(new MetalContext(deviceOrdinal), weights, maxSeqLen, kvPrecision, ownsContext: true)
    {
    }

    public Qwen2MetalModel(
        MetalContext ctx,
        ModelWeights weights,
        int maxSeqLen = 4096,
        KvCachePrecision kvPrecision = KvCachePrecision.Auto,
        bool ownsContext = false)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(weights);
        if (maxSeqLen <= 0) throw new ArgumentOutOfRangeException(nameof(maxSeqLen));
        if (!IsSupported(weights, out string why))
            throw new NotSupportedException($"Qwen2MetalModel cannot execute this model: {why}.");

        _ctx = ctx;
        _ownsContext = ownsContext;
        _weights = weights;

        try
        {
            _kernels = new MetalInferenceKernels(_ctx);

            _blockCount = weights.BlockCount;
            _dim = weights.EmbeddingLength;
            _ffnDim = weights.FeedForwardLength;
            _headDim = weights.HeadDim;
            _ropeDim = (weights.RopeDimensionCount > 0 && weights.RopeDimensionCount <= _headDim)
                ? weights.RopeDimensionCount
                : _headDim;
            _nHeads = weights.HeadCount;
            _nHeadsKv = weights.HeadCountKv;
            _qDim = _nHeads * _headDim;
            _kvDim = _nHeadsKv * _headDim;
            _vocabSize = weights.VocabSize;
            _maxSeqLen = maxSeqLen;
            _slidingWindow = Math.Max(0, weights.SlidingWindow);
            _eps = weights.RmsNormEps;
            _ropeFreqBase = weights.RopeFreqBase;
            _attnScale = weights.AttentionScale > 0f ? weights.AttentionScale : (1.0f / MathF.Sqrt(_headDim));
            _useEmbeddingScale = weights.EmbeddingScale is > 0f and not 1f;
            _embeddingScale = _useEmbeddingScale ? weights.EmbeddingScale : 1.0f;
            _useResidualScale = weights.ResidualScale is > 0f and not 1f;
            _residualScale = _useResidualScale ? weights.ResidualScale : 1.0f;
            _outLogitScale = weights.LogitScale is > 0f and not 1f ? (1.0f / weights.LogitScale) : 1.0f;
            _isNeox = !string.Equals(weights.Gguf.Architecture, "granite", StringComparison.OrdinalIgnoreCase)
                && weights.ArchitectureFamily is not UniversalArchitecture.Generic;

            bool forceFp32Kv = kvPrecision == KvCachePrecision.Fp32
                || string.Equals(Environment.GetEnvironmentVariable("GLACIER_FP32_KV"), "1", StringComparison.Ordinal);
            KvPrecision = forceFp32Kv ? KvCachePrecision.Fp32 : KvCachePrecision.Fp16;
            _fp16Kv = KvPrecision == KvCachePrecision.Fp16;
            _supportsDeviceSampling = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_DEVICE_SAMPLING"), "1", StringComparison.Ordinal);

            _samplingScratch = new float[_vocabSize];
            _layers = new LayerGpuSlices[_blockCount];

            // 1. Pack all model weights once into 64-byte-aligned UMA slabs (<= 1 GiB per MTLBuffer).
            var weightPacker = new UmaSlabPacker(_ctx, _ownedSlabPtrs);
            weightPacker.PreallocateExact(EstimateTotalWeightSlabBytes(weights, _blockCount, _dim, _qDim, _kvDim, _ffnDim, _headDim, _vocabSize));
            for (int l = 0; l < _blockCount; l++)
            {
                var src = weights.Layers[l];
                ref var dst = ref _layers[l];

                dst.AttnNorm = weightPacker.UploadFloats(src.AttnNormWeight, _dim);
                dst.FfnNorm = weightPacker.UploadFloats(src.FfnNormWeight, _dim);

                if (src.HasFusedQkv)
                {
                    long qRowBytesFused = GgufTypes.GetRowBytes(src.QkvType, _dim);
                    nuint qBytes = (nuint)((long)_qDim * qRowBytesFused);
                    nuint kvBytes = (nuint)((long)_kvDim * qRowBytesFused);
                    dst.QType = dst.KType = dst.VType = src.QkvType;
                    dst.QWeight = weightPacker.UploadBytes(src.QkvWeight, qBytes);
                    dst.KWeight = weightPacker.UploadBytes(src.QkvWeight + qBytes, kvBytes);
                    dst.VWeight = weightPacker.UploadBytes(src.QkvWeight + qBytes + kvBytes, kvBytes);
                    if (src.QkvBias != null)
                    {
                        dst.QBias = weightPacker.UploadFloats(src.QkvBias, _qDim);
                        dst.KBias = weightPacker.UploadFloats(src.QkvBias + _qDim, _kvDim);
                        dst.VBias = weightPacker.UploadFloats(src.QkvBias + _qDim + _kvDim, _kvDim);
                        dst.HasQBias = dst.HasKBias = dst.HasVBias = true;
                    }
                }
                else
                {
                    dst.QType = src.QType;
                    dst.KType = src.KType;
                    dst.VType = src.VType;
                    dst.QWeight = weightPacker.UploadMatrix(src.QType, src.QWeight, _qDim, _dim);
                    dst.KWeight = weightPacker.UploadMatrix(src.KType, src.KWeight, _kvDim, _dim);
                    dst.VWeight = weightPacker.UploadMatrix(src.VType, src.VWeight, _kvDim, _dim);
                    if (src.QBias != null) { dst.QBias = weightPacker.UploadFloats(src.QBias, _qDim); dst.HasQBias = true; }
                    if (src.KBias != null) { dst.KBias = weightPacker.UploadFloats(src.KBias, _kvDim); dst.HasKBias = true; }
                    if (src.VBias != null) { dst.VBias = weightPacker.UploadFloats(src.VBias, _kvDim); dst.HasVBias = true; }
                }

                if (src.AttnQNormWeight != null) { dst.AttnQNorm = weightPacker.UploadFloats(src.AttnQNormWeight, _headDim); dst.HasQNorm = true; }
                if (src.AttnKNormWeight != null) { dst.AttnKNorm = weightPacker.UploadFloats(src.AttnKNormWeight, _headDim); dst.HasKNorm = true; }

                dst.AttnOutType = src.AttnOutType;
                dst.AttnOutWeight = weightPacker.UploadMatrix(src.AttnOutType, src.AttnOutWeight, _dim, _qDim);
                if (src.AttnOutBias != null)
                {
                    dst.AttnOutBias = weightPacker.UploadFloatsScaled(src.AttnOutBias, _dim, _residualScale);
                    dst.HasAttnOutBias = true;
                }

                if (src.HasFusedGateUp)
                {
                    long guRowBytes = GgufTypes.GetRowBytes(src.FfnUpType, _dim);
                    nuint halfBytes = (nuint)((long)_ffnDim * guRowBytes);
                    dst.FfnGateType = dst.FfnUpType = src.FfnUpType;
                    dst.FfnGateWeight = weightPacker.UploadBytes(src.FfnUpWeight, halfBytes);
                    dst.FfnUpWeight = weightPacker.UploadBytes(src.FfnUpWeight + halfBytes, halfBytes);
                    if (src.FfnUpBias != null)
                    {
                        dst.FfnGateBias = weightPacker.UploadFloats(src.FfnUpBias, _ffnDim);
                        dst.FfnUpBias = weightPacker.UploadFloats(src.FfnUpBias + _ffnDim, _ffnDim);
                        dst.HasFfnGateBias = dst.HasFfnUpBias = true;
                    }
                }
                else
                {
                    dst.FfnGateType = src.FfnGateType;
                    dst.FfnUpType = src.FfnUpType;
                    dst.FfnGateWeight = weightPacker.UploadMatrix(src.FfnGateType, src.FfnGateWeight, _ffnDim, _dim);
                    dst.FfnUpWeight = weightPacker.UploadMatrix(src.FfnUpType, src.FfnUpWeight, _ffnDim, _dim);
                    if (src.FfnUpBias != null)
                    {
                        dst.FfnUpBias = weightPacker.UploadFloats(src.FfnUpBias, _ffnDim);
                        dst.HasFfnUpBias = true;
                    }
                }

                dst.FfnDownType = src.FfnDownType;
                dst.FfnDownWeight = weightPacker.UploadMatrix(src.FfnDownType, src.FfnDownWeight, _dim, _ffnDim);
            }

            if (weights.OutNormWeight != null)
            {
                _sOutNormWeight = weightPacker.UploadFloats(weights.OutNormWeight, _dim);
                _hasOutNorm = true;
            }
            _sOutWeight = weightPacker.UploadMatrix(weights.OutType, weights.OutWeight, _vocabSize, _dim);
            TotalWeightBytes = weightPacker.TotalBytes;

            // 2. Allocate contiguous UMA KV cache slabs (zero-initialized).
            int kvElemBytes = _fp16Kv ? sizeof(ushort) : sizeof(float);
            nuint kvBytesPerTensor = checked((nuint)((long)_nHeadsKv * _maxSeqLen * _headDim * kvElemBytes));
            var kvPacker = new UmaSlabPacker(_ctx, _ownedSlabPtrs);
            kvPacker.PreallocateExact(UmaSlabPacker.EstimateChunkedBytes(kvBytesPerTensor, _blockCount * 2));
            for (int l = 0; l < _blockCount; l++)
            {
                _layers[l].KCache = kvPacker.ReserveZeroed(kvBytesPerTensor);
                _layers[l].VCache = kvPacker.ReserveZeroed(kvBytesPerTensor);
            }
            TotalKvCacheBytes = kvPacker.TotalBytes;

            // 3. Allocate contiguous UMA activation & logits scratch slab.
            int batchCap = Math.Min(MaxBatchSize, Math.Max(1, _maxSeqLen));
            nuint scratchExact =
                UmaSlabPacker.Align64((nuint)((long)batchCap * _dim * sizeof(float))) * 2 +
                UmaSlabPacker.Align64((nuint)((long)batchCap * _qDim * sizeof(float))) * 2 +
                UmaSlabPacker.Align64((nuint)((long)batchCap * _kvDim * sizeof(float))) * 2 +
                UmaSlabPacker.Align64((nuint)((long)batchCap * _ffnDim * sizeof(float))) * 3 +
                UmaSlabPacker.Align64((nuint)((long)_vocabSize * sizeof(float))) +
                64u;
            var scratchPacker = new UmaSlabPacker(_ctx, _ownedSlabPtrs);
            scratchPacker.PreallocateExact(scratchExact);
            _sXBatch = scratchPacker.ReserveZeroed((nuint)((long)batchCap * _dim * sizeof(float)));
            _sNormXBatch = scratchPacker.ReserveZeroed((nuint)((long)batchCap * _dim * sizeof(float)));
            _sQBatch = scratchPacker.ReserveZeroed((nuint)((long)batchCap * _qDim * sizeof(float)));
            _sKBatch = scratchPacker.ReserveZeroed((nuint)((long)batchCap * _kvDim * sizeof(float)));
            _sVBatch = scratchPacker.ReserveZeroed((nuint)((long)batchCap * _kvDim * sizeof(float)));
            _sAttnOutBatch = scratchPacker.ReserveZeroed((nuint)((long)batchCap * _qDim * sizeof(float)));
            _sGateBatch = scratchPacker.ReserveZeroed((nuint)((long)batchCap * _ffnDim * sizeof(float)));
            _sUpBatch = scratchPacker.ReserveZeroed((nuint)((long)batchCap * _ffnDim * sizeof(float)));
            _sFfnActBatch = scratchPacker.ReserveZeroed((nuint)((long)batchCap * _ffnDim * sizeof(float)));
            _sLogits = scratchPacker.ReserveZeroed((nuint)((long)_vocabSize * sizeof(float)));
            _sBestToken = scratchPacker.ReserveZeroed(16);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public void ResetKvCache()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _ctx.Synchronize();
        _bestTokenValid = false;
        _logitsValid = false;
        for (int l = 0; l < _blockCount; l++)
        {
            NativeMemory.Clear((void*)_layers[l].KCache.ContentsPtr, _layers[l].KCache.ByteLength);
            NativeMemory.Clear((void*)_layers[l].VCache.ContentsPtr, _layers[l].VCache.ByteLength);
        }
    }

    public void Forward(int token, int pos, Span<float> logits, bool computeLogits = true)
    {
        ForwardDeviceCore(token, pos, computeLogits, includeArgmax: computeLogits);
        if (computeLogits && !logits.IsEmpty)
        {
            CopyDeviceLogitsToHost(logits);
        }
    }

    public void ForwardDeviceOnly(int token, int pos, bool computeLogits = true)
    {
        ForwardDeviceCore(token, pos, computeLogits, includeArgmax: computeLogits);
    }

    public int ForwardAndSampleDevice(
        int token,
        int pos,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Sampler fallbackSampler)
    {
        bool pureGreedy = IsPureGreedy(options, recentTokens);
        ForwardDeviceCore(token, pos, computeLogits: true, includeArgmax: pureGreedy);
        if (pureGreedy)
        {
            return *(int*)_sBestToken.ContentsPtr;
        }
        return SampleFromUmaLogits(options, recentTokens, fallbackSampler);
    }

    public void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
    {
        ForwardBatchDeviceOnly(tokens, startPos, computeLogits);
        if (computeLogits && !logits.IsEmpty)
        {
            CopyDeviceLogitsToHost(logits);
        }
    }

    public void ForwardBatchDeviceOnly(ReadOnlySpan<int> tokens, int startPos, bool computeLogits = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        ValidatePositionAndTokens(tokens, startPos);

        int batchCap = Math.Min(MaxBatchSize, Math.Max(1, _maxSeqLen));
        int offset = 0;
        while (offset < tokens.Length)
        {
            int chunkLen = Math.Min(tokens.Length - offset, batchCap);
            bool isLast = (offset + chunkLen) == tokens.Length;
            bool wantLogits = isLast && computeLogits;
            ExecuteChunk(tokens.Slice(offset, chunkLen), startPos + offset, computeLogits: wantLogits, includeArgmax: wantLogits);
            offset += chunkLen;
        }
    }

    public int SampleDeviceToken(
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Sampler fallbackSampler)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_logitsValid)
            throw new InvalidOperationException("No valid device logits available to sample.");

        if (_bestTokenValid && IsPureGreedy(options, recentTokens))
        {
            return *(int*)_sBestToken.ContentsPtr;
        }
        return SampleFromUmaLogits(options, recentTokens, fallbackSampler);
    }

    public void CopyDeviceLogitsToHost(Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length < _vocabSize)
            throw new ArgumentException($"Destination length {destination.Length} is smaller than vocabulary size {_vocabSize}.", nameof(destination));
        _ctx.Synchronize();
        new ReadOnlySpan<float>((void*)_sLogits.ContentsPtr, _vocabSize).CopyTo(destination);
    }

    public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        if (predictedTokens.Length < tokens.Length)
            throw new ArgumentException("predictedTokens buffer is too small.", nameof(predictedTokens));
        ValidatePositionAndTokens(tokens, startPos);

        int batchCap = Math.Min(MaxBatchSize, Math.Max(1, _maxSeqLen));
        int offset = 0;
        while (offset < tokens.Length)
        {
            int chunkLen = Math.Min(tokens.Length - offset, batchCap);
            ExecuteChunk(tokens.Slice(offset, chunkLen), startPos + offset, computeLogits: false, includeArgmax: false);

            for (int t = 0; t < chunkLen; t++)
            {
                MetalBufferSlice xTok = _sXBatch.SubSlice((nuint)((long)t * _dim * sizeof(float)), (nuint)(_dim * sizeof(float)));
                MetalBufferSlice normSlot = _sNormXBatch.SubSlice(0, (nuint)(_dim * sizeof(float)));
                _ctx.BeginBatch();
                try
                {
                    EncodeLmHeadAndArgmax(xTok, normSlot, includeArgmax: true);
                    _ctx.EndBatchAndWait();
                }
                catch
                {
                    _ctx.CancelBatch();
                    throw;
                }
                predictedTokens[offset + t] = *(int*)_sBestToken.ContentsPtr;
            }

            _logitsValid = true;
            _bestTokenValid = true;
            offset += chunkLen;
        }
    }

    public void VerifyBatchLogits(ReadOnlySpan<int> tokens, int startPos, Span<float> batchLogitsOut)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        if (batchLogitsOut.Length < tokens.Length * _vocabSize)
            throw new ArgumentException("batchLogitsOut buffer is too small.", nameof(batchLogitsOut));
        ValidatePositionAndTokens(tokens, startPos);

        int batchCap = Math.Min(MaxBatchSize, Math.Max(1, _maxSeqLen));
        int offset = 0;
        while (offset < tokens.Length)
        {
            int chunkLen = Math.Min(tokens.Length - offset, batchCap);
            ExecuteChunk(tokens.Slice(offset, chunkLen), startPos + offset, computeLogits: false, includeArgmax: false);

            for (int t = 0; t < chunkLen; t++)
            {
                MetalBufferSlice xTok = _sXBatch.SubSlice((nuint)((long)t * _dim * sizeof(float)), (nuint)(_dim * sizeof(float)));
                MetalBufferSlice normSlot = _sNormXBatch.SubSlice(0, (nuint)(_dim * sizeof(float)));
                _ctx.BeginBatch();
                try
                {
                    EncodeLmHeadAndArgmax(xTok, normSlot, includeArgmax: false);
                    _ctx.EndBatchAndWait();
                }
                catch
                {
                    _ctx.CancelBatch();
                    throw;
                }
                var dst = batchLogitsOut.Slice((offset + t) * _vocabSize, _vocabSize);
                new ReadOnlySpan<float>((void*)_sLogits.ContentsPtr, _vocabSize).CopyTo(dst);
            }

            _logitsValid = true;
            _bestTokenValid = false;
            offset += chunkLen;
        }
    }

    public void ExtractEmbedding(
        ReadOnlySpan<int> tokens,
        Span<float> destination,
        PoolingStrategy strategy = PoolingStrategy.LastToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length < _dim)
            throw new ArgumentException($"Destination span too small ({destination.Length} < {_dim}).", nameof(destination));
        if (tokens.IsEmpty)
        {
            destination.Slice(0, _dim).Clear();
            return;
        }
        ValidatePositionAndTokens(tokens, startPos: 0);

        Span<float> acc = _dim <= 8192 ? stackalloc float[_dim] : new float[_dim];
        acc.Clear();

        int batchCap = Math.Min(MaxBatchSize, Math.Max(1, _maxSeqLen));
        int offset = 0;
        while (offset < tokens.Length)
        {
            int chunkLen = Math.Min(tokens.Length - offset, batchCap);
            bool isLast = (offset + chunkLen) == tokens.Length;
            ExecuteChunk(tokens.Slice(offset, chunkLen), offset, computeLogits: false, includeArgmax: false);

            // Apply final OutputNorm across needed positions before pooling
            if (strategy == PoolingStrategy.MeanPooling)
            {
                if (_hasOutNorm)
                {
                    _ctx.BeginBatch();
                    try
                    {
                        _kernels.RmsNorm(_sXBatch, _sOutNormWeight, _sNormXBatch, (uint)chunkLen, (uint)_dim, _eps);
                        _ctx.EndBatchAndWait();
                    }
                    catch
                    {
                        _ctx.CancelBatch();
                        throw;
                    }
                }
                float* srcBase = (float*)(_hasOutNorm ? _sNormXBatch.ContentsPtr : _sXBatch.ContentsPtr);
                for (int t = 0; t < chunkLen; t++)
                {
                    float* row = srcBase + (long)t * _dim;
                    for (int d = 0; d < _dim; d++) acc[d] += row[d];
                }
            }
            else if (isLast)
            {
                MetalBufferSlice lastX = _sXBatch.SubSlice((nuint)((long)(chunkLen - 1) * _dim * sizeof(float)), (nuint)(_dim * sizeof(float)));
                MetalBufferSlice dstNorm = _hasOutNorm ? _sNormXBatch.SubSlice(0, (nuint)(_dim * sizeof(float))) : lastX;
                if (_hasOutNorm)
                {
                    _ctx.BeginBatch();
                    try
                    {
                        _kernels.RmsNorm(lastX, _sOutNormWeight, dstNorm, 1u, (uint)_dim, _eps);
                        _ctx.EndBatchAndWait();
                    }
                    catch
                    {
                        _ctx.CancelBatch();
                        throw;
                    }
                }
                new ReadOnlySpan<float>((void*)dstNorm.ContentsPtr, _dim).CopyTo(acc);
            }

            offset += chunkLen;
        }

        if (strategy == PoolingStrategy.MeanPooling)
        {
            float invCount = 1.0f / tokens.Length;
            for (int d = 0; d < _dim; d++) acc[d] *= invCount;
        }

        double normSq = 0.0;
        for (int d = 0; d < _dim; d++) normSq += (double)acc[d] * acc[d];
        float invNorm = normSq > 1e-24 ? (float)(1.0 / Math.Sqrt(normSq)) : 0f;
        for (int d = 0; d < _dim; d++) destination[d] = acc[d] * invNorm;
    }

    // =========================================================================
    // IHiddenStateSource Implementation
    // =========================================================================

    public ReadOnlySpan<float> GetLastHiddenState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _ctx.Synchronize();
        return new ReadOnlySpan<float>((float*)_sXBatch.ContentsPtr + _lastHiddenTokenOffset, _dim);
    }

    public void CopyTokenEmbedding(int tokenId, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length < _dim)
            throw new ArgumentException($"Destination span too small ({destination.Length} < {_dim}).", nameof(destination));
        if ((uint)tokenId >= (uint)_vocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId), tokenId, $"Token ID {tokenId} outside [0, {_vocabSize}).");

        fixed (float* pDst = destination)
        {
            QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, tokenId, pDst, _dim);
            if (_useEmbeddingScale)
            {
                for (int i = 0; i < _dim; i++) pDst[i] *= _embeddingScale;
            }
        }
    }

    public void EnablePositionHistory()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_hiddenHistory != null) return;
        long totalFloats = Math.Max(1L, (long)_maxSeqLen * _dim);
        _hiddenHistory = (float*)NativeMemory.AllocZeroed((nuint)(totalFloats * sizeof(float)));
    }

    public bool TryGetHiddenStateAt(int position, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_hiddenHistory == null || (uint)position >= (uint)_maxSeqLen || destination.Length < _dim)
            return false;
        new ReadOnlySpan<float>(_hiddenHistory + (long)position * _dim, _dim).CopyTo(destination);
        return true;
    }

    // =========================================================================
    // Core Single-Command-Buffer Forward Execution
    // =========================================================================

    private void ForwardDeviceCore(int token, int pos, bool computeLogits, bool includeArgmax)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position {pos} exceeds MaxSeqLen {_maxSeqLen}.");
        if ((uint)token >= (uint)_vocabSize)
            throw new ArgumentOutOfRangeException(nameof(token), token, $"Token ID {token} outside vocabulary [0, {_vocabSize}).");

        ReadOnlySpan<int> one = MemoryMarshal.CreateReadOnlySpan(ref token, 1);
        ExecuteChunk(one, pos, computeLogits, includeArgmax);
    }

    private void ExecuteChunk(ReadOnlySpan<int> tokens, int chunkStartPos, bool computeLogits, bool includeArgmax)
    {
        int m = tokens.Length;
        _ctx.Synchronize();

        // 1. Zero-copy embedding write directly into shared UMA _sXBatch
        float* xBase = (float*)_sXBatch.ContentsPtr;
        for (int t = 0; t < m; t++)
        {
            float* dst = xBase + (long)t * _dim;
            QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, tokens[t], dst, _dim);
            if (_useEmbeddingScale)
            {
                for (int d = 0; d < _dim; d++) dst[d] *= _embeddingScale;
            }
        }

        // 2. Encode all transformer layers (+ optional LM Head & Argmax) into ONE Metal CommandBuffer
        _ctx.BeginBatch();
        try
        {
            for (int l = 0; l < _blockCount; l++)
            {
                ref readonly var lw = ref _layers[l];

                _kernels.RmsNorm(_sXBatch, lw.AttnNorm, _sNormXBatch, (uint)m, (uint)_dim, _eps);

                _kernels.LinearGemm(lw.QType, lw.QWeight, _sNormXBatch, lw.QBias, _sQBatch, (uint)m, (uint)_qDim, (uint)_dim, hasBias: lw.HasQBias);
                _kernels.LinearGemm(lw.KType, lw.KWeight, _sNormXBatch, lw.KBias, _sKBatch, (uint)m, (uint)_kvDim, (uint)_dim, hasBias: lw.HasKBias);
                _kernels.LinearGemm(lw.VType, lw.VWeight, _sNormXBatch, lw.VBias, _sVBatch, (uint)m, (uint)_kvDim, (uint)_dim, hasBias: lw.HasVBias);

                _kernels.GqaPrep(
                    _fp16Kv,
                    _sQBatch,
                    _sKBatch,
                    _sVBatch,
                    lw.AttnQNorm,
                    lw.AttnKNorm,
                    lw.KCache,
                    lw.VCache,
                    (uint)_nHeads,
                    (uint)_nHeadsKv,
                    (uint)_headDim,
                    (uint)_ropeDim,
                    (uint)_maxSeqLen,
                    (uint)chunkStartPos,
                    (uint)m,
                    lw.HasQNorm,
                    lw.HasKNorm,
                    _isNeox,
                    _eps,
                    _ropeFreqBase);

                _kernels.GqaAttention(
                    _fp16Kv,
                    _sQBatch,
                    lw.KCache,
                    lw.VCache,
                    _sAttnOutBatch,
                    (uint)_nHeads,
                    (uint)_nHeadsKv,
                    (uint)_headDim,
                    (uint)_maxSeqLen,
                    (uint)chunkStartPos,
                    (uint)m,
                    (uint)_slidingWindow,
                    _attnScale);

                _kernels.LinearGemm(
                    lw.AttnOutType,
                    lw.AttnOutWeight,
                    _sAttnOutBatch,
                    lw.AttnOutBias,
                    _sXBatch,
                    (uint)m,
                    (uint)_dim,
                    (uint)_qDim,
                    hasBias: lw.HasAttnOutBias,
                    accumulate: true,
                    scale: _residualScale);

                _kernels.RmsNorm(_sXBatch, lw.FfnNorm, _sNormXBatch, (uint)m, (uint)_dim, _eps);

                if (m == 1 && lw.FfnGateType == GgufType.Q4_K && lw.FfnUpType == GgufType.Q4_K && !lw.HasFfnGateBias && !lw.HasFfnUpBias)
                {
                    _kernels.FusedGateUpSwigluQ4K(lw.FfnGateWeight, lw.FfnUpWeight, _sNormXBatch, _sFfnActBatch, (uint)_ffnDim, (uint)_dim);
                }
                else
                {
                    _kernels.LinearGemm(lw.FfnGateType, lw.FfnGateWeight, _sNormXBatch, lw.FfnGateBias, _sGateBatch, (uint)m, (uint)_ffnDim, (uint)_dim, hasBias: lw.HasFfnGateBias);
                    _kernels.LinearGemm(lw.FfnUpType, lw.FfnUpWeight, _sNormXBatch, lw.FfnUpBias, _sUpBatch, (uint)m, (uint)_ffnDim, (uint)_dim, hasBias: lw.HasFfnUpBias);
                    _kernels.Swiglu(_sGateBatch, _sUpBatch, _sFfnActBatch, (uint)(m * _ffnDim));
                }

                _kernels.LinearGemm(
                    lw.FfnDownType,
                    lw.FfnDownWeight,
                    _sFfnActBatch,
                    _ctx.DummySlice,
                    _sXBatch,
                    (uint)m,
                    (uint)_dim,
                    (uint)_ffnDim,
                    hasBias: false,
                    accumulate: true,
                    scale: _residualScale);
            }

            if (computeLogits)
            {
                MetalBufferSlice lastX = m == 1
                    ? _sXBatch
                    : _sXBatch.SubSlice((nuint)((long)(m - 1) * _dim * sizeof(float)), (nuint)(_dim * sizeof(float)));
                MetalBufferSlice normSlot = _sNormXBatch.SubSlice(0, (nuint)(_dim * sizeof(float)));
                EncodeLmHeadAndArgmax(lastX, normSlot, includeArgmax);
            }

            _ctx.EndBatchAndWait();
        }
        catch
        {
            _ctx.CancelBatch();
            throw;
        }

        _lastHiddenTokenOffset = (m - 1) * _dim;
        _logitsValid = computeLogits;
        _bestTokenValid = computeLogits && includeArgmax;

        if (_hiddenHistory != null)
        {
            ulong copyBytes = (ulong)((long)m * _dim * sizeof(float));
            Buffer.MemoryCopy((void*)_sXBatch.ContentsPtr, _hiddenHistory + (long)chunkStartPos * _dim, copyBytes, copyBytes);
        }
    }

    private void EncodeLmHeadAndArgmax(MetalBufferSlice xToken, MetalBufferSlice normScratch, bool includeArgmax)
    {
        MetalBufferSlice headIn = xToken;
        if (_hasOutNorm)
        {
            _kernels.RmsNorm(xToken, _sOutNormWeight, normScratch, 1u, (uint)_dim, _eps);
            headIn = normScratch;
        }

        _kernels.LinearMatvec(
            _weights.OutType,
            _sOutWeight,
            headIn,
            _ctx.DummySlice,
            _sLogits,
            (uint)_vocabSize,
            (uint)_dim,
            hasBias: false,
            accumulate: false,
            scale: _outLogitScale);

        if (includeArgmax)
        {
            _kernels.Argmax(_sLogits, _sBestToken, (uint)_vocabSize);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsPureGreedy(SamplingOptions options, ReadOnlySpan<int> recentTokens)
    {
        bool greedyTemp = options.Temperature <= Sampler.GreedyTemperatureThreshold || options.TopK == 1;
        if (!greedyTemp) return false;
        if (options.RepetitionPenalty != 1.0f && !recentTokens.IsEmpty) return false;
        if (options.EnableReasoningLoopGuard && !recentTokens.IsEmpty) return false;
        return true;
    }

    private int SampleFromUmaLogits(SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
    {
        _ctx.Synchronize();
        new ReadOnlySpan<float>((void*)_sLogits.ContentsPtr, _vocabSize).CopyTo(_samplingScratch);
        return fallbackSampler.Sample(_samplingScratch, options, recentTokens);
    }

    private void ValidatePositionAndTokens(ReadOnlySpan<int> tokens, int startPos)
    {
        if (startPos < 0 || startPos + tokens.Length > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen {_maxSeqLen}.");

        uint vocab = (uint)_vocabSize;
        for (int i = 0; i < tokens.Length; i++)
        {
            if ((uint)tokens[i] >= vocab)
                throw new ArgumentOutOfRangeException(nameof(tokens), tokens[i], $"Token ID {tokens[i]} at index {i} outside vocabulary [0, {_vocabSize}).");
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_hiddenHistory != null)
        {
            NativeMemory.Free(_hiddenHistory);
            _hiddenHistory = null;
        }

        _kernels?.Dispose();

        for (int i = 0; i < _ownedSlabPtrs.Count; i++)
        {
            _ctx.FreeDevice(_ownedSlabPtrs[i]);
        }
        _ownedSlabPtrs.Clear();

        if (_ownsContext)
        {
            _ctx.Dispose();
        }
    }

    private static nuint EstimateTotalWeightSlabBytes(
        ModelWeights weights,
        int blockCount,
        int dim,
        int qDim,
        int kvDim,
        int ffnDim,
        int headDim,
        int vocabSize)
    {
        nuint total = 0;
        static nuint AddMat(GgufType t, int r, int c) => UmaSlabPacker.Align64(checked((nuint)((long)r * GgufTypes.GetRowBytes(t, c))));
        static nuint AddVec(int n) => UmaSlabPacker.Align64(checked((nuint)((long)n * sizeof(float))));

        for (int l = 0; l < blockCount; l++)
        {
            var src = weights.Layers[l];
            total += AddVec(dim) * 2;
            if (src.HasFusedQkv)
            {
                total += AddMat(src.QkvType, qDim, dim) + AddMat(src.QkvType, kvDim, dim) * 2;
                if (src.QkvBias != null) total += AddVec(qDim) + AddVec(kvDim) * 2;
            }
            else
            {
                total += AddMat(src.QType, qDim, dim) + AddMat(src.KType, kvDim, dim) + AddMat(src.VType, kvDim, dim);
                if (src.QBias != null) total += AddVec(qDim);
                if (src.KBias != null) total += AddVec(kvDim);
                if (src.VBias != null) total += AddVec(kvDim);
            }
            if (src.AttnQNormWeight != null) total += AddVec(headDim);
            if (src.AttnKNormWeight != null) total += AddVec(headDim);
            total += AddMat(src.AttnOutType, dim, qDim);
            if (src.AttnOutBias != null) total += AddVec(dim);

            if (src.HasFusedGateUp)
            {
                total += AddMat(src.FfnUpType, ffnDim, dim) * 2;
                if (src.FfnUpBias != null) total += AddVec(ffnDim) * 2;
            }
            else
            {
                total += AddMat(src.FfnGateType, ffnDim, dim) + AddMat(src.FfnUpType, ffnDim, dim);
                if (src.FfnUpBias != null) total += AddVec(ffnDim);
            }
            total += AddMat(src.FfnDownType, dim, ffnDim);
        }

        if (weights.OutNormWeight != null) total += AddVec(dim);
        total += AddMat(weights.OutType, vocabSize, dim);
        return total;
    }

    /// <summary>
    /// Sub-allocates 64-byte-aligned <see cref="MetalBufferSlice"/> regions inside chunked UMA <c>MTLBuffer</c> slabs.
    /// </summary>
    private sealed class UmaSlabPacker(MetalContext ctx, List<IntPtr> ownedSlabPtrs)
    {
        private MetalBufferSlice[]? _allocatedChunks;
        private int _curChunk;
        private nuint _curOffset;

        public ulong TotalBytes { get; private set; }

        public static nuint Align64(nuint v)
        {
            nuint len = v < 16 ? 16 : v;
            return (len + 63u) & ~(nuint)63u;
        }

        public static nuint EstimateChunkedBytes(nuint itemBytes, int count)
        {
            nuint aligned = Align64(itemBytes);
            if (aligned >= MaxSlabChunkBytes)
                return checked(aligned * (nuint)count);
            nuint perChunk = MaxSlabChunkBytes / aligned;
            nuint fullChunks = (nuint)count / perChunk;
            nuint remItems = (nuint)count % perChunk;
            return checked(fullChunks * MaxSlabChunkBytes + remItems * aligned);
        }

        public void PreallocateExact(nuint exactTotalBytes)
        {
            nuint remaining = exactTotalBytes < 64 ? 64 : exactTotalBytes;
            var sizes = new List<nuint>(4);
            while (remaining > 0)
            {
                nuint chunk = remaining > MaxSlabChunkBytes ? MaxSlabChunkBytes : remaining;
                sizes.Add(chunk);
                remaining -= chunk;
            }
            _allocatedChunks = new MetalBufferSlice[sizes.Count];
            for (int i = 0; i < sizes.Count; i++)
            {
                var slice = ctx.AllocateSlice(sizes[i]);
                ownedSlabPtrs.Add(slice.ContentsPtr);
                _allocatedChunks[i] = slice;
                TotalBytes += slice.ByteLength;
            }
        }

        public MetalBufferSlice ReserveSlice(nuint byteLength)
        {
            nuint len = byteLength < 16 ? 16 : byteLength;
            nuint aligned = Align64(len);

            if (_allocatedChunks != null)
            {
                while (_curChunk < _allocatedChunks.Length)
                {
                    nuint cap = _allocatedChunks[_curChunk].ByteLength;
                    if (_curOffset + len <= cap)
                    {
                        var slice = _allocatedChunks[_curChunk].SubSlice(_curOffset, len);
                        _curOffset = Math.Min(cap, _curOffset + aligned);
                        return slice;
                    }
                    _curChunk++;
                    _curOffset = 0;
                }
            }

            // Overflow fallback for single tensors spanning a 1 GiB chunk boundary
            var dedicated = ctx.AllocateSlice(aligned);
            ownedSlabPtrs.Add(dedicated.ContentsPtr);
            TotalBytes += dedicated.ByteLength;
            return dedicated.SubSlice(0, len);
        }

        public MetalBufferSlice ReserveZeroed(nuint byteLength)
        {
            var slice = ReserveSlice(byteLength);
            NativeMemory.Clear((void*)slice.ContentsPtr, byteLength);
            return slice;
        }

        public MetalBufferSlice UploadBytes(byte* src, nuint byteLength)
        {
            var slice = ReserveSlice(byteLength);
            if (byteLength > 0)
            {
                Buffer.MemoryCopy(src, (void*)slice.ContentsPtr, byteLength, byteLength);
            }
            return slice;
        }

        public MetalBufferSlice UploadMatrix(GgufType type, byte* src, int rows, int cols)
        {
            nuint bytes = checked((nuint)((long)rows * GgufTypes.GetRowBytes(type, cols)));
            return UploadBytes(src, bytes);
        }

        public MetalBufferSlice UploadFloats(float* src, int count)
            => UploadBytes((byte*)src, checked((nuint)((long)count * sizeof(float))));

        public MetalBufferSlice UploadFloatsScaled(float* src, int count, float scale)
        {
            if (scale == 1.0f) return UploadFloats(src, count);
            var slice = ReserveSlice(checked((nuint)((long)count * sizeof(float))));
            float* dst = (float*)slice.ContentsPtr;
            for (int i = 0; i < count; i++) dst[i] = src[i] * scale;
            return slice;
        }
    }
}
