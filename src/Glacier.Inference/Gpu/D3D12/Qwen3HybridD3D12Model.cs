#if !ANDROID
namespace Glacier.Inference.Gpu.D3D12;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Vortice.Direct3D12;

/// <summary>
/// Direct3D 12 GPU inference runtime for hybrid SSM / attention / qwen4exp Hosted-MoE models.
/// Accelerates Gated DeltaNet (linear attention SSM with recurrent associative memory),
/// multi-stream Hyper-Connections, PLE overlap, QSA sparse attention, and VRAM/DDR4 Co-Scheduled MoE.
/// </summary>
public sealed unsafe partial class Qwen3HybridD3D12Model : ID3D12Model, IHiddenStateSource, IGpuPrefixCacheCapable
{
    private readonly D3D12Context _ctx;
    private readonly ModelWeights _weights;
    private readonly int _maxSeqLen;
    private readonly int _dim;
    private readonly int _ffnDim;
    private readonly int _vocabSize;
    private readonly int _nHeads;
    private readonly int _headsKv;
    private readonly int _headDim;
    private readonly int _ropeDim;
    private readonly int _ssmConvKernel;
    private readonly int _ssmStateDim;
    private readonly int _ssmGroupCount;
    private readonly int _ssmHeads;
    private readonly int _ssmInnerSize;
    private readonly int _gdnConvChannels;

    private readonly List<D3D12LayerWeights> _layerWeights = new();

    // Direct3D 12 Root Signatures & Pipeline State Objects
    private ID3D12RootSignature _sigRmsNorm = null!;
    private ID3D12PipelineState _psoRmsNorm = null!;

    private ID3D12RootSignature _sigRmsNormHeads = null!;
    private ID3D12PipelineState _psoRmsNormHeads = null!;

    private ID3D12RootSignature _sigGemv = null!;
    private ID3D12PipelineState _psoGemvQ4K = null!;
    private ID3D12PipelineState _psoGemvQ5K = null!;
    private ID3D12PipelineState _psoGemvQ6K = null!;
    private ID3D12PipelineState _psoGemvQ3K = null!;
    private ID3D12PipelineState _psoGemvQ8_0 = null!;
    private ID3D12PipelineState _psoGemvQ2_K = null!;
    private ID3D12PipelineState _psoGemvQ2_0 = null!;
    private ID3D12PipelineState _psoGemvGgmlQ2_0 = null!;
    private ID3D12PipelineState _psoGemvIQ2_XXS = null!;
    private ID3D12PipelineState _psoGemvIQ2_XS = null!;
    private ID3D12PipelineState _psoGemvIQ2_S = null!;
    private ID3D12PipelineState _psoGemvIQ3_XXS = null!;
    private ID3D12PipelineState _psoGemvIQ4_NL = null!;
    private ID3D12PipelineState _psoGemvQ4_0 = null!;
    private ID3D12PipelineState _psoGemvQ5_0 = null!;
    private ID3D12PipelineState _psoGemvIQ4_XS = null!;
    private ID3D12PipelineState _psoGemvMXFP4 = null!;
    private ID3D12PipelineState _psoGemvIQ3_S = null!;
    private ID3D12PipelineState _psoGemvTernary = null!;
    private ID3D12PipelineState _psoGemvBf16 = null!;
    private ID3D12PipelineState _psoGemvFp32 = null!;

    private ID3D12RootSignature _sigSwiglu = null!;
    private ID3D12PipelineState _psoSwiglu = null!;

    private ID3D12RootSignature _sigVecAdd = null!;
    private ID3D12PipelineState _psoVecAdd = null!;

    private ID3D12RootSignature _sigVecAddWeighted = null!;
    private ID3D12PipelineState _psoVecAddWeighted = null!;

    private ID3D12RootSignature _sigRope = null!;
    private ID3D12PipelineState _psoRope = null!;

    private ID3D12RootSignature _sigKvStore = null!;
    private ID3D12PipelineState _psoKvStore = null!;

    private ID3D12RootSignature _sigFlashAttn = null!;
    private ID3D12PipelineState _psoFlashAttn = null!;

    private ID3D12RootSignature _sigSsmConv1d = null!;
    private ID3D12PipelineState _psoSsmConv1d = null!;

    private ID3D12RootSignature _sigL2NormQK = null!;
    private ID3D12PipelineState _psoL2NormQK = null!;

    private ID3D12RootSignature _sigDeltaNet = null!;
    private ID3D12PipelineState _psoDeltaNet = null!;

    private ID3D12RootSignature _sigSsmGateSilu = null!;
    private ID3D12PipelineState _psoSsmGateSilu = null!;

    private ID3D12RootSignature _sigQGateSplit = null!;
    private ID3D12PipelineState _psoQGateSplit = null!;

    private ID3D12RootSignature _sigAttnOutGate = null!;
    private ID3D12PipelineState _psoAttnOutGate = null!;

    // Batched Root Signatures & Pipeline State Objects
    private ID3D12RootSignature _sigGemmBatch = null!;
    private ID3D12PipelineState _psoGemmQ4KBatch = null!;
    private ID3D12PipelineState _psoGemmQ6KBatch = null!;
    private ID3D12PipelineState _psoGemmQ8_0Batch = null!;
    private ID3D12PipelineState _psoGemmFp32Batch = null!;
    private ID3D12PipelineState _psoGemmQ3KBatch = null!;
    private ID3D12PipelineState _psoGemmQ5KBatch = null!;
    private ID3D12PipelineState _psoGemmQ2_KBatch = null!;
    private ID3D12PipelineState _psoGemmQ2_0Batch = null!;
    private ID3D12PipelineState _psoGemmGgmlQ2_0Batch = null!;
    private ID3D12PipelineState _psoGemmIQ2_XXSBatch = null!;
    private ID3D12PipelineState _psoGemmIQ2_XSBatch = null!;
    private ID3D12PipelineState _psoGemmIQ2_SBatch = null!;
    private ID3D12PipelineState _psoGemmIQ3_XXSBatch = null!;
    private ID3D12PipelineState _psoGemmQ4_0Batch = null!;
    private ID3D12PipelineState _psoGemmQ5_0Batch = null!;
    private ID3D12PipelineState _psoGemmIQ4_NLBatch = null!;
    private ID3D12PipelineState _psoGemmIQ4_XSBatch = null!;
    private ID3D12PipelineState _psoGemmIQ3_SBatch = null!;
    private ID3D12PipelineState _psoGemmTernaryBatch = null!;
    private ID3D12PipelineState _psoGemmBf16Batch = null!;

    private ID3D12RootSignature _sigRmsNormBatch = null!;
    private ID3D12PipelineState _psoRmsNormBatch = null!;

    // GPU Scratch Buffers
    private ID3D12Resource _dX = null!;
    private ID3D12Resource _dNormX = null!;
    private ID3D12Resource _dQ = null!;
    private ID3D12Resource _dQGate = null!;
    private ID3D12Resource _dK = null!;
    private ID3D12Resource _dV = null!;
    private ID3D12Resource _dQFull = null!;
    private ID3D12Resource _dAttnOut = null!;
    private ID3D12Resource _dAttnProjOut = null!;

    // SSM Gated DeltaNet GPU Buffers
    private ID3D12Resource _dGdnQkv = null!;
    private ID3D12Resource _dGdnConvOut = null!;
    private ID3D12Resource _dGdnZ = null!;
    private ID3D12Resource _dGdnA = null!;
    private ID3D12Resource _dGdnB = null!;
    private ID3D12Resource _dGdnY = null!;

    // Per-layer SSM State Buffers
    private readonly ID3D12Resource[] _dConvState;
    private readonly ID3D12Resource[] _dSsmState;

    // Interleaved Full Attention & QSA RAM-Tiered KV cache
    private readonly ID3D12Resource[] _dKeyCache;
    private readonly ID3D12Resource[] _dValCache;
    private D3D12PrefixSlotCache? _prefixCache;

    private readonly bool _isRamTieredQsa;
    private readonly int _kvResidentTokens;
    private readonly int _qsaLayerCount;
    private readonly int[] _qsaLayerPoolSlot;
    private readonly int _qsaMaxSelectionWidth;
    private RamTieredQsaKvPool? _ramTieredKvPool;
    private ID3D12RootSignature? _sigSparseAttnTiered;
    private ID3D12PipelineState? _psoSparseAttnTiered;
    private ID3D12Resource? _dQsaStageK;
    private ID3D12Resource? _dQsaStageV;
    private ID3D12Resource? _uploadQsaStageK;
    private ID3D12Resource? _uploadQsaStageV;
    private byte* _pUploadQsaStageK;
    private byte* _pUploadQsaStageV;
    private int _qsaStageCapacity;
    private ID3D12Resource? _readbackQsaKvK;
    private ID3D12Resource? _readbackQsaKvV;
    private byte* _pReadbackQsaKvK;
    private byte* _pReadbackQsaKvV;
    private int _readbackQsaKvStrideTokens;
    private int _pendingQsaReadbackLayer = -1;
    private int _pendingQsaReadbackStartPos = -1;
    private int _pendingQsaReadbackCount;

    // MLP Buffers
    private ID3D12Resource _dMlpNorm = null!;
    private ID3D12Resource _dMlpGate = null!;
    private ID3D12Resource _dMlpUp = null!;
    private ID3D12Resource _dMlpAct = null!;
    private ID3D12Resource _dMlpOut = null!;

    // MoE Scratch Buffers (GPU-First + Tiered Overflow)
    private readonly bool _tieredMoe;
    private ID3D12Resource? _dRouterLogits;
    private ID3D12Resource? _readbackRouterLogits;
    private float* _pReadbackRouterLogits;
    private ID3D12Resource? _dExpertGate;
    private ID3D12Resource? _dExpertUp;
    private ID3D12Resource? _dExpertAct;
    private ID3D12Resource? _dExpertDownOut;
    private ID3D12Resource? _dFfnOut;
    private ID3D12Resource? _dShexpGate;
    private ID3D12Resource? _dShexpUp;
    private ID3D12Resource? _dShexpAct;
    private ID3D12Resource? _readbackNormX;
    private float* _pReadbackNormX;
    private ID3D12Resource? _uploadExpertOut;
    private float* _pUploadExpertOut;
    private float[]? _normXSums;
    private ExpertCpuWorkspace[]? _expertWorkspaces;

    // In-VRAM MoE Router and Shared Expert Buffers
    private ID3D12Resource? _dTopKIndices;
    private ID3D12Resource? _dTopKWeights;
    private ID3D12Resource? _dShexpGateScalar;
    private readonly Dictionary<int, ID3D12Resource> _dShexpGateWeights = new();

    // Chunked Batched Prefill Buffers
    private int _allocatedBatchCapacity;
    private ID3D12Resource? _dXBatch;
    private ID3D12Resource? _dNormXBatch;
    private ID3D12Resource? _uploadEmbeddingBatch;
    private float* _pUploadEmbeddingBatch;

    private ID3D12Resource? _dQBatch;
    private ID3D12Resource? _dQGateBatch;
    private ID3D12Resource? _dQFullBatch;
    private ID3D12Resource? _dKBatch;
    private ID3D12Resource? _dVBatch;
    private ID3D12Resource? _dAttnOutBatch;

    private ID3D12Resource? _dGdnQkvBatch;
    private ID3D12Resource? _dGdnConvOutBatch;
    private ID3D12Resource? _dGdnZBatch;
    private ID3D12Resource? _dGdnABatch;
    private ID3D12Resource? _dGdnBBatch;
    private ID3D12Resource? _dGdnYBatch;
    private ID3D12Resource? _dAttnProjOutBatch;

    private ID3D12Resource? _dMlpNormBatch;
    private ID3D12Resource? _dMlpGateBatch;
    private ID3D12Resource? _dMlpUpBatch;
    private ID3D12Resource? _dMlpActBatch;
    private ID3D12Resource? _dMlpOutBatch;

    private ID3D12Resource? _dRouterLogitsBatch;
    private ID3D12Resource? _dTopKIndicesBatch;
    private ID3D12Resource? _dTopKWeightsBatch;

    // Output Head Buffers
    private ID3D12Resource? _dOutNormWeight;
    private ID3D12Resource _dOutNorm = null!;
    private ID3D12Resource? _dOutWeight;
    private ID3D12Resource _dLogits = null!;

    private ID3D12Resource _uploadEmbedding = null!;
    private float* _pUploadEmbedding;
    private ID3D12Resource? _readbackActivation;
    private float* _pReadbackActivation;
    private ID3D12Resource _readbackLogits = null!;
    private float* _pReadbackLogits;

    private bool _disposed;

    public int MaxSeqLen => _maxSeqLen;
    public int VocabSize => _vocabSize;
    public int StartLayer { get; }
    public int LayerCount { get; }
    public bool IsLastStage { get; }
    public bool TieredMoe => _tieredMoe;
    public KvCachePrecision KvPrecision { get; }
    public bool IsRamTieredQsa => _isRamTieredQsa;
    public int KvResidentTokens => _kvResidentTokens;
    public RamTieredQsaKvPool? RamTieredKvPool => _ramTieredKvPool;
    public ulong EffectiveVramReserveBytes { get; }
    public ulong KvCacheBytesPerLayer { get; private set; }
    public long TotalKvCacheBytes { get; private set; }
    public long TotalKvStagingVramBytes { get; private set; }
    private readonly ulong? _explicitVramReserveBytes;

    internal readonly record struct HybridKvAutoPolicyContext(
        int MaxSeqLen,
        int AttentionLayerCount,
        int HeadsKv,
        int HeadDim,
        bool IsMoe,
        bool HasQsa,
        ulong ModelAndPleBytes,
        ulong TotalPhysicalRamBytes,
        ulong AvailablePhysicalRamBytes,
        ulong SafeVramAvailableBytes,
        bool IsUnifiedMemoryArchitecture);

    internal static ulong ComputeHybridKvLayerBytes(
        int headsKv,
        int headDim,
        int seqLen,
        KvCachePrecision precision)
    {
        if (precision == KvCachePrecision.Q8_0)
        {
            long nb = (headDim + 31L) / 32L;
            long numPairs = (nb + 1L) / 2L;
            long rowUints = nb * 8L + numPairs;
            return (ulong)((long)headsKv * seqLen * rowUints * sizeof(uint));
        }

        return Qwen2D3D12Model.ComputeD3D12KvLayerBytes(headsKv, headDim, seqLen, precision);
    }

    internal static KvCachePrecision ResolveAutoKvPrecision(in HybridKvAutoPolicyContext ctx)
    {
        const ulong GiB = 1024UL * 1024 * 1024;
        if (ctx.AttentionLayerCount <= 0 || ctx.HeadsKv <= 0 || ctx.HeadDim <= 0)
            return KvCachePrecision.Fp16;

        // Long contexts (> 16K) default to Q8_0 to halve KV footprint & PCIe bandwidth and prevent
        // pushing MoE experts to disk on 32 GB RAM machines.
        if (ctx.MaxSeqLen > 16_384)
            return KvCachePrecision.Q8_0;

        ulong fp16TotalKvBytes =
            ComputeHybridKvLayerBytes(ctx.HeadsKv, ctx.HeadDim, ctx.MaxSeqLen, KvCachePrecision.Fp16) *
            2UL *
            (ulong)ctx.AttentionLayerCount;

        if (ctx.TotalPhysicalRamBytes > 0)
        {
            ulong osMargin = Math.Max(4UL * GiB, ctx.TotalPhysicalRamBytes / 8UL);
            if (ctx.TotalPhysicalRamBytes < 16UL * GiB)
            {
                osMargin = Math.Min(osMargin, Math.Max(1UL * GiB, ctx.AvailablePhysicalRamBytes / 2UL));
            }

            if (ctx.AvailablePhysicalRamBytes > 0 &&
                ctx.AvailablePhysicalRamBytes <= osMargin + fp16TotalKvBytes)
            {
                return KvCachePrecision.Q8_0;
            }

            if (ctx.ModelAndPleBytes + fp16TotalKvBytes > (ctx.TotalPhysicalRamBytes * 3UL) / 4UL)
            {
                return KvCachePrecision.Q8_0;
            }

            if (ctx.IsMoe && ctx.TotalPhysicalRamBytes <= 36UL * GiB && ctx.MaxSeqLen >= 16_384)
            {
                return KvCachePrecision.Q8_0;
            }
        }

        if (!ctx.IsUnifiedMemoryArchitecture &&
            ctx.SafeVramAvailableBytes > 0 &&
            fp16TotalKvBytes > ctx.SafeVramAvailableBytes / 4UL)
        {
            return KvCachePrecision.Q8_0;
        }

        return KvCachePrecision.Fp16;
    }

    internal static (bool IsRamTiered, int ResidentTokens) ResolveQsaResidentPolicy(
        int maxSeqLen,
        int qsaLayerCount,
        int headsKv,
        int headDim,
        KvCachePrecision precision,
        ulong safeVramAvailableBytes,
        int? explicitKvResidentTokens)
    {
        if (qsaLayerCount <= 0 || maxSeqLen <= 0)
            return (false, maxSeqLen);

        if (explicitKvResidentTokens.HasValue)
        {
            if (explicitKvResidentTokens.Value < 0)
                throw new ArgumentOutOfRangeException(nameof(explicitKvResidentTokens), explicitKvResidentTokens.Value, "kvResidentTokens must be non-negative.");

            if (explicitKvResidentTokens.Value >= maxSeqLen)
                return (false, maxSeqLen);

            return (true, explicitKvResidentTokens.Value);
        }

        ulong perTokenAllQsaBytes = ComputeHybridKvLayerBytes(headsKv, headDim, 1, precision) * 2UL * (ulong)qsaLayerCount;
        ulong fullQsaKvBytes = perTokenAllQsaBytes * (ulong)maxSeqLen;

        if (maxSeqLen <= 8192 && (safeVramAvailableBytes == 0 || fullQsaKvBytes <= safeVramAvailableBytes / 4UL))
            return (false, maxSeqLen);

        // Keep resident QSA VRAM window compact (<= 128 MiB or 10% of safe VRAM) so MoE expert slots are not starved.
        ulong targetVram = safeVramAvailableBytes > 0
            ? Math.Min(128UL * 1024 * 1024, Math.Max(16UL * 1024 * 1024, safeVramAvailableBytes / 10UL))
            : 64UL * 1024 * 1024;
        int autoWindow = (int)Math.Clamp(targetVram / Math.Max(1UL, perTokenAllQsaBytes), 2048UL, 8192UL);
        if (autoWindow >= maxSeqLen)
            return (false, maxSeqLen);

        return (true, autoWindow);
    }

    public Qwen3HybridD3D12Model(
        D3D12Context ctx,
        ModelWeights weights,
        int maxSeqLen = 4096,
        int startLayer = 0,
        int layerCount = -1,
        bool isLastStage = true,
        bool? tieredMoe = null,
        PleIoMode pleIoMode = PleIoMode.Auto,
        KvCachePrecision kvPrecision = KvCachePrecision.Auto,
        ulong? explicitVramReserveBytes = null,
        int? kvResidentTokens = null)
    {
        _ctx = ctx;
        _weights = weights;
        _maxSeqLen = maxSeqLen;
        _explicitVramReserveBytes = explicitVramReserveBytes;
        EffectiveVramReserveBytes = WddmVramGuard.ResolveModelSafetyReserveBytes(
            ctx.DedicatedVideoMemory,
            OperatingSystem.IsWindows(),
            ctx.IsUnifiedMemoryArchitecture,
            explicitVramReserveBytes);
        StartLayer = startLayer;
        LayerCount = layerCount < 0 ? weights.BlockCount - startLayer : layerCount;
        IsLastStage = isLastStage;
        _dim = weights.EmbeddingLength;
        _ffnDim = weights.FeedForwardLength;
        _vocabSize = weights.VocabSize;
        _nHeads = weights.HeadCount;
        _headsKv = weights.HeadCountKv;
        _headDim = weights.HeadDim;
        _ropeDim = weights.RopeDimensionCount > 0 ? weights.RopeDimensionCount : _headDim;

        _qsaLayerPoolSlot = new int[LayerCount];
        Array.Fill(_qsaLayerPoolSlot, -1);
        int attnLayers = 0;
        int qsaLayers = 0;
        int maxIdxBlock = 4;
        for (int l = 0; l < LayerCount; l++)
        {
            var mlw = weights.Layers[StartLayer + l];
            if (mlw == null || mlw.IsGdn) continue;
            attnLayers++;
            if (mlw.IsQsa)
            {
                _qsaLayerPoolSlot[l] = qsaLayers++;
                if (mlw.IndexerCompressRatio > maxIdxBlock)
                {
                    maxIdxBlock = mlw.IndexerCompressRatio;
                }
            }
        }
        _qsaLayerCount = qsaLayers;
        int idxTopK = weights.IndexerTopK > 0 ? weights.IndexerTopK : 2048;
        _qsaMaxSelectionWidth = Math.Min(_maxSeqLen, idxTopK + maxIdxBlock - 1);

        var initialVramSnap = ctx.QueryVramHeadroom(_explicitVramReserveBytes);
        var hwSnap = HardwareRuntimeProfiler.CaptureSnapshot();
        ulong modelAndPleBytes = HardwareRuntimeProfiler.EstimateTotalModelAndPleBytes(weights);

        KvPrecision = kvPrecision switch
        {
            KvCachePrecision.Auto => ResolveAutoKvPrecision(new HybridKvAutoPolicyContext(
                MaxSeqLen: _maxSeqLen,
                AttentionLayerCount: attnLayers,
                HeadsKv: _headsKv,
                HeadDim: _headDim,
                IsMoe: weights.IsMoe,
                HasQsa: _qsaLayerCount > 0,
                ModelAndPleBytes: modelAndPleBytes,
                TotalPhysicalRamBytes: hwSnap.TotalPhysicalRamBytes,
                AvailablePhysicalRamBytes: hwSnap.AvailablePhysicalRamBytes,
                SafeVramAvailableBytes: initialVramSnap.SafeAvailableBytes,
                IsUnifiedMemoryArchitecture: ctx.IsUnifiedMemoryArchitecture)),
            KvCachePrecision.Fp8 => KvCachePrecision.Q8_0,
            KvCachePrecision.Q8_0 => KvCachePrecision.Q8_0,
            _ => kvPrecision
        };

        (_isRamTieredQsa, _kvResidentTokens) = ResolveQsaResidentPolicy(
            _maxSeqLen,
            _qsaLayerCount,
            _headsKv,
            _headDim,
            KvPrecision,
            initialVramSnap.SafeAvailableBytes,
            kvResidentTokens);

        _ssmConvKernel = weights.SsmConvKernel > 0 ? weights.SsmConvKernel : 4;
        _ssmStateDim = weights.SsmStateSize > 0 ? weights.SsmStateSize : 128;
        _ssmGroupCount = weights.SsmGroupCount > 0 ? weights.SsmGroupCount : 16;
        _ssmHeads = weights.SsmTimeStepRank > 0 ? weights.SsmTimeStepRank : 32;
        _ssmInnerSize = weights.SsmInnerSize > 0 ? weights.SsmInnerSize : 4096;
        _gdnConvChannels = (_ssmGroupCount * 2 + _ssmHeads) * _ssmStateDim;

        if (tieredMoe.HasValue)
        {
            _tieredMoe = tieredMoe.Value && weights.IsMoe;
        }
        else if (weights.IsMoe && LayerCount > 0)
        {
            int expertFfnDim = weights.ExpertFeedForwardLength;
            int numExperts = weights.ExpertCount;
            ulong totalExpertBytes = 0;

            for (int l = 0; l < LayerCount; l++)
            {
                var mlw = weights.Layers[startLayer + l];
                if (mlw == null || !mlw.IsMoe) continue;

                ulong sliceBytes;
                if (mlw.FfnGateUpExpsWeight != null && mlw.FfnGateExpsWeight == null)
                {
                    sliceBytes =
                        2UL * GetHybridAlignedBytes(mlw.FfnGateUpExpsType, expertFfnDim, _dim) +
                        GetHybridAlignedBytes(mlw.FfnDownExpsType, _dim, expertFfnDim);
                }
                else
                {
                    sliceBytes =
                        GetHybridAlignedBytes(mlw.FfnGateExpsType, expertFfnDim, _dim) +
                        GetHybridAlignedBytes(mlw.FfnUpExpsType, expertFfnDim, _dim) +
                        GetHybridAlignedBytes(mlw.FfnDownExpsType, _dim, expertFfnDim);
                }

                totalExpertBytes += (ulong)numExperts * sliceBytes;
            }

            // Estimate non-expert dense trunk + KV/GDN state + LM head to keep full-model residency safely inside WDDM budget
            ulong trunkOverheadBytes =
                GetHybridAlignedBytes(weights.OutType, _vocabSize, _dim) +
                (ulong)LayerCount * (ulong)_dim * (ulong)_dim * 12UL +
                384UL * 1024 * 1024;

            var vramSnap = ctx.QueryVramHeadroom(_explicitVramReserveBytes);
            ulong budgetVram = vramSnap.SafeAvailableBytes > 0 ? vramSnap.SafeAvailableBytes : ctx.TotalAccessibleMemory;
            _tieredMoe = budgetVram > 0 && (totalExpertBytes + trunkOverheadBytes) > budgetVram;
        }
        else
        {
            _tieredMoe = false;
        }

        string archLabel = !string.IsNullOrWhiteSpace(weights.Gguf.Architecture) ? weights.Gguf.Architecture : weights.ArchitectureFamily.ToString();
        Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Direct3D 12 {archLabel}] Arch: '{weights.Gguf.Architecture}', Layers: {StartLayer}..{StartLayer + LayerCount - 1}, Heads: {_nHeads}/{_headsKv}, HeadDim: {_headDim}, RopeDim: {_ropeDim}, SsmState: {_ssmStateDim}, SsmHeads: {_ssmHeads}, ConvChannels: {_gdnConvChannels}, HC: {weights.HyperConnectionCount}x{weights.HyperConnectionLowRank}, PLE: {(weights.PleHashConfig != null)}, IsMoe: {weights.IsMoe}, TieredMoe: {_tieredMoe}, KV: {KvPrecision}, RamTieredQSA: {_isRamTieredQsa} (resident={_kvResidentTokens}/{_maxSeqLen})");

        _dConvState = new ID3D12Resource[LayerCount];
        _dSsmState = new ID3D12Resource[LayerCount];
        _dKeyCache = new ID3D12Resource[LayerCount];
        _dValCache = new ID3D12Resource[LayerCount];

        InitQwen4ExpFeatures(pleIoMode);
        InitPipelines();
        AllocateBuffers();
        UploadWeights();
        if (_pleProcessor == null && _qsaIndexers == null && !_isRamTieredQsa)
            _prefixCache = new D3D12PrefixSlotCache(_ctx, _maxSeqLen, _headsKv, _headDim, KvPrecision, _dKeyCache, _dValCache, _dConvState, _dSsmState);
    }

    private void InitPipelines()
    {
        // 1. GEMV Root Signature & PSOs
        var gemvParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 6), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All)
        };
        _sigGemv = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, gemvParams));
        _psoGemvQ4K = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvQ4K));
        _psoGemvQ5K = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvQ5K));
        _psoGemvQ6K = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvQ6K));
        _psoGemvQ3K = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvQ3K));
        _psoGemvQ8_0 = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvQ8_0));
        _psoGemvQ2_K = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvQ2_K));
        _psoGemvQ2_0 = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvQ2_0));
        _psoGemvGgmlQ2_0 = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvGgmlQ2_0));
        _psoGemvIQ2_XXS = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvIQ2_XXS));
        _psoGemvIQ2_XS = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvIQ2_XS));
        _psoGemvIQ2_S = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvIQ2_S));
        _psoGemvIQ3_XXS = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvIQ3_XXS));
        _psoGemvIQ4_NL = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvIQ4_NL));
        _psoGemvQ4_0 = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvQ4_0));
        _psoGemvQ5_0 = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvQ5_0));
        _psoGemvIQ4_XS = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvIQ4_XS));
        _psoGemvMXFP4 = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvMXFP4));
        _psoGemvIQ3_S = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvIQ3_S));
        _psoGemvTernary = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvTernary));
        _psoGemvBf16 = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvBf16));
        _psoGemvFp32 = _ctx.CreatePipelineState(_sigGemv, _ctx.CompileShader(D3D12Shaders.GemvFp32));

        // 2. RMSNorm
        var rmsParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 2), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigRmsNorm = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, rmsParams));
        _psoRmsNorm = _ctx.CreatePipelineState(_sigRmsNorm, _ctx.CompileShader(D3D12Shaders.RmsNorm));

        // 3. RMSNorm per Head (QK-Norm)
        var rmsHeadsParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 3), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigRmsNormHeads = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, rmsHeadsParams));
        _psoRmsNormHeads = _ctx.CreatePipelineState(_sigRmsNormHeads, _ctx.CompileShader(D3D12Shaders.Qwen3RmsNormHeads));

        // 4. SwiGLU
        var swigluParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 1), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All)
        };
        _sigSwiglu = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, swigluParams));
        _psoSwiglu = _ctx.CreatePipelineState(_sigSwiglu, _ctx.CompileShader(D3D12Shaders.SwiGLU));

        // 5. VecAdd & VecAddWeighted
        var vecAddParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 1), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigVecAdd = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, vecAddParams));
        _psoVecAdd = _ctx.CreatePipelineState(_sigVecAdd, _ctx.CompileShader(D3D12Shaders.VecAdd));

        var vecAddWeightedParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 3), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigVecAddWeighted = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, vecAddWeightedParams));
        _psoVecAddWeighted = _ctx.CreatePipelineState(_sigVecAddWeighted, _ctx.CompileShader(D3D12Shaders.VecAddWeighted));

        // 6. RoPE (Partial Rotary Position Embedding)
        var ropeParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 7), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigRope = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, ropeParams));
        _psoRope = _ctx.CreatePipelineState(_sigRope, _ctx.CompileShader(D3D12Shaders.Qwen3RoPE));

        // 7. KV Store
        var kvStoreParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 4), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
        };
        string kvShader = KvPrecision switch
        {
            KvCachePrecision.Q4_0 => D3D12Shaders.KvCacheStoreQ4_0,
            KvCachePrecision.Q8_0 => D3D12Shaders.KvCacheStoreQ8_0,
            KvCachePrecision.Fp16 => D3D12Shaders.KvCacheStoreF16,
            _ => D3D12Shaders.KvCacheStore
        };
        _sigKvStore = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, kvStoreParams));
        _psoKvStore = _ctx.CreatePipelineState(_sigKvStore, _ctx.CompileShader(kvShader));

        // 8. FlashAttention / AttentionGqa (256-wide)
        var attnParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 6), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
        };
        string attnShader = KvPrecision switch
        {
            KvCachePrecision.Q4_0 => D3D12Shaders.Qwen3AttentionQ4_0,
            KvCachePrecision.Q8_0 => D3D12Shaders.Qwen3AttentionQ8_0,
            KvCachePrecision.Fp16 => D3D12Shaders.Qwen3AttentionF16,
            _ => D3D12Shaders.Qwen3Attention
        };
        _sigFlashAttn = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, attnParams));
        _psoFlashAttn = _ctx.CreatePipelineState(_sigFlashAttn, _ctx.CompileShader(attnShader));

        // 9. SSM Conv1d Pipeline
        var sigConv1dParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 1), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All)
        };
        _sigSsmConv1d = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, sigConv1dParams));
        _psoSsmConv1d = _ctx.CreatePipelineState(_sigSsmConv1d, _ctx.CompileShader(D3D12Shaders.Qwen3SsmConv1d));

        // 10. SSM L2 Norm QK Pipeline
        var sigL2NormParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 2), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigL2NormQK = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, sigL2NormParams));
        _psoL2NormQK = _ctx.CreatePipelineState(_sigL2NormQK, _ctx.CompileShader(D3D12Shaders.Qwen3L2NormQK));

        // 11. SSM DeltaNet Update Pipeline
        var sigDeltaNetParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 4), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(4, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(5, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(6, 0), ShaderVisibility.All)
        };
        _sigDeltaNet = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, sigDeltaNetParams));
        _psoDeltaNet = _ctx.CreatePipelineState(_sigDeltaNet, _ctx.CompileShader(D3D12Shaders.Qwen3DeltaNetUpdate));

        // 12. SSM Gate SiLU Pipeline
        var sigGateSiluParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 4), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigSsmGateSilu = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, sigGateSiluParams));
        _psoSsmGateSilu = _ctx.CreatePipelineState(_sigSsmGateSilu, _ctx.CompileShader(D3D12Shaders.Qwen3SsmGateSilu));

        // 13. Q-Gate Split Pipeline (u0: q_full, u1: q_out, u2: q_gate_out)
        var sigQGateParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 2), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All)
        };
        _sigQGateSplit = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, sigQGateParams));
        _psoQGateSplit = _ctx.CreatePipelineState(_sigQGateSplit, _ctx.CompileShader(D3D12Shaders.Qwen3QGateSplit));

        // 14. Post-Attention Q-Gate Pipeline (u0: attn_out, u1: q_gate)
        var sigAttnOutGateParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 1), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigAttnOutGate = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, sigAttnOutGateParams));
        _psoAttnOutGate = _ctx.CreatePipelineState(_sigAttnOutGate, _ctx.CompileShader(D3D12Shaders.Qwen3AttnOutGate));

        // 15. Batched GEMM Root Signature: (Params b0, W t0, bias t1, x u2, residual u0, y u1)
        var gemmBatchParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 6), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All), // t0: W
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All), // t1: bias
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All), // u2: x
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All), // u0: residual
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)  // u1: y
        };

        _sigGemmBatch = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, gemmBatchParams));
        _psoGemmQ4KBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmQ4KBatch));
        _psoGemmQ6KBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmQ6KBatch));
        _psoGemmQ8_0Batch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmQ8_0Batch));
        _psoGemmFp32Batch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmFp32Batch));
        _psoGemmQ3KBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmQ3KBatch));
        _psoGemmQ5KBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmQ5KBatch));
        _psoGemmQ2_KBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmQ2_KBatch));
        _psoGemmQ2_0Batch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmQ2_0Batch));
        _psoGemmGgmlQ2_0Batch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmGgmlQ2_0Batch));
        _psoGemmIQ2_XXSBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmIQ2_XXSBatch));
        _psoGemmIQ2_XSBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmIQ2_XSBatch));
        _psoGemmIQ2_SBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmIQ2_SBatch));
        _psoGemmIQ3_XXSBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmIQ3_XXSBatch));
        _psoGemmQ4_0Batch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmQ4_0Batch));
        _psoGemmQ5_0Batch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmQ5_0Batch));
        _psoGemmIQ4_NLBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmIQ4_NLBatch));
        _psoGemmIQ4_XSBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmIQ4_XSBatch));
        _psoGemmIQ3_SBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmIQ3_SBatch));
        _psoGemmTernaryBatch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmTernaryBatch));
        _psoGemmBf16Batch = _ctx.CreatePipelineState(_sigGemmBatch, _ctx.CompileShader(D3D12Shaders.GemmBf16Batch));

        // 16. Batched RMSNorm Root Signature: (Params b0, weight t0, x u0, dst u1)
        var rmsNormBatchParams = new RootParameter[]
        {
            new RootParameter(new RootConstants(0, 0, 3), ShaderVisibility.All),
            new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigRmsNormBatch = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, rmsNormBatchParams));
        _psoRmsNormBatch = _ctx.CreatePipelineState(_sigRmsNormBatch, _ctx.CompileShader(D3D12Shaders.RmsNormBatch));

        InitQwen4ExpPipelines();
        InitRamTieredQsaPipelines();
    }

    private void AllocateBuffers()
    {
        int qDim = _nHeads * _headDim;
        int kvDim = _headsKv * _headDim;

        _dX = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));
        _dNormX = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));
        _dQ = _ctx.CreateDeviceBuffer((ulong)(qDim * sizeof(float)));
        _dQGate = _ctx.CreateDeviceBuffer((ulong)(qDim * sizeof(float)));
        _dK = _ctx.CreateDeviceBuffer((ulong)(kvDim * sizeof(float)));
        _dV = _ctx.CreateDeviceBuffer((ulong)(kvDim * sizeof(float)));
        _dQFull = _ctx.CreateDeviceBuffer((ulong)(2 * qDim * sizeof(float)));
        _dAttnOut = _ctx.CreateDeviceBuffer((ulong)(qDim * sizeof(float)));
        _dAttnProjOut = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));

        // SSM Gated DeltaNet Buffers
        _dGdnQkv = _ctx.CreateDeviceBuffer((ulong)(_gdnConvChannels * sizeof(float)));
        _dGdnConvOut = _ctx.CreateDeviceBuffer((ulong)(_gdnConvChannels * sizeof(float)));
        _dGdnZ = _ctx.CreateDeviceBuffer((ulong)(_ssmInnerSize * sizeof(float)));
        _dGdnA = _ctx.CreateDeviceBuffer((ulong)(_ssmHeads * sizeof(float)));
        _dGdnB = _ctx.CreateDeviceBuffer((ulong)(_ssmHeads * sizeof(float)));
        _dGdnY = _ctx.CreateDeviceBuffer((ulong)(_ssmInnerSize * sizeof(float)));

        // Per-layer states
        for (int l = 0; l < LayerCount; l++)
        {
            var lw = _weights.Layers[StartLayer + l];
            if (lw.IsGdn)
            {
                _dConvState[l] = _ctx.CreateDeviceBuffer((ulong)(_gdnConvChannels * 3 * sizeof(float)));
                _dSsmState[l] = _ctx.CreateDeviceBuffer((ulong)(_ssmHeads * _ssmStateDim * _ssmStateDim * sizeof(float)));
            }
            else
            {
                bool isTieredQsaLayer = _isRamTieredQsa && _qsaLayerPoolSlot[l] >= 0;
                int layerSeqCap = isTieredQsaLayer ? Math.Max(1, _kvResidentTokens) : _maxSeqLen;
                ulong kvLayerBytes = ComputeHybridKvLayerBytes(_headsKv, _headDim, layerSeqCap, KvPrecision);
                KvCacheBytesPerLayer = kvLayerBytes;
                TotalKvCacheBytes += (long)kvLayerBytes * 2L;
                _dKeyCache[l] = _ctx.CreateDeviceBuffer(kvLayerBytes);
                _dValCache[l] = _ctx.CreateDeviceBuffer(kvLayerBytes);
            }
        }

        if (_isRamTieredQsa && _qsaLayerCount > 0)
        {
            _ramTieredKvPool = new RamTieredQsaKvPool(
                _qsaLayerCount,
                _headsKv,
                _headDim,
                _maxSeqLen,
                _kvResidentTokens,
                KvPrecision);

            _qsaStageCapacity = Math.Max(1, _qsaMaxSelectionWidth);
            ulong stageBytes = (ulong)_headsKv * (ulong)_qsaStageCapacity * (ulong)_ramTieredKvPool.RowBytes;
            _dQsaStageK = _ctx.CreateDeviceBuffer(stageBytes);
            _dQsaStageV = _ctx.CreateDeviceBuffer(stageBytes);
            _uploadQsaStageK = _ctx.CreateUploadBuffer(stageBytes);
            _uploadQsaStageV = _ctx.CreateUploadBuffer(stageBytes);
            void* pStgK = null;
            void* pStgV = null;
            _uploadQsaStageK.Map(0, null, &pStgK);
            _uploadQsaStageV.Map(0, null, &pStgV);
            _pUploadQsaStageK = (byte*)pStgK;
            _pUploadQsaStageV = (byte*)pStgV;
            TotalKvStagingVramBytes = (long)stageBytes * 2L;

            _readbackQsaKvStrideTokens = 32;
            ulong rbBytes = (ulong)_headsKv * (ulong)_readbackQsaKvStrideTokens * (ulong)_ramTieredKvPool.RowBytes;
            _readbackQsaKvK = _ctx.CreateReadbackBuffer(rbBytes);
            _readbackQsaKvV = _ctx.CreateReadbackBuffer(rbBytes);
            void* pRbK = null;
            void* pRbV = null;
            _readbackQsaKvK.Map(0, null, &pRbK);
            _readbackQsaKvV.Map(0, null, &pRbV);
            _pReadbackQsaKvK = (byte*)pRbK;
            _pReadbackQsaKvV = (byte*)pRbV;
        }

        // MLP Buffers
        int mlpDim = Math.Max(1, _ffnDim);
        _dMlpNorm = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));
        _dMlpGate = _ctx.CreateDeviceBuffer((ulong)(mlpDim * sizeof(float)));
        _dMlpUp = _ctx.CreateDeviceBuffer((ulong)(mlpDim * sizeof(float)));
        _dMlpAct = _ctx.CreateDeviceBuffer((ulong)(mlpDim * sizeof(float)));
        _dMlpOut = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));

        // MoE Buffers
        if (_weights.IsMoe)
        {
            int expertFfnDim = _weights.ExpertFeedForwardLength;
            int numExperts = _weights.ExpertCount;

            _dRouterLogits = _ctx.CreateDeviceBuffer((ulong)(numExperts * sizeof(float)));
            _readbackRouterLogits = _ctx.CreateReadbackBuffer((ulong)(numExperts * sizeof(float)));
            void* pRbRouter = null;
            _readbackRouterLogits.Map(0, null, &pRbRouter);
            _pReadbackRouterLogits = (float*)pRbRouter;

            _dExpertGate = _ctx.CreateDeviceBuffer((ulong)(expertFfnDim * sizeof(float)));
            _dExpertUp = _ctx.CreateDeviceBuffer((ulong)(expertFfnDim * sizeof(float)));
            _dExpertAct = _ctx.CreateDeviceBuffer((ulong)(expertFfnDim * sizeof(float)));
            _dExpertDownOut = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));
            _dFfnOut = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));

            int shexpFfnDim = ResolveSharedExpertFfnDim(StartLayer, expertFfnDim);

            _dShexpGate = _ctx.CreateDeviceBuffer((ulong)(shexpFfnDim * sizeof(float)));
            _dShexpUp = _ctx.CreateDeviceBuffer((ulong)(shexpFfnDim * sizeof(float)));
            _dShexpAct = _ctx.CreateDeviceBuffer((ulong)(shexpFfnDim * sizeof(float)));

            if (_tieredMoe)
            {
                _readbackNormX = _ctx.CreateReadbackBuffer((ulong)(_dim * sizeof(float)));
                void* pRbNormX = null;
                _readbackNormX.Map(0, null, &pRbNormX);
                _pReadbackNormX = (float*)pRbNormX;

                _uploadExpertOut = _ctx.CreateUploadBuffer((ulong)(_dim * sizeof(float)));
                void* pUpExpOut = null;
                _uploadExpertOut.Map(0, null, &pUpExpOut);
                _pUploadExpertOut = (float*)pUpExpOut;

                _normXSums = new float[(_dim + 31) / 32];
                _expertWorkspaces = [new ExpertCpuWorkspace(expertFfnDim, _dim)];
            }
        }

        // Head and Output
        _dOutNorm = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));
        _dLogits = _ctx.CreateDeviceBuffer((ulong)(_vocabSize * sizeof(float)));

        _uploadEmbedding = _ctx.CreateUploadBuffer((ulong)(_dim * sizeof(float)));
        void* pUpload = null;
        _uploadEmbedding.Map(0, null, &pUpload);
        _pUploadEmbedding = (float*)pUpload;

        if (!IsLastStage)
        {
            _readbackActivation = _ctx.CreateReadbackBuffer((ulong)(_dim * sizeof(float)));
            void* pRbAct = null;
            _readbackActivation.Map(0, null, &pRbAct);
            _pReadbackActivation = (float*)pRbAct;
        }

        _readbackLogits = _ctx.CreateReadbackBuffer((ulong)(_vocabSize * sizeof(float)));
        void* pRbLogits = null;
        _readbackLogits.Map(0, null, &pRbLogits);
        _pReadbackLogits = (float*)pRbLogits;

        AllocateQwen4ExpBuffers();
    }

    private void UploadWeights()
    {
        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            if (l % 8 == 0 || l == LayerCount - 1)
            {
                string archLabel = !string.IsNullOrWhiteSpace(_weights.Gguf.Architecture) ? _weights.Gguf.Architecture : _weights.ArchitectureFamily.ToString();
                Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[D3D12 GPU] Uploading {archLabel} weights: layer {modelLayer + 1}/{_weights.BlockCount}...");
            }

            var lw = _weights.Layers[modelLayer];
            bool isGdn = lw.IsGdn;

            ID3D12Resource? dAttnNorm = null;
            if (lw.AttnNormWeight != null)
            {
                dAttnNorm = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));
                _ctx.CopyToDevice(dAttnNorm, (IntPtr)lw.AttnNormWeight, (ulong)(_dim * sizeof(float)));
            }

            ID3D12Resource? dQ = null;
            ID3D12Resource? dK = null;
            ID3D12Resource? dV = null;
            ID3D12Resource? dAttnOut = null;
            ID3D12Resource? dAttnQNorm = null;
            ID3D12Resource? dAttnKNorm = null;
            ID3D12Resource? dQkv = null;
            ID3D12Resource? dAttnGate = null;
            ID3D12Resource? dSsmConv1d = null;
            ID3D12Resource? dSsmAlpha = null;
            ID3D12Resource? dSsmBeta = null;
            ID3D12Resource? dSsmDtBias = null;
            ID3D12Resource? dSsmA = null;
            ID3D12Resource? dSsmNorm = null;
            ID3D12Resource? dSsmOut = null;

            if (isGdn)
            {
                // Gated DeltaNet layer
                dQkv = UploadHybridTensor(lw.QkvType, (IntPtr)lw.QkvWeight, _gdnConvChannels, _dim);
                dAttnGate = UploadHybridTensor(lw.AttnGateType, (IntPtr)lw.AttnGateWeight, _ssmInnerSize, _dim);

                if (lw.SsmConv1dWeight == null)
                {
                    throw new InvalidDataException($"Missing SsmConv1dWeight for GDN layer {modelLayer}.");
                }

                dSsmConv1d = _ctx.CreateDeviceBuffer((ulong)(_gdnConvChannels * _ssmConvKernel * sizeof(float)));
                _ctx.CopyToDevice(dSsmConv1d, (IntPtr)lw.SsmConv1dWeight, (ulong)(_gdnConvChannels * _ssmConvKernel * sizeof(float)));

                dSsmAlpha = UploadHybridTensor(lw.SsmAlphaType, (IntPtr)lw.SsmAlphaWeight, _ssmHeads, _dim);
                dSsmBeta = UploadHybridTensor(lw.SsmBetaType, (IntPtr)lw.SsmBetaWeight, _ssmHeads, _dim);

                if (lw.SsmDtBias != null)
                {
                    dSsmDtBias = _ctx.CreateDeviceBuffer((ulong)(_ssmHeads * sizeof(float)));
                    _ctx.CopyToDevice(dSsmDtBias, (IntPtr)lw.SsmDtBias, (ulong)(_ssmHeads * sizeof(float)));
                }

                if (lw.SsmAWeight != null)
                {
                    dSsmA = _ctx.CreateDeviceBuffer((ulong)(_ssmHeads * sizeof(float)));
                    _ctx.CopyToDevice(dSsmA, (IntPtr)lw.SsmAWeight, (ulong)(_ssmHeads * sizeof(float)));
                }

                if (lw.SsmNormWeight != null)
                {
                    dSsmNorm = _ctx.CreateDeviceBuffer((ulong)(_ssmStateDim * sizeof(float)));
                    _ctx.CopyToDevice(dSsmNorm, (IntPtr)lw.SsmNormWeight, (ulong)(_ssmStateDim * sizeof(float)));
                }

                dSsmOut = UploadHybridTensor(lw.SsmOutType, (IntPtr)lw.SsmOutWeight, _dim, _ssmInnerSize);
            }
            else
            {
                // Standard / QSA attention layer
                int qDim = _nHeads * _headDim;
                int kvDim = _headsKv * _headDim;
                int qTargetRows = lw.HasQGate ? 2 * qDim : qDim;

                dQ = UploadHybridTensor(lw.QType, (IntPtr)lw.QWeight, qTargetRows, _dim);
                dK = UploadHybridTensor(lw.KType, (IntPtr)lw.KWeight, kvDim, _dim);
                dV = UploadHybridTensor(lw.VType, (IntPtr)lw.VWeight, kvDim, _dim);
                dAttnOut = UploadHybridTensor(lw.AttnOutType, (IntPtr)lw.AttnOutWeight, _dim, qDim);

                if (lw.AttnQNormWeight != null)
                {
                    dAttnQNorm = _ctx.CreateDeviceBuffer((ulong)(_headDim * sizeof(float)));
                    _ctx.CopyToDevice(dAttnQNorm, (IntPtr)lw.AttnQNormWeight, (ulong)(_headDim * sizeof(float)));
                }

                if (lw.AttnKNormWeight != null)
                {
                    dAttnKNorm = _ctx.CreateDeviceBuffer((ulong)(_headDim * sizeof(float)));
                    _ctx.CopyToDevice(dAttnKNorm, (IntPtr)lw.AttnKNormWeight, (ulong)(_headDim * sizeof(float)));
                }
            }

            // Optional Multi-Stream Hyper-Connections
            ID3D12Resource? dHcAttnNorm = null, dHcAttnDown = null, dHcAttnUp = null, dHcAttnInject = null;
            ID3D12Resource? dHcFfnNorm = null, dHcFfnDown = null, dHcFfnUp = null, dHcFfnInject = null;
            if (_hasHc && lw.HasHyperConnections)
            {
                if (lw.HcAttnNormWeight != null)
                {
                    dHcAttnNorm = _ctx.CreateDeviceBuffer((ulong)(_hcDim * sizeof(float)));
                    _ctx.CopyToDevice(dHcAttnNorm, (IntPtr)lw.HcAttnNormWeight, (ulong)(_hcDim * sizeof(float)));
                }
                dHcAttnDown = UploadHybridTensor(lw.HcAttnDownType, (IntPtr)lw.HcAttnDownWeight, _hcLowRank, _hcDim);
                dHcAttnUp = UploadHybridTensor(lw.HcAttnUpType, (IntPtr)lw.HcAttnUpWeight, _hcDim, _hcLowRank);
                if (lw.HcAttnInjectWeight != null)
                {
                    dHcAttnInject = UploadHybridTensor(lw.HcAttnInjectType, (IntPtr)lw.HcAttnInjectWeight, _hcCount, _hcDim);
                }

                if (lw.HcFfnNormWeight != null)
                {
                    dHcFfnNorm = _ctx.CreateDeviceBuffer((ulong)(_hcDim * sizeof(float)));
                    _ctx.CopyToDevice(dHcFfnNorm, (IntPtr)lw.HcFfnNormWeight, (ulong)(_hcDim * sizeof(float)));
                }
                dHcFfnDown = UploadHybridTensor(lw.HcFfnDownType, (IntPtr)lw.HcFfnDownWeight, _hcLowRank, _hcDim);
                dHcFfnUp = UploadHybridTensor(lw.HcFfnUpType, (IntPtr)lw.HcFfnUpWeight, _hcDim, _hcLowRank);
                if (lw.HcFfnInjectWeight != null)
                {
                    dHcFfnInject = UploadHybridTensor(lw.HcFfnInjectType, (IntPtr)lw.HcFfnInjectWeight, _hcCount, _hcDim);
                }
            }

            // FFN
            ID3D12Resource? dFfnNorm = null;
            if (lw.FfnNormWeight != null)
            {
                dFfnNorm = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));
                _ctx.CopyToDevice(dFfnNorm, (IntPtr)lw.FfnNormWeight, (ulong)(_dim * sizeof(float)));
            }

            ID3D12Resource? dFfnGate = null;
            ID3D12Resource? dFfnUp = null;
            ID3D12Resource? dFfnDown = null;
            ID3D12Resource? dFfnGateInp = null;
            ID3D12Resource? dFfnGateInpBias = null;
            ID3D12Resource? dFfnGateExps = null;
            ID3D12Resource? dFfnUpExps = null;
            ID3D12Resource? dFfnDownExps = null;
            ID3D12Resource? dFfnGateShexp = null;
            ID3D12Resource? dFfnUpShexp = null;
            ID3D12Resource? dFfnDownShexp = null;

            GgufType gateExpsGpuType = NormalizeHybridGpuType(lw.FfnGateExpsType, _dim);
            GgufType upExpsGpuType = NormalizeHybridGpuType(lw.FfnUpExpsType, _dim);
            GgufType downExpsGpuType = NormalizeHybridGpuType(lw.FfnDownExpsType, Math.Max(2, _weights.ExpertFeedForwardLength));

            if (lw.IsMoe)
            {
                int expertFfnDim = _weights.ExpertFeedForwardLength;
                int numExperts = _weights.ExpertCount;

                dFfnGateInp = UploadHybridTensor(GgufType.F32, (IntPtr)lw.FfnGateInpWeight, numExperts, _dim);
                if (lw.FfnGateInpBias != null)
                {
                    dFfnGateInpBias = _ctx.CreateDeviceBuffer((ulong)(numExperts * sizeof(float)));
                    _ctx.CopyToDevice(dFfnGateInpBias, (IntPtr)lw.FfnGateInpBias, (ulong)(numExperts * sizeof(float)));
                }

                if (!_tieredMoe)
                {
                    if (lw.FfnGateExpsWeight == null && lw.FfnGateUpExpsWeight != null)
                    {
                        UploadSplitFusedExperts(lw, numExperts, expertFfnDim, out dFfnGateExps, out dFfnUpExps, out gateExpsGpuType, out upExpsGpuType);
                    }
                    else
                    {
                        dFfnGateExps = UploadHybridTensor(lw.FfnGateExpsType, (IntPtr)lw.FfnGateExpsWeight, numExperts * expertFfnDim, _dim);
                        dFfnUpExps = UploadHybridTensor(lw.FfnUpExpsType, (IntPtr)lw.FfnUpExpsWeight, numExperts * expertFfnDim, _dim);
                    }
                    dFfnDownExps = UploadHybridTensor(lw.FfnDownExpsType, (IntPtr)lw.FfnDownExpsWeight, numExperts * _dim, expertFfnDim);
                }

                if (lw.FfnGateShexpWeight != null)
                {
                    int shexpFfnDim = ResolveSharedExpertFfnDim(modelLayer, expertFfnDim);
                    dFfnGateShexp = UploadHybridTensor(lw.FfnGateShexpType, (IntPtr)lw.FfnGateShexpWeight, shexpFfnDim, _dim);
                    dFfnUpShexp = UploadHybridTensor(lw.FfnUpShexpType, (IntPtr)lw.FfnUpShexpWeight, shexpFfnDim, _dim);
                    dFfnDownShexp = UploadHybridTensor(lw.FfnDownShexpType, (IntPtr)lw.FfnDownShexpWeight, _dim, shexpFfnDim);
                    if (lw.FfnGateInpShexpWeight != null)
                    {
                        GetOrCreateShexpGateWeight(modelLayer, lw.FfnGateInpShexpWeight);
                    }
                }
            }
            else
            {
                dFfnGate = UploadHybridTensor(lw.FfnGateType, (IntPtr)lw.FfnGateWeight, _ffnDim, _dim);
                dFfnUp = UploadHybridTensor(lw.FfnUpType, (IntPtr)lw.FfnUpWeight, _ffnDim, _dim);
                dFfnDown = UploadHybridTensor(lw.FfnDownType, (IntPtr)lw.FfnDownWeight, _dim, _ffnDim);
            }

            _layerWeights.Add(new D3D12LayerWeights
            {
                IsGdn = isGdn,
                HasQGate = lw.HasQGate,
                AttnNormWeight = dAttnNorm!,
                QWeight = dQ ?? _ctx.DummyBuffer,
                QType = NormalizeHybridGpuType(lw.QType, _dim),
                KWeight = dK ?? _ctx.DummyBuffer,
                KType = NormalizeHybridGpuType(lw.KType, _dim),
                VWeight = dV ?? _ctx.DummyBuffer,
                VType = NormalizeHybridGpuType(lw.VType, _dim),
                AttnOutWeight = dAttnOut ?? _ctx.DummyBuffer,
                AttnOutType = NormalizeHybridGpuType(lw.AttnOutType, _nHeads * _headDim),
                AttnQNormWeight = dAttnQNorm,
                AttnKNormWeight = dAttnKNorm,
                QkvWeight = dQkv,
                QkvType = NormalizeHybridGpuType(lw.QkvType, _dim),
                AttnGateWeight = dAttnGate,
                AttnGateType = NormalizeHybridGpuType(lw.AttnGateType, _dim),
                SsmConv1dWeight = dSsmConv1d,
                SsmAlphaWeight = dSsmAlpha,
                SsmAlphaType = NormalizeHybridGpuType(lw.SsmAlphaType, _dim),
                SsmBetaWeight = dSsmBeta,
                SsmBetaType = NormalizeHybridGpuType(lw.SsmBetaType, _dim),
                SsmDtBias = dSsmDtBias,
                SsmAWeight = dSsmA,
                SsmNormWeight = dSsmNorm,
                SsmOutWeight = dSsmOut,
                SsmOutType = NormalizeHybridGpuType(lw.SsmOutType, _ssmInnerSize),
                FfnNormWeight = dFfnNorm!,
                FfnGateWeight = dFfnGate,
                FfnGateType = NormalizeHybridGpuType(lw.FfnGateType, _dim),
                FfnUpWeight = dFfnUp,
                FfnUpType = NormalizeHybridGpuType(lw.FfnUpType, _dim),
                FfnDownWeight = dFfnDown,
                FfnDownType = NormalizeHybridGpuType(lw.FfnDownType, Math.Max(2, _ffnDim)),
                IsMoe = lw.IsMoe,
                FfnGateInpWeight = dFfnGateInp,
                FfnGateInpBias = dFfnGateInpBias,
                FfnGateExpsWeight = dFfnGateExps,
                FfnUpExpsWeight = dFfnUpExps,
                FfnDownExpsWeight = dFfnDownExps,
                FfnGateExpsType = gateExpsGpuType,
                FfnUpExpsType = upExpsGpuType,
                FfnDownExpsType = downExpsGpuType,
                FfnGateShexpWeight = dFfnGateShexp,
                FfnUpShexpWeight = dFfnUpShexp,
                FfnDownShexpWeight = dFfnDownShexp,
                FfnGateShexpType = NormalizeHybridGpuType(lw.FfnGateShexpType, _dim),
                FfnUpShexpType = NormalizeHybridGpuType(lw.FfnUpShexpType, _dim),
                FfnDownShexpType = NormalizeHybridGpuType(lw.FfnDownShexpType, Math.Max(2, ResolveSharedExpertFfnDim(modelLayer, Math.Max(2, _weights.ExpertFeedForwardLength)))),
                HasHyperConnections = _hasHc && lw.HasHyperConnections,
                HcAttnNormWeight = dHcAttnNorm,
                HcAttnDownWeight = dHcAttnDown,
                HcAttnDownType = NormalizeHybridGpuType(lw.HcAttnDownType, _hcDim),
                HcAttnUpWeight = dHcAttnUp,
                HcAttnUpType = NormalizeHybridGpuType(lw.HcAttnUpType, Math.Max(2, _hcLowRank)),
                HcAttnInjectWeight = dHcAttnInject,
                HcAttnInjectType = NormalizeHybridGpuType(lw.HcAttnInjectType, _hcDim),
                HcFfnNormWeight = dHcFfnNorm,
                HcFfnDownWeight = dHcFfnDown,
                HcFfnDownType = NormalizeHybridGpuType(lw.HcFfnDownType, _hcDim),
                HcFfnUpWeight = dHcFfnUp,
                HcFfnUpType = NormalizeHybridGpuType(lw.HcFfnUpType, Math.Max(2, _hcLowRank)),
                HcFfnInjectWeight = dHcFfnInject,
                HcFfnInjectType = NormalizeHybridGpuType(lw.HcFfnInjectType, _hcDim)
            });
        }

        // LM Head (only needed on last stage)
        if (IsLastStage)
        {
            if (_weights.OutNormWeight != null)
            {
                _dOutNormWeight = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));
                _ctx.CopyToDevice(_dOutNormWeight, (IntPtr)_weights.OutNormWeight, (ulong)(_dim * sizeof(float)));
            }
            _dOutWeight = UploadHybridTensor(_weights.OutType, (IntPtr)_weights.OutWeight, _vocabSize, _dim);
        }

        UploadOutputHcWeights();
        InitHostedMoeSlotPool();
    }

    private void InitRamTieredQsaPipelines()
    {
        if (_qsaIndexers != null && KvPrecision == KvCachePrecision.Q8_0 && _sigSparseAttn != null)
        {
            _psoSparseAttn?.Dispose();
            _psoSparseAttn = _ctx.CreatePipelineState(_sigSparseAttn, _ctx.CompileShader(D3D12Shaders.Qwen3SparseAttentionQ8_0));
        }

        if (!_isRamTieredQsa || _qsaIndexers == null)
            return;

        // Tiered QSA Sparse Attention: b0(7 uints), t0(selected_ids), t1(k_stage), t2(v_stage), u0(q), u1(k_cache), u2(v_cache), u3(attn_out)
        var tieredParams = new RootParameter[]
        {
            new(new RootConstants(0, 0, 7), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
        };

        string tieredShader = KvPrecision switch
        {
            KvCachePrecision.Q4_0 => D3D12Shaders.Qwen3SparseAttentionTieredQ4_0,
            KvCachePrecision.Q8_0 => D3D12Shaders.Qwen3SparseAttentionTieredQ8_0,
            KvCachePrecision.Fp16 => D3D12Shaders.Qwen3SparseAttentionTieredF16,
            _ => D3D12Shaders.Qwen3SparseAttentionTieredFp32
        };
        _sigSparseAttnTiered = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, tieredParams));
        _psoSparseAttnTiered = _ctx.CreatePipelineState(_sigSparseAttnTiered, _ctx.CompileShader(tieredShader));
    }

    internal string GetHybridSparseAttentionShaderSource() => KvPrecision switch
    {
        KvCachePrecision.Q4_0 => D3D12Shaders.Qwen3SparseAttentionQ4_0,
        KvCachePrecision.Q8_0 => D3D12Shaders.Qwen3SparseAttentionQ8_0,
        KvCachePrecision.Fp16 => D3D12Shaders.Qwen3SparseAttentionF16,
        _ => D3D12Shaders.Qwen3SparseAttention
    };

    internal void OnRecurrentStateRestored()
    {
        _pendingQsaReadbackCount = 0;
        _pendingQsaReadbackLayer = -1;
        _pendingQsaReadbackStartPos = -1;
        _ramTieredKvPool?.InvalidateVramFromPosition(0);
    }

    internal void CommitPendingRamTieredKvReadback()
    {
        if (_pendingQsaReadbackCount <= 0 || _pendingQsaReadbackLayer < 0 || _ramTieredKvPool == null)
        {
            _pendingQsaReadbackCount = 0;
            _pendingQsaReadbackLayer = -1;
            _pendingQsaReadbackStartPos = -1;
            return;
        }

        int qsaSlot = _qsaLayerPoolSlot[_pendingQsaReadbackLayer];
        if (qsaSlot >= 0 && _pReadbackQsaKvK != null && _pReadbackQsaKvV != null)
        {
            long headStrideBytes = (long)_readbackQsaKvStrideTokens * _ramTieredKvPool.RowBytes;
            _ramTieredKvPool.StoreEncodedBatch(
                qsaSlot,
                _pendingQsaReadbackStartPos,
                _pendingQsaReadbackCount,
                _pReadbackQsaKvK,
                _pReadbackQsaKvV,
                headStrideBytes);
        }

        _pendingQsaReadbackCount = 0;
        _pendingQsaReadbackLayer = -1;
        _pendingQsaReadbackStartPos = -1;
    }

    internal void FlushPendingRamTieredKvReadback(
        ref ID3D12GraphicsCommandList cmd,
        ref bool qsaIdsInSrv,
        ref bool xWrittenInCmd,
        ref bool rWrittenInCmd)
    {
        if (_pendingQsaReadbackCount <= 0)
            return;

        _ctx.EndCommandsAndExecute();
        _ctx.Synchronize();
        CommitPendingRamTieredKvReadback();
        _ctx.BeginCommands();
        cmd = _ctx.CommandList;
        qsaIdsInSrv = false;
        xWrittenInCmd = false;
        rWrittenInCmd = false;
    }

    internal void DispatchHybridKvStoreStep(
        ref ID3D12GraphicsCommandList cmd,
        int stageLayer,
        int pos,
        ulong kSrcGpuVa,
        ulong vSrcGpuVa,
        ref bool qsaIdsInSrv,
        ref bool xWrittenInCmd,
        ref bool rWrittenInCmd)
    {
        int qsaPoolSlot = _qsaLayerPoolSlot[stageLayer];
        bool isTiered = _isRamTieredQsa && qsaPoolSlot >= 0 && _ramTieredKvPool != null;

        if (isTiered && _pendingQsaReadbackCount > 0 &&
            (_pendingQsaReadbackLayer != stageLayer ||
             _pendingQsaReadbackStartPos + _pendingQsaReadbackCount != pos ||
             _pendingQsaReadbackCount >= _readbackQsaKvStrideTokens ||
             _kvResidentTokens == 0 ||
             _pendingQsaReadbackCount >= _kvResidentTokens))
        {
            _ctx.EndCommandsAndExecute();
            _ctx.Synchronize();
            CommitPendingRamTieredKvReadback();
            _ctx.BeginCommands();
            cmd = _ctx.CommandList;
            qsaIdsInSrv = false;
            xWrittenInCmd = false;
            rWrittenInCmd = false;
        }

        int vramCap = isTiered ? Math.Max(1, _kvResidentTokens) : _maxSeqLen;
        int vramSlot = isTiered ? (_kvResidentTokens > 0 ? pos % _kvResidentTokens : 0) : pos;

        cmd.SetComputeRootSignature(_sigKvStore);
        cmd.SetPipelineState(_psoKvStore);
        uint* kvConsts = stackalloc uint[4];
        kvConsts[0] = (uint)_headsKv;
        kvConsts[1] = (uint)_headDim;
        kvConsts[2] = (uint)vramCap;
        kvConsts[3] = (uint)vramSlot;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)kvConsts, 0);
        cmd.SetComputeRootUnorderedAccessView(1, kSrcGpuVa);
        cmd.SetComputeRootUnorderedAccessView(2, vSrcGpuVa);
        cmd.SetComputeRootUnorderedAccessView(3, _dKeyCache[stageLayer].GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, _dValCache[stageLayer].GPUVirtualAddress);

        if (KvPrecision is KvCachePrecision.Q4_0 or KvCachePrecision.Q8_0)
        {
            uint nb = (uint)((_headDim + 31) / 32);
            uint numPairs = (nb + 1) / 2;
            cmd.Dispatch((uint)_headsKv * numPairs, 1, 1);
        }
        else if (KvPrecision == KvCachePrecision.Fp16)
        {
            uint totalHalf = (uint)(_headsKv * ((_headDim + 1) / 2));
            cmd.Dispatch((totalHalf + 127) / 128, 1, 1);
        }
        else
        {
            cmd.Dispatch(((uint)(_headsKv * _headDim) + 255) / 256, 1, 1);
        }

        cmd.ResourceBarrierUnorderedAccessView(_dKeyCache[stageLayer]);
        cmd.ResourceBarrierUnorderedAccessView(_dValCache[stageLayer]);

        if (isTiered && _ramTieredKvPool != null && _readbackQsaKvK != null && _readbackQsaKvV != null)
        {
            if (_kvResidentTokens > 0)
            {
                _ramTieredKvPool.MarkVramSlot(qsaPoolSlot, pos);
            }

            int rbSlot = _pendingQsaReadbackCount;
            if (rbSlot == 0)
            {
                _pendingQsaReadbackLayer = stageLayer;
                _pendingQsaReadbackStartPos = pos;
            }

            ulong rowBytes = (ulong)_ramTieredKvPool.RowBytes;
            ulong vramHeadStride = (ulong)vramCap * rowBytes;
            ulong rbHeadStride = (ulong)_readbackQsaKvStrideTokens * rowBytes;
            ulong srcSlotOff = (ulong)vramSlot * rowBytes;
            ulong dstSlotOff = (ulong)rbSlot * rowBytes;

            var dK = _dKeyCache[stageLayer];
            var dV = _dValCache[stageLayer];
            cmd.ResourceBarrierTransition(dK, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
            cmd.ResourceBarrierTransition(dV, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
            for (int h = 0; h < _headsKv; h++)
            {
                cmd.CopyBufferRegion(_readbackQsaKvK, (ulong)h * rbHeadStride + dstSlotOff, dK, (ulong)h * vramHeadStride + srcSlotOff, rowBytes);
                cmd.CopyBufferRegion(_readbackQsaKvV, (ulong)h * rbHeadStride + dstSlotOff, dV, (ulong)h * vramHeadStride + srcSlotOff, rowBytes);
            }
            cmd.ResourceBarrierTransition(dK, ResourceStates.CopySource, ResourceStates.UnorderedAccess);
            cmd.ResourceBarrierTransition(dV, ResourceStates.CopySource, ResourceStates.UnorderedAccess);

            _pendingQsaReadbackCount++;
        }
    }

    internal void DispatchHybridSparseOrFlashAttention(
        ref ID3D12GraphicsCommandList cmd,
        int stageLayer,
        int pos,
        ulong qGpuVa,
        ulong outGpuVa,
        QsaSparseAttentionIndexer? qsa,
        float* normXHostPtr,
        in QsaIndexerWeights qsaWeights,
        ref bool qsaIdsInSrv,
        ref bool xWrittenInCmd,
        ref bool rWrittenInCmd)
    {
        if (qsa == null)
        {
            DispatchHybridFlashAttentionKernel(cmd, stageLayer, pos, qGpuVa, outGpuVa);
            return;
        }

        qsa.RecordKeyAndSelect(pos, normXHostPtr, in qsaWeights, out int* selectedIds, out int kvCount);
        if (kvCount <= 0)
        {
            DispatchVecAddWeighted(cmd, _dAttnOut, _dAttnOut, 0f, _nHeads * _headDim, accumulate: 0);
            return;
        }

        int qsaPoolSlot = _qsaLayerPoolSlot[stageLayer];
        bool isTiered = _isRamTieredQsa && qsaPoolSlot >= 0 && _ramTieredKvPool != null;

        if (kvCount == pos + 1 && (!isTiered || (_kvResidentTokens > 0 && pos < _kvResidentTokens)))
        {
            DispatchHybridFlashAttentionKernel(cmd, stageLayer, pos, qGpuVa, outGpuVa);
            return;
        }

        // Prevent overwriting mapped upload buffers while a previous sparse dispatch in the same command list has not executed yet.
        if (qsaIdsInSrv)
        {
            _ctx.EndCommandsAndExecute();
            _ctx.Synchronize();
            CommitPendingRamTieredKvReadback();
            _ctx.BeginCommands();
            cmd = _ctx.CommandList;
            qsaIdsInSrv = false;
            xWrittenInCmd = false;
            rWrittenInCmd = false;
        }

        int copyCount = Math.Min(kvCount, _selectedIdsCapacity);
        if (isTiered && _ramTieredKvPool != null && _sigSparseAttnTiered != null && _psoSparseAttnTiered != null)
        {
            copyCount = Math.Min(copyCount, _qsaStageCapacity);
            _ramTieredKvPool.GatherSparseSelection(
                qsaPoolSlot,
                new ReadOnlySpan<int>(selectedIds, copyCount),
                new Span<uint>(_pUploadSelectedIds, copyCount),
                _pUploadQsaStageK,
                _pUploadQsaStageV,
                _qsaStageCapacity,
                out int spilledCount);

            ulong idsCopyBytes = (ulong)copyCount * sizeof(uint);
            cmd.ResourceBarrierTransition(_dSelectedIds!, ResourceStates.Common, ResourceStates.CopyDest);
            cmd.CopyBufferRegion(_dSelectedIds!, 0, _uploadSelectedIds!, 0, idsCopyBytes);
            cmd.ResourceBarrierTransition(_dSelectedIds!, ResourceStates.CopyDest, ResourceStates.NonPixelShaderResource);

            if (spilledCount > 0)
            {
                ulong rowBytes = (ulong)_ramTieredKvPool.RowBytes;
                ulong headStride = (ulong)_qsaStageCapacity * rowBytes;
                ulong copyHeadBytes = (ulong)spilledCount * rowBytes;

                cmd.ResourceBarrierTransition(_dQsaStageK!, ResourceStates.Common, ResourceStates.CopyDest);
                cmd.ResourceBarrierTransition(_dQsaStageV!, ResourceStates.Common, ResourceStates.CopyDest);
                for (int h = 0; h < _headsKv; h++)
                {
                    ulong off = (ulong)h * headStride;
                    cmd.CopyBufferRegion(_dQsaStageK!, off, _uploadQsaStageK!, off, copyHeadBytes);
                    cmd.CopyBufferRegion(_dQsaStageV!, off, _uploadQsaStageV!, off, copyHeadBytes);
                }
                cmd.ResourceBarrierTransition(_dQsaStageK!, ResourceStates.CopyDest, ResourceStates.NonPixelShaderResource);
                cmd.ResourceBarrierTransition(_dQsaStageV!, ResourceStates.CopyDest, ResourceStates.NonPixelShaderResource);
            }

            cmd.SetComputeRootSignature(_sigSparseAttnTiered);
            cmd.SetPipelineState(_psoSparseAttnTiered);
            uint* saConsts = stackalloc uint[7];
            saConsts[0] = (uint)_nHeads;
            saConsts[1] = (uint)_headsKv;
            saConsts[2] = (uint)_headDim;
            saConsts[3] = (uint)Math.Max(1, _kvResidentTokens);
            saConsts[4] = (uint)_qsaStageCapacity;
            saConsts[5] = (uint)copyCount;
            *(float*)&saConsts[6] = 1.0f / MathF.Sqrt(_headDim);
            cmd.SetComputeRoot32BitConstants(0, 7, (IntPtr)saConsts, 0);
            cmd.SetComputeRootShaderResourceView(1, _dSelectedIds!.GPUVirtualAddress);
            cmd.SetComputeRootShaderResourceView(2, _dQsaStageK!.GPUVirtualAddress);
            cmd.SetComputeRootShaderResourceView(3, _dQsaStageV!.GPUVirtualAddress);
            cmd.SetComputeRootUnorderedAccessView(4, qGpuVa);
            cmd.SetComputeRootUnorderedAccessView(5, _dKeyCache[stageLayer].GPUVirtualAddress);
            cmd.SetComputeRootUnorderedAccessView(6, _dValCache[stageLayer].GPUVirtualAddress);
            cmd.SetComputeRootUnorderedAccessView(7, outGpuVa);
            cmd.Dispatch((uint)_nHeads, 1, 1);
            qsaIdsInSrv = true;
            return;
        }

        for (int i = 0; i < copyCount; i++)
        {
            _pUploadSelectedIds[i] = (uint)selectedIds[i];
        }

        ulong copyBytes = (ulong)copyCount * sizeof(uint);
        cmd.ResourceBarrierTransition(_dSelectedIds!, ResourceStates.Common, ResourceStates.CopyDest);
        cmd.CopyBufferRegion(_dSelectedIds!, 0, _uploadSelectedIds!, 0, copyBytes);
        cmd.ResourceBarrierTransition(_dSelectedIds!, ResourceStates.CopyDest, ResourceStates.NonPixelShaderResource);

        cmd.SetComputeRootSignature(_sigSparseAttn!);
        cmd.SetPipelineState(_psoSparseAttn!);
        uint* stdConsts = stackalloc uint[6];
        stdConsts[0] = (uint)_nHeads;
        stdConsts[1] = (uint)_headsKv;
        stdConsts[2] = (uint)_headDim;
        stdConsts[3] = (uint)_maxSeqLen;
        stdConsts[4] = (uint)copyCount;
        *(float*)&stdConsts[5] = 1.0f / MathF.Sqrt(_headDim);
        cmd.SetComputeRoot32BitConstants(0, 6, (IntPtr)stdConsts, 0);
        cmd.SetComputeRootShaderResourceView(1, _dSelectedIds!.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, qGpuVa);
        cmd.SetComputeRootUnorderedAccessView(3, _dKeyCache[stageLayer].GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, _dValCache[stageLayer].GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(5, outGpuVa);
        cmd.Dispatch((uint)_nHeads, 1, 1);
        qsaIdsInSrv = true;
    }

    internal void DispatchHybridFlashAttentionKernel(
        ID3D12GraphicsCommandList cmd,
        int stageLayer,
        int pos,
        ulong qGpuVa,
        ulong outGpuVa)
    {
        bool isTiered = _isRamTieredQsa && _qsaLayerPoolSlot[stageLayer] >= 0;
        int strideCap = isTiered ? Math.Max(1, _kvResidentTokens) : _maxSeqLen;

        cmd.SetComputeRootSignature(_sigFlashAttn);
        cmd.SetPipelineState(_psoFlashAttn);
        uint* faConsts = stackalloc uint[6];
        faConsts[0] = (uint)_nHeads;
        faConsts[1] = (uint)_headsKv;
        faConsts[2] = (uint)_headDim;
        faConsts[3] = (uint)strideCap;
        faConsts[4] = (uint)pos;
        *(float*)&faConsts[5] = 1.0f / MathF.Sqrt(_headDim);
        cmd.SetComputeRoot32BitConstants(0, 6, (IntPtr)faConsts, 0);
        cmd.SetComputeRootUnorderedAccessView(1, qGpuVa);
        cmd.SetComputeRootUnorderedAccessView(2, _dKeyCache[stageLayer].GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, _dValCache[stageLayer].GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, outGpuVa);
        cmd.Dispatch((uint)_nHeads, 1, 1);
    }

    public int MaxGpuPrefixSlots => _prefixCache?.MaxGpuPrefixSlots ?? 0;
    public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount) => _prefixCache != null && _prefixCache.TrySaveGpuPrefixSlot(slotId, tokenCount);
    public bool TryRestoreGpuPrefixSlot(int slotId, int tokenCount) => _prefixCache != null && _prefixCache.TryRestoreGpuPrefixSlot(slotId, tokenCount);
    public void ReleaseGpuPrefixSlot(int slotId) => _prefixCache?.ReleaseGpuPrefixSlot(slotId);

    public void ResetKvCache()
    {
        if (_disposed) return;
        for (int l = 0; l < LayerCount; l++)
        {
            if (_dConvState[l] != null) _ctx.ZeroDeviceBuffer(_dConvState[l]);
            if (_dSsmState[l] != null) _ctx.ZeroDeviceBuffer(_dSsmState[l]);
            if (_dKeyCache[l] != null) _ctx.ZeroDeviceBuffer(_dKeyCache[l]);
            if (_dValCache[l] != null) _ctx.ZeroDeviceBuffer(_dValCache[l]);
        }
        _pleProcessor?.Reset();
        _ramTieredKvPool?.Reset(releaseHostPages: false);
        _pendingQsaReadbackCount = 0;
        _pendingQsaReadbackLayer = -1;
        _pendingQsaReadbackStartPos = -1;
        if (_qsaIndexers != null)
        {
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                _qsaIndexers[i]?.Reset();
            }
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _ctx.Synchronize();
            _prefixCache?.Dispose();

            foreach (var lw in _layerWeights) lw.Dispose();
            foreach (var res in _dConvState) res?.Dispose();
            foreach (var res in _dSsmState) res?.Dispose();
            foreach (var res in _dKeyCache) res?.Dispose();
            foreach (var res in _dValCache) res?.Dispose();

            _dX?.Dispose();
            _dNormX?.Dispose();
            _dQ?.Dispose();
            _dQGate?.Dispose();
            _dK?.Dispose();
            _dV?.Dispose();
            _dQFull?.Dispose();
            _dAttnOut?.Dispose();
            _dAttnProjOut?.Dispose();

            _dGdnQkv?.Dispose();
            _dGdnConvOut?.Dispose();
            _dGdnZ?.Dispose();
            _dGdnA?.Dispose();
            _dGdnB?.Dispose();
            _dGdnY?.Dispose();

            _dMlpNorm?.Dispose();
            _dMlpGate?.Dispose();
            _dMlpUp?.Dispose();
            _dMlpAct?.Dispose();
            _dMlpOut?.Dispose();

            if (_readbackRouterLogits != null)
            {
                _readbackRouterLogits.Unmap(0);
                _readbackRouterLogits.Dispose();
            }
            if (_readbackNormX != null)
            {
                _readbackNormX.Unmap(0);
                _readbackNormX.Dispose();
            }
            if (_uploadExpertOut != null)
            {
                _uploadExpertOut.Unmap(0);
                _uploadExpertOut.Dispose();
            }
            _dRouterLogits?.Dispose();
            _dExpertGate?.Dispose();
            _dExpertUp?.Dispose();
            _dExpertAct?.Dispose();
            _dExpertDownOut?.Dispose();
            _dFfnOut?.Dispose();
            _dShexpGate?.Dispose();
            _dShexpUp?.Dispose();
            _dShexpAct?.Dispose();
            _dTopKIndices?.Dispose();
            _dTopKWeights?.Dispose();
            _dShexpGateScalar?.Dispose();
            foreach (var res in _dShexpGateWeights.Values)
                res?.Dispose();
            _dShexpGateWeights.Clear();

            _dXBatch?.Dispose();
            _dNormXBatch?.Dispose();
            if (_uploadEmbeddingBatch != null)
            {
                _uploadEmbeddingBatch.Unmap(0);
                _uploadEmbeddingBatch.Dispose();
            }
            _dQBatch?.Dispose();
            _dQGateBatch?.Dispose();
            _dQFullBatch?.Dispose();
            _dKBatch?.Dispose();
            _dVBatch?.Dispose();
            _dAttnOutBatch?.Dispose();
            _dGdnQkvBatch?.Dispose();
            _dGdnConvOutBatch?.Dispose();
            _dGdnZBatch?.Dispose();
            _dGdnABatch?.Dispose();
            _dGdnBBatch?.Dispose();
            _dGdnYBatch?.Dispose();
            _dAttnProjOutBatch?.Dispose();
            _dMlpNormBatch?.Dispose();
            _dMlpGateBatch?.Dispose();
            _dMlpUpBatch?.Dispose();
            _dMlpActBatch?.Dispose();
            _dMlpOutBatch?.Dispose();
            _dRouterLogitsBatch?.Dispose();
            _dTopKIndicesBatch?.Dispose();
            _dTopKWeightsBatch?.Dispose();

            _dOutNormWeight?.Dispose();
            _dOutNorm?.Dispose();
            _dOutWeight?.Dispose();
            _dLogits?.Dispose();

            _uploadEmbedding?.Unmap(0);
            _uploadEmbedding?.Dispose();
            if (_readbackActivation != null)
            {
                _readbackActivation.Unmap(0);
                _readbackActivation.Dispose();
            }
            _readbackLogits?.Unmap(0);
            _readbackLogits?.Dispose();

            _psoRmsNorm?.Dispose();
            _sigRmsNorm?.Dispose();

            _psoRmsNormHeads?.Dispose();
            _sigRmsNormHeads?.Dispose();

            _psoGemvQ4K?.Dispose();
            _psoGemvQ5K?.Dispose();
            _psoGemvQ6K?.Dispose();
            _psoGemvQ3K?.Dispose();
            _psoGemvQ8_0?.Dispose();
            _psoGemvQ2_K?.Dispose();
            _psoGemvQ2_0?.Dispose();
            _psoGemvGgmlQ2_0?.Dispose();
            _psoGemvIQ2_XXS?.Dispose();
            _psoGemvIQ2_XS?.Dispose();
            _psoGemvIQ2_S?.Dispose();
            _psoGemvIQ3_XXS?.Dispose();
            _psoGemvIQ4_NL?.Dispose();
            _psoGemvQ4_0?.Dispose();
            _psoGemvQ5_0?.Dispose();
            _psoGemvIQ4_XS?.Dispose();
            _psoGemvMXFP4?.Dispose();
            _psoGemvIQ3_S?.Dispose();
            _psoGemvTernary?.Dispose();
            _psoGemvBf16?.Dispose();
            _psoGemvFp32?.Dispose();
            _sigGemv?.Dispose();

            _psoSwiglu?.Dispose();
            _sigSwiglu?.Dispose();

            _psoVecAdd?.Dispose();
            _sigVecAdd?.Dispose();

            _psoVecAddWeighted?.Dispose();
            _sigVecAddWeighted?.Dispose();

            _psoRope?.Dispose();
            _sigRope?.Dispose();

            _psoKvStore?.Dispose();
            _sigKvStore?.Dispose();

            _psoFlashAttn?.Dispose();
            _sigFlashAttn?.Dispose();

            _psoSsmConv1d?.Dispose();
            _sigSsmConv1d?.Dispose();

            _psoL2NormQK?.Dispose();
            _sigL2NormQK?.Dispose();

            _psoDeltaNet?.Dispose();
            _sigDeltaNet?.Dispose();

            _psoSsmGateSilu?.Dispose();
            _sigSsmGateSilu?.Dispose();

            _psoQGateSplit?.Dispose();
            _sigQGateSplit?.Dispose();

            _psoAttnOutGate?.Dispose();
            _sigAttnOutGate?.Dispose();

            _psoGemmQ4KBatch?.Dispose();
            _psoGemmQ6KBatch?.Dispose();
            _psoGemmQ8_0Batch?.Dispose();
            _psoGemmQ4_0Batch?.Dispose();
            _psoGemmQ5_0Batch?.Dispose();
            _psoGemmFp32Batch?.Dispose();
            _psoGemmQ3KBatch?.Dispose();
            _psoGemmQ5KBatch?.Dispose();
            _psoGemmQ2_KBatch?.Dispose();
            _psoGemmQ2_0Batch?.Dispose();
            _psoGemmGgmlQ2_0Batch?.Dispose();
            _psoGemmIQ2_XXSBatch?.Dispose();
            _psoGemmIQ2_XSBatch?.Dispose();
            _psoGemmIQ2_SBatch?.Dispose();
            _psoGemmIQ3_XXSBatch?.Dispose();
            _psoGemmIQ4_NLBatch?.Dispose();
            _psoGemmIQ4_XSBatch?.Dispose();
            _psoGemmIQ3_SBatch?.Dispose();
            _psoGemmTernaryBatch?.Dispose();
            _psoGemmBf16Batch?.Dispose();
            _sigGemmBatch?.Dispose();

            _psoRmsNormBatch?.Dispose();
            _sigRmsNormBatch?.Dispose();

            DisposeQwen4Exp();
            _ramTieredKvPool?.Dispose();
            _ramTieredKvPool = null;
            _dQsaStageK?.Dispose();
            _dQsaStageV?.Dispose();
            if (_uploadQsaStageK != null) { _uploadQsaStageK.Unmap(0); _uploadQsaStageK.Dispose(); }
            if (_uploadQsaStageV != null) { _uploadQsaStageV.Unmap(0); _uploadQsaStageV.Dispose(); }
            if (_readbackQsaKvK != null) { _readbackQsaKvK.Unmap(0); _readbackQsaKvK.Dispose(); }
            if (_readbackQsaKvV != null) { _readbackQsaKvV.Unmap(0); _readbackQsaKvV.Dispose(); }
            _psoSparseAttnTiered?.Dispose();
            _sigSparseAttnTiered?.Dispose();
            _ctx.Dispose();
        }
    }
}
#endif
