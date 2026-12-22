using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.Inference.Gguf;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;

namespace Glacier.Inference.Gpu;

/// <summary>
/// Vulkan 1.1 compute runner for Gemma 4 (Dense ISWA &amp; Dual MoE) on Linux/non-Windows GPUs.
/// </summary>
public sealed unsafe partial class Gemma4VulkanModel : VulkanRunnerBase, Engine.IGpuMtpDraftCapable, IGpuPrefixCacheCapable
{
    private sealed class LayerBatchRef
    {
        public int HeadDim, HeadsKv, KvSourceHeadsKv, QDim, KvDim;
        public uint HasQkNorm, HasRopeFreqs, SlidingWindow, HasDownScale;
        public float FreqBase, LayerOutputScale;
        public bool IsSharedKv, HasMoe, HasLayerOutputScale, HasPle, HasSeparateQNorm, HasSeparateKNorm;
        public bool NeedsQ8AttnIn, NeedsQ8AttnOut, NeedsQ8FfnIn, NeedsQ8FfnDown, NeedsQ8MoeUp, NeedsQ8MoeDown, NeedsQ8PleIn, NeedsQ8PleOut;
        public required VulkanCompute.GBuf AttnNorm, FfnNorm, QNorm, KNorm, QW, AttnOutW, GateW, UpW, DownW, KCache, VCache;
        public VulkanCompute.GBuf? KW, VW, AttnPostNorm, FfnPostNorm1, FfnPreNorm2, RouterScale, Router, GateUpE, GateE, UpE, DownE, DownScale, FfnPostNorm2, FfnPostNorm;
        public VulkanCompute.GBuf? PleInpGateW, PleProjW, PlePostNorm;
        public GgufType QType, KType, VType, AttnOutType, GateType, UpType, DownType, GateUpExpsType, GateExpsType, UpExpsType, DownExpsType, PleInpGateType, PleProjType;
        public uint GateUpSlice, GateSlice, UpSlice, DownSlice;

        public IntPtr AttnNormSet, QSet, KSet, VSet, PreQNormSet, PreKNormSet, GqaPrepSet, GqaDecSet, AttnOutSet, AttnPostNormSet;
        public IntPtr FfnNormSet, GateSet, UpSet, DownSet, FfnPostNorm1Set;
        public IntPtr MoePreNorm2Set, RouterScaleSet, RouterSet, GateUpExpSet, GateExpSet, UpExpSet, DownExpSet, MoeCombSet, FfnPostNorm2Set, FfnPostNormSet;
        public IntPtr PleInpGateSet, PleProjSet, PlePostNormSet;
    }

    private const int MaxVerifyBatch = 16;
    private static readonly Sampler s_greedyFallbackSampler = new(0);

    private readonly VulkanCompute.Kernel _pGeGlu, _pScale, _pGqaPrep, _pGqaDecode;
    private readonly VulkanCompute.Kernel? _pMoeGeglu, _pF32;
    private readonly int _E, _nQ, _ffnDim, _maxHeadDim, _maxQDim, _maxKvDim, _nExp, _topK, _moeF, _pleDim, _totalPleDim;
    private readonly float _eps;
    private readonly bool _hasAnyMoe, _hasAnyGateUpExps, _hasAnySplitExps, _canBatch, _hasDirectPle, _hasTokenEmbdPle, _hasF32Ple;
    private readonly GgufType _pleModelProjType, _tokEmbdPleKernelType;
    private readonly VulkanCompute.GBuf _dX, _dNorm, _dDummyNorm, _dRopeFreqs, _dEmbd, _dOutNorm, _dOutput;
    private readonly VulkanCompute.GBuf? _dQ8Q, _dQ8D, _dPleModelProj, _dPleProjNorm, _dPleTokEmbd, _dProjPleAll, _dTokPleAll, _dPleLayer, _dPleGate, _dPleOut;
    private readonly List<LayerBatchRef> _batchLayers = new();
    private readonly VulkanKvPrefixSlotCache? _prefixCache;

    private bool _batchAlloc, _verifyAlloc;
    private int _batchMax;
    private VulkanCompute.Kernel? _pGqaPrepB, _pGqaDecodeB, _pF32Mm, _pTopkB, _pMoeGroup, _pMoeCombB;
    private VulkanCompute.GBuf? _dTokIds, _bX, _bNorm, _bQ, _bK, _bV, _bQOut, _bAttnOut, _bProj, _bGate, _bUp, _bMlpOut, _bQ8Q, _bQ8D, _bVerifyLogits;
    private VulkanCompute.GBuf? _bProjPleAll, _bTokPleAll, _bPleLayer, _bPleGate, _bPleOut;
    private VulkanCompute.GBuf? _bMoeNorm, _bRouterIn, _bRouterLogits, _bIdx, _bTw, _bSortedPairs, _bSortedToks, _bGroupExpert, _bGroupStart, _bGroupCount, _bGroupMeta;
    private VulkanCompute.GBuf? _bMoeFused, _bMoeGate, _bMoeUp, _bMoeAct, _bMoeDown, _bMoeOut, _bMoeQ8Q, _bMoeQ8D;
    private IntPtr _bEmbedSet, _bEmbedScaleSet, _bCopyLastSet, _bAddProjSet, _bGegluSet, _bAddMoeSet, _bAddMlpSet, _bLayerScaleSet;
    private IntPtr _bPleModelProjSet, _bPleProjNormSet, _bPleTokEmbdSet, _bPleTokScaleSet, _bPleAddTokSet, _bPleCopySet, _bPleGegluSet, _bPleAddOutSet, _bPleProjNormInSet, _bPleGateQ8Set;
    private IntPtr _bTopkSet, _bMoeGroupSet, _bMoeGegluSet, _bMoeSplitGegluSet, _bNormQ8Set, _bAttnQ8Set, _bGateQ8Set, _bMoeNormQ8Set, _bMoeActQ8Set, _bPleXQ8Set;
    private IntPtr _bVerifyOutNormSet, _bVerifyOutSet, _bVerifySoftcapSet;
    private uint[]? _tokUpload;
    private float[]? _hostVerifyLogits;

    public bool SupportsBatchVerification => _canBatch;

    private static bool IsPleMatType(GgufType t, int k) =>
        IsKernelType(t) || (t == GgufType.F32 && (k & 3) == 0);

    private static bool IsPleEmbedType(GgufType t) =>
        IsEmbedKernelType(t) || t == GgufType.F32;

    public static bool IsSupported(ModelWeights w, out string reason)
    {
        reason = "";
        if (w.ArchitectureFamily != UniversalArchitecture.Gemma4) { reason = "not a Gemma 4 model"; return false; }

        if (w.HasDirectPle)
        {
            if (!IsPleMatType(w.PerLayerModelProjType, w.EmbeddingLength))
            {
                reason = $"tensor 'per_layer_model_proj.weight' uses unsupported weight type {w.PerLayerModelProjType} (K={w.EmbeddingLength})";
                return false;
            }
            if (w.PerLayerTokenEmbdWeight != null && !IsPleEmbedType(w.PerLayerTokenEmbdType))
            {
                reason = $"tensor 'per_layer_token_embd.weight' uses unsupported weight type {w.PerLayerTokenEmbdType}";
                return false;
            }
        }
        else if (w.EmbeddingLengthPerLayerInput > 0)
        {
            reason = "Gemma 4 model declares embedding_length_per_layer_input without per_layer_model_proj.weight";
            return false;
        }

        for (int i = 0; i < w.Layers.Length; i++)
        {
            var l = w.Layers[i];
            if (l.HeadDim > 512 || l.HeadDim <= 0) { reason = $"layer {i} unsupported head dim {l.HeadDim}"; return false; }
            if (l.HeadsKv <= 0 || w.HeadCount % l.HeadsKv != 0) { reason = $"layer {i} head count {w.HeadCount} not divisible by KV head count {l.HeadsKv}"; return false; }
            if (l.KWeight == null)
            {
                if (l.VWeight != null) { reason = $"layer {i} omits K projection but defines V projection"; return false; }
                if (l.SharedKvSourceLayerIndex < 0) { reason = $"layer {i} has shared KV without a prior matching source layer"; return false; }
            }

            (string Name, bool Present, GgufType T)[] mats =
            {
                ("attn_q", l.QWeight != null, l.QType), ("attn_k", l.KWeight != null, l.KType),
                ("attn_v", l.VWeight != null, l.VType), ("attn_output", l.AttnOutWeight != null, l.AttnOutType),
                ("ffn_gate", l.FfnGateWeight != null, l.FfnGateType), ("ffn_up", l.FfnUpWeight != null, l.FfnUpType), ("ffn_down", l.FfnDownWeight != null, l.FfnDownType),
                ("ffn_gate_exps", l.FfnGateExpsWeight != null, l.FfnGateExpsType),
                ("ffn_up_exps", l.FfnUpExpsWeight != null, l.FfnUpExpsType),
                ("ffn_gate_up_exps", l.FfnGateUpExpsWeight != null, l.FfnGateUpExpsType),
                ("ffn_down_exps", l.FfnDownExpsWeight != null, l.FfnDownExpsType),
            };
            foreach (var (name, present, t) in mats)
                if (present && !IsKernelType(t)) { reason = $"tensor '{name}' uses unsupported weight type {t}"; return false; }

            if (w.HasDirectPle && l.PleInpGateWeight != null && !IsPleMatType(l.PleInpGateType, w.EmbeddingLength))
            {
                reason = $"layer {i} tensor 'inp_gate.weight' uses unsupported weight type {l.PleInpGateType} (K={w.EmbeddingLength})";
                return false;
            }
            if (w.HasDirectPle && l.PleProjWeight != null && !IsPleMatType(l.PleProjType, w.EmbeddingLengthPerLayerInput))
            {
                reason = $"layer {i} tensor 'proj.weight' uses unsupported weight type {l.PleProjType} (K={w.EmbeddingLengthPerLayerInput})";
                return false;
            }
        }
        if (!IsEmbedKernelType(w.EmbdType)) { reason = $"token embedding uses unsupported weight type {w.EmbdType}"; return false; }
        if (!IsKernelType(w.OutType)) { reason = $"output head uses unsupported weight type {w.OutType}"; return false; }
        return true;
    }

    public Gemma4VulkanModel(ModelWeights weights, int maxSeqLen, int deviceOrdinal = 0)
        : base(weights, maxSeqLen, deviceOrdinal)
    {
        if (!IsSupported(weights, out string why))
            throw new NotSupportedException($"Gemma 4 Vulkan runner cannot execute this model: {why}.");

        try
        {
            bool hasAnyMoe = _w.IsMoe || _w.Layers.Any(l => l.FfnGateInpWeight != null);
            bool hasDirectPle = _w.HasDirectPle;
            int pleDim = hasDirectPle ? _w.EmbeddingLengthPerLayerInput : 0;
            int totalPleDim = hasDirectPle ? _w.BlockCount * pleDim : 0;
            bool hasF32Ple = hasDirectPle && (
                _w.PerLayerModelProjType == GgufType.F32 ||
                _w.Layers.Any(l => (l.PleInpGateWeight != null && l.PleInpGateType == GgufType.F32) || (l.PleProjWeight != null && l.PleProjType == GgufType.F32)));
            bool needF32MatVec = hasAnyMoe || hasF32Ple;

            LoadBaseKernels(hasAnyMoe);
            if (hasDirectPle)
                _pCopyF32 ??= _vk.LoadEmbedded("copy_f32", 2, 12, writeBindingMask: 1u << 1);
            var pGeGlu = _vk.LoadEmbedded("elementwise_geglu", 3, 4, writeBindingMask: 1u << 2);
            var pScale = _vk.LoadEmbedded("gemma4_scale", 2, 12, writeBindingMask: 1u << 1);
            var pGqaPrep = _vk.LoadEmbedded("gemma4_gqa_prep", 9, 48, writeBindingMask: (1u << 6) | (1u << 7) | (1u << 8));
            var pGqaDecode = _vk.LoadEmbedded("gemma4_gqa_decode", 4, 32, writeBindingMask: 1u << 3);

            VulkanCompute.Kernel? pF32 = needF32MatVec ? _vk.LoadEmbedded("f32_matvec", 3, 8, writeBindingMask: 1u << 2) : null;
            VulkanCompute.Kernel? pTopk = null, pMoeGeglu = null, pMoeGateUpGegluQ0 = null, pMoeComb = null;
            if (hasAnyMoe)
            {
                pTopk = _vk.LoadEmbedded("moe_topk", 3, 12, writeBindingMask: (1u << 1) | (1u << 2));
                pMoeGeglu = _vk.LoadEmbedded("gemma4_moe_geglu", 2, 8, writeBindingMask: 1u << 1);
                if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_ENABLE_FUSED_GEMMA4_MOE"), "1", StringComparison.Ordinal) &&
                    HasEmbeddedShader("gemma4_moe_gate_up_geglu_q0"))
                    pMoeGateUpGegluQ0 = _vk.LoadEmbedded("gemma4_moe_gate_up_geglu_q0", 4, 12, writeBindingMask: 1u << 2);
                pMoeComb = _vk.LoadEmbedded("gemma4_moe_combine", 5, 12, writeBindingMask: 1u << 0);
            }

            int E = _w.EmbeddingLength, nQ = _w.HeadCount, ffnDim = _w.FeedForwardLength;
            int maxHeadDim = _w.Layers.Max(l => l.HeadDim);
            int maxQDim = nQ * maxHeadDim;
            int maxKvDim = _w.Layers.Max(l => l.HeadsKv * l.HeadDim);
            float eps = _w.RmsNormEps;

            var dX = _vk.AllocDeviceOnly((long)E * 4);
            var dNorm = _vk.AllocDeviceOnly((long)E * 4);
            var dQ = _vk.AllocDeviceOnly((long)maxQDim * 4);
            var dK = _vk.AllocDeviceOnly((long)maxKvDim * 4);
            var dV = _vk.AllocDeviceOnly((long)maxKvDim * 4);
            var dQOut = _vk.AllocDeviceOnly((long)maxQDim * 4);
            var dAttnOut = _vk.AllocDeviceOnly((long)maxQDim * 4);
            var dProj = _vk.AllocDeviceOnly((long)E * 4);
            var dGate = _vk.AllocDeviceOnly((long)ffnDim * 4);
            var dUp = _vk.AllocDeviceOnly((long)ffnDim * 4);
            var dMlpOut = _vk.AllocDeviceOnly((long)E * 4);
            _dLogits = _vk.AllocDeviceOnly((long)_vocab * 4);
            var dDummyNorm = AllocDeviceZero(4);
            var dRopeFreqs = _w.RopeFreqsWeight != null ? UploadFloats(_w.RopeFreqsWeight, maxHeadDim / 2) : dDummyNorm;

            int nExp = _w.ExpertCount, topK = _w.ExpertUsedCount, moeF = _w.ExpertFeedForwardLength;
            VulkanCompute.GBuf? dMoeNorm = null, dRouterIn = null, dRouterLogits = null, dIdx = null, dTw = null;
            VulkanCompute.GBuf? dMoeFused = null, dMoeGate = null, dMoeUp = null, dMoeAct = null, dMoeDown = null, dMoeOut = null;
            if (hasAnyMoe)
            {
                dMoeNorm = _vk.AllocDeviceOnly((long)E * 4);
                dRouterIn = _vk.AllocDeviceOnly((long)E * 4);
                dRouterLogits = _vk.AllocDeviceOnly((long)nExp * 4);
                dIdx = _vk.AllocDeviceOnly((long)topK * 4);
                dTw = _vk.AllocDeviceOnly((long)topK * 4);
                if (_w.Layers.Any(l => l.FfnGateUpExpsWeight != null))
                    dMoeFused = _vk.AllocDeviceOnly((long)topK * 2 * moeF * 4);
                if (_w.Layers.Any(l => l.FfnGateExpsWeight != null))
                {
                    dMoeGate = _vk.AllocDeviceOnly((long)topK * moeF * 4);
                    dMoeUp = _vk.AllocDeviceOnly((long)topK * moeF * 4);
                }
                dMoeAct = _vk.AllocDeviceOnly((long)topK * moeF * 4);
                dMoeDown = _vk.AllocDeviceOnly((long)topK * E * 4);
                dMoeOut = _vk.AllocDeviceOnly((long)E * 4);
            }

            var dEmbd = UploadBytes(_w.EmbdWeight, GgufTypeSize(_w.EmbdType, (long)_vocab * E));
            var dOutNorm = UploadFloats(_w.OutNormWeight, E);
            var dOutput = UploadBytes(_w.OutWeight, GgufTypeSize(_w.OutType, (long)_vocab * E));
            VulkanCompute.GBuf? dQ8Q = null, dQ8D = null;
            if ((_enableVkQ8Gemv || _enableVkQ8Gemm) && _pQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct)
            {
                int maxQ8Decode = Math.Max(E, Math.Max(maxQDim, Math.Max(ffnDim, pleDim)));
                if (hasAnyMoe && moeF > 0)
                    maxQ8Decode = Math.Max(maxQ8Decode, Math.Max(1, topK) * moeF);
                (dQ8Q, dQ8D) = AllocQ8Pair(maxQ8Decode);
            }

            VulkanCompute.GBuf? dPleModelProj = null, dPleProjNorm = null, dPleTokEmbd = null;
            VulkanCompute.GBuf? dProjPleAll = null, dTokPleAll = null, dPleLayer = null, dPleGate = null, dPleOut = null;
            bool hasTokenEmbdPle = hasDirectPle && _w.PerLayerTokenEmbdWeight != null;
            GgufType tokEmbdPleKernelType = hasTokenEmbdPle ? _w.PerLayerTokenEmbdType : GgufType.F16;
            if (hasDirectPle)
            {
                dPleModelProj = UploadMatrixBytes(_w.PerLayerModelProjType, _w.PerLayerModelProjWeight, (long)totalPleDim * E);
                if (_w.PerLayerProjNormWeight != null)
                    dPleProjNorm = UploadFloats(_w.PerLayerProjNormWeight, pleDim);
                dProjPleAll = _vk.AllocDeviceOnly((long)totalPleDim * 4);
                dPleLayer = _vk.AllocDeviceOnly((long)pleDim * 4);
                dPleGate = _vk.AllocDeviceOnly((long)pleDim * 4);
                dPleOut = _vk.AllocDeviceOnly((long)E * 4);

                if (hasTokenEmbdPle)
                {
                    if (_w.PerLayerTokenEmbdType == GgufType.F32)
                    {
                        (dPleTokEmbd, tokEmbdPleKernelType) = UploadF32TableForEmbedKernel((float*)_w.PerLayerTokenEmbdWeight, (long)_vocab * totalPleDim);
                    }
                    else
                    {
                        dPleTokEmbd = UploadBytes(_w.PerLayerTokenEmbdWeight!, GgufTypeSize(_w.PerLayerTokenEmbdType, (long)_vocab * totalPleDim));
                    }
                    dTokPleAll = _vk.AllocDeviceOnly((long)totalPleDim * 4);
                }
            }

            _pGeGlu = pGeGlu; _pScale = pScale; _pGqaPrep = pGqaPrep; _pGqaDecode = pGqaDecode; _pMoeGeglu = pMoeGeglu; _pF32 = pF32;
            _E = E; _nQ = nQ; _ffnDim = ffnDim; _maxHeadDim = maxHeadDim; _maxQDim = maxQDim; _maxKvDim = maxKvDim;
            _eps = eps; _nExp = nExp; _topK = topK; _moeF = moeF; _hasAnyMoe = hasAnyMoe;
            _pleDim = pleDim; _totalPleDim = totalPleDim; _hasDirectPle = hasDirectPle; _hasTokenEmbdPle = hasTokenEmbdPle; _hasF32Ple = hasF32Ple;
            _pleModelProjType = hasDirectPle ? _w.PerLayerModelProjType : GgufType.F32;
            _tokEmbdPleKernelType = tokEmbdPleKernelType;
            _hasAnyGateUpExps = dMoeFused != null; _hasAnySplitExps = dMoeGate != null;
            _dX = dX; _dNorm = dNorm; _dDummyNorm = dDummyNorm; _dRopeFreqs = dRopeFreqs; _dEmbd = dEmbd;
            _dOutNorm = dOutNorm; _dOutput = dOutput; _dQ8Q = dQ8Q; _dQ8D = dQ8D;
            _dPleModelProj = dPleModelProj; _dPleProjNorm = dPleProjNorm; _dPleTokEmbd = dPleTokEmbd;
            _dProjPleAll = dProjPleAll; _dTokPleAll = dTokPleAll; _dPleLayer = dPleLayer; _dPleGate = dPleGate; _dPleOut = dPleOut;
            _canBatch = _w.BlockCount > 0 && HasEmbeddedShader("gemma4_gqa_prep_batch") &&
                        HasEmbeddedShader("gemma4_gqa_decode_batch") && HasEmbeddedShader($"embed_batch_q{QIdx(_w.EmbdType)}") &&
                        (!hasF32Ple || HasEmbeddedShader("f32_matmat")) &&
                        (!hasTokenEmbdPle || HasEmbeddedShader($"embed_batch_q{QIdx(tokEmbdPleKernelType)}"));

            _embedOps.Add(new Op { K = _pEmbed[QIdx(_w.EmbdType)], Set = _vk.MakeSet(_pEmbed[QIdx(_w.EmbdType)], dEmbd, dX), Push = [(uint)E, 0u], Gx = (uint)((E + 255) / 256), Patch = Patch.Token });
            _embedOps.Add(new Op { K = pScale, Set = _vk.MakeSet(pScale, dX, dX), Push = [(uint)E, 0u, FBits(MathF.Sqrt(E))], Gx = (uint)((E + 255) / 256) });

            float invSqrtE = 1.0f / MathF.Sqrt(E);
            if (hasDirectPle)
            {
                AddPleLinear(_embedOps, _pleModelProjType, dPleModelProj!, dX, dProjPleAll!, E, totalPleDim, dQ8Q, dQ8D);
                _embedOps.Add(new Op { K = pScale, Set = _vk.MakeSet(pScale, dProjPleAll!, dProjPleAll!), Push = [(uint)totalPleDim, 0u, FBits(invSqrtE)], Gx = (uint)((totalPleDim + 255) / 256) });
                if (dPleProjNorm != null)
                {
                    _embedOps.Add(new Op { K = _pRmsNorm, Set = _vk.MakeSet(_pRmsNorm, dProjPleAll!, dPleProjNorm, dProjPleAll!), Push = [(uint)pleDim, (uint)_w.BlockCount, FBits(eps)], Gx = (uint)_w.BlockCount });
                }
                if (hasTokenEmbdPle)
                {
                    _embedOps.Add(new Op { K = _pEmbed[QIdx(tokEmbdPleKernelType)], Set = _vk.MakeSet(_pEmbed[QIdx(tokEmbdPleKernelType)], dPleTokEmbd!, dTokPleAll!), Push = [(uint)totalPleDim, 0u], Gx = (uint)((totalPleDim + 255) / 256), Patch = Patch.Token });
                    _embedOps.Add(new Op { K = pScale, Set = _vk.MakeSet(pScale, dTokPleAll!, dTokPleAll!), Push = [(uint)totalPleDim, 0u, FBits(MathF.Sqrt(pleDim))], Gx = (uint)((totalPleDim + 255) / 256) });
                    AddVec(_embedOps, _pAdd, dProjPleAll!, dTokPleAll!, dProjPleAll!, totalPleDim);
                    _embedOps.Add(new Op { K = pScale, Set = _vk.MakeSet(pScale, dProjPleAll!, dProjPleAll!), Push = [(uint)totalPleDim, 0u, FBits(1.0f / MathF.Sqrt(2.0f))], Gx = (uint)((totalPleDim + 255) / 256) });
                }
            }

            float[] routerScaleBuf = new float[E];

            for (int i = 0; i < _w.BlockCount; i++)
            {
                var l = _w.Layers[i];
                int hd = l.HeadDim;
                int nKv = l.HeadsKv;
                int qDim = nQ * hd;
                int kvDim = nKv * hd;
                bool isSharedKv = l.KWeight == null && l.VWeight == null;
                LayerBatchRef? kvSourceBl = isSharedKv ? _batchLayers[l.SharedKvSourceLayerIndex] : null;
                int kvSourceHeadsKv = kvSourceBl != null ? kvSourceBl.HeadsKv : nKv;
                long kvBytes = (long)nKv * _maxSeqLen * hd * 4;

                var dAttnNorm = UploadFloats(l.AttnNormWeight, E);
                var dFfnNorm = UploadFloats(l.FfnNormWeight, E);
                var dQNorm = l.AttnQNormWeight != null ? UploadFloats(l.AttnQNormWeight, hd) : dDummyNorm;
                var dKNorm = l.AttnKNormWeight != null ? UploadFloats(l.AttnKNormWeight, hd) : dDummyNorm;
                var dQW = UploadBytes(l.QWeight, GgufTypeSize(l.QType, (long)qDim * E));
                var dKW = isSharedKv ? null : UploadBytes(l.KWeight, GgufTypeSize(l.KType, (long)kvDim * E));
                var dAttnOutW = UploadBytes(l.AttnOutWeight, GgufTypeSize(l.AttnOutType, (long)E * qDim));
                var dGateW = UploadBytes(l.FfnGateWeight, GgufTypeSize(l.FfnGateType, (long)ffnDim * E));
                var dUpW = UploadBytes(l.FfnUpWeight, GgufTypeSize(l.FfnUpType, (long)ffnDim * E));
                var dDownW = UploadBytes(l.FfnDownWeight, GgufTypeSize(l.FfnDownType, (long)E * ffnDim));
                var kCache = kvSourceBl != null ? kvSourceBl.KCache : _vk.AllocDeviceOnly(kvBytes);
                var vCache = kvSourceBl != null ? kvSourceBl.VCache : _vk.AllocDeviceOnly(kvBytes);

                var bl = new LayerBatchRef
                {
                    HeadDim = hd, HeadsKv = nKv, KvSourceHeadsKv = kvSourceHeadsKv, QDim = qDim, KvDim = kvDim,
                    IsSharedKv = isSharedKv,
                    AttnNorm = dAttnNorm, FfnNorm = dFfnNorm, QNorm = dQNorm, KNorm = dKNorm,
                    QW = dQW, KW = dKW, AttnOutW = dAttnOutW, GateW = dGateW, UpW = dUpW, DownW = dDownW,
                    KCache = kCache, VCache = vCache,
                    QType = l.QType, KType = l.KType, VType = l.VType, AttnOutType = l.AttnOutType,
                    GateType = l.FfnGateType, UpType = l.FfnUpType, DownType = l.FfnDownType,
                };

                AddRmsNorm(_layerOps, dX, dAttnNorm, dNorm, E, eps);
                if (CanUseQ8Gemv(l.QType, E) || (!isSharedKv && (CanUseQ8Gemv(l.KType, E) || (l.VWeight != null && CanUseQ8Gemv(l.VType, E)))))
                    AddQuantQ8(_layerOps, dNorm, dQ8Q!, dQ8D!, E);
                AddQmv(_layerOps, l.QType, dQW, dNorm, dQ, E, qDim, dQ8Q, dQ8D);

                var kInputBuf = dDummyNorm;
                var vInputBuf = dDummyNorm;
                if (!isSharedKv)
                {
                    AddQmv(_layerOps, l.KType, dKW!, dNorm, dK, E, kvDim, dQ8Q, dQ8D);
                    kInputBuf = dK;
                    vInputBuf = dK;
                    if (l.VWeight != null)
                    {
                        var dVW = UploadBytes(l.VWeight, GgufTypeSize(l.VType, (long)kvDim * E));
                        bl.VW = dVW;
                        AddQmv(_layerOps, l.VType, dVW, dNorm, dV, E, kvDim, dQ8Q, dQ8D);
                        vInputBuf = dV;
                    }
                }

                bool bothQkNorm = l.AttnQNormWeight != null && l.AttnKNormWeight != null;
                bool hasQNorm = l.AttnQNormWeight != null;
                bool hasKNorm = !isSharedKv && l.AttnKNormWeight != null;
                uint hasQkNorm = isSharedKv
                    ? (hasQNorm ? 1u : 0u)
                    : (bothQkNorm ? 1u : 0u);
                bool hasSeparateQNorm = !isSharedKv && !bothQkNorm && hasQNorm;
                bool hasSeparateKNorm = !isSharedKv && !bothQkNorm && hasKNorm;
                uint hasRopeFreqs = (!l.IsSwa && _w.RopeFreqsWeight != null) ? 1u : 0u;
                float freqBase = l.IsSwa && _w.RopeFreqBaseSwa > 0 ? _w.RopeFreqBaseSwa : _w.RopeFreqBase;
                bl.HasQkNorm = hasQkNorm;
                bl.HasSeparateQNorm = hasSeparateQNorm;
                bl.HasSeparateKNorm = hasSeparateKNorm;
                bl.HasRopeFreqs = hasRopeFreqs;
                bl.FreqBase = freqBase;
                if (hasSeparateQNorm)
                    _layerOps.Add(new Op { K = _pRmsNorm, Set = _vk.MakeSet(_pRmsNorm, dQ, dQNorm, dQ), Push = [(uint)hd, (uint)nQ, FBits(eps)], Gx = (uint)nQ });
                if (hasSeparateKNorm)
                    _layerOps.Add(new Op { K = _pRmsNorm, Set = _vk.MakeSet(_pRmsNorm, dK, dKNorm, dK), Push = [(uint)hd, (uint)nKv, FBits(eps)], Gx = (uint)nKv });
                _layerOps.Add(new Op
                {
                    K = pGqaPrep,
                    Set = _vk.MakeSet(pGqaPrep, dQ, kInputBuf, vInputBuf, dQNorm, dKNorm, dRopeFreqs, dQOut, kCache, vCache),
                    Push = [0u, (uint)nQ, (uint)kvSourceHeadsKv, (uint)_maxSeqLen, (uint)hd, (uint)hd, hasQkNorm, 1u, hasRopeFreqs, FBits(eps), FBits(freqBase), 0u],
                    Gx = isSharedKv ? (uint)nQ : (uint)(nQ + 2 * nKv),
                    Patch = Patch.Pos,
                });
                uint slidingWindow = (uint)(l.IsSwa && _w.SlidingWindow > 0 ? _w.SlidingWindow : 0);
                bl.SlidingWindow = slidingWindow;
                _layerOps.Add(new Op
                {
                    K = pGqaDecode,
                    Set = _vk.MakeSet(pGqaDecode, dQOut, kCache, vCache, dAttnOut),
                    Push = [0u, (uint)nQ, (uint)kvSourceHeadsKv, (uint)_maxSeqLen, (uint)hd, slidingWindow, FBits(1.0f), FBits(_w.AttnLogitSoftcapping)],
                    Gx = (uint)nQ,
                    Patch = Patch.KvLen,
                });

                if (CanUseQ8Gemv(l.AttnOutType, qDim)) AddQuantQ8(_layerOps, dAttnOut, dQ8Q!, dQ8D!, qDim);
                AddQmv(_layerOps, l.AttnOutType, dAttnOutW, dAttnOut, dProj, qDim, E, dQ8Q, dQ8D);
                if (l.AttnPostNormWeight != null)
                {
                    var dAttnPostNorm = UploadFloats(l.AttnPostNormWeight, E);
                    bl.AttnPostNorm = dAttnPostNorm;
                    AddRmsNorm(_layerOps, dProj, dAttnPostNorm, dProj, E, eps);
                }
                AddVec(_layerOps, _pAdd, dX, dProj, dX, E);

                // Shared MLP
                AddRmsNorm(_layerOps, dX, dFfnNorm, dNorm, E, eps);
                if (CanUseQ8Gemv(l.FfnGateType, E) || CanUseQ8Gemv(l.FfnUpType, E))
                    AddQuantQ8(_layerOps, dNorm, dQ8Q!, dQ8D!, E);
                AddQmv(_layerOps, l.FfnGateType, dGateW, dNorm, dGate, E, ffnDim, dQ8Q, dQ8D);
                AddQmv(_layerOps, l.FfnUpType, dUpW, dNorm, dUp, E, ffnDim, dQ8Q, dQ8D);
                AddVec(_layerOps, pGeGlu, dGate, dUp, dGate, ffnDim);
                if (CanUseQ8Gemv(l.FfnDownType, ffnDim)) AddQuantQ8(_layerOps, dGate, dQ8Q!, dQ8D!, ffnDim);
                AddQmv(_layerOps, l.FfnDownType, dDownW, dGate, dMlpOut, ffnDim, E, dQ8Q, dQ8D);
                if (l.FfnPostNorm1Weight != null)
                {
                    var dFfnPostNorm1 = UploadFloats(l.FfnPostNorm1Weight, E);
                    bl.FfnPostNorm1 = dFfnPostNorm1;
                    AddRmsNorm(_layerOps, dMlpOut, dFfnPostNorm1, dMlpOut, E, eps);
                }

                if (l.FfnGateInpWeight != null && nExp > 0)
                {
                    bl.HasMoe = true;
                    var dFfnPreNorm2 = l.FfnPreNorm2Weight != null ? UploadFloats(l.FfnPreNorm2Weight, E) : dFfnNorm;
                    bl.FfnPreNorm2 = dFfnPreNorm2;
                    AddRmsNorm(_layerOps, dX, dFfnPreNorm2, dMoeNorm!, E, eps);

                    for (int j = 0; j < E; j++)
                        routerScaleBuf[j] = (l.FfnGateInpScaleWeight != null ? l.FfnGateInpScaleWeight[j] : 1.0f) * invSqrtE;
                    VulkanCompute.GBuf dRouterScale;
                    fixed (float* pRs = routerScaleBuf) dRouterScale = UploadFloats(pRs, E);
                    bl.RouterScale = dRouterScale;
                    AddRmsNorm(_layerOps, dX, dRouterScale, dRouterIn!, E, eps);

                    var dRouter = UploadFloats(l.FfnGateInpWeight, nExp * E);
                    bl.Router = dRouter;
                    _layerOps.Add(new Op { K = pF32!, Set = _vk.MakeSet(pF32!, dRouter, dRouterIn!, dRouterLogits!), Push = [(uint)E, (uint)nExp], Gx = (uint)((nExp + 3) / 4) });
                    _layerOps.Add(new Op { K = pTopk!, Set = _vk.MakeSet(pTopk!, dRouterLogits!, dIdx!, dTw!), Push = [(uint)nExp, (uint)topK, 1u], Gx = 1 });

                    if (l.FfnGateUpExpsWeight != null)
                    {
                        long gateUpSlice = GgufTypeSize(l.FfnGateUpExpsType, (long)(2 * moeF) * E);
                        var dGateUpE = UploadBytes(l.FfnGateUpExpsWeight, gateUpSlice * nExp);
                        bl.GateUpE = dGateUpE; bl.GateUpSlice = (uint)gateUpSlice; bl.GateUpExpsType = l.FfnGateUpExpsType;
                        if (dQ8Q != null && CanUseMoeQ8(l.FfnGateUpExpsType, E))
                        {
                            AddQuantQ8(_layerOps, dMoeNorm!, dQ8Q, dQ8D!, E);
                            AddMoeMv(_layerOps, l.FfnGateUpExpsType, dGateUpE, dIdx!, dMoeNorm!, dMoeFused!, E, 2 * moeF, gateUpSlice, 0, topK, dQ8Q, dQ8D);
                            _layerOps.Add(new Op { K = pMoeGeglu!, Set = _vk.MakeSet(pMoeGeglu!, dMoeFused!, dMoeAct!), Push = [(uint)moeF, (uint)topK], Gx = (uint)((topK * moeF + 255) / 256) });
                        }
                        else if (l.FfnGateUpExpsType == GgufType.Q4_K && pMoeGateUpGegluQ0 != null)
                        {
                            _layerOps.Add(new Op { K = pMoeGateUpGegluQ0, Set = _vk.MakeSet(pMoeGateUpGegluQ0, dGateUpE, dMoeNorm!, dMoeAct!, dIdx!), Push = [(uint)E, (uint)moeF, (uint)gateUpSlice], Gx = (uint)((moeF + 3) / 4), Gy = (uint)topK });
                        }
                        else
                        {
                            AddMoeMv(_layerOps, l.FfnGateUpExpsType, dGateUpE, dIdx!, dMoeNorm!, dMoeFused!, E, 2 * moeF, gateUpSlice, 0, topK);
                            _layerOps.Add(new Op { K = pMoeGeglu!, Set = _vk.MakeSet(pMoeGeglu!, dMoeFused!, dMoeAct!), Push = [(uint)moeF, (uint)topK], Gx = (uint)((topK * moeF + 255) / 256) });
                        }
                    }
                    else
                    {
                        long gateSlice = GgufTypeSize(l.FfnGateExpsType, (long)moeF * E);
                        long upSlice = GgufTypeSize(l.FfnUpExpsType, (long)moeF * E);
                        var dGateE = UploadBytes(l.FfnGateExpsWeight, gateSlice * nExp);
                        var dUpE = UploadBytes(l.FfnUpExpsWeight, upSlice * nExp);
                        bl.GateE = dGateE; bl.GateSlice = (uint)gateSlice; bl.GateExpsType = l.FfnGateExpsType;
                        bl.UpE = dUpE; bl.UpSlice = (uint)upSlice; bl.UpExpsType = l.FfnUpExpsType;
                        bool canMoeGuQ8 = dQ8Q != null && (CanUseMoeQ8(l.FfnGateExpsType, E) || CanUseMoeQ8(l.FfnUpExpsType, E));
                        if (canMoeGuQ8) AddQuantQ8(_layerOps, dMoeNorm!, dQ8Q!, dQ8D!, E);
                        AddMoeMv(_layerOps, l.FfnGateExpsType, dGateE, dIdx!, dMoeNorm!, dMoeGate!, E, moeF, gateSlice, 0, topK, canMoeGuQ8 ? dQ8Q : null, canMoeGuQ8 ? dQ8D : null);
                        AddMoeMv(_layerOps, l.FfnUpExpsType, dUpE, dIdx!, dMoeNorm!, dMoeUp!, E, moeF, upSlice, 0, topK, canMoeGuQ8 ? dQ8Q : null, canMoeGuQ8 ? dQ8D : null);
                        AddVec(_layerOps, pGeGlu, dMoeGate!, dMoeUp!, dMoeAct!, topK * moeF);
                    }

                    long downSlice = GgufTypeSize(l.FfnDownExpsType, (long)E * moeF);
                    var dDownE = UploadBytes(l.FfnDownExpsWeight, downSlice * nExp);
                    bl.DownE = dDownE; bl.DownSlice = (uint)downSlice; bl.DownExpsType = l.FfnDownExpsType;
                    bool canMoeDownQ8 = dQ8Q != null && CanUseMoeQ8(l.FfnDownExpsType, moeF) && (moeF & 31) == 0;
                    if (canMoeDownQ8) AddQuantQ8(_layerOps, dMoeAct!, dQ8Q!, dQ8D!, topK * moeF);
                    AddMoeMv(_layerOps, l.FfnDownExpsType, dDownE, dIdx!, dMoeAct!, dMoeDown!, moeF, E, downSlice, moeF, topK, canMoeDownQ8 ? dQ8Q : null, canMoeDownQ8 ? dQ8D : null);

                    uint hasDownScale = l.FfnDownExpsScaleWeight != null ? 1u : 0u;
                    var dDownScale = l.FfnDownExpsScaleWeight != null ? UploadFloats(l.FfnDownExpsScaleWeight, nExp) : dDummyNorm;
                    bl.HasDownScale = hasDownScale; bl.DownScale = dDownScale;
                    _layerOps.Add(new Op { K = pMoeComb!, Set = _vk.MakeSet(pMoeComb!, dMoeOut!, dMoeDown!, dTw!, dIdx!, dDownScale), Push = [(uint)E, (uint)topK, hasDownScale], Gx = (uint)((E + 255) / 256) });

                    if (l.FfnPostNorm2Weight != null)
                    {
                        var dFfnPostNorm2 = UploadFloats(l.FfnPostNorm2Weight, E);
                        bl.FfnPostNorm2 = dFfnPostNorm2;
                        AddRmsNorm(_layerOps, dMoeOut!, dFfnPostNorm2, dMoeOut!, E, eps);
                    }
                    AddVec(_layerOps, _pAdd, dMlpOut, dMoeOut!, dMlpOut, E);
                }

                if (l.FfnPostNormWeight != null)
                {
                    var dFfnPostNorm = UploadFloats(l.FfnPostNormWeight, E);
                    bl.FfnPostNorm = dFfnPostNorm;
                    AddRmsNorm(_layerOps, dMlpOut, dFfnPostNorm, dMlpOut, E, eps);
                }
                AddVec(_layerOps, _pAdd, dX, dMlpOut, dX, E);

                if (hasDirectPle && l.PleInpGateWeight != null && l.PleProjWeight != null)
                {
                    bl.HasPle = true;
                    bl.PleInpGateType = l.PleInpGateType;
                    bl.PleProjType = l.PleProjType;
                    var dPleInpGateW = UploadMatrixBytes(l.PleInpGateType, l.PleInpGateWeight, (long)pleDim * E);
                    var dPleProjW = UploadMatrixBytes(l.PleProjType, l.PleProjWeight, (long)E * pleDim);
                    bl.PleInpGateW = dPleInpGateW;
                    bl.PleProjW = dPleProjW;
                    if (l.PlePostNormWeight != null)
                        bl.PlePostNorm = UploadFloats(l.PlePostNormWeight, E);

                    _layerOps.Add(new Op { K = _pCopyF32!, Set = _vk.MakeSet(_pCopyF32!, dProjPleAll!, dPleLayer!), Push = [(uint)pleDim, (uint)(i * pleDim), 0u], Gx = (uint)((pleDim + 255) / 256) });
                    AddPleLinear(_layerOps, l.PleInpGateType, dPleInpGateW, dX, dPleGate!, E, pleDim, dQ8Q, dQ8D);
                    AddVec(_layerOps, pGeGlu, dPleGate!, dPleLayer!, dPleGate!, pleDim);
                    AddPleLinear(_layerOps, l.PleProjType, dPleProjW, dPleGate!, dPleOut!, pleDim, E, dQ8Q, dQ8D);
                    if (bl.PlePostNorm != null)
                        AddRmsNorm(_layerOps, dPleOut!, bl.PlePostNorm, dPleOut!, E, eps);
                    AddVec(_layerOps, _pAdd, dX, dPleOut!, dX, E);
                }

                if (l.LayerOutputScaleWeight != null)
                {
                    bl.HasLayerOutputScale = true;
                    bl.LayerOutputScale = l.LayerOutputScaleWeight[0];
                    _layerOps.Add(new Op { K = pScale, Set = _vk.MakeSet(pScale, dX, dX), Push = [(uint)E, 0u, FBits(l.LayerOutputScaleWeight[0])], Gx = (uint)((E + 255) / 256) });
                }
                _batchLayers.Add(bl);
            }

            AddRmsNorm(_finalOps, dX, dOutNorm, dNorm, E, eps);
            if (CanUseQ8Gemv(_w.OutType, E)) AddQuantQ8(_finalOps, dNorm, dQ8Q!, dQ8D!, E);
            AddQmv(_finalOps, _w.OutType, dOutput, dNorm, _dLogits, E, _vocab, dQ8Q, dQ8D);
            if (_w.FinalLogitSoftcapping > 0)
                _finalOps.Add(new Op { K = pScale, Set = _vk.MakeSet(pScale, _dLogits, _dLogits), Push = [(uint)_vocab, 1u, FBits(_w.FinalLogitSoftcapping)], Gx = (uint)((_vocab + 255) / 256) });
            var kvDescs = new List<VulkanKvPrefixSlotCache.LayerKvDesc>(_batchLayers.Count);
            for (int i = 0; i < _batchLayers.Count; i++)
            {
                var bl = _batchLayers[i];
                if (!bl.IsSharedKv)
                    kvDescs.Add(new VulkanKvPrefixSlotCache.LayerKvDesc(bl.KCache, bl.VCache, bl.HeadsKv, (long)bl.HeadDim * 4L));
            }
            _prefixCache = new VulkanKvPrefixSlotCache(_vk, _maxSeqLen, kvDescs.ToArray());
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private bool EnsureBatchResources()
    {
        if (_batchAlloc) return _pGqaPrepB != null;
        _batchAlloc = true;
        if (_batchLayers.Count == 0 || !HasEmbeddedShader("gemma4_gqa_prep_batch") || !HasEmbeddedShader("gemma4_gqa_decode_batch"))
            return false;

        LoadBatchKernels(_hasAnyMoe);
        if (_pEmbedBatch[QIdx(_w.EmbdType)] == null)
            return false;
        if (_hasDirectPle)
        {
            if (_pleModelProjType != GgufType.F32 && _pQmm[QIdx(_pleModelProjType)] == null)
                return false;
            if (_hasTokenEmbdPle && _pEmbedBatch[QIdx(_tokEmbdPleKernelType)] == null)
                return false;
        }
        if ((_hasAnyMoe || _hasF32Ple) && !HasEmbeddedShader("f32_matmat"))
            return false;
        if (_hasAnyMoe && (_nExp > 1024 || !HasEmbeddedShader("moe_topk_batch") ||
            !HasEmbeddedShader("moe_group_tokens") || !HasEmbeddedShader("gemma4_moe_combine_batch")))
            return false;

        foreach (var m in _batchLayers)
        {
            if (_pQmm[QIdx(m.QType)] == null || (!m.IsSharedKv && _pQmm[QIdx(m.KType)] == null) ||
                (m.VW != null && _pQmm[QIdx(m.VType)] == null) ||
                _pQmm[QIdx(m.AttnOutType)] == null || _pQmm[QIdx(m.GateType)] == null ||
                _pQmm[QIdx(m.UpType)] == null || _pQmm[QIdx(m.DownType)] == null)
                return false;
            if (m.HasPle)
            {
                if (m.PleInpGateType != GgufType.F32 && _pQmm[QIdx(m.PleInpGateType)] == null) return false;
                if (m.PleProjType != GgufType.F32 && _pQmm[QIdx(m.PleProjType)] == null) return false;
            }
            if (m.HasMoe)
            {
                if (m.GateUpE != null && _pQmmMoe[QIdx(m.GateUpExpsType)] == null) return false;
                if (m.GateE != null && (_pQmmMoe[QIdx(m.GateExpsType)] == null || _pQmmMoe[QIdx(m.UpExpsType)] == null)) return false;
                if (_pQmmMoe[QIdx(m.DownExpsType)] == null) return false;
            }
        }

        _batchMax = _hasAnyMoe ? Math.Clamp(2048 / Math.Max(1, _topK), 1, 128) : 128;
        _pGqaPrepB = _vk.LoadEmbedded("gemma4_gqa_prep_batch", 9, 48, writeBindingMask: (1u << 6) | (1u << 7) | (1u << 8));
        _pGqaDecodeB = _vk.LoadEmbedded("gemma4_gqa_decode_batch", 4, 36, writeBindingMask: 1u << 3);

        _dTokIds = _vk.Alloc(_batchMax * 4L);
        _bX = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
        _bNorm = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
        _bQ = _vk.AllocDeviceOnly((long)_batchMax * _maxQDim * 4);
        _bK = _vk.AllocDeviceOnly((long)_batchMax * _maxKvDim * 4);
        _bV = _vk.AllocDeviceOnly((long)_batchMax * _maxKvDim * 4);
        _bQOut = _vk.AllocDeviceOnly((long)_batchMax * _maxQDim * 4);
        _bAttnOut = _vk.AllocDeviceOnly((long)_batchMax * _maxQDim * 4);
        _bProj = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
        _bGate = _vk.AllocDeviceOnly((long)_batchMax * _ffnDim * 4);
        _bUp = _vk.AllocDeviceOnly((long)_batchMax * _ffnDim * 4);
        _bMlpOut = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
        if ((_enableVkQ8Gemm || _enableVkQ8Gemv) && _pQuantQ8_1 != null && (_ctx.HasCooperativeMatrixInt8Rdna3 || _ctx.SupportsIntegerDotProduct))
        {
            (_bQ8Q, _bQ8D) = AllocQ8Pair((long)_batchMax * Math.Max(_E, Math.Max(_maxQDim, Math.Max(_ffnDim, _pleDim))));
            _bNormQ8Set = _vk.MakeSet(_pQuantQ8_1, _bNorm, _bQ8Q, _bQ8D);
            _bAttnQ8Set = _vk.MakeSet(_pQuantQ8_1, _bAttnOut, _bQ8Q, _bQ8D);
            _bGateQ8Set = _vk.MakeSet(_pQuantQ8_1, _bGate, _bQ8Q, _bQ8D);
        }
        _tokUpload = new uint[_batchMax];

        _bEmbedSet = _vk.MakeSet(_pEmbedBatch[QIdx(_w.EmbdType)]!, _dEmbd, _bX, _dTokIds);
        _bEmbedScaleSet = _vk.MakeSet(_pScale, _bX, _bX);
        _bLayerScaleSet = _bEmbedScaleSet;
        _bCopyLastSet = _vk.MakeSet(_pCopyF32!, _bX, _dX);
        _bAddProjSet = _vk.MakeSet(_pAdd, _bX, _bProj, _bX);
        _bGegluSet = _vk.MakeSet(_pGeGlu, _bGate, _bUp, _bGate);
        _bAddMlpSet = _vk.MakeSet(_pAdd, _bX, _bMlpOut, _bX);

        if (_hasAnyMoe || _hasF32Ple)
        {
            _pF32Mm = _vk.LoadEmbedded("f32_matmat", 3, 12, writeBindingMask: 1u << 2, requiredSubgroupSize: 32);
        }

        if (_hasDirectPle)
        {
            _bProjPleAll = _vk.AllocDeviceOnly((long)_batchMax * _totalPleDim * 4);
            _bPleLayer = _vk.AllocDeviceOnly((long)_batchMax * _pleDim * 4);
            _bPleGate = _vk.AllocDeviceOnly((long)_batchMax * _pleDim * 4);
            _bPleOut = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
            if (_bQ8Q != null && _bQ8D != null)
            {
                _bPleXQ8Set = _vk.MakeSet(_pQuantQ8_1!, _bX, _bQ8Q, _bQ8D);
                _bPleGateQ8Set = _vk.MakeSet(_pQuantQ8_1!, _bPleGate, _bQ8Q, _bQ8D);
            }
            _bPleModelProjSet = MakePleBatchSet(_pleModelProjType, _dPleModelProj!, _bX, _bProjPleAll, _bQ8Q, _bQ8D);
            _bPleProjNormInSet = _vk.MakeSet(_pScale, _bProjPleAll, _bProjPleAll);
            if (_dPleProjNorm != null) _bPleProjNormSet = _vk.MakeSet(_pRmsNorm, _bProjPleAll, _dPleProjNorm, _bProjPleAll);
            if (_hasTokenEmbdPle)
            {
                _bTokPleAll = _vk.AllocDeviceOnly((long)_batchMax * _totalPleDim * 4);
                _bPleTokEmbdSet = _vk.MakeSet(_pEmbedBatch[QIdx(_tokEmbdPleKernelType)]!, _dPleTokEmbd!, _bTokPleAll, _dTokIds);
                _bPleTokScaleSet = _vk.MakeSet(_pScale, _bTokPleAll, _bTokPleAll);
                _bPleAddTokSet = _vk.MakeSet(_pAdd, _bProjPleAll, _bTokPleAll, _bProjPleAll);
            }
            _bPleCopySet = _vk.MakeSet(_pCopyF32!, _bProjPleAll, _bPleLayer);
            _bPleGegluSet = _vk.MakeSet(_pGeGlu, _bPleGate, _bPleLayer, _bPleGate);
            _bPleAddOutSet = _vk.MakeSet(_pAdd, _bX, _bPleOut, _bX);
        }

        if (_hasAnyMoe)
        {
            int maxPairs = _batchMax * _topK;
            _pTopkB = _vk.LoadEmbedded("moe_topk_batch", 3, 12, writeBindingMask: (1u << 1) | (1u << 2));
            _pMoeGroup = _vk.LoadEmbedded("moe_group_tokens", 7, 8, writeBindingMask: 0x7Eu);
            _pMoeCombB = _vk.LoadEmbedded("gemma4_moe_combine_batch", 5, 16, writeBindingMask: 1u << 0);

            _bMoeNorm = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
            _bRouterIn = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
            _bRouterLogits = _vk.AllocDeviceOnly((long)_batchMax * _nExp * 4);
            _bIdx = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bTw = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bSortedPairs = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bSortedToks = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bGroupExpert = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bGroupStart = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bGroupCount = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bGroupMeta = _vk.AllocDeviceOnly(16);
            if (_hasAnyGateUpExps) _bMoeFused = _vk.AllocDeviceOnly((long)maxPairs * 2 * _moeF * 4);
            if (_hasAnySplitExps)
            {
                _bMoeGate = _vk.AllocDeviceOnly((long)maxPairs * _moeF * 4);
                _bMoeUp = _vk.AllocDeviceOnly((long)maxPairs * _moeF * 4);
            }
            _bMoeAct = _vk.AllocDeviceOnly((long)maxPairs * _moeF * 4);
            _bMoeDown = _vk.AllocDeviceOnly((long)maxPairs * _E * 4);
            _bMoeOut = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
            if (_pQuantQ8_1 != null && (_enableVkQ8Gemm || _enableVkQ8Gemv) &&
                (_ctx.HasCooperativeMatrixInt8Rdna3 || _ctx.SupportsIntegerDotProduct))
            {
                (_bMoeQ8Q, _bMoeQ8D) = AllocQ8Pair(Math.Max((long)_batchMax * _E, (long)maxPairs * Math.Max(_moeF, 1)));
                _bMoeNormQ8Set = _vk.MakeSet(_pQuantQ8_1, _bMoeNorm, _bMoeQ8Q, _bMoeQ8D);
                _bMoeActQ8Set = _vk.MakeSet(_pQuantQ8_1, _bMoeAct, _bMoeQ8Q, _bMoeQ8D);
            }

            _bTopkSet = _vk.MakeSet(_pTopkB, _bRouterLogits, _bIdx, _bTw);
            _bMoeGroupSet = _vk.MakeSet(_pMoeGroup, _bIdx, _bSortedPairs, _bSortedToks, _bGroupExpert, _bGroupStart, _bGroupCount, _bGroupMeta);
            if (_hasAnyGateUpExps) _bMoeGegluSet = _vk.MakeSet(_pMoeGeglu!, _bMoeFused!, _bMoeAct);
            if (_hasAnySplitExps) _bMoeSplitGegluSet = _vk.MakeSet(_pGeGlu, _bMoeGate!, _bMoeUp!, _bMoeAct);
            _bAddMoeSet = _vk.MakeSet(_pAdd, _bMlpOut, _bMoeOut, _bMlpOut);
        }

        foreach (var m in _batchLayers)
        {
            m.AttnNormSet = _vk.MakeSet(_pRmsNorm, _bX, m.AttnNorm, _bNorm);
            m.NeedsQ8AttnIn = CanUseQ8BatchGemm(m.QType, _E) || (!m.IsSharedKv && (CanUseQ8BatchGemm(m.KType, _E) || (m.VW != null && CanUseQ8BatchGemm(m.VType, _E))));
            m.NeedsQ8AttnOut = CanUseQ8BatchGemm(m.AttnOutType, m.QDim);
            m.NeedsQ8FfnIn = CanUseQ8BatchGemm(m.GateType, _E) || CanUseQ8BatchGemm(m.UpType, _E);
            m.NeedsQ8FfnDown = CanUseQ8BatchGemm(m.DownType, _ffnDim);
            m.QSet = MakeQmmSet(m.QType, m.QW, _bNorm, _bQ, _bQ8Q, _bQ8D);
            if (!m.IsSharedKv)
            {
                m.KSet = MakeQmmSet(m.KType, m.KW!, _bNorm, _bK, _bQ8Q, _bQ8D);
                if (m.VW != null) m.VSet = MakeQmmSet(m.VType, m.VW, _bNorm, _bV, _bQ8Q, _bQ8D);
            }
            var kIn = m.IsSharedKv ? _dDummyNorm : _bK;
            var vIn = m.IsSharedKv ? _dDummyNorm : (m.VW != null ? _bV : _bK);
            if (m.HasSeparateQNorm) m.PreQNormSet = _vk.MakeSet(_pRmsNorm, _bQ, m.QNorm, _bQ);
            if (m.HasSeparateKNorm) m.PreKNormSet = _vk.MakeSet(_pRmsNorm, _bK!, m.KNorm, _bK!);
            m.GqaPrepSet = _vk.MakeSet(_pGqaPrepB, _bQ, kIn, vIn, m.QNorm, m.KNorm, _dRopeFreqs, _bQOut, m.KCache, m.VCache);
            m.GqaDecSet = _vk.MakeSet(_pGqaDecodeB, _bQOut, m.KCache, m.VCache, _bAttnOut);
            m.AttnOutSet = MakeQmmSet(m.AttnOutType, m.AttnOutW, _bAttnOut, _bProj, _bQ8Q, _bQ8D);
            if (m.AttnPostNorm != null) m.AttnPostNormSet = _vk.MakeSet(_pRmsNorm, _bProj, m.AttnPostNorm, _bProj);

            m.FfnNormSet = _vk.MakeSet(_pRmsNorm, _bX, m.FfnNorm, _bNorm);
            m.GateSet = MakeQmmSet(m.GateType, m.GateW, _bNorm, _bGate, _bQ8Q, _bQ8D);
            m.UpSet = MakeQmmSet(m.UpType, m.UpW, _bNorm, _bUp, _bQ8Q, _bQ8D);
            m.DownSet = MakeQmmSet(m.DownType, m.DownW, _bGate, _bMlpOut, _bQ8Q, _bQ8D);
            if (m.FfnPostNorm1 != null) m.FfnPostNorm1Set = _vk.MakeSet(_pRmsNorm, _bMlpOut, m.FfnPostNorm1, _bMlpOut);

            if (m.HasMoe)
            {
                m.MoePreNorm2Set = _vk.MakeSet(_pRmsNorm, _bX, m.FfnPreNorm2!, _bMoeNorm!);
                m.RouterScaleSet = _vk.MakeSet(_pRmsNorm, _bX, m.RouterScale!, _bRouterIn!);
                m.RouterSet = _vk.MakeSet(_pF32Mm!, m.Router!, _bRouterIn!, _bRouterLogits!);
                m.NeedsQ8MoeUp = (m.GateUpE != null && CanUseMoeQ8Batch(m.GateUpExpsType, _E)) ||
                                 (m.GateE != null && (CanUseMoeQ8Batch(m.GateExpsType, _E) || CanUseMoeQ8Batch(m.UpExpsType, _E)));
                m.NeedsQ8MoeDown = CanUseMoeQ8Batch(m.DownExpsType, _moeF);
                if (m.GateUpE != null)
                    m.GateUpExpSet = MakeMoeGroupedQ8Set(m.GateUpExpsType, _bMoeQ8Q, _bMoeQ8D, m.GateUpE, _bMoeNorm!, _bMoeFused!, _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                else
                {
                    m.GateExpSet = MakeMoeGroupedQ8Set(m.GateExpsType, _bMoeQ8Q, _bMoeQ8D, m.GateE!, _bMoeNorm!, _bMoeGate!, _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                    m.UpExpSet = MakeMoeGroupedQ8Set(m.UpExpsType, _bMoeQ8Q, _bMoeQ8D, m.UpE!, _bMoeNorm!, _bMoeUp!, _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                }
                m.DownExpSet = MakeMoeGroupedQ8Set(m.DownExpsType, _bMoeQ8Q, _bMoeQ8D, m.DownE!, _bMoeAct!, _bMoeDown!, _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                m.MoeCombSet = _vk.MakeSet(_pMoeCombB!, _bMoeOut!, _bMoeDown!, _bTw!, _bIdx!, m.DownScale!);
                if (m.FfnPostNorm2 != null) m.FfnPostNorm2Set = _vk.MakeSet(_pRmsNorm, _bMoeOut!, m.FfnPostNorm2, _bMoeOut!);
            }
            if (m.FfnPostNorm != null) m.FfnPostNormSet = _vk.MakeSet(_pRmsNorm, _bMlpOut, m.FfnPostNorm, _bMlpOut);
            if (m.HasPle)
            {
                m.NeedsQ8PleIn = m.PleInpGateType != GgufType.F32 && CanUseQ8BatchGemm(m.PleInpGateType, _E);
                m.NeedsQ8PleOut = m.PleProjType != GgufType.F32 && CanUseQ8BatchGemm(m.PleProjType, _pleDim);
                m.PleInpGateSet = MakePleBatchSet(m.PleInpGateType, m.PleInpGateW!, _bX!, _bPleGate!, _bQ8Q, _bQ8D);
                m.PleProjSet = MakePleBatchSet(m.PleProjType, m.PleProjW!, _bPleGate!, _bPleOut!, _bQ8Q, _bQ8D);
                if (m.PlePostNorm != null) m.PlePostNormSet = _vk.MakeSet(_pRmsNorm, _bPleOut!, m.PlePostNorm, _bPleOut!);
            }
        }
        return true;
    }

    private bool EnsureVerifyResources()
    {
        if (_verifyAlloc) return _bVerifyLogits != null;
        _verifyAlloc = true;
        if (!EnsureBatchResources() || _pQmm[QIdx(_w.OutType)] == null) return false;
        _bVerifyLogits = _vk.AllocDeviceOnly((long)MaxVerifyBatch * _vocab * sizeof(float));
        _bVerifyOutNormSet = _vk.MakeSet(_pRmsNorm, _bX!, _dOutNorm, _bNorm!);
        _bVerifyOutSet = MakeQmmSet(_w.OutType, _dOutput, _bNorm!, _bVerifyLogits, _bQ8Q, _bQ8D);
        if (_w.FinalLogitSoftcapping > 0)
            _bVerifySoftcapSet = _vk.MakeSet(_pScale, _bVerifyLogits, _bVerifyLogits);
        _hostVerifyLogits = new float[MaxVerifyBatch * _vocab];
        return true;
    }

    private void RunBatchChunk(ReadOnlySpan<int> tokens, int chunkPos, uint epsBits, uint embedScaleBits, uint attnScaleBits, uint softcapBits)
    {
        int b = tokens.Length;
        for (int i = 0; i < b; i++)
        {
            int tok = tokens[i];
            if ((uint)tok >= (uint)_vocab)
                throw new ArgumentOutOfRangeException(nameof(tokens), tok, "Token id outside vocabulary.");
            _tokUpload![i] = (uint)tok;
        }
        fixed (uint* pTok = _tokUpload)
            _dTokIds!.UploadFrom(pTok, b * 4L);

        var embK = _pEmbedBatch[QIdx(_w.EmbdType)]!;
        _vk.Dispatch(embK, _bEmbedSet, [(uint)_E, (uint)b], (uint)b);
        uint gxBE = (uint)((b * _E + 255) / 256);
        _vk.Dispatch(_pScale, _bEmbedScaleSet, [(uint)(b * _E), 0u, embedScaleBits], gxBE);

        uint gyB16 = (uint)((b + 15) / 16);
        if (_hasDirectPle)
        {
            if (_pleModelProjType != GgufType.F32 && NeedsQ8Batch(_pleModelProjType, _E, b))
                DispatchQuantQ8(_bPleXQ8Set, _E, b);
            DispatchPleLinear(_pleModelProjType, _bPleModelProjSet, _E, _totalPleDim, b, gyB16);
            uint gxBPleAll = (uint)((b * _totalPleDim + 255) / 256);
            _vk.Dispatch(_pScale, _bPleProjNormInSet, [(uint)(b * _totalPleDim), 0u, FBits(1.0f / MathF.Sqrt(_E))], gxBPleAll);
            if (_bPleProjNormSet != IntPtr.Zero)
                _vk.Dispatch(_pRmsNorm, _bPleProjNormSet, [(uint)_pleDim, (uint)(b * _w.BlockCount), epsBits], (uint)(b * _w.BlockCount));
            if (_hasTokenEmbdPle)
            {
                _vk.Dispatch(_pEmbedBatch[QIdx(_tokEmbdPleKernelType)]!, _bPleTokEmbdSet, [(uint)_totalPleDim, (uint)b], (uint)b);
                _vk.Dispatch(_pScale, _bPleTokScaleSet, [(uint)(b * _totalPleDim), 0u, FBits(MathF.Sqrt(_pleDim))], gxBPleAll);
                _vk.Dispatch(_pAdd, _bPleAddTokSet, [(uint)(b * _totalPleDim)], gxBPleAll);
                _vk.Dispatch(_pScale, _bPleProjNormInSet, [(uint)(b * _totalPleDim), 0u, FBits(1.0f / MathF.Sqrt(2.0f))], gxBPleAll);
            }
        }

        uint gxFfn = (uint)((b * _ffnDim + 255) / 256);
        uint pairCount = (uint)(b * _topK);
        uint maxGroups = (uint)Math.Min((int)pairCount, Math.Max(1, _nExp));

        for (int li = 0; li < _batchLayers.Count; li++)
        {
            var m = _batchLayers[li];
            _vk.Dispatch(_pRmsNorm, m.AttnNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
            if (NeedsQ8Batch(m.QType, _E, b) || (!m.IsSharedKv && (NeedsQ8Batch(m.KType, _E, b) || (m.VW != null && NeedsQ8Batch(m.VType, _E, b)))))
                DispatchQuantQ8(_bNormQ8Set, _E, b);
            DispatchQmm(m.QType, m.QSet, _E, m.QDim, b);
            if (!m.IsSharedKv)
            {
                DispatchQmm(m.KType, m.KSet, _E, m.KvDim, b);
                if (m.VW != null) DispatchQmm(m.VType, m.VSet, _E, m.KvDim, b);
            }

            if (m.HasSeparateQNorm)
                _vk.Dispatch(_pRmsNorm, m.PreQNormSet, [(uint)m.HeadDim, (uint)(b * _nQ), epsBits], (uint)(b * _nQ));
            if (m.HasSeparateKNorm)
                _vk.Dispatch(_pRmsNorm, m.PreKNormSet, [(uint)m.HeadDim, (uint)(b * m.HeadsKv), epsBits], (uint)(b * m.HeadsKv));

            _vk.Dispatch(_pGqaPrepB!, m.GqaPrepSet,
                [(uint)chunkPos, (uint)_nQ, (uint)m.KvSourceHeadsKv, (uint)_maxSeqLen, (uint)m.HeadDim, (uint)m.HeadDim, m.HasQkNorm, 1u, m.HasRopeFreqs, epsBits, FBits(m.FreqBase), (uint)b],
                m.IsSharedKv ? (uint)_nQ : (uint)(_nQ + 2 * m.HeadsKv), (uint)b);
            _vk.Dispatch(_pGqaDecodeB!, m.GqaDecSet,
                [(uint)chunkPos, (uint)_nQ, (uint)m.KvSourceHeadsKv, (uint)_maxSeqLen, (uint)m.HeadDim, m.SlidingWindow, attnScaleBits, softcapBits, (uint)b],
                (uint)_nQ, (uint)b);

            if (NeedsQ8Batch(m.AttnOutType, m.QDim, b)) DispatchQuantQ8(_bAttnQ8Set, m.QDim, b);
            DispatchQmm(m.AttnOutType, m.AttnOutSet, m.QDim, _E, b);
            if (m.AttnPostNorm != null) _vk.Dispatch(_pRmsNorm, m.AttnPostNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
            _vk.Dispatch(_pAdd, _bAddProjSet, [(uint)(b * _E)], gxBE);

            _vk.Dispatch(_pRmsNorm, m.FfnNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
            if (NeedsQ8Batch(m.GateType, _E, b) || NeedsQ8Batch(m.UpType, _E, b))
                DispatchQuantQ8(_bNormQ8Set, _E, b);
            DispatchQmm(m.GateType, m.GateSet, _E, _ffnDim, b);
            DispatchQmm(m.UpType, m.UpSet, _E, _ffnDim, b);
            _vk.Dispatch(_pGeGlu, _bGegluSet, [(uint)(b * _ffnDim)], gxFfn);
            if (NeedsQ8Batch(m.DownType, _ffnDim, b)) DispatchQuantQ8(_bGateQ8Set, _ffnDim, b);
            DispatchQmm(m.DownType, m.DownSet, _ffnDim, _E, b);
            if (m.FfnPostNorm1 != null) _vk.Dispatch(_pRmsNorm, m.FfnPostNorm1Set, [(uint)_E, (uint)b, epsBits], (uint)b);

            if (m.HasMoe)
            {
                _vk.Dispatch(_pRmsNorm, m.MoePreNorm2Set, [(uint)_E, (uint)b, epsBits], (uint)b);
                _vk.Dispatch(_pRmsNorm, m.RouterScaleSet, [(uint)_E, (uint)b, epsBits], (uint)b);
                _vk.Dispatch(_pF32Mm!, m.RouterSet, [(uint)_E, (uint)_nExp, (uint)b], (uint)((_nExp + 3) / 4), gyB16);
                _vk.Dispatch(_pTopkB!, _bTopkSet, [(uint)_nExp, (uint)_topK, 1u], (uint)b);
                _vk.Dispatch(_pMoeGroup!, _bMoeGroupSet, [pairCount, (uint)_topK], 1u);

                if (pairCount >= 8u && m.NeedsQ8MoeUp) DispatchQuantQ8(_bMoeNormQ8Set, _E, b);
                if (m.GateUpE != null)
                {
                    DispatchMoeGrouped(m.GateUpExpsType, m.GateUpExpSet, _E, 2 * _moeF, m.GateUpSlice, 0u, maxGroups, pairCount, (uint)_nExp);
                    _vk.Dispatch(_pMoeGeglu!, _bMoeGegluSet, [(uint)_moeF, pairCount], (uint)((pairCount * (uint)_moeF + 255u) / 256u));
                }
                else
                {
                    DispatchMoeGrouped(m.GateExpsType, m.GateExpSet, _E, _moeF, m.GateSlice, 0u, maxGroups, pairCount, (uint)_nExp);
                    DispatchMoeGrouped(m.UpExpsType, m.UpExpSet, _E, _moeF, m.UpSlice, 0u, maxGroups, pairCount, (uint)_nExp);
                    _vk.Dispatch(_pGeGlu, _bMoeSplitGegluSet, [pairCount * (uint)_moeF], (uint)((pairCount * (uint)_moeF + 255u) / 256u));
                }

                if (pairCount >= 8u && m.NeedsQ8MoeDown) DispatchQuantQ8(_bMoeActQ8Set, _moeF, (int)pairCount);
                DispatchMoeGrouped(m.DownExpsType, m.DownExpSet, _moeF, _E, m.DownSlice, 1u, maxGroups, pairCount, (uint)_nExp);
                _vk.Dispatch(_pMoeCombB!, m.MoeCombSet, [(uint)_E, (uint)_topK, m.HasDownScale, (uint)b], (uint)((_E + 255) / 256), (uint)b);
                if (m.FfnPostNorm2 != null) _vk.Dispatch(_pRmsNorm, m.FfnPostNorm2Set, [(uint)_E, (uint)b, epsBits], (uint)b);
                _vk.Dispatch(_pAdd, _bAddMoeSet, [(uint)(b * _E)], gxBE);
            }

            if (m.FfnPostNorm != null) _vk.Dispatch(_pRmsNorm, m.FfnPostNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
            _vk.Dispatch(_pAdd, _bAddMlpSet, [(uint)(b * _E)], gxBE);
            if (m.HasPle)
            {
                uint gxPle = (uint)((_pleDim + 255) / 256);
                for (int t = 0; t < b; t++)
                {
                    _vk.Dispatch(_pCopyF32!, _bPleCopySet, [(uint)_pleDim, (uint)((t * _w.BlockCount + li) * _pleDim), (uint)(t * _pleDim)], gxPle);
                }
                if (m.PleInpGateType != GgufType.F32 && NeedsQ8Batch(m.PleInpGateType, _E, b))
                    DispatchQuantQ8(_bPleXQ8Set, _E, b);
                DispatchPleLinear(m.PleInpGateType, m.PleInpGateSet, _E, _pleDim, b, gyB16);
                _vk.Dispatch(_pGeGlu, _bPleGegluSet, [(uint)(b * _pleDim)], (uint)((b * _pleDim + 255) / 256));
                if (m.PleProjType != GgufType.F32 && NeedsQ8Batch(m.PleProjType, _pleDim, b))
                    DispatchQuantQ8(_bPleGateQ8Set, _pleDim, b);
                DispatchPleLinear(m.PleProjType, m.PleProjSet, _pleDim, _E, b, gyB16);
                if (m.PlePostNorm != null) _vk.Dispatch(_pRmsNorm, m.PlePostNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
                _vk.Dispatch(_pAdd, _bPleAddOutSet, [(uint)(b * _E)], gxBE);
            }
            if (m.HasLayerOutputScale)
                _vk.Dispatch(_pScale, _bLayerScaleSet, [(uint)(b * _E), 0u, FBits(m.LayerOutputScale)], gxBE);

            bool needFlush = (b >= 32 && ((li + 1) % 4 == 0)) ||
                             (_batchLayers.Count >= 30 && b >= 16 && ((li + 1) % 6 == 0));
            if (needFlush && li + 1 < _batchLayers.Count)
            {
                _vk.SubmitAndWait();
                _vk.Begin();
            }
        }

        RecordGpuHiddenHistoryBatch(chunkPos, b);
    }

    public override void ForwardBatchDeviceOnly(ReadOnlySpan<int> tokens, int startPos, bool computeLogits = true)
    {
        if (tokens.Length <= 1 || !EnsureBatchResources())
        {
            base.ForwardBatchDeviceOnly(tokens, startPos, computeLogits);
            return;
        }
        if ((uint)(startPos + tokens.Length - 1) >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Sequence exceeds MaxSeqLen ({_maxSeqLen}).");

        uint epsBits = FBits(_eps);
        uint embedScaleBits = FBits(MathF.Sqrt(_E));
        uint attnScaleBits = FBits(1.0f);
        uint softcapBits = FBits(_w.AttnLogitSoftcapping);

        for (int offset = 0; offset < tokens.Length; offset += _batchMax)
        {
            int b = Math.Min(_batchMax, tokens.Length - offset);
            int chunkPos = startPos + offset;
            bool isLastChunk = offset + b == tokens.Length;

            _vk.Begin();
            RunBatchChunk(tokens.Slice(offset, b), chunkPos, epsBits, embedScaleBits, attnScaleBits, softcapBits);
            if (isLastChunk && computeLogits)
            {
                _vk.Dispatch(_pCopyF32!, _bCopyLastSet, [(uint)_E, (uint)((b - 1) * _E), 0u], (uint)((_E + 255) / 256));
                RunFinalOps(chunkPos + b - 1);
            }
            _vk.SubmitAndWait();
        }
    }

    public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens)
    {
        if (tokens.IsEmpty) return;
        if ((uint)startPos >= (uint)_maxSeqLen || tokens.Length > _maxSeqLen - startPos)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeqLen}).");
        if (predictedTokens.Length < tokens.Length)
            throw new ArgumentException($"predictedTokens length {predictedTokens.Length} < tokens length {tokens.Length}.", nameof(predictedTokens));

        if (tokens.Length > 1 && tokens.Length <= MaxVerifyBatch && EnsureBatchResources() && tokens.Length <= _batchMax && EnsureVerifyResources())
        {
            int b = tokens.Length;
            uint epsBits = FBits(_eps);
            _vk.Begin();
            RunBatchChunk(tokens, startPos, epsBits, FBits(MathF.Sqrt(_E)), FBits(1.0f), FBits(_w.AttnLogitSoftcapping));
            _vk.Dispatch(_pRmsNorm, _bVerifyOutNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
            if (NeedsQ8Batch(_w.OutType, _E, b)) DispatchQuantQ8(_bNormQ8Set, _E, b);
            DispatchQmm(_w.OutType, _bVerifyOutSet, _E, _vocab, b);
            if (_w.FinalLogitSoftcapping > 0)
                _vk.Dispatch(_pScale, _bVerifySoftcapSet, [(uint)(b * _vocab), 1u, FBits(_w.FinalLogitSoftcapping)], (uint)((b * _vocab + 255) / 256));
            _vk.SubmitAndWait();

            fixed (float* pOut = _hostVerifyLogits)
                _vk.DownloadDeviceBuffer(_bVerifyLogits!, pOut, (long)b * _vocab * sizeof(float));
            for (int t = 0; t < b; t++)
                predictedTokens[t] = ArgMax(_hostVerifyLogits.AsSpan(t * _vocab, _vocab));
            return;
        }

        for (int t = 0; t < tokens.Length; t++)
        {
            ForwardDeviceOnly(tokens[t], startPos + t, computeLogits: true);
            predictedTokens[t] = SampleDeviceToken(SamplingOptions.Greedy, default, s_greedyFallbackSampler);
        }
    }

    public void VerifyBatchLogits(ReadOnlySpan<int> tokens, int startPos, Span<float> flatLogits, int vocabStride)
    {
        if (tokens.IsEmpty) return;
        if ((uint)startPos >= (uint)_maxSeqLen || tokens.Length > _maxSeqLen - startPos)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeqLen}).");
        if (vocabStride < _vocab || flatLogits.Length < tokens.Length * vocabStride)
            throw new ArgumentException("flatLogits buffer is too small.", nameof(flatLogits));

        if (tokens.Length > 1 && tokens.Length <= MaxVerifyBatch && EnsureBatchResources() && tokens.Length <= _batchMax && EnsureVerifyResources())
        {
            int b = tokens.Length;
            uint epsBits = FBits(_eps);
            _vk.Begin();
            RunBatchChunk(tokens, startPos, epsBits, FBits(MathF.Sqrt(_E)), FBits(1.0f), FBits(_w.AttnLogitSoftcapping));
            _vk.Dispatch(_pRmsNorm, _bVerifyOutNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
            if (NeedsQ8Batch(_w.OutType, _E, b)) DispatchQuantQ8(_bNormQ8Set, _E, b);
            DispatchQmm(_w.OutType, _bVerifyOutSet, _E, _vocab, b);
            if (_w.FinalLogitSoftcapping > 0)
                _vk.Dispatch(_pScale, _bVerifySoftcapSet, [(uint)(b * _vocab), 1u, FBits(_w.FinalLogitSoftcapping)], (uint)((b * _vocab + 255) / 256));
            _vk.SubmitAndWait();

            if (vocabStride == _vocab)
            {
                fixed (float* pOut = flatLogits)
                    _vk.DownloadDeviceBuffer(_bVerifyLogits!, pOut, (long)b * _vocab * sizeof(float));
            }
            else
            {
                fixed (float* pOut = _hostVerifyLogits)
                    _vk.DownloadDeviceBuffer(_bVerifyLogits!, pOut, (long)b * _vocab * sizeof(float));
                for (int t = 0; t < b; t++)
                    _hostVerifyLogits.AsSpan(t * _vocab, _vocab).CopyTo(flatLogits.Slice(t * vocabStride, _vocab));
            }
            return;
        }

        for (int t = 0; t < tokens.Length; t++)
        {
            Forward(tokens[t], startPos + t, flatLogits.Slice(t * vocabStride, _vocab), computeLogits: true);
        }
    }

    private static int ArgMax(ReadOnlySpan<float> row)
    {
        int bestId = 0;
        float bestVal = row[0];
        for (int i = 1; i < row.Length; i++)
        {
            if (row[i] > bestVal)
            {
                bestVal = row[i];
                bestId = i;
            }
        }
        return bestId;
    }

    public int MaxGpuPrefixSlots => _prefixCache?.MaxGpuPrefixSlots ?? 0;

    public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount)
        => _prefixCache != null && _prefixCache.TrySaveGpuPrefixSlot(slotId, tokenCount);

    public bool TryRestoreGpuPrefixSlot(int slotId, int tokenCount)
        => _prefixCache != null && _prefixCache.TryRestoreGpuPrefixSlot(slotId, tokenCount);

    public void ReleaseGpuPrefixSlot(int slotId)
        => _prefixCache?.ReleaseGpuPrefixSlot(slotId);

    private VulkanCompute.GBuf UploadMatrixBytes(GgufType t, byte* ptr, long elements) =>
        t == GgufType.F32 ? UploadFloats((float*)ptr, checked((int)elements)) : UploadBytes(ptr, GgufTypeSize(t, elements));

    private (VulkanCompute.GBuf Buf, GgufType KernelType) UploadF32TableForEmbedKernel(float* src, long elements)
    {
        bool useBf16 = false;
        for (long i = 0; i < elements; i++)
        {
            float v = src[i];
            if (!float.IsFinite(v) || MathF.Abs(v) > 65500.0f)
            {
                useBf16 = true;
                break;
            }
        }

        ushort[] tmp = new ushort[checked((int)elements)];
        if (useBf16)
        {
            for (long i = 0; i < elements; i++)
            {
                uint bits = BitConverter.SingleToUInt32Bits(src[i]);
                tmp[i] = (ushort)(bits >> 16);
            }
            fixed (ushort* pTmp = tmp)
                return (UploadBytes((byte*)pTmp, elements * 2L), GgufType.BF16);
        }

        for (long i = 0; i < elements; i++)
            tmp[i] = BitConverter.HalfToUInt16Bits((Half)src[i]);
        fixed (ushort* pTmp = tmp)
            return (UploadBytes((byte*)pTmp, elements * 2L), GgufType.F16);
    }

    private void AddPleLinear(List<Op> list, GgufType t, VulkanCompute.GBuf w, VulkanCompute.GBuf x, VulkanCompute.GBuf y, int k, int n,
        VulkanCompute.GBuf? q8q, VulkanCompute.GBuf? q8d)
    {
        if (t == GgufType.F32)
        {
            list.Add(new Op { K = _pF32!, Set = _vk.MakeSet(_pF32!, w, x, y), Push = [(uint)k, (uint)n], Gx = (uint)((n + 3) / 4) });
            return;
        }
        if (q8q != null && q8d != null && CanUseQ8Gemv(t, k))
            AddQuantQ8(list, x, q8q, q8d, k);
        AddQmv(list, t, w, x, y, k, n, q8q, q8d);
    }

    private IntPtr MakePleBatchSet(GgufType t, VulkanCompute.GBuf w, VulkanCompute.GBuf x, VulkanCompute.GBuf y, VulkanCompute.GBuf? q8q, VulkanCompute.GBuf? q8d) =>
        t == GgufType.F32 ? _vk.MakeSet(_pF32Mm!, w, x, y) : MakeQmmSet(t, w, x, y, q8q, q8d);

    private void DispatchPleLinear(GgufType t, IntPtr set, int k, int n, int b, uint gyB16)
    {
        if (t == GgufType.F32)
        {
            _vk.Dispatch(_pF32Mm!, set, [(uint)k, (uint)n, (uint)b], (uint)((n + 3) / 4), gyB16);
            return;
        }
        DispatchQmm(t, set, k, n, b);
    }

    protected override void OnAfterSingleTokenLayers(int pos) => RecordGpuHiddenHistorySingle(pos);
    protected override void OnResetKvCache() => ResetGpuMtpState();
    protected override void OnDispose()
    {
        _prefixCache?.Dispose();
        DisposeGpuMtp();
    }
}
