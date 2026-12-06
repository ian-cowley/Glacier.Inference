using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;

namespace Glacier.Inference.Gpu;

/// <summary>
/// Vulkan 1.1 compute runner for standard Transformer models (Dense GQA; MoE &amp; MLA to follow)
/// on Linux/non-Windows GPUs (AMD RADV, Intel ANV, NVIDIA).
/// </summary>
public sealed unsafe class Qwen2VulkanModel : VulkanRunnerBase, IGpuPrefixCacheCapable
{
    private readonly VulkanCompute.GBuf _dX, _dNorm, _dQ, _dK, _dV, _dQOut, _dAttnOut, _dProj;
    private readonly VulkanCompute.GBuf _dGate, _dUp, _dDummyNorm;
    private readonly VulkanCompute.GBuf _dEmbd, _dOutNorm, _dOutput;

    private readonly VulkanCompute.Kernel _pSwiGlu, _pGqaPrep, _pGqaDecode;
    private readonly VulkanCompute.Kernel? _pGqaDecodeF16Q8, _pGqaDecodeF16Q8_4h;
    private readonly VulkanCompute.Kernel? _pF32, _pTopk, _pComb, _pMoeCombRmsNormQ8, _pMlaPrep, _pMlaDecode, _pDsaTopk, _pMlaSparseDecode, _pShortConv;
    private readonly VulkanCompute.Kernel? _pScale;

    // Batched prefill state (dense and grouped MoE standard GQA models)
    private sealed class LayerBatchRef
    {
        public required VulkanCompute.GBuf AttnNorm, FfnNorm, Q, K, V, AttnOut, QNorm, KNorm, KCache, VCache;
        public VulkanCompute.GBuf? Gate, Up, Down, QBias, KBias, VBias, AttnOutBias, GateBias, UpBias;
        public VulkanCompute.GBuf? Router, GateE, UpE, DownE, ShGate, ShUp, ShDown, ShGateInp;
        public GgufType QType, KType, VType, AttnOutType, GateType, UpType, DownType;
        public GgufType GateExpsType, UpExpsType, DownExpsType, ShGateType, ShUpType, ShDownType;
        public long GateSlice, UpSlice, DownSlice;
        public uint HasQkNorm;
        public bool IsMoe, HasShExp, HasShGate;
        public bool NeedsQ8AttnIn, NeedsQ8AttnOut, NeedsQ8FfnIn, NeedsQ8FfnDown, NeedsQ8MoeUp, NeedsQ8MoeDown, NeedsQ8ShIn, NeedsQ8ShDown;
        public bool NeedsQ8AttnInB5, NeedsQ8AttnOutB5, NeedsQ8FfnInB5, NeedsQ8FfnDownB5, NeedsQ8ShInB5, NeedsQ8ShDownB5;
        public IntPtr AttnNormSet, AttnNormQ8Set, ResAttnNormQ8Set, FfnNormSet, FfnNormQ8Set, ResFfnNormQ8Set, QSet, KSet, VSet, QBiasSet, KBiasSet, VBiasSet, GqaPrepSet, GqaDecSet, GqaFlashSet, AttnOutSet, AttnOutBiasSet;
        public IntPtr GateSet, UpSet, GateBiasSet, UpBiasSet, GuSwigluQ8Set, DownSet, DownFromActSet;
        public IntPtr RouterSet, GateExpSet, UpExpSet, GuSwigluExpSet, GuSwigluQ8ExpSet, GuSwigluExpSet32, DownExpSet, ShGateSet, ShUpSet, ShDownSet, MoeCombSet;
    }

    private const int MaxVerifyBatch = 16;
    private readonly List<VulkanKvPrefixSlotCache.LayerKvDesc> _gqaKvLayers = new();
    private readonly bool _hasUnsupportedPrefixState;
    private readonly VulkanKvPrefixSlotCache? _prefixCache;
    private readonly int _batchMax;
    private readonly int _E, _nQ, _nKv, _hd, _qDim, _kvDim, _ffnDim, _nExp, _topK, _moeF, _shF;
    private readonly uint _isNeox;
    private readonly float _eps, _attnScale;
    private readonly bool _useEmbedScale, _useResidualScale, _useLogitScale, _canBatch;
    private readonly KvCachePrecision _kvPrecision;
    private readonly List<LayerBatchRef> _batchLayers = new();
    private readonly List<Op> _batchFinalOps = new();
    private bool _batchAlloc, _verifyAlloc;
    private VulkanCompute.Kernel? _pGqaPrepB, _pGqaDecodeB, _pGqaFlashB, _pF32Mm, _pTopkB, _pMoeGroup, _pMoeCombB;
    private VulkanCompute.GBuf? _dTokIds, _bX, _bNorm, _bQ, _bK, _bV, _bQOut, _bAttnOut, _bProj, _bGate, _bUp, _bQ8Q, _bQ8D, _bFfnActQ8Q, _bFfnActQ8D;
    private VulkanCompute.GBuf? _bRouterLogits, _bIdx, _bTw, _bSortedPairs, _bSortedToks, _bGroupExpert, _bGroupStart, _bGroupCount, _bGroupMeta;
    private VulkanCompute.GBuf? _bMoeGate, _bMoeUp, _bMoeDown, _bMoeQ8Q, _bMoeQ8D, _bShGate, _bShUp, _bShDown, _bZeroBE, _bVerifyLogits;
    private IntPtr _bEmbedSet, _bEmbedScaleSet, _bCopyLastSet, _bAddProjSet, _bResScaleSet, _bSwigluSet, _bSwigluQ8Set, _bNormQ8Set, _bAttnQ8Set, _bGateQ8Set;
    private IntPtr _bTopkSet, _bMoeGroupSet, _bMoeSwigluSet, _bMoeSwigluQ8Set, _bMoeActQ8Set, _bShSwigluSet, _bShSwigluQ8Set, _bShGateQ8Set, _bVerifyOutNormSet, _bVerifyOutSet, _bVerifyLogitScaleSet;
    private uint[]? _tokUpload;
    private float[]? _hostVerifyLogits;
    private static readonly Sampler s_greedyFallbackSampler = new(0);

    public bool SupportsBatchVerification => _canBatch;

    public override KvCachePrecision KvPrecision => _kvPrecision;

    public static bool IsSupported(ModelWeights w, out string reason)
    {
        reason = "";
        if (w.IsHybridSsm) { reason = "hybrid Gated DeltaNet models use Qwen35VulkanModel"; return false; }
        if (w.ArchitectureFamily == UniversalArchitecture.Gemma4) { reason = "Gemma 4 is not yet supported on Vulkan"; return false; }
        if (w.IsMla && (w.QkNopeHeadDim + w.RopeDimensionCount > 256 || w.ValueDim > 256)) { reason = "MLA head dim > 256"; return false; }
        if (!w.IsMla && (w.HeadDim > 256 || w.ValueDim != w.HeadDim)) { reason = $"unsupported head dim {w.HeadDim}/{w.ValueDim}"; return false; }
        if (w.HeadCount % w.HeadCountKv != 0) { reason = "head count not divisible by KV head count"; return false; }

        foreach (var l in w.Layers)
        {
            if (l.HasFusedQkv && !IsKernelType(l.QkvType)) { reason = $"fused QKV uses unsupported weight type {l.QkvType}"; return false; }
            if (l.HasFusedGateUp && !IsKernelType(l.FfnUpType)) { reason = $"fused gate/up FFN uses unsupported weight type {l.FfnUpType}"; return false; }

            (string Name, bool Present, GgufType T)[] mats =
            {
                ("attn_qkv", l.HasFusedQkv && l.QkvWeight != null, l.QkvType),
                ("attn_q", !l.HasFusedQkv && l.QWeight != null, l.QType),
                ("attn_k", !l.HasFusedQkv && l.KWeight != null, l.KType),
                ("attn_v", !l.HasFusedQkv && l.VWeight != null, l.VType),
                ("attn_output", l.AttnOutWeight != null, l.AttnOutType),
                ("attn_kv_a_mqa", l.AttnKvAMqaWeight != null, l.AttnKvAMqaType),
                ("attn_kv_b", l.AttnKvBWeight != null, l.AttnKvBType),
                ("shortconv_in", !l.HasFusedQkv && l.QkvWeight != null, l.QkvType),
                ("shortconv_out", l.SsmOutWeight != null, l.SsmOutType),
                ("ffn_gate", !l.HasFusedGateUp && l.FfnGateWeight != null, l.FfnGateType),
                ("ffn_up", l.FfnUpWeight != null, l.FfnUpType),
                ("ffn_down", l.FfnDownWeight != null, l.FfnDownType),
                ("ffn_gate_exps", l.FfnGateExpsWeight != null, l.FfnGateExpsType),
                ("ffn_up_exps", l.FfnUpExpsWeight != null, l.FfnUpExpsType),
                ("ffn_down_exps", l.FfnDownExpsWeight != null, l.FfnDownExpsType),
                ("ffn_gate_shexp", l.FfnGateShexpWeight != null, l.FfnGateShexpType),
                ("ffn_up_shexp", l.FfnUpShexpWeight != null, l.FfnUpShexpType),
                ("ffn_down_shexp", l.FfnDownShexpWeight != null, l.FfnDownShexpType),
            };
            foreach (var (name, present, t) in mats)
                if (present && !IsKernelType(t)) { reason = $"tensor '{name}' uses unsupported weight type {t} (supported: Q4_K, Q5_K, Q6_K, Q8_0)"; return false; }
        }
        if (!IsEmbedKernelType(w.EmbdType)) { reason = $"token embedding uses unsupported weight type {w.EmbdType} (supported: Q4_K, Q5_K, Q6_K, Q8_0)"; return false; }
        if (!IsKernelType(w.OutType)) { reason = $"output head uses unsupported weight type {w.OutType}"; return false; }
        return true;
    }

    public Qwen2VulkanModel(ModelWeights weights, int maxSeqLen, int deviceOrdinal = 0, KvCachePrecision kvPrecision = KvCachePrecision.Auto)
        : base(weights, maxSeqLen, deviceOrdinal)
    {
        if (!IsSupported(weights, out string why))
            throw new NotSupportedException($"Vulkan runner cannot execute this model: {why}.");

        try
        {
            LoadBaseKernels(_w.IsMoe);
            _pSwiGlu = _vk.LoadEmbedded("elementwise_swiglu", 3, 4, writeBindingMask: 1u << 2);
            bool forceFp32 = kvPrecision == KvCachePrecision.Fp32 ||
                             string.Equals(Environment.GetEnvironmentVariable("GLACIER_FP32_KV"), "1", StringComparison.Ordinal);
            bool canQ8Kv = !forceFp32 && kvPrecision == KvCachePrecision.Q8_0 && !_w.IsMla && (_w.HeadDim & 31) == 0 &&
                           HasEmbeddedShader("gqa_prep_q8") && HasEmbeddedShader("gqa_decode_q8") &&
                           HasEmbeddedShader("gqa_prep_batch_q8") && HasEmbeddedShader("gqa_decode_batch_q8");
            bool canFp16Kv = !forceFp32 && !canQ8Kv &&
                             HasEmbeddedShader("gqa_prep_f16") && HasEmbeddedShader("gqa_decode_f16") &&
                             HasEmbeddedShader("gqa_prep_batch_f16") && HasEmbeddedShader("gqa_decode_batch_f16");
            _kvPrecision = canQ8Kv ? KvCachePrecision.Q8_0 : (canFp16Kv ? KvCachePrecision.Fp16 : KvCachePrecision.Fp32);
            string kvSuffix = _kvPrecision == KvCachePrecision.Q8_0 ? "_q8" : (_kvPrecision == KvCachePrecision.Fp16 ? "_f16" : "");
            _pGqaPrep = _vk.LoadEmbedded($"gqa_prep{kvSuffix}", 8, 40, writeBindingMask: (1u << 5) | (1u << 6) | (1u << 7));
            _pGqaDecode = _vk.LoadEmbedded($"gqa_decode{kvSuffix}", 4, 24, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            if (_kvPrecision == KvCachePrecision.Fp16 && _enableVkQ8Gemv &&
                _ctx.SupportsRequiredSubgroupSize32 && _ctx.SupportsSubgroupShuffle &&
                HasEmbeddedShader("gqa_decode_f16_q8"))
            {
                try { _pGqaDecodeF16Q8 = _vk.LoadEmbedded("gqa_decode_f16_q8", 5, 24, writeBindingMask: (1u << 3) | (1u << 4), requiredSubgroupSize: 32); }
                catch { _pGqaDecodeF16Q8 = null; }
                if (HasEmbeddedShader("gqa_decode_f16_q8_4h"))
                {
                    try { _pGqaDecodeF16Q8_4h = _vk.LoadEmbedded("gqa_decode_f16_q8_4h", 5, 24, writeBindingMask: (1u << 3) | (1u << 4), requiredSubgroupSize: 32); }
                    catch { _pGqaDecodeF16Q8_4h = null; }
                }
            }
            if (_w.IsMoe)
            {
                _pF32 = _vk.LoadEmbedded("f32_matvec", 3, 8, writeBindingMask: 1u << 2);
                _pTopk = _vk.LoadEmbedded("moe_topk", 3, 12, writeBindingMask: (1u << 1) | (1u << 2));
                _pComb = _vk.LoadEmbedded("moe_combine", 6, 12, writeBindingMask: 1u << 0);
                if (_pResRmsNormQ8 != null && HasEmbeddedShader("moe_combine_rmsnorm_q8"))
                {
                    try { _pMoeCombRmsNormQ8 = _vk.LoadEmbedded("moe_combine_rmsnorm_q8", 8, 12, writeBindingMask: (1u << 0) | (1u << 5) | (1u << 6) | (1u << 7)); }
                    catch { _pMoeCombRmsNormQ8 = null; }
                }
            }
            if (_w.ArchitectureFamily == UniversalArchitecture.Lfm2)
            {
                _pShortConv = _vk.LoadEmbedded("shortconv", 4, 8, writeBindingMask: (1u << 2) | (1u << 3));
            }
            if (_w.IsMla)
            {
                _pMlaPrep = _vk.LoadEmbedded("mla_prep", 6, 36, writeBindingMask: (1u << 3) | (1u << 4) | (1u << 5));
                _pMlaDecode = _vk.LoadEmbedded("mla_decode", 4, 24, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                if (_w.IsDsa)
                {
                    _pDsaTopk = _vk.LoadEmbedded("dsa_topk", 5, 16, writeBindingMask: (1u << 1) | (1u << 3));
                    _pMlaSparseDecode = _vk.LoadEmbedded("mla_sparse_decode", 5, 24, writeBindingMask: 1u << 4);
                }
            }

            int E = _w.EmbeddingLength;
            int nQ = _w.HeadCount;
            int nKv = _w.HeadCountKv;
            int hd = _w.HeadDim;
            int mlaKDim = _w.QkNopeHeadDim + _w.RopeDimensionCount;
            int mlaVDim = _w.ValueDim;
            int qDim = _w.IsMla ? nQ * mlaKDim : nQ * hd;
            int kvDim = nKv * hd;
            int attnOutDim = _w.IsMla ? nQ * mlaVDim : qDim;
            int ffnDim = _w.FeedForwardLength;
            float eps = _w.RmsNormEps;
            float attnScale = _w.AttentionScale > 0f ? _w.AttentionScale : (1.0f / MathF.Sqrt(hd));
            uint isNeox = (_w.ArchitectureFamily is UniversalArchitecture.Qwen or UniversalArchitecture.HybridSsm) ? 1u : 0u;
            bool useEmbedScale = _w.EmbeddingScale is > 0f and not 1f;
            bool useResidualScale = _w.ResidualScale is > 0f and not 1f;
            bool useLogitScale = _w.LogitScale is > 0f and not 1f;
            VulkanCompute.Kernel? pScale = (useEmbedScale || useResidualScale || useLogitScale)
                ? _vk.LoadEmbedded("gemma4_scale", 2, 12, writeBindingMask: 1u << 1)
                : null;

            _E = E; _nQ = nQ; _nKv = nKv; _hd = hd; _qDim = qDim; _kvDim = kvDim; _ffnDim = ffnDim;
            _nExp = _w.ExpertCount; _topK = _w.ExpertUsedCount;
            _moeF = _w.ExpertFeedForwardLength > 0 ? _w.ExpertFeedForwardLength : ffnDim;
            _shF = _w.ExpertSharedCount * _moeF;
            _eps = eps; _attnScale = attnScale; _isNeox = isNeox;
            _useEmbedScale = useEmbedScale; _useResidualScale = useResidualScale; _useLogitScale = useLogitScale; _pScale = pScale;
            _canBatch = !_w.IsMla && _w.ArchitectureFamily != UniversalArchitecture.Lfm2 &&
                        (!_w.IsMoe || ((_E & 3) == 0 && _nExp > 0 && _nExp <= 1024 && _topK > 0 && _topK <= 16));
            _batchMax = _w.IsMoe ? Math.Clamp(4096 / Math.Max(1, _topK), 64, 512) : 512;

            _dX = _vk.AllocDeviceOnly((long)E * 4);
            _dNorm = _vk.AllocDeviceOnly((long)E * 4);
            _dQ = _vk.AllocDeviceOnly((long)qDim * 4);
            _dK = _vk.AllocDeviceOnly((long)kvDim * 4);
            _dV = _vk.AllocDeviceOnly((long)kvDim * 4);
            _dQOut = _vk.AllocDeviceOnly((long)qDim * 4);
            _dAttnOut = _vk.AllocDeviceOnly((long)attnOutDim * 4);
            _dProj = _vk.AllocDeviceOnly((long)E * 4);
            _dGate = _vk.AllocDeviceOnly((long)ffnDim * 4);
            _dUp = _vk.AllocDeviceOnly((long)ffnDim * 4);
            _dLogits = _vk.AllocDeviceOnly((long)_vocab * 4);
            _dDummyNorm = AllocDeviceZero(4);

            int nExp = _w.ExpertCount;
            int topK = _w.ExpertUsedCount;
            int moeF = _w.ExpertFeedForwardLength;
            int shF = _w.ExpertSharedCount * moeF;
            VulkanCompute.GBuf? dRouterLogits = null, dIdx = null, dTw = null;
            VulkanCompute.GBuf? dMoeGate = null, dMoeUp = null, dMoeAct = null, dMoeDown = null;
            VulkanCompute.GBuf? dMoeActQ8Q = null, dMoeActQ8D = null;
            VulkanCompute.GBuf? dShGate = null, dShUp = null, dShAct = null, dShDown = null, dZeroE = null;
            VulkanCompute.GBuf? dKvA = null, dKvNormBuf = null, dKvB = null, dIdxQ = null, dIdxK = null, dIdxW = null, dTopIdx = null;
            VulkanCompute.GBuf? dScIn = null, dScOut = null;
            if (_w.ArchitectureFamily == UniversalArchitecture.Lfm2)
            {
                dScIn = _vk.AllocDeviceOnly((long)E * 3 * 4);
                dScOut = _vk.AllocDeviceOnly((long)E * 4);
            }
            if (_w.IsMla)
            {
                dKvA = _vk.AllocDeviceOnly((long)(_w.KvLoraRank + _w.RopeDimensionCount) * 4);
                dKvNormBuf = _vk.AllocDeviceOnly((long)_w.KvLoraRank * 4);
                dKvB = _vk.AllocDeviceOnly((long)nQ * (_w.QkNopeHeadDim + mlaVDim) * 4);
                if (_w.IsDsa)
                {
                    dIdxQ = _vk.AllocDeviceOnly((long)_w.DsaIndexHeadCount * _w.DsaIndexHeadDim * 4);
                    dIdxK = _vk.AllocDeviceOnly((long)_w.DsaIndexHeadDim * 4);
                    dIdxW = _vk.AllocDeviceOnly((long)_w.DsaIndexHeadCount * 4);
                    dTopIdx = _vk.AllocDeviceOnly((long)_w.DsaTopK * 4);
                }
            }
            if (_w.IsMoe)
            {
                dRouterLogits = _vk.AllocDeviceOnly((long)nExp * 4);
                dIdx = _vk.AllocDeviceOnly((long)topK * 4);
                dTw = _vk.AllocDeviceOnly((long)topK * 4);
                dMoeGate = _vk.AllocDeviceOnly((long)topK * moeF * 4);
                dMoeUp = _vk.AllocDeviceOnly((long)topK * moeF * 4);
                dMoeAct = _vk.AllocDeviceOnly((long)topK * moeF * 4);
                dMoeDown = _vk.AllocDeviceOnly((long)topK * E * 4);
                if (_enableVkQ8Gemv && _pQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct && (moeF & 31) == 0)
                {
                    long moeActPadded = Math.Max(32L, ((long)topK * moeF + 31L) & ~31L);
                    dMoeActQ8Q = _vk.AllocDeviceOnly(moeActPadded);
                    dMoeActQ8D = _vk.AllocDeviceOnly((moeActPadded >> 5) * 8L);
                }
                dZeroE = AllocDeviceZero((long)E * 4);
                if (shF > 0)
                {
                    dShGate = _vk.AllocDeviceOnly((long)shF * 4);
                    dShUp = _vk.AllocDeviceOnly((long)shF * 4);
                    dShAct = _vk.AllocDeviceOnly((long)shF * 4);
                }
                dShDown = _vk.AllocDeviceOnly((long)E * 4);
            }

            _dEmbd = UploadBytes(_w.EmbdWeight, GgufTypeSize(_w.EmbdType, (long)_vocab * E));
            _dOutNorm = UploadFloats(_w.OutNormWeight, E);
            _dOutput = UploadBytes(_w.OutWeight, GgufTypeSize(_w.OutType, (long)_vocab * E));

            _embedOps.Add(new Op
            {
                K = _pEmbed[QIdx(_w.EmbdType)],
                Set = _vk.MakeSet(_pEmbed[QIdx(_w.EmbdType)], _dEmbd, _dX),
                Push = [(uint)E, 0u],
                Gx = (uint)((E + 255) / 256),
                Patch = Patch.Token,
            });
            if (useEmbedScale)
                _embedOps.Add(new Op { K = pScale!, Set = _vk.MakeSet(pScale!, _dX, _dX), Push = [(uint)E, 0u, FBits(_w.EmbeddingScale)], Gx = (uint)((E + 255) / 256) });

            long maxQ8Single = Math.Max(E, Math.Max(qDim, Math.Max(attnOutDim, Math.Max(ffnDim, Math.Max(shF, _w.KvLoraRank)))));
            VulkanCompute.GBuf? dQ8Q = null, dQ8D = null;
            VulkanCompute.GBuf? dFfnActQ8Q = null, dFfnActQ8D = null;
            if (_enableVkQ8Gemv && _pQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct)
            {
                (dQ8Q, dQ8D) = AllocQ8Pair(maxQ8Single);
                if (Math.Max(ffnDim, shF) > 0)
                    (dFfnActQ8Q, dFfnActQ8D) = AllocQ8Pair(Math.Max(ffnDim, shF));
            }

            long kvBytes = _kvPrecision == KvCachePrecision.Q8_0
                ? (long)nKv * _maxSeqLen * (hd / 32) * 36L
                : (long)nKv * _maxSeqLen * hd * (_kvPrecision == KvCachePrecision.Fp16 ? 2L : 4L);
            bool canFuseNormQ8 = (E & 31) == 0 && dQ8Q != null && dQ8D != null && _pRmsNormQ8 != null;
            bool canFuseResNormQ8 = !useResidualScale && canFuseNormQ8 && _pResRmsNormQ8 != null;
            bool pendingProjResidual = false;
            bool pendingMoeCombine = false;
            VulkanCompute.GBuf? pendingMoeShDown = null;
            uint epsBits = FBits(eps);

            for (int i = 0; i < _w.BlockCount; i++)
            {
                var l = _w.Layers[i];
                var dAttnNorm = UploadFloats(l.AttnNormWeight, E);
                var dFfnNorm = UploadFloats(l.FfnNormWeight, E);
                var dAttnOut = l.AttnOutWeight != null ? UploadBytes(l.AttnOutWeight, GgufTypeSize(l.AttnOutType, (long)E * attnOutDim)) : null!;

                bool attnNormQuantized = false;
                if (pendingMoeCombine)
                {
                    _layerOps.Add(new Op { K = _pMoeCombRmsNormQ8!, Set = _vk.MakeSet(_pMoeCombRmsNormQ8!, _dX, dMoeDown!, dTw!, pendingMoeShDown!, dAttnNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, (uint)topK, epsBits], Gx = 1 });
                    attnNormQuantized = true;
                    pendingMoeCombine = false;
                }
                else if (pendingProjResidual)
                {
                    if (canFuseResNormQ8)
                    {
                        _layerOps.Add(new Op { K = _pResRmsNormQ8!, Set = _vk.MakeSet(_pResRmsNormQ8!, _dX, _dProj, dAttnNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, epsBits], Gx = 1 });
                        attnNormQuantized = true;
                    }
                    else
                    {
                        AddVec(_layerOps, _pAdd, _dX, _dProj, _dX, E);
                        if (canFuseNormQ8)
                        {
                            _layerOps.Add(new Op { K = _pRmsNormQ8!, Set = _vk.MakeSet(_pRmsNormQ8!, _dX, dAttnNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, epsBits], Gx = 1 });
                            attnNormQuantized = true;
                        }
                        else
                        {
                            AddRmsNorm(_layerOps, _dX, dAttnNorm, _dNorm, E, eps);
                        }
                    }
                    pendingProjResidual = false;
                }
                else if (canFuseNormQ8)
                {
                    _layerOps.Add(new Op { K = _pRmsNormQ8!, Set = _vk.MakeSet(_pRmsNormQ8!, _dX, dAttnNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, epsBits], Gx = 1 });
                    attnNormQuantized = true;
                }
                else
                {
                    AddRmsNorm(_layerOps, _dX, dAttnNorm, _dNorm, E, eps);
                }
                if (l.SsmConv1dWeight != null && l.SsmOutWeight != null)
                {
                    _hasUnsupportedPrefixState = true;
                    int scK = Math.Max(1, _w.SsmConvKernel > 0 ? _w.SsmConvKernel : 3);
                    var dInW = UploadBytes(l.QkvWeight, GgufTypeSize(l.QkvType, (long)E * 3 * E));
                    var dConvW = UploadFloats(l.SsmConv1dWeight, E * scK);
                    var dConvSt = AllocStateZero((long)E * Math.Max(1, scK - 1) * 4);
                    var dOutW = UploadBytes(l.SsmOutWeight, GgufTypeSize(l.SsmOutType, (long)E * E));
                    AddQmv(_layerOps, l.QkvType, dInW, _dNorm, dScIn!, E, E * 3);
                    _layerOps.Add(new Op { K = _pShortConv!, Set = _vk.MakeSet(_pShortConv!, dScIn!, dConvW, dConvSt, dScOut!), Push = [(uint)E, (uint)scK], Gx = (uint)((E + 255) / 256) });
                    AddQmv(_layerOps, l.SsmOutType, dOutW, dScOut!, _dProj, E, E);
                }
                else if (_w.IsMla)
                {
                    int kvMqaDim = _w.KvLoraRank + _w.RopeDimensionCount;
                    int decompKvDim = nQ * (_w.QkNopeHeadDim + mlaVDim);
                    var dQ = UploadBytes(l.QWeight, GgufTypeSize(l.QType, (long)qDim * E));
                    var dKvAMqa = UploadBytes(l.AttnKvAMqaWeight, GgufTypeSize(l.AttnKvAMqaType, (long)kvMqaDim * E));
                    var dKvANorm = UploadFloats(l.AttnKvANormWeight, _w.KvLoraRank);
                    var dKvBW = UploadBytes(l.AttnKvBWeight, GgufTypeSize(l.AttnKvBType, (long)decompKvDim * _w.KvLoraRank));
                    var mlaKCache = _vk.AllocDeviceOnly((long)nQ * _maxSeqLen * mlaKDim * 4);
                    var mlaVCache = _vk.AllocDeviceOnly((long)nQ * _maxSeqLen * mlaVDim * 4);

                    AddQmv(_layerOps, l.QType, dQ, _dNorm, _dQ, E, qDim);
                    if (l.QBias != null)
                    {
                        var dQBias = UploadFloats(l.QBias, qDim);
                        AddVec(_layerOps, _pAdd, _dQ, dQBias, _dQ, qDim);
                    }
                    AddQmv(_layerOps, l.AttnKvAMqaType, dKvAMqa, _dNorm, dKvA!, E, kvMqaDim);
                    AddRmsNorm(_layerOps, dKvA!, dKvANorm, dKvNormBuf!, _w.KvLoraRank, eps);
                    AddQmv(_layerOps, l.AttnKvBType, dKvBW, dKvNormBuf!, dKvB!, _w.KvLoraRank, decompKvDim);
                    _layerOps.Add(new Op
                    {
                        K = _pMlaPrep!,
                        Set = _vk.MakeSet(_pMlaPrep!, _dQ, dKvB!, dKvA!, _dQOut, mlaKCache, mlaVCache),
                        Push = [0u, (uint)nQ, (uint)_maxSeqLen, (uint)_w.QkNopeHeadDim, (uint)_w.RopeDimensionCount, (uint)mlaVDim, (uint)_w.KvLoraRank, isNeox, FBits(_w.RopeFreqBase)],
                        Gx = (uint)nQ,
                        Patch = Patch.Pos,
                    });
                    float mlaScale = 1.0f / MathF.Sqrt(mlaKDim);
                    if (l.IsDsa)
                    {
                        int nIdxH = _w.DsaIndexHeadCount;
                        int idxD = _w.DsaIndexHeadDim;
                        int dsaK = _w.DsaTopK;
                        var dIdxQW = UploadBytes(l.AttnIdxQWeight, GgufTypeSize(l.AttnIdxQType, (long)nIdxH * idxD * E));
                        var dIdxKW = UploadBytes(l.AttnIdxKWeight, GgufTypeSize(l.AttnIdxKType, (long)idxD * E));
                        var dIdxWW = UploadBytes(l.AttnIdxWWeight, GgufTypeSize(l.AttnIdxWType, (long)nIdxH * E));
                        var dIdxKCache = _vk.AllocDeviceOnly((long)_maxSeqLen * idxD * 4);
                        // Compute indexer Q, K (for current token in dIdxK scratch; dsa_topk stores it into dIdxKCache[curPos]), and head weights
                        AddQmv(_layerOps, l.AttnIdxQType, dIdxQW, _dNorm, dIdxQ!, E, nIdxH * idxD);
                        AddQmv(_layerOps, l.AttnIdxKType, dIdxKW, _dNorm, dIdxK!, E, idxD);
                        AddQmv(_layerOps, l.AttnIdxWType, dIdxWW, _dNorm, dIdxW!, E, nIdxH);
                        _layerOps.Add(new Op
                        {
                            K = _pDsaTopk!,
                            Set = _vk.MakeSet(_pDsaTopk!, dIdxQ!, dIdxKCache, dIdxW!, dTopIdx!, dIdxK!),
                            Push = [0u, (uint)nIdxH, (uint)idxD, (uint)dsaK],
                            Gx = 1,
                            Patch = Patch.KvLen,
                        });
                        _layerOps.Add(new Op
                        {
                            K = _pMlaSparseDecode!,
                            Set = _vk.MakeSet(_pMlaSparseDecode!, _dQOut, mlaKCache, mlaVCache, dTopIdx!, _dAttnOut),
                            Push = [0u, (uint)nQ, (uint)_maxSeqLen, (uint)mlaKDim, (uint)mlaVDim, FBits(mlaScale)],
                            Gx = (uint)nQ,
                            Patch = Patch.DsaSel,
                        });
                    }
                    else
                    {
                        _layerOps.Add(new Op
                        {
                            K = _pMlaDecode!,
                            Set = _vk.MakeSet(_pMlaDecode!, _dQOut, mlaKCache, mlaVCache, _dAttnOut),
                            Push = [0u, (uint)nQ, (uint)_maxSeqLen, (uint)mlaKDim, (uint)mlaVDim, FBits(mlaScale)],
                            Gx = (uint)nQ,
                            Patch = Patch.KvLen,
                        });
                    }
                    AddQmv(_layerOps, l.AttnOutType, dAttnOut, _dAttnOut, _dProj, attnOutDim, E);
                    if (l.AttnOutBias != null)
                    {
                        var dAttnOutBias = UploadFloats(l.AttnOutBias, E);
                        AddVec(_layerOps, _pAdd, _dProj, dAttnOutBias, _dProj, E);
                    }
                }
                else
                {
                    var dQNorm = l.AttnQNormWeight != null ? UploadFloats(l.AttnQNormWeight, hd) : _dDummyNorm;
                    var dKNorm = l.AttnKNormWeight != null ? UploadFloats(l.AttnKNormWeight, hd) : _dDummyNorm;
                    var kCache = _vk.AllocDeviceOnly(kvBytes);
                    var vCache = _vk.AllocDeviceOnly(kvBytes);
                    long headRowBytes = _kvPrecision == KvCachePrecision.Q8_0
                        ? (hd / 32L) * 36L
                        : (long)hd * (_kvPrecision == KvCachePrecision.Fp16 ? 2L : 4L);
                    _gqaKvLayers.Add(new VulkanKvPrefixSlotCache.LayerKvDesc(kCache, vCache, nKv, headRowBytes));
                    VulkanCompute.GBuf dQ, dK, dV;
                    VulkanCompute.GBuf? dQBias = null, dKBias = null, dVBias = null, dAttnOutBias = null;
                    GgufType qType, kType, vType;

                    if (l.HasFusedQkv)
                    {
                        long rowBytes = GgufTypes.GetRowBytes(l.QkvType, E);
                        dQ = UploadBytes(l.QkvWeight, (long)qDim * rowBytes);
                        dK = UploadBytes(l.QkvWeight + (long)qDim * rowBytes, (long)kvDim * rowBytes);
                        dV = UploadBytes(l.QkvWeight + (long)(qDim + kvDim) * rowBytes, (long)kvDim * rowBytes);
                        qType = kType = vType = l.QkvType;

                        if (!attnNormQuantized && CanUseQ8Gemv(l.QkvType, E)) AddQuantQ8(_layerOps, _dNorm, dQ8Q!, dQ8D!, E);
                        AddQmv(_layerOps, l.QkvType, dQ, _dNorm, _dQ, E, qDim, dQ8Q, dQ8D);
                        AddQmv(_layerOps, l.QkvType, dK, _dNorm, _dK, E, kvDim, dQ8Q, dQ8D);
                        AddQmv(_layerOps, l.QkvType, dV, _dNorm, _dV, E, kvDim, dQ8Q, dQ8D);
                    }
                    else
                    {
                        dQ = UploadBytes(l.QWeight, GgufTypeSize(l.QType, (long)qDim * E));
                        dK = UploadBytes(l.KWeight, GgufTypeSize(l.KType, (long)kvDim * E));
                        dV = UploadBytes(l.VWeight, GgufTypeSize(l.VType, (long)kvDim * E));
                        qType = l.QType; kType = l.KType; vType = l.VType;

                        if (!attnNormQuantized && (CanUseQ8Gemv(l.QType, E) || CanUseQ8Gemv(l.KType, E) || CanUseQ8Gemv(l.VType, E)))
                            AddQuantQ8(_layerOps, _dNorm, dQ8Q!, dQ8D!, E);
                        AddQmv(_layerOps, l.QType, dQ, _dNorm, _dQ, E, qDim, dQ8Q, dQ8D);
                        AddQmv(_layerOps, l.KType, dK, _dNorm, _dK, E, kvDim, dQ8Q, dQ8D);
                        AddQmv(_layerOps, l.VType, dV, _dNorm, _dV, E, kvDim, dQ8Q, dQ8D);
                    }

                    if (l.QkvBias != null)
                    {
                        dQBias = UploadFloats(l.QkvBias, qDim); AddVec(_layerOps, _pAdd, _dQ, dQBias, _dQ, qDim);
                        dKBias = UploadFloats(l.QkvBias + qDim, kvDim); AddVec(_layerOps, _pAdd, _dK, dKBias, _dK, kvDim);
                        dVBias = UploadFloats(l.QkvBias + qDim + kvDim, kvDim); AddVec(_layerOps, _pAdd, _dV, dVBias, _dV, kvDim);
                    }
                    else
                    {
                        if (l.QBias != null) { dQBias = UploadFloats(l.QBias, qDim); AddVec(_layerOps, _pAdd, _dQ, dQBias, _dQ, qDim); }
                        if (l.KBias != null) { dKBias = UploadFloats(l.KBias, kvDim); AddVec(_layerOps, _pAdd, _dK, dKBias, _dK, kvDim); }
                        if (l.VBias != null) { dVBias = UploadFloats(l.VBias, kvDim); AddVec(_layerOps, _pAdd, _dV, dVBias, _dV, kvDim); }
                    }

                    uint hasQkNorm = (l.AttnQNormWeight != null && l.AttnKNormWeight != null) ? 1u : 0u;
                    _layerOps.Add(new Op
                    {
                        K = _pGqaPrep,
                        Set = _vk.MakeSet(_pGqaPrep, _dQ, _dK, _dV, dQNorm, dKNorm, _dQOut, kCache, vCache),
                        Push = [0u, (uint)nQ, (uint)nKv, (uint)_maxSeqLen, (uint)hd, (uint)_w.RopeDimensionCount, hasQkNorm, isNeox, FBits(eps), FBits(_w.RopeFreqBase)],
                        Gx = (uint)(nQ + 2 * nKv),
                        Patch = Patch.Pos,
                    });
                    if (_pGqaDecodeF16Q8_4h != null && hd == 128 && (nQ % nKv) == 0 && ((nQ / nKv) & 3) == 0 &&
                        ((nQ / 4) >= 12 || E >= 4096 || (nQ / nKv) >= 8 || Environment.GetEnvironmentVariable("GLACIER_VK_GQA_4H") == "1") &&
                        dQ8Q != null && dQ8D != null && CanUseQ8Gemv(l.AttnOutType, qDim))
                    {
                        _layerOps.Add(new Op
                        {
                            K = _pGqaDecodeF16Q8_4h,
                            Set = _vk.MakeSet(_pGqaDecodeF16Q8_4h, _dQOut, kCache, vCache, dQ8Q, dQ8D),
                            Push = [0u, (uint)nQ, (uint)nKv, (uint)_maxSeqLen, (uint)hd, FBits(attnScale)],
                            Gx = (uint)(nQ / 4),
                            Patch = Patch.KvLen,
                        });
                    }
                    else if (_pGqaDecodeF16Q8 != null && hd == 128 && (nQ % nKv) == 0 && ((nQ / nKv) & 1) == 0 &&
                        dQ8Q != null && dQ8D != null && CanUseQ8Gemv(l.AttnOutType, qDim))
                    {
                        _layerOps.Add(new Op
                        {
                            K = _pGqaDecodeF16Q8,
                            Set = _vk.MakeSet(_pGqaDecodeF16Q8, _dQOut, kCache, vCache, dQ8Q, dQ8D),
                            Push = [0u, (uint)nQ, (uint)nKv, (uint)_maxSeqLen, (uint)hd, FBits(attnScale)],
                            Gx = (uint)(nQ / 2),
                            Patch = Patch.KvLen,
                        });
                    }
                    else
                    {
                        _layerOps.Add(new Op
                        {
                            K = _pGqaDecode,
                            Set = _vk.MakeSet(_pGqaDecode, _dQOut, kCache, vCache, _dAttnOut),
                            Push = [0u, (uint)nQ, (uint)nKv, (uint)_maxSeqLen, (uint)hd, FBits(attnScale)],
                            Gx = (uint)nQ,
                            Patch = Patch.KvLen,
                        });
                        if (CanUseQ8Gemv(l.AttnOutType, qDim)) AddQuantQ8(_layerOps, _dAttnOut, dQ8Q!, dQ8D!, qDim);
                    }
                    AddQmv(_layerOps, l.AttnOutType, dAttnOut, _dAttnOut, _dProj, qDim, E, dQ8Q, dQ8D);
                    if (l.AttnOutBias != null)
                    {
                        dAttnOutBias = UploadFloats(l.AttnOutBias, E);
                        AddVec(_layerOps, _pAdd, _dProj, dAttnOutBias, _dProj, E);
                    }

                    if (_canBatch)
                    {
                        _batchLayers.Add(new LayerBatchRef
                        {
                            AttnNorm = dAttnNorm, FfnNorm = dFfnNorm,
                            Q = dQ, K = dK, V = dV, AttnOut = dAttnOut,
                            QNorm = dQNorm, KNorm = dKNorm,
                            QBias = dQBias, KBias = dKBias, VBias = dVBias, AttnOutBias = dAttnOutBias,
                            KCache = kCache, VCache = vCache,
                            QType = qType, KType = kType, VType = vType, AttnOutType = l.AttnOutType,
                            HasQkNorm = hasQkNorm
                        });
                    }
                }
                bool ffnNormQuantized = false;
                if (canFuseResNormQ8)
                {
                    _layerOps.Add(new Op { K = _pResRmsNormQ8!, Set = _vk.MakeSet(_pResRmsNormQ8!, _dX, _dProj, dFfnNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, epsBits], Gx = 1 });
                    ffnNormQuantized = true;
                }
                else
                {
                    if (useResidualScale)
                        _layerOps.Add(new Op { K = pScale!, Set = _vk.MakeSet(pScale!, _dProj, _dProj), Push = [(uint)E, 0u, FBits(_w.ResidualScale)], Gx = (uint)((E + 255) / 256) });
                    AddVec(_layerOps, _pAdd, _dX, _dProj, _dX, E);
                    if (canFuseNormQ8)
                    {
                        _layerOps.Add(new Op { K = _pRmsNormQ8!, Set = _vk.MakeSet(_pRmsNormQ8!, _dX, dFfnNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, epsBits], Gx = 1 });
                        ffnNormQuantized = true;
                    }
                    else
                    {
                        AddRmsNorm(_layerOps, _dX, dFfnNorm, _dNorm, E, eps);
                    }
                }
                if (l.IsMoe)
                {
                    var dRouter = UploadFloats(l.FfnGateInpWeight, nExp * E);
                    long gateSlice = GgufTypeSize(l.FfnGateExpsType, (long)moeF * E);
                    long upSlice = GgufTypeSize(l.FfnUpExpsType, (long)moeF * E);
                    long downSlice = GgufTypeSize(l.FfnDownExpsType, (long)E * moeF);
                    var dGateE = UploadBytes(l.FfnGateExpsWeight, gateSlice * nExp);
                    var dUpE = UploadBytes(l.FfnUpExpsWeight, upSlice * nExp);
                    var dDownE = UploadBytes(l.FfnDownExpsWeight, downSlice * nExp);

                    bool hasShExp = l.FfnGateShexpWeight != null && shF > 0;
                    bool needNormQ8Moe = !ffnNormQuantized && dQ8Q != null && dQ8D != null &&
                        (CanUseMoeQ8GuSwigluQ8(l.FfnGateExpsType, l.FfnUpExpsType, E, moeF) ||
                         CanUseMoeQ8GateUpSwiglu(l.FfnGateExpsType, l.FfnUpExpsType, E) ||
                         CanUseMoeQ8(l.FfnGateExpsType, E) || CanUseMoeQ8(l.FfnUpExpsType, E) ||
                         (hasShExp && (CanUseQ8GuSwigluQ8(l.FfnGateShexpType, l.FfnUpShexpType, E, shF) ||
                                       CanUseQ8Gemv(l.FfnGateShexpType, E) || CanUseQ8Gemv(l.FfnUpShexpType, E))));

                    _layerOps.Add(new Op { K = _pF32!, Set = _vk.MakeSet(_pF32!, dRouter, _dNorm, dRouterLogits!), Push = [(uint)E, (uint)nExp], Gx = (uint)((nExp + 3) / 4) });
                    _layerOps.Add(new Op { K = _pTopk!, Set = _vk.MakeSet(_pTopk!, dRouterLogits!, dIdx!, dTw!), Push = [(uint)nExp, (uint)topK, _w.NormTopK ? 1u : 0u], Gx = 1 });
                    if (needNormQ8Moe) AddQuantQ8(_layerOps, _dNorm, dQ8Q!, dQ8D!, E);

                    bool moeActQuantized = false;
                    if (dQ8Q != null && dQ8D != null && dMoeActQ8Q != null && dMoeActQ8D != null &&
                        CanUseMoeQ8GuSwigluQ8(l.FfnGateExpsType, l.FfnUpExpsType, E, moeF) &&
                        CanUseMoeQ8(l.FfnDownExpsType, moeF))
                    {
                        var kGuQ8 = _pMoeQ8GuSwigluQ8[QIdx(l.FfnGateExpsType)]!;
                        _layerOps.Add(new Op { K = kGuQ8, Set = _vk.MakeSet(kGuQ8, dGateE, dUpE, dQ8Q, dQ8D, dMoeActQ8Q, dMoeActQ8D, dIdx!), Push = [(uint)E, (uint)moeF, (uint)gateSlice], Gx = (uint)(moeF >> 5), Gy = (uint)topK });
                        moeActQuantized = true;
                    }
                    else if (dQ8Q != null && dQ8D != null && CanUseMoeQ8GateUpSwiglu(l.FfnGateExpsType, l.FfnUpExpsType, E))
                    {
                        var kFusedGu = _pMoeQ8GateUpSwiglu[QIdx(l.FfnGateExpsType)]!;
                        _layerOps.Add(new Op { K = kFusedGu, Set = _vk.MakeSet(kFusedGu, dGateE, dUpE, dQ8Q, dQ8D, dMoeAct!, dIdx!), Push = [(uint)E, (uint)moeF, (uint)gateSlice], Gx = (uint)((moeF + 3) / 4), Gy = (uint)topK });
                    }
                    else
                    {
                        AddMoeMv(_layerOps, l.FfnGateExpsType, dGateE, dIdx!, _dNorm, dMoeGate!, E, moeF, gateSlice, 0, topK, dQ8Q, dQ8D);
                        AddMoeMv(_layerOps, l.FfnUpExpsType, dUpE, dIdx!, _dNorm, dMoeUp!, E, moeF, upSlice, 0, topK, dQ8Q, dQ8D);
                        AddVec(_layerOps, _pSwiGlu, dMoeGate!, dMoeUp!, dMoeAct!, topK * moeF);
                    }
                    if (dMoeActQ8Q != null && dMoeActQ8D != null && CanUseMoeQ8(l.FfnDownExpsType, moeF))
                    {
                        if (!moeActQuantized)
                            _layerOps.Add(new Op { K = _pQuantQ8_1!, Set = _vk.MakeSet(_pQuantQ8_1!, dMoeAct!, dMoeActQ8Q, dMoeActQ8D), Push = [(uint)moeF, (uint)topK], Gx = (uint)(((topK * (moeF >> 5)) + 31) / 32) });
                        AddMoeMv(_layerOps, l.FfnDownExpsType, dDownE, dIdx!, dMoeAct!, dMoeDown!, moeF, E, downSlice, moeF, topK, dMoeActQ8Q, dMoeActQ8D);
                    }
                    else
                    {
                        AddMoeMv(_layerOps, l.FfnDownExpsType, dDownE, dIdx!, dMoeAct!, dMoeDown!, moeF, E, downSlice, moeF, topK);
                    }

                    VulkanCompute.GBuf? dSgW = null, dSuW = null, dSdW = null;
                    if (hasShExp)
                    {
                        dSgW = UploadBytes(l.FfnGateShexpWeight, GgufTypeSize(l.FfnGateShexpType, (long)shF * E));
                        dSuW = UploadBytes(l.FfnUpShexpWeight, GgufTypeSize(l.FfnUpShexpType, (long)shF * E));
                        dSdW = UploadBytes(l.FfnDownShexpWeight, GgufTypeSize(l.FfnDownShexpType, (long)E * shF));
                        if (dQ8Q != null && dQ8D != null && dFfnActQ8Q != null && dFfnActQ8D != null &&
                            CanUseQ8GuSwigluQ8(l.FfnGateShexpType, l.FfnUpShexpType, E, shF) &&
                            CanUseQ8Gemv(l.FfnDownShexpType, shF))
                        {
                            var kShGuQ8 = _pQmvQ8GuSwigluQ8[QIdx(l.FfnGateShexpType)]!;
                            _layerOps.Add(new Op { K = kShGuQ8, Set = _vk.MakeSet(kShGuQ8, dSgW, dSuW, dQ8Q, dQ8D, dFfnActQ8Q, dFfnActQ8D), Push = [(uint)E, (uint)shF], Gx = (uint)(shF >> 5) });
                            AddQmv(_layerOps, l.FfnDownShexpType, dSdW, dShAct!, dShDown!, shF, E, dFfnActQ8Q, dFfnActQ8D);
                        }
                        else
                        {
                            AddQmv(_layerOps, l.FfnGateShexpType, dSgW, _dNorm, dShGate!, E, shF, dQ8Q, dQ8D);
                            AddQmv(_layerOps, l.FfnUpShexpType, dSuW, _dNorm, dShUp!, E, shF, dQ8Q, dQ8D);
                            if (_pSwiGluQ8 != null && (shF & 31) == 0 && dFfnActQ8Q != null && dFfnActQ8D != null && CanUseQ8Gemv(l.FfnDownShexpType, shF))
                            {
                                _layerOps.Add(new Op { K = _pSwiGluQ8, Set = _vk.MakeSet(_pSwiGluQ8, dShGate!, dShUp!, dFfnActQ8Q, dFfnActQ8D), Push = [(uint)shF], Gx = (uint)(((shF >> 5) + 31) / 32) });
                                AddQmv(_layerOps, l.FfnDownShexpType, dSdW, dShAct!, dShDown!, shF, E, dFfnActQ8Q, dFfnActQ8D);
                            }
                            else
                            {
                                AddVec(_layerOps, _pSwiGlu, dShGate!, dShUp!, dShAct!, shF);
                                if (CanUseQ8Gemv(l.FfnDownShexpType, shF)) AddQuantQ8(_layerOps, dShAct!, dQ8Q!, dQ8D!, shF);
                                AddQmv(_layerOps, l.FfnDownShexpType, dSdW, dShAct!, dShDown!, shF, E, dQ8Q, dQ8D);
                            }
                        }
                    }
                    bool hasShGate = l.FfnGateInpShexpWeight != null;
                    var dShGateInp = hasShGate ? UploadFloats(l.FfnGateInpShexpWeight, E) : dZeroE!;
                    var moeShDownBuf = hasShExp ? dShDown! : dZeroE!;
                    if (!hasShGate && canFuseResNormQ8 && _pMoeCombRmsNormQ8 != null && (E & 31) == 0 && dQ8Q != null && dQ8D != null)
                    {
                        pendingMoeCombine = true;
                        pendingMoeShDown = moeShDownBuf;
                    }
                    else
                    {
                        _layerOps.Add(new Op
                        {
                            K = _pComb!,
                            Set = _vk.MakeSet(_pComb!, _dX, _dNorm, dShGateInp, dMoeDown!, dTw!, moeShDownBuf),
                            Push = [(uint)E, (uint)topK, hasShGate ? 1u : 0u],
                            Gx = hasShGate ? 1u : (uint)((E + 255) / 256),
                        });
                    }
                    pendingProjResidual = false;

                    if (_canBatch && _batchLayers.Count > i)
                    {
                        var bl = _batchLayers[i];
                        bl.IsMoe = true;
                        bl.Router = dRouter;
                        bl.GateE = dGateE; bl.UpE = dUpE; bl.DownE = dDownE;
                        bl.GateExpsType = l.FfnGateExpsType; bl.UpExpsType = l.FfnUpExpsType; bl.DownExpsType = l.FfnDownExpsType;
                        bl.GateSlice = gateSlice; bl.UpSlice = upSlice; bl.DownSlice = downSlice;
                        bl.HasShExp = hasShExp; bl.HasShGate = hasShGate; bl.ShGateInp = dShGateInp;
                        if (hasShExp)
                        {
                            bl.ShGate = dSgW; bl.ShUp = dSuW; bl.ShDown = dSdW;
                            bl.ShGateType = l.FfnGateShexpType; bl.ShUpType = l.FfnUpShexpType; bl.ShDownType = l.FfnDownShexpType;
                        }
                    }
                }
                else
                {
                    GgufType gateUpType = l.HasFusedGateUp ? l.FfnUpType : l.FfnGateType;
                    VulkanCompute.GBuf dGateW, dUpW, dDownW;
                    if (l.HasFusedGateUp)
                    {
                        long rowBytes = GgufTypes.GetRowBytes(l.FfnUpType, E);
                        dGateW = UploadBytes(l.FfnUpWeight, (long)ffnDim * rowBytes);
                        dUpW = UploadBytes(l.FfnUpWeight + (long)ffnDim * rowBytes, (long)ffnDim * rowBytes);
                    }
                    else
                    {
                        dGateW = UploadBytes(l.FfnGateWeight, GgufTypeSize(l.FfnGateType, (long)ffnDim * E));
                        dUpW = UploadBytes(l.FfnUpWeight, GgufTypeSize(l.FfnUpType, (long)ffnDim * E));
                    }
                    dDownW = UploadBytes(l.FfnDownWeight, GgufTypeSize(l.FfnDownType, (long)E * ffnDim));

                    VulkanCompute.GBuf? dGateBias = null, dUpBias = null;
                    if (l.FfnUpBias == null && dQ8Q != null && dQ8D != null && dFfnActQ8Q != null && dFfnActQ8D != null &&
                        CanUseQ8GuSwigluQ8(gateUpType, l.FfnUpType, E, ffnDim) &&
                        CanUseQ8Gemv(l.FfnDownType, ffnDim))
                    {
                        if (!ffnNormQuantized)
                            AddQuantQ8(_layerOps, _dNorm, dQ8Q, dQ8D, E);
                        var kGuQ8 = _pQmvQ8GuSwigluQ8[QIdx(gateUpType)]!;
                        _layerOps.Add(new Op { K = kGuQ8, Set = _vk.MakeSet(kGuQ8, dGateW, dUpW, dQ8Q, dQ8D, dFfnActQ8Q, dFfnActQ8D), Push = [(uint)E, (uint)ffnDim], Gx = (uint)(ffnDim >> 5) });
                        AddQmv(_layerOps, l.FfnDownType, dDownW, _dGate, _dProj, ffnDim, E, dFfnActQ8Q, dFfnActQ8D);
                    }
                    else
                    {
                        if (!ffnNormQuantized && (CanUseQ8Gemv(gateUpType, E) || CanUseQ8Gemv(l.FfnUpType, E)))
                            AddQuantQ8(_layerOps, _dNorm, dQ8Q!, dQ8D!, E);
                        AddQmv(_layerOps, gateUpType, dGateW, _dNorm, _dGate, E, ffnDim, dQ8Q, dQ8D);
                        AddQmv(_layerOps, l.FfnUpType, dUpW, _dNorm, _dUp, E, ffnDim, dQ8Q, dQ8D);
                        if (l.FfnUpBias != null)
                        {
                            dGateBias = UploadFloats(l.FfnUpBias, ffnDim); AddVec(_layerOps, _pAdd, _dGate, dGateBias, _dGate, ffnDim);
                            dUpBias = UploadFloats(l.FfnUpBias + ffnDim, ffnDim); AddVec(_layerOps, _pAdd, _dUp, dUpBias, _dUp, ffnDim);
                        }
                        if (l.FfnUpBias == null && _pSwiGluQ8 != null && (ffnDim & 31) == 0 && dQ8Q != null && dQ8D != null && CanUseQ8Gemv(l.FfnDownType, ffnDim))
                        {
                            _layerOps.Add(new Op { K = _pSwiGluQ8, Set = _vk.MakeSet(_pSwiGluQ8, _dGate, _dUp, dQ8Q, dQ8D), Push = [(uint)ffnDim], Gx = (uint)(((ffnDim >> 5) + 31) / 32) });
                        }
                        else
                        {
                            AddVec(_layerOps, _pSwiGlu, _dGate, _dUp, _dGate, ffnDim);
                            if (CanUseQ8Gemv(l.FfnDownType, ffnDim)) AddQuantQ8(_layerOps, _dGate, dQ8Q!, dQ8D!, ffnDim);
                        }
                        AddQmv(_layerOps, l.FfnDownType, dDownW, _dGate, _dProj, ffnDim, E, dQ8Q, dQ8D);
                    }
                    if (canFuseResNormQ8)
                    {
                        pendingProjResidual = true;
                    }
                    else
                    {
                        if (useResidualScale)
                            _layerOps.Add(new Op { K = pScale!, Set = _vk.MakeSet(pScale!, _dProj, _dProj), Push = [(uint)E, 0u, FBits(_w.ResidualScale)], Gx = (uint)((E + 255) / 256) });
                        AddVec(_layerOps, _pAdd, _dX, _dProj, _dX, E);
                        pendingProjResidual = false;
                    }

                    if (_canBatch && _batchLayers.Count > i)
                    {
                        var bl = _batchLayers[i];
                        bl.Gate = dGateW; bl.Up = dUpW; bl.Down = dDownW;
                        bl.GateBias = dGateBias; bl.UpBias = dUpBias;
                        bl.GateType = gateUpType; bl.UpType = l.FfnUpType; bl.DownType = l.FfnDownType;
                    }
                }
            }

            bool outNormQuantized = false;
            if (pendingMoeCombine)
            {
                _finalOps.Add(new Op { K = _pMoeCombRmsNormQ8!, Set = _vk.MakeSet(_pMoeCombRmsNormQ8!, _dX, dMoeDown!, dTw!, pendingMoeShDown!, _dOutNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, (uint)topK, epsBits], Gx = 1 });
                outNormQuantized = true;
            }
            else if (pendingProjResidual)
            {
                if (canFuseResNormQ8)
                {
                    _finalOps.Add(new Op { K = _pResRmsNormQ8!, Set = _vk.MakeSet(_pResRmsNormQ8!, _dX, _dProj, _dOutNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, epsBits], Gx = 1 });
                    outNormQuantized = true;
                }
                else
                {
                    AddVec(_finalOps, _pAdd, _dX, _dProj, _dX, E);
                    if (canFuseNormQ8)
                    {
                        _finalOps.Add(new Op { K = _pRmsNormQ8!, Set = _vk.MakeSet(_pRmsNormQ8!, _dX, _dOutNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, epsBits], Gx = 1 });
                        outNormQuantized = true;
                    }
                    else
                    {
                        AddRmsNorm(_finalOps, _dX, _dOutNorm, _dNorm, E, eps);
                    }
                }
            }
            else if (canFuseNormQ8)
            {
                _finalOps.Add(new Op { K = _pRmsNormQ8!, Set = _vk.MakeSet(_pRmsNormQ8!, _dX, _dOutNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, epsBits], Gx = 1 });
                outNormQuantized = true;
            }
            else
            {
                AddRmsNorm(_finalOps, _dX, _dOutNorm, _dNorm, E, eps);
            }
            if (!outNormQuantized && CanUseQ8Gemv(_w.OutType, E)) AddQuantQ8(_finalOps, _dNorm, dQ8Q!, dQ8D!, E);
            AddQmv(_finalOps, _w.OutType, _dOutput, _dNorm, _dLogits, E, _vocab, dQ8Q, dQ8D);
            if (useLogitScale)
                _finalOps.Add(new Op { K = pScale!, Set = _vk.MakeSet(pScale!, _dLogits, _dLogits), Push = [(uint)_vocab, 0u, FBits(1.0f / _w.LogitScale)], Gx = (uint)((_vocab + 255) / 256) });

            // Batched prefill already wrote the last layer's residual/MoE combine into _bX -> _dX;
            // using _finalOps here would re-add stale _dProj / dMoeDown from the previous decode step.
            bool batchOutNormQuantized = false;
            if (canFuseNormQ8)
            {
                _batchFinalOps.Add(new Op { K = _pRmsNormQ8!, Set = _vk.MakeSet(_pRmsNormQ8!, _dX, _dOutNorm, _dNorm, dQ8Q!, dQ8D!), Push = [(uint)E, epsBits], Gx = 1 });
                batchOutNormQuantized = true;
            }
            else
            {
                AddRmsNorm(_batchFinalOps, _dX, _dOutNorm, _dNorm, E, eps);
            }
            if (!batchOutNormQuantized && CanUseQ8Gemv(_w.OutType, E)) AddQuantQ8(_batchFinalOps, _dNorm, dQ8Q!, dQ8D!, E);
            AddQmv(_batchFinalOps, _w.OutType, _dOutput, _dNorm, _dLogits, E, _vocab, dQ8Q, dQ8D);
            if (useLogitScale)
                _batchFinalOps.Add(new Op { K = pScale!, Set = _vk.MakeSet(pScale!, _dLogits, _dLogits), Push = [(uint)_vocab, 0u, FBits(1.0f / _w.LogitScale)], Gx = (uint)((_vocab + 255) / 256) });
            if (!_w.IsMla && !_hasUnsupportedPrefixState && _gqaKvLayers.Count == _w.BlockCount)
                _prefixCache = new VulkanKvPrefixSlotCache(_vk, _maxSeqLen, _gqaKvLayers);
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
        if (!_canBatch || _batchLayers.Count == 0 || !HasEmbeddedShader("gqa_prep_batch") || !HasEmbeddedShader("gqa_decode_batch"))
            return false;

        LoadBatchKernels(loadMoe: _w.IsMoe);
        if (_pEmbedBatch[QIdx(_w.EmbdType)] == null)
            return false;
        if (_w.IsMoe && (!HasEmbeddedShader("f32_matmat") || !HasEmbeddedShader("moe_topk_batch") ||
                         !HasEmbeddedShader("moe_group_tokens") || !HasEmbeddedShader("moe_combine_batch")))
            return false;

        foreach (var m in _batchLayers)
        {
            if (_pQmm[QIdx(m.QType)] == null || _pQmm[QIdx(m.KType)] == null || _pQmm[QIdx(m.VType)] == null ||
                _pQmm[QIdx(m.AttnOutType)] == null)
                return false;
            if (m.IsMoe)
            {
                if (_pQmmMoe[QIdx(m.GateExpsType)] == null || _pQmmMoe[QIdx(m.UpExpsType)] == null || _pQmmMoe[QIdx(m.DownExpsType)] == null)
                    return false;
                if (m.HasShExp && (_pQmm[QIdx(m.ShGateType)] == null || _pQmm[QIdx(m.ShUpType)] == null || _pQmm[QIdx(m.ShDownType)] == null))
                    return false;
            }
            else if (_pQmm[QIdx(m.GateType)] == null || _pQmm[QIdx(m.UpType)] == null || _pQmm[QIdx(m.DownType)] == null)
            {
                return false;
            }
        }

        string kvSuffix = _kvPrecision == KvCachePrecision.Q8_0 ? "_q8" : (_kvPrecision == KvCachePrecision.Fp16 ? "_f16" : "");
        _pGqaPrepB = _vk.LoadEmbedded($"gqa_prep_batch{kvSuffix}", 8, 44, writeBindingMask: (1u << 5) | (1u << 6) | (1u << 7));
        _pGqaDecodeB = _vk.LoadEmbedded($"gqa_decode_batch{kvSuffix}", 4, 28, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
        string gqaFlashName = $"gqa_flash_prefill{kvSuffix}";
        if (_hd == 128 && _ctx.SupportsRequiredSubgroupSize32 && HasEmbeddedShader(gqaFlashName))
            _pGqaFlashB = _vk.LoadEmbedded(gqaFlashName, 4, 28, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

        _dTokIds = _vk.Alloc(_batchMax * 4L);
        _bX = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
        _bNorm = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
        _bQ = _vk.AllocDeviceOnly((long)_batchMax * _qDim * 4);
        _bK = _vk.AllocDeviceOnly((long)_batchMax * _kvDim * 4);
        _bV = _vk.AllocDeviceOnly((long)_batchMax * _kvDim * 4);
        _bQOut = _vk.AllocDeviceOnly((long)_batchMax * _qDim * 4);
        _bAttnOut = _vk.AllocDeviceOnly((long)_batchMax * _qDim * 4);
        _bProj = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
        if (_ffnDim > 0)
        {
            _bGate = _vk.AllocDeviceOnly((long)_batchMax * _ffnDim * 4);
            _bUp = _vk.AllocDeviceOnly((long)_batchMax * _ffnDim * 4);
        }
        bool needQ8Pair = _pQuantQ8_1 != null &&
            ((_enableVkQ8Gemm && (_ctx.HasCooperativeMatrixInt8Rdna3 || (_enableVkDp4aGemm && _ctx.SupportsIntegerDotProduct))) ||
             (_enableVkQ8Gemv && _ctx.SupportsIntegerDotProduct));
        if (needQ8Pair)
        {
            long maxQ8Cols = Math.Max(_E, Math.Max(_qDim, Math.Max(_ffnDim, _shF)));
            (_bQ8Q, _bQ8D) = AllocQ8Pair((long)_batchMax * maxQ8Cols);
            _bNormQ8Set = _vk.MakeSet(_pQuantQ8_1!, _bNorm, _bQ8Q, _bQ8D);
            _bAttnQ8Set = _vk.MakeSet(_pQuantQ8_1!, _bAttnOut, _bQ8Q, _bQ8D);
            if (_bGate != null)
                _bGateQ8Set = _vk.MakeSet(_pQuantQ8_1!, _bGate, _bQ8Q, _bQ8D);
            if (!_w.IsMoe && _ffnDim > 0 && (_ffnDim & 31) == 0)
                (_bFfnActQ8Q, _bFfnActQ8D) = AllocQ8Pair((long)_batchMax * _ffnDim);
        }
        if (_w.IsMoe)
        {
            int maxPairs = _batchMax * _topK;
            _pF32Mm = _vk.LoadEmbedded("f32_matmat", 3, 12, writeBindingMask: 1u << 2, requiredSubgroupSize: 32);
            _pTopkB = _vk.LoadEmbedded("moe_topk_batch", 3, 12, writeBindingMask: (1u << 1) | (1u << 2));
            _pMoeGroup = _vk.LoadEmbedded("moe_group_tokens", 7, 8, writeBindingMask: 0x7Eu);
            _pMoeCombB = _vk.LoadEmbedded("moe_combine_batch", 6, 16, writeBindingMask: 1u << 0);

            _bRouterLogits = _vk.AllocDeviceOnly((long)_batchMax * _nExp * 4);
            _bIdx = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bTw = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bSortedPairs = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bSortedToks = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bGroupExpert = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bGroupStart = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bGroupCount = _vk.AllocDeviceOnly((long)maxPairs * 4);
            _bGroupMeta = _vk.AllocDeviceOnly(16);
            _bMoeGate = _vk.AllocDeviceOnly((long)maxPairs * _moeF * 4);
            _bMoeUp = _vk.AllocDeviceOnly((long)maxPairs * _moeF * 4);
            _bMoeDown = _vk.AllocDeviceOnly((long)maxPairs * _E * 4);
            _bZeroBE = AllocDeviceZero((long)_batchMax * _E * 4);
            if (_shF > 0)
            {
                _bShGate = _vk.AllocDeviceOnly((long)_batchMax * _shF * 4);
                _bShUp = _vk.AllocDeviceOnly((long)_batchMax * _shF * 4);
                _bShDown = _vk.AllocDeviceOnly((long)_batchMax * _E * 4);
                _bShSwigluSet = _vk.MakeSet(_pSwiGlu, _bShGate, _bShUp, _bShGate);
                if (needQ8Pair)
                {
                    _bShGateQ8Set = _vk.MakeSet(_pQuantQ8_1!, _bShGate, _bQ8Q!, _bQ8D!);
                    if (_pSwiGluQ8 != null && (_shF & 31) == 0)
                        _bShSwigluQ8Set = _vk.MakeSet(_pSwiGluQ8, _bShGate, _bShUp, _bQ8Q!, _bQ8D!);
                }
            }
            if (needQ8Pair)
            {
                (_bMoeQ8Q, _bMoeQ8D) = AllocQ8Pair((long)maxPairs * Math.Max(1, _moeF));
                _bMoeActQ8Set = _vk.MakeSet(_pQuantQ8_1!, _bMoeGate, _bMoeQ8Q, _bMoeQ8D);
                if (_pSwiGluQ8 != null && (_moeF & 31) == 0)
                    _bMoeSwigluQ8Set = _vk.MakeSet(_pSwiGluQ8, _bMoeGate, _bMoeUp, _bMoeQ8Q, _bMoeQ8D);
            }
            _bTopkSet = _vk.MakeSet(_pTopkB, _bRouterLogits, _bIdx, _bTw);
            _bMoeGroupSet = _vk.MakeSet(_pMoeGroup, _bIdx, _bSortedPairs, _bSortedToks, _bGroupExpert, _bGroupStart, _bGroupCount, _bGroupMeta);
            _bMoeSwigluSet = _vk.MakeSet(_pSwiGlu, _bMoeGate, _bMoeUp, _bMoeGate);
        }
        _tokUpload = new uint[_batchMax];

        var embK = _pEmbedBatch[QIdx(_w.EmbdType)]!;
        _bEmbedSet = _vk.MakeSet(embK, _dEmbd, _bX, _dTokIds);
        if (_useEmbedScale || _useResidualScale)
            _bEmbedScaleSet = _vk.MakeSet(_pScale!, _bX, _bX);
        if (_useResidualScale)
            _bResScaleSet = _vk.MakeSet(_pScale!, _bProj, _bProj);
        _bCopyLastSet = _vk.MakeSet(_pCopyF32!, _bX, _dX);
        _bAddProjSet = _vk.MakeSet(_pAdd, _bX, _bProj, _bX);
        if (_bGate != null && _bUp != null)
        {
            _bSwigluSet = _vk.MakeSet(_pSwiGlu, _bGate, _bUp, _bGate);
            if (needQ8Pair && _pSwiGluQ8 != null && (_ffnDim & 31) == 0)
                _bSwigluQ8Set = _vk.MakeSet(_pSwiGluQ8, _bGate, _bUp, _bQ8Q!, _bQ8D!);
        }

        bool canBatchNormQ8 = (_E & 31) == 0 && _bQ8Q != null && _bQ8D != null && _pRmsNormQ8 != null && _pResRmsNormQ8 != null;
        foreach (var m in _batchLayers)
        {
            m.AttnNormSet = _vk.MakeSet(_pRmsNorm, _bX, m.AttnNorm, _bNorm);
            m.FfnNormSet = _vk.MakeSet(_pRmsNorm, _bX, m.FfnNorm, _bNorm);
            if (canBatchNormQ8)
            {
                m.AttnNormQ8Set = _vk.MakeSet(_pRmsNormQ8!, _bX, m.AttnNorm, _bNorm, _bQ8Q!, _bQ8D!);
                m.ResAttnNormQ8Set = _vk.MakeSet(_pResRmsNormQ8!, _bX, _bProj, m.AttnNorm, _bNorm, _bQ8Q!, _bQ8D!);
                m.FfnNormQ8Set = _vk.MakeSet(_pRmsNormQ8!, _bX, m.FfnNorm, _bNorm, _bQ8Q!, _bQ8D!);
                m.ResFfnNormQ8Set = _vk.MakeSet(_pResRmsNormQ8!, _bX, _bProj, m.FfnNorm, _bNorm, _bQ8Q!, _bQ8D!);
            }
            m.NeedsQ8AttnIn = CanUseQ8BatchGemm(m.QType, _E) || CanUseQ8BatchGemm(m.KType, _E) || CanUseQ8BatchGemm(m.VType, _E);
            m.NeedsQ8AttnInB5 = CanUseQ8B5(m.QType, _E) || CanUseQ8B5(m.KType, _E) || CanUseQ8B5(m.VType, _E);
            m.NeedsQ8AttnOut = CanUseQ8BatchGemm(m.AttnOutType, _qDim);
            m.NeedsQ8AttnOutB5 = CanUseQ8B5(m.AttnOutType, _qDim);
            m.QSet = MakeQmmSet(m.QType, m.Q, _bNorm, _bQ, _bQ8Q, _bQ8D);
            m.KSet = MakeQmmSet(m.KType, m.K, _bNorm, _bK, _bQ8Q, _bQ8D);
            m.VSet = MakeQmmSet(m.VType, m.V, _bNorm, _bV, _bQ8Q, _bQ8D);
            if (m.QBias != null) m.QBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bQ, m.QBias);
            if (m.KBias != null) m.KBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bK, m.KBias);
            if (m.VBias != null) m.VBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bV, m.VBias);
            m.GqaPrepSet = _vk.MakeSet(_pGqaPrepB, _bQ, _bK, _bV, m.QNorm, m.KNorm, _bQOut, m.KCache, m.VCache);
            m.GqaDecSet = _vk.MakeSet(_pGqaDecodeB, _bQOut, m.KCache, m.VCache, _bAttnOut);
            if (_pGqaFlashB != null)
                m.GqaFlashSet = _vk.MakeSet(_pGqaFlashB, _bQOut, m.KCache, m.VCache, _bAttnOut);
            m.AttnOutSet = MakeQmmSet(m.AttnOutType, m.AttnOut, _bAttnOut, _bProj, _bQ8Q, _bQ8D);
            if (m.AttnOutBias != null) m.AttnOutBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bProj, m.AttnOutBias);
            if (m.IsMoe)
            {
                m.RouterSet = _vk.MakeSet(_pF32Mm!, m.Router!, _bNorm, _bRouterLogits!);
                m.NeedsQ8MoeUp = CanUseMoeQ8Batch(m.GateExpsType, _E) || CanUseMoeQ8Batch(m.UpExpsType, _E);
                m.NeedsQ8MoeDown = CanUseMoeQ8Batch(m.DownExpsType, _moeF);
                m.GateExpSet = MakeMoeGroupedQ8Set(m.GateExpsType, _bQ8Q, _bQ8D, m.GateE!, _bNorm, _bMoeGate!, _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                m.UpExpSet = MakeMoeGroupedQ8Set(m.UpExpsType, _bQ8Q, _bQ8D, m.UpE!, _bNorm, _bMoeUp!, _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                if (m.GateExpsType == m.UpExpsType)
                {
                    m.GuSwigluQ8ExpSet = MakeMoeGuSwigluQ8Set(m.GateExpsType, m.GateE!, m.UpE!, _bQ8Q, _bQ8D, _bMoeQ8Q, _bMoeQ8D,
                        _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                    m.GuSwigluExpSet = MakeMoeGuSwigluSet(m.GateExpsType, m.GateE!, m.UpE!, _bQ8Q, _bQ8D, _bMoeGate!,
                        _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                    m.GuSwigluExpSet32 = MakeMoeGuSwiglu32Set(m.GateExpsType, m.GateE!, m.UpE!, _bQ8Q, _bQ8D, _bMoeGate!,
                        _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                }
                m.DownExpSet = MakeMoeGroupedQ8Set(m.DownExpsType, _bMoeQ8Q, _bMoeQ8D, m.DownE!, _bMoeGate!, _bMoeDown!, _bSortedPairs!, _bSortedToks!, _bGroupExpert!, _bGroupStart!, _bGroupCount!, _bGroupMeta!);
                if (m.HasShExp)
                {
                    m.NeedsQ8ShIn = CanUseQ8BatchGemm(m.ShGateType, _E) || CanUseQ8BatchGemm(m.ShUpType, _E);
                    m.NeedsQ8ShInB5 = CanUseQ8B5(m.ShGateType, _E) || CanUseQ8B5(m.ShUpType, _E);
                    m.NeedsQ8ShDown = CanUseQ8BatchGemm(m.ShDownType, _shF);
                    m.NeedsQ8ShDownB5 = CanUseQ8B5(m.ShDownType, _shF);
                    m.ShGateSet = MakeQmmSet(m.ShGateType, m.ShGate!, _bNorm, _bShGate!, _bQ8Q, _bQ8D);
                    m.ShUpSet = MakeQmmSet(m.ShUpType, m.ShUp!, _bNorm, _bShUp!, _bQ8Q, _bQ8D);
                    m.ShDownSet = MakeQmmSet(m.ShDownType, m.ShDown!, _bShGate!, _bShDown!, _bQ8Q, _bQ8D);
                }
                m.MoeCombSet = _vk.MakeSet(_pMoeCombB!, _bX, _bNorm, m.ShGateInp!, _bMoeDown!, _bTw!, m.HasShExp ? _bShDown! : _bZeroBE!);
            }
            else
            {
                m.NeedsQ8FfnIn = CanUseQ8BatchGemm(m.GateType, _E) || CanUseQ8BatchGemm(m.UpType, _E);
                m.NeedsQ8FfnInB5 = CanUseQ8B5(m.GateType, _E) || CanUseQ8B5(m.UpType, _E);
                m.NeedsQ8FfnDown = CanUseQ8BatchGemm(m.DownType, _ffnDim);
                m.NeedsQ8FfnDownB5 = CanUseQ8B5(m.DownType, _ffnDim);
                m.GateSet = MakeQmmSet(m.GateType, m.Gate!, _bNorm, _bGate!, _bQ8Q, _bQ8D);
                m.UpSet = MakeQmmSet(m.UpType, m.Up!, _bNorm, _bUp!, _bQ8Q, _bQ8D);
                if (m.GateBias != null) m.GateBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bGate!, m.GateBias);
                if (m.UpBias != null) m.UpBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bUp!, m.UpBias);
                m.DownSet = MakeQmmSet(m.DownType, m.Down!, _bGate!, _bProj, _bQ8Q, _bQ8D);
                if (m.GateBias == null && m.UpBias == null && _bQ8Q != null && _bQ8D != null && _bFfnActQ8Q != null && _bFfnActQ8D != null &&
                    CanUseQ8Dp4aGuSwigluQ8(m.GateType, m.UpType, _E, _ffnDim) && CanUseQ8Dp4a(m.DownType, _ffnDim))
                {
                    m.GuSwigluQ8Set = _vk.MakeSet(_pQmmDp4a64GuSwigluQ8[QIdx(m.GateType)]!, m.Gate!, m.Up!, _bQ8Q, _bQ8D, _bFfnActQ8Q, _bFfnActQ8D);
                    m.DownFromActSet = MakeQmmSet(m.DownType, m.Down!, _bGate!, _bProj, _bFfnActQ8Q, _bFfnActQ8D);
                }
            }
        }
        return true;
    }

    private static bool ShouldQuantQ8(int b, bool needs16, bool needsB5) =>
        (b >= 16 && needs16) || (b >= 2 && b <= 5 && needsB5);

    private bool EnsureVerifyResources()
    {
        if (_verifyAlloc) return _bVerifyLogits != null;
        _verifyAlloc = true;
        if (!EnsureBatchResources() || _pQmm[QIdx(_w.OutType)] == null) return false;
        _bVerifyLogits = _vk.AllocDeviceOnly((long)MaxVerifyBatch * _vocab * sizeof(float));
        _bVerifyOutNormSet = _vk.MakeSet(_pRmsNorm, _bX!, _dOutNorm, _bNorm!);
        _bVerifyOutSet = MakeQmmSet(_w.OutType, _dOutput, _bNorm!, _bVerifyLogits, _bQ8Q, _bQ8D);
        if (_useLogitScale)
            _bVerifyLogitScaleSet = _vk.MakeSet(_pScale!, _bVerifyLogits, _bVerifyLogits);
        _hostVerifyLogits = new float[MaxVerifyBatch * _vocab];
        return true;
    }

    private void RunBatchChunk(ReadOnlySpan<int> tokens, int chunkPos, uint epsBits, uint freqBits, uint scaleBits, uint resScaleBits)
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
        if (_useEmbedScale)
            _vk.Dispatch(_pScale!, _bEmbedScaleSet, [(uint)(b * _E), 0u, FBits(_w.EmbeddingScale)], gxBE);

        uint gxFfn = (uint)((b * _ffnDim + 255) / 256);
        bool pendingBatchRes = false;
        double MarkProf(ref long t0)
        {
            _vk.SubmitAndWait();
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            double ms = (now - t0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            _vk.Begin();
            t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            return ms;
        }
        for (int li = 0; li < _batchLayers.Count; li++)
        {
            var m = _batchLayers[li];
            bool profLayer = _vkBatchProfile && !_vkBatchProfileDone && li == 0;
            long pt0 = profLayer ? System.Diagnostics.Stopwatch.GetTimestamp() : 0L;
            double pAttnIn = 0, pQkv = 0, pAttn = 0, pOut = 0, pFfnIn = 0, pFfn = 0;

            bool wantAttnNormQ8 = ShouldQuantQ8(b, m.NeedsQ8AttnIn, m.NeedsQ8AttnInB5);
            if (pendingBatchRes && wantAttnNormQ8 && m.ResAttnNormQ8Set != IntPtr.Zero)
            {
                _vk.Dispatch(_pResRmsNormQ8!, m.ResAttnNormQ8Set, [(uint)_E, epsBits], (uint)b);
                pendingBatchRes = false;
            }
            else
            {
                if (pendingBatchRes)
                {
                    _vk.Dispatch(_pAdd, _bAddProjSet, [(uint)(b * _E)], gxBE);
                    pendingBatchRes = false;
                }
                if (wantAttnNormQ8 && m.AttnNormQ8Set != IntPtr.Zero)
                {
                    _vk.Dispatch(_pRmsNormQ8!, m.AttnNormQ8Set, [(uint)_E, epsBits], (uint)b);
                }
                else
                {
                    _vk.Dispatch(_pRmsNorm, m.AttnNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
                    if (wantAttnNormQ8) DispatchQuantQ8(_bNormQ8Set, _E, b);
                }
            }
            if (profLayer) pAttnIn = MarkProf(ref pt0);
            DispatchQmm(m.QType, m.QSet, _E, _qDim, b);
            DispatchQmm(m.KType, m.KSet, _E, _kvDim, b);
            DispatchQmm(m.VType, m.VSet, _E, _kvDim, b);
            if (m.QBias != null) DispatchBiasBatch(m.QBiasSet, _qDim, b);
            if (m.KBias != null) DispatchBiasBatch(m.KBiasSet, _kvDim, b);
            if (m.VBias != null) DispatchBiasBatch(m.VBiasSet, _kvDim, b);
            if (profLayer) pQkv = MarkProf(ref pt0);

            _vk.Dispatch(_pGqaPrepB!, m.GqaPrepSet,
                [(uint)chunkPos, (uint)b, (uint)_nQ, (uint)_nKv, (uint)_maxSeqLen, (uint)_hd, (uint)_w.RopeDimensionCount, m.HasQkNorm, _isNeox, epsBits, freqBits],
                (uint)(_nQ + 2 * _nKv), (uint)b);
            if (_hd == 128 && b >= 16 && _pGqaFlashB != null)
            {
                _vk.Dispatch(_pGqaFlashB, m.GqaFlashSet,
                    [(uint)chunkPos, (uint)b, (uint)_nQ, (uint)_nKv, (uint)_maxSeqLen, (uint)_hd, scaleBits],
                    (uint)_nQ, (uint)((b + 15) / 16));
            }
            else
            {
                _vk.Dispatch(_pGqaDecodeB!, m.GqaDecSet,
                    [(uint)chunkPos, (uint)b, (uint)_nQ, (uint)_nKv, (uint)_maxSeqLen, (uint)_hd, scaleBits],
                    (uint)_nQ, (uint)((b + 3) / 4));
            }
            if (profLayer) pAttn = MarkProf(ref pt0);

            if (ShouldQuantQ8(b, m.NeedsQ8AttnOut, m.NeedsQ8AttnOutB5)) DispatchQuantQ8(_bAttnQ8Set, _qDim, b);
            DispatchQmm(m.AttnOutType, m.AttnOutSet, _qDim, _E, b);
            if (m.AttnOutBias != null) DispatchBiasBatch(m.AttnOutBiasSet, _E, b);
            if (profLayer) pOut = MarkProf(ref pt0);

            uint pairCount = (uint)(b * _topK);
            bool wantFfnNormQ8 = m.IsMoe
                ? ((m.NeedsQ8MoeUp && pairCount >= 8u) || (m.HasShExp && ShouldQuantQ8(b, m.NeedsQ8ShIn, m.NeedsQ8ShInB5)))
                : ShouldQuantQ8(b, m.NeedsQ8FfnIn, m.NeedsQ8FfnInB5);
            if (!_useResidualScale && wantFfnNormQ8 && m.ResFfnNormQ8Set != IntPtr.Zero)
            {
                _vk.Dispatch(_pResRmsNormQ8!, m.ResFfnNormQ8Set, [(uint)_E, epsBits], (uint)b);
            }
            else
            {
                if (_useResidualScale) _vk.Dispatch(_pScale!, _bResScaleSet, [(uint)(b * _E), 0u, resScaleBits], gxBE);
                _vk.Dispatch(_pAdd, _bAddProjSet, [(uint)(b * _E)], gxBE);
                if (wantFfnNormQ8 && m.FfnNormQ8Set != IntPtr.Zero)
                {
                    _vk.Dispatch(_pRmsNormQ8!, m.FfnNormQ8Set, [(uint)_E, epsBits], (uint)b);
                }
                else
                {
                    _vk.Dispatch(_pRmsNorm, m.FfnNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
                    if (wantFfnNormQ8) DispatchQuantQ8(_bNormQ8Set, _E, b);
                }
            }
            if (profLayer) pFfnIn = MarkProf(ref pt0);

            if (m.IsMoe)
            {
                uint maxGroups = (uint)Math.Min((int)pairCount, _nExp);
                _vk.Dispatch(_pF32Mm!, m.RouterSet, [(uint)_E, (uint)_nExp, (uint)b], (uint)((_nExp + 3) / 4), (uint)((b + 15) / 16));
                _vk.Dispatch(_pTopkB!, _bTopkSet, [(uint)_nExp, (uint)_topK, _w.NormTopK ? 1u : 0u], (uint)b);
                _vk.Dispatch(_pMoeGroup!, _bMoeGroupSet, [pairCount, (uint)_topK], 1u);

                bool moeActQuantized = false;
                if (m.GuSwigluQ8ExpSet != IntPtr.Zero &&
                    CanUseMoeQ8Dp4aGuSwigluQ8(m.GateExpsType, m.UpExpsType, (int)m.GateSlice, (int)m.UpSlice, _E, _moeF, pairCount, (uint)_nExp, maxGroups) &&
                    m.NeedsQ8MoeDown)
                {
                    DispatchMoeGuSwigluQ8(m.GateExpsType, m.GuSwigluQ8ExpSet, _E, _moeF, (uint)m.GateSlice, 0u, maxGroups, pairCount);
                    moeActQuantized = true;
                }
                else if (m.GuSwigluExpSet32 != IntPtr.Zero &&
                    CanUseMoeQ8Dp4aGuSwiglu32(m.GateExpsType, m.UpExpsType, (int)m.GateSlice, (int)m.UpSlice, _E, pairCount, (uint)_nExp, maxGroups))
                {
                    DispatchMoeGuSwiglu32(m.GateExpsType, m.GuSwigluExpSet32, _E, _moeF, (uint)m.GateSlice, 0u, maxGroups);
                }
                else if (m.GuSwigluExpSet != IntPtr.Zero &&
                    CanUseMoeQ8Dp4aGuSwiglu(m.GateExpsType, m.UpExpsType, (int)m.GateSlice, (int)m.UpSlice, _E, pairCount, (uint)_nExp, maxGroups))
                {
                    DispatchMoeGuSwiglu(m.GateExpsType, m.GuSwigluExpSet, _E, _moeF, (uint)m.GateSlice, 0u, maxGroups);
                }
                else
                {
                    DispatchMoeGrouped(m.GateExpsType, m.GateExpSet, _E, _moeF, (uint)m.GateSlice, 0u, maxGroups, pairCount, (uint)_nExp);
                    DispatchMoeGrouped(m.UpExpsType, m.UpExpSet, _E, _moeF, (uint)m.UpSlice, 0u, maxGroups, pairCount, (uint)_nExp);
                    if (_bMoeSwigluQ8Set != IntPtr.Zero && pairCount >= 8u && m.NeedsQ8MoeDown)
                    {
                        _vk.Dispatch(_pSwiGluQ8!, _bMoeSwigluQ8Set, [pairCount * (uint)_moeF], (uint)(((pairCount * (uint)(_moeF >> 5)) + 31u) / 32u));
                        moeActQuantized = true;
                    }
                    else
                    {
                        _vk.Dispatch(_pSwiGlu, _bMoeSwigluSet, [pairCount * (uint)_moeF], (uint)((pairCount * (uint)_moeF + 255u) / 256u));
                    }
                }
                if (!moeActQuantized && pairCount >= 8u && m.NeedsQ8MoeDown)
                    DispatchQuantQ8(_bMoeActQ8Set, _moeF, (int)pairCount);
                DispatchMoeGrouped(m.DownExpsType, m.DownExpSet, _moeF, _E, (uint)m.DownSlice, 1u, maxGroups, pairCount, (uint)_nExp);

                if (m.HasShExp)
                {
                    DispatchQmm(m.ShGateType, m.ShGateSet, _E, _shF, b);
                    DispatchQmm(m.ShUpType, m.ShUpSet, _E, _shF, b);
                    if (_bShSwigluQ8Set != IntPtr.Zero && ShouldQuantQ8(b, m.NeedsQ8ShDown, m.NeedsQ8ShDownB5))
                    {
                        _vk.Dispatch(_pSwiGluQ8!, _bShSwigluQ8Set, [(uint)(b * _shF)], (uint)(((b * (_shF >> 5)) + 31) / 32));
                    }
                    else
                    {
                        _vk.Dispatch(_pSwiGlu, _bShSwigluSet, [(uint)(b * _shF)], (uint)((b * _shF + 255) / 256));
                        if (ShouldQuantQ8(b, m.NeedsQ8ShDown, m.NeedsQ8ShDownB5))
                            DispatchQuantQ8(_bShGateQ8Set, _shF, b);
                    }
                    DispatchQmm(m.ShDownType, m.ShDownSet, _shF, _E, b);
                }
                _vk.Dispatch(_pMoeCombB!, m.MoeCombSet, [(uint)_E, (uint)_topK, m.HasShGate ? 1u : 0u, 0u], gxBE, (uint)b);
            }
            else
            {
                if (b >= 16 && m.GuSwigluQ8Set != IntPtr.Zero && m.DownFromActSet != IntPtr.Zero &&
                    CanUseQ8Dp4aGuSwigluQ8(m.GateType, m.UpType, _E, _ffnDim) && CanUseQ8Dp4a(m.DownType, _ffnDim))
                {
                    _vk.Dispatch(_pQmmDp4a64GuSwigluQ8[QIdx(m.GateType)]!, m.GuSwigluQ8Set,
                        [(uint)_E, (uint)_ffnDim, (uint)b], (uint)((b + 63) / 64), (uint)(_ffnDim >> 5), 1u);
                    DispatchQmm(m.DownType, m.DownFromActSet, _ffnDim, _E, b);
                }
                else
                {
                    DispatchQmm(m.GateType, m.GateSet, _E, _ffnDim, b);
                    DispatchQmm(m.UpType, m.UpSet, _E, _ffnDim, b);
                    if (m.GateBias != null) DispatchBiasBatch(m.GateBiasSet, _ffnDim, b);
                    if (m.UpBias != null) DispatchBiasBatch(m.UpBiasSet, _ffnDim, b);
                    if (m.GateBias == null && m.UpBias == null && _bSwigluQ8Set != IntPtr.Zero &&
                        ShouldQuantQ8(b, m.NeedsQ8FfnDown, m.NeedsQ8FfnDownB5))
                    {
                        _vk.Dispatch(_pSwiGluQ8!, _bSwigluQ8Set, [(uint)(b * _ffnDim)], (uint)(((b * (_ffnDim >> 5)) + 31) / 32));
                    }
                    else
                    {
                        _vk.Dispatch(_pSwiGlu, _bSwigluSet, [(uint)(b * _ffnDim)], gxFfn);
                        if (ShouldQuantQ8(b, m.NeedsQ8FfnDown, m.NeedsQ8FfnDownB5)) DispatchQuantQ8(_bGateQ8Set, _ffnDim, b);
                    }
                    DispatchQmm(m.DownType, m.DownSet, _ffnDim, _E, b);
                }
                if (!_useResidualScale && li + 1 < _batchLayers.Count && _batchLayers[li + 1].ResAttnNormQ8Set != IntPtr.Zero &&
                    ShouldQuantQ8(b, _batchLayers[li + 1].NeedsQ8AttnIn, _batchLayers[li + 1].NeedsQ8AttnInB5))
                {
                    pendingBatchRes = true;
                }
                else
                {
                    if (_useResidualScale) _vk.Dispatch(_pScale!, _bResScaleSet, [(uint)(b * _E), 0u, resScaleBits], gxBE);
                    _vk.Dispatch(_pAdd, _bAddProjSet, [(uint)(b * _E)], gxBE);
                }
            }
            if (profLayer)
            {
                pFfn = MarkProf(ref pt0);
                _vkBatchProfileDone = true;
                double totL = pAttnIn + pQkv + pAttn + pOut + pFfnIn + pFfn;
                Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation(
                    $"[VK Batch Profile b={b} L0]: total={totL:F2}ms | AttnIn={pAttnIn:F2} QKV={pQkv:F2} GQA={pAttn:F2} Out={pOut:F2} FfnIn={pFfnIn:F2} FFN={pFfn:F2}");
            }

            bool needFlush = (b >= 128 && !_w.IsMoe && _E >= 4096 && _batchLayers.Count >= 32 && (li & 3) == 3) ||
                             (b >= 64 && _batchLayers.Count >= 16 && (li & 7) == 7);
            if (needFlush && li + 1 < _batchLayers.Count)
            {
                _vk.SubmitAndWait();
                _vk.Begin();
            }
        }
        if (pendingBatchRes)
            _vk.Dispatch(_pAdd, _bAddProjSet, [(uint)(b * _E)], gxBE);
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
        uint freqBits = FBits(_w.RopeFreqBase);
        uint scaleBits = FBits(_attnScale);
        uint resScaleBits = _useResidualScale ? FBits(_w.ResidualScale) : 0u;

        for (int offset = 0; offset < tokens.Length; offset += _batchMax)
        {
            int b = Math.Min(_batchMax, tokens.Length - offset);
            int chunkPos = startPos + offset;
            bool isLastChunk = offset + b == tokens.Length;

            _vk.Begin();
            RunBatchChunk(tokens.Slice(offset, b), chunkPos, epsBits, freqBits, scaleBits, resScaleBits);
            if (isLastChunk && computeLogits)
            {
                _vk.Dispatch(_pCopyF32!, _bCopyLastSet, [(uint)_E, (uint)((b - 1) * _E), 0u], (uint)((_E + 255) / 256));
                Run(_batchFinalOps, 0, chunkPos + b - 1);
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

        if (tokens.Length > 1 && tokens.Length <= MaxVerifyBatch && EnsureBatchResources() && EnsureVerifyResources())
        {
            int b = tokens.Length;
            uint epsBits = FBits(_eps);
            _vk.Begin();
            RunBatchChunk(tokens, startPos, epsBits, FBits(_w.RopeFreqBase), FBits(_attnScale), _useResidualScale ? FBits(_w.ResidualScale) : 0u);
            _vk.Dispatch(_pRmsNorm, _bVerifyOutNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
            if (NeedsQ8Batch(_w.OutType, _E, b)) DispatchQuantQ8(_bNormQ8Set, _E, b);
            DispatchQmm(_w.OutType, _bVerifyOutSet, _E, _vocab, b);
            if (_useLogitScale)
                _vk.Dispatch(_pScale!, _bVerifyLogitScaleSet, [(uint)(b * _vocab), 0u, FBits(1.0f / _w.LogitScale)], (uint)((b * _vocab + 255) / 256));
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

        if (tokens.Length > 1 && tokens.Length <= MaxVerifyBatch && EnsureBatchResources() && EnsureVerifyResources())
        {
            int b = tokens.Length;
            uint epsBits = FBits(_eps);
            _vk.Begin();
            RunBatchChunk(tokens, startPos, epsBits, FBits(_w.RopeFreqBase), FBits(_attnScale), _useResidualScale ? FBits(_w.ResidualScale) : 0u);
            _vk.Dispatch(_pRmsNorm, _bVerifyOutNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
            if (NeedsQ8Batch(_w.OutType, _E, b)) DispatchQuantQ8(_bNormQ8Set, _E, b);
            DispatchQmm(_w.OutType, _bVerifyOutSet, _E, _vocab, b);
            if (_useLogitScale)
                _vk.Dispatch(_pScale!, _bVerifyLogitScaleSet, [(uint)(b * _vocab), 0u, FBits(1.0f / _w.LogitScale)], (uint)((b * _vocab + 255) / 256));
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

    public int MaxGpuPrefixSlots => _prefixCache?.MaxGpuPrefixSlots ?? 0;

    public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount)
        => _prefixCache != null && _prefixCache.TrySaveGpuPrefixSlot(slotId, tokenCount);

    public bool TryRestoreGpuPrefixSlot(int slotId, int tokenCount)
        => _prefixCache != null && _prefixCache.TryRestoreGpuPrefixSlot(slotId, tokenCount);

    public void ReleaseGpuPrefixSlot(int slotId)
        => _prefixCache?.ReleaseGpuPrefixSlot(slotId);

    protected override void OnDispose()
    {
        _prefixCache?.Dispose();
        base.OnDispose();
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
}
