using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Model;

namespace Glacier.Inference.Gpu;

/// <summary>
/// Vulkan 1.1 compute runner for standard Transformer models (Dense GQA; MoE &amp; MLA to follow)
/// on Linux/non-Windows GPUs (AMD RADV, Intel ANV, NVIDIA).
/// </summary>
public sealed unsafe class Qwen2VulkanModel : VulkanRunnerBase
{
    private readonly VulkanCompute.GBuf _dX, _dNorm, _dQ, _dK, _dV, _dQOut, _dAttnOut, _dProj;
    private readonly VulkanCompute.GBuf _dGate, _dUp, _dDummyNorm;
    private readonly VulkanCompute.GBuf _dEmbd, _dOutNorm, _dOutput;

    private readonly VulkanCompute.Kernel _pSwiGlu, _pGqaPrep, _pGqaDecode;
    private readonly VulkanCompute.Kernel? _pF32, _pTopk, _pComb, _pMlaPrep, _pMlaDecode, _pDsaTopk, _pMlaSparseDecode, _pShortConv;
    private readonly VulkanCompute.Kernel? _pScale;

    // Batched prefill state (dense standard GQA models)
    private sealed class LayerBatchRef
    {
        public required VulkanCompute.GBuf AttnNorm, FfnNorm, Q, K, V, AttnOut, QNorm, KNorm, Gate, Up, Down, KCache, VCache;
        public VulkanCompute.GBuf? QBias, KBias, VBias, AttnOutBias, GateBias, UpBias;
        public GgufType QType, KType, VType, AttnOutType, GateType, UpType, DownType;
        public uint HasQkNorm;
        public bool NeedsQ8AttnIn, NeedsQ8AttnOut, NeedsQ8FfnIn, NeedsQ8FfnDown;
        public IntPtr AttnNormSet, FfnNormSet, QSet, KSet, VSet, QBiasSet, KBiasSet, VBiasSet, GqaPrepSet, GqaDecSet, AttnOutSet, AttnOutBiasSet, GateSet, UpSet, GateBiasSet, UpBiasSet, DownSet;
    }

    private const int BatchMax = 512;
    private readonly int _E, _nQ, _nKv, _hd, _qDim, _kvDim, _ffnDim;
    private readonly uint _isNeox;
    private readonly float _eps, _attnScale;
    private readonly bool _useEmbedScale, _useResidualScale, _canBatch, _useFp16Kv;
    private readonly List<LayerBatchRef> _batchLayers = new();
    private bool _batchAlloc;
    private VulkanCompute.Kernel? _pGqaPrepB, _pGqaDecodeB;
    private VulkanCompute.GBuf? _dTokIds, _bX, _bNorm, _bQ, _bK, _bV, _bQOut, _bAttnOut, _bProj, _bGate, _bUp, _bQ8Q, _bQ8D;
    private IntPtr _bEmbedSet, _bEmbedScaleSet, _bCopyLastSet, _bAddProjSet, _bResScaleSet, _bSwigluSet, _bNormQ8Set, _bAttnQ8Set, _bGateQ8Set;
    private uint[]? _tokUpload;

    public override Glacier.Inference.Memory.KvCachePrecision KvPrecision =>
        _useFp16Kv ? Glacier.Inference.Memory.KvCachePrecision.Fp16 : Glacier.Inference.Memory.KvCachePrecision.Fp32;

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

    public Qwen2VulkanModel(ModelWeights weights, int maxSeqLen, int deviceOrdinal = 0)
        : base(weights, maxSeqLen, deviceOrdinal)
    {
        if (!IsSupported(weights, out string why))
            throw new NotSupportedException($"Vulkan runner cannot execute this model: {why}.");

        try
        {
            LoadBaseKernels(_w.IsMoe);
            _pSwiGlu = _vk.LoadEmbedded("elementwise_swiglu", 3, 4);
            bool allowFp16Kv = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_FP32_KV"), "1", StringComparison.Ordinal);
            _useFp16Kv = allowFp16Kv &&
                         HasEmbeddedShader("gqa_prep_f16") && HasEmbeddedShader("gqa_decode_f16") &&
                         HasEmbeddedShader("gqa_prep_batch_f16") && HasEmbeddedShader("gqa_decode_batch_f16");
            _pGqaPrep = _vk.LoadEmbedded(_useFp16Kv ? "gqa_prep_f16" : "gqa_prep", 8, 40);
            _pGqaDecode = _vk.LoadEmbedded(_useFp16Kv ? "gqa_decode_f16" : "gqa_decode", 4, 24);
            if (_w.IsMoe)
            {
                _pF32 = _vk.LoadEmbedded("f32_matvec", 3, 8);
                _pTopk = _vk.LoadEmbedded("moe_topk", 3, 12);
                _pComb = _vk.LoadEmbedded("moe_combine", 6, 12);
            }
            if (_w.ArchitectureFamily == UniversalArchitecture.Lfm2)
            {
                _pShortConv = _vk.LoadEmbedded("shortconv", 4, 8);
            }
            if (_w.IsMla)
            {
                _pMlaPrep = _vk.LoadEmbedded("mla_prep", 6, 36);
                _pMlaDecode = _vk.LoadEmbedded("mla_decode", 4, 24);
                if (_w.IsDsa)
                {
                    _pDsaTopk = _vk.LoadEmbedded("dsa_topk", 5, 16);
                    _pMlaSparseDecode = _vk.LoadEmbedded("mla_sparse_decode", 5, 24);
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
            _eps = eps; _attnScale = attnScale; _isNeox = isNeox;
            _useEmbedScale = useEmbedScale; _useResidualScale = useResidualScale; _pScale = pScale;
            _canBatch = !_w.IsMoe && !_w.IsMla && _w.ArchitectureFamily != UniversalArchitecture.Lfm2;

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
            if (_enableVkQ8Gemv && _pQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct)
                (dQ8Q, dQ8D) = AllocQ8Pair(maxQ8Single);

            long kvBytes = (long)nKv * _maxSeqLen * hd * (_useFp16Kv ? 2L : 4L);
            for (int i = 0; i < _w.BlockCount; i++)
            {
                var l = _w.Layers[i];
                var dAttnNorm = UploadFloats(l.AttnNormWeight, E);
                var dFfnNorm = UploadFloats(l.FfnNormWeight, E);
                var dAttnOut = l.AttnOutWeight != null ? UploadBytes(l.AttnOutWeight, GgufTypeSize(l.AttnOutType, (long)E * attnOutDim)) : null!;

                AddRmsNorm(_layerOps, _dX, dAttnNorm, _dNorm, E, eps);
                if (l.SsmConv1dWeight != null && l.SsmOutWeight != null)
                {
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

                        if (CanUseQ8Gemv(l.QkvType, E)) AddQuantQ8(_layerOps, _dNorm, dQ8Q!, dQ8D!, E);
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

                        if (CanUseQ8Gemv(l.QType, E) || CanUseQ8Gemv(l.KType, E) || CanUseQ8Gemv(l.VType, E))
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
                    _layerOps.Add(new Op
                    {
                        K = _pGqaDecode,
                        Set = _vk.MakeSet(_pGqaDecode, _dQOut, kCache, vCache, _dAttnOut),
                        Push = [0u, (uint)nQ, (uint)nKv, (uint)_maxSeqLen, (uint)hd, FBits(attnScale)],
                        Gx = (uint)nQ,
                        Patch = Patch.KvLen,
                    });
                    if (CanUseQ8Gemv(l.AttnOutType, qDim)) AddQuantQ8(_layerOps, _dAttnOut, dQ8Q!, dQ8D!, qDim);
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
                            Gate = null!, Up = null!, Down = null!,
                            KCache = kCache, VCache = vCache,
                            QType = qType, KType = kType, VType = vType, AttnOutType = l.AttnOutType,
                            HasQkNorm = hasQkNorm
                        });
                    }
                }
                if (useResidualScale)
                    _layerOps.Add(new Op { K = pScale!, Set = _vk.MakeSet(pScale!, _dProj, _dProj), Push = [(uint)E, 0u, FBits(_w.ResidualScale)], Gx = (uint)((E + 255) / 256) });
                AddVec(_layerOps, _pAdd, _dX, _dProj, _dX, E);

                AddRmsNorm(_layerOps, _dX, dFfnNorm, _dNorm, E, eps);
                if (l.IsMoe)
                {
                    var dRouter = UploadFloats(l.FfnGateInpWeight, nExp * E);
                    long gateSlice = GgufTypeSize(l.FfnGateExpsType, (long)moeF * E);
                    long upSlice = GgufTypeSize(l.FfnUpExpsType, (long)moeF * E);
                    long downSlice = GgufTypeSize(l.FfnDownExpsType, (long)E * moeF);
                    var dGateE = UploadBytes(l.FfnGateExpsWeight, gateSlice * nExp);
                    var dUpE = UploadBytes(l.FfnUpExpsWeight, upSlice * nExp);
                    var dDownE = UploadBytes(l.FfnDownExpsWeight, downSlice * nExp);

                    _layerOps.Add(new Op { K = _pF32!, Set = _vk.MakeSet(_pF32!, dRouter, _dNorm, dRouterLogits!), Push = [(uint)E, (uint)nExp], Gx = (uint)((nExp + 3) / 4) });
                    _layerOps.Add(new Op { K = _pTopk!, Set = _vk.MakeSet(_pTopk!, dRouterLogits!, dIdx!, dTw!), Push = [(uint)nExp, (uint)topK, _w.NormTopK ? 1u : 0u], Gx = 1 });
                    AddMoeMv(_layerOps, l.FfnGateExpsType, dGateE, dIdx!, _dNorm, dMoeGate!, E, moeF, gateSlice, 0, topK);
                    AddMoeMv(_layerOps, l.FfnUpExpsType, dUpE, dIdx!, _dNorm, dMoeUp!, E, moeF, upSlice, 0, topK);
                    AddVec(_layerOps, _pSwiGlu, dMoeGate!, dMoeUp!, dMoeAct!, topK * moeF);
                    AddMoeMv(_layerOps, l.FfnDownExpsType, dDownE, dIdx!, dMoeAct!, dMoeDown!, moeF, E, downSlice, moeF, topK);

                    bool hasShExp = l.FfnGateShexpWeight != null && shF > 0;
                    if (hasShExp)
                    {
                        var dSgW = UploadBytes(l.FfnGateShexpWeight, GgufTypeSize(l.FfnGateShexpType, (long)shF * E));
                        var dSuW = UploadBytes(l.FfnUpShexpWeight, GgufTypeSize(l.FfnUpShexpType, (long)shF * E));
                        var dSdW = UploadBytes(l.FfnDownShexpWeight, GgufTypeSize(l.FfnDownShexpType, (long)E * shF));
                        AddQmv(_layerOps, l.FfnGateShexpType, dSgW, _dNorm, dShGate!, E, shF);
                        AddQmv(_layerOps, l.FfnUpShexpType, dSuW, _dNorm, dShUp!, E, shF);
                        AddVec(_layerOps, _pSwiGlu, dShGate!, dShUp!, dShAct!, shF);
                        AddQmv(_layerOps, l.FfnDownShexpType, dSdW, dShAct!, dShDown!, shF, E);
                    }
                    bool hasShGate = l.FfnGateInpShexpWeight != null;
                    var dShGateInp = hasShGate ? UploadFloats(l.FfnGateInpShexpWeight, E) : _dDummyNorm;
                    _layerOps.Add(new Op
                    {
                        K = _pComb!,
                        Set = _vk.MakeSet(_pComb!, _dX, _dNorm, dShGateInp, dMoeDown!, dTw!, hasShExp ? dShDown! : dZeroE!),
                        Push = [(uint)E, (uint)topK, hasShGate ? 1u : 0u],
                        Gx = 1,
                    });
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

                    if (CanUseQ8Gemv(gateUpType, E) || CanUseQ8Gemv(l.FfnUpType, E))
                        AddQuantQ8(_layerOps, _dNorm, dQ8Q!, dQ8D!, E);
                    AddQmv(_layerOps, gateUpType, dGateW, _dNorm, _dGate, E, ffnDim, dQ8Q, dQ8D);
                    AddQmv(_layerOps, l.FfnUpType, dUpW, _dNorm, _dUp, E, ffnDim, dQ8Q, dQ8D);
                    VulkanCompute.GBuf? dGateBias = null, dUpBias = null;
                    if (l.FfnUpBias != null)
                    {
                        dGateBias = UploadFloats(l.FfnUpBias, ffnDim); AddVec(_layerOps, _pAdd, _dGate, dGateBias, _dGate, ffnDim);
                        dUpBias = UploadFloats(l.FfnUpBias + ffnDim, ffnDim); AddVec(_layerOps, _pAdd, _dUp, dUpBias, _dUp, ffnDim);
                    }
                    AddVec(_layerOps, _pSwiGlu, _dGate, _dUp, _dGate, ffnDim);
                    if (CanUseQ8Gemv(l.FfnDownType, ffnDim)) AddQuantQ8(_layerOps, _dGate, dQ8Q!, dQ8D!, ffnDim);
                    AddQmv(_layerOps, l.FfnDownType, dDownW, _dGate, _dProj, ffnDim, E, dQ8Q, dQ8D);
                    if (useResidualScale)
                        _layerOps.Add(new Op { K = pScale!, Set = _vk.MakeSet(pScale!, _dProj, _dProj), Push = [(uint)E, 0u, FBits(_w.ResidualScale)], Gx = (uint)((E + 255) / 256) });
                    AddVec(_layerOps, _pAdd, _dX, _dProj, _dX, E);

                    if (_canBatch && _batchLayers.Count > i)
                    {
                        var bl = _batchLayers[i];
                        bl.Gate = dGateW; bl.Up = dUpW; bl.Down = dDownW;
                        bl.GateBias = dGateBias; bl.UpBias = dUpBias;
                        bl.GateType = gateUpType; bl.UpType = l.FfnUpType; bl.DownType = l.FfnDownType;
                    }
                }
            }

            AddRmsNorm(_finalOps, _dX, _dOutNorm, _dNorm, E, eps);
            if (CanUseQ8Gemv(_w.OutType, E)) AddQuantQ8(_finalOps, _dNorm, dQ8Q!, dQ8D!, E);
            AddQmv(_finalOps, _w.OutType, _dOutput, _dNorm, _dLogits, E, _vocab, dQ8Q, dQ8D);
            if (useLogitScale)
                _finalOps.Add(new Op { K = pScale!, Set = _vk.MakeSet(pScale!, _dLogits, _dLogits), Push = [(uint)_vocab, 0u, FBits(1.0f / _w.LogitScale)], Gx = (uint)((_vocab + 255) / 256) });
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

        LoadBatchKernels(loadMoe: false);
        if (_pEmbedBatch[QIdx(_w.EmbdType)] == null)
            return false;
        foreach (var m in _batchLayers)
        {
            if (_pQmm[QIdx(m.QType)] == null || _pQmm[QIdx(m.KType)] == null || _pQmm[QIdx(m.VType)] == null ||
                _pQmm[QIdx(m.AttnOutType)] == null || _pQmm[QIdx(m.GateType)] == null ||
                _pQmm[QIdx(m.UpType)] == null || _pQmm[QIdx(m.DownType)] == null)
                return false;
        }

        _pGqaPrepB = _vk.LoadEmbedded(_useFp16Kv ? "gqa_prep_batch_f16" : "gqa_prep_batch", 8, 44, writeBindingMask: (1u << 5) | (1u << 6) | (1u << 7));
        _pGqaDecodeB = _vk.LoadEmbedded(_useFp16Kv ? "gqa_decode_batch_f16" : "gqa_decode_batch", 4, 28, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

        _dTokIds = _vk.Alloc(BatchMax * 4L);
        _bX = _vk.AllocDeviceOnly((long)BatchMax * _E * 4);
        _bNorm = _vk.AllocDeviceOnly((long)BatchMax * _E * 4);
        _bQ = _vk.AllocDeviceOnly((long)BatchMax * _qDim * 4);
        _bK = _vk.AllocDeviceOnly((long)BatchMax * _kvDim * 4);
        _bV = _vk.AllocDeviceOnly((long)BatchMax * _kvDim * 4);
        _bQOut = _vk.AllocDeviceOnly((long)BatchMax * _qDim * 4);
        _bAttnOut = _vk.AllocDeviceOnly((long)BatchMax * _qDim * 4);
        _bProj = _vk.AllocDeviceOnly((long)BatchMax * _E * 4);
        _bGate = _vk.AllocDeviceOnly((long)BatchMax * _ffnDim * 4);
        _bUp = _vk.AllocDeviceOnly((long)BatchMax * _ffnDim * 4);
        if (_enableVkQ8Gemm && _pQuantQ8_1 != null && _ctx.HasCooperativeMatrixInt8Rdna3)
        {
            (_bQ8Q, _bQ8D) = AllocQ8Pair((long)BatchMax * Math.Max(_E, Math.Max(_qDim, _ffnDim)));
            _bNormQ8Set = _vk.MakeSet(_pQuantQ8_1, _bNorm, _bQ8Q, _bQ8D);
            _bAttnQ8Set = _vk.MakeSet(_pQuantQ8_1, _bAttnOut, _bQ8Q, _bQ8D);
            _bGateQ8Set = _vk.MakeSet(_pQuantQ8_1, _bGate, _bQ8Q, _bQ8D);
        }
        _tokUpload = new uint[BatchMax];

        var embK = _pEmbedBatch[QIdx(_w.EmbdType)]!;
        _bEmbedSet = _vk.MakeSet(embK, _dEmbd, _bX, _dTokIds);
        if (_useEmbedScale || _useResidualScale)
            _bEmbedScaleSet = _vk.MakeSet(_pScale!, _bX, _bX);
        if (_useResidualScale)
            _bResScaleSet = _vk.MakeSet(_pScale!, _bProj, _bProj);
        _bCopyLastSet = _vk.MakeSet(_pCopyF32!, _bX, _dX);
        _bAddProjSet = _vk.MakeSet(_pAdd, _bX, _bProj, _bX);
        _bSwigluSet = _vk.MakeSet(_pSwiGlu, _bGate, _bUp, _bGate);

        foreach (var m in _batchLayers)
        {
            m.AttnNormSet = _vk.MakeSet(_pRmsNorm, _bX, m.AttnNorm, _bNorm);
            m.FfnNormSet = _vk.MakeSet(_pRmsNorm, _bX, m.FfnNorm, _bNorm);
            m.NeedsQ8AttnIn = CanUseQ8Wmma(m.QType, _E) || CanUseQ8Wmma(m.KType, _E) || CanUseQ8Wmma(m.VType, _E);
            m.NeedsQ8AttnOut = CanUseQ8Wmma(m.AttnOutType, _qDim);
            m.NeedsQ8FfnIn = CanUseQ8Wmma(m.GateType, _E) || CanUseQ8Wmma(m.UpType, _E);
            m.NeedsQ8FfnDown = CanUseQ8Wmma(m.DownType, _ffnDim);
            m.QSet = MakeQmmSet(m.QType, m.Q, _bNorm, _bQ, _bQ8Q, _bQ8D);
            m.KSet = MakeQmmSet(m.KType, m.K, _bNorm, _bK, _bQ8Q, _bQ8D);
            m.VSet = MakeQmmSet(m.VType, m.V, _bNorm, _bV, _bQ8Q, _bQ8D);
            if (m.QBias != null) m.QBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bQ, m.QBias);
            if (m.KBias != null) m.KBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bK, m.KBias);
            if (m.VBias != null) m.VBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bV, m.VBias);
            m.GqaPrepSet = _vk.MakeSet(_pGqaPrepB, _bQ, _bK, _bV, m.QNorm, m.KNorm, _bQOut, m.KCache, m.VCache);
            m.GqaDecSet = _vk.MakeSet(_pGqaDecodeB, _bQOut, m.KCache, m.VCache, _bAttnOut);
            m.AttnOutSet = MakeQmmSet(m.AttnOutType, m.AttnOut, _bAttnOut, _bProj, _bQ8Q, _bQ8D);
            if (m.AttnOutBias != null) m.AttnOutBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bProj, m.AttnOutBias);
            m.GateSet = MakeQmmSet(m.GateType, m.Gate, _bNorm, _bGate, _bQ8Q, _bQ8D);
            m.UpSet = MakeQmmSet(m.UpType, m.Up, _bNorm, _bUp, _bQ8Q, _bQ8D);
            if (m.GateBias != null) m.GateBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bGate, m.GateBias);
            if (m.UpBias != null) m.UpBiasSet = _vk.MakeSet(_pBiasAddBatch!, _bUp, m.UpBias);
            m.DownSet = MakeQmmSet(m.DownType, m.Down, _bGate, _bProj, _bQ8Q, _bQ8D);
        }
        return true;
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
        var embK = _pEmbedBatch[QIdx(_w.EmbdType)]!;

        for (int offset = 0; offset < tokens.Length; offset += BatchMax)
        {
            int b = Math.Min(BatchMax, tokens.Length - offset);
            int chunkPos = startPos + offset;
            bool isLastChunk = offset + b == tokens.Length;

            for (int i = 0; i < b; i++)
            {
                int tok = tokens[offset + i];
                if ((uint)tok >= (uint)_vocab)
                    throw new ArgumentOutOfRangeException(nameof(tokens), tok, "Token id outside vocabulary.");
                _tokUpload![i] = (uint)tok;
            }
            fixed (uint* pTok = _tokUpload)
                _dTokIds!.UploadFrom(pTok, b * 4L);

            _vk.Begin();
            _vk.Dispatch(embK, _bEmbedSet, [(uint)_E, (uint)b], (uint)b);
            uint gxBE = (uint)((b * _E + 255) / 256);
            if (_useEmbedScale)
                _vk.Dispatch(_pScale!, _bEmbedScaleSet, [(uint)(b * _E), 0u, FBits(_w.EmbeddingScale)], gxBE);

            uint gxFfn = (uint)((b * _ffnDim + 255) / 256);
            for (int li = 0; li < _batchLayers.Count; li++)
            {
                var m = _batchLayers[li];
                _vk.Dispatch(_pRmsNorm, m.AttnNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
                if (b >= 16 && m.NeedsQ8AttnIn) DispatchQuantQ8(_bNormQ8Set, _E, b);
                DispatchQmm(m.QType, m.QSet, _E, _qDim, b);
                DispatchQmm(m.KType, m.KSet, _E, _kvDim, b);
                DispatchQmm(m.VType, m.VSet, _E, _kvDim, b);
                if (m.QBias != null) DispatchBiasBatch(m.QBiasSet, _qDim, b);
                if (m.KBias != null) DispatchBiasBatch(m.KBiasSet, _kvDim, b);
                if (m.VBias != null) DispatchBiasBatch(m.VBiasSet, _kvDim, b);

                _vk.Dispatch(_pGqaPrepB!, m.GqaPrepSet,
                    [(uint)chunkPos, (uint)b, (uint)_nQ, (uint)_nKv, (uint)_maxSeqLen, (uint)_hd, (uint)_w.RopeDimensionCount, m.HasQkNorm, _isNeox, epsBits, freqBits],
                    (uint)(_nQ + 2 * _nKv), (uint)b);
                _vk.Dispatch(_pGqaDecodeB!, m.GqaDecSet,
                    [(uint)chunkPos, (uint)b, (uint)_nQ, (uint)_nKv, (uint)_maxSeqLen, (uint)_hd, scaleBits],
                    (uint)_nQ, (uint)((b + 3) / 4));

                if (b >= 16 && m.NeedsQ8AttnOut) DispatchQuantQ8(_bAttnQ8Set, _qDim, b);
                DispatchQmm(m.AttnOutType, m.AttnOutSet, _qDim, _E, b);
                if (m.AttnOutBias != null) DispatchBiasBatch(m.AttnOutBiasSet, _E, b);
                if (_useResidualScale) _vk.Dispatch(_pScale!, _bResScaleSet, [(uint)(b * _E), 0u, resScaleBits], gxBE);
                _vk.Dispatch(_pAdd, _bAddProjSet, [(uint)(b * _E)], gxBE);

                _vk.Dispatch(_pRmsNorm, m.FfnNormSet, [(uint)_E, (uint)b, epsBits], (uint)b);
                if (b >= 16 && m.NeedsQ8FfnIn) DispatchQuantQ8(_bNormQ8Set, _E, b);
                DispatchQmm(m.GateType, m.GateSet, _E, _ffnDim, b);
                DispatchQmm(m.UpType, m.UpSet, _E, _ffnDim, b);
                if (m.GateBias != null) DispatchBiasBatch(m.GateBiasSet, _ffnDim, b);
                if (m.UpBias != null) DispatchBiasBatch(m.UpBiasSet, _ffnDim, b);
                _vk.Dispatch(_pSwiGlu, _bSwigluSet, [(uint)(b * _ffnDim)], gxFfn);
                if (b >= 16 && m.NeedsQ8FfnDown) DispatchQuantQ8(_bGateQ8Set, _ffnDim, b);
                DispatchQmm(m.DownType, m.DownSet, _ffnDim, _E, b);
                if (_useResidualScale) _vk.Dispatch(_pScale!, _bResScaleSet, [(uint)(b * _E), 0u, resScaleBits], gxBE);
                _vk.Dispatch(_pAdd, _bAddProjSet, [(uint)(b * _E)], gxBE);

                if (b >= 1024 && (li & 15) == 15 && li + 1 < _batchLayers.Count)
                {
                    _vk.SubmitAndWait();
                    _vk.Begin();
                }
            }

            if (isLastChunk && computeLogits)
            {
                _vk.Dispatch(_pCopyF32!, _bCopyLastSet, [(uint)_E, (uint)((b - 1) * _E), 0u], (uint)((_E + 255) / 256));
                RunFinalOps(chunkPos + b - 1);
            }
            _vk.SubmitAndWait();
        }
    }
}
