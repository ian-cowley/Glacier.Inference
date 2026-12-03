namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

public sealed unsafe partial class Gemma4VulkanModel
{
    private sealed class VulkanMtpState
    {
        public required VulkanCompute.GBuf HiddenHistory { get; init; }
        public required bool[] HistoryValid { get; init; }
        public required bool UsePostNormHidden { get; init; }
        public required IntPtr SingleOutNormSet { get; init; }
        public IntPtr BatchOutNormSet { get; set; }
        public required IntPtr CopyDXToHistSet { get; init; }
        public IntPtr CopyBXToHistSet { get; set; }

        public required VulkanCompute.GBuf Emb { get; init; }
        public required VulkanCompute.GBuf PrevHid { get; init; }
        public required VulkanCompute.GBuf EmbNorm { get; init; }
        public required VulkanCompute.GBuf HidNorm { get; init; }
        public required VulkanCompute.GBuf EhConcat { get; init; }
        public required VulkanCompute.GBuf Hidden { get; init; }
        public required VulkanCompute.GBuf KCache { get; init; }
        public required VulkanCompute.GBuf VCache { get; init; }

        public required List<Op> PrepareFromHistoryOps { get; init; }
        public required List<Op> PrepareFromDraftOps { get; init; }
        public required List<Op> PrepareFromLastXOps { get; init; }
        public required List<Op> LayerOps { get; init; }
        public required List<Op> KvSyncOps { get; init; }
        public required List<Op> LogitOps { get; init; }

        public required bool UseHostEmbedUpload { get; init; }
        public byte* SidecarEmbdPtr { get; init; }
        public GgufType SidecarEmbdType { get; init; }
        public float[]? HostEmbScratch { get; init; }
        public VulkanCompute.GBuf? SyncEmbChunk { get; init; }
        public float[]? HostSyncEmbChunk { get; init; }
        public IntPtr CopySyncChunkToEmbSet { get; init; }
        public float EmbedScale { get; init; }
    }

    private const int MtpSyncChunk = 32;
    private VulkanMtpState? _mtpState;
    private bool _mtpFusedGreedyReady;

    internal bool IsGpuMtpEnabled => _mtpState != null;

    internal bool TryEnableGpuMtp(GgufFile gguf, int mtpBlockIndex)
    {
        if (_mtpState != null)
            return true;

        _pCopyF32 ??= _vk.LoadEmbedded("copy_f32", 2, 12, writeBindingMask: 1u << 1);

        string blkPrefix = mtpBlockIndex >= 0 ? $"blk.{mtpBlockIndex}." : string.Empty;
        string nextnPrefix = blkPrefix + "nextn.";
        string layerPrefix = mtpBlockIndex >= 0 ? $"blk.{mtpBlockIndex}." : "mtp.blk.0.";

        if (!TryGetMtpTensor(gguf, out var ehProjT, $"{nextnPrefix}eh_proj.weight", "mtp.eh_proj.weight") &&
            !TryGetMtpTensor(gguf, out _, $"{nextnPrefix}fc_emb.weight", "mtp.fc_emb.weight"))
        {
            return false;
        }

        TryGetMtpTensor(gguf, out var fcEmbT, $"{nextnPrefix}fc_emb.weight", "mtp.fc_emb.weight");
        TryGetMtpTensor(gguf, out var fcHidT, $"{nextnPrefix}fc_hidden.weight", "mtp.fc_hidden.weight");
        if (ehProjT == null && (fcEmbT == null || fcHidT == null))
            return false;

        TryGetMtpTensor(gguf, out var enormT, $"{nextnPrefix}enorm.weight", "mtp.enorm.weight");
        TryGetMtpTensor(gguf, out var hnormT, $"{nextnPrefix}hnorm.weight", "mtp.hnorm.weight");
        TryGetMtpTensor(gguf, out var shNormT, $"{nextnPrefix}shared_head_norm.weight", $"{nextnPrefix}shared_head.norm.weight", "mtp.shared_head_norm.weight");
        TryGetMtpTensor(gguf, out var shHeadT, $"{nextnPrefix}shared_head_head.weight", $"{nextnPrefix}shared_head.head.weight", $"{nextnPrefix}shared_head.weight", "mtp.shared_head_head.weight");

        TryGetMtpTensor(gguf, out var attnNormT, $"{layerPrefix}attn_norm.weight", $"{layerPrefix}input_layernorm.weight");
        TryGetMtpTensor(gguf, out var qT, $"{layerPrefix}attn_q.weight");
        TryGetMtpTensor(gguf, out var qBiasT, $"{layerPrefix}attn_q.bias");
        TryGetMtpTensor(gguf, out var kT, $"{layerPrefix}attn_k.weight");
        TryGetMtpTensor(gguf, out var kBiasT, $"{layerPrefix}attn_k.bias");
        TryGetMtpTensor(gguf, out var vT, $"{layerPrefix}attn_v.weight");
        TryGetMtpTensor(gguf, out var vBiasT, $"{layerPrefix}attn_v.bias");
        TryGetMtpTensor(gguf, out var outT, $"{layerPrefix}attn_output.weight");
        TryGetMtpTensor(gguf, out var outBiasT, $"{layerPrefix}attn_output.bias");
        TryGetMtpTensor(gguf, out var qNormT, $"{layerPrefix}attn_q_norm.weight");
        TryGetMtpTensor(gguf, out var kNormT, $"{layerPrefix}attn_k_norm.weight");

        if (qT == null || kT == null || vT == null || outT == null)
            return false;

        int headDim = qNormT != null && qNormT.Dimensions.Length > 0
            ? (int)qNormT.Dimensions[0]
            : (gguf.HeadDim > 0 ? gguf.HeadDim : _w.HeadDim);
        if (headDim <= 0 || headDim > 512)
            return false;

        int nQ = outT.Dimensions.Length >= 1 ? Math.Max(1, (int)outT.Dimensions[0] / headDim) : _nQ;
        int nKv = kT.Dimensions.Length >= 2 ? Math.Max(1, (int)kT.Dimensions[1] / headDim) : _w.HeadCountKv;
        int qDim = nQ * headDim;
        int kvDim = nKv * headDim;
        if (nQ <= 0 || nKv <= 0 || nQ % nKv != 0 ||
            qT.Dimensions.Length < 2 || (int)qT.Dimensions[0] != _E || (int)qT.Dimensions[1] != qDim ||
            kT.Dimensions.Length < 2 || (int)kT.Dimensions[1] != kvDim ||
            vT.Dimensions.Length < 2 || (int)vT.Dimensions[1] != kvDim)
        {
            return false;
        }

        if (ehProjT != null &&
            (ehProjT.Dimensions.Length < 2 || (int)ehProjT.Dimensions[0] != 2 * _E || (int)ehProjT.Dimensions[1] != _E))
        {
            return false;
        }

        TryGetMtpTensor(gguf, out var ffnNormT, $"{layerPrefix}ffn_norm.weight", $"{layerPrefix}post_attention_norm.weight");
        TryGetMtpTensor(gguf, out var ffnGateT, $"{layerPrefix}ffn_gate.weight");
        TryGetMtpTensor(gguf, out var ffnUpT, $"{layerPrefix}ffn_up.weight");
        TryGetMtpTensor(gguf, out var ffnUpBiasT, $"{layerPrefix}ffn_up.bias");
        TryGetMtpTensor(gguf, out var ffnDownT, $"{layerPrefix}ffn_down.weight");
        if (ffnUpT == null || ffnDownT == null)
            return false;

        if (ehProjT != null && !IsKernelType(ehProjT.Type)) return false;
        if (fcEmbT != null && !IsKernelType(fcEmbT.Type)) return false;
        if (fcHidT != null && !IsKernelType(fcHidT.Type)) return false;
        if (!IsKernelType(qT.Type) || !IsKernelType(kT.Type) || !IsKernelType(vT.Type) || !IsKernelType(outT.Type))
            return false;
        if (ffnGateT != null && !IsKernelType(ffnGateT.Type)) return false;
        if (!IsKernelType(ffnUpT.Type) || !IsKernelType(ffnDownT.Type)) return false;

        bool reuseTrunkHead = shHeadT == null || (ReferenceEquals(gguf, _w.Gguf) && shHeadT.Name == "output.weight");
        if (!reuseTrunkHead && shHeadT != null && !IsKernelType(shHeadT.Type))
            return false;

        bool isSidecar = !ReferenceEquals(gguf, _w.Gguf);
        byte* sideEmbdPtr = null;
        GgufType sideEmbdType = _w.EmbdType;
        if (isSidecar && gguf.TryGetTensor("token_embd.weight", out var sideEmbdT) && sideEmbdT != null)
        {
            sideEmbdPtr = gguf.GetTensorPointer(sideEmbdT);
            sideEmbdType = sideEmbdT.Type;
        }
        bool useHostEmbedUpload = sideEmbdPtr != null || _pEmbed[QIdx(_w.EmbdType)] == null;

        try
        {
            VulkanCompute.GBuf? LoadFloat32PtrFromGguf(GgufTensorInfo? t, int count)
            {
                if (t == null) return null;
                if (ReferenceEquals(gguf, _w.Gguf))
                    return UploadFloats(_w.LoadFloat32Pointer(t), count);
                var tmp = new float[count];
                byte* raw = gguf.GetTensorPointer(t);
                fixed (float* dst = tmp)
                {
                    if (t.Type == GgufType.F32)
                        Buffer.MemoryCopy(raw, dst, (ulong)count * 4, (ulong)count * 4);
                    else
                        QuantKernels.ExtractEmbedding(t.Type, raw, 0, dst, count);
                    return _vk.AllocDeviceFrom(dst, count * 4L);
                }
            }

            Op CopyF32(VulkanCompute.GBuf src, VulkanCompute.GBuf dst, int count, uint srcOff = 0u, uint dstOff = 0u, string name = "mtp_copy") => new()
            {
                Name = name,
                K = _pCopyF32!,
                Set = _vk.MakeSet(_pCopyF32!, src, dst),
                Push = [(uint)count, srcOff, dstOff],
                Gx = (uint)((count + 255) / 256)
            };

            string arch = gguf.Architecture;
            float mtpEps = gguf.Metadata.ContainsKey($"{arch}.attention.layer_norm_rms_epsilon") ? gguf.RmsNormEps : _eps;
            int ropeDim = gguf.RopeDimensionCount > 0 ? gguf.RopeDimensionCount : headDim;
            float ropeFreq = gguf.Metadata.ContainsKey($"{arch}.rope.freq_base")
                ? gguf.RopeFreqBase
                : (_w.RopeFreqBaseSwa > 0 ? _w.RopeFreqBaseSwa : _w.RopeFreqBase);
            uint hasVNorm = gguf.GetMetadataUInt32($"{arch}.mtp.v_norm", 1u) != 0 ? 1u : 0u;
            float attnScale = gguf.Metadata.ContainsKey($"{arch}.mtp.attn_scale")
                ? gguf.GetMetadataSingle($"{arch}.mtp.attn_scale", 1.0f)
                : 1.0f;
            string ffnAct = gguf.GetMetadataString($"{arch}.mtp.ffn_activation", "geglu");
            VulkanCompute.Kernel actKernel = string.Equals(ffnAct, "swiglu", StringComparison.OrdinalIgnoreCase)
                ? _vk.LoadEmbedded("elementwise_swiglu", 3, 4, writeBindingMask: 1u << 2)
                : _pGeGlu;

            int mtpFfnDim = (int)ffnDownT.Dimensions[0];
            var hiddenHistory = _vk.AllocDeviceOnly((long)_maxSeqLen * _E * 4L);
            var historyValid = new bool[_maxSeqLen];
            var embBuf = useHostEmbedUpload ? _vk.Alloc(_E * 4L) : _vk.AllocDeviceOnly(_E * 4L);
            VulkanCompute.GBuf? syncEmbChunk = null;
            float[]? hostSyncEmbChunk = null;
            IntPtr copySyncChunkToEmbSet = IntPtr.Zero;
            if (useHostEmbedUpload)
            {
                syncEmbChunk = _vk.Alloc((long)MtpSyncChunk * _E * 4L);
                hostSyncEmbChunk = new float[MtpSyncChunk * _E];
                copySyncChunkToEmbSet = _vk.MakeSet(_pCopyF32!, syncEmbChunk, embBuf);
            }

            var prevHid = _vk.AllocDeviceOnly(_E * 4L);
            var embNorm = _vk.AllocDeviceOnly(_E * 4L);
            var hidNorm = _vk.AllocDeviceOnly(_E * 4L);
            var ehConcat = _vk.AllocDeviceOnly(2L * _E * 4L);
            var hidden = _vk.AllocDeviceOnly(_E * 4L);

            var mtpNorm = _vk.AllocDeviceOnly(_E * 4L);
            var mtpQ = _vk.AllocDeviceOnly((long)qDim * 4L);
            var mtpK = _vk.AllocDeviceOnly((long)kvDim * 4L);
            var mtpV = _vk.AllocDeviceOnly((long)kvDim * 4L);
            var mtpQOut = _vk.AllocDeviceOnly((long)qDim * 4L);
            var mtpAttnOut = _vk.AllocDeviceOnly((long)qDim * 4L);
            var mtpProj = _vk.AllocDeviceOnly(_E * 4L);
            var mtpGate = _vk.AllocDeviceOnly((long)mtpFfnDim * 4L);
            var mtpUp = _vk.AllocDeviceOnly((long)mtpFfnDim * 4L);

            var kCache = _vk.AllocDeviceOnly((long)nKv * _maxSeqLen * headDim * 4L);
            var vCache = _vk.AllocDeviceOnly((long)nKv * _maxSeqLen * headDim * 4L);

            VulkanCompute.GBuf? mtpQ8Q = null, mtpQ8D = null;
            if (_enableVkQ8Gemv && _pQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct)
            {
                int maxQ8 = Math.Max(2 * _E, Math.Max(qDim, mtpFfnDim));
                (mtpQ8Q, mtpQ8D) = AllocQ8Pair(maxQ8);
            }

            float embedScale = MathF.Sqrt(_E);
            var prepHist = new List<Op>(3);
            var prepDraft = new List<Op>(3);
            var prepLastX = new List<Op>(3);
            if (!useHostEmbedUpload)
            {
                var kEmb = _pEmbed[QIdx(_w.EmbdType)]!;
                var embedOp = new Op
                {
                    Name = "mtp_embed",
                    K = kEmb,
                    Set = _vk.MakeSet(kEmb, _dEmbd, embBuf),
                    Push = [(uint)_E, 0u],
                    Gx = (uint)((_E + 255) / 256),
                    Patch = Patch.Token
                };
                var scaleOp = new Op
                {
                    Name = "mtp_embed_scale",
                    K = _pScale,
                    Set = _vk.MakeSet(_pScale, embBuf, embBuf),
                    Push = [(uint)_E, 0u, FBits(embedScale)],
                    Gx = (uint)((_E + 255) / 256)
                };
                prepHist.Add(embedOp); prepHist.Add(scaleOp);
                prepDraft.Add(embedOp); prepDraft.Add(scaleOp);
                prepLastX.Add(embedOp); prepLastX.Add(scaleOp);
            }

            bool usePostNormHidden = gguf.GetMetadataUInt32($"{arch}.mtp.use_post_norm_hidden", 0u) != 0;

            prepHist.Add(CopyF32(hiddenHistory, prevHid, _E, 0u, 0u, "mtp_copy_hist"));
            prepDraft.Add(CopyF32(hidden, prevHid, _E, 0u, 0u, "mtp_copy_draft"));
            if (usePostNormHidden)
                AddRmsNorm(prepLastX, _dX, _dOutNorm, prevHid, _E, _eps);
            else
                prepLastX.Add(CopyF32(_dX, prevHid, _E, 0u, 0u, "mtp_copy_dx"));

            var enorm = LoadFloat32PtrFromGguf(enormT, _E);
            var hnorm = LoadFloat32PtrFromGguf(hnormT, _E);

            var layerOps = new List<Op>(40);
            var kvSyncOps = new List<Op>(24);
            void AddBoth(Op op) { layerOps.Add(op); kvSyncOps.Add(op); }

            if (enorm != null) AddBoth(new Op { Name = "mtp_enorm", K = _pRmsNorm, Set = _vk.MakeSet(_pRmsNorm, embBuf, enorm, embNorm), Push = [(uint)_E, 1u, FBits(mtpEps)], Gx = 1 });
            else AddBoth(CopyF32(embBuf, embNorm, _E));

            if (hnorm != null) AddBoth(new Op { Name = "mtp_hnorm", K = _pRmsNorm, Set = _vk.MakeSet(_pRmsNorm, prevHid, hnorm, hidNorm), Push = [(uint)_E, 1u, FBits(mtpEps)], Gx = 1 });
            else AddBoth(CopyF32(prevHid, hidNorm, _E));

            if (ehProjT != null)
            {
                var ehProjW = UploadBytes(gguf.GetTensorPointer(ehProjT), GgufTypeSize(ehProjT.Type, (long)2 * _E * _E));
                AddBoth(CopyF32(embNorm, ehConcat, _E, 0u, 0u, "mtp_concat_emb"));
                AddBoth(CopyF32(hidNorm, ehConcat, _E, 0u, (uint)_E, "mtp_concat_hid"));
                int ehStart = layerOps.Count;
                if (mtpQ8Q != null && CanUseQ8Gemv(ehProjT.Type, 2 * _E))
                    AddQuantQ8(layerOps, ehConcat, mtpQ8Q, mtpQ8D!, 2 * _E);
                AddQmv(layerOps, ehProjT.Type, ehProjW, ehConcat, hidden, 2 * _E, _E, mtpQ8Q, mtpQ8D);
                for (int oi = ehStart; oi < layerOps.Count; oi++) kvSyncOps.Add(layerOps[oi]);
            }
            else
            {
                var fcEmbW = UploadBytes(gguf.GetTensorPointer(fcEmbT!), GgufTypeSize(fcEmbT!.Type, (long)_E * _E));
                var fcHidW = UploadBytes(gguf.GetTensorPointer(fcHidT!), GgufTypeSize(fcHidT!.Type, (long)_E * _E));
                int fcStart = layerOps.Count;
                if (mtpQ8Q != null && CanUseQ8Gemv(fcEmbT.Type, _E))
                    AddQuantQ8(layerOps, embNorm, mtpQ8Q, mtpQ8D!, _E);
                AddQmv(layerOps, fcEmbT.Type, fcEmbW, embNorm, hidden, _E, _E, mtpQ8Q, mtpQ8D);
                if (mtpQ8Q != null && CanUseQ8Gemv(fcHidT.Type, _E))
                    AddQuantQ8(layerOps, hidNorm, mtpQ8Q, mtpQ8D!, _E);
                AddQmv(layerOps, fcHidT.Type, fcHidW, hidNorm, mtpProj, _E, _E, mtpQ8Q, mtpQ8D);
                AddVec(layerOps, _pAdd, hidden, mtpProj, hidden, _E);
                for (int oi = fcStart; oi < layerOps.Count; oi++) kvSyncOps.Add(layerOps[oi]);
            }

            // 1. Gemma 4 Attention sub-block
            var attnNorm = LoadFloat32PtrFromGguf(attnNormT, _E);
            if (attnNorm != null) AddBoth(new Op { Name = "mtp_attn_norm", K = _pRmsNorm, Set = _vk.MakeSet(_pRmsNorm, hidden, attnNorm, mtpNorm), Push = [(uint)_E, 1u, FBits(mtpEps)], Gx = 1 });
            else AddBoth(CopyF32(hidden, mtpNorm, _E));

            var qW = UploadBytes(gguf.GetTensorPointer(qT), GgufTypeSize(qT.Type, (long)qDim * _E));
            var kW = UploadBytes(gguf.GetTensorPointer(kT), GgufTypeSize(kT.Type, (long)kvDim * _E));
            var vW = UploadBytes(gguf.GetTensorPointer(vT), GgufTypeSize(vT.Type, (long)kvDim * _E));
            var oW = UploadBytes(gguf.GetTensorPointer(outT), GgufTypeSize(outT.Type, (long)_E * qDim));

            uint hasQkNorm = (qNormT != null && kNormT != null) ? 1u : 0u;
            var qNormW = qNormT != null ? LoadFloat32PtrFromGguf(qNormT, headDim)! : _dDummyNorm;
            var kNormW = kNormT != null ? LoadFloat32PtrFromGguf(kNormT, headDim)! : _dDummyNorm;

            if (mtpQ8Q != null && (CanUseQ8Gemv(qT.Type, _E) || CanUseQ8Gemv(kT.Type, _E) || CanUseQ8Gemv(vT.Type, _E)))
            {
                int q8Start = layerOps.Count;
                AddQuantQ8(layerOps, mtpNorm, mtpQ8Q, mtpQ8D!, _E);
                for (int oi = q8Start; oi < layerOps.Count; oi++) kvSyncOps.Add(layerOps[oi]);
            }
            AddQmv(layerOps, qT.Type, qW, mtpNorm, mtpQ, _E, qDim, mtpQ8Q, mtpQ8D);
            int kvProjStart = layerOps.Count;
            AddQmv(layerOps, kT.Type, kW, mtpNorm, mtpK, _E, kvDim, mtpQ8Q, mtpQ8D);
            AddQmv(layerOps, vT.Type, vW, mtpNorm, mtpV, _E, kvDim, mtpQ8Q, mtpQ8D);
            for (int oi = kvProjStart; oi < layerOps.Count; oi++) kvSyncOps.Add(layerOps[oi]);

            if (qBiasT != null) AddVec(layerOps, _pAdd, mtpQ, LoadFloat32PtrFromGguf(qBiasT, qDim)!, mtpQ, qDim);
            if (kBiasT != null)
            {
                var kBiasBuf = LoadFloat32PtrFromGguf(kBiasT, kvDim)!;
                AddBoth(new Op { K = _pAdd, Set = _vk.MakeSet(_pAdd, mtpK, kBiasBuf, mtpK), Push = [(uint)kvDim], Gx = (uint)((kvDim + 255) / 256) });
            }
            if (vBiasT != null)
            {
                var vBiasBuf = LoadFloat32PtrFromGguf(vBiasT, kvDim)!;
                AddBoth(new Op { K = _pAdd, Set = _vk.MakeSet(_pAdd, mtpV, vBiasBuf, mtpV), Push = [(uint)kvDim], Gx = (uint)((kvDim + 255) / 256) });
            }

            AddBoth(new Op
            {
                Name = "mtp_gqa_prep",
                K = _pGqaPrep,
                Set = _vk.MakeSet(_pGqaPrep, mtpQ, mtpK, mtpV, qNormW, kNormW, _dDummyNorm, mtpQOut, kCache, vCache),
                Push = [0u, (uint)nQ, (uint)nKv, (uint)_maxSeqLen, (uint)headDim, (uint)ropeDim, hasQkNorm, hasVNorm, 0u, FBits(mtpEps), FBits(ropeFreq), 0u],
                Gx = (uint)(nQ + 2 * nKv),
                Patch = Patch.Pos
            });
            layerOps.Add(new Op
            {
                Name = "mtp_gqa_decode",
                K = _pGqaDecode,
                Set = _vk.MakeSet(_pGqaDecode, mtpQOut, kCache, vCache, mtpAttnOut),
                Push = [0u, (uint)nQ, (uint)nKv, (uint)_maxSeqLen, (uint)headDim, 0u, FBits(attnScale), FBits(0.0f)],
                Gx = (uint)nQ,
                Patch = Patch.KvLen
            });
            if (mtpQ8Q != null && CanUseQ8Gemv(outT.Type, qDim))
                AddQuantQ8(layerOps, mtpAttnOut, mtpQ8Q, mtpQ8D!, qDim);
            AddQmv(layerOps, outT.Type, oW, mtpAttnOut, mtpProj, qDim, _E, mtpQ8Q, mtpQ8D);
            if (outBiasT != null)
                AddVec(layerOps, _pAdd, mtpProj, LoadFloat32PtrFromGguf(outBiasT, _E)!, mtpProj, _E);
            AddVec(layerOps, _pAdd, hidden, mtpProj, hidden, _E);

            // 2. Dense GeGLU / SwiGLU FFN sub-block
            var ffnNorm = LoadFloat32PtrFromGguf(ffnNormT, _E);
            if (ffnNorm != null) AddRmsNorm(layerOps, hidden, ffnNorm, mtpNorm, _E, mtpEps);
            else layerOps.Add(CopyF32(hidden, mtpNorm, _E));

            VulkanCompute.GBuf gW, uW;
            GgufType gType, uType = ffnUpT.Type;
            if (ffnGateT == null)
            {
                long rowBytes = GgufTypes.GetRowBytes(ffnUpT.Type, _E);
                long halfBytes = (long)mtpFfnDim * rowBytes;
                byte* basePtr = gguf.GetTensorPointer(ffnUpT);
                gW = UploadBytes(basePtr, halfBytes);
                uW = UploadBytes(basePtr + halfBytes, halfBytes);
                gType = ffnUpT.Type;
            }
            else
            {
                gW = UploadBytes(gguf.GetTensorPointer(ffnGateT), GgufTypeSize(ffnGateT.Type, (long)mtpFfnDim * _E));
                uW = UploadBytes(gguf.GetTensorPointer(ffnUpT), GgufTypeSize(ffnUpT.Type, (long)mtpFfnDim * _E));
                gType = ffnGateT.Type;
            }
            var dW = UploadBytes(gguf.GetTensorPointer(ffnDownT), GgufTypeSize(ffnDownT.Type, (long)_E * mtpFfnDim));

            if (mtpQ8Q != null && (CanUseQ8Gemv(gType, _E) || CanUseQ8Gemv(uType, _E)))
                AddQuantQ8(layerOps, mtpNorm, mtpQ8Q, mtpQ8D!, _E);
            AddQmv(layerOps, gType, gW, mtpNorm, mtpGate, _E, mtpFfnDim, mtpQ8Q, mtpQ8D);
            AddQmv(layerOps, uType, uW, mtpNorm, mtpUp, _E, mtpFfnDim, mtpQ8Q, mtpQ8D);
            if (ffnUpBiasT != null && ReferenceEquals(gguf, _w.Gguf))
            {
                float* pBias = _w.LoadFloat32Pointer(ffnUpBiasT);
                AddVec(layerOps, _pAdd, mtpGate, UploadFloats(pBias, mtpFfnDim), mtpGate, mtpFfnDim);
                AddVec(layerOps, _pAdd, mtpUp, UploadFloats(pBias + mtpFfnDim, mtpFfnDim), mtpUp, mtpFfnDim);
            }
            AddVec(layerOps, actKernel, mtpGate, mtpUp, mtpGate, mtpFfnDim);
            if (mtpQ8Q != null && CanUseQ8Gemv(ffnDownT.Type, mtpFfnDim))
                AddQuantQ8(layerOps, mtpGate, mtpQ8Q, mtpQ8D!, mtpFfnDim);
            AddQmv(layerOps, ffnDownT.Type, dW, mtpGate, mtpProj, mtpFfnDim, _E, mtpQ8Q, mtpQ8D);
            AddVec(layerOps, _pAdd, hidden, mtpProj, hidden, _E);

            // 3. Shared output norm, tied/custom LM head, and Gemma 4 final logit softcapping
            var logitOps = new List<Op>(6);
            var shNorm = shNormT != null ? LoadFloat32PtrFromGguf(shNormT, _E) : _dOutNorm;
            if (shNorm != null) AddRmsNorm(logitOps, hidden, shNorm, mtpNorm, _E, mtpEps);
            else logitOps.Add(CopyF32(hidden, mtpNorm, _E));

            var shHeadBuf = reuseTrunkHead
                ? _dOutput
                : UploadBytes(gguf.GetTensorPointer(shHeadT!), GgufTypeSize(shHeadT!.Type, (long)_vocab * _E));
            GgufType shHeadType = reuseTrunkHead ? _w.OutType : shHeadT!.Type;
            if (mtpQ8Q != null && CanUseQ8Gemv(shHeadType, _E))
                AddQuantQ8(logitOps, mtpNorm, mtpQ8Q, mtpQ8D!, _E);
            AddQmv(logitOps, shHeadType, shHeadBuf, mtpNorm, _dLogits, _E, _vocab, mtpQ8Q, mtpQ8D);
            if (_w.FinalLogitSoftcapping > 0)
            {
                logitOps.Add(new Op
                {
                    Name = "mtp_final_softcap",
                    K = _pScale,
                    Set = _vk.MakeSet(_pScale, _dLogits, _dLogits),
                    Push = [(uint)_vocab, 1u, FBits(_w.FinalLogitSoftcapping)],
                    Gx = (uint)((_vocab + 255) / 256)
                });
            }

            _mtpState = new VulkanMtpState
            {
                HiddenHistory = hiddenHistory,
                HistoryValid = historyValid,
                UsePostNormHidden = usePostNormHidden,
                SingleOutNormSet = usePostNormHidden ? _vk.MakeSet(_pRmsNorm, _dX, _dOutNorm, _dNorm) : IntPtr.Zero,
                CopyDXToHistSet = _vk.MakeSet(_pCopyF32!, usePostNormHidden ? _dNorm : _dX, hiddenHistory),
                Emb = embBuf,
                PrevHid = prevHid,
                EmbNorm = embNorm,
                HidNorm = hidNorm,
                EhConcat = ehConcat,
                Hidden = hidden,
                KCache = kCache,
                VCache = vCache,
                PrepareFromHistoryOps = prepHist,
                PrepareFromDraftOps = prepDraft,
                PrepareFromLastXOps = prepLastX,
                LayerOps = layerOps,
                KvSyncOps = kvSyncOps,
                LogitOps = logitOps,
                UseHostEmbedUpload = useHostEmbedUpload,
                SidecarEmbdPtr = sideEmbdPtr,
                SidecarEmbdType = sideEmbdType,
                HostEmbScratch = useHostEmbedUpload ? new float[_E] : null,
                SyncEmbChunk = syncEmbChunk,
                HostSyncEmbChunk = hostSyncEmbChunk,
                CopySyncChunkToEmbSet = copySyncChunkToEmbSet,
                EmbedScale = embedScale,
            };
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static bool TryGetMtpTensor(GgufFile gguf, out GgufTensorInfo? info, params string[] names)
    {
        for (int i = 0; i < names.Length; i++)
        {
            if (gguf.TryGetTensor(names[i], out info) && info != null)
                return true;
        }
        info = null;
        return false;
    }

    private void RecordGpuHiddenHistorySingle(int pos)
    {
        if (_mtpState == null || _pCopyF32 == null || (uint)pos >= (uint)_maxSeqLen)
            return;
        if (_mtpState.UsePostNormHidden)
        {
            _vk.Dispatch(_pRmsNorm, _mtpState.SingleOutNormSet, [(uint)_E, 1u, FBits(_eps)], 1u);
        }
        _vk.Dispatch(_pCopyF32, _mtpState.CopyDXToHistSet,
            [(uint)_E, 0u, (uint)(pos * _E)],
            (uint)((_E + 255) / 256));
        _mtpState.HistoryValid[pos] = true;
    }

    private void RecordGpuHiddenHistoryBatch(int startPos, int count)
    {
        if (_mtpState == null || _bX == null || _pCopyF32 == null || count <= 0 || startPos < 0 || startPos + count > _maxSeqLen)
            return;
        if (_mtpState.UsePostNormHidden)
        {
            if (_bNorm == null)
                return;
            if (_mtpState.BatchOutNormSet == IntPtr.Zero)
                _mtpState.BatchOutNormSet = _vk.MakeSet(_pRmsNorm, _bX, _dOutNorm, _bNorm);
            if (_mtpState.CopyBXToHistSet == IntPtr.Zero)
                _mtpState.CopyBXToHistSet = _vk.MakeSet(_pCopyF32, _bNorm, _mtpState.HiddenHistory);
            _vk.Dispatch(_pRmsNorm, _mtpState.BatchOutNormSet, [(uint)_E, (uint)count, FBits(_eps)], (uint)count);
        }
        else if (_mtpState.CopyBXToHistSet == IntPtr.Zero)
        {
            _mtpState.CopyBXToHistSet = _vk.MakeSet(_pCopyF32, _bX, _mtpState.HiddenHistory);
        }

        uint total = (uint)(count * _E);
        _vk.Dispatch(_pCopyF32, _mtpState.CopyBXToHistSet,
            [total, 0u, (uint)(startPos * _E)],
            (total + 255u) / 256u);
        _mtpState.HistoryValid.AsSpan(startPos, count).Fill(true);
    }

    internal void ResetGpuMtpState()
    {
        _mtpFusedGreedyReady = false;
        if (_mtpState == null)
            return;
        Array.Clear(_mtpState.HistoryValid);
    }

    private static void ScaleInPlace(float* ptr, int count, float scale)
    {
        for (int i = 0; i < count; i++)
            ptr[i] *= scale;
    }

    internal void DraftMtpSyncPrefix(ReadOnlySpan<int> tokens, int startPairPos, int endPairPos)
    {
        var st = _mtpState ?? throw new InvalidOperationException("GPU MTP state is not initialized.");
        if (startPairPos >= endPairPos)
            return;

        if (st.UseHostEmbedUpload)
        {
            if (st.SyncEmbChunk == null || st.HostSyncEmbChunk == null || st.CopySyncChunkToEmbSet == IntPtr.Zero)
            {
                for (int p = startPairPos; p < endPairPos; p++)
                    DraftMtpStep(p, tokens[p + 1], usePrevDraftHidden: false, computeLogits: false);
                return;
            }

            uint gxDim = (uint)((_E + 255) / 256);
            for (int cStart = startPairPos; cStart < endPairPos; cStart += MtpSyncChunk)
            {
                int cEnd = Math.Min(endPairPos, cStart + MtpSyncChunk);
                int chunkLen = cEnd - cStart;
                fixed (float* dst = st.HostSyncEmbChunk)
                {
                    for (int i = 0; i < chunkLen; i++)
                    {
                        float* rowDst = dst + (long)i * _E;
                        int nextTok = tokens[cStart + i + 1];
                        if (st.SidecarEmbdPtr != null)
                            QuantKernels.ExtractEmbedding(st.SidecarEmbdType, st.SidecarEmbdPtr, nextTok, rowDst, _E);
                        else
                            QuantKernels.ExtractEmbedding(_w.EmbdType, _w.EmbdWeight, nextTok, rowDst, _E);
                        ScaleInPlace(rowDst, _E, st.EmbedScale);
                    }
                    st.SyncEmbChunk.UploadFrom(dst, (long)chunkLen * _E * 4L);
                }

                _vk.Begin();
                for (int i = 0; i < chunkLen; i++)
                {
                    _vk.Dispatch(_pCopyF32!, st.CopySyncChunkToEmbSet, [(uint)_E, (uint)(i * _E), 0u], gxDim);
                    EncodeMtpStepOps(st, cStart + i, tokens[cStart + i + 1], usePrevDraftHidden: false, computeLogits: false);
                }
                _vk.SubmitAndWait();
            }
            return;
        }

        for (int cStart = startPairPos; cStart < endPairPos; cStart += MtpSyncChunk)
        {
            int cEnd = Math.Min(endPairPos, cStart + MtpSyncChunk);
            _vk.Begin();
            for (int p = cStart; p < cEnd; p++)
                EncodeMtpStepOps(st, p, tokens[p + 1], usePrevDraftHidden: false, computeLogits: false);
            _vk.SubmitAndWait();
        }
    }

    internal void DraftMtpStep(int pairPos, int nextTokenId, bool usePrevDraftHidden, bool computeLogits)
    {
        var st = _mtpState ?? throw new InvalidOperationException("GPU MTP state is not initialized.");
        _mtpFusedGreedyReady = false;
        if (st.UseHostEmbedUpload && st.HostEmbScratch != null)
        {
            fixed (float* dst = st.HostEmbScratch)
            {
                if (st.SidecarEmbdPtr != null)
                    QuantKernels.ExtractEmbedding(st.SidecarEmbdType, st.SidecarEmbdPtr, nextTokenId, dst, _E);
                else
                    QuantKernels.ExtractEmbedding(_w.EmbdType, _w.EmbdWeight, nextTokenId, dst, _E);
                ScaleInPlace(dst, _E, st.EmbedScale);
                st.Emb.UploadFrom(dst, (long)_E * 4L);
            }
        }

        _vk.Begin();
        EncodeMtpStepOps(st, pairPos, nextTokenId, usePrevDraftHidden, computeLogits);
        bool fuseGreedy = computeLogits && SupportsDeviceSampling;
        if (fuseGreedy)
            EnqueueDeviceGreedyArgMax();
        _vk.SubmitAndWait();
        _mtpFusedGreedyReady = fuseGreedy;
    }

    private void EncodeMtpStepOps(VulkanMtpState st, int pairPos, int nextTokenId, bool usePrevDraftHidden, bool computeLogits)
    {
        List<Op> prepOps;
        if (usePrevDraftHidden)
        {
            prepOps = st.PrepareFromDraftOps;
        }
        else if ((uint)pairPos < (uint)_maxSeqLen && st.HistoryValid[pairPos])
        {
            prepOps = st.PrepareFromHistoryOps;
            prepOps[^1].Push[1] = (uint)(pairPos * _E);
        }
        else
        {
            prepOps = st.PrepareFromLastXOps;
        }

        Run(prepOps, nextTokenId, pairPos);
        Run(computeLogits ? st.LayerOps : st.KvSyncOps, nextTokenId, pairPos);
        if (computeLogits)
            Run(st.LogitOps, nextTokenId, pairPos);
    }

    internal int SampleGpuMtpGreedyToken()
    {
        if (_mtpFusedGreedyReady)
        {
            _mtpFusedGreedyReady = false;
            return ReadDeviceGreedyArgMaxResult();
        }
        return SampleDeviceToken(SamplingOptions.Greedy, ReadOnlySpan<int>.Empty, s_greedyFallbackSampler);
    }

    internal void CopyGpuMtpLogitsToHost(Span<float> destination) =>
        CopyDeviceLogitsToHost(destination);

    private void DisposeGpuMtp()
    {
        _mtpFusedGreedyReady = false;
        _mtpState = null;
    }

    // Explicit internal interface implementation
    bool Engine.IGpuMtpDraftCapable.IsGpuMtpEnabled => IsGpuMtpEnabled;
    bool Engine.IGpuMtpDraftCapable.TryEnableGpuMtp(GgufFile gguf, int mtpBlockIndex) => TryEnableGpuMtp(gguf, mtpBlockIndex);
    void Engine.IGpuMtpDraftCapable.ResetGpuMtpState() => ResetGpuMtpState();
    void Engine.IGpuMtpDraftCapable.DraftMtpSyncPrefix(ReadOnlySpan<int> tokens, int startPairPos, int endPairPos) => DraftMtpSyncPrefix(tokens, startPairPos, endPairPos);
    void Engine.IGpuMtpDraftCapable.DraftMtpStep(int pairPos, int nextTokenId, bool usePrevDraftHidden, bool computeLogits) => DraftMtpStep(pairPos, nextTokenId, usePrevDraftHidden, computeLogits);
    int Engine.IGpuMtpDraftCapable.SampleGpuMtpGreedyToken() => SampleGpuMtpGreedyToken();
    void Engine.IGpuMtpDraftCapable.CopyGpuMtpLogitsToHost(Span<float> destination) => CopyGpuMtpLogitsToHost(destination);
}
