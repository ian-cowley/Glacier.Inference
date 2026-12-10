namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

public sealed unsafe partial class Qwen35VulkanModel
{
    private sealed class VulkanMtpState
    {
        public required VulkanCompute.GBuf HiddenHistory { get; init; }
        public required bool[] HistoryValid { get; init; }
        public required IntPtr CopyGXToHistSet { get; init; }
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
        public IntPtr CopyHistToPrevSet { get; init; }
        public uint Dim { get; init; }
    }

    private const int MtpSyncChunk = 32;
    private VulkanMtpState? _mtpState;

    internal bool IsGpuMtpEnabled => _mtpState != null;

    internal bool TryEnableGpuMtp(GgufFile gguf, int mtpBlockIndex)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_mtpState != null)
            return true;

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

        // Fall back to CPU MtpDraftProvider for Hyper-Connections or QSA indexer in MTP layer.
        if (TryGetMtpTensor(gguf, out _, $"{layerPrefix}hc_attn_norm.weight") ||
            TryGetMtpTensor(gguf, out _, $"{layerPrefix}hc_attn_down.weight") ||
            TryGetMtpTensor(gguf, out _, $"{layerPrefix}hc_attn_down_inject.weight") ||
            TryGetMtpTensor(gguf, out _, $"{layerPrefix}indexer.q_proj.weight"))
        {
            return false;
        }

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

        // Vulkan attn_prep/attn_decode require QGate layout (2 * nH * 256) and headDim == 256.
        if (qT == null || kT == null || vT == null || outT == null || qNormT == null || kNormT == null)
            return false;

        int headDim = qNormT.Dimensions.Length > 0 ? (int)qNormT.Dimensions[0] : (gguf.HeadDim > 0 ? gguf.HeadDim : _w.HeadDim);
        if (headDim != HeadDim)
            return false;

        int nH = outT.Dimensions.Length >= 1 ? Math.Max(1, (int)outT.Dimensions[0] / HeadDim) : _w.HeadCount;
        int nKv = kT.Dimensions.Length >= 2 ? Math.Max(1, (int)kT.Dimensions[1] / HeadDim) : _w.HeadCountKv;
        int qDim = nH * HeadDim;
        int kvDim = nKv * HeadDim;
        bool hasQGate = qT.Dimensions.Length >= 2 && (int)qT.Dimensions[1] == 2 * qDim;
        if (!hasQGate || nH <= 0 || nKv <= 0)
            return false;

        if (_gQFull == null || _gK == null || _gV == null || _gScores == null ||
            _gQ == null || _gGate == null || _gAttnOut == null || _gProj == null ||
            _gGateOut == null || _gUpOut == null || _gAct == null)
        {
            return false;
        }

        TryGetMtpTensor(gguf, out var ffnNormT, $"{layerPrefix}ffn_norm.weight", $"{layerPrefix}post_attention_norm.weight");
        TryGetMtpTensor(gguf, out var ffnGateT, $"{layerPrefix}ffn_gate.weight");
        TryGetMtpTensor(gguf, out var ffnUpT, $"{layerPrefix}ffn_up.weight");
        TryGetMtpTensor(gguf, out var ffnUpBiasT, $"{layerPrefix}ffn_up.bias");
        TryGetMtpTensor(gguf, out var ffnDownT, $"{layerPrefix}ffn_down.weight");

        TryGetMtpTensor(gguf, out var gateInpT, $"{layerPrefix}ffn_gate_inp.weight");
        TryGetMtpTensor(gguf, out var gateInpBiasT, $"{layerPrefix}ffn_gate_inp.bias", $"{layerPrefix}exp_probs_b.bias");
        TryGetMtpTensor(gguf, out var gateExpsT, $"{layerPrefix}ffn_gate_exps.weight");
        TryGetMtpTensor(gguf, out var upExpsT, $"{layerPrefix}ffn_up_exps.weight");
        TryGetMtpTensor(gguf, out var downExpsT, $"{layerPrefix}ffn_down_exps.weight");
        TryGetMtpTensor(gguf, out var gateShexpT, $"{layerPrefix}ffn_gate_shexp.weight");
        TryGetMtpTensor(gguf, out var upShexpT, $"{layerPrefix}ffn_up_shexp.weight");
        TryGetMtpTensor(gguf, out var downShexpT, $"{layerPrefix}ffn_down_shexp.weight");
        TryGetMtpTensor(gguf, out var gateInpShexpT, $"{layerPrefix}ffn_gate_inp_shexp.weight");

        bool isMoe = gateInpT != null && gateExpsT != null && upExpsT != null && downExpsT != null &&
                     gateShexpT != null && upShexpT != null && downShexpT != null;
        if (isMoe)
        {
            if (_tieredMoe || gateInpBiasT != null ||
                _gRouterLogits == null || _gIdx == null || _gTw == null || _gDownOut == null ||
                _gSg == null || _gSu == null || _gSAct == null || _gSd == null)
            {
                return false;
            }
        }
        else if (ffnUpT == null || ffnDownT == null)
        {
            return false;
        }

        // Validate all matrix types against Vulkan kernel support before allocating VRAM.
        if (ehProjT != null && !IsKernelType(ehProjT.Type)) return false;
        if (fcEmbT != null && !IsKernelType(fcEmbT.Type)) return false;
        if (fcHidT != null && !IsKernelType(fcHidT.Type)) return false;
        if (!IsKernelType(qT.Type) || !IsKernelType(kT.Type) || !IsKernelType(vT.Type) || !IsKernelType(outT.Type))
            return false;
        if (isMoe)
        {
            if (!IsKernelType(gateExpsT!.Type) || !IsKernelType(upExpsT!.Type) || !IsKernelType(downExpsT!.Type) ||
                !IsKernelType(gateShexpT!.Type) || !IsKernelType(upShexpT!.Type) || !IsKernelType(downShexpT!.Type))
                return false;
        }
        else
        {
            if (ffnGateT != null && !IsKernelType(ffnGateT.Type)) return false;
            if (!IsKernelType(ffnUpT!.Type) || !IsKernelType(ffnDownT!.Type)) return false;
        }

        // Resolve shared LM head: reuse trunk _outMat unless a distinct custom tensor is provided.
        bool reuseTrunkHead = shHeadT == null || ReferenceEquals(gguf, _w.Gguf) && shHeadT.Name == "output.weight";
        if (!reuseTrunkHead && shHeadT != null && (GgufTypes.IsTrellis(shHeadT.Type) || !IsKernelType(shHeadT.Type)))
            return false;

        // Check sidecar embedding vs trunk embedding.
        bool isSidecar = !ReferenceEquals(gguf, _w.Gguf);
        byte* sideEmbdPtr = null;
        GgufType sideEmbdType = _w.EmbdType;
        if (isSidecar && gguf.TryGetTensor("token_embd.weight", out var sideEmbdT) && sideEmbdT != null)
        {
            sideEmbdPtr = gguf.GetTensorPointer(sideEmbdT);
            sideEmbdType = sideEmbdT.Type;
        }
        bool useHostEmbedUpload = sideEmbdPtr != null || _useInversePrismEmb || _embdBuf == null || _kEmbed[QIdx(_w.EmbdType)] == null;

        var isSidecarAlloc = !ReferenceEquals(gguf, _w.Gguf);
        _ = isSidecarAlloc;
        try
        {
            VulkanCompute.GBuf TrackAlloc(long bytes) => _vk.AllocDeviceOnly(bytes);
            VulkanCompute.GBuf TrackUploadF32(void* src, long count) => UploadF32(src, count);
            VulkanCompute.GBuf? LoadFloat32PtrFromGguf(GgufTensorInfo? t, int count)
            {
                if (t == null) return null;
                if (ReferenceEquals(gguf, _w.Gguf))
                    return TrackUploadF32(_w.LoadFloat32Pointer(t), count);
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
            Mat TrackUploadMat(byte* p, GgufType t, int k, int n, string? tensorName = null) =>
                UploadMat(p, t, k, n, primaryName: ReferenceEquals(gguf, _w.Gguf) ? tensorName : null);

            var hiddenHistory = TrackAlloc((long)_maxSeq * _dim * 4L);
            var historyValid = new bool[_maxSeq];
            var embBuf = useHostEmbedUpload ? _vk.Alloc(_dim * 4L) : TrackAlloc(_dim * 4L);
            VulkanCompute.GBuf? syncEmbChunk = null;
            float[]? hostSyncEmbChunk = null;
            IntPtr copySyncChunkToEmbSet = IntPtr.Zero;
            if (useHostEmbedUpload)
            {
                syncEmbChunk = _vk.Alloc((long)MtpSyncChunk * _dim * 4L);
                hostSyncEmbChunk = new float[MtpSyncChunk * _dim];
                copySyncChunkToEmbSet = _vk.MakeSet(_kCopy, syncEmbChunk, embBuf);
            }
            var prevHid = TrackAlloc(_dim * 4L);
            var embNorm = TrackAlloc(_dim * 4L);
            var hidNorm = TrackAlloc(_dim * 4L);
            var ehConcat = TrackAlloc(2L * _dim * 4L);
            var hidden = TrackAlloc(_dim * 4L);

            long kvElemBytes = _useFp16Kv ? 2L : 4L;
            var kCache = TrackAlloc((long)nKv * _maxSeq * HeadDim * kvElemBytes);
            var vCache = TrackAlloc((long)nKv * _maxSeq * HeadDim * kvElemBytes);

            float mtpEps = gguf.Metadata.ContainsKey($"{gguf.Architecture}.attention.layer_norm_rms_epsilon")
                ? gguf.RmsNormEps : _w.RmsNormEps;
            uint epsBits = VulkanCompute.F(mtpEps);
            int ropeDim = gguf.RopeDimensionCount > 0 ? gguf.RopeDimensionCount : (_w.RopeDimensionCount > 0 ? _w.RopeDimensionCount : HeadDim);
            float ropeFreq = gguf.Metadata.ContainsKey($"{gguf.Architecture}.rope.freq_base") ? gguf.RopeFreqBase : _w.RopeFreqBase;

            Op RmsEps(VulkanCompute.GBuf x, VulkanCompute.GBuf wBuf, VulkanCompute.GBuf y, int size, int rows) => new()
            {
                Name = "mtp_rmsnorm", K = _kRms, Set = _vk.MakeSet(_kRms, x, wBuf, y),
                Push = new uint[] { (uint)size, (uint)rows, epsBits }, Gx = (uint)rows
            };

            var enorm = LoadFloat32PtrFromGguf(enormT, _dim);
            var hnorm = LoadFloat32PtrFromGguf(hnormT, _dim);

            var prepHist = new List<Op>(2);
            var prepDraft = new List<Op>(2);
            var prepLastX = new List<Op>(2);
            if (!useHostEmbedUpload && _embdBuf != null)
            {
                var kEmb = _kEmbed[QIdx(_w.EmbdType)];
                var embedOp = new Op
                {
                    Name = "mtp_embed", K = kEmb, Set = _vk.MakeSet(kEmb, _embdBuf, embBuf),
                    Push = new uint[] { (uint)_dim, 0u }, Gx = 1u, Patch = Patch.Token
                };
                prepHist.Add(embedOp);
                prepDraft.Add(embedOp);
                prepLastX.Add(embedOp);
            }

            var copyHistToPrevSet = _vk.MakeSet(_kCopy, hiddenHistory, prevHid);
            prepHist.Add(new Op
            {
                Name = "mtp_copy_hist", K = _kCopy, Set = copyHistToPrevSet,
                Push = new uint[] { (uint)_dim, 0u, 0u }, Gx = (uint)((_dim + 255) / 256)
            });
            prepDraft.Add(Copy(hidden, prevHid, _dim));
            prepLastX.Add(Copy(_gX, prevHid, _dim));

            var layerOps = new List<Op>(32);
            var kvSyncOps = new List<Op>(16);
            void AddBoth(Op op) { layerOps.Add(op); kvSyncOps.Add(op); }
            AddBoth(enorm != null ? RmsEps(embBuf, enorm, embNorm, _dim, 1) : Copy(embBuf, embNorm, _dim));
            AddBoth(hnorm != null ? RmsEps(prevHid, hnorm, hidNorm, _dim, 1) : Copy(prevHid, hidNorm, _dim));

            if (ehProjT != null)
            {
                var ehProj = TrackUploadMat(gguf.GetTensorPointer(ehProjT), ehProjT.Type, 2 * _dim, _dim, ehProjT.Name);
                AddBoth(new Op
                {
                    Name = "mtp_concat_emb", K = _kCopy, Set = _vk.MakeSet(_kCopy, embNorm, ehConcat),
                    Push = new uint[] { (uint)_dim, 0u, 0u }, Gx = (uint)((_dim + 255) / 256)
                });
                AddBoth(new Op
                {
                    Name = "mtp_concat_hid", K = _kCopy, Set = _vk.MakeSet(_kCopy, hidNorm, ehConcat),
                    Push = new uint[] { (uint)_dim, 0u, (uint)_dim }, Gx = (uint)((_dim + 255) / 256)
                });
                int ehStart = layerOps.Count;
                if (!ehProj.PrismHadamard && CanUseQ8Mv(ehProj)) AddQuantQ8(layerOps, ehConcat, 2 * _dim);
                AddMv(layerOps, ehProj, ehConcat, hidden, useQ8: true);
                for (int oi = ehStart; oi < layerOps.Count; oi++) kvSyncOps.Add(layerOps[oi]);
            }
            else
            {
                var fcEmb = TrackUploadMat(gguf.GetTensorPointer(fcEmbT!), fcEmbT!.Type, _dim, _dim, fcEmbT.Name);
                var fcHid = TrackUploadMat(gguf.GetTensorPointer(fcHidT!), fcHidT!.Type, _dim, _dim, fcHidT.Name);
                int fcStart = layerOps.Count;
                if (!fcEmb.PrismHadamard && CanUseQ8Mv(fcEmb)) AddQuantQ8(layerOps, embNorm, _dim);
                AddMv(layerOps, fcEmb, embNorm, hidden, useQ8: true);
                if (!fcHid.PrismHadamard && CanUseQ8Mv(fcHid)) AddQuantQ8(layerOps, hidNorm, _dim);
                AddMv(layerOps, fcHid, hidNorm, _gProj!, useQ8: true);
                layerOps.Add(Add(hidden, _gProj!, _dim));
                for (int oi = fcStart; oi < layerOps.Count; oi++) kvSyncOps.Add(layerOps[oi]);
            }

            // 1. Attention sub-block
            var attnNorm = LoadFloat32PtrFromGguf(attnNormT, _dim);
            AddBoth(attnNorm != null ? RmsEps(hidden, attnNorm, _gNorm, _dim, 1) : Copy(hidden, _gNorm, _dim));

            var qW = TrackUploadMat(gguf.GetTensorPointer(qT), qT.Type, _dim, 2 * qDim, qT.Name);
            var kW = TrackUploadMat(gguf.GetTensorPointer(kT), kT.Type, _dim, kvDim, kT.Name);
            var vW = TrackUploadMat(gguf.GetTensorPointer(vT), vT.Type, _dim, kvDim, vT.Name);
            var oW = TrackUploadMat(gguf.GetTensorPointer(outT), outT.Type, qDim, _dim, outT.Name);
            var qNormW = LoadFloat32PtrFromGguf(qNormT, HeadDim)!;
            var kNormW = LoadFloat32PtrFromGguf(kNormT, HeadDim)!;

            if ((!qW.PrismHadamard && CanUseQ8Mv(qW)) || (!kW.PrismHadamard && CanUseQ8Mv(kW)) || (!vW.PrismHadamard && CanUseQ8Mv(vW)))
            {
                int q8Start = layerOps.Count;
                AddQuantQ8(layerOps, _gNorm, _dim);
                for (int oi = q8Start; oi < layerOps.Count; oi++) kvSyncOps.Add(layerOps[oi]);
            }
            AddMv(layerOps, qW, _gNorm, _gQFull, useQ8: true);
            int kvProjStart = layerOps.Count;
            AddMv(layerOps, kW, _gNorm, _gK, useQ8: true);
            AddMv(layerOps, vW, _gNorm, _gV, useQ8: true);
            for (int oi = kvProjStart; oi < layerOps.Count; oi++) kvSyncOps.Add(layerOps[oi]);
            if (qBiasT != null) layerOps.Add(Add(_gQFull, LoadFloat32PtrFromGguf(qBiasT, 2 * qDim)!, 2 * qDim));
            if (kBiasT != null) AddBoth(Add(_gK, LoadFloat32PtrFromGguf(kBiasT, kvDim)!, kvDim));
            if (vBiasT != null) AddBoth(Add(_gV, LoadFloat32PtrFromGguf(vBiasT, kvDim)!, kvDim));

            AddBoth(new Op
            {
                Name = "mtp_attn_prep", K = _kPrep,
                Set = _vk.MakeSet(_kPrep, _gQFull, _gK, _gV, qNormW, kNormW, _gQ, _gGate, kCache, vCache),
                Push = new uint[] { 0, (uint)nH, (uint)nKv, (uint)_maxSeq, (uint)ropeDim, epsBits, VulkanCompute.F(ropeFreq) },
                Gx = (uint)(nH + 2 * nKv), Patch = Patch.Pos
            });
            float attnScale = 1.0f / MathF.Sqrt(HeadDim);
            layerOps.Add(new Op
            {
                Name = "mtp_attn_decode", K = _kDec,
                Set = _vk.MakeSet(_kDec, _gQ, _gGate, kCache, vCache, _gScores, _gAttnOut),
                Push = new uint[] { 0, (uint)nH, (uint)nKv, (uint)_maxSeq, VulkanCompute.F(attnScale) },
                Gx = (uint)nH, Patch = Patch.KvLen
            });
            if (!oW.PrismHadamard && CanUseQ8Mv(oW)) AddQuantQ8(layerOps, _gAttnOut, qDim);
            AddMv(layerOps, oW, _gAttnOut, _gProj, useQ8: true);
            if (outBiasT != null) layerOps.Add(Add(_gProj, LoadFloat32PtrFromGguf(outBiasT, _dim)!, _dim));
            layerOps.Add(Add(hidden, _gProj, _dim));

            // 2. FFN / MoE sub-block
            var ffnNorm = LoadFloat32PtrFromGguf(ffnNormT, _dim);
            layerOps.Add(ffnNorm != null ? RmsEps(hidden, ffnNorm, _gNorm, _dim, 1) : Copy(hidden, _gNorm, _dim));

            if (isMoe)
            {
                int expE = downExpsT!.Dimensions.Length >= 3 ? (int)downExpsT.Dimensions[2] : _moeE;
                int expF = (int)downExpsT.Dimensions[0];
                int topK = Math.Max(1, (int)gguf.GetMetadataUInt32($"{gguf.Architecture}.expert_used_count", (uint)_w.ExpertUsedCount));
                int sF = gateShexpT!.Dimensions.Length >= 2 ? (int)gateShexpT.Dimensions[1] : _w.SharedExpertFeedForwardLength;
                bool normTopK = gguf.Metadata.ContainsKey($"{gguf.Architecture}.expert_weights_norm") ? gguf.NormTopK : _w.NormTopK;

                var router = UploadSmallMatrixAsF32(gguf.GetTensorPointer(gateInpT!), gateInpT!.Type, _dim, expE);
                layerOps.Add(MvF32(router, _dim, expE, _gNorm, _gRouterLogits!));
                layerOps.Add(new Op
                {
                    Name = "mtp_moe_topk", K = _kTopk, Set = _vk.MakeSet(_kTopk, _gRouterLogits!, _gIdx!, _gTw!),
                    Push = new uint[] { (uint)expE, (uint)topK, normTopK ? 1u : 0u }, Gx = 1
                });

                long gateSlice = (long)expF * GgufTypes.GetRowBytes(gateExpsT!.Type, _dim);
                long upSlice = (long)expF * GgufTypes.GetRowBytes(upExpsT!.Type, _dim);
                long downSlice = (long)_dim * GgufTypes.GetRowBytes(downExpsT.Type, expF);
                var gateE = TrackUploadMat(gguf.GetTensorPointer(gateExpsT), gateExpsT.Type, _dim, expE * expF);
                var upE = TrackUploadMat(gguf.GetTensorPointer(upExpsT), upExpsT.Type, _dim, expE * expF);
                var downE = TrackUploadMat(gguf.GetTensorPointer(downExpsT), downExpsT.Type, expF, expE * _dim);

                var fusedGuK = (gateExpsT.Type == upExpsT.Type) ? _kMoeGateUpSwiglu[QIdx(gateExpsT.Type)] : null;
                if (fusedGuK != null && gateE.Buf != null && upE.Buf != null)
                {
                    layerOps.Add(new Op
                    {
                        Name = $"mtp_moe_gu_{gateExpsT.Type}", K = fusedGuK,
                        Set = _vk.MakeSet(fusedGuK, gateE.Buf, upE.Buf, _gNorm, _gAct, _gIdx!),
                        Push = new uint[] { (uint)_dim, (uint)expF, (uint)gateSlice },
                        Gx = (uint)((expF + 3) / 4), Gy = (uint)topK
                    });
                }
                else
                {
                    layerOps.Add(MvMoe(gateE, _dim, expF, gateSlice, 0, _gNorm, _gGateOut, _gIdx!, topK));
                    layerOps.Add(MvMoe(upE, _dim, expF, upSlice, 0, _gNorm, _gUpOut, _gIdx!, topK));
                    layerOps.Add(Swiglu(_gGateOut, _gUpOut, _gAct, topK * expF));
                }
                layerOps.Add(MvMoe(downE, expF, _dim, downSlice, expF, _gAct, _gDownOut!, _gIdx!, topK));

                var sgW = TrackUploadMat(gguf.GetTensorPointer(gateShexpT), gateShexpT.Type, _dim, sF);
                var suW = TrackUploadMat(gguf.GetTensorPointer(upShexpT!), upShexpT!.Type, _dim, sF);
                var sdW = TrackUploadMat(gguf.GetTensorPointer(downShexpT!), downShexpT!.Type, sF, _dim);
                if (CanUseQ8Mv(sgW) || CanUseQ8Mv(suW)) AddQuantQ8(layerOps, _gNorm, _dim);
                layerOps.Add(Mv(sgW, _gNorm, _gSg!, useQ8: true));
                layerOps.Add(Mv(suW, _gNorm, _gSu!, useQ8: true));
                layerOps.Add(Swiglu(_gSg!, _gSu!, _gSAct!, sF));
                if (CanUseQ8Mv(sdW)) AddQuantQ8(layerOps, _gSAct!, sF);
                layerOps.Add(Mv(sdW, _gSAct!, _gSd!, useQ8: true));

                bool hasShGate = gateInpShexpT != null;
                VulkanCompute.GBuf shGate = _gDummy!;
                if (hasShGate)
                {
                    shGate = UploadSmallMatrixAsF32(gguf.GetTensorPointer(gateInpShexpT!), gateInpShexpT!.Type, _dim, 1);
                }
                layerOps.Add(new Op
                {
                    Name = "mtp_moe_combine", K = _kComb,
                    Set = _vk.MakeSet(_kComb, hidden, _gNorm, shGate, _gDownOut!, _gTw!, _gSd!),
                    Push = new uint[] { (uint)_dim, (uint)topK, hasShGate ? 1u : 0u }, Gx = 1
                });
            }
            else
            {
                int mtpFfnDim = (int)ffnDownT!.Dimensions[0];
                Mat gW, uW;
                if (ffnGateT == null)
                {
                    long rowBytes = GgufTypes.GetRowBytes(ffnUpT!.Type, _dim);
                    byte* basePtr = gguf.GetTensorPointer(ffnUpT);
                    gW = TrackUploadMat(basePtr, ffnUpT.Type, _dim, mtpFfnDim, ffnUpT.Name);
                    uW = TrackUploadMat(basePtr + (long)mtpFfnDim * rowBytes, ffnUpT.Type, _dim, mtpFfnDim, ffnUpT.Name);
                }
                else
                {
                    gW = TrackUploadMat(gguf.GetTensorPointer(ffnGateT), ffnGateT.Type, _dim, mtpFfnDim, ffnGateT.Name);
                    uW = TrackUploadMat(gguf.GetTensorPointer(ffnUpT!), ffnUpT!.Type, _dim, mtpFfnDim, ffnUpT.Name);
                }
                var dW = TrackUploadMat(gguf.GetTensorPointer(ffnDownT), ffnDownT.Type, mtpFfnDim, _dim, ffnDownT.Name);

                if ((!gW.PrismHadamard && CanUseQ8Mv(gW)) || (!uW.PrismHadamard && CanUseQ8Mv(uW))) AddQuantQ8(layerOps, _gNorm, _dim);
                AddMv(layerOps, gW, _gNorm, _gGateOut, useQ8: true);
                AddMv(layerOps, uW, _gNorm, _gUpOut, useQ8: true);
                if (ffnUpBiasT != null && ReferenceEquals(gguf, _w.Gguf))
                {
                    float* pBias = _w.LoadFloat32Pointer(ffnUpBiasT);
                    layerOps.Add(Add(_gGateOut, TrackUploadF32(pBias, mtpFfnDim), mtpFfnDim));
                    layerOps.Add(Add(_gUpOut, TrackUploadF32(pBias + mtpFfnDim, mtpFfnDim), mtpFfnDim));
                }
                layerOps.Add(Swiglu(_gGateOut, _gUpOut, _gAct, mtpFfnDim));
                if (!dW.PrismHadamard && CanUseQ8Mv(dW)) AddQuantQ8(layerOps, _gAct, mtpFfnDim);
                AddMv(layerOps, dW, _gAct, _gProj, useQ8: true);
                layerOps.Add(Add(hidden, _gProj, _dim));
            }

            // 3. Shared output norm & LM head
            var logitOps = new List<Op>(16);
            var shNorm = shNormT != null ? LoadFloat32PtrFromGguf(shNormT, _dim) : _outNorm;
            logitOps.Add(shNorm != null ? RmsEps(hidden, shNorm, _gNorm, _dim, 1) : Copy(hidden, _gNorm, _dim));
            Mat shHeadMat = reuseTrunkHead
                ? _outMat!
                : TrackUploadMat(gguf.GetTensorPointer(shHeadT!), shHeadT!.Type, _dim, _vocab, shHeadT.Name);
            if (!shHeadMat.PrismHadamard && CanUseQ8Mv(shHeadMat)) AddQuantQ8(logitOps, _gNorm, _dim);
            AddMv(logitOps, shHeadMat, _gNorm, _gLogits, useQ8: true);

            _mtpState = new VulkanMtpState
            {
                HiddenHistory = hiddenHistory,
                HistoryValid = historyValid,
                CopyGXToHistSet = _vk.MakeSet(_kCopy, _gX, hiddenHistory),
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
                HostEmbScratch = useHostEmbedUpload ? new float[_dim] : null,
                SyncEmbChunk = syncEmbChunk,
                HostSyncEmbChunk = hostSyncEmbChunk,
                CopySyncChunkToEmbSet = copySyncChunkToEmbSet,
                CopyHistToPrevSet = copyHistToPrevSet,
                Dim = (uint)_dim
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
        if (_mtpState == null || (uint)pos >= (uint)_maxSeq)
            return;
        _vk.Dispatch(_kCopy, _mtpState.CopyGXToHistSet,
            new uint[] { _mtpState.Dim, 0u, (uint)(pos * _dim) },
            (_mtpState.Dim + 255u) / 256u);
        _mtpState.HistoryValid[pos] = true;
    }

    private void RecordGpuHiddenHistoryBatch(int startPos, int count)
    {
        if (_mtpState == null || _bX == null || count <= 0 || startPos < 0 || startPos + count > _maxSeq)
            return;
        if (_mtpState.CopyBXToHistSet == IntPtr.Zero)
            _mtpState.CopyBXToHistSet = _vk.MakeSet(_kCopy, _bX, _mtpState.HiddenHistory);

        uint total = (uint)(count * _dim);
        _vk.Dispatch(_kCopy, _mtpState.CopyBXToHistSet,
            new uint[] { total, 0u, (uint)(startPos * _dim) },
            (total + 255u) / 256u);
        _mtpState.HistoryValid.AsSpan(startPos, count).Fill(true);
    }

    internal void ResetGpuMtpState()
    {
        if (_mtpState == null)
            return;
        Array.Clear(_mtpState.HistoryValid);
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
                {
                    DraftMtpStep(p, tokens[p + 1], usePrevDraftHidden: false, computeLogits: false);
                }
                return;
            }

            uint gxDim = (uint)((_dim + 255) / 256);
            for (int cStart = startPairPos; cStart < endPairPos; cStart += MtpSyncChunk)
            {
                int cEnd = Math.Min(endPairPos, cStart + MtpSyncChunk);
                int chunkLen = cEnd - cStart;
                fixed (float* dst = st.HostSyncEmbChunk)
                {
                    for (int i = 0; i < chunkLen; i++)
                    {
                        float* rowDst = dst + (long)i * _dim;
                        int nextTok = tokens[cStart + i + 1];
                        if (st.SidecarEmbdPtr != null)
                        {
                            QuantKernels.ExtractEmbedding(st.SidecarEmbdType, st.SidecarEmbdPtr, nextTok, rowDst, _dim);
                        }
                        else
                        {
                            QuantKernels.ExtractEmbedding(_w.EmbdType, _w.EmbdWeight, nextTok, rowDst, _dim);
                            if (_useInversePrismEmb && _w.PrismHadamard != null)
                                PrismHadamardConfig.ApplyInverseEmbedding(new Span<float>(rowDst, _dim), _w.PrismHadamard);
                        }
                    }
                    st.SyncEmbChunk.UploadFrom(dst, (long)chunkLen * _dim * 4L);
                }

                _vk.Begin();
                for (int i = 0; i < chunkLen; i++)
                {
                    _vk.Dispatch(_kCopy, st.CopySyncChunkToEmbSet, new uint[] { (uint)_dim, (uint)(i * _dim), 0u }, gxDim);
                    EncodeMtpStepOps(st, cStart + i, tokens[cStart + i + 1], usePrevDraftHidden: false, computeLogits: false);
                }
                _vk.SubmitAndWait();
            }
            return;
        }

        // Batch multiple non-Trellis prefix sync steps per Vulkan submission to minimize fence overhead.
        for (int cStart = startPairPos; cStart < endPairPos; cStart += MtpSyncChunk)
        {
            int cEnd = Math.Min(endPairPos, cStart + MtpSyncChunk);
            _vk.Begin();
            for (int p = cStart; p < cEnd; p++)
            {
                EncodeMtpStepOps(st, p, tokens[p + 1], usePrevDraftHidden: false, computeLogits: false);
            }
            _vk.SubmitAndWait();
        }
    }

    internal void DraftMtpStep(int pairPos, int nextTokenId, bool usePrevDraftHidden, bool computeLogits)
    {
        var st = _mtpState ?? throw new InvalidOperationException("GPU MTP state is not initialized.");
        if (st.UseHostEmbedUpload && st.HostEmbScratch != null)
        {
            fixed (float* dst = st.HostEmbScratch)
            {
                if (st.SidecarEmbdPtr != null)
                {
                    QuantKernels.ExtractEmbedding(st.SidecarEmbdType, st.SidecarEmbdPtr, nextTokenId, dst, _dim);
                }
                else
                {
                    QuantKernels.ExtractEmbedding(_w.EmbdType, _w.EmbdWeight, nextTokenId, dst, _dim);
                    if (_useInversePrismEmb && _w.PrismHadamard != null)
                        PrismHadamardConfig.ApplyInverseEmbedding(new Span<float>(dst, _dim), _w.PrismHadamard);
                }
            }
            st.Emb.Upload(st.HostEmbScratch);
        }

        _vk.Begin();
        EncodeMtpStepOps(st, pairPos, nextTokenId, usePrevDraftHidden, computeLogits);
        bool fuseGreedy = computeLogits && SupportsDeviceSampling;
        if (fuseGreedy)
        {
            _deviceSampler ??= new VulkanDeviceSampler(_vk);
            _deviceSampler.EnqueueGreedyArgMax(_gLogits, _vocab);
        }
        _vk.SubmitAndWait();
        if (computeLogits) _logitsBufferStale = false;
        _mtpFusedGreedyReady = fuseGreedy;
    }

    private void EncodeMtpStepOps(VulkanMtpState st, int pairPos, int nextTokenId, bool usePrevDraftHidden, bool computeLogits)
    {
        List<Op> prepOps;
        if (usePrevDraftHidden)
        {
            prepOps = st.PrepareFromDraftOps;
        }
        else if ((uint)pairPos < (uint)_maxSeq && st.HistoryValid[pairPos])
        {
            prepOps = st.PrepareFromHistoryOps;
            prepOps[^1].Push[1] = (uint)(pairPos * _dim);
        }
        else
        {
            prepOps = st.PrepareFromLastXOps;
        }

        Run(prepOps, nextTokenId, pairPos);
        Run(computeLogits ? st.LayerOps : st.KvSyncOps, nextTokenId, pairPos);
        if (computeLogits)
        {
            Run(st.LogitOps, nextTokenId, pairPos);
        }
    }

    internal int SampleGpuMtpGreedyToken()
    {
        if (_mtpFusedGreedyReady)
        {
            _mtpFusedGreedyReady = false;
            return _deviceSampler!.ReadGreedyArgMaxResult();
        }
        return SampleDeviceToken(SamplingOptions.Greedy, ReadOnlySpan<int>.Empty, s_greedyFallbackSampler);
    }

    internal void CopyGpuMtpLogitsToHost(Span<float> destination) =>
        CopyDeviceLogitsToHost(destination);

    private void DisposeGpuMtp()
    {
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
