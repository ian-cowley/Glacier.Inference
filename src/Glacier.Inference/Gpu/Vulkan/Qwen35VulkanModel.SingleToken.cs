namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

public sealed unsafe partial class Qwen35VulkanModel
{
    private void Build()
    {
        var w = _w;
        int dim = _dim, nL = w.BlockCount, nH = w.HeadCount, nKv = w.HeadCountKv;
        int qDim = nH * HeadDim, kvDim = nKv * HeadDim;
        int nK = w.SsmGroupCount, nV = w.SsmTimeStepRank, ch = (2 * nK + nV) * StateDim, inner = w.SsmInnerSize;
        int E = w.ExpertCount, topK = Math.Max(1, w.ExpertUsedCount), F = w.ExpertFeedForwardLength, ffn = w.FeedForwardLength;
        int sFmax = F * 2;
        for (int l = 0; l < nL; l++)
            if (w.Layers[l].IsMoe && w.Gguf.TryGetTensor($"blk.{l}.ffn_gate_shexp.weight", out var tt) && tt != null)
                sFmax = Math.Max(sFmax, (int)tt.Dimensions[1]);
        int maxF = Math.Max(Math.Max(F * topK, sFmax), ffn);
        _maxFfn = maxF;
        _moeE = E;
        _moeF = F;
        _moeTopK = topK;
        _moeSFmax = sFmax;

        // ---- shared activations / scratch ----
        var gX = _vk.Alloc(dim * 4L); _gX = gX;
        var gNorm = (_tieredMoe || _qsaIndexers != null) ? _vk.Alloc(dim * 4L) : _vk.AllocDeviceOnly(dim * 4L); _gNorm = gNorm;
        var gProj = _vk.AllocDeviceOnly(dim * 4L); _gProj = gProj;
        var gQkv = _vk.AllocDeviceOnly(ch * 4L); var gZ = _vk.AllocDeviceOnly(inner * 4L); var gAlpha = _vk.AllocDeviceOnly(nV * 4L); var gBeta = _vk.AllocDeviceOnly(nV * 4L);
        var gConvOut = _vk.AllocDeviceOnly(ch * 4L); var gY = _vk.AllocDeviceOnly(inner * 4L); var gGated = _vk.AllocDeviceOnly(inner * 4L);
        var gQFull = _vk.AllocDeviceOnly(2L * qDim * 4); _gQFull = gQFull;
        var gK = _vk.AllocDeviceOnly(kvDim * 4L); _gK = gK;
        var gV = _vk.AllocDeviceOnly(kvDim * 4L); _gV = gV;
        var gQ = _vk.AllocDeviceOnly(qDim * 4L); _gQ = gQ;
        var gGate = _vk.AllocDeviceOnly(qDim * 4L); _gGate = gGate;
        var gAttnOut = _vk.AllocDeviceOnly(qDim * 4L); _gAttnOut = gAttnOut;
        var gScores = _vk.AllocDeviceOnly((long)nH * _maxSeq * 4); _gScores = gScores;
        var gIdx = _tieredMoe ? _vk.Alloc(topK * 4L) : _vk.AllocDeviceOnly(topK * 4L); _gIdx = gIdx;
        var gTw = _vk.AllocDeviceOnly(topK * 4L); _gTw = gTw;
        var gGateOut = _vk.AllocDeviceOnly(maxF * 4L); _gGateOut = gGateOut;
        var gUpOut = _vk.AllocDeviceOnly(maxF * 4L); _gUpOut = gUpOut;
        var gAct = _vk.AllocDeviceOnly(maxF * 4L); _gAct = gAct;
        var gDownOut = _tieredMoe ? _vk.Alloc((long)topK * dim * 4) : _vk.AllocDeviceOnly((long)topK * dim * 4); _gDownOut = gDownOut;
        if (_tieredMoe)
        {
            _gNormHost = gNorm;
            _gIdxHost = gIdx;
            _gDownOutHost = gDownOut;
            _tieredTopK = topK;
            _tieredExpertFfnDim = F;
            _tieredNormX = new float[dim];
            _tieredNormXSums = new float[Math.Max(1, (dim + 31) / 32)];
            _tieredGateBuf = new float[F];
            _tieredUpBuf = new float[F];
            _tieredActBuf = new float[F];
            _tieredActSums = new float[Math.Max(1, (F + 31) / 32)];
            _tieredDownOutSingle = new float[dim];
            _tieredDownOutBatch = new float[topK * dim];
            _tieredTopKIdx = new int[topK];
        }
        var gSg = _vk.AllocDeviceOnly(sFmax * 4L); _gSg = gSg;
        var gSu = _vk.AllocDeviceOnly(sFmax * 4L); _gSu = gSu;
        var gSAct = _vk.AllocDeviceOnly(sFmax * 4L); _gSAct = gSAct;
        var gSd = _vk.AllocDeviceOnly(dim * 4L); _gSd = gSd;
        var gDummy = _vk.AllocDeviceOnly(dim * 4L); _gDummy = gDummy;
        var gRouterLogits = _vk.AllocDeviceOnly(Math.Max(E, 1) * 4L); _gRouterLogits = gRouterLogits;
        AllocateQwen4ExpBuffers();
        if (_kQuantQ8_1 != null && _enableVkQ8Gemv && _ctx.SupportsIntegerDotProduct)
        {
            long maxQ8Single = Math.Max(Math.Max(Math.Max(dim, qDim), Math.Max(inner, maxF)), Math.Max(2 * dim, Math.Max(sFmax, Math.Max(_hcDim, _hcLowRank))));
            long paddedSingle = (maxQ8Single + 31L) & ~31L;
            _gQ8Q = _vk.AllocDeviceOnly(paddedSingle);
            _gQ8D = _vk.AllocDeviceOnly((paddedSingle >> 5) * 8L);
        }
        if (w.HasTrellisWeights)
        {
            int trlMax = Math.Max(Math.Max(Math.Max(dim, maxF), Math.Max(ch, 2 * qDim)), 20480);
            _trlMax = trlMax;
            _gTrlXRot = _vk.AllocDeviceOnly(trlMax * 4L);
            _gTrlYRot = _vk.AllocDeviceOnly(Math.Max(trlMax, _vocab) * 4L);
            _gTrlYScaled = _vk.AllocDeviceOnly(Math.Max(trlMax, _vocab) * 4L);
            if (w.Gguf.TrellisLmHeadBands > 0)
                _gTrlBandRaw = _vk.AllocDeviceOnly((long)_vocab * 4L);
        }

        // ---- output head ----
        // Allocation order matters on unified-memory APUs: the first ~0.9 GB of GPU allocations are placed in the (fast) UMA
        // frame-buffer carve-out; everything after that lands in system-memory GTT, which streams several times slower.
        // The output head is read in full on every token, so it is allocated first; the embedding table (a one-row gather)
        // is allocated last. See docs/VULKAN_BACKEND.md.
        var outNorm = w.OutNormWeight != null ? UploadF32(w.OutNormWeight, dim) : null;
        var outMat = UploadMat(w.OutWeight, w.OutType, dim, _vocab);

        // ---- layers ----
        float scale = 1f / MathF.Sqrt(HeadDim);
        for (int l = 0; l < nL; l++)
        {
            var L = w.Layers[l];
            if (l % 4 == 0 || l == nL - 1)
                GlacierDiagnostics.LogInformation($"[Vulkan GPU] Uploading {w.Gguf.Architecture} weights: layer {l + 1}/{nL}...");

            bool useHc = _hasHc && L.HasHyperConnections;
            var hcMats = UploadHcLayerMats(L);
            var attnNorm = (!useHc && L.AttnNormWeight != null) ? UploadF32(L.AttnNormWeight, dim) : null;
            var ffnNorm = (!useHc && L.FfnNormWeight != null) ? UploadF32(L.FfnNormWeight, dim) : null;
            var meta = new BatchLayerMeta
            {
                AttnNorm = attnNorm,
                FfnNorm = ffnNorm,
                IsGdn = L.IsGdn,
                IsMoe = L.IsMoe,
                FfnDim = ffn,
                LayerIdx = l,
                UseHc = useHc,
                HasPle = L.HasPle && _pleProcessor != null,
                IsQsa = L.IsQsa && _qsaIndexers?[l] != null,
                QsaSlot = _qsaLayerSlots != null ? _qsaLayerSlots[l] : -1,
                HcMats = hcMats,
            };
            if (L.HasPle && _pleProcessor != null)
                AddPleLayerOps(l, _layerOps);
            if (useHc)
                AddHcReadOps(_layerOps, hcMats.AttnNorm, hcMats.AttnDown!, hcMats.AttnUp!, hcMats.AttnInject, gNorm);
            else if (attnNorm != null)
                _layerOps.Add(Rms(gX, attnNorm, gNorm, dim, 1));
            else
                _layerOps.Add(Copy(gX, gNorm, dim));

            if (L.IsGdn)
            {
                if (L.SsmConv1dWeight == null)
                {
                    throw new InvalidDataException($"Missing SsmConv1dWeight for GDN layer {l}.");
                }

                var qkv = UploadMat(L.QkvWeight, L.QkvType, dim, ch);
                var gate = UploadMat(L.AttnGateWeight, L.AttnGateType, dim, inner);
                var alphaW = UploadSmallMatrixAsF32(L.SsmAlphaWeight, L.SsmAlphaType, dim, nV);
                var betaW = UploadSmallMatrixAsF32(L.SsmBetaWeight, L.SsmBetaType, dim, nV);
                var convW = UploadF32(L.SsmConv1dWeight, (long)ch * ConvKernel);
                var aW = UploadF32(L.SsmAWeight, nV);
                var dtBias = UploadF32(L.SsmDtBias, nV);
                var ssmNorm = UploadF32(L.SsmNormWeight, StateDim);
                var outW = UploadMat(L.SsmOutWeight, L.SsmOutType, inner, dim);

                var convState = _vk.Alloc(ch * 3L * 4); convState.Zero();
                var recState = _vk.Alloc((long)nV * StateDim * StateDim * 4); recState.Zero();
                _states.Add((convState, recState));

                meta.Qkv = qkv; meta.Gate = gate; meta.AlphaW = alphaW; meta.BetaW = betaW;
                meta.ConvW = convW; meta.ConvState = convState; meta.AW = aW; meta.DtBias = dtBias;
                meta.SsmNorm = ssmNorm; meta.RecState = recState; meta.OutW = outW;

                if (CanUseQ8Mv(qkv) || CanUseQ8Mv(gate))
                    AddQuantQ8(_layerOps, gNorm, dim);
                AddMv(_layerOps, qkv, gNorm, gQkv, useQ8: true);
                if (L.QkvBias != null)
                {
                    var qkvBias = UploadF32(L.QkvBias, ch);
                    meta.QkvBias = qkvBias;
                    _layerOps.Add(Add(gQkv, qkvBias, ch));
                }
                AddMv(_layerOps, gate, gNorm, gZ, useQ8: true);
                _layerOps.Add(MvF32(alphaW, dim, nV, gNorm, gAlpha));
                _layerOps.Add(MvF32(betaW, dim, nV, gNorm, gBeta));
                _layerOps.Add(new Op { Name = "gdn_conv", K = _kConv, Set = _vk.MakeSet(_kConv, gQkv, convW, convState, gConvOut), Push = new uint[] { (uint)ch }, Gx = (uint)((ch + 255) / 256) });
                _layerOps.Add(new Op { Name = "gdn_l2", K = _kL2, Set = _vk.MakeSet(_kL2, gConvOut), Push = new uint[] { (uint)nK }, Gx = (uint)nK });
                _layerOps.Add(new Op { Name = "gdn_rec", K = _kRec, Set = _vk.MakeSet(_kRec, gConvOut, gAlpha, gBeta, dtBias, aW, recState, gY), Push = new uint[] { (uint)nK, (uint)nV }, Gx = (uint)nV });
                _layerOps.Add(Rms(gY, ssmNorm, gY, StateDim, nV));
                _layerOps.Add(_useSigmoidGdnGate ? Sigmul(gZ, gY, gGated, inner) : Swiglu(gZ, gY, gGated, inner));
                if (CanUseQ8Mv(outW))
                    AddQuantQ8(_layerOps, gGated, inner);
                AddMv(_layerOps, outW, gGated, gProj, useQ8: true);
                _layerOps.Add(useHc ? HcWrite(gProj) : Add(gX, gProj, dim));
            }
            else
            {
                var qW = UploadMat(L.QWeight, L.QType, dim, 2 * qDim);
                var kW = UploadMat(L.KWeight, L.KType, dim, kvDim);
                var vW = UploadMat(L.VWeight, L.VType, dim, kvDim);
                var oW = UploadMat(L.AttnOutWeight, L.AttnOutType, qDim, dim);
                var qNorm = UploadF32(L.AttnQNormWeight, HeadDim);
                var kNorm = UploadF32(L.AttnKNormWeight, HeadDim);
                long kvElemBytes = _useFp16Kv ? 2L : 4L;
                var kCache = _vk.AllocDeviceOnly((long)nKv * _maxSeq * HeadDim * kvElemBytes);
                var vCache = _vk.AllocDeviceOnly((long)nKv * _maxSeq * HeadDim * kvElemBytes);

                meta.QW = qW; meta.KW = kW; meta.VW = vW; meta.OW = oW;
                meta.QNorm = qNorm; meta.KNorm = kNorm; meta.KCache = kCache; meta.VCache = vCache;

                if (CanUseQ8Mv(qW) || CanUseQ8Mv(kW) || CanUseQ8Mv(vW))
                    AddQuantQ8(_layerOps, gNorm, dim);
                AddMv(_layerOps, qW, gNorm, gQFull, useQ8: true);
                AddMv(_layerOps, kW, gNorm, gK, useQ8: true);
                AddMv(_layerOps, vW, gNorm, gV, useQ8: true);
                if (L.QBias != null)
                {
                    var qBias = UploadF32(L.QBias, 2 * qDim);
                    meta.QBias = qBias;
                    _layerOps.Add(Add(gQFull, qBias, 2 * qDim));
                }
                if (L.KBias != null)
                {
                    var kBias = UploadF32(L.KBias, kvDim);
                    meta.KBias = kBias;
                    _layerOps.Add(Add(gK, kBias, kvDim));
                }
                if (L.VBias != null)
                {
                    var vBias = UploadF32(L.VBias, kvDim);
                    meta.VBias = vBias;
                    _layerOps.Add(Add(gV, vBias, kvDim));
                }
                _layerOps.Add(new Op
                {
                    Name = "attn_prep", K = _kPrep, Set = _vk.MakeSet(_kPrep, gQFull, gK, gV, qNorm, kNorm, gQ, gGate, kCache, vCache),
                    Push = new uint[] { 0, (uint)nH, (uint)nKv, (uint)_maxSeq, (uint)w.RopeDimensionCount, VulkanCompute.F(w.RmsNormEps), VulkanCompute.F(w.RopeFreqBase) },
                    Gx = (uint)(nH + 2 * nKv), Patch = Patch.Pos
                });
                var attnDecOp = new Op
                {
                    Name = "attn_decode", K = _kDec, Set = _vk.MakeSet(_kDec, gQ, gGate, kCache, vCache, gScores, gAttnOut),
                    Push = new uint[] { 0, (uint)nH, (uint)nKv, (uint)_maxSeq, VulkanCompute.F(scale) },
                    Gx = (uint)nH, Patch = Patch.KvLen
                };
                if (L.IsQsa && _qsaIndexers?[l] != null)
                {
                    var qsaSparseOp = new Op
                    {
                        Name = "qsa_sparse_decode", K = _kQsaDecode!, Set = _vk.MakeSet(_kQsaDecode!, gQ, gGate, kCache, vCache, _gSelectedIds!, gAttnOut),
                        Push = new uint[] { 0, (uint)nH, (uint)nKv, (uint)_maxSeq, VulkanCompute.F(scale) },
                        Gx = (uint)nH
                    };
                    meta.QsaDenseOp = attnDecOp;
                    meta.QsaSparseOp = qsaSparseOp;
                    _layerOps.Add(new Op { Name = "qsa_select_decode", QsaLayer = l, QsaDenseOp = attnDecOp, QsaSparseOp = qsaSparseOp });
                }
                else
                {
                    _layerOps.Add(attnDecOp);
                }
                if (CanUseQ8Mv(oW))
                    AddQuantQ8(_layerOps, gAttnOut, qDim);
                AddMv(_layerOps, oW, gAttnOut, gProj, useQ8: true);
                if (L.AttnOutBias != null)
                {
                    var oBias = UploadF32(L.AttnOutBias, dim);
                    meta.OBias = oBias;
                    _layerOps.Add(Add(gProj, oBias, dim));
                }
                _layerOps.Add(useHc ? HcWrite(gProj) : Add(gX, gProj, dim));
            }

            // ---- FFN ----
            if (useHc)
                AddHcReadOps(_layerOps, hcMats.FfnNorm, hcMats.FfnDown!, hcMats.FfnUp!, hcMats.FfnInject, gNorm);
            else if (ffnNorm != null)
                _layerOps.Add(Rms(gX, ffnNorm, gNorm, dim, 1));
            else
                _layerOps.Add(Copy(gX, gNorm, dim));
            if (L.IsMoe)
            {
                var router = UploadF32(L.FfnGateInpWeight, (long)E * dim);
                if (L.FfnGateExpsBias != null || L.FfnUpExpsBias != null || L.FfnDownExpsBias != null)
                    throw new NotSupportedException("Vulkan runner does not support expert biases.");

                int sF = F * 2;
                if (w.Gguf.TryGetTensor($"blk.{l}.ffn_gate_shexp.weight", out var tShexp) && tShexp != null) sF = (int)tShexp.Dimensions[1];
                var sgW = UploadMat(L.FfnGateShexpWeight, L.FfnGateShexpType, dim, sF);
                var suW = UploadMat(L.FfnUpShexpWeight, L.FfnUpShexpType, dim, sF);
                var sdW = UploadMat(L.FfnDownShexpWeight, L.FfnDownShexpType, sF, dim);
                bool hasShGate = L.FfnGateInpShexpWeight != null;
                var shGate = hasShGate ? UploadF32(L.FfnGateInpShexpWeight, dim) : gDummy;

                meta.MoeRouter = router;
                meta.MoeShGate = shGate;
                meta.MoeHasShGate = hasShGate;
                meta.MoeSgW = sgW;
                meta.MoeSuW = suW;
                meta.MoeSdW = sdW;
                meta.MoeSharedFfnDim = sF;

                _layerOps.Add(MvF32(router, dim, E, gNorm, gRouterLogits));
                meta.MoeRoutedStart = _layerOps.Count;
                _layerOps.Add(new Op
                {
                    Name = "moe_topk", K = _kTopk, Set = _vk.MakeSet(_kTopk, gRouterLogits, gIdx, gTw),
                    Push = new uint[] { (uint)E, (uint)topK, w.NormTopK ? 1u : 0u }, Gx = 1
                });
                if (_tieredMoe)
                {
                    _layerOps.Add(new Op { Name = "moe_host_cpu", TieredMoeLayer = l });
                }
                else
                {
                    long gateSlice = (long)F * GgufTypes.GetRowBytes(L.FfnGateExpsType, dim);
                    long upSlice = (long)F * GgufTypes.GetRowBytes(L.FfnUpExpsType, dim);
                    long downSlice = (long)dim * GgufTypes.GetRowBytes(L.FfnDownExpsType, F);
                    var gateE = UploadMat(L.FfnGateExpsWeight, L.FfnGateExpsType, dim, E * F);
                    var upE = UploadMat(L.FfnUpExpsWeight, L.FfnUpExpsType, dim, E * F);
                    var downE = UploadMat(L.FfnDownExpsWeight, L.FfnDownExpsType, F, E * dim);
                    meta.MoeGateExps = gateE;
                    meta.MoeUpExps = upE;
                    meta.MoeDownExps = downE;
                    meta.MoeGateSlice = gateSlice;
                    meta.MoeUpSlice = upSlice;
                    meta.MoeDownSlice = downSlice;
                    var fusedGuK = (L.FfnGateExpsType == L.FfnUpExpsType) ? _kMoeGateUpSwiglu[QIdx(L.FfnGateExpsType)] : null;
                    if (fusedGuK != null && gateE.Buf != null && upE.Buf != null)
                    {
                        int rowGroups = (F + 3) / 4;
                        _layerOps.Add(new Op
                        {
                            Name = $"moe_gate_up_swiglu_{L.FfnGateExpsType} K{dim} N{F}",
                            K = fusedGuK,
                            Set = _vk.MakeSet(fusedGuK, gateE.Buf, upE.Buf, gNorm, gAct, gIdx),
                            Push = new uint[] { (uint)dim, (uint)F, (uint)gateSlice },
                            Gx = (uint)rowGroups,
                            Gy = (uint)topK
                        });
                    }
                    else
                    {
                        _layerOps.Add(MvMoe(gateE, dim, F, gateSlice, 0, gNorm, gGateOut, gIdx, topK));
                        _layerOps.Add(MvMoe(upE, dim, F, upSlice, 0, gNorm, gUpOut, gIdx, topK));
                        _layerOps.Add(Swiglu(gGateOut, gUpOut, gAct, topK * F));
                    }
                    _layerOps.Add(MvMoe(downE, F, dim, downSlice, F, gAct, gDownOut, gIdx, topK));
                }
                meta.MoeRoutedCount = _layerOps.Count - meta.MoeRoutedStart;
                if (CanUseQ8Mv(sgW) || CanUseQ8Mv(suW))
                    AddQuantQ8(_layerOps, gNorm, dim);
                _layerOps.Add(Mv(sgW, gNorm, gSg, useQ8: true));
                _layerOps.Add(Mv(suW, gNorm, gSu, useQ8: true));
                _layerOps.Add(Swiglu(gSg, gSu, gSAct, sF));
                if (CanUseQ8Mv(sdW))
                    AddQuantQ8(_layerOps, gSAct, sF);
                _layerOps.Add(Mv(sdW, gSAct, gSd, useQ8: true));
                if (useHc)
                {
                    _layerOps.Add(Copy(_gZeroDim!, gProj, dim));
                    var combProj = new Op
                    {
                        Name = "moe_combine", K = _kComb, Set = _vk.MakeSet(_kComb, gProj, gNorm, shGate, gDownOut, gTw, gSd),
                        Push = new uint[] { (uint)dim, (uint)topK, hasShGate ? 1u : 0u }, Gx = 1
                    };
                    meta.MoeCombineProjOp = combProj;
                    _layerOps.Add(combProj);
                    _layerOps.Add(HcWrite(gProj));
                }
                else
                {
                    var combX = new Op
                    {
                        Name = "moe_combine", K = _kComb, Set = _vk.MakeSet(_kComb, gX, gNorm, shGate, gDownOut, gTw, gSd),
                        Push = new uint[] { (uint)dim, (uint)topK, hasShGate ? 1u : 0u }, Gx = 1
                    };
                    meta.MoeCombineXOp = combX;
                    _layerOps.Add(combX);
                }
            }
            else
            {
                if (L.HasFusedGateUp)
                {
                    long rowBytes = GgufTypes.GetRowBytes(L.FfnUpType, dim);
                    var gW = UploadMat(L.FfnUpWeight, L.FfnUpType, dim, ffn);
                    var uW = UploadMat(L.FfnUpWeight + (long)ffn * rowBytes, L.FfnUpType, dim, ffn);
                    var dW = UploadMat(L.FfnDownWeight, L.FfnDownType, ffn, dim);
                    meta.GW = gW; meta.UW = uW; meta.DW = dW;
                    if (CanUseQ8Mv(gW) || CanUseQ8Mv(uW))
                        AddQuantQ8(_layerOps, gNorm, dim);
                    AddMv(_layerOps, gW, gNorm, gGateOut, useQ8: true);
                    AddMv(_layerOps, uW, gNorm, gUpOut, useQ8: true);
                    if (L.FfnUpBias != null)
                    {
                        var gBias = UploadF32(L.FfnUpBias, ffn);
                        _layerOps.Add(Add(gGateOut, gBias, ffn));
                        var uBias = UploadF32(L.FfnUpBias + ffn, ffn);
                        _layerOps.Add(Add(gUpOut, uBias, ffn));
                        meta.GBias = gBias; meta.UBias = uBias;
                    }
                    _layerOps.Add(Swiglu(gGateOut, gUpOut, gAct, ffn));
                    if (CanUseQ8Mv(dW))
                        AddQuantQ8(_layerOps, gAct, ffn);
                    AddMv(_layerOps, dW, gAct, gProj, useQ8: true);
                    _layerOps.Add(useHc ? HcWrite(gProj) : Add(gX, gProj, dim));
                }
                else
                {
                    var gW = UploadMat(L.FfnGateWeight, L.FfnGateType, dim, ffn);
                    var uW = UploadMat(L.FfnUpWeight, L.FfnUpType, dim, ffn);
                    var dW = UploadMat(L.FfnDownWeight, L.FfnDownType, ffn, dim);
                    meta.GW = gW; meta.UW = uW; meta.DW = dW;
                    if (CanUseQ8Mv(gW) || CanUseQ8Mv(uW))
                        AddQuantQ8(_layerOps, gNorm, dim);
                    AddMv(_layerOps, gW, gNorm, gGateOut, useQ8: true);
                    AddMv(_layerOps, uW, gNorm, gUpOut, useQ8: true);
                    if (L.FfnUpBias != null)
                    {
                        var gBias = UploadF32(L.FfnUpBias, ffn);
                        _layerOps.Add(Add(gGateOut, gBias, ffn));
                        var uBias = UploadF32(L.FfnUpBias + ffn, ffn);
                        _layerOps.Add(Add(gUpOut, uBias, ffn));
                        meta.GBias = gBias; meta.UBias = uBias;
                    }
                    _layerOps.Add(Swiglu(gGateOut, gUpOut, gAct, ffn));
                    if (CanUseQ8Mv(dW))
                        AddQuantQ8(_layerOps, gAct, ffn);
                    AddMv(_layerOps, dW, gAct, gProj, useQ8: true);
                    _layerOps.Add(useHc ? HcWrite(gProj) : Add(gX, gProj, dim));
                }
            }
            _batchMeta.Add(meta);
        }

        // ---- output head ----
        if (_hasHc)
        {
            if (w.OutputHcDownWeight != null && w.OutputHcUpWeight != null)
            {
                var outHcNorm = w.OutputHcNormWeight != null ? UploadF32(w.OutputHcNormWeight, _hcDim) : null;
                var outHcDown = UploadMat(w.OutputHcDownWeight, w.OutputHcDownType, _hcDim, _hcLowRank);
                var outHcUp = UploadMat(w.OutputHcUpWeight, w.OutputHcUpType, _hcLowRank, _hcDim);
                _outHcNorm = outHcNorm;
                _outHcDown = outHcDown;
                _outHcUp = outHcUp;
                AddHcReadOps(_finalOps, outHcNorm, outHcDown, outHcUp, null, gX);
            }
            else
            {
                _finalOps.Add(Copy(_gHcR!, gX, dim));
            }
        }
        _outNorm = outNorm;
        _outMat = outMat;
        if (outNorm != null)
        {
            _finalOps.Add(Rms(gX, outNorm, gNorm, dim, 1));
        }
        else
        {
            _finalOps.Add(Copy(gX, gNorm, dim));
        }
        if (CanUseQ8Mv(outMat))
            AddQuantQ8(_finalOps, gNorm, dim);
        AddMv(_finalOps, outMat, gNorm, _gLogits, useQ8: true);

        // ---- embedding (allocated last: only one row is read per token; see the allocation-order note above) ----
        if (GgufTypes.IsTrellis(w.EmbdType))
        {
            // Decode 1 embedding row on CPU (<0.05 ms) and upload 20 KB to _gX per token (saves ~0.8 GB VRAM!)
            _hostTrellisEmb = new float[dim];
        }
        else
        {
            var embdBuf = _vk.AllocDeviceFrom(w.EmbdWeight, (long)_vocab * GgufTypes.GetRowBytes(w.EmbdType, dim));
            _embdBuf = embdBuf;
            _embedOps.Add(new Op
            {
                Name = "embed", K = _kEmbed[QIdx(w.EmbdType)], Set = _vk.MakeSet(_kEmbed[QIdx(w.EmbdType)], embdBuf, gX),
                Push = new uint[] { (uint)dim, 0 }, Gx = 1, Patch = Patch.Token
            });
        }
        if (_hasHc)
        {
            AddHcBroadcast(_embedOps, gX);
        }
        GlacierDiagnostics.LogInformation($"[Vulkan GPU] Model ready on {_ctx.DeviceName}: {_embedOps.Count + _layerOps.Count + _finalOps.Count} dispatches per token (staging={_ctx.PreferDeviceLocalStaging}, dp4a={_ctx.SupportsIntegerDotProduct}, sgShfl={_ctx.SupportsSubgroupShuffle}).");
        if (Environment.GetEnvironmentVariable("GLACIER_VK_PROFILE") == "1")
        {
            GlacierDiagnostics.LogInformation("[Vulkan GPU] ProfileReport:\n" + ProfileReport(5));
        }
    }

    // ------------------------------------------------------------------ execution

    private static ulong EstimateMoeExpertBytes(ModelWeights weights)
    {
        int E = weights.ExpertCount;
        int F = weights.ExpertFeedForwardLength;
        int dim = weights.EmbeddingLength;
        if (!weights.IsMoe || E <= 0 || F <= 0) return 0UL;
        ulong total = 0;
        for (int l = 0; l < weights.BlockCount; l++)
        {
            var lw = weights.Layers[l];
            if (lw == null || !lw.IsMoe) continue;
            ulong perExp = (ulong)((long)F * GgufTypes.GetRowBytes(lw.FfnGateExpsType, dim) +
                                   (long)F * GgufTypes.GetRowBytes(lw.FfnUpExpsType, dim) +
                                   (long)dim * GgufTypes.GetRowBytes(lw.FfnDownExpsType, F));
            total += (ulong)E * perExp;
        }
        return total;
    }

    private void ExecuteTieredCpuMoe(int layerIdx)
    {
        var lw = _w.Layers[layerIdx];
        int dim = _dim;
        int topK = _tieredTopK;
        int expertFfnDim = _tieredExpertFfnDim;
        int numExperts = _w.ExpertCount;

        fixed (float* pNormX = _tieredNormX!, pNormXSums = _tieredNormXSums!,
               pGate = _tieredGateBuf!, pUp = _tieredUpBuf!, pAct = _tieredActBuf!,
               pActSums = _tieredActSums!, pDownSingle = _tieredDownOutSingle!, pDownBatch = _tieredDownOutBatch!)
        fixed (int* pIdx = _tieredTopKIdx!)
        {
            _gNormHost!.DownloadTo(pNormX, (long)dim * sizeof(float));
            _gIdxHost!.DownloadTo(pIdx, (long)topK * sizeof(int));

            if (lw.FfnGateExpsType == GgufType.Q4_K || lw.FfnUpExpsType == GgufType.Q4_K)
                QuantKernels.ComputeBlockSums32(pNormX, pNormXSums, dim);

            for (int k = 0; k < topK; k++)
            {
                float* dstK = pDownBatch + (long)k * dim;
                new Span<float>(dstK, dim).Clear();
                int expIdx = pIdx[k];
                if ((uint)expIdx >= (uint)numExperts) continue;

                Glacier.Inference.Engine.TieredMoEMissSplitter.ExecuteCpuSingleExpert(
                    lw,
                    expIdx,
                    weight: 1.0f,
                    pNormX,
                    pNormXSums,
                    dstK,
                    dim,
                    expertFfnDim,
                    pGate,
                    pUp,
                    pAct,
                    pActSums,
                    pDownSingle);
            }

            _gDownOutHost!.UploadFrom(pDownBatch, (long)topK * dim * sizeof(float));
        }
    }

    private void DispatchOp(Op op, int pos)
    {
        if (op.TieredMoeLayer >= 0)
        {
            _vk.SubmitAndWait();
            ExecuteTieredCpuMoe(op.TieredMoeLayer);
            _vk.Begin();
            return;
        }
        if (op.PleLayer >= 0)
        {
            _vk.SubmitAndWait();
            ExecutePleHostStep(op.PleLayer);
            _vk.Begin();
            return;
        }
        if (op.QsaLayer >= 0)
        {
            if (TryEnqueueDeferredQsa(op.QsaLayer, pos, op.QsaDenseOp!))
            {
                return;
            }
            _vk.SubmitAndWait();
            var chosen = SelectQsaDecodeOp(op.QsaLayer, pos, op.QsaDenseOp!, op.QsaSparseOp!);
            _vk.Begin();
            _vk.Dispatch(chosen.K, chosen.Set, chosen.Push, chosen.Gx, chosen.Gy);
            return;
        }
        _vk.Dispatch(op.K, op.Set, op.Push, op.Gx, op.Gy);
    }

    private void Run(List<Op> ops, int token, int pos)
    {
        for (int i = 0; i < ops.Count; i++)
        {
            var op = ops[i];
            switch (op.Patch)
            {
                case Patch.Pos: op.Push[0] = (uint)pos; break;
                case Patch.KvLen: op.Push[0] = (uint)(pos + 1); break;
                case Patch.Token: op.Push[1] = (uint)token; break;
            }
            DispatchOp(op, pos);
        }
    }


    public int HiddenDim => _dim;
    public int VocabSize => _vocab;
    public bool SupportsPerStepVerificationSnapshots => StateSnapshotBytes > 0;
    public bool SupportsDeviceVerificationSnapshots => _pleProcessor == null || _pleGpuLayers != null;
    public int MaxDeviceVerificationBatch => MaxVerifySlots;
    public long StateSnapshotBytes
    {
        get
        {
            long total = 0;
            foreach (var (conv, rec) in _states)
            {
                total += (long)conv.Size + (long)rec.Size;
            }
            if (_pleProcessor != null)
            {
                total += _pleProcessor.StateSnapshotBytes;
            }
            if (_qsaIndexers != null)
            {
                for (int i = 0; i < _qsaIndexers.Length; i++)
                {
                    if (_qsaIndexers[i] is { } qsa)
                    {
                        total += qsa.StateSnapshotBytes;
                    }
                }
            }
            return total;
        }
    }

    public ReadOnlySpan<float> GetLastHiddenState()
    {
        if (_lastHiddenDirty)
        {
            fixed (float* pHid = _lastHidden) _vk.DownloadDeviceBuffer(_gX, pHid, (long)_dim * 4);
            _lastHiddenDirty = false;
        }
        return _lastHidden;
    }

    public void CopyTokenEmbedding(int tokenId, Span<float> destination)
    {
        if ((uint)tokenId >= (uint)_vocab)
            throw new ArgumentOutOfRangeException(nameof(tokenId), tokenId, "Token id outside vocabulary.");
        if (destination.Length < _dim)
            throw new ArgumentException($"Destination span length {destination.Length} < HiddenDim ({_dim}).", nameof(destination));

        fixed (float* dst = destination)
        {
            Glacier.Inference.Quant.QuantKernels.ExtractEmbedding(_w.EmbdType, _w.EmbdWeight, tokenId, dst, _dim);
        }
    }

    public void EnablePositionHistory()
    {
        _hiddenHistory ??= new float[(long)_maxSeq * _dim];
        _historyValid ??= new bool[_maxSeq];
        _historyEnabled = true;
    }

    public bool TryGetHiddenStateAt(int position, Span<float> destination)
    {
        if (!_historyEnabled || _hiddenHistory == null || _historyValid == null ||
            (uint)position >= (uint)_maxSeq || !_historyValid[position] || destination.Length < _dim)
        {
            return false;
        }

        _hiddenHistory.AsSpan(position * _dim, _dim).CopyTo(destination.Slice(0, _dim));
        return true;
    }

    /// <summary>
    /// Runs one token through the model on the GPU leaving logits in device memory without host readback.
    /// </summary>
    public void ForwardDeviceOnly(int token, int pos, bool computeLogits = true)
        => ForwardCore(token, pos, Span<float>.Empty, computeLogits, downloadLogits: false);

    /// <summary>
    /// Runs one token through the model on the GPU. When <paramref name="computeLogits"/> is true and <paramref name="logits"/>
    /// has at least <c>VocabSize</c> elements, the output logits are copied into it; otherwise the output head is skipped.
    /// Not thread-safe: calls must be serialised.
    /// </summary>
    public void Forward(int token, int pos, Span<float> logits, bool computeLogits = true)
    {
        bool wantLogits = computeLogits && logits.Length >= _vocab;
        ForwardCore(token, pos, logits, wantLogits, downloadLogits: wantLogits);
    }

    private void ForwardCore(int token, int pos, Span<float> logits, bool computeLogits, bool downloadLogits)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)pos >= (uint)_maxSeq) throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position exceeds MaxSeqLen ({_maxSeq}).");
        if ((uint)token >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(token), token, "Token id outside vocabulary.");
        _mtpFusedGreedyReady = false;

        if (_hostTrellisEmb != null)
        {
            fixed (float* dst = _hostTrellisEmb)
            {
                QuantKernels.ExtractEmbedding(_w.EmbdType, _w.EmbdWeight, token, dst, _dim);
                _gX.UploadFrom(dst, (long)_dim * 4);
            }
        }

        BeginPleForToken(token);
        PreparePleGpuEmbeddingForToken();
        _pendingQsaDecodeSlots.Clear();
        _vk.Begin();
        if (_embedOps.Count > 0) Run(_embedOps, token, pos);
        Run(_layerOps, token, pos);
        RecordGpuHiddenHistorySingle(pos);
        if (computeLogits) Run(_finalOps, token, pos);
        _vk.SubmitAndWait();
        FlushDeferredQsaKeys();
        EndPleForToken(token);

        if (downloadLogits && computeLogits && logits.Length >= _vocab)
        {
            fixed (float* p = logits) _vk.DownloadDeviceBuffer(_gLogits, p, (long)_vocab * 4);
        }
        if (_historyEnabled || (downloadLogits && computeLogits))
        {
            fixed (float* pHid = _lastHidden) _vk.DownloadDeviceBuffer(_gX, pHid, (long)_dim * 4);
            _lastHiddenDirty = false;
            if (_historyEnabled && _hiddenHistory != null && _historyValid != null)
            {
                _lastHidden.AsSpan().CopyTo(_hiddenHistory.AsSpan(pos * _dim, _dim));
                _historyValid[pos] = true;
            }
        }
        else
        {
            _lastHiddenDirty = true;
        }
    }

    public int SampleDeviceToken(SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _deviceSampler ??= new VulkanDeviceSampler(_vk);
        return _deviceSampler.SampleToken(_gLogits, _vocab, options, recentTokens, fallbackSampler);
    }

    public void CopyDeviceLogitsToHost(Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length < _vocab)
            throw new ArgumentException($"Destination length {destination.Length} < VocabSize ({_vocab}).", nameof(destination));
        fixed (float* p = destination) _vk.DownloadDeviceBuffer(_gLogits, p, (long)_vocab * 4);
    }

}
