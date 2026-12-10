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
        var gTw = _tieredMoe ? _vk.Alloc(topK * 4L) : _vk.AllocDeviceOnly(topK * 4L); _gTw = gTw;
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
        if (w.PrismHadamard != null)
        {
            long maxPrismCols = Math.Max(Math.Max(Math.Max(2 * dim, qDim), Math.Max(inner, maxF)), Math.Max(sFmax, Math.Max(_hcDim, _hcLowRank)));
            _gPrismRot = _vk.AllocDeviceOnly(maxPrismCols * 4L);
            if (_kQuantQ8_1 != null && _enableVkQ8Gemv && _ctx.SupportsIntegerDotProduct)
            {
                long paddedPrismSingle = (maxPrismCols + 31L) & ~31L;
                _gPrismQ8Q = _vk.AllocDeviceOnly(paddedPrismSingle);
                _gPrismQ8D = _vk.AllocDeviceOnly((paddedPrismSingle >> 5) * 8L);
            }
        }
        if (_kQuantQ8_1 != null && _enableVkQ8Gemv && _ctx.SupportsIntegerDotProduct)
        {
            long maxQ8Single = Math.Max(Math.Max(Math.Max(dim, qDim), Math.Max(inner, maxF)), Math.Max(2 * dim, Math.Max(sFmax, Math.Max(_hcDim, _hcLowRank))));
            long paddedSingle = (maxQ8Single + 31L) & ~31L;
            _gQ8Q = _vk.AllocDeviceOnly(paddedSingle);
            _gQ8D = _vk.AllocDeviceOnly((paddedSingle >> 5) * 8L);
            long actQ8Max = Math.Max(ffn, sFmax);
            if (actQ8Max > 0)
            {
                long paddedAct = Math.Max(32L, (actQ8Max + 31L) & ~31L);
                _gActQ8Q = _vk.AllocDeviceOnly(paddedAct);
                _gActQ8D = _vk.AllocDeviceOnly((paddedAct >> 5) * 8L);
            }
            if (E > 0 && F > 0)
            {
                long paddedMoe = Math.Max(32L, ((long)topK * F + 31L) & ~31L);
                _gMoeQ8Q = _vk.AllocDeviceOnly(paddedMoe);
                _gMoeQ8D = _vk.AllocDeviceOnly((paddedMoe >> 5) * 8L);
            }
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
        var outMat = UploadMat(w.OutWeight, w.OutType, dim, _vocab, "output.weight");

        // ---- layers ----
        float scale = 1f / MathF.Sqrt(HeadDim);
        uint epsBits = VulkanCompute.F(w.RmsNormEps);
        bool canFuseNormQ8 = (dim & 31) == 0 && _gQ8Q != null && _gQ8D != null && _kRmsQ8 != null && _qsaIndexers == null;
        bool canFuseResNormQ8 = canFuseNormQ8 && _kResRmsQ8 != null;
        bool pendingProjResidual = false;
        for (int l = 0; l < nL; l++)
        {
            var L = w.Layers[l];
            if (l % 4 == 0 || l == nL - 1)
                GlacierDiagnostics.LogInformation($"[Vulkan GPU] Uploading {w.Gguf.Architecture} weights: layer {l + 1}/{nL}...");

            bool useHc = _hasHc && L.HasHyperConnections;
            var hcMats = UploadHcLayerMats(L);
            var attnNorm = (!useHc && L.AttnNormWeight != null) ? UploadF32(L.AttnNormWeight, dim) : null;
            var ffnNorm = (!useHc && L.FfnNormWeight != null) ? UploadF32(L.FfnNormWeight, dim) : null;
            bool nextCanResNormQ8 = (l + 1 < nL) &&
                !(_hasHc && w.Layers[l + 1].HasHyperConnections) &&
                w.Layers[l + 1].AttnNormWeight != null &&
                !(w.Layers[l + 1].HasPle && _pleProcessor != null);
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
            bool attnNormQuantized = false;
            if (pendingProjResidual)
            {
                if (!useHc && attnNorm != null && !(L.HasPle && _pleProcessor != null) && canFuseResNormQ8)
                {
                    _layerOps.Add(new Op { Name = "res_rmsnorm_q8", K = _kResRmsQ8!, Set = _vk.MakeSet(_kResRmsQ8!, gX, gProj, attnNorm, gNorm, _gQ8Q!, _gQ8D!), Push = new uint[] { (uint)dim, epsBits }, Gx = 1 });
                    attnNormQuantized = true;
                }
                else
                {
                    _layerOps.Add(Add(gX, gProj, dim));
                    if (L.HasPle && _pleProcessor != null)
                        AddPleLayerOps(l, _layerOps);
                    if (useHc)
                        AddHcReadOps(_layerOps, hcMats.AttnNorm, hcMats.AttnDown!, hcMats.AttnUp!, hcMats.AttnInject, gNorm);
                    else if (attnNorm != null && canFuseNormQ8)
                    {
                        _layerOps.Add(new Op { Name = "rmsnorm_q8", K = _kRmsQ8!, Set = _vk.MakeSet(_kRmsQ8!, gX, attnNorm, gNorm, _gQ8Q!, _gQ8D!), Push = new uint[] { (uint)dim, epsBits }, Gx = 1 });
                        attnNormQuantized = true;
                    }
                    else if (attnNorm != null)
                        _layerOps.Add(Rms(gX, attnNorm, gNorm, dim, 1));
                    else
                        _layerOps.Add(Copy(gX, gNorm, dim));
                }
                pendingProjResidual = false;
            }
            else
            {
                if (L.HasPle && _pleProcessor != null)
                    AddPleLayerOps(l, _layerOps);
                if (useHc)
                    AddHcReadOps(_layerOps, hcMats.AttnNorm, hcMats.AttnDown!, hcMats.AttnUp!, hcMats.AttnInject, gNorm);
                else if (attnNorm != null && canFuseNormQ8)
                {
                    _layerOps.Add(new Op { Name = "rmsnorm_q8", K = _kRmsQ8!, Set = _vk.MakeSet(_kRmsQ8!, gX, attnNorm, gNorm, _gQ8Q!, _gQ8D!), Push = new uint[] { (uint)dim, epsBits }, Gx = 1 });
                    attnNormQuantized = true;
                }
                else if (attnNorm != null)
                    _layerOps.Add(Rms(gX, attnNorm, gNorm, dim, 1));
                else
                    _layerOps.Add(Copy(gX, gNorm, dim));
            }

            if (L.IsGdn)
            {
                if (L.SsmConv1dWeight == null)
                {
                    throw new InvalidDataException($"Missing SsmConv1dWeight for GDN layer {l}.");
                }

                var qkv = UploadMat(L.QkvWeight, L.QkvType, dim, ch, $"blk.{l}.attn_qkv.weight");
                var gate = UploadMat(L.AttnGateWeight, L.AttnGateType, dim, inner, $"blk.{l}.attn_gate.weight");
                var alphaW = UploadSmallMatrixAsF32(L.SsmAlphaWeight, L.SsmAlphaType, dim, nV);
                var betaW = UploadSmallMatrixAsF32(L.SsmBetaWeight, L.SsmBetaType, dim, nV);
                var convW = UploadF32(L.SsmConv1dWeight, (long)ch * ConvKernel);
                var aW = UploadF32(L.SsmAWeight, nV);
                var dtBias = UploadF32(L.SsmDtBias, nV);
                var ssmNorm = UploadF32(L.SsmNormWeight, StateDim);
                var outW = UploadMat(L.SsmOutWeight, L.SsmOutType, inner, dim, $"blk.{l}.ssm_out.weight");

                var convState = _vk.Alloc(ch * 3L * 4); convState.Zero();
                var recState = _vk.Alloc((long)nV * StateDim * StateDim * 4); recState.Zero();
                _states.Add((convState, recState));

                meta.Qkv = qkv; meta.Gate = gate; meta.AlphaW = alphaW; meta.BetaW = betaW;
                meta.ConvW = convW; meta.ConvState = convState; meta.AW = aW; meta.DtBias = dtBias;
                meta.SsmNorm = ssmNorm; meta.RecState = recState; meta.OutW = outW;

                if (!attnNormQuantized && (NeedsNonPrismQ8Mv(qkv) || NeedsNonPrismQ8Mv(gate)))
                    AddQuantQ8(_layerOps, gNorm, dim);
                AddMv(_layerOps, qkv, gNorm, gQkv, useQ8: true);
                if (L.QkvBias != null)
                {
                    var qkvBias = UploadF32(L.QkvBias, ch);
                    meta.QkvBias = qkvBias;
                    _layerOps.Add(Add(gQkv, qkvBias, ch));
                }
                AddMv(_layerOps, gate, gNorm, gZ, useQ8: true, reusePrism: CanReusePrismSingle(qkv, gate));
                _layerOps.Add(MvF32(alphaW, dim, nV, gNorm, gAlpha));
                _layerOps.Add(MvF32(betaW, dim, nV, gNorm, gBeta));
                _layerOps.Add(new Op { Name = "gdn_conv", K = _kConv, Set = _vk.MakeSet(_kConv, gQkv, convW, convState, gConvOut), Push = new uint[] { (uint)ch }, Gx = (uint)((ch + 255) / 256) });
                _layerOps.Add(new Op { Name = "gdn_l2", K = _kL2, Set = _vk.MakeSet(_kL2, gConvOut), Push = new uint[] { (uint)nK }, Gx = (uint)nK });
                _layerOps.Add(new Op { Name = "gdn_rec", K = _kRec, Set = _vk.MakeSet(_kRec, gConvOut, gAlpha, gBeta, dtBias, aW, recState, gY), Push = new uint[] { (uint)nK, (uint)nV }, Gx = (uint)nV });
                _layerOps.Add(Rms(gY, ssmNorm, gY, StateDim, nV));
                if (!_useSigmoidGdnGate && _kSwiQ8 != null && (inner & 31) == 0 && _gQ8Q != null && _gQ8D != null && NeedsNonPrismQ8Mv(outW))
                {
                    _layerOps.Add(new Op { Name = "swiglu_q8", K = _kSwiQ8, Set = _vk.MakeSet(_kSwiQ8, gZ, gY, _gQ8Q, _gQ8D), Push = new uint[] { (uint)inner }, Gx = (uint)(((inner >> 5) + 31) / 32) });
                }
                else
                {
                    _layerOps.Add(_useSigmoidGdnGate ? Sigmul(gZ, gY, gGated, inner) : Swiglu(gZ, gY, gGated, inner));
                    if (NeedsNonPrismQ8Mv(outW))
                        AddQuantQ8(_layerOps, gGated, inner);
                }
                AddMv(_layerOps, outW, gGated, gProj, useQ8: true);
                if (useHc) _layerOps.Add(HcWrite(gProj));
                else if (ffnNorm != null && canFuseResNormQ8) pendingProjResidual = true;
                else _layerOps.Add(Add(gX, gProj, dim));
            }
            else
            {
                var qW = UploadMat(L.QWeight, L.QType, dim, 2 * qDim, $"blk.{l}.attn_q.weight", $"blk.{l}.attn_qkv.weight");
                var kW = UploadMat(L.KWeight, L.KType, dim, kvDim, $"blk.{l}.attn_k.weight", $"blk.{l}.attn_qkv.weight");
                var vW = UploadMat(L.VWeight, L.VType, dim, kvDim, $"blk.{l}.attn_v.weight", $"blk.{l}.attn_qkv.weight");
                var oW = UploadMat(L.AttnOutWeight, L.AttnOutType, qDim, dim, $"blk.{l}.attn_output.weight");
                var qNorm = UploadF32(L.AttnQNormWeight, HeadDim);
                var kNorm = UploadF32(L.AttnKNormWeight, HeadDim);
                long kvElemBytes = _useFp16Kv ? 2L : 4L;
                var kCache = _vk.AllocDeviceOnly((long)nKv * _maxSeq * HeadDim * kvElemBytes);
                var vCache = _vk.AllocDeviceOnly((long)nKv * _maxSeq * HeadDim * kvElemBytes);

                meta.QW = qW; meta.KW = kW; meta.VW = vW; meta.OW = oW;
                meta.QNorm = qNorm; meta.KNorm = kNorm; meta.KCache = kCache; meta.VCache = vCache;

                if (!attnNormQuantized && (NeedsNonPrismQ8Mv(qW) || NeedsNonPrismQ8Mv(kW) || NeedsNonPrismQ8Mv(vW)))
                    AddQuantQ8(_layerOps, gNorm, dim);
                AddMv(_layerOps, qW, gNorm, gQFull, useQ8: true);
                AddMv(_layerOps, kW, gNorm, gK, useQ8: true, reusePrism: CanReusePrismSingle(qW, kW));
                Mat? prismPrevV = kW.PrismHadamard ? kW : qW;
                AddMv(_layerOps, vW, gNorm, gV, useQ8: true, reusePrism: CanReusePrismSingle(prismPrevV, vW));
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
                if (NeedsNonPrismQ8Mv(oW))
                    AddQuantQ8(_layerOps, gAttnOut, qDim);
                AddMv(_layerOps, oW, gAttnOut, gProj, useQ8: true);
                if (L.AttnOutBias != null)
                {
                    var oBias = UploadF32(L.AttnOutBias, dim);
                    meta.OBias = oBias;
                    _layerOps.Add(Add(gProj, oBias, dim));
                }
                if (useHc) _layerOps.Add(HcWrite(gProj));
                else if (ffnNorm != null && canFuseResNormQ8) pendingProjResidual = true;
                else _layerOps.Add(Add(gX, gProj, dim));
            }

            // ---- FFN ----
            bool ffnNormQuantized = false;
            if (pendingProjResidual)
            {
                _layerOps.Add(new Op { Name = "res_rmsnorm_q8", K = _kResRmsQ8!, Set = _vk.MakeSet(_kResRmsQ8!, gX, gProj, ffnNorm!, gNorm, _gQ8Q!, _gQ8D!), Push = new uint[] { (uint)dim, epsBits }, Gx = 1 });
                pendingProjResidual = false;
                ffnNormQuantized = true;
            }
            else if (useHc)
                AddHcReadOps(_layerOps, hcMats.FfnNorm, hcMats.FfnDown!, hcMats.FfnUp!, hcMats.FfnInject, gNorm);
            else if (ffnNorm != null && canFuseNormQ8)
            {
                _layerOps.Add(new Op { Name = "rmsnorm_q8", K = _kRmsQ8!, Set = _vk.MakeSet(_kRmsQ8!, gX, ffnNorm, gNorm, _gQ8Q!, _gQ8D!), Push = new uint[] { (uint)dim, epsBits }, Gx = 1 });
                ffnNormQuantized = true;
            }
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

                bool ffnNormQ8Ready = ffnNormQuantized;
                bool useSharedGuQ8 = CanUseQ8GuSwigluQ8(sgW, suW) && NeedsNonPrismQ8Mv(sdW);
                bool needSharedQ8In = useSharedGuQ8 || CanUseQ8Mv(sgW) || CanUseQ8Mv(suW);
                bool sharedGuDispatched = false;

                if (_enableVkSharedOverlap && !_tieredMoe)
                {
                    bool fusedGateUpPreview = L.FfnGateUpExpsWeight != null && L.FfnGateExpsWeight == null;
                    GgufType gExpsPreview = fusedGateUpPreview ? L.FfnGateUpExpsType : L.FfnGateExpsType;
                    GgufType uExpsPreview = fusedGateUpPreview ? L.FfnGateUpExpsType : L.FfnUpExpsType;
                    bool needRoutedQ8In = CanUseMoeQ8GuSwigluQ8Single(gExpsPreview, uExpsPreview, dim, F) ||
                                          CanUseMoeQ8GateUpSwigluSingle(gExpsPreview, uExpsPreview, dim) ||
                                          CanUseMoeQ8Single(gExpsPreview, dim) ||
                                          CanUseMoeQ8Single(uExpsPreview, dim);
                    if (!ffnNormQ8Ready && (needRoutedQ8In || needSharedQ8In))
                    {
                        AddQuantQ8(_layerOps, gNorm, dim);
                        ffnNormQ8Ready = true;
                    }

                    _layerOps.Add(MvF32(router, dim, E, gNorm, gRouterLogits));
                    if (useSharedGuQ8)
                    {
                        var kShGuQ8 = _kMvQ8GuSwigluQ8[QIdx(sgW.Type)]!;
                        _layerOps.Add(new Op
                        {
                            Name = $"mv_q8_gu_swiglu_q8_{sgW.Type} K{dim} N{sF}",
                            K = kShGuQ8,
                            Set = _vk.MakeSet(kShGuQ8, RequireBuf(sgW, nameof(sgW)), RequireBuf(suW, nameof(suW)), _gQ8Q!, _gQ8D!, _gActQ8Q!, _gActQ8D!),
                            Push = new uint[] { (uint)dim, (uint)sF },
                            Gx = (uint)(sF >> 5)
                        });
                    }
                    else
                    {
                        AddMv(_layerOps, sgW, gNorm, gSg, useQ8: true);
                        AddMv(_layerOps, suW, gNorm, gSu, useQ8: true, reusePrism: CanReusePrismSingle(sgW, suW));
                    }
                    sharedGuDispatched = true;
                }
                else
                {
                    _layerOps.Add(MvF32(router, dim, E, gNorm, gRouterLogits));
                }

                meta.MoeRoutedStart = _layerOps.Count;
                _layerOps.Add(new Op
                {
                    Name = "moe_topk", K = _kTopk, Set = _vk.MakeSet(_kTopk, gRouterLogits, gIdx, gTw),
                    Push = new uint[] { (uint)E, (uint)topK, w.NormTopK ? 1u : 0u }, Gx = 1
                });
                if (_tieredMoe)
                {
                    if (!ffnNormQ8Ready && _kQuantQ8_1 != null && _gQ8Q != null && _gQ8D != null && (dim & 31) == 0)
                    {
                        AddQuantQ8(_layerOps, gNorm, dim);
                        ffnNormQ8Ready = true;
                    }
                    _layerOps.Add(new Op { Name = "moe_host_cpu", TieredMoeLayer = l });
                }
                else
                {
                    bool fusedGateUp = L.FfnGateUpExpsWeight != null && L.FfnGateExpsWeight == null;
                    GgufType gateExpsT = fusedGateUp ? L.FfnGateUpExpsType : L.FfnGateExpsType;
                    GgufType upExpsT = fusedGateUp ? L.FfnGateUpExpsType : L.FfnUpExpsType;
                    long gateSlice = (long)F * GgufTypes.GetRowBytes(gateExpsT, dim);
                    long upSlice = (long)F * GgufTypes.GetRowBytes(upExpsT, dim);
                    long downSlice = (long)dim * GgufTypes.GetRowBytes(L.FfnDownExpsType, F);
                    Mat gateE, upE;
                    if (fusedGateUp)
                    {
                        byte[] gateSplit = new byte[(long)E * gateSlice];
                        byte[] upSplit = new byte[(long)E * upSlice];
                        long fusedStride = gateSlice + upSlice;
                        fixed (byte* pG = gateSplit, pU = upSplit)
                        {
                            for (int ei = 0; ei < E; ei++)
                            {
                                byte* src = L.FfnGateUpExpsWeight + (long)ei * fusedStride;
                                Buffer.MemoryCopy(src, pG + (long)ei * gateSlice, gateSlice, gateSlice);
                                Buffer.MemoryCopy(src + gateSlice, pU + (long)ei * upSlice, upSlice, upSlice);
                            }
                            gateE = UploadMat(pG, gateExpsT, dim, E * F);
                            upE = UploadMat(pU, upExpsT, dim, E * F);
                        }
                    }
                    else
                    {
                        gateE = UploadMat(L.FfnGateExpsWeight, L.FfnGateExpsType, dim, E * F);
                        upE = UploadMat(L.FfnUpExpsWeight, L.FfnUpExpsType, dim, E * F);
                    }
                    var downE = UploadMat(L.FfnDownExpsWeight, L.FfnDownExpsType, F, E * dim);
                    meta.MoeGateExps = gateE;
                    meta.MoeUpExps = upE;
                    meta.MoeDownExps = downE;
                    meta.MoeGateSlice = gateSlice;
                    meta.MoeUpSlice = upSlice;
                    meta.MoeDownSlice = downSlice;
                    bool useMoeQ8In = CanUseMoeQ8GuSwigluQ8Single(gateExpsT, upExpsT, dim, F) ||
                                      CanUseMoeQ8GateUpSwigluSingle(gateExpsT, upExpsT, dim) ||
                                      CanUseMoeQ8Single(gateExpsT, dim) ||
                                      CanUseMoeQ8Single(upExpsT, dim);
                    if (!ffnNormQ8Ready && useMoeQ8In)
                    {
                        AddQuantQ8(_layerOps, gNorm, dim);
                        ffnNormQ8Ready = true;
                    }

                    bool moeActQuantized = false;
                    var fusedGuQ8K = CanUseMoeQ8GuSwigluQ8Single(gateExpsT, upExpsT, dim, F) && CanUseMoeQ8Single(downE.Type, F)
                        ? (_kMoeQ8GateUpSwigluQ8[QIdx(gateExpsT)] ?? _kMoeQ8GuSwigluQ8[QIdx(gateExpsT)])
                        : null;
                    var fusedQ8GuK = CanUseMoeQ8GateUpSwigluSingle(gateExpsT, upExpsT, dim)
                        ? _kMoeQ8GateUpSwiglu[QIdx(gateExpsT)]
                        : null;
                    var fusedGuK = (gateExpsT == upExpsT) ? _kMoeGateUpSwiglu[QIdx(gateExpsT)] : null;
                    if (fusedGuQ8K != null && gateE.Buf != null && upE.Buf != null && _gMoeQ8Q != null && _gMoeQ8D != null)
                    {
                        _layerOps.Add(new Op
                        {
                            Name = $"moe_q8_gu_swiglu_q8_{gateExpsT} K{dim} N{F}",
                            K = fusedGuQ8K,
                            Set = _vk.MakeSet(fusedGuQ8K, gateE.Buf, upE.Buf, _gQ8Q!, _gQ8D!, _gMoeQ8Q, _gMoeQ8D, gIdx),
                            Push = new uint[] { (uint)dim, (uint)F, (uint)gateSlice },
                            Gx = (uint)(F >> 5),
                            Gy = (uint)topK
                        });
                        moeActQuantized = true;
                    }
                    else if (fusedQ8GuK != null && gateE.Buf != null && upE.Buf != null)
                    {
                        int rowGroups = (F + 3) / 4;
                        _layerOps.Add(new Op
                        {
                            Name = $"moe_q8_gate_up_swiglu_{gateExpsT} K{dim} N{F}",
                            K = fusedQ8GuK,
                            Set = _vk.MakeSet(fusedQ8GuK, gateE.Buf, upE.Buf, _gQ8Q!, _gQ8D!, gAct, gIdx),
                            Push = new uint[] { (uint)dim, (uint)F, (uint)gateSlice },
                            Gx = (uint)rowGroups,
                            Gy = (uint)topK
                        });
                    }
                    else if (fusedGuK != null && gateE.Buf != null && upE.Buf != null)
                    {
                        int rowGroups = (F + 3) / 4;
                        _layerOps.Add(new Op
                        {
                            Name = $"moe_gate_up_swiglu_{gateExpsT} K{dim} N{F}",
                            K = fusedGuK,
                            Set = _vk.MakeSet(fusedGuK, gateE.Buf, upE.Buf, gNorm, gAct, gIdx),
                            Push = new uint[] { (uint)dim, (uint)F, (uint)gateSlice },
                            Gx = (uint)rowGroups,
                            Gy = (uint)topK
                        });
                    }
                    else
                    {
                        _layerOps.Add(MvMoe(gateE, dim, F, gateSlice, 0, gNorm, gGateOut, gIdx, topK, useQ8: true));
                        _layerOps.Add(MvMoe(upE, dim, F, upSlice, 0, gNorm, gUpOut, gIdx, topK, useQ8: true));
                        _layerOps.Add(Swiglu(gGateOut, gUpOut, gAct, topK * F));
                    }
                    if (CanUseMoeQ8Single(downE.Type, F))
                    {
                        var moeActQ8Q = _gMoeQ8Q ?? _gQ8Q!;
                        var moeActQ8D = _gMoeQ8D ?? _gQ8D!;
                        if (!moeActQuantized)
                        {
                            _layerOps.Add(new Op
                            {
                                Name = $"quant_q8_1_moe K{F} T{topK}",
                                K = _kQuantQ8_1!,
                                Set = _vk.MakeSet(_kQuantQ8_1!, gAct, moeActQ8Q, moeActQ8D),
                                Push = new uint[] { (uint)F, (uint)topK },
                                Gx = (uint)(((topK * (F >> 5)) + 31) / 32)
                            });
                        }
                        _layerOps.Add(MvMoe(downE, F, dim, downSlice, F, gAct, gDownOut, gIdx, topK, useQ8: true, q8Q: moeActQ8Q, q8D: moeActQ8D));
                    }
                    else
                    {
                        _layerOps.Add(MvMoe(downE, F, dim, downSlice, F, gAct, gDownOut, gIdx, topK));
                    }
                }
                meta.MoeRoutedCount = _layerOps.Count - meta.MoeRoutedStart;
                if (!sharedGuDispatched && !ffnNormQ8Ready && needSharedQ8In)
                    AddQuantQ8(_layerOps, gNorm, dim);
                if (useSharedGuQ8)
                {
                    if (!sharedGuDispatched)
                    {
                        var kShGuQ8 = _kMvQ8GuSwigluQ8[QIdx(sgW.Type)]!;
                        _layerOps.Add(new Op
                        {
                            Name = $"mv_q8_gu_swiglu_q8_{sgW.Type} K{dim} N{sF}",
                            K = kShGuQ8,
                            Set = _vk.MakeSet(kShGuQ8, RequireBuf(sgW, nameof(sgW)), RequireBuf(suW, nameof(suW)), _gQ8Q!, _gQ8D!, _gActQ8Q!, _gActQ8D!),
                            Push = new uint[] { (uint)dim, (uint)sF },
                            Gx = (uint)(sF >> 5)
                        });
                    }
                    _layerOps.Add(Mv(sdW, gSAct, gSd, useQ8: true, q8Q: _gActQ8Q, q8D: _gActQ8D));
                }
                else
                {
                    if (!sharedGuDispatched)
                    {
                        AddMv(_layerOps, sgW, gNorm, gSg, useQ8: true);
                        AddMv(_layerOps, suW, gNorm, gSu, useQ8: true, reusePrism: CanReusePrismSingle(sgW, suW));
                    }
                    if (_kSwiQ8 != null && (sF & 31) == 0 && _gActQ8Q != null && _gActQ8D != null && NeedsNonPrismQ8Mv(sdW))
                    {
                        _layerOps.Add(new Op { Name = "swiglu_q8", K = _kSwiQ8, Set = _vk.MakeSet(_kSwiQ8, gSg, gSu, _gActQ8Q, _gActQ8D), Push = new uint[] { (uint)sF }, Gx = (uint)(((sF >> 5) + 31) / 32) });
                        _layerOps.Add(Mv(sdW, gSAct, gSd, useQ8: true, q8Q: _gActQ8Q, q8D: _gActQ8D));
                    }
                    else
                    {
                        _layerOps.Add(Swiglu(gSg, gSu, gSAct, sF));
                        if (NeedsNonPrismQ8Mv(sdW))
                            AddQuantQ8(_layerOps, gSAct, sF);
                        AddMv(_layerOps, sdW, gSAct, gSd, useQ8: true);
                    }
                }
                uint combGx = hasShGate ? 1u : (uint)((dim + 255) / 256);
                if (useHc)
                {
                    _layerOps.Add(Copy(_gZeroDim!, gProj, dim));
                    var combProj = new Op
                    {
                        Name = "moe_combine", K = _kComb, Set = _vk.MakeSet(_kComb, gProj, gNorm, shGate, gDownOut, gTw, gSd),
                        Push = new uint[] { (uint)dim, (uint)topK, hasShGate ? 1u : 0u }, Gx = combGx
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
                        Push = new uint[] { (uint)dim, (uint)topK, hasShGate ? 1u : 0u }, Gx = combGx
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
                    var gW = UploadMat(L.FfnUpWeight, L.FfnUpType, dim, ffn, $"blk.{l}.ffn_up.weight");
                    var uW = UploadMat(L.FfnUpWeight + (long)ffn * rowBytes, L.FfnUpType, dim, ffn, $"blk.{l}.ffn_up.weight");
                    var dW = UploadMat(L.FfnDownWeight, L.FfnDownType, ffn, dim, $"blk.{l}.ffn_down.weight");
                    meta.GW = gW; meta.UW = uW; meta.DW = dW;
                    if (L.FfnUpBias == null && CanUseQ8GuSwigluQ8(gW, uW) && NeedsNonPrismQ8Mv(dW))
                    {
                        if (!ffnNormQuantized)
                            AddQuantQ8(_layerOps, gNorm, dim);
                        var kGuQ8 = _kMvQ8GuSwigluQ8[QIdx(gW.Type)]!;
                        _layerOps.Add(new Op
                        {
                            Name = $"mv_q8_gu_swiglu_q8_{gW.Type} K{dim} N{ffn}",
                            K = kGuQ8,
                            Set = _vk.MakeSet(kGuQ8, RequireBuf(gW, nameof(gW)), RequireBuf(uW, nameof(uW)), _gQ8Q!, _gQ8D!, _gActQ8Q!, _gActQ8D!),
                            Push = new uint[] { (uint)dim, (uint)ffn },
                            Gx = (uint)(ffn >> 5)
                        });
                        AddMv(_layerOps, dW, gAct, gProj, useQ8: true, q8Q: _gActQ8Q, q8D: _gActQ8D);
                    }
                    else
                    {
                        if (!ffnNormQuantized && (NeedsNonPrismQ8Mv(gW) || NeedsNonPrismQ8Mv(uW)))
                            AddQuantQ8(_layerOps, gNorm, dim);
                        AddMv(_layerOps, gW, gNorm, gGateOut, useQ8: true);
                        AddMv(_layerOps, uW, gNorm, gUpOut, useQ8: true, reusePrism: CanReusePrismSingle(gW, uW));
                        if (L.FfnUpBias != null)
                        {
                            var gBias = UploadF32(L.FfnUpBias, ffn);
                            _layerOps.Add(Add(gGateOut, gBias, ffn));
                            var uBias = UploadF32(L.FfnUpBias + ffn, ffn);
                            _layerOps.Add(Add(gUpOut, uBias, ffn));
                            meta.GBias = gBias; meta.UBias = uBias;
                        }
                        if (L.FfnUpBias == null && _kSwiQ8 != null && (ffn & 31) == 0 && _gActQ8Q != null && _gActQ8D != null && NeedsNonPrismQ8Mv(dW))
                        {
                            _layerOps.Add(new Op { Name = "swiglu_q8", K = _kSwiQ8, Set = _vk.MakeSet(_kSwiQ8, gGateOut, gUpOut, _gActQ8Q, _gActQ8D), Push = new uint[] { (uint)ffn }, Gx = (uint)(((ffn >> 5) + 31) / 32) });
                            AddMv(_layerOps, dW, gAct, gProj, useQ8: true, q8Q: _gActQ8Q, q8D: _gActQ8D);
                        }
                        else
                        {
                            _layerOps.Add(Swiglu(gGateOut, gUpOut, gAct, ffn));
                            if (NeedsNonPrismQ8Mv(dW))
                                AddQuantQ8(_layerOps, gAct, ffn);
                            AddMv(_layerOps, dW, gAct, gProj, useQ8: true);
                        }
                    }
                    if (useHc) _layerOps.Add(HcWrite(gProj));
                    else if (canFuseResNormQ8 && nextCanResNormQ8) pendingProjResidual = true;
                    else _layerOps.Add(Add(gX, gProj, dim));
                }
                else
                {
                    var gW = UploadMat(L.FfnGateWeight, L.FfnGateType, dim, ffn, $"blk.{l}.ffn_gate.weight");
                    var uW = UploadMat(L.FfnUpWeight, L.FfnUpType, dim, ffn, $"blk.{l}.ffn_up.weight");
                    var dW = UploadMat(L.FfnDownWeight, L.FfnDownType, ffn, dim, $"blk.{l}.ffn_down.weight");
                    meta.GW = gW; meta.UW = uW; meta.DW = dW;
                    if (L.FfnUpBias == null && CanUseQ8GuSwigluQ8(gW, uW) && NeedsNonPrismQ8Mv(dW))
                    {
                        if (!ffnNormQuantized)
                            AddQuantQ8(_layerOps, gNorm, dim);
                        var kGuQ8 = _kMvQ8GuSwigluQ8[QIdx(gW.Type)]!;
                        _layerOps.Add(new Op
                        {
                            Name = $"mv_q8_gu_swiglu_q8_{gW.Type} K{dim} N{ffn}",
                            K = kGuQ8,
                            Set = _vk.MakeSet(kGuQ8, RequireBuf(gW, nameof(gW)), RequireBuf(uW, nameof(uW)), _gQ8Q!, _gQ8D!, _gActQ8Q!, _gActQ8D!),
                            Push = new uint[] { (uint)dim, (uint)ffn },
                            Gx = (uint)(ffn >> 5)
                        });
                        AddMv(_layerOps, dW, gAct, gProj, useQ8: true, q8Q: _gActQ8Q, q8D: _gActQ8D);
                    }
                    else
                    {
                        if (!ffnNormQuantized && (NeedsNonPrismQ8Mv(gW) || NeedsNonPrismQ8Mv(uW)))
                            AddQuantQ8(_layerOps, gNorm, dim);
                        AddMv(_layerOps, gW, gNorm, gGateOut, useQ8: true);
                        AddMv(_layerOps, uW, gNorm, gUpOut, useQ8: true, reusePrism: CanReusePrismSingle(gW, uW));
                        if (L.FfnUpBias != null)
                        {
                            var gBias = UploadF32(L.FfnUpBias, ffn);
                            _layerOps.Add(Add(gGateOut, gBias, ffn));
                            var uBias = UploadF32(L.FfnUpBias + ffn, ffn);
                            _layerOps.Add(Add(gUpOut, uBias, ffn));
                            meta.GBias = gBias; meta.UBias = uBias;
                        }
                        if (L.FfnUpBias == null && _kSwiQ8 != null && (ffn & 31) == 0 && _gActQ8Q != null && _gActQ8D != null && NeedsNonPrismQ8Mv(dW))
                        {
                            _layerOps.Add(new Op { Name = "swiglu_q8", K = _kSwiQ8, Set = _vk.MakeSet(_kSwiQ8, gGateOut, gUpOut, _gActQ8Q, _gActQ8D), Push = new uint[] { (uint)ffn }, Gx = (uint)(((ffn >> 5) + 31) / 32) });
                            AddMv(_layerOps, dW, gAct, gProj, useQ8: true, q8Q: _gActQ8Q, q8D: _gActQ8D);
                        }
                        else
                        {
                            _layerOps.Add(Swiglu(gGateOut, gUpOut, gAct, ffn));
                            if (NeedsNonPrismQ8Mv(dW))
                                AddQuantQ8(_layerOps, gAct, ffn);
                            AddMv(_layerOps, dW, gAct, gProj, useQ8: true);
                        }
                    }
                    if (useHc) _layerOps.Add(HcWrite(gProj));
                    else if (canFuseResNormQ8 && nextCanResNormQ8) pendingProjResidual = true;
                    else _layerOps.Add(Add(gX, gProj, dim));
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
                AddHcReadOps(_finalHeadPrepOps, outHcNorm, outHcDown, outHcUp, null, gX);
            }
            else
            {
                _finalHeadPrepOps.Add(Copy(_gHcR!, gX, dim));
            }
        }
        _outNorm = outNorm;
        _outMat = outMat;
        bool outNormQuantized = false;
        if (pendingProjResidual)
        {
            _finalHeadPrepOps.Add(new Op { Name = "res_rmsnorm_q8", K = _kResRmsQ8!, Set = _vk.MakeSet(_kResRmsQ8!, gX, gProj, outNorm!, gNorm, _gQ8Q!, _gQ8D!), Push = new uint[] { (uint)dim, epsBits }, Gx = 1 });
            outNormQuantized = true;
        }
        else if (outNorm != null && canFuseNormQ8)
        {
            _finalHeadPrepOps.Add(new Op { Name = "rmsnorm_q8", K = _kRmsQ8!, Set = _vk.MakeSet(_kRmsQ8!, gX, outNorm, gNorm, _gQ8Q!, _gQ8D!), Push = new uint[] { (uint)dim, epsBits }, Gx = 1 });
            outNormQuantized = true;
        }
        else if (outNorm != null)
        {
            _finalHeadPrepOps.Add(Rms(gX, outNorm, gNorm, dim, 1));
        }
        else
        {
            _finalHeadPrepOps.Add(Copy(gX, gNorm, dim));
        }
        if (!outNormQuantized && NeedsNonPrismQ8Mv(outMat))
            AddQuantQ8(_finalHeadPrepOps, gNorm, dim);
        AddMv(_finalLmHeadOps, outMat, gNorm, _gLogits, useQ8: true);
        if (outMat.PrismHadamard && _finalLmHeadOps.Count > 1)
        {
            for (int i = 0; i < _finalLmHeadOps.Count - 1; i++)
                _finalHeadPrepOps.Add(_finalLmHeadOps[i]);
            _finalLmHeadOps.RemoveRange(0, _finalLmHeadOps.Count - 1);
        }
        _finalOps.AddRange(_finalHeadPrepOps);
        _finalOps.AddRange(_finalLmHeadOps);

        if (_enableVkLmHeadExtrema &&
            _kLmHeadExtremaS2 != null &&
            outMat.Trellis == null &&
            outMat.Banded == null &&
            CanUseQ8Mv(outMat) &&
            _kLmHeadExtremaS1[QIdx(outMat.Type)] is { } kExtremaS1)
        {
            int nChunks = (_vocab + 63) / 64;
            _gLmExtremaVals = _vk.AllocDeviceOnly(nChunks * 4L);
            _gLmExtremaIds = _vk.AllocDeviceOnly(nChunks * 4L);
            _gLmExtremaResult = _vk.Alloc(8L);
            var xQBuf = outMat.PrismHadamard ? _gPrismQ8Q! : _gQ8Q!;
            var xDBuf = outMat.PrismHadamard ? _gPrismQ8D! : _gQ8D!;
            _lmHeadExtremaS1Set = _vk.MakeSet(kExtremaS1, RequireBuf(outMat, nameof(outMat)), xQBuf, xDBuf, _gLmExtremaVals, _gLmExtremaIds);
            _lmHeadExtremaS2Set = _vk.MakeSet(_kLmHeadExtremaS2, _gLmExtremaVals, _gLmExtremaIds, _gLmExtremaResult);
            _extremaRepScratch = new int[4096];
            _canUseLmHeadExtrema = true;
        }

        // ---- embedding (allocated last: only one row is read per token; see the allocation-order note above) ----
        if (GgufTypes.IsTrellis(w.EmbdType) || _useInversePrismEmb)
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
        InitTieredMoeResources();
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
            ulong perExp = (ulong)TieredMoEMissSplitter.EstimateExpertByteSize(lw, dim, F);
            total += (ulong)E * perExp;
        }
        return total;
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

    private static bool IsStaticSingleOp(Op op)
        => op.Patch == Patch.None && op.TieredMoeLayer < 0 && op.PleLayer < 0 && op.QsaLayer < 0 && op.K != null;

    private StepSegment[] CompileOpSegments(List<Op> ops)
    {
        if (ops.Count == 0) return Array.Empty<StepSegment>();
        var segs = new List<StepSegment>();
        int i = 0;
        while (i < ops.Count)
        {
            if (IsStaticSingleOp(ops[i]))
            {
                int start = i;
                while (i < ops.Count && IsStaticSingleOp(ops[i])) i++;
                int len = i - start;
                if (len >= 2)
                {
                    IntPtr secCb = _vk.CreateSecondaryCommandBuffer();
                    _vk.BeginSecondary(secCb);
                    for (int j = start; j < i; j++)
                    {
                        var o = ops[j];
                        _vk.Dispatch(o.K, o.Set, o.Push, o.Gx, o.Gy);
                    }
                    _vk.EndSecondary();
                    segs.Add(new StepSegment(secCb));
                }
                else
                {
                    segs.Add(new StepSegment(ops[start]));
                }
            }
            else
            {
                segs.Add(new StepSegment(ops[i]));
                i++;
            }
        }
        return segs.ToArray();
    }

    private void EnsureSingleSegmentsCompiled()
    {
        if (_singleSegmentsCompiled || !_enableVkPreRecord) return;
        _singleSegmentsCompiled = true;
        _compiledEmbedSegments = CompileOpSegments(_embedOps);
        _compiledLayerSegments = CompileOpSegments(_layerOps);
        _compiledFinalSegments = CompileOpSegments(_finalOps);
        _compiledFinalHeadPrepSegments = CompileOpSegments(_finalHeadPrepOps);
        _compiledFinalLmHeadSegments = CompileOpSegments(_finalLmHeadOps);
    }

    private void RunSegments(StepSegment[]? segs, List<Op> fallbackOps, int token, int pos)
    {
        if (segs == null)
        {
            Run(fallbackOps, token, pos);
            return;
        }
        for (int i = 0; i < segs.Length; i++)
        {
            ref readonly var seg = ref segs[i];
            if (seg.SecondaryCb != IntPtr.Zero)
            {
                _vk.ExecuteSecondary(seg.SecondaryCb);
            }
            else
            {
                var op = seg.SingleOp!;
                switch (op.Patch)
                {
                    case Patch.Pos: op.Push[0] = (uint)pos; break;
                    case Patch.KvLen: op.Push[0] = (uint)(pos + 1); break;
                    case Patch.Token: op.Push[1] = (uint)token; break;
                }
                DispatchOp(op, pos);
            }
        }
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
                if (_useInversePrismEmb)
                    PrismHadamardConfig.ApplyInverseEmbedding(new Span<float>(dst, _dim), _w.PrismHadamard!);
                _gX.UploadFrom(dst, (long)_dim * 4);
            }
        }

        BeginPleForToken(token);
        PreparePleGpuEmbeddingForToken();
        EnsureSingleSegmentsCompiled();
        _pendingQsaDecodeSlots.Clear();
        _vk.Begin();
        if (_pendingTreeWyCommitSteps > 0)
        {
            RecordTreeWyCommit(_pendingTreeWyCommitSteps);
            _pendingTreeWyCommitSteps = 0;
            _lastVerifyUsedTreeWy = false;
        }
        if (_embedOps.Count > 0) RunSegments(_compiledEmbedSegments, _embedOps, token, pos);
        RunSegments(_compiledLayerSegments, _layerOps, token, pos);
        RecordGpuHiddenHistorySingle(pos);
        if (computeLogits)
        {
            RunSegments(_compiledFinalSegments, _finalOps, token, pos);
            _logitsBufferStale = false;
        }
        else
        {
            _logitsBufferStale = false;
        }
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

    private void EnsureMaterializedLogits()
    {
        if (!_logitsBufferStale) return;
        EnsureSingleSegmentsCompiled();
        _vk.Begin();
        RunSegments(_compiledFinalLmHeadSegments, _finalLmHeadOps, 0, 0);
        _vk.SubmitAndWait();
        _logitsBufferStale = false;
    }

    public int SampleDeviceToken(SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        EnsureMaterializedLogits();
        _deviceSampler ??= new VulkanDeviceSampler(_vk);
        return _deviceSampler.SampleToken(_gLogits, _vocab, options, recentTokens, fallbackSampler);
    }

    public int ForwardAndSampleDevice(int token, int pos, SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)pos >= (uint)_maxSeq) throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position exceeds MaxSeqLen ({_maxSeq}).");
        if ((uint)token >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(token), token, "Token id outside vocabulary.");
        _mtpFusedGreedyReady = false;

        bool isGreedy = options.Temperature <= Sampler.GreedyTemperatureThreshold || options.TopK == 1;
        bool useExtrema = false;
        if (isGreedy && _canUseLmHeadExtrema)
        {
            Sampler.ValidateOptions(options);
            Sampler.PrepareRepetitionPenaltyWindow(options, recentTokens, _vocab, out float effectivePenalty, _extremaRepScratch!, out int repCount);
            useExtrema = effectivePenalty == 1.0f || repCount == 0;
        }

        if (!useExtrema)
        {
            _deviceSampler ??= new VulkanDeviceSampler(_vk);
            _deviceSampler.PrepareSampleHostBuffers(_vocab, options, recentTokens, out isGreedy);
        }

        if (_hostTrellisEmb != null)
        {
            fixed (float* dst = _hostTrellisEmb)
            {
                QuantKernels.ExtractEmbedding(_w.EmbdType, _w.EmbdWeight, token, dst, _dim);
                if (_useInversePrismEmb)
                    PrismHadamardConfig.ApplyInverseEmbedding(new Span<float>(dst, _dim), _w.PrismHadamard!);
                _gX.UploadFrom(dst, (long)_dim * 4);
            }
        }

        BeginPleForToken(token);
        PreparePleGpuEmbeddingForToken();
        EnsureSingleSegmentsCompiled();
        _pendingQsaDecodeSlots.Clear();
        _vk.Begin();
        if (_pendingTreeWyCommitSteps > 0)
        {
            RecordTreeWyCommit(_pendingTreeWyCommitSteps);
            _pendingTreeWyCommitSteps = 0;
            _lastVerifyUsedTreeWy = false;
        }
        if (_embedOps.Count > 0) RunSegments(_compiledEmbedSegments, _embedOps, token, pos);
        RunSegments(_compiledLayerSegments, _layerOps, token, pos);
        RecordGpuHiddenHistorySingle(pos);
        if (useExtrema)
        {
            if (_finalHeadPrepOps.Count > 0) RunSegments(_compiledFinalHeadPrepSegments, _finalHeadPrepOps, token, pos);
            uint nChunks = (uint)((_vocab + 63) / 64);
            _vk.Dispatch(_kLmHeadExtremaS1[QIdx(_outMat!.Type)]!, _lmHeadExtremaS1Set, new uint[] { (uint)_outMat.K, (uint)_vocab, nChunks }, nChunks);
            _vk.Dispatch(_kLmHeadExtremaS2!, _lmHeadExtremaS2Set, new uint[] { nChunks, 0u }, 1u);
            _logitsBufferStale = true;
        }
        else
        {
            if (_finalOps.Count > 0) RunSegments(_compiledFinalSegments, _finalOps, token, pos);
            _deviceSampler!.EnqueueSampleDispatches(_gLogits, _vocab, options, isGreedy);
            _logitsBufferStale = false;
        }
        _vk.SubmitAndWait();
        FlushDeferredQsaKeys();
        EndPleForToken(token);

        if (_historyEnabled)
        {
            fixed (float* pHid = _lastHidden) _vk.DownloadDeviceBuffer(_gX, pHid, (long)_dim * 4);
            _lastHiddenDirty = false;
            if (_hiddenHistory != null && _historyValid != null)
            {
                _lastHidden.AsSpan().CopyTo(_hiddenHistory.AsSpan(pos * _dim, _dim));
                _historyValid[pos] = true;
            }
        }
        else
        {
            _lastHiddenDirty = true;
        }

        if (useExtrema)
        {
            uint* res = stackalloc uint[2];
            _gLmExtremaResult!.DownloadTo(res, 8L);
            return (int)res[0];
        }
        return _deviceSampler!.ReadSampleResult(_gLogits, _vocab, options, fallbackSampler, isGreedy);
    }

    public void CopyDeviceLogitsToHost(Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length < _vocab)
            throw new ArgumentException($"Destination length {destination.Length} < VocabSize ({_vocab}).", nameof(destination));
        EnsureMaterializedLogits();
        fixed (float* p = destination) _vk.DownloadDeviceBuffer(_gLogits, p, (long)_vocab * 4);
    }

}
