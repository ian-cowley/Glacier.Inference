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
    private void DispatchQmm(Mat m, IntPtr set, int b)
    {
        int qi = QIdx(m.Type);
        if (b >= 16 && CanUseQ8Wmma(m))
        {
            if (b <= 64 && _kMmCmQ8_64[qi] != null && _qmmCmQ8_64Sets.TryGetValue(set, out IntPtr q8Set64))
            {
                _vk.Dispatch(_kMmCmQ8_64[qi]!, q8Set64, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                    (uint)((b + 63) / 64), (uint)((m.N + 127) / 128), 1u);
                return;
            }
            if (_kMmCmQ8_128[qi] != null && _qmmCmQ8_128Sets.TryGetValue(set, out IntPtr q8Set128))
            {
                _vk.Dispatch(_kMmCmQ8_128[qi]!, q8Set128, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                    (uint)((b + 127) / 128), (uint)((m.N + 127) / 128), 1u);
                return;
            }
        }
        if (b >= 16 && CanUseQ8Dp4a(m))
        {
            if (b >= 128 && _enableVkDp4a128 && _kMmDp4a_128[qi] != null && _qmmDp4a_128Sets.TryGetValue(set, out IntPtr dp4aSet128))
            {
                _vk.Dispatch(_kMmDp4a_128[qi]!, dp4aSet128, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                    (uint)((b + 127) / 128), (uint)((m.N + 63) / 64), 1u);
                return;
            }
            if (m.N >= _dp4a64x128MinN && _kMmDp4a_64x128[qi] != null && _qmmDp4a_64x128Sets.TryGetValue(set, out IntPtr dp4aSet64x128))
            {
                _vk.Dispatch(_kMmDp4a_64x128[qi]!, dp4aSet64x128, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                    (uint)((b + 63) / 64), (uint)((m.N + 127) / 128), 1u);
                return;
            }
            if (_kMmDp4a_64[qi] != null && _qmmDp4a_64Sets.TryGetValue(set, out IntPtr dp4aSet64))
            {
                _vk.Dispatch(_kMmDp4a_64[qi]!, dp4aSet64, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                    (uint)((b + 63) / 64), (uint)((m.N + 63) / 64), 1u);
                return;
            }
        }
        int kAlignMask = _kMmCmIsI8[qi] ? 63 : 31;
        if (b >= 16 && (m.K & kAlignMask) == 0 && _kMmCm[qi] != null && _qmmCmSets.TryGetValue(set, out IntPtr cmSet))
        {
            uint gxCm = (uint)((b + 63) / 64);
            uint gyCm = (uint)((m.N + 63) / 64);
            _vk.Dispatch(_kMmCm[qi]!, cmSet, new uint[] { (uint)m.K, (uint)m.N, (uint)b }, gxCm, gyCm, 1u);
            return;
        }
        if (b >= 2 && b <= 5 && CanUseQ8B5(m) && _qmmB5Q8Sets.TryGetValue(set, out IntPtr b5Q8Set))
        {
            int rB5 = VulkanRunnerBase.SelectAdaptiveRows(m.N, 4, _vkMvWgTarget, _enableVkMvAdapt);
            if (rB5 == 1 && _kMmB5Q8Y1[qi] != null && _qmmB5Q8Y1Sets.TryGetValue(set, out IntPtr b5Y1Set))
            {
                int g1 = m.N;
                _vk.Dispatch(_kMmB5Q8Y1[qi]!, b5Y1Set, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                    (uint)Math.Min(g1, 32768), 1u, (uint)((g1 + 32767) / 32768));
                return;
            }
            if (rB5 <= 2 && _kMmB5Q8Y2[qi] != null && _qmmB5Q8Y2Sets.TryGetValue(set, out IntPtr b5Y2Set))
            {
                int g2 = (m.N + 1) / 2;
                _vk.Dispatch(_kMmB5Q8Y2[qi]!, b5Y2Set, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                    (uint)Math.Min(g2, 32768), 1u, (uint)((g2 + 32767) / 32768));
                return;
            }
            int g = (m.N + 3) / 4;
            _vk.Dispatch(_kMmB5Q8[qi]!, b5Q8Set, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                (uint)Math.Min(g, 32768), 1u, (uint)((g + 32767) / 32768));
            return;
        }
        if (b >= 2 && b <= 5 && _kMmB4[qi] != null && _qmmB4Sets.TryGetValue(set, out IntPtr b4Set))
        {
            int g = (m.N + 3) / 4;
            _vk.Dispatch(_kMmB4[qi]!, b4Set, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                (uint)Math.Min(g, 32768), 1u, (uint)((g + 32767) / 32768));
            return;
        }
        int rQmm = VulkanRunnerBase.SelectAdaptiveRows(m.N, 4, _vkMvWgTarget, _enableVkMvAdapt);
        if (rQmm == 1 && _kMmR1[qi] != null && _qmmR1Sets.TryGetValue(set, out IntPtr r1Set))
        {
            _vk.Dispatch(_kMmR1[qi]!, r1Set, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                (uint)Math.Min(m.N, 32768), (uint)((b + 7) / 8), (uint)((m.N + 32767) / 32768));
            return;
        }
        if (rQmm <= 2 && _kMmR2[qi] != null && _qmmR2Sets.TryGetValue(set, out IntPtr r2Set))
        {
            int g2 = (m.N + 1) / 2;
            _vk.Dispatch(_kMmR2[qi]!, r2Set, new uint[] { (uint)m.K, (uint)m.N, (uint)b },
                (uint)Math.Min(g2, 32768), (uint)((b + 7) / 8), (uint)((g2 + 32767) / 32768));
            return;
        }
        var kern = _kMm[qi];
        int groups = (m.N + 3) / 4;
        uint gx = (uint)Math.Min(groups, 32768);
        uint gy = (uint)((b + 7) / 8);
        uint gz = (uint)((groups + 32767) / 32768);
        _vk.Dispatch(kern, set, new uint[] { (uint)m.K, (uint)m.N, (uint)b }, gx, gy, gz);
    }

    private TrellisBatchSets MakeBatchTrellisSets(
        TrellisGpuMat tm,
        VulkanCompute.GBuf x,
        VulkanCompute.GBuf y,
        VulkanCompute.GBuf xRot,
        VulkanCompute.GBuf yRot,
        VulkanCompute.GBuf yScaled)
    {
        var kPre = (tm.ColsKind == 1 && tm.ColsBlock == 128 && _kTrlPre128 != null) ? _kTrlPre128 : _kTrlPre!;
        var kPost = (tm.RowsKind == 1 && tm.RowsBlock == 128 && _kTrlPost128 != null) ? _kTrlPost128 : _kTrlPost!;
        var yTarget = tm.HasPout ? yScaled : y;
        return new TrellisBatchSets
        {
            Mat = tm,
            Pre = _vk.MakeSet(kPre, x, tm.Pre, tm.Pin ?? _gTrlDummyIdx!, xRot, tm.S16),
            Gemm = _vk.MakeSet(_kTrlGemm!, tm.CodeWords, xRot, yRot),
            GemmCm = _kTrlGemmCm != null ? _vk.MakeSet(_kTrlGemmCm, tm.CodeWords, xRot, yRot) : IntPtr.Zero,
            Post = _vk.MakeSet(kPost, yRot, tm.Post, yTarget),
            Pout = tm.HasPout ? _vk.MakeSet(_kTrlGather!, yScaled, tm.Pout!, y) : IntPtr.Zero,
        };
    }

    private void MakeBatchMatSets(Mat? m, VulkanCompute.GBuf x, VulkanCompute.GBuf y, out IntPtr qmmSet, out TrellisBatchSets? trlSets,
        VulkanCompute.GBuf? xQ = null, VulkanCompute.GBuf? xDS = null)
    {
        if (m == null)
        {
            qmmSet = IntPtr.Zero;
            trlSets = null;
            return;
        }
        if (m.Trellis != null)
        {
            trlSets = MakeBatchTrellisSets(m.Trellis, x, y, _bTrlXRot!, _bTrlYRot!, _bTrlYScaled!);
            qmmSet = IntPtr.Zero;
            return;
        }
        var buf = RequireBuf(m, nameof(m));
        int qi = QIdx(m.Type);
        VulkanCompute.GBuf qmmX = m.PrismHadamard ? _bPrismRot! : x;
        qmmSet = _vk.MakeSet(_kMm[qi], buf, qmmX, y);
        if (_enableVkMvAdapt)
        {
            if (_kMmR2[qi] != null) _qmmR2Sets[qmmSet] = _vk.MakeSet(_kMmR2[qi]!, buf, qmmX, y);
            if (_kMmR1[qi] != null) _qmmR1Sets[qmmSet] = _vk.MakeSet(_kMmR1[qi]!, buf, qmmX, y);
        }
        if (m.PrismHadamard)
        {
            var (signsBuf, _, _) = GetPrismParams(m, 1);
            _qmmPrismSets[qmmSet] = _vk.MakeSet(_kPrismFwd!, x, signsBuf, _bPrismRot!);
            if (_kPrismQ8 != null && _bPrismQ8Q != null && _bPrismQ8D != null)
                _qmmPrismQ8Sets[qmmSet] = _vk.MakeSet(_kPrismQ8, x, signsBuf, _bPrismQ8Q, _bPrismQ8D);
        }
        if (_kMmCm[qi] != null)
            _qmmCmSets[qmmSet] = _vk.MakeSet(_kMmCm[qi]!, buf, qmmX, y);
        if (_kMmB4[qi] != null)
            _qmmB4Sets[qmmSet] = _vk.MakeSet(_kMmB4[qi]!, buf, qmmX, y);
        VulkanCompute.GBuf? q8Q = m.PrismHadamard ? _bPrismQ8Q : xQ;
        VulkanCompute.GBuf? q8DS = m.PrismHadamard ? _bPrismQ8D : xDS;
        if (q8Q != null && q8DS != null)
        {
            if (_kMmB5Q8[qi] != null)
            {
                _qmmB5Q8Sets[qmmSet] = _vk.MakeSet(_kMmB5Q8[qi]!, buf, q8Q, q8DS, y);
                if (_enableVkMvAdapt)
                {
                    if (_kMmB5Q8Y2[qi] != null) _qmmB5Q8Y2Sets[qmmSet] = _vk.MakeSet(_kMmB5Q8Y2[qi]!, buf, q8Q, q8DS, y);
                    if (_kMmB5Q8Y1[qi] != null) _qmmB5Q8Y1Sets[qmmSet] = _vk.MakeSet(_kMmB5Q8Y1[qi]!, buf, q8Q, q8DS, y);
                }
            }
            if (_kMmCmQ8_128[qi] != null)
                _qmmCmQ8_128Sets[qmmSet] = _vk.MakeSet(_kMmCmQ8_128[qi]!, buf, q8Q, q8DS, y);
            if (_kMmCmQ8_64[qi] != null)
                _qmmCmQ8_64Sets[qmmSet] = _vk.MakeSet(_kMmCmQ8_64[qi]!, buf, q8Q, q8DS, y);
            if (_kMmDp4a_64x128[qi] != null)
                _qmmDp4a_64x128Sets[qmmSet] = _vk.MakeSet(_kMmDp4a_64x128[qi]!, buf, q8Q, q8DS, y);
            if (_kMmDp4a_64[qi] != null)
                _qmmDp4a_64Sets[qmmSet] = _vk.MakeSet(_kMmDp4a_64[qi]!, buf, q8Q, q8DS, y);
            if (_kMmDp4a_128[qi] != null)
                _qmmDp4a_128Sets[qmmSet] = _vk.MakeSet(_kMmDp4a_128[qi]!, buf, q8Q, q8DS, y);
        }
        trlSets = null;
    }

    private void DispatchMatBatch(Mat m, IntPtr qmmSet, TrellisBatchSets? trl, int b, bool reusePrism = false)
    {
        if (trl != null)
        {
            var tm = trl.Mat;
            bool usePre128 = tm.ColsKind == 1 && tm.ColsBlock == 128 && _kTrlPre128 != null;
            var kPre = usePre128 ? _kTrlPre128! : _kTrlPre!;
            uint preGrid = tm.ColsKind == 1 ? (uint)(tm.K / tm.ColsBlock) : (uint)((tm.K + 255) / 256);
            _vk.Dispatch(kPre, trl.Pre, new uint[] { (uint)tm.K, (uint)tm.ColsKind, (uint)tm.ColsBlock, tm.HasPin ? 1u : 0u }, preGrid, (uint)b);
            if (b >= 8 && _kTrlGemmCm != null && trl.GemmCm != IntPtr.Zero)
            {
                _vk.Dispatch(_kTrlGemmCm, trl.GemmCm, new uint[] { (uint)tm.K, (uint)tm.N, (uint)tm.Bits, (uint)b }, (uint)((tm.N + 31) / 32), (uint)((b + 15) / 16));
            }
            else
            {
                _vk.Dispatch(_kTrlGemm!, trl.Gemm, new uint[] { (uint)tm.K, (uint)tm.N, (uint)tm.Bits, (uint)b }, (uint)((tm.N + 63) / 64), (uint)((b + 15) / 16));
            }
            bool usePost128 = tm.RowsKind == 1 && tm.RowsBlock == 128 && _kTrlPost128 != null;
            var kPost = usePost128 ? _kTrlPost128! : _kTrlPost!;
            uint postGrid = tm.RowsKind == 1 ? (uint)(tm.N / tm.RowsBlock) : (uint)((tm.N + 255) / 256);
            _vk.Dispatch(kPost, trl.Post, new uint[] { (uint)tm.N, (uint)tm.RowsKind, (uint)tm.RowsBlock, 0u }, postGrid, (uint)b);
            if (tm.HasPout)
            {
                _vk.Dispatch(_kTrlGather!, trl.Pout, new uint[] { (uint)tm.N }, (uint)((tm.N + 255) / 256), (uint)b);
            }
            return;
        }
        if (m.PrismHadamard && !reusePrism)
        {
            if (ShouldUsePrismQ8Batch(m, b) && _qmmPrismQ8Sets.TryGetValue(qmmSet, out IntPtr prismQ8Set))
            {
                var (_, push, gx) = GetPrismParams(m, b);
                _vk.Dispatch(_kPrismQ8!, prismQ8Set, push, gx, (uint)b);
            }
            else if (_qmmPrismSets.TryGetValue(qmmSet, out IntPtr prismSet))
            {
                var (_, push, gx) = GetPrismParams(m, b);
                _vk.Dispatch(_kPrismFwd!, prismSet, push, gx, (uint)b);
                if ((b >= 16 && (CanUseQ8Wmma(m) || CanUseQ8Dp4a(m))) || (b >= 2 && b <= 5 && CanUseQ8B5(m)))
                {
                    DispatchQuantQ8(_bPrismQ8Set, m.K, b);
                }
            }
        }
        DispatchQmm(m, qmmSet, b);
    }

    private IntPtr MakeMoeGroupedSet(GgufType type, VulkanCompute.GBuf? xQ, VulkanCompute.GBuf? xDS, params VulkanCompute.GBuf[] bufs)
    {
        int qi = QIdx(type);
        IntPtr set = _vk.MakeSet(_kQmmMoe[qi]!, bufs);
        if (_kQmmMoeWmma[qi] != null)
            _qmmMoeWmmaSets[set] = _vk.MakeSet(_kQmmMoeWmma[qi]!, bufs);
        if (xQ != null && xDS != null && _kQmmMoeDp4a[qi] != null && bufs.Length == 9)
            _qmmMoeDp4aSets[set] = _vk.MakeSet(_kQmmMoeDp4a[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
        if (xQ != null && xDS != null && _kQmmMoeDp4a_16[qi] != null && bufs.Length == 9)
            _qmmMoeDp4a_16Sets[set] = _vk.MakeSet(_kQmmMoeDp4a_16[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
        if (xQ != null && xDS != null && _kQmmMoeSparseQ8[qi] != null && bufs.Length == 9)
            _qmmMoeSparseQ8Sets[set] = _vk.MakeSet(_kQmmMoeSparseQ8[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
        if (xQ != null && xDS != null && _kQmmMoeWmmaQ8[qi] != null && bufs.Length == 9)
            _qmmMoeWmmaQ8Sets[set] = _vk.MakeSet(_kQmmMoeWmmaQ8[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
        if (xQ != null && xDS != null && _kQmmMoeWmmaQ8_16[qi] != null && bufs.Length == 9)
            _qmmMoeWmmaQ8_16Sets[set] = _vk.MakeSet(_kQmmMoeWmmaQ8_16[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
        return set;
    }

    private void DispatchMoeGrouped(GgufType type, IntPtr set, int k, int n, uint sliceBytes, uint inputMode, uint maxGroups, uint pairCount = 0)
    {
        int qi = QIdx(type);
        if (ShouldUseMoeQ8Sparse(type, k, pairCount) && _qmmMoeSparseQ8Sets.TryGetValue(set, out IntPtr spSet))
        {
            _vk.Dispatch(_kQmmMoeSparseQ8[qi]!, spSet, new uint[] { (uint)k, (uint)n, sliceBytes, inputMode },
                (uint)((n + 3) / 4), maxGroups, 1u);
            return;
        }
        if (pairCount >= 32u && pairCount <= 6u * (uint)Math.Max(1, _moeE) && CanUseMoeQ8Wmma(type, k) &&
            _kQmmMoeWmmaQ8_16[qi] != null && _qmmMoeWmmaQ8_16Sets.TryGetValue(set, out IntPtr q8_16Set))
        {
            _vk.Dispatch(_kQmmMoeWmmaQ8_16[qi]!, q8_16Set, new uint[] { (uint)k, (uint)n, sliceBytes, inputMode },
                (uint)((n + 63) / 64), maxGroups, 1u);
            return;
        }
        if (pairCount >= 32u && CanUseMoeQ8Wmma(type, k) && _qmmMoeWmmaQ8Sets.TryGetValue(set, out IntPtr q8Set))
        {
            _vk.Dispatch(_kQmmMoeWmmaQ8[qi]!, q8Set, new uint[] { (uint)k, (uint)n, sliceBytes, inputMode },
                (uint)((n + 63) / 64), maxGroups, 1u);
            return;
        }
        if (ShouldUseMoeQ8Dp4a(type, k, pairCount))
        {
            if (pairCount <= 20u * Math.Max(1u, maxGroups) && _kQmmMoeDp4a_16[qi] != null && _qmmMoeDp4a_16Sets.TryGetValue(set, out IntPtr dp4a16Set))
            {
                _vk.Dispatch(_kQmmMoeDp4a_16[qi]!, dp4a16Set, new uint[] { (uint)k, (uint)n, sliceBytes, inputMode },
                    (uint)((n + 127) / 128), maxGroups, 1u);
                return;
            }
            if (_qmmMoeDp4aSets.TryGetValue(set, out IntPtr dp4aSet))
            {
                _vk.Dispatch(_kQmmMoeDp4a[qi]!, dp4aSet, new uint[] { (uint)k, (uint)n, sliceBytes, inputMode },
                    (uint)((n + 63) / 64), maxGroups, 1u);
                return;
            }
        }
        if (pairCount >= 32u && (k & 31) == 0 && _kQmmMoeWmma[qi] != null && _qmmMoeWmmaSets.TryGetValue(set, out IntPtr wmmaSet))
        {
            _vk.Dispatch(_kQmmMoeWmma[qi]!, wmmaSet, new uint[] { (uint)k, (uint)n, sliceBytes, inputMode },
                (uint)((n + 63) / 64), maxGroups, 1u);
            return;
        }
        var kern = _kQmmMoe[qi]!;
        int rowGroups = (n + 3) / 4;
        uint gx = (uint)Math.Min(rowGroups, 32768);
        uint gz = (uint)((rowGroups + 32767) / 32768);
        _vk.Dispatch(kern, set, new uint[] { (uint)k, (uint)n, sliceBytes, inputMode }, gx, maxGroups, gz);
    }

    private void DispatchBiasBatch(IntPtr set, int len, int b)
    {
        uint gx = (uint)((len * b + 255) / 256);
        _vk.Dispatch(_kBiasBatch, set, new uint[] { (uint)len, (uint)b }, gx);
    }

    private void DispatchHcReadBatch(BatchLayerMeta m, bool isAttn, int b, uint epsBits)
    {
        float invHc = 1.0f / _hcCount;
        var normW = isAttn ? m.HcMats.AttnNorm : m.HcMats.FfnNorm;
        var downW = (isAttn ? m.HcMats.AttnDown : m.HcMats.FfnDown)!;
        var upW = (isAttn ? m.HcMats.AttnUp : m.HcMats.FfnUp)!;
        var injW = isAttn ? m.HcMats.AttnInject : m.HcMats.FfnInject;

        _vk.Dispatch(
            _kHcStreamRms!,
            isAttn ? m.BHcAttnRmsSet : m.BHcFfnRmsSet,
            new uint[] { (uint)_dim, (uint)_hcCount, epsBits, normW != null ? 1u : 0u },
            (uint)_hcCount,
            (uint)b);
        DispatchMatBatch(
            downW,
            isAttn ? m.BHcAttnDownSet : m.BHcFfnDownSet,
            isAttn ? m.BHcAttnDownTrl : m.BHcFfnDownTrl,
            b);
        _vk.Dispatch(
            _kHcScaleSilu!,
            _bHcScaleSiluSet,
            new uint[] { (uint)(b * _hcLowRank), VulkanCompute.F(invHc) },
            (uint)((b * _hcLowRank + 255) / 256));
        DispatchMatBatch(
            upW,
            isAttn ? m.BHcAttnUpSet : m.BHcFfnUpSet,
            isAttn ? m.BHcAttnUpTrl : m.BHcFfnUpTrl,
            b);
        _vk.Dispatch(
            _kHcGateMean!,
            _bHcGateMeanSet,
            new uint[] { (uint)_hcCount, (uint)_dim, VulkanCompute.F(invHc) },
            (uint)((_dim + 255) / 256),
            (uint)b);
        if (injW != null)
        {
            DispatchMatBatch(
                injW,
                isAttn ? m.BHcAttnInjSet : m.BHcFfnInjSet,
                isAttn ? m.BHcAttnInjTrl : m.BHcFfnInjTrl,
                b);
        }
    }

    private void EnsureBatchState()
    {
        if (_batchReady) return;
        _batchReady = true;

        var w = _w;
        int dim = _dim, nH = w.HeadCount, nKv = w.HeadCountKv;
        int qDim = nH * HeadDim, kvDim = nKv * HeadDim;
        int nK = w.SsmGroupCount, nV = w.SsmTimeStepRank, ch = (2 * nK + nV) * StateDim, inner = w.SsmInnerSize;

        _bTokens = _vk.Alloc(_batchMax * 4L);
        _bX = _pleProcessor != null ? _vk.Alloc((long)_batchMax * dim * 4L) : _vk.AllocDeviceOnly((long)_batchMax * dim * 4L);
        _bNorm = (_tieredMoe || _qsaIndexers != null) ? _vk.Alloc((long)_batchMax * dim * 4L) : _vk.AllocDeviceOnly((long)_batchMax * dim * 4L);
        _bProj = _vk.AllocDeviceOnly((long)_batchMax * dim * 4L);
        _bQkv = _vk.AllocDeviceOnly((long)_batchMax * ch * 4L);
        _bConvOut = _vk.AllocDeviceOnly((long)_batchMax * ch * 4L);
        _bZ = _vk.AllocDeviceOnly((long)_batchMax * inner * 4L);
        _bAlpha = _vk.AllocDeviceOnly((long)_batchMax * nV * 4L);
        _bBeta = _vk.AllocDeviceOnly((long)_batchMax * nV * 4L);
        _bY = _vk.AllocDeviceOnly((long)_batchMax * inner * 4L);
        _bGated = _vk.AllocDeviceOnly((long)_batchMax * inner * 4L);
        _bQFull = _vk.AllocDeviceOnly((long)_batchMax * 2L * qDim * 4L);
        _bK = _vk.AllocDeviceOnly((long)_batchMax * kvDim * 4L);
        _bV = _vk.AllocDeviceOnly((long)_batchMax * kvDim * 4L);
        _bQ = _vk.AllocDeviceOnly((long)_batchMax * qDim * 4L);
        _bGate = _vk.AllocDeviceOnly((long)_batchMax * qDim * 4L);
        _bAttnOut = _vk.AllocDeviceOnly((long)_batchMax * qDim * 4L);
        _bScores = _vk.AllocDeviceOnly((long)_batchMax * nH * _maxSeq * 4L);
        _bGateOut = _vk.AllocDeviceOnly((long)_batchMax * _maxFfn * 4L);
        _bUpOut = _vk.AllocDeviceOnly((long)_batchMax * _maxFfn * 4L);
        _bAct = _vk.AllocDeviceOnly((long)_batchMax * _maxFfn * 4L);
        bool needBatchQ8 = _kQuantQ8_1 != null &&
            ((_enableVkQ8Gemm && (_ctx.HasCooperativeMatrixInt8Rdna3 || (_enableVkDp4aGemm && _ctx.SupportsIntegerDotProduct))) ||
            (_enableQmmB4 && _enableVkQ8Gemv && _ctx.SupportsIntegerDotProduct));
        if (needBatchQ8)
        {
            long maxBatchK = Math.Max(Math.Max(Math.Max(dim, qDim), inner), Math.Max(_maxFfn, Math.Max(_moeSFmax, 1)));
            long paddedBatch = ((long)_batchMax * maxBatchK + 31L) & ~31L;
            _bQ8Q = _vk.AllocDeviceOnly(paddedBatch);
            _bQ8D = _vk.AllocDeviceOnly((paddedBatch >> 5) * 8L);
            _bNormQ8Set = _vk.MakeSet(_kQuantQ8_1!, _bNorm, _bQ8Q, _bQ8D);
            _bGatedQ8Set = _vk.MakeSet(_kQuantQ8_1!, _bGated, _bQ8Q, _bQ8D);
            _bAttnOutQ8Set = _vk.MakeSet(_kQuantQ8_1!, _bAttnOut, _bQ8Q, _bQ8D);
            _bActQ8Set = _vk.MakeSet(_kQuantQ8_1!, _bAct, _bQ8Q, _bQ8D);
        }

        if (w.PrismHadamard != null)
        {
            long maxPrismCols = Math.Max(Math.Max(Math.Max(dim, qDim), inner), Math.Max(_maxFfn, Math.Max(_moeSFmax, Math.Max(_hcDim, _hcLowRank))));
            _bPrismRot = _vk.AllocDeviceOnly((long)_batchMax * maxPrismCols * 4L);
            if (_kQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct &&
                ((_enableVkQ8Gemm && _enableVkDp4aGemm && !_ctx.HasCooperativeMatrixInt8Rdna3) || _enableVkQ8Gemv))
            {
                long paddedPrismBatch = ((long)_batchMax * maxPrismCols + 31L) & ~31L;
                _bPrismQ8Q = _vk.AllocDeviceOnly(paddedPrismBatch);
                _bPrismQ8D = _vk.AllocDeviceOnly((paddedPrismBatch >> 5) * 8L);
                _bPrismQ8Set = _vk.MakeSet(_kQuantQ8_1, _bPrismRot, _bPrismQ8Q, _bPrismQ8D);
            }
        }
        if (w.HasTrellisWeights)
        {
            _bTrlXRot = _vk.AllocDeviceOnly((long)_batchMax * _trlMax * 4L);
            _bTrlYRot = _vk.AllocDeviceOnly((long)_batchMax * _trlMax * 4L);
            _bTrlYScaled = _vk.AllocDeviceOnly((long)_batchMax * _trlMax * 4L);
        }
        if (GgufTypes.IsTrellis(w.EmbdType) || _useInversePrismEmb)
        {
            _bHostTrellisEmb = new float[_batchMax * dim];
        }
        else if (_embdBuf != null && _kEmbedB[QIdx(w.EmbdType)] != null)
        {
            _bEmbedSet = _vk.MakeSet(_kEmbedB[QIdx(w.EmbdType)], _embdBuf, _bX, _bTokens);
        }

        if (w.IsMoe)
        {
            _bRouterLogits = _vk.AllocDeviceOnly((long)_batchMax * Math.Max(_moeE, 1) * 4L);
            _bSg = _vk.AllocDeviceOnly((long)_batchMax * Math.Max(_moeSFmax, 1) * 4L);
            _bSu = _vk.AllocDeviceOnly((long)_batchMax * Math.Max(_moeSFmax, 1) * 4L);
            _bSAct = _vk.AllocDeviceOnly((long)_batchMax * Math.Max(_moeSFmax, 1) * 4L);
            _bSd = _vk.AllocDeviceOnly((long)_batchMax * dim * 4L);
            if (_kQuantQ8_1 != null && _bQ8Q != null)
                _bSActQ8Set = _vk.MakeSet(_kQuantQ8_1, _bSAct, _bQ8Q, _bQ8D!);
            _bCopyBRouterToGRouter = _vk.MakeSet(_kCopy, _bRouterLogits, _gRouterLogits!);
            _bCopyBSdToGSd = _vk.MakeSet(_kCopy, _bSd, _gSd!);
            _bCopyBProjToGProj = _vk.MakeSet(_kCopy, _bProj, _gProj!);
            _bCopyGProjToBProj = _vk.MakeSet(_kCopy, _gProj!, _bProj);
            if (!_tieredMoe && _kTopkB != null && _kMoeGroup != null && _kCombB != null &&
                _moeE <= 1024 && _moeTopK <= 16 && _batchMax * _moeTopK <= 4096)
            {
                int maxP = _batchMax * _moeTopK;
                _bMoeIdx = _vk.AllocDeviceOnly(maxP * 4L);
                _bMoeTw = _vk.AllocDeviceOnly(maxP * 4L);
                _bMoeSortedPairs = _vk.AllocDeviceOnly(maxP * 4L);
                _bMoeSortedToks = _vk.AllocDeviceOnly(maxP * 4L);
                _bMoeGroupExpert = _vk.AllocDeviceOnly(maxP * 4L);
                _bMoeGroupStart = _vk.AllocDeviceOnly(maxP * 4L);
                _bMoeGroupCount = _vk.AllocDeviceOnly(maxP * 4L);
                _bMoeGroupMeta = _vk.AllocDeviceOnly(16L);
                _bMoeGateOut = _vk.AllocDeviceOnly((long)maxP * Math.Max(_moeF, 1) * 4L);
                _bMoeUpOut = _vk.AllocDeviceOnly((long)maxP * Math.Max(_moeF, 1) * 4L);
                _bMoeAct = _vk.AllocDeviceOnly((long)maxP * Math.Max(_moeF, 1) * 4L);
                _bMoeDownOut = _vk.AllocDeviceOnly((long)maxP * dim * 4L);
                if (_kQuantQ8_1 != null && ((_enableVkQ8Gemm && _ctx.HasCooperativeMatrixInt8Rdna3) ||
                    (_enableVkQ8Gemv && _ctx.SupportsIntegerDotProduct)))
                {
                    long paddedMoeAct = ((long)maxP * Math.Max(_moeF, 1) + 31L) & ~31L;
                    _bMoeActQ8Q = _vk.AllocDeviceOnly(paddedMoeAct);
                    _bMoeActQ8D = _vk.AllocDeviceOnly((paddedMoeAct >> 5) * 8L);
                    _bMoeActQ8Set = _vk.MakeSet(_kQuantQ8_1, _bMoeAct, _bMoeActQ8Q, _bMoeActQ8D);
                }
            }
            else if (_tieredMoe && _kTopkB != null && _kCombB != null &&
                     _moeE <= 1024 && _moeTopK <= 16 && _batchMax * _moeTopK <= 4096)
            {
                int maxP = _batchMax * _moeTopK;
                _bMoeIdx = _vk.Alloc(maxP * 4L);
                _bMoeTw = _vk.Alloc(maxP * 4L);
                _bMoeDownOut = _vk.Alloc((long)maxP * dim * 4L);
                InitTieredBatchResources();
            }
        }

        _bAddProjSet = _vk.MakeSet(_kAdd, _bX, _bProj, _bProj);
        _bCopyBXToGX = _vk.MakeSet(_kCopy, _bX, _gX);
        _bCopyBNormToGNorm = _vk.MakeSet(_kCopy, _bNorm, _gNorm);
        _bCopyGXToBX = _vk.MakeSet(_kCopy, _gX, _bX);
        _bCopyBXToBNorm = _vk.MakeSet(_kCopy, _bX, _bNorm);
        if (_gZeroDim != null && _gProj != null) _bZeroGProj = _vk.MakeSet(_kCopy, _gZeroDim, _gProj);
        AllocateQwen4ExpBatchBuffers();

        var gdnGateKernel = _useSigmoidGdnGate ? _kSigMul! : _kSwi;
        foreach (var m in _batchMeta)
        {
            if (m.HasPle) MakePleBatchSets(m.LayerIdx);
            if (m.UseHc)
            {
                m.BHcAttnRmsSet = _vk.MakeSet(_kHcStreamRms!, _bHcR!, m.HcMats.AttnNorm ?? _gDummyHcNorm!, _bHcXn!);
                MakeBatchMatSets(m.HcMats.AttnDown, _bHcXn!, _bHcLo!, out m.BHcAttnDownSet, out m.BHcAttnDownTrl);
                MakeBatchMatSets(m.HcMats.AttnUp, _bHcLo!, _bHcUp!, out m.BHcAttnUpSet, out m.BHcAttnUpTrl);
                MakeBatchMatSets(m.HcMats.AttnInject, _bHcXn!, _bHcInject!, out m.BHcAttnInjSet, out m.BHcAttnInjTrl);

                m.BHcFfnRmsSet = _vk.MakeSet(_kHcStreamRms!, _bHcR!, m.HcMats.FfnNorm ?? _gDummyHcNorm!, _bHcXn!);
                MakeBatchMatSets(m.HcMats.FfnDown, _bHcXn!, _bHcLo!, out m.BHcFfnDownSet, out m.BHcFfnDownTrl);
                MakeBatchMatSets(m.HcMats.FfnUp, _bHcLo!, _bHcUp!, out m.BHcFfnUpSet, out m.BHcFfnUpTrl);
                MakeBatchMatSets(m.HcMats.FfnInject, _bHcXn!, _bHcInject!, out m.BHcFfnInjSet, out m.BHcFfnInjTrl);
            }
            else
            {
                if (m.AttnNorm != null) m.BAttnNormSet = _vk.MakeSet(_kRms, _bX, m.AttnNorm, _bNorm);
                if (m.FfnNorm != null) m.BFfnNormSet = _vk.MakeSet(_kRms, _bX, m.FfnNorm, _bNorm);
            }

            if (m.IsGdn)
            {
                MakeBatchMatSets(m.Qkv, _bNorm, _bQkv, out m.BQkvSet, out m.BQkvTrl, _bQ8Q, _bQ8D);
                if (m.QkvBias != null) m.BQkvBiasSet = _vk.MakeSet(_kBiasBatch, _bQkv, m.QkvBias);
                MakeBatchMatSets(m.Gate, _bNorm, _bZ, out m.BGateSet, out m.BGateTrl, _bQ8Q, _bQ8D);
                m.BAlphaSet = _vk.MakeSet(_kF32Mm, m.AlphaW!, _bNorm, _bAlpha);
                m.BBetaSet = _vk.MakeSet(_kF32Mm, m.BetaW!, _bNorm, _bBeta);
                m.BConvSet = _vk.MakeSet(_kConvB, _bQkv, m.ConvW!, m.ConvState!, _bConvOut);
                if (_kConvChunk != null) m.BConvChunkSet = _vk.MakeSet(_kConvChunk, _bQkv, m.ConvW!, m.ConvState!, _bConvOut);
                m.BL2Set = _vk.MakeSet(_kL2B, _bConvOut);
                m.BRecSet = _vk.MakeSet(_kRecB, _bConvOut, _bAlpha, _bBeta, m.DtBias!, m.AW!, m.RecState!, _bY);
                if (_kRecChunk != null) m.BRecChunkSet = _vk.MakeSet(_kRecChunk, _bConvOut, _bAlpha, _bBeta, m.DtBias!, m.AW!, m.RecState!, _bY);
                if (_kRecChunkWy16 != null) m.BRecChunkWy16Set = _vk.MakeSet(_kRecChunkWy16, _bConvOut, _bAlpha, _bBeta, m.DtBias!, m.AW!, m.RecState!, _bY);
                m.BSsmNormSet = _vk.MakeSet(_kRms, _bY, m.SsmNorm!, _bY);
                m.BSwiGdnSet = _vk.MakeSet(gdnGateKernel, _bZ, _bY, _bGated);
                MakeBatchMatSets(m.OutW, _bGated, _bProj, out m.BOutSet, out m.BOutTrl, _bQ8Q, _bQ8D);
            }
            else
            {
                MakeBatchMatSets(m.QW, _bNorm, _bQFull, out m.BQSet, out m.BQTrl, _bQ8Q, _bQ8D);
                MakeBatchMatSets(m.KW, _bNorm, _bK, out m.BKSet, out m.BKTrl, _bQ8Q, _bQ8D);
                MakeBatchMatSets(m.VW, _bNorm, _bV, out m.BVSet, out m.BVTrl, _bQ8Q, _bQ8D);
                if (m.QBias != null) m.BQBiasSet = _vk.MakeSet(_kBiasBatch, _bQFull, m.QBias);
                if (m.KBias != null) m.BKBiasSet = _vk.MakeSet(_kBiasBatch, _bK, m.KBias);
                if (m.VBias != null) m.BVBiasSet = _vk.MakeSet(_kBiasBatch, _bV, m.VBias);
                m.BPrepSet = _vk.MakeSet(_kPrep, _bQFull, _bK, _bV, m.QNorm!, m.KNorm!, _bQ, _bGate, m.KCache!, m.VCache!);
                m.BDecSet = _vk.MakeSet(_kDec, _bQ, _bGate, m.KCache!, m.VCache!, _bScores, _bAttnOut);
                if (_kDecFlash != null && HeadDim == 256)
                    m.BDecFlashSet = _vk.MakeSet(_kDecFlash, _bQ, _bGate, m.KCache!, m.VCache!, _bAttnOut);
                MakeBatchMatSets(m.OW, _bAttnOut, _bProj, out m.BOSet, out m.BOTrl, _bQ8Q, _bQ8D);
                if (m.OBias != null) m.BOBiasSet = _vk.MakeSet(_kBiasBatch, _bProj, m.OBias);
            }

            if (m.IsMoe)
            {
                m.BRouterSet = _vk.MakeSet(_kF32Mm, m.MoeRouter!, _bNorm, _bRouterLogits!);
                MakeBatchMatSets(m.MoeSgW, _bNorm, _bSg!, out m.BSgSet, out m.BSgTrl, _bQ8Q, _bQ8D);
                MakeBatchMatSets(m.MoeSuW, _bNorm, _bSu!, out m.BSuSet, out m.BSuTrl, _bQ8Q, _bQ8D);
                m.BSwiShSet = _vk.MakeSet(_kSwi, _bSg!, _bSu!, _bSAct!);
                if (_kSwiQ8 != null && (m.MoeSharedFfnDim & 31) == 0 && _bQ8Q != null && _bQ8D != null)
                    m.BSwiShQ8Set = _vk.MakeSet(_kSwiQ8, _bSg!, _bSu!, _bQ8Q, _bQ8D);
                MakeBatchMatSets(m.MoeSdW, _bSAct!, _bSd!, out m.BSdSet, out m.BSdTrl, _bQ8Q, _bQ8D);
                if (_bMoeIdx != null &&
                    m.MoeGateExps?.Buf != null && _kQmmMoe[QIdx(m.MoeGateExps.Type)] is { } kGate &&
                    m.MoeUpExps?.Buf != null && _kQmmMoe[QIdx(m.MoeUpExps.Type)] is { } kUp &&
                    m.MoeDownExps?.Buf != null && _kQmmMoe[QIdx(m.MoeDownExps.Type)] is { } kDown)
                {
                    m.CanBatchMoe = true;
                    m.BMoeTopkSet = _vk.MakeSet(_kTopkB!, _bRouterLogits!, _bMoeIdx!, _bMoeTw!);
                    m.BMoeGroupSet = _vk.MakeSet(_kMoeGroup!, _bMoeIdx!, _bMoeSortedPairs!, _bMoeSortedToks!,
                        _bMoeGroupExpert!, _bMoeGroupStart!, _bMoeGroupCount!, _bMoeGroupMeta!);
                    m.BMoeGateSet = MakeMoeGroupedSet(m.MoeGateExps.Type, _bQ8Q, _bQ8D, m.MoeGateExps.Buf, _bNorm!, _bMoeGateOut!,
                        _bMoeSortedPairs!, _bMoeSortedToks!, _bMoeGroupExpert!, _bMoeGroupStart!, _bMoeGroupCount!, _bMoeGroupMeta!);
                    m.BMoeUpSet = MakeMoeGroupedSet(m.MoeUpExps.Type, _bQ8Q, _bQ8D, m.MoeUpExps.Buf, _bNorm!, _bMoeUpOut!,
                        _bMoeSortedPairs!, _bMoeSortedToks!, _bMoeGroupExpert!, _bMoeGroupStart!, _bMoeGroupCount!, _bMoeGroupMeta!);
                    if (m.MoeGateExps.Type == m.MoeUpExps.Type && _kQmmMoeDp4aGuSwigluQ8[QIdx(m.MoeGateExps.Type)] is { } kGuSwiQ8 &&
                        _bQ8Q != null && _bQ8D != null && _bMoeActQ8Q != null && _bMoeActQ8D != null)
                    {
                        m.BMoeGuSwiQ8Set = _vk.MakeSet(kGuSwiQ8, m.MoeGateExps.Buf, m.MoeUpExps.Buf, _bQ8Q, _bQ8D, _bMoeActQ8Q, _bMoeActQ8D,
                            _bMoeSortedPairs!, _bMoeSortedToks!, _bMoeGroupExpert!, _bMoeGroupStart!, _bMoeGroupCount!, _bMoeGroupMeta!);
                        if (_kQmmMoeDp4aGuSwigluQ8_32[QIdx(m.MoeGateExps.Type)] is { } kGuSwiQ8_32)
                            m.BMoeGuSwiQ8_32Set = _vk.MakeSet(kGuSwiQ8_32, m.MoeGateExps.Buf, m.MoeUpExps.Buf, _bQ8Q, _bQ8D, _bMoeActQ8Q, _bMoeActQ8D,
                                _bMoeSortedPairs!, _bMoeSortedToks!, _bMoeGroupExpert!, _bMoeGroupStart!, _bMoeGroupCount!, _bMoeGroupMeta!);
                    }
                    if (m.MoeGateExps.Type == m.MoeUpExps.Type && _kQmmMoeDp4aGuSwiglu[QIdx(m.MoeGateExps.Type)] is { } kGuSwi &&
                        _bQ8Q != null && _bQ8D != null)
                        m.BMoeGuSwiSet = _vk.MakeSet(kGuSwi, m.MoeGateExps.Buf, m.MoeUpExps.Buf, _bQ8Q, _bQ8D, _bMoeAct!,
                            _bMoeSortedPairs!, _bMoeSortedToks!, _bMoeGroupExpert!, _bMoeGroupStart!, _bMoeGroupCount!, _bMoeGroupMeta!);
                    if (m.MoeGateExps.Type == m.MoeUpExps.Type && _kQmmMoeDp4aGuSwiglu32[QIdx(m.MoeGateExps.Type)] is { } kGuSwi32 &&
                        _bQ8Q != null && _bQ8D != null)
                        m.BMoeGuSwi32Set = _vk.MakeSet(kGuSwi32, m.MoeGateExps.Buf, m.MoeUpExps.Buf, _bQ8Q, _bQ8D, _bMoeAct!,
                            _bMoeSortedPairs!, _bMoeSortedToks!, _bMoeGroupExpert!, _bMoeGroupStart!, _bMoeGroupCount!, _bMoeGroupMeta!);
                    m.BMoeSwiSet = _vk.MakeSet(_kSwi, _bMoeGateOut!, _bMoeUpOut!, _bMoeAct!);
                    if (_kSwiQ8 != null && (_moeF & 31) == 0 && _bMoeActQ8Q != null && _bMoeActQ8D != null)
                        m.BMoeSwiQ8Set = _vk.MakeSet(_kSwiQ8, _bMoeGateOut!, _bMoeUpOut!, _bMoeActQ8Q, _bMoeActQ8D);
                    m.BMoeDownSet = MakeMoeGroupedSet(m.MoeDownExps.Type, _bMoeActQ8Q, _bMoeActQ8D, m.MoeDownExps.Buf, _bMoeAct!, _bMoeDownOut!,
                        _bMoeSortedPairs!, _bMoeSortedToks!, _bMoeGroupExpert!, _bMoeGroupStart!, _bMoeGroupCount!, _bMoeGroupMeta!);
                    m.BMoeCombSet = _vk.MakeSet(_kCombB!, m.UseHc ? _bProj! : _bX!, _bNorm!, m.MoeShGate ?? _gDummy!,
                        _bMoeDownOut!, _bMoeTw!, _bSd!);
                }
                else if (_tieredMoe && _bMoeIdx != null && _bMoeTw != null && _bMoeDownOut != null)
                {
                    m.CanTieredBatchMoe = true;
                    m.BMoeTopkSet = _vk.MakeSet(_kTopkB!, _bRouterLogits!, _bMoeIdx!, _bMoeTw!);
                    m.BMoeCombSet = _vk.MakeSet(_kCombB!, m.UseHc ? _bProj! : _bX!, _bNorm!, m.MoeShGate ?? _gDummy!,
                        _bMoeDownOut!, _bMoeTw!, _bSd!);
                }
            }
            else
            {
                MakeBatchMatSets(m.GW, _bNorm, _bGateOut, out m.BGSet, out m.BGTrl, _bQ8Q, _bQ8D);
                MakeBatchMatSets(m.UW, _bNorm, _bUpOut, out m.BUSet, out m.BUTrl, _bQ8Q, _bQ8D);
                if (m.GBias != null) m.BGBiasSet = _vk.MakeSet(_kBiasBatch, _bGateOut, m.GBias);
                if (m.UBias != null) m.BUBiasSet = _vk.MakeSet(_kBiasBatch, _bUpOut, m.UBias);
                m.BSwiFfnSet = _vk.MakeSet(_kSwi, _bGateOut, _bUpOut, _bAct);
                if (_kSwiQ8 != null && (m.FfnDim & 31) == 0 && _bQ8Q != null && _bQ8D != null)
                    m.BSwiFfnQ8Set = _vk.MakeSet(_kSwiQ8, _bGateOut, _bUpOut, _bQ8Q, _bQ8D);
                MakeBatchMatSets(m.DW, _bAct, _bProj, out m.BDSet, out m.BDTrl, _bQ8Q, _bQ8D);
            }
        }
    }

    private void EnsureVerifyState()
    {
        if (_verifyReady) return;
        _verifyReady = true;
        EnsureBatchState();

        _bVerifyLogits = _vk.AllocDeviceOnly((long)MaxVerifySlots * _vocab * 4L);
        _hostVerifyLogits = new float[(long)MaxVerifySlots * _vocab];

        if (_hasHc && _outHcDown != null && _outHcUp != null)
        {
            _bOutHcRmsSet = _vk.MakeSet(_kHcStreamRms!, _bHcR!, _outHcNorm ?? _gDummyHcNorm!, _bHcXn!);
            MakeBatchMatSets(_outHcDown, _bHcXn!, _bHcLo!, out _bOutHcDownSet, out _bOutHcDownTrl);
            MakeBatchMatSets(_outHcUp, _bHcLo!, _bHcUp!, out _bOutHcUpSet, out _bOutHcUpTrl);
            _bOutHcGateMeanSet = _vk.MakeSet(_kHcGateMean!, _bHcXn!, _bHcUp!, _bX!);
        }

        if (_outNorm != null)
        {
            _bOutNormSet = _vk.MakeSet(_kRms, _bX!, _outNorm, _bNorm!);
        }

        if (_outMat != null)
        {
            if (_outMat.Banded != null)
            {
                var bands = _outMat.Banded.Bands;
                int maxBandK = 1, maxBandN = 1;
                foreach (var band in bands)
                {
                    if (band.K > maxBandK) maxBandK = band.K;
                    if (band.N > maxBandN) maxBandN = band.N;
                }
                int totalN = _outMat.Banded.TotalN;
                _bVerifyBandRaw = _vk.AllocDeviceOnly((long)MaxVerifySlots * totalN * 4L);
                _bLmTrlXRot = _vk.AllocDeviceOnly((long)MaxVerifySlots * maxBandK * 4L);
                _bLmTrlYRot = _vk.AllocDeviceOnly((long)MaxVerifySlots * maxBandN * 4L);
                _bLmTrlYScaled = _vk.AllocDeviceOnly((long)MaxVerifySlots * maxBandN * 4L);
                _bLmBandOut = _vk.AllocDeviceOnly((long)MaxVerifySlots * maxBandN * 4L);
                _bLmBandTrl = new TrellisBatchSets[bands.Length];
                for (int bi = 0; bi < bands.Length; bi++)
                {
                    _bLmBandTrl[bi] = MakeBatchTrellisSets(bands[bi], _bNorm!, _bLmBandOut, _bLmTrlXRot, _bLmTrlYRot, _bLmTrlYScaled);
                }
                _bVerifyGatherSet = _vk.MakeSet(_kTrlGather!, _bVerifyBandRaw, _outMat.Banded.VocabGather, _bVerifyLogits);
            }
            else if (_outMat.Trellis != null)
            {
                var tm = _outMat.Trellis;
                _bLmTrlXRot = _vk.AllocDeviceOnly((long)MaxVerifySlots * tm.K * 4L);
                _bLmTrlYRot = _vk.AllocDeviceOnly((long)MaxVerifySlots * tm.N * 4L);
                _bLmTrlYScaled = _vk.AllocDeviceOnly((long)MaxVerifySlots * tm.N * 4L);
                _bOutMatTrl = MakeBatchTrellisSets(tm, _bNorm!, _bVerifyLogits, _bLmTrlXRot, _bLmTrlYRot, _bLmTrlYScaled);
            }
            else
            {
                MakeBatchMatSets(_outMat, _bNorm!, _bVerifyLogits, out _bOutMatQmmSet, out _bOutMatTrl, _bQ8Q, _bQ8D);
            }
        }

        if (_states.Count > 0)
        {
            bool hasTreeWy = _kConvTreeSnap != null && _kTreeWyVerify != null && _kTreeWyCommit != null;
            bool hasPackedSnap = _kConvChunkSnap != null && (_kRecChunkSnap != null || (_kRecChunkSnapF16 != null && _kRecRestoreF16 != null));
            bool forceTreeWy = string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_TREE_WY"), "1", StringComparison.Ordinal);
            long f16SnapBytes = 0;
            for (int l = 0; l < _batchMeta.Count; l++)
            {
                var m = _batchMeta[l];
                if (m.IsGdn && m.RecState != null)
                    f16SnapBytes += MaxVerifySlots * ((long)m.RecState.Size / 2L);
            }
            ulong vramThreshold = _ctx.DeviceLocalVramBytes > 0
                ? Math.Min(64UL * 1024 * 1024, _ctx.DeviceLocalVramBytes / 64UL)
                : 64UL * 1024 * 1024;
            bool selectTreeWy = hasTreeWy && (!hasPackedSnap || forceTreeWy || (ulong)f16SnapBytes > vramThreshold);

            if (selectTreeWy)
            {
                _verifyConvPacked = new VulkanCompute.GBuf?[_batchMeta.Count];
                _verifyTreeU = new VulkanCompute.GBuf?[_batchMeta.Count];
                _verifyTreeK = new VulkanCompute.GBuf?[_batchMeta.Count];
                _verifyTreeGamma = new VulkanCompute.GBuf?[_batchMeta.Count];
                uint nK = (uint)_w.SsmGroupCount;
                uint nV = (uint)_w.SsmTimeStepRank;
                for (int l = 0; l < _batchMeta.Count; l++)
                {
                    var m = _batchMeta[l];
                    if (!m.IsGdn) continue;
                    _verifyConvPacked[l] = _vk.AllocDeviceOnly(MaxVerifySlots * (long)m.ConvState!.Size);
                    _verifyTreeU[l] = _vk.AllocDeviceOnly((long)MaxVerifySlots * nV * 128L * 4L);
                    _verifyTreeK[l] = _vk.AllocDeviceOnly((long)MaxVerifySlots * nK * 128L * 4L);
                    _verifyTreeGamma[l] = _vk.AllocDeviceOnly((long)MaxVerifySlots * nV * 4L);
                    m.BConvTreeSnapSet = _vk.MakeSet(_kConvTreeSnap!, _bQkv!, m.ConvW!, m.ConvState!, _bConvOut!, _verifyConvPacked[l]!);
                    m.BTreeWyVerifySet = _vk.MakeSet(_kTreeWyVerify!, _bConvOut!, _bAlpha!, _bBeta!, m.DtBias!, m.AW!, m.RecState!, _bY!, _verifyTreeU[l]!, _verifyTreeK[l]!, _verifyTreeGamma[l]!);
                    m.BTreeWyCommitSet = _vk.MakeSet(_kTreeWyCommit!, _verifyTreeU[l]!, _verifyTreeK[l]!, _verifyTreeGamma[l]!, m.RecState!);
                }
            }
            else if (hasPackedSnap)
            {
                bool useF16Snap = _kRecChunkSnapF16 != null && _kRecRestoreF16 != null;
                _verifyRecSnapIsF16 = useF16Snap;
                _verifyConvPacked = new VulkanCompute.GBuf?[_batchMeta.Count];
                _verifyRecPacked = new VulkanCompute.GBuf?[_batchMeta.Count];
                for (int l = 0; l < _batchMeta.Count; l++)
                {
                    var m = _batchMeta[l];
                    if (!m.IsGdn) continue;
                    _verifyConvPacked[l] = _vk.AllocDeviceOnly(MaxVerifySlots * (long)m.ConvState!.Size);
                    long recSlotBytes = useF16Snap ? ((long)m.RecState!.Size / 2L) : (long)m.RecState!.Size;
                    _verifyRecPacked[l] = _vk.AllocDeviceOnly(MaxVerifySlots * recSlotBytes);
                    m.BConvChunkSnapSet = _vk.MakeSet(_kConvChunkSnap!, _bQkv!, m.ConvW!, m.ConvState!, _bConvOut!, _verifyConvPacked[l]!);
                    var recSnapK = useF16Snap ? _kRecChunkSnapF16! : _kRecChunkSnap!;
                    m.BRecChunkSnapSet = _vk.MakeSet(recSnapK, _bConvOut!, _bAlpha!, _bBeta!, m.DtBias!, m.AW!, m.RecState!, _bY!, _verifyRecPacked[l]!);
                    if (useF16Snap)
                        m.BRecRestoreF16Set = _vk.MakeSet(_kRecRestoreF16!, _verifyRecPacked[l]!, m.RecState!);
                }
            }
            else
            {
                EnsurePerStepVerifySlots();
            }
        }

        if (_pleProcessor != null)
        {
            int prevBytes = _pleProcessor.PreviousTokens.Length * sizeof(int);
            _verifyPlePrevTokenSlots = new byte[MaxVerifySlots][];
            for (int s = 0; s < MaxVerifySlots; s++)
            {
                _verifyPlePrevTokenSlots[s] = new byte[prevBytes];
            }
            if (_pleGpuLayers != null)
            {
                long histBytes = _pleProcessor.LayerHistoryBytes;
                _verifyPleHistSlots = new VulkanCompute.GBuf[MaxVerifySlots][];
                for (int s = 0; s < MaxVerifySlots; s++)
                {
                    _verifyPleHistSlots[s] = new VulkanCompute.GBuf[_pleGpuLayers.Length];
                    for (int slot = 0; slot < _pleGpuLayers.Length; slot++)
                    {
                        _verifyPleHistSlots[s][slot] = _vk.AllocDeviceOnly(histBytes);
                    }
                }
            }
        }

        if (_qsaIndexers != null && _qsaCount > 0)
        {
            _verifyQsaSlots = new byte[MaxVerifySlots][][];
            for (int s = 0; s < MaxVerifySlots; s++)
            {
                _verifyQsaSlots[s] = new byte[_qsaCount][];
                int qSlot = 0;
                for (int i = 0; i < _qsaIndexers.Length; i++)
                {
                    if (_qsaIndexers[i] is { } qsa)
                    {
                        _verifyQsaSlots[s][qSlot++] = new byte[qsa.StateSnapshotBytes];
                    }
                }
            }
        }
    }

    private void DispatchFinalOutputBatch(int b, uint epsBits, uint gxDim, uint gxBDim)
    {
        if (_hasHc)
        {
            if (_outHcDown != null && _outHcUp != null)
            {
                float invHc = 1.0f / _hcCount;
                _vk.Dispatch(_kHcStreamRms!, _bOutHcRmsSet, new uint[] { (uint)_dim, (uint)_hcCount, epsBits, _outHcNorm != null ? 1u : 0u }, (uint)_hcCount, (uint)b);
                DispatchMatBatch(_outHcDown, _bOutHcDownSet, _bOutHcDownTrl, b);
                _vk.Dispatch(_kHcScaleSilu!, _bHcScaleSiluSet, new uint[] { (uint)(b * _hcLowRank), VulkanCompute.F(invHc) }, (uint)((b * _hcLowRank + 255) / 256));
                DispatchMatBatch(_outHcUp, _bOutHcUpSet, _bOutHcUpTrl, b);
                _vk.Dispatch(_kHcGateMean!, _bOutHcGateMeanSet, new uint[] { (uint)_hcCount, (uint)_dim, VulkanCompute.F(invHc) }, gxDim, (uint)b);
            }
            else
            {
                for (int t = 0; t < b; t++)
                {
                    _vk.CopyBuffer(_bHcR!, _bX!, (ulong)t * (ulong)_hcDim * 4UL, (ulong)t * (ulong)_dim * 4UL, (ulong)_dim * 4UL);
                }
            }
        }

        if (_outNorm != null)
        {
            _vk.Dispatch(_kRms, _bOutNormSet, new uint[] { (uint)_dim, (uint)b, epsBits }, (uint)b);
        }
        else
        {
            _vk.Dispatch(_kCopy, _bCopyBXToBNorm, new uint[] { (uint)(b * _dim), 0u, 0u }, gxBDim);
        }

        if (_outMat == null) return;
        if (_outMat.Banded != null)
        {
            int bandOffset = 0;
            int totalN = _outMat.Banded.TotalN;
            for (int bi = 0; bi < _outMat.Banded.Bands.Length; bi++)
            {
                var band = _outMat.Banded.Bands[bi];
                DispatchMatBatch(new Mat(null, GgufType.F32, band.K, band.N, band), IntPtr.Zero, _bLmBandTrl![bi], b);
                for (int t = 0; t < b; t++)
                {
                    _vk.CopyBuffer(_bLmBandOut!, _bVerifyBandRaw!, (ulong)t * (ulong)band.N * 4UL, ((ulong)t * (ulong)totalN + (ulong)bandOffset) * 4UL, (ulong)band.N * 4UL);
                }
                bandOffset += band.N;
            }
            _vk.Dispatch(_kTrlGather!, _bVerifyGatherSet, new uint[] { (uint)totalN }, (uint)((totalN + 255) / 256), (uint)b);
        }
        else if (_outMat.Trellis != null)
        {
            DispatchMatBatch(_outMat, IntPtr.Zero, _bOutMatTrl, b);
        }
        else
        {
            if (NeedsQ8Batch(_outMat, b)) DispatchQuantQ8(_bNormQ8Set, _outMat.K, b);
            DispatchMatBatch(_outMat, _bOutMatQmmSet, _bOutMatTrl, b);
        }
    }

    /// <summary>
    /// Processes prompt tokens in batched chunks leaving the final token logits on GPU without host readback.
    /// </summary>
    public void ForwardBatchDeviceOnly(ReadOnlySpan<int> tokens, int startPos, bool computeLogits = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        if ((uint)startPos >= (uint)_maxSeq || tokens.Length > _maxSeq - startPos)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeq}).");
        for (int i = 0; i < tokens.Length; i++)
        {
            if ((uint)tokens[i] >= (uint)_vocab)
                throw new ArgumentOutOfRangeException(nameof(tokens), tokens[i], "Token id outside vocabulary.");
        }

        if (tokens.Length == 1 ||
            _historyEnabled ||
            (!GgufTypes.IsTrellis(_w.EmbdType) && _kEmbedB[QIdx(_w.EmbdType)] == null) ||
            (_w.HasTrellisWeights && _kTrlGemm == null))
        {
            for (int i = 0; i < tokens.Length; i++)
            {
                bool last = i == tokens.Length - 1;
                ForwardDeviceOnly(tokens[i], startPos + i, last && computeLogits);
            }
            return;
        }

        ExecuteBatchCore(
            tokens,
            startPos,
            Span<float>.Empty,
            vocabStride: _vocab,
            computeLastLogitOnly: computeLogits,
            computeAllTokenLogits: false,
            captureDeviceSnapshots: false,
            perStepSnapshots: null,
            downloadLogits: false);
    }

    /// <summary>
    /// Processes prompt tokens in batched chunks of up to 32 tokens with batched prefill projections,
    /// full-attention prep/decode, and chunked GDN state stepping. Logits are computed for the final token only.
    /// </summary>
    public void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        if ((uint)startPos >= (uint)_maxSeq || tokens.Length > _maxSeq - startPos)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeq}).");
        for (int i = 0; i < tokens.Length; i++)
        {
            if ((uint)tokens[i] >= (uint)_vocab)
                throw new ArgumentOutOfRangeException(nameof(tokens), tokens[i], "Token id outside vocabulary.");
        }

        if (tokens.Length == 1 ||
            _historyEnabled ||
            (!GgufTypes.IsTrellis(_w.EmbdType) && _kEmbedB[QIdx(_w.EmbdType)] == null) ||
            (_w.HasTrellisWeights && _kTrlGemm == null))
        {
            for (int i = 0; i < tokens.Length; i++)
            {
                bool last = i == tokens.Length - 1;
                Forward(tokens[i], startPos + i, last && computeLogits ? logits : Span<float>.Empty, last && computeLogits);
            }
            return;
        }

        bool wantLogits = computeLogits && logits.Length >= _vocab;
        ExecuteBatchCore(
            tokens,
            startPos,
            logits,
            vocabStride: _vocab,
            computeLastLogitOnly: wantLogits,
            computeAllTokenLogits: false,
            captureDeviceSnapshots: false,
            perStepSnapshots: null,
            downloadLogits: wantLogits);
    }

    private void ExecuteBatchCore(
        ReadOnlySpan<int> tokens,
        int startPos,
        Span<float> logitsOut,
        int vocabStride,
        bool computeLastLogitOnly,
        bool computeAllTokenLogits,
        bool captureDeviceSnapshots,
        byte[][]? perStepSnapshots,
        bool downloadLogits = true,
        Span<int> verifyArgmaxOut = default)
    {
        bool captureSnaps = captureDeviceSnapshots || perStepSnapshots != null;
        if (captureSnaps && tokens.Length > MaxVerifySlots)
            throw new ArgumentOutOfRangeException(nameof(tokens), tokens.Length, $"Snapshot-capturing batch length exceeds MaxVerifySlots ({MaxVerifySlots}).");
        _mtpFusedGreedyReady = false;

        bool computeAllDeviceLogits = computeAllTokenLogits || !verifyArgmaxOut.IsEmpty;
        if (computeAllDeviceLogits || captureSnaps)
            EnsureVerifyState();
        else
            EnsureBatchState();

        bool captureLastSlot = perStepSnapshots != null;
        bool useTreeWy = captureSnaps && perStepSnapshots == null && _kConvTreeSnap != null && _kTreeWyVerify != null && _kTreeWyCommit != null &&
                         _verifyConvPacked != null && _verifyTreeU != null && _verifyTreeK != null && _verifyTreeGamma != null &&
                         tokens.Length > 1 && tokens.Length <= MaxVerifySlots;
        bool usePackedSnap = !useTreeWy && captureSnaps && perStepSnapshots == null && _kConvChunkSnap != null &&
                             (_kRecChunkSnap != null || (_kRecChunkSnapF16 != null && _kRecRestoreF16 != null)) &&
                             _verifyConvPacked != null && _verifyRecPacked != null && tokens.Length > 1;
        if (captureSnaps && !useTreeWy && !usePackedSnap)
        {
            EnsurePerStepVerifySlots();
        }
        bool wantLogits = computeLastLogitOnly || computeAllDeviceLogits;

        var w = _w;
        int dim = _dim, nH = w.HeadCount, nKv = w.HeadCountKv;
        int kvDim = nKv * HeadDim, qDim = nH * HeadDim;
        int nK = w.SsmGroupCount, nV = w.SsmTimeStepRank, ch = (2 * nK + nV) * StateDim, inner = w.SsmInnerSize;
        uint epsBits = VulkanCompute.F(w.RmsNormEps);
        uint freqBits = VulkanCompute.F(w.RopeFreqBase);
        uint scaleBits = VulkanCompute.F(1f / MathF.Sqrt(HeadDim));
        uint gxDim = (uint)((dim + 255) / 256);
        var gdnGateKernel = _useSigmoidGdnGate ? _kSigMul! : _kSwi;
        uint hcWriteWeightBits = _hasHc ? VulkanCompute.F(1.0f / _hcCount) : 0u;

        uint* tokUpload = stackalloc uint[MaxBatchCap];
        int offset = 0;
        BeginPleBatchPrefill();
        try
        {
        while (offset < tokens.Length)
        {
            int b = Math.Min(_batchMax, tokens.Length - offset);
            int chunkPos = startPos + offset;
            bool isLastChunk = offset + b == tokens.Length;
            ReadOnlySpan<int> chunkTokens = tokens.Slice(offset, b);
            ReadOnlySpan<int> nextChunkTokens = !isLastChunk
                ? tokens.Slice(offset + b, Math.Min(_batchMax, tokens.Length - (offset + b)))
                : ReadOnlySpan<int>.Empty;
            bool pleEmbsPrepared = false;
            _pendingBatchQsaSlots.Clear();

            if (_bHostTrellisEmb != null)
            {
                fixed (float* dst = _bHostTrellisEmb)
                {
                    for (int i = 0; i < b; i++)
                    {
                        float* rowDst = dst + (long)i * dim;
                        QuantKernels.ExtractEmbedding(_w.EmbdType, _w.EmbdWeight, chunkTokens[i], rowDst, dim);
                        if (_useInversePrismEmb)
                            PrismHadamardConfig.ApplyInverseEmbedding(new Span<float>(rowDst, dim), _w.PrismHadamard!);
                    }
                    _bX!.UploadFrom(dst, (long)b * dim * 4);
                }
            }
            else
            {
                for (int i = 0; i < b; i++) tokUpload[i] = (uint)chunkTokens[i];
                _bTokens!.UploadFrom(tokUpload, b * 4L);
            }
            PreparePleGpuBatchEmbeddings(chunkTokens, nextChunkTokens);

            _vk.Begin();
            if (_pendingTreeWyCommitSteps > 0)
            {
                RecordTreeWyCommit(_pendingTreeWyCommitSteps);
                _pendingTreeWyCommitSteps = 0;
                _lastVerifyUsedTreeWy = false;
            }
            if (_bHostTrellisEmb == null)
            {
                _vk.Dispatch(_kEmbedB[QIdx(w.EmbdType)], _bEmbedSet, new uint[] { (uint)dim, (uint)b }, (uint)b);
            }
            if (_hasHc)
            {
                _vk.Dispatch(_kHcBroadcast!, _bHcBroadcastSet, new uint[] { (uint)_hcCount, (uint)dim }, (uint)((_hcDim + 255) / 256), (uint)b);
            }

            uint gxBDim = (uint)((b * dim + 255) / 256);
            uint gxCh = (uint)((ch + 255) / 256);
            uint gyB16 = (uint)((b + 15) / 16);
            bool profGdnDone = false, profAttnDone = false;
            double MarkProfile(ref long t0)
            {
                _vk.SubmitAndWait();
                double ms = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                _vk.Begin();
                t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                return ms;
            }

            for (int l = 0; l < _batchMeta.Count; l++)
            {
                var m = _batchMeta[l];
                bool profLayer = _vkBatchProfile && !_vkBatchProfileDone && !captureSnaps && b >= 32 &&
                    ((m.IsGdn && !profGdnDone) || (!m.IsGdn && !profAttnDone));
                long pt0 = 0;
                double pAttnPrep = 0, pQkv = 0, pAlphaBeta = 0, pGdnRec = 0, pAttnOut = 0, pRouter = 0, pTopkGrp = 0, pSh = 0, pMoeGu = 0, pMoeDn = 0, pMoeComb = 0;
                if (profLayer)
                {
                    _vk.SubmitAndWait();
                    _vk.Begin();
                    pt0 = System.Diagnostics.Stopwatch.GetTimestamp();
                }
                if (m.HasPle)
                {
                    if (_pleGpuLayers != null)
                    {
                        DispatchPleGpuBatchStep(l, b, captureSnaps, captureLastSlot);
                    }
                    else
                    {
                        _vk.SubmitAndWait();
                        ExecutePleHostBatchStep(l, chunkTokens, ref pleEmbsPrepared);
                        _vk.Begin();
                    }
                }

                if (m.UseHc)
                {
                    DispatchHcReadBatch(m, isAttn: true, b, epsBits);
                }
                else if (m.AttnNorm != null)
                {
                    _vk.Dispatch(_kRms, m.BAttnNormSet, new uint[] { (uint)dim, (uint)b, epsBits }, (uint)b);
                }
                else
                {
                    _vk.Dispatch(_kCopy, _bCopyBXToBNorm, new uint[] { (uint)(b * dim), 0u, 0u }, gxBDim);
                }

                if (m.IsGdn)
                {
                    if (NeedsQ8Batch(m.Qkv, b) || NeedsQ8Batch(m.Gate, b)) DispatchQuantQ8(_bNormQ8Set, dim, b);
                    DispatchMatBatch(m.Qkv!, m.BQkvSet, m.BQkvTrl, b);
                    if (m.QkvBias != null) DispatchBiasBatch(m.BQkvBiasSet, ch, b);
                    DispatchMatBatch(m.Gate!, m.BGateSet, m.BGateTrl, b, reusePrism: CanReusePrismBatch(m.Qkv, m.Gate, b));
                    if (profLayer) pQkv = MarkProfile(ref pt0);
                    _vk.Dispatch(_kF32Mm, m.BAlphaSet, new uint[] { (uint)dim, (uint)nV, (uint)b }, (uint)((nV + 3) / 4), gyB16);
                    _vk.Dispatch(_kF32Mm, m.BBetaSet, new uint[] { (uint)dim, (uint)nV, (uint)b }, (uint)((nV + 3) / 4), gyB16);
                    if (profLayer) pAlphaBeta = MarkProfile(ref pt0);

                    if (useTreeWy && m.BConvTreeSnapSet != IntPtr.Zero && m.BTreeWyVerifySet != IntPtr.Zero)
                    {
                        _vk.Dispatch(_kConvTreeSnap!, m.BConvTreeSnapSet, new uint[] { (uint)ch, (uint)b, (uint)b }, gxCh);
                        _vk.Dispatch(_kL2B, m.BL2Set, new uint[] { (uint)nK, (uint)ch }, (uint)nK, (uint)b);
                        _vk.Dispatch(_kTreeWyVerify!, m.BTreeWyVerifySet, new uint[] { (uint)nK, (uint)nV, (uint)ch, (uint)b, 0u }, (uint)nV, 4u);
                    }
                    else if (usePackedSnap && m.BConvChunkSnapSet != IntPtr.Zero && m.BRecChunkSnapSet != IntPtr.Zero)
                    {
                        uint snapCount = captureLastSlot ? (uint)b : (uint)(b - 1);
                        _vk.Dispatch(_kConvChunkSnap!, m.BConvChunkSnapSet, new uint[] { (uint)ch, (uint)b, snapCount }, gxCh);
                        _vk.Dispatch(_kL2B, m.BL2Set, new uint[] { (uint)nK, (uint)ch }, (uint)nK, (uint)b);
                        var recSnapK = _verifyRecSnapIsF16 ? _kRecChunkSnapF16! : _kRecChunkSnap!;
                        _vk.Dispatch(recSnapK, m.BRecChunkSnapSet, new uint[] { (uint)nK, (uint)nV, (uint)ch, (uint)b, snapCount }, (uint)nV, 4u);
                    }
                    else if (!captureSnaps && _kConvChunk != null && _kRecChunk != null && b > 1)
                    {
                        _vk.Dispatch(_kConvChunk, m.BConvChunkSet, new uint[] { (uint)ch, (uint)b }, gxCh);
                        _vk.Dispatch(_kL2B, m.BL2Set, new uint[] { (uint)nK, (uint)ch }, (uint)nK, (uint)b);
                        if (b >= 16 && _enableVkGdnC16 && _kRecChunkWy16 != null && m.BRecChunkWy16Set != IntPtr.Zero)
                        {
                            _vk.Dispatch(_kRecChunkWy16, m.BRecChunkWy16Set, new uint[] { (uint)nK, (uint)nV, (uint)ch, (uint)b }, (uint)(2 * nV), 1u);
                        }
                        else
                        {
                            _vk.Dispatch(_kRecChunk, m.BRecChunkSet, new uint[] { (uint)nK, (uint)nV, (uint)ch, (uint)b }, (uint)nV, 4u);
                        }
                    }
                    else
                    {
                        for (int t = 0; t < b; t++)
                        {
                            _vk.Dispatch(_kConvB, m.BConvSet, new uint[] { (uint)ch, (uint)t }, gxCh);
                            if (captureSnaps && (t < b - 1 || captureLastSlot))
                            {
                                _vk.CopyBuffer(m.ConvState!, _verifyConvSlots![t][l]!);
                            }
                        }
                        _vk.Dispatch(_kL2B, m.BL2Set, new uint[] { (uint)nK, (uint)ch }, (uint)nK, (uint)b);
                        for (int t = 0; t < b; t++)
                        {
                            _vk.Dispatch(_kRecB, m.BRecSet, new uint[] { (uint)nK, (uint)nV, (uint)ch, (uint)t }, (uint)nV);
                            if (captureSnaps && (t < b - 1 || captureLastSlot))
                            {
                                _vk.CopyBuffer(m.RecState!, _verifyRecSlots![t][l]!);
                            }
                        }
                    }

                    _vk.Dispatch(_kRms, m.BSsmNormSet, new uint[] { (uint)StateDim, (uint)(b * nV), epsBits }, (uint)(b * nV));
                    _vk.Dispatch(gdnGateKernel, m.BSwiGdnSet, new uint[] { (uint)(b * inner) }, (uint)((b * inner + 255) / 256));
                    if (profLayer) pGdnRec = MarkProfile(ref pt0);
                    if (NeedsQ8Batch(m.OutW, b)) DispatchQuantQ8(_bGatedQ8Set, inner, b);
                    DispatchMatBatch(m.OutW!, m.BOutSet, m.BOutTrl, b);
                    if (m.UseHc)
                    {
                        _vk.Dispatch(_kHcWrite!, _bHcWriteSet, new uint[] { (uint)_hcCount, (uint)dim, hcWriteWeightBits }, gxDim, (uint)b);
                    }
                    else
                    {
                        _vk.Dispatch(_kAdd, _bAddProjSet, new uint[] { (uint)(b * dim) }, gxBDim);
                    }
                    if (profLayer) pAttnOut = MarkProfile(ref pt0);
                }
                else
                {
                    if (NeedsQ8Batch(m.QW, b) || NeedsQ8Batch(m.KW, b) || NeedsQ8Batch(m.VW, b)) DispatchQuantQ8(_bNormQ8Set, dim, b);
                    DispatchMatBatch(m.QW!, m.BQSet, m.BQTrl, b);
                    DispatchMatBatch(m.KW!, m.BKSet, m.BKTrl, b, reusePrism: CanReusePrismBatch(m.QW, m.KW, b));
                    Mat? prismPrevV = m.KW!.PrismHadamard ? m.KW : m.QW;
                    DispatchMatBatch(m.VW!, m.BVSet, m.BVTrl, b, reusePrism: CanReusePrismBatch(prismPrevV, m.VW, b));
                    if (m.QBias != null) DispatchBiasBatch(m.BQBiasSet, 2 * qDim, b);
                    if (m.KBias != null) DispatchBiasBatch(m.BKBiasSet, kvDim, b);
                    if (m.VBias != null) DispatchBiasBatch(m.BVBiasSet, kvDim, b);

                    _vk.Dispatch(
                        _kPrep,
                        m.BPrepSet,
                        new uint[] { (uint)chunkPos, (uint)nH, (uint)nKv, (uint)_maxSeq, (uint)w.RopeDimensionCount, epsBits, freqBits },
                        (uint)(nH + 2 * nKv),
                        (uint)b);

                    if (m.IsQsa && _qsaIndexers?[l] is QsaSparseAttentionIndexer qsa)
                    {
                        if (chunkPos + b <= qsa.MaxSelectionWidth)
                        {
                            _vk.Dispatch(
                                _kCopy,
                                _bQsaCopySet,
                                new uint[] { (uint)(b * dim), 0u, (uint)(m.QsaSlot * _batchMax * dim) },
                                gxBDim);
                            _pendingBatchQsaSlots.Add((l, m.QsaSlot, chunkPos, b));
                            _vk.Dispatch(
                                _kDec,
                                m.BDecSet,
                                new uint[] { (uint)(chunkPos + 1), (uint)nH, (uint)nKv, (uint)_maxSeq, scaleBits },
                                (uint)nH,
                                (uint)b);
                        }
                        else
                        {
                            _vk.SubmitAndWait();
                            fixed (float* pNormHost = _bQsaNormSingleHost!)
                            {
                                _bNorm!.DownloadTo(pNormHost, (long)b * dim * sizeof(float));
                                uint gxQ = (uint)((qDim + 255) / 256);
                                for (int t = 0; t < b; t++)
                                {
                                    var chosen = SelectQsaDecodeFromHostNorm(l, chunkPos + t, pNormHost + (long)t * dim, m.QsaDenseOp!, m.QsaSparseOp!);
                                    if (captureSnaps && _verifyQsaSlots != null && (t < b - 1 || captureLastSlot))
                                    {
                                        qsa.SaveState(_verifyQsaSlots[t][m.QsaSlot]);
                                    }
                                    _vk.Begin();
                                    _vk.Dispatch(_kCopy, _bCopyBQToGQ, new uint[] { (uint)qDim, (uint)(t * qDim), 0u }, gxQ);
                                    _vk.Dispatch(_kCopy, _bCopyBGateToGGate, new uint[] { (uint)qDim, (uint)(t * qDim), 0u }, gxQ);
                                    _vk.Dispatch(chosen.K, chosen.Set, chosen.Push, chosen.Gx, chosen.Gy);
                                    _vk.Dispatch(_kCopy, _bCopyGAttnOutToBAttnOut, new uint[] { (uint)qDim, 0u, (uint)(t * qDim) }, gxQ);
                                    _vk.SubmitAndWait();
                                }
                            }
                            _vk.Begin();
                        }
                    }
                    else if (b >= 16 && _kDecFlash != null && m.BDecFlashSet != IntPtr.Zero)
                    {
                        _vk.Dispatch(
                            _kDecFlash,
                            m.BDecFlashSet,
                            new uint[] { (uint)(chunkPos + 1), (uint)b, (uint)nH, (uint)nKv, (uint)_maxSeq, scaleBits },
                            (uint)nH,
                            (uint)((b + 7) / 8));
                    }
                    else
                    {
                        _vk.Dispatch(
                            _kDec,
                            m.BDecSet,
                            new uint[] { (uint)(chunkPos + 1), (uint)nH, (uint)nKv, (uint)_maxSeq, scaleBits },
                            (uint)nH,
                            (uint)b);
                    }

                    if (NeedsQ8Batch(m.OW, b)) DispatchQuantQ8(_bAttnOutQ8Set, qDim, b);
                    DispatchMatBatch(m.OW!, m.BOSet, m.BOTrl, b);
                    if (m.OBias != null) DispatchBiasBatch(m.BOBiasSet, dim, b);
                    if (m.UseHc)
                    {
                        _vk.Dispatch(_kHcWrite!, _bHcWriteSet, new uint[] { (uint)_hcCount, (uint)dim, hcWriteWeightBits }, gxDim, (uint)b);
                    }
                    else
                    {
                        _vk.Dispatch(_kAdd, _bAddProjSet, new uint[] { (uint)(b * dim) }, gxBDim);
                    }
                    if (profLayer) pAttnPrep = MarkProfile(ref pt0);
                }

                // FFN
                if (m.UseHc)
                {
                    DispatchHcReadBatch(m, isAttn: false, b, epsBits);
                }
                else if (m.FfnNorm != null)
                {
                    _vk.Dispatch(_kRms, m.BFfnNormSet, new uint[] { (uint)dim, (uint)b, epsBits }, (uint)b);
                }
                else
                {
                    _vk.Dispatch(_kCopy, _bCopyBXToBNorm, new uint[] { (uint)(b * dim), 0u, 0u }, gxBDim);
                }

                if (m.IsMoe)
                {
                    bool useBatchedMoe = m.CanBatchMoe && (b * _moeTopK) <= 4096;
                    uint pCount = (uint)(b * _moeTopK);
                    bool needNormQ8 = NeedsQ8Batch(m.MoeSgW, b) || NeedsQ8Batch(m.MoeSuW, b) ||
                        (useBatchedMoe && (CanUseMoeQ8(m.MoeGateExps!.Type, dim, pCount) || CanUseMoeQ8(m.MoeUpExps!.Type, dim, pCount)));
                    if (_enableVkSharedOverlap && needNormQ8)
                        DispatchQuantQ8(_bNormQ8Set, dim, b);

                    _vk.Dispatch(_kF32Mm, m.BRouterSet, new uint[] { (uint)dim, (uint)_moeE, (uint)b }, (uint)((_moeE + 3) / 4), gyB16);
                    if (profLayer) pRouter = MarkProfile(ref pt0);
                    if (!_enableVkSharedOverlap && needNormQ8)
                        DispatchQuantQ8(_bNormQ8Set, dim, b);

                    if (useBatchedMoe)
                    {
                        uint maxGroups = (uint)Math.Min((int)pCount, Math.Max(1, _moeE));
                        bool shInNeedsQ8 = NeedsQ8Batch(m.MoeSgW, b) || NeedsQ8Batch(m.MoeSuW, b) ||
                            (m.MoeSgW?.PrismHadamard == true && ShouldUsePrismQ8Batch(m.MoeSgW, b)) ||
                            (m.MoeSuW?.PrismHadamard == true && ShouldUsePrismQ8Batch(m.MoeSuW, b)) ||
                            m.MoeSgW?.Trellis != null || m.MoeSuW?.Trellis != null;
                        bool shGuDispatched = false;
                        if (_enableVkSharedOverlap && !shInNeedsQ8)
                        {
                            DispatchMatBatch(m.MoeSgW!, m.BSgSet, m.BSgTrl, b);
                            DispatchMatBatch(m.MoeSuW!, m.BSuSet, m.BSuTrl, b, reusePrism: CanReusePrismBatch(m.MoeSgW, m.MoeSuW, b));
                            shGuDispatched = true;
                        }

                        _vk.Dispatch(_kTopkB!, m.BMoeTopkSet, new uint[] { (uint)_moeE, (uint)_moeTopK, w.NormTopK ? 1u : 0u }, (uint)b);
                        if (_enableVkSharedOverlap && !shGuDispatched)
                        {
                            DispatchMatBatch(m.MoeSgW!, m.BSgSet, m.BSgTrl, b);
                            DispatchMatBatch(m.MoeSuW!, m.BSuSet, m.BSuTrl, b, reusePrism: CanReusePrismBatch(m.MoeSgW, m.MoeSuW, b));
                            shGuDispatched = true;
                        }
                        _vk.Dispatch(_kMoeGroup!, m.BMoeGroupSet, new uint[] { pCount, (uint)_moeTopK }, 1u);
                        if (profLayer) pTopkGrp = MarkProfile(ref pt0);

                        // Consume _bNormQ8 across both shared and routed gate/up projections before _bSAct overwrites _bQ8Q/_bQ8D.
                        if (!shGuDispatched)
                        {
                            DispatchMatBatch(m.MoeSgW!, m.BSgSet, m.BSgTrl, b);
                            DispatchMatBatch(m.MoeSuW!, m.BSuSet, m.BSuTrl, b);
                        }
                        if (profLayer) pSh = MarkProfile(ref pt0);
                        bool moeActQuantized = false;
                        if (m.BMoeGuSwiQ8Set != IntPtr.Zero &&
                            CanUseMoeQ8Dp4aGuSwigluQ8(m.MoeGateExps!.Type, m.MoeUpExps!.Type, m.MoeGateSlice, m.MoeUpSlice, dim, _moeF, pCount, maxGroups) &&
                            CanUseMoeQ8(m.MoeDownExps!.Type, _moeF, pCount))
                        {
                            bool use32 = pCount > 20u * Math.Max(1u, maxGroups) && m.BMoeGuSwiQ8_32Set != IntPtr.Zero;
                            var kGuQ8 = use32
                                ? _kQmmMoeDp4aGuSwigluQ8_32[QIdx(m.MoeGateExps.Type)]!
                                : _kQmmMoeDp4aGuSwigluQ8[QIdx(m.MoeGateExps.Type)]!;
                            IntPtr guQ8Set = use32 ? m.BMoeGuSwiQ8_32Set : m.BMoeGuSwiQ8Set;
                            _vk.Dispatch(kGuQ8, guQ8Set,
                                new uint[] { (uint)dim, (uint)_moeF, (uint)m.MoeGateSlice, 0u },
                                (uint)((_moeF + 63) / 64), maxGroups, 1u);
                            moeActQuantized = true;
                            if (profLayer) pMoeGu = MarkProfile(ref pt0);
                        }
                        else if (m.BMoeGuSwi32Set != IntPtr.Zero &&
                            CanUseMoeQ8Dp4aGuSwiglu32(m.MoeGateExps!.Type, m.MoeUpExps!.Type, m.MoeGateSlice, m.MoeUpSlice, dim, pCount, maxGroups))
                        {
                            _vk.Dispatch(_kQmmMoeDp4aGuSwiglu32[QIdx(m.MoeGateExps.Type)]!, m.BMoeGuSwi32Set,
                                new uint[] { (uint)dim, (uint)_moeF, (uint)m.MoeGateSlice, 0u },
                                (uint)((_moeF + 63) / 64), maxGroups, 1u);
                            if (profLayer) pMoeGu = MarkProfile(ref pt0);
                        }
                        else if (m.BMoeGuSwiSet != IntPtr.Zero &&
                            CanUseMoeQ8Dp4aGuSwiglu(m.MoeGateExps!.Type, m.MoeUpExps!.Type, m.MoeGateSlice, m.MoeUpSlice, dim, pCount, maxGroups))
                        {
                            _vk.Dispatch(_kQmmMoeDp4aGuSwiglu[QIdx(m.MoeGateExps.Type)]!, m.BMoeGuSwiSet,
                                new uint[] { (uint)dim, (uint)_moeF, (uint)m.MoeGateSlice, 0u },
                                (uint)((_moeF + 63) / 64), maxGroups, 1u);
                            if (profLayer) pMoeGu = MarkProfile(ref pt0);
                        }
                        else
                        {
                            DispatchMoeGrouped(m.MoeGateExps!.Type, m.BMoeGateSet, dim, _moeF, (uint)m.MoeGateSlice, 0u, maxGroups, pCount);
                            DispatchMoeGrouped(m.MoeUpExps!.Type, m.BMoeUpSet, dim, _moeF, (uint)m.MoeUpSlice, 0u, maxGroups, pCount);
                            if (profLayer) pMoeGu = MarkProfile(ref pt0);

                            if (m.BMoeSwiQ8Set != IntPtr.Zero && CanUseMoeQ8(m.MoeDownExps!.Type, _moeF, pCount))
                            {
                                _vk.Dispatch(_kSwiQ8!, m.BMoeSwiQ8Set, new uint[] { pCount * (uint)_moeF }, (uint)(((pCount * (uint)(_moeF >> 5)) + 31u) / 32u));
                                moeActQuantized = true;
                            }
                            else
                            {
                                _vk.Dispatch(_kSwi, m.BMoeSwiSet, new uint[] { pCount * (uint)_moeF }, (pCount * (uint)_moeF + 255u) / 256u);
                            }
                        }

                        if (m.BSwiShQ8Set != IntPtr.Zero && NeedsQ8Batch(m.MoeSdW, b))
                        {
                            _vk.Dispatch(_kSwiQ8!, m.BSwiShQ8Set, new uint[] { (uint)(b * m.MoeSharedFfnDim) }, (uint)(((b * (m.MoeSharedFfnDim >> 5)) + 31) / 32));
                        }
                        else
                        {
                            _vk.Dispatch(_kSwi, m.BSwiShSet, new uint[] { (uint)(b * m.MoeSharedFfnDim) }, (uint)((b * m.MoeSharedFfnDim + 255) / 256));
                            if (NeedsQ8Batch(m.MoeSdW, b)) DispatchQuantQ8(_bSActQ8Set, m.MoeSharedFfnDim, b);
                        }
                        if (!moeActQuantized && CanUseMoeQ8(m.MoeDownExps!.Type, _moeF, pCount)) DispatchQuantQ8(_bMoeActQ8Set, _moeF, (int)pCount);

                        DispatchMatBatch(m.MoeSdW!, m.BSdSet, m.BSdTrl, b);
                        if (profLayer) pSh += MarkProfile(ref pt0);
                        DispatchMoeGrouped(m.MoeDownExps!.Type, m.BMoeDownSet, _moeF, dim, (uint)m.MoeDownSlice, 1u, maxGroups, pCount);
                        if (profLayer) pMoeDn = MarkProfile(ref pt0);
                        _vk.Dispatch(_kCombB!, m.BMoeCombSet, new uint[] { (uint)dim, (uint)_moeTopK, m.MoeHasShGate ? 1u : 0u, m.UseHc ? 1u : 0u }, gxDim, (uint)b);
                        if (profLayer) pMoeComb = MarkProfile(ref pt0);
                    }
                    else if (m.CanTieredBatchMoe)
                    {
                        _vk.Dispatch(_kTopkB!, m.BMoeTopkSet, new uint[] { (uint)_moeE, (uint)_moeTopK, w.NormTopK ? 1u : 0u }, (uint)b);
                        DispatchMatBatch(m.MoeSgW!, m.BSgSet, m.BSgTrl, b);
                        DispatchMatBatch(m.MoeSuW!, m.BSuSet, m.BSuTrl, b);
                        if (m.BSwiShQ8Set != IntPtr.Zero && NeedsQ8Batch(m.MoeSdW, b))
                        {
                            _vk.Dispatch(_kSwiQ8!, m.BSwiShQ8Set, new uint[] { (uint)(b * m.MoeSharedFfnDim) }, (uint)(((b * (m.MoeSharedFfnDim >> 5)) + 31) / 32));
                        }
                        else
                        {
                            _vk.Dispatch(_kSwi, m.BSwiShSet, new uint[] { (uint)(b * m.MoeSharedFfnDim) }, (uint)((b * m.MoeSharedFfnDim + 255) / 256));
                            if (NeedsQ8Batch(m.MoeSdW, b)) DispatchQuantQ8(_bSActQ8Set, m.MoeSharedFfnDim, b);
                        }
                        DispatchMatBatch(m.MoeSdW!, m.BSdSet, m.BSdTrl, b);
                        _vk.SubmitAndWait();
                        ExecuteTieredBatchMoeLayer(m.LayerIdx, b);
                        _vk.Begin();
                        _vk.Dispatch(_kCombB!, m.BMoeCombSet, new uint[] { (uint)dim, (uint)_moeTopK, m.MoeHasShGate ? 1u : 0u, m.UseHc ? 1u : 0u }, gxDim, (uint)b);
                    }
                    else
                    {
                        DispatchMatBatch(m.MoeSgW!, m.BSgSet, m.BSgTrl, b);
                        DispatchMatBatch(m.MoeSuW!, m.BSuSet, m.BSuTrl, b);
                        if (m.BSwiShQ8Set != IntPtr.Zero && NeedsQ8Batch(m.MoeSdW, b))
                        {
                            _vk.Dispatch(_kSwiQ8!, m.BSwiShQ8Set, new uint[] { (uint)(b * m.MoeSharedFfnDim) }, (uint)(((b * (m.MoeSharedFfnDim >> 5)) + 31) / 32));
                        }
                        else
                        {
                            _vk.Dispatch(_kSwi, m.BSwiShSet, new uint[] { (uint)(b * m.MoeSharedFfnDim) }, (uint)((b * m.MoeSharedFfnDim + 255) / 256));
                            if (NeedsQ8Batch(m.MoeSdW, b)) DispatchQuantQ8(_bSActQ8Set, m.MoeSharedFfnDim, b);
                        }
                        DispatchMatBatch(m.MoeSdW!, m.BSdSet, m.BSdTrl, b);
                        for (int t = 0; t < b; t++)
                        {
                            _vk.Dispatch(_kCopy, _bCopyBNormToGNorm, new uint[] { (uint)dim, (uint)(t * dim), 0u }, gxDim);
                            _vk.Dispatch(_kCopy, _bCopyBRouterToGRouter, new uint[] { (uint)_moeE, (uint)(t * _moeE), 0u }, (uint)((_moeE + 255) / 256));
                            _vk.Dispatch(_kCopy, _bCopyBSdToGSd, new uint[] { (uint)dim, (uint)(t * dim), 0u }, gxDim);
                            for (int oi = 0; oi < m.MoeRoutedCount; oi++)
                            {
                                var op = _layerOps[m.MoeRoutedStart + oi];
                                DispatchOp(op, chunkPos + t);
                            }
                            if (m.UseHc)
                            {
                                _vk.Dispatch(_kCopy, _bZeroGProj, new uint[] { (uint)dim, 0u, 0u }, gxDim);
                                var comb = m.MoeCombineProjOp!;
                                _vk.Dispatch(comb.K, comb.Set, comb.Push, comb.Gx, comb.Gy);
                                _vk.Dispatch(_kCopy, _bCopyGProjToBProj, new uint[] { (uint)dim, 0u, (uint)(t * dim) }, gxDim);
                            }
                            else
                            {
                                _vk.Dispatch(_kCopy, _bCopyBXToGX, new uint[] { (uint)dim, (uint)(t * dim), 0u }, gxDim);
                                var comb = m.MoeCombineXOp!;
                                _vk.Dispatch(comb.K, comb.Set, comb.Push, comb.Gx, comb.Gy);
                                _vk.Dispatch(_kCopy, _bCopyGXToBX, new uint[] { (uint)dim, 0u, (uint)(t * dim) }, gxDim);
                            }
                        }
                    }

                    if (m.UseHc)
                    {
                        _vk.Dispatch(_kHcWrite!, _bHcWriteSet, new uint[] { (uint)_hcCount, (uint)dim, hcWriteWeightBits }, gxDim, (uint)b);
                    }
                }
                else
                {
                    if (NeedsQ8Batch(m.GW, b) || NeedsQ8Batch(m.UW, b)) DispatchQuantQ8(_bNormQ8Set, dim, b);
                    DispatchMatBatch(m.GW!, m.BGSet, m.BGTrl, b);
                    DispatchMatBatch(m.UW!, m.BUSet, m.BUTrl, b, reusePrism: CanReusePrismBatch(m.GW, m.UW, b));
                    if (m.GBias != null) DispatchBiasBatch(m.BGBiasSet, m.FfnDim, b);
                    if (m.UBias != null) DispatchBiasBatch(m.BUBiasSet, m.FfnDim, b);
                    if (m.GBias == null && m.UBias == null && m.BSwiFfnQ8Set != IntPtr.Zero && NeedsQ8Batch(m.DW, b))
                    {
                        _vk.Dispatch(_kSwiQ8!, m.BSwiFfnQ8Set, new uint[] { (uint)(b * m.FfnDim) }, (uint)(((b * (m.FfnDim >> 5)) + 31) / 32));
                    }
                    else
                    {
                        _vk.Dispatch(_kSwi, m.BSwiFfnSet, new uint[] { (uint)(b * m.FfnDim) }, (uint)((b * m.FfnDim + 255) / 256));
                        if (NeedsQ8Batch(m.DW, b)) DispatchQuantQ8(_bActQ8Set, m.FfnDim, b);
                    }
                    DispatchMatBatch(m.DW!, m.BDSet, m.BDTrl, b);
                    if (m.UseHc)
                    {
                        _vk.Dispatch(_kHcWrite!, _bHcWriteSet, new uint[] { (uint)_hcCount, (uint)dim, hcWriteWeightBits }, gxDim, (uint)b);
                    }
                    else
                    {
                        _vk.Dispatch(_kAdd, _bAddProjSet, new uint[] { (uint)(b * dim) }, gxBDim);
                    }
                }

                if (profLayer)
                {
                    if (m.IsGdn) profGdnDone = true; else profAttnDone = true;
                    double totL = pAttnPrep + pQkv + pAlphaBeta + pGdnRec + pAttnOut + pRouter + pTopkGrp + pSh + pMoeGu + pMoeDn + pMoeComb;
                    GlacierDiagnostics.LogInformation(
                        $"[VK Batch Profile b={b} L{l} ({(m.IsGdn ? "GDN" : "Attn")})]: total={totL:F2}ms | QkvGate={pQkv:F2} AB={pAlphaBeta:F2} GdnRec={pGdnRec:F2} Out={pAttnOut:F2} AttnFull={pAttnPrep:F2} | Router={pRouter:F2} TopkGrp={pTopkGrp:F2} Sh={pSh:F2} MoeGU={pMoeGu:F2} MoeDn={pMoeDn:F2} Comb={pMoeComb:F2}");
                    if (profGdnDone && profAttnDone) _vkBatchProfileDone = true;
                }

                // Flush periodically on deep / Trellis models so a single vkQueueSubmit never trips WDDM / AMDGPU CS watchdogs.
                bool isWin = OperatingSystem.IsWindows();
                bool needFlush = (_w.HasTrellisWeights && isWin && b >= 32 && (l & 1) == 1) ||
                                 (_w.HasTrellisWeights && isWin && b >= 16 && (l & 3) == 3) ||
                                 (_w.HasTrellisWeights && !isWin && b >= 16 && (l & 7) == 7) ||
                                 (b >= 128 && _batchMeta.Count >= 48 && (l & 3) == 3) ||
                                 (b >= 32 && _batchMeta.Count >= 16 && (l & 7) == 7);
                if (needFlush && l + 1 < _batchMeta.Count)
                {
                    _vk.SubmitAndWait();
                    _vk.Begin();
                }
            }

            RecordGpuHiddenHistoryBatch(startPos + offset, b);

            if (isLastChunk)
            {
                if (computeAllDeviceLogits)
                {
                    DispatchFinalOutputBatch(b, epsBits, gxDim, gxBDim);
                    _vk.Dispatch(_kCopy, _bCopyBXToGX, new uint[] { (uint)dim, (uint)((b - 1) * dim), 0u }, gxDim);
                }
                else
                {
                    if (_hasHc)
                    {
                        _vk.Dispatch(_kCopy, _bCopyBHcRToGHcR, new uint[] { (uint)_hcDim, (uint)((b - 1) * _hcDim), 0u }, (uint)((_hcDim + 255) / 256));
                    }
                    else
                    {
                        _vk.Dispatch(_kCopy, _bCopyBXToGX, new uint[] { (uint)dim, (uint)((b - 1) * dim), 0u }, gxDim);
                    }
                    if (wantLogits)
                    {
                        Run(_finalOps, tokens[^1], startPos + tokens.Length - 1);
                        _logitsBufferStale = false;
                    }
                }
            }

            bool fusedBatchArgmax = isLastChunk && !verifyArgmaxOut.IsEmpty && tokens.Length <= 8;
            if (fusedBatchArgmax)
            {
                _deviceSampler ??= new VulkanDeviceSampler(_vk);
                _deviceSampler.EnqueueArgMaxBatch(_bVerifyLogits!, tokens.Length, _vocab);
            }

            _vk.SubmitAndWait();
            FlushDeferredBatchQsaKeys(captureSnaps, captureLastSlot);
            CapturePlePrevTokenSnapshotsAndPush(chunkTokens, captureSnaps, captureLastSlot);
            offset += b;
        }
        }
        finally
        {
            EndPleBatchPrefill();
        }

        if (captureSnaps)
        {
            _verifyCapturedSteps = tokens.Length;
            _lastVerifyUsedTreeWy = useTreeWy;
            _pendingTreeWyCommitSteps = useTreeWy ? tokens.Length : 0;
            _lastVerifyUsedPacked = usePackedSnap;
            if (perStepSnapshots != null && StateSnapshotBytes > 0)
            {
                for (int t = 0; t < tokens.Length && t < perStepSnapshots.Length; t++)
                {
                    if (perStepSnapshots[t] == null) continue;
                    CopyCapturedSlotToHost(t, perStepSnapshots[t]);
                }
            }
        }

        if (!verifyArgmaxOut.IsEmpty)
        {
            _deviceSampler ??= new VulkanDeviceSampler(_vk);
            if (tokens.Length <= 8)
                _deviceSampler.ReadArgMaxBatchResult(tokens.Length, verifyArgmaxOut);
            else
                _deviceSampler.ArgMaxBatch(_bVerifyLogits!, tokens.Length, _vocab, verifyArgmaxOut);
            _lastHiddenDirty = true;
        }
        else if (computeAllTokenLogits)
        {
            fixed (float* pAll = _hostVerifyLogits) _vk.DownloadDeviceBuffer(_bVerifyLogits!, pAll, (long)tokens.Length * _vocab * 4L);
            for (int t = 0; t < tokens.Length; t++)
            {
                _hostVerifyLogits.AsSpan(t * _vocab, _vocab).CopyTo(logitsOut.Slice(t * vocabStride, _vocab));
            }
            fixed (float* pHid = _lastHidden) _vk.DownloadDeviceBuffer(_gX, pHid, (long)_dim * 4);
            _lastHiddenDirty = false;
        }
        else if (computeLastLogitOnly && downloadLogits)
        {
            fixed (float* p = logitsOut) _vk.DownloadDeviceBuffer(_gLogits, p, (long)_vocab * 4);
            fixed (float* pHid = _lastHidden) _vk.DownloadDeviceBuffer(_gX, pHid, (long)_dim * 4);
            _lastHiddenDirty = false;
        }
        else
        {
            _lastHiddenDirty = true;
        }
    }

}
