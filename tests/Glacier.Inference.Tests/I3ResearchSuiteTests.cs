namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Milestone I3 hardware-gated verification tests (Research #6 + #7 + #8 + #10):
/// (1) Research #7: CudaSageAttention2 SmoothK INT8 dp4a + SmoothV causal GQA prefill vs exact FP32 attention
/// (2) Research #6: CudaEagle3DraftHead GPU P-EAGLE parallel multi-step fusion + LM-head vs CPU Eagle3FusionDraftHead
/// (3) Research #8: FlatQuant Kronecker rotation (P_L ⊗ P_R) + frozen #304 STRIXE2 SoA HTQ2 (2.25 bpw) parser &amp; CUDA GEMV
/// (4) Research #10: RamTieredQsaKvPool Quest page-level min/max upper-bound pruning + MFlashKV 2-layer async lookahead
/// </summary>
[Collection("SequentialGpu")]
public sealed unsafe class I3ResearchSuiteTests
{
    private readonly ITestOutputHelper _output;

    public I3ResearchSuiteTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void Research7_CudaSageAttention2_SmoothKInt8Dp4a_MatchesExactFp32Attention()
    {
        if (!GpuContext.IsSupported) return;

        const int seqQ = 48;
        const int seqK = 96;
        const int nHeadsQ = 8;
        const int nHeadsKv = 2;
        const int headDim = 128;
        const int queryOffset = seqK - seqQ;

        var rng = new Random(20261226);
        float[] q = new float[seqQ * nHeadsQ * headDim];
        float[] k = new float[seqK * nHeadsKv * headDim];
        float[] v = new float[seqK * nHeadsKv * headDim];

        // Inject realistic outlier channel bias in K and V to exercise SmoothK & SmoothV!
        float[] kBias = new float[nHeadsKv * headDim];
        float[] vBias = new float[nHeadsKv * headDim];
        for (int i = 0; i < kBias.Length; i++)
        {
            kBias[i] = (i % 7 == 0) ? 6.5f : (float)((rng.NextDouble() * 2.0 - 1.0) * 0.4);
            vBias[i] = (i % 5 == 0) ? -4.0f : (float)((rng.NextDouble() * 2.0 - 1.0) * 0.3);
        }

        for (int i = 0; i < q.Length; i++) q[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.8);
        for (int t = 0; t < seqK; t++)
        {
            int row = t * nHeadsKv * headDim;
            for (int i = 0; i < nHeadsKv * headDim; i++)
            {
                k[row + i] = kBias[i] + (float)((rng.NextDouble() * 2.0 - 1.0) * 0.7);
                v[row + i] = vBias[i] + (float)((rng.NextDouble() * 2.0 - 1.0) * 0.6);
            }
        }

        // Exact FP32 reference
        float[] refOut = new float[q.Length];
        float scale = 1.0f / MathF.Sqrt(headDim);
        int groupSize = nHeadsQ / nHeadsKv;
        for (int qi = 0; qi < seqQ; qi++)
        {
            int kLimit = Math.Min(seqK, queryOffset + qi + 1);
            for (int hq = 0; hq < nHeadsQ; hq++)
            {
                int hkv = hq / groupSize;
                int qOff = (qi * nHeadsQ + hq) * headDim;
                float m = float.NegativeInfinity;
                float[] scores = new float[kLimit];
                for (int ki = 0; ki < kLimit; ki++)
                {
                    int kOff = (ki * nHeadsKv + hkv) * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += q[qOff + d] * k[kOff + d];
                    float s = dot * scale;
                    scores[ki] = s;
                    if (s > m) m = s;
                }
                float l = 0f;
                for (int ki = 0; ki < kLimit; ki++)
                {
                    scores[ki] = MathF.Exp(scores[ki] - m);
                    l += scores[ki];
                }
                float invL = 1.0f / l;
                for (int d = 0; d < headDim; d++)
                {
                    float acc = 0f;
                    for (int ki = 0; ki < kLimit; ki++)
                    {
                        int vOff = (ki * nHeadsKv + hkv) * headDim;
                        acc += scores[ki] * v[vOff + d];
                    }
                    refOut[qOff + d] = acc * invL;
                }
            }
        }

        float[] gpuOut = new float[q.Length];
        using var gpu = new GpuContext(0);
        using var sage = new CudaSageAttention2(gpu);
        sage.ForwardPrefill(q, k, v, gpuOut, seqQ, seqK, nHeadsQ, nHeadsKv, headDim, causal: true, queryOffset: queryOffset, smoothK: true, smoothV: true);

        AssertParity("CudaSageAttention2++ SmoothK+SmoothV INT8 dp4a", refOut, gpuOut, minCos: 0.9995f);
    }

    [Fact]
    public void Research6_CudaEagle3DraftHead_ParallelMultiStep_MatchesCpuExactReference()
    {
        if (!GpuContext.IsSupported) return;

        const int H = 256;
        const int V = 1024;
        const int K = 4; // 4 parallel P-EAGLE draft steps in 1 GPU launch!

        var rng = new Random(20261226);
        float[] fw = new float[3 * H * H];
        float[] fb = new float[H];
        float[] lm = new float[V * H];
        float[] low = new float[K * H];
        float[] mid = new float[K * H];
        float[] high = new float[K * H];

        void Fill(float[] arr, float s)
        {
            for (int i = 0; i < arr.Length; i++) arr[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * s);
        }

        Fill(fw, 0.08f); Fill(fb, 0.05f); Fill(lm, 0.07f);
        Fill(low, 0.6f); Fill(mid, 0.6f); Fill(high, 0.6f);

        var cpuHead = new Eagle3FusionDraftHead(H, V, fw, lm, fb, rmsEps: 1e-6f);
        float[] cpuFused = new float[K * H];
        float[] cpuLogits = new float[K * V];
        for (int k = 0; k < K; k++)
        {
            cpuHead.Fuse(low.AsSpan(k * H, H), mid.AsSpan(k * H, H), high.AsSpan(k * H, H), cpuFused.AsSpan(k * H, H));
            cpuHead.ComputeLogits(cpuFused.AsSpan(k * H, H), cpuLogits.AsSpan(k * V, V));
        }

        float[] gpuFused = new float[K * H];
        float[] gpuLogits = new float[K * V];
        using var gpu = new GpuContext(0);
        using var gpuHead = new CudaEagle3DraftHead(gpu, H, V, fw, lm, fb, rmsEps: 1e-6f, initialBatchCapacity: K);
        gpuHead.FuseAndProjectParallel(low, mid, high, K, gpuLogits, gpuFused);

        AssertParity("GPU P-EAGLE/EAGLE-3 Fused Hidden (K=4)", cpuFused, gpuFused, minCos: 0.999999f, maxAbsLimit: 1e-4f);
        AssertParity("GPU P-EAGLE/EAGLE-3 Parallel Logits (K=4, V=1024)", cpuLogits, gpuLogits, minCos: 0.999999f, maxAbsLimit: 2e-4f);
    }

    [Fact]
    public void Research8_FlatQuantKronecker_And_Strixe2Htq2_MatchContract304_OnCpuAndCuda()
    {
        if (!GpuContext.IsSupported) return;

        // 1. FlatQuant orthogonal Kronecker rotation invariance & GPU vs CPU parity (m=32, n=64 -> hidden=2048)
        const int m = 32;
        const int n = 64;
        const int mn = m * n;
        const int batch = 3;

        float[] pL = MakeOrthogonalMatrix(m, seed: 101);
        float[] pR = MakeOrthogonalMatrix(n, seed: 202);
        var rng = new Random(20261226);

        float[] xBatch = new float[batch * mn];
        for (int i = 0; i < xBatch.Length; i++) xBatch[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 1.5);

        float[] cpuY = new float[batch * mn];
        for (int b = 0; b < batch; b++)
            FlatQuantConfig.ApplyKroneckerRotationCpu(xBatch.AsSpan(b * mn, mn), pL, pR, m, n, cpuY.AsSpan(b * mn, mn));

        float[] gpuY = new float[batch * mn];
        using var gpu = new GpuContext(0);
        using var fqGpu = new CudaFlatQuantAndStrixe2(gpu);
        fqGpu.RotateKronecker(xBatch, pL, pR, m, n, batch, gpuY);

        AssertParity("FlatQuant Kronecker P_L * X * P_R^T (32x64=2048, B=3)", cpuY, gpuY, minCos: 0.999999f, maxAbsLimit: 1e-4f);

        // Verify exact linear absorption invariance: <W_rot, P*x> == <W, x>
        float[] wRow = new float[mn];
        float[] wRotRow = new float[mn];
        for (int i = 0; i < mn; i++) wRow[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.5);
        FlatQuantConfig.ApplyKroneckerRotationCpu(wRow, pL, pR, m, n, wRotRow);
        double dotOrig = 0, dotRot = 0;
        for (int i = 0; i < mn; i++)
        {
            dotOrig += (double)wRow[i] * xBatch[i];
            dotRot += (double)wRotRow[i] * gpuY[i];
        }
        double invErr = Math.Abs(dotOrig - dotRot);
        _output.WriteLine($"FlatQuant Absorption Invariance: dotOrig={dotOrig:F6}, dotRot={dotRot:F6}, absErr={invErr:E3}");
        Assert.True(invErr < 1e-4, $"Kronecker absorption error too high: {invErr}");

        // 2. Frozen #304 STRIXE2 container pack -> parse -> CPU vs CUDA HTQ2 (2.25 bpw) GEMV parity!
        const int dim = 256;
        const int interDim = 128;
        const int nCold = 2;
        uint[] coldIds = [7u, 42u];
        int stride = Strixe2Container.ComputeExpertStrideBytes(dim, interDim);
        byte[] containerBytes = new byte[Strixe2Container.HeaderPageBytes + nCold * stride];

        using (var ms = new MemoryStream(containerBytes))
        using (var bw = new BinaryWriter(ms, Encoding.ASCII, leaveOpen: true))
        {
            bw.Write(Encoding.ASCII.GetBytes("STRIXE2\0"));
            bw.Write(2u); // version
            bw.Write(5u); // layer_id
            bw.Write((uint)dim);
            bw.Write((uint)interDim);
            bw.Write(64u); // n_total_experts
            bw.Write(26u); // n_hot_experts
            bw.Write((uint)nCold);
            bw.Write((uint)stride);
            bw.Write((ulong)Strixe2Container.HeaderPageBytes); // hot_data_offset
            bw.Write((ulong)Strixe2Container.HeaderPageBytes); // cold_data_offset
            bw.Write(Strixe2Container.FlagHasExpertIdMap | Strixe2Container.FlagFlatQuantAbsorbed);
            foreach (uint id in coldIds) bw.Write(id);
        }

        // Populate cold slot 1 gate matrix [interDim, dim] with packed HTQ2 payload
        float[] gateWht = new float[interDim * dim];
        for (int i = 0; i < gateWht.Length; i++) gateWht[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.25);
        int gateQ2Bytes = interDim * (dim >> 2);
        int gateScBytes = interDim * (dim >> 6) * sizeof(ushort);
        int slot1Off = Strixe2Container.HeaderPageBytes + 1 * stride;
        Strixe2Container.PackHtq2Matrix(
            gateWht, interDim, dim,
            containerBytes.AsSpan(slot1Off, gateQ2Bytes),
            MemoryMarshal.Cast<byte, ushort>(containerBytes.AsSpan(slot1Off + gateQ2Bytes, gateScBytes)));

        var parsed = Strixe2Container.Parse(containerBytes);
        Assert.Equal(2u, parsed.Version);
        Assert.Equal(5u, parsed.LayerId);
        Assert.True(parsed.HasExpertIdMap);
        Assert.True(parsed.IsFlatQuantAbsorbed);
        Assert.Equal(42u, parsed.ColdExpertIds[1]);

        parsed.GetColdMatrixPlanes(coldSlot: 1, matrixIndex: 0, out var q2Plane, out var scPlane, out int rows, out int kCols);
        Assert.Equal(interDim, rows);
        Assert.Equal(dim, kCols);

        float[] xWht = new float[dim];
        for (int i = 0; i < dim; i++) xWht[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 1.2);

        float[] cpuGemv = new float[rows];
        float[] gpuGemv = new float[rows];
        Strixe2Container.GemvHtq2Cpu(q2Plane, scPlane, xWht, cpuGemv, rows, kCols);
        fqGpu.GemvStrixe2Htq2(q2Plane, scPlane, xWht, gpuGemv, rows, kCols);

        AssertParity("STRIXE2 SoA HTQ2 (2.25 bpw) CUDA vs CPU GEMV", cpuGemv, gpuGemv, minCos: 0.999999f, maxAbsLimit: 1e-4f);
    }

    [Fact]
    public void Research10_RamTieredQsaKvPool_QuestPagePruning_And_MFlashKv2LayerLookahead()
    {
        const int layers = 4;
        const int headsKv = 2;
        const int headDim = 64;
        const int pageSize = 16;
        const int maxSeqLen = 128; // 8 pages per layer
        const int residentVram = 16; // only last 16 tokens in VRAM -> pages 0..6 are spilled to Host RAM!

        using var pool = new RamTieredQsaKvPool(layers, headsKv, headDim, maxSeqLen, residentVram, KvCachePrecision.Q8_0, pageSize);

        var rng = new Random(20261226);
        float[] query = new float[headDim];
        for (int d = 0; d < headDim; d++) query[d] = (d % 2 == 0) ? 1.0f : -0.5f;

        // Store 128 tokens across layers 0..3; make page 3 (pos 48..63) strongly aligned with query, others orthogonal/negative!
        float[] kVec = new float[headsKv * headDim];
        float[] vVec = new float[headsKv * headDim];
        float[,,] allK = new float[layers, maxSeqLen, headDim];

        for (int l = 0; l < layers; l++)
        {
            for (int pos = 0; pos < maxSeqLen; pos++)
            {
                int page = pos / pageSize;
                for (int h = 0; h < headsKv; h++)
                {
                    for (int d = 0; d < headDim; d++)
                    {
                        float val = page == 3
                            ? query[d] * 1.5f + (float)((rng.NextDouble() * 2.0 - 1.0) * 0.1)
                            : -query[d] * 0.2f + (float)((rng.NextDouble() * 2.0 - 1.0) * 0.2);
                        kVec[h * headDim + d] = val;
                        vVec[h * headDim + d] = (float)(pos + l * 0.1);
                        if (h == 0) allK[l, pos, d] = val;
                    }
                }
                pool.StoreFloatToken(l, pos, kVec, vVec);
                pool.MarkVramSlot(l, pos);
            }
        }

        // 1. Verify Quest mathematical upper-bound property across EVERY page & token!
        for (int page = 0; page < pool.PagesPerLayer; page++)
        {
            float questBound = pool.ScorePageQuest(qsaLayer: 1, pageIdx: page, headKv: 0, query);
            float exactPageMax = float.NegativeInfinity;
            for (int t = page * pageSize; t < (page + 1) * pageSize; t++)
            {
                float dot = 0f;
                for (int d = 0; d < headDim; d++) dot += query[d] * allK[1, t, d];
                if (dot > exactPageMax) exactPageMax = dot;
            }
            Assert.True(questBound + 1e-4f >= exactPageMax,
                $"Quest upper bound violated on page {page}: bound={questBound} < exactMax={exactPageMax}");
        }

        // Top-2 Quest page selection MUST rank needle page 3 first!
        int[] topPages = new int[2];
        float[] topScores = new float[2];
        int selected = pool.SelectTopKPagesQuest(qsaLayer: 1, headKv: 0, query, maxPages: 2, topPages, topScores);
        _output.WriteLine($"Quest Top-2 Pages: [{topPages[0]} ({topScores[0]:F2}), {topPages[1]} ({topScores[1]:F2})], totalScored={pool.QuestPagesScored}");
        Assert.Equal(2, selected);
        Assert.Equal(3, topPages[0]);
        Assert.True(pool.QuestPagesScored >= pool.PagesPerLayer);

        // 2. Verify MFlashKV 2-layer async lookahead prefetch (layer 1 and layer 2 overlapped simultaneously!)
        int[] selIds1 = [48, 49, 50, 120, 121]; // 3 spilled from page 3 + 2 VRAM resident
        int[] selIds2 = [52, 53, 54, 122, 123];
        const int stageCap = 16;

        pool.ScheduleLookaheadGather(targetLayer: 1, selIds1, stageCap);
        pool.ScheduleLookaheadGather(targetLayer: 2, selIds2, stageCap);
        Assert.Equal(2, pool.LookaheadPrefetchesIssued);

        nuint stageBytes = (nuint)(headsKv * stageCap * pool.RowBytes);
        byte* lookK = (byte*)NativeMemory.AlignedAlloc(stageBytes, 64);
        byte* lookV = (byte*)NativeMemory.AlignedAlloc(stageBytes, 64);
        byte* syncK = (byte*)NativeMemory.AlignedAlloc(stageBytes, 64);
        byte* syncV = (byte*)NativeMemory.AlignedAlloc(stageBytes, 64);
        try
        {
            uint[] lookEnc1 = new uint[selIds1.Length];
            uint[] syncEnc1 = new uint[selIds1.Length];
            bool hit1 = pool.TryConsumeLookaheadGather(1, selIds1, lookEnc1, lookK, lookV, stageCap, out int spilledLook1);
            Assert.True(hit1);
            pool.GatherSparseSelection(1, selIds1, syncEnc1, syncK, syncV, stageCap, out int spilledSync1);
            Assert.Equal(spilledSync1, spilledLook1);
            Assert.Equal(syncEnc1, lookEnc1);
            Assert.True(new ReadOnlySpan<byte>(lookK, (int)stageBytes).Slice(0, spilledLook1 * (int)pool.RowBytes)
                .SequenceEqual(new ReadOnlySpan<byte>(syncK, (int)stageBytes).Slice(0, spilledSync1 * (int)pool.RowBytes)));

            uint[] lookEnc2 = new uint[selIds2.Length];
            bool hit2 = pool.TryConsumeLookaheadGather(2, selIds2, lookEnc2, lookK, lookV, stageCap, out int spilledLook2);
            Assert.True(hit2);
            Assert.Equal(3, spilledLook2);
            Assert.Equal(2, pool.LookaheadPrefetchHits);

            // Misprediction cleanly returns false without corrupting output!
            int[] wrongIds = [10, 11, 12, 13, 14];
            Assert.False(pool.TryConsumeLookaheadGather(2, wrongIds, lookEnc2, lookK, lookV, stageCap, out _));
            _output.WriteLine($"MFlashKV 2-layer lookahead: issued={pool.LookaheadPrefetchesIssued}, hits={pool.LookaheadPrefetchHits}");
        }
        finally
        {
            NativeMemory.AlignedFree(lookK);
            NativeMemory.AlignedFree(lookV);
            NativeMemory.AlignedFree(syncK);
            NativeMemory.AlignedFree(syncV);
        }
    }

    private static float[] MakeOrthogonalMatrix(int n, int seed)
    {
        // Deterministic orthogonal matrix via modified Gram-Schmidt on seeded Gaussian matrix
        var rng = new Random(seed);
        double[,] a = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                a[i, j] = rng.NextDouble() * 2.0 - 1.0;

        for (int i = 0; i < n; i++)
        {
            for (int k = 0; k < i; k++)
            {
                double dot = 0;
                for (int j = 0; j < n; j++) dot += a[i, j] * a[k, j];
                for (int j = 0; j < n; j++) a[i, j] -= dot * a[k, j];
            }
            double norm = 0;
            for (int j = 0; j < n; j++) norm += a[i, j] * a[i, j];
            double inv = 1.0 / Math.Sqrt(norm);
            for (int j = 0; j < n; j++) a[i, j] *= inv;
        }

        float[] flat = new float[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                flat[i * n + j] = (float)a[i, j];
        return flat;
    }

    private void AssertParity(string label, ReadOnlySpan<float> reference, ReadOnlySpan<float> actual, float minCos, float maxAbsLimit = float.PositiveInfinity)
    {
        Assert.Equal(reference.Length, actual.Length);
        double dot = 0, na = 0, nb = 0;
        float maxAbs = 0f;
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{label}: non-finite actual[{i}] = {actual[i]}");
            dot += (double)reference[i] * actual[i];
            na += (double)reference[i] * reference[i];
            nb += (double)actual[i] * actual[i];
            float diff = MathF.Abs(reference[i] - actual[i]);
            if (diff > maxAbs) maxAbs = diff;
        }
        double cos = (na > 0 && nb > 0) ? dot / (Math.Sqrt(na) * Math.Sqrt(nb)) : 1.0;
        _output.WriteLine($"{label}: cos={cos:F6}, maxAbs={maxAbs:F6}");
        Assert.True(cos >= minCos, $"{label}: cosine similarity {cos:F6} < {minCos:F6} (maxAbs={maxAbs:F6})");
        Assert.True(maxAbs <= maxAbsLimit, $"{label}: maxAbs {maxAbs:F6} > {maxAbsLimit:F6}");
    }
}
