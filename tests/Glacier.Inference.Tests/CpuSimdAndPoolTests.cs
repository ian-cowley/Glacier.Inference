namespace Glacier.Inference.Tests;

using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using Glacier.Inference.Gguf;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Xunit;
using Xunit.Abstractions;

public sealed unsafe class CpuSimdAndPoolTests
{
    private readonly ITestOutputHelper _output;

    public CpuSimdAndPoolTests(ITestOutputHelper output) => _output = output;

    private struct SumCtx
    {
        public long* PartialSums;
    }

    private static void SumWorker(int start, int end, nint ctxPtr)
    {
        var ctx = *(SumCtx*)ctxPtr;
        long sum = 0;
        for (int i = start; i < end; i++)
            sum += i;
        Interlocked.Add(ref ctx.PartialSums[0], sum);
    }

    private static void NestedCallerWorker(int start, int end, nint ctxPtr)
    {
        var ctx = *(SumCtx*)ctxPtr;
        long inner = 0;
        var innerCtx = new SumCtx { PartialSums = &inner };
        // Inner call hits the reentrancy fallback while outer call owns _inUse
        GlacierCpuPool.ParallelFor(end - start, &SumWorker, (nint)(&innerCtx));
        long expectedInner = (long)(end - start) * (end - start - 1) / 2;
        if (inner == expectedInner)
            Interlocked.Add(ref ctx.PartialSums[0], 1);
    }

    [Fact]
    public void GlacierCpuPool_ParallelFor_CoversAllItemsAndHandlesReentrancy()
    {
        int[] sizes = [1, 7, 13, 1000, 10000];
        foreach (int n in sizes)
        {
            long sum = 0;
            var ctx = new SumCtx { PartialSums = &sum };
            for (int rep = 0; rep < 3; rep++)
            {
                sum = 0;
                GlacierCpuPool.ParallelFor(n, &SumWorker, (nint)(&ctx));
                long expected = (long)n * (n - 1) / 2;
                Assert.Equal(expected, sum);
            }
        }

        // Force workers into sleep gate then wake them cleanly
        Thread.Sleep(10);
        long wakeSum = 0;
        var wakeCtx = new SumCtx { PartialSums = &wakeSum };
        GlacierCpuPool.ParallelFor(500, &SumWorker, (nint)(&wakeCtx));
        Assert.Equal(500L * 499L / 2, wakeSum);

        // Nested call must not deadlock
        long nestedOk = 0;
        var outerCtx = new SumCtx { PartialSums = &nestedOk };
        GlacierCpuPool.ParallelFor(24, &NestedCallerWorker, (nint)(&outerCtx), minItemsPerWorker: 1);
        Assert.True(nestedOk >= 1);
    }

    [Theory]
    [InlineData(GgufType.TRL1, 1, 0, 0, 1, 0, 0, 1)]
    [InlineData(GgufType.TRL2, 2, 1, 16, 1, 1, 32, 1)]
    [InlineData(GgufType.TRL3, 3, 1, 32, 1, 1, 32, 1)]
    [InlineData(GgufType.TRL4, 4, 2, 0, 1, 1, 16, 1)]
    [InlineData(GgufType.TRL5, 5, 1, 16, 1, 2, 0, 1)]
    [InlineData(GgufType.TRL6, 6, 1, 32, 1, 1, 32, 1)]
    public void TrellisKernels_VectorizedMatVecAndMatMulBatch_MatchDequantizeReference(
        GgufType type, int bits,
        int rowsKind, int rowsBlock, int rowsShards,
        int colsKind, int colsBlock, int colsShards)
    {
        const int k = 256;
        const int n = 128;
        int codeBytes = k * n * bits / 8;
        var code = new byte[codeBytes];
        var s16 = new ushort[k / 16];
        var pre = new float[k];
        var post = new float[n];
        var pin = new int[k];
        var pout = new int[n];

        var rng = new Random(1000 + bits);
        rng.NextBytes(code);
        for (int i = 0; i < s16.Length; i++) s16[i] = BitConverter.HalfToUInt16Bits((Half)(0.02f + 0.03f * rng.NextSingle()));
        for (int i = 0; i < k; i++) { pre[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle()); pin[i] = i; }
        for (int i = 0; i < n; i++) { post[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle()); pout[i] = i; }
        for (int i = k - 1; i > 0; i--) { int j = rng.Next(i + 1); (pin[i], pin[j]) = (pin[j], pin[i]); }
        for (int i = n - 1; i > 0; i--) { int j = rng.Next(i + 1); (pout[i], pout[j]) = (pout[j], pout[i]); }

        int[] batchSizes = [1, 4, 7, 16];
        var xBatch = new float[16 * k];
        for (int i = 0; i < xBatch.Length; i++) xBatch[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var denseW = new float[n * k];
        fixed (byte* pCode = code)
        fixed (ushort* pS16 = s16)
        fixed (float* pPre = pre)
        fixed (float* pPost = post)
        fixed (int* pPin = pin)
        fixed (int* pPout = pout)
        fixed (float* pDense = denseW)
        fixed (float* pX = xBatch)
        {
            var binding = new TrellisWeightBinding
            {
                Type = type,
                CodeData = pCode,
                K = k,
                N = n,
                S16 = pS16,
                Pre = pPre,
                Post = pPost,
                Pin = pPin,
                Pout = pPout,
                Descriptor = [rowsKind, rowsBlock, rowsShards, colsKind, colsBlock, colsShards, 0]
            };

            Assert.True(TrellisKernels.DequantizeMatrix(binding, pDense));

            var yMv = new float[n];
            fixed (float* pYMv = yMv)
            {
                TrellisKernels.MatVecMul(binding, pX, pYMv);
                for (int r = 0; r < n; r++)
                {
                    double dot = 0;
                    for (int c = 0; c < k; c++) dot += (double)pDense[r * k + c] * pX[c];
                    Assert.InRange(MathF.Abs(pYMv[r] - (float)dot), 0f, 1e-3f);
                }
            }

            foreach (int bs in batchSizes)
            {
                var yBatch = new float[bs * n];
                fixed (float* pYB = yBatch)
                {
                    TrellisKernels.MatMulBatch(binding, pX, pYB, bs);
                    for (int b = 0; b < bs; b++)
                    {
                        for (int r = 0; r < n; r++)
                        {
                            double dot = 0;
                            for (int c = 0; c < k; c++) dot += (double)pDense[r * k + c] * pX[b * k + c];
                            Assert.InRange(MathF.Abs(pYB[b * n + r] - (float)dot), 0f, 1e-3f);
                        }
                    }
                }
            }
        }
    }

    [Fact]
    public void QuantKernels_Q2_0_VectorizedFp32_MatchesScalarReference()
    {
        const int k = 512;
        int nb = k / QuantKernels.QK2_0;
        var rowBytes = new byte[nb * sizeof(BlockQ2_0)];
        var x = new float[k];
        var deq = new float[k];
        var rng = new Random(77);
        rng.NextBytes(rowBytes);
        for (int i = 0; i < k; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        fixed (byte* pRow = rowBytes)
        fixed (float* pX = x)
        fixed (float* pDeq = deq)
        {
            var blk = (BlockQ2_0*)pRow;
            for (int b = 0; b < nb; b++)
            {
                blk[b].Delta = (Half)(0.05f + 0.04f * rng.NextSingle());
                blk[b].Min = (Half)(-0.1f + 0.05f * rng.NextSingle());
            }

            QuantKernels.DequantizeQ2_0(blk, pDeq, k);
            float expected = 0f;
            for (int i = 0; i < k; i++) expected += pDeq[i] * pX[i];

            float actual = QuantKernels.VecDotQ2_0(blk, pX, k);
            Assert.InRange(MathF.Abs(actual - expected), 0f, 1e-3f);
        }
    }

    [Theory]
    [InlineData(GgufType.Q4_K, 256, 37)]
    [InlineData(GgufType.Q6_K, 512, 64)]
    [InlineData(GgufType.Q8_0, 256, 37)]
    [InlineData(GgufType.Q4_0, 512, 64)]
    [InlineData(GgufType.Q2_0, 256, 37)]
    [InlineData(GgufType.GgmlQ2_0, 512, 64)]
    public void QuantKernels_Q8Vnni_MatVecAndMatMulBatch_MatchFp32Reference(GgufType type, int nCols, int nRows)
    {
        int rowBytes = (int)GgufTypes.GetRowBytes(type, nCols);
        byte* weights = (byte*)NativeMemory.AlignedAlloc((nuint)((long)nRows * rowBytes), 64);
        int maxBatch = 16;
        float* xBatch = (float*)NativeMemory.AlignedAlloc((nuint)((long)maxBatch * nCols * sizeof(float)), 64);
        BlockQ8Act64* qxBatch = (BlockQ8Act64*)NativeMemory.AlignedAlloc((nuint)((long)maxBatch * (nCols >> 6) * sizeof(BlockQ8Act64)), 64);

        try
        {
            var rng = new Random(2026 + (int)type);
            var tmpBytes = new byte[nRows * rowBytes];
            rng.NextBytes(tmpBytes);
            fixed (byte* pTmp = tmpBytes)
                Buffer.MemoryCopy(pTmp, weights, (long)nRows * rowBytes, (long)nRows * rowBytes);

            SanitizeRandomQuantScales(type, weights, nRows, nCols, rowBytes, rng);

            for (int i = 0; i < maxBatch * nCols; i++)
                xBatch[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

            int nb64 = nCols >> 6;
            for (int b = 0; b < maxBatch; b++)
                QuantKernels.QuantizeQ8Act64(xBatch + (long)b * nCols, qxBatch + (long)b * nb64, nCols);

            // Compare MatVecMul Q8 VNNI vs FP32 reference across all rows
            var yQ8 = new float[nRows];
            var yRef = new float[nRows];
            fixed (float* pYQ8 = yQ8)
            fixed (float* pYRef = yRef)
            {
                QuantKernels.MatVecMul(type, weights, xBatch, pYQ8, nCols, nRows);
                for (int r = 0; r < nRows; r++)
                    pYRef[r] = QuantKernels.ComputeDot(type, weights + (long)r * rowBytes, xBatch, null, nCols);
            }
            AssertVectorsMatch(yRef, yQ8);

            // Compare MatMulBatch Q8 VNNI for batch sizes 1, 4, 7, 16
            foreach (int bs in new[] { 1, 4, 7, 16 })
            {
                var yB = new float[bs * nRows];
                var yBRef = new float[bs * nRows];
                fixed (float* pYB = yB)
                {
                    QuantKernels.MatMulBatch(type, weights, xBatch, pYB, nCols, nRows, bs);
                }
                for (int b = 0; b < bs; b++)
                {
                    for (int r = 0; r < nRows; r++)
                        yBRef[b * nRows + r] = QuantKernels.ComputeDot(type, weights + (long)r * rowBytes, xBatch + (long)b * nCols, null, nCols);
                }
                AssertVectorsMatch(yBRef, yB);
            }
        }
        finally
        {
            NativeMemory.AlignedFree(weights);
            NativeMemory.AlignedFree(xBatch);
            NativeMemory.AlignedFree(qxBatch);
        }
    }

    private static void SanitizeRandomQuantScales(GgufType type, byte* weights, int nRows, int nCols, int rowBytes, Random rng)
    {
        for (int r = 0; r < nRows; r++)
        {
            byte* row = weights + (long)r * rowBytes;
            switch (type)
            {
                case GgufType.Q4_K:
                    for (int b = 0; b < nCols / 256; b++)
                    {
                        var blk = (BlockQ4_K*)row + b;
                        blk->Delta = (Half)(0.02f + 0.03f * rng.NextSingle());
                        blk->DeltaMin = (Half)(0.01f + 0.02f * rng.NextSingle());
                    }
                    break;
                case GgufType.Q6_K:
                    for (int b = 0; b < nCols / 256; b++)
                    {
                        var blk = (BlockQ6_K*)row + b;
                        blk->Delta = (Half)(0.02f + 0.03f * rng.NextSingle());
                    }
                    break;
                case GgufType.Q8_0:
                    for (int b = 0; b < nCols / 32; b++)
                    {
                        var blk = (BlockQ8_0*)row + b;
                        blk->Delta = (Half)(0.02f + 0.03f * rng.NextSingle());
                    }
                    break;
                case GgufType.Q4_0:
                    for (int b = 0; b < nCols / 32; b++)
                    {
                        var blk = (BlockQ4_0*)row + b;
                        blk->Delta = (Half)(0.02f + 0.03f * rng.NextSingle());
                    }
                    break;
                case GgufType.Q2_0:
                    for (int b = 0; b < nCols / 64; b++)
                    {
                        var blk = (BlockQ2_0*)row + b;
                        blk->Delta = (Half)(0.02f + 0.03f * rng.NextSingle());
                        blk->Min = (Half)(-0.05f + 0.1f * rng.NextSingle());
                    }
                    break;
                case GgufType.GgmlQ2_0:
                    for (int b = 0; b < nCols / 64; b++)
                    {
                        var blk = (BlockGgmlQ2_0*)row + b;
                        blk->Delta = (Half)(0.02f + 0.03f * rng.NextSingle());
                    }
                    break;
            }
        }
    }

    private static void AssertVectorsMatch(float[] expected, float[] actual)
    {
        double dot = 0, normE = 0, normA = 0, diffSq = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double e = expected[i];
            double a = actual[i];
            dot += e * a;
            normE += e * e;
            normA += a * a;
            double d = e - a;
            diffSq += d * d;
        }
        double cos = dot / (Math.Sqrt(normE * normA) + 1e-12);
        double relRmse = Math.Sqrt(diffSq / (normE + 1e-12));
        Assert.True(cos > 0.9995, $"Cosine similarity {cos:F6} too low.");
        Assert.True(relRmse < 0.015, $"Relative RMSE {relRmse:F6} too high.");
    }

    [Fact]
    public void TrellisKernels_MatMulBatchBanded_MatchesSequentialMatVecMulBanded()
    {
        const int k = 128;
        const int bandN = 64;
        const int totalN = 128;
        const int batchSize = 5;

        var rng = new Random(99);
        var code0 = new byte[k * bandN * 3 / 8];
        var code1 = new byte[k * bandN * 2 / 8];
        rng.NextBytes(code0);
        rng.NextBytes(code1);
        var pre = new float[k];
        var post = new float[bandN];
        for (int i = 0; i < k; i++) pre[i] = 0.5f + rng.NextSingle();
        for (int i = 0; i < bandN; i++) post[i] = 0.5f + rng.NextSingle();
        var gather = new int[totalN];
        for (int i = 0; i < totalN; i++) gather[i] = i;
        for (int i = totalN - 1; i > 0; i--) { int j = rng.Next(i + 1); (gather[i], gather[j]) = (gather[j], gather[i]); }

        var xBatch = new float[batchSize * k];
        for (int i = 0; i < xBatch.Length; i++) xBatch[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var ySeq = new float[batchSize * totalN];
        var yBatch = new float[batchSize * totalN];

        fixed (byte* c0 = code0, c1 = code1)
        fixed (float* pPre = pre, pPost = post, pX = xBatch, pYSeq = ySeq, pYBatch = yBatch)
        fixed (int* pGather = gather)
        {
            var b0 = new TrellisWeightBinding { Type = GgufType.TRL3, CodeData = c0, K = k, N = bandN, S16 = null, Pre = pPre, Post = pPost, Descriptor = [1, 32, 1, 1, 32, 1, 0] };
            var b1 = new TrellisWeightBinding { Type = GgufType.TRL2, CodeData = c1, K = k, N = bandN, S16 = null, Pre = pPre, Post = pPost, Descriptor = [0, 0, 1, 1, 32, 1, 0] };
            var banded = new TrellisBandedWeight { Bands = [b0, b1], VocabGather = pGather, K = k, TotalN = totalN };

            for (int tok = 0; tok < batchSize; tok++)
                TrellisKernels.MatVecMulBanded(banded, pX + tok * k, pYSeq + tok * totalN);

            TrellisKernels.MatMulBatchBanded(banded, pX, pYBatch, batchSize);
        }

        for (int i = 0; i < ySeq.Length; i++)
            Assert.InRange(MathF.Abs(yBatch[i] - ySeq[i]), 0f, 5e-4f);
    }

    [Fact]
    public void GdnFusedAvx512Step_MatchesTwoPassScalarReference()
    {
        const int dState = 128;
        var rng = new Random(31415);
        var sRef = new float[dState * dState];
        var sOpt = new float[dState * dState];
        var q = new float[dState];
        var k = new float[dState];
        var v = new float[dState];
        var normW = new float[dState];
        var yRef = new float[dState];
        var yOpt = new float[dState];
        var delta = new float[dState];

        for (int i = 0; i < sRef.Length; i++) sRef[i] = sOpt[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
        for (int i = 0; i < dState; i++)
        {
            q[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
            k[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
            v[i] = (float)(rng.NextDouble() * 1.0 - 0.5);
            normW[i] = 0.8f + 0.4f * rng.NextSingle();
        }
        const float decay = 0.91f;
        const float beta = 0.37f;
        const float eps = 1e-6f;

        // Exact 2-pass scalar reference
        for (int i = 0; i < dState; i++)
        {
            float kvMem = 0f;
            int rowOff = i * dState;
            for (int j = 0; j < dState; j++)
            {
                float decayed = sRef[rowOff + j] * decay;
                sRef[rowOff + j] = decayed;
                kvMem += decayed * k[j];
            }
            delta[i] = (v[i] - kvMem) * beta;
        }
        for (int i = 0; i < dState; i++)
        {
            int rowOff = i * dState;
            float dVal = delta[i];
            float dot = 0f;
            for (int j = 0; j < dState; j++)
            {
                float updated = sRef[rowOff + j] + dVal * k[j];
                sRef[rowOff + j] = updated;
                dot += updated * q[j];
            }
            yRef[i] = dot;
        }
        fixed (float* pYRef = yRef, pNW = normW)
            QuantKernels.RMSNorm(pYRef, pNW, pYRef, dState, eps);

        fixed (float* pSOpt = sOpt, pQ = q, pK = k, pV = v, pYOpt = yOpt, pNW = normW)
            Qwen3HybridModel.GdnRecurrentHeadStep(pSOpt, pQ, pK, pV, pYOpt, dState, decay, beta, pNW, eps);

        for (int i = 0; i < dState; i++)
            Assert.InRange(MathF.Abs(yOpt[i] - yRef[i]), 0f, 1e-5f);
        for (int i = 0; i < sRef.Length; i++)
            Assert.InRange(MathF.Abs(sOpt[i] - sRef[i]), 0f, 1e-5f);
    }

    [Fact]
    public void CpuKernelMicrobenchmark_WhenEnabled_PrintsThroughput()
    {
        if (Environment.GetEnvironmentVariable("GLACIER_RUN_CPU_MICROBENCH") != "1")
            return;

        const int nCols = 4096;
        const int nRows = 4096;
        const int batch = 16;
        var rng = new Random(12345);
        float* xBatch = (float*)NativeMemory.AlignedAlloc((nuint)((long)batch * nCols * sizeof(float)), 64);
        float* yBatch = (float*)NativeMemory.AlignedAlloc((nuint)((long)batch * nRows * sizeof(float)), 64);
        for (int i = 0; i < batch * nCols; i++) xBatch[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        _output.WriteLine($"GlacierCpuPool.WorkerCount={GlacierCpuPool.WorkerCount}, UseLegacy={GlacierCpuPool.UseLegacyParallelFor}, VNNI={Environment.GetEnvironmentVariable("GLACIER_CPU_VNNI") ?? "1"}, TrellisScalar={Environment.GetEnvironmentVariable("GLACIER_TRELLIS_SCALAR") ?? "0"}");

        try
        {
            GgufType[] types = [GgufType.Q4_K, GgufType.Q6_K, GgufType.Q8_0, GgufType.Q4_0, GgufType.Q2_0, GgufType.GgmlQ2_0];
            foreach (var type in types)
            {
                int rowBytes = (int)GgufTypes.GetRowBytes(type, nCols);
                byte* weights = (byte*)NativeMemory.AlignedAlloc((nuint)((long)nRows * rowBytes), 64);
                var tmp = new byte[Math.Min(65536, nRows * rowBytes)];
                rng.NextBytes(tmp);
                fixed (byte* pTmp = tmp)
                {
                    for (long off = 0; off < (long)nRows * rowBytes; off += tmp.Length)
                    {
                        int chunk = (int)Math.Min(tmp.Length, (long)nRows * rowBytes - off);
                        Buffer.MemoryCopy(pTmp, weights + off, chunk, chunk);
                    }
                }
                SanitizeRandomQuantScales(type, weights, nRows, nCols, rowBytes, rng);

                // Warmup
                QuantKernels.MatVecMul(type, weights, xBatch, yBatch, nCols, nRows);
                QuantKernels.MatMulBatch(type, weights, xBatch, yBatch, nCols, nRows, batch);

                const int mvIters = 20;
                var sw = Stopwatch.StartNew();
                for (int it = 0; it < mvIters; it++)
                    QuantKernels.MatVecMul(type, weights, xBatch, yBatch, nCols, nRows);
                sw.Stop();
                double mvMs = sw.Elapsed.TotalMilliseconds / mvIters;
                double wGb = (double)nRows * rowBytes / 1e9;
                double mvGbps = wGb / (mvMs / 1000.0);

                const int mmIters = 10;
                sw.Restart();
                for (int it = 0; it < mmIters; it++)
                    QuantKernels.MatMulBatch(type, weights, xBatch, yBatch, nCols, nRows, batch);
                sw.Stop();
                double mmMs = sw.Elapsed.TotalMilliseconds / mmIters;
                double gflops = (2.0 * nRows * nCols * batch / 1e9) / (mmMs / 1000.0);

                _output.WriteLine($"{type,-10} | MatVec 4096x4096: {mvMs,6:F2} ms ({mvGbps,5:F1} GB/s) | MatMul b=16: {mmMs,6:F2} ms ({gflops,6:F1} GFLOP/s)");
                NativeMemory.AlignedFree(weights);
            }

            // TRL3 2560x2560
            const int tk = 2560, tn = 2560;
            byte* tCode = (byte*)NativeMemory.AlignedAlloc((nuint)((long)tk * tn * 3 / 8), 64);
            ushort* tS16 = (ushort*)NativeMemory.AlignedAlloc((nuint)((tk / 16) * sizeof(ushort)), 64);
            float* tPre = (float*)NativeMemory.AlignedAlloc((nuint)(tk * sizeof(float)), 64);
            float* tPost = (float*)NativeMemory.AlignedAlloc((nuint)(tn * sizeof(float)), 64);
            for (int i = 0; i < tk / 16; i++) tS16[i] = BitConverter.HalfToUInt16Bits((Half)0.03f);
            for (int i = 0; i < tk; i++) tPre[i] = 1.0f;
            for (int i = 0; i < tn; i++) tPost[i] = 1.0f;
            var tBinding = new TrellisWeightBinding { Type = GgufType.TRL3, CodeData = tCode, K = tk, N = tn, S16 = tS16, Pre = tPre, Post = tPost, Descriptor = [1, 32, 1, 1, 32, 1, 0] };

            TrellisKernels.MatVecMul(tBinding, xBatch, yBatch);
            TrellisKernels.MatMulBatch(tBinding, xBatch, yBatch, batch);

            const int tMvIters = 10;
            var swT = Stopwatch.StartNew();
            for (int it = 0; it < tMvIters; it++)
                TrellisKernels.MatVecMul(tBinding, xBatch, yBatch);
            swT.Stop();
            double tMvMs = swT.Elapsed.TotalMilliseconds / tMvIters;

            const int tMmIters = 5;
            swT.Restart();
            for (int it = 0; it < tMmIters; it++)
                TrellisKernels.MatMulBatch(tBinding, xBatch, yBatch, batch);
            swT.Stop();
            double tMmMs = swT.Elapsed.TotalMilliseconds / tMmIters;
            double tGflops = (2.0 * tk * tn * batch / 1e9) / (tMmMs / 1000.0);
            _output.WriteLine($"TRL3       | MatVec 2560x2560: {tMvMs,6:F2} ms | MatMul b=16: {tMmMs,6:F2} ms ({tGflops,6:F1} GFLOP/s)");

            NativeMemory.AlignedFree(tCode);
            NativeMemory.AlignedFree(tS16);
            NativeMemory.AlignedFree(tPre);
            NativeMemory.AlignedFree(tPost);
        }
        finally
        {
            NativeMemory.AlignedFree(xBatch);
            NativeMemory.AlignedFree(yBatch);
        }
    }
}
