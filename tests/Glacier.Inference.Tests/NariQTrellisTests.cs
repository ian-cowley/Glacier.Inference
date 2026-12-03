namespace Glacier.Inference.Tests;

using System;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Quant;
using Xunit;

public sealed unsafe class NariQTrellisTests
{
    [Theory]
    [InlineData(GgufType.TRL1, 44u, 1, 16, 2)]
    [InlineData(GgufType.TRL2, 45u, 2, 16, 4)]
    [InlineData(GgufType.TRL3, 46u, 3, 16, 6)]
    [InlineData(GgufType.TRL4, 47u, 4, 16, 8)]
    [InlineData(GgufType.TRL5, 48u, 5, 16, 10)]
    [InlineData(GgufType.TRL6, 49u, 6, 16, 12)]
    public void GgufTypes_TrellisTypes_HaveExactSpecIdsAndBlockSizes(
        GgufType type, uint expectedId, int expectedBits, int expectedBlockSize, int expectedBlockBytes)
    {
        Assert.Equal(expectedId, (uint)type);
        Assert.True(GgufTypes.IsTrellis(type));
        Assert.Equal(expectedBits, GgufTypes.GetTrellisBits(type));
        Assert.True(GgufTypes.TryGetBlockInfo(type, out int bs, out int bb));
        Assert.Equal(expectedBlockSize, bs);
        Assert.Equal(expectedBlockBytes, bb);

        var info = new GgufTensorInfo
        {
            Name = "blk.0.ffn_gate.weight",
            DimensionsCount = 2,
            Dimensions = [64, 32],
            Type = type,
            Offset = 0,
        };
        Assert.Equal((ulong)(64 * 32 * expectedBits / 8), info.GetByteSize());
    }

    [Fact]
    public void SylvesterRht_IsSelfInverseOrthogonal()
    {
        const int n = 64;
        var orig = new float[n];
        var buf = new float[n];
        var rng = new Random(123);
        for (int i = 0; i < n; i++) orig[i] = buf[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        fixed (float* p = buf)
        {
            TrellisKernels.Rht(p, n, 16);
            TrellisKernels.Rht(p, n, 16);
        }

        for (int i = 0; i < n; i++)
            Assert.InRange(Math.Abs(buf[i] - orig[i]), 0f, 1e-5f);
    }

    [Theory]
    [InlineData(12)]
    [InlineData(20)]
    [InlineData(68)]
    [InlineData(48)] // 12 * 4
    public void PaleyHadFullSlice_ForwardThenInverse_RecoversIdentity(int len)
    {
        var orig = new float[len];
        var buf = new float[len];
        var tmp = new float[2 * len];
        var rng = new Random(len + 7);
        for (int i = 0; i < len; i++) orig[i] = buf[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        fixed (float* p = buf)
        fixed (float* t = tmp)
        {
            Assert.True(TrellisKernels.HadFullSlice(p, len, ReadOnlySpan<int>.Empty, shards: 1, r: 0, inverse: false, null, null, t));
            Assert.True(TrellisKernels.HadFullSlice(p, len, ReadOnlySpan<int>.Empty, shards: 1, r: 0, inverse: true, null, null, t));
        }

        for (int i = 0; i < len; i++)
            Assert.InRange(Math.Abs(buf[i] - orig[i]), 0f, 1e-4f);
    }

    [Theory]
    [InlineData(GgufType.TRL2, 32, 32, 0, 0, 1, 0, 0, 1, false)]          // Identity both sides
    [InlineData(GgufType.TRL3, 64, 48, 1, 16, 1, 1, 32, 1, true)]        // Block RHT + pin/pout gathers
    [InlineData(GgufType.TRL3, 48, 48, 2, 0, 1, 2, 0, 1, true)]          // Paley m=12 whole-slice Hadamard both sides + gathers
    [InlineData(GgufType.TRL4, 32, 64, 2, 0, 2, 1, 16, 1, false)]        // Sharded Paley rows + block RHT cols
    public void TrellisMatVecMul_MatchesDenseDequantizedMatrix_BitAccurately(
        GgufType type, int k, int n,
        int rowsKind, int rowsBlock, int rowsShards,
        int colsKind, int colsBlock, int colsShards,
        bool usePermutations)
    {
        int bits = GgufTypes.GetTrellisBits(type);
        var code = new byte[k * n * bits / 8];
        var s16 = new ushort[k / 16];
        var pre = new float[k];
        var post = new float[n];
        var pin = usePermutations ? new int[k] : null;
        var pout = usePermutations ? new int[n] : null;
        var x = new float[k];

        var rng = new Random(42 + bits + k + n);
        rng.NextBytes(code);
        for (int i = 0; i < s16.Length; i++) s16[i] = BitConverter.HalfToUInt16Bits((Half)(0.01f + 0.02f * rng.NextSingle()));
        for (int i = 0; i < k; i++)
        {
            pre[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle());
            x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }
        for (int i = 0; i < n; i++) post[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle());

        if (pin != null)
        {
            for (int i = 0; i < k; i++) pin[i] = (i * 7 + 3) % k;
            // Ensure bijection by simple Fisher-Yates shuffle
            for (int i = 0; i < k; i++) pin[i] = i;
            for (int i = k - 1; i > 0; i--) { int j = rng.Next(i + 1); (pin[i], pin[j]) = (pin[j], pin[i]); }
        }
        if (pout != null)
        {
            for (int i = 0; i < n; i++) pout[i] = i;
            for (int i = n - 1; i > 0; i--) { int j = rng.Next(i + 1); (pout[i], pout[j]) = (pout[j], pout[i]); }
        }

        int[] desc = [rowsKind, rowsBlock, rowsShards, colsKind, colsBlock, colsShards, 0];
        Assert.True(TrellisKernels.IsDescriptorSupported(k, n, desc));

        var denseW = new float[n * k];
        var yTrellis = new float[n];
        var yRegistry = new float[n];
        var yDense = new float[n];

        fixed (byte* pCode = code)
        fixed (ushort* pS16 = s16)
        fixed (float* pPre = pre)
        fixed (float* pPost = post)
        fixed (int* pPin = pin)
        fixed (int* pPout = pout)
        fixed (float* pX = x)
        fixed (float* pYT = yTrellis)
        fixed (float* pYR = yRegistry)
        fixed (float* pW = denseW)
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
                Descriptor = desc,
            };

            Assert.True(TrellisKernels.DequantizeMatrix(binding, pW));
            TrellisKernels.MatVecMul(binding, pX, pYT);

            // Also verify seamless QuantKernels.MatVecMul dispatch via TrellisWeightRegistry
            TrellisWeightRegistry.Register(binding);
            try
            {
                QuantKernels.MatVecMul(type, pCode, pX, pYR, k, n);
            }
            finally
            {
                TrellisWeightRegistry.Unregister(pCode);
            }

            for (int r = 0; r < n; r++)
            {
                double sum = 0.0;
                for (int c = 0; c < k; c++) sum += denseW[r * k + c] * x[c];
                yDense[r] = (float)sum;
            }
        }

        for (int r = 0; r < n; r++)
        {
            Assert.InRange(Math.Abs(yTrellis[r] - yDense[r]), 0f, 1e-3f);
            Assert.Equal(yTrellis[r], yRegistry[r]);
        }
    }

    [Fact]
    public void DecodeEmbeddingRow_MatchesDequantizedMatrixRow()
    {
        const int k = 32;
        const int n = 32;
        var code = new byte[k * n * 3 / 8];
        var s16 = new ushort[k / 16];
        var pre = new float[k];
        var post = new float[n];
        var rng = new Random(99);
        rng.NextBytes(code);
        for (int i = 0; i < s16.Length; i++) s16[i] = BitConverter.HalfToUInt16Bits((Half)0.05f);
        for (int i = 0; i < k; i++) pre[i] = 0.5f + rng.NextSingle();
        for (int i = 0; i < n; i++) post[i] = 0.5f + rng.NextSingle();

        int[] desc = [0, 0, 1, 1, 16, 1, 0]; // rows_kind=0 (embedding), cols_kind=1 (block RHT)
        var denseW = new float[n * k];
        var rowOut = new float[k];

        fixed (byte* pCode = code)
        fixed (ushort* pS16 = s16)
        fixed (float* pPre = pre)
        fixed (float* pPost = post)
        fixed (float* pW = denseW)
        fixed (float* pRow = rowOut)
        {
            var binding = new TrellisWeightBinding
            {
                Type = GgufType.TRL3,
                CodeData = pCode,
                K = k,
                N = n,
                S16 = pS16,
                Pre = pPre,
                Post = pPost,
                Descriptor = desc,
            };
            Assert.True(TrellisKernels.DequantizeMatrix(binding, pW));
            TrellisKernels.DecodeEmbeddingRow(binding, rowIndex: 19, pRow);
        }

        for (int c = 0; c < k; c++)
            Assert.InRange(Math.Abs(rowOut[c] - denseW[19 * k + c]), 0f, 1e-5f);
    }

    [Fact]
    public void BandedLmHead_MixedBitrateTRL6_TRL3_TRL2_MatchesIndividualBandsAndVocabGather()
    {
        const int k = 32;
        const int bandN = 16;
        const int totalN = bandN * 3;
        GgufType[] bandTypes = [GgufType.TRL6, GgufType.TRL3, GgufType.TRL2];
        var rng = new Random(777);

        var codes = new byte[3][];
        var s16s = new ushort[3][];
        var pres = new float[3][];
        var posts = new float[3][];
        for (int b = 0; b < 3; b++)
        {
            int bits = GgufTypes.GetTrellisBits(bandTypes[b]);
            codes[b] = new byte[k * bandN * bits / 8];
            rng.NextBytes(codes[b]);
            s16s[b] = new ushort[k / 16];
            for (int i = 0; i < s16s[b].Length; i++) s16s[b][i] = BitConverter.HalfToUInt16Bits((Half)0.02f);
            pres[b] = new float[k];
            posts[b] = new float[bandN];
            for (int i = 0; i < k; i++) pres[b][i] = 0.5f + rng.NextSingle();
            for (int i = 0; i < bandN; i++) posts[b][i] = 0.5f + rng.NextSingle();
        }

        var gather = new int[totalN];
        for (int i = 0; i < totalN; i++) gather[i] = i;
        for (int i = totalN - 1; i > 0; i--) { int j = rng.Next(i + 1); (gather[i], gather[j]) = (gather[j], gather[i]); }

        var x = new float[k];
        for (int i = 0; i < k; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        int[] desc = [1, 16, 1, 1, 16, 1, 0];
        var yBanded = new float[totalN];
        var yExpected = new float[totalN];

        fixed (byte* c0 = codes[0], c1 = codes[1], c2 = codes[2])
        fixed (ushort* s0 = s16s[0], s1 = s16s[1], s2 = s16s[2])
        fixed (float* pr0 = pres[0], pr1 = pres[1], pr2 = pres[2])
        fixed (float* po0 = posts[0], po1 = posts[1], po2 = posts[2])
        fixed (int* pGather = gather)
        fixed (float* pX = x)
        fixed (float* pYB = yBanded)
        {
            var b0 = new TrellisWeightBinding { Type = bandTypes[0], CodeData = c0, K = k, N = bandN, S16 = s0, Pre = pr0, Post = po0, Descriptor = desc };
            var b1 = new TrellisWeightBinding { Type = bandTypes[1], CodeData = c1, K = k, N = bandN, S16 = s1, Pre = pr1, Post = po1, Descriptor = desc };
            var b2 = new TrellisWeightBinding { Type = bandTypes[2], CodeData = c2, K = k, N = bandN, S16 = s2, Pre = pr2, Post = po2, Descriptor = desc };

            var rawConcat = new float[totalN];
            fixed (float* pRaw = rawConcat)
            {
                TrellisKernels.MatVecMul(b0, pX, pRaw);
                TrellisKernels.MatVecMul(b1, pX, pRaw + bandN);
                TrellisKernels.MatVecMul(b2, pX, pRaw + 2 * bandN);
            }
            for (int v = 0; v < totalN; v++) yExpected[v] = rawConcat[gather[v]];

            var banded = new TrellisBandedWeight { Bands = [b0, b1, b2], VocabGather = pGather, K = k, TotalN = totalN };
            TrellisWeightRegistry.RegisterBanded(c0, banded);
            try
            {
                QuantKernels.MatVecMul(bandTypes[0], c0, pX, pYB, k, totalN);
            }
            finally
            {
                TrellisWeightRegistry.Unregister(c0);
            }
        }

        for (int v = 0; v < totalN; v++)
            Assert.Equal(yExpected[v], yBanded[v]);
    }

    [CudaFact(requireModel: false)]
    public void TrellisCudaRunner_MatMulBatch_MatchesCpuReference_AcrossBitsAndRows()
    {
        using var ctx = new GpuContext(0);
        using var runner = new TrellisCudaRunner(ctx);

        (GgufType Type, int K, int N, int Rows, int RowsKind, int RowsBlock, int ColsKind, int ColsBlock, bool UsePerm)[] cases =
        [
            (GgufType.TRL2, 512, 256, 1, 1, 128, 1, 128, false),
            (GgufType.TRL3, 512, 256, 1, 1, 128, 1, 128, true),
            (GgufType.TRL4, 512, 256, 1, 0, 0,   0, 0,   false),
            (GgufType.TRL2, 512, 256, 7, 1, 128, 1, 128, false),
            (GgufType.TRL3, 512, 256, 16, 1, 128, 1, 128, false),
            (GgufType.TRL4, 512, 256, 32, 1, 256, 1, 256, true),
        ];

        foreach (var c in cases)
        {
            int bits = GgufTypes.GetTrellisBits(c.Type);
            var rng = new Random(1000 + bits * 17 + c.Rows * 3 + c.ColsBlock);
            var code = new byte[c.K * c.N * bits / 8];
            rng.NextBytes(code);
            var s16 = new ushort[c.K / 16];
            for (int i = 0; i < s16.Length; i++) s16[i] = BitConverter.HalfToUInt16Bits((Half)(0.02f + 0.03f * rng.NextSingle()));
            var pre = new float[c.K];
            var post = new float[c.N];
            for (int i = 0; i < c.K; i++) pre[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle());
            for (int i = 0; i < c.N; i++) post[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle());

            int[]? pin = c.UsePerm ? new int[c.K] : null;
            int[]? pout = c.UsePerm ? new int[c.N] : null;
            if (pin != null)
            {
                for (int i = 0; i < c.K; i++) pin[i] = i;
                for (int i = c.K - 1; i > 0; i--) { int j = rng.Next(i + 1); (pin[i], pin[j]) = (pin[j], pin[i]); }
            }
            if (pout != null)
            {
                for (int i = 0; i < c.N; i++) pout[i] = i;
                for (int i = c.N - 1; i > 0; i--) { int j = rng.Next(i + 1); (pout[i], pout[j]) = (pout[j], pout[i]); }
            }

            var x = new float[c.Rows * c.K];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            var yGpu = new float[c.Rows * c.N];
            var yCpu = new float[c.Rows * c.N];
            int[] desc = [c.RowsKind, c.RowsBlock, 1, c.ColsKind, c.ColsBlock, 1, 0];

            fixed (byte* pCode = code)
            fixed (ushort* pS16 = s16)
            fixed (float* pPre = pre)
            fixed (float* pPost = post)
            fixed (int* pPin = pin)
            fixed (int* pPout = pout)
            fixed (float* pX = x)
            fixed (float* pY = yCpu)
            {
                var binding = new TrellisWeightBinding
                {
                    Type = c.Type,
                    CodeData = pCode,
                    K = c.K,
                    N = c.N,
                    S16 = pS16,
                    Pre = pPre,
                    Post = pPost,
                    Pin = pPin,
                    Pout = pPout,
                    Descriptor = desc,
                };
                for (int r = 0; r < c.Rows; r++)
                    TrellisKernels.MatVecMul(binding, pX + r * c.K, pY + r * c.N);

                using var devMat = runner.Upload(binding);
                runner.MatMulBatch(devMat, x, yGpu, c.Rows);
            }

            double sumSqRef = 0.0, sumSqErr = 0.0;
            for (int i = 0; i < yCpu.Length; i++)
            {
                sumSqRef += (double)yCpu[i] * yCpu[i];
                double d = yGpu[i] - yCpu[i];
                sumSqErr += d * d;
            }
            double rms = Math.Sqrt(sumSqRef / yCpu.Length);
            double relL2 = Math.Sqrt(sumSqErr / Math.Max(sumSqRef, 1e-12));
            Assert.True(relL2 <= 2e-3, $"CUDA Trellis L2 parity mismatch ({c.Type} rows={c.Rows} block={c.ColsBlock}): relL2={relL2:E3}, rms={rms:F3}");

            for (int i = 0; i < yCpu.Length; i++)
            {
                double tol = 5e-3 * Math.Max(rms, 1.0) + 5e-3 * Math.Abs(yCpu[i]);
                double err = Math.Abs(yGpu[i] - yCpu[i]);
                Assert.True(err <= tol, $"CUDA Trellis parity mismatch ({c.Type} rows={c.Rows} block={c.ColsBlock}) idx={i}: cpu={yCpu[i]} gpu={yGpu[i]} err={err:E3} rms={rms:F3} relL2={relL2:E3}");
            }
        }
    }

    [CudaFact(requireModel: false)]
    public void TrellisMmaDualPrepare_MatchesSeparatePrepare()
    {
        using var ctx = new GpuContext(0);
        using var runner = new TrellisCudaRunner(ctx);
        const int K = 512, N = 256;
        int[] rowCases = [1, 8, 32, 64];

        foreach (int rows in rowCases)
        {
            var rng = new Random(4100 + rows);
            int bitsA = 3, bitsB = 4;
            var codeA = new byte[K * N * bitsA / 8];
            var codeB = new byte[K * N * bitsB / 8];
            rng.NextBytes(codeA);
            rng.NextBytes(codeB);
            var s16A = new ushort[K / 16];
            var s16B = new ushort[K / 16];
            for (int i = 0; i < s16A.Length; i++)
            {
                s16A[i] = BitConverter.HalfToUInt16Bits((Half)(0.02f + 0.03f * rng.NextSingle()));
                s16B[i] = BitConverter.HalfToUInt16Bits((Half)(0.02f + 0.03f * rng.NextSingle()));
            }
            var preA = new float[K];
            var preB = new float[K];
            var postA = new float[N];
            var postB = new float[N];
            for (int i = 0; i < K; i++)
            {
                preA[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle());
                preB[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle());
            }
            for (int i = 0; i < N; i++)
            {
                postA[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle());
                postB[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.5f + rng.NextSingle());
            }

            var x = new float[rows * K];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            int[] desc = [1, 128, 1, 1, 128, 1, 0];

            TrellisCudaRunner.DeviceMatrix matA, matB;
            fixed (byte* pCA = codeA, pCB = codeB)
            fixed (ushort* pS16A = s16A, pS16B = s16B)
            fixed (float* pPreA = preA, pPreB = preB, pPostA = postA, pPostB = postB)
            {
                matA = runner.Upload(new TrellisWeightBinding { Type = GgufType.TRL3, CodeData = pCA, K = K, N = N, S16 = pS16A, Pre = pPreA, Post = pPostA, Descriptor = desc });
                matB = runner.Upload(new TrellisWeightBinding { Type = GgufType.TRL4, CodeData = pCB, K = K, N = N, S16 = pS16B, Pre = pPreB, Post = pPostB, Descriptor = desc });
            }

            IntPtr dX = ctx.AllocateDevice((nuint)(rows * K * 4L));
            IntPtr dXRot = ctx.AllocateDevice((nuint)(rows * Math.Max(K, N) * 4L));
            IntPtr dYRot = ctx.AllocateDevice((nuint)(rows * Math.Max(K, N) * 4L));
            IntPtr dYSc = ctx.AllocateDevice((nuint)(rows * Math.Max(K, N) * 4L));
            IntPtr dYA1 = ctx.AllocateDevice((nuint)(rows * N * 4L));
            IntPtr dYB1 = ctx.AllocateDevice((nuint)(rows * N * 4L));
            IntPtr dYA2 = ctx.AllocateDevice((nuint)(rows * N * 4L));
            IntPtr dYB2 = ctx.AllocateDevice((nuint)(rows * N * 4L));
            using var ws = runner.CreateWorkspace(K, N, rows, dual: true);

            try
            {
                fixed (float* pX = x)
                    CuDriver.Check(CuDriver.MemcpyHtoD(dX, (IntPtr)pX, (nuint)(rows * K * 4L)), "HtoD(x)");

                runner.DispatchDevice(matA, dX, dXRot, dYRot, dYSc, dYA1, outOffset: 0, stream: IntPtr.Zero, rows: rows, mmaWs: ws);
                runner.DispatchDevice(matB, dX, dXRot, dYRot, dYSc, dYB1, outOffset: 0, stream: IntPtr.Zero, rows: rows, mmaWs: ws);
                runner.DispatchDeviceDual(matA, matB, dX, dXRot, dYRot, dYSc, dYA2, dYB2, stream: IntPtr.Zero, rows: rows, mmaWs: ws);
                CuDriver.Check(CuDriver.CtxSynchronize(), "sync");

                var a1 = new float[rows * N];
                var b1 = new float[rows * N];
                var a2 = new float[rows * N];
                var b2 = new float[rows * N];
                fixed (float* pa1 = a1, pb1 = b1, pa2 = a2, pb2 = b2)
                {
                    CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)pa1, dYA1, (nuint)(rows * N * 4L)), "DtoH(a1)");
                    CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)pb1, dYB1, (nuint)(rows * N * 4L)), "DtoH(b1)");
                    CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)pa2, dYA2, (nuint)(rows * N * 4L)), "DtoH(a2)");
                    CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)pb2, dYB2, (nuint)(rows * N * 4L)), "DtoH(b2)");
                }

                float maxErrA = 0f, maxErrB = 0f;
                for (int i = 0; i < rows * N; i++)
                {
                    maxErrA = MathF.Max(maxErrA, MathF.Abs(a1[i] - a2[i]));
                    maxErrB = MathF.Max(maxErrB, MathF.Abs(b1[i] - b2[i]));
                }
                Assert.True(maxErrA < 1e-4f, $"Dual A mismatch at rows={rows}: maxErr={maxErrA}");
                Assert.True(maxErrB < 1e-4f, $"Dual B mismatch at rows={rows}: maxErr={maxErrB}");
            }
            finally
            {
                ctx.FreeDevice(dX); ctx.FreeDevice(dXRot); ctx.FreeDevice(dYRot); ctx.FreeDevice(dYSc);
                ctx.FreeDevice(dYA1); ctx.FreeDevice(dYB1); ctx.FreeDevice(dYA2); ctx.FreeDevice(dYB2);
                matA.Dispose();
                matB.Dispose();
            }
        }
    }

    [Theory]
    [InlineData(GgufType.TRL2, 64, 32, false)]
    [InlineData(GgufType.TRL3, 64, 32, true)]
    public void DecodeEmbeddingRow_MatchesDequantizeMatrix_AllLocalRows(GgufType type, int k, int n, bool usePermutations)
    {
        int bits = GgufTypes.GetTrellisBits(type);
        var code = new byte[k * n * bits / 8];
        var s16 = new ushort[k / 16];
        var pre = new float[k];
        var post = new float[n];
        var pin = usePermutations ? new int[k] : null;
        var pout = usePermutations ? new int[n] : null;

        var rng = new Random(700 + bits + k + n);
        rng.NextBytes(code);
        for (int i = 0; i < s16.Length; i++) s16[i] = BitConverter.HalfToUInt16Bits((Half)(0.05f + 0.03f * rng.NextSingle()));
        for (int i = 0; i < k; i++) pre[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.4f + rng.NextSingle());
        for (int i = 0; i < n; i++) post[i] = (rng.Next(2) == 0 ? 1f : -1f) * (0.4f + rng.NextSingle());
        if (pin != null)
        {
            for (int i = 0; i < k; i++) pin[i] = i;
            for (int i = k - 1; i > 0; i--) { int j = rng.Next(i + 1); (pin[i], pin[j]) = (pin[j], pin[i]); }
        }
        if (pout != null)
        {
            for (int i = 0; i < n; i++) pout[i] = i;
            for (int i = n - 1; i > 0; i--) { int j = rng.Next(i + 1); (pout[i], pout[j]) = (pout[j], pout[i]); }
        }

        int[] desc = [0, 0, 1, 1, 16, 1, 0];
        var denseW = new float[n * k];
        var singleRow = new float[k];

        fixed (byte* pCode = code)
        fixed (ushort* pS16 = s16)
        fixed (float* pPre = pre)
        fixed (float* pPost = post)
        fixed (int* pPin = pin)
        fixed (int* pPout = pout)
        fixed (float* pW = denseW)
        fixed (float* pSingle = singleRow)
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
                Descriptor = desc,
            };

            Assert.True(TrellisKernels.DequantizeMatrix(binding, pW));
            for (int r = 0; r < n; r++)
            {
                TrellisKernels.DecodeEmbeddingRow(binding, r, pSingle);
                for (int c = 0; c < k; c++)
                {
                    float err = MathF.Abs(denseW[r * k + c] - singleRow[c]);
                    Assert.True(err < 1e-5f, $"Mismatch at row={r}, col={c}: dense={denseW[r * k + c]} vs single={singleRow[c]}");
                }
            }
        }
    }
}
