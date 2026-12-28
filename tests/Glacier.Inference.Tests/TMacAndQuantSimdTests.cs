namespace Glacier.Inference.Tests;

using System;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Quant;
using Xunit;

public sealed unsafe class TMacAndQuantSimdTests
{
    [Fact]
    public void VecDotTernary256_Simd_MatchesDequantizedScalarDot()
    {
        const int dim = 1024; // 4 super-blocks
        int nb = dim / 256;
        var rng = new Random(123);

        var weights = new float[dim];
        var x = new float[dim];
        for (int i = 0; i < dim; i++)
        {
            weights[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        var blocks = new BlockTernary256[nb];
        var dequant = new float[dim];
        fixed (float* pw = weights, px = x, pd = dequant)
        fixed (BlockTernary256* pb = blocks)
        {
            QuantKernels.QuantizeTernary256(pw, pb, dim);
            QuantKernels.DequantizeTernary256(pb, pd, dim);

            float expected = 0f;
            for (int i = 0; i < dim; i++) expected += dequant[i] * x[i];

            float actual = QuantKernels.VecDotTernary256(pb, px, dim);
            Assert.Equal(expected, actual, precision: 2);
        }
    }

    [Fact]
    public void VecDotQ2_K_And_MatVecMulQ2_K_MatchDequantizedScalar()
    {
        const int dim = 512;
        const int rows = 128;
        int nb = dim / 256;
        var rng = new Random(456);

        var matrix = new BlockQ2_K[rows * nb];
        var x = new float[dim];
        for (int i = 0; i < dim; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        for (int b = 0; b < matrix.Length; b++)
        {
            matrix[b].Delta = (Half)(0.05f + (b % 7) * 0.02f);
            matrix[b].DeltaMin = (Half)(0.02f + (b % 5) * 0.01f);
            for (int s = 0; s < 16; s++) matrix[b].Scales[s] = (byte)(((s + b) & 0x0F) | (((s * 3 + b) & 0x0F) << 4));
            for (int q = 0; q < 64; q++) matrix[b].Qs[q] = (byte)((b * 37 + q * 53) & 0xFF);
        }

        var expectedY = new float[rows];
        var actualY = new float[rows];
        var dequant = new float[dim];

        fixed (BlockQ2_K* pm = matrix)
        fixed (float* px = x, py = actualY, pd = dequant)
        {
            for (int r = 0; r < rows; r++)
            {
                BlockQ2_K* rowPtr = pm + r * nb;
                QuantKernels.DequantizeQ2_K(rowPtr, pd, dim);
                float refSum = 0f;
                for (int i = 0; i < dim; i++) refSum += dequant[i] * x[i];
                expectedY[r] = refSum;

                float dot = QuantKernels.VecDotQ2_K(rowPtr, px, dim);
                Assert.True(MathF.Abs(refSum - dot) < 1e-3f, $"Row {r} VecDot mismatch: expected={refSum}, actual={dot}");
            }

            QuantKernels.MatVecMulQ2_K(pm, px, py, dim, rows);
            for (int r = 0; r < rows; r++)
            {
                Assert.True(MathF.Abs(expectedY[r] - actualY[r]) < 1e-3f, $"Row {r} MatVecMul mismatch: expected={expectedY[r]}, actual={actualY[r]}");
            }
        }
    }

    [Fact]
    public void TMacVbmiGemv2Bit_AccurateAgainstExactUnpackedDot()
    {
        const int nRows = 128; // 2 tiles of 64
        const int nCols = 384; // 4 groups of 96
        int nTiles = nRows / 64;
        int nGroups = nCols / 96;

        var rng = new Random(789);
        var weights = new float[nRows * nCols];
        var x = new float[nCols];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        // Generate clean 2-bit-grid weights {-3, -1, 1, 3} * per-group row scale so LUT precision is clearly verifiable!
        sbyte[] levels = [-3, -1, 1, 3];
        var refOut = new float[nRows];
        for (int r = 0; r < nRows; r++)
        {
            float rowSum = 0f;
            for (int g = 0; g < nGroups; g++)
            {
                float scale = 0.05f + ((r + g) % 5) * 0.03f;
                for (int c = 0; c < 96; c++)
                {
                    float w = levels[(r * 7 + g * 13 + c) & 3] * scale;
                    weights[r * nCols + g * 96 + c] = w;
                    rowSum += w * x[g * 96 + c];
                }
            }
            refOut[r] = rowSum;
        }

        byte* packed = (byte*)NativeMemory.AlignedAlloc((nuint)(nTiles * nGroups * 8 * 192), 64);
        float* scales = (float*)NativeMemory.AlignedAlloc((nuint)(nTiles * nGroups * 64 * sizeof(float)), 64);
        var yOut = new float[nRows];

        try
        {
            fixed (float* pw = weights, px = x, py = yOut)
            {
                QuantKernels.PackTMac2Bit(pw, nRows, nCols, packed, scales);
                QuantKernels.TMacVbmiGemv2Bit(packed, scales, px, py, nRows, nCols);
            }

            for (int r = 0; r < nRows; r++)
            {
                // Strix 5-bit symmetric int8 LUT quantization noise is bounded across random vectors; verify tight correlation
                float absErr = MathF.Abs(refOut[r] - yOut[r]);
                Assert.True(absErr < 0.35f + 0.05f * MathF.Abs(refOut[r]), $"Row {r}: expected={refOut[r]}, got={yOut[r]} (absErr={absErr:F4})");
            }
        }
        finally
        {
            NativeMemory.AlignedFree(packed);
            NativeMemory.AlignedFree(scales);
        }
    }

    [Fact]
    public void TMacVbmiGemv2Bit_DualBusPool_MatchesDefaultAndZeroAlloc()
    {
        const int nRows = 256; // 4 tiles of 64 (triggers parallel GEMV)
        const int nCols = 960; // 10 groups of 96 (triggers parallel LUT build)
        int nTiles = nRows / 64;
        int nGroups = nCols / 96;

        var rng = new Random(9012);
        var weights = new float[nRows * nCols];
        var x = new float[nCols];
        for (int i = 0; i < weights.Length; i++) weights[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        byte* packed = (byte*)NativeMemory.AlignedAlloc((nuint)(nTiles * nGroups * 8 * 192), 64);
        float* scales = (float*)NativeMemory.AlignedAlloc((nuint)(nTiles * nGroups * 64 * sizeof(float)), 64);
        var yDefault = new float[nRows];
        var yDualBus = new float[nRows];

        try
        {
            fixed (float* pw = weights, px = x, pyDef = yDefault, pyDb = yDualBus)
            {
                QuantKernels.PackTMac2Bit(pw, nRows, nCols, packed, scales);
                QuantKernels.TMacVbmiGemv2Bit(packed, scales, px, pyDef, nRows, nCols, useDualBusPool: false);
                QuantKernels.TMacVbmiGemv2Bit(packed, scales, px, pyDb, nRows, nCols, useDualBusPool: true, dualBusMaxThreads: 8);

                // Steady-state call must allocate zero managed bytes (reusable [ThreadStatic] LUT slab).
                long allocBefore = GC.GetAllocatedBytesForCurrentThread();
                QuantKernels.TMacVbmiGemv2Bit(packed, scales, px, pyDb, nRows, nCols, useDualBusPool: true);
                long allocBytes = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
                Assert.Equal(0L, allocBytes);
            }

            double dot = 0, na = 0, nb = 0;
            for (int r = 0; r < nRows; r++)
            {
                Assert.True(float.IsFinite(yDefault[r]) && float.IsFinite(yDualBus[r]));
                Assert.Equal(yDefault[r], yDualBus[r], precision: 4);
                dot += (double)yDefault[r] * yDualBus[r];
                na += (double)yDefault[r] * yDefault[r];
                nb += (double)yDualBus[r] * yDualBus[r];
            }
            double cos = dot / Math.Sqrt(na * nb);
            Assert.True(cos >= 0.999999, $"TMacVbmi DualBus vs default cosSim={cos}");
        }
        finally
        {
            NativeMemory.AlignedFree(packed);
            NativeMemory.AlignedFree(scales);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(17)]
    [InlineData(1024)]
    [InlineData(4099)]
    public void SwiGLU_And_SwiGLUOai_FastExp_MatchScalarReference(int size)
    {
        var rng = new Random(31415 + size);
        var gate = new float[size];
        var up = new float[size];
        var dstSwi = new float[size];
        var dstOai = new float[size];

        for (int i = 0; i < size; i++)
        {
            gate[i] = (float)(rng.NextDouble() * 40.0 - 20.0);
            up[i] = (float)(rng.NextDouble() * 12.0 - 6.0);
        }
        if (size >= 4)
        {
            gate[0] = -100f; gate[1] = 100f; gate[2] = 0f; gate[3] = -0.001f;
            up[0] = 2f; up[1] = -9f; up[2] = 9f; up[3] = 1.5f;
        }

        fixed (float* pg = gate, pu = up, pSwi = dstSwi, pOai = dstOai)
        {
            QuantKernels.SwiGLU(pg, pu, pSwi, size);
            QuantKernels.SwiGLUOai(pg, pu, pOai, size);
        }

        double dSwi = 0, nSwiA = 0, nSwiB = 0;
        double dOai = 0, nOaiA = 0, nOaiB = 0;
        for (int i = 0; i < size; i++)
        {
            float g = gate[i], u = up[i];
            float refSwi = (g / (1.0f + MathF.Exp(-g))) * u;
            float gc = MathF.Min(g, 7.0f), uc = Math.Clamp(u, -7.0f, 7.0f);
            float refOai = (gc / (1.0f + MathF.Exp(-1.702f * gc))) * (1.0f + uc);

            Assert.True(float.IsFinite(dstSwi[i]), $"SwiGLU non-finite at {i}");
            Assert.True(float.IsFinite(dstOai[i]), $"SwiGLUOai non-finite at {i}");
            Assert.True(MathF.Abs(dstSwi[i] - refSwi) <= 1e-4f + 1e-5f * MathF.Abs(refSwi), $"SwiGLU mismatch at {i}: ref={refSwi} got={dstSwi[i]}");
            Assert.True(MathF.Abs(dstOai[i] - refOai) <= 1e-4f + 1e-5f * MathF.Abs(refOai), $"SwiGLUOai mismatch at {i}: ref={refOai} got={dstOai[i]}");

            dSwi += (double)refSwi * dstSwi[i]; nSwiA += (double)refSwi * refSwi; nSwiB += (double)dstSwi[i] * dstSwi[i];
            dOai += (double)refOai * dstOai[i]; nOaiA += (double)refOai * refOai; nOaiB += (double)dstOai[i] * dstOai[i];
        }
        if (nSwiA > 0 && nSwiB > 0) Assert.True(dSwi / Math.Sqrt(nSwiA * nSwiB) >= 0.999999);
        if (nOaiA > 0 && nOaiB > 0) Assert.True(dOai / Math.Sqrt(nOaiA * nOaiB) >= 0.999999);
    }

    [Fact]
    public void MmapWeightBank_BatchedPrefetchAndLookahead_SucceedCleanly()
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_mmap_pf_{Guid.NewGuid():N}.gmoe");
        try
        {
            MmapWeightBank.CreateFile(path, numLayers: 2, numExperts: 8, expertRawBytes: 8192, pageAlignment: 4096);
            using var bank = new MmapWeightBank(path);

            bank.PrefetchRange(0, new[] { 0, 2, 5, 7 });
            bank.PrefetchLookaheadLayer(1, new[] { 1, 3, 6 });
            bank.PrefetchLookaheadLayer(99, new[] { 0 }); // Safe out-of-range no-op
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}
