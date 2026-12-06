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
