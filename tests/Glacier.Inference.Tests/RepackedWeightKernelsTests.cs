namespace Glacier.Inference.Tests;

using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Xunit;

public unsafe class RepackedWeightKernelsTests
{
    [Theory]
    [InlineData(GgufType.Q8_0, 256, 1)]
    [InlineData(GgufType.Q8_0, 256, 3)]
    [InlineData(GgufType.Q8_0, 320, 7)]
    [InlineData(GgufType.Q8_0, 512, 16)]
    [InlineData(GgufType.Q4_K, 256, 1)]
    [InlineData(GgufType.Q4_K, 256, 5)]
    [InlineData(GgufType.Q4_K, 512, 13)]
    [InlineData(GgufType.Q4_K, 1024, 32)]
    public void RepackedWeight_MatVecMulAndBatch_MatchStockQuantKernels(GgufType type, int nCols, int nRows)
    {
        if (!RepackedWeightKernels.IsSupported(type, nCols))
            return;

        long rowBytes = GgufTypes.GetRowBytes(type, nCols);
        byte* w = (byte*)NativeMemory.AlignedAlloc((nuint)(rowBytes * nRows), 64);
        int batch = 5;
        float* xBatch = (float*)NativeMemory.AlignedAlloc((nuint)(batch * nCols * sizeof(float)), 64);
        float* yStock = (float*)NativeMemory.AlignedAlloc((nuint)(batch * nRows * sizeof(float)), 64);
        float* yRepack = (float*)NativeMemory.AlignedAlloc((nuint)(batch * nRows * sizeof(float)), 64);

        try
        {
            var rng = new Random(999 + nRows + nCols);
            rng.NextBytes(new Span<byte>(w, (int)(rowBytes * nRows)));
            Half one = (Half)0.02f, min = (Half)0.01f;
            for (int r = 0; r < nRows; r++)
            {
                byte* row = w + (long)r * rowBytes;
                if (type == GgufType.Q8_0)
                    for (int b = 0; b < nCols / 32; b++) ((BlockQ8_0*)row + b)->Delta = one;
                else
                    for (int b = 0; b < nCols / 256; b++) { var blk = (BlockQ4_K*)row + b; blk->Delta = one; blk->DeltaMin = min; }
            }
            for (int i = 0; i < batch * nCols; i++)
                xBatch[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            QuantKernels.MatVecMul(type, w, xBatch, yStock, nCols, nRows);
            QuantKernels.MatMulBatch(type, w, xBatch, yStock, nCols, nRows, batch);

            using (var repacked = RepackedWeightKernels.TryRepack(type, w, nCols, nRows))
            {
                Assert.NotNull(repacked);
                Assert.True(RepackedWeightRegistry.HasEntries);
                Assert.True(RepackedWeightRegistry.TryGet(w, out _));

                QuantKernels.MatVecMul(type, w, xBatch, yRepack, nCols, nRows);
                for (int r = 0; r < nRows; r++)
                    Assert.True(MathF.Abs(yStock[r] - yRepack[r]) <= 1e-4f, $"MatVec mismatch row {r}: stock={yStock[r]} repack={yRepack[r]}");

                QuantKernels.MatMulBatch(type, w, xBatch, yRepack, nCols, nRows, batch);
                for (int i = 0; i < batch * nRows; i++)
                    Assert.True(MathF.Abs(yStock[i] - yRepack[i]) <= 1e-4f, $"Batch mismatch idx {i}: stock={yStock[i]} repack={yRepack[i]}");
            }

            Assert.False(RepackedWeightRegistry.TryGet(w, out _));
        }
        finally
        {
            NativeMemory.AlignedFree(w);
            NativeMemory.AlignedFree(xBatch);
            NativeMemory.AlignedFree(yStock);
            NativeMemory.AlignedFree(yRepack);
        }
    }
}
