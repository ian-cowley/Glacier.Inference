namespace Glacier.Inference.Tests;

using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Xunit;

public sealed unsafe class Q5_1DequantAndVecDotTests
{
    [Fact]
    public void BlockQ5_1_HasExpectedSizeAndLayout()
    {
        Assert.Equal(24, sizeof(BlockQ5_1));
        Assert.Equal(24L, GgufTypes.GetRowBytes(GgufType.Q5_1, 32));
        Assert.Equal(48L, GgufTypes.GetRowBytes(GgufType.Q5_1, 64));
    }

    [Fact]
    public void DequantizeAndVecDotQ5_1_MatchExactReferenceFormula()
    {
        const int blocks = 3;
        const int k = blocks * 32;
        var rng = new Random(1337);
        var blkBuf = new BlockQ5_1[blocks];
        var x = new float[k];
        var expected = new float[k];
        var actual = new float[k];

        for (int b = 0; b < blocks; b++)
        {
            blkBuf[b].Delta = (Half)(0.05f * (b + 1));
            blkBuf[b].Min = (Half)(-0.25f + 0.1f * b);
            uint qh = (uint)rng.Next() ^ ((uint)rng.Next(0, 2) << 31);
            blkBuf[b].Qh = qh;

            float d = (float)blkBuf[b].Delta;
            float m = (float)blkBuf[b].Min;
            for (int l = 0; l < 16; l++)
            {
                byte qByte = (byte)rng.Next(0, 256);
                blkBuf[b].Qs[l] = qByte;
                int q0 = (qByte & 0x0F) | (((int)((qh >> l) & 1u)) << 4);
                int q1 = (qByte >> 4) | (((int)((qh >> (l + 16)) & 1u)) << 4);
                expected[b * 32 + l] = d * q0 + m;
                expected[b * 32 + l + 16] = d * q1 + m;
            }
        }

        for (int i = 0; i < k; i++)
            x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

        double refDot = 0.0;
        for (int i = 0; i < k; i++)
            refDot += expected[i] * x[i];

        fixed (BlockQ5_1* pBlk = blkBuf)
        fixed (float* pX = x, pAct = actual)
        {
            QuantKernels.DequantizeQ5_1(pBlk, pAct, k);
            for (int i = 0; i < k; i++)
                Assert.InRange(MathF.Abs(actual[i] - expected[i]), 0f, 1e-6f);

            float gotDot = QuantKernels.VecDotQ5_1(pBlk, pX, k);
            Assert.InRange(Math.Abs(gotDot - refDot), 0.0, 1e-4);
        }
    }
}
