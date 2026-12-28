namespace Glacier.Inference.Tests;

using System;
using System.Diagnostics;
using Glacier.Inference.Gpu;
using Xunit;
using Xunit.Abstractions;

[Collection("SequentialGpu")]
public sealed unsafe class CudaSvdQuantTests
{
    private readonly ITestOutputHelper _output;

    public CudaSvdQuantTests(ITestOutputHelper output) => _output = output;

    private static double ComputeSqnrDb(float[] refY, float[] testY, out double cosSim)
    {
        double dot = 0, nr = 0, nt = 0, err2 = 0;
        for (int i = 0; i < refY.Length; i++)
        {
            double r = refY[i], t = testY[i];
            dot += r * t;
            nr += r * r;
            nt += t * t;
            double d = r - t;
            err2 += d * d;
        }
        cosSim = (nr > 0 && nt > 0) ? dot / Math.Sqrt(nr * nt) : 0.0;
        return err2 > 1e-30 ? 10.0 * Math.Log10(nr / err2) : 100.0;
    }

    [Fact]
    public void SvdQuantizer_Rank32_RecoversSqnrOverPlainW4A4_OnHeavyOutlierDiT()
    {
        const int M = 256, K = 512, B = 32;
        var rng = new Random(2026);
        float[] w = new float[M * K];
        float[] x = new float[B * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        // Inject heavy DiT channel outliers (simulating AdaLN super-activation channels).
        int[] hotCols = [7, 63, 191, 317];
        foreach (int c in hotCols)
        {
            for (int m = 0; m < M; m++) w[m * K + c] += 3.5f * MathF.Sin((m + 1) * 0.07f);
            for (int b = 0; b < B; b++) x[b * K + c] *= 6.0f;
        }

        SvdQuantPackedMatrix plain, svdq;
        fixed (float* pW = w)
        {
            plain = SvdQuantizer.PackPlainW4(pW, M, K, groupSize: 128);
            svdq = SvdQuantizer.PackWithResidualRank32(pW, M, K, groupSize: 128, powerIters: 4);
        }

        float[] wPlain = new float[M * K];
        float[] wSvdq = new float[M * K];
        SvdQuantizer.DequantizeToFloat(plain, wPlain);
        SvdQuantizer.DequantizeToFloat(svdq, wSvdq);

        float[] yRef = new float[B * M], yPlain = new float[B * M], ySvdq = new float[B * M];
        for (int b = 0; b < B; b++)
        {
            for (int m = 0; m < M; m++)
            {
                double sr = 0, sp = 0, ss = 0;
                for (int k = 0; k < K; k++)
                {
                    float xv = x[b * K + k];
                    sr += (double)xv * w[m * K + k];
                    sp += (double)xv * wPlain[m * K + k];
                    ss += (double)xv * wSvdq[m * K + k];
                }
                yRef[b * M + m] = (float)sr;
                yPlain[b * M + m] = (float)sp;
                ySvdq[b * M + m] = (float)ss;
            }
        }

        double sqnrPlain = ComputeSqnrDb(yRef, yPlain, out double cosPlain);
        double sqnrSvdq = ComputeSqnrDb(yRef, ySvdq, out double cosSvdq);
        double vramRed = SvdQuantizer.EstimateVramReductionFactor(3072, 12288, groupSize: 128, rank: 32);
        _output.WriteLine($"Plain W4: {sqnrPlain:F2} dB (cos={cosPlain:F5}) | SVDQuant r=32: {sqnrSvdq:F2} dB (cos={cosSvdq:F5}) | FLUX1-MLP VRAM red={vramRed:F2}x");
        Assert.True(sqnrSvdq > sqnrPlain + 10.0, $"Expected SVDQuant Rank-32 to recover >=10 dB over plain W4 (got {sqnrSvdq - sqnrPlain:F2} dB)");
        Assert.True(cosSvdq >= 0.995, $"SVDQuant cosSim={cosSvdq:F5} < 0.995");
        Assert.True(vramRed >= 3.5, $"Expected >=3.5x VRAM reduction (got {vramRed:F2}x)");
    }

    [Theory]
    [InlineData(64, 37, 193, 512, true, true)]
    [InlineData(64, 128, 256, 512, false, false)]
    [InlineData(128, 37, 193, 512, true, true)]
    [InlineData(128, 128, 256, 512, true, false)]
    public void CudaSvdQuantRunner_PureCuda_MatchesFp64Reference(
        int groupSize, int B, int M, int K, bool withLora, bool withBias)
    {
        if (!GpuContext.IsSupported) return;

        var rng = new Random(7700 + groupSize + B);
        float[] w = new float[M * K];
        float[] x = new float[B * K];
        float[]? bias = withBias ? new float[M] : null;
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 0.6 - 0.3);
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        if (bias != null)
            for (int m = 0; m < M; m++) bias[m] = (float)(rng.NextDouble() * 0.4 - 0.2);

        SvdQuantPackedMatrix mat;
        fixed (float* pW = w)
        {
            mat = withLora
                ? SvdQuantizer.PackWithResidualRank32(pW, M, K, groupSize, powerIters: 2, bias: bias)
                : SvdQuantizer.PackPlainW4(pW, M, K, groupSize, bias: bias);
        }

        // Exact FP64 CPU reference matching the quantized inputs (X rounded to FP16 -> s4 per group, H rounded to FP16).
        ushort[] xFp16 = new ushort[B * K];
        float[] xF32 = new float[B * K];
        for (int i = 0; i < x.Length; i++)
        {
            Half h = (Half)x[i];
            xFp16[i] = BitConverter.HalfToUInt16Bits(h);
            xF32[i] = (float)h;
        }

        float[] yRef = new float[B * M];
        int kU32 = K >> 3;
        int nGroups = K / groupSize;
        int uPerG = groupSize >> 3;
        for (int b = 0; b < B; b++)
        {
            double[] hVec = new double[32];
            if (mat.HasLora)
            {
                for (int r = 0; r < 32; r++)
                {
                    double hs = 0;
                    for (int k = 0; k < K; k++)
                        hs += (double)xF32[b * K + k] * (double)BitConverter.UInt16BitsToHalf(mat.L2Fp16![r * K + k]);
                    hVec[r] = (double)(Half)(float)hs;
                }
            }
            // Quantize X row b to s4
            int[] xQ = new int[K];
            double[] xSc = new double[nGroups];
            for (int g = 0; g < nGroups; g++)
            {
                float amax = 0f;
                for (int i = 0; i < groupSize; i++)
                    amax = MathF.Max(amax, MathF.Abs(xF32[b * K + g * groupSize + i]));
                double sc = (double)(Half)(amax / 7.0f);
                float inv = amax > 1e-8f ? 7.0f / amax : 0f;
                xSc[g] = sc;
                for (int i = 0; i < groupSize; i++)
                    xQ[g * groupSize + i] = Math.Clamp((int)MathF.Round(xF32[b * K + g * groupSize + i] * inv), -7, 7);
            }
            for (int m = 0; m < M; m++)
            {
                double s4 = 0;
                for (int g = 0; g < nGroups; g++)
                {
                    double sw = (double)BitConverter.UInt16BitsToHalf(mat.WScFp16[m * nGroups + g]);
                    int di = 0;
                    for (int u = 0; u < uPerG; u++)
                    {
                        uint pw = mat.WS4[m * kU32 + g * uPerG + u];
                        for (int j = 0; j < 8; j++)
                        {
                            int qw = ((int)(pw << (28 - j * 4))) >> 28;
                            di += xQ[g * groupSize + (u << 3) + j] * qw;
                        }
                    }
                    s4 += xSc[g] * sw * di;
                }
                double sl = 0;
                if (mat.HasLora)
                {
                    for (int r = 0; r < 32; r++)
                        sl += hVec[r] * (double)BitConverter.UInt16BitsToHalf(mat.L1Fp16![m * 32 + r]);
                }
                yRef[b * M + m] = (float)(s4 + sl + (bias != null ? bias[m] : 0.0));
            }
        }

        using var runner = new CudaSvdQuantRunner(0);
        using var layer = runner.Upload(mat);
        float[] yF16 = new float[B * M];
        float[] yF32 = new float[B * M];
        runner.ForwardHostFp16(layer, xFp16, yF16, B);
        runner.ForwardHostFp32(layer, xF32, yF32, B);

        for (int i = 0; i < yRef.Length; i++)
        {
            Assert.True(float.IsFinite(yF16[i]), $"Non-finite F16 output at {i}");
            Assert.True(float.IsFinite(yF32[i]), $"Non-finite F32 output at {i}");
        }
        ComputeSqnrDb(yRef, yF16, out double cos16);
        ComputeSqnrDb(yRef, yF32, out double cos32);
        _output.WriteLine($"[{runner.DeviceName}] TC={runner.UsesTensorCoreMma} g={groupSize} B={B} M={M} K={K} lora={withLora} bias={withBias}: cos16={cos16:F8}, cos32={cos32:F8}");
        Assert.True(cos16 >= 0.99999, $"FP16 input cosSim={cos16:F8} < 0.99999");
        Assert.True(cos32 >= 0.99999, $"FP32 input cosSim={cos32:F8} < 0.99999");
    }

    [Fact]
    public void CudaSvdQuantRunner_LiveBenchmark_FluxAndWanShape()
    {
        if (!GpuContext.IsSupported) return;
        using var ctx = new GpuContext(0);
        using var runner = new CudaSvdQuantRunner(ctx);

        const int M = 3072, K = 3072, B = 256;
        var rng = new Random(1234);
        float[] w = new float[M * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        SvdQuantPackedMatrix mat;
        fixed (float* pW = w)
            mat = SvdQuantizer.PackPlainW4(pW, M, K, groupSize: 128);

        using var layer = runner.Upload(mat);
        IntPtr dX = ctx.AllocateDevice((nuint)((long)B * K * sizeof(ushort)));
        IntPtr dY = ctx.AllocateDevice((nuint)((long)B * M * sizeof(float)));
        try
        {
            runner.ForwardFp16(layer, dX, dY, B);
            ctx.Synchronize();
            var sw = Stopwatch.StartNew();
            const int reps = 20;
            for (int r = 0; r < reps; r++) runner.ForwardFp16(layer, dX, dY, B);
            ctx.Synchronize();
            sw.Stop();
            double ms = sw.Elapsed.TotalMilliseconds / reps;
            double tops = (2.0 * B * M * K) / (ms * 1e-3) / 1e12;
            _output.WriteLine($"[{runner.DeviceName}] FLUX1-Proj {M}x{K} B={B} g128: {ms * 1000:F1} us ({tops:F2} TOPS)");
        }
        finally
        {
            ctx.FreeDevice(dY);
            ctx.FreeDevice(dX);
        }
    }
}
