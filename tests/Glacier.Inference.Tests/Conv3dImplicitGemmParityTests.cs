namespace Glacier.Inference.Tests;

using System;
using System.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Xunit;
using Xunit.Abstractions;

public sealed unsafe class Conv3dImplicitGemmParityTests
{
    private readonly ITestOutputHelper _output;

    public Conv3dImplicitGemmParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static int ReflectIdx(int idx, int size)
    {
        if (size <= 1) return 0;
        if (idx < 0) return Math.Min(size - 1, -idx);
        if (idx >= size) return Math.Max(0, 2 * (size - 1) - idx);
        return idx;
    }

    private static float[] Conv3dCpuReferenceNhwc(
        float[] xNhwc,
        float[] wTapOutIn,
        float[]? bias,
        float[]? residual,
        int inC, int outC, int t, int h, int w,
        bool causal, bool reflectPad)
    {
        int hw = h * w;
        int totalN = t * hw;
        int tapPlane = outC * inC;
        var y = new float[totalN * outC];

        for (int ti = 0; ti < t; ti++)
        {
            for (int yi = 0; yi < h; yi++)
            {
                for (int xi = 0; xi < w; xi++)
                {
                    int pos = (ti * h + yi) * w + xi;
                    int yBase = pos * outC;
                    for (int oc = 0; oc < outC; oc++)
                    {
                        float sum = bias != null ? bias[oc] : 0f;
                        for (int kt = -1; kt <= 1; kt++)
                        {
                            int it = causal ? Math.Clamp(ti + kt - 1, 0, t - 1) : Math.Clamp(ti + kt, 0, t - 1);
                            for (int ky = -1; ky <= 1; ky++)
                            {
                                int iy = yi + ky;
                                if (reflectPad) iy = ReflectIdx(iy, h);
                                else if (iy < 0 || iy >= h) continue;
                                for (int kx = -1; kx <= 1; kx++)
                                {
                                    int ix = xi + kx;
                                    if (reflectPad) ix = ReflectIdx(ix, w);
                                    else if (ix < 0 || ix >= w) continue;

                                    int tap = (kt + 1) * 9 + (ky + 1) * 3 + (kx + 1);
                                    int xBase = ((it * h + iy) * w + ix) * inC;
                                    int wBase = tap * tapPlane + oc * inC;
                                    for (int ic = 0; ic < inC; ic++)
                                        sum += xNhwc[xBase + ic] * wTapOutIn[wBase + ic];
                                }
                            }
                        }
                        if (residual != null) sum += residual[yBase + oc];
                        y[yBase + oc] = sum;
                    }
                }
            }
        }
        return y;
    }

    private static (double CosSim, float MaxAbs, bool HasNonFinite) ComputeMetrics(ReadOnlySpan<float> reference, ReadOnlySpan<float> actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double dot = 0, normR = 0, normA = 0;
        float maxAbs = 0f;
        bool nonFinite = false;
        for (int i = 0; i < reference.Length; i++)
        {
            float r = reference[i], a = actual[i];
            if (!float.IsFinite(a)) nonFinite = true;
            float diff = MathF.Abs(r - a);
            if (diff > maxAbs) maxAbs = diff;
            dot += (double)r * a;
            normR += (double)r * r;
            normA += (double)a * a;
        }
        double cos = (normR > 0 && normA > 0) ? dot / (Math.Sqrt(normR) * Math.Sqrt(normA)) : 1.0;
        return (cos, maxAbs, nonFinite);
    }

    private static ushort[] ToHalfBits(float[] src)
    {
        var dst = new ushort[src.Length];
        for (int i = 0; i < src.Length; i++)
            dst[i] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(src[i], -65504f, 65504f));
        return dst;
    }

    private void VerifyConv3dOnDriver(NativeGpuDriver driver, IntPtr module, string backendLabel)
    {
        driver.MakeCurrent();
        driver.Check(driver.ModuleGetFunction(out IntPtr fnConv, module, "conv3d_k3_implicit_f16_mma"), "GetFunc(conv3d_k3_implicit_f16_mma)");
        driver.Check(driver.ModuleGetFunction(out IntPtr fnNorm, module, "per_channel_rmsnorm_silu_nhwc_f32_to_f16"), "GetFunc(per_channel_rmsnorm_silu_nhwc_f32_to_f16)");

        var cases = new (int InC, int OutC, int T, int H, int W, bool Causal, bool Reflect, bool WithResidual, bool InPlaceResidual)[]
        {
            // Decoder mode: replicate temporal, reflect spatial, aligned 128x128
            (128, 128, 3, 5, 6, false, true, false, false),
            // Decoder mode with fused in-place residual (Y == residual)
            (128, 128, 2, 4, 5, false, true, true, true),
            // Encoder mode: causal temporal, zero spatial pad, non-multiple-of-32 inC=48, non-multiple-of-16 outC=129
            (48, 129, 3, 4, 5, true, false, true, false),
            // Small tail channels: aligned16=true (16) and unaligned16 (inC=13, outC=29)
            (16, 48, 2, 3, 4, false, true, false, false),
            (13, 29, 2, 3, 4, true, false, true, true),
        };

        var rng = new Random(42);
        void** args = stackalloc void*[11];
        foreach (var tc in cases)
        {
            int totalN = tc.T * tc.H * tc.W;
            var xF32 = new float[totalN * tc.InC];
            var wF32 = new float[27 * tc.OutC * tc.InC];
            var bias = new float[tc.OutC];
            float[]? res = tc.WithResidual ? new float[totalN * tc.OutC] : null;

            float wScale = 0.5f / MathF.Sqrt(tc.InC * 27f);
            for (int i = 0; i < xF32.Length; i++) xF32[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < wF32.Length; i++) wF32[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * wScale;
            for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
            if (res != null)
                for (int i = 0; i < res.Length; i++) res[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            var xH = ToHalfBits(xF32);
            var wH = ToHalfBits(wF32);
            var expected = Conv3dCpuReferenceNhwc(xF32, wF32, bias, res, tc.InC, tc.OutC, tc.T, tc.H, tc.W, tc.Causal, tc.Reflect);

            IntPtr dX = driver.AllocateDevice((nuint)(xH.Length * sizeof(ushort)));
            IntPtr dW = driver.AllocateDevice((nuint)(wH.Length * sizeof(ushort)));
            IntPtr dY = driver.AllocateDevice((nuint)(expected.Length * sizeof(float)));
            IntPtr dB = driver.AllocateDevice((nuint)(bias.Length * sizeof(float)));
            IntPtr dRes = IntPtr.Zero;
            try
            {
                fixed (ushort* px = xH) driver.CopyToDevice(dX, (IntPtr)px, (nuint)(xH.Length * sizeof(ushort)));
                fixed (ushort* pw = wH) driver.CopyToDevice(dW, (IntPtr)pw, (nuint)(wH.Length * sizeof(ushort)));
                fixed (float* pb = bias) driver.CopyToDevice(dB, (IntPtr)pb, (nuint)(bias.Length * sizeof(float)));
                if (res != null)
                {
                    if (tc.InPlaceResidual)
                    {
                        fixed (float* pr = res) driver.CopyToDevice(dY, (IntPtr)pr, (nuint)(res.Length * sizeof(float)));
                        dRes = dY;
                    }
                    else
                    {
                        dRes = driver.AllocateDevice((nuint)(res.Length * sizeof(float)));
                        fixed (float* pr = res) driver.CopyToDevice(dRes, (IntPtr)pr, (nuint)(res.Length * sizeof(float)));
                    }
                }

                int inCA = tc.InC, outCA = tc.OutC, tA = tc.T, hA = tc.H, wA = tc.W;
                int flagsA = (tc.Causal ? 1 : 0) | (tc.Reflect ? 2 : 0);
                args[0] = &dX; args[1] = &dW; args[2] = &dY; args[3] = &dB; args[4] = &dRes;
                args[5] = &inCA; args[6] = &outCA; args[7] = &tA; args[8] = &hA; args[9] = &wA; args[10] = &flagsA;

                uint gx = (uint)((tc.OutC + 127) / 128);
                uint gy = (uint)((totalN + 127) / 128);
                driver.Check(driver.LaunchKernel(fnConv, gx, gy, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(conv3d_k3_implicit_f16_mma)");
                driver.Synchronize();

                var actual = new float[expected.Length];
                fixed (float* pa = actual) driver.CopyToHost((IntPtr)pa, dY, (nuint)(actual.Length * sizeof(float)));

                var (cos, maxAbs, nonFinite) = ComputeMetrics(expected, actual);
                _output.WriteLine($"[{backendLabel}] Conv3D ({tc.InC}->{tc.OutC}, {tc.T}x{tc.H}x{tc.W}, causal={tc.Causal}, refl={tc.Reflect}, res={tc.WithResidual}/{tc.InPlaceResidual}): cos={cos:F6}, maxAbs={maxAbs:E2}");
                Assert.False(nonFinite, $"Non-finite values in {backendLabel} Conv3D output.");
                Assert.True(cos >= 0.9995, $"[{backendLabel}] Conv3D cosine {cos:F6} < 0.9995");
                Assert.True(maxAbs <= 2e-2f, $"[{backendLabel}] Conv3D maxAbs {maxAbs:E2} > 2e-2");
            }
            finally
            {
                driver.FreeDevice(dX);
                driver.FreeDevice(dW);
                driver.FreeDevice(dY);
                driver.FreeDevice(dB);
                if (dRes != IntPtr.Zero && dRes != dY) driver.FreeDevice(dRes);
            }
        }

        // Verify per_channel_rmsnorm_silu_nhwc_f32_to_f16
        {
            const int n = 37, c = 128;
            const float eps = 1e-8f;
            var x = new float[n * c];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            var expected = new float[n * c];
            for (int pos = 0; pos < n; pos++)
            {
                double sq = 0;
                for (int ch = 0; ch < c; ch++) { float v = x[pos * c + ch]; sq += (double)v * v; }
                float inv = 1f / MathF.Sqrt((float)(sq / c) + eps);
                for (int ch = 0; ch < c; ch++)
                {
                    float v = x[pos * c + ch] * inv;
                    expected[pos * c + ch] = v / (1f + MathF.Exp(-v));
                }
            }

            IntPtr dX = driver.AllocateDevice((nuint)(x.Length * sizeof(float)));
            IntPtr dY16 = driver.AllocateDevice((nuint)(x.Length * sizeof(ushort)));
            try
            {
                fixed (float* px = x) driver.CopyToDevice(dX, (IntPtr)px, (nuint)(x.Length * sizeof(float)));
                int cA = c, nA = n, siluA = 1;
                float epsA = eps;
                void** normArgs = stackalloc void*[6] { &dX, &dY16, &cA, &nA, &epsA, &siluA };
                driver.Check(driver.LaunchKernel(fnNorm, (uint)n, 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)normArgs, IntPtr.Zero), "Launch(normSiluNhwcF16)");
                driver.Synchronize();

                var y16 = new ushort[x.Length];
                fixed (ushort* py = y16) driver.CopyToHost((IntPtr)py, dY16, (nuint)(y16.Length * sizeof(ushort)));
                var actual = new float[x.Length];
                for (int i = 0; i < actual.Length; i++) actual[i] = (float)BitConverter.UInt16BitsToHalf(y16[i]);

                var (cos, maxAbs, nonFinite) = ComputeMetrics(expected, actual);
                _output.WriteLine($"[{backendLabel}] PerChannelRmsNormSiluNhwcF16 ({n}x{c}): cos={cos:F6}, maxAbs={maxAbs:E2}");
                Assert.False(nonFinite);
                Assert.True(cos >= 0.9999);
                Assert.True(maxAbs <= 5e-3f);
            }
            finally
            {
                driver.FreeDevice(dX);
                driver.FreeDevice(dY16);
            }
        }
    }

    private void BenchmarkRealisticLtx2Shapes(NativeGpuDriver driver, IntPtr module, string backendLabel)
    {
        driver.MakeCurrent();
        driver.Check(driver.ModuleGetFunction(out IntPtr fnConv, module, "conv3d_k3_implicit_f16_mma"), "GetFunc(conv3d_k3_implicit_f16_mma)");

        // Realistic LTX-2 Video VAE Decoder (512x320, 49 frames) heavy Conv3D layers
        var shapes = new (string Name, int InC, int OutC, int T, int H, int W, int LayerCount)[]
        {
            ("mid_block", 1024, 1024, 7, 10, 16, 10),
            ("up0.resnets", 512, 512, 13, 20, 32, 10),
            ("up1.resnets", 256, 256, 25, 40, 64, 10),
            ("up2.resnets", 128, 128, 49, 80, 128, 10),
            ("conv_out", 128, 48, 49, 80, 128, 1),
        };

        double totalEstimatedMs = 0;
        void** args = stackalloc void*[11];
        foreach (var s in shapes)
        {
            int totalN = s.T * s.H * s.W;
            nuint xBytes = (nuint)((long)totalN * s.InC * sizeof(ushort));
            nuint wBytes = (nuint)((long)27 * s.OutC * s.InC * sizeof(ushort));
            nuint yBytes = (nuint)((long)totalN * s.OutC * sizeof(float));
            nuint bBytes = (nuint)((long)s.OutC * sizeof(float));

            IntPtr dX = driver.AllocateDevice(xBytes);
            IntPtr dW = driver.AllocateDevice(wBytes);
            IntPtr dY = driver.AllocateDevice(yBytes);
            IntPtr dB = driver.AllocateDevice(bBytes);
            try
            {
                driver.Check(driver.MemsetD8(dX, 0x38, xBytes), "Memset(X)");
                driver.Check(driver.MemsetD8(dW, 0x34, wBytes), "Memset(W)");
                driver.Check(driver.MemsetD8(dB, 0, bBytes), "Memset(B)");

                int inCA = s.InC, outCA = s.OutC, tA = s.T, hA = s.H, wA = s.W, flagsA = 2;
                IntPtr resNull = IntPtr.Zero;
                args[0] = &dX; args[1] = &dW; args[2] = &dY; args[3] = &dB; args[4] = &resNull;
                args[5] = &inCA; args[6] = &outCA; args[7] = &tA; args[8] = &hA; args[9] = &wA; args[10] = &flagsA;
                uint gx = (uint)((s.OutC + 127) / 128);
                uint gy = (uint)((totalN + 127) / 128);

                // Warmup
                driver.Check(driver.LaunchKernel(fnConv, gx, gy, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Warmup");
                driver.Synchronize();

                const int iters = 3;
                var sw = Stopwatch.StartNew();
                for (int it = 0; it < iters; it++)
                    driver.Check(driver.LaunchKernel(fnConv, gx, gy, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Bench");
                driver.Synchronize();
                sw.Stop();

                double msPerLayer = sw.Elapsed.TotalMilliseconds / iters;
                double flops = 2.0 * totalN * s.OutC * s.InC * 27.0;
                double tflops = (flops / (msPerLayer * 1e-3)) / 1e12;
                totalEstimatedMs += msPerLayer * s.LayerCount;
                _output.WriteLine($"[{backendLabel}] {s.Name,-12} [{s.InC}->{s.OutC}, {s.T}x{s.H}x{s.W}]: {msPerLayer:F2} ms/conv ({tflops:F2} TFLOPS), x{s.LayerCount} = {msPerLayer * s.LayerCount:F1} ms");
            }
            finally
            {
                driver.FreeDevice(dX);
                driver.FreeDevice(dW);
                driver.FreeDevice(dY);
                driver.FreeDevice(dB);
            }
        }
        _output.WriteLine($"[{backendLabel}] Total estimated 41-layer Conv3D compute time (512x320, 49f): {totalEstimatedMs:F1} ms ({totalEstimatedMs / 1000.0:F2} s)");
    }

    private static float[] DequantQ8_1(sbyte[] q, float[] ds, int tokens, int dim)
    {
        int nb32 = dim >> 5;
        var outF = new float[tokens * dim];
        for (int tok = 0; tok < tokens; tok++)
        {
            for (int blk = 0; blk < nb32; blk++)
            {
                float d = ds[(tok * nb32 + blk) * 2];
                int baseOff = tok * dim + blk * 32;
                for (int i = 0; i < 32; i++)
                    outF[baseOff + i] = q[baseOff + i] * d;
            }
        }
        return outF;
    }

    private static float[] AttentionCpuReference(float[] q, float[] k, float[] v, int nHeads, int headDim, int qTok, int kvTok, float scale)
    {
        var outArr = new float[qTok * nHeads * headDim];
        var scores = new float[kvTok];
        for (int h = 0; h < nHeads; h++)
        {
            for (int qi = 0; qi < qTok; qi++)
            {
                int qBase = (qi * nHeads + h) * headDim;
                float maxS = float.NegativeInfinity;
                for (int ki = 0; ki < kvTok; ki++)
                {
                    int kBase = (ki * nHeads + h) * headDim;
                    double dot = 0;
                    for (int d = 0; d < headDim; d++) dot += (double)q[qBase + d] * k[kBase + d];
                    float s = (float)dot * scale;
                    scores[ki] = s;
                    if (s > maxS) maxS = s;
                }
                double sumE = 0;
                for (int ki = 0; ki < kvTok; ki++) { float e = MathF.Exp(scores[ki] - maxS); scores[ki] = e; sumE += e; }
                float inv = (float)(1.0 / sumE);
                for (int d = 0; d < headDim; d++)
                {
                    double acc = 0;
                    for (int ki = 0; ki < kvTok; ki++) acc += scores[ki] * v[(ki * nHeads + h) * headDim + d];
                    outArr[qBase + d] = (float)acc * inv;
                }
            }
        }
        return outArr;
    }

    private void VerifyFusedDitQ8AndFlashAttn2(NativeGpuDriver driver, IntPtr module, string backendLabel)
    {
        driver.MakeCurrent();
        driver.Check(driver.ModuleGetFunction(out IntPtr fnAdaLnQ8, module, "flux_adaln_q8_1_f32"), "GetFunc(flux_adaln_q8_1_f32)");
        driver.Check(driver.ModuleGetFunction(out IntPtr fnGeluQ8, module, "flux_gelu_q8_1_f32"), "GetFunc(flux_gelu_q8_1_f32)");
        driver.Check(driver.ModuleGetFunction(out IntPtr fnRmsQ8, module, "rms_norm_q8_1_batch"), "GetFunc(rms_norm_q8_1_batch)");
        driver.Check(driver.ModuleGetFunction(out IntPtr fnBiFlash, module, "attention_bidirectional_flash_batch"), "GetFunc(attention_bidirectional_flash_batch)");
        driver.Check(driver.ModuleGetFunction(out IntPtr fnCrossFlash, module, "attention_cross_flash_batch"), "GetFunc(attention_cross_flash_batch)");

        var rng = new Random(1337);

        // 1. Verify flux_adaln_q8_1_f32 (dim=4096 register-cached path AND dim=4160 >4096 fallback)
        void** adaArgs = stackalloc void*[7];
        foreach (int dim in new[] { 4096, 4160 })
        {
            const int tokens = 7;
            int nb32 = dim >> 5;
            var src = new float[tokens * dim];
            var shift = new float[dim];
            var scale = new float[dim];
            for (int i = 0; i < src.Length; i++) src[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            for (int i = 0; i < dim; i++) { shift[i] = (float)(rng.NextDouble() * 0.4 - 0.2); scale[i] = (float)(rng.NextDouble() * 0.4 - 0.2); }

            var expected = new float[tokens * dim];
            for (int tok = 0; tok < tokens; tok++)
            {
                double sum = 0, sq = 0;
                for (int i = 0; i < dim; i++) { float v = src[tok * dim + i]; sum += v; sq += (double)v * v; }
                float mean = (float)(sum / dim);
                float inv = 1f / MathF.Sqrt(MathF.Max(0f, (float)(sq / dim) - mean * mean) + 1e-6f);
                for (int i = 0; i < dim; i++)
                    expected[tok * dim + i] = ((src[tok * dim + i] - mean) * inv) * (1f + scale[i]) + shift[i];
            }

            IntPtr dSrc = driver.AllocateDevice((nuint)(src.Length * sizeof(float)));
            IntPtr dSh = driver.AllocateDevice((nuint)(dim * sizeof(float)));
            IntPtr dSc = driver.AllocateDevice((nuint)(dim * sizeof(float)));
            IntPtr dQ = driver.AllocateDevice((nuint)src.Length);
            IntPtr dDS = driver.AllocateDevice((nuint)(tokens * nb32 * 8));
            try
            {
                fixed (float* pS = src) fixed (float* pSh = shift) fixed (float* pSc = scale)
                {
                    driver.CopyToDevice(dSrc, (IntPtr)pS, (nuint)(src.Length * sizeof(float)));
                    driver.CopyToDevice(dSh, (IntPtr)pSh, (nuint)(dim * sizeof(float)));
                    driver.CopyToDevice(dSc, (IntPtr)pSc, (nuint)(dim * sizeof(float)));
                }
                int tokA = tokens, dimA = dim;
                adaArgs[0] = &dSrc; adaArgs[1] = &dQ; adaArgs[2] = &dDS; adaArgs[3] = &dSh; adaArgs[4] = &dSc; adaArgs[5] = &tokA; adaArgs[6] = &dimA;
                driver.Check(driver.LaunchKernel(fnAdaLnQ8, (uint)tokens, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)adaArgs, IntPtr.Zero), "Launch(flux_adaln_q8_1_f32)");
                driver.Synchronize();

                var qHost = new sbyte[src.Length];
                var dsHost = new float[tokens * nb32 * 2];
                fixed (sbyte* pq = qHost) fixed (float* pds = dsHost)
                {
                    driver.CopyToHost((IntPtr)pq, dQ, (nuint)qHost.Length);
                    driver.CopyToHost((IntPtr)pds, dDS, (nuint)(dsHost.Length * sizeof(float)));
                }
                var deq = DequantQ8_1(qHost, dsHost, tokens, dim);
                var (cos, maxAbs, nonFinite) = ComputeMetrics(expected, deq);
                _output.WriteLine($"[{backendLabel}] flux_adaln_q8_1_f32 (dim={dim}): cos={cos:F6}, maxAbs={maxAbs:E2}");
                Assert.False(nonFinite);
                Assert.True(cos >= 0.9999);
            }
            finally
            {
                driver.FreeDevice(dSrc); driver.FreeDevice(dSh); driver.FreeDevice(dSc); driver.FreeDevice(dQ); driver.FreeDevice(dDS);
            }
        }

        // 2. Verify flux_gelu_q8_1_f32 (FFN dim=16384)
        {
            const int tokens = 5, dim = 16384;
            int nb32 = dim >> 5;
            var src = new float[tokens * dim];
            var expected = new float[tokens * dim];
            for (int i = 0; i < src.Length; i++)
            {
                float x = (float)(rng.NextDouble() * 6.0 - 3.0);
                src[i] = x;
                // exact GELU via rational erf approximation / Math
                double t = 1.0 / (1.0 + 0.3275911 * Math.Abs(x * 0.7071067811865475));
                double erfAbs = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.Exp(-(x * x) * 0.5);
                double erf = x >= 0 ? erfAbs : -erfAbs;
                expected[i] = (float)(x * 0.5 * (1.0 + erf));
            }

            IntPtr dSrc = driver.AllocateDevice((nuint)(src.Length * sizeof(float)));
            IntPtr dQ = driver.AllocateDevice((nuint)src.Length);
            IntPtr dDS = driver.AllocateDevice((nuint)(tokens * nb32 * 8));
            try
            {
                fixed (float* pS = src) driver.CopyToDevice(dSrc, (IntPtr)pS, (nuint)(src.Length * sizeof(float)));
                int tokA = tokens, dimA = dim;
                void** args = stackalloc void*[5] { &dSrc, &dQ, &dDS, &tokA, &dimA };
                driver.Check(driver.LaunchKernel(fnGeluQ8, (uint)((nb32 + 31) / 32), (uint)tokens, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(flux_gelu_q8_1_f32)");
                driver.Synchronize();

                var qHost = new sbyte[src.Length];
                var dsHost = new float[tokens * nb32 * 2];
                fixed (sbyte* pq = qHost) fixed (float* pds = dsHost)
                {
                    driver.CopyToHost((IntPtr)pq, dQ, (nuint)qHost.Length);
                    driver.CopyToHost((IntPtr)pds, dDS, (nuint)(dsHost.Length * sizeof(float)));
                }
                var deq = DequantQ8_1(qHost, dsHost, tokens, dim);
                var (cos, maxAbs, nonFinite) = ComputeMetrics(expected, deq);
                _output.WriteLine($"[{backendLabel}] flux_gelu_q8_1_f32 (dim={dim}): cos={cos:F6}, maxAbs={maxAbs:E2}");
                Assert.False(nonFinite);
                Assert.True(cos >= 0.9999);
            }
            finally
            {
                driver.FreeDevice(dSrc); driver.FreeDevice(dQ); driver.FreeDevice(dDS);
            }
        }

        // 3. Verify rms_norm_q8_1_batch (weight == nullptr unit scale)
        {
            const int tokens = 6, dim = 4096;
            int nb32 = dim >> 5;
            var src = new float[tokens * dim];
            var expected = new float[tokens * dim];
            for (int i = 0; i < src.Length; i++) src[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            for (int tok = 0; tok < tokens; tok++)
            {
                double sq = 0;
                for (int i = 0; i < dim; i++) { float v = src[tok * dim + i]; sq += (double)v * v; }
                float inv = 1f / MathF.Sqrt((float)(sq / dim) + 1e-6f);
                for (int i = 0; i < dim; i++) expected[tok * dim + i] = src[tok * dim + i] * inv;
            }

            IntPtr dSrc = driver.AllocateDevice((nuint)(src.Length * sizeof(float)));
            IntPtr dQ = driver.AllocateDevice((nuint)src.Length);
            IntPtr dDS = driver.AllocateDevice((nuint)(tokens * nb32 * 8));
            try
            {
                fixed (float* pS = src) driver.CopyToDevice(dSrc, (IntPtr)pS, (nuint)(src.Length * sizeof(float)));
                IntPtr wNull = IntPtr.Zero;
                int tokA = tokens, dimA = dim;
                float epsA = 1e-6f;
                void** args = stackalloc void*[7] { &dSrc, &wNull, &dQ, &dDS, &tokA, &dimA, &epsA };
                driver.Check(driver.LaunchKernel(fnRmsQ8, (uint)tokens, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(rms_norm_q8_1_batch)");
                driver.Synchronize();

                var qHost = new sbyte[src.Length];
                var dsHost = new float[tokens * nb32 * 2];
                fixed (sbyte* pq = qHost) fixed (float* pds = dsHost)
                {
                    driver.CopyToHost((IntPtr)pq, dQ, (nuint)qHost.Length);
                    driver.CopyToHost((IntPtr)pds, dDS, (nuint)(dsHost.Length * sizeof(float)));
                }
                var deq = DequantQ8_1(qHost, dsHost, tokens, dim);
                var (cos, maxAbs, nonFinite) = ComputeMetrics(expected, deq);
                _output.WriteLine($"[{backendLabel}] rms_norm_q8_1_batch (dim={dim}, w=null): cos={cos:F6}, maxAbs={maxAbs:E2}");
                Assert.False(nonFinite);
                Assert.True(cos >= 0.9999);
            }
            finally
            {
                driver.FreeDevice(dSrc); driver.FreeDevice(dQ); driver.FreeDevice(dDS);
            }
        }

        // 4. Verify Tensor Core / Tiled FlashAttention-2 (bidirectional & cross, HD=128/64/80, odd seq lengths!)
        var faCases = new (int Heads, int Hd, int QTok, int KvTok)[]
        {
            (4, 128, 95, 95),   // bidirectional, non-multiple of 32/64
            (4, 128, 37, 17),   // cross, kv <= 32 (wK=1 inactive!)
            (4, 64,  73, 131),  // cross HD=64 (A2V / V2A)
            (2, 80,  41, 41),   // non-64/128 scalar fallback
        };
        void** faArgs = stackalloc void*[9];
        foreach (var fc in faCases)
        {
            var q = new float[fc.QTok * fc.Heads * fc.Hd];
            var k = new float[fc.KvTok * fc.Heads * fc.Hd];
            var v = new float[fc.KvTok * fc.Heads * fc.Hd];
            for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < k.Length; i++) k[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            float scale = 1f / MathF.Sqrt(fc.Hd);
            var expected = AttentionCpuReference(q, k, v, fc.Heads, fc.Hd, fc.QTok, fc.KvTok, scale);

            IntPtr dQ = driver.AllocateDevice((nuint)(q.Length * sizeof(float)));
            IntPtr dK = driver.AllocateDevice((nuint)(k.Length * sizeof(float)));
            IntPtr dV = driver.AllocateDevice((nuint)(v.Length * sizeof(float)));
            IntPtr dO = driver.AllocateDevice((nuint)(expected.Length * sizeof(float)));
            try
            {
                fixed (float* pq = q) fixed (float* pk = k) fixed (float* pv = v)
                {
                    driver.CopyToDevice(dQ, (IntPtr)pq, (nuint)(q.Length * sizeof(float)));
                    driver.CopyToDevice(dK, (IntPtr)pk, (nuint)(k.Length * sizeof(float)));
                    driver.CopyToDevice(dV, (IntPtr)pv, (nuint)(v.Length * sizeof(float)));
                }
                int hA = fc.Heads, hdA = fc.Hd, qtA = fc.QTok, kvtA = fc.KvTok;
                float scA = scale;
                uint gy = (uint)((fc.QTok + 31) / 32);
                if (fc.QTok == fc.KvTok)
                {
                    faArgs[0] = &dQ; faArgs[1] = &dK; faArgs[2] = &dV; faArgs[3] = &dO;
                    faArgs[4] = &hA; faArgs[5] = &hdA; faArgs[6] = &qtA; faArgs[7] = &scA;
                    driver.Check(driver.LaunchKernel(fnBiFlash, (uint)fc.Heads, gy, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)faArgs, IntPtr.Zero), "Launch(biFlash)");
                }
                else
                {
                    faArgs[0] = &dQ; faArgs[1] = &dK; faArgs[2] = &dV; faArgs[3] = &dO;
                    faArgs[4] = &hA; faArgs[5] = &hdA; faArgs[6] = &qtA; faArgs[7] = &kvtA; faArgs[8] = &scA;
                    driver.Check(driver.LaunchKernel(fnCrossFlash, (uint)fc.Heads, gy, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)faArgs, IntPtr.Zero), "Launch(crossFlash)");
                }
                driver.Synchronize();

                var actual = new float[expected.Length];
                fixed (float* po = actual) driver.CopyToHost((IntPtr)po, dO, (nuint)(actual.Length * sizeof(float)));
                var (cos, maxAbs, nonFinite) = ComputeMetrics(expected, actual);
                _output.WriteLine($"[{backendLabel}] FlashAttn2 (H={fc.Heads}, D={fc.Hd}, Q={fc.QTok}, KV={fc.KvTok}): cos={cos:F6}, maxAbs={maxAbs:E2}");
                Assert.False(nonFinite);
                Assert.True(cos >= 0.9999, $"[{backendLabel}] FA2 cosine {cos:F6} < 0.9999");
                Assert.True(maxAbs <= 5e-3f, $"[{backendLabel}] FA2 maxAbs {maxAbs:E2} > 5e-3");
            }
            finally
            {
                driver.FreeDevice(dQ); driver.FreeDevice(dK); driver.FreeDevice(dV); driver.FreeDevice(dO);
            }
        }

        // 5. Benchmark LTX-2 Video Self-Attention (1120x1120, 32 heads, D=128)
        {
            const int heads = 32, hd = 128, nTok = 1120;
            nuint bytes = (nuint)((long)nTok * heads * hd * sizeof(float));
            IntPtr dQ = driver.AllocateDevice(bytes);
            IntPtr dK = driver.AllocateDevice(bytes);
            IntPtr dV = driver.AllocateDevice(bytes);
            IntPtr dO = driver.AllocateDevice(bytes);
            try
            {
                driver.Check(driver.MemsetD8(dQ, 0x3C, bytes), "Memset(Q)");
                driver.Check(driver.MemsetD8(dK, 0x3C, bytes), "Memset(K)");
                driver.Check(driver.MemsetD8(dV, 0x3C, bytes), "Memset(V)");
                int hA = heads, hdA = hd, qtA = nTok;
                float scA = 1f / MathF.Sqrt(hd);
                faArgs[0] = &dQ; faArgs[1] = &dK; faArgs[2] = &dV; faArgs[3] = &dO;
                faArgs[4] = &hA; faArgs[5] = &hdA; faArgs[6] = &qtA; faArgs[7] = &scA;
                uint gy = (uint)((nTok + 31) / 32);

                driver.Check(driver.LaunchKernel(fnBiFlash, heads, gy, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)faArgs, IntPtr.Zero), "Warmup(FA2)");
                driver.Synchronize();

                const int iters = 10;
                var sw = Stopwatch.StartNew();
                for (int it = 0; it < iters; it++)
                    driver.Check(driver.LaunchKernel(fnBiFlash, heads, gy, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)faArgs, IntPtr.Zero), "Bench(FA2)");
                driver.Synchronize();
                sw.Stop();

                double ms = sw.Elapsed.TotalMilliseconds / iters;
                double flops = 4.0 * heads * nTok * nTok * hd;
                double tflops = (flops / (ms * 1e-3)) / 1e12;
                _output.WriteLine($"[{backendLabel}] LTX-2 VideoSelf FA2 (1120x1120, H=32, D=128): {ms:F3} ms/blk ({tflops:F2} TFLOPS, 384 blks = {ms * 384:F0} ms)");
            }
            finally
            {
                driver.FreeDevice(dQ); driver.FreeDevice(dK); driver.FreeDevice(dV); driver.FreeDevice(dO);
            }
        }

        // 6. Benchmark LTX-2 DiT Q4_K GEMMs: gemm_q4_k_mma_q8 vs gemm_q4_k_f16_mma_fast (if available)
        if (driver.ModuleGetFunction(out IntPtr fnQ4KQ8, module, "gemm_q4_k_mma_q8") == 0)
        {
            bool hasF16Fast = driver.ModuleGetFunction(out IntPtr fnQ4KF16Fast, module, "gemm_q4_k_f16_mma_fast") == 0
                && !backendLabel.StartsWith("HIP", StringComparison.Ordinal);
            var gemmShapes = new (string Name, int B, int M, int K)[]
            {
                ("DiT_AttnProj", 1120, 4096, 4096),
                ("DiT_FfnUp",    1120, 16384, 4096),
                ("DiT_FfnDown",  1120, 4096, 16384),
            };
            void** gArgs = stackalloc void*[9];
            foreach (var gs in gemmShapes)
            {
                int nbK = gs.K >> 8;
                int nb32 = gs.K >> 5;
                IntPtr dW = driver.AllocateDevice((nuint)((long)gs.M * nbK * 144));
                IntPtr dY = driver.AllocateDevice((nuint)((long)gs.B * gs.M * sizeof(float)));
                IntPtr dXQ = driver.AllocateDevice((nuint)((long)gs.B * gs.K));
                IntPtr dXDS = driver.AllocateDevice((nuint)((long)gs.B * nb32 * 8));
                IntPtr dXF16 = hasF16Fast ? driver.AllocateDevice((nuint)((long)gs.B * gs.K * 2)) : IntPtr.Zero;
                try
                {
                    driver.Check(driver.MemsetD8(dW, 0x11, (nuint)((long)gs.M * nbK * 144)), "Memset(W)");
                    driver.Check(driver.MemsetD8(dXQ, 0x11, (nuint)((long)gs.B * gs.K)), "Memset(XQ)");
                    driver.Check(driver.MemsetD8(dXDS, 0x3C, (nuint)((long)gs.B * nb32 * 8)), "Memset(XDS)");
                    if (hasF16Fast) driver.Check(driver.MemsetD8(dXF16, 0x3C, (nuint)((long)gs.B * gs.K * 2)), "Memset(XF16)");

                    int kA = gs.K, mA = gs.M, bA = gs.B;
                    IntPtr nullPtr = IntPtr.Zero;
                    gArgs[0] = &dY; gArgs[1] = &dXQ; gArgs[2] = &dXDS; gArgs[3] = &dW;
                    gArgs[4] = &kA; gArgs[5] = &mA; gArgs[6] = &bA; gArgs[7] = &nullPtr; gArgs[8] = &nullPtr;
                    uint gx = (uint)((gs.M + 127) / 128);
                    uint gy = (uint)((gs.B + 63) / 64);

                    driver.Check(driver.LaunchKernel(fnQ4KQ8, gx, gy, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)gArgs, IntPtr.Zero), "Warmup(q4k_q8)");
                    driver.Synchronize();
                    const int iters = 10;
                    var sw = Stopwatch.StartNew();
                    for (int it = 0; it < iters; it++)
                        driver.Check(driver.LaunchKernel(fnQ4KQ8, gx, gy, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)gArgs, IntPtr.Zero), "Bench(q4k_q8)");
                    driver.Synchronize();
                    sw.Stop();
                    double msQ8 = sw.Elapsed.TotalMilliseconds / iters;
                    double flops = 2.0 * gs.B * gs.M * gs.K;
                    double tflopsQ8 = (flops / (msQ8 * 1e-3)) / 1e12;

                    string extra = string.Empty;
                    if (hasF16Fast)
                    {
                        gArgs[0] = &dY; gArgs[1] = &dXF16; gArgs[2] = &dW;
                        gArgs[3] = &kA; gArgs[4] = &mA; gArgs[5] = &bA; gArgs[6] = &nullPtr; gArgs[7] = &nullPtr;
                        driver.Check(driver.LaunchKernel(fnQ4KF16Fast, gx, gy, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)gArgs, IntPtr.Zero), "Warmup(q4k_f16)");
                        driver.Synchronize();
                        sw.Restart();
                        for (int it = 0; it < iters; it++)
                            driver.Check(driver.LaunchKernel(fnQ4KF16Fast, gx, gy, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)gArgs, IntPtr.Zero), "Bench(q4k_f16)");
                        driver.Synchronize();
                        sw.Stop();
                        double msF16 = sw.Elapsed.TotalMilliseconds / iters;
                        double tflopsF16 = (flops / (msF16 * 1e-3)) / 1e12;
                        extra = $" | f16_mma_fast={msF16:F3} ms ({tflopsF16:F2} TFLOPS, {msQ8 / msF16:F2}x)";
                    }
                    _output.WriteLine($"[{backendLabel}] {gs.Name,-12} [{gs.B}x{gs.M}x{gs.K}]: q4k_mma_q8={msQ8:F3} ms ({tflopsQ8:F2} TFLOPS){extra}");
                }
                finally
                {
                    driver.FreeDevice(dW); driver.FreeDevice(dY); driver.FreeDevice(dXQ); driver.FreeDevice(dXDS);
                    if (dXF16 != IntPtr.Zero) driver.FreeDevice(dXF16);
                }
            }
        }
    }

    [Fact]
    public void Conv3dImplicitGemm_Cuda_MatchesCpuReferenceAndBenchmarks()
    {
        if (!NativeGpuDriver.IsCudaSupported)
        {
            _output.WriteLine("CUDA not available on this host; skipping.");
            return;
        }

        using var driver = NativeGpuDriver.CreateCuda(0);
        byte[] cubin = KernelCompiler.GetOrCompileKernels(driver.ArchString);
        driver.MakeCurrent();
        driver.Check(driver.ModuleLoadData(out IntPtr module, cubin), "cuModuleLoadData");
        try
        {
            VerifyConv3dOnDriver(driver, module, $"CUDA {driver.DeviceName} ({driver.ArchString})");
            VerifyFusedDitQ8AndFlashAttn2(driver, module, $"CUDA {driver.DeviceName} ({driver.ArchString})");
            BenchmarkRealisticLtx2Shapes(driver, module, $"CUDA {driver.DeviceName} ({driver.ArchString})");
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }

    [Fact]
    public void Conv3dImplicitGemm_Hip_MatchesCpuReferenceAndBenchmarks()
    {
        if (!NativeGpuDriver.IsHipSupported)
        {
            _output.WriteLine("AMD HIP not available on this host; skipping.");
            return;
        }

        using var driver = NativeGpuDriver.CreateHip(0);
        byte[] hsaco = KernelCompiler.GetHipKernels(driver.ArchString);
        driver.MakeCurrent();
        driver.Check(driver.ModuleLoadData(out IntPtr module, hsaco), "hipModuleLoadData");
        try
        {
            VerifyConv3dOnDriver(driver, module, $"HIP {driver.DeviceName} ({driver.ArchString}, Wave{driver.WarpSize})");
            VerifyFusedDitQ8AndFlashAttn2(driver, module, $"HIP {driver.DeviceName} ({driver.ArchString}, Wave{driver.WarpSize})");
            BenchmarkRealisticLtx2Shapes(driver, module, $"HIP {driver.DeviceName} ({driver.ArchString}, Wave{driver.WarpSize})");
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }
}
