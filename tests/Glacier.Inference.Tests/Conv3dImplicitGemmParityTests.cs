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
            BenchmarkRealisticLtx2Shapes(driver, module, $"HIP {driver.DeviceName} ({driver.ArchString}, Wave{driver.WarpSize})");
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }
}
