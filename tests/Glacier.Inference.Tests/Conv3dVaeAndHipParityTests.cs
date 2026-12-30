namespace Glacier.Inference.Tests;

using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Gpu;
using Xunit;
using Xunit.Abstractions;

public sealed unsafe class Conv3dVaeAndHipParityTests
{
    private readonly ITestOutputHelper _output;

    public Conv3dVaeAndHipParityTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void VideoVaeAndDiffusionKernels_MatchCpuReference_OnCudaAndHip()
    {
        bool testedAny = false;
        if (NativeGpuDriver.IsCudaSupported)
        {
            testedAny = true;
            VerifyOnBackend(isHip: false);
        }
        if (NativeGpuDriver.IsHipSupported)
        {
            testedAny = true;
            VerifyOnBackend(isHip: true);
        }

        if (!testedAny)
            _output.WriteLine("No CUDA or HIP runtime detected; skipping GPU parity check.");
    }

    private void VerifyOnBackend(bool isHip)
    {
        using NativeGpuDriver driver = isHip ? NativeGpuDriver.CreateHip(0) : NativeGpuDriver.CreateCuda(0);
        byte[] image = isHip
            ? KernelCompiler.GetHipKernels(driver.ArchString)
            : KernelCompiler.GetOrCompileKernels(driver.ArchString);

        driver.MakeCurrent();
        driver.Check(driver.ModuleLoadData(out IntPtr module, image), "ModuleLoadData");
        try
        {
            driver.Check(driver.ModuleGetFunction(out IntPtr fnIm2Col, module, "conv3d_im2col_f32"), "Get(conv3d_im2col_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnScatter, module, "conv3d_scatter_ch_first_f32"), "Get(conv3d_scatter_ch_first_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnNormSilu, module, "per_channel_rmsnorm_silu_f32"), "Get(per_channel_rmsnorm_silu_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnRope, module, "rope_split_headband_in_vram"), "Get(rope_split_headband_in_vram)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnFlash, module, "attention_bidirectional_flash_batch"), "Get(attention_bidirectional_flash_batch)");

            string label = isHip ? $"HIP({driver.DeviceName}/{driver.ArchString})" : $"CUDA({driver.DeviceName}/{driver.ArchString})";
            VerifyIm2Col(driver, fnIm2Col, label, causal: 0, reflectPad: 1);
            VerifyIm2Col(driver, fnIm2Col, label, causal: 1, reflectPad: 0);
            VerifyScatter(driver, fnScatter, label);
            VerifyPerChannelNormSilu(driver, fnNormSilu, label);
            VerifyHeadBandRope(driver, fnRope, label);
            VerifyFlashBiAttn(driver, fnFlash, label);
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }

    private void VerifyIm2Col(NativeGpuDriver driver, IntPtr fn, string label, int causal, int reflectPad)
    {
        const int inC = 4, t = 3, h = 5, w = 6, t0 = 1, tc = 2;
        int hw = h * w, totalN = t * hw, kCols = inC * 27, nChunk = tc * hw;
        var x = MakeRamp(inC * totalN, 0.25f);
        var cpu = new float[nChunk * kCols];

        for (int lt = 0; lt < tc; lt++)
        {
            int ti = t0 + lt;
            for (int yi = 0; yi < h; yi++)
            {
                for (int xi = 0; xi < w; xi++)
                {
                    int row = ((lt * h + yi) * w + xi) * kCols;
                    int k = 0;
                    for (int ic = 0; ic < inC; ic++)
                    {
                        for (int kt = -1; kt <= 1; kt++)
                        {
                            int it = causal != 0 ? Math.Max(0, ti + kt - 1) : Math.Clamp(ti + kt, 0, t - 1);
                            for (int ky = -1; ky <= 1; ky++)
                            {
                                for (int kx = -1; kx <= 1; kx++)
                                {
                                    int iy = yi + ky, ix = xi + kx;
                                    if (reflectPad != 0)
                                    {
                                        iy = Reflect(iy, h);
                                        ix = Reflect(ix, w);
                                        cpu[row + k++] = x[((ic * totalN) + it * hw) + iy * w + ix];
                                    }
                                    else
                                    {
                                        cpu[row + k++] = (iy < 0 || iy >= h || ix < 0 || ix >= w)
                                            ? 0f
                                            : x[((ic * totalN) + it * hw) + iy * w + ix];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        IntPtr dX = Upload(driver, x);
        IntPtr dCol = driver.AllocateDevice((nuint)(cpu.Length * sizeof(float)));
        try
        {
            int cArg = inC, tArg = t, hArg = h, wArg = w, t0Arg = t0, tcArg = tc, causArg = causal, refArg = reflectPad;
            void** args = stackalloc void*[10] { &dX, &dCol, &cArg, &tArg, &hArg, &wArg, &t0Arg, &tcArg, &causArg, &refArg };
            uint grid = (uint)((cpu.Length + 255) / 256);
            driver.Check(driver.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(im2col)");
            driver.Synchronize();

            var gpu = Download(driver, dCol, cpu.Length);
            float maxDiff = MaxDiff(cpu, gpu);
            _output.WriteLine($"{label} conv3d_im2col(causal={causal},reflect={reflectPad}): maxDiff={maxDiff:E3}");
            Assert.True(maxDiff == 0f, $"{label} im2col mismatch: {maxDiff}");
        }
        finally { driver.FreeDevice(dX); driver.FreeDevice(dCol); }
    }

    private void VerifyScatter(NativeGpuDriver driver, IntPtr fn, string label)
    {
        const int outC = 8, totalN = 20, outOffT = 6, n = 10;
        var yNT = MakeRamp(n * outC, 0.5f);
        var cpu = new float[outC * totalN];
        for (int oc = 0; oc < outC; oc++)
            for (int pos = 0; pos < n; pos++)
                cpu[oc * totalN + outOffT + pos] = yNT[pos * outC + oc];

        IntPtr dSrc = Upload(driver, yNT);
        IntPtr dDst = driver.AllocateDevice((nuint)(cpu.Length * sizeof(float)));
        driver.MemsetD8(dDst, 0, (nuint)(cpu.Length * sizeof(float)));
        try
        {
            int ocArg = outC, tnArg = totalN, offArg = outOffT, nArg = n;
            void** args = stackalloc void*[6] { &dSrc, &dDst, &ocArg, &tnArg, &offArg, &nArg };
            uint grid = (uint)((yNT.Length + 255) / 256);
            driver.Check(driver.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(scatter)");
            driver.Synchronize();

            var gpu = Download(driver, dDst, cpu.Length);
            float maxDiff = MaxDiff(cpu, gpu);
            _output.WriteLine($"{label} conv3d_scatter_ch_first_f32: maxDiff={maxDiff:E3}");
            Assert.Equal(0f, maxDiff);
        }
        finally { driver.FreeDevice(dSrc); driver.FreeDevice(dDst); }
    }

    private void VerifyPerChannelNormSilu(NativeGpuDriver driver, IntPtr fn, string label)
    {
        const int c = 16, n = 35;
        const float eps = 1e-8f;
        var cpu = MakeRamp(c * n, 0.7f);
        var gpuIn = (float[])cpu.Clone();
        for (int pos = 0; pos < n; pos++)
        {
            double s = 0;
            for (int ch = 0; ch < c; ch++) { float v = cpu[ch * n + pos]; s += v * v; }
            float inv = 1f / MathF.Sqrt((float)(s / c) + eps);
            for (int ch = 0; ch < c; ch++)
            {
                float v = cpu[ch * n + pos] * inv;
                cpu[ch * n + pos] = v / (1f + MathF.Exp(-v));
            }
        }

        IntPtr dX = Upload(driver, gpuIn);
        try
        {
            int cArg = c, nArg = n, siluArg = 1;
            float epsArg = eps;
            void** args = stackalloc void*[5] { &dX, &cArg, &nArg, &epsArg, &siluArg };
            uint grid = (uint)((n + 255) / 256);
            driver.Check(driver.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(normSilu)");
            driver.Synchronize();

            var gpu = Download(driver, dX, cpu.Length);
            float maxDiff = MaxDiff(cpu, gpu);
            _output.WriteLine($"{label} per_channel_rmsnorm_silu_f32: maxDiff={maxDiff:E3}");
            Assert.True(maxDiff < 1e-5f, $"{label} normSilu maxDiff={maxDiff}");
        }
        finally { driver.FreeDevice(dX); }
    }

    private void VerifyHeadBandRope(NativeGpuDriver driver, IntPtr fn, string label)
    {
        const int tokens = 12, heads = 4, headDim = 64, half = 32;
        var qk = MakeRamp(tokens * heads * headDim, 0.3f);
        var cos = MakeRamp(tokens * heads * half, 0.9f);
        var sin = MakeRamp(tokens * heads * half, 0.4f);
        var cpu = (float[])qk.Clone();
        for (int tok = 0; tok < tokens; tok++)
            for (int h = 0; h < heads; h++)
            {
                int b = (tok * heads + h) * headDim;
                int cb = (tok * heads + h) * half;
                for (int i = 0; i < half; i++)
                {
                    float x0 = cpu[b + i], x1 = cpu[b + half + i];
                    cpu[b + i] = x0 * cos[cb + i] - x1 * sin[cb + i];
                    cpu[b + half + i] = x1 * cos[cb + i] + x0 * sin[cb + i];
                }
            }

        IntPtr dQ = Upload(driver, qk), dC = Upload(driver, cos), dS = Upload(driver, sin);
        try
        {
            int tokArg = tokens, hArg = heads, hdArg = headDim;
            void** args = stackalloc void*[6] { &dQ, &dC, &dS, &tokArg, &hArg, &hdArg };
            driver.Check(driver.LaunchKernel(fn, tokens, heads, 1, half, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(rope)");
            driver.Synchronize();

            var gpu = Download(driver, dQ, cpu.Length);
            float maxDiff = MaxDiff(cpu, gpu);
            _output.WriteLine($"{label} rope_split_headband_in_vram: maxDiff={maxDiff:E3}");
            Assert.True(maxDiff < 1e-5f, $"{label} rope maxDiff={maxDiff}");
        }
        finally { driver.FreeDevice(dQ); driver.FreeDevice(dC); driver.FreeDevice(dS); }
    }

    private void VerifyFlashBiAttn(NativeGpuDriver driver, IntPtr fn, string label)
    {
        const int nHeads = 4, headDim = 64, seqLen = 37;
        float scale = 1f / MathF.Sqrt(headDim);
        int len = seqLen * nHeads * headDim;
        var q = MakeRamp(len, 0.25f);
        var k = MakeRamp(len, -0.2f);
        var v = MakeRamp(len, 0.35f);
        var cpu = new float[len];

        for (int h = 0; h < nHeads; h++)
        {
            var scores = new float[seqLen];
            for (int qi = 0; qi < seqLen; qi++)
            {
                float maxS = float.NegativeInfinity;
                int qb = (qi * nHeads + h) * headDim;
                for (int ki = 0; ki < seqLen; ki++)
                {
                    int kb = (ki * nHeads + h) * headDim;
                    float dot = 0;
                    for (int d = 0; d < headDim; d++) dot += q[qb + d] * k[kb + d];
                    scores[ki] = dot * scale;
                    if (scores[ki] > maxS) maxS = scores[ki];
                }
                float sumE = 0;
                for (int ki = 0; ki < seqLen; ki++) { scores[ki] = MathF.Exp(scores[ki] - maxS); sumE += scores[ki]; }
                for (int d = 0; d < headDim; d++)
                {
                    float acc = 0;
                    for (int ki = 0; ki < seqLen; ki++) acc += scores[ki] * v[(ki * nHeads + h) * headDim + d];
                    cpu[qb + d] = acc / sumE;
                }
            }
        }

        IntPtr dQ = Upload(driver, q), dK = Upload(driver, k), dV = Upload(driver, v);
        IntPtr dO = driver.AllocateDevice((nuint)(len * sizeof(float)));
        try
        {
            int nh = nHeads, hd = headDim, sl = seqLen;
            float sc = scale;
            void** args = stackalloc void*[8] { &dQ, &dK, &dV, &dO, &nh, &hd, &sl, &sc };
            uint gridY = (uint)((seqLen + 31) / 32);
            driver.Check(driver.LaunchKernel(fn, nHeads, gridY, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(flashBi)");
            driver.Synchronize();

            var gpu = Download(driver, dO, len);
            float maxDiff = MaxDiff(cpu, gpu);
            _output.WriteLine($"{label} attention_bidirectional_flash_batch: maxDiff={maxDiff:E3}");
            Assert.True(maxDiff < 1e-4f, $"{label} flashBi maxDiff={maxDiff}");
        }
        finally { driver.FreeDevice(dQ); driver.FreeDevice(dK); driver.FreeDevice(dV); driver.FreeDevice(dO); }
    }

    private static IntPtr Upload(NativeGpuDriver d, float[] data)
    {
        nuint bytes = (nuint)(data.Length * sizeof(float));
        IntPtr ptr = d.AllocateDevice(bytes);
        fixed (float* p = data) d.MemcpyHtoD(ptr, (IntPtr)p, bytes);
        return ptr;
    }

    private static float[] Download(NativeGpuDriver d, IntPtr ptr, int count)
    {
        var arr = new float[count];
        fixed (float* p = arr) d.MemcpyDtoH((IntPtr)p, ptr, (nuint)(count * sizeof(float)));
        return arr;
    }

    private static float[] MakeRamp(int n, float s)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = MathF.Sin((i + 1) * 0.31f) * s;
        return a;
    }

    private static int Reflect(int i, int s)
    {
        if (s <= 1) return 0;
        if (i < 0) return Math.Min(s - 1, -i);
        if (i >= s) return Math.Max(0, 2 * (s - 1) - i);
        return i;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }
}
