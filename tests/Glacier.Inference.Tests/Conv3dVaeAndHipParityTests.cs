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
            driver.Check(driver.ModuleGetFunction(out IntPtr fnUp3d, module, "vae_upsample3d_residual_f32"), "Get(vae_upsample3d_residual_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnUnpatch, module, "vae_unpatchify_rgb24_f32"), "Get(vae_unpatchify_rgb24_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnRep0, module, "vae_replicate_first_frame_f32"), "Get(vae_replicate_first_frame_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnDown3d, module, "vae_downsample3d_residual_f32"), "Get(vae_downsample3d_residual_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnNormRope, module, "rmsnorm_rope_split_headband_f32"), "Get(rmsnorm_rope_split_headband_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnGemmaNorm, module, "gemma_rmsnorm_f32"), "Get(gemma_rmsnorm_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnGemmaGeluMul, module, "gemma_gelu_mul_f32"), "Get(gemma_gelu_mul_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnGemmaAttn, module, "gemma_causal_gqa_attn_f32"), "Get(gemma_causal_gqa_attn_f32)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnAdaLn, module, "flux_adaln_kernel"), "Get(flux_adaln_kernel)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnResGated, module, "flux_residual_gated"), "Get(flux_residual_gated)");

            string label = isHip ? $"HIP({driver.DeviceName}/{driver.ArchString})" : $"CUDA({driver.DeviceName}/{driver.ArchString})";
            VerifyIm2Col(driver, fnIm2Col, label, causal: 0, reflectPad: 1);
            VerifyIm2Col(driver, fnIm2Col, label, causal: 1, reflectPad: 0);
            VerifyScatter(driver, fnScatter, label);
            VerifyPerChannelNormSilu(driver, fnNormSilu, label);
            VerifyHeadBandRope(driver, fnRope, label);
            VerifyFlashBiAttn(driver, fnFlash, label);
            VerifyUpsample3dResidual(driver, fnUp3d, label);
            VerifyUnpatchifyRgb24(driver, fnUnpatch, label);
            VerifyReplicateAndDownsample3d(driver, fnRep0, fnDown3d, label);
            VerifyFusedRmsNormRopeHeadBand(driver, fnNormRope, label);
            VerifyGemmaOps(driver, fnGemmaNorm, fnGemmaGeluMul, fnGemmaAttn, label);
            VerifyVectorizedAdaLnAndResidualGated(driver, fnAdaLn, fnResGated, label);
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

    private void VerifyUpsample3dResidual(NativeGpuDriver driver, IntPtr fn, string label)
    {
        const int inC = 16, outC = 8, t = 2, h = 3, w = 4;
        int outT = 2 * t - 1, outH = 2 * h, outW = 2 * w;
        int resGroups = inC / 8;
        var cy = MakeRamp(outC * 8 * t * h * w, 0.4f);
        var x = MakeRamp(inC * t * h * w, 0.3f);
        var cpu = new float[outC * outT * outH * outW];

        for (int oc = 0; oc < outC; oc++)
        {
            int srcResC = oc % resGroups;
            for (int ti = 0; ti < t; ti++)
                for (int dt = 0; dt < 2; dt++)
                {
                    int ot = ti * 2 + dt - 1;
                    if (ot < 0) continue;
                    for (int yi = 0; yi < h; yi++)
                        for (int dy = 0; dy < 2; dy++)
                        {
                            int oy = yi * 2 + dy;
                            for (int xi = 0; xi < w; xi++)
                                for (int dx = 0; dx < 2; dx++)
                                {
                                    int ox = xi * 2 + dx;
                                    int convCh = (((oc * 2 + dt) * 2 + dy) * 2) + dx;
                                    int resCh = (((srcResC * 2 + dt) * 2 + dy) * 2) + dx;
                                    cpu[((oc * outT + ot) * outH + oy) * outW + ox] =
                                        cy[((convCh * t + ti) * h + yi) * w + xi] +
                                        x[((resCh * t + ti) * h + yi) * w + xi];
                                }
                        }
                }
        }

        IntPtr dCy = Upload(driver, cy), dX = Upload(driver, x);
        IntPtr dOut = driver.AllocateDevice((nuint)(cpu.Length * sizeof(float)));
        try
        {
            int ocA = outC, icA = inC, tA = t, hA = h, wA = w;
            void** args = stackalloc void*[8] { &dCy, &dX, &dOut, &ocA, &icA, &tA, &hA, &wA };
            uint grid = (uint)((cpu.Length + 255) / 256);
            driver.Check(driver.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(up3d)");
            driver.Synchronize();

            var gpu = Download(driver, dOut, cpu.Length);
            float maxDiff = MaxDiff(cpu, gpu);
            _output.WriteLine($"{label} vae_upsample3d_residual_f32: maxDiff={maxDiff:E3}");
            Assert.True(maxDiff < 1e-6f, $"{label} up3d maxDiff={maxDiff}");
        }
        finally { driver.FreeDevice(dCy); driver.FreeDevice(dX); driver.FreeDevice(dOut); }
    }

    private void VerifyUnpatchifyRgb24(NativeGpuDriver driver, IntPtr fn, string label)
    {
        const int t = 2, h = 3, w = 4, p = 4, pt = 1;
        int c = 3 * pt * p * p;
        var feat = MakeRamp(c * t * h * w, 1.15f);
        int outH = h * p, outW = w * p;
        var cpu = new byte[t * pt * outH * outW * 3];
        for (int ti = 0; ti < t; ti++)
            for (int pti = 0; pti < pt; pti++)
                for (int yi = 0; yi < h; yi++)
                    for (int py = 0; py < p; py++)
                        for (int xi = 0; xi < w; xi++)
                            for (int px = 0; px < p; px++)
                            {
                                int oy = yi * p + py, ox = xi * p + px;
                                int dst = (((ti * pt + pti) * outH + oy) * outW + ox) * 3;
                                for (int oc = 0; oc < 3; oc++)
                                {
                                    int srcCh = (((oc * pt) + pti) * p + px) * p + py;
                                    float v = feat[((srcCh * t + ti) * h + yi) * w + xi];
                                    float u = Math.Clamp(v * 0.5f + 0.5f, 0f, 1f);
                                    cpu[dst + oc] = (byte)MathF.Round(u * 255f);
                                }
                            }

        IntPtr dFeat = Upload(driver, feat);
        IntPtr dRgb = driver.AllocateDevice((nuint)cpu.Length);
        try
        {
            int tA = t, hA = h, wA = w, pA = p, ptA = pt;
            void** args = stackalloc void*[7] { &dFeat, &dRgb, &tA, &hA, &wA, &pA, &ptA };
            uint grid = (uint)(((t * pt * outH * outW) + 255) / 256);
            driver.Check(driver.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(unpatch)");
            driver.Synchronize();

            var gpu = new byte[cpu.Length];
            fixed (byte* pr = gpu) driver.MemcpyDtoH((IntPtr)pr, dRgb, (nuint)gpu.Length);
            int maxByteDiff = 0;
            for (int i = 0; i < cpu.Length; i++) maxByteDiff = Math.Max(maxByteDiff, Math.Abs(cpu[i] - gpu[i]));
            _output.WriteLine($"{label} vae_unpatchify_rgb24_f32: maxByteDiff={maxByteDiff}");
            Assert.True(maxByteDiff <= 1, $"{label} unpatchify maxByteDiff={maxByteDiff}");
        }
        finally { driver.FreeDevice(dFeat); driver.FreeDevice(dRgb); }
    }

    private void VerifyReplicateAndDownsample3d(NativeGpuDriver driver, IntPtr fnRep0, IntPtr fnDown3d, string label)
    {
        const int inC = 16, convC = 8, targetOutC = 32, t = 3, h = 4, w = 6, st = 2, sy = 2, sx = 2;
        int padT = st - 1, pt = t + padT, hw = h * w, padN = pt * hw;
        int outT = pt / st, outH = h / sy, outW = w / sx, outN = outT * outH * outW;
        int strideProd = st * sy * sx, groupSize = (inC * strideProd) / targetOutC;

        var x = MakeRamp(inC * t * hw, 0.35f);
        var xpCpu = new float[inC * padN];
        for (int ch = 0; ch < inC; ch++)
            for (int ti = 0; ti < pt; ti++)
                Array.Copy(x, (ch * t + Math.Max(0, ti - padT)) * hw, xpCpu, (ch * pt + ti) * hw, hw);

        var cx = MakeRamp(convC * padN, 0.5f);
        var cpu = new float[targetOutC * outN];
        for (int oc = 0; oc < targetOutC; oc++)
        {
            int convIc = oc / strideProd, rem = oc - convIc * strideProd;
            int dt = rem / (sy * sx), rem2 = rem - dt * (sy * sx);
            int dy = rem2 / sx, dx = rem2 - dy * sx;
            int resStart = oc * groupSize;
            for (int ti = 0; ti < outT; ti++)
                for (int yi = 0; yi < outH; yi++)
                    for (int xi = 0; xi < outW; xi++)
                    {
                        float cv = convIc < convC ? cx[(convIc * padN) + ((ti * st + dt) * h + (yi * sy + dy)) * w + (xi * sx + dx)] : 0f;
                        float rs = 0f;
                        for (int g = 0; g < groupSize; g++)
                        {
                            int rIdx = resStart + g;
                            int rIc = rIdx / strideProd, rRem = rIdx - rIc * strideProd;
                            int rDt = rRem / (sy * sx), rRem2 = rRem - rDt * (sy * sx);
                            int rDy = rRem2 / sx, rDx = rRem2 - rDy * sx;
                            rs += xpCpu[(rIc * padN) + ((ti * st + rDt) * h + (yi * sy + rDy)) * w + (xi * sx + rDx)];
                        }
                        cpu[(oc * outN) + (ti * outH + yi) * outW + xi] = cv + rs / groupSize;
                    }
        }

        IntPtr dX = Upload(driver, x), dXp = driver.AllocateDevice((nuint)(xpCpu.Length * sizeof(float)));
        IntPtr dCx = Upload(driver, cx), dOut = driver.AllocateDevice((nuint)(cpu.Length * sizeof(float)));
        try
        {
            int icA = inC, tA = t, hwA = hw, pA = padT;
            void** repArgs = stackalloc void*[6] { &dX, &dXp, &icA, &tA, &hwA, &pA };
            driver.Check(driver.LaunchKernel(fnRep0, (uint)((xpCpu.Length + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)repArgs, IntPtr.Zero), "Launch(rep0)");
            driver.Synchronize();
            float repDiff = MaxDiff(xpCpu, Download(driver, dXp, xpCpu.Length));
            Assert.Equal(0f, repDiff);

            int ccA = convC, tcA = targetOutC, hA = h, wA = w, stA = st, syA = sy, sxA = sx;
            void** dnArgs = stackalloc void*[12] { &dCx, &dX, &dOut, &ccA, &icA, &tcA, &tA, &hA, &wA, &stA, &syA, &sxA };
            driver.Check(driver.LaunchKernel(fnDown3d, (uint)((cpu.Length + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)dnArgs, IntPtr.Zero), "Launch(down3d)");
            driver.Synchronize();
            float dnDiff = MaxDiff(cpu, Download(driver, dOut, cpu.Length));
            _output.WriteLine($"{label} vae_replicate+downsample3d_residual_f32: repDiff={repDiff:E3}, dnDiff={dnDiff:E3}");
            Assert.True(dnDiff < 1e-5f, $"{label} down3d maxDiff={dnDiff}");
        }
        finally { driver.FreeDevice(dX); driver.FreeDevice(dXp); driver.FreeDevice(dCx); driver.FreeDevice(dOut); }
    }

    private void VerifyFusedRmsNormRopeHeadBand(NativeGpuDriver driver, IntPtr fn, string label)
    {
        const int tokens = 10, heads = 4, headDim = 64, half = 32, dim = heads * headDim;
        const float eps = 1e-6f;
        var qk = MakeRamp(tokens * dim, 0.4f);
        var w = MakeRamp(dim, 1.1f);
        var cos = MakeRamp(tokens * heads * half, 0.85f);
        var sin = MakeRamp(tokens * heads * half, 0.45f);
        var cpu = (float[])qk.Clone();
        for (int tok = 0; tok < tokens; tok++)
        {
            double s = 0;
            for (int i = 0; i < dim; i++) { float v = cpu[tok * dim + i]; s += v * v; }
            float inv = 1f / MathF.Sqrt((float)(s / dim) + eps);
            for (int h = 0; h < heads; h++)
            {
                int b = (tok * heads + h) * headDim;
                int cb = (tok * heads + h) * half;
                for (int i = 0; i < half; i++)
                {
                    float x0 = cpu[b + i] * inv * w[h * headDim + i];
                    float x1 = cpu[b + half + i] * inv * w[h * headDim + half + i];
                    cpu[b + i] = x0 * cos[cb + i] - x1 * sin[cb + i];
                    cpu[b + half + i] = x1 * cos[cb + i] + x0 * sin[cb + i];
                }
            }
        }

        IntPtr dQ = Upload(driver, qk), dW = Upload(driver, w), dC = Upload(driver, cos), dS = Upload(driver, sin);
        try
        {
            int tokA = tokens, hA = heads, hdA = headDim;
            float eA = eps;
            void** args = stackalloc void*[8] { &dQ, &dW, &dC, &dS, &tokA, &hA, &hdA, &eA };
            driver.Check(driver.LaunchKernel(fn, tokens, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(normRope)");
            driver.Synchronize();
            float maxDiff = MaxDiff(cpu, Download(driver, dQ, cpu.Length));
            _output.WriteLine($"{label} rmsnorm_rope_split_headband_f32: maxDiff={maxDiff:E3}");
            Assert.True(maxDiff < 1e-5f, $"{label} normRope maxDiff={maxDiff}");
        }
        finally { driver.FreeDevice(dQ); driver.FreeDevice(dW); driver.FreeDevice(dC); driver.FreeDevice(dS); }
    }

    private void VerifyGemmaOps(NativeGpuDriver driver, IntPtr fnNorm, IntPtr fnGeluMul, IntPtr fnAttn, string label)
    {
        const int seq = 18, nq = 4, nkv = 2, hd = 128, dim = 256, window = 10;
        const float eps = 1e-6f;
        float scale = 1f / MathF.Sqrt(hd);

        // 1. gemma_rmsnorm_f32
        var x = MakeRamp(seq * dim, 0.5f);
        var w = MakeRamp(dim, 0.3f);
        var normCpu = new float[x.Length];
        for (int r = 0; r < seq; r++)
        {
            double s = 0;
            for (int i = 0; i < dim; i++) { float xv = x[r * dim + i]; s += xv * xv; }
            float inv = 1f / MathF.Sqrt((float)(s / dim) + eps);
            for (int i = 0; i < dim; i++) normCpu[r * dim + i] = x[r * dim + i] * inv * (1f + w[i]);
        }
        IntPtr dX = Upload(driver, x), dW = Upload(driver, w), dDst = driver.AllocateDevice((nuint)(x.Length * sizeof(float)));
        try
        {
            int rA = seq, dA = dim; float eA = eps;
            void** args = stackalloc void*[6] { &dX, &dW, &dDst, &rA, &dA, &eA };
            driver.Check(driver.LaunchKernel(fnNorm, seq, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(gemmaNorm)");
            driver.Synchronize();
            float diff = MaxDiff(normCpu, Download(driver, dDst, x.Length));
            _output.WriteLine($"{label} gemma_rmsnorm_f32: maxDiff={diff:E3}");
            Assert.True(diff < 1e-5f, $"{label} gemmaNorm maxDiff={diff}");
        }
        finally { driver.FreeDevice(dX); driver.FreeDevice(dW); driver.FreeDevice(dDst); }

        // 2. gemma_gelu_mul_f32
        var gate = MakeRamp(1024, 1.4f);
        var up = MakeRamp(1024, -0.7f);
        var gmCpu = new float[gate.Length];
        for (int i = 0; i < gate.Length; i++)
        {
            float g = gate[i];
            gmCpu[i] = 0.5f * g * (1f + MathF.Tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * up[i];
        }
        IntPtr dG = Upload(driver, gate), dU = Upload(driver, up);
        try
        {
            int cA = gate.Length;
            void** args = stackalloc void*[3] { &dG, &dU, &cA };
            driver.Check(driver.LaunchKernel(fnGeluMul, (uint)((cA + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(gemmaGeluMul)");
            driver.Synchronize();
            float diff = MaxDiff(gmCpu, Download(driver, dG, gate.Length));
            _output.WriteLine($"{label} gemma_gelu_mul_f32: maxDiff={diff:E3}");
            Assert.True(diff < 1e-5f, $"{label} gemmaGeluMul maxDiff={diff}");
        }
        finally { driver.FreeDevice(dG); driver.FreeDevice(dU); }

        // 3. gemma_causal_gqa_attn_f32 (left-padded mask + sliding window)
        var q = MakeRamp(seq * nq * hd, 0.3f);
        var k = MakeRamp(seq * nkv * hd, -0.25f);
        var v = MakeRamp(seq * nkv * hd, 0.4f);
        var mask = new int[seq];
        for (int i = 5; i < seq; i++) mask[i] = 1;
        var attnCpu = new float[q.Length];
        int ratio = nq / nkv;
        for (int h = 0; h < nq; h++)
        {
            int kvH = h / ratio;
            var scores = new float[seq];
            for (int tq = 0; tq < seq; tq++)
            {
                int qb = (tq * nq + h) * hd;
                int tk0 = Math.Max(0, tq - window + 1);
                float maxS = float.NegativeInfinity;
                for (int tk = tk0; tk <= tq; tk++)
                {
                    if (mask[tk] == 0) continue;
                    int kb = (tk * nkv + kvH) * hd;
                    float dot = 0;
                    for (int d = 0; d < hd; d++) dot += q[qb + d] * k[kb + d];
                    scores[tk] = dot * scale;
                    maxS = MathF.Max(maxS, scores[tk]);
                }
                if (!float.IsFinite(maxS)) continue;
                float sumE = 0;
                for (int tk = tk0; tk <= tq; tk++) if (mask[tk] != 0) { scores[tk] = MathF.Exp(scores[tk] - maxS); sumE += scores[tk]; }
                for (int tk = tk0; tk <= tq; tk++)
                {
                    if (mask[tk] == 0) continue;
                    float wj = scores[tk] / sumE;
                    int vb = (tk * nkv + kvH) * hd;
                    for (int d = 0; d < hd; d++) attnCpu[qb + d] += wj * v[vb + d];
                }
            }
        }
        IntPtr dQ = Upload(driver, q), dK = Upload(driver, k), dV = Upload(driver, v);
        IntPtr dMask = driver.AllocateDevice((nuint)(mask.Length * sizeof(int)));
        IntPtr dO = driver.AllocateDevice((nuint)(q.Length * sizeof(float)));
        fixed (int* pm = mask) driver.MemcpyHtoD(dMask, (IntPtr)pm, (nuint)(mask.Length * sizeof(int)));
        try
        {
            int sA = seq, nqA = nq, nkvA = nkv, hdA = hd, wA = window; float scA = scale;
            void** args = stackalloc void*[11] { &dQ, &dK, &dV, &dMask, &dO, &sA, &nqA, &nkvA, &hdA, &scA, &wA };
            driver.Check(driver.LaunchKernel(fnAttn, nq, seq, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "Launch(gemmaAttn)");
            driver.Synchronize();
            float diff = MaxDiff(attnCpu, Download(driver, dO, q.Length));
            _output.WriteLine($"{label} gemma_causal_gqa_attn_f32: maxDiff={diff:E3}");
            Assert.True(diff < 1e-4f, $"{label} gemmaAttn maxDiff={diff}");
        }
        finally { driver.FreeDevice(dQ); driver.FreeDevice(dK); driver.FreeDevice(dV); driver.FreeDevice(dMask); driver.FreeDevice(dO); }
    }

    private void VerifyVectorizedAdaLnAndResidualGated(NativeGpuDriver driver, IntPtr fnAdaLn, IntPtr fnResGated, string label)
    {
        const int tok = 8, dim = 256;
        var src = MakeRamp(tok * dim, 0.5f);
        var shift = MakeRamp(dim, 0.2f);
        var scale = MakeRamp(dim, 0.3f);
        var adaCpu = new float[src.Length];
        for (int t = 0; t < tok; t++)
        {
            float sum = 0, sq = 0;
            for (int i = 0; i < dim; i++) { float v = src[t * dim + i]; sum += v; sq += v * v; }
            float mean = sum / dim, inv = 1f / MathF.Sqrt(MathF.Max(0f, sq / dim - mean * mean) + 1e-6f);
            for (int i = 0; i < dim; i++) adaCpu[t * dim + i] = ((src[t * dim + i] - mean) * inv) * (1f + scale[i]) + shift[i];
        }
        var target = MakeRamp(tok * dim, 0.25f);
        var resCpu = (float[])target.Clone();
        for (int i = 0; i < resCpu.Length; i++) resCpu[i] += scale[i % dim] * adaCpu[i];

        IntPtr dSrc = Upload(driver, src), dDst = driver.AllocateDevice((nuint)(src.Length * sizeof(float)));
        IntPtr dSh = Upload(driver, shift), dSc = Upload(driver, scale), dTgt = Upload(driver, target);
        try
        {
            int tA = tok, dA = dim, totA = tok * dim;
            void** a1 = stackalloc void*[6] { &dSrc, &dDst, &dSh, &dSc, &tA, &dA };
            driver.Check(driver.LaunchKernel(fnAdaLn, tok, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)a1, IntPtr.Zero), "Launch(adaLn256)");
            void** a2 = stackalloc void*[5] { &dTgt, &dDst, &dSc, &totA, &dA };
            driver.Check(driver.LaunchKernel(fnResGated, (uint)((totA + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)a2, IntPtr.Zero), "Launch(resGated)");
            driver.Synchronize();
            float d1 = MaxDiff(adaCpu, Download(driver, dDst, src.Length));
            float d2 = MaxDiff(resCpu, Download(driver, dTgt, target.Length));
            _output.WriteLine($"{label} vectorized flux_adaln(256)+flux_residual_gated: adaDiff={d1:E3}, resDiff={d2:E3}");
            Assert.True(d1 < 1e-5f && d2 < 1e-5f, $"{label} adaDiff={d1} resDiff={d2}");
        }
        finally { driver.FreeDevice(dSrc); driver.FreeDevice(dDst); driver.FreeDevice(dSh); driver.FreeDevice(dSc); driver.FreeDevice(dTgt); }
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
