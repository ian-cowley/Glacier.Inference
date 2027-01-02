namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Custom xUnit fact attribute that skips HIP hardware tests when no AMD ROCm / HIP runtime or GPU is present.
/// </summary>
public sealed class HipFactAttribute : FactAttribute
{
    public HipFactAttribute()
    {
        if (!HipDriver.IsAvailable())
        {
            Skip = "AMD HIP driver library (amdhip64.dll / libamdhip64.so) is not available.";
        }
#pragma warning disable GLACIER_EXP001
        else if (!HipContext.IsSupported)
        {
            Skip = "No HIP-capable AMD GPU device detected.";
        }
#pragma warning restore GLACIER_EXP001
    }
}

[Trait("Hardware", "Gpu")]
[Collection("SequentialGpu")]
public unsafe class HipKernelParityTests
{
    private readonly ITestOutputHelper _output;

    public HipKernelParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [HipFact]
    public void HipContext_And_NativeGpuDriver_Metadata_And_BundleSymbols_Valid()
    {
        Assert.True(NativeGpuDriver.IsHipSupported);
        using var driver = NativeGpuDriver.CreateHip();
        Assert.True(driver.IsHip);
        Assert.Null(driver.CudaContext);
        Assert.NotEqual(IntPtr.Zero, driver.Handle);
        Assert.False(string.IsNullOrWhiteSpace(driver.DeviceName));
        Assert.StartsWith("gfx", driver.ArchString, StringComparison.OrdinalIgnoreCase);
        Assert.True(driver.WarpSize is 32 or 64, $"Unexpected WarpSize={driver.WarpSize}");
        Assert.True(driver.MultiprocessorCount > 0, $"Unexpected MultiprocessorCount={driver.MultiprocessorCount}");
        Assert.True(driver.TotalVramBytes > 0);

        byte[] hsaco = KernelCompiler.GetHipKernels(driver.ArchString);
        Assert.True(hsaco.Length > 100_000);
        driver.Check(driver.ModuleLoadData(out IntPtr module, hsaco), "hipModuleLoadData");
        try
        {
            string[] expectedSymbols =
            [
                "gemm_q4_k_batch",
                "gemm_q6_k_batch",
                "gemm_q8_0_batch",
                "gemm_q4_k_swiglu_batch",
                "rms_norm_batch",
                "swiglu_kernel",
                "swiglu_bwd_kernel",
                "vec_add_kernel",
                "rope_batch",
                "argmax_kernel",
                "q35_rmsnorm",
                "q35_f32_matvec",
                "quantize_q8_1_batch",
                "gemm_q4_k_mma_q8",
                "gemm_q6_k_mma_q8",
                "gemm_q8_0_mma_q8",
                "gemm_ggml_q2_0_mma_q8",
                "attention_bidirectional_flash_f16_batch",
                "attention_cross_flash_f16_batch",
                "infinitetalk_ref_attn_map_f16",
                "infinitetalk_lrope_pos_from_map",
                "rope_1d_positions_f32",
                "zero_f32_buf",
                "nchw_f32_to_nhwc_f16",
                "nhwc_f32_to_nchw_f32"
            ];

            foreach (string sym in expectedSymbols)
            {
                int rc = driver.ModuleGetFunction(out IntPtr fn, module, sym);
                Assert.True(rc == 0 && fn != IntPtr.Zero, $"Missing HIP symbol '{sym}' (rc={rc})");
            }

            _output.WriteLine($"HIP verified on '{driver.DeviceName}' ({driver.ArchString}, Wave{driver.WarpSize}, {driver.MultiprocessorCount} CUs/WGPs, bundle={hsaco.Length} B)");
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }

    [HipFact]
    public void HipKernels_InfiniteTalk_LRoPE_RoPE1D_And_ZeroBuf_Parity()
    {
        using var driver = NativeGpuDriver.CreateHip();
        driver.MakeCurrent();
        byte[] hsaco = KernelCompiler.GetHipKernels(driver.ArchString);
        driver.Check(driver.ModuleLoadData(out IntPtr module, hsaco), "hipModuleLoadData");

        try
        {
            driver.Check(driver.ModuleGetFunction(out IntPtr fnZero, module, "zero_f32_buf"), "get(zero_f32_buf)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnRefMap, module, "infinitetalk_ref_attn_map_f16"), "get(infinitetalk_ref_attn_map_f16)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnPos, module, "infinitetalk_lrope_pos_from_map"), "get(infinitetalk_lrope_pos_from_map)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnRope1D, module, "rope_1d_positions_f32"), "get(rope_1d_positions_f32)");

            const int seqLen = 32;
            const int refLen = 16;
            const int nHeads = 2;
            const int headDim = 64;
            const int classNum = 3;
            float scale = 1f / MathF.Sqrt(headDim);

            var rng = new Random(123);
            var q = new float[seqLen * nHeads * headDim];
            var refK = new float[refLen * nHeads * headDim];
            var q16 = new Half[q.Length];
            var k16 = new Half[refK.Length];
            for (int i = 0; i < q.Length; i++) { q[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f; q16[i] = (Half)q[i]; q[i] = (float)q16[i]; }
            for (int i = 0; i < refK.Length; i++) { refK[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f; k16[i] = (Half)refK[i]; refK[i] = (float)k16[i]; }

            var masks = new float[classNum * refLen];
            for (int r = 0; r < refLen; r++)
            {
                if (r < 6) masks[r] = 1f;
                else if (r >= 10) masks[refLen + r] = 1f;
                else masks[2 * refLen + r] = 1f;
            }
            var invSums = new float[4] { 1f / 6f, 1f / 6f, 1f / 4f, 0f };

            // CPU reference for ref attn map
            var refMapCpu = new float[classNum * seqLen];
            for (int h = 0; h < nHeads; h++)
            {
                for (int qt = 0; qt < seqLen; qt++)
                {
                    int qb = (qt * nHeads + h) * headDim;
                    float m = float.NegativeInfinity, l = 0f;
                    var ms = new float[classNum];
                    for (int rv = 0; rv < refLen; rv++)
                    {
                        int kb = (rv * nHeads + h) * headDim;
                        float dot = 0f;
                        for (int d = 0; d < headDim; d++) dot += q[qb + d] * refK[kb + d];
                        float s = dot * scale;
                        float mn = MathF.Max(m, s);
                        float alpha = l > 0f ? MathF.Exp(m - mn) : 0f;
                        float p = MathF.Exp(s - mn);
                        l = l * alpha + p;
                        m = mn;
                        for (int c = 0; c < classNum; c++) ms[c] = ms[c] * alpha + p * masks[c * refLen + rv];
                    }
                    float inv = 1f / (l * nHeads);
                    for (int c = 0; c < classNum; c++) refMapCpu[c * seqLen + qt] += ms[c] * inv * invSums[c];
                }
            }

            // CPU reference for L-RoPE positions
            float min0 = float.MaxValue, max0 = float.MinValue, min1 = float.MaxValue, max1 = float.MinValue;
            for (int i = 0; i < seqLen; i++)
            {
                min0 = MathF.Min(min0, refMapCpu[i]); max0 = MathF.Max(max0, refMapCpu[i]);
                min1 = MathF.Min(min1, refMapCpu[seqLen + i]); max1 = MathF.Max(max1, refMapCpu[seqLen + i]);
            }
            var posCpu = new float[seqLen];
            for (int i = 0; i < seqLen; i++)
            {
                float m0 = refMapCpu[i], m1 = refMapCpu[seqLen + i], m2 = refMapCpu[2 * seqLen + i];
                int best = 0; float bv = m0;
                if (m1 > bv) { best = 1; bv = m1; }
                if (m2 > bv) best = 2;
                posCpu[i] = best == 0 ? (m0 - min0) * (4f / (max0 - min0 + 1e-8f))
                    : best == 1 ? (m1 - min1) * (4f / (max1 - min1 + 1e-8f)) + 20f : 12f;
            }

            // CPU reference for 1D RoPE
            var qRopeCpu = (float[])q.Clone();
            for (int t = 0; t < seqLen; t++)
            {
                float p = posCpu[t];
                for (int h = 0; h < nHeads; h++)
                {
                    int b = (t * nHeads + h) * headDim;
                    for (int j = 0; j < headDim / 2; j++)
                    {
                        float angle = p * MathF.Pow(10000f, -(2f * j) / headDim);
                        float c = MathF.Cos(angle), s = MathF.Sin(angle);
                        float x0 = qRopeCpu[b + 2 * j], x1 = qRopeCpu[b + 2 * j + 1];
                        qRopeCpu[b + 2 * j] = x0 * c - x1 * s;
                        qRopeCpu[b + 2 * j + 1] = x1 * c + x0 * s;
                    }
                }
            }

            IntPtr dQ = driver.AllocateDevice((nuint)(q.Length * sizeof(float)));
            IntPtr dQ16 = driver.AllocateDevice((nuint)(q16.Length * sizeof(ushort)));
            IntPtr dK16 = driver.AllocateDevice((nuint)(k16.Length * sizeof(ushort)));
            IntPtr dMasks = driver.AllocateDevice((nuint)(masks.Length * sizeof(float)));
            IntPtr dInv = driver.AllocateDevice(4 * sizeof(float));
            IntPtr dOutMap = driver.AllocateDevice((nuint)(refMapCpu.Length * sizeof(float)));
            IntPtr dOutPos = driver.AllocateDevice((nuint)(seqLen * sizeof(float)));

            try
            {
                // Seed dOutMap with non-zero sentinel to verify zero_f32_buf
                float[] dirty = new float[refMapCpu.Length];
                Array.Fill(dirty, 99.5f);
                fixed (float* pQ = q, pM = masks, pI = invSums, pD = dirty)
                fixed (Half* pQ16 = q16, pK16 = k16)
                {
                    driver.CopyToDevice(dQ, (IntPtr)pQ, (nuint)(q.Length * sizeof(float)));
                    driver.CopyToDevice(dQ16, (IntPtr)pQ16, (nuint)(q16.Length * sizeof(ushort)));
                    driver.CopyToDevice(dK16, (IntPtr)pK16, (nuint)(k16.Length * sizeof(ushort)));
                    driver.CopyToDevice(dMasks, (IntPtr)pM, (nuint)(masks.Length * sizeof(float)));
                    driver.CopyToDevice(dInv, (IntPtr)pI, 4 * sizeof(float));
                    driver.CopyToDevice(dOutMap, (IntPtr)pD, (nuint)(dirty.Length * sizeof(float)));
                }

                int cnt = refMapCpu.Length;
                void** argsZero = stackalloc void*[2];
                argsZero[0] = &dOutMap; argsZero[1] = &cnt;
                uint zGrid = (uint)((cnt + 1023) / 1024);
                driver.Check(driver.LaunchKernel(fnZero, zGrid, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)argsZero, IntPtr.Zero), "launch(zero_f32_buf)");

                int sl = seqLen, rl = refLen, nh = nHeads, hd = headDim, cn = classNum;
                float sc = scale;
                void** argsMap = stackalloc void*[11];
                argsMap[0] = &dQ16; argsMap[1] = &dK16; argsMap[2] = &dMasks; argsMap[3] = &dInv; argsMap[4] = &dOutMap;
                argsMap[5] = &sl; argsMap[6] = &rl; argsMap[7] = &nh; argsMap[8] = &hd; argsMap[9] = &cn; argsMap[10] = &sc;
                driver.Check(driver.LaunchKernel(fnRefMap, nHeads, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)argsMap, IntPtr.Zero), "launch(infinitetalk_ref_attn_map_f16)");

                float h1Min = 0f, h1Max = 4f, h2Min = 20f, h2Max = 24f, bak = 12f;
                void** argsPos = stackalloc void*[8];
                argsPos[0] = &dOutMap; argsPos[1] = &dOutPos; argsPos[2] = &sl;
                argsPos[3] = &h1Min; argsPos[4] = &h1Max; argsPos[5] = &h2Min; argsPos[6] = &h2Max; argsPos[7] = &bak;
                driver.Check(driver.LaunchKernel(fnPos, 1, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)argsPos, IntPtr.Zero), "launch(infinitetalk_lrope_pos_from_map)");

                int pl = seqLen; float theta = 10000f;
                void** argsRope = stackalloc void*[7];
                argsRope[0] = &dQ; argsRope[1] = &dOutPos; argsRope[2] = &sl; argsRope[3] = &nh; argsRope[4] = &hd; argsRope[5] = &pl; argsRope[6] = &theta;
                driver.Check(driver.LaunchKernel(fnRope1D, seqLen, nHeads, 1, headDim / 2, 1, 1, 0, IntPtr.Zero, (IntPtr)argsRope, IntPtr.Zero), "launch(rope_1d_positions_f32)");

                var mapGpu = new float[refMapCpu.Length];
                var posGpu = new float[seqLen];
                var ropeGpu = new float[q.Length];
                fixed (float* pM = mapGpu, pP = posGpu, pR = ropeGpu)
                {
                    driver.CopyToHost((IntPtr)pM, dOutMap, (nuint)(mapGpu.Length * sizeof(float)));
                    driver.CopyToHost((IntPtr)pP, dOutPos, (nuint)(posGpu.Length * sizeof(float)));
                    driver.CopyToHost((IntPtr)pR, dQ, (nuint)(ropeGpu.Length * sizeof(float)));
                }

                float maxMapErr = 0f, maxPosErr = 0f, maxRopeErr = 0f;
                for (int i = 0; i < refMapCpu.Length; i++) maxMapErr = MathF.Max(maxMapErr, MathF.Abs(refMapCpu[i] - mapGpu[i]));
                for (int i = 0; i < seqLen; i++) maxPosErr = MathF.Max(maxPosErr, MathF.Abs(posCpu[i] - posGpu[i]));
                for (int i = 0; i < q.Length; i++) maxRopeErr = MathF.Max(maxRopeErr, MathF.Abs(qRopeCpu[i] - ropeGpu[i]));

                _output.WriteLine($"HIP InfiniteTalk parity ({driver.ArchString}): maxMapErr={maxMapErr:E2}, maxPosErr={maxPosErr:E2}, maxRopeErr={maxRopeErr:E2}");
                Assert.True(maxMapErr < 1e-4f, $"HIP RefAttnMap mismatch: {maxMapErr}");
                Assert.True(maxPosErr < 1e-3f, $"HIP LRoPEPos mismatch: {maxPosErr}");
                Assert.True(maxRopeErr < 1e-3f, $"HIP RoPE1D mismatch: {maxRopeErr}");
            }
            finally
            {
                driver.FreeDevice(dQ); driver.FreeDevice(dQ16); driver.FreeDevice(dK16);
                driver.FreeDevice(dMasks); driver.FreeDevice(dInv); driver.FreeDevice(dOutMap); driver.FreeDevice(dOutPos);
            }
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }

    [HipFact]
    public void HipKernels_Elementwise_RmsNorm_Argmax_And_DtoD_Parity()
    {
        using var driver = NativeGpuDriver.CreateHip();
        driver.MakeCurrent();
        byte[] hsaco = KernelCompiler.GetHipKernels(driver.ArchString);
        driver.Check(driver.ModuleLoadData(out IntPtr module, hsaco), "hipModuleLoadData");

        try
        {
            const int rows = 4;
            const int size = 512;
            const int total = rows * size;
            var rng = new Random(42);
            float[] x = new float[total];
            float[] w = new float[size];
            float[] gate = new float[total];
            float[] up = new float[total];
            for (int i = 0; i < total; i++)
            {
                x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                gate[i] = (float)(rng.NextDouble() * 3.0 - 1.5);
                up[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            }
            for (int i = 0; i < size; i++) w[i] = 0.5f + (float)rng.NextDouble();

            IntPtr dX = driver.AllocateDevice((nuint)(total * sizeof(float)));
            IntPtr dW = driver.AllocateDevice((nuint)(size * sizeof(float)));
            IntPtr dOut = driver.AllocateDevice((nuint)(total * sizeof(float)));
            IntPtr dGate = driver.AllocateDevice((nuint)(total * sizeof(float)));
            IntPtr dUp = driver.AllocateDevice((nuint)(total * sizeof(float)));
            IntPtr dCopy = driver.AllocateDevice((nuint)(total * sizeof(float)));
            IntPtr dBestTok = driver.AllocateDevice(sizeof(int));
            IntPtr dBestVal = driver.AllocateDevice(sizeof(float));

            try
            {
                fixed (float* pX = x, pW = w, pGate = gate, pUp = up)
                {
                    driver.CopyToDevice(dX, (IntPtr)pX, (nuint)(total * sizeof(float)));
                    driver.CopyToDevice(dW, (IntPtr)pW, (nuint)(size * sizeof(float)));
                    driver.CopyToDevice(dGate, (IntPtr)pGate, (nuint)(total * sizeof(float)));
                    driver.CopyToDevice(dUp, (IntPtr)pUp, (nuint)(total * sizeof(float)));
                }

                // 1. rms_norm_batch (exercises block_reduce_sum / wave_reduce_sum)
                driver.Check(driver.ModuleGetFunction(out IntPtr fnRms, module, "rms_norm_batch"), "get(rms_norm_batch)");
                float eps = 1e-6f;
                int szArg = size;
                void** argsRms = stackalloc void*[5];
                argsRms[0] = &dX; argsRms[1] = &dW; argsRms[2] = &dOut; argsRms[3] = &szArg; argsRms[4] = &eps;
                driver.Check(driver.LaunchKernel(fnRms, rows, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)argsRms, IntPtr.Zero), "launch(rms_norm_batch)");

                float[] gpuRms = new float[total];
                fixed (float* pOut = gpuRms)
                    driver.CopyToHost((IntPtr)pOut, dOut, (nuint)(total * sizeof(float)));

                float maxRmsDiff = 0f;
                for (int r = 0; r < rows; r++)
                {
                    double ss = 0;
                    for (int i = 0; i < size; i++) ss += x[r * size + i] * (double)x[r * size + i];
                    float inv = 1f / MathF.Sqrt((float)(ss / size) + eps);
                    for (int i = 0; i < size; i++)
                    {
                        float exp = x[r * size + i] * inv * w[i];
                        maxRmsDiff = MathF.Max(maxRmsDiff, MathF.Abs(exp - gpuRms[r * size + i]));
                    }
                }
                Assert.True(maxRmsDiff < 1e-5f, $"rms_norm_batch maxDiff={maxRmsDiff}");

                // 2. swiglu_kernel + vec_add_kernel + MemcpyDtoD
                driver.Check(driver.ModuleGetFunction(out IntPtr fnSwi, module, "swiglu_kernel"), "get(swiglu_kernel)");
                driver.Check(driver.ModuleGetFunction(out IntPtr fnAdd, module, "vec_add_kernel"), "get(vec_add_kernel)");
                int nTot = total;
                void** argsSwi = stackalloc void*[4];
                argsSwi[0] = &dGate; argsSwi[1] = &dUp; argsSwi[2] = &dOut; argsSwi[3] = &nTot;
                driver.Check(driver.LaunchKernel(fnSwi, (uint)((total + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)argsSwi, IntPtr.Zero), "launch(swiglu_kernel)");

                driver.Check(driver.MemcpyDtoD(dCopy, dOut, (nuint)(total * sizeof(float))), "MemcpyDtoD");
                void** argsAdd = stackalloc void*[3];
                argsAdd[0] = &dCopy; argsAdd[1] = &dOut; argsAdd[2] = &nTot;
                driver.Check(driver.LaunchKernel(fnAdd, (uint)((total + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)argsAdd, IntPtr.Zero), "launch(vec_add_kernel)");

                float[] gpuSwi2 = new float[total];
                fixed (float* pOut = gpuSwi2)
                    driver.CopyToHost((IntPtr)pOut, dCopy, (nuint)(total * sizeof(float)));

                float maxSwiDiff = 0f;
                for (int i = 0; i < total; i++)
                {
                    float g = gate[i];
                    float exp = 2.0f * (g / (1.0f + MathF.Exp(-g))) * up[i];
                    maxSwiDiff = MathF.Max(maxSwiDiff, MathF.Abs(exp - gpuSwi2[i]));
                }
                Assert.True(maxSwiDiff < 1e-4f, $"swiglu+vec_add maxDiff={maxSwiDiff}");

                // 3. argmax_kernel (exercises wavefront-width reduction)
                driver.Check(driver.ModuleGetFunction(out IntPtr fnArgmax, module, "argmax_kernel"), "get(argmax_kernel)");
                int expectedIdx = 1373;
                x[expectedIdx] = 99.5f;
                fixed (float* pX = x)
                    driver.CopyToDevice(dX, (IntPtr)pX, (nuint)(total * sizeof(float)));
                void** argsMax = stackalloc void*[4];
                argsMax[0] = &dX; argsMax[1] = &nTot; argsMax[2] = &dBestTok; argsMax[3] = &dBestVal;
                driver.Check(driver.LaunchKernel(fnArgmax, 1, 1, 1, 512, 1, 1, 0, IntPtr.Zero, (IntPtr)argsMax, IntPtr.Zero), "launch(argmax_kernel)");

                int gpuTok = -1;
                float gpuVal = 0f;
                driver.CopyToHost((IntPtr)(&gpuTok), dBestTok, sizeof(int));
                driver.CopyToHost((IntPtr)(&gpuVal), dBestVal, sizeof(float));
                Assert.Equal(expectedIdx, gpuTok);
                Assert.Equal(99.5f, gpuVal);
                _output.WriteLine($"HIP parity ok: rmsMaxDiff={maxRmsDiff:E2}, swiglu2MaxDiff={maxSwiDiff:E2}, argmax={gpuTok} ({gpuVal})");
            }
            finally
            {
                driver.FreeDevice(dX);
                driver.FreeDevice(dW);
                driver.FreeDevice(dOut);
                driver.FreeDevice(dGate);
                driver.FreeDevice(dUp);
                driver.FreeDevice(dCopy);
                driver.FreeDevice(dBestTok);
                driver.FreeDevice(dBestVal);
            }
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }

    [HipFact]
    public void HipKernels_QuantizedGemm_Q8_0_And_Q4_K_And_MmaQ8_Parity()
    {
        using var driver = NativeGpuDriver.CreateHip();
        driver.MakeCurrent();
        byte[] hsaco = KernelCompiler.GetHipKernels(driver.ArchString);
        driver.Check(driver.ModuleLoadData(out IntPtr module, hsaco), "hipModuleLoadData");

        try
        {
            const int batch = 32;
            const int kCols = 512;
            const int mRows = 128;
            var rng = new Random(7);

            float[] x = new float[batch * kCols];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.5f;

            // 1. Q8_0 blocks
            int nb8 = kCols / 32;
            BlockQ8_0[] wQ8 = new BlockQ8_0[mRows * nb8];
            for (int i = 0; i < wQ8.Length; i++)
            {
                wQ8[i].Delta = (Half)(0.01f + 0.03f * (float)rng.NextDouble());
                for (int j = 0; j < 32; j++)
                    wQ8[i].Qs[j] = (sbyte)(rng.Next(-120, 121));
            }

            float[] refQ8 = new float[batch * mRows];
            fixed (BlockQ8_0* pW8 = wQ8)
            fixed (float* pX = x)
            {
                for (int b = 0; b < batch; b++)
                    for (int r = 0; r < mRows; r++)
                        refQ8[b * mRows + r] = QuantKernels.VecDotQ8_0(pW8 + (nuint)r * (nuint)nb8, pX + (nuint)b * (nuint)kCols, kCols);
            }

            // 2. Q4_K blocks
            int nb4K = kCols / 256;
            BlockQ4_K[] wQ4K = new BlockQ4_K[mRows * nb4K];
            for (int i = 0; i < wQ4K.Length; i++)
            {
                wQ4K[i].Delta = (Half)(0.01f + 0.02f * (float)rng.NextDouble());
                wQ4K[i].DeltaMin = (Half)(0.005f + 0.01f * (float)rng.NextDouble());
                for (int j = 0; j < 12; j++) wQ4K[i].Scales[j] = (byte)rng.Next(0, 64);
                for (int j = 0; j < 128; j++) wQ4K[i].Qs[j] = (byte)rng.Next(0, 256);
            }

            float[] refQ4K = new float[batch * mRows];
            fixed (BlockQ4_K* pW4 = wQ4K)
            fixed (float* pX = x)
            {
                for (int b = 0; b < batch; b++)
                    for (int r = 0; r < mRows; r++)
                        refQ4K[b * mRows + r] = QuantKernels.VecDotQ4_K(pW4 + (nuint)r * (nuint)nb4K, pX + (nuint)b * (nuint)kCols, kCols);
            }

            IntPtr dX = driver.AllocateDevice((nuint)(x.Length * sizeof(float)));
            IntPtr dY = driver.AllocateDevice((nuint)(batch * mRows * sizeof(float)));
            IntPtr dW8 = driver.AllocateDevice((nuint)(wQ8.Length * sizeof(BlockQ8_0)));
            IntPtr dW4 = driver.AllocateDevice((nuint)(wQ4K.Length * sizeof(BlockQ4_K)));
            IntPtr dXQ = driver.AllocateDevice((nuint)(batch * kCols));
            IntPtr dXDS = driver.AllocateDevice((nuint)(batch * nb8 * sizeof(float) * 2));

            try
            {
                fixed (float* pX = x)
                    driver.CopyToDevice(dX, (IntPtr)pX, (nuint)(x.Length * sizeof(float)));
                fixed (BlockQ8_0* pW8 = wQ8)
                    driver.CopyToDevice(dW8, (IntPtr)pW8, (nuint)(wQ8.Length * sizeof(BlockQ8_0)));
                fixed (BlockQ4_K* pW4 = wQ4K)
                    driver.CopyToDevice(dW4, (IntPtr)pW4, (nuint)(wQ4K.Length * sizeof(BlockQ4_K)));

                int kArg = kCols, mArg = mRows, bArg = batch;
                IntPtr nullPtr = IntPtr.Zero;

                // Test gemm_q8_0_batch
                driver.Check(driver.ModuleGetFunction(out IntPtr fnQ8Batch, module, "gemm_q8_0_batch"), "get(gemm_q8_0_batch)");
                void** a8 = stackalloc void*[8];
                a8[0] = &dY; a8[1] = &dX; a8[2] = &dW8; a8[3] = &kArg; a8[4] = &mArg; a8[5] = &bArg; a8[6] = &nullPtr; a8[7] = &nullPtr;
                driver.Check(driver.LaunchKernel(fnQ8Batch, (uint)((mRows + 3) / 4), (uint)((batch + 7) / 8), 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)a8, IntPtr.Zero), "launch(gemm_q8_0_batch)");
                float[] gpuQ8 = new float[batch * mRows];
                fixed (float* pY = gpuQ8) driver.CopyToHost((IntPtr)pY, dY, (nuint)(gpuQ8.Length * sizeof(float)));
                (float cosQ8, float relQ8) = ComputeMetrics(refQ8, gpuQ8);
                Assert.True(cosQ8 > 0.99999f && relQ8 < 1e-4f, $"gemm_q8_0_batch cos={cosQ8}, rel={relQ8}");

                // Test gemm_q4_k_batch
                driver.Check(driver.ModuleGetFunction(out IntPtr fnQ4Batch, module, "gemm_q4_k_batch"), "get(gemm_q4_k_batch)");
                void** a4 = stackalloc void*[8];
                a4[0] = &dY; a4[1] = &dX; a4[2] = &dW4; a4[3] = &kArg; a4[4] = &mArg; a4[5] = &bArg; a4[6] = &nullPtr; a4[7] = &nullPtr;
                driver.Check(driver.LaunchKernel(fnQ4Batch, (uint)((mRows + 3) / 4), (uint)((batch + 15) / 16), 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)a4, IntPtr.Zero), "launch(gemm_q4_k_batch)");
                float[] gpuQ4 = new float[batch * mRows];
                fixed (float* pY = gpuQ4) driver.CopyToHost((IntPtr)pY, dY, (nuint)(gpuQ4.Length * sizeof(float)));
                (float cosQ4, float relQ4) = ComputeMetrics(refQ4K, gpuQ4);
                Assert.True(cosQ4 > 0.99999f && relQ4 < 1e-4f, $"gemm_q4_k_batch cos={cosQ4}, rel={relQ4}");

                // Test quantize_q8_1_batch + gemm_q4_k_mma_q8 (WMMA INT8 on gfx1150)
                driver.Check(driver.ModuleGetFunction(out IntPtr fnQuant, module, "quantize_q8_1_batch"), "get(quantize_q8_1_batch)");
                driver.Check(driver.ModuleGetFunction(out IntPtr fnMmaQ4, module, "gemm_q4_k_mma_q8"), "get(gemm_q4_k_mma_q8)");
                void** aq = stackalloc void*[5];
                aq[0] = &dX; aq[1] = &dXQ; aq[2] = &dXDS; aq[3] = &kArg; aq[4] = &bArg;
                driver.Check(driver.LaunchKernel(fnQuant, (uint)((nb8 + 31) / 32), batch, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)aq, IntPtr.Zero), "launch(quantize_q8_1_batch)");

                driver.Check(driver.MemsetD8(dY, 0, (nuint)(gpuQ4.Length * sizeof(float))), "MemsetD8");
                void** am = stackalloc void*[9];
                am[0] = &dY; am[1] = &dXQ; am[2] = &dXDS; am[3] = &dW4; am[4] = &kArg; am[5] = &mArg; am[6] = &bArg; am[7] = &nullPtr; am[8] = &nullPtr;
                driver.Check(driver.LaunchKernel(fnMmaQ4, (uint)((mRows + 127) / 128), (uint)((batch + 63) / 64), 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)am, IntPtr.Zero), "launch(gemm_q4_k_mma_q8)");
                float[] gpuMma = new float[batch * mRows];
                fixed (float* pY = gpuMma) driver.CopyToHost((IntPtr)pY, dY, (nuint)(gpuMma.Length * sizeof(float)));
                (float cosMma, float relMma) = ComputeMetrics(refQ4K, gpuMma);
                Assert.True(cosMma > 0.999f && relMma < 5e-2f, $"gemm_q4_k_mma_q8 cos={cosMma}, rel={relMma}");

                _output.WriteLine($"Q8_0 batch: cos={cosQ8:F6}, rel={relQ8:E2} | Q4_K batch: cos={cosQ4:F6}, rel={relQ4:E2} | Q4_K mma_q8: cos={cosMma:F6}, rel={relMma:E2}");
            }
            finally
            {
                driver.FreeDevice(dX);
                driver.FreeDevice(dY);
                driver.FreeDevice(dW8);
                driver.FreeDevice(dW4);
                driver.FreeDevice(dXQ);
                driver.FreeDevice(dXDS);
            }
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }

    [HipFact]
    public void HipVsVulkan_EndToEnd_Qwen35_Parity()
    {
        int vkDev = -1;
        string vkName = "";
        if (VulkanContext.IsSupported)
        {
            foreach (var d in VulkanContext.EnumerateDevices())
            {
                if (d.Name.Contains("llvmpipe", StringComparison.OrdinalIgnoreCase) ||
                    d.Name.Contains("software", StringComparison.OrdinalIgnoreCase) ||
                    d.Name.StartsWith("Microsoft Direct3D12", StringComparison.OrdinalIgnoreCase))
                    continue;
                if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows) &&
                    (d.Name.Contains("AMD", StringComparison.OrdinalIgnoreCase) ||
                     d.Name.Contains("Radeon", StringComparison.OrdinalIgnoreCase)))
                    continue; // Windows AMDVLK LLPC crashes in vkCreateComputePipelines on qmatmat_wmma_q8; Linux RADV runs cleanly.
                vkDev = d.Index;
                vkName = d.Name;
                break;
            }
        }

        if (!GpuContext.IsSupported && vkDev < 0)
        {
            _output.WriteLine("Skipping Qwen3.5 cross-backend parity check: no CUDA or non-AMDVLK Vulkan reference device.");
            return;
        }

        string tmpPath = Path.Combine(Path.GetTempPath(), $"glacier_hip_parity_{Guid.NewGuid():N}.gguf");
        try
        {
            BuildSyntheticQwen35Gguf(tmpPath, nLayers: 4, dim: 512, ffnDim: 1024, nHeads: 4, nKv: 2, nK: 4, nV: 8, vocabSize: 512);
            using var gguf = GgufFile.Open(tmpPath);
            using var w = new ModelWeights(gguf);

            float[] hipLogits = new float[w.VocabSize];

            using (var hipModel = new Qwen35CudaModel(w, maxSeqLen: 64, deviceOrdinal: 0, kvPrecision: KvCachePrecision.Fp16, useHip: true))
            {
                hipModel.ForwardBatchDeviceOnly([1, 2, 3], 0, computeLogits: false);
                hipModel.Forward(4, 3, hipLogits, computeLogits: true);
            }

            if (GpuContext.IsSupported)
            {
                float[] cudaLogits = new float[w.VocabSize];
                using (var cudaModel = new Qwen35CudaModel(w, maxSeqLen: 64, deviceOrdinal: 0, kvPrecision: KvCachePrecision.Fp16, useHip: false))
                {
                    cudaModel.ForwardBatchDeviceOnly([1, 2, 3], 0, computeLogits: false);
                    cudaModel.Forward(4, 3, cudaLogits, computeLogits: true);
                }

                (float cosCu, float relCu) = ComputeMetrics(cudaLogits, hipLogits);
                _output.WriteLine($"Qwen3.5 HIP vs CUDA parity: cos={cosCu:F6}, rel={relCu:E2}");
                Assert.True(cosCu > 0.999f && relCu < 5e-2f, $"Qwen3.5 HIP vs CUDA parity mismatch: cos={cosCu}, rel={relCu}");
            }

            if (vkDev >= 0)
            {
                float[] vkLogits = new float[w.VocabSize];
                using (var vkModel = new Qwen35VulkanModel(w, maxSeqLen: 64, deviceOrdinal: vkDev))
                {
                    vkModel.ForwardBatchDeviceOnly([1, 2, 3], 0, computeLogits: false);
                    vkModel.Forward(4, 3, vkLogits, computeLogits: true);
                }

                (float cosVk, float relVk) = ComputeMetrics(vkLogits, hipLogits);
                _output.WriteLine($"Qwen3.5 HIP vs Vulkan[{vkDev}:{vkName}] parity: cos={cosVk:F6}, rel={relVk:E2}");
                Assert.True(cosVk > 0.999f && relVk < 0.20f, $"Qwen3.5 HIP vs Vulkan parity mismatch: cos={cosVk}, rel={relVk}");
            }
        }
        finally
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
        }
    }

    private static (float Cosine, float RelErr) ComputeMetrics(float[] expected, float[] actual)
    {
        double dot = 0, normE = 0, normA = 0, diffSq = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double e = expected[i];
            double a = actual[i];
            dot += e * a;
            normE += e * e;
            normA += a * a;
            double d = e - a;
            diffSq += d * d;
        }
        float cos = (normE > 0 && normA > 0) ? (float)(dot / (Math.Sqrt(normE) * Math.Sqrt(normA))) : 0f;
        float rel = normE > 0 ? (float)Math.Sqrt(diffSq / normE) : (float)Math.Sqrt(diffSq);
        return (cos, rel);
    }

    private static void BuildSyntheticQwen35Gguf(
        string path, int nLayers, int dim, int ffnDim, int nHeads, int nKv, int nK, int nV, int vocabSize)
    {
        const int headDim = 256;
        const int ropeDim = 64;
        const int ssmConvKernel = 4;
        const int ssmStateSize = 128;
        int ssmInnerSize = nV * ssmStateSize;
        int gdnConvChannels = (2 * nK + nV) * ssmStateSize;

        var tokList = new object[vocabSize];
        for (int i = 0; i < vocabSize; i++) tokList[i] = i == vocabSize - 1 ? "<|endoftext|>" : $"t{i}";

        var kv = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8U, "qwen35"),
            ("general.alignment", 4U, 32U),
            ("qwen35.block_count", 4U, (uint)nLayers),
            ("qwen35.embedding_length", 4U, (uint)dim),
            ("qwen35.feed_forward_length", 4U, (uint)ffnDim),
            ("qwen35.context_length", 4U, 64U),
            ("qwen35.attention.head_count", 4U, (uint)nHeads),
            ("qwen35.attention.head_count_kv", 4U, (uint)nKv),
            ("qwen35.attention.key_length", 4U, (uint)headDim),
            ("qwen35.attention.value_length", 4U, (uint)headDim),
            ("qwen35.attention.layer_norm_rms_epsilon", 6U, 1e-6f),
            ("qwen35.rope.dimension_count", 4U, (uint)ropeDim),
            ("qwen35.rope.freq_base", 6U, 10000.0f),
            ("qwen35.full_attention_interval", 4U, 4U),
            ("qwen35.ssm.conv_kernel", 4U, (uint)ssmConvKernel),
            ("qwen35.ssm.state_size", 4U, (uint)ssmStateSize),
            ("qwen35.ssm.group_count", 4U, (uint)nK),
            ("qwen35.ssm.time_step_rank", 4U, (uint)nV),
            ("qwen35.ssm.inner_size", 4U, (uint)ssmInnerSize),
            ("tokenizer.ggml.tokens", 9U, (8U, tokList)),
            ("tokenizer.ggml.bos_token_id", 4U, 0U),
            ("tokenizer.ggml.eos_token_id", 4U, (uint)(vocabSize - 1))
        };

        var tensors = new List<(string Name, ulong[] Dims, GgufType Type, byte[] Bytes)>();
        int seed = 54321;
        void AddQ4K(string name, int kCols, int nRows)
        {
            long rowBytes = GgufTypes.GetRowBytes(GgufType.Q4_K, kCols);
            byte[] bytes = new byte[nRows * rowBytes];
            int nb = kCols / 256;
            for (int r = 0; r < nRows; r++)
            {
                for (int b = 0; b < nb; b++)
                {
                    int off = (r * nb + b) * 144;
                    BitConverter.TryWriteBytes(bytes.AsSpan(off, 2), (Half)0.02f);
                    BitConverter.TryWriteBytes(bytes.AsSpan(off + 2, 2), (Half)0.01f);
                    bytes[off + 4] = 0x11;
                    bytes[off + 16] = (byte)(0x35 ^ ((r + b) & 0x0F));
                }
            }
            tensors.Add((name, [(ulong)kCols, (ulong)nRows], GgufType.Q4_K, bytes));
        }
        void AddF32(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] bytes = new byte[count * 4];
            Span<float> fs = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            for (int i = 0; i < fs.Length; i++)
            {
                seed = unchecked(seed * 1664525 + 1013904223);
                fs[i] = ((seed & 0xFFFF) / 32768.0f - 1.0f) * 0.04f;
            }
            tensors.Add((name, dims, GgufType.F32, bytes));
        }
        void AddOneNorm(string name, int len)
        {
            byte[] b = new byte[len * 4];
            MemoryMarshal.Cast<byte, float>(b.AsSpan()).Fill(1.0f);
            tensors.Add((name, [(ulong)len], GgufType.F32, b));
        }

        AddQ4K("token_embd.weight", dim, vocabSize);
        AddOneNorm("output_norm.weight", dim);
        AddQ4K("output.weight", dim, vocabSize);

        int qDim = nHeads * headDim;
        int kvDim = nKv * headDim;
        for (int l = 0; l < nLayers; l++)
        {
            string p = $"blk.{l}.";
            AddOneNorm(p + "attn_norm.weight", dim);
            bool isAttn = ((l + 1) % 4) == 0;
            if (!isAttn)
            {
                AddQ4K(p + "attn_qkv.weight", dim, gdnConvChannels);
                AddQ4K(p + "attn_gate.weight", dim, ssmInnerSize);
                AddF32(p + "ssm_alpha.weight", (ulong)dim, (ulong)nV);
                AddF32(p + "ssm_beta.weight", (ulong)dim, (ulong)nV);
                AddF32(p + "ssm_conv1d.weight", (ulong)ssmConvKernel, (ulong)gdnConvChannels);
                AddF32(p + "ssm_dt.bias", (ulong)nV);
                AddF32(p + "ssm_a", (ulong)nV);
                AddOneNorm(p + "ssm_norm.weight", ssmStateSize);
                AddQ4K(p + "ssm_out.weight", ssmInnerSize, dim);
            }
            else
            {
                AddQ4K(p + "attn_q.weight", dim, 2 * qDim);
                AddQ4K(p + "attn_k.weight", dim, kvDim);
                AddQ4K(p + "attn_v.weight", dim, kvDim);
                AddQ4K(p + "attn_output.weight", qDim, dim);
                AddOneNorm(p + "attn_q_norm.weight", headDim);
                AddOneNorm(p + "attn_k_norm.weight", headDim);
            }
            AddOneNorm(p + "post_attention_norm.weight", dim);
            AddQ4K(p + "ffn_gate.weight", dim, ffnDim);
            AddQ4K(p + "ffn_up.weight", dim, ffnDim);
            AddQ4K(p + "ffn_down.weight", ffnDim, dim);
        }

        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs);
        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)kv.Count);
        static void WriteStr(BinaryWriter w, string s)
        {
            byte[] b = System.Text.Encoding.UTF8.GetBytes(s);
            w.Write((ulong)b.Length);
            w.Write(b);
        }
        foreach (var (k, t, v) in kv)
        {
            WriteStr(bw, k);
            bw.Write(t);
            switch (t)
            {
                case 4u: bw.Write((uint)v); break;
                case 6u: bw.Write((float)v); break;
                case 8u: WriteStr(bw, (string)v); break;
                case 9u:
                    var (elemT, arrObj) = ((uint, object[]))v;
                    bw.Write(elemT);
                    bw.Write((ulong)arrObj.Length);
                    foreach (var item in arrObj) WriteStr(bw, (string)item);
                    break;
            }
        }
        ulong off = 0;
        foreach (var (name, dims, type, bytes) in tensors)
        {
            WriteStr(bw, name);
            bw.Write((uint)dims.Length);
            foreach (ulong d in dims) bw.Write(d);
            bw.Write((uint)type);
            bw.Write(off);
            off = (off + (ulong)bytes.Length + 31UL) & ~31UL;
        }
        long dataStart = (fs.Position + 31L) & ~31L;
        while (fs.Position < dataStart) bw.Write((byte)0);
        foreach (var (_, _, _, bytes) in tensors)
        {
            bw.Write(bytes);
            long next = ((fs.Position - dataStart + 31L) & ~31L) + dataStart;
            while (fs.Position < next) bw.Write((byte)0);
        }
    }
}
