// <copyright file="MetalInferenceBackendTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Hardware;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;
using Xunit;
using Xunit.Abstractions;

public unsafe class MetalInferenceBackendTests(ITestOutputHelper output)
{
    [Fact]
    public void MetalDriver_NonAppleHosts_ReturnSafeDefaultsWithoutProbingAppleDylibs()
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return;

        Assert.False(MetalDriver.IsAvailable());
        Assert.Equal(0, MetalDriver.GetDeviceCount());
        Assert.False(MetalContext.IsSupported);
        Assert.False(NativeGpuDriver.IsMetalSupported);
        Assert.Throws<PlatformNotSupportedException>(() => MetalDriver.CreateDevice());
        Assert.Throws<PlatformNotSupportedException>(() => NativeGpuDriver.CreateMetal());
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_DriverAndDeviceDiscovery_WorkOnAppleSilicon()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
            return;

        Assert.True(NativeGpuDriver.IsMetalSupported, "Metal should be supported on macOS Apple Silicon.");
        using var driver = NativeGpuDriver.CreateMetal();
        Assert.True(driver.IsMetal);
        Assert.False(driver.IsHip);
        Assert.Equal(32, driver.WarpSize);
        Assert.True(driver.MultiprocessorCount > 0);
        Assert.True(driver.TotalVramBytes > 0);
        Assert.NotNull(driver.MetalContext);

        output.WriteLine($"Device={driver.DeviceName}, Arch={driver.ArchString}, Cores={driver.MultiprocessorCount}, Metal4={driver.MetalContext!.SupportsMetal4}, WorkingSet={driver.TotalVramBytes / (1024.0 * 1024 * 1024):F2} GiB");

        // Zero-copy UMA buffer roundtrip, DtoD copy, memset, and interior sub-offset resolution
        const int n = 256;
        nuint bytes = n * sizeof(float);
        IntPtr dA = driver.AllocateDevice(bytes);
        IntPtr dB = driver.AllocateDevice(bytes);
        try
        {
            float[] src = new float[n];
            for (int i = 0; i < n; i++) src[i] = i * 0.5f - 10f;
            fixed (float* pSrc = src) driver.CopyToDevice(dA, (IntPtr)pSrc, bytes);
            driver.MemcpyDtoD(dB, dA, bytes);

            float[] dst = new float[n];
            fixed (float* pDst = dst) driver.CopyToHost((IntPtr)pDst, dB, bytes);
            Assert.Equal(src, dst);

            Assert.True(driver.MetalContext.TryResolveBuffer(dA + 64, out IntPtr mtlBuf, out nuint off));
            Assert.NotEqual(IntPtr.Zero, mtlBuf);
            Assert.Equal((nuint)64, off);

            driver.MemsetD8(dB, 0, bytes);
            fixed (float* pDst = dst) driver.CopyToHost((IntPtr)pDst, dB, bytes);
            Assert.All(dst, v => Assert.Equal(0f, v));
        }
        finally
        {
            driver.FreeDevice(dA);
            driver.FreeDevice(dB);
        }

        // DeviceManager discovery & alias resolution
        var devices = DeviceManager.GetDevices();
        Assert.Contains(devices, d => d.Vendor == GpuVendor.Apple && d.SupportedEngines.Contains(InferenceEngineType.Metal));
        var optimal = DeviceManager.GetOptimalDevice();
        Assert.Equal(GpuVendor.Apple, optimal.Vendor);
        Assert.Equal(InferenceEngineType.Metal, optimal.RecommendedEngine);
        Assert.Equal(optimal.Id, DeviceManager.ResolveDevice("metal").Id);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_CoreInferenceKernels_MatchCpuReference()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
            return;

        using var ctx = new MetalContext();
        using var kernels = new MetalInferenceKernels(ctx);
        var rng = new Random(2026);

        // 1. RMSNorm (rows=4, dim=2048)
        const int rows = 4, dim = 2048;
        const float eps = 1e-5f;
        float[] x = RandomFloats(rng, rows * dim);
        float[] w = RandomFloats(rng, dim, 1.2f);
        float[] refRms = new float[rows * dim];
        for (int r = 0; r < rows; r++)
        {
            int b = r * dim;
            double ss = 0;
            for (int c = 0; c < dim; c++) ss += (double)x[b + c] * x[b + c];
            float inv = 1f / MathF.Sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; c++) refRms[b + c] = x[b + c] * inv * w[c];
        }
        float[] actRms = new float[rows * dim];
        using (var dX = AllocAndCopy(ctx, x))
        using (var dW = AllocAndCopy(ctx, w))
        using (var dY = Alloc(ctx, actRms.Length * sizeof(float)))
        {
            kernels.RmsNorm(dX.Ptr, dW.Ptr, dY.Ptr, rows, dim, eps);
            CopyBack(ctx, dY.Ptr, actRms);
        }
        AssertParity("rmsnorm_f32", refRms, actRms, maxAbsTol: 1e-4f, minCosSim: 0.9999);

        // 2. RoPE (nHeads=16, headDim=128, rotaryDim=128, pos=17, neox=true)
        const int nH = 16, nKv = 4, hd = 128, pos = 17, maxSeq = 64;
        const float theta = 10000f;
        float[] ropeIn = RandomFloats(rng, nH * hd);
        float[] refRope = new float[nH * hd];
        int half = hd / 2;
        for (int h = 0; h < nH; h++)
        {
            int b = h * hd;
            for (int i = 0; i < half; i++)
            {
                float freq = MathF.Pow(theta, -(2f * i) / hd);
                float angle = pos * freq;
                float cs = MathF.Cos(angle), sn = MathF.Sin(angle);
                float v0 = ropeIn[b + i], v1 = ropeIn[b + i + half];
                refRope[b + i] = v0 * cs - v1 * sn;
                refRope[b + i + half] = v0 * sn + v1 * cs;
            }
        }
        float[] actRope = new float[nH * hd];
        using (var dIn = AllocAndCopy(ctx, ropeIn))
        using (var dOut = Alloc(ctx, actRope.Length * sizeof(float)))
        {
            kernels.Rope(dIn.Ptr, dOut.Ptr, nH, hd, hd, pos, theta, neox: true);
            CopyBack(ctx, dOut.Ptr, actRope);
        }
        AssertParity("rope_f32_neox", refRope, actRope, maxAbsTol: 1e-4f, minCosSim: 0.9999);

        // 3. SwiGLU (count=4096)
        const int swigN = 4096;
        float[] gate = RandomFloats(rng, swigN, 2f);
        float[] up = RandomFloats(rng, swigN, 2f);
        float[] refSwig = new float[swigN];
        for (int i = 0; i < swigN; i++)
            refSwig[i] = (gate[i] / (1f + MathF.Exp(-gate[i]))) * up[i];
        float[] actSwig = new float[swigN];
        using (var dG = AllocAndCopy(ctx, gate))
        using (var dU = AllocAndCopy(ctx, up))
        using (var dO = Alloc(ctx, actSwig.Length * sizeof(float)))
        {
            kernels.Swiglu(dG.Ptr, dU.Ptr, dO.Ptr, swigN);
            CopyBack(ctx, dO.Ptr, actSwig);
        }
        AssertParity("swiglu_f32", refSwig, actSwig, maxAbsTol: 1e-4f, minCosSim: 0.9999);

        // 4. KV-cache update + GQA decode attention (nHeadsQ=16, nHeadsKv=4, headDim=128, seqLen=32)
        const int seqLen = 32;
        float scale = 1f / MathF.Sqrt(hd);
        float[] kCache = RandomFloats(rng, nKv * maxSeq * hd, 0.5f);
        float[] vCache = RandomFloats(rng, nKv * maxSeq * hd, 0.5f);
        float[] kCur = RandomFloats(rng, nKv * hd, 0.5f);
        float[] vCur = RandomFloats(rng, nKv * hd, 0.5f);
        float[] q = RandomFloats(rng, nH * hd, 0.5f);

        float[] refAttn = new float[nH * hd];
        float[] kRef = (float[])kCache.Clone();
        float[] vRef = (float[])vCache.Clone();
        int updatePos = seqLen - 1;
        for (int hkv = 0; hkv < nKv; hkv++)
        {
            for (int d = 0; d < hd; d++)
            {
                int dstIdx = (hkv * maxSeq + updatePos) * hd + d;
                kRef[dstIdx] = kCur[hkv * hd + d];
                vRef[dstIdx] = vCur[hkv * hd + d];
            }
        }
        for (int h = 0; h < nH; h++)
        {
            int hkv = h / (nH / nKv);
            float[] scores = new float[seqLen];
            float maxS = float.NegativeInfinity;
            for (int t = 0; t < seqLen; t++)
            {
                double dot = 0;
                for (int d = 0; d < hd; d++)
                    dot += q[h * hd + d] * kRef[(hkv * maxSeq + t) * hd + d];
                scores[t] = (float)dot * scale;
                if (scores[t] > maxS) maxS = scores[t];
            }
            float sumE = 0f;
            for (int t = 0; t < seqLen; t++) { scores[t] = MathF.Exp(scores[t] - maxS); sumE += scores[t]; }
            for (int d = 0; d < hd; d++)
            {
                double acc = 0;
                for (int t = 0; t < seqLen; t++) acc += (scores[t] / sumE) * vRef[(hkv * maxSeq + t) * hd + d];
                refAttn[h * hd + d] = (float)acc;
            }
        }

        float[] actAttn = new float[nH * hd];
        using (var dKC = AllocAndCopy(ctx, kCache))
        using (var dVC = AllocAndCopy(ctx, vCache))
        using (var dK = AllocAndCopy(ctx, kCur))
        using (var dV = AllocAndCopy(ctx, vCur))
        using (var dQ = AllocAndCopy(ctx, q))
        using (var dO = Alloc(ctx, actAttn.Length * sizeof(float)))
        {
            kernels.KvCacheUpdate(dK.Ptr, dV.Ptr, dKC.Ptr, dVC.Ptr, nKv, hd, maxSeq, (uint)updatePos);
            kernels.GqaDecodeAttention(dQ.Ptr, dKC.Ptr, dVC.Ptr, dO.Ptr, nH, nKv, hd, maxSeq, seqLen, scale);
            CopyBack(ctx, dO.Ptr, actAttn);
        }
        AssertParity("gqa_decode_attn_f32", refAttn, actAttn, maxAbsTol: 1e-4f, minCosSim: 0.9999);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_QuantizedMatvecAndSimdgroupGemm_MatchCpuReference()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
            return;

        using var ctx = new MetalContext();
        using var kernels = new MetalInferenceKernels(ctx);
        var rng = new Random(9001);

        const int rows = 512, cols = 1024;
        float[] x = RandomFloats(rng, cols, 0.5f);

        // 1. FP16 dequant-matvec
        Half[] wF16 = new Half[rows * cols];
        float[] refF16 = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double acc = 0;
            for (int c = 0; c < cols; c++)
            {
                Half h = (Half)((float)(rng.NextDouble() * 2 - 1) * 0.25f);
                wF16[r * cols + c] = h;
                acc += (float)h * x[c];
            }
            refF16[r] = (float)acc;
        }
        float[] actF16 = new float[rows];
        using (var dW = AllocAndCopyBytes(ctx, MemoryMarshal.AsBytes(wF16.AsSpan())))
        using (var dX = AllocAndCopy(ctx, x))
        using (var dY = Alloc(ctx, rows * sizeof(float)))
        {
            var sw = Stopwatch.StartNew();
            kernels.MatvecFp16(dW.Ptr, dX.Ptr, dY.Ptr, rows, cols);
            sw.Stop();
            CopyBack(ctx, dY.Ptr, actF16);
            double gb = (wF16.Length * 2.0) / 1e9;
            AssertParity("matvec_fp16", refF16, actF16, maxAbsTol: 1e-4f, minCosSim: 0.9999, $"{sw.Elapsed.TotalMilliseconds:F3} ms ({gb / sw.Elapsed.TotalSeconds:F1} GB/s)");
        }

        // 2. BF16 dequant-matvec
        ushort[] wBf16 = new ushort[rows * cols];
        float[] refBf16 = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double acc = 0;
            for (int c = 0; c < cols; c++)
            {
                float v = (float)(rng.NextDouble() * 2 - 1) * 0.25f;
                ushort bits = (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);
                wBf16[r * cols + c] = bits;
                float dv = BitConverter.UInt32BitsToSingle((uint)bits << 16);
                acc += dv * x[c];
            }
            refBf16[r] = (float)acc;
        }
        float[] actBf16 = new float[rows];
        using (var dW = AllocAndCopyBytes(ctx, MemoryMarshal.AsBytes(wBf16.AsSpan())))
        using (var dX = AllocAndCopy(ctx, x))
        using (var dY = Alloc(ctx, rows * sizeof(float)))
        {
            kernels.MatvecBf16(dW.Ptr, dX.Ptr, dY.Ptr, rows, cols);
            CopyBack(ctx, dY.Ptr, actBf16);
        }
        AssertParity("matvec_bf16", refBf16, actBf16, maxAbsTol: 1e-4f, minCosSim: 0.9999);

        // 3. Q8_0 dequant-matvec (34 bytes per 32 weights)
        int nb8 = cols / 32;
        byte[] wQ8 = new byte[rows * nb8 * 34];
        float[] refQ8 = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double acc = 0;
            for (int b = 0; b < nb8; b++)
            {
                int off = (r * nb8 + b) * 34;
                Half dHalf = (Half)(0.01f + (float)rng.NextDouble() * 0.05f);
                float d = (float)dHalf;
                ushort dBits = BitConverter.HalfToUInt16Bits(dHalf);
                wQ8[off] = (byte)(dBits & 0xFF);
                wQ8[off + 1] = (byte)(dBits >> 8);
                for (int i = 0; i < 32; i++)
                {
                    sbyte qv = (sbyte)rng.Next(-127, 128);
                    wQ8[off + 2 + i] = unchecked((byte)qv);
                    acc += (d * qv) * x[b * 32 + i];
                }
            }
            refQ8[r] = (float)acc;
        }
        float[] actQ8 = new float[rows];
        using (var dW = AllocAndCopyBytes(ctx, wQ8))
        using (var dX = AllocAndCopy(ctx, x))
        using (var dY = Alloc(ctx, rows * sizeof(float)))
        {
            var sw = Stopwatch.StartNew();
            kernels.MatvecQ8_0(dW.Ptr, dX.Ptr, dY.Ptr, rows, cols);
            sw.Stop();
            CopyBack(ctx, dY.Ptr, actQ8);
            double gb = wQ8.Length / 1e9;
            AssertParity("matvec_q8_0", refQ8, actQ8, maxAbsTol: 1e-4f, minCosSim: 0.9999, $"{sw.Elapsed.TotalMilliseconds:F3} ms ({gb / sw.Elapsed.TotalSeconds:F1} GB/s)");
        }

        // 4. Q4_K dequant-matvec (144 bytes per 256 weights)
        int nbK = cols / 256;
        byte[] wQ4k = new byte[rows * nbK * 144];
        float[] refQ4k = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double acc = 0;
            for (int b = 0; b < nbK; b++)
            {
                int off = (r * nbK + b) * 144;
                Half dHalf = (Half)(0.02f + (float)rng.NextDouble() * 0.04f);
                Half mHalf = (Half)(0.01f + (float)rng.NextDouble() * 0.03f);
                ushort db = BitConverter.HalfToUInt16Bits(dHalf);
                ushort mb = BitConverter.HalfToUInt16Bits(mHalf);
                wQ4k[off] = (byte)(db & 0xFF); wQ4k[off + 1] = (byte)(db >> 8);
                wQ4k[off + 2] = (byte)(mb & 0xFF); wQ4k[off + 3] = (byte)(mb >> 8);
                for (int i = 0; i < 12; i++) wQ4k[off + 4 + i] = (byte)rng.Next(0, 256);
                for (int i = 0; i < 128; i++) wQ4k[off + 16 + i] = (byte)rng.Next(0, 256);

                float d = (float)dHalf, dmin = (float)mHalf;
                fixed (byte* pBlk = &wQ4k[off])
                {
                    byte* sc = pBlk + 4;
                    byte* qs = pBlk + 16;
                    int isIdx = 0;
                    for (int j = 0; j < 256; j += 64)
                    {
                        GetScaleMinK4(isIdx, sc, out byte sc0, out byte m0);
                        GetScaleMinK4(isIdx + 1, sc, out byte sc1, out byte m1);
                        float d1 = d * sc0, min1 = dmin * m0;
                        float d2 = d * sc1, min2 = dmin * m1;
                        for (int l = 0; l < 32; l++)
                        {
                            byte qb = qs[(j >> 1) + l];
                            float w1 = d1 * (qb & 0x0F) - min1;
                            float w2 = d2 * (qb >> 4) - min2;
                            acc += w1 * x[b * 256 + j + l] + w2 * x[b * 256 + j + 32 + l];
                        }
                        isIdx += 2;
                    }
                }
            }
            refQ4k[r] = (float)acc;
        }
        float[] actQ4k = new float[rows];
        using (var dW = AllocAndCopyBytes(ctx, wQ4k))
        using (var dX = AllocAndCopy(ctx, x))
        using (var dY = Alloc(ctx, rows * sizeof(float)))
        {
            var sw = Stopwatch.StartNew();
            kernels.MatvecQ4K(dW.Ptr, dX.Ptr, dY.Ptr, rows, cols);
            sw.Stop();
            CopyBack(ctx, dY.Ptr, actQ4k);
            double gb = wQ4k.Length / 1e9;
            AssertParity("matvec_q4_k", refQ4k, actQ4k, maxAbsTol: 1e-4f, minCosSim: 0.9999, $"{sw.Elapsed.TotalMilliseconds:F3} ms ({gb / sw.Elapsed.TotalSeconds:F1} GB/s)");
        }

        // 5. Tiled simdgroup_matrix<half, 8, 8> GEMM (64 x 128 x 256, FP32 accumulate)
        const int gm = 64, gn = 128, gk = 256;
        Half[] gA = new Half[gm * gk];
        Half[] gB = new Half[gk * gn];
        for (int i = 0; i < gA.Length; i++) gA[i] = (Half)((float)(rng.NextDouble() * 2 - 1) * 0.25f);
        for (int i = 0; i < gB.Length; i++) gB[i] = (Half)((float)(rng.NextDouble() * 2 - 1) * 0.25f);
        float[] refGemm = new float[gm * gn];
        for (int i = 0; i < gm; i++)
        {
            for (int j = 0; j < gn; j++)
            {
                double acc = 0;
                for (int l = 0; l < gk; l++) acc += (float)gA[i * gk + l] * (float)gB[l * gn + j];
                refGemm[i * gn + j] = (float)acc;
            }
        }
        float[] actGemm = new float[gm * gn];
        using (var dA = AllocAndCopyBytes(ctx, MemoryMarshal.AsBytes(gA.AsSpan())))
        using (var dB = AllocAndCopyBytes(ctx, MemoryMarshal.AsBytes(gB.AsSpan())))
        using (var dC = Alloc(ctx, actGemm.Length * sizeof(float)))
        {
            var sw = Stopwatch.StartNew();
            kernels.GemmFp16Simdgroup(dA.Ptr, dB.Ptr, dC.Ptr, gm, gn, gk);
            sw.Stop();
            CopyBack(ctx, dC.Ptr, actGemm);
            AssertParity("gemm_f16_simdgroup_f32", refGemm, actGemm, maxAbsTol: 1e-3f, minCosSim: 0.9999, $"{sw.Elapsed.TotalMilliseconds:F3} ms");
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_BatchedCommandEncoding_AmortizesDispatchOverheadAndMatchesSingleDispatch()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
            return;

        using var ctx = new MetalContext();
        using var kernels = new MetalInferenceKernels(ctx);
        var rng = new Random(4242);

        const int dim = 1024;
        const int dispatches = 200;
        float[] xInit = RandomFloats(rng, dim, 0.5f);
        float[] wNorm = RandomFloats(rng, dim, 1.0f);
        for (int i = 0; i < dim; i++) wNorm[i] = 0.8f + MathF.Abs(wNorm[i]) * 0.4f;

        float[] singleOut = new float[dim];
        float[] batchOut = new float[dim];

        using var dA = AllocAndCopy(ctx, xInit);
        using var dB = Alloc(ctx, dim * sizeof(float));
        using var dW = AllocAndCopy(ctx, wNorm);

        // Warmup
        kernels.RmsNorm(dA.Ptr, dW.Ptr, dB.Ptr, 1, dim, 1e-5f);

        // 1. Unbatched: 200 individual Commit+Wait dispatches
        fixed (float* pX = xInit) ctx.CopyToDevice(dA.Ptr, (IntPtr)pX, dim * sizeof(float));
        var swSingle = Stopwatch.StartNew();
        for (int i = 0; i < dispatches; i++)
        {
            if ((i & 1) == 0) kernels.RmsNorm(dA.Ptr, dW.Ptr, dB.Ptr, 1, dim, 1e-5f);
            else kernels.RmsNorm(dB.Ptr, dW.Ptr, dA.Ptr, 1, dim, 1e-5f);
        }
        swSingle.Stop();
        CopyBack(ctx, dA.Ptr, singleOut);

        // 2. Batched: 200 dispatches encoded into ONE MTLCommandBuffer + ONE Commit+Wait
        fixed (float* pX = xInit) ctx.CopyToDevice(dA.Ptr, (IntPtr)pX, dim * sizeof(float));
        Assert.False(ctx.IsBatchActive);
        var swBatch = Stopwatch.StartNew();
        ctx.BeginBatch();
        Assert.True(ctx.IsBatchActive);
        Assert.Throws<InvalidOperationException>(() => ctx.BeginBatch());
        for (int i = 0; i < dispatches; i++)
        {
            if ((i & 1) == 0) kernels.RmsNorm(dA.Ptr, dW.Ptr, dB.Ptr, 1, dim, 1e-5f);
            else kernels.RmsNorm(dB.Ptr, dW.Ptr, dA.Ptr, 1, dim, 1e-5f);
        }
        Assert.Equal(dispatches, ctx.ActiveBatchDispatchCount);
        ctx.EndBatchAndWait();
        swBatch.Stop();
        Assert.False(ctx.IsBatchActive);
        CopyBack(ctx, dA.Ptr, batchOut);

        // CancelBatch unwind safety
        ctx.BeginBatch();
        kernels.RmsNorm(dA.Ptr, dW.Ptr, dB.Ptr, 1, dim, 1e-5f);
        ctx.CancelBatch();
        Assert.False(ctx.IsBatchActive);

        double speedup = swSingle.Elapsed.TotalMilliseconds / Math.Max(0.001, swBatch.Elapsed.TotalMilliseconds);
        output.WriteLine($"[BATCH] {dispatches} dispatches: single={swSingle.Elapsed.TotalMilliseconds:F2} ms ({swSingle.Elapsed.TotalMicroseconds / dispatches:F1} us/disp) -> batched={swBatch.Elapsed.TotalMilliseconds:F2} ms ({swBatch.Elapsed.TotalMicroseconds / dispatches:F2} us/disp, {speedup:F1}x speedup)");
        AssertParity("batched_vs_single_200x", singleOut, batchOut, maxAbsTol: 1e-6f, minCosSim: 0.999999);
        Assert.True(swBatch.Elapsed < swSingle.Elapsed, $"Expected batched execution ({swBatch.Elapsed.TotalMilliseconds:F2} ms) to beat per-kernel commit+wait ({swSingle.Elapsed.TotalMilliseconds:F2} ms).");
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_ExtendedQuantMatvecGemmAndArgmax_MatchCpuReference()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
            return;

        using var ctx = new MetalContext();
        using var kernels = new MetalInferenceKernels(ctx);
        var rng = new Random(7777);

        const int rows = 67, cols = 512, batchM = 19; // intentionally non-multiple of 32 for M and rows edge-tile coverage!
        float[] xSingle = RandomFloats(rng, cols, 0.5f);
        float[] xBatch = RandomFloats(rng, batchM * cols, 0.5f);
        float[] bias = RandomFloats(rng, rows, 0.25f);
        float[] resInit = RandomFloats(rng, batchM * rows, 0.3f);

        // 1. Q6_K matvec + batched simdgroup_matrix GEMM (with bias + residual accumulate)
        int nbK = cols / 256;
        byte[] wQ6 = CreateRandomQ6K(rng, rows, nbK, out float[] wQ6Dequant);
        float[] refQ6Vec = CpuMatvec(wQ6Dequant, xSingle, rows, cols);
        float[] refQ6Gemm = CpuGemmNt(wQ6Dequant, xBatch, bias, resInit, batchM, rows, cols, scale: 0.75f);

        var sWQ6 = AllocSliceAndCopy(ctx, wQ6);
        var sX1 = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(xSingle.AsSpan()));
        var sXB = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(xBatch.AsSpan()));
        var sBias = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(bias.AsSpan()));
        var sY1 = ctx.AllocateSlice(rows * sizeof(float));
        var sYB = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(resInit.AsSpan()));
        try
        {
            ctx.BeginBatch();
            kernels.LinearMatvec(GgufType.Q6_K, sWQ6, sX1, ctx.DummySlice, sY1, rows, cols);
            kernels.LinearGemm(GgufType.Q6_K, sWQ6, sXB, sBias, sYB, batchM, rows, cols, hasBias: true, accumulate: true, scale: 0.75f);
            ctx.EndBatchAndWait();

            float[] actVec = new float[rows];
            float[] actGemm = new float[batchM * rows];
            CopyBack(ctx, sY1.ContentsPtr, actVec);
            CopyBack(ctx, sYB.ContentsPtr, actGemm);
            AssertParity("linear_matvec_q6_k", refQ6Vec, actVec, maxAbsTol: 1e-3f, minCosSim: 0.9999);
            AssertParity("linear_gemm_q6_k_bias_accum", refQ6Gemm, actGemm, maxAbsTol: 1e-3f, minCosSim: 0.9999);
        }
        finally
        {
            ctx.FreeDevice(sWQ6.ContentsPtr);
            ctx.FreeDevice(sX1.ContentsPtr);
            ctx.FreeDevice(sXB.ContentsPtr);
            ctx.FreeDevice(sBias.ContentsPtr);
            ctx.FreeDevice(sY1.ContentsPtr);
            ctx.FreeDevice(sYB.ContentsPtr);
        }

        // 2. Q5_K & Q4_0 matvec + batched GEMM
        byte[] wQ5 = CreateRandomQ5K(rng, rows, nbK, out float[] wQ5Dequant);
        VerifyQuantLinearPair(ctx, kernels, "q5_k", GgufType.Q5_K, wQ5, wQ5Dequant, xSingle, xBatch, rows, cols, batchM);

        byte[] wQ4_0 = CreateRandomQ4_0(rng, rows, cols / 32, out float[] wQ4_0Dequant);
        VerifyQuantLinearPair(ctx, kernels, "q4_0", GgufType.Q4_0, wQ4_0, wQ4_0Dequant, xSingle, xBatch, rows, cols, batchM);

        float[] wF32 = RandomFloats(rng, rows * cols, 0.25f);
        VerifyQuantLinearPair(ctx, kernels, "f32", GgufType.F32, MemoryMarshal.AsBytes(wF32.AsSpan()).ToArray(), wF32, xSingle, xBatch, rows, cols, batchM);

        // 3. Argmax with tie-breaking + NaN/Inf sanitization matching Sampler
        float[] logits = RandomFloats(rng, 4099, 5f);
        logits[17] = float.NaN;
        logits[99] = float.NegativeInfinity;
        logits[1234] = 42.5f;
        logits[2345] = 42.5f; // tie: lowest index 1234 must win!
        using var dLogits = AllocAndCopy(ctx, logits);
        using var dIdx = Alloc(ctx, 16);
        kernels.Argmax(dLogits.Ptr, dIdx.Ptr, (uint)logits.Length);
        int gpuBest = *(int*)dIdx.Ptr;
        int cpuBest = new Sampler(0).Sample((float[])logits.Clone(), SamplingOptions.Greedy);
        Assert.Equal(1234, cpuBest);
        Assert.Equal(cpuBest, gpuBest);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public async Task MetalHardware_Qwen2MetalModel_Qwen3EndToEndSession_MatchesCpuGreedyParityAndFallback()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
            return;

        string tmpDir = Path.Combine(Path.GetTempPath(), $"glacier_metal_qwen3_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        string ggufPath = Path.Combine(tmpDir, "tiny_qwen3_q4k_q6k.gguf");
        string unsupportedPath = Path.Combine(tmpDir, "tiny_qwen3_mxfp4.gguf");

        try
        {
            BuildSyntheticQwen3Gguf(ggufPath, matrixType: GgufType.Q4_K, embdType: GgufType.Q6_K);

            using var gpuSession = new InferenceSession(ggufPath, maxSeqLen: 128, InferenceDevice.Auto);
            using var explicitGpuSession = new InferenceSession(ggufPath, maxSeqLen: 128, InferenceDevice.Gpu);
            using var cpuSession = new InferenceSession(ggufPath, maxSeqLen: 128, InferenceDevice.Cpu);

            Assert.Equal("Metal", gpuSession.ActiveBackend);
            Assert.True(gpuSession.IsGpuAccelerated);
            Assert.Equal(InferenceEngineType.Metal, gpuSession.Engine);

            Assert.Equal("Metal", explicitGpuSession.ActiveBackend);
            Assert.True(explicitGpuSession.IsGpuAccelerated);

            Assert.Equal("Cpu", cpuSession.ActiveBackend);
            Assert.False(cpuSession.IsGpuAccelerated);

            // 1. Batched Prefill Logits Numerical Parity (11 prompt tokens)
            int[] promptTokens = [1, 5, 9, 12, 3, 18, 22, 7, 14, 27, 4];
            gpuSession.Prefill(promptTokens);
            cpuSession.Prefill(promptTokens);

            float[] gpuLogits = new float[gpuSession.VocabSize];
            float[] cpuLogits = new float[cpuSession.VocabSize];
            gpuSession.CopyCurrentLogits(gpuLogits);
            cpuSession.CopyCurrentLogits(cpuLogits);
            AssertParity("qwen3_prefill_logits_metal_vs_cpu", cpuLogits, gpuLogits, maxAbsTol: 5e-3f, minCosSim: 0.9995);

            // 2. Multi-step Autoregressive Greedy Token-for-Token Parity (GenerateAsync)
            gpuSession.ResetKvCache();
            cpuSession.ResetKvCache();
            gpuSession.ClearPrefixCache();
            cpuSession.ClearPrefixCache();

            var greedyOpts = new SamplingOptions
            {
                MaxTokens = 16,
                Temperature = 0f,
                TopK = 1,
                TopP = 1.0f,
                RepetitionPenalty = 1.0f,
                EnableReasoningLoopGuard = false
            };

            var gpuRes = await gpuSession.GenerateAsync("alpha beta gamma delta", greedyOpts, formatChat: false);
            var cpuRes = await cpuSession.GenerateAsync("alpha beta gamma delta", greedyOpts, formatChat: false);

            output.WriteLine($"[E2E PARITY] ActiveDevice={gpuSession.ActiveDevice}");
            output.WriteLine($"[E2E PARITY] CPU text='{cpuRes.Text}' ({cpuRes.Metrics.GeneratedTokens} tok) | Metal text='{gpuRes.Text}' ({gpuRes.Metrics.GeneratedTokens} tok)");
            Assert.Equal(cpuRes.Metrics.GeneratedTokens, gpuRes.Metrics.GeneratedTokens);
            Assert.Equal(cpuRes.Text, gpuRes.Text);

            // 3. VerifyBatch & ExtractEmbedding Parity
            gpuSession.ResetKvCache();
            cpuSession.ResetKvCache();
            int[] verifyIn = [2, 6, 10, 15];
            int[] gpuPred = new int[verifyIn.Length];
            int[] cpuPred = new int[verifyIn.Length];
            gpuSession.VerifyBatch(verifyIn, 0, gpuPred);
            cpuSession.VerifyBatch(verifyIn, 0, cpuPred);
            Assert.Equal(cpuPred, gpuPred);

            float[] gpuEmb = new float[gpuSession.Weights.EmbeddingLength];
            float[] cpuEmb = new float[cpuSession.Weights.EmbeddingLength];
            gpuSession.ExtractEmbedding(verifyIn, gpuEmb, PoolingStrategy.MeanPooling);
            cpuSession.ExtractEmbedding(verifyIn, cpuEmb, PoolingStrategy.MeanPooling);
            AssertParity("qwen3_extract_embedding_mean", cpuEmb, gpuEmb, maxAbsTol: 2e-3f, minCosSim: 0.9999);

            // 4. Unsupported Quantization Clean CPU Fallback
            BuildSyntheticQwen3Gguf(unsupportedPath, matrixType: GgufType.MXFP4, embdType: GgufType.Q6_K);
            using var fallbackSession = new InferenceSession(unsupportedPath, maxSeqLen: 64, InferenceDevice.Auto);
            Assert.Equal("Cpu", fallbackSession.ActiveBackend);
            Assert.False(fallbackSession.IsGpuAccelerated);
        }
        finally
        {
            try { Directory.Delete(tmpDir, recursive: true); }
            catch { /* best-effort temp cleanup */ }
        }
    }

    private void VerifyQuantLinearPair(
        MetalContext ctx,
        MetalInferenceKernels kernels,
        string tag,
        GgufType type,
        byte[] rawWeights,
        float[] dequantWeights,
        float[] xSingle,
        float[] xBatch,
        int rows,
        int cols,
        int batchM)
    {
        float[] refVec = CpuMatvec(dequantWeights, xSingle, rows, cols);
        float[] refGemm = CpuGemmNt(dequantWeights, xBatch, null, null, batchM, rows, cols, scale: 1.0f);

        var sW = AllocSliceAndCopy(ctx, rawWeights);
        var sX1 = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(xSingle.AsSpan()));
        var sXB = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(xBatch.AsSpan()));
        var sY1 = ctx.AllocateSlice((nuint)(rows * sizeof(float)));
        var sYB = ctx.AllocateSlice((nuint)(batchM * rows * sizeof(float)));
        try
        {
            ctx.BeginBatch();
            kernels.LinearMatvec(type, sW, sX1, ctx.DummySlice, sY1, (uint)rows, (uint)cols);
            kernels.LinearGemm(type, sW, sXB, ctx.DummySlice, sYB, (uint)batchM, (uint)rows, (uint)cols);
            ctx.EndBatchAndWait();

            float[] actVec = new float[rows];
            float[] actGemm = new float[batchM * rows];
            CopyBack(ctx, sY1.ContentsPtr, actVec);
            CopyBack(ctx, sYB.ContentsPtr, actGemm);
            AssertParity($"linear_matvec_{tag}", refVec, actVec, maxAbsTol: 1e-3f, minCosSim: 0.9999);
            AssertParity($"linear_gemm_{tag}", refGemm, actGemm, maxAbsTol: 1e-3f, minCosSim: 0.9999);
        }
        finally
        {
            ctx.FreeDevice(sW.ContentsPtr);
            ctx.FreeDevice(sX1.ContentsPtr);
            ctx.FreeDevice(sXB.ContentsPtr);
            ctx.FreeDevice(sY1.ContentsPtr);
            ctx.FreeDevice(sYB.ContentsPtr);
        }
    }

    private static MetalBufferSlice AllocSliceAndCopy(MetalContext ctx, ReadOnlySpan<byte> data)
    {
        var s = ctx.AllocateSlice((nuint)data.Length);
        fixed (byte* src = data) Buffer.MemoryCopy(src, (void*)s.ContentsPtr, (nuint)data.Length, (nuint)data.Length);
        return s;
    }

    private static float[] CpuMatvec(float[] w, float[] x, int rows, int cols)
    {
        float[] y = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double acc = 0;
            int b = r * cols;
            for (int c = 0; c < cols; c++) acc += (double)w[b + c] * x[c];
            y[r] = (float)acc;
        }
        return y;
    }

    private static float[] CpuGemmNt(float[] w, float[] xBatch, float[]? bias, float[]? residual, int m, int rows, int cols, float scale)
    {
        float[] y = new float[m * rows];
        for (int t = 0; t < m; t++)
        {
            for (int r = 0; r < rows; r++)
            {
                double acc = 0;
                int xOff = t * cols, wOff = r * cols;
                for (int c = 0; c < cols; c++) acc += (double)xBatch[xOff + c] * w[wOff + c];
                float val = (float)acc * scale;
                if (bias != null) val += bias[r];
                if (residual != null) val += residual[t * rows + r];
                y[t * rows + r] = val;
            }
        }
        return y;
    }

    private static byte[] CreateRandomQ6K(Random rng, int rows, int nbK, out float[] dequant)
    {
        int cols = nbK * 256;
        byte[] raw = new byte[rows * nbK * 210];
        dequant = new float[rows * cols];
        fixed (byte* pRaw = raw)
        fixed (float* pDeq = dequant)
        {
            for (int r = 0; r < rows; r++)
            {
                for (int b = 0; b < nbK; b++)
                {
                    int off = (r * nbK + b) * 210;
                    for (int i = 0; i < 192; i++) raw[off + i] = (byte)rng.Next(0, 256);
                    for (int i = 0; i < 16; i++) raw[off + 192 + i] = unchecked((byte)(sbyte)rng.Next(-32, 33));
                    ushort dBits = BitConverter.HalfToUInt16Bits((Half)(0.005f + (float)rng.NextDouble() * 0.01f));
                    raw[off + 208] = (byte)(dBits & 0xFF);
                    raw[off + 209] = (byte)(dBits >> 8);
                }
                QuantKernels.DequantizeQ6_K((BlockQ6_K*)(pRaw + r * nbK * 210), pDeq + r * cols, cols);
            }
        }
        return raw;
    }

    private static byte[] CreateRandomQ5K(Random rng, int rows, int nbK, out float[] dequant)
    {
        int cols = nbK * 256;
        byte[] raw = new byte[rows * nbK * 176];
        dequant = new float[rows * cols];
        fixed (byte* pRaw = raw)
        fixed (float* pDeq = dequant)
        {
            for (int r = 0; r < rows; r++)
            {
                for (int b = 0; b < nbK; b++)
                {
                    int off = (r * nbK + b) * 176;
                    ushort db = BitConverter.HalfToUInt16Bits((Half)(0.01f + (float)rng.NextDouble() * 0.02f));
                    ushort mb = BitConverter.HalfToUInt16Bits((Half)(0.005f + (float)rng.NextDouble() * 0.01f));
                    raw[off] = (byte)(db & 0xFF); raw[off + 1] = (byte)(db >> 8);
                    raw[off + 2] = (byte)(mb & 0xFF); raw[off + 3] = (byte)(mb >> 8);
                    for (int i = 4; i < 176; i++) raw[off + i] = (byte)rng.Next(0, 256);
                }
                QuantKernels.DequantizeQ5_K((BlockQ5_K*)(pRaw + r * nbK * 176), pDeq + r * cols, cols);
            }
        }
        return raw;
    }

    private static byte[] CreateRandomQ4_0(Random rng, int rows, int nb32, out float[] dequant)
    {
        int cols = nb32 * 32;
        byte[] raw = new byte[rows * nb32 * 18];
        dequant = new float[rows * cols];
        fixed (byte* pRaw = raw)
        fixed (float* pDeq = dequant)
        {
            for (int r = 0; r < rows; r++)
            {
                for (int b = 0; b < nb32; b++)
                {
                    int off = (r * nb32 + b) * 18;
                    ushort db = BitConverter.HalfToUInt16Bits((Half)(0.02f + (float)rng.NextDouble() * 0.03f));
                    raw[off] = (byte)(db & 0xFF); raw[off + 1] = (byte)(db >> 8);
                    for (int i = 2; i < 18; i++) raw[off + i] = (byte)rng.Next(0, 256);
                }
                QuantKernels.DequantizeQ4_0((BlockQ4_0*)(pRaw + r * nb32 * 18), pDeq + r * cols, cols);
            }
        }
        return raw;
    }

    private static void BuildSyntheticQwen3Gguf(string path, GgufType matrixType, GgufType embdType)
    {
        // Dense qwen3 topology with qDim (512) != dim (256), QK-norm (headDim=64), 2 layers, tied Q6_K embeddings!
        const int dim = 256;
        const int ffnDim = 512;
        const int nHeads = 8;     // qDim = 8 * 64 = 512 != dim (256)
        const int nHeadsKv = 2;   // kvDim = 2 * 64 = 128
        const int headDim = 64;
        const int qDim = nHeads * headDim;
        const int kvDim = nHeadsKv * headDim;
        const int layers = 2;

        string[] vocab =
        [
            "<pad>", "<s>", "</s>", " ", "a", "b", "c", "d", "e", "g", "h", "l", "m", "p", "t",
            "al", "pha", "alpha", "be", "ta", "beta", "gam", "ma", "gamma", "del", "delta",
            " code", " cache", " fast", " metal", "uma", "token"
        ];
        int vocabSize = vocab.Length;
        var rng = new Random(20261222);

        byte[] MakeMatrix(GgufType t, int rows, int cols)
        {
            if (t == GgufType.Q4_K)
            {
                int nb = cols / 256;
                byte[] b = new byte[rows * nb * 144];
                for (int r = 0; r < rows; r++)
                {
                    for (int sb = 0; sb < nb; sb++)
                    {
                        int off = (r * nb + sb) * 144;
                        ushort d = BitConverter.HalfToUInt16Bits((Half)(0.008f + (float)rng.NextDouble() * 0.012f));
                        ushort m = BitConverter.HalfToUInt16Bits((Half)(0.003f + (float)rng.NextDouble() * 0.006f));
                        b[off] = (byte)(d & 0xFF); b[off + 1] = (byte)(d >> 8);
                        b[off + 2] = (byte)(m & 0xFF); b[off + 3] = (byte)(m >> 8);
                        for (int i = 4; i < 16; i++) b[off + i] = (byte)rng.Next(1, 32);
                        for (int i = 16; i < 144; i++) b[off + i] = (byte)rng.Next(0, 256);
                    }
                }
                return b;
            }
            if (t == GgufType.Q6_K)
            {
                return CreateRandomQ6K(rng, rows, cols / 256, out _);
            }
            if (t == GgufType.MXFP4)
            {
                int nb = cols / 32;
                byte[] b = new byte[rows * nb * 17];
                for (int i = 0; i < b.Length; i++) b[i] = (byte)(i % 127 + 1);
                return b;
            }
            throw new NotSupportedException(t.ToString());
        }

        byte[] MakeNormF32(int len)
        {
            float[] f = new float[len];
            for (int i = 0; i < len; i++) f[i] = 0.85f + (float)rng.NextDouble() * 0.3f;
            return MemoryMarshal.AsBytes(f.AsSpan()).ToArray();
        }

        var tensors = new List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)>
        {
            ("token_embd.weight", [(ulong)dim, (ulong)vocabSize], embdType, MakeMatrix(embdType, vocabSize, dim)),
            ("output_norm.weight", [(ulong)dim], GgufType.F32, MakeNormF32(dim))
        };

        for (int l = 0; l < layers; l++)
        {
            tensors.Add(($"blk.{l}.attn_norm.weight", [(ulong)dim], GgufType.F32, MakeNormF32(dim)));
            tensors.Add(($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], matrixType, MakeMatrix(matrixType, qDim, dim)));
            tensors.Add(($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], matrixType, MakeMatrix(matrixType, kvDim, dim)));
            tensors.Add(($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], matrixType, MakeMatrix(matrixType, kvDim, dim)));
            tensors.Add(($"blk.{l}.attn_q_norm.weight", [(ulong)headDim], GgufType.F32, MakeNormF32(headDim)));
            tensors.Add(($"blk.{l}.attn_k_norm.weight", [(ulong)headDim], GgufType.F32, MakeNormF32(headDim)));
            tensors.Add(($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], matrixType, MakeMatrix(matrixType, dim, qDim)));
            tensors.Add(($"blk.{l}.ffn_norm.weight", [(ulong)dim], GgufType.F32, MakeNormF32(dim)));
            tensors.Add(($"blk.{l}.ffn_gate.weight", [(ulong)dim, (ulong)ffnDim], matrixType, MakeMatrix(matrixType, ffnDim, dim)));
            tensors.Add(($"blk.{l}.ffn_up.weight", [(ulong)dim, (ulong)ffnDim], matrixType, MakeMatrix(matrixType, ffnDim, dim)));
            tensors.Add(($"blk.{l}.ffn_down.weight", [(ulong)ffnDim, (ulong)dim], matrixType, MakeMatrix(matrixType, dim, ffnDim)));
        }

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);

        static void WriteGgufStr(BinaryWriter w, string s)
        {
            byte[] utf8 = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)utf8.Length);
            w.Write(utf8);
        }

        var kvWrites = new List<Action<BinaryWriter>>
        {
            w => { WriteGgufStr(w, "general.architecture"); w.Write((uint)GgufValueType.String); WriteGgufStr(w, "qwen3"); },
            w => { WriteGgufStr(w, "general.alignment"); w.Write((uint)GgufValueType.Uint32); w.Write(32u); },
            w => { WriteGgufStr(w, "qwen3.block_count"); w.Write((uint)GgufValueType.Uint32); w.Write((uint)layers); },
            w => { WriteGgufStr(w, "qwen3.context_length"); w.Write((uint)GgufValueType.Uint32); w.Write(256u); },
            w => { WriteGgufStr(w, "qwen3.embedding_length"); w.Write((uint)GgufValueType.Uint32); w.Write((uint)dim); },
            w => { WriteGgufStr(w, "qwen3.feed_forward_length"); w.Write((uint)GgufValueType.Uint32); w.Write((uint)ffnDim); },
            w => { WriteGgufStr(w, "qwen3.attention.head_count"); w.Write((uint)GgufValueType.Uint32); w.Write((uint)nHeads); },
            w => { WriteGgufStr(w, "qwen3.attention.head_count_kv"); w.Write((uint)GgufValueType.Uint32); w.Write((uint)nHeadsKv); },
            w => { WriteGgufStr(w, "qwen3.attention.key_length"); w.Write((uint)GgufValueType.Uint32); w.Write((uint)headDim); },
            w => { WriteGgufStr(w, "qwen3.attention.value_length"); w.Write((uint)GgufValueType.Uint32); w.Write((uint)headDim); },
            w => { WriteGgufStr(w, "qwen3.rope.freq_base"); w.Write((uint)GgufValueType.Float32); w.Write(1000000.0f); },
            w => { WriteGgufStr(w, "qwen3.attention.layer_norm_rms_epsilon"); w.Write((uint)GgufValueType.Float32); w.Write(1e-6f); },
            w => { WriteGgufStr(w, "tokenizer.ggml.model"); w.Write((uint)GgufValueType.String); WriteGgufStr(w, "gpt2"); },
            w => { WriteGgufStr(w, "tokenizer.ggml.bos_token_id"); w.Write((uint)GgufValueType.Uint32); w.Write(1u); },
            w => { WriteGgufStr(w, "tokenizer.ggml.eos_token_id"); w.Write((uint)GgufValueType.Uint32); w.Write(2u); },
            w =>
            {
                WriteGgufStr(w, "tokenizer.ggml.tokens");
                w.Write((uint)GgufValueType.Array);
                w.Write((uint)GgufValueType.String);
                w.Write((ulong)vocab.Length);
                foreach (string tok in vocab) WriteGgufStr(w, tok);
            }
        };

        bw.Write(0x46554747u); // GGUF
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)kvWrites.Count);
        foreach (var writeKv in kvWrites) writeKv(bw);

        ulong runningOffset = 0;
        var offsets = new ulong[tensors.Count];
        for (int i = 0; i < tensors.Count; i++)
        {
            runningOffset = (runningOffset + 31ul) & ~31ul;
            offsets[i] = runningOffset;
            var t = tensors[i];
            WriteGgufStr(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            for (int d = 0; d < t.Dims.Length; d++) bw.Write(t.Dims[d]);
            bw.Write((uint)t.Type);
            bw.Write(offsets[i]);
            runningOffset += (ulong)t.Data.Length;
        }

        long dataBase = (fs.Position + 31L) & ~31L;
        while (fs.Position < dataBase) bw.Write((byte)0);

        for (int i = 0; i < tensors.Count; i++)
        {
            long targetPos = dataBase + (long)offsets[i];
            while (fs.Position < targetPos) bw.Write((byte)0);
            bw.Write(tensors[i].Data);
        }
    }

    private static void GetScaleMinK4(int idx, byte* sc, out byte d, out byte m)
    {
        if (idx < 4)
        {
            d = (byte)(sc[idx] & 63);
            m = (byte)(sc[idx + 4] & 63);
        }
        else
        {
            d = (byte)((sc[idx + 4] & 0x0F) | ((sc[idx - 4] >> 6) << 4));
            m = (byte)((sc[idx + 4] >> 4) | ((sc[idx] >> 6) << 4));
        }
    }

    private void AssertParity(string name, float[] expected, float[] actual, float maxAbsTol, double minCosSim, string? note = null)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxAbs = 0f;
        int worst = 0;
        double dot = 0, ne = 0, na = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i], a = actual[i];
            Assert.False(float.IsNaN(a) || float.IsInfinity(a), $"{name}: non-finite at [{i}] ({a})");
            float abs = MathF.Abs(a - e);
            if (abs > maxAbs) { maxAbs = abs; worst = i; }
            dot += (double)e * a;
            ne += (double)e * e;
            na += (double)a * a;
        }
        double denom = Math.Sqrt(ne) * Math.Sqrt(na);
        double cosSim = denom > 0 ? dot / denom : 1.0;
        output.WriteLine($"[PARITY] {name}: maxAbsErr={maxAbs:E3} (at [{worst}]: exp={expected[worst]:E4}, act={actual[worst]:E4}), cosSim={cosSim:F6}{(note != null ? $", {note}" : "")}");
        Assert.True(maxAbs <= maxAbsTol, $"{name}: maxAbsErr {maxAbs:E3} exceeded {maxAbsTol:E3}");
        Assert.True(cosSim >= minCosSim, $"{name}: cosSim {cosSim:F6} fell below {minCosSim:F6}");
    }

    private static float[] RandomFloats(Random rng, int len, float scale = 1f)
    {
        var arr = new float[len];
        for (int i = 0; i < len; i++) arr[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return arr;
    }

    private readonly struct DeviceLease(MetalContext ctx, IntPtr ptr) : IDisposable
    {
        public IntPtr Ptr { get; } = ptr;
        public void Dispose() => ctx.FreeDevice(Ptr);
    }

    private static DeviceLease Alloc(MetalContext ctx, int bytes) => new(ctx, ctx.AllocateDevice((nuint)bytes));

    private static DeviceLease AllocAndCopy(MetalContext ctx, ReadOnlySpan<float> data)
        => AllocAndCopyBytes(ctx, MemoryMarshal.AsBytes(data));

    private static DeviceLease AllocAndCopyBytes(MetalContext ctx, ReadOnlySpan<byte> data)
    {
        IntPtr p = ctx.AllocateDevice((nuint)data.Length);
        fixed (byte* src = data) ctx.CopyToDevice(p, (IntPtr)src, (nuint)data.Length);
        return new DeviceLease(ctx, p);
    }

    [Fact]
    public void MetalHardware_AsyncBatchAndFp16TensorCoreGemm_ParityAndSpeedup()
    {
        if (!MetalContext.IsSupported)
        {
            output.WriteLine("[SKIP] Apple Metal runtime not available on this host.");
            return;
        }

        const uint batchM = 128, rows = 256, cols = 256;
        var rng = new Random(2026);
        float[] xBatch = RandomFloats(rng, (int)(batchM * cols), 0.5f);
        float[] bias = RandomFloats(rng, (int)rows, 0.1f);
        float[] wF32 = RandomFloats(rng, (int)(rows * cols), 0.25f);
        ushort[] wBf16 = new ushort[wF32.Length];
        float[] wBf16Deq = new float[wF32.Length];
        for (int i = 0; i < wF32.Length; i++)
        {
            uint bits = BitConverter.SingleToUInt32Bits(wF32[i]);
            ushort bf = (ushort)(bits >> 16);
            wBf16[i] = bf;
            wBf16Deq[i] = BitConverter.UInt32BitsToSingle((uint)bf << 16);
        }
        byte[] wQ8 = CreateRandomQ8_0(rng, (int)rows, (int)(cols / 32), out float[] wQ8Deq);
        byte[] wQ4K = CreateRandomQ4K(rng, (int)rows, (int)(cols / 256), out float[] wQ4KDeq);

        using var ctx = new MetalContext(0);
        using var kernels = new MetalInferenceKernels(ctx);

        var sXB = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(xBatch.AsSpan()));
        var sBias = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(bias.AsSpan()));
        var sWF32 = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(wF32.AsSpan()));
        var sWBf16 = AllocSliceAndCopy(ctx, MemoryMarshal.AsBytes(wBf16.AsSpan()));
        var sWQ8 = AllocSliceAndCopy(ctx, wQ8);
        var sWQ4K = AllocSliceAndCopy(ctx, wQ4K);
        var sYFp32 = ctx.AllocateSlice(batchM * rows * sizeof(float));
        var sYTc = ctx.AllocateSlice(batchM * rows * sizeof(float));
        try
        {
            (string Name, GgufType Type, MetalBufferSlice W, float[] WDeq)[] cases =
            [
                ("f32", GgufType.F32, sWF32, wF32),
                ("bf16", GgufType.BF16, sWBf16, wBf16Deq),
                ("q8_0", GgufType.Q8_0, sWQ8, wQ8Deq),
                ("q4_k", GgufType.Q4_K, sWQ4K, wQ4KDeq)
            ];

            float[] yTc = new float[batchM * rows];
            foreach (var c in cases)
            {
                ctx.BeginBatch();
                kernels.LinearGemm(c.Type, c.W, sXB, sBias, sYTc, batchM, rows, cols, hasBias: true, useFp16TensorCore: true);
                IntPtr cb = ctx.EndBatchAsync();
                ctx.WaitAndReleaseBatch(cb);

                CopyBack(ctx, sYTc.ContentsPtr, yTc);
                float[] expected = CpuGemmNt(c.WDeq, xBatch, bias, null, (int)batchM, (int)rows, (int)cols, scale: 1.0f);
                AssertParity($"f16tc_gemm_{c.Name}", expected, yTc, maxAbsTol: 5e-2f, minCosSim: 0.9995);
            }

            // Measure throughput: 64x64x32 FP16 Tensor Core vs 32x32 FP32 on Q4_K (512x512? use 256x256x128 repeated 16x)
            var swFp32 = System.Diagnostics.Stopwatch.StartNew();
            ctx.BeginBatch();
            for (int i = 0; i < 16; i++)
                kernels.LinearGemm(GgufType.Q4_K, sWQ4K, sXB, sBias, sYFp32, batchM, rows, cols, hasBias: true, useFp16TensorCore: false);
            ctx.EndBatchAndWait();
            swFp32.Stop();

            var swTc = System.Diagnostics.Stopwatch.StartNew();
            ctx.BeginBatch();
            for (int i = 0; i < 16; i++)
                kernels.LinearGemm(GgufType.Q4_K, sWQ4K, sXB, sBias, sYTc, batchM, rows, cols, hasBias: true, useFp16TensorCore: true);
            IntPtr cbBench = ctx.EndBatchAsync();
            ctx.WaitAndReleaseBatch(cbBench);
            swTc.Stop();

            output.WriteLine($"[BENCH] Q4_K GEMM 128x256x256 x16: fp32_32x32={swFp32.Elapsed.TotalMilliseconds:F2} ms, f16tc_64x64={swTc.Elapsed.TotalMilliseconds:F2} ms ({swFp32.Elapsed.TotalMilliseconds / Math.Max(0.01, swTc.Elapsed.TotalMilliseconds):F2}x)");
        }
        finally
        {
            ctx.FreeDevice(sXB.ContentsPtr);
            ctx.FreeDevice(sBias.ContentsPtr);
            ctx.FreeDevice(sWF32.ContentsPtr);
            ctx.FreeDevice(sWBf16.ContentsPtr);
            ctx.FreeDevice(sWQ8.ContentsPtr);
            ctx.FreeDevice(sWQ4K.ContentsPtr);
            ctx.FreeDevice(sYFp32.ContentsPtr);
            ctx.FreeDevice(sYTc.ContentsPtr);
        }
    }

    private static byte[] CreateRandomQ8_0(Random rng, int rows, int nb32, out float[] dequant)
    {
        int cols = nb32 * 32;
        byte[] data = new byte[rows * nb32 * 34];
        dequant = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < nb32; b++)
            {
                int off = (r * nb32 + b) * 34;
                Half dHalf = (Half)(0.01f + (float)rng.NextDouble() * 0.03f);
                float d = (float)dHalf;
                ushort db = BitConverter.HalfToUInt16Bits(dHalf);
                data[off] = (byte)(db & 0xFF);
                data[off + 1] = (byte)(db >> 8);
                for (int i = 0; i < 32; i++)
                {
                    sbyte qv = (sbyte)rng.Next(-127, 128);
                    data[off + 2 + i] = unchecked((byte)qv);
                    dequant[r * cols + b * 32 + i] = d * qv;
                }
            }
        }
        return data;
    }

    private static byte[] CreateRandomQ4K(Random rng, int rows, int nbK, out float[] dequant)
    {
        int cols = nbK * 256;
        byte[] data = new byte[rows * nbK * 144];
        dequant = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < nbK; b++)
            {
                int off = (r * nbK + b) * 144;
                Half dHalf = (Half)(0.005f + (float)rng.NextDouble() * 0.01f);
                Half mHalf = (Half)(0.002f + (float)rng.NextDouble() * 0.008f);
                ushort db = BitConverter.HalfToUInt16Bits(dHalf);
                ushort mb = BitConverter.HalfToUInt16Bits(mHalf);
                data[off] = (byte)(db & 0xFF); data[off + 1] = (byte)(db >> 8);
                data[off + 2] = (byte)(mb & 0xFF); data[off + 3] = (byte)(mb >> 8);
                for (int i = 0; i < 12; i++) data[off + 4 + i] = (byte)rng.Next(0, 64);
                for (int i = 0; i < 128; i++) data[off + 16 + i] = (byte)rng.Next(0, 256);

                float d = (float)dHalf, dmin = (float)mHalf;
                fixed (byte* pBlk = &data[off])
                {
                    byte* sc = pBlk + 4;
                    byte* qs = pBlk + 16;
                    int isIdx = 0;
                    for (int j = 0; j < 256; j += 64)
                    {
                        GetScaleMinK4(isIdx, sc, out byte sc0, out byte m0);
                        GetScaleMinK4(isIdx + 1, sc, out byte sc1, out byte m1);
                        float d1 = d * sc0, min1 = dmin * m0;
                        float d2 = d * sc1, min2 = dmin * m1;
                        for (int l = 0; l < 32; l++)
                        {
                            byte qb = qs[(j >> 1) + l];
                            dequant[r * cols + b * 256 + j + l] = d1 * (qb & 0x0F) - min1;
                            dequant[r * cols + b * 256 + j + 32 + l] = d2 * (qb >> 4) - min2;
                        }
                        isIdx += 2;
                    }
                }
            }
        }
        return data;
    }

    private static void CopyBack(MetalContext ctx, IntPtr devPtr, Span<float> dst)
    {
        var bytes = MemoryMarshal.AsBytes(dst);
        fixed (byte* p = bytes) ctx.CopyToHost((IntPtr)p, devPtr, (nuint)bytes.Length);
    }
}
