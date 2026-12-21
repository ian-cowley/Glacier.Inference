// <copyright file="MetalInferenceBackendTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Tests;

using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Glacier.Inference.Gpu;
using Glacier.Inference.Hardware;
using Glacier.Inference.Quant;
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

    private static void CopyBack(MetalContext ctx, IntPtr devPtr, Span<float> dst)
    {
        var bytes = MemoryMarshal.AsBytes(dst);
        fixed (byte* p = bytes) ctx.CopyToHost((IntPtr)p, devPtr, (nuint)bytes.Length);
    }
}
