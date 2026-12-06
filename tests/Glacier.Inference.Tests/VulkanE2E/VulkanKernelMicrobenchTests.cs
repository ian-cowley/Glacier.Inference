namespace Glacier.Inference.Tests.VulkanE2E;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Glacier.Inference.Gpu;
using Xunit;
using Xunit.Abstractions;

[Trait("Hardware", "Gpu")]
public unsafe class VulkanKernelMicrobenchTests
{
    private readonly ITestOutputHelper _out;

    public VulkanKernelMicrobenchTests(ITestOutputHelper output) => _out = output;

    [Fact]
    public void BenchmarkBaselineMicrokernels_NativeDevices()
    {
        if (!VulkanContext.IsSupported)
        {
            _out.WriteLine("Vulkan not supported.");
            return;
        }

        var nativeDevices = VulkanContext.EnumerateDevices()
            .FindAll(d => !d.Name.StartsWith("Microsoft Direct3D12", StringComparison.OrdinalIgnoreCase));
        Assert.NotEmpty(nativeDevices);

        foreach (var dev in nativeDevices)
        {
            using var ctx = new VulkanContext(dev.Index);
            using var vk = new VulkanCompute(ctx);
            _out.WriteLine($"=== Microbench VK[{dev.Index}] {ctx.DeviceName} (Sg={ctx.SubgroupSize}, IntDot={ctx.SupportsIntegerDotProduct}, ReqSg32={ctx.SupportsRequiredSubgroupSize32}, MegaArena={vk.UsesMegaArena}, SgArith={ctx.SupportsSubgroupArithmetic}) ===");

            BenchAllocStorm(vk);
            BenchQsaSparseDecode(vk, ctx);
            BenchPrismHadamard(vk);
            if (ctx.SupportsIntegerDotProduct && ctx.SupportsRequiredSubgroupSize32)
            {
                BenchDp4aGemm(vk);
                BenchMoeGateUpSwiglu(vk);
            }
        }
    }

    private void BenchAllocStorm(VulkanCompute vk)
    {
        // Warmup 1 alloc
        _ = vk.AllocDeviceOnly(65536);

        var sw = Stopwatch.StartNew();
        for (int i = 0; i < 300; i++)
        {
            long size = (1 + (i & 31)) * 16384L; // 16 KiB .. 512 KiB
            _ = vk.AllocDeviceOnly(size);
        }
        sw.Stop();
        _out.WriteLine($"  AllocStorm (300x 16-512KiB): {sw.Elapsed.TotalMilliseconds:F2} ms");
    }

    private void BenchQsaSparseDecode(VulkanCompute vk, VulkanContext ctx)
    {
        const int nH = 16, nKv = 2, headDim = 256, maxSeq = 4096, selCount = 2048;
        var kQsa = vk.LoadEmbedded("qsa_sparse_decode", 6, 20, 1u << 5);
        var bufQ = vk.Alloc((long)nH * headDim * 4);
        var bufGate = vk.Alloc((long)nH * headDim * 4);
        var bufK = vk.AllocDeviceOnly((long)nKv * maxSeq * headDim * 4);
        var bufV = vk.AllocDeviceOnly((long)nKv * maxSeq * headDim * 4);
        var bufSel = vk.Alloc((long)selCount * 4);
        var bufOutRef = vk.AllocDeviceOnly((long)nH * headDim * 4);
        var bufOutFlash = vk.AllocDeviceOnly((long)nH * headDim * 4);

        uint[] sel = new uint[selCount];
        for (int i = 0; i < selCount; i++) sel[i] = (uint)(i * 2);
        fixed (uint* ps = sel) bufSel.UploadFrom(ps, selCount * 4L);

        float[] qInit = new float[nH * headDim];
        float[] gInit = new float[nH * headDim];
        for (int i = 0; i < qInit.Length; i++)
        {
            qInit[i] = 0.25f * MathF.Sin(i * 0.13f);
            gInit[i] = 0.50f * MathF.Cos(i * 0.07f);
        }
        fixed (float* pq = qInit) bufQ.UploadFrom(pq, qInit.Length * 4L);
        fixed (float* pg = gInit) bufGate.UploadFrom(pg, gInit.Length * 4L);

        float[] kvInit = new float[nKv * maxSeq * headDim];
        for (int i = 0; i < kvInit.Length; i++)
            kvInit[i] = 0.2f * MathF.Sin((i % 997) * 0.031f);
        fixed (float* pkv = kvInit)
        {
            bufK.UploadFrom(pkv, kvInit.Length * 4L);
            for (int i = 0; i < kvInit.Length; i++) kvInit[i] *= 0.8f;
            bufV.UploadFrom(pkv, kvInit.Length * 4L);
        }

        IntPtr setRef = vk.MakeSet(kQsa, bufQ, bufGate, bufK, bufV, bufSel, bufOutRef);
        uint[] push = { (uint)selCount, (uint)nH, (uint)nKv, (uint)maxSeq, VulkanCompute.F(1.0f / MathF.Sqrt(headDim)) };

        // Warmup
        vk.Begin();
        vk.Dispatch(kQsa, setRef, push, nH);
        vk.SubmitAndWait();

        const int iters = 50;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            vk.Begin();
            vk.Dispatch(kQsa, setRef, push, nH);
            vk.SubmitAndWait();
        }
        sw.Stop();
        _out.WriteLine($"  qsa_sparse_decode (nH=16, sel=2048, hd=256): {sw.Elapsed.TotalMilliseconds / iters:F3} ms/dispatch");

        if (ctx.SupportsSubgroupArithmetic && (ctx.SubgroupSize == 32 || ctx.SupportsRequiredSubgroupSize32))
        {
            uint reqSg = ctx.SubgroupSize != 32 ? 32u : 0u;
            var kFlash = vk.LoadEmbedded("qsa_flash_attn", 6, 20, 1u << 5, reqSg);
            IntPtr setFlash = vk.MakeSet(kFlash, bufQ, bufGate, bufK, bufV, bufSel, bufOutFlash);
            vk.Begin();
            vk.Dispatch(kFlash, setFlash, push, nH);
            vk.SubmitAndWait();

            float[] refOut = new float[nH * headDim];
            float[] flashOut = new float[nH * headDim];
            fixed (float* pr = refOut) bufOutRef.DownloadTo(pr, refOut.Length * 4L);
            fixed (float* pf = flashOut) bufOutFlash.DownloadTo(pf, flashOut.Length * 4L);
            float maxDiff = 0f;
            for (int i = 0; i < refOut.Length; i++)
            {
                float d = MathF.Abs(refOut[i] - flashOut[i]);
                if (d > maxDiff) maxDiff = d;
            }
            Assert.True(maxDiff < 1e-4f, $"qsa_flash_attn parity maxDiff={maxDiff}");

            var swFlash = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                vk.Begin();
                vk.Dispatch(kFlash, setFlash, push, nH);
                vk.SubmitAndWait();
            }
            swFlash.Stop();
            _out.WriteLine($"  qsa_flash_attn    (nH=16, sel=2048, hd=256): {swFlash.Elapsed.TotalMilliseconds / iters:F3} ms/dispatch (maxDiff={maxDiff:E2})");

            // Also verify FP16-KV variant parity and latency
            var kQsaF16 = vk.LoadEmbedded("qsa_sparse_decode_f16", 6, 20, 1u << 5);
            var kFlashF16 = vk.LoadEmbedded("qsa_flash_attn_f16", 6, 20, 1u << 5, reqSg);
            var bufKF16 = vk.AllocDeviceOnly((long)nKv * maxSeq * headDim * 2);
            var bufVF16 = vk.AllocDeviceOnly((long)nKv * maxSeq * headDim * 2);
            ushort[] kvF16 = new ushort[nKv * maxSeq * headDim];
            for (int i = 0; i < kvF16.Length; i++)
                kvF16[i] = BitConverter.HalfToUInt16Bits((Half)(0.2f * MathF.Sin((i % 997) * 0.031f)));
            fixed (ushort* pkv16 = kvF16)
            {
                bufKF16.UploadFrom(pkv16, kvF16.Length * 2L);
                for (int i = 0; i < kvF16.Length; i++)
                    kvF16[i] = BitConverter.HalfToUInt16Bits((Half)(0.16f * MathF.Sin((i % 997) * 0.031f)));
                bufVF16.UploadFrom(pkv16, kvF16.Length * 2L);
            }
            IntPtr setRefF16 = vk.MakeSet(kQsaF16, bufQ, bufGate, bufKF16, bufVF16, bufSel, bufOutRef);
            IntPtr setFlashF16 = vk.MakeSet(kFlashF16, bufQ, bufGate, bufKF16, bufVF16, bufSel, bufOutFlash);
            vk.Begin(); vk.Dispatch(kQsaF16, setRefF16, push, nH); vk.SubmitAndWait();
            vk.Begin(); vk.Dispatch(kFlashF16, setFlashF16, push, nH); vk.SubmitAndWait();
            fixed (float* pr = refOut) bufOutRef.DownloadTo(pr, refOut.Length * 4L);
            fixed (float* pf = flashOut) bufOutFlash.DownloadTo(pf, flashOut.Length * 4L);
            float maxDiffF16 = 0f;
            for (int i = 0; i < refOut.Length; i++)
            {
                float d = MathF.Abs(refOut[i] - flashOut[i]);
                if (d > maxDiffF16) maxDiffF16 = d;
            }
            Assert.True(maxDiffF16 < 1e-4f, $"qsa_flash_attn_f16 parity maxDiff={maxDiffF16}");

            var swRef16 = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++) { vk.Begin(); vk.Dispatch(kQsaF16, setRefF16, push, nH); vk.SubmitAndWait(); }
            swRef16.Stop();
            var swFlash16 = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++) { vk.Begin(); vk.Dispatch(kFlashF16, setFlashF16, push, nH); vk.SubmitAndWait(); }
            swFlash16.Stop();
            _out.WriteLine($"  qsa_sparse_f16    (nH=16, sel=2048, hd=256): {swRef16.Elapsed.TotalMilliseconds / iters:F3} ms/dispatch");
            _out.WriteLine($"  qsa_flash_f16     (nH=16, sel=2048, hd=256): {swFlash16.Elapsed.TotalMilliseconds / iters:F3} ms/dispatch (maxDiff={maxDiffF16:E2})");
        }
    }

    private void BenchPrismHadamard(VulkanCompute vk)
    {
        var kPrism = vk.LoadEmbedded("prism_hadamard_fwd", 3, 28, 1u << 2);
        foreach (int blockSize in new[] { 512, 2048 })
        {
            foreach (int rows in new[] { 1, 32 })
            {
                const int kCols = 2048;
                var bx = vk.Alloc((long)rows * kCols * 4);
                var bs = vk.Alloc((long)kCols * 4);
                var by = vk.AllocDeviceOnly((long)rows * kCols * 4);
                float[] ones = new float[kCols];
                Array.Fill(ones, 1.0f);
                fixed (float* po = ones) bs.UploadFrom(po, ones.Length * 4L);
                bx.Zero();

                IntPtr set = vk.MakeSet(kPrism, bx, bs, by);
                uint[] push = { (uint)kCols, (uint)blockSize, 1u, 0u, 0u, 0u, (uint)rows };
                uint gx = (uint)(rows * (kCols / blockSize));

                vk.Begin();
                vk.Dispatch(kPrism, set, push, gx);
                vk.SubmitAndWait();

                const int iters = 50;
                var sw = Stopwatch.StartNew();
                for (int i = 0; i < iters; i++)
                {
                    vk.Begin();
                    vk.Dispatch(kPrism, set, push, gx);
                    vk.SubmitAndWait();
                }
                sw.Stop();
                _out.WriteLine($"  prism_hadamard_fwd (K=2048, blk={blockSize}, rows={rows}): {sw.Elapsed.TotalMilliseconds / iters:F3} ms/dispatch");
            }
        }
    }

    private void BenchDp4aGemm(VulkanCompute vk)
    {
        const int K = 2048, N = 2048, B = 32;
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, (1u << 1) | (1u << 2));
        var kGemm = vk.LoadEmbedded("qmatmat_dp4a_64x128_q0", 4, 12, 1u << 3, requiredSubgroupSize: 32);

        long wBytes = (long)N * (K / 256) * 144L;
        var bufW = vk.AllocDeviceOnly(wBytes);
        var bufX = vk.AllocDeviceOnly((long)B * K * 4);
        var bufXQ = vk.AllocDeviceOnly((long)B * K);
        var bufXDS = vk.AllocDeviceOnly((long)B * (K / 32) * 8L);
        var bufY = vk.AllocDeviceOnly((long)B * N * 4);
        bufW.Zero(); bufX.Zero();

        IntPtr qSet = vk.MakeSet(kQuant, bufX, bufXQ, bufXDS);
        IntPtr mSet = vk.MakeSet(kGemm, bufW, bufXQ, bufXDS, bufY);
        uint[] qPush = { (uint)K, (uint)B };
        uint[] mPush = { (uint)K, (uint)N, (uint)B };

        vk.Begin();
        vk.Dispatch(kQuant, qSet, qPush, (uint)((K / 32) * B + 3) / 4);
        vk.Dispatch(kGemm, mSet, mPush, (uint)((B + 63) / 64), (uint)((N + 127) / 128));
        vk.SubmitAndWait();

        const int iters = 30;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            vk.Begin();
            vk.Dispatch(kQuant, qSet, qPush, (uint)((K / 32) * B + 3) / 4);
            vk.Dispatch(kGemm, mSet, mPush, (uint)((B + 63) / 64), (uint)((N + 127) / 128));
            vk.SubmitAndWait();
        }
        sw.Stop();
        _out.WriteLine($"  qmatmat_dp4a_64x128_q0 (B=32, K=2048, N=2048): {sw.Elapsed.TotalMilliseconds / iters:F3} ms/dispatch");
    }

    private void BenchMoeGateUpSwiglu(VulkanCompute vk)
    {
        const int K = 2048, N = 1024, E = 8, topK = 4;
        var kMoe = vk.LoadEmbedded("qmatvec_moe_q8_gate_up_swiglu_q0", 6, 12, 1u << 4);
        long sliceBytes = (long)N * (K / 256) * 144L;
        var bufWg = vk.AllocDeviceOnly((long)E * sliceBytes);
        var bufWu = vk.AllocDeviceOnly((long)E * sliceBytes);
        var bufXQ = vk.AllocDeviceOnly(K);
        var bufXDS = vk.AllocDeviceOnly((K / 32) * 8L);
        var bufY = vk.AllocDeviceOnly((long)topK * N * 4);
        var bufIdx = vk.Alloc(topK * 4L);
        bufWg.Zero(); bufWu.Zero(); bufXQ.Zero(); bufXDS.Zero();
        uint[] idx = { 0, 1, 2, 3 };
        fixed (uint* pi = idx) bufIdx.UploadFrom(pi, 16);

        IntPtr set = vk.MakeSet(kMoe, bufWg, bufWu, bufXQ, bufXDS, bufY, bufIdx);
        uint[] push = { (uint)K, (uint)N, (uint)sliceBytes };

        vk.Begin();
        vk.Dispatch(kMoe, set, push, (uint)((N + 3) / 4), (uint)topK);
        vk.SubmitAndWait();

        const int iters = 50;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            vk.Begin();
            vk.Dispatch(kMoe, set, push, (uint)((N + 3) / 4), (uint)topK);
            vk.SubmitAndWait();
        }
        sw.Stop();
        _out.WriteLine($"  qmatvec_moe_q8_gate_up_swiglu_q0 (K=2048, N=1024, topK=4): {sw.Elapsed.TotalMilliseconds / iters:F3} ms/dispatch");
    }
}
