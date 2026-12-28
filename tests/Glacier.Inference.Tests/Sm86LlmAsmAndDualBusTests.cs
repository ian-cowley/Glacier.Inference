namespace Glacier.Inference.Tests;

using System;
using System.Threading;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Quant;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Unit and hardware-gated CUDA parity tests for the SM86/SM89 llm.asm kernel upgrades
/// and Dual-Bus MoE overlap infrastructure:
/// 1. Single-pass LDG.E.128/STG.E.128 V-major GDN recurrence (decode, batch, batch-snap).
/// 2. Zero-I2F Magic-Float + float4 xDS + branchless s_x8 + 2-stage ping-pong Q4_K DP4A GEMV/SwiGLU/MoE.
/// 3. Multi-CTA warp-parallel VOTE+POPC MoE Top-K router + finalizer (exact tie-break, NaN/Inf, MoDES).
/// 4. Dual-Bus 8T pinned physical-core CPU MoE pool + WDDM cuStreamQuery flush.
/// </summary>
[Collection("SequentialGpu")]
public sealed unsafe class Sm86LlmAsmAndDualBusTests
{
    private readonly ITestOutputHelper _output;

    public Sm86LlmAsmAndDualBusTests(ITestOutputHelper output) => _output = output;

    // =========================================================================
    // 1. Pure-CPU Dual-Bus 8T Pool Policy, Correctness & MoE Parity
    // =========================================================================

    [Fact]
    public void DualBusCpuMoePool_OptimalThreadCount_CapsAt8OnHighCoreHosts()
    {
        string? prev = Environment.GetEnvironmentVariable("GLACIER_DUALBUS_CPU_THREADS");
        try
        {
            Environment.SetEnvironmentVariable("GLACIER_DUALBUS_CPU_THREADS", null);

            // Ryzen AI 9 HX 370 (12C / 24T): must cap at 8T to avoid the 12T -46% DDR5 cliff
            Assert.Equal(8, DualBusCpuMoePool.ResolveOptimalThreadCount(24));
            // 16C / 32T desktop: also capped at 8T default for Dual-Bus overlap
            Assert.Equal(8, DualBusCpuMoePool.ResolveOptimalThreadCount(32));
            // 8C / 16T: 8 physical cores -> 8T
            Assert.Equal(8, DualBusCpuMoePool.ResolveOptimalThreadCount(16));
            // 6C / 12T: 6 physical cores -> 6T
            Assert.Equal(6, DualBusCpuMoePool.ResolveOptimalThreadCount(12));
            // 4C / 8T: 4T
            Assert.Equal(4, DualBusCpuMoePool.ResolveOptimalThreadCount(8));
            // 4C / 4T: 4T
            Assert.Equal(4, DualBusCpuMoePool.ResolveOptimalThreadCount(4));
            // Single core
            Assert.Equal(1, DualBusCpuMoePool.ResolveOptimalThreadCount(1));

            // Explicit override always honored (clamped to logicalProcessors)
            Assert.Equal(6, DualBusCpuMoePool.ResolveOptimalThreadCount(24, explicitOverride: 6));
            Assert.Equal(12, DualBusCpuMoePool.ResolveOptimalThreadCount(12, explicitOverride: 16));
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_DUALBUS_CPU_THREADS", prev);
        }
    }

    private struct CountRangeCtx
    {
        public int* Counts;
    }

    private static void CountRangeWorker(int start, int end, nint ctxPtr)
    {
        var c = *(CountRangeCtx*)ctxPtr;
        for (int i = start; i < end; i++)
        {
            Interlocked.Increment(ref c.Counts[i]);
        }
    }

    [Fact]
    public void DualBusCpuMoePool_ParallelFor_CoversEveryItemExactlyOnce()
    {
        const int N = 4099;
        int[] counts = new int[N];
        fixed (int* pCounts = counts)
        {
            var ctx = new CountRangeCtx { Counts = pCounts };
            DualBusCpuMoePool.ParallelFor(N, &CountRangeWorker, (nint)(&ctx), minItemsPerWorker: 16);
        }

        for (int i = 0; i < N; i++)
        {
            Assert.Equal(1, counts[i]);
        }

        // Also verify maxWorkers=4 cap
        Array.Clear(counts);
        fixed (int* pCounts = counts)
        {
            var ctx = new CountRangeCtx { Counts = pCounts };
            DualBusCpuMoePool.ParallelFor(N, &CountRangeWorker, (nint)(&ctx), minItemsPerWorker: 16, maxWorkers: 4);
        }

        for (int i = 0; i < N; i++)
        {
            Assert.Equal(1, counts[i]);
        }
    }

    [Theory]
    [InlineData(GgufType.Q4_K, false)]
    [InlineData(GgufType.Q4_0, false)]
    [InlineData(GgufType.Q4_K, true)]
    [InlineData(GgufType.Q4_0, true)]
    public void DualBusCpuMoePool_ExecuteMoeExpertsCpuSingle_MatchesBaselinePool(GgufType qType, bool isGptOss)
    {
        const int dim = 256;
        const int expFfn = 256;
        const int numExperts = 8;
        const int topK = 3;

        var rng = new Random(4242 + (int)qType + (isGptOss ? 100 : 0));
        int blkBytes = qType == GgufType.Q4_K ? 144 : 18;
        int blkElems = qType == GgufType.Q4_K ? 256 : 32;
        int[] halfOffs = qType == GgufType.Q4_K ? [0, 2] : [0];

        byte[] wGate = MakeQuantBlocks(rng, numExperts * expFfn * (dim / blkElems), blkBytes, 0.01, halfOffs);
        byte[] wUp = MakeQuantBlocks(rng, numExperts * expFfn * (dim / blkElems), blkBytes, 0.01, halfOffs);
        byte[] wDown = MakeQuantBlocks(rng, numExperts * dim * (expFfn / blkElems), blkBytes, 0.01, halfOffs);

        float[] normX = MakeFloats(rng, dim, 0.5f);
        float[] normXSums = new float[dim / 32];
        float[] outBase = new float[dim];
        float[] outDual = new float[dim];
        int[] selIdx = [1, 4, 7];
        float[] selW = [0.52f, 0.31f, 0.17f];

        fixed (byte* pG = wGate, pU = wUp, pD = wDown)
        fixed (float* pX = normX, pXS = normXSums, pOB = outBase, pOD = outDual, pW = selW)
        fixed (int* pIdx = selIdx)
        {
            QuantKernels.ExecuteMoeExpertsCpuSingle(
                qType, pG, null, qType, pU, null, qType, pD, null,
                pX, pXS, pOB, pIdx, pW, topK, dim, expFfn, isGptOss: isGptOss,
                useDualBusPool: false);

            QuantKernels.ExecuteMoeExpertsCpuSingle(
                qType, pG, null, qType, pU, null, qType, pD, null,
                pX, pXS, pOD, pIdx, pW, topK, dim, expFfn, isGptOss: isGptOss,
                useDualBusPool: true);
        }

        AssertParity($"DualBus CPU MoE ({qType}, gptOss={isGptOss})", outBase, outDual, minCosSim: 0.999999, maxAbsTol: 1e-5);
    }

    [Fact]
    public void DualBusCpuMoePool_PhysicalCoreDiscovery_ReturnsUniqueValidCores()
    {
        int[] lps = DualBusCpuMoePool.GetOrderedPhysicalCoreLogicalProcessors();
        Assert.NotEmpty(lps);
        var seen = new System.Collections.Generic.HashSet<int>();
        foreach (int lp in lps)
        {
            Assert.InRange(lp, 0, Math.Min(63, Environment.ProcessorCount - 1));
            Assert.True(seen.Add(lp), $"Duplicate physical-core LP {lp} returned (SMT collision).");
        }
        Assert.Equal(lps[0], DualBusCpuMoePool.GetPinnedLogicalProcessorForSlot(0));
        _output.WriteLine($"Discovered physical cores ({lps.Length}): [{string.Join(",", lps)}], WorkerCount={DualBusCpuMoePool.WorkerCount}");
    }

    [Fact]
    public void VecDot4RowsQ4_0_Q8_MatchesScalarReferenceWithSimdF16Scales()
    {
        const int dim = 512;
        var rng = new Random(7788);
        int nBlk = dim / 32;
        byte[] w = MakeQuantBlocks(rng, 4 * nBlk, 18, 0.02, [0]);
        float[] x = MakeFloats(rng, dim, 0.7f);
        var qx = new BlockQ8Act64[dim / 64];
        float[] y4 = new float[4];
        float[] yRef = new float[4];

        fixed (byte* pW = w)
        fixed (float* pX = x)
        fixed (BlockQ8Act64* pQx = qx)
        {
            QuantKernels.QuantizeQ8Act64(pX, pQx, dim);
            var r0 = (BlockQ4_0*)(pW + 0L * nBlk * 18);
            var r1 = (BlockQ4_0*)(pW + 1L * nBlk * 18);
            var r2 = (BlockQ4_0*)(pW + 2L * nBlk * 18);
            var r3 = (BlockQ4_0*)(pW + 3L * nBlk * 18);
            QuantKernels.VecDot4RowsQ4_0_Q8(r0, r1, r2, r3, pQx, dim, out y4[0], out y4[1], out y4[2], out y4[3]);
            yRef[0] = QuantKernels.VecDotQ4_0_Q8(r0, pQx, dim);
            yRef[1] = QuantKernels.VecDotQ4_0_Q8(r1, pQx, dim);
            yRef[2] = QuantKernels.VecDotQ4_0_Q8(r2, pQx, dim);
            yRef[3] = QuantKernels.VecDotQ4_0_Q8(r3, pQx, dim);
        }

        AssertParity("VecDot4RowsQ4_0_Q8 vs VecDotQ4_0_Q8", yRef, y4, minCosSim: 0.9999999, maxAbsTol: 1e-5);
    }

    [Fact]
    public void TieredRunnerOptions_DualBusCpuThreads_DefaultsNullAndAcceptsOverride()
    {
        var opts = new TieredRunnerOptions();
        Assert.Null(opts.DualBusCpuThreads);
        opts.DualBusCpuThreads = 8;
        Assert.Equal(8, opts.DualBusCpuThreads);
    }

    // =========================================================================
    // 2. Hardware-Gated CUDA Kernel Parity: V-Major GDN (Single, Batch, Snap)
    // =========================================================================

    [Fact]
    public void Cuda_GdnVMajor_SingleBatchAndSnap_MatchKMajorBitNearlyExact()
    {
        if (!GpuContext.IsSupported) return;

        using var gpu = new GpuContext(0);
        byte[] cubin = KernelCompiler.GetOrCompileKernels(gpu.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");

        const int nK = 16;
        const int nV = 32;
        const int rows = 5;
        const int stateElems = nV * 128 * 128;
        const int qkvStride = (2 * nK + nV) * 128;
        const int yStride = nV * 128;

        var rng = new Random(9001);
        float[] initStateK = MakeFloats(rng, stateElems, 0.25f);
        float[] initStateV = TransposeGdnKToV(initStateK, nV);
        float[] qkvBatch = MakeFloats(rng, rows * qkvStride, 0.2f);
        float[] alphaBatch = MakeFloats(rng, rows * nV, 1.5f);
        float[] betaBatch = MakeFloats(rng, rows * nV, 1.5f);
        float[] dtBias = MakeFloats(rng, nV, 0.5f);
        float[] aW = new float[nV];
        for (int h = 0; h < nV; h++) aW[h] = -0.05f - 0.15f * (float)rng.NextDouble();

        IntPtr dQkv = IntPtr.Zero, dAlpha = IntPtr.Zero, dBeta = IntPtr.Zero, dDt = IntPtr.Zero, dAw = IntPtr.Zero;
        IntPtr dStK = IntPtr.Zero, dStV = IntPtr.Zero, dStVSeq = IntPtr.Zero;
        IntPtr dYK = IntPtr.Zero, dYV = IntPtr.Zero, dYVSeq = IntPtr.Zero;
        IntPtr[] dSnaps = new IntPtr[rows];

        try
        {
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRecK, module, "q35_gdn_rec"), "get(q35_gdn_rec)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRecV, module, "q35_gdn_rec_vmajor"), "get(q35_gdn_rec_vmajor)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRecBK, module, "q35_gdn_rec_batch"), "get(q35_gdn_rec_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRecBV, module, "q35_gdn_rec_batch_vmajor"), "get(q35_gdn_rec_batch_vmajor)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRecBSnapV, module, "q35_gdn_rec_batch_snap_vmajor"), "get(q35_gdn_rec_batch_snap_vmajor)");

            dQkv = gpu.AllocateDevice((nuint)(qkvBatch.Length * sizeof(float)));
            dAlpha = gpu.AllocateDevice((nuint)(alphaBatch.Length * sizeof(float)));
            dBeta = gpu.AllocateDevice((nuint)(betaBatch.Length * sizeof(float)));
            dDt = gpu.AllocateDevice((nuint)(nV * sizeof(float)));
            dAw = gpu.AllocateDevice((nuint)(nV * sizeof(float)));
            dStK = gpu.AllocateDevice((nuint)(stateElems * sizeof(float)));
            dStV = gpu.AllocateDevice((nuint)(stateElems * sizeof(float)));
            dStVSeq = gpu.AllocateDevice((nuint)(stateElems * sizeof(float)));
            dYK = gpu.AllocateDevice((nuint)(rows * yStride * sizeof(float)));
            dYV = gpu.AllocateDevice((nuint)(rows * yStride * sizeof(float)));
            dYVSeq = gpu.AllocateDevice((nuint)(rows * yStride * sizeof(float)));
            for (int t = 0; t < rows; t++)
                dSnaps[t] = gpu.AllocateDevice((nuint)(stateElems * sizeof(float)));

            CopyHtoD(gpu, dQkv, qkvBatch);
            CopyHtoD(gpu, dAlpha, alphaBatch);
            CopyHtoD(gpu, dBeta, betaBatch);
            CopyHtoD(gpu, dDt, dtBias);
            CopyHtoD(gpu, dAw, aW);

            // (A) Single-step decode: q35_gdn_rec (K-major) vs q35_gdn_rec_vmajor (V-major LDG.E.128)
            CopyHtoD(gpu, dStK, initStateK);
            CopyHtoD(gpu, dStV, initStateV);

            int nkArg = nK, nvArg = nV;
            void** aK = stackalloc void*[9];
            aK[0] = &dQkv; aK[1] = &dAlpha; aK[2] = &dBeta; aK[3] = &dDt; aK[4] = &dAw;
            aK[5] = &dStK; aK[6] = &dYK; aK[7] = &nkArg; aK[8] = &nvArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnRecK, (uint)nV, 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aK, IntPtr.Zero), "q35_gdn_rec");

            void** aV = stackalloc void*[9];
            aV[0] = &dQkv; aV[1] = &dAlpha; aV[2] = &dBeta; aV[3] = &dDt; aV[4] = &dAw;
            aV[5] = &dStV; aV[6] = &dYV; aV[7] = &nkArg; aV[8] = &nvArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnRecV, (uint)(nV * 32), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aV, IntPtr.Zero), "q35_gdn_rec_vmajor");
            CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "sync(single)");

            float[] yK1 = CopyDtoH(gpu, dYK, yStride);
            float[] yV1 = CopyDtoH(gpu, dYV, yStride);
            float[] stK1 = CopyDtoH(gpu, dStK, stateElems);
            float[] stV1 = CopyDtoH(gpu, dStV, stateElems);
            AssertParity("GDN single y (vmajor vs kmajor)", yK1, yV1, minCosSim: 0.999999, maxAbsTol: 1e-4);
            AssertParity("GDN single state (vmajor vs kmajor)", TransposeGdnKToV(stK1, nV), stV1, minCosSim: 0.999999, maxAbsTol: 1e-4);

            // (B) Batched prefill: q35_gdn_rec_batch vs q35_gdn_rec_batch_vmajor
            CopyHtoD(gpu, dStK, initStateK);
            CopyHtoD(gpu, dStV, initStateV);

            int qsArg = qkvStride, ysArg = yStride, rArg = rows;
            void** abK = stackalloc void*[12];
            abK[0] = &dQkv; abK[1] = &dAlpha; abK[2] = &dBeta; abK[3] = &dDt; abK[4] = &dAw;
            abK[5] = &dStK; abK[6] = &dYK; abK[7] = &nkArg; abK[8] = &nvArg; abK[9] = &qsArg; abK[10] = &ysArg; abK[11] = &rArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnRecBK, (uint)nV, 4, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)abK, IntPtr.Zero), "q35_gdn_rec_batch");

            void** abV = stackalloc void*[12];
            abV[0] = &dQkv; abV[1] = &dAlpha; abV[2] = &dBeta; abV[3] = &dDt; abV[4] = &dAw;
            abV[5] = &dStV; abV[6] = &dYV; abV[7] = &nkArg; abV[8] = &nvArg; abV[9] = &qsArg; abV[10] = &ysArg; abV[11] = &rArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnRecBV, (uint)nV, 32, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)abV, IntPtr.Zero), "q35_gdn_rec_batch_vmajor");
            CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "sync(batch)");

            AssertParity("GDN batch y (vmajor vs kmajor)", CopyDtoH(gpu, dYK, rows * yStride), CopyDtoH(gpu, dYV, rows * yStride), minCosSim: 0.999999, maxAbsTol: 1e-4);
            AssertParity("GDN batch state (vmajor vs kmajor)", TransposeGdnKToV(CopyDtoH(gpu, dStK, stateElems), nV), CopyDtoH(gpu, dStV, stateElems), minCosSim: 0.999999, maxAbsTol: 1e-4);

            // (C) Batched snap vs sequential single-step V-major
            CopyHtoD(gpu, dStV, initStateV);
            CopyHtoD(gpu, dStVSeq, initStateV);

            IntPtr s0 = dSnaps[0], s1 = dSnaps[1], s2 = dSnaps[2], s3 = dSnaps[3], s4 = dSnaps[4], s5 = IntPtr.Zero, s6 = IntPtr.Zero;
            void** absV = stackalloc void*[19];
            absV[0] = &dQkv; absV[1] = &dAlpha; absV[2] = &dBeta; absV[3] = &dDt; absV[4] = &dAw;
            absV[5] = &dStV; absV[6] = &dYV; absV[7] = &nkArg; absV[8] = &nvArg; absV[9] = &qsArg; absV[10] = &ysArg; absV[11] = &rArg;
            absV[12] = &s0; absV[13] = &s1; absV[14] = &s2; absV[15] = &s3; absV[16] = &s4; absV[17] = &s5; absV[18] = &s6;
            CuDriver.Check(CuDriver.LaunchKernel(fnRecBSnapV, (uint)nV, 32, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)absV, IntPtr.Zero), "q35_gdn_rec_batch_snap_vmajor");

            void** aStep = stackalloc void*[9];
            for (int t = 0; t < rows; t++)
            {
                IntPtr qkvT = dQkv + (nint)((long)t * qkvStride * sizeof(float));
                IntPtr aT = dAlpha + (nint)((long)t * nV * sizeof(float));
                IntPtr bT = dBeta + (nint)((long)t * nV * sizeof(float));
                IntPtr yT = dYVSeq + (nint)((long)t * yStride * sizeof(float));
                aStep[0] = &qkvT; aStep[1] = &aT; aStep[2] = &bT; aStep[3] = &dDt; aStep[4] = &dAw;
                aStep[5] = &dStVSeq; aStep[6] = &yT; aStep[7] = &nkArg; aStep[8] = &nvArg;
                CuDriver.Check(CuDriver.LaunchKernel(fnRecV, (uint)(nV * 32), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aStep, IntPtr.Zero), "q35_gdn_rec_vmajor_step");
                CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "sync(step)");
                AssertParity($"GDN snap[{t}] vs seq vmajor", CopyDtoH(gpu, dStVSeq, stateElems), CopyDtoH(gpu, dSnaps[t], stateElems), minCosSim: 0.9999999, maxAbsTol: 1e-5);
            }
            AssertParity("GDN batch_snap y vs seq vmajor", CopyDtoH(gpu, dYVSeq, rows * yStride), CopyDtoH(gpu, dYV, rows * yStride), minCosSim: 0.9999999, maxAbsTol: 1e-5);
        }
        finally
        {
            for (int t = 0; t < rows; t++) if (dSnaps[t] != IntPtr.Zero) gpu.FreeDevice(dSnaps[t]);
            if (dYVSeq != IntPtr.Zero) gpu.FreeDevice(dYVSeq);
            if (dYV != IntPtr.Zero) gpu.FreeDevice(dYV);
            if (dYK != IntPtr.Zero) gpu.FreeDevice(dYK);
            if (dStVSeq != IntPtr.Zero) gpu.FreeDevice(dStVSeq);
            if (dStV != IntPtr.Zero) gpu.FreeDevice(dStV);
            if (dStK != IntPtr.Zero) gpu.FreeDevice(dStK);
            if (dAw != IntPtr.Zero) gpu.FreeDevice(dAw);
            if (dDt != IntPtr.Zero) gpu.FreeDevice(dDt);
            if (dBeta != IntPtr.Zero) gpu.FreeDevice(dBeta);
            if (dAlpha != IntPtr.Zero) gpu.FreeDevice(dAlpha);
            if (dQkv != IntPtr.Zero) gpu.FreeDevice(dQkv);
            _ = CuDriver.ModuleUnload(module);
        }
    }

    // =========================================================================
    // 3. Hardware-Gated CUDA Kernel Parity: Zero-I2F Q4_K + 2-Stage Ping-Pong
    // =========================================================================

    [Fact]
    public void Cuda_ZeroI2F_Q4K_GemvSwiglu2rWeightedAndMoe_MatchFp32Reference()
    {
        if (!GpuContext.IsSupported) return;

        using var gpu = new GpuContext(0);
        byte[] cubin = KernelCompiler.GetOrCompileKernels(gpu.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");

        const int K = 1024;
        const int M = 131; // odd row count tests 2r tail!
        const int nb = K / 256;
        const int nb32 = K / 32;
        const int numExp = 4;
        const int topK = 3;

        var rng = new Random(2026);
        float[] x = new float[K];
        for (int b = 0; b < nb32; b++)
        {
            x[b * 32] = (b % 2 == 0) ? 0.127f : -0.127f;
            for (int j = 1; j < 32; j++) x[b * 32 + j] = rng.Next(-60, 61) * 0.001f;
        }
        float[] bias = MakeFloats(rng, M, 0.25f);
        byte[] wGate = MakeQuantBlocks(rng, numExp * M * nb, 144, 0.004, 0, 2);
        byte[] wUp = MakeQuantBlocks(rng, numExp * M * nb, 144, 0.004, 0, 2);
        // Use clean 256-aligned expFfn=256 for MoE down reduce
        const int expFfn = 256;
        byte[] wMoeG = MakeQuantBlocks(rng, numExp * expFfn * nb, 144, 0.004, 0, 2);
        byte[] wMoeU = MakeQuantBlocks(rng, numExp * expFfn * nb, 144, 0.004, 0, 2);
        byte[] wMoeD = MakeQuantBlocks(rng, numExp * K * (expFfn / 256), 144, 0.004, 0, 2);
        int[] selIdx = [2, 0, 3];
        float[] selW = [0.55f, 0.30f, 0.15f];

        IntPtr dX = IntPtr.Zero, dXQ = IntPtr.Zero, dXDS = IntPtr.Zero, dBias = IntPtr.Zero;
        IntPtr dWG = IntPtr.Zero, dWU = IntPtr.Zero, dYRef = IntPtr.Zero, dY1 = IntPtr.Zero, dY2 = IntPtr.Zero, dRes = IntPtr.Zero;
        IntPtr dMoeG = IntPtr.Zero, dMoeU = IntPtr.Zero, dMoeD = IntPtr.Zero, dIdx = IntPtr.Zero, dW = IntPtr.Zero;
        IntPtr dMoeActs = IntPtr.Zero, dMoeQ = IntPtr.Zero, dMoeDS = IntPtr.Zero, dMoeRes = IntPtr.Zero;
        IntPtr stream = IntPtr.Zero;

        try
        {
            CuDriver.Check(CuDriver.StreamCreate(out stream, 0), "StreamCreate");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnQuant, module, "quantize_q8_1_vec"), "quantize_q8_1_vec");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnQuantB, module, "quantize_q8_1_batch"), "quantize_q8_1_batch");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnFp32, module, "gemv_q4_k_fast"), "gemv_q4_k_fast");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnQ8, module, "gemv_q4_k_q8"), "gemv_q4_k_q8");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnQ8_2r, module, "gemv_q4_k_q8_2r"), "gemv_q4_k_q8_2r");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnSwFp32, module, "gemv_q4_k_swiglu_fused"), "gemv_q4_k_swiglu_fused");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnSwQ8, module, "gemv_q4_k_q8_swiglu"), "gemv_q4_k_q8_swiglu");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnWAdd, module, "gemv_q4_k_q8_weighted_add"), "gemv_q4_k_q8_weighted_add");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnMoeSw, module, "gemv_q4_k_q8_moe_swiglu"), "gemv_q4_k_q8_moe_swiglu");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnMoeDn, module, "gemv_q4_k_q8_moe_down_reduce"), "gemv_q4_k_q8_moe_down_reduce");

            dX = gpu.AllocateDevice((nuint)(K * sizeof(float)));
            dXQ = gpu.AllocateDevice((nuint)K);
            dXDS = gpu.AllocateDevice((nuint)(nb32 * 8));
            dBias = gpu.AllocateDevice((nuint)(M * sizeof(float)));
            dWG = gpu.AllocateDevice((nuint)(M * nb * 144));
            dWU = gpu.AllocateDevice((nuint)(M * nb * 144));
            dYRef = gpu.AllocateDevice((nuint)(M * sizeof(float)));
            dY1 = gpu.AllocateDevice((nuint)(M * sizeof(float)));
            dY2 = gpu.AllocateDevice((nuint)(M * sizeof(float)));
            dRes = gpu.AllocateDevice((nuint)(M * sizeof(float)));

            CopyHtoD(gpu, dX, x);
            CopyHtoD(gpu, dBias, bias);
            CopyBytesHtoD(gpu, dWG, wGate, M * nb * 144);
            CopyBytesHtoD(gpu, dWU, wUp, M * nb * 144);

            int kArg = K, mArg = M;
            IntPtr dNull = IntPtr.Zero;
            void** aQ = stackalloc void*[4];
            aQ[0] = &dX; aQ[1] = &dXQ; aQ[2] = &dXDS; aQ[3] = &kArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnQuant, (uint)((nb32 + 31) / 32), 1, 1, 256, 1, 1, 0, stream, (IntPtr)aQ, IntPtr.Zero), "quantize_q8_1_vec");

            void** aFp = stackalloc void*[7];
            aFp[0] = &dYRef; aFp[1] = &dX; aFp[2] = &dWG; aFp[3] = &kArg; aFp[4] = &mArg; aFp[5] = &dBias; aFp[6] = &dNull;
            CuDriver.Check(CuDriver.LaunchKernel(fnFp32, (uint)((M + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)aFp, IntPtr.Zero), "gemv_q4_k_fast");

            void** a1 = stackalloc void*[8];
            a1[0] = &dY1; a1[1] = &dXQ; a1[2] = &dXDS; a1[3] = &dWG; a1[4] = &kArg; a1[5] = &mArg; a1[6] = &dBias; a1[7] = &dNull;
            CuDriver.Check(CuDriver.LaunchKernel(fnQ8, (uint)((M + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)a1, IntPtr.Zero), "gemv_q4_k_q8");

            void** a2 = stackalloc void*[8];
            a2[0] = &dY2; a2[1] = &dXQ; a2[2] = &dXDS; a2[3] = &dWG; a2[4] = &kArg; a2[5] = &mArg; a2[6] = &dBias; a2[7] = &dNull;
            CuDriver.Check(CuDriver.LaunchKernel(fnQ8_2r, (uint)((M + 7) / 8), 1, 1, 128, 1, 1, 0, stream, (IntPtr)a2, IntPtr.Zero), "gemv_q4_k_q8_2r");

            // Weighted add with scale = 0.75f
            float scale = 0.75f;
            CuDriver.Check(CuDriver.MemsetD8Async(dRes, 0, (nuint)(M * sizeof(float)), stream), "memset(dRes)");
            void** aWa = stackalloc void*[8];
            aWa[0] = &dRes; aWa[1] = &dXQ; aWa[2] = &dXDS; aWa[3] = &dWG; aWa[4] = &dBias; aWa[5] = &kArg; aWa[6] = &mArg; aWa[7] = &scale;
            CuDriver.Check(CuDriver.LaunchKernel(fnWAdd, (uint)((M + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)aWa, IntPtr.Zero), "gemv_q4_k_q8_weighted_add");

            // Verify CuDriver.StreamQuery non-blocking WDDM flush returns CUDA_SUCCESS (0) or CUDA_ERROR_NOT_READY (600)
            int qStatus = CuDriver.StreamQuery(stream);
            Assert.True(qStatus == 0 || qStatus == 600, $"Unexpected CuDriver.StreamQuery status: {qStatus}");
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "sync(gemv)");

            float[] yRef = CopyDtoH(gpu, dYRef, M);
            float[] yQ8 = CopyDtoH(gpu, dY1, M);
            float[] y2r = CopyDtoH(gpu, dY2, M);
            float[] yWa = CopyDtoH(gpu, dRes, M);
            float[] yWaExp = new float[M];
            for (int i = 0; i < M; i++) yWaExp[i] = yRef[i] * scale;

            AssertParity("Zero-I2F gemv_q4_k_q8 vs fp32", yRef, yQ8, minCosSim: 0.9999, maxAbsTol: 5e-3);
            AssertParity("Zero-I2F gemv_q4_k_q8_2r vs fp32", yRef, y2r, minCosSim: 0.9999, maxAbsTol: 5e-3);
            AssertParity("Zero-I2F gemv_q4_k_q8_weighted_add vs fp32", yWaExp, yWa, minCosSim: 0.9999, maxAbsTol: 5e-3);

            // Fused SwiGLU check
            void** aSwFp = stackalloc void*[6];
            aSwFp[0] = &dYRef; aSwFp[1] = &dX; aSwFp[2] = &dWG; aSwFp[3] = &dWU; aSwFp[4] = &kArg; aSwFp[5] = &mArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnSwFp32, (uint)((M + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)aSwFp, IntPtr.Zero), "gemv_q4_k_swiglu_fused");

            void** aSwQ8 = stackalloc void*[7];
            aSwQ8[0] = &dY1; aSwQ8[1] = &dXQ; aSwQ8[2] = &dXDS; aSwQ8[3] = &dWG; aSwQ8[4] = &dWU; aSwQ8[5] = &kArg; aSwQ8[6] = &mArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnSwQ8, (uint)((M + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)aSwQ8, IntPtr.Zero), "gemv_q4_k_q8_swiglu");
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "sync(swiglu)");
            AssertParity("Zero-I2F gemv_q4_k_q8_swiglu vs fp32", CopyDtoH(gpu, dYRef, M), CopyDtoH(gpu, dY1, M), minCosSim: 0.9999, maxAbsTol: 5e-3);

            // Multi-Expert MoE SwiGLU + DownReduce vs CPU ExecuteMoeExpertsCpuSingle
            dMoeG = gpu.AllocateDevice((nuint)wMoeG.Length);
            dMoeU = gpu.AllocateDevice((nuint)wMoeU.Length);
            dMoeD = gpu.AllocateDevice((nuint)wMoeD.Length);
            dIdx = gpu.AllocateDevice((nuint)(topK * sizeof(int)));
            dW = gpu.AllocateDevice((nuint)(topK * sizeof(float)));
            dMoeActs = gpu.AllocateDevice((nuint)(topK * expFfn * sizeof(float)));
            dMoeQ = gpu.AllocateDevice((nuint)(topK * expFfn));
            dMoeDS = gpu.AllocateDevice((nuint)(topK * (expFfn / 32) * 8));
            dMoeRes = gpu.AllocateDevice((nuint)(K * sizeof(float)));

            CopyBytesHtoD(gpu, dMoeG, wMoeG, wMoeG.Length);
            CopyBytesHtoD(gpu, dMoeU, wMoeU, wMoeU.Length);
            CopyBytesHtoD(gpu, dMoeD, wMoeD, wMoeD.Length);
            fixed (int* pIdx = selIdx) gpu.CopyToDevice(dIdx, (IntPtr)pIdx, (nuint)(topK * sizeof(int)));
            CopyHtoD(gpu, dW, selW);
            CuDriver.Check(CuDriver.MemsetD8Async(dMoeRes, 0, (nuint)(K * sizeof(float)), stream), "memset(dMoeRes)");

            nuint guStride = (nuint)(expFfn * nb * 144);
            nuint dnStride = (nuint)(K * (expFfn / 256) * 144);
            nuint bStride = 0;
            int ffnArg = expFfn, tkArg = topK;

            void** aMoeSw = stackalloc void*[10];
            aMoeSw[0] = &dMoeActs; aMoeSw[1] = &dXQ; aMoeSw[2] = &dXDS; aMoeSw[3] = &dMoeG; aMoeSw[4] = &dMoeU;
            aMoeSw[5] = &dIdx; aMoeSw[6] = &guStride; aMoeSw[7] = &guStride; aMoeSw[8] = &kArg; aMoeSw[9] = &ffnArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnMoeSw, (uint)((expFfn + 3) / 4), (uint)topK, 1, 128, 1, 1, 0, stream, (IntPtr)aMoeSw, IntPtr.Zero), "gemv_q4_k_q8_moe_swiglu");

            void** aQB = stackalloc void*[5];
            aQB[0] = &dMoeActs; aQB[1] = &dMoeQ; aQB[2] = &dMoeDS; aQB[3] = &ffnArg; aQB[4] = &tkArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnQuantB, (uint)(((expFfn >> 5) + 31) / 32), (uint)topK, 1, 256, 1, 1, 0, stream, (IntPtr)aQB, IntPtr.Zero), "quantize_q8_1_batch");

            void** aMoeDn = stackalloc void*[12];
            aMoeDn[0] = &dMoeRes; aMoeDn[1] = &dMoeQ; aMoeDn[2] = &dMoeDS; aMoeDn[3] = &dMoeD; aMoeDn[4] = &dNull;
            aMoeDn[5] = &dIdx; aMoeDn[6] = &dW; aMoeDn[7] = &dnStride; aMoeDn[8] = &bStride;
            aMoeDn[9] = &ffnArg; aMoeDn[10] = &kArg; aMoeDn[11] = &tkArg;
            CuDriver.Check(CuDriver.LaunchKernel(fnMoeDn, (uint)((K + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)aMoeDn, IntPtr.Zero), "gemv_q4_k_q8_moe_down_reduce");
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "sync(moe)");

            float[] gpuMoeOut = CopyDtoH(gpu, dMoeRes, K);
            float[] cpuMoeOut = new float[K];
            float[] normXSums = new float[nb32];
            fixed (byte* pG = wMoeG, pU = wMoeU, pD = wMoeD)
            fixed (float* pX = x, pXS = normXSums, pOut = cpuMoeOut, pW = selW)
            fixed (int* pIdx = selIdx)
            {
                QuantKernels.ExecuteMoeExpertsCpuSingle(
                    GgufType.Q4_K, pG, null, GgufType.Q4_K, pU, null, GgufType.Q4_K, pD, null,
                    pX, pXS, pOut, pIdx, pW, topK, K, expFfn, isGptOss: false, useDualBusPool: true);
            }
            AssertParity("Zero-I2F MoE SwiGLU+DownReduce vs DualBus CPU", cpuMoeOut, gpuMoeOut, minCosSim: 0.9995, maxAbsTol: 1e-2);
        }
        finally
        {
            if (dMoeRes != IntPtr.Zero) gpu.FreeDevice(dMoeRes);
            if (dMoeDS != IntPtr.Zero) gpu.FreeDevice(dMoeDS);
            if (dMoeQ != IntPtr.Zero) gpu.FreeDevice(dMoeQ);
            if (dMoeActs != IntPtr.Zero) gpu.FreeDevice(dMoeActs);
            if (dW != IntPtr.Zero) gpu.FreeDevice(dW);
            if (dIdx != IntPtr.Zero) gpu.FreeDevice(dIdx);
            if (dMoeD != IntPtr.Zero) gpu.FreeDevice(dMoeD);
            if (dMoeU != IntPtr.Zero) gpu.FreeDevice(dMoeU);
            if (dMoeG != IntPtr.Zero) gpu.FreeDevice(dMoeG);
            if (dRes != IntPtr.Zero) gpu.FreeDevice(dRes);
            if (dY2 != IntPtr.Zero) gpu.FreeDevice(dY2);
            if (dY1 != IntPtr.Zero) gpu.FreeDevice(dY1);
            if (dYRef != IntPtr.Zero) gpu.FreeDevice(dYRef);
            if (dWU != IntPtr.Zero) gpu.FreeDevice(dWU);
            if (dWG != IntPtr.Zero) gpu.FreeDevice(dWG);
            if (dBias != IntPtr.Zero) gpu.FreeDevice(dBias);
            if (dXDS != IntPtr.Zero) gpu.FreeDevice(dXDS);
            if (dXQ != IntPtr.Zero) gpu.FreeDevice(dXQ);
            if (dX != IntPtr.Zero) gpu.FreeDevice(dX);
            if (stream != IntPtr.Zero) _ = CuDriver.StreamDestroy(stream);
            _ = CuDriver.ModuleUnload(module);
        }
    }

    // =========================================================================
    // 4. Hardware-Gated CUDA Kernel Parity: 32-CTA VOTE+POPC MoE Top-K Router
    // =========================================================================

    [Fact]
    public void Cuda_VotePopcMoeRouter_MatchesCpuAndLegacyKernelAcrossEdgeCases()
    {
        if (!GpuContext.IsSupported) return;

        using var gpu = new GpuContext(0);
        byte[] cubin = KernelCompiler.GetOrCompileKernels(gpu.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");

        IntPtr dLogits = IntPtr.Zero, dIdxVote = IntPtr.Zero, dWVote = IntPtr.Zero, dIdxRef = IntPtr.Zero, dWRef = IntPtr.Zero;
        try
        {
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnVote, module, "moe_router_topk_vote_kernel"), "get(moe_router_topk_vote_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnFin, module, "moe_router_topk_finalize_kernel"), "get(moe_router_topk_finalize_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRefModes, module, "moe_router_topk_modes_kernel"), "get(moe_router_topk_modes_kernel)");

            dLogits = gpu.AllocateDevice(512 * sizeof(float));
            dIdxVote = gpu.AllocateDevice(32 * sizeof(int));
            dWVote = gpu.AllocateDevice(32 * sizeof(float));
            dIdxRef = gpu.AllocateDevice(32 * sizeof(int));
            dWRef = gpu.AllocateDevice(32 * sizeof(float));

            var rng = new Random(777);
            int[] expertCounts = [64, 128, 256, 512];
            void** aVote = stackalloc void*[7];
            void** aFin = stackalloc void*[6];
            void** aRef = stackalloc void*[8];

            foreach (int E in expertCounts)
            {
                const int topK = 8;
                // Test 3 logit distributions: random, exact ties, and NaN/+Inf edge cases
                for (int mode = 0; mode < 3; mode++)
                {
                    float[] logits = new float[E];
                    if (mode == 0)
                    {
                        for (int i = 0; i < E; i++) logits[i] = (float)(rng.NextDouble() * 8.0 - 4.0);
                    }
                    else if (mode == 1)
                    {
                        for (int i = 0; i < E; i++) logits[i] = (i % 7) * 0.5f; // deliberate exact ties
                    }
                    else
                    {
                        for (int i = 0; i < E; i++) logits[i] = (i % 5 == 0) ? float.NaN : (i % 11 == 0 ? float.PositiveInfinity : -1.0f + 0.05f * (i % 19));
                    }

                    CopyHtoD(gpu, dLogits, logits);

                    foreach (var (normTopK, modesTopP, resScale) in new[] { (false, 0.0f, 1.25f), (true, 0.0f, 0.85f), (true, 0.75f, 1.0f) })
                    {
                        int eArg = E, kArg = topK, nArg = normTopK ? 1 : 0;
                        float rsArg = resScale, mpArg = modesTopP;
                        bool hasModes = modesTopP > 0f && modesTopP < 1f;
                        int applyRs = (!normTopK && !hasModes) ? 1 : 0;

                        aVote[0] = &dLogits; aVote[1] = &eArg; aVote[2] = &kArg; aVote[3] = &rsArg;
                        aVote[4] = &applyRs; aVote[5] = &dIdxVote; aVote[6] = &dWVote;
                        CuDriver.Check(CuDriver.LaunchKernel(fnVote, (uint)((E + 7) / 8), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)aVote, IntPtr.Zero), "moe_router_topk_vote_kernel");

                        if (applyRs == 0)
                        {
                            aFin[0] = &kArg; aFin[1] = &nArg; aFin[2] = &rsArg; aFin[3] = &mpArg; aFin[4] = &dIdxVote; aFin[5] = &dWVote;
                            CuDriver.Check(CuDriver.LaunchKernel(fnFin, 1, 1, 1, 32, 1, 1, 0, IntPtr.Zero, (IntPtr)aFin, IntPtr.Zero), "moe_router_topk_finalize_kernel");
                        }

                        aRef[0] = &dLogits; aRef[1] = &eArg; aRef[2] = &kArg; aRef[3] = &nArg; aRef[4] = &rsArg; aRef[5] = &mpArg; aRef[6] = &dIdxRef; aRef[7] = &dWRef;
                        CuDriver.Check(CuDriver.LaunchKernel(fnRefModes, 1, 1, 1, 32, 1, 1, 0, IntPtr.Zero, (IntPtr)aRef, IntPtr.Zero), "moe_router_topk_modes_kernel");
                        CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "sync(router)");

                        int[] idxVote = new int[topK];
                        int[] idxRef = new int[topK];
                        fixed (int* pV = idxVote, pR = idxRef)
                        {
                            gpu.CopyToHost((IntPtr)pV, dIdxVote, (nuint)(topK * sizeof(int)));
                            gpu.CopyToHost((IntPtr)pR, dIdxRef, (nuint)(topK * sizeof(int)));
                        }
                        float[] wVote = CopyDtoH(gpu, dWVote, topK);
                        float[] wRef = CopyDtoH(gpu, dWRef, topK);

                        Assert.Equal(idxRef, idxVote);
                        for (int k = 0; k < topK; k++)
                        {
                            Assert.True(float.IsFinite(wVote[k]), $"Non-finite router weight E={E} mode={mode} k={k}");
                            Assert.InRange(Math.Abs(wVote[k] - wRef[k]), 0f, 1e-5f);
                        }
                    }
                }
            }
            _output.WriteLine("[PARITY OK] 32-CTA VOTE+POPC MoE Router matched legacy GPU + exact tie-breaking + NaN/Inf + MoDES across E={64,128,256,512}");
        }
        finally
        {
            if (dWRef != IntPtr.Zero) gpu.FreeDevice(dWRef);
            if (dIdxRef != IntPtr.Zero) gpu.FreeDevice(dIdxRef);
            if (dWVote != IntPtr.Zero) gpu.FreeDevice(dWVote);
            if (dIdxVote != IntPtr.Zero) gpu.FreeDevice(dIdxVote);
            if (dLogits != IntPtr.Zero) gpu.FreeDevice(dLogits);
            _ = CuDriver.ModuleUnload(module);
        }
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private static float[] TransposeGdnKToV(float[] kMajor, int nV)
    {
        float[] vMajor = new float[kMajor.Length];
        for (int h = 0; h < nV; h++)
        {
            int headBase = h * 128 * 128;
            for (int k = 0; k < 128; k++)
            {
                for (int v = 0; v < 128; v++)
                {
                    vMajor[headBase + v * 128 + k] = kMajor[headBase + k * 128 + v];
                }
            }
        }
        return vMajor;
    }

    private static byte[] MakeQuantBlocks(Random rng, int blocks, int blkBytes, double maxScale, params int[] halfOffsets)
    {
        var data = new byte[blocks * blkBytes];
        rng.NextBytes(data);
        for (int b = 0; b < blocks; b++)
        {
            foreach (int ho in halfOffsets)
            {
                float s = (float)((rng.NextDouble() * 2.0 - 1.0) * maxScale);
                BitConverter.TryWriteBytes(data.AsSpan(b * blkBytes + ho, 2), (Half)s);
            }
        }
        return data;
    }

    private static float[] MakeFloats(Random rng, int n, float amp)
    {
        var f = new float[n];
        for (int i = 0; i < n; i++) f[i] = amp * (float)(rng.NextDouble() * 2.0 - 1.0);
        return f;
    }

    private static void CopyHtoD(GpuContext gpu, IntPtr dst, float[] src)
    {
        fixed (float* p = src) gpu.CopyToDevice(dst, (IntPtr)p, (nuint)(src.Length * sizeof(float)));
    }

    private static void CopyBytesHtoD(GpuContext gpu, IntPtr dst, byte[] src, int count)
    {
        fixed (byte* p = src) gpu.CopyToDevice(dst, (IntPtr)p, (nuint)count);
    }

    private static float[] CopyDtoH(GpuContext gpu, IntPtr src, int count)
    {
        var dst = new float[count];
        fixed (float* p = dst) gpu.CopyToHost((IntPtr)p, src, (nuint)(count * sizeof(float)));
        return dst;
    }

    private void AssertParity(string label, float[] expected, float[] actual, double minCosSim, double maxAbsTol)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, nA = 0, nB = 0, maxAbs = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{label}[{i}] non-finite: {actual[i]}");
            double a = expected[i], b = actual[i];
            dot += a * b;
            nA += a * a;
            nB += b * b;
            double err = Math.Abs(a - b);
            if (err > maxAbs) maxAbs = err;
        }
        double cosSim = (nA > 0 && nB > 0) ? dot / (Math.Sqrt(nA) * Math.Sqrt(nB)) : 1.0;
        _output.WriteLine($"[PARITY] {label}: cosSim={cosSim:F8}, maxAbs={maxAbs:E3}");
        Assert.True(cosSim >= minCosSim, $"{label}: cosSim={cosSim:F8} < {minCosSim}");
        Assert.True(maxAbs <= maxAbsTol, $"{label}: maxAbs={maxAbs:E3} > {maxAbsTol}");
    }
}
