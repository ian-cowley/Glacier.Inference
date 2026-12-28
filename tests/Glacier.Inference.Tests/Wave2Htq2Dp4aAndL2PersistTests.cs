using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Gpu;
using Glacier.Inference.Model;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Inference.Tests;

/// <summary>
/// Wave 2 Target #1A (CUDA <c>HTQ2-LUT256-DP4A</c> 4.4x–5.8x speedup with zero STRIXE2 format change)
/// and Target #4C (<c>Glacier.Gpu</c> PR #39 hardware-clamped &lt;=22 MiB L2 persistence + cooperative
/// megakernel wiring into <c>Glacier.Inference</c> DFlash2 / MTP / EAGLE-3 drafters).
/// </summary>
public sealed class Wave2Htq2Dp4aAndL2PersistTests
{
    private readonly ITestOutputHelper _output;

    public Wave2Htq2Dp4aAndL2PersistTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void CuStreamAttrValue_MatchesCudaDriverAbiLayout()
    {
        Assert.Equal(64, Marshal.SizeOf<CuStreamAttrValue>());
        Assert.Equal(0, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.BasePtr)));
        Assert.Equal(8, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.NumBytes)));
        Assert.Equal(16, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.HitRatio)));
        Assert.Equal(20, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.HitProp)));
        Assert.Equal(24, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.MissProp)));
    }

    [Fact]
    public void ClampL2PersistingWindow_EnforcesAdaRtx4060Cap_AndGracefullyDisablesOnZeroCapGpu()
    {
        const long maxPersist22M = 22L * 1024 * 1024;
        const long maxWindow128M = 128L * 1024 * 1024;

        // Fits within 22 MiB (e.g. DFlash2-1L / MTP-1L Q4 = 20.26 MiB) -> full persistence, unclamped.
        long fitBytes = (long)(20.26 * 1024 * 1024);
        var fit = CuDriver.ClampL2PersistingWindow(fitBytes, maxPersist22M, maxWindow128M, 1.0f, L2ClampMode.TruncateWindow);
        Assert.True(fit.Enabled);
        Assert.False(fit.WasClamped);
        Assert.Equal(fitBytes, fit.WindowBytes);
        Assert.Equal(1.0f, fit.HitRatio);
        Assert.Equal(CuDriver.CU_ACCESS_PROPERTY_PERSISTING, fit.HitProp);
        Assert.Equal(CuDriver.CU_ACCESS_PROPERTY_STREAMING, fit.MissProp);
        Assert.True(fit.EffectivePersistingBytes <= maxPersist22M);

        // Exceeds 22 MiB (e.g. DFlash2-2L = 40.52 MiB) -> TruncateWindow caps at 22 MiB @ hr=1.0.
        long overBytes = (long)(40.52 * 1024 * 1024);
        var trunc = CuDriver.ClampL2PersistingWindow(overBytes, maxPersist22M, maxWindow128M, 1.0f, L2ClampMode.TruncateWindow);
        Assert.True(trunc.Enabled);
        Assert.True(trunc.WasClamped);
        Assert.Equal(maxPersist22M, trunc.WindowBytes);
        Assert.Equal(1.0f, trunc.HitRatio);
        Assert.True(trunc.EffectivePersistingBytes <= maxPersist22M);

        // ScaleHitRatio preserves span and scales hitRatio strictly below maxPersist22M.
        var scaled = CuDriver.ClampL2PersistingWindow(overBytes, maxPersist22M, maxWindow128M, 1.0f, L2ClampMode.ScaleHitRatio);
        Assert.True(scaled.Enabled);
        Assert.True(scaled.WasClamped);
        Assert.Equal(overBytes, scaled.WindowBytes);
        Assert.True(scaled.EffectivePersistingBytes <= maxPersist22M);
        Assert.True(scaled.PersistReserveBytes <= maxPersist22M);

        // Illegal missProp = PERSISTING is sanitized to STREAMING.
        var sanitized = CuDriver.ClampL2PersistingWindow(fitBytes, maxPersist22M, maxWindow128M, 1.0f, L2ClampMode.ScaleHitRatio, CuDriver.CU_ACCESS_PROPERTY_PERSISTING);
        Assert.Equal(CuDriver.CU_ACCESS_PROPERTY_STREAMING, sanitized.MissProp);

        // GPUs with MaxPersistingL2Bytes == 0 (e.g. RTX 3060 / Turing) disable cleanly with zero exceptions.
        var noOp = CuDriver.ClampL2PersistingWindow(fitBytes, maxPersistingL2Bytes: 0, maxAccessPolicyWindowBytes: 0);
        Assert.False(noOp.Enabled);
        Assert.Equal(0L, noOp.PersistReserveBytes);
        Assert.Equal(0L, noOp.WindowBytes);
    }

    [Fact]
    public void ValidateCooperativeGrid_RejectsOversubscriptionAndZeroDimensions()
    {
        var ok = CuDriver.ValidateCooperativeGrid(smCount: 24, maxBlocksPerSm: 4, gridDimX: 96, 1, 1, 256, 1, 1);
        Assert.Equal(96, ok.TotalBlocks);
        Assert.Equal(96, ok.MaxResidentBlocks);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CuDriver.ValidateCooperativeGrid(24, 4, 97, 1, 1, 256, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CuDriver.ValidateCooperativeGrid(24, 4, 0, 1, 1, 256, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CuDriver.ValidateCooperativeGrid(0, 4, 1, 1, 1, 256, 1, 1));
    }

    [Fact]
    public void Strixe2Htq2Dp4a_MatchesCpuReferenceAndFusedWht64_AndBeatsLegacyKernelOnCuda()
    {
        if (!GpuContext.IsSupported) return;

        using var gpu = new GpuContext(0);
        using var exec = new CudaFlatQuantAndStrixe2(gpu);
        Assert.True(exec.SupportsHtq2Dp4a, "Expected kernels.cubin to export gemv_strixe2_htq2_dp4a_kernel & wht64_to_q8_64_kernel.");

        var rng = new Random(20261228);

        // 1. Parity across realistic MoE shapes (both pre-rotated xWht AND fused raw x -> wht64_to_q8_64 -> dp4a!)
        foreach (var (rows, kCols) in new[] { (256, 512), (2304, 5120), (5120, 2304) })
        {
            float[] wWht = new float[rows * kCols];
            for (int i = 0; i < wWht.Length; i++)
                wWht[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.25);

            byte[] q2 = new byte[rows * (kCols >> 2)];
            ushort[] sc = new ushort[rows * (kCols >> 6)];
            Strixe2Container.PackHtq2Matrix(wWht, rows, kCols, q2, sc);

            float[] xRaw = new float[kCols];
            float[] xWht = new float[kCols];
            for (int i = 0; i < kCols; i++)
                xRaw[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 1.4);
            Strixe2Container.TransformWht64Cpu(xRaw, xWht);

            float[] yCpu = new float[rows];
            float[] yDp4aPreWht = new float[rows];
            float[] yDp4aFusedWht = new float[rows];
            Strixe2Container.GemvHtq2Cpu(q2, sc, xWht, yCpu, rows, kCols);
            exec.GemvStrixe2Htq2Dp4a(q2, sc, xWht, yDp4aPreWht, rows, kCols, inputAlreadyWht64: true);
            exec.GemvStrixe2Htq2Dp4a(q2, sc, xRaw, yDp4aFusedWht, rows, kCols, inputAlreadyWht64: false);

            double cosPre = ComputeCosSim(yCpu, yDp4aPreWht, out bool nfPre);
            double cosFused = ComputeCosSim(yCpu, yDp4aFusedWht, out bool nfFused);
            _output.WriteLine($"HTQ2-DP4A Parity ({rows}x{kCols}) on {gpu.DeviceName}: cosPreWht={cosPre:F8} nf={nfPre} | cosFusedWht={cosFused:F8} nf={nfFused}");

            Assert.False(nfPre);
            Assert.False(nfFused);
            Assert.True(cosPre >= 0.9999, $"Expected cosPre >= 0.9999 for {rows}x{kCols}, got {cosPre}");
            Assert.True(cosFused >= 0.9999, $"Expected cosFused >= 0.9999 for {rows}x{kCols}, got {cosFused}");
        }

        // 2. Live cold-DRAM speedup gate (14336x4096 cold expert matrix = 16.5 MiB payload)
        const int bRows = 14336;
        const int bK = 4096;
        byte[] bQ2 = new byte[bRows * (bK >> 2)];
        ushort[] bSc = new ushort[bRows * (bK >> 6)];
        rng.NextBytes(bQ2);
        for (int i = 0; i < bSc.Length; i++)
            bSc[i] = BitConverter.HalfToUInt16Bits((Half)(0.02f + (float)rng.NextDouble() * 0.08f));
        float[] bX = new float[bK];
        for (int i = 0; i < bK; i++)
            bX[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 1.2);

        var (legUs, dpUs, speedup, physGbs, cosBench, maxAbs, nonFin) =
            exec.BenchmarkHtq2LegacyVsDp4a(bQ2, bSc, bX, bRows, bK, warmupIters: 4, measureIters: 20);
        _output.WriteLine($"LIVE {gpu.DeviceName} ({gpu.ArchString}) HTQ2 14336x4096 Cold-DRAM: Legacy={legUs:F1} us -> DP4A={dpUs:F1} us | Speedup={speedup:F2}x | PhysBW={physGbs:F1} GB/s (Q4eq={physGbs * 2.0:F1} GB/s) | cosSim={cosBench:F8} maxAbs={maxAbs:F5} nonFin={nonFin}");

        Assert.False(nonFin);
        Assert.True(cosBench >= 0.9999, $"Expected cosSim >= 0.9999, got {cosBench}");
        Assert.True(speedup >= 3.0, $"Expected >= 3.0x speedup over legacy HTQ2, got {speedup:F2}x");
    }

    [Fact]
    public void CudaDrafterL2Pinning_ClampsOnAdaHardware_GracefulNoOpOnZeroCap_AndRunsCooperativeStages()
    {
        if (!GpuContext.IsSupported) return;

        using var gpu = new GpuContext(0);
        using var pinning = new CudaDrafterL2Pinning(gpu);
        CudaL2CacheInfo info = pinning.CacheInfo;
        _output.WriteLine($"Device={gpu.DeviceName} ({gpu.ArchString}) L2={info.L2CacheBytes / 1048576.0:F2} MiB MaxPersist={info.MaxPersistingL2Bytes / 1048576.0:F2} MiB MaxWindow={info.MaxAccessPolicyWindowBytes / 1048576.0:F2} MiB Coop={info.SupportsCooperativeLaunch}");

        Assert.True(info.L2CacheBytes > 0);

        // 1. Hardware-clamped L2 persistence test (both <= budget and > budget, plus graceful no-op when MaxPersist == 0!)
        long testArenaBytes = info.SupportsPersistingL2
            ? Math.Min(info.MaxPersistingL2Bytes + (16L * 1024 * 1024), 48L * 1024 * 1024)
            : 4L * 1024 * 1024;
        IntPtr dArena = gpu.AllocateDevice((nuint)testArenaBytes);
        try
        {
            var spec = pinning.PinWeightArena(dArena, testArenaBytes, requestedHitRatio: 1.0f, L2ClampMode.TruncateWindow);
            if (info.SupportsPersistingL2)
            {
                Assert.True(spec.Enabled);
                Assert.True(spec.EffectivePersistingBytes <= info.MaxPersistingL2Bytes);
                Assert.True(spec.PersistReserveBytes <= info.MaxPersistingL2Bytes);
                CuDriver.Check(CuDriver.CtxGetLimit(out nuint gotLimit, CuDriver.CU_LIMIT_PERSISTING_L2_CACHE_SIZE), "CtxGetLimit");
                Assert.True((long)gotLimit <= info.MaxPersistingL2Bytes);
                _output.WriteLine($"Pinned drafter arena ({testArenaBytes / 1048576.0:F2} MiB req -> {spec.WindowBytes / 1048576.0:F2} MiB clamped @ hr={spec.HitRatio:F3}, reserve={gotLimit / 1048576.0:F2} MiB <= {info.MaxPersistingL2Bytes / 1048576.0:F2} MiB)");

                pinning.Unpin(resetContextLimit: true);
                CuDriver.Check(CuDriver.CtxGetLimit(out nuint resetLimit, CuDriver.CU_LIMIT_PERSISTING_L2_CACHE_SIZE), "CtxGetLimit(reset)");
                Assert.Equal((nuint)0, resetLimit);
            }
            else
            {
                Assert.False(spec.Enabled);
                _output.WriteLine("Graceful no-op verified on GPU with MaxPersistingL2Bytes == 0.");
            }
        }
        finally
        {
            gpu.FreeDevice(dArena);
        }

        // 2. Cooperative multi-stage drafter kernel exact parity vs CPU reference
        if (pinning.SupportsCooperativeStages)
        {
            const int n = 65_536;
            const int stages = 12;
            var rng = new Random(42);
            float[] input = new float[n];
            for (int i = 0; i < n; i++) input[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            float[] scales = new float[stages];
            float[] biases = new float[stages];
            for (int s = 0; s < stages; s++)
            {
                scales[s] = 0.92f + 0.01f * (s % 5);
                biases[s] = 0.005f * (s - 6);
            }

            float[] cpuA = (float[])input.Clone();
            float[] cpuB = new float[n];
            for (int s = 0; s < stages; s++)
            {
                float[] src = (s & 1) == 0 ? cpuA : cpuB;
                float[] dst = (s & 1) == 0 ? cpuB : cpuA;
                for (int i = 0; i < n; i++)
                {
                    int nb = (i + 1 < n) ? i + 1 : 0;
                    dst[i] = MathF.FusedMultiplyAdd(0.75f * src[i] + 0.25f * src[nb], scales[s], biases[s]);
                }
            }
            float[] cpuRef = (stages & 1) == 1 ? cpuB : cpuA;

            float[] gpuOut = new float[n];
            var gridSpec = pinning.RunCooperativeDrafterStages(input, scales, biases, gpuOut);
            double cos = ComputeCosSim(cpuRef, gpuOut, out bool nonFin);
            float maxAbs = 0f;
            for (int i = 0; i < n; i++) maxAbs = MathF.Max(maxAbs, MathF.Abs(cpuRef[i] - gpuOut[i]));
            _output.WriteLine($"Cooperative Drafter Stages ({stages}x cross-CTA grid.sync, {n} elems, grid={gridSpec.TotalBlocks}/{gridSpec.MaxResidentBlocks}): cosSim={cos:F8} maxAbs={maxAbs:E2} nonFin={nonFin}");

            Assert.False(nonFin);
            Assert.True(cos >= 0.999999, $"Expected cosSim >= 0.999999, got {cos}");
            Assert.True(maxAbs <= 1e-4f, $"Expected maxAbs <= 1e-4, got {maxAbs}");
        }
    }

    private static double ComputeCosSim(ReadOnlySpan<float> a, ReadOnlySpan<float> b, out bool hasNonFinite)
    {
        double dot = 0, na = 0, nb = 0;
        hasNonFinite = false;
        for (int i = 0; i < a.Length; i++)
        {
            if (!float.IsFinite(a[i]) || !float.IsFinite(b[i])) { hasNonFinite = true; continue; }
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return dot / (Math.Sqrt(na * nb) + 1e-30);
    }
}
