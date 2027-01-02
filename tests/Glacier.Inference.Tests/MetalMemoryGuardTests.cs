// <copyright file="MetalMemoryGuardTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Tests;

using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Quant;
using Xunit;
using Xunit.Abstractions;

public sealed class MetalMemoryGuardTests
{
    private readonly ITestOutputHelper _output;

    public MetalMemoryGuardTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void ComputeSafeWorkingSetBudget_MatchesExpectedHeadroom()
    {
        // Apple M6 32 GiB UMA: recommended = 24.96 GiB -> 78% = ~19.47 GiB (vs 32 - 6 = 26 GiB)
        ulong m6Rec = 26_800_603_136UL;
        ulong m6Phys = 32UL << 30;
        ulong m6Budget = MetalContext.ComputeSafeWorkingSetBudget(m6Rec, m6Phys);
        Assert.InRange(m6Budget, (ulong)(m6Rec * 0.77), (ulong)(m6Rec * 0.79));
        Assert.True(m6Budget < m6Phys - (6UL << 30));

        // 16 GiB Mac: recommended = 12 GiB -> 78% = 9.36 GiB <= 16 - 6 = 10 GiB
        ulong m16Rec = 12UL << 30;
        ulong m16Phys = 16UL << 30;
        ulong m16Budget = MetalContext.ComputeSafeWorkingSetBudget(m16Rec, m16Phys);
        Assert.True(m16Budget <= 10UL << 30);

        // 8 GiB Mac: 8 - 6 = 2 GiB caps the 78% working set
        ulong m8Rec = 6UL << 30;
        ulong m8Phys = 8UL << 30;
        ulong m8Budget = MetalContext.ComputeSafeWorkingSetBudget(m8Rec, m8Phys);
        Assert.Equal(2UL << 30, m8Budget);
    }

    [Fact]
    public void NonAppleHost_DoesNotLoadMetalOrMachDylibs()
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return;

        Assert.False(MetalDriver.IsAvailable());
        Assert.False(MetalContext.IsSupported);
        Assert.False(MetalDriver.TryGetMacOsMemoryPressure(out _, out _, out _));
    }

    [Fact]
    public unsafe void MetalHardware_MemoryGuardAndPressureTelemetry()
    {
        if (!OperatingSystem.IsMacOS() || !MetalContext.IsSupported)
        {
            _output.WriteLine("Skipping live Metal memory guard test (not macOS Metal host).");
            return;
        }

        Assert.True(MetalDriver.TryGetMacOsMemoryPressure(out ulong avail, out ulong wired, out ulong phys));
        Assert.True(phys >= 8UL << 30);
        Assert.True(avail > 0);
        _output.WriteLine($"[MEM] phys={phys / (1024.0 * 1024.0 * 1024.0):F2} GiB, avail={avail / (1024.0 * 1024.0 * 1024.0):F2} GiB, wired={wired / (1024.0 * 1024.0 * 1024.0):F2} GiB");

        using var ctx = new MetalContext(0);
        _output.WriteLine($"[MEM] {ctx.GetMemoryTelemetrySummary()}");
        Assert.True(ctx.SafeWorkingSetBudgetBytes > 0);
        Assert.True(ctx.SafeWorkingSetBudgetBytes <= ctx.TotalVramBytes);

        // Small 4 MiB allocation succeeds and reflects in tracked + device counters
        nuint fourMiB = 4u * 1024u * 1024u;
        Assert.True(ctx.TryAllocateSlice(fourMiB, out MetalBufferSlice small, out string? okReason), okReason);
        try
        {
            Assert.False(small.IsEmpty);
            Assert.True(ctx.TrackedAllocatedBytes >= fourMiB);
            Assert.True(ctx.CurrentAllocatedBytes > 0);
            _output.WriteLine($"[MEM] After 4 MiB alloc: {ctx.GetMemoryTelemetrySummary()}");
        }
        finally
        {
            ctx.FreeDevice(small.ContentsPtr);
        }

        // Oversized request exceeding safe budget MUST fail cleanly BEFORE wiring memory
        nuint overBudget = checked((nuint)(ctx.SafeWorkingSetBudgetBytes + (64UL << 20)));
        Assert.False(ctx.TryAllocateSlice(overBudget, out MetalBufferSlice denied, out string? denyReason));
        Assert.True(denied.IsEmpty);
        Assert.False(string.IsNullOrWhiteSpace(denyReason));
        _output.WriteLine($"[MEM] Cleanly denied over-budget alloc: {denyReason}");

        Assert.Throws<InsufficientMemoryException>(() => ctx.AllocateSlice(overBudget));
    }

    [Fact]
    public unsafe void MetalHardware_MppQ5K_GemmAndHalfXParity()
    {
        if (!OperatingSystem.IsMacOS() || !MetalContext.IsSupported)
        {
            _output.WriteLine("Skipping live Metal MPP Q5_K parity test (not macOS Metal host).");
            return;
        }

        using var ctx = new MetalContext(0);
        using var inf = new MetalInferenceKernels(ctx);
        if (!inf.HasMppMatMul)
        {
            _output.WriteLine("Host does not expose Metal 4 MPP matmul2d; skipping MPP Q5_K parity check.");
            return;
        }

        const int m = 64, rows = 128, cols = 256;
        var rng = new Random(1337);

        // Build valid synthetic Q5_K weight blocks (176 bytes per 256 elems)
        byte[] wBytes = new byte[rows * (cols / 256) * 176];
        for (int r = 0; r < rows; r++)
        {
            int off = r * 176;
            BitConverter.TryWriteBytes(wBytes.AsSpan(off, 2), (Half)0.03125f);
            BitConverter.TryWriteBytes(wBytes.AsSpan(off + 2, 2), (Half)0.015625f);
            for (int i = 0; i < 12; i++) wBytes[off + 4 + i] = (byte)(1 + (r + i) % 15);
            for (int i = 0; i < 32; i++) wBytes[off + 16 + i] = (byte)rng.Next(0, 256);
            for (int i = 0; i < 128; i++) wBytes[off + 48 + i] = (byte)rng.Next(0, 256);
        }

        float[] wF32 = new float[rows * cols];
        fixed (byte* pw = wBytes)
        fixed (float* pf = wF32)
        {
            for (int r = 0; r < rows; r++)
                QuantKernels.DequantizeQ5_K((BlockQ5_K*)(pw + r * 176), pf + r * cols, cols);
        }

        float[] x = new float[m * cols];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        float[] bias = new float[rows];
        for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

        float[] refY = new float[m * rows];
        for (int mi = 0; mi < m; mi++)
        {
            for (int r = 0; r < rows; r++)
            {
                double acc = bias[r];
                for (int c = 0; c < cols; c++)
                    acc += (double)x[mi * cols + c] * wF32[r * cols + c];
                refY[mi * rows + r] = (float)acc;
            }
        }

        MetalBufferSlice dW = ctx.AllocateSlice((nuint)wBytes.Length);
        MetalBufferSlice dX = ctx.AllocateSlice((nuint)(x.Length * sizeof(float)));
        MetalBufferSlice dXH = ctx.AllocateSlice((nuint)(x.Length * sizeof(ushort)));
        MetalBufferSlice dB = ctx.AllocateSlice((nuint)(bias.Length * sizeof(float)));
        MetalBufferSlice dY1 = ctx.AllocateSlice((nuint)(refY.Length * sizeof(float)));
        MetalBufferSlice dY2 = ctx.AllocateSlice((nuint)(refY.Length * sizeof(float)));
        try
        {
            wBytes.AsSpan().CopyTo(new Span<byte>((void*)dW.ContentsPtr, wBytes.Length));
            x.AsSpan().CopyTo(new Span<float>((void*)dX.ContentsPtr, x.Length));
            bias.AsSpan().CopyTo(new Span<float>((void*)dB.ContentsPtr, bias.Length));

            ctx.BeginBatch();
            inf.LinearGemm(GgufType.Q5_K, dW, dX, dB, dY1, m, rows, cols, hasBias: true, useFp16TensorCore: true);
            inf.FloatToHalf(dX, dXH, (uint)x.Length);
            Assert.True(inf.TryLinearGemmHalfX(GgufType.Q5_K, dW, dXH, dB, dY2, m, rows, cols, hasBias: true));
            ctx.EndBatchAndWait();

            var y1 = new Span<float>((void*)dY1.ContentsPtr, refY.Length);
            var y2 = new Span<float>((void*)dY2.ContentsPtr, refY.Length);
            double dot1 = 0, n1 = 0, dot2 = 0, n2 = 0, nr = 0;
            float maxErr1 = 0, maxErr2 = 0;
            for (int i = 0; i < refY.Length; i++)
            {
                Assert.True(float.IsFinite(y1[i]) && float.IsFinite(y2[i]));
                double r = refY[i];
                nr += r * r;
                dot1 += r * y1[i]; n1 += (double)y1[i] * y1[i];
                dot2 += r * y2[i]; n2 += (double)y2[i] * y2[i];
                maxErr1 = Math.Max(maxErr1, MathF.Abs(y1[i] - refY[i]));
                maxErr2 = Math.Max(maxErr2, MathF.Abs(y2[i] - refY[i]));
            }
            double cos1 = dot1 / (Math.Sqrt(nr) * Math.Sqrt(n1) + 1e-12);
            double cos2 = dot2 / (Math.Sqrt(nr) * Math.Sqrt(n2) + 1e-12);
            _output.WriteLine($"[PARITY] MPP Q5_K F32X: cos={cos1:F6}, maxAbsErr={maxErr1:E3}; F16X: cos={cos2:F6}, maxAbsErr={maxErr2:E3}");
            Assert.True(cos1 >= 0.9999, $"Q5_K F32X cosine too low: {cos1}");
            Assert.True(cos2 >= 0.9999, $"Q5_K F16X cosine too low: {cos2}");
        }
        finally
        {
            ctx.FreeDevice(dY2.ContentsPtr);
            ctx.FreeDevice(dY1.ContentsPtr);
            ctx.FreeDevice(dB.ContentsPtr);
            ctx.FreeDevice(dXH.ContentsPtr);
            ctx.FreeDevice(dX.ContentsPtr);
            ctx.FreeDevice(dW.ContentsPtr);
        }
    }
}
