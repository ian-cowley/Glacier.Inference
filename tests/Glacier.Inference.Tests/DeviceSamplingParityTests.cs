using System;
using System.Collections.Generic;
using Glacier.Inference.Gpu;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tests.VulkanE2E;
using Xunit;

namespace Glacier.Inference.Tests;

public unsafe class DeviceSamplingParityTests
{
    private static float[] BuildTestLogits(int vocabSize, int seed)
    {
        var rng = new Random(seed);
        var logits = new float[vocabSize];
        for (int i = 0; i < vocabSize; i++)
        {
            logits[i] = (float)(rng.NextDouble() * 12.0 - 15.0);
        }
        return logits;
    }

    [Fact]
    public void CpuShortlistHelper_MatchesSampler_GreedyAndStochastic()
    {
        const int vocab = 65536;
        float[] baseLogits = BuildTestLogits(vocab, seed: 101);
        baseLogits[17] = 5.5f;
        baseLogits[4096] = 5.5f; // Tie: lower index (17) must win greedy.
        baseLogits[123] = float.NaN;
        baseLogits[2048] = float.PositiveInfinity; // Sanitized to 1e4f by Sampler.SanitizeLogits.

        var greedyOpts = new SamplingOptions { Temperature = 0f, TopK = 1, RepetitionPenalty = 1.2f };
        int[] recent = [2048, 17, 42, 42, 42];

        var cpuCopy = (float[])baseLogits.Clone();
        int cpuTok = new Sampler(seed: 777).Sample(cpuCopy, greedyOpts, recent);

        // Emulate sanitized + rep-penalized GPU logits and extract exact shortlist.
        var sanitized = (float[])baseLogits.Clone();
        Sampler.SanitizeLogits(sanitized);
        Span<int> unique = stackalloc int[64];
        Sampler.PrepareRepetitionPenaltyWindow(greedyOpts, recent, vocab, out float effPen, unique, out int repCount);
        for (int i = 0; i < repCount; i++)
        {
            int tid = unique[i];
            sanitized[tid] = sanitized[tid] > 0f ? sanitized[tid] / effPen : sanitized[tid] * effPen;
        }
        Assert.Equal(2048, cpuTok);

        // Now remove +Inf and test stochastic Temp/TopK/TopP parity against SampleFromShortlist.
        baseLogits[2048] = 5.5f;
        baseLogits[99] = 4.9f;
        baseLogits[512] = 4.3f;
        baseLogits[1001] = 3.7f;
        var stochOpts = new SamplingOptions { Temperature = 0.7f, TopK = 40, TopP = 0.9f, RepetitionPenalty = 1.15f };

        for (int s = 1; s <= 10; s++)
        {
            var c1 = (float[])baseLogits.Clone();
            int tokRef = new Sampler(seed: s).Sample(c1, stochOpts, recent);

            var c2 = (float[])baseLogits.Clone();
            Sampler.SanitizeLogits(c2);
            Sampler.PrepareRepetitionPenaltyWindow(stochOpts, recent, vocab, out float pen2, unique, out int rc2);
            for (int i = 0; i < rc2; i++)
            {
                int tid = unique[i];
                c2[tid] = c2[tid] > 0f ? c2[tid] / pen2 : c2[tid] * pen2;
            }
            float maxL = float.NegativeInfinity;
            for (int i = 0; i < vocab; i++) if (c2[i] > maxL) maxL = c2[i];
            float cutoff = maxL - 23.0f * stochOpts.Temperature;
            var ids = new List<int>();
            var vals = new List<float>();
            for (int i = 0; i < vocab; i++)
            {
                if (c2[i] >= cutoff)
                {
                    ids.Add(i);
                    vals.Add(c2[i]);
                }
            }
            int tokShortlist = new Sampler(seed: s).SampleFromShortlist(ids.ToArray(), vals.ToArray(), stochOpts);
            Assert.Equal(tokRef, tokShortlist);
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void VulkanDeviceSampler_MatchesCpuSampler_GreedyAndBatchArgmax()
    {
        const int vocab = 152064;
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        using var devSampler = new VulkanDeviceSampler(vk);

        float[] logits = BuildTestLogits(vocab, seed: 314);
        logits[512] = 6.25f;
        logits[90001] = 6.25f; // Tie -> 512 must win
        logits[1024] = float.NaN;
        logits[150000] = float.PositiveInfinity; // becomes 1e4f; if penalized, let's test both!

        var gLogits = vk.AllocDeviceOnly((long)vocab * sizeof(float));
        using (var up = _Upload(vk, logits))
        {
            vk.Begin();
            vk.CopyBuffer(up, gLogits);
            vk.SubmitAndWait();
        }

        var greedyOpts = new SamplingOptions { Temperature = 0f, TopK = 1, RepetitionPenalty = 1.0f };
        int gpuGreedyInf = devSampler.SampleToken(gLogits, vocab, greedyOpts, ReadOnlySpan<int>.Empty, new Sampler(0));
        int cpuGreedyInf = new Sampler(0).Sample((float[])logits.Clone(), greedyOpts);
        Assert.Equal(cpuGreedyInf, gpuGreedyInf);

        // Now with repetition penalty removing 150000 below threshold or lowering it, and clear +Inf
        logits[150000] = 1.0f;
        using (var up = _Upload(vk, logits))
        {
            vk.Begin();
            vk.CopyBuffer(up, gLogits);
            vk.SubmitAndWait();
        }
        int gpuTie = devSampler.SampleToken(gLogits, vocab, greedyOpts, ReadOnlySpan<int>.Empty, new Sampler(0));
        Assert.Equal(512, gpuTie);

        int[] recent = [512, 512, 512];
        var repOpts = new SamplingOptions { Temperature = 0f, TopK = 1, RepetitionPenalty = 1.3f, EnableReasoningLoopGuard = true };
        int cpuRep = new Sampler(0).Sample((float[])logits.Clone(), repOpts, recent);
        int gpuRep = devSampler.SampleToken(gLogits, vocab, repOpts, recent, new Sampler(0));
        Assert.Equal(cpuRep, gpuRep);

        // Stochastic Temp/TopK/TopP parity using same RNG seed
        var stochOpts = new SamplingOptions { Temperature = 0.7f, TopK = 40, TopP = 0.9f, RepetitionPenalty = 1.0f };
        using (var up = _Upload(vk, logits))
        {
            vk.Begin();
            vk.CopyBuffer(up, gLogits);
            vk.SubmitAndWait();
        }
        int cpuStoch = new Sampler(seed: 99).Sample((float[])logits.Clone(), stochOpts);
        int gpuStoch = devSampler.SampleToken(gLogits, vocab, stochOpts, ReadOnlySpan<int>.Empty, new Sampler(seed: 99));
        Assert.Equal(cpuStoch, gpuStoch);

        // Batch ArgMax across 4 slots
        const int batch = 4;
        float[] batchLogits = new float[batch * vocab];
        int[] expected = [7, 65537, 131072, 152063];
        for (int b = 0; b < batch; b++)
        {
            Array.Fill(batchLogits, -8.0f, b * vocab, vocab);
            batchLogits[b * vocab + expected[b]] = 4.2f;
        }
        var gBatch = vk.AllocDeviceOnly((long)batchLogits.Length * sizeof(float));
        using (var upB = _Upload(vk, batchLogits))
        {
            vk.Begin();
            vk.CopyBuffer(upB, gBatch);
            vk.SubmitAndWait();
        }
        int[] actual = new int[batch];
        devSampler.ArgMaxBatch(gBatch, batch, vocab, actual);
        Assert.Equal(expected, actual);
    }

    [CudaFact]
    [Trait("Hardware", "Gpu")]
    public void CudaDeviceSampler_MatchesCpuSampler_GreedyStochasticAndBatchArgmax()
    {
        const int vocab = 152064;
        using var ctx = new GpuContext(0);
        ctx.MakeCurrent();
        byte[] cubin = KernelCompiler.GetOrCompileKernels(ctx.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");
        CuDriver.Check(CuDriver.StreamCreate(out IntPtr stream, 0), "StreamCreate");
        IntPtr dLogits = IntPtr.Zero;
        IntPtr dBatch = IntPtr.Zero;
        try
        {
            using var devSampler = new CudaDeviceSampler(ctx, module, stream);
            dLogits = ctx.AllocateDevice((nuint)(vocab * sizeof(float)));

            float[] logits = BuildTestLogits(vocab, seed: 2718);
            logits[333] = 7.5f;
            logits[100001] = 7.5f; // Tie -> 333 must win
            logits[77] = float.NaN;
            fixed (float* p = logits)
                CuDriver.Check(CuDriver.MemcpyHtoD(dLogits, (IntPtr)p, (nuint)(vocab * sizeof(float))), "HtoD(logits)");

            var greedyOpts = new SamplingOptions { Temperature = 0f, TopK = 1, RepetitionPenalty = 1.0f };
            int cpuTie = new Sampler(0).Sample((float[])logits.Clone(), greedyOpts);
            int gpuTie = devSampler.SampleToken(dLogits, vocab, greedyOpts, ReadOnlySpan<int>.Empty, new Sampler(0));
            Assert.Equal(333, cpuTie);
            Assert.Equal(cpuTie, gpuTie);

            int[] recent = [333, 333, 333];
            var repOpts = new SamplingOptions { Temperature = 0f, TopK = 1, RepetitionPenalty = 1.3f, EnableReasoningLoopGuard = true };
            int cpuRep = new Sampler(0).Sample((float[])logits.Clone(), repOpts, recent);
            int gpuRep = devSampler.SampleToken(dLogits, vocab, repOpts, recent, new Sampler(0));
            Assert.Equal(cpuRep, gpuRep);

            // Reset logits and verify stochastic sampling parity
            fixed (float* p = logits)
                CuDriver.Check(CuDriver.MemcpyHtoD(dLogits, (IntPtr)p, (nuint)(vocab * sizeof(float))), "HtoD(logits2)");
            var stochOpts = new SamplingOptions { Temperature = 0.7f, TopK = 40, TopP = 0.9f, RepetitionPenalty = 1.0f };
            int cpuStoch = new Sampler(seed: 123).Sample((float[])logits.Clone(), stochOpts);
            int gpuStoch = devSampler.SampleToken(dLogits, vocab, stochOpts, ReadOnlySpan<int>.Empty, new Sampler(seed: 123));
            Assert.Equal(cpuStoch, gpuStoch);

            // Batch ArgMax across 4 slots
            const int batch = 4;
            float[] batchLogits = new float[batch * vocab];
            int[] expected = [5, 50000, 120000, 152063];
            for (int b = 0; b < batch; b++)
            {
                Array.Fill(batchLogits, -10.0f, b * vocab, vocab);
                batchLogits[b * vocab + expected[b]] = 3.5f;
            }
            dBatch = ctx.AllocateDevice((nuint)((long)batchLogits.Length * sizeof(float)));
            fixed (float* pB = batchLogits)
                CuDriver.Check(CuDriver.MemcpyHtoD(dBatch, (IntPtr)pB, (nuint)((long)batchLogits.Length * sizeof(float))), "HtoD(batch)");
            int[] actual = new int[batch];
            devSampler.ArgMaxBatch(dBatch, batch, vocab, actual);
            Assert.Equal(expected, actual);
        }
        finally
        {
            if (dBatch != IntPtr.Zero) ctx.FreeDevice(dBatch);
            if (dLogits != IntPtr.Zero) ctx.FreeDevice(dLogits);
            CuDriver.StreamDestroy(stream);
            CuDriver.ModuleUnload(module);
        }
    }

    private sealed class TempBuf : IDisposable
    {
        public readonly VulkanCompute.GBuf Buf;
        public TempBuf(VulkanCompute.GBuf buf) => Buf = buf;
        public void Dispose() { }
        public static implicit operator VulkanCompute.GBuf(TempBuf t) => t.Buf;
    }

    private static TempBuf _Upload(VulkanCompute vk, float[] data)
    {
        fixed (float* p = data) return new TempBuf(vk.AllocFrom(p, (long)data.Length * sizeof(float)));
    }
}
