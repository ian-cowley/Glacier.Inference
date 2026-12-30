using System;
using System.IO;
using Glacier.Inference.Continuum;
using Xunit;

namespace Glacier.Inference.Tests;

public sealed class TttE2eAndContextBenchmarkTests
{
    [Fact]
    public void TttE2e_ChunkedUpdate_ReducesLoss_AndBoundsSwaRingMemory()
    {
        const int dim = 16;
        const int window = 64;
        const int chunk = 16;
        var proto = new TttE2eSlidingWindowPrototype(new TttE2eConfig
        {
            HiddenDim = dim,
            LoraRank = 4,
            LoraAlpha = 8.0f,
            SlidingWindowSize = window,
            ChunkSize = chunk,
            LearningRate = 0.15f,
            TargetModelParamCount = 4_000_000_000L,
            Seed = 11
        });

        float[] inputs = new float[chunk * dim];
        float[] targets = new float[chunk * dim];
        for (int t = 0; t < chunk; t++)
        {
            for (int d = 0; d < dim; d++)
            {
                inputs[t * dim + d] = (d == 0) ? 1.0f : 0.1f * ((t + d) % 3);
                targets[t * dim + d] = inputs[t * dim + d] + ((d == 1) ? 0.5f : 0.0f);
            }
        }

        long initialResidentBytes = proto.ResidentStateBytes;
        var r0 = proto.IngestChunk(inputs, targets);
        Assert.True(r0.LossAfter < r0.LossBefore, $"Expected loss decrease, got {r0.LossBefore:F4} -> {r0.LossAfter:F4}.");

        // Ingest 10 more chunks (> window size) and verify SWA ring stays bounded
        for (int c = 0; c < 10; c++)
        {
            var r = proto.IngestChunk(inputs, targets);
            Assert.True(float.IsFinite(r.LossAfter));
            Assert.True(float.IsFinite(r.GradientNorm));
        }

        Assert.Equal(window, proto.SlidingWindowOccupancy);
        Assert.Equal(initialResidentBytes, proto.ResidentStateBytes);
        Assert.Equal(11 * chunk, proto.TotalTokensSeen);

        float[] output = new float[dim];
        proto.ForwardToken(inputs.AsSpan(0, dim), output);
        foreach (float v in output) Assert.True(float.IsFinite(v));
    }

    [Fact]
    public void TttE2e_Enforces4BModelCap_AndActivationCheckpointingReducesPeakMemory()
    {
        Assert.Throws<InvalidOperationException>(() => new TttE2eSlidingWindowPrototype(new TttE2eConfig
        {
            TargetModelParamCount = 35_000_000_000L,
            EnforceMaxModelParams = true
        }));

        var unckpt = new TttE2eSlidingWindowPrototype(new TttE2eConfig { HiddenDim = 32, ChunkSize = 32, EnableActivationCheckpointing = false });
        var ckpt = new TttE2eSlidingWindowPrototype(new TttE2eConfig { HiddenDim = 32, ChunkSize = 32, EnableActivationCheckpointing = true });

        float[] x = new float[32 * 32];
        float[] y = new float[32 * 32];
        unckpt.IngestChunk(x, y);
        ckpt.IngestChunk(x, y);

        Assert.True(ckpt.PeakActivationBytes < unckpt.PeakActivationBytes);
    }

    [Fact]
    public void TttE2e_RejectsNonFiniteChunkInputs()
    {
        var proto = new TttE2eSlidingWindowPrototype(new TttE2eConfig { HiddenDim = 16, ChunkSize = 4 });
        float[] x = new float[16];
        float[] y = new float[16];
        x[2] = float.NaN;
        Assert.Throws<InvalidDataException>(() => proto.IngestChunk(x, y));
    }

    [Fact]
    public void BenchmarkHarness_ProducesSideBySideTable_ComparingTttHopeAndHorizonKv()
    {
        var report = ContextToWeightsBenchmarkHarness.RunComparativeBenchmark(
            dimension: 16,
            shortTokens: 512,
            longTokens: 2048,
            evalQueries: 8,
            seed: 42);

        Assert.Equal(3, report.Rows.Count);
        foreach (var row in report.Rows)
        {
            Assert.True(double.IsFinite(row.Latency32KMs) && row.Latency32KMs >= 0);
            Assert.True(double.IsFinite(row.Latency128KMs) && row.Latency128KMs >= 0);
            Assert.True(double.IsFinite(row.LatencySlopeUsPer1K));
            Assert.True(double.IsFinite(row.PeakMemoryMB) && row.PeakMemoryMB > 0);
            Assert.InRange(row.ConventionAccuracy, 0.0, 1.0);
            Assert.InRange(row.VerbatimNeedleRecall, 0.0, 1.0);
        }

        string md = report.FormatMarkdownTable();
        Assert.Contains("TTT-E2E", md);
        Assert.Contains("HOPE Continuum", md);
        Assert.Contains("HorizonKV (Pillar 24 TQ3)", md);
        Assert.Contains("pillar24-schema-analytical", md);
    }
}
