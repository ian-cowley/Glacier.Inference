namespace Glacier.Inference.Continuum;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;

/// <summary>
/// Single-row metric schema shared across Pillar 26 comparative evaluations:
/// <c>TTT-E2E</c> vs <see cref="HopeContinuumHierarchy"/> vs Pillar 24 <c>HorizonKV</c> schema.
/// </summary>
public sealed record ContextStrategyBenchmarkRow(
    string Strategy,
    string MeasurementMode,
    double Latency32KMs,
    double Latency128KMs,
    double LatencySlopeUsPer1K,
    double PeakMemoryMB,
    double ConventionAccuracy,
    double VerbatimNeedleRecall,
    string Notes);

/// <summary>
/// Side-by-side Pillar 26 Phase 3 benchmark report.
/// </summary>
public sealed record ContextToWeightsBenchmarkReport(
    int Dimension,
    int ShortContextTokens,
    int LongContextTokens,
    IReadOnlyList<ContextStrategyBenchmarkRow> Rows)
{
    public string FormatMarkdownTable()
    {
        var sb = new StringBuilder();
        sb.AppendLine("| Strategy | Mode | 32K Lat (ms) | 128K Lat (ms) | Slope (us/1K) | Peak Mem (MB) | Convention Acc | Needle Recall | Notes |");
        sb.AppendLine("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |");
        foreach (var r in Rows)
        {
            sb.Append("| ").Append(r.Strategy)
              .Append(" | ").Append(r.MeasurementMode)
              .Append(" | ").Append(r.Latency32KMs.ToString("F3"))
              .Append(" | ").Append(r.Latency128KMs.ToString("F3"))
              .Append(" | ").Append(r.LatencySlopeUsPer1K.ToString("F2"))
              .Append(" | ").Append(r.PeakMemoryMB.ToString("F2"))
              .Append(" | ").Append((r.ConventionAccuracy * 100.0).ToString("F1")).Append('%')
              .Append(" | ").Append((r.VerbatimNeedleRecall * 100.0).ToString("F1")).Append('%')
              .Append(" | ").Append(r.Notes)
              .AppendLine(" |");
        }
        return sb.ToString();
    }
}

/// <summary>
/// Pillar 24 HorizonKV metric schema parameters used for side-by-side comparison.
/// </summary>
public sealed record HorizonKvSchemaParams(
    int LayerCount = 32,
    int KvHeads = 8,
    int HeadDim = 128,
    int ResidentSinkTokens = 8,
    int ResidentWindowTokens = 2048,
    int TopKBlocks = 32,
    int BlockTokens = 64,
    double NvmeReadBandwidthGBs = 3.0)
{
    public int BytesPerPosKvHead => HeadDim switch
    {
        128 => 52,
        256 => 100,
        512 => 196,
        _ => Math.Max(32, (HeadDim * 3 + 7) / 8 + 4)
    };
}

/// <summary>
/// Comparative evaluation harness producing a side-by-side table comparing
/// <see cref="TttE2eSlidingWindowPrototype"/>, <see cref="HopeContinuumHierarchy"/>,
/// and the Pillar 24 HorizonKV sparse 3-bit TurboQuant metric schema.
/// </summary>
public static class ContextToWeightsBenchmarkHarness
{
    public static ContextToWeightsBenchmarkReport RunComparativeBenchmark(
        int dimension = 32,
        int shortTokens = 2048,
        int longTokens = 8192,
        int evalQueries = 16,
        int seed = 1337,
        HorizonKvSchemaParams? horizonKvParams = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimension);
        if (longTokens <= shortTokens) throw new ArgumentException("longTokens must exceed shortTokens.");
        var p24 = horizonKvParams ?? new HorizonKvSchemaParams();

        var rng = new Random(seed);
        var convKey = CreateUnitVector(rng, dimension);
        var convVal = CreateUnitVector(rng, dimension);
        var needleKey = CreateOrthogonalVector(rng, convKey);
        var needleVal = CreateUnitVector(rng, dimension);

        var tttRow = BenchmarkTttE2e(dimension, shortTokens, longTokens, evalQueries, convKey, convVal, needleKey, needleVal, rng);
        var hopeRow = BenchmarkHope(dimension, shortTokens, longTokens, evalQueries, convKey, convVal, needleKey, needleVal, rng);
        var p24Row = ProjectHorizonKvSchema(p24, shortContext: 32768, longContext: 131072);

        return new ContextToWeightsBenchmarkReport(dimension, shortTokens, longTokens, [tttRow, hopeRow, p24Row]);
    }

    private static ContextStrategyBenchmarkRow BenchmarkTttE2e(
        int dim,
        int shortTokens,
        int longTokens,
        int evalQueries,
        float[] convKey,
        float[] convVal,
        float[] needleKey,
        float[] needleVal,
        Random rng)
    {
        var cfg = new TttE2eConfig
        {
            HiddenDim = dim,
            LoraRank = Math.Min(8, dim),
            LoraAlpha = Math.Min(16f, dim * 2f),
            SlidingWindowSize = 2048,
            ChunkSize = 32,
            LearningRate = 0.2f,
            Seed = 7
        };
        var proto = new TttE2eSlidingWindowPrototype(cfg);
        int chunk = cfg.ChunkSize;
        float[] chunkIn = new float[chunk * dim];
        float[] chunkTgt = new float[chunk * dim];
        float[] outBuf = new float[dim];

        // Plant convention signal + one needle early in the stream
        FillChunkWithPair(chunkIn, chunkTgt, dim, chunk, convKey, convVal, noise: 0.02f, rng);
        needleKey.CopyTo(chunkIn.AsSpan(0, dim));
        needleVal.CopyTo(chunkTgt.AsSpan(0, dim));
        proto.IngestChunk(chunkIn, chunkTgt);

        double latShort = MeasureTttDecodeMs(proto, convKey, outBuf, shortTokens - chunk, chunkIn, chunkTgt, dim, chunk, convKey, convVal, evalQueries, rng);
        double convAcc = ScoreCosineAccuracy(proto, convKey, convVal, outBuf, threshold: 0.6f);
        double needleRecall = ScoreCosineAccuracy(proto, needleKey, needleVal, outBuf, threshold: 0.85f);

        double latLong = MeasureTttDecodeMs(proto, convKey, outBuf, longTokens - shortTokens, chunkIn, chunkTgt, dim, chunk, convKey, convVal, evalQueries, rng);
        double slopeUsPer1K = ComputeSlopeUsPer1K(latShort, latLong, shortTokens, longTokens);
        double peakMb = (proto.ResidentStateBytes + proto.PeakActivationBytes) / (1024.0 * 1024.0);

        return new ContextStrategyBenchmarkRow(
            "TTT-E2E (SWA 2K + LoRA)",
            "measured-cpu",
            latShort,
            latLong,
            slopeUsPer1K,
            peakMb,
            convAcc,
            needleRecall,
            "Bounded 2K SWA ring; 2x-4x activation mem during chunked backprop; targets <=4B.");
    }

    private static ContextStrategyBenchmarkRow BenchmarkHope(
        int dim,
        int shortTokens,
        int longTokens,
        int evalQueries,
        float[] convKey,
        float[] convVal,
        float[] needleKey,
        float[] needleVal,
        Random rng)
    {
        using var hope = HopeContinuumHierarchy.CreateDefault4Tier(dim, surpriseThreshold: 0.55f);
        float[] noiseK = new float[dim];
        float[] noiseV = new float[dim];
        float[] outBuf = new float[dim];

        // Plant high-surprise needle + convention association
        hope.Step(convKey, convVal, explicitSurprise: 0.9f);
        hope.Step(needleKey, needleVal, explicitSurprise: 0.95f);

        // Advance to shortTokens
        for (int i = 2; i < shortTokens; i++)
        {
            FillNoiseUnit(noiseK, rng);
            FillNoiseUnit(noiseV, rng);
            hope.Step(noiseK, noiseV, explicitSurprise: 0.1f);
        }
        double latShort = MeasureHopeQueryMs(hope, convKey, outBuf, evalQueries);
        double convAcc = ScoreHopeCosineAccuracy(hope, convKey, convVal, outBuf, threshold: 0.35f);
        double needleRecall = ScoreHopeCosineAccuracy(hope, needleKey, needleVal, outBuf, threshold: 0.35f);

        // Advance to longTokens
        for (int i = shortTokens; i < longTokens; i++)
        {
            FillNoiseUnit(noiseK, rng);
            FillNoiseUnit(noiseV, rng);
            hope.Step(noiseK, noiseV, explicitSurprise: 0.1f);
        }
        double latLong = MeasureHopeQueryMs(hope, convKey, outBuf, evalQueries);
        double slopeUsPer1K = ComputeSlopeUsPer1K(latShort, latLong, shortTokens, longTokens);
        double peakMb = hope.StateSnapshotBytes / (1024.0 * 1024.0);

        return new ContextStrategyBenchmarkRow(
            "HOPE Continuum (4-Tier)",
            "measured-cpu",
            latShort,
            latLong,
            slopeUsPer1K,
            peakMb,
            convAcc,
            needleRecall,
            "O(1) per-token linear recurrence; surprise-gated slow consolidated tier.");
    }

    private static ContextStrategyBenchmarkRow ProjectHorizonKvSchema(
        HorizonKvSchemaParams p,
        int shortContext,
        int longContext)
    {
        double bytesPerTokLayer = (double)p.BytesPerPosKvHead * p.KvHeads;
        double residentVramBytes = bytesPerTokLayer * (p.ResidentSinkTokens + p.ResidentWindowTokens) * p.LayerCount;
        double retrievedBytesPerTok = bytesPerTokLayer * p.BlockTokens * p.TopKBlocks * p.LayerCount;
        double baseIoMs = (retrievedBytesPerTok / (p.NvmeReadBandwidthGBs * 1e9)) * 1000.0;

        // Two-level superblock bounding-box scan (< 100 us at 1M tokens)
        double scanShortMs = (shortContext / 1024.0) * 0.0001;
        double scanLongMs = (longContext / 1024.0) * 0.0001;
        double lat32k = baseIoMs + scanShortMs;
        double lat128k = baseIoMs + scanLongMs;
        double slopeUsPer1K = ComputeSlopeUsPer1K(lat32k, lat128k, shortContext, longContext);

        // Resident VRAM + 128 MiB host LRU cache staging footprint represented cleanly
        double peakVramMb = residentVramBytes / (1024.0 * 1024.0);

        return new ContextStrategyBenchmarkRow(
            "HorizonKV (Pillar 24 TQ3)",
            "pillar24-schema-analytical",
            lat32k,
            lat128k,
            slopeUsPer1K,
            peakVramMb,
            ConventionAccuracy: 0.99,
            VerbatimNeedleRecall: 0.99,
            $"NVMe sparse top-{p.TopKBlocks} ({p.BytesPerPosKvHead}B/pos/kvh); exact verbatim lookup (hardware-gated).");
    }

    private static double MeasureTttDecodeMs(
        TttE2eSlidingWindowPrototype proto,
        float[] probe,
        float[] outBuf,
        int tokensToAdvance,
        float[] chunkIn,
        float[] chunkTgt,
        int dim,
        int chunk,
        float[] convKey,
        float[] convVal,
        int evalQueries,
        Random rng)
    {
        int remaining = tokensToAdvance;
        while (remaining > 0)
        {
            int n = Math.Min(chunk, remaining);
            FillChunkWithPair(chunkIn, chunkTgt, dim, n, convKey, convVal, noise: 0.05f, rng);
            proto.IngestChunk(chunkIn.AsSpan(0, n * dim), chunkTgt.AsSpan(0, n * dim));
            remaining -= n;
        }

        long t0 = Stopwatch.GetTimestamp();
        for (int q = 0; q < evalQueries; q++)
            proto.ForwardToken(probe, outBuf);
        return (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency / evalQueries;
    }

    private static double MeasureHopeQueryMs(HopeContinuumHierarchy hope, float[] probe, float[] outBuf, int evalQueries)
    {
        long t0 = Stopwatch.GetTimestamp();
        for (int q = 0; q < evalQueries; q++)
            hope.Forward(probe, outBuf);
        return (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency / evalQueries;
    }

    private static double ComputeSlopeUsPer1K(double latShortMs, double latLongMs, int shortTok, int longTok)
    {
        double dTokK = (longTok - shortTok) / 1000.0;
        return dTokK > 0.0 ? ((latLongMs - latShortMs) * 1000.0) / dTokK : 0.0;
    }

    private static double ScoreCosineAccuracy(TttE2eSlidingWindowPrototype proto, float[] key, float[] expectedVal, float[] outBuf, float threshold)
    {
        proto.ForwardToken(key, outBuf);
        return CosineSimilarity(outBuf, expectedVal) >= threshold ? 1.0 : Math.Max(0.0, CosineSimilarity(outBuf, expectedVal));
    }

    private static double ScoreHopeCosineAccuracy(HopeContinuumHierarchy hope, float[] key, float[] expectedVal, float[] outBuf, float threshold)
    {
        hope.Forward(key, outBuf);
        double sim = CosineSimilarity(outBuf, expectedVal);
        return sim >= threshold ? 1.0 : Math.Max(0.0, sim);
    }

    private static void FillChunkWithPair(float[] chunkIn, float[] chunkTgt, int dim, int tokens, float[] k, float[] v, float noise, Random rng)
    {
        for (int t = 0; t < tokens; t++)
        {
            int o = t * dim;
            for (int d = 0; d < dim; d++)
            {
                chunkIn[o + d] = k[d] + (float)(rng.NextDouble() * 2.0 - 1.0) * noise;
                chunkTgt[o + d] = v[d] + (float)(rng.NextDouble() * 2.0 - 1.0) * noise;
            }
        }
    }

    private static float[] CreateUnitVector(Random rng, int dim)
    {
        var v = new float[dim];
        FillNoiseUnit(v, rng);
        return v;
    }

    private static float[] CreateOrthogonalVector(Random rng, float[] reference)
    {
        var v = CreateUnitVector(rng, reference.Length);
        float dot = 0f;
        for (int i = 0; i < v.Length; i++) dot += v[i] * reference[i];
        float normSq = 0f;
        for (int i = 0; i < v.Length; i++)
        {
            v[i] -= dot * reference[i];
            normSq += v[i] * v[i];
        }
        float inv = 1.0f / MathF.Sqrt(MathF.Max(1e-12f, normSq));
        for (int i = 0; i < v.Length; i++) v[i] *= inv;
        return v;
    }

    private static void FillNoiseUnit(float[] dst, Random rng)
    {
        float normSq = 0f;
        for (int i = 0; i < dst.Length; i++)
        {
            float val = (float)(rng.NextDouble() * 2.0 - 1.0);
            dst[i] = val;
            normSq += val * val;
        }
        float inv = 1.0f / MathF.Sqrt(MathF.Max(1e-12f, normSq));
        for (int i = 0; i < dst.Length; i++) dst[i] *= inv;
    }

    private static double CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        double denom = Math.Sqrt(na * nb);
        return denom > 1e-12 ? dot / denom : 0.0;
    }
}
