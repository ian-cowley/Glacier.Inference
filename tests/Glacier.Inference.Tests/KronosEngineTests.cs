namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.Inference.Kronos;
using Xunit;

public class KronosEngineTests
{
    [Fact]
    public void KronosLinear_Q8_MatchesFp32WithinQuantTolerance()
    {
        var rng = new Random(1234);
        const int outF = 48;
        const int inF = 64;
        var w = new float[outF * inF];
        var b = new float[outF];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.5f;
        for (int i = 0; i < b.Length; i++) b[i] = (float)(rng.NextDouble() - 0.5) * 0.25f;

        var linF32 = KronosLinear.FromFp32(w, outF, inF, b, KronosQuantMode.Fp32);
        var linQ8 = KronosLinear.FromFp32(w, outF, inF, b, KronosQuantMode.Q8_0);
        Assert.True(linQ8.IsQuantizedQ8);
        Assert.False(linF32.IsQuantizedQ8);

        var x = new float[inF];
        for (int i = 0; i < inF; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var yF32 = new float[outF];
        var yQ8 = new float[outF];
        linF32.ForwardVec(x, yF32);
        linQ8.ForwardVec(x, yQ8);

        float maxErr = 0f;
        double sumSq = 0.0;
        for (int i = 0; i < outF; i++)
        {
            float err = MathF.Abs(yF32[i] - yQ8[i]);
            maxErr = MathF.Max(maxErr, err);
            sumSq += err * err;
        }
        double rmse = Math.Sqrt(sumSq / outF);
        Assert.True(maxErr < 3e-2f && rmse < 1e-2f, $"ForwardVec maxErr={maxErr}, rmse={rmse}");

        const int batch = 5;
        var xb = new float[batch * inF];
        for (int i = 0; i < xb.Length; i++) xb[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var ybF32 = new float[batch * outF];
        var ybQ8 = new float[batch * outF];
        linF32.ForwardBatch(xb, batch, ybF32);
        linQ8.ForwardBatch(xb, batch, ybQ8);

        float maxBatchErr = 0f;
        double sumBatchSq = 0.0;
        for (int i = 0; i < ybF32.Length; i++)
        {
            float err = MathF.Abs(ybF32[i] - ybQ8[i]);
            maxBatchErr = MathF.Max(maxBatchErr, err);
            sumBatchSq += err * err;
        }
        double batchRmse = Math.Sqrt(sumBatchSq / ybF32.Length);
        Assert.True(maxBatchErr < 3e-2f && batchRmse < 1e-2f, $"ForwardBatch maxErr={maxBatchErr}, rmse={batchRmse}");
    }

    [Fact]
    public void KronosRmsNorm_And_NeoxRoPE_MatchScalarReference()
    {
        float[] x = [1.5f, -0.5f, 2.0f, 0.25f, -1.25f, 0.75f, -2.5f, 0.5f];
        float[] w = [1.0f, 0.9f, 1.1f, 0.8f, 1.2f, 0.95f, 1.05f, 1.0f];
        float[] dst = new float[x.Length];
        KronosSafetensorsHelper.RmsNorm(x, w, dst, 1e-5f);

        double ss = 0.0;
        for (int i = 0; i < x.Length; i++) ss += x[i] * x[i];
        float inv = 1.0f / MathF.Sqrt((float)(ss / x.Length) + 1e-5f);
        for (int i = 0; i < x.Length; i++)
            Assert.InRange(MathF.Abs(dst[i] - x[i] * inv * w[i]), 0f, 1e-6f);

        // Identity at pos=0 and exact rotation at pos=3 across 2 heads x headDim=4
        float[] ropeVec = [1f, 2f, 3f, 4f, -1f, 0.5f, 2f, -3f];
        float[] expectedPos0 = (float[])ropeVec.Clone();
        float[] invFreq = KronosSafetensorsHelper.ComputeInvFreq(4);
        KronosSafetensorsHelper.ApplyNeoxRoPE(ropeVec, 2, 4, pos: 0, invFreq);
        for (int i = 0; i < ropeVec.Length; i++)
            Assert.InRange(MathF.Abs(ropeVec[i] - expectedPos0[i]), 0f, 1e-6f);

        float[] orig = (float[])ropeVec.Clone();
        KronosSafetensorsHelper.ApplyNeoxRoPE(ropeVec, 2, 4, pos: 3, invFreq);
        for (int h = 0; h < 2; h++)
        {
            int o = h * 4;
            for (int i = 0; i < 2; i++)
            {
                float c = MathF.Cos(3f * invFreq[i]);
                float s = MathF.Sin(3f * invFreq[i]);
                Assert.InRange(MathF.Abs(ropeVec[o + i] - (orig[o + i] * c - orig[o + i + 2] * s)), 0f, 1e-6f);
                Assert.InRange(MathF.Abs(ropeVec[o + i + 2] - (orig[o + i + 2] * c + orig[o + i] * s)), 0f, 1e-6f);
            }
        }
    }

    [Fact]
    public void NormalizeBars_And_FutureWeekdayTimestamps_MatchSpecification()
    {
        var friday = new DateTimeOffset(2026, 11, 27, 0, 0, 0, TimeSpan.Zero); // Friday -> weekday=4
        var thursday = friday.AddDays(-1);
        var wednesday = friday.AddDays(-2);

        KronosOhlcvBar[] bars =
        [
            new(wednesday.ToUnixTimeSeconds(), 100.0, 102.0, 99.0, 101.0, 1000.0),
            new(thursday.ToUnixTimeSeconds(), 101.0, 103.0, 100.0, 102.0, 2000.0),
            new(friday.ToUnixTimeSeconds(), 102.0, 105.0, 101.0, 104.0, 3000.0),
        ];

        KronosPredictor.NormalizeBars(bars, 5.0f, out float[] norm, out double[] mean, out double[] std);
        Assert.Equal(18, norm.Length);
        // Check mean of close = (101 + 102 + 104) / 3 = 102.333333...
        Assert.InRange(Math.Abs(mean[3] - (101.0 + 102.0 + 104.0) / 3.0), 0.0, 1e-4);
        // Check amount of bar 0 = 1000 * (100+102+99+101)/4 = 100500
        double amt0 = 1000.0 * 100.5;
        double amt1 = 2000.0 * 101.5;
        double amt2 = 3000.0 * 103.0;
        double expectedAmtMean = (amt0 + amt1 + amt2) / 3.0;
        Assert.InRange(Math.Abs(mean[5] - expectedAmtMean), 0.0, 1.0);
        // Normalized mean ~ 0 across rows, population std (ddof=0) ~ 1
        double closeStdPop = Math.Sqrt(((101 - mean[3]) * (101 - mean[3]) + (102 - mean[3]) * (102 - mean[3]) + (104 - mean[3]) * (104 - mean[3])) / 3.0);
        Assert.InRange(Math.Abs(std[3] - closeStdPop), 0.0, 1e-4);

        // Next 3 business days after Friday 2026-11-27 must be Mon Nov 30 (weekday 0), Tue Dec 1 (1), Wed Dec 2 (2)
        KronosTimestamp[] fut = KronosPredictor.BuildFutureWeekdayTimestamps(friday.ToUnixTimeSeconds(), 3);
        Assert.Equal(3, fut.Length);
        Assert.Equal(new KronosTimestamp(0, 0, 0, 30, 11), fut[0]);
        Assert.Equal(new KronosTimestamp(0, 0, 1, 1, 12), fut[1]);
        Assert.Equal(new KronosTimestamp(0, 0, 2, 2, 12), fut[2]);
    }

    [Fact]
    public void SyntheticSafetensors_PrefixKvCache_MatchesFullUncachedDecode_And_PredictPathsWorks()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"kronos_test_{Guid.NewGuid():N}");
        string tokDir = Path.Combine(tempRoot, "tok");
        string modelDir = Path.Combine(tempRoot, "model");
        Directory.CreateDirectory(tokDir);
        Directory.CreateDirectory(modelDir);

        try
        {
            const int dModel = 64;
            const int nHeads = 4;
            const int ffDim = 128;
            const int s1Bits = 3;
            const int s2Bits = 3;
            const int vocabS1 = 1 << s1Bits;

            WriteSyntheticTokenizer(tokDir, dModel, nHeads, ffDim, nEncLayers: 2, nDecLayers: 2, s1Bits, s2Bits);
            WriteSyntheticModel(modelDir, nLayers: 2, dModel, nHeads, ffDim, s1Bits, s2Bits);

            using var predictor = KronosPredictor.Load(modelDir, tokDir, KronosQuantMode.Fp32, maxContext: 64, clip: 5.0f);

            // 1. Verify Tokenizer PrefillDecoderPrefix + DecodeForecastWithPrefix == DecodeFull
            int[] histS1 = [1, 3, 5, 2, 6, 4];
            int[] histS2 = [2, 4, 1, 7, 0, 3];
            int[] predS1 = [5, 1, 2];
            int[] predS2 = [3, 6, 4];
            int[] fullS1 = [.. histS1, .. predS1];
            int[] fullS2 = [.. histS2, .. predS2];

            var tokFull = new float[fullS1.Length * 6];
            predictor.Tokenizer.DecodeFull(fullS1, fullS2, fullS1.Length, tokFull);

            var tokPrefix = predictor.Tokenizer.PrefillDecoderPrefix(histS1, histS2, histS1.Length);
            var tokPred = new float[predS1.Length * 6];
            predictor.Tokenizer.DecodeForecastWithPrefix(tokPrefix, predS1, predS2, predS1.Length, tokPred);

            float maxTokErr = 0f;
            for (int i = 0; i < tokPred.Length; i++)
                maxTokErr = MathF.Max(maxTokErr, MathF.Abs(tokPred[i] - tokFull[histS1.Length * 6 + i]));
            Assert.True(maxTokErr < 1e-4f, $"Tokenizer prefix-cached decode diverged from DecodeFull: maxErr={maxTokErr}");

            // 2. Verify Transformer PrefillPrefix + DecodeS1Step == DecodeS1Full
            var stamps = new KronosTimestamp[histS1.Length + 2];
            var baseDt = new DateTime(2026, 10, 1, 0, 0, 0, DateTimeKind.Utc);
            for (int i = 0; i < stamps.Length; i++)
                stamps[i] = KronosTimestamp.FromDateTime(baseDt.AddDays(i));

            var mdlPrefix = predictor.Model.PrefillPrefix(histS1, histS2, stamps.AsSpan(0, histS1.Length), histS1.Length);
            var fullCtx0 = new float[dModel];
            var fullLogits0 = new float[vocabS1];
            predictor.Model.DecodeS1Full(histS1, histS2, stamps.AsSpan(0, histS1.Length), histS1.Length, fullLogits0, fullCtx0);

            float maxP0 = 0f;
            for (int i = 0; i < vocabS1; i++)
                maxP0 = MathF.Max(maxP0, MathF.Abs(mdlPrefix.LastS1Logits[i] - fullLogits0[i]));
            Assert.True(maxP0 < 1e-4f, $"Step-0 S1 logits diverged: maxErr={maxP0}");

            // Advance 1 step via DecodeS1Step and compare with DecodeS1Full on length+1
            int[] extS1 = [.. histS1, 3];
            int[] extS2 = [.. histS2, 5];
            var pathState = predictor.Model.CreatePathState(2, histS1.Length + 2);
            var stepCtx = new float[dModel];
            var stepLogits = new float[vocabS1];
            predictor.Model.DecodeS1Step(mdlPrefix, pathState, 3, 5, stamps[histS1.Length], histS1.Length, 0, stepCtx, stepLogits);

            var fullCtx1 = new float[dModel];
            var fullLogits1 = new float[vocabS1];
            predictor.Model.DecodeS1Full(extS1, extS2, stamps.AsSpan(0, extS1.Length), extS1.Length, fullLogits1, fullCtx1);

            float maxS1StepErr = 0f;
            for (int i = 0; i < vocabS1; i++)
                maxS1StepErr = MathF.Max(maxS1StepErr, MathF.Abs(stepLogits[i] - fullLogits1[i]));
            Assert.True(maxS1StepErr < 1e-4f, $"Incremental DecodeS1Step diverged from DecodeS1Full: maxErr={maxS1StepErr}");

            // 3. End-to-end deterministic Forecast over 64 synthetic OHLCV bars
            var bars = new KronosOhlcvBar[64];
            double px = 100.0;
            for (int i = 0; i < bars.Length; i++)
            {
                double c = px + Math.Sin(i * 0.2) * 0.5;
                bars[i] = new KronosOhlcvBar(new DateTimeOffset(baseDt.AddDays(i)).ToUnixTimeSeconds(), px, Math.Max(px, c) + 0.5, Math.Min(px, c) - 0.5, c, 10000 + i * 10);
                px = c;
            }
            var summary = predictor.Forecast("TEST", bars, predLen: 5, kPaths: 4, temperature: 0.0, topP: 0.9, seed: 42);
            Assert.Equal("TEST", summary.Ticker);
            Assert.Equal(1, summary.KPaths); // deterministic temperature=0 collapses to 1 path
            Assert.False(double.IsNaN(summary.ExpRet5DPct));
            Assert.InRange(summary.ProbUp5D, 0.0, 1.0);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
                Directory.Delete(tempRoot, recursive: true);
        }
    }

    private static void WriteSyntheticTokenizer(string dir, int d, int nHeads, int ff, int nEncLayers, int nDecLayers, int s1Bits, int s2Bits)
    {
        int cb = s1Bits + s2Bits;
        File.WriteAllText(Path.Combine(dir, "config.json"), JsonSerializer.Serialize(new
        {
            d_in = 6,
            d_model = d,
            n_heads = nHeads,
            ff_dim = ff,
            n_enc_layers = nEncLayers,
            n_dec_layers = nDecLayers,
            s1_bits = s1Bits,
            s2_bits = s2Bits
        }));

        var rng = new Random(77);
        var tensors = new Dictionary<string, (int[] Shape, float[] Data)>();
        AddLinear(tensors, rng, "embed", d, 6, bias: true);
        AddLinear(tensors, rng, "quant_embed", cb, d, bias: true);
        AddLinear(tensors, rng, "post_quant_embed", d, cb, bias: true);
        AddLinear(tensors, rng, "head", 6, d, bias: true);
        for (int i = 0; i < nEncLayers - 1; i++)
            AddBlock(tensors, rng, $"encoder.{i}", d, ff);
        for (int i = 0; i < nDecLayers - 1; i++)
            AddBlock(tensors, rng, $"decoder.{i}", d, ff);

        WriteSafetensors(Path.Combine(dir, "model.safetensors"), tensors);
    }

    private static void WriteSyntheticModel(string dir, int nLayers, int d, int nHeads, int ff, int s1Bits, int s2Bits)
    {
        int v1 = 1 << s1Bits;
        int v2 = 1 << s2Bits;
        File.WriteAllText(Path.Combine(dir, "config.json"), JsonSerializer.Serialize(new
        {
            s1_bits = s1Bits,
            s2_bits = s2Bits,
            n_layers = nLayers,
            d_model = d,
            n_heads = nHeads,
            ff_dim = ff,
            learn_te = true
        }));

        var rng = new Random(99);
        var tensors = new Dictionary<string, (int[] Shape, float[] Data)>();
        AddTensor(tensors, rng, "embedding.emb_s1.weight", [v1, d], 0.05f);
        AddTensor(tensors, rng, "embedding.emb_s2.weight", [v2, d], 0.05f);
        AddLinear(tensors, rng, "embedding.fusion_proj", d, 2 * d, bias: true);

        AddTensor(tensors, rng, "time_emb.minute_embed.weight", [60, d], 0.02f);
        AddTensor(tensors, rng, "time_emb.hour_embed.weight", [24, d], 0.02f);
        AddTensor(tensors, rng, "time_emb.weekday_embed.weight", [7, d], 0.02f);
        AddTensor(tensors, rng, "time_emb.day_embed.weight", [32, d], 0.02f);
        AddTensor(tensors, rng, "time_emb.month_embed.weight", [13, d], 0.02f);

        for (int i = 0; i < nLayers; i++)
            AddBlock(tensors, rng, $"transformer.{i}", d, ff);

        AddOnes(tensors, "norm.weight", [d]);
        AddLinear(tensors, rng, "head.proj_s1", v1, d, bias: true);
        AddLinear(tensors, rng, "head.proj_s2", v2, d, bias: true);

        AddLinear(tensors, rng, "dep_layer.cross_attn.q_proj", d, d, bias: true);
        AddLinear(tensors, rng, "dep_layer.cross_attn.k_proj", d, d, bias: true);
        AddLinear(tensors, rng, "dep_layer.cross_attn.v_proj", d, d, bias: true);
        AddLinear(tensors, rng, "dep_layer.cross_attn.out_proj", d, d, bias: true);
        AddOnes(tensors, "dep_layer.norm.weight", [d]);

        WriteSafetensors(Path.Combine(dir, "model.safetensors"), tensors);
    }

    private static void AddBlock(Dictionary<string, (int[] Shape, float[] Data)> t, Random rng, string prefix, int d, int ff)
    {
        AddOnes(t, $"{prefix}.norm1.weight", [d]);
        AddOnes(t, $"{prefix}.norm2.weight", [d]);
        AddLinear(t, rng, $"{prefix}.self_attn.q_proj", d, d, bias: true);
        AddLinear(t, rng, $"{prefix}.self_attn.k_proj", d, d, bias: true);
        AddLinear(t, rng, $"{prefix}.self_attn.v_proj", d, d, bias: true);
        AddLinear(t, rng, $"{prefix}.self_attn.out_proj", d, d, bias: true);
        AddLinear(t, rng, $"{prefix}.ffn.w1", ff, d, bias: false);
        AddLinear(t, rng, $"{prefix}.ffn.w2", d, ff, bias: false);
        AddLinear(t, rng, $"{prefix}.ffn.w3", ff, d, bias: false);
    }

    private static void AddLinear(Dictionary<string, (int[] Shape, float[] Data)> t, Random rng, string prefix, int outF, int inF, bool bias)
    {
        AddTensor(t, rng, $"{prefix}.weight", [outF, inF], 0.08f);
        if (bias) AddTensor(t, rng, $"{prefix}.bias", [outF], 0.02f);
    }

    private static void AddTensor(Dictionary<string, (int[] Shape, float[] Data)> t, Random rng, string name, int[] shape, float scale)
    {
        int len = 1;
        foreach (int dim in shape) len *= dim;
        var data = new float[len];
        for (int i = 0; i < len; i++) data[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        t[name] = (shape, data);
    }

    private static void AddOnes(Dictionary<string, (int[] Shape, float[] Data)> t, string name, int[] shape)
    {
        int len = 1;
        foreach (int dim in shape) len *= dim;
        var data = new float[len];
        Array.Fill(data, 1.0f);
        t[name] = (shape, data);
    }

    private static void WriteSafetensors(string path, Dictionary<string, (int[] Shape, float[] Data)> tensors)
    {
        var meta = new Dictionary<string, object>();
        long offset = 0;
        var order = new List<string>(tensors.Keys);
        foreach (string key in order)
        {
            var (shape, data) = tensors[key];
            long bytes = (long)data.Length * sizeof(float);
            meta[key] = new
            {
                dtype = "F32",
                shape,
                data_offsets = new[] { offset, offset + bytes }
            };
            offset += bytes;
        }
        byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(meta));
        using var fs = File.Create(path);
        Span<byte> lenBuf = stackalloc byte[8];
        BitConverter.TryWriteBytes(lenBuf, (ulong)headerBytes.Length);
        fs.Write(lenBuf);
        fs.Write(headerBytes);
        foreach (string key in order)
        {
            byte[] raw = MemoryMarshal.AsBytes(tensors[key].Data.AsSpan()).ToArray();
            fs.Write(raw);
        }
    }
}
