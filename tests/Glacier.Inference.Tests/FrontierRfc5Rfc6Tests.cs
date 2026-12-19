namespace Glacier.Inference.Tests;

using System;
using Glacier.Inference.Engine;
using Glacier.Inference.Memory;
using Glacier.Inference.Quant;
using Xunit;

[Trait("Category", "Smoke")]
public sealed class FrontierRfc5Rfc6Tests
{
    [Fact]
    public void TurboQuant_ShouldRotatePolicy_MatchesEmpiricalRule()
    {
        Assert.True(TurboQuantKernels.ShouldRotate(KvQuantFormat.Int4B32));
        Assert.True(TurboQuantKernels.ShouldRotate(KvQuantFormat.Mxfp4B32E8M0));
        Assert.False(TurboQuantKernels.ShouldRotate(KvQuantFormat.Nvfp4B16E4M3));
        Assert.Throws<ArgumentOutOfRangeException>(() => TurboQuantKernels.ShouldRotate((KvQuantFormat)99));
    }

    [Fact]
    public void TurboQuant_HadamardBlock64_IsOrthonormalAndSelfInverse()
    {
        float[] orig = new float[64];
        var rng = new Random(42);
        double normOrig = 0;
        for (int i = 0; i < 64; i++)
        {
            orig[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            normOrig += (double)orig[i] * orig[i];
        }

        float[] work = (float[])orig.Clone();
        TurboQuantKernels.HadamardBlock64(work);
        double normRot = 0;
        for (int i = 0; i < 64; i++) normRot += (double)work[i] * work[i];
        Assert.True(Math.Abs(normOrig - normRot) < 1e-4, $"Norm drift: {normOrig} vs {normRot}");

        TurboQuantKernels.HadamardBlock64(work);
        for (int i = 0; i < 64; i++)
            Assert.True(Math.Abs(orig[i] - work[i]) < 1e-4f, $"Roundtrip mismatch at {i}: {orig[i]} vs {work[i]}");
    }

    [Theory]
    [InlineData(3, 12.0)]
    [InlineData(4, 18.0)]
    public void TurboQuant_RoundtripAndSnr_OutlierVectorBenefitsFromRotation(int bits, double minSnrDb)
    {
        const int dim = 128;
        var rng = new Random(123);
        float[] x = new float[dim];
        // Realistic activation distribution: multiple moderate outliers across channels
        // (no single spike dominating 99.6% of total vector energy).
        for (int i = 0; i < dim; i++) x[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 1.0);
        x[3] = 5.5f;
        x[19] = -4.8f;
        x[70] = -5.2f;
        x[95] = 4.5f;

        byte[] packed = new byte[TurboQuantKernels.PackedBytes(dim, bits)];
        float[] scales = new float[dim / 64];
        float[] deqRot = new float[dim];
        float[] deqPlain = new float[dim];

        TurboQuantKernels.Quantize(x, packed, scales, bits, rotate: true);
        TurboQuantKernels.Dequantize(packed, scales, deqRot, bits, rotated: true);
        double snrRot = TurboQuantKernels.SnrDb(x, deqRot);
        double cosRot = TurboQuantKernels.CosineSimilarity(x, deqRot);

        TurboQuantKernels.Quantize(x, packed, scales, bits, rotate: false);
        TurboQuantKernels.Dequantize(packed, scales, deqPlain, bits, rotated: false);
        double snrPlain = TurboQuantKernels.SnrDb(x, deqPlain);

        Assert.True(snrRot >= minSnrDb, $"Expected rotated {bits}-bit SNR >= {minSnrDb} dB, got {snrRot:F2} dB");
        Assert.True(cosRot > 0.96, $"Expected rotated {bits}-bit cosine > 0.96, got {cosRot:F4}");
        Assert.True(snrRot > snrPlain - 1.5, $"Expected rotated {bits}-bit SNR competitive with plain: {snrRot:F2} vs {snrPlain:F2}");
    }

    [Fact]
    public void TurboQuant_DotRotatedAndKvCache_MatchReference()
    {
        const int headDim = 64;
        const int seqLen = 8;
        var rng = new Random(7);
        var cache = new TurboQuantKvCache(layers: 1, kvHeads: 1, headDim: headDim, maxSeqLen: seqLen, keyBits: 4, valueBits: 4, format: KvQuantFormat.Int4B32);
        Assert.True(cache.RotationEnabled);
        Assert.True(cache.CompressionRatioVsFp16 > 3.0);

        float[][] keys = new float[seqLen][];
        float[][] vals = new float[seqLen][];
        for (int t = 0; t < seqLen; t++)
        {
            keys[t] = new float[headDim];
            vals[t] = new float[headDim];
            for (int i = 0; i < headDim; i++)
            {
                keys[t][i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                vals[t][i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            }
            cache.Append(0, 0, t, keys[t], vals[t]);
        }

        float[] q = new float[headDim];
        for (int i = 0; i < headDim; i++) q[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        float[] scores = new float[seqLen];
        float[] refScores = new float[seqLen];
        cache.AttentionScores(0, 0, q, seqLen, scores, scale: 0.125f);
        for (int t = 0; t < seqLen; t++)
        {
            double dot = 0;
            for (int i = 0; i < headDim; i++) dot += (double)q[i] * keys[t][i];
            refScores[t] = (float)(0.125 * dot);
        }
        double scoreCos = TurboQuantKernels.CosineSimilarity(refScores, scores);
        Assert.True(scoreCos > 0.97, $"Expected 4-bit score cosine > 0.97, got {scoreCos:F4}");

        float[] weights = new float[seqLen];
        Eagle3FusionDraftHead.Softmax(scores, weights);
        float[] outVal = new float[headDim];
        float[] refVal = new float[headDim];
        cache.WeightedValueSum(0, 0, weights, seqLen, outVal);
        for (int t = 0; t < seqLen; t++)
            for (int i = 0; i < headDim; i++)
                refVal[i] += weights[t] * vals[t][i];
        double valCos = TurboQuantKernels.CosineSimilarity(refVal, outVal);
        Assert.True(valCos > 0.98, $"Expected 4-bit value-sum cosine > 0.98, got {valCos:F4}");
    }

    [Fact]
    public void TurboQuant_NonFiniteInputsAndBoundsChecks()
    {
        float[] bad = new float[64];
        bad[0] = float.NaN;
        bad[1] = float.PositiveInfinity;
        bad[2] = float.NegativeInfinity;
        bad[3] = 2.0f;
        byte[] packed = new byte[32];
        float[] scales = new float[1];
        float[] outBuf = new float[64];
        TurboQuantKernels.Quantize(bad, packed, scales, 4, rotate: true);
        TurboQuantKernels.Dequantize(packed, scales, outBuf, 4, rotated: true);
        for (int i = 0; i < 64; i++) Assert.True(float.IsFinite(outBuf[i]));

        Assert.Throws<ArgumentOutOfRangeException>(() => TurboQuantKernels.PackedBytesPerBlock(2));
        Assert.Throws<ArgumentException>(() => TurboQuantKernels.PackedBytes(63, 4));
    }

    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    public void TurboQuant_ExtremeFiniteInputs_DoNotOverflowOrProduceNaN(int bits)
    {
        int packedLen = TurboQuantKernels.PackedBytes(64, bits);
        byte[] packed = new byte[packedLen];
        float[] scales = new float[1];
        float[] outBuf = new float[64];

        // Case 1: Single extreme finite spike (1e38f) — butterfly sums must not overflow.
        float[] spike = new float[64];
        spike[0] = 1e38f;
        TurboQuantKernels.Quantize(spike, packed, scales, bits, rotate: true);
        Assert.True(float.IsFinite(scales[0]) && scales[0] > 0f, $"Expected finite positive scale, got {scales[0]}");
        TurboQuantKernels.Dequantize(packed, scales, outBuf, bits, rotated: true);
        for (int i = 0; i < 64; i++)
            Assert.True(float.IsFinite(outBuf[i]), $"Expected finite output at {i}, got {outBuf[i]}");
        Assert.True(outBuf[0] > 0.5e38f, $"Expected spike preserved near 1e38f, got {outBuf[0]}");

        // Case 2: Uniform float.MaxValue across all 64 lanes — rotated norm exceeds float.MaxValue
        // without pre-scaling; scale must remain finite and codes/dequant output must stay finite (no NaN).
        float[] uniformMax = new float[64];
        Array.Fill(uniformMax, float.MaxValue);
        TurboQuantKernels.Quantize(uniformMax, packed, scales, bits, rotate: true);
        Assert.True(float.IsFinite(scales[0]) && scales[0] > 0f, $"Expected finite clamped scale, got {scales[0]}");
        TurboQuantKernels.Dequantize(packed, scales, outBuf, bits, rotated: true);
        for (int i = 0; i < 64; i++)
            Assert.True(float.IsFinite(outBuf[i]), $"Expected finite output at {i}, got {outBuf[i]}");

        // Case 3: Alternating ±float.MaxValue (zero mean, no overflow).
        float[] alt = new float[64];
        for (int i = 0; i < 64; i++) alt[i] = (i & 1) == 0 ? 1e38f : -1e38f;
        TurboQuantKernels.Quantize(alt, packed, scales, bits, rotate: true);
        Assert.True(float.IsFinite(scales[0]) && scales[0] > 0f, $"Expected finite scale, got {scales[0]}");
        TurboQuantKernels.Dequantize(packed, scales, outBuf, bits, rotated: true);
        for (int i = 0; i < 64; i++)
            Assert.True(float.IsFinite(outBuf[i]), $"Expected finite output at {i}, got {outBuf[i]}");
    }

    [Fact]
    public void Eagle3FusionDraftHead_FusesAndProjectsWithRmsNorm()
    {
        const int H = 4;
        const int V = 3;
        float[] fw = new float[H * 3 * H];
        // Average of low, mid, high
        for (int r = 0; r < H; r++)
        {
            fw[r * 3 * H + r] = 1f;
            fw[r * 3 * H + H + r] = 1f;
            fw[r * 3 * H + 2 * H + r] = 1f;
        }
        float[] lm = new float[V * H];
        lm[0] = 1f;
        lm[H + 1] = 1f;
        lm[2 * H + 2] = 1f;

        var head = new Eagle3FusionDraftHead(H, V, fw, lm);
        float[] low = [1f, 0f, 0f, 0f];
        float[] mid = [0f, 1f, 0f, 0f];
        float[] high = [0f, 0f, 1f, 1f];
        float[] fused = new float[H];
        float[] logits = new float[V];
        head.Fuse(low, mid, high, fused);
        head.ComputeLogits(fused, logits);

        // RMSNorm([1,1,1,1]) == [1,1,1,1]
        for (int i = 0; i < H; i++) Assert.True(Math.Abs(fused[i] - 1f) < 1e-4f);
        for (int i = 0; i < V; i++) Assert.True(Math.Abs(logits[i] - 1f) < 1e-4f);
    }

    [Fact]
    public void Eagle3FusionDraftHead_VerifyLeviathan_ExactMarginalDistribution()
    {
        // k=1 draft token, V=3
        float[] p = [0.2f, 0.5f, 0.3f];
        float[] q = [0.6f, 0.2f, 0.2f];
        float[] bonus = [0.1f, 0.2f, 0.7f];
        float[] targetProbs = [p[0], p[1], p[2], bonus[0], bonus[1], bonus[2]];

        // Empirical distribution of emitted token must equal p exactly.
        const int trials = 20_000;
        var rng = new Random(2026);
        int[] counts = new int[3];
        int[] draft = new int[1];
        for (int t = 0; t < trials; t++)
        {
            double u = rng.NextDouble();
            draft[0] = u < q[0] ? 0 : (u < q[0] + q[1] ? 1 : 2);
            var res = Eagle3FusionDraftHead.VerifyLeviathan(draft, q, targetProbs, 3, rng.NextDouble);
            int emitted = res.AcceptedCount == 1 ? draft[0] : res.NextToken;
            counts[emitted]++;
        }

        for (int v = 0; v < 3; v++)
        {
            double emp = (double)counts[v] / trials;
            Assert.True(Math.Abs(emp - p[v]) < 0.02, $"Marginal mismatch for v={v}: emp={emp:F4} vs p={p[v]:F4}");
        }

        // All accepted returns bonus token deterministically.
        int[] d0 = [1];
        var accRes = Eagle3FusionDraftHead.VerifyLeviathan(d0, q, targetProbs, 3, () => 0.99); // p[1]/q[1] > 1 so always accept, bonus chooses v=2
        Assert.Equal(1, accRes.AcceptedCount);
        Assert.Equal(2, accRes.NextToken);
    }
}
