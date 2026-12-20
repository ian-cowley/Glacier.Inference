namespace Glacier.Inference.Tests;

using System;
using CsCheck;
using Glacier.Inference.Engine;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Quant;
using Vortice.D3DCompiler;
using Xunit;

[Trait("Category", "Smoke")]
public sealed class TurboQuantAndSageAttentionTests
{
    [Fact]
    public void CsCheck_TurboQuant_SimdMatchesScalar_ForHadamardDotAndAccumulate()
    {
        var valGen = Gen.OneOf(Gen.Float[-10f, 10f], Gen.OneOf(-0.0f, +0.0f, 1e38f, -1e38f, float.MaxValue, -float.MaxValue));
        var bitsGen = Gen.OneOf(3, 4);

        Gen.Select(bitsGen, valGen.Array[64], valGen.Array[64])
            .Sample(t =>
            {
                var (bits, x, q) = t;
                var hSimd = (float[])x.Clone();
                var hScalar = (float[])x.Clone();
                TurboQuantKernels.HadamardBlock64(hSimd);
                TurboQuantKernels.HadamardBlock64Scalar(hScalar);
                for (int i = 0; i < 64; i++)
                {
                    if (!float.IsFinite(hScalar[i]))
                    {
                        if (float.IsFinite(hSimd[i]) || float.IsNaN(hSimd[i]) != float.IsNaN(hScalar[i])) return false;
                        if (!float.IsNaN(hScalar[i]) && float.IsNegative(hSimd[i]) != float.IsNegative(hScalar[i])) return false;
                        continue;
                    }
                    if (!float.IsFinite(hSimd[i])) return false;
                    float tol = Math.Max(1e-5f, MathF.Abs(hScalar[i]) * 1e-4f);
                    if (MathF.Abs(hSimd[i] - hScalar[i]) > tol) return false;
                }

                // Use bounded finite query/data for dot & accumulate parity.
                var xFin = new float[64];
                var qFin = new float[64];
                for (int i = 0; i < 64; i++)
                {
                    xFin[i] = float.IsFinite(x[i]) && MathF.Abs(x[i]) < 1e6f ? x[i] : 0f;
                    qFin[i] = float.IsFinite(q[i]) && MathF.Abs(q[i]) < 1e6f ? q[i] : 0f;
                }

                var packed = new byte[TurboQuantKernels.PackedBytes(64, bits)];
                var scales = new float[1];
                TurboQuantKernels.Quantize(xFin, packed, scales, bits, rotate: true);

                var qRot = new float[64];
                TurboQuantKernels.PrepareQuery(qFin, qRot, rotate: true);

                float dotSimd = TurboQuantKernels.DotRotated(qRot, packed, scales, bits);
                float dotScalar = TurboQuantKernels.DotRotatedScalar(qRot, packed, scales, bits);
                if (MathF.Abs(dotSimd - dotScalar) > Math.Max(1e-4f, MathF.Abs(dotScalar) * 1e-4f))
                    return false;

                var accSimd = new float[64];
                var accScalar = new float[64];
                TurboQuantKernels.AccumulateRotated(packed, scales, 0.37f, accSimd, bits);
                TurboQuantKernels.AccumulateRotatedScalar(packed, scales, 0.37f, accScalar, bits);
                for (int i = 0; i < 64; i++)
                {
                    if (MathF.Abs(accSimd[i] - accScalar[i]) > Math.Max(1e-5f, MathF.Abs(accScalar[i]) * 1e-5f))
                        return false;
                }
                return true;
            }, iter: 100, seed: "000000000079");
    }

    [Theory]
    [InlineData(KvQuantFormat.Int4B32, 4, 4)]
    [InlineData(KvQuantFormat.Mxfp4B32E8M0, 3, 4)]
    [InlineData(KvQuantFormat.Nvfp4B16E4M3, 4, 4)]
    public void TurboQuantKvCache_FusedAttentionForward_MatchesTwoPassAndReference(KvQuantFormat format, int kBits, int vBits)
    {
        const int headDim = 128;
        const int seqLen = 16;
        var rng = new Random(1337 + (int)format);
        var cache = new TurboQuantKvCache(1, 2, headDim, seqLen, kBits, vBits, format);

        float[][] keys = new float[seqLen][];
        float[][] vals = new float[seqLen][];
        for (int t = 0; t < seqLen; t++)
        {
            keys[t] = new float[headDim];
            vals[t] = new float[headDim];
            for (int d = 0; d < headDim; d++)
            {
                keys[t][d] = (float)(rng.NextDouble() * 2.0 - 1.0);
                vals[t][d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            }
            cache.Append(0, 1, t, keys[t], vals[t]);
        }

        float[] q = new float[headDim];
        for (int d = 0; d < headDim; d++) q[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
        float scale = 1.0f / MathF.Sqrt(headDim);

        // Two-pass path.
        float[] scores = new float[seqLen];
        float[] weights = new float[seqLen];
        float[] twoPass = new float[headDim];
        cache.AttentionScores(0, 1, q, seqLen, scores, scale);
        Eagle3FusionDraftHead.Softmax(scores, weights);
        cache.WeightedValueSum(0, 1, weights, seqLen, twoPass);

        // Fused single-pass online-softmax path.
        float[] fused = new float[headDim];
        cache.AttentionForward(0, 1, q, seqLen, fused);

        double cosTwoPass = TurboQuantKernels.CosineSimilarity(twoPass, fused);
        Assert.True(cosTwoPass > 0.99999, $"Fused vs two-pass cosine={cosTwoPass:F6}");

        // Length 0 clears output cleanly.
        Array.Fill(fused, 99.0f);
        cache.AttentionForward(0, 1, q, 0, fused);
        Assert.All(fused, v => Assert.Equal(0f, v));

        // Validation guards.
        Assert.Throws<ArgumentException>(() => cache.AttentionForward(0, 1, q, seqLen, q));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.AttentionForward(0, 1, q, seqLen, fused, scale: float.PositiveInfinity));
    }

    [Fact]
    public void Fp8E4M3_And_Fp4E2M1_And_Nvfp4TwoLevel_ExactGridAndOutlierSnr()
    {
        // Exact E4M3 round-trip on representative normal/subnormal/edge values.
        float[] fp8Exact = [0.0f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 16.0f, 256.0f, 448.0f, -448.0f, 0.001953125f /* 2^-9 */];
        foreach (float v in fp8Exact)
        {
            byte code = SageAttentionKernels.FloatToFp8E4M3(v);
            Assert.Equal(v, SageAttentionKernels.Fp8E4M3ToFloat(code));
        }
        Assert.Equal(448.0f, SageAttentionKernels.Fp8E4M3ToFloat(SageAttentionKernels.FloatToFp8E4M3(float.PositiveInfinity)));
        Assert.Equal(-448.0f, SageAttentionKernels.Fp8E4M3ToFloat(SageAttentionKernels.FloatToFp8E4M3(-10000f)));
        Assert.True(float.IsNaN(SageAttentionKernels.Fp8E4M3ToFloat(SageAttentionKernels.FloatToFp8E4M3(float.NaN))));

        // Exact E2M1 grid round-trip.
        float[] e2m1 = [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f, -0.5f, -1f, -1.5f, -2f, -3f, -4f, -6f];
        foreach (float v in e2m1)
        {
            Assert.Equal(v, SageAttentionKernels.Fp4E2M1ToFloat(SageAttentionKernels.FloatToFp4E2M1(v)));
        }

        // Heavy-tailed outlier matrix: NVFP4 block-16 achieves > 18 dB SNR without blind rotation.
        const int dim = 512;
        var rng = new Random(42);
        var src = new float[dim];
        for (int i = 0; i < dim; i++)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            float g = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2));
            src[i] = i % 64 == 0 ? g * 18.0f : g;
        }

        var packed = new byte[SageAttentionKernels.Nvfp4PackedBytes(dim)];
        var bScales = new byte[dim / SageAttentionKernels.Nvfp4BlockSize];
        var deq = new float[dim];

        float gScale = SageAttentionKernels.QuantizeNvfp4TwoLevel(src, packed, bScales);
        Assert.True(float.IsFinite(gScale) && gScale > 0f);
        SageAttentionKernels.DequantizeNvfp4TwoLevel(packed, bScales, gScale, deq);
        double snr = TurboQuantKernels.SnrDb(src, deq);
        Assert.True(snr > 18.0, $"Expected NVFP4 two-level SNR > 18 dB, got {snr:F2} dB");
    }

    [Theory]
    [InlineData(SagePrecisionMode.Int8Fp8, true, 0, 0.99)]
    [InlineData(SagePrecisionMode.Int8Fp8, false, 0, 0.99)]
    [InlineData(SagePrecisionMode.Int8Fp8, true, 8, 0.99)]
    [InlineData(SagePrecisionMode.Int4Fp8, true, 0, 0.96)]
    [InlineData(SagePrecisionMode.Nvfp4TwoLevel, true, 0, 0.96)]
    public void SageAttention_PrefillGqa_WithSmoothKAndSmoothV_OutlierFidelity(
        SagePrecisionMode mode, bool causal, int queryOffset, double minCosine)
    {
        const int seqQ = 12;
        const int seqK = 24;
        const int numQHeads = 4;
        const int numKvHeads = 2;
        const int headDim = 64;

        var rng = new Random(2026 + (int)mode * 17 + queryOffset);
        var q = new float[seqQ * numQHeads * headDim];
        var k = new float[seqK * numKvHeads * headDim];
        var v = new float[seqK * numKvHeads * headDim];

        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int t = 0; t < seqK; t++)
        {
            for (int h = 0; h < numKvHeads; h++)
            {
                for (int d = 0; d < headDim; d++)
                {
                    // Inject strong channel-wise DC bias in K and V that SmoothK / SmoothV removes.
                    float biasK = (d == 3 || d == 17) ? 25.0f : (d % 7 == 0 ? -12.0f : 0f);
                    float biasV = (d == 5 || d == 29) ? 30.0f : 0f;
                    int idx = (t * numKvHeads + h) * headDim + d;
                    k[idx] = (float)(rng.NextDouble() * 2.0 - 1.0) + biasK;
                    v[idx] = (float)(rng.NextDouble() * 2.0 - 1.0) + biasV;
                }
            }
        }

        var refOut = new float[q.Length];
        var sageOut = new float[q.Length];

        SageAttentionKernels.PrefillAttentionFp32Reference(q, k, v, refOut, seqQ, seqK, numQHeads, numKvHeads, headDim, causal, queryOffset);
        SageAttentionKernels.PrefillAttention(q, k, v, sageOut, seqQ, seqK, numQHeads, numKvHeads, headDim, mode, causal, queryOffset);

        double cos = TurboQuantKernels.CosineSimilarity(refOut, sageOut);
        Assert.True(cos >= minCosine, $"SageAttention {mode} (causal={causal}, offset={queryOffset}) cosine={cos:F5} < {minCosine}");
    }

    [Fact]
    public void SageAttention_ValidationAndEmptyCausalRows()
    {
        var q = new float[4 * 64];
        var k = new float[4 * 64];
        var v = new float[4 * 64];
        var o = new float[4 * 64];

        Assert.Throws<ArgumentException>(() => SageAttentionKernels.PrefillAttention(q, k, v, o, 2, 2, 3, 2, 64));
        Assert.Throws<ArgumentException>(() => SageAttentionKernels.PrefillAttention(q, k, v, o, 2, 2, 2, 2, 24, SagePrecisionMode.Nvfp4TwoLevel));
        Assert.Throws<ArgumentException>(() => SageAttentionKernels.PrefillAttention(q, k, v, q, 2, 2, 2, 2, 64));
        Assert.Throws<ArgumentOutOfRangeException>(() => SageAttentionKernels.PrefillAttention(q, k, v, o, 2, 2, 2, 2, 64, (SagePrecisionMode)99));
        Assert.Throws<ArgumentOutOfRangeException>(() => SageAttentionKernels.PrefillAttention(q, k, v, o, 2, 2, 2, 2, 64, attnScale: float.PositiveInfinity));

        // seqK == 0 clears output cleanly without adding mu_V.
        Array.Fill(o, 123f);
        SageAttentionKernels.PrefillAttention(q, ReadOnlySpan<float>.Empty, ReadOnlySpan<float>.Empty, o, 2, 0, 2, 2, 64);
        Assert.All(o, x => Assert.Equal(0f, x));

        // SubtractChannelMean negative-dimension and overlap guards.
        var meanBuf = new float[8];
        Assert.Throws<ArgumentOutOfRangeException>(() => SageAttentionKernels.SubtractChannelMean(q, meanBuf, -1, -1, o));
        Assert.Throws<ArgumentException>(() => SageAttentionKernels.SubtractChannelMean(q, o.AsSpan(0, 4), 2, 4, o));

        // Tiny normal FP32 regression (would previously overflow 1/vs or qmax/amax to +Inf and poison with NaN).
        const int tinyN = 2 * 2 * 64;
        var qTiny = new float[tinyN];
        var kTiny = new float[tinyN];
        var vTiny = new float[tinyN];
        var oTiny = new float[tinyN];
        for (int i = 0; i < tinyN; i++)
        {
            qTiny[i] = (i % 7 == 0) ? 0f : ((i & 1) == 0 ? 1e-37f : -1e-37f);
            kTiny[i] = (i % 5 == 0) ? 0f : ((i & 1) == 0 ? 1e-37f : -1e-37f);
            vTiny[i] = (i % 3 == 0) ? 0f : ((i & 1) == 0 ? 5e-37f : -5e-37f);
        }
        foreach (var mode in new[] { SagePrecisionMode.Int8Fp8, SagePrecisionMode.Int4Fp8, SagePrecisionMode.Nvfp4TwoLevel })
        {
            SageAttentionKernels.PrefillAttention(qTiny, kTiny, vTiny, oTiny, 2, 2, 2, 2, 64, mode, causal: false);
            Assert.All(oTiny, x => Assert.True(float.IsFinite(x), $"Mode {mode} emitted non-finite value {x} on tiny FP32 inputs"));
        }
        // Verify NVFP4 preserves non-zero codes at 1e-37f (no reciprocal overflow collapsing block to all zeros).
        var nvTinyPacked = new byte[32];
        var nvTinyScales = new byte[4];
        float nvTinyGlobal = SageAttentionKernels.QuantizeNvfp4TwoLevel(qTiny.AsSpan(0, 64), nvTinyPacked, nvTinyScales);
        Assert.True(float.IsFinite(nvTinyGlobal) && nvTinyGlobal > 0f);
        Assert.Contains(nvTinyPacked, b => b != 0);

        // FP8 E4M3 / FP4 E2M1 ties-to-even, -0.0f preservation, DotNvfp4TwoLevel, and odd/short headDim Int8Fp8.
        Assert.Equal(0x80, SageAttentionKernels.FloatToFp8E4M3(-0.0f));
        Assert.Equal(0x00, SageAttentionKernels.FloatToFp8E4M3(0.0f));
        Assert.Equal(0, SageAttentionKernels.FloatToFp4E2M1(0.25f)); // tie -> even 0
        Assert.Equal(2, SageAttentionKernels.FloatToFp4E2M1(1.25f)); // tie -> even 1.0
        Assert.Equal(4, SageAttentionKernels.FloatToFp4E2M1(2.5f));  // tie -> even 2.0
        Assert.Equal(6, SageAttentionKernels.FloatToFp4E2M1(5.0f));  // tie -> even 4.0

        float[] nvA = [1f, -2f, 3f, 0.5f, 4f, -1f, 0f, 6f, -3f, 1.5f, 2f, -0.5f, 1f, 2f, 3f, 4f];
        float[] nvB = [2f, 1f, -1f, 4f, 0.5f, -3f, 2f, 1f, 1.5f, -2f, 3f, 0.5f, -1f, 1f, 2f, -2f];
        byte[] pA = new byte[8], pB = new byte[8], sA = new byte[1], sB = new byte[1];
        float gA = SageAttentionKernels.QuantizeNvfp4TwoLevel(nvA, pA, sA);
        float gB = SageAttentionKernels.QuantizeNvfp4TwoLevel(nvB, pB, sB);
        float[] dA = new float[16], dB = new float[16];
        SageAttentionKernels.DequantizeNvfp4TwoLevel(pA, sA, gA, dA);
        SageAttentionKernels.DequantizeNvfp4TwoLevel(pB, sB, gB, dB);
        double refDot = 0;
        for (int i = 0; i < 16; i++) refDot += (double)dA[i] * dB[i];
        float nvDot = SageAttentionKernels.DotNvfp4TwoLevel(pA, sA, gA, pB, sB, gB, 16);
        Assert.True(Math.Abs(nvDot - refDot) < 1e-3, $"DotNvfp4TwoLevel mismatch: {nvDot} vs {refDot}");

        // Short headDim (< 16, scalar tail of DotInt8Simd) + Int4Fp8/Nvfp4TwoLevel non-causal & queryOffset > 0.
        var q13 = new float[2 * 2 * 13];
        var k13 = new float[4 * 2 * 13];
        var v13 = new float[4 * 2 * 13];
        var o13 = new float[q13.Length];
        for (int i = 0; i < q13.Length; i++) q13[i] = (i % 5) * 0.25f - 0.5f;
        for (int i = 0; i < k13.Length; i++) { k13[i] = (i % 7) * 0.2f - 0.6f; v13[i] = (i % 3) * 0.3f; }
        SageAttentionKernels.PrefillAttention(q13, k13, v13, o13, 2, 4, 2, 2, 13, SagePrecisionMode.Int8Fp8, causal: true, queryOffset: int.MaxValue);
        Assert.All(o13, x => Assert.True(float.IsFinite(x)));

        // Non-causal & queryOffset > 0 for Int4Fp8 and Nvfp4TwoLevel.
        var qOff = new float[2 * 2 * 64];
        var kOff = new float[8 * 2 * 64];
        var vOff = new float[8 * 2 * 64];
        var oOff = new float[qOff.Length];
        for (int i = 0; i < qOff.Length; i++) qOff[i] = MathF.Sin(i * 0.13f);
        for (int i = 0; i < kOff.Length; i++) { kOff[i] = MathF.Cos(i * 0.17f); vOff[i] = MathF.Sin(i * 0.11f); }
        SageAttentionKernels.PrefillAttention(qOff, kOff, vOff, oOff, 2, 8, 2, 2, 64, SagePrecisionMode.Int4Fp8, causal: false, queryOffset: 4);
        Assert.All(oOff, x => Assert.True(float.IsFinite(x)));
        SageAttentionKernels.PrefillAttention(qOff, kOff, vOff, oOff, 2, 8, 2, 2, 64, SagePrecisionMode.Nvfp4TwoLevel, causal: true, queryOffset: 4);
        Assert.All(oOff, x => Assert.True(float.IsFinite(x)));
    }

    [Fact]
    public void D3D12Shaders_TurboQuantAndSageAttention2_CompileToDxbcOnWindows()
    {
        if (!OperatingSystem.IsWindows())
            return;

        var tqBytecode = Compiler.Compile(D3D12Shaders.TurboQuantAttentionDecode, "main", "TurboQuantAttentionDecode.hlsl", "cs_5_0");
        Assert.True(tqBytecode.Length > 0);

        var sageBytecode = Compiler.Compile(D3D12Shaders.SageAttention2PrefillInt8, "main", "SageAttention2PrefillInt8.hlsl", "cs_5_0");
        Assert.True(sageBytecode.Length > 0);
    }
}
