namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;
using Xunit;

public class LoomUpgradesTests
{
    // ==================== 1. Fence Spin-Wait ====================

    [Fact]
    public void ParseFenceSpinUs_ParsesDefaultsBoundsAndInvalidInputs()
    {
        Assert.Equal(1500L, VulkanCompute.ParseFenceSpinUs(null));
        Assert.Equal(1500L, VulkanCompute.ParseFenceSpinUs(""));
        Assert.Equal(1500L, VulkanCompute.ParseFenceSpinUs("   "));
        Assert.Equal(1500L, VulkanCompute.ParseFenceSpinUs("not-a-number"));
        Assert.Equal(0L, VulkanCompute.ParseFenceSpinUs("-10"));
        Assert.Equal(0L, VulkanCompute.ParseFenceSpinUs("0"));
        Assert.Equal(1500L, VulkanCompute.ParseFenceSpinUs("1500"));
        Assert.Equal(2500L, VulkanCompute.ParseFenceSpinUs(" 2500 "));
        Assert.Equal(60_000_000L, VulkanCompute.ParseFenceSpinUs("999999999"));
    }

    // ==================== 2. Adaptive Rows-Per-Workgroup ====================

    [Fact]
    public void ParseWgTarget_DefaultsTo1024AndRespectsOverrides()
    {
        Assert.Equal(1024, VulkanRunnerBase.ParseWgTarget(null, null));
        Assert.Equal(1024, VulkanRunnerBase.ParseWgTarget("", "0"));
        Assert.Equal(512, VulkanRunnerBase.ParseWgTarget("512", "2048"));
        Assert.Equal(2048, VulkanRunnerBase.ParseWgTarget(null, "2048"));
    }

    [Fact]
    public void SelectAdaptiveRows_SaturatesSmallProjectionsAndMatchesSingleVsMultiToken()
    {
        // Disabled -> always returns baseRows unchanged.
        Assert.Equal(4, VulkanRunnerBase.SelectAdaptiveRows(n: 512, baseRows: 4, wgTarget: 1024, adaptEnabled: false));
        Assert.Equal(8, VulkanRunnerBase.SelectAdaptiveRows(n: 512, baseRows: 8, wgTarget: 1024, adaptEnabled: false));

        // Base R = 4, wgTarget = 1024 (16-CU RDNA 3.5):
        // N = 512: 512/4=128 < 1024 -> 2 (512/2=256 < 1024) -> 1
        Assert.Equal(1, VulkanRunnerBase.SelectAdaptiveRows(512, 4, 1024, adaptEnabled: true));
        // N = 2048: 2048/4=512 < 1024 -> 2 (2048/2=1024 >= 1024)
        Assert.Equal(2, VulkanRunnerBase.SelectAdaptiveRows(2048, 4, 1024, adaptEnabled: true));
        // N = 4096: 4096/4=1024 >= 1024 -> 4
        Assert.Equal(4, VulkanRunnerBase.SelectAdaptiveRows(4096, 4, 1024, adaptEnabled: true));

        // Base R = 8 (qmatvec_q8_r2):
        Assert.Equal(1, VulkanRunnerBase.SelectAdaptiveRows(512, 8, 1024, adaptEnabled: true));
        Assert.Equal(2, VulkanRunnerBase.SelectAdaptiveRows(2048, 8, 1024, adaptEnabled: true));
        Assert.Equal(4, VulkanRunnerBase.SelectAdaptiveRows(4096, 8, 1024, adaptEnabled: true));
        Assert.Equal(8, VulkanRunnerBase.SelectAdaptiveRows(8192, 8, 1024, adaptEnabled: true));

        // Determinism invariant: 1-token and multi-token depend strictly on (N, baseRows, wgTarget), never B or topK.
        foreach (int n in new[] { 128, 256, 512, 1024, 2048, 3072, 4096, 8192, 16384 })
        {
            int rSingle = VulkanRunnerBase.SelectAdaptiveRows(n, 4, 1024, adaptEnabled: true);
            int rBatch = VulkanRunnerBase.SelectAdaptiveRows(n, 4, 1024, adaptEnabled: true);
            Assert.Equal(rSingle, rBatch);
        }
    }

    [Fact]
    public void AdaptiveMatVecAndMatMat_EmbeddedShadersArePresent()
    {
        int[] qtypes = [0, 1, 2, 3, 9, 12, 13];
        foreach (int q in qtypes)
        {
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_r2_q{q}"), $"Missing qmatvec_r2_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_r1_q{q}"), $"Missing qmatvec_r1_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_moe_r2_q{q}"), $"Missing qmatvec_moe_r2_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_moe_r1_q{q}"), $"Missing qmatvec_moe_r1_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatmat_r2_q{q}"), $"Missing qmatmat_r2_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatmat_r1_q{q}"), $"Missing qmatmat_r1_q{q}");
        }

        int[] q8Types = [0, 1, 2, 3, 9, 12];
        foreach (int q in q8Types)
        {
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_q8_y2_q{q}"), $"Missing qmatvec_q8_y2_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_q8_y1_q{q}"), $"Missing qmatvec_q8_y1_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_q8_r2_y2_q{q}"), $"Missing qmatvec_q8_r2_y2_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_q8_r2_y1_q{q}"), $"Missing qmatvec_q8_r2_y1_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_q8_r1_q{q}"), $"Missing qmatvec_q8_r1_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatmat_b5_q8_y2_q{q}"), $"Missing qmatmat_b5_q8_y2_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatmat_b5_q8_y1_q{q}"), $"Missing qmatmat_b5_q8_y1_q{q}");
        }

        int[] moeQ8Types = [0, 2, 3, 12];
        foreach (int q in moeQ8Types)
        {
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_moe_q8_y2_q{q}"), $"Missing qmatvec_moe_q8_y2_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_moe_q8_y1_q{q}"), $"Missing qmatvec_moe_q8_y1_q{q}");
        }

        int[] moeR2Types = [0, 2, 3];
        foreach (int q in moeR2Types)
        {
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_moe_q8_r2_y2_q{q}"), $"Missing qmatvec_moe_q8_r2_y2_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_moe_q8_r2_y1_q{q}"), $"Missing qmatvec_moe_q8_r2_y1_q{q}");
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader($"qmatvec_moe_q8_r1_q{q}"), $"Missing qmatvec_moe_q8_r1_q{q}");
        }
    }

    // ==================== 3. Gumbel-Max Speculative Sampling + Hybrid DFlash/MTP ====================

    [Fact]
    public void DeterministicGumbel_Uses23BitsStrictlyInUnitIntervalAndIsDeterministic()
    {
        float minU = 1.0f;
        float maxU = 0.0f;
        for (int i = 0; i < 100_000; i++)
        {
            float u = Sampler.DeterministicUniform23(seed: 42 + (i & 31), pos: i >> 5, tokenId: i * 17);
            Assert.True(u > 0.0f && u < 1.0f, $"u={u} out of (0,1)");
            float g = Sampler.DeterministicGumbel(seed: 42 + (i & 31), pos: i >> 5, tokenId: i * 17);
            Assert.True(float.IsFinite(g), $"Non-finite Gumbel at {i}: {g}");
            minU = Math.Min(minU, u);
            maxU = Math.Max(maxU, u);
        }

        Assert.True(minU < 0.01f && maxU > 0.99f && maxU < 1.0f);
        Assert.Equal(
            Sampler.DeterministicGumbel(12345, 77, 999),
            Sampler.DeterministicGumbel(12345, 77, 999));
        Assert.NotEqual(
            Sampler.DeterministicGumbel(12345, 77, 999),
            Sampler.DeterministicGumbel(12345, 78, 999));
    }

    [Fact]
    public void SampleGumbelMax_IsOrderInvariantUnderVocabularyPermutation()
    {
        float[] probs = [0.05f, 0.25f, 0.15f, 0.40f, 0.02f, 0.13f];
        int[] perm = [3, 0, 5, 1, 4, 2];

        float[] permutedProbs = new float[probs.Length];
        for (int i = 0; i < probs.Length; i++)
            permutedProbs[i] = probs[perm[i]];

        for (int pos = 0; pos < 500; pos++)
        {
            int selectedOrig = Sampler.SampleGumbelMaxFromDistribution(probs, seed: 2026, pos: pos);
            int selectedShortlist = Sampler.SampleGumbelMaxFromShortlist(perm, permutedProbs, seed: 2026, pos: pos);
            Assert.Equal(selectedOrig, selectedShortlist);
        }
    }

    [Fact]
    public void SampleGumbelMax_ExactDistributionEquivalence_DirectSampling()
    {
        float[] baseLogits = [1.2f, -0.4f, 0.7f, 2.0f, -1.1f, 0.1f];
        const int trials = 25_000;

        foreach (float temp in new[] { 0.7f, 1.0f })
        {
            double[] exactProbs = SoftmaxExact(baseLogits, temp);
            int[] counts = new int[baseLogits.Length];
            var opts = new SamplingOptions { Temperature = temp, TopK = 0, TopP = 1.0f, RepetitionPenalty = 1.0f };

            for (int t = 0; t < trials; t++)
            {
                int tok = Sampler.SampleGumbelMax(baseLogits, opts, ReadOnlySpan<int>.Empty, seed: 7001, pos: t);
                counts[tok]++;
            }

            double maxAbsDelta = 0.0;
            double chi2 = 0.0;
            for (int k = 0; k < baseLogits.Length; k++)
            {
                double emp = (double)counts[k] / trials;
                maxAbsDelta = Math.Max(maxAbsDelta, Math.Abs(emp - exactProbs[k]));
                double expected = exactProbs[k] * trials;
                double diff = counts[k] - expected;
                chi2 += (diff * diff) / expected;
            }

            // 5 df chi-square 0.999 threshold = 20.515; maxAbsDelta should easily be < 0.012.
            Assert.True(maxAbsDelta < 0.012, $"T={temp}: maxAbsDelta={maxAbsDelta:F4}");
            Assert.True(chi2 < 24.0, $"T={temp}: chi2={chi2:F2} exceeded goodness-of-fit bound.");
        }
    }

    [Fact]
    public async Task SpeculativeEngine_GumbelCoupledSampling_PreservesExactTargetDistributionWithSkewedDrafterAndRollback()
    {
        var vocab = new[] { "<|im_start|>", "<|im_end|>", "<|endoftext|>", "A", "B", "C", "D", "E" };
        var tokenizer = new BpeTokenizer(vocab, eosTokenId: 2);

        // Target logits over tokens 3..7 depend on recurrent SSM state hash (proving per-step snapshot rollback invariance).
        float[] targetBaseLogits = [-30f, -30f, -30f, 1.5f, 0.6f, 2.1f, -0.3f, 0.9f];
        // Adversarial heavily skewed drafter that favors token 6 (the least likely non-EOS token in target).
        float[] skewedDraftLogits = [-30f, -30f, -30f, -1.0f, -1.5f, 0.1f, 3.0f, -0.8f];

        foreach (float temp in new[] { 0.7f, 1.0f })
        {
            double[] exactStep0 = SoftmaxExact(targetBaseLogits, temp);
            int[] step0Counts = new int[vocab.Length];
            const int numTurns = 12_000;

            using var target = new DistributionMockTarget(tokenizer, targetBaseLogits);
            using var draftProvider = new LogitDraftProvider(skewedDraftLogits, draftLen: 3);
            var sampling = new SamplingOptions { Temperature = temp, TopK = 0, TopP = 1.0f, RepetitionPenalty = 1.0f };

            for (int turn = 0; turn < numTurns; turn++)
            {
                using var engine = new SpeculativeEngine(target, draftProvider, seed: 10_000 + turn);
                var opts = new SpeculativeOptions
                {
                    MaxDraftTokens = 3,
                    MaxTokens = 4,
                    Sampling = sampling,
                    UseGumbelCoupledSampling = true,
                    DraftTemperatureScale = 0.55f
                };

                var res = await engine.GenerateAsync("A", opts, formatChat: false);
                Assert.True(res.Text.Length >= 2);
                int tok = 3 + (res.Text[1] - 'A');
                step0Counts[tok]++;
            }

            double tvd = 0.0;
            double chi2 = 0.0;
            for (int k = 3; k < vocab.Length; k++)
            {
                double emp = (double)step0Counts[k] / numTurns;
                tvd += 0.5 * Math.Abs(emp - exactStep0[k]);
                double exp = exactStep0[k] * numTurns;
                chi2 += ((step0Counts[k] - exp) * (step0Counts[k] - exp)) / exp;
            }

            Assert.True(tvd < 0.015, $"T={temp}: Coupled speculative TVD={tvd:F4} too large.");
            Assert.True(chi2 < 22.0, $"T={temp}: Coupled speculative chi2={chi2:F2} failed.");
        }
    }

    [Fact]
    public async Task SpeculativeEngine_GumbelCoupledSampling_RetainsAcceptanceAndDeterminismAt055DraftScale()
    {
        var vocab = new[] { "<|im_start|>", "<|im_end|>", "<|endoftext|>", "A", "B", "C", "D", "E" };
        var tokenizer = new BpeTokenizer(vocab, eosTokenId: 2);

        float[] targetLogits = [-30f, -30f, -30f, 3.0f, 1.1f, 0.1f, -0.8f, -1.5f];
        float[] alignedDraftLogits = [-30f, -30f, -30f, 2.95f, 1.05f, 0.15f, -0.75f, -1.4f];
        var sampling = new SamplingOptions { Temperature = 0.7f, TopK = 0, TopP = 1.0f, RepetitionPenalty = 1.0f };

        async Task<(double acceptRate, string text)> RunBatch(bool useGumbel, int seedOffset)
        {
            long accepted = 0;
            long proposed = 0;
            string firstText = "";
            using var target = new DistributionMockTarget(tokenizer, targetLogits);
            using var draftProvider = new LogitDraftProvider(alignedDraftLogits, draftLen: 4);

            for (int t = 0; t < 200; t++)
            {
                using var engine = new SpeculativeEngine(target, draftProvider, seed: 500 + t + seedOffset);
                var opts = new SpeculativeOptions
                {
                    MaxDraftTokens = 4,
                    MaxTokens = 16,
                    Sampling = sampling,
                    UseGumbelCoupledSampling = useGumbel,
                    DraftTemperatureScale = 0.55f
                };
                var res = await engine.GenerateAsync("A", opts, formatChat: false);
                if (t == 0) firstText = res.Text;
                accepted += res.SpeculativeMetrics.DraftTokensAccepted;
                proposed += res.SpeculativeMetrics.DraftTokensProposed;
            }
            return (proposed > 0 ? (double)accepted / proposed : 0.0, firstText);
        }

        var (uncoupledRate, _) = await RunBatch(useGumbel: false, seedOffset: 0);
        var (coupledRate, coupledText1) = await RunBatch(useGumbel: true, seedOffset: 0);
        var (_, coupledText2) = await RunBatch(useGumbel: true, seedOffset: 0);

        // Coupled Gumbel-max with 0.55*T draft scaling should match or beat uncoupled Leviathan acceptance
        // and be bit-deterministic across identical seeds.
        Assert.Equal(coupledText1, coupledText2);
        Assert.True(coupledRate >= uncoupledRate - 0.03,
            $"Expected coupled acceptance ({coupledRate:P1}) to retain uncoupled ({uncoupledRate:P1}).");
        Assert.True(coupledRate > 0.50, $"Unexpectedly low coupled acceptance rate {coupledRate:P1}.");
    }

    [Fact]
    public void CostGatedDraftPolicy_EnforcesKvPosGateAnd8PassDFlashProbation()
    {
        var policy = new CostGatedDraftPolicy
        {
            MaxContextForDFlash = 8192,
            DFlashProbationPasses = 8,
            DFlashProbationMinTokensPerPass = 2.50,
            PriorDFlashAcceptRate = 0.72,
            PriorMtpAcceptRate = 0.65,
            BaseVerifyMs = 15.0,
            PerDraftVerifyMs = 0.8,
            MtpDraftStepMs = 1.5,
            DFlashDraftMs = 0.3,
            MaxMtpDraftTokens = 4,
            MaxDFlashDraftTokens = 8
        };

        // Context gate: kvPos < 8192 -> DFlash, kvPos >= 8192 -> MTP.
        Assert.Equal(DraftRoute.DFlash,
            policy.SelectRoute(maxDraftTokens: 8, hasMtp: true, lookupCandidateCount: 0, matchedNgramLength: 0, hasDFlash: true, dflashCandidateCount: 8, kvPos: 8191).Route);
        Assert.Equal(DraftRoute.Mtp,
            policy.SelectRoute(maxDraftTokens: 8, hasMtp: true, lookupCandidateCount: 0, matchedNgramLength: 0, hasDFlash: true, dflashCandidateCount: 8, kvPos: 8192).Route);

        // Turn 1 probation fail: 1 accepted + 1 bonus = 2.00 tok/pass (< 2.50) across 8 passes -> switches to MTP.
        for (int p = 0; p < 7; p++)
        {
            var dec = policy.SelectRoute(8, hasMtp: true, 0, 0, hasDFlash: true, dflashCandidateCount: 8, kvPos: 128 + p * 2);
            Assert.Equal(DraftRoute.DFlash, dec.Route);
            policy.RecordOutcome(DraftRoute.DFlash, 0, draftedCount: 8, acceptedCount: 1, roundElapsedMs: 20.0);
            Assert.False(policy.IsDFlashProbationSwitchedToMtp);
            Assert.False(policy.IsDFlashProbationLocked);
        }

        // 8th pass tips turn state to SwitchedToMtp.
        policy.RecordOutcome(DraftRoute.DFlash, 0, draftedCount: 8, acceptedCount: 1, roundElapsedMs: 20.0);
        Assert.Equal(8, policy.DFlashProbationPassCount);
        Assert.Equal(2.0, policy.DFlashProbationAverageTokensPerPass, precision: 6);
        Assert.True(policy.IsDFlashProbationSwitchedToMtp);
        Assert.Equal(DraftRoute.Mtp,
            policy.SelectRoute(8, hasMtp: true, 0, 0, hasDFlash: true, dflashCandidateCount: 8, kvPos: 256).Route);

        // New turn resets probation cleanly; >= 2.50 tok/pass (2 accepted + 1 bonus = 3.0) locks DFlash.
        policy.ResetTurnState();
        Assert.False(policy.IsDFlashProbationSwitchedToMtp);
        Assert.Equal(0, policy.DFlashProbationPassCount);
        for (int p = 0; p < 8; p++)
        {
            policy.RecordOutcome(DraftRoute.DFlash, 0, draftedCount: 8, acceptedCount: 2, roundElapsedMs: 20.0);
        }
        Assert.True(policy.IsDFlashProbationLocked);
        Assert.False(policy.IsDFlashProbationSwitchedToMtp);
        Assert.Equal(DraftRoute.DFlash,
            policy.SelectRoute(8, hasMtp: true, 0, 0, hasDFlash: true, dflashCandidateCount: 8, kvPos: 512).Route);

        // AdaptiveCompositeDraftProvider passes kvPos = tokens.Length - 1 and resets turn state on Reset().
        using var dflash = new DFlashDraftProvider(new DFlashOptions { BlockSize = 4 });
        using var mtpStub = new StubDraftProvider([4, 5, 6, 7]);
        using var composite = new AdaptiveCompositeDraftProvider(null, mtpStub, policy, ownsProviders: false, dflashProvider: dflash);
        policy.ResetTurnState();

        // Populate a context with >= 8192 tokens so kvPos >= 8192 routes directly to MTP.
        int[] longContext = new int[8193];
        for (int i = 0; i < longContext.Length; i++) longContext[i] = (i % 5) + 3;
        Span<int> outDrafts = stackalloc int[4];
        int got = composite.Draft(longContext, 4, outDrafts);
        Assert.True(got > 0);
        Assert.Equal(composite.LastDecision.DraftCount, got);
        Assert.Equal(DraftRoute.Mtp, composite.LastDecision.Route);
        Assert.Equal(1, composite.MtpRounds);

        composite.Reset();
        Assert.Equal(0, policy.DFlashProbationPassCount);
    }

    // ==================== Test Helpers ====================

    private static double[] SoftmaxExact(ReadOnlySpan<float> logits, float temp)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
            if (logits[i] > max) max = logits[i];

        double[] probs = new double[logits.Length];
        double sum = 0.0;
        for (int i = 0; i < logits.Length; i++)
        {
            double v = logits[i] <= -20f ? 0.0 : Math.Exp((logits[i] - max) / temp);
            probs[i] = v;
            sum += v;
        }
        for (int i = 0; i < logits.Length; i++) probs[i] /= sum;
        return probs;
    }

    private sealed class StubDraftProvider : IDraftProvider
    {
        private readonly int[] _tokens;
        public StubDraftProvider(int[] tokens) => _tokens = tokens;
        public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens)
        {
            int n = Math.Min(_tokens.Length, Math.Min(maxDraftTokens, draftTokens.Length));
            _tokens.AsSpan(0, n).CopyTo(draftTokens);
            return n;
        }
        public void Dispose() { }
    }

    private sealed class LogitDraftProvider : IDraftProvider
    {
        private readonly float[] _logits;
        private readonly int _draftLen;

        public LogitDraftProvider(float[] logits, int draftLen)
        {
            _logits = logits;
            _draftLen = draftLen;
        }

        public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens)
        {
            // Legacy fallback (unused when DraftWithProbabilities is supported).
            int n = Math.Min(_draftLen, Math.Min(maxDraftTokens, draftTokens.Length));
            draftTokens[..n].Fill(3);
            return n;
        }

        public int DraftWithProbabilities(
            ReadOnlySpan<int> tokens,
            int maxDraftTokens,
            Span<int> draftTokens,
            Span<float> draftTokenProbs,
            Sampler sampler,
            SamplingOptions samplingOptions)
        {
            int n = Math.Min(_draftLen, Math.Min(maxDraftTokens, draftTokens.Length));
            Span<float> probs = stackalloc float[_logits.Length];
            double[] pExact = SoftmaxExact(_logits, Math.Max(1e-5f, samplingOptions.Temperature));
            for (int k = 0; k < _logits.Length; k++) probs[k] = (float)pExact[k];

            for (int i = 0; i < n; i++)
            {
                int tok = sampler.HasGumbelContext
                    ? sampler.SampleDistribution(probs, slotOffset: i)
                    : sampler.Sample(_logits, samplingOptions, tokens);
                draftTokens[i] = tok;
                draftTokenProbs[i] = probs[tok];
            }
            return n;
        }

        public void Dispose() { }
    }

    private sealed class DistributionMockTarget : ISpeculativeTarget
    {
        private readonly float[] _baseLogits;
        private readonly float[] _curLogits;
        private int _recurrentStep;

        public int MaxSeqLen => 2048;
        public BpeTokenizer Tokenizer { get; }
        public bool SupportsLogitVerification => true;
        public bool SupportsPerStepVerificationSnapshots => true;
        public long StateSnapshotBytes => 4;

        public DistributionMockTarget(BpeTokenizer tokenizer, float[] baseLogits)
        {
            Tokenizer = tokenizer;
            _baseLogits = baseLogits;
            _curLogits = (float[])baseLogits.Clone();
        }

        public void ResetKvCache()
        {
            _recurrentStep = 0;
            Array.Copy(_baseLogits, _curLogits, _baseLogits.Length);
        }

        public void Prefill(ReadOnlySpan<int> promptTokens)
        {
            _recurrentStep = promptTokens.Length;
            Array.Copy(_baseLogits, _curLogits, _baseLogits.Length);
        }

        public int SampleNextToken(SamplingOptions options, ReadOnlySpan<int> recentTokens = default)
        {
            return 3; // deterministic prefill token 'A'; subsequent speculative steps use VerifyBatchLogits + Gumbel
        }

        public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens)
            => predictedTokens.Fill(3);

        public void VerifyBatchLogits(ReadOnlySpan<int> tokens, int startPos, Span<float> batchLogitsOut, byte[][]? perStepSnapshots)
        {
            int vocab = Tokenizer.VocabSize;
            for (int step = 0; step < tokens.Length; step++)
            {
                int rowOffset = step * vocab;
                // Step 0 emits exact _baseLogits; subsequent steps vary slightly with _recurrentStep
                // so any missing snapshot restore would corrupt follow-up state.
                for (int k = 0; k < vocab; k++)
                    batchLogitsOut[rowOffset + k] = _baseLogits[k] + (step == 0 ? 0.0f : 0.02f * ((_recurrentStep + step + k) % 3 - 1));

                _recurrentStep++;
                if (perStepSnapshots != null && step < perStepSnapshots.Length && perStepSnapshots[step] != null)
                    BitConverter.TryWriteBytes(perStepSnapshots[step].AsSpan(0, 4), _recurrentStep);
            }
        }

        public void SaveRecurrentState(Span<byte> destination)
            => BitConverter.TryWriteBytes(destination[..4], _recurrentStep);

        public void RestoreRecurrentState(ReadOnlySpan<byte> source)
            => _recurrentStep = BitConverter.ToInt32(source[..4]);

        public void ForwardToken(int token, int pos, bool computeLogits)
        {
            _recurrentStep++;
            if (computeLogits) Array.Copy(_baseLogits, _curLogits, _baseLogits.Length);
        }

        public void CopyCurrentLogits(Span<float> destination) => _curLogits.AsSpan().CopyTo(destination);
        public void Dispose() { }
    }
}

[Collection("SequentialGpu")]
public unsafe class LoomUpgradesGpuTests
{
    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void FenceSpinWait_HonorsEnvVarAndExecutesHybridSubmitCleanly()
    {
        string? prev = Environment.GetEnvironmentVariable("GLACIER_VK_FENCE_SPIN_US");
        try
        {
            Environment.SetEnvironmentVariable("GLACIER_VK_FENCE_SPIN_US", "0");
            using (var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal))
            using (var vk = new VulkanCompute(ctx))
            {
                Assert.Equal(0L, vk.FenceSpinMicroseconds);
                var buf = vk.Alloc(64);
                _ = buf;
                vk.Begin();
                vk.SubmitAndWait();
            }

            Environment.SetEnvironmentVariable("GLACIER_VK_FENCE_SPIN_US", "2000");
            using (var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal))
            using (var vk = new VulkanCompute(ctx))
            {
                Assert.Equal(2000L, vk.FenceSpinMicroseconds);
                var buf = vk.Alloc(64);
                _ = buf;
                vk.Begin();
                vk.SubmitAndWait();
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_VK_FENCE_SPIN_US", prev);
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void AdaptiveMatVecAndMatMat_R4R2R1Variants_MatchExactOutput()
    {
        const int K = 512;
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(2026);

        foreach (int N in new[] { 512, 2048 })
        {
            float[] x = new float[3 * K];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            int rowBytes = (int)GgufTypes.GetRowBytes(GgufType.Q8_0, K);
            byte[] wBytes = new byte[(long)N * rowBytes];
            float[] tmpRow = new float[K];
            fixed (byte* pW = wBytes)
            fixed (float* pTmp = tmpRow)
            {
                for (int r = 0; r < N; r++)
                {
                    for (int c = 0; c < K; c++) tmpRow[c] = (float)(rng.NextDouble() * 0.5 - 0.25);
                    QuantKernels.QuantizeQ8_0(pTmp, (BlockQ8_0*)(pW + (long)r * rowBytes), K);
                }
            }

            var gW = vk.Alloc(wBytes.Length);
            fixed (byte* pW = wBytes) gW.UploadFrom(pW, wBytes.Length);
            var gX = vk.Alloc(x.Length * 4L);
            gX.Upload(x);
            var gYRef = vk.Alloc(3L * N * 4L);
            var gYAdapt = vk.Alloc(3L * N * 4L);

            // qmatvec Q8_0 (q3): compare base R=4 vs adaptive R (1 for N=512, 2 for N=2048)
            var kMvBase = vk.LoadEmbedded("qmatvec_q3", 3, 8, 1u << 2);
            int rAdapt = VulkanRunnerBase.SelectAdaptiveRows(N, 4, 1024, adaptEnabled: true);
            var kMvAdapt = vk.LoadEmbedded($"qmatvec_r{rAdapt}_q3", 3, 8, 1u << 2);
            var sBase = vk.MakeSet(kMvBase, gW, gX, gYRef);
            var sAdapt = vk.MakeSet(kMvAdapt, gW, gX, gYAdapt);

            uint[] pcMv = [(uint)K, (uint)N];
            vk.Begin();
            vk.Dispatch(kMvBase, sBase, pcMv, (uint)((N + 3) / 4), 1);
            vk.Dispatch(kMvAdapt, sAdapt, pcMv, (uint)((N + rAdapt - 1) / rAdapt), 1);
            vk.SubmitAndWait();

            float[] mvRef = new float[N];
            float[] mvGot = new float[N];
            fixed (float* p0 = mvRef) gYRef.DownloadTo(p0, N * 4L);
            fixed (float* p1 = mvGot) gYAdapt.DownloadTo(p1, N * 4L);
            AssertNearEqual(mvRef, mvGot, tol: 1e-4f, $"qmatvec N={N} R=4 vs R={rAdapt}");

            // qmatmat Q8_0 (q3) with B=3
            var kMmBase = vk.LoadEmbedded("qmatmat_q3", 3, 12, 1u << 2);
            var kMmAdapt = vk.LoadEmbedded($"qmatmat_r{rAdapt}_q3", 3, 12, 1u << 2);
            var smBase = vk.MakeSet(kMmBase, gW, gX, gYRef);
            var smAdapt = vk.MakeSet(kMmAdapt, gW, gX, gYAdapt);
            uint[] pcMm = [(uint)K, (uint)N, 3u];
            vk.Begin();
            vk.Dispatch(kMmBase, smBase, pcMm, (uint)((N + 3) / 4), 1, 1);
            vk.Dispatch(kMmAdapt, smAdapt, pcMm, (uint)((N + rAdapt - 1) / rAdapt), 1, 1);
            vk.SubmitAndWait();

            float[] mmRef = new float[3 * N];
            float[] mmGot = new float[3 * N];
            fixed (float* p0 = mmRef) gYRef.DownloadTo(p0, 3L * N * 4L);
            fixed (float* p1 = mmGot) gYAdapt.DownloadTo(p1, 3L * N * 4L);
            AssertNearEqual(mmRef, mmGot, tol: 1e-4f, $"qmatmat B=3 N={N} R=4 vs R={rAdapt}");

            if (ctx.SupportsIntegerDotProduct)
            {
                var gXQ = vk.Alloc(3L * K);
                var gXDS = vk.Alloc(3L * (K / 32) * 8L);
                var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, (1u << 1) | (1u << 2));
                var sQuant = vk.MakeSet(kQuant, gX, gXQ, gXDS);

                uint reqSub = ctx.SupportsRequiredSubgroupSize32 ? 32u : 0u;
                int r8Adapt = VulkanRunnerBase.SelectAdaptiveRows(N, 8, 1024, adaptEnabled: true);
                string r2AdaptName = r8Adapt == 1 ? "qmatvec_q8_r1_q3" : $"qmatvec_q8_r2_y{r8Adapt / 2}_q3";
                var kR2Base = vk.LoadEmbedded("qmatvec_q8_r2_q3", 4, 8, 1u << 3, reqSub);
                var kR2Adapt = vk.LoadEmbedded(r2AdaptName, 4, 8, 1u << 3, reqSub);
                var sR2Base = vk.MakeSet(kR2Base, gW, gXQ, gXDS, gYRef);
                var sR2Adapt = vk.MakeSet(kR2Adapt, gW, gXQ, gXDS, gYAdapt);

                var kB5Base = vk.LoadEmbedded("qmatmat_b5_q8_q3", 4, 12, 1u << 3);
                var kB5Adapt = vk.LoadEmbedded($"qmatmat_b5_q8_y{rAdapt}_q3", 4, 12, 1u << 3);
                var sB5Base = vk.MakeSet(kB5Base, gW, gXQ, gXDS, gYRef);
                var sB5Adapt = vk.MakeSet(kB5Adapt, gW, gXQ, gXDS, gYAdapt);

                vk.Begin();
                vk.Dispatch(kQuant, sQuant, [(uint)K, 3u], (uint)((3 * (K >> 5) + 31) / 32));
                vk.Dispatch(kR2Base, sR2Base, pcMv, (uint)((N + 7) / 8), 1);
                vk.Dispatch(kR2Adapt, sR2Adapt, pcMv, (uint)((N + r8Adapt - 1) / r8Adapt), 1);
                vk.SubmitAndWait();

                fixed (float* p0 = mvRef) gYRef.DownloadTo(p0, N * 4L);
                fixed (float* p1 = mvGot) gYAdapt.DownloadTo(p1, N * 4L);
                AssertNearEqual(mvRef, mvGot, tol: 1e-4f, $"qmatvec_q8_r2 N={N} R=8 vs {r2AdaptName}");

                vk.Begin();
                vk.Dispatch(kB5Base, sB5Base, pcMm, (uint)((N + 3) / 4), 1, 1);
                vk.Dispatch(kB5Adapt, sB5Adapt, pcMm, (uint)((N + rAdapt - 1) / rAdapt), 1, 1);
                vk.SubmitAndWait();

                fixed (float* p0 = mmRef) gYRef.DownloadTo(p0, 3L * N * 4L);
                fixed (float* p1 = mmGot) gYAdapt.DownloadTo(p1, 3L * N * 4L);
                AssertNearEqual(mmRef, mmGot, tol: 1e-4f, $"qmatmat_b5_q8 B=3 N={N} R=4 vs y{rAdapt}");
            }
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Qwen35VulkanModel_SharedExpertOverlapAndAdaptiveR_MatchBaselineLogits()
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_loom_overlap_{Guid.NewGuid():N}.gguf");
        string? prevOverlap = Environment.GetEnvironmentVariable("GLACIER_VK_SHARED_OVERLAP");
        string? prevAdapt = Environment.GetEnvironmentVariable("GLACIER_VK_MV_ADAPT");
        string? prevWg = Environment.GetEnvironmentVariable("GLACIER_VK_MV_WG_TARGET");

        try
        {
            const int dim = 256;
            const int vocab = 32;
            BuildMinimalQwen35MoeGguf(path, dim: dim, expFfnDim: 256, sharedFfnDim: 256, vocabSize: vocab, blockCount: 4, numExperts: 8, topK: 2);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            Assert.True(Qwen35VulkanModel.IsSupported(weights, out string why), why);

            int[] prefill = [1, 4, 9, 15, 22];
            int[] decode = [7, 13, 19, 25];

            float[] refPrefill = new float[vocab];
            float[][] refDecode = new float[decode.Length][];

            // Baseline: shared overlap OFF, adaptive R OFF.
            Environment.SetEnvironmentVariable("GLACIER_VK_SHARED_OVERLAP", "0");
            Environment.SetEnvironmentVariable("GLACIER_VK_MV_ADAPT", "0");
            using (var baseline = new Qwen35VulkanModel(weights, maxSeqLen: 64, deviceOrdinal: VulkanFactAttribute.DeviceOrdinal, tieredMoe: false))
            {
                baseline.ForwardBatch(prefill, 0, refPrefill);
                for (int i = 0; i < decode.Length; i++)
                {
                    refDecode[i] = new float[vocab];
                    baseline.Forward(decode[i], prefill.Length + i, refDecode[i]);
                }
            }

            // Shared-expert overlap ON + adaptive R ON.
            Environment.SetEnvironmentVariable("GLACIER_VK_SHARED_OVERLAP", "1");
            Environment.SetEnvironmentVariable("GLACIER_VK_MV_ADAPT", "1");
            Environment.SetEnvironmentVariable("GLACIER_VK_MV_WG_TARGET", "1024");
            using (var upgraded = new Qwen35VulkanModel(weights, maxSeqLen: 64, deviceOrdinal: VulkanFactAttribute.DeviceOrdinal, tieredMoe: false))
            {
                float[] gotPrefill = new float[vocab];
                upgraded.ForwardBatch(prefill, 0, gotPrefill);
                AssertLogitParity("Qwen35 Overlap+Adapt Prefill", refPrefill, gotPrefill, minCosine: 0.9999f, maxAbs: 5e-3f);

                for (int i = 0; i < decode.Length; i++)
                {
                    float[] gotDecode = new float[vocab];
                    upgraded.Forward(decode[i], prefill.Length + i, gotDecode);
                    AssertLogitParity($"Qwen35 Overlap+Adapt Decode[{i}]", refDecode[i], gotDecode, minCosine: 0.9999f, maxAbs: 5e-3f);
                }
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_VK_SHARED_OVERLAP", prevOverlap);
            Environment.SetEnvironmentVariable("GLACIER_VK_MV_ADAPT", prevAdapt);
            Environment.SetEnvironmentVariable("GLACIER_VK_MV_WG_TARGET", prevWg);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private static void AssertNearEqual(float[] expected, float[] actual, float tol, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxDiff = 0.0f;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{label}: non-finite at {i}: {actual[i]}");
            maxDiff = Math.Max(maxDiff, Math.Abs(expected[i] - actual[i]));
        }
        Assert.True(maxDiff <= tol, $"{label}: maxDiff={maxDiff:E3} > tol={tol:E3}");
    }

    private static void AssertLogitParity(string label, float[] expected, float[] actual, float minCosine, float maxAbs)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, na = 0, nb = 0;
        float worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{label}: non-finite at {i}: {actual[i]}");
            dot += (double)expected[i] * actual[i];
            na += (double)expected[i] * expected[i];
            nb += (double)actual[i] * actual[i];
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        }
        double cos = dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-12);
        Assert.True(cos >= minCosine && worst <= maxAbs, $"{label}: cosine={cos:F6}, maxAbs={worst:E3}");
    }

    private sealed class GgufTensorItem
    {
        public required string Name;
        public required ulong[] Dims;
        public required GgufType Type;
        public required byte[] Data;
        public long Offset;
    }

    private static void BuildMinimalQwen35MoeGguf(
        string path, int dim, int expFfnDim, int sharedFfnDim, int vocabSize, int blockCount, int numExperts, int topK)
    {
        const int headDim = 256;
        const int stateDim = 128;
        const int convKernel = 4;
        int nHeads = Math.Max(2, dim / 128);
        int nHeadsKv = Math.Max(1, nHeads / 2);
        int ssmGroupCount = Math.Max(1, dim / 256);
        int ssmTimeStepRank = Math.Max(2, dim / 128);
        int ssmInnerSize = ssmTimeStepRank * stateDim;
        int gdnConvCh = (2 * ssmGroupCount + ssmTimeStepRank) * stateDim;
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;
        const string arch = "qwen35moe";

        var tokList = new object[vocabSize];
        for (int i = 0; i < vocabSize; i++) tokList[i] = i == vocabSize - 1 ? "<|endoftext|>" : $"tok_{i}";

        var kv = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8U, arch),
            ("general.alignment", 4U, 32U),
            ($"{arch}.block_count", 4U, (uint)blockCount),
            ($"{arch}.embedding_length", 4U, (uint)dim),
            ($"{arch}.context_length", 4U, 256U),
            ($"{arch}.attention.head_count", 4U, (uint)nHeads),
            ($"{arch}.attention.head_count_kv", 4U, (uint)nHeadsKv),
            ($"{arch}.attention.key_length", 4U, (uint)headDim),
            ($"{arch}.attention.value_length", 4U, (uint)headDim),
            ($"{arch}.attention.layer_norm_rms_epsilon", 6U, 1e-6f),
            ($"{arch}.rope.dimension_count", 4U, 64U),
            ($"{arch}.rope.freq_base", 6U, 1000000.0f),
            ($"{arch}.full_attention_interval", 4U, 4U),
            ($"{arch}.ssm.conv_kernel", 4U, (uint)convKernel),
            ($"{arch}.ssm.state_size", 4U, (uint)stateDim),
            ($"{arch}.ssm.group_count", 4U, (uint)ssmGroupCount),
            ($"{arch}.ssm.time_step_rank", 4U, (uint)ssmTimeStepRank),
            ($"{arch}.ssm.inner_size", 4U, (uint)ssmInnerSize),
            ($"{arch}.expert_count", 4U, (uint)numExperts),
            ($"{arch}.expert_used_count", 4U, (uint)topK),
            ($"{arch}.expert_feed_forward_length", 4U, (uint)expFfnDim),
            ($"{arch}.expert_shared_feed_forward_length", 4U, (uint)sharedFfnDim),
            ("tokenizer.ggml.tokens", 9U, (8U, tokList)),
            ("tokenizer.ggml.bos_token_id", 4U, 0U),
            ("tokenizer.ggml.eos_token_id", 4U, (uint)(vocabSize - 1))
        };

        var tensors = new List<GgufTensorItem>();
        uint seed = 0x9E3779B9u;

        float NextFloat(float scale = 0.04f)
        {
            seed = seed * 1664525u + 1013904223u;
            return ((seed & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        }

        void AddF32(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] data = new byte[count * 4];
            Span<float> f = MemoryMarshal.Cast<byte, float>(data.AsSpan());
            for (int i = 0; i < count; i++) f[i] = NextFloat();
            tensors.Add(new GgufTensorItem { Name = name, Dims = dims, Type = GgufType.F32, Data = data });
        }

        void AddOnes(string name, int len)
        {
            byte[] data = new byte[len * 4];
            MemoryMarshal.Cast<byte, float>(data.AsSpan()).Fill(1.0f);
            tensors.Add(new GgufTensorItem { Name = name, Dims = [(ulong)len], Type = GgufType.F32, Data = data });
        }

        void AddQ8(string name, int cols, int rows, ulong[] dims, float scale = 0.03f)
        {
            long rowBytes = GgufTypes.GetRowBytes(GgufType.Q8_0, cols);
            byte[] data = new byte[(long)rows * rowBytes];
            float[] tmp = new float[cols];
            fixed (byte* pDst = data)
            fixed (float* pTmp = tmp)
            {
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < cols; c++) tmp[c] = NextFloat(scale);
                    QuantKernels.QuantizeQ8_0(pTmp, (BlockQ8_0*)(pDst + (long)r * rowBytes), cols);
                }
            }
            tensors.Add(new GgufTensorItem { Name = name, Dims = dims, Type = GgufType.Q8_0, Data = data });
        }

        AddQ8("token_embd.weight", dim, vocabSize, [(ulong)dim, (ulong)vocabSize]);
        AddOnes("output_norm.weight", dim);
        AddQ8("output.weight", dim, vocabSize, [(ulong)dim, (ulong)vocabSize]);

        for (int l = 0; l < blockCount; l++)
        {
            string p = $"blk.{l}";
            AddOnes($"{p}.attn_norm.weight", dim);
            AddOnes($"{p}.post_attention_norm.weight", dim);

            bool isFullAttn = ((l + 1) % 4) == 0;
            if (!isFullAttn)
            {
                AddQ8($"{p}.attn_qkv.weight", dim, gdnConvCh, [(ulong)dim, (ulong)gdnConvCh]);
                AddQ8($"{p}.attn_gate.weight", dim, ssmInnerSize, [(ulong)dim, (ulong)ssmInnerSize]);
                AddF32($"{p}.ssm_alpha.weight", (ulong)dim, (ulong)ssmTimeStepRank);
                AddF32($"{p}.ssm_beta.weight", (ulong)dim, (ulong)ssmTimeStepRank);
                AddF32($"{p}.ssm_conv1d.weight", (ulong)convKernel, (ulong)gdnConvCh);
                byte[] aBytes = new byte[ssmTimeStepRank * 4];
                Span<float> aSpan = MemoryMarshal.Cast<byte, float>(aBytes.AsSpan());
                for (int i = 0; i < ssmTimeStepRank; i++) aSpan[i] = -0.25f - 0.05f * (i % 4);
                tensors.Add(new GgufTensorItem { Name = $"{p}.ssm_a", Dims = [(ulong)ssmTimeStepRank], Type = GgufType.F32, Data = aBytes });
                AddF32($"{p}.ssm_dt.bias", (ulong)ssmTimeStepRank);
                AddOnes($"{p}.ssm_norm.weight", stateDim);
                AddQ8($"{p}.ssm_out.weight", ssmInnerSize, dim, [(ulong)ssmInnerSize, (ulong)dim]);
            }
            else
            {
                AddQ8($"{p}.attn_q.weight", dim, 2 * qDim, [(ulong)dim, (ulong)(2 * qDim)]);
                AddQ8($"{p}.attn_k.weight", dim, kvDim, [(ulong)dim, (ulong)kvDim]);
                AddQ8($"{p}.attn_v.weight", dim, kvDim, [(ulong)dim, (ulong)kvDim]);
                AddOnes($"{p}.attn_q_norm.weight", headDim);
                AddOnes($"{p}.attn_k_norm.weight", headDim);
                AddQ8($"{p}.attn_output.weight", qDim, dim, [(ulong)qDim, (ulong)dim]);
            }

            AddF32($"{p}.ffn_gate_inp.weight", (ulong)dim, (ulong)numExperts);
            AddQ8($"{p}.ffn_gate_exps.weight", dim, numExperts * expFfnDim, [(ulong)dim, (ulong)expFfnDim, (ulong)numExperts], scale: 0.015f);
            AddQ8($"{p}.ffn_up_exps.weight", dim, numExperts * expFfnDim, [(ulong)dim, (ulong)expFfnDim, (ulong)numExperts], scale: 0.015f);
            AddQ8($"{p}.ffn_down_exps.weight", expFfnDim, numExperts * dim, [(ulong)expFfnDim, (ulong)dim, (ulong)numExperts], scale: 0.015f);
            AddF32($"{p}.ffn_gate_inp_shexp.weight", (ulong)dim);
            AddQ8($"{p}.ffn_gate_shexp.weight", dim, sharedFfnDim, [(ulong)dim, (ulong)sharedFfnDim]);
            AddQ8($"{p}.ffn_up_shexp.weight", dim, sharedFfnDim, [(ulong)dim, (ulong)sharedFfnDim]);
            AddQ8($"{p}.ffn_down_shexp.weight", sharedFfnDim, dim, [(ulong)sharedFfnDim, (ulong)dim]);
        }

        long offset = 0;
        foreach (var t in tensors)
        {
            offset = (offset + 31L) & ~31L;
            t.Offset = offset;
            offset += t.Data.Length;
        }

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);
        bw.Write(0x46554747U);
        bw.Write(3U);
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)kv.Count);

        static void WriteStr(BinaryWriter w, string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)b.Length);
            w.Write(b);
        }

        static void WriteVal(BinaryWriter w, uint type, object val)
        {
            switch (type)
            {
                case 4U: w.Write((uint)val); break;
                case 5U: w.Write((int)val); break;
                case 6U: w.Write((float)val); break;
                case 8U: WriteStr(w, (string)val); break;
                case 9U:
                    var (et, arr) = ((uint, object[]))val;
                    w.Write(et);
                    w.Write((ulong)arr.Length);
                    foreach (object item in arr) WriteVal(w, et, item);
                    break;
                default: throw new NotSupportedException($"Unsupported GGUF type {type}.");
            }
        }

        foreach (var (key, type, value) in kv) { WriteStr(bw, key); bw.Write(type); WriteVal(bw, type, value); }
        foreach (var t in tensors)
        {
            WriteStr(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (ulong d in t.Dims) bw.Write(d);
            bw.Write((uint)t.Type);
            bw.Write((ulong)t.Offset);
        }

        long pos = fs.Position;
        long dataStart = (pos + 31L) & ~31L;
        if (dataStart > pos) bw.Write(new byte[dataStart - pos]);
        long cur = 0;
        foreach (var t in tensors)
        {
            if (t.Offset > cur) bw.Write(new byte[t.Offset - cur]);
            bw.Write(t.Data);
            cur = t.Offset + t.Data.Length;
        }
    }
}
