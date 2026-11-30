namespace Glacier.Inference.Tests;

using System;
using System.Linq;
using System.Text.Json;
using Glacier.Inference.Cli;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;
using Xunit;

public unsafe class PrefixCacheAndServeSpecTests
{
    [Fact]
    public void OpenAiTimings_SerializesCacheNAndEvaluatedPromptN()
    {
        var timings = new OpenAiTimings
        {
            CacheN = 128,
            PromptN = 24,
            PromptMs = 15.5,
            PromptPerSecond = 1548.39,
            PredictedN = 64,
            PredictedMs = 2000.0,
            PredictedPerSecond = 32.0
        };

        string json = JsonSerializer.Serialize(timings, InferenceCliJsonContext.Default.OpenAiTimings);
        Assert.Contains("\"cache_n\":128", json, StringComparison.Ordinal);
        Assert.Contains("\"prompt_n\":24", json, StringComparison.Ordinal);
        Assert.Contains("\"predicted_n\":64", json, StringComparison.Ordinal);
    }

    [Fact]
    public void GenerationMetrics_EvaluatedPromptTokensAndRate_ExcludeCachedTokens()
    {
        var metrics = new GenerationMetrics
        {
            PromptTokens = 200,
            CachedPromptTokens = 150,
            GeneratedTokens = 40,
            PromptEvalDuration = TimeSpan.FromSeconds(0.5),
            GenerationDuration = TimeSpan.FromSeconds(2.0),
            TotalDuration = TimeSpan.FromSeconds(2.5)
        };

        Assert.Equal(50, metrics.EvaluatedPromptTokens);
        Assert.Equal(100.0, metrics.PromptTokensPerSecond, 6);
        Assert.Equal(20.0, metrics.GenerationTokensPerSecond, 6);
    }

    [Fact]
    public void PromptPrefixCache_PureKv_ComputesLcpLeavingLastTokenAndTracksRollback()
    {
        var cache = new PromptPrefixCache();
        cache.RecordLiveTokens(0, new[] { 10, 20, 30, 40, 50 });

        // Leaving at least the final token to evaluate: [10,20,30,40] -> LCP = 3
        int reuse = cache.ComputeReusePlan(new[] { 10, 20, 30, 40 }, stateSnapshotBytes: 0, out var ckpt);
        Assert.Equal(3, reuse);
        Assert.Null(ckpt);

        // Extend matching prefix with a new user suffix: full 5 live tokens reused
        int reuse2 = cache.ComputeReusePlan(new[] { 10, 20, 30, 40, 50, 60, 70 }, stateSnapshotBytes: 0, out _);
        Assert.Equal(5, reuse2);

        // Speculative rollback overwrites live suffix cleanly from rollback pos
        cache.RecordLiveTokens(3, new[] { 41, 51 });
        Assert.Equal(new[] { 10, 20, 30, 41, 51 }, cache.LiveTokens.ToArray());

        int reuse3 = cache.ComputeReusePlan(new[] { 10, 20, 30, 41, 51, 99 }, stateSnapshotBytes: 0, out _);
        Assert.Equal(5, reuse3);
    }

    [Fact]
    public void PromptPrefixCache_HybridSsm_SelectsLongestValidCheckpointAndEvictsLru()
    {
        var cache = new PromptPrefixCache(maxBytes: 12);
        cache.RecordLiveTokens(0, new[] { 1, 2, 3, 4 });
        Assert.True(cache.SaveCheckpoint(new byte[] { 1, 1, 1, 1, 1 })); // 5 bytes

        cache.RecordLiveTokens(4, new[] { 5, 6 });
        Assert.True(cache.SaveCheckpoint(new byte[] { 2, 2, 2, 2, 2 })); // 10 bytes total

        // Longest checkpoint within LCP wins
        int reuseLong = cache.ComputeReusePlan(new[] { 1, 2, 3, 4, 5, 6, 7 }, stateSnapshotBytes: 5, out var ckptLong);
        Assert.Equal(6, reuseLong);
        Assert.NotNull(ckptLong);
        Assert.Equal(2, ckptLong!.RecurrentState[0]);

        // Bump older [1,2,3,4] checkpoint to MRU by hitting it
        cache.RecordLiveTokens(4, new[] { 99, 100 });
        int reuseShort = cache.ComputeReusePlan(new[] { 1, 2, 3, 4, 99, 100, 101 }, stateSnapshotBytes: 5, out var ckptShort);
        Assert.Equal(4, reuseShort);
        Assert.NotNull(ckptShort);
        Assert.Equal(1, ckptShort!.RecurrentState[0]);

        // Saving a 5-byte third checkpoint evicts the LRU [1,2,3,4,5,6] checkpoint (leaving [1,2,3,4] and [1,2,3,4,99,100])
        Assert.True(cache.SaveCheckpoint(new byte[] { 3, 3, 3, 3, 3 }));
        Assert.Equal(2, cache.CheckpointCount);
        Assert.True(cache.CachedBytes <= 12);

        cache.RecordLiveTokens(0, new[] { 1, 2, 3, 4, 5, 6 });
        int afterEvict = cache.ComputeReusePlan(new[] { 1, 2, 3, 4, 5, 6, 7 }, stateSnapshotBytes: 5, out var ckptFallback);
        Assert.Equal(4, afterEvict);
        Assert.NotNull(ckptFallback);
        Assert.Equal(1, ckptFallback!.RecurrentState[0]);
    }

    [Fact]
    public void PleAndQsaStateSnapshot_RoundTripProducesBitIdenticalNextStep()
    {
        const int hcCount = 2, dim = 16, hcDim = hcCount * dim, pleLayers = 1;
        var hashCfg = new PleHashConfig();
        using var ple = new PleLayerProcessor(pleLayers, hcCount, dim, hashCfg, 1e-6f);
        int pleDim = hashCfg.EmbeddingDim;

        var keyW = new float[hcDim * pleDim];
        var valW = new float[hcDim * pleDim];
        var normK = new float[hcDim];
        var normQ = new float[hcDim];
        var normC = new float[hcDim];
        var convW = new float[hcDim * 4];
        var rng = new Random(17);
        for (int i = 0; i < keyW.Length; i++) { keyW[i] = (float)(rng.NextDouble() * 0.2 - 0.1); valW[i] = (float)(rng.NextDouble() * 0.2 - 0.1); }
        for (int i = 0; i < normK.Length; i++) { normK[i] = 1f; normQ[i] = 1f; normC[i] = 1f; }
        for (int i = 0; i < convW.Length; i++) { convW[i] = 0.25f; }

        var emb = new float[pleDim];
        for (int i = 0; i < emb.Length; i++) emb[i] = (float)rng.NextDouble();
        var r0 = new float[hcDim];
        var r1 = new float[hcDim];
        for (int i = 0; i < hcDim; i++) { r0[i] = 0.5f; r1[i] = 0.5f; }

        fixed (float* pKey = keyW, pVal = valW, pNk = normK, pNq = normQ, pNc = normC, pConv = convW, pEmb = emb, pR0 = r0, pR1 = r1)
        {
            var pw = new PleLayerWeights
            {
                PleKeyType = GgufType.F32,
                PleKeyWeight = (byte*)pKey,
                PleValueType = GgufType.F32,
                PleValueWeight = (byte*)pVal,
                PleNormKey = pNk,
                PleNormQuery = pNq,
                PleNormConv = pNc,
                PleConv1dWeight = pConv
            };

            ple.ExecuteToken(0, pR0, pEmb, in pw);
            ple.PushToken(42);
            byte[] snap = new byte[ple.StateSnapshotBytes];
            ple.SaveState(snap);

            var branchA = new float[hcDim];
            var branchB = new float[hcDim];
            new Span<float>(pR0, hcDim).CopyTo(branchA);
            new Span<float>(pR0, hcDim).CopyTo(branchB);

            fixed (float* pA = branchA, pB = branchB)
            {
                ple.ExecuteToken(0, pA, pEmb, in pw);
                var prevA = ple.PreviousTokens.ToArray();
                ple.Reset();
                ple.RestoreState(snap);
                ple.ExecuteToken(0, pB, pEmb, in pw);
                Assert.Equal(prevA, ple.PreviousTokens.ToArray());
            }
            Assert.Equal(branchA, branchB);
        }

        using var qsa = new QsaSparseAttentionIndexer(dim: 16, idxHeads: 2, idxKeyDim: 16, blockSize: 4, topK: 8, maxSeqLen: 64);
        var qW = new float[32 * 16];
        var kW = new float[16 * 16];
        var qN = new float[16];
        var kN = new float[16];
        var mixed = new float[16];
        for (int i = 0; i < qW.Length; i++) qW[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int i = 0; i < kW.Length; i++) kW[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int i = 0; i < 16; i++) { qN[i] = 1f; kN[i] = 1f; mixed[i] = (float)rng.NextDouble(); }

        fixed (float* pQ = qW, pK = kW, pQn = qN, pKn = kN, pM = mixed)
        {
            var qw = new QsaIndexerWeights
            {
                QProjType = GgufType.F32,
                QProjWeight = (byte*)pQ,
                KProjType = GgufType.F32,
                KProjWeight = (byte*)pK,
                QNormWeight = pQn,
                KNormWeight = pKn
            };

            for (int pos = 0; pos < 5; pos++)
            {
                qsa.RecordKeyAndSelect(pos, pM, in qw, out _, out _);
            }

            byte[] qsaSnap = new byte[qsa.StateSnapshotBytes];
            qsa.SaveState(qsaSnap);

            qsa.RecordKeyAndSelect(5, pM, in qw, out int* selA, out int cntA);
            var idsA = new Span<int>(selA, cntA).ToArray();
            var scoresA = qsa.LastScores.ToArray();

            qsa.Reset();
            qsa.RestoreState(qsaSnap);
            qsa.RecordKeyAndSelect(5, pM, in qw, out int* selB, out int cntB);
            var idsB = new Span<int>(selB, cntB).ToArray();
            var scoresB = qsa.LastScores.ToArray();

            Assert.Equal(idsA, idsB);
            Assert.Equal(scoresA, scoresB);
        }
    }

    private sealed class MockDeviceSnapshotTarget : ISpeculativeTarget
    {
        private readonly bool _useLogits;
        private readonly int[] _deviceSnapStates = new int[16];
        private int _recurrentState;
        private int _lastToken;

        public MockDeviceSnapshotTarget(BpeTokenizer tokenizer, bool useLogits)
        {
            Tokenizer = tokenizer;
            _useLogits = useLogits;
        }

        public int MaxSeqLen => 128;
        public BpeTokenizer Tokenizer { get; }
        public bool SupportsLogitVerification => _useLogits;
        public bool SupportsPerStepVerificationSnapshots => true;
        public bool SupportsDeviceVerificationSnapshots => true;
        public int MaxDeviceVerificationBatch => 8;
        public long StateSnapshotBytes => 4;

        public int HostSaveCalls { get; private set; }
        public int HostRestoreCalls { get; private set; }
        public int DeviceRestoreCalls { get; private set; }
        public bool SawUnexpectedHostSnapshotsInVerify { get; private set; }

        public void ResetKvCache() => _recurrentState = 0;

        public void Prefill(ReadOnlySpan<int> promptTokens)
        {
            _recurrentState = 0;
            for (int i = 0; i < promptTokens.Length; i++)
            {
                AdvanceState(promptTokens[i], i);
            }
        }

        public int SampleNextToken(SamplingOptions options, ReadOnlySpan<int> recentTokens = default)
            => PredictFromState();

        public void ForwardToken(int token, int pos, bool computeLogits)
            => AdvanceState(token, pos);

        public void CopyCurrentLogits(Span<float> destination)
        {
            destination.Clear();
            destination[PredictFromState()] = 12.0f;
        }

        public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens)
            => VerifyBatch(tokens, startPos, predictedTokens, perStepSnapshots: null);

        public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens, byte[][]? perStepSnapshots)
        {
            if (perStepSnapshots != null) SawUnexpectedHostSnapshotsInVerify = true;
            for (int t = 0; t < tokens.Length; t++)
            {
                AdvanceState(tokens[t], startPos + t);
                predictedTokens[t] = PredictFromState();
                _deviceSnapStates[t] = _recurrentState;
            }
        }

        public void VerifyBatchLogits(ReadOnlySpan<int> tokens, int startPos, Span<float> batchLogitsOut, byte[][]? perStepSnapshots)
        {
            if (perStepSnapshots != null) SawUnexpectedHostSnapshotsInVerify = true;
            int v = Tokenizer.VocabSize;
            for (int t = 0; t < tokens.Length; t++)
            {
                AdvanceState(tokens[t], startPos + t);
                var row = batchLogitsOut.Slice(t * v, v);
                row.Clear();
                row[PredictFromState()] = 12.0f;
                _deviceSnapStates[t] = _recurrentState;
            }
        }

        public void SaveRecurrentState(Span<byte> destination) => HostSaveCalls++;

        public void RestoreRecurrentState(ReadOnlySpan<byte> snapshot) => HostRestoreCalls++;

        public void RestoreVerificationSnapshot(int stepIndex)
        {
            DeviceRestoreCalls++;
            _recurrentState = _deviceSnapStates[stepIndex];
        }

        public void Dispose() { }

        private void AdvanceState(int token, int pos)
        {
            _lastToken = token;
            _recurrentState = (_recurrentState * 31 + token * 7 + pos * 3 + 5) % 97;
        }

        private int PredictFromState()
        {
            // Produce tokens in [2..7] (never 0 or 1=EOS), periodically repeating patterns so lookup draft matches and rejects
            int next = 2 + ((_recurrentState + _lastToken) % 6);
            return next;
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async System.Threading.Tasks.Task SpeculativeEngine_UsesDeviceVerificationSnapshots_AndMatchesSequentialOracle(bool useLogitVerification)
    {
        var vocab = new[] { "<bos>", "<eos>", "a", "b", "c", "d", "e", "f" };
        var tokenizer = new BpeTokenizer(vocab, eosTokenId: 1, bosTokenId: 0);
        const string promptText = "abcabc";
        int[] prompt = tokenizer.Encode(promptText);
        var sampling = SamplingOptions.Greedy;
        var specOptions = new SpeculativeOptions { MaxTokens = 18, MaxDraftTokens = 4, Sampling = sampling };

        // Sequential ground truth
        var oracleTarget = new MockDeviceSnapshotTarget(tokenizer, useLogits: false);
        oracleTarget.Prefill(prompt);
        var expected = new System.Collections.Generic.List<int>();
        int nextTok = oracleTarget.SampleNextToken(sampling);
        expected.Add(nextTok);
        for (int i = 1; i < specOptions.MaxTokens; i++)
        {
            oracleTarget.ForwardToken(nextTok, prompt.Length + i - 1, computeLogits: true);
            nextTok = oracleTarget.SampleNextToken(sampling);
            expected.Add(nextTok);
        }
        string expectedText = tokenizer.Decode(expected.ToArray());

        // Speculative with device snapshots
        var specTarget = new MockDeviceSnapshotTarget(tokenizer, useLogits: useLogitVerification);
        using var engine = new SpeculativeEngine(specTarget, new PromptLookupDraftProvider(), seed: 7);
        var result = await engine.GenerateAsync(promptText, specOptions, formatChat: false);

        Assert.Equal(expectedText, result.Text);
        Assert.Equal(expected.Count, result.Metrics.GeneratedTokens);
        Assert.Equal(0, specTarget.HostSaveCalls);
        Assert.Equal(0, specTarget.HostRestoreCalls);
        Assert.False(specTarget.SawUnexpectedHostSnapshotsInVerify);
        Assert.True(specTarget.DeviceRestoreCalls > 0, "Expected at least one draft rejection invoking RestoreVerificationSnapshot.");
    }
}
