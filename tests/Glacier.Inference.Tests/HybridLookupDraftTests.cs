namespace Glacier.Inference.Tests;

using System;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;
using Xunit;

public sealed class HybridLookupDraftTests
{
    private sealed class CountingFallbackDraftProvider : IDraftProvider
    {
        private readonly int[] _tokens;
        public int Calls { get; private set; }
        public int LastVerifiedDrafted { get; private set; }
        public int LastVerifiedAccepted { get; private set; }

        public CountingFallbackDraftProvider(params int[] tokens) => _tokens = tokens;

        public void Reset()
        {
            Calls = 0;
            LastVerifiedDrafted = 0;
            LastVerifiedAccepted = 0;
        }

        public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens)
        {
            Calls++;
            int count = Math.Min(maxDraftTokens, Math.Min(_tokens.Length, draftTokens.Length));
            _tokens.AsSpan(0, count).CopyTo(draftTokens);
            return count;
        }

        public void OnVerificationResult(int draftedCount, int acceptedCount, double roundElapsedMs)
        {
            LastVerifiedDrafted = draftedCount;
            LastVerifiedAccepted = acceptedCount;
        }

        public void Dispose() { }
    }

    [Fact]
    public void PromptLookup_LargeHistory128K_MatchesAndMissesAccurately()
    {
        using var provider = new PromptLookupDraftProvider(minMatchLength: 2, maxMatchLength: 12);
        const int n = 131072;
        var history = new int[n];
        for (int i = 0; i < n; i++)
        {
            history[i] = unchecked((int)((long)i * 2654435761L) & 0x3FFFF);
        }

        // Plant a 6-gram match at n/3 followed by continuation [70001..70006]
        int pos = n / 3;
        for (int i = 0; i < 6; i++) history[pos + i] = 80000 + i;
        for (int i = 0; i < 6; i++) history[pos + 6 + i] = 70000 + i;
        for (int i = 0; i < 6; i++) history[n - 6 + i] = 80000 + i;

        var draft = new int[8];
        int drafted = provider.DraftWithMatchLength(history, 8, draft, out int matchLen);
        Assert.Equal(8, drafted);
        Assert.Equal(6, matchLen);
        Assert.Equal(new[] { 70000, 70001, 70002, 70003, 70004, 70005 }, draft[..6]);

        // Incremental token push that breaks the match -> miss
        provider.PushToken(999999);
        int miss = provider.LookupIncremental(8, draft, allow3Gram: true, allow2Gram: false, out int missLen);
        Assert.Equal(0, miss);
        Assert.Equal(0, missLen);
    }

    [Fact]
    public void HybridLookupMtp_EnforcesColdProbe4GramGuard_Unlocks3GramOnStreak_AndFallsBack()
    {
        using var lookup = new PromptLookupDraftProvider(minMatchLength: 3, maxMatchLength: 12);
        using var fallback = new CountingFallbackDraftProvider(501, 502, 503);
        using var hybrid = new HybridLookupMtpDraftProvider(lookup, fallback);

        // Cold probe with ONLY a 3-gram match [10, 20, 30]: Strix guard must block 3-gram and invoke fallback!
        int[] context3Only = [10, 20, 30, 41, 42, 43, 99, 10, 20, 30];
        var draft = new int[12];

        int d1 = hybrid.Draft(context3Only, 12, draft);
        Assert.Equal(HybridLookupMtpDraftProvider.HybridDraftRoute.FallbackModel, hybrid.LastRoute);
        Assert.Equal(1, fallback.Calls);
        Assert.Equal(3, d1);
        Assert.Equal(501, draft[0]);

        // Now give it a strong 8-gram match [1..8] with 12-token continuation [200..211]
        int[] context8 =
        [
            1, 2, 3, 4, 5, 6, 7, 8,
            200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211,
            999,
            1, 2, 3, 4, 5, 6, 7, 8
        ];
        int d2 = hybrid.Draft(context8, 12, draft);
        Assert.Equal(HybridLookupMtpDraftProvider.HybridDraftRoute.PromptLookup, hybrid.LastRoute);
        Assert.Equal(8, hybrid.LastMatchedNgramLength);
        Assert.Equal(12, d2); // >=8 gram confidence unlocks full 12 tokens!

        // Confirm acceptance -> streak unlocks 3-gram!
        hybrid.OnVerificationResult(12, 12, 1.0);
        Assert.Equal(1, lookup.LookupHitStreak);

        int d3 = hybrid.Draft(context3Only, 12, draft);
        Assert.Equal(HybridLookupMtpDraftProvider.HybridDraftRoute.PromptLookup, hybrid.LastRoute);
        Assert.Equal(3, hybrid.LastMatchedNgramLength);
        Assert.Equal(4, d3); // 3-gram (<5) confidence caps at <= 4 tokens
        Assert.Equal(new[] { 41, 42, 43, 99 }, draft[..4]);
        Assert.Equal(1, fallback.Calls); // Fallback was NOT called!
    }

    [Fact]
    public void PromptLookup_StopTokensTruncateDraftContinuation()
    {
        using var provider = new PromptLookupDraftProvider(minMatchLength: 2, maxMatchLength: 4);
        provider.SetStopTokens([999]);

        int[] context = [10, 20, 30, 999, 40, 50, 10, 20];
        var draft = new int[4];
        int drafted = provider.Draft(context, 4, draft);
        Assert.Equal(1, drafted);
        Assert.Equal(30, draft[0]);
    }

    [Fact]
    public async Task HybridLookupMtp_WorksEndToEndInSpeculativeEngine()
    {
        var vocab = new[] { "<|im_start|>", "<|im_end|>", "<|endoftext|>", "P", "A", "B", "C", "D" };
        var tokenizer = new BpeTokenizer(vocab, eosTokenId: 2);
        using var target = new MinimalSpeculativeTarget(tokenizer);
        target.NextSampleToken = 4;
        target.VerifyResult = new[] { 5, 6, 2 };

        using var fallback = new CountingFallbackDraftProvider(5, 6);
        using var hybrid = new HybridLookupMtpDraftProvider(fallbackProvider: fallback);
        using var engine = new SpeculativeEngine(target, hybrid);

        var res = await engine.GenerateAsync("P", new SpeculativeOptions { MaxDraftTokens = 2, MaxTokens = 10 }, formatChat: false);
        Assert.Equal("stop", res.FinishReason);
        Assert.Equal(2, res.SpeculativeMetrics.DraftTokensAccepted);
        Assert.Equal(1, hybrid.FallbackRounds);
    }

    private sealed class MinimalSpeculativeTarget : ISpeculativeTarget
    {
        public int MaxSeqLen => 512;
        public BpeTokenizer Tokenizer { get; }
        public int NextSampleToken { get; set; } = 2;
        public int[] VerifyResult { get; set; } = Array.Empty<int>();
        private bool _sampledOnce;

        public MinimalSpeculativeTarget(BpeTokenizer tokenizer) => Tokenizer = tokenizer;
        public void ResetKvCache() => _sampledOnce = false;
        public void Prefill(ReadOnlySpan<int> promptTokens) { }
        public int SampleNextToken(SamplingOptions options, ReadOnlySpan<int> recentTokens = default)
        {
            if (!_sampledOnce) { _sampledOnce = true; return NextSampleToken; }
            return 2;
        }
        public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens)
        {
            int n = Math.Min(VerifyResult.Length, predictedTokens.Length);
            VerifyResult.AsSpan(0, n).CopyTo(predictedTokens);
        }
        public void ForwardToken(int token, int pos, bool computeLogits) { }
        public void Dispose() { }
    }
}
