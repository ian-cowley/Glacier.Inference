namespace Glacier.Inference.Engine;

using System;
using Glacier.Inference.Sampling;

/// <summary>
/// Strix-style two-stage hybrid speculative draft provider (<c>Glacier.Engine/src/mtp_speculator.cpp</c>):
/// <list type="number">
/// <item>Queries <see cref="PromptLookupDraftProvider"/> first using O(1) LZ77 hash chains with a strict
/// 4-gram cold-probe guard, streak-unlocked 3-gram fallback, and confidence-scaled draft length.</item>
/// <item>Falls back cleanly to a secondary <see cref="IDraftProvider"/> (such as MTP, DFlash, or a small draft model)
/// whenever no guarded prompt match exists.</item>
/// </list>
/// </summary>
public sealed class HybridLookupMtpDraftProvider : IDraftProvider
{
    public enum HybridDraftRoute
    {
        None = 0,
        PromptLookup = 1,
        FallbackModel = 2
    }

    private readonly PromptLookupDraftProvider _lookupProvider;
    private readonly IDraftProvider? _fallbackProvider;
    private readonly bool _ownsProviders;
    private readonly bool _allow2GramOnStreak;

    private HybridDraftRoute _lastRoute = HybridDraftRoute.None;

    public PromptLookupDraftProvider LookupProvider => _lookupProvider;
    public IDraftProvider? FallbackProvider => _fallbackProvider;
    public HybridDraftRoute LastRoute => _lastRoute;
    public int LastMatchedNgramLength { get; private set; }
    public int LookupRounds { get; private set; }
    public int FallbackRounds { get; private set; }

    public HybridLookupMtpDraftProvider(
        PromptLookupDraftProvider? lookupProvider = null,
        IDraftProvider? fallbackProvider = null,
        bool ownsProviders = false,
        bool allow2GramOnStreak = false)
    {
        _lookupProvider = lookupProvider ?? new PromptLookupDraftProvider(minMatchLength: 3, maxMatchLength: 12);
        _fallbackProvider = fallbackProvider;
        _ownsProviders = ownsProviders;
        _allow2GramOnStreak = allow2GramOnStreak;
    }

    public void Reset()
    {
        _lookupProvider.Reset();
        _fallbackProvider?.Reset();
        _lastRoute = HybridDraftRoute.None;
        LastMatchedNgramLength = 0;
        LookupRounds = 0;
        FallbackRounds = 0;
    }

    public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens)
    {
        if (maxDraftTokens <= 0 || draftTokens.IsEmpty)
        {
            _lastRoute = HybridDraftRoute.None;
            LastMatchedNgramLength = 0;
            return 0;
        }

        int effMax = Math.Min(maxDraftTokens, draftTokens.Length);
        if (_lookupProvider.LookupMissStreak >= 2)
        {
            effMax = Math.Min(effMax, 4);
        }

        // Strict 4-gram cold probe: only unlock 3-gram (or optional 2-gram) after a confirmed lookup hit streak.
        bool allow3Gram = _lookupProvider.LookupHitStreak >= 1 && _lookupProvider.LookupMissStreak == 0;
        bool allow2Gram = _allow2GramOnStreak && allow3Gram && _lookupProvider.MinMatchLength <= 2;

        int matched = _lookupProvider.DraftWithPolicy(
            tokens,
            effMax,
            draftTokens,
            allow3Gram,
            allow2Gram,
            syncHistory: true,
            out int matchNgram);

        if (matched > 0)
        {
            int scaledCap = ScaleDraftCountByConfidence(matchNgram, _lookupProvider.LookupHitStreak, effMax);
            if (scaledCap <= 0)
            {
                matched = 0;
            }
            else if (matched > scaledCap)
            {
                matched = scaledCap;
            }
        }

        if (matched > 0)
        {
            _lastRoute = HybridDraftRoute.PromptLookup;
            LastMatchedNgramLength = matchNgram;
            LookupRounds++;
            return matched;
        }

        LastMatchedNgramLength = 0;
        if (_fallbackProvider != null)
        {
            int fb = _fallbackProvider.Draft(tokens, maxDraftTokens, draftTokens);
            if (fb > 0)
            {
                _lastRoute = HybridDraftRoute.FallbackModel;
                FallbackRounds++;
                return fb;
            }
        }

        _lastRoute = HybridDraftRoute.None;
        return 0;
    }

    public int DraftWithProbabilities(
        ReadOnlySpan<int> tokens,
        ReadOnlySpan<int> recentTokens,
        int maxDraftTokens,
        SamplingOptions sampling,
        Sampler sampler,
        int targetVocabSize,
        Span<int> draftTokens,
        Span<float> draftProbs)
    {
        if (maxDraftTokens <= 0 || draftTokens.IsEmpty)
        {
            _lastRoute = HybridDraftRoute.None;
            LastMatchedNgramLength = 0;
            return 0;
        }

        int effMax = Math.Min(maxDraftTokens, draftTokens.Length);
        if (_lookupProvider.LookupMissStreak >= 2)
        {
            effMax = Math.Min(effMax, 4);
        }

        bool allow3Gram = _lookupProvider.LookupHitStreak >= 1 && _lookupProvider.LookupMissStreak == 0;
        bool allow2Gram = _allow2GramOnStreak && allow3Gram && _lookupProvider.MinMatchLength <= 2;

        int matched = _lookupProvider.DraftWithPolicy(
            tokens,
            effMax,
            draftTokens,
            allow3Gram,
            allow2Gram,
            syncHistory: true,
            out int matchNgram);

        if (matched > 0)
        {
            int scaledCap = ScaleDraftCountByConfidence(matchNgram, _lookupProvider.LookupHitStreak, effMax);
            if (matched > scaledCap)
            {
                matched = scaledCap;
            }
        }

        if (matched > 0)
        {
            draftProbs.Slice(0, matched * targetVocabSize).Clear();
            for (int i = 0; i < matched; i++)
            {
                int tok = draftTokens[i];
                if ((uint)tok < (uint)targetVocabSize)
                {
                    draftProbs[i * targetVocabSize + tok] = 1.0f;
                }
            }
            _lastRoute = HybridDraftRoute.PromptLookup;
            LastMatchedNgramLength = matchNgram;
            LookupRounds++;
            return matched;
        }

        LastMatchedNgramLength = 0;
        if (_fallbackProvider != null)
        {
            int fb = _fallbackProvider.DraftWithProbabilities(
                tokens, recentTokens, maxDraftTokens, sampling, sampler, targetVocabSize, draftTokens, draftProbs);
            if (fb > 0)
            {
                _lastRoute = HybridDraftRoute.FallbackModel;
                FallbackRounds++;
                return fb;
            }
        }

        _lastRoute = HybridDraftRoute.None;
        return 0;
    }

    public void OnVerificationResult(int draftedCount, int acceptedCount, double roundElapsedMs)
    {
        if (_lastRoute == HybridDraftRoute.PromptLookup)
        {
            _lookupProvider.OnVerificationResult(draftedCount, acceptedCount, roundElapsedMs);
        }
        else if (_lastRoute == HybridDraftRoute.FallbackModel)
        {
            _fallbackProvider?.OnVerificationResult(draftedCount, acceptedCount, roundElapsedMs);
        }
    }

    /// <summary>
    /// Confidence-scaled draft length matching Strix's <c>MtpSpeculator::step</c>:
    /// cold 4-gram probes and matches &lt; 5 cap at 4 tokens, 5-7 gram matches cap at 8 tokens,
    /// and &gt;= 8 gram matches unlock full <paramref name="effMax"/>.
    /// </summary>
    private static int ScaleDraftCountByConfidence(int matchNgram, int hitStreak, int effMax)
    {
        if (matchNgram < 5 && hitStreak == 0)
            return Math.Min(effMax, 4);
        if (matchNgram >= 8)
            return effMax;
        if (matchNgram >= 5)
            return Math.Min(effMax, 8);
        return Math.Min(effMax, 4);
    }

    public void Dispose()
    {
        if (_ownsProviders)
        {
            _lookupProvider.Dispose();
            _fallbackProvider?.Dispose();
        }
    }
}
