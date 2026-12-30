namespace Glacier.Inference.Engine;

using System;
using Glacier.Inference.Grammar;
using Glacier.Inference.Sampling;

/// <summary>
/// Provider interface for drafting speculative candidate continuation tokens.
/// </summary>
public interface IDraftProvider : IDisposable
{
    /// <summary>
    /// Resets any cached KV or recurrent state held by the draft provider across independent generation requests.
    /// </summary>
    void Reset() { }

    /// <summary>
    /// Drafts candidate continuation tokens given the past sequence of tokens.
    /// </summary>
    /// <param name="tokens">Full sequence of prompt and generated tokens so far.</param>
    /// <param name="maxDraftTokens">Maximum number of candidate tokens to draft.</param>
    /// <param name="draftTokens">Destination span for drafted candidate tokens.</param>
    /// <returns>Number of candidate tokens drafted (0 if no speculation candidate).</returns>
    int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens);

    /// <summary>
    /// Drafts grammar-constrained candidate continuation tokens using Copy-on-Write grammar state handles.
    /// Every proposed token <c>draftTokens[i]</c> is guaranteed to be legal under <paramref name="grammar"/>
    /// from the prior state, and <c>draftStates[i]</c> stores the immutable post-token handle for <c>O(1)</c> commit/rollback.
    /// </summary>
    int DraftWithGrammar(
        ReadOnlySpan<int> tokens,
        int maxDraftTokens,
        IGrammarConstraint grammar,
        GrammarStateHandle rootState,
        Span<int> draftTokens,
        Span<GrammarStateHandle> draftStates)
    {
        int raw = Draft(tokens, maxDraftTokens, draftTokens);
        if (raw <= 0) return 0;

        int legal = 0;
        GrammarStateHandle cur = rootState;
        int limit = Math.Min(raw, draftStates.Length);
        for (int i = 0; i < limit; i++)
        {
            if (!grammar.TryAdvance(cur, draftTokens[i], out GrammarStateHandle next))
                break;
            draftStates[i] = next;
            cur = next;
            legal++;
        }
        return legal;
    }

    /// <summary>
    /// Drafts candidate continuation tokens along with their exact draft probability distributions <c>q_i</c>
    /// for Leviathan et al. non-greedy speculative rejection sampling.
    /// Deterministic draft providers (such as N-gram prompt lookup) default to one-hot distributions <c>q_i[draftTokens[i]] = 1.0f</c>.
    /// </summary>
    int DraftWithProbabilities(
        ReadOnlySpan<int> tokens,
        ReadOnlySpan<int> recentTokens,
        int maxDraftTokens,
        SamplingOptions sampling,
        Sampler sampler,
        int targetVocabSize,
        Span<int> draftTokens,
        Span<float> draftProbs)
    {
        int drafted = Draft(tokens, maxDraftTokens, draftTokens);
        if (drafted <= 0) return 0;

        draftProbs.Slice(0, drafted * targetVocabSize).Clear();
        for (int i = 0; i < drafted; i++)
        {
            int tok = draftTokens[i];
            if ((uint)tok < (uint)targetVocabSize)
            {
                draftProbs[i * targetVocabSize + tok] = 1.0f;
            }
        }
        return drafted;
    }

    /// <summary>
    /// Drafts grammar-constrained candidate tokens along with masked probability distributions <c>q_i</c>
    /// and Copy-on-Write <see cref="GrammarStateHandle"/> snapshots per drafted token.
    /// </summary>
    int DraftWithProbabilitiesAndGrammar(
        ReadOnlySpan<int> tokens,
        ReadOnlySpan<int> recentTokens,
        int maxDraftTokens,
        SamplingOptions sampling,
        Sampler sampler,
        int targetVocabSize,
        IGrammarConstraint grammar,
        GrammarStateHandle rootState,
        Span<int> draftTokens,
        Span<GrammarStateHandle> draftStates,
        Span<float> draftProbs)
    {
        int drafted = DraftWithGrammar(tokens, maxDraftTokens, grammar, rootState, draftTokens, draftStates);
        if (drafted <= 0) return 0;

        draftProbs.Slice(0, drafted * targetVocabSize).Clear();
        for (int i = 0; i < drafted; i++)
        {
            int tok = draftTokens[i];
            if ((uint)tok < (uint)targetVocabSize)
            {
                draftProbs[i * targetVocabSize + tok] = 1.0f;
            }
        }
        return drafted;
    }

    /// <summary>
    /// Optional telemetry feedback invoked by <see cref="SpeculativeEngine"/> after each speculative verification round.
    /// </summary>
    void OnVerificationResult(int draftedCount, int acceptedCount, double roundElapsedMs) { }
}
