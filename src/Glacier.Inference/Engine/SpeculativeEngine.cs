namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Grammar;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Speculative decoding engine delivering 1.5x - 3x autoregressive throughput acceleration.
/// Coordinates draft proposal (via fast N-gram lookup or secondary draft model) with batched
/// target model verification using exact Leviathan et al. (2023) speculative rejection sampling.
/// </summary>
public sealed class SpeculativeEngine : IDisposable
{
    private readonly ISpeculativeTarget _targetSession;
    private readonly IDraftProvider _draftProvider;
    private readonly bool _ownsDraftProvider;
    private readonly Sampler _sampler;
    private bool _disposed;

    public ISpeculativeTarget TargetSession => _targetSession;
    public IDraftProvider DraftProvider => _draftProvider;

    public SpeculativeEngine(ISpeculativeTarget targetSession, IDraftProvider? draftProvider = null, int? seed = null)
    {
        _targetSession = targetSession ?? throw new ArgumentNullException(nameof(targetSession));
        _sampler = new Sampler(seed);
        if (draftProvider != null)
        {
            _draftProvider = draftProvider;
            _ownsDraftProvider = false;
        }
        else
        {
            _draftProvider = new PromptLookupDraftProvider();
            _ownsDraftProvider = true;
        }
    }

    /// <summary>
    /// Generates text using speculative decoding with real-time stateful UTF-8 token streaming.
    /// </summary>
    public async Task<SpeculativeGenerationResult> GenerateAsync(
        string prompt,
        SpeculativeOptions? options = null,
        bool formatChat = true,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        options ??= new SpeculativeOptions();
        var sampling = options.Sampling;

        _draftProvider.Reset();

        // 1. Format and tokenize prompt
        string formattedPrompt = formatChat ? _targetSession.Tokenizer.FormatChatML(prompt) : prompt;
        int[] promptTokens = _targetSession.Tokenizer.Encode(formattedPrompt);

        if (promptTokens.Length == 0)
        {
            return new SpeculativeGenerationResult
            {
                Text = "",
                FinishReason = "empty_prompt",
                Metrics = new GenerationMetrics(),
                SpeculativeMetrics = new SpeculativeMetrics()
            };
        }

        if (options.MaxTokens <= 0)
        {
            return new SpeculativeGenerationResult
            {
                Text = "",
                FinishReason = "length",
                Metrics = new GenerationMetrics
                {
                    PromptTokens = promptTokens.Length,
                    GeneratedTokens = 0
                },
                SpeculativeMetrics = new SpeculativeMetrics()
            };
        }

        var totalStopwatch = Stopwatch.StartNew();
        var promptStopwatch = Stopwatch.StartNew();

        // 2. Prefill prompt in target session
        _targetSession.Prefill(promptTokens);
        promptStopwatch.Stop();
        int cachedPromptTokens = (_targetSession as InferenceSession)?.LastPrefillCachedTokens ?? 0;

        IGrammarConstraint? grammar = options.Grammar;
        GrammarStateHandle activeGrammarState = grammar != null ? grammar.InitialState : GrammarStateHandle.Invalid;
        uint[]? grammarMaskBuf = grammar != null ? System.Buffers.ArrayPool<uint>.Shared.Rent(grammar.MaskWordCount) : null;
        int grammarMaskWords = grammar?.MaskWordCount ?? 0;

        ReadOnlySpan<uint> GetGrammarMask(GrammarStateHandle state)
        {
            if (grammar == null || grammarMaskBuf == null)
                return ReadOnlySpan<uint>.Empty;
            grammar.FillNextTokenMask(state, grammarMaskBuf.AsSpan(0, grammarMaskWords));
            return grammarMaskBuf.AsSpan(0, grammarMaskWords);
        }

        // 3. Generate first token from prompt prefill
        int firstToken;
        if (grammar != null)
        {
            ReadOnlySpan<uint> firstMask = GetGrammarMask(activeGrammarState);
            firstToken = _targetSession.SampleNextTokenWithBitmask(sampling, firstMask, ReadOnlySpan<int>.Empty, _sampler);
            if (grammar.TryAdvance(activeGrammarState, firstToken, out GrammarStateHandle afterFirst))
            {
                activeGrammarState = afterFirst;
            }
        }
        else
        {
            firstToken = _targetSession.SampleNextToken(sampling);
        }

        var genStopwatch = Stopwatch.StartNew();
        var allTokens = new List<int>(promptTokens.Length + options.MaxTokens + 16);
        allTokens.AddRange(promptTokens);

        var generatedTokens = new List<int>(options.MaxTokens + 16);
        var responseSb = new StringBuilder();
        string finishReason = "length";

        // Check if first token is EOS
        if (IsEos(firstToken))
        {
            if (grammarMaskBuf != null) System.Buffers.ArrayPool<uint>.Shared.Return(grammarMaskBuf);
            totalStopwatch.Stop();
            genStopwatch.Stop();
            return new SpeculativeGenerationResult
            {
                Text = "",
                FinishReason = "stop",
                Metrics = new GenerationMetrics
                {
                    PromptTokens = promptTokens.Length,
                    CachedPromptTokens = cachedPromptTokens,
                    GeneratedTokens = 0,
                    PromptEvalDuration = promptStopwatch.Elapsed,
                    GenerationDuration = genStopwatch.Elapsed,
                    TotalDuration = totalStopwatch.Elapsed
                },
                SpeculativeMetrics = new SpeculativeMetrics()
            };
        }

        var utf8Decoder = Encoding.UTF8.GetDecoder();
        char[] charBuf = new char[128];

        int maxReasoningTokens = ReasoningBudgetPolicy.ResolveBudget(sampling.MaxReasoningTokens, options.MaxTokens);
        int thinkId = sampling.ThinkTokenId >= 0
            ? sampling.ThinkTokenId
            : (_targetSession.Tokenizer.TryGetTokenId("<think>", out int resolvedThinkId) ? resolvedThinkId : -1);
        int endThinkId = sampling.EndThinkTokenId >= 0
            ? sampling.EndThinkTokenId
            : (_targetSession.Tokenizer.TryGetTokenId("</think>", out int resolvedEndThinkId) ? resolvedEndThinkId : -1);
        bool useSingleTokenThinkDelimiters = thinkId >= 0 && endThinkId >= 0;
        bool isGemmaChannel = !useSingleTokenThinkDelimiters && _targetSession.Tokenizer.HasGemma4Turns;
        var thinkTracker = new ReasoningBudgetTracker(thinkId, endThinkId, maxReasoningTokens, promptTokens, formattedPrompt, isGemmaChannel);

        bool ObserveReasoningOrLoop(int tok)
        {
            bool shouldClose = useSingleTokenThinkDelimiters
                ? thinkTracker.ObserveTokenAndShouldForceClose(tok)
                : thinkTracker.ObserveDecodedTextAndShouldForceClose(responseSb);
            if (!shouldClose &&
                sampling.EnableReasoningLoopGuard &&
                thinkTracker.InThink &&
                !thinkTracker.ForcedThinkClose &&
                thinkTracker.ReasoningTokens >= 24 &&
                Sampler.DetectPeriodicReasoningLoop(CollectionsMarshal.AsSpan(generatedTokens), minPeriod: 2, maxPeriod: 64, minRepeats: 4) > 0)
            {
                thinkTracker.MarkForcedClose();
                shouldClose = true;
            }
            return shouldClose;
        }

        // Accept first token
        allTokens.Add(firstToken);
        generatedTokens.Add(firstToken);
        EmitTokenUtf8(_targetSession.Tokenizer, utf8Decoder, ref charBuf, firstToken, responseSb, onToken);
        ObserveReasoningOrLoop(firstToken);

        int maxSeq = _targetSession.MaxSeqLen;
        int currentPos = promptTokens.Length;
        int pendingToken = firstToken;

        int draftTokensProposed = 0;
        int draftTokensAccepted = 0;
        int speculativeSteps = 0;
        int serialFallbackSteps = 0;

        bool isGreedy = sampling.Temperature <= Sampler.GreedyTemperatureThreshold || sampling.TopK == 1;
        bool useLeviathanRejection = !isGreedy && _targetSession.SupportsLogitVerification;
        bool useGrammarLogitVerify = grammar != null && _targetSession.SupportsLogitVerification;
        int vocabSize = (useLeviathanRejection || useGrammarLogitVerify) ? _targetSession.VocabSize : 0;

        int maxDraftCfg = Math.Max(0, options.MaxDraftTokens);
        int draftBufLen = Math.Max(1, maxDraftCfg);
        int verifyLen = maxDraftCfg + 1;
        int draftProbsLen = maxDraftCfg * vocabSize;
        int targetLogitsLen = verifyLen * vocabSize;

        int[] draftBuf = System.Buffers.ArrayPool<int>.Shared.Rent(draftBufLen);
        GrammarStateHandle[]? draftGrammarStates = grammar != null ? System.Buffers.ArrayPool<GrammarStateHandle>.Shared.Rent(draftBufLen) : null;
        int[] verifyBatch = System.Buffers.ArrayPool<int>.Shared.Rent(verifyLen);
        int[] predictions = System.Buffers.ArrayPool<int>.Shared.Rent(verifyLen);

        float[]? draftProbs = useLeviathanRejection && maxDraftCfg > 0 ? System.Buffers.ArrayPool<float>.Shared.Rent(draftProbsLen) : null;
        float[]? targetBatchLogits = (useLeviathanRejection || useGrammarLogitVerify) ? System.Buffers.ArrayPool<float>.Shared.Rent(targetLogitsLen) : null;
        float[]? targetProbs = useLeviathanRejection ? System.Buffers.ArrayPool<float>.Shared.Rent(vocabSize) : null;
        float[]? residualProbs = useLeviathanRejection ? System.Buffers.ArrayPool<float>.Shared.Rent(vocabSize) : null;

        long ssmStateBytes = _targetSession.StateSnapshotBytes;
        bool useDeviceSnapshots = ssmStateBytes > 0 && _targetSession.SupportsDeviceVerificationSnapshots && (maxDraftCfg + 1) <= _targetSession.MaxDeviceVerificationBatch;
        bool usePerStepSnapshots = !useDeviceSnapshots && ssmStateBytes > 0 && _targetSession.SupportsPerStepVerificationSnapshots;
        int ssmLen = ssmStateBytes > 0 ? checked((int)ssmStateBytes) : 0;
        byte[]? ssmSnapshot = ssmStateBytes > 0 && !usePerStepSnapshots && !useDeviceSnapshots ? System.Buffers.ArrayPool<byte>.Shared.Rent(ssmLen) : null;
        byte[][]? stepSnapshots = null;
        if (usePerStepSnapshots && maxDraftCfg > 0)
        {
            stepSnapshots = new byte[maxDraftCfg][];
            for (int s = 0; s < maxDraftCfg; s++)
            {
                stepSnapshots[s] = new byte[ssmStateBytes];
            }
        }

        void InjectCloseThinkSequence(ref int curPos, ref int nextPendingTok, ref int remainingBudget)
        {
            int[] closeTokens = ReasoningBudgetPolicy.BuildEndThinkTokens(_targetSession.Tokenizer, endThinkId, isGemmaChannel);
            if (closeTokens.Length == 0) return;

            _targetSession.ForwardToken(nextPendingTok, curPos, computeLogits: false);
            curPos++;

            for (int c = 0; c < closeTokens.Length && generatedTokens.Count < remainingBudget && curPos < maxSeq; c++)
            {
                int closeTok = closeTokens[c];
                allTokens.Add(closeTok);
                generatedTokens.Add(closeTok);
                if (grammar != null && grammar.TryAdvance(activeGrammarState, closeTok, out GrammarStateHandle afterClose))
                {
                    activeGrammarState = afterClose;
                }
                EmitTokenUtf8(_targetSession.Tokenizer, utf8Decoder, ref charBuf, closeTok, responseSb, onToken);
                if (c < closeTokens.Length - 1)
                {
                    _targetSession.ForwardToken(closeTok, curPos, computeLogits: false);
                    curPos++;
                }
                else
                {
                    nextPendingTok = closeTok;
                }
            }
        }

        void ForceCloseAfterAcceptedDraft(int draftIdx, int acceptedTok, ref int curPos, ref int nextPendingTok)
        {
            if (useDeviceSnapshots)
                _targetSession.RestoreVerificationSnapshot(draftIdx);
            else if (stepSnapshots != null)
                _targetSession.RestoreRecurrentState(stepSnapshots[draftIdx]);
            else if (ssmSnapshot != null)
                RollbackAndReplayRecurrentState(ssmSnapshot.AsSpan(0, ssmLen), verifyBatch, curPos, draftIdx);

            nextPendingTok = acceptedTok;
            curPos += (draftIdx + 1);
            int remMax = options.MaxTokens;
            InjectCloseThinkSequence(ref curPos, ref nextPendingTok, ref remMax);
        }

        try
        {
        // 4. Main Speculative Decoding Loop
        while (generatedTokens.Count < options.MaxTokens && (_targetSession.IsRingBufferEnabled || currentPos < maxSeq))
        {
            ct.ThrowIfCancellationRequested();

            int maxDraftThisStep = (_targetSession.IsRingBufferEnabled || _targetSession.HasUnsnapshottableRecurrentState)
                ? 0
                : Math.Min(maxDraftCfg, maxSeq - currentPos - 1);

            int draftedCount = 0;
            if (maxDraftThisStep > 0)
            {
                if (_draftProvider is AdaptiveCompositeDraftProvider adaptivePolicyProvider)
                {
                    adaptivePolicyProvider.Policy.UpdateTargetOffloadState(_targetSession.IsRamOffloadedMoe, _targetSession.ExpertVramHitRate);
                }

                if (useLeviathanRejection)
                {
                    if (grammar != null && draftGrammarStates != null)
                    {
                        draftedCount = _draftProvider.DraftWithProbabilitiesAndGrammar(
                            CollectionsMarshal.AsSpan(allTokens),
                            CollectionsMarshal.AsSpan(generatedTokens),
                            maxDraftThisStep,
                            sampling,
                            _sampler,
                            vocabSize,
                            grammar,
                            activeGrammarState,
                            draftBuf.AsSpan(0, maxDraftThisStep),
                            draftGrammarStates.AsSpan(0, maxDraftThisStep),
                            draftProbs.AsSpan(0, draftProbsLen));
                    }
                    else
                    {
                        draftedCount = _draftProvider.DraftWithProbabilities(
                            CollectionsMarshal.AsSpan(allTokens),
                            CollectionsMarshal.AsSpan(generatedTokens),
                            maxDraftThisStep,
                            sampling,
                            _sampler,
                            vocabSize,
                            draftBuf.AsSpan(0, maxDraftThisStep),
                            draftProbs.AsSpan(0, draftProbsLen));
                    }
                }
                else
                {
                    if (grammar != null && draftGrammarStates != null)
                    {
                        draftedCount = _draftProvider.DraftWithGrammar(
                            CollectionsMarshal.AsSpan(allTokens),
                            maxDraftThisStep,
                            grammar,
                            activeGrammarState,
                            draftBuf.AsSpan(0, maxDraftThisStep),
                            draftGrammarStates.AsSpan(0, maxDraftThisStep));
                    }
                    else
                    {
                        draftedCount = _draftProvider.Draft(
                            CollectionsMarshal.AsSpan(allTokens),
                            maxDraftThisStep,
                            draftBuf.AsSpan(0, maxDraftThisStep));
                    }
                }
            }

            if (draftedCount <= 0)
            {
                // Fallback to single serial step
                serialFallbackSteps++;
                _targetSession.ForwardToken(pendingToken, currentPos, computeLogits: true);
                currentPos++;

                int nextToken;
                if (grammar != null)
                {
                    ReadOnlySpan<uint> stepMask = GetGrammarMask(activeGrammarState);
                    nextToken = _targetSession.SampleNextTokenWithBitmask(
                        sampling,
                        stepMask,
                        CollectionsMarshal.AsSpan(generatedTokens),
                        _sampler);
                    if (grammar.TryAdvance(activeGrammarState, nextToken, out GrammarStateHandle nextGState))
                    {
                        activeGrammarState = nextGState;
                    }
                }
                else
                {
                    nextToken = _targetSession.SampleNextToken(sampling, CollectionsMarshal.AsSpan(generatedTokens));
                }
                allTokens.Add(nextToken);
                generatedTokens.Add(nextToken);
                pendingToken = nextToken;

                if (IsEos(nextToken))
                {
                    finishReason = "stop";
                    break;
                }

                EmitTokenUtf8(_targetSession.Tokenizer, utf8Decoder, ref charBuf, nextToken, responseSb, onToken);
                if (ObserveReasoningOrLoop(nextToken) && generatedTokens.Count < options.MaxTokens)
                {
                    int remMax = options.MaxTokens;
                    InjectCloseThinkSequence(ref currentPos, ref pendingToken, ref remMax);
                }
            }
            else
            {
                speculativeSteps++;
                draftTokensProposed += draftedCount;
                long roundStartTs = Stopwatch.GetTimestamp();

                verifyBatch[0] = pendingToken;
                for (int i = 0; i < draftedCount; i++)
                {
                    verifyBatch[i + 1] = draftBuf[i];
                }

                if (ssmSnapshot != null)
                {
                    _targetSession.SaveRecurrentState(ssmSnapshot.AsSpan(0, ssmLen));
                }

                int batchLen = draftedCount + 1;
                int acceptedInStep = 0;
                bool stopped = false;

                if (useLeviathanRejection)
                {
                    _targetSession.VerifyBatchLogits(
                        verifyBatch.AsSpan(0, batchLen),
                        currentPos,
                        targetBatchLogits.AsSpan(0, batchLen * vocabSize),
                        stepSnapshots);

                    for (int i = 0; i < draftedCount; i++)
                    {
                        int candidate = draftBuf[i];
                        ReadOnlySpan<float> rawTargetLogits = targetBatchLogits.AsSpan(i * vocabSize, vocabSize);
                        GrammarStateHandle stateBeforeI = (grammar != null && i > 0 && draftGrammarStates != null)
                            ? draftGrammarStates[i - 1]
                            : activeGrammarState;
                        ReadOnlySpan<uint> maskI = grammar != null ? GetGrammarMask(stateBeforeI) : default;
                        Sampler.ComputeFilteredDistribution(
                            rawTargetLogits,
                            sampling,
                            CollectionsMarshal.AsSpan(generatedTokens),
                            targetProbs.AsSpan(0, vocabSize),
                            maskI);

                        ReadOnlySpan<float> qRow = draftProbs.AsSpan(i * vocabSize, vocabSize);
                        float pCandidate = (uint)candidate < (uint)vocabSize ? targetProbs![candidate] : 0f;
                        float qCandidate = (uint)candidate < (uint)vocabSize ? qRow[candidate] : 0f;

                        bool accept;
                        if (qCandidate <= 0f)
                        {
                            accept = false;
                        }
                        else if (pCandidate >= qCandidate)
                        {
                            accept = true;
                        }
                        else
                        {
                            accept = _sampler.Rng.NextDouble() < (pCandidate / qCandidate);
                        }

                        if (accept)
                        {
                            acceptedInStep++;
                            allTokens.Add(candidate);
                            generatedTokens.Add(candidate);
                            // O(1) CoW commit to branch handle draftGrammarStates[i]
                            if (grammar != null && draftGrammarStates != null)
                            {
                                activeGrammarState = draftGrammarStates[i];
                            }

                            if (IsEos(candidate))
                            {
                                stopped = true;
                                finishReason = "stop";
                                break;
                            }

                            EmitTokenUtf8(_targetSession.Tokenizer, utf8Decoder, ref charBuf, candidate, responseSb, onToken);
                            if (ObserveReasoningOrLoop(candidate) && generatedTokens.Count < options.MaxTokens)
                            {
                                ForceCloseAfterAcceptedDraft(i, candidate, ref currentPos, ref pendingToken);
                                stopped = true;
                                break;
                            }

                            if (generatedTokens.Count >= options.MaxTokens)
                            {
                                stopped = true;
                                break;
                            }
                        }
                        else
                        {
                            int correctionToken = SampleResidualDistribution(targetProbs.AsSpan(0, vocabSize), qRow, residualProbs.AsSpan(0, vocabSize), _sampler.Rng);
                            allTokens.Add(correctionToken);
                            generatedTokens.Add(correctionToken);
                            // O(1) CoW rollback to stateBeforeI + advance with correctionToken
                            if (grammar != null && grammar.TryAdvance(stateBeforeI, correctionToken, out GrammarStateHandle afterCorr))
                            {
                                activeGrammarState = afterCorr;
                            }

                            if (useDeviceSnapshots)
                            {
                                _targetSession.RestoreVerificationSnapshot(i);
                            }
                            else if (stepSnapshots != null)
                            {
                                _targetSession.RestoreRecurrentState(stepSnapshots[i]);
                            }
                            else if (ssmSnapshot != null)
                            {
                                RollbackAndReplayRecurrentState(ssmSnapshot.AsSpan(0, ssmLen), verifyBatch, currentPos, acceptedInStep);
                            }

                            pendingToken = correctionToken;
                            currentPos += (i + 1);

                            if (IsEos(correctionToken))
                            {
                                finishReason = "stop";
                            }
                            else
                            {
                                EmitTokenUtf8(_targetSession.Tokenizer, utf8Decoder, ref charBuf, correctionToken, responseSb, onToken);
                                if (ObserveReasoningOrLoop(correctionToken) && generatedTokens.Count < options.MaxTokens)
                                {
                                    int remMax = options.MaxTokens;
                                    InjectCloseThinkSequence(ref currentPos, ref pendingToken, ref remMax);
                                }
                            }

                            stopped = true;
                            break;
                        }
                    }

                    draftTokensAccepted += acceptedInStep;

                    if (!stopped && acceptedInStep == draftedCount)
                    {
                        ReadOnlySpan<float> bonusLogits = targetBatchLogits.AsSpan(draftedCount * vocabSize, vocabSize);
                        ReadOnlySpan<uint> bonusMask = grammar != null ? GetGrammarMask(activeGrammarState) : default;
                        Sampler.ComputeFilteredDistribution(
                            bonusLogits,
                            sampling,
                            CollectionsMarshal.AsSpan(generatedTokens),
                            targetProbs.AsSpan(0, vocabSize),
                            bonusMask);
                        int bonusToken = Sampler.SampleFromDistribution(targetProbs.AsSpan(0, vocabSize), _sampler.Rng);

                        allTokens.Add(bonusToken);
                        generatedTokens.Add(bonusToken);
                        if (grammar != null && grammar.TryAdvance(activeGrammarState, bonusToken, out GrammarStateHandle afterBonus))
                        {
                            activeGrammarState = afterBonus;
                        }
                        pendingToken = bonusToken;
                        currentPos += (draftedCount + 1);

                        if (IsEos(bonusToken))
                        {
                            finishReason = "stop";
                        }
                        else
                        {
                            EmitTokenUtf8(_targetSession.Tokenizer, utf8Decoder, ref charBuf, bonusToken, responseSb, onToken);
                            if (ObserveReasoningOrLoop(bonusToken) && generatedTokens.Count < options.MaxTokens)
                            {
                                int remMax = options.MaxTokens;
                                InjectCloseThinkSequence(ref currentPos, ref pendingToken, ref remMax);
                            }
                        }
                    }
                }
                else
                {
                    if (useGrammarLogitVerify && targetBatchLogits != null && grammar != null && draftGrammarStates != null)
                    {
                        _targetSession.VerifyBatchLogits(
                            verifyBatch.AsSpan(0, batchLen),
                            currentPos,
                            targetBatchLogits.AsSpan(0, batchLen * vocabSize),
                            stepSnapshots);

                        for (int i = 0; i < batchLen; i++)
                        {
                            GrammarStateHandle stateForPos = i == 0 ? activeGrammarState : draftGrammarStates[i - 1];
                            ReadOnlySpan<uint> maskPos = GetGrammarMask(stateForPos);
                            Span<float> posLogits = targetBatchLogits.AsSpan(i * vocabSize, vocabSize);
                            predictions[i] = _sampler.Sample(
                                posLogits,
                                sampling,
                                CollectionsMarshal.AsSpan(generatedTokens),
                                maskPos);
                        }
                    }
                    else
                    {
                        _targetSession.VerifyBatch(
                            verifyBatch.AsSpan(0, batchLen),
                            currentPos,
                            predictions.AsSpan(0, batchLen),
                            stepSnapshots);
                    }

                    for (int i = 0; i < draftedCount; i++)
                    {
                        int candidate = draftBuf[i];
                        int targetPrediction = predictions[i];
                        GrammarStateHandle stateBeforeI = (grammar != null && i > 0 && draftGrammarStates != null)
                            ? draftGrammarStates[i - 1]
                            : activeGrammarState;

                        if (candidate == targetPrediction)
                        {
                            acceptedInStep++;
                            allTokens.Add(candidate);
                            generatedTokens.Add(candidate);
                            // O(1) CoW commit to accepted branch handle
                            if (grammar != null && draftGrammarStates != null)
                            {
                                activeGrammarState = draftGrammarStates[i];
                            }

                            if (IsEos(candidate))
                            {
                                stopped = true;
                                finishReason = "stop";
                                break;
                            }

                            EmitTokenUtf8(_targetSession.Tokenizer, utf8Decoder, ref charBuf, candidate, responseSb, onToken);
                            if (ObserveReasoningOrLoop(candidate) && generatedTokens.Count < options.MaxTokens)
                            {
                                ForceCloseAfterAcceptedDraft(i, candidate, ref currentPos, ref pendingToken);
                                stopped = true;
                                break;
                            }

                            if (generatedTokens.Count >= options.MaxTokens)
                            {
                                stopped = true;
                                break;
                            }
                        }
                        else
                        {
                            allTokens.Add(targetPrediction);
                            generatedTokens.Add(targetPrediction);
                            // O(1) CoW rollback to stateBeforeI + advance with targetPrediction
                            if (grammar != null && grammar.TryAdvance(stateBeforeI, targetPrediction, out GrammarStateHandle afterPred))
                            {
                                activeGrammarState = afterPred;
                            }

                            if (useDeviceSnapshots)
                            {
                                _targetSession.RestoreVerificationSnapshot(i);
                            }
                            else if (stepSnapshots != null)
                            {
                                _targetSession.RestoreRecurrentState(stepSnapshots[i]);
                            }
                            else if (ssmSnapshot != null)
                            {
                                RollbackAndReplayRecurrentState(ssmSnapshot.AsSpan(0, ssmLen), verifyBatch, currentPos, acceptedInStep);
                            }

                            pendingToken = targetPrediction;
                            currentPos += (i + 1);

                            if (IsEos(targetPrediction))
                            {
                                finishReason = "stop";
                            }
                            else
                            {
                                EmitTokenUtf8(_targetSession.Tokenizer, utf8Decoder, ref charBuf, targetPrediction, responseSb, onToken);
                                if (ObserveReasoningOrLoop(targetPrediction) && generatedTokens.Count < options.MaxTokens)
                                {
                                    int remMax = options.MaxTokens;
                                    InjectCloseThinkSequence(ref currentPos, ref pendingToken, ref remMax);
                                }
                            }

                            stopped = true;
                            break;
                        }
                    }

                    draftTokensAccepted += acceptedInStep;

                    if (!stopped && acceptedInStep == draftedCount)
                    {
                        int bonusToken = predictions[draftedCount];
                        allTokens.Add(bonusToken);
                        generatedTokens.Add(bonusToken);
                        if (grammar != null && grammar.TryAdvance(activeGrammarState, bonusToken, out GrammarStateHandle afterBonus))
                        {
                            activeGrammarState = afterBonus;
                        }
                        pendingToken = bonusToken;
                        currentPos += (draftedCount + 1);

                        if (IsEos(bonusToken))
                        {
                            finishReason = "stop";
                        }
                        else
                        {
                            EmitTokenUtf8(_targetSession.Tokenizer, utf8Decoder, ref charBuf, bonusToken, responseSb, onToken);
                            if (ObserveReasoningOrLoop(bonusToken) && generatedTokens.Count < options.MaxTokens)
                            {
                                int remMax = options.MaxTokens;
                                InjectCloseThinkSequence(ref currentPos, ref pendingToken, ref remMax);
                            }
                        }
                    }
                }

                double roundElapsedMs = Stopwatch.GetElapsedTime(roundStartTs).TotalMilliseconds;
                _draftProvider.OnVerificationResult(draftedCount, acceptedInStep, roundElapsedMs);

                if (finishReason == "stop")
                {
                    break;
                }
            }

            if ((generatedTokens.Count & 15) == 0)
            {
                await Task.Yield();
            }
        }
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(draftBuf);
            if (draftGrammarStates != null) System.Buffers.ArrayPool<GrammarStateHandle>.Shared.Return(draftGrammarStates);
            if (grammarMaskBuf != null) System.Buffers.ArrayPool<uint>.Shared.Return(grammarMaskBuf);
            System.Buffers.ArrayPool<int>.Shared.Return(verifyBatch);
            System.Buffers.ArrayPool<int>.Shared.Return(predictions);
            if (draftProbs != null) System.Buffers.ArrayPool<float>.Shared.Return(draftProbs);
            if (targetBatchLogits != null) System.Buffers.ArrayPool<float>.Shared.Return(targetBatchLogits);
            if (targetProbs != null) System.Buffers.ArrayPool<float>.Shared.Return(targetProbs);
            if (residualProbs != null) System.Buffers.ArrayPool<float>.Shared.Return(residualProbs);
            if (ssmSnapshot != null) System.Buffers.ArrayPool<byte>.Shared.Return(ssmSnapshot);
        }

        int flushChars = utf8Decoder.GetChars(Array.Empty<byte>(), 0, 0, charBuf, 0, flush: true);
        if (flushChars > 0)
        {
            string piece = new string(charBuf, 0, flushChars);
            responseSb.Append(piece);
            onToken?.Invoke(piece);
        }

        genStopwatch.Stop();
        totalStopwatch.Stop();
        if (_targetSession is InferenceSession completedSession)
        {
            completedSession.TruncateLivePrefix(currentPos);
            completedSession.TrySavePrefixCheckpoint();
        }

        return new SpeculativeGenerationResult
        {
            Text = responseSb.ToString(),
            FinishReason = finishReason,
            Metrics = new GenerationMetrics
            {
                PromptTokens = promptTokens.Length,
                CachedPromptTokens = cachedPromptTokens,
                GeneratedTokens = generatedTokens.Count,
                PromptEvalDuration = promptStopwatch.Elapsed,
                GenerationDuration = genStopwatch.Elapsed,
                TotalDuration = totalStopwatch.Elapsed
            },
            SpeculativeMetrics = new SpeculativeMetrics
            {
                TotalTokensGenerated = generatedTokens.Count,
                DraftTokensProposed = draftTokensProposed,
                DraftTokensAccepted = draftTokensAccepted,
                SpeculativeSteps = speculativeSteps,
                SerialFallbackSteps = serialFallbackSteps
            }
        };
    }

    private void RollbackAndReplayRecurrentState(ReadOnlySpan<byte> ssmSnapshot, int[] verifyBatch, int basePos, int acceptedDrafts)
    {
        _targetSession.RestoreRecurrentState(ssmSnapshot);
        for (int r = 0; r <= acceptedDrafts; r++)
        {
            _targetSession.ForwardToken(verifyBatch[r], basePos + r, computeLogits: false);
        }
    }

    private static int SampleResidualDistribution(
        ReadOnlySpan<float> p,
        ReadOnlySpan<float> q,
        Span<float> residualScratch,
        Random rng)
    {
        int n = p.Length;
        float sumResidual = 0f;
        for (int v = 0; v < n; v++)
        {
            float diff = p[v] - q[v];
            if (diff > 0f)
            {
                residualScratch[v] = diff;
                sumResidual += diff;
            }
            else
            {
                residualScratch[v] = 0f;
            }
        }

        if (!(sumResidual > 1e-12f) || !float.IsFinite(sumResidual))
        {
            return Sampler.SampleFromDistribution(p, rng);
        }

        float r = (float)rng.NextDouble() * sumResidual;
        float acc = 0f;
        int lastPositive = 0;
        for (int v = 0; v < n; v++)
        {
            float w = residualScratch[v];
            if (w <= 0f) continue;
            lastPositive = v;
            acc += w;
            if (r <= acc)
            {
                return v;
            }
        }
        return lastPositive;
    }

    private static void EmitTokenUtf8(
        BpeTokenizer tokenizer,
        Decoder utf8Decoder,
        ref char[] charBuf,
        int token,
        StringBuilder responseSb,
        Action<string>? onToken)
    {
        byte[] tokenBytes = tokenizer.GetTokenBytes(token);
        int maxChars = Encoding.UTF8.GetMaxCharCount(tokenBytes.Length);
        if (charBuf.Length < maxChars)
        {
            charBuf = new char[maxChars];
        }

        int charsDecoded = utf8Decoder.GetChars(tokenBytes, 0, tokenBytes.Length, charBuf, 0, flush: false);
        if (charsDecoded > 0)
        {
            string piece = new string(charBuf, 0, charsDecoded);
            responseSb.Append(piece);
            onToken?.Invoke(piece);
        }
    }

    private bool IsEos(int token)
    {
        return _targetSession.Tokenizer.IsStopToken(token) || (_targetSession.Tokenizer.EosTokenId >= 0 && token == _targetSession.Tokenizer.EosTokenId);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            if (_ownsDraftProvider)
            {
                _draftProvider.Dispose();
            }
            _disposed = true;
        }
    }
}
