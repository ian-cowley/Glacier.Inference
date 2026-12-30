namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
using Glacier.Inference.Gguf;
using Glacier.Inference.Grammar;
using Glacier.Inference.Sampling;

/// <summary>
/// Device-side Multi-Token Prediction (NextN / MTP) draft execution capability implemented by
/// GPU runners (such as <c>Qwen35VulkanModel</c> and <c>Qwen35CudaModel</c>).
/// Keeps hidden states, MTP layer weights, single-layer KV cache, and greedy argmax on the GPU.
/// </summary>
internal interface IGpuMtpDraftCapable
{
    bool IsGpuMtpEnabled { get; }

    bool TryEnableGpuMtp(GgufFile gguf, int mtpBlockIndex);

    void ResetGpuMtpState();

    void DraftMtpSyncPrefix(ReadOnlySpan<int> tokens, int startPairPos, int endPairPos);

    void DraftMtpStep(int pairPos, int nextTokenId, bool usePrevDraftHidden, bool computeLogits);

    int SampleGpuMtpGreedyToken();

    void CopyGpuMtpLogitsToHost(Span<float> destination);
}

/// <summary>
/// Lossless on-GPU Multi-Token Prediction (<c>nextn</c>) speculative draft provider.
/// Fuses trunk hidden states from device memory with committed token embeddings, runs the single
/// MTP transformer layer and shared LM head entirely on the GPU, and samples greedy draft tokens
/// on-device via GPU device sampling without host logit downloads.
/// </summary>
public sealed class GpuMtpDraftProvider : IDraftProvider
{
    private readonly IGpuMtpDraftCapable _backend;
    private readonly int _maxSeqLen;
    private readonly int _vocabSize;
    private readonly GgufFile? _ownedSidecarGguf;
    private readonly List<int> _syncedTokens = new();
    private float[]? _logitsScratch;
    private float[]? _fullProbsScratch;
    private int _syncedPairs;
    private bool _disposed;

    private GpuMtpDraftProvider(
        IGpuMtpDraftCapable backend,
        int maxSeqLen,
        int vocabSize,
        GgufFile? ownedSidecarGguf)
    {
        _backend = backend;
        _maxSeqLen = maxSeqLen;
        _vocabSize = vocabSize;
        _ownedSidecarGguf = ownedSidecarGguf;
    }

    public static GpuMtpDraftProvider? TryCreateFromSession(
        InferenceSession session,
        string? sidecarGgufPath = null,
        DraftVocabularySubset? subset = null)
    {
        ArgumentNullException.ThrowIfNull(session);

        // Vocab-subset packed drafting uses CPU packed head logic for now.
        if (subset != null)
            return null;

        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_CPU_MTP"), "1", StringComparison.Ordinal))
            return null;

        if (session.D3D12Model is not IGpuMtpDraftCapable backend)
            return null;

        if (!string.IsNullOrWhiteSpace(sidecarGgufPath))
        {
            GgufFile sidecar = GgufFile.Open(sidecarGgufPath);
            try
            {
                int sideIdx = FindMtpBlockIndex(sidecar);
                if (!backend.TryEnableGpuMtp(sidecar, sideIdx))
                {
                    sidecar.Dispose();
                    return null;
                }
                return new GpuMtpDraftProvider(backend, session.MaxSeqLen, session.VocabSize, sidecar);
            }
            catch
            {
                sidecar.Dispose();
                throw;
            }
        }

        int mtpIdx = session.Weights.EmbeddedMtpBlockIndex;
        if (mtpIdx < 0)
            return null;

        if (!backend.TryEnableGpuMtp(session.Weights.Gguf, mtpIdx))
            return null;

        return new GpuMtpDraftProvider(backend, session.MaxSeqLen, session.VocabSize, ownedSidecarGguf: null);
    }

    private static int FindMtpBlockIndex(GgufFile gguf)
    {
        for (int i = Math.Max(0, gguf.BlockCount - 1); i >= 0; i--)
        {
            if (HasAnyTensor(gguf, $"blk.{i}.nextn.eh_proj.weight", $"blk.{i}.nextn.fc_emb.weight"))
                return i;
        }

        foreach (GgufTensorInfo tensor in gguf.TensorList)
        {
            const string prefix = "blk.";
            if (!tensor.Name.StartsWith(prefix, StringComparison.Ordinal))
                continue;

            int dot = tensor.Name.IndexOf('.', prefix.Length);
            if (dot <= prefix.Length)
                continue;

            string suffix = tensor.Name.Substring(dot + 1);
            if ((suffix == "nextn.eh_proj.weight" || suffix == "nextn.fc_emb.weight") &&
                int.TryParse(tensor.Name.AsSpan(prefix.Length, dot - prefix.Length), out int idx))
            {
                return idx;
            }
        }

        return -1;
    }

    private static bool HasAnyTensor(GgufFile gguf, string nameA, string nameB) =>
        (gguf.TryGetTensor(nameA, out var ta) && ta != null) ||
        (gguf.TryGetTensor(nameB, out var tb) && tb != null);

    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _backend.ResetGpuMtpState();
        _syncedTokens.Clear();
        _syncedPairs = 0;
    }

    public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens) =>
        DraftCore(tokens, ReadOnlySpan<int>.Empty, maxDraftTokens, sampling: null, sampler: null, targetVocabSize: 0, draftTokens, Span<float>.Empty, grammar: null, rootState: GrammarStateHandle.Invalid, draftStates: Span<GrammarStateHandle>.Empty);

    public int DraftWithGrammar(
        ReadOnlySpan<int> tokens,
        int maxDraftTokens,
        IGrammarConstraint grammar,
        GrammarStateHandle rootState,
        Span<int> draftTokens,
        Span<GrammarStateHandle> draftStates) =>
        DraftCore(tokens, ReadOnlySpan<int>.Empty, maxDraftTokens, sampling: null, sampler: null, targetVocabSize: 0, draftTokens, Span<float>.Empty, grammar, rootState, draftStates);

    public int DraftWithProbabilities(
        ReadOnlySpan<int> tokens,
        ReadOnlySpan<int> recentTokens,
        int maxDraftTokens,
        SamplingOptions sampling,
        Sampler sampler,
        int targetVocabSize,
        Span<int> draftTokens,
        Span<float> draftProbs) =>
        DraftCore(tokens, recentTokens, maxDraftTokens, sampling, sampler, targetVocabSize, draftTokens, draftProbs, grammar: null, rootState: GrammarStateHandle.Invalid, draftStates: Span<GrammarStateHandle>.Empty);

    public int DraftWithProbabilitiesAndGrammar(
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
        Span<float> draftProbs) =>
        DraftCore(tokens, recentTokens, maxDraftTokens, sampling, sampler, targetVocabSize, draftTokens, draftProbs, grammar, rootState, draftStates);

    private int DraftCore(
        ReadOnlySpan<int> tokens,
        ReadOnlySpan<int> recentTokens,
        int maxDraftTokens,
        SamplingOptions? sampling,
        Sampler? sampler,
        int targetVocabSize,
        Span<int> draftTokens,
        Span<float> draftProbs,
        IGrammarConstraint? grammar,
        GrammarStateHandle rootState,
        Span<GrammarStateHandle> draftStates)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.Length < 2 || maxDraftTokens <= 0 || draftTokens.IsEmpty)
            return 0;

        int pairPos = tokens.Length - 2;
        int available = _maxSeqLen - pairPos;
        int count = Math.Min(maxDraftTokens, Math.Min(draftTokens.Length, available));
        if (grammar != null)
            count = Math.Min(count, draftStates.Length);
        if (count <= 0)
            return 0;

        bool withProbs = sampling != null && sampler != null && targetVocabSize > 0;
        if (withProbs && draftProbs.Length < count * targetVocabSize)
            throw new ArgumentException($"draftProbs buffer too small ({draftProbs.Length} < {count * targetVocabSize}).", nameof(draftProbs));

        SyncPrefix(tokens, pairPos);

        GrammarStateHandle curState = rootState;
        int emitted = 0;

        // Step d = 0: fuse trunk hidden state at pairPos with committed next token tokens[pairPos + 1]
        _backend.DraftMtpStep(pairPos, tokens[pairPos + 1], usePrevDraftHidden: false, computeLogits: true);
        if (_syncedPairs == pairPos && _syncedTokens.Count == pairPos + 1)
        {
            _syncedTokens.Add(tokens[pairPos + 1]);
            _syncedPairs = pairPos + 1;
        }

        ReadOnlySpan<uint> mask0 = grammar != null ? grammar.GetPrecomputedMaskSpan(curState) : default;
        int tok0 = SampleHead(withProbs, sampling, sampler, recentTokens, targetVocabSize, draftProbs, mask0);
        if (grammar != null)
        {
            if (!grammar.TryAdvance(curState, tok0, out GrammarStateHandle next0))
                return 0;
            draftStates[0] = next0;
            curState = next0;
        }
        draftTokens[0] = tok0;
        emitted = 1;

        // Autoregressive roll-forward at positions pairPos + 1 .. pairPos + count - 1
        for (int d = 1; d < count; d++)
        {
            _backend.DraftMtpStep(pairPos + d, draftTokens[d - 1], usePrevDraftHidden: true, computeLogits: true);
            Span<float> rowProbs = withProbs ? draftProbs.Slice(d * targetVocabSize, targetVocabSize) : Span<float>.Empty;
            ReadOnlySpan<uint> maskD = grammar != null ? grammar.GetPrecomputedMaskSpan(curState) : default;
            int tokD = SampleHead(withProbs, sampling, sampler, recentTokens, targetVocabSize, rowProbs, maskD);
            if (grammar != null)
            {
                if (!grammar.TryAdvance(curState, tokD, out GrammarStateHandle nextD))
                    break;
                draftStates[d] = nextD;
                curState = nextD;
            }
            draftTokens[d] = tokD;
            emitted++;
        }

        return emitted;
    }

    private void SyncPrefix(ReadOnlySpan<int> tokens, int pairPos)
    {
        if (pairPos < _syncedPairs)
        {
            Reset();
        }
        else if (_syncedPairs > 0)
        {
            int checkLen = Math.Min(_syncedPairs + 1, _syncedTokens.Count);
            if (tokens.Length < checkLen)
            {
                Reset();
            }
            else
            {
                for (int i = 0; i < checkLen; i++)
                {
                    if (_syncedTokens[i] != tokens[i])
                    {
                        Reset();
                        break;
                    }
                }
            }
        }

        if (_syncedPairs < pairPos)
        {
            _backend.DraftMtpSyncPrefix(tokens, _syncedPairs, pairPos);
            while (_syncedTokens.Count <= pairPos)
            {
                _syncedTokens.Add(tokens[_syncedTokens.Count]);
            }
            _syncedPairs = pairPos;
        }
    }

    private int SampleHead(
        bool withProbs,
        SamplingOptions? sampling,
        Sampler? sampler,
        ReadOnlySpan<int> recentTokens,
        int targetVocabSize,
        Span<float> draftProbsRow,
        ReadOnlySpan<uint> grammarBitmask)
    {
        if (!withProbs)
        {
            if (grammarBitmask.IsEmpty)
                return _backend.SampleGpuMtpGreedyToken();

            _logitsScratch ??= new float[_vocabSize];
            _backend.CopyGpuMtpLogitsToHost(_logitsScratch);
            return new Sampler(0).Sample(_logitsScratch, SamplingOptions.Greedy, ReadOnlySpan<int>.Empty, grammarBitmask);
        }

        _logitsScratch ??= new float[_vocabSize];
        _fullProbsScratch ??= new float[_vocabSize];
        _backend.CopyGpuMtpLogitsToHost(_logitsScratch);

        Sampler.ComputeFilteredDistribution(_logitsScratch, sampling!, recentTokens, _fullProbsScratch, grammarBitmask);
        draftProbsRow.Clear();
        int copyLen = Math.Min(targetVocabSize, _vocabSize);
        _fullProbsScratch.AsSpan(0, copyLen).CopyTo(draftProbsRow);
        return Sampler.SampleFromDistribution(_fullProbsScratch, sampler!.Rng);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _backend.ResetGpuMtpState();
        _ownedSidecarGguf?.Dispose();
    }
}
