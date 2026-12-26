namespace Glacier.Inference.Engine;

using System;
using System.Buffers;
using Glacier.Inference.Sampling;

/// <summary>
/// Target model capability interface for training-free CLaSp in-context layer-skip self-speculation
/// (arXiv:2505.24178). Implemented by <see cref="InferenceSession"/> on both CPU and CUDA backends
/// with zero extra model weights and zero extra KV cache memory.
/// </summary>
public interface IClaspSelfSpeculationTarget : ISpeculativeTarget
{
    int LayerCount { get; }
    int HiddenDim { get; }
    bool SupportsClaspSelfSpeculation { get; }

    /// <summary>
    /// Executes a full-layer forward pass for <paramref name="token"/> at <paramref name="pos"/>,
    /// capturing all <c>LayerCount + 1</c> residual hidden states <c>[h_0, h_1, ..., h_L]</c>
    /// contiguously into <paramref name="flatTrajectoryOut"/> and writing final logits into <paramref name="logitsOut"/>.
    /// </summary>
    void ForwardCaptureLayerTrajectory(
        int token,
        int pos,
        Span<float> flatTrajectoryOut,
        Span<float> logitsOut);

    /// <summary>
    /// Executes a fast layer-skipping draft forward pass for <paramref name="token"/> at <paramref name="pos"/>,
    /// running strictly the layers where <paramref name="activeLayerMask"/>[l] is <c>true</c> and passing
    /// the residual hidden state directly across skipped layers.
    /// </summary>
    void ForwardLayerSkipDraft(
        int token,
        int pos,
        ReadOnlySpan<bool> activeLayerMask,
        Span<float> logitsOut);
}

/// <summary>
/// Configuration for <see cref="ClaspSelfSpeculationDraftProvider"/>.
/// </summary>
public sealed record ClaspOptions
{
    /// <summary>
    /// Fraction of transformer layers to execute during self-speculative drafting (default: 0.5 = 2x faster draft pass).
    /// Ignored when <see cref="KeptLayers"/> &gt; 0.
    /// </summary>
    public double KeepLayerRatio { get; init; } = 0.5;

    /// <summary>
    /// Explicit number of active layers to keep during drafting. When &lt;= 0, derived from <see cref="KeepLayerRatio"/>.
    /// </summary>
    public int KeptLayers { get; init; } = 0;

    /// <summary>
    /// Always keep layer 0 active (recommended for embedding-to-residual projection stability).
    /// </summary>
    public bool KeepFirstLayer { get; init; } = true;

    /// <summary>
    /// Always keep the final layer active (recommended for LM-head alignment).
    /// </summary>
    public bool KeepLastLayer { get; init; } = true;

    /// <summary>
    /// Re-solve the in-context DP layer-skip mask every N verification rounds (default: 16).
    /// </summary>
    public int RefreshIntervalRounds { get; init; } = 16;

    /// <summary>
    /// Trigger an early in-context DP re-solve if recent acceptance drops below this ratio (default: 0.25).
    /// </summary>
    public double MinAcceptanceBeforeRefresh { get; init; } = 0.25;
}

/// <summary>
/// Snapshot of CLaSp in-context self-speculation telemetry.
/// </summary>
public readonly record struct ClaspMetrics(
    int TotalLayers,
    int KeptLayers,
    int SolveCount,
    double LastSolveTimeMs,
    double LastSkipDistortion,
    long DraftedTokens,
    long AcceptedTokens)
{
    public double AcceptanceRate => DraftedTokens > 0 ? (double)AcceptedTokens / DraftedTokens : 0.0;
}

/// <summary>
/// Training-free CLaSp in-context layer-skip self-speculative draft provider (arXiv:2505.24178).
/// Plugs directly into <see cref="SpeculativeEngine"/> (supporting both greedy and exact Leviathan
/// non-greedy rejection sampling) with zero extra draft weights and zero extra KV cache memory:
/// draft steps write only into trailing positions <c>[basePos .. basePos + K - 1]</c>, which
/// <see cref="ISpeculativeTarget.VerifyBatch(ReadOnlySpan{int}, int, Span{int})"/> immediately overwrites with exact full-layer KV.
/// </summary>
public sealed class ClaspSelfSpeculationDraftProvider : IDraftProvider
{
    private readonly IClaspSelfSpeculationTarget _target;
    private readonly ClaspOptions _options;
    private readonly int _layerCount;
    private readonly int _hiddenDim;
    private readonly int _vocabSize;
    private readonly int _keptLayers;
    private readonly float[] _trajectoryBuf;
    private readonly float[] _logitsBuf;

    private bool[]? _activeMask;
    private bool _needsRefresh = true;
    private int _roundsSinceRefresh;
    private int _solveCount;
    private double _lastSolveTimeMs;
    private double _lastSkipDistortion;
    private long _draftedTokens;
    private long _acceptedTokens;
    private bool _disposed;

    public ClaspSelfSpeculationDraftProvider(IClaspSelfSpeculationTarget target, ClaspOptions? options = null)
    {
        _target = target ?? throw new ArgumentNullException(nameof(target));
        if (!target.SupportsClaspSelfSpeculation)
            throw new NotSupportedException("Target session does not support CLaSp layer-skip self-speculation.");

        _options = options ?? new ClaspOptions();
        _layerCount = target.LayerCount;
        _hiddenDim = target.HiddenDim;
        _vocabSize = target.VocabSize;
        if (_layerCount < 2)
            throw new ArgumentOutOfRangeException(nameof(target), "CLaSp self-speculation requires at least 2 transformer layers.");

        int rawKept = _options.KeptLayers > 0
            ? _options.KeptLayers
            : (int)Math.Round(_layerCount * Math.Clamp(_options.KeepLayerRatio, 0.1, 1.0));
        int minRequired = (_options.KeepFirstLayer ? 1 : 0) + (_options.KeepLastLayer ? 1 : 0);
        _keptLayers = Math.Clamp(rawKept, Math.Max(1, minRequired), _layerCount);

        _trajectoryBuf = new float[(_layerCount + 1) * _hiddenDim];
        _logitsBuf = new float[_vocabSize];
    }

    public ReadOnlySpan<bool> ActiveLayerMask => _activeMask ?? ReadOnlySpan<bool>.Empty;

    public ClaspMetrics GetMetrics() =>
        new(_layerCount, _keptLayers, _solveCount, _lastSolveTimeMs, _lastSkipDistortion, _draftedTokens, _acceptedTokens);

    public void Reset()
    {
        _activeMask = null;
        _needsRefresh = true;
        _roundsSinceRefresh = 0;
    }

    public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty || maxDraftTokens <= 0 || draftTokens.IsEmpty)
            return 0;

        int basePos = tokens.Length - 1;
        int maxAvailable = _target.MaxSeqLen - basePos - 1;
        int count = Math.Min(Math.Min(maxDraftTokens, draftTokens.Length), maxAvailable);
        if (count <= 0)
            return 0;

        int pendingToken = tokens[basePos];

        // Step 0 at basePos: either calibrate/refresh in-context DP mask via full trajectory capture
        // (giving an exact full-model first draft token!) or execute fast layer-skip draft pass.
        if (_activeMask == null || _needsRefresh)
        {
            _target.ForwardCaptureLayerTrajectory(pendingToken, basePos, _trajectoryBuf, _logitsBuf);
            var solved = ClaspLayerSkipSolver.Solve(
                _trajectoryBuf,
                _layerCount,
                _hiddenDim,
                _keptLayers,
                _options.KeepFirstLayer,
                _options.KeepLastLayer);
            _activeMask = solved.ActiveLayerMask;
            _lastSolveTimeMs = solved.SolveTimeMs;
            _lastSkipDistortion = solved.TotalSkipDistortion;
            _solveCount++;
            _needsRefresh = false;
            _roundsSinceRefresh = 0;
        }
        else
        {
            _target.ForwardLayerSkipDraft(pendingToken, basePos, _activeMask, _logitsBuf);
        }

        int nextTok = ArgMax(_logitsBuf);
        draftTokens[0] = nextTok;

        for (int i = 1; i < count; i++)
        {
            _target.ForwardLayerSkipDraft(nextTok, basePos + i, _activeMask, _logitsBuf);
            nextTok = ArgMax(_logitsBuf);
            draftTokens[i] = nextTok;
        }

        return count;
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty || maxDraftTokens <= 0 || draftTokens.IsEmpty || targetVocabSize != _vocabSize)
            return 0;

        int basePos = tokens.Length - 1;
        int maxAvailable = _target.MaxSeqLen - basePos - 1;
        int count = Math.Min(Math.Min(maxDraftTokens, draftTokens.Length), maxAvailable);
        if (count <= 0)
            return 0;

        int pendingToken = tokens[basePos];
        int recentCapacity = recentTokens.Length + count;
        int[]? rentedRecent = null;
        Span<int> recentBuf = recentCapacity <= 256
            ? stackalloc int[recentCapacity]
            : (rentedRecent = ArrayPool<int>.Shared.Rent(recentCapacity)).AsSpan(0, recentCapacity);

        try
        {
            recentTokens.CopyTo(recentBuf);
            int recentLen = recentTokens.Length;

            if (_activeMask == null || _needsRefresh)
            {
                _target.ForwardCaptureLayerTrajectory(pendingToken, basePos, _trajectoryBuf, _logitsBuf);
                var solved = ClaspLayerSkipSolver.Solve(
                    _trajectoryBuf,
                    _layerCount,
                    _hiddenDim,
                    _keptLayers,
                    _options.KeepFirstLayer,
                    _options.KeepLastLayer);
                _activeMask = solved.ActiveLayerMask;
                _lastSolveTimeMs = solved.SolveTimeMs;
                _lastSkipDistortion = solved.TotalSkipDistortion;
                _solveCount++;
                _needsRefresh = false;
                _roundsSinceRefresh = 0;
            }
            else
            {
                _target.ForwardLayerSkipDraft(pendingToken, basePos, _activeMask, _logitsBuf);
            }

            for (int i = 0; i < count; i++)
            {
                if (i > 0)
                {
                    _target.ForwardLayerSkipDraft(draftTokens[i - 1], basePos + i, _activeMask, _logitsBuf);
                }

                Span<float> qRow = draftProbs.Slice(i * targetVocabSize, targetVocabSize);
                Sampler.ComputeFilteredDistribution(_logitsBuf, sampling, recentBuf.Slice(0, recentLen), qRow);
                int tok = Sampler.SampleFromDistribution(qRow, sampler.Rng);
                draftTokens[i] = tok;
                recentBuf[recentLen++] = tok;
            }

            return count;
        }
        finally
        {
            if (rentedRecent != null)
                ArrayPool<int>.Shared.Return(rentedRecent);
        }
    }

    public void OnVerificationResult(int draftedCount, int acceptedCount, double roundElapsedMs)
    {
        if (draftedCount <= 0) return;
        _draftedTokens += draftedCount;
        _acceptedTokens += acceptedCount;
        _roundsSinceRefresh++;

        double roundAcc = (double)acceptedCount / draftedCount;
        if ((_options.RefreshIntervalRounds > 0 && _roundsSinceRefresh >= _options.RefreshIntervalRounds)
            || roundAcc < _options.MinAcceptanceBeforeRefresh)
        {
            _needsRefresh = true;
        }
    }

    private static int ArgMax(ReadOnlySpan<float> logits)
    {
        int bestIdx = 0;
        float bestVal = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            float v = logits[i];
            if (v > bestVal)
            {
                bestVal = v;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
