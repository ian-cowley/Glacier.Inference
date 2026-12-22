namespace Glacier.Inference.Engine;

using System;
using System.Diagnostics;
using System.Threading;
using Glacier.Inference.Hardware;
using Glacier.Inference.Scheduling;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Heterogeneous <see cref="IDraftProvider"/> that drafts speculative continuation tokens on an external
/// AMD XDNA 2 NPU sidecar (FastFlowLM <c>flm serve</c> or Lemonade Server via <see cref="NpuSidecarClient"/>)
/// while <see cref="SpeculativeEngine"/> verifies the candidates in a single lossless batched forward pass on the target GPU.
/// </summary>
public sealed class NpuSidecarDraftProvider : IDraftProvider
{
    private readonly NpuSidecarClient _client;
    private readonly string _draftModelName;
    private readonly BpeTokenizer _targetTokenizer;
    private readonly bool _ownsClient;
    private readonly int _maxContextTokens;
    private readonly double _maxLatencyMs;
    private readonly int _cooldownRoundsOnFailure;
    private readonly TimeSpan _perCallTimeout;
    private readonly BandwidthCoScheduler? _coScheduler;

    private int _cooldownRemaining;
    private int _recentRounds;
    private int _recentDrafted;
    private int _recentAccepted;
    private double _totalDraftLatencyMs;
    private bool _disposed;

    public string DraftModelName => _draftModelName;
    public string EndpointUrl => _client.BaseUrl;
    public NpuSidecarRuntime Runtime => _client.Runtime;
    public long TotalRounds { get; private set; }
    public long FailedRounds { get; private set; }
    public long TotalDraftedTokens { get; private set; }
    public long TotalAcceptedTokens { get; private set; }
    public long CircuitBreakerTrips { get; private set; }
    public long CoSchedulerSkippedRounds { get; private set; }
    public double AverageDraftLatencyMs => TotalRounds > 0 ? _totalDraftLatencyMs / TotalRounds : 0.0;

    public NpuSidecarDraftProvider(
        NpuSidecarClient client,
        string draftModelName,
        BpeTokenizer targetTokenizer,
        bool ownsClient = false,
        int maxContextTokens = 256,
        double maxLatencyMs = 600.0,
        int cooldownRoundsOnFailure = 8,
        BandwidthCoScheduler? coScheduler = null)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        if (string.IsNullOrWhiteSpace(draftModelName))
            throw new ArgumentException("Draft model name is required.", nameof(draftModelName));
        _draftModelName = draftModelName.Trim();
        _targetTokenizer = targetTokenizer ?? throw new ArgumentNullException(nameof(targetTokenizer));
        _ownsClient = ownsClient;
        _maxContextTokens = Math.Max(32, maxContextTokens);
        _maxLatencyMs = maxLatencyMs;
        _cooldownRoundsOnFailure = Math.Max(1, cooldownRoundsOnFailure);
        _perCallTimeout = TimeSpan.FromMilliseconds(Math.Max(3000.0, maxLatencyMs));
        _coScheduler = coScheduler;
    }

    /// <inheritdoc />
    public void Reset()
    {
        _cooldownRemaining = 0;
        _recentRounds = 0;
        _recentDrafted = 0;
        _recentAccepted = 0;
    }

    /// <inheritdoc />
    public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (tokens.IsEmpty || maxDraftTokens <= 0 || draftTokens.IsEmpty)
            return 0;

        if (_cooldownRemaining > 0)
        {
            _cooldownRemaining--;
            return 0;
        }

        if (_coScheduler != null && !_coScheduler.ShouldOffloadToNpu())
        {
            CoSchedulerSkippedRounds++;
            return 0;
        }

        int requestDraftCount = Math.Min(maxDraftTokens, draftTokens.Length);
        ReadOnlySpan<int> window = tokens.Length > _maxContextTokens
            ? tokens[^_maxContextTokens..]
            : tokens;

        string promptText = _targetTokenizer.Decode(window);
        if (string.IsNullOrEmpty(promptText))
            return 0;

        var sw = Stopwatch.StartNew();
        string draftText;
        try
        {
            using var cts = new CancellationTokenSource(_perCallTimeout);
            draftText = _client.CompleteRawAsync(
                _draftModelName,
                promptText,
                requestDraftCount,
                temperature: 0f,
                ct: cts.Token).GetAwaiter().GetResult();
            sw.Stop();
        }
        catch
        {
            sw.Stop();
            FailedRounds++;
            TripCooldown();
            return 0;
        }

        TotalRounds++;
        _totalDraftLatencyMs += sw.Elapsed.TotalMilliseconds;

        if (string.IsNullOrEmpty(draftText))
            return 0;

        return RetokenizeAtBoundary(window, draftText, requestDraftCount, draftTokens);
    }

    /// <inheritdoc />
    public void OnVerificationResult(int draftedCount, int acceptedCount, double roundElapsedMs)
    {
        if (draftedCount <= 0)
            return;

        TotalDraftedTokens += draftedCount;
        TotalAcceptedTokens += Math.Max(0, acceptedCount);

        _recentRounds++;
        _recentDrafted += draftedCount;
        _recentAccepted += Math.Max(0, acceptedCount);

        if (_recentRounds >= 4)
        {
            if (_recentDrafted >= 12 && _recentAccepted == 0)
            {
                TripCooldown();
            }
            _recentRounds = 0;
            _recentDrafted = 0;
            _recentAccepted = 0;
        }
    }

    private void TripCooldown()
    {
        _cooldownRemaining = _cooldownRoundsOnFailure;
        CircuitBreakerTrips++;
        _recentRounds = 0;
        _recentDrafted = 0;
        _recentAccepted = 0;
    }

    internal int RetokenizeAtBoundary(
        ReadOnlySpan<int> contextWindow,
        string draftText,
        int maxDraftTokens,
        Span<int> draftTokens)
    {
        int[]? emitted = null;
        int startOffset = 0;

        int anchorLen = Math.Min(4, contextWindow.Length);
        if (anchorLen > 0)
        {
            string anchorText = _targetTokenizer.Decode(contextWindow[^anchorLen..]);
            if (!string.IsNullOrEmpty(anchorText))
            {
                int[] anchorIds = _targetTokenizer.Encode(anchorText);
                int[] combinedIds = _targetTokenizer.Encode(anchorText + draftText);
                int lcp = 0;
                int maxCmp = Math.Min(anchorIds.Length, combinedIds.Length);
                while (lcp < maxCmp && anchorIds[lcp] == combinedIds[lcp])
                {
                    lcp++;
                }

                if (lcp == anchorIds.Length && combinedIds.Length > lcp)
                {
                    emitted = combinedIds;
                    startOffset = lcp;
                }
            }
        }

        if (emitted == null)
        {
            emitted = _targetTokenizer.Encode(draftText);
            startOffset = 0;
        }

        int vocabSize = _targetTokenizer.VocabSize;
        int written = 0;
        int limit = Math.Min(maxDraftTokens, draftTokens.Length);
        for (int i = startOffset; i < emitted.Length && written < limit; i++)
        {
            int id = emitted[i];
            if ((uint)id < (uint)vocabSize)
            {
                draftTokens[written++] = id;
            }
        }

        return written;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_ownsClient)
            _client.Dispose();
    }
}
