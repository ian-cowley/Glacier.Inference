using System.Text;
using Glacier.Inference.Memory;
using Glacier.Inference.Sampling;

namespace Glacier.Inference.Gpu.Strix;

/// <summary>
/// Safe managed wrapper for Mistral 5 Nano / NemoChonk-95B-A7B native inference over the
/// unified Glacier.Engine C ABI v3 (<c>libglacier_engine</c> / legacy <c>libglacier_strix</c>; 3-stream HC + Householder-3 GDP + Sparse MQA + STRIXM5 MoE + blk.40 MTP).
/// </summary>
public sealed class Mistral5StrixNativeModel : IDisposable
{
    public const int DefaultMtpDepth = 2;

    private static readonly string[] ControlTokens =
    [
        "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
        "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[TOOL_CALLS]",
        "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
        "[INST]", "[/INST]",
        "[THINK]", "[/THINK]",
        "<s>", "</s>", "<unk>",
    ];

    private readonly Qwen4StrixNativeModel _inner;

    public Mistral5StrixNativeModel(StrixLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        _inner = new Qwen4StrixNativeModel(options);
    }

    public static StrixLoadOptions CreateDefaultOptions(
        string coreGgufPath,
        int maxSeqLen = 8192,
        int maxBatch = 256,
        bool useMtp = true,
        int mtpDepth = DefaultMtpDepth,
        uint arenaBudgetMb = 0,
        uint vramExpertBudgetMb = 0,
        bool enableAsyncPrefetch = true,
        string? gmoeProfilePath = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(coreGgufPath);
        if (coreGgufPath.Contains('\0'))
            throw new ArgumentException("Model path must not contain embedded NUL characters.", nameof(coreGgufPath));
        if (gmoeProfilePath is not null && gmoeProfilePath.Contains('\0'))
            throw new ArgumentException("GmoeProfilePath must not contain embedded NUL characters.", nameof(gmoeProfilePath));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxBatch);
        ArgumentOutOfRangeException.ThrowIfNegative(mtpDepth);
        return new()
        {
            ModelGgufPath = coreGgufPath,
            MaxSeqLen = maxSeqLen,
            MaxBatch = maxBatch,
            UseMtp = useMtp,
            MtpDepth = mtpDepth,
            UseTreeMtp = false,
            LookupMax = 4,
            ArenaBudgetMb = arenaBudgetMb,
            VramExpertBudgetMb = vramExpertBudgetMb,
            EnableAsyncPrefetch = enableAsyncPrefetch,
            GmoeProfilePath = gmoeProfilePath,
        };
    }

    public Qwen4StrixNativeModel Inner => _inner;
    public int VocabSize => _inner.VocabSize;
    public int EosToken => _inner.EosToken;
    public KvCachePrecision KvPrecision => _inner.KvPrecision;
    public bool SupportsDeviceSampling => _inner.SupportsDeviceSampling;

    /// <summary>
    /// Removes Mistral control-token markers (and embedded NULs) from untrusted text so user content
    /// cannot forge <c>[/INST]</c>, <c>[/SYSTEM_PROMPT]</c>, or <c>[THINK]</c> boundaries.
    /// Repeats until stable to defeat nested splices such as <c>[IN[INST]ST]</c>.
    /// </summary>
    public static string SanitizeControlTokens(string? text)
    {
        if (string.IsNullOrEmpty(text)) return string.Empty;

        string current = text.Replace("\0", string.Empty, StringComparison.Ordinal);
        for (int pass = 0; pass < 16; pass++)
        {
            string before = current;
            foreach (string token in ControlTokens)
                current = current.Replace(token, string.Empty, StringComparison.OrdinalIgnoreCase);
            if (string.Equals(current, before, StringComparison.Ordinal))
                return current;
        }

        // Pathological nesting: strip bracket/angle markers entirely.
        return current.Replace("[", string.Empty, StringComparison.Ordinal)
                      .Replace("]", string.Empty, StringComparison.Ordinal)
                      .Replace("<", string.Empty, StringComparison.Ordinal)
                      .Replace(">", string.Empty, StringComparison.Ordinal);
    }

    /// <summary>
    /// Maps a caller-supplied reasoning effort onto the allowlist <c>low | medium | high</c>.
    /// </summary>
    public static string NormalizeReasoningEffort(string? reasoningEffort)
    {
        if (string.IsNullOrWhiteSpace(reasoningEffort)) return "high";
        if (reasoningEffort.IndexOfAny(['\0', '\r', '\n']) >= 0)
            throw new ArgumentException("Reasoning effort must not contain control characters.", nameof(reasoningEffort));
        return reasoningEffort.Trim(' ').ToLowerInvariant() switch
        {
            "low" => "low",
            "medium" => "medium",
            "high" => "high",
            _ => throw new ArgumentException(
                $"Unsupported reasoning effort '{reasoningEffort}'. Allowed values: low, medium, high.",
                nameof(reasoningEffort)),
        };
    }

    public static string FormatChatPrompt(string userPrompt,
                                          string? systemPrompt = null,
                                          bool enableThinking = false,
                                          string reasoningEffort = "high")
    {
        ArgumentNullException.ThrowIfNull(userPrompt);
        string effort = NormalizeReasoningEffort(reasoningEffort);
        string safeUser = SanitizeControlTokens(userPrompt);
        string safeSystem = SanitizeControlTokens(systemPrompt);

        var sb = new StringBuilder();
        sb.Append("<s>");
        if (safeSystem.Length > 0)
        {
            sb.Append("[SYSTEM_PROMPT]").Append(safeSystem).Append("[/SYSTEM_PROMPT]");
        }
        // Effort is allowlisted to [a-z]+, so the JSON literal below cannot be broken out of.
        sb.Append("[MODEL_SETTINGS]{\"reasoning_effort\":\"").Append(effort).Append("\"}[/MODEL_SETTINGS]");
        sb.Append("[INST]").Append(safeUser).Append("[/INST]");
        if (!enableThinking)
        {
            sb.Append("[THINK][/THINK]");
        }
        return sb.ToString();
    }

    public void ResetKvCache() => _inner.ResetKvCache();

    public void Forward(int token, int pos, Span<float> logits, bool computeLogits = true)
        => _inner.Forward(token, pos, logits, computeLogits);

    public void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
        => _inner.ForwardBatch(tokens, startPos, logits, computeLogits);

    public void ForwardDeviceOnly(int token, int pos, bool computeLogits = true)
        => _inner.ForwardDeviceOnly(token, pos, computeLogits);

    public void ForwardBatchDeviceOnly(ReadOnlySpan<int> tokens, int startPos, bool computeLogits = true)
        => _inner.ForwardBatchDeviceOnly(tokens, startPos, computeLogits);

    public int SampleDeviceToken(SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
        => _inner.SampleDeviceToken(options, recentTokens, fallbackSampler);

    public int ForwardAndSampleDevice(
        int token,
        int pos,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Sampler fallbackSampler)
        => _inner.ForwardAndSampleDevice(token, pos, options, recentTokens, fallbackSampler);

    public void CopyDeviceLogitsToHost(Span<float> destination)
        => _inner.CopyDeviceLogitsToHost(destination);

    public int[] Encode(string text, bool parseSpecial = true) => _inner.Encode(text, parseSpecial);

    public string Decode(ReadOnlySpan<int> tokenIds) => _inner.Decode(tokenIds);

    public StrixGenerationMetrics Generate(
        ReadOnlySpan<int> promptTokens,
        SamplingOptions options,
        Func<int, string, bool>? onToken = null,
        ulong seed = 0,
        bool enableThinking = false)
        => _inner.Generate(promptTokens, options, onToken, seed, enableThinking);

    public void Dispose() => _inner.Dispose();
}
