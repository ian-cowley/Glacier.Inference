namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Supported reasoning effort modes across OpenAI-compatible (<c>reasoning_effort</c>) and Strix/Serve APIs.
/// </summary>
public enum ReasoningEffortMode
{
    Unspecified = 0,
    Off = 1,
    Low = 2,
    Medium = 3,
    High = 4,
    Draft = 5
}

/// <summary>
/// Controls automatic and explicit reasoning (&lt;think&gt;) token budgets so models
/// cannot exhaust MaxTokens inside thinking tags before emitting a final answer.
/// </summary>
public static class ReasoningBudgetPolicy
{
    /// <summary>
    /// Sentinel value in <see cref="Glacier.Inference.Sampling.SamplingOptions.MaxReasoningTokens"/>
    /// indicating automatic scaling from <c>MaxTokens</c>.
    /// </summary>
    public const int AutoBudgetSentinel = -1;

    /// <summary>
    /// Canonical Verified Chain-of-Draft system directive shared across Glacier.Engine, Glacier.Inference, and Glacier.Serve.
    /// </summary>
    public const string VerifiedDraftSystemDirective =
        "During internal reasoning, use ultra-concise symbolic steps or terse bullet points (<=8 words per step), " +
        "end reasoning with a 1-line check of the exact requirement and arithmetic, and keep prose minimal.";

    /// <summary>
    /// Parses <c>reasoning_effort</c> (<c>off</c>, <c>low</c>, <c>medium</c>, <c>high</c>, <c>draft</c>/<c>concise</c>/<c>cod</c>/<c>fast</c>).
    /// Null/whitespace parses as <see cref="ReasoningEffortMode.Unspecified"/> and returns <c>true</c>.
    /// </summary>
    public static bool TryParseReasoningEffort(string? raw, out ReasoningEffortMode mode)
    {
        if (string.IsNullOrWhiteSpace(raw))
        {
            mode = ReasoningEffortMode.Unspecified;
            return true;
        }

        switch (raw.Trim().ToLowerInvariant())
        {
            case "off":
            case "none":
                mode = ReasoningEffortMode.Off;
                return true;
            case "low":
                mode = ReasoningEffortMode.Low;
                return true;
            case "medium":
                mode = ReasoningEffortMode.Medium;
                return true;
            case "high":
                mode = ReasoningEffortMode.High;
                return true;
            case "draft":
            case "concise":
            case "cod":
            case "fast":
                mode = ReasoningEffortMode.Draft;
                return true;
            default:
                mode = ReasoningEffortMode.Unspecified;
                return false;
        }
    }

    /// <summary>
    /// Resolves effective <c>enable_thinking</c> toggle from an explicit boolean override and parsed <paramref name="effortMode"/>.
    /// Explicit <paramref name="explicitEnableThinking"/> wins when supplied.
    /// </summary>
    public static bool? ResolveEffectiveEnableThinking(bool? explicitEnableThinking, ReasoningEffortMode effortMode)
    {
        if (explicitEnableThinking.HasValue)
        {
            return explicitEnableThinking.Value;
        }

        return effortMode switch
        {
            ReasoningEffortMode.Off => false,
            ReasoningEffortMode.Low or ReasoningEffortMode.Medium or ReasoningEffortMode.High or ReasoningEffortMode.Draft => true,
            _ => null
        };
    }

    /// <summary>
    /// Injects <see cref="VerifiedDraftSystemDirective"/> into chat messages when <paramref name="mode"/> is <see cref="ReasoningEffortMode.Draft"/>.
    /// Idempotent if the directive is already present; appends to the first system/developer message or prepends a new system message.
    /// </summary>
    public static List<(string Role, string Content)> ApplyReasoningEffortToMessages(
        IReadOnlyList<(string Role, string Content)> messages,
        ReasoningEffortMode mode)
    {
        ArgumentNullException.ThrowIfNull(messages);

        var result = new List<(string Role, string Content)>(messages.Count + 1);
        for (int i = 0; i < messages.Count; i++)
        {
            result.Add(messages[i]);
        }

        if (mode != ReasoningEffortMode.Draft)
        {
            return result;
        }

        int firstSystemIdx = -1;
        for (int i = 0; i < result.Count; i++)
        {
            string role = result[i].Role?.Trim() ?? string.Empty;
            if (role.Equals("system", StringComparison.OrdinalIgnoreCase) ||
                role.Equals("developer", StringComparison.OrdinalIgnoreCase))
            {
                if (firstSystemIdx < 0)
                {
                    firstSystemIdx = i;
                }
                if (result[i].Content?.Contains(VerifiedDraftSystemDirective, StringComparison.Ordinal) == true)
                {
                    return result;
                }
            }
        }

        if (firstSystemIdx >= 0)
        {
            string existing = result[firstSystemIdx].Content ?? string.Empty;
            string updated = string.IsNullOrWhiteSpace(existing)
                ? VerifiedDraftSystemDirective
                : $"{existing.TrimEnd()}\n\n{VerifiedDraftSystemDirective}";
            result[firstSystemIdx] = (result[firstSystemIdx].Role, updated);
        }
        else
        {
            result.Insert(0, ("system", VerifiedDraftSystemDirective));
        }

        return result;
    }

    /// <summary>
    /// Computes the automatic reasoning token budget for a given generation <paramref name="maxTokens"/> limit.
    /// Reserves closing-tag and final-answer headroom.
    /// </summary>
    public static int ComputeAutoMaxReasoningTokens(int maxTokens)
    {
        if (maxTokens <= 1)
        {
            return 0;
        }

        int minAnswerReserve = maxTokens > 256
            ? Math.Min(256, maxTokens / 4)
            : Math.Max(1, maxTokens / 3);
        int targetShare = Math.Max(1, (int)(maxTokens * 0.65));
        return Math.Max(1, Math.Min(targetShare, maxTokens - minAnswerReserve));
    }

    /// <summary>
    /// Resolves a configured reasoning budget value against <paramref name="maxTokens"/>.
    /// Negative values activate automatic sizing; zero disables capping; positive values cap directly.
    /// </summary>
    public static int ResolveBudget(int configuredBudget, int maxTokens)
    {
        if (configuredBudget < 0)
        {
            return ComputeAutoMaxReasoningTokens(maxTokens);
        }

        return configuredBudget;
    }

    /// <summary>
    /// Parses a CLI or API reasoning budget string (<c>auto</c>, <c>off</c>, <c>0</c>, or positive integer).
    /// Returns <see cref="AutoBudgetSentinel"/> for <c>auto</c>, <c>0</c> for <c>off</c>/<c>0</c>, or the integer cap.
    /// </summary>
    public static bool TryParseSetting(string? raw, out int setting)
    {
        if (string.IsNullOrWhiteSpace(raw) || raw.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            setting = AutoBudgetSentinel;
            return true;
        }

        if (raw.Equals("off", StringComparison.OrdinalIgnoreCase) ||
            raw.Equals("none", StringComparison.OrdinalIgnoreCase) ||
            raw.Equals("unlimited", StringComparison.OrdinalIgnoreCase))
        {
            setting = 0;
            return true;
        }

        if (int.TryParse(raw.Trim(), out int parsed) && parsed >= 0)
        {
            setting = parsed;
            return true;
        }

        setting = 0;
        return false;
    }

    /// <summary>
    /// Builds the token sequence for <c>\n&lt;/think&gt;\n\n</c>, guaranteeing the closing special token
    /// ID is included verbatim when present in the model vocabulary.
    /// </summary>
    public static int[] BuildEndThinkTokens(BpeTokenizer tokenizer, int endThinkId, bool isGemmaChannel = false)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);

        if (isGemmaChannel)
        {
            return tokenizer.Encode("\n<channel|>");
        }

        if (endThinkId >= 0)
        {
            int[] prefix = tokenizer.Encode("\n");
            int[] suffix = tokenizer.Encode("\n\n");
            int[] tokens = new int[prefix.Length + 1 + suffix.Length];
            prefix.CopyTo(tokens, 0);
            tokens[prefix.Length] = endThinkId;
            suffix.CopyTo(tokens, prefix.Length + 1);
            return tokens;
        }

        return tokenizer.Encode("\n</think>\n\n");
    }
}

/// <summary>
/// Tracks per-generation <c>&lt;think&gt;</c> state transitions and detects when the reasoning budget is reached.
/// Supports both single special-token IDs (e.g., Qwen3) and multi-token BPE tags (e.g., Qwen2.5).
/// </summary>
public struct ReasoningBudgetTracker
{
    private const string OpenTag = "<think>";
    private const string CloseTag = "</think>";
    private const string GemmaOpenTag = "<|channel>thought";
    private const string GemmaCloseTag = "<channel|>";

    private int _scannedTextLen;
    private int _minTagSearchPos;

    public int ThinkId { get; }
    public int EndThinkId { get; }
    public bool IsGemmaChannel { get; }
    public int MaxReasoningTokens { get; }
    public bool InThink { get; private set; }
    public int ReasoningTokens { get; private set; }
    public bool ForcedThinkClose { get; private set; }

    public ReasoningBudgetTracker(
        int thinkId,
        int endThinkId,
        int maxReasoningTokens,
        ReadOnlySpan<int> promptTokens,
        string? promptText = null,
        bool isGemmaChannel = false)
    {
        ThinkId = thinkId;
        EndThinkId = endThinkId;
        IsGemmaChannel = isGemmaChannel;
        MaxReasoningTokens = maxReasoningTokens;
        InThink = false;
        ReasoningTokens = 0;
        ForcedThinkClose = false;
        _scannedTextLen = 0;
        _minTagSearchPos = 0;

        if (!isGemmaChannel && thinkId >= 0 && endThinkId >= 0)
        {
            for (int i = 0; i < promptTokens.Length; i++)
            {
                int pt = promptTokens[i];
                if (pt == thinkId)
                {
                    InThink = true;
                }
                else if (pt == endThinkId)
                {
                    InThink = false;
                }
            }
        }
        else if (!string.IsNullOrEmpty(promptText))
        {
            string open = isGemmaChannel ? GemmaOpenTag : OpenTag;
            string close = isGemmaChannel ? GemmaCloseTag : CloseTag;
            int lastOpen = promptText.LastIndexOf(open, StringComparison.Ordinal);
            int lastClose = promptText.LastIndexOf(close, StringComparison.Ordinal);
            if (lastOpen >= 0 && lastOpen > lastClose)
            {
                InThink = true;
            }
        }
    }

    public void MarkForcedClose()
    {
        ForcedThinkClose = true;
        InThink = false;
    }

    /// <summary>
    /// Observes a sampled token ID (for models with dedicated single-token think delimiters)
    /// and returns <c>true</c> if the caller should now force-inject <c>\n&lt;/think&gt;\n\n</c>.
    /// </summary>
    public bool ObserveTokenAndShouldForceClose(int tokenId)
    {
        if (MaxReasoningTokens <= 0 || ForcedThinkClose)
        {
            return false;
        }

        if (ThinkId >= 0 && tokenId == ThinkId)
        {
            InThink = true;
            ReasoningTokens = 0;
            return false;
        }

        if (EndThinkId >= 0 && tokenId == EndThinkId)
        {
            InThink = false;
            return false;
        }

        return IncrementReasoningAndCheckLimit();
    }

    /// <summary>
    /// Observes the decoded generation buffer for models where <c>&lt;think&gt;</c> or <c>&lt;/think&gt;</c>
    /// splits into multiple BPE tokens, returning <c>true</c> if the caller should force-inject <c>\n&lt;/think&gt;\n\n</c>.
    /// </summary>
    public bool ObserveDecodedTextAndShouldForceClose(System.Text.StringBuilder responseSb)
    {
        ArgumentNullException.ThrowIfNull(responseSb);

        int curLen = responseSb.Length;
        if (MaxReasoningTokens <= 0 || ForcedThinkClose)
        {
            _scannedTextLen = curLen;
            return false;
        }

        string openTag = IsGemmaChannel ? GemmaOpenTag : OpenTag;
        string closeTag = IsGemmaChannel ? GemmaCloseTag : CloseTag;
        int minTagLen = Math.Min(openTag.Length, closeTag.Length);
        int maxTagLen = Math.Max(openTag.Length, closeTag.Length);
        int scanStart = Math.Max(_minTagSearchPos, _scannedTextLen - (maxTagLen - 1));
        int windowLen = curLen - scanStart;
        bool sawTag = false;

        if (windowLen >= minTagLen)
        {
            Span<char> stackBuf = windowLen <= 256 ? stackalloc char[windowLen] : default;
            char[]? rented = windowLen > 256 ? new char[windowLen] : null;
            Span<char> window = rented is null ? stackBuf : rented.AsSpan();
            responseSb.CopyTo(scanStart, window, windowLen);

            int cursor = 0;
            while (cursor <= window.Length - minTagLen)
            {
                ReadOnlySpan<char> rem = window.Slice(cursor);
                int openRel = rem.IndexOf(openTag.AsSpan(), StringComparison.Ordinal);
                int closeRel = rem.IndexOf(closeTag.AsSpan(), StringComparison.Ordinal);

                if (openRel < 0 && closeRel < 0)
                {
                    break;
                }

                sawTag = true;
                if (openRel >= 0 && (closeRel < 0 || openRel < closeRel))
                {
                    InThink = true;
                    ReasoningTokens = 0;
                    cursor += openRel + openTag.Length;
                }
                else
                {
                    InThink = false;
                    cursor += closeRel + closeTag.Length;
                }

                _minTagSearchPos = scanStart + cursor;
            }
        }

        _scannedTextLen = curLen;
        if (sawTag)
        {
            return false;
        }

        return IncrementReasoningAndCheckLimit();
    }

    private bool IncrementReasoningAndCheckLimit()
    {
        if (!InThink)
        {
            return false;
        }

        ReasoningTokens++;
        if (ReasoningTokens >= MaxReasoningTokens)
        {
            ForcedThinkClose = true;
            InThink = false;
            return true;
        }

        return false;
    }
}
