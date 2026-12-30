// <copyright file="IGrammarConstraint.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Grammar;

using System;

/// <summary>
/// Supported grammar constraint input dialects.
/// </summary>
public enum GrammarKind
{
    JsonSchema = 0,
    Regex = 1,
    Cfg = 2,
    ToolCall = 3
}

/// <summary>
/// Machine-readable error codes for fail-fast grammar compilation diagnostics (HTTP 400 <c>invalid_request_error</c>).
/// </summary>
public enum GrammarCompileErrorCode
{
    None = 0,
    InvalidArgument = 1,
    UnsupportedKeyword = 2,
    RecursionDepthExceeded = 3,
    CompileTimeoutExceeded = 4,
    SyntaxError = 5
}

/// <summary>
/// Exception raised when a JSON Schema, tool-call contract, regex, or CFG cannot be compiled
/// (e.g., unsupported schema keyword, recursion depth &gt; 16, or compile timeout &gt; 250 ms).
/// Inherits from <see cref="ArgumentException"/> so HTTP serving endpoints map it cleanly to HTTP 400.
/// </summary>
public sealed class GrammarCompilationException : ArgumentException
{
    public GrammarCompileErrorCode ErrorCode { get; }
    public int HttpStatusCode => 400;
    public string ApiErrorType => "invalid_request_error";

    public GrammarCompilationException(GrammarCompileErrorCode errorCode, string message)
        : base(message)
    {
        ErrorCode = errorCode;
    }

    public GrammarCompilationException(GrammarCompileErrorCode errorCode, string message, Exception innerException)
        : base(message, innerException)
    {
        ErrorCode = errorCode;
    }
}

/// <summary>
/// Lightweight 4-byte immutable / Copy-on-Write grammar automaton state handle.
/// Copying or branching a speculative draft path copies only this value-type handle
/// (zero heap allocations per branch) and rolling back to any accepted token <c>M &lt;= K</c> is <c>O(1)</c>.
/// </summary>
public readonly record struct GrammarStateHandle(int Id)
{
    public static readonly GrammarStateHandle Invalid = new(-1);
    public bool IsValid => Id >= 0;
}

/// <summary>
/// Compilation options for <see cref="GrammarCompiler"/> and <see cref="GrammarCache"/>.
/// </summary>
public sealed record GrammarCompileOptions
{
    public GrammarKind Kind { get; init; } = GrammarKind.JsonSchema;

    /// <summary>
    /// When true (OpenAI <c>strict: true</c>), objects without an explicit <c>additionalProperties</c>
    /// keyword default to <c>additionalProperties: false</c>.
    /// </summary>
    public bool Strict { get; init; } = true;

    /// <summary>
    /// Maximum nesting/recursion depth allowed while compiling JSON Schemas or CFGs (default: 16).
    /// </summary>
    public int MaxRecursionDepth { get; init; } = 16;

    /// <summary>
    /// Hard wall-clock compilation budget in milliseconds (default: 250 ms).
    /// Pathological or deeply recursive schemas fail fast with <see cref="GrammarCompileErrorCode.CompileTimeoutExceeded"/>.
    /// </summary>
    public int CompileTimeoutMs { get; init; } = 250;

    /// <summary>
    /// When true, the grammar remains dormant (all-ones bitmask) while generating inside
    /// <c>&lt;think&gt;...&lt;/think&gt;</c> (or Gemma <c>&lt;|channel&gt;thought...&lt;channel|&gt;</c>)
    /// and arms immediately on the exact token after <c>&lt;/think&gt;</c> (or <see cref="ArmAfterTag"/>).
    /// </summary>
    public bool EnableThinkDormancyGate { get; init; } = true;

    /// <summary>
    /// Optional single-token ID for <c>&lt;think&gt;</c> (-1 to auto-detect or match multi-token UTF-8 text).
    /// </summary>
    public int ThinkStartTokenId { get; init; } = -1;

    /// <summary>
    /// Optional single-token ID for <c>&lt;/think&gt;</c> (-1 to auto-detect or match multi-token UTF-8 text).
    /// </summary>
    public int ThinkEndTokenId { get; init; } = -1;

    /// <summary>
    /// True if the formatted prompt already opened a reasoning block (e.g. prompt ended with <c>&lt;think&gt;\n</c>),
    /// so generation begins dormant inside reasoning until <c>&lt;/think&gt;</c> is emitted.
    /// </summary>
    public bool PromptStartsInThink { get; init; }

    /// <summary>
    /// True when using Gemma 4 channel reasoning delimiters (<c>&lt;|channel&gt;thought</c> ... <c>&lt;channel|&gt;</c>).
    /// </summary>
    public bool IsGemmaChannel { get; init; }

    /// <summary>
    /// Optional opening tag (e.g. <c>&lt;tool_call&gt;</c>) that arms the grammar once emitted.
    /// </summary>
    public string? ArmAfterTag { get; init; }

    /// <summary>
    /// When true, probes for optional native <c>libllguidance</c> sidecar before falling back
    /// to the clean-room zero-dependency FSM/PDA backend.
    /// </summary>
    public bool PreferNativeLlguidance { get; init; } = true;

    /// <summary>
    /// Optional explicit filesystem path to <c>llguidance.dll</c> / <c>libllguidance.so</c> / <c>libllguidance.dylib</c>.
    /// </summary>
    public string? NativeLlguidancePath { get; init; }
}

/// <summary>
/// Telemetry snapshot for <see cref="GrammarCache"/>.
/// </summary>
public readonly record struct GrammarCacheStats(int Entries, int Capacity, long Hits, long Misses);

/// <summary>
/// Minimal unified grammar decoding ABI shared between <c>Glacier.Inference</c> and <c>Glacier.Serve</c>,
/// mirroring <c>strix_grammar_t</c> in <c>Glacier.Engine</c>.
/// All state transitions are pure/Copy-on-Write over <see cref="GrammarStateHandle"/> so parallel
/// speculative draft tree branches and <c>O(1)</c> rollback never mutate prior state handles.
/// </summary>
public interface IGrammarConstraint : IDisposable
{
    /// <summary>Identifier of the active backend (<c>"llguidance"</c> or <c>"cleanroom-pda"</c>).</summary>
    string BackendName { get; }

    /// <summary>Vocabulary size the token bitmasks were compiled against.</summary>
    int VocabSize { get; }

    /// <summary>Number of packed 32-bit words per bitmask: <c>(VocabSize + 31) / 32</c>.</summary>
    int MaskWordCount { get; }

    /// <summary>Initial immutable state handle at token position 0 of generation.</summary>
    GrammarStateHandle InitialState { get; }

    /// <summary>True when <paramref name="state"/> is dormant (e.g. inside <c>&lt;think&gt;...&lt;/think&gt;</c>).</summary>
    bool IsDormant(GrammarStateHandle state);

    /// <summary>True when <paramref name="state"/> is in a valid accepting state (EOS/stop token allowed).</summary>
    bool IsAccepting(GrammarStateHandle state);

    /// <summary>
    /// Writes the packed <c>uint[(VocabSize + 31) / 32]</c> allowed-token bitmask for <paramref name="state"/>.
    /// Bit <c>(id &amp; 31)</c> of word <c>(id &gt;&gt; 5)</c> is 1 iff token <c>id</c> is legal.
    /// </summary>
    void FillNextTokenMask(GrammarStateHandle state, Span<uint> bitmaskWords);

    /// <summary>
    /// Returns a zero-copy read-only view of the precomputed packed bitmask for <paramref name="state"/>.
    /// </summary>
    ReadOnlySpan<uint> GetPrecomputedMaskSpan(GrammarStateHandle state);

    /// <summary>
    /// Pure Copy-on-Write transition from <paramref name="state"/> on <paramref name="tokenId"/>.
    /// Never mutates <paramref name="state"/>; returns <c>true</c> and outputs <paramref name="nextState"/>
    /// if the transition is legal.
    /// </summary>
    bool TryAdvance(GrammarStateHandle state, int tokenId, out GrammarStateHandle nextState);

    /// <summary>
    /// O(1) membership test for a single <paramref name="tokenId"/> at <paramref name="state"/>.
    /// </summary>
    bool IsTokenAllowed(GrammarStateHandle state, int tokenId);
}

/// <summary>
/// Built-in compact CFG presets for Pillar 25 (FlashCUA RIL GUI actions and unified-diff headers).
/// </summary>
public static class GrammarPresets
{
    /// <summary>
    /// Compact CFG for FlashCUA RIL GUI actions (e.g. <c>«click!511,413»</c>, <c>«type!hello»</c>,
    /// <c>«scroll!down,3»</c>, <c>«drag!10,20,300,400»</c>, <c>«key!Enter»</c>, <c>«wait!500»</c>, <c>«done»</c>).
    /// </summary>
    public const string FlashCuaRilCfg = """
        root ::= action
        action ::= "«" (click | double_click | right_click | move | drag | type | key | hotkey | scroll | wait | done) "»"
        coord ::= /[0-9]{1,4}/
        click ::= "click!" coord "," coord
        double_click ::= "double_click!" coord "," coord
        right_click ::= "right_click!" coord "," coord
        move ::= "move!" coord "," coord
        drag ::= "drag!" coord "," coord "," coord "," coord
        type ::= "type!" /[^«»\x00-\x1F]+/
        key ::= "key!" /[A-Za-z0-9_+\-]+/
        hotkey ::= "hotkey!" /[A-Za-z0-9_+\-]+(,[A-Za-z0-9_+\-]+)*/
        scroll ::= "scroll!" ("up" | "down" | "left" | "right") "," /[0-9]{1,4}/
        wait ::= "wait!" /[0-9]{1,5}/
        done ::= "done"
        """;

    /// <summary>
    /// Compact CFG for standard unified-diff file headers (<c>--- a/path\n+++ b/path\n@@ -l,c +l,c @@\n</c>).
    /// </summary>
    public const string UnifiedDiffHeaderCfg = """
        root ::= "--- " path "\n+++ " path "\n@@ -" num "," num " +" num "," num " @@\n"
        path ::= /[A-Za-z0-9_./\-]+/
        num ::= /[0-9]{1,6}/
        """;
}
