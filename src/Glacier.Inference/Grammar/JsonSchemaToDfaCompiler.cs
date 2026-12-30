// <copyright file="JsonSchemaToDfaCompiler.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Grammar;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Text.Json;

/// <summary>
/// Compiles JSON Schema (<c>strict: true</c>, objects, arrays, enums, <c>const</c>, <c>anyOf</c>/<c>oneOf</c>,
/// integer/number/string bounds, exact UTF-8 &amp; control-byte-safe JSON strings) and OpenAI/Anthropic
/// tool-call envelopes directly into exact byte-level <see cref="ByteDfa"/> instances.
/// Enforces recursion-depth caps (default 16), compile timeouts (default 250 ms), and explicit
/// rejection of unsupported schema keywords with <see cref="GrammarCompileErrorCode.UnsupportedKeyword"/>.
/// </summary>
internal static class JsonSchemaToDfaCompiler
{
    private const int MaxStringLengthUnroll = 64;
    private const int MaxArrayItemsUnroll = 32;

    // Keywords explicitly rejected rather than silently ignored (Pillar 25 Workstream 3).
    private static readonly HashSet<string> UnsupportedKeywords = new(StringComparer.Ordinal)
    {
        "$ref",
        "$defs",
        "definitions",
        "$dynamicRef",
        "$dynamicAnchor",
        "$recursiveRef",
        "$recursiveAnchor",
        "patternProperties",
        "dependentSchemas",
        "dependentRequired",
        "dependencies",
        "not",
        "if",
        "then",
        "else",
        "uniqueItems",
        "multipleOf",
        "propertyNames",
        "contains",
        "minContains",
        "maxContains",
        "prefixItems",
        "unevaluatedProperties",
        "unevaluatedItems",
        "allOf",
        "contentEncoding",
        "contentMediaType"
    };

    private static readonly HashSet<string> SupportedKeywords = new(StringComparer.Ordinal)
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "enum",
        "const",
        "anyOf",
        "oneOf",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        // Benign JSON Schema metadata annotations
        "$schema",
        "$id",
        "$comment",
        "title",
        "description",
        "default",
        "examples",
        "readOnly",
        "writeOnly",
        "deprecated"
    };

    public static ByteDfa CompileSchema(string schemaJson, GrammarCompileOptions options)
    {
        if (string.IsNullOrWhiteSpace(schemaJson))
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.InvalidArgument,
                "JSON Schema specification must not be empty.");
        }

        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(schemaJson);
        }
        catch (JsonException ex)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"Invalid JSON Schema syntax: {ex.Message}",
                ex);
        }

        using (doc)
        {
            var nfa = new ByteNfaBuilder(options.CompileTimeoutMs);
            var wsLead = nfa.EmitJsonWhitespace();
            var body = EmitSchemaElement(doc.RootElement, nfa, options, depth: 0);
            var wsTrail = nfa.EmitJsonWhitespace();
            var full = nfa.EmitConcat(nfa.EmitConcat(wsLead, body), wsTrail);
            return nfa.CompileToDfa(full.Start, full.End);
        }
    }

    /// <summary>
    /// Compiles an OpenAI or Anthropic tool-call envelope constraint directly into a <see cref="ByteDfa"/>.
    /// Accepts a JSON descriptor:
    /// <c>{ "tools": [...], "tool_choice": ..., "envelope": "qwen_xml" | "raw_json" }</c>
    /// or a raw tools JSON array.
    /// </summary>
    public static ByteDfa CompileToolCallContract(string toolContractJson, GrammarCompileOptions options)
    {
        if (string.IsNullOrWhiteSpace(toolContractJson))
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.InvalidArgument,
                "Tool-call contract JSON must not be empty.");
        }

        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(toolContractJson);
        }
        catch (JsonException ex)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"Invalid tool-call contract JSON: {ex.Message}",
                ex);
        }

        using (doc)
        {
            JsonElement root = doc.RootElement;
            JsonElement toolsEl;
            string? forcedToolName = null;
            string envelope = "qwen_xml";

            if (root.ValueKind == JsonValueKind.Array)
            {
                toolsEl = root;
            }
            else if (root.ValueKind == JsonValueKind.Object)
            {
                if (!root.TryGetProperty("tools", out toolsEl) || toolsEl.ValueKind != JsonValueKind.Array)
                {
                    throw new GrammarCompilationException(
                        GrammarCompileErrorCode.InvalidArgument,
                        "Tool-call contract object must contain a 'tools' array.");
                }

                if (root.TryGetProperty("envelope", out JsonElement envEl) && envEl.ValueKind == JsonValueKind.String)
                {
                    envelope = envEl.GetString() ?? "qwen_xml";
                }

                if (root.TryGetProperty("tool_choice", out JsonElement tcEl))
                {
                    forcedToolName = ExtractForcedToolName(tcEl);
                }
            }
            else
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.InvalidArgument,
                    "Tool-call contract must be a JSON object or tools array.");
            }

            var toolSchemas = new List<(string Name, JsonElement? ParamsSchema, bool Strict)>();
            foreach (JsonElement item in toolsEl.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.Object) continue;

                // OpenAI shape: { type: "function", function: { name, parameters, strict } }
                if (item.TryGetProperty("function", out JsonElement fnEl) && fnEl.ValueKind == JsonValueKind.Object)
                {
                    string name = fnEl.TryGetProperty("name", out JsonElement nEl) && nEl.ValueKind == JsonValueKind.String
                        ? (nEl.GetString() ?? string.Empty)
                        : string.Empty;
                    if (name.Length == 0) continue;
                    JsonElement? pSchema = fnEl.TryGetProperty("parameters", out JsonElement pEl) ? pEl : null;
                    bool strict = options.Strict || (fnEl.TryGetProperty("strict", out JsonElement sEl) && sEl.ValueKind == JsonValueKind.True);
                    toolSchemas.Add((name, pSchema, strict));
                }
                // Anthropic shape: { name, input_schema }
                else if (item.TryGetProperty("name", out JsonElement anEl) && anEl.ValueKind == JsonValueKind.String)
                {
                    string name = anEl.GetString() ?? string.Empty;
                    if (name.Length == 0) continue;
                    JsonElement? pSchema = item.TryGetProperty("input_schema", out JsonElement isEl) ? isEl : null;
                    bool strict = options.Strict || (item.TryGetProperty("strict", out JsonElement sEl) && sEl.ValueKind == JsonValueKind.True);
                    toolSchemas.Add((name, pSchema, strict));
                }
            }

            if (toolSchemas.Count == 0)
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.InvalidArgument,
                    "Tool-call contract declared zero valid tools.");
            }

            if (!string.IsNullOrEmpty(forcedToolName))
            {
                toolSchemas.RemoveAll(t => !string.Equals(t.Name, forcedToolName, StringComparison.Ordinal));
                if (toolSchemas.Count == 0)
                {
                    throw new GrammarCompilationException(
                        GrammarCompileErrorCode.InvalidArgument,
                        $"Forced tool_choice '{forcedToolName}' was not found in declared tools.");
                }
            }

            var nfa = new ByteNfaBuilder(options.CompileTimeoutMs);
            var branches = new List<(int Start, int End)>(toolSchemas.Count);

            for (int i = 0; i < toolSchemas.Count; i++)
            {
                var tool = toolSchemas[i];
                var toolOpts = options with { Strict = tool.Strict };
                var callObj = EmitToolCallJsonObject(tool.Name, tool.ParamsSchema, nfa, toolOpts);

                if (string.Equals(envelope, "raw_json", StringComparison.OrdinalIgnoreCase))
                {
                    var ws0 = nfa.EmitJsonWhitespace();
                    var ws1 = nfa.EmitJsonWhitespace();
                    branches.Add(nfa.EmitConcat(nfa.EmitConcat(ws0, callObj), ws1));
                }
                else if (string.Equals(envelope, "qwen_xml_body", StringComparison.OrdinalIgnoreCase))
                {
                    // Body after ArmAfterTag = "<tool_call>": ws {"name": ..., "arguments": ...} ws </tool_call> ws
                    var wsA = nfa.EmitJsonWhitespace();
                    var wsB = nfa.EmitJsonWhitespace();
                    var close = nfa.EmitLiteralUtf8("</tool_call>");
                    var wsC = nfa.EmitJsonWhitespace();
                    var body = nfa.EmitConcat(
                        nfa.EmitConcat(wsA, callObj),
                        nfa.EmitConcat(nfa.EmitConcat(wsB, close), wsC));
                    branches.Add(body);
                }
                else
                {
                    // Default Qwen/Glacier <tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>
                    var open = nfa.EmitLiteralUtf8("<tool_call>");
                    var wsA = nfa.EmitJsonWhitespace();
                    var wsB = nfa.EmitJsonWhitespace();
                    var close = nfa.EmitLiteralUtf8("</tool_call>");
                    var wrapped = nfa.EmitConcat(
                        nfa.EmitConcat(nfa.EmitConcat(open, wsA), callObj),
                        nfa.EmitConcat(wsB, close));
                    branches.Add(wrapped);
                }
            }

            var union = nfa.EmitUnion(branches.ToArray());
            return nfa.CompileToDfa(union.Start, union.End);
        }
    }

    /// <summary>
    /// Validates a JSON Schema for unsupported keywords and recursion-depth caps without needing a vocabulary.
    /// Useful for early HTTP 400 validation in <c>Glacier.Serve</c>.
    /// </summary>
    public static void ValidateSchemaSupport(JsonElement schema, int maxRecursionDepth = 16, int depth = 0)
    {
        if (depth > maxRecursionDepth)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.RecursionDepthExceeded,
                $"JSON Schema nesting depth exceeded maximum allowed cap ({maxRecursionDepth}).");
        }

        if (schema.ValueKind == JsonValueKind.True || schema.ValueKind == JsonValueKind.False)
            return;

        if (schema.ValueKind != JsonValueKind.Object)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"JSON Schema node must be an object or boolean, got {schema.ValueKind}.");
        }

        foreach (JsonProperty prop in schema.EnumerateObject())
        {
            if (UnsupportedKeywords.Contains(prop.Name))
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.UnsupportedKeyword,
                    $"Unsupported JSON Schema keyword '{prop.Name}' is not permitted in strict grammar decoding.");
            }
            if (!SupportedKeywords.Contains(prop.Name))
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.UnsupportedKeyword,
                    $"Unrecognized or unsupported JSON Schema keyword '{prop.Name}'.");
            }
        }

        if (schema.TryGetProperty("properties", out JsonElement propsEl) && propsEl.ValueKind == JsonValueKind.Object)
        {
            foreach (JsonProperty p in propsEl.EnumerateObject())
            {
                ValidateSchemaSupport(p.Value, maxRecursionDepth, depth + 1);
            }
        }

        if (schema.TryGetProperty("additionalProperties", out JsonElement addEl) && addEl.ValueKind == JsonValueKind.Object)
        {
            ValidateSchemaSupport(addEl, maxRecursionDepth, depth + 1);
        }

        if (schema.TryGetProperty("items", out JsonElement itemsEl))
        {
            if (itemsEl.ValueKind == JsonValueKind.Array)
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.UnsupportedKeyword,
                    "Tuple-style 'items' array is not supported in strict grammar decoding.");
            }
            ValidateSchemaSupport(itemsEl, maxRecursionDepth, depth + 1);
        }

        if (schema.TryGetProperty("anyOf", out JsonElement anyOfEl) && anyOfEl.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement sub in anyOfEl.EnumerateArray())
            {
                ValidateSchemaSupport(sub, maxRecursionDepth, depth + 1);
            }
        }

        if (schema.TryGetProperty("oneOf", out JsonElement oneOfEl) && oneOfEl.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement sub in oneOfEl.EnumerateArray())
            {
                ValidateSchemaSupport(sub, maxRecursionDepth, depth + 1);
            }
        }
    }

    private static string? ExtractForcedToolName(JsonElement tcEl)
    {
        if (tcEl.ValueKind != JsonValueKind.Object) return null;

        // OpenAI: { "type": "function", "function": { "name": "foo" } }
        if (tcEl.TryGetProperty("function", out JsonElement fnEl) &&
            fnEl.ValueKind == JsonValueKind.Object &&
            fnEl.TryGetProperty("name", out JsonElement nEl) &&
            nEl.ValueKind == JsonValueKind.String)
        {
            return nEl.GetString();
        }

        // Anthropic: { "type": "tool", "name": "foo" }
        if (tcEl.TryGetProperty("type", out JsonElement typeEl) &&
            typeEl.ValueKind == JsonValueKind.String &&
            string.Equals(typeEl.GetString(), "tool", StringComparison.Ordinal) &&
            tcEl.TryGetProperty("name", out JsonElement anEl) &&
            anEl.ValueKind == JsonValueKind.String)
        {
            return anEl.GetString();
        }

        return null;
    }

    private static (int Start, int End) EmitToolCallJsonObject(
        string toolName,
        JsonElement? paramsSchema,
        ByteNfaBuilder nfa,
        GrammarCompileOptions options)
    {
        var openBrace = nfa.EmitLiteralBytes([(byte)'{']);
        var ws0 = nfa.EmitJsonWhitespace();
        var nameKey = nfa.EmitLiteralUtf8("\"name\"");
        var ws1 = nfa.EmitJsonWhitespace();
        var colon1 = nfa.EmitLiteralBytes([(byte)':']);
        var ws2 = nfa.EmitJsonWhitespace();
        var nameVal = nfa.EmitLiteralUtf8(EncodeJsonStringLiteral(toolName));
        var ws3 = nfa.EmitJsonWhitespace();
        var comma = nfa.EmitLiteralBytes([(byte)',']);
        var ws4 = nfa.EmitJsonWhitespace();
        var argsKey = nfa.EmitLiteralUtf8("\"arguments\"");
        var ws5 = nfa.EmitJsonWhitespace();
        var colon2 = nfa.EmitLiteralBytes([(byte)':']);
        var ws6 = nfa.EmitJsonWhitespace();
        var argsVal = paramsSchema.HasValue
            ? EmitSchemaElement(paramsSchema.Value, nfa, options, depth: 1)
            : EmitGenericJsonObject(nfa, options, depth: 1);
        var ws7 = nfa.EmitJsonWhitespace();
        var closeBrace = nfa.EmitLiteralBytes([(byte)'}']);

        var acc = nfa.EmitConcat(openBrace, ws0);
        acc = nfa.EmitConcat(acc, nameKey);
        acc = nfa.EmitConcat(acc, ws1);
        acc = nfa.EmitConcat(acc, colon1);
        acc = nfa.EmitConcat(acc, ws2);
        acc = nfa.EmitConcat(acc, nameVal);
        acc = nfa.EmitConcat(acc, ws3);
        acc = nfa.EmitConcat(acc, comma);
        acc = nfa.EmitConcat(acc, ws4);
        acc = nfa.EmitConcat(acc, argsKey);
        acc = nfa.EmitConcat(acc, ws5);
        acc = nfa.EmitConcat(acc, colon2);
        acc = nfa.EmitConcat(acc, ws6);
        acc = nfa.EmitConcat(acc, argsVal);
        acc = nfa.EmitConcat(acc, ws7);
        return nfa.EmitConcat(acc, closeBrace);
    }

    private static (int Start, int End) EmitSchemaElement(
        JsonElement schema,
        ByteNfaBuilder nfa,
        GrammarCompileOptions options,
        int depth)
    {
        nfa.CheckTimeout();
        if (depth > options.MaxRecursionDepth)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.RecursionDepthExceeded,
                $"JSON Schema recursion depth exceeded limit ({options.MaxRecursionDepth}).");
        }

        if (schema.ValueKind == JsonValueKind.True)
            return EmitAnyJsonValue(nfa, options, depth);

        if (schema.ValueKind == JsonValueKind.False)
        {
            int dead = nfa.NewState();
            int end = nfa.NewState();
            return (dead, end);
        }

        if (schema.ValueKind != JsonValueKind.Object)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"Expected JSON Schema object or boolean, got {schema.ValueKind}.");
        }

        // Reject unsupported keywords explicitly
        foreach (JsonProperty prop in schema.EnumerateObject())
        {
            if (UnsupportedKeywords.Contains(prop.Name) || !SupportedKeywords.Contains(prop.Name))
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.UnsupportedKeyword,
                    $"Unsupported JSON Schema keyword '{prop.Name}'.");
            }
        }

        // const
        if (schema.TryGetProperty("const", out JsonElement constEl))
        {
            return EmitJsonConstant(constEl, nfa);
        }

        // enum
        if (schema.TryGetProperty("enum", out JsonElement enumEl))
        {
            if (enumEl.ValueKind != JsonValueKind.Array)
                throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "'enum' must be a JSON array.");

            var branches = new List<(int Start, int End)>();
            foreach (JsonElement item in enumEl.EnumerateArray())
            {
                branches.Add(EmitJsonConstant(item, nfa));
            }
            return nfa.EmitUnion(branches.ToArray());
        }

        // anyOf / oneOf
        if (schema.TryGetProperty("anyOf", out JsonElement anyOfEl) || schema.TryGetProperty("oneOf", out anyOfEl))
        {
            if (anyOfEl.ValueKind != JsonValueKind.Array)
                throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "'anyOf'/'oneOf' must be a JSON array.");

            var branches = new List<(int Start, int End)>();
            foreach (JsonElement sub in anyOfEl.EnumerateArray())
            {
                branches.Add(EmitSchemaElement(sub, nfa, options, depth + 1));
            }
            return nfa.EmitUnion(branches.ToArray());
        }

        // type (string or array of strings)
        if (schema.TryGetProperty("type", out JsonElement typeEl))
        {
            if (typeEl.ValueKind == JsonValueKind.String)
            {
                return EmitTypedSchema(typeEl.GetString() ?? string.Empty, schema, nfa, options, depth);
            }
            if (typeEl.ValueKind == JsonValueKind.Array)
            {
                var branches = new List<(int Start, int End)>();
                foreach (JsonElement t in typeEl.EnumerateArray())
                {
                    if (t.ValueKind == JsonValueKind.String)
                    {
                        branches.Add(EmitTypedSchema(t.GetString() ?? string.Empty, schema, nfa, options, depth));
                    }
                }
                return nfa.EmitUnion(branches.ToArray());
            }
            throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "'type' must be a string or array of strings.");
        }

        // Infer object or array if properties/items are present without explicit type
        if (schema.TryGetProperty("properties", out _))
            return EmitObjectSchema(schema, nfa, options, depth);
        if (schema.TryGetProperty("items", out _))
            return EmitArraySchema(schema, nfa, options, depth);

        return EmitAnyJsonValue(nfa, options, depth);
    }

    private static (int Start, int End) EmitTypedSchema(
        string typeName,
        JsonElement schema,
        ByteNfaBuilder nfa,
        GrammarCompileOptions options,
        int depth)
    {
        return typeName switch
        {
            "null" => nfa.EmitLiteralUtf8("null"),
            "boolean" => nfa.EmitUnion([nfa.EmitLiteralUtf8("true"), nfa.EmitLiteralUtf8("false")]),
            "string" => EmitStringSchema(schema, nfa, options),
            "integer" => EmitIntegerSchema(schema, nfa),
            "number" => EmitNumberSchema(schema, nfa),
            "object" => EmitObjectSchema(schema, nfa, options, depth),
            "array" => EmitArraySchema(schema, nfa, options, depth),
            _ => throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"Unsupported JSON Schema type '{typeName}'.")
        };
    }

    private static (int Start, int End) EmitJsonConstant(JsonElement value, ByteNfaBuilder nfa)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.String:
                return nfa.EmitLiteralUtf8(EncodeJsonStringLiteral(value.GetString() ?? string.Empty));
            case JsonValueKind.True:
                return nfa.EmitLiteralUtf8("true");
            case JsonValueKind.False:
                return nfa.EmitLiteralUtf8("false");
            case JsonValueKind.Null:
                return nfa.EmitLiteralUtf8("null");
            case JsonValueKind.Number:
                return nfa.EmitLiteralUtf8(value.GetRawText());
            default:
                return nfa.EmitLiteralUtf8(value.GetRawText());
        }
    }

    private static (int Start, int End) EmitStringSchema(JsonElement schema, ByteNfaBuilder nfa, GrammarCompileOptions options)
    {
        var openQ = nfa.EmitLiteralBytes([(byte)'"']);
        var closeQ = nfa.EmitLiteralBytes([(byte)'"']);

        if (schema.TryGetProperty("pattern", out JsonElement patEl) && patEl.ValueKind == JsonValueKind.String)
        {
            string pattern = patEl.GetString() ?? string.Empty;
            var patFrag = RegexToDfaCompiler.EmitIntoNfa(pattern, nfa, options.MaxRecursionDepth);
            return nfa.EmitConcat(nfa.EmitConcat(openQ, patFrag), closeQ);
        }

        int minLen = 0;
        int? maxLen = null;
        if (schema.TryGetProperty("minLength", out JsonElement minEl) && minEl.TryGetInt32(out int ml))
            minLen = Math.Max(0, ml);
        if (schema.TryGetProperty("maxLength", out JsonElement maxEl) && maxEl.TryGetInt32(out int xl))
            maxLen = Math.Max(0, xl);

        if (maxLen.HasValue && maxLen.Value < minLen)
        {
            int dead = nfa.NewState();
            int end = nfa.NewState();
            return (dead, end);
        }

        if (minLen > MaxStringLengthUnroll || (maxLen.HasValue && maxLen.Value > MaxStringLengthUnroll))
        {
            // Keep bounded-state compilation well within 250ms while preserving valid JSON string characters.
            minLen = Math.Min(minLen, MaxStringLengthUnroll);
            maxLen = maxLen.HasValue ? Math.Min(maxLen.Value, MaxStringLengthUnroll) : null;
        }

        var acc = openQ;
        for (int i = 0; i < minLen; i++)
        {
            acc = nfa.EmitConcat(acc, nfa.EmitJsonStringChar());
        }

        if (maxLen.HasValue)
        {
            int rem = maxLen.Value - minLen;
            for (int i = 0; i < rem; i++)
            {
                acc = nfa.EmitConcat(acc, nfa.EmitOptional(nfa.EmitJsonStringChar()));
            }
        }
        else
        {
            acc = nfa.EmitConcat(acc, nfa.EmitStar(nfa.EmitJsonStringChar()));
        }

        return nfa.EmitConcat(acc, closeQ);
    }

    private static (int Start, int End) EmitIntegerSchema(JsonElement schema, ByteNfaBuilder nfa)
    {
        long? minVal = null;
        long? maxVal = null;

        if (schema.TryGetProperty("minimum", out JsonElement minEl) && minEl.TryGetDouble(out double dMin))
            minVal = (long)Math.Ceiling(dMin);
        if (schema.TryGetProperty("exclusiveMinimum", out JsonElement exMinEl) && exMinEl.TryGetDouble(out double dExMin))
        {
            long candidate = (long)Math.Floor(dExMin) + 1;
            minVal = minVal.HasValue ? Math.Max(minVal.Value, candidate) : candidate;
        }
        if (schema.TryGetProperty("maximum", out JsonElement maxEl) && maxEl.TryGetDouble(out double dMax))
            maxVal = (long)Math.Floor(dMax);
        if (schema.TryGetProperty("exclusiveMaximum", out JsonElement exMaxEl) && exMaxEl.TryGetDouble(out double dExMax))
        {
            long candidate = (long)Math.Ceiling(dExMax) - 1;
            maxVal = maxVal.HasValue ? Math.Min(maxVal.Value, candidate) : candidate;
        }

        if (minVal.HasValue && maxVal.HasValue)
        {
            if (minVal.Value > maxVal.Value)
            {
                int dead = nfa.NewState();
                int end = nfa.NewState();
                return (dead, end);
            }
            return EmitExactIntegerRange(minVal.Value, maxVal.Value, nfa);
        }

        if (minVal.HasValue && minVal.Value >= 0)
        {
            // Non-negative integer >= minVal: emit exact lower-bounded non-negative integer
            return EmitIntegerLowerBoundedNonNegative(minVal.Value, nfa);
        }

        return EmitUnboundedInteger(nfa, allowNegative: !minVal.HasValue || minVal.Value < 0);
    }

    private static (int Start, int End) EmitUnboundedInteger(ByteNfaBuilder nfa, bool allowNegative)
    {
        int s = nfa.NewState();
        int afterSign = nfa.NewState();
        int e = nfa.NewState();

        nfa.AddEpsilon(s, afterSign);
        if (allowNegative)
        {
            nfa.AddByte(s, (byte)'-', afterSign);
        }

        // '0'
        nfa.AddByte(afterSign, (byte)'0', e);

        // [1-9][0-9]*
        int nonzero = nfa.NewState();
        nfa.AddByteRange(afterSign, (byte)'1', (byte)'9', nonzero);
        nfa.AddByteRange(nonzero, (byte)'0', (byte)'9', nonzero);
        nfa.AddEpsilon(nonzero, e);

        return (s, e);
    }

    /// <summary>
    /// Emits an exact byte-level automaton for all integers in <c>[lo, hi]</c> using decimal prefix decomposition.
    /// Produces compact O(log10(hi)) states even for huge ranges like <c>[-1000000, 1000000]</c>.
    /// </summary>
    private static (int Start, int End) EmitExactIntegerRange(long lo, long hi, ByteNfaBuilder nfa)
    {
        var branches = new List<(int Start, int End)>(4);

        if (lo < 0 && hi >= 0)
        {
            // Negative part: [-hiNeg .. -1] where hiNeg = -lo
            long negMax = lo == long.MinValue ? long.MaxValue : -lo;
            var negDigits = EmitNonNegativeIntRange(1, negMax, nfa);
            branches.Add(nfa.EmitConcat(nfa.EmitLiteralBytes([(byte)'-']), negDigits));
            branches.Add(EmitNonNegativeIntRange(0, hi, nfa));
        }
        else if (hi < 0)
        {
            long absLo = -hi;
            long absHi = lo == long.MinValue ? long.MaxValue : -lo;
            var negDigits = EmitNonNegativeIntRange(absLo, absHi, nfa);
            branches.Add(nfa.EmitConcat(nfa.EmitLiteralBytes([(byte)'-']), negDigits));
        }
        else
        {
            branches.Add(EmitNonNegativeIntRange(lo, hi, nfa));
        }

        return nfa.EmitUnion(branches.ToArray());
    }

    private static (int Start, int End) EmitNonNegativeIntRange(long lo, long hi, ByteNfaBuilder nfa)
    {
        if (lo == hi)
        {
            return nfa.EmitLiteralUtf8(lo.ToString(CultureInfo.InvariantCulture));
        }

        // Decompose [lo, hi] into disjoint decimal wildcard blocks [prefix + [d0..d1] + [0-9]^k]
        var branches = new List<(int Start, int End)>(16);
        string sLo = lo.ToString(CultureInfo.InvariantCulture);
        string sHi = hi.ToString(CultureInfo.InvariantCulture);

        if (sLo.Length == sHi.Length)
        {
            EmitSameLengthRange(sLo, sHi, nfa, branches);
        }
        else
        {
            // lo .. 99..9 (same length as lo)
            string hiOfLoLen = new string('9', sLo.Length);
            EmitSameLengthRange(sLo, hiOfLoLen, nfa, branches);

            // Intermediate full digit lengths
            for (int len = sLo.Length + 1; len < sHi.Length; len++)
            {
                int st = nfa.NewState();
                int cur = nfa.NewState();
                nfa.AddByteRange(st, (byte)'1', (byte)'9', cur);
                for (int k = 1; k < len; k++)
                {
                    int nxt = nfa.NewState();
                    nfa.AddByteRange(cur, (byte)'0', (byte)'9', nxt);
                    cur = nxt;
                }
                branches.Add((st, cur));
            }

            // 10..0 .. hi (same length as hi)
            string loOfHiLen = "1" + new string('0', sHi.Length - 1);
            EmitSameLengthRange(loOfHiLen, sHi, nfa, branches);
        }

        return nfa.EmitUnion(branches.ToArray());
    }

    private static void EmitSameLengthRange(string lo, string hi, ByteNfaBuilder nfa, List<(int Start, int End)> branches)
    {
        int len = lo.Length;
        int common = 0;
        while (common < len && lo[common] == hi[common]) common++;

        if (common == len)
        {
            branches.Add(nfa.EmitLiteralUtf8(lo));
            return;
        }

        if (common == len - 1)
        {
            var pref = nfa.EmitLiteralUtf8(lo[..common]);
            int s = nfa.NewState();
            int e = nfa.NewState();
            nfa.AddByteRange(s, (byte)lo[common], (byte)hi[common], e);
            branches.Add(nfa.EmitConcat(pref, (s, e)));
            return;
        }

        // Split into:
        // 1. Lower boundary: lo .. lo[..common+1] + "99..9"
        // 2. Middle digits (if hi[common] - lo[common] >= 2): prefix + [lo[common]+1 .. hi[common]-1] + [0-9]^(rem-1)
        // 3. Upper boundary: hi[..common+1] + "00..0" .. hi
        string prefix = lo[..common];
        int rem = len - common - 1;

        string loTail = lo[(common + 1)..];
        if (IsAllChar(loTail, '0') && IsAllChar(hi[(common + 1)..], '9'))
        {
            int st = nfa.NewState();
            int c2 = nfa.NewState();
            nfa.AddByteRange(st, (byte)lo[common], (byte)hi[common], c2);
            for (int k = 0; k < rem; k++)
            {
                int n2 = nfa.NewState();
                nfa.AddByteRange(c2, (byte)'0', (byte)'9', n2);
                c2 = n2;
            }
            branches.Add(nfa.EmitConcat(nfa.EmitLiteralUtf8(prefix), (st, c2)));
            return;
        }

        string loUpper = prefix + lo[common] + new string('9', rem);
        EmitSameLengthRange(lo, loUpper, nfa, branches);

        if (hi[common] - lo[common] >= 2)
        {
            int st = nfa.NewState();
            int cur = nfa.NewState();
            nfa.AddByteRange(st, (byte)(lo[common] + 1), (byte)(hi[common] - 1), cur);
            for (int k = 0; k < rem; k++)
            {
                int nxt = nfa.NewState();
                nfa.AddByteRange(cur, (byte)'0', (byte)'9', nxt);
                cur = nxt;
            }
            branches.Add(nfa.EmitConcat(nfa.EmitLiteralUtf8(prefix), (st, cur)));
        }

        string hiLower = prefix + hi[common] + new string('0', rem);
        EmitSameLengthRange(hiLower, hi, nfa, branches);
    }

    private static bool IsAllChar(string s, char ch)
    {
        for (int i = 0; i < s.Length; i++)
            if (s[i] != ch) return false;
        return true;
    }

    private static (int Start, int End) EmitIntegerLowerBoundedNonNegative(long minVal, ByteNfaBuilder nfa)
    {
        if (minVal <= 0)
            return EmitUnboundedInteger(nfa, allowNegative: false);

        string sMin = minVal.ToString(CultureInfo.InvariantCulture);
        string sameLenHi = new string('9', sMin.Length);
        var sameLen = EmitNonNegativeIntRange(minVal, long.Parse(sameLenHi, CultureInfo.InvariantCulture), nfa);

        // Any longer positive integer: [1-9][0-9]{sMin.Length,}
        int s = nfa.NewState();
        int cur = nfa.NewState();
        nfa.AddByteRange(s, (byte)'1', (byte)'9', cur);
        for (int k = 0; k < sMin.Length; k++)
        {
            int nxt = nfa.NewState();
            nfa.AddByteRange(cur, (byte)'0', (byte)'9', nxt);
            cur = nxt;
        }
        nfa.AddByteRange(cur, (byte)'0', (byte)'9', cur);

        return nfa.EmitUnion([sameLen, (s, cur)]);
    }

    private static (int Start, int End) EmitNumberSchema(JsonElement schema, ByteNfaBuilder nfa)
    {
        double dMin = 0.0;
        double dMax = 0.0;
        bool hasMin = schema.ValueKind == JsonValueKind.Object &&
                      schema.TryGetProperty("minimum", out JsonElement minEl) &&
                      minEl.TryGetDouble(out dMin);
        bool hasMax = schema.ValueKind == JsonValueKind.Object &&
                      schema.TryGetProperty("maximum", out JsonElement maxEl) &&
                      maxEl.TryGetDouble(out dMax);

        if (hasMin && hasMax && dMin >= 0 && dMax <= 1.0 && dMin == 0 && dMax == 1.0)
        {
            // Common probability / score range [0, 1]: 0(\.[0-9]+)? | 1(\.0+)?
            var z = nfa.EmitLiteralBytes([(byte)'0']);
            var dot = nfa.EmitLiteralBytes([(byte)'.']);
            int d1 = nfa.NewState();
            int d2 = nfa.NewState();
            nfa.AddByteRange(d1, (byte)'0', (byte)'9', d2);
            nfa.AddByteRange(d2, (byte)'0', (byte)'9', d2);
            var frac = nfa.EmitConcat(dot, (d1, d2));
            var zeroBranch = nfa.EmitConcat(z, nfa.EmitOptional(frac));

            var one = nfa.EmitLiteralBytes([(byte)'1']);
            int z1 = nfa.NewState();
            int z2 = nfa.NewState();
            nfa.AddByte(z1, (byte)'0', z2);
            nfa.AddByte(z2, (byte)'0', z2);
            var oneBranch = nfa.EmitConcat(one, nfa.EmitOptional(nfa.EmitConcat(nfa.EmitLiteralBytes([(byte)'.']), (z1, z2))));
            return nfa.EmitUnion([zeroBranch, oneBranch]);
        }

        bool allowNeg = !hasMin || dMin < 0;
        var intPart = EmitUnboundedInteger(nfa, allowNegative: allowNeg);

        // Optional fractional part: \.[0-9]+
        int fDot = nfa.NewState();
        int fDig = nfa.NewState();
        nfa.AddByte(fDot, (byte)'.', fDig);
        int fLoop = nfa.NewState();
        nfa.AddByteRange(fDig, (byte)'0', (byte)'9', fLoop);
        nfa.AddByteRange(fLoop, (byte)'0', (byte)'9', fLoop);
        var optFrac = nfa.EmitOptional((fDot, fLoop));

        // Optional exponent: [eE][+-]?[0-9]+
        int eStart = nfa.NewState();
        int eSign = nfa.NewState();
        int eDig = nfa.NewState();
        int eLoop = nfa.NewState();
        nfa.AddByte(eStart, (byte)'e', eSign);
        nfa.AddByte(eStart, (byte)'E', eSign);
        nfa.AddEpsilon(eSign, eDig);
        nfa.AddByte(eSign, (byte)'+', eDig);
        nfa.AddByte(eSign, (byte)'-', eDig);
        nfa.AddByteRange(eDig, (byte)'0', (byte)'9', eLoop);
        nfa.AddByteRange(eLoop, (byte)'0', (byte)'9', eLoop);
        var optExp = nfa.EmitOptional((eStart, eLoop));

        return nfa.EmitConcat(nfa.EmitConcat(intPart, optFrac), optExp);
    }

    private static (int Start, int End) EmitObjectSchema(
        JsonElement schema,
        ByteNfaBuilder nfa,
        GrammarCompileOptions options,
        int depth)
    {
        bool hasProps = schema.TryGetProperty("properties", out JsonElement propsEl) && propsEl.ValueKind == JsonValueKind.Object;
        if (!hasProps)
        {
            return EmitGenericJsonObject(nfa, options, depth);
        }

        var requiredSet = new HashSet<string>(StringComparer.Ordinal);
        if (schema.TryGetProperty("required", out JsonElement reqEl) && reqEl.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement r in reqEl.EnumerateArray())
            {
                if (r.ValueKind == JsonValueKind.String)
                {
                    string name = r.GetString() ?? string.Empty;
                    if (name.Length > 0) requiredSet.Add(name);
                }
            }
        }

        var propList = new List<(string Name, JsonElement Schema, bool Required)>();
        foreach (JsonProperty prop in propsEl.EnumerateObject())
        {
            bool isReq = requiredSet.Contains(prop.Name);
            propList.Add((prop.Name, prop.Value, isReq));
        }

        // Check if any required property was omitted from properties
        bool allowAdditional = schema.TryGetProperty("additionalProperties", out JsonElement addEl)
            ? addEl.ValueKind != JsonValueKind.False
            : !options.Strict;

        if (propList.Count == 0)
        {
            if (!allowAdditional)
            {
                var open = nfa.EmitLiteralBytes([(byte)'{']);
                var ws = nfa.EmitJsonWhitespace();
                var close = nfa.EmitLiteralBytes([(byte)'}']);
                return nfa.EmitConcat(nfa.EmitConcat(open, ws), close);
            }
            return EmitGenericJsonObject(nfa, options, depth);
        }

        // Emit properties in deterministic declared order (canonical OpenAI/LLGuidance strict object ordering)
        // supporting any combination of required and optional properties without exponential state blowup.
        var openBrace = nfa.EmitLiteralBytes([(byte)'{']);
        var closeBrace = nfa.EmitLiteralBytes([(byte)'}']);

        // Track two parallel tracks at each property index i:
        //   noneEmittedState: no property has been emitted yet
        //   someEmittedState: at least one property has been emitted (so next needs leading ',')
        int noneState = nfa.NewState();
        int someState = nfa.NewState();
        bool hasNone = true;
        bool hasSome = false;

        var leadWs = nfa.EmitJsonWhitespace();
        nfa.AddEpsilon(openBrace.End, leadWs.Start);
        nfa.AddEpsilon(leadWs.End, noneState);

        for (int i = 0; i < propList.Count; i++)
        {
            nfa.CheckTimeout();
            var (propName, propSchema, isReq) = propList[i];

            var kv = EmitKeyValuePair(propName, propSchema, nfa, options, depth + 1);
            int nextNone = nfa.NewState();
            int nextSome = nfa.NewState();

            if (!isReq)
            {
                // Skipping optional property preserves none/some status
                if (hasNone) nfa.AddEpsilon(noneState, nextNone);
                if (hasSome) nfa.AddEpsilon(someState, nextSome);
            }

            // Emitting this property:
            if (hasNone)
            {
                nfa.AddEpsilon(noneState, kv.Start);
                nfa.AddEpsilon(kv.End, nextSome);
            }

            if (hasSome)
            {
                var wsPreComma = nfa.EmitJsonWhitespace();
                var comma = nfa.EmitLiteralBytes([(byte)',']);
                var wsPostComma = nfa.EmitJsonWhitespace();
                var kvAfterComma = EmitKeyValuePair(propName, propSchema, nfa, options, depth + 1);
                var sepKv = nfa.EmitConcat(nfa.EmitConcat(nfa.EmitConcat(wsPreComma, comma), wsPostComma), kvAfterComma);
                nfa.AddEpsilon(someState, sepKv.Start);
                nfa.AddEpsilon(sepKv.End, nextSome);
            }

            hasNone = hasNone && !isReq;
            hasSome = true;
            noneState = nextNone;
            someState = nextSome;
        }

        // Optional additionalProperties tail if allowed
        if (allowAdditional && depth + 1 <= options.MaxRecursionDepth)
        {
            int finalNone = nfa.NewState();
            int finalSome = nfa.NewState();
            if (hasNone) nfa.AddEpsilon(noneState, finalNone);
            if (hasSome) nfa.AddEpsilon(someState, finalSome);

            var extraKv = EmitGenericKeyValuePair(
                addEl.ValueKind == JsonValueKind.Object ? addEl : default,
                addEl.ValueKind == JsonValueKind.Object,
                nfa,
                options,
                depth + 1);

            if (hasNone)
            {
                nfa.AddEpsilon(noneState, extraKv.Start);
                nfa.AddEpsilon(extraKv.End, finalSome);
            }
            if (hasSome)
            {
                var extraComma = nfa.EmitConcat(
                    nfa.EmitConcat(nfa.EmitJsonWhitespace(), nfa.EmitLiteralBytes([(byte)','])),
                    nfa.EmitJsonWhitespace());
                nfa.AddEpsilon(someState, extraComma.Start);
                nfa.AddEpsilon(extraComma.End, extraKv.Start);
                nfa.AddEpsilon(extraKv.End, finalSome);
            }

            // Loop for more additional properties
            var loopComma = nfa.EmitConcat(
                nfa.EmitConcat(nfa.EmitJsonWhitespace(), nfa.EmitLiteralBytes([(byte)','])),
                nfa.EmitJsonWhitespace());
            nfa.AddEpsilon(finalSome, loopComma.Start);
            nfa.AddEpsilon(loopComma.End, extraKv.Start);

            noneState = finalNone;
            someState = finalSome;
        }

        var trailWs = nfa.EmitJsonWhitespace();
        if (hasNone) nfa.AddEpsilon(noneState, trailWs.Start);
        if (hasSome) nfa.AddEpsilon(someState, trailWs.Start);
        nfa.AddEpsilon(trailWs.End, closeBrace.Start);

        return (openBrace.Start, closeBrace.End);
    }

    private static (int Start, int End) EmitKeyValuePair(
        string propName,
        JsonElement propSchema,
        ByteNfaBuilder nfa,
        GrammarCompileOptions options,
        int depth)
    {
        var key = nfa.EmitLiteralUtf8(EncodeJsonStringLiteral(propName));
        var ws1 = nfa.EmitJsonWhitespace();
        var colon = nfa.EmitLiteralBytes([(byte)':']);
        var ws2 = nfa.EmitJsonWhitespace();
        var val = EmitSchemaElement(propSchema, nfa, options, depth);

        return nfa.EmitConcat(
            nfa.EmitConcat(nfa.EmitConcat(nfa.EmitConcat(key, ws1), colon), ws2),
            val);
    }

    private static (int Start, int End) EmitGenericKeyValuePair(
        JsonElement valueSchema,
        bool hasValueSchema,
        ByteNfaBuilder nfa,
        GrammarCompileOptions options,
        int depth)
    {
        var key = EmitAnyJsonString(nfa);
        var ws1 = nfa.EmitJsonWhitespace();
        var colon = nfa.EmitLiteralBytes([(byte)':']);
        var ws2 = nfa.EmitJsonWhitespace();
        var val = hasValueSchema
            ? EmitSchemaElement(valueSchema, nfa, options, depth)
            : EmitAnyJsonValue(nfa, options, depth);

        return nfa.EmitConcat(
            nfa.EmitConcat(nfa.EmitConcat(nfa.EmitConcat(key, ws1), colon), ws2),
            val);
    }

    private static (int Start, int End) EmitArraySchema(
        JsonElement schema,
        ByteNfaBuilder nfa,
        GrammarCompileOptions options,
        int depth)
    {
        bool hasItems = schema.TryGetProperty("items", out JsonElement itemsEl);
        if (hasItems && itemsEl.ValueKind == JsonValueKind.Array)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.UnsupportedKeyword,
                "Tuple-style 'items' array is not supported in strict grammar decoding.");
        }

        int minItems = 0;
        int? maxItems = null;
        if (schema.TryGetProperty("minItems", out JsonElement minEl) && minEl.TryGetInt32(out int mi))
            minItems = Math.Max(0, mi);
        if (schema.TryGetProperty("maxItems", out JsonElement maxEl) && maxEl.TryGetInt32(out int xi))
            maxItems = Math.Max(0, xi);

        if (maxItems.HasValue && maxItems.Value < minItems)
        {
            int dead = nfa.NewState();
            int end = nfa.NewState();
            return (dead, end);
        }

        minItems = Math.Min(minItems, MaxArrayItemsUnroll);
        if (maxItems.HasValue) maxItems = Math.Min(maxItems.Value, MaxArrayItemsUnroll);

        (int Start, int End) EmitItem() =>
            hasItems ? EmitSchemaElement(itemsEl, nfa, options, depth + 1) : EmitAnyJsonValue(nfa, options, depth + 1);

        (int Start, int End) EmitCommaSep() =>
            nfa.EmitConcat(
                nfa.EmitConcat(nfa.EmitJsonWhitespace(), nfa.EmitLiteralBytes([(byte)','])),
                nfa.EmitJsonWhitespace());

        var open = nfa.EmitConcat(nfa.EmitLiteralBytes([(byte)'[']), nfa.EmitJsonWhitespace());
        var close = nfa.EmitConcat(nfa.EmitJsonWhitespace(), nfa.EmitLiteralBytes([(byte)']']));

        if (maxItems == 0)
            return nfa.EmitConcat(open, close);

        if (minItems == 0 && !maxItems.HasValue)
        {
            var first = EmitItem();
            var more = nfa.EmitStar(nfa.EmitConcat(EmitCommaSep(), EmitItem()));
            var nonEmpty = nfa.EmitConcat(first, more);
            return nfa.EmitConcat(nfa.EmitConcat(open, nfa.EmitOptional(nonEmpty)), close);
        }

        if (minItems > 0)
        {
            var acc = EmitItem();
            for (int i = 1; i < minItems; i++)
            {
                acc = nfa.EmitConcat(nfa.EmitConcat(acc, EmitCommaSep()), EmitItem());
            }

            if (maxItems.HasValue)
            {
                int rem = maxItems.Value - minItems;
                for (int i = 0; i < rem; i++)
                {
                    acc = nfa.EmitConcat(acc, nfa.EmitOptional(nfa.EmitConcat(EmitCommaSep(), EmitItem())));
                }
            }
            else
            {
                acc = nfa.EmitConcat(acc, nfa.EmitStar(nfa.EmitConcat(EmitCommaSep(), EmitItem())));
            }

            return nfa.EmitConcat(nfa.EmitConcat(open, acc), close);
        }

        // minItems == 0, maxItems > 0
        var optFirst = EmitItem();
        var body = optFirst;
        for (int i = 1; i < maxItems!.Value; i++)
        {
            body = nfa.EmitConcat(body, nfa.EmitOptional(nfa.EmitConcat(EmitCommaSep(), EmitItem())));
        }
        return nfa.EmitConcat(nfa.EmitConcat(open, nfa.EmitOptional(body)), close);
    }

    private static (int Start, int End) EmitAnyJsonString(ByteNfaBuilder nfa)
    {
        var openQ = nfa.EmitLiteralBytes([(byte)'"']);
        var chars = nfa.EmitStar(nfa.EmitJsonStringChar());
        var closeQ = nfa.EmitLiteralBytes([(byte)'"']);
        return nfa.EmitConcat(nfa.EmitConcat(openQ, chars), closeQ);
    }

    private static (int Start, int End) EmitGenericJsonObject(ByteNfaBuilder nfa, GrammarCompileOptions options, int depth)
    {
        var open = nfa.EmitConcat(nfa.EmitLiteralBytes([(byte)'{']), nfa.EmitJsonWhitespace());
        var close = nfa.EmitConcat(nfa.EmitJsonWhitespace(), nfa.EmitLiteralBytes([(byte)'}']));

        if (depth >= options.MaxRecursionDepth)
        {
            return nfa.EmitConcat(open, close);
        }

        var firstKv = EmitGenericKeyValuePair(default, false, nfa, options, depth + 1);
        var comma = nfa.EmitConcat(
            nfa.EmitConcat(nfa.EmitJsonWhitespace(), nfa.EmitLiteralBytes([(byte)','])),
            nfa.EmitJsonWhitespace());
        var moreKv = nfa.EmitStar(nfa.EmitConcat(comma, EmitGenericKeyValuePair(default, false, nfa, options, depth + 1)));
        var body = nfa.EmitOptional(nfa.EmitConcat(firstKv, moreKv));
        return nfa.EmitConcat(nfa.EmitConcat(open, body), close);
    }

    private static (int Start, int End) EmitAnyJsonValue(ByteNfaBuilder nfa, GrammarCompileOptions options, int depth)
    {
        var branches = new List<(int Start, int End)>(6)
        {
            nfa.EmitLiteralUtf8("null"),
            nfa.EmitLiteralUtf8("true"),
            nfa.EmitLiteralUtf8("false"),
            EmitAnyJsonString(nfa),
            EmitNumberSchema(default, nfa)
        };

        // Keep generic untyped JSON nesting shallow so arbitrary untyped values stay compact and fast
        int genericCap = Math.Min(options.MaxRecursionDepth, 2);
        if (depth < genericCap)
        {
            branches.Add(EmitGenericJsonObject(nfa, options with { MaxRecursionDepth = genericCap }, depth + 1));

            var arrOpen = nfa.EmitConcat(nfa.EmitLiteralBytes([(byte)'[']), nfa.EmitJsonWhitespace());
            var arrClose = nfa.EmitConcat(nfa.EmitJsonWhitespace(), nfa.EmitLiteralBytes([(byte)']']));
            var elem = EmitAnyJsonValue(nfa, options with { MaxRecursionDepth = genericCap }, depth + 1);
            var comma = nfa.EmitConcat(
                nfa.EmitConcat(nfa.EmitJsonWhitespace(), nfa.EmitLiteralBytes([(byte)','])),
                nfa.EmitJsonWhitespace());
            var arrBody = nfa.EmitOptional(nfa.EmitConcat(elem, nfa.EmitStar(nfa.EmitConcat(comma, EmitAnyJsonValue(nfa, options with { MaxRecursionDepth = genericCap }, depth + 1)))));
            branches.Add(nfa.EmitConcat(nfa.EmitConcat(arrOpen, arrBody), arrClose));
        }

        return nfa.EmitUnion(branches.ToArray());
    }

    /// <summary>
    /// Native AOT-safe JSON string literal encoder (zero reflection, zero JsonSerializer trim warnings).
    /// </summary>
    private static string EncodeJsonStringLiteral(string value)
    {
        var sb = new StringBuilder(value.Length + 2);
        sb.Append('"');
        for (int i = 0; i < value.Length; i++)
        {
            char c = value[i];
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\b': sb.Append("\\b"); break;
                case '\f': sb.Append("\\f"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (c < 0x20)
                    {
                        sb.Append("\\u");
                        sb.Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    }
                    else
                    {
                        sb.Append(c);
                    }
                    break;
            }
        }
        sb.Append('"');
        return sb.ToString();
    }
}
