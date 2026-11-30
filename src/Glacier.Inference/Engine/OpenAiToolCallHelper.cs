namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

public sealed record ParsedToolCall(string Id, string Name, string ArgumentsJson);

/// <summary>
/// AOT-safe (zero reflection) helper for OpenAI function/tool calling prompt injection and output extraction.
/// Supports generic &lt;tool_call&gt; / &lt;|tool_call|&gt; JSON formats as well as Gemma 4 &lt;|call&gt;call:fn{...}&lt;call|&gt; syntax.
/// </summary>
public static partial class OpenAiToolCallHelper
{
    private static readonly Regex s_xmlToolCallRegex = new(
        @"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_pipeToolCallRegex = new(
        @"<\|tool_call\|>\s*(\{[\s\S]*?\})\s*<\|/tool_call\|>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_gemma4ToolCallRegex = new(
        @"<\|call>call:([A-Za-z0-9_\-.]+)(\{[\s\S]*?\})<call\|>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_unquotedKeyRegex = new(
        @"(?<=[{,])\s*([A-Za-z_][A-Za-z0-9_]*)\s*:",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    public static string? BuildToolSystemPrompt(JsonElement toolsElement, string? toolChoiceSummary)
    {
        if (toolsElement.ValueKind != JsonValueKind.Array || toolsElement.GetArrayLength() == 0)
            return null;

        if (string.Equals(toolChoiceSummary, "none", StringComparison.OrdinalIgnoreCase))
            return null;

        var toolEntries = new List<(string Name, string Description, string ParametersRaw)>();
        foreach (var item in toolsElement.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object) continue;

            JsonElement fn = item;
            if (item.TryGetProperty("type", out var typeProp) &&
                string.Equals(typeProp.GetString(), "function", StringComparison.OrdinalIgnoreCase) &&
                item.TryGetProperty("function", out var fnProp) &&
                fnProp.ValueKind == JsonValueKind.Object)
            {
                fn = fnProp;
            }
            else if (item.TryGetProperty("function", out var fnAlt) && fnAlt.ValueKind == JsonValueKind.Object)
            {
                fn = fnAlt;
            }

            if (!fn.TryGetProperty("name", out var nameProp) || nameProp.ValueKind != JsonValueKind.String)
                continue;

            string name = nameProp.GetString()?.Trim() ?? string.Empty;
            if (string.IsNullOrEmpty(name)) continue;

            string desc = fn.TryGetProperty("description", out var descProp) && descProp.ValueKind == JsonValueKind.String
                ? descProp.GetString() ?? string.Empty
                : string.Empty;

            string paramsRaw = fn.TryGetProperty("parameters", out var paramProp) && paramProp.ValueKind is JsonValueKind.Object or JsonValueKind.Array
                ? paramProp.GetRawText()
                : "{}";

            toolEntries.Add((name, desc, paramsRaw));
        }

        if (toolEntries.Count == 0)
            return null;

        var sb = new StringBuilder();
        sb.AppendLine("# Available Tools");
        sb.AppendLine("You may call tools to answer the user's request. To invoke a tool, output ONLY a block in this exact format:");
        sb.AppendLine("<tool_call>");
        sb.AppendLine("{\"name\": \"<function_name>\", \"arguments\": {<json_arguments>}}");
        sb.AppendLine("</tool_call>");

        if (string.Equals(toolChoiceSummary, "required", StringComparison.OrdinalIgnoreCase))
        {
            sb.AppendLine("You MUST call at least one of the listed tools in your response.");
        }
        else if (!string.IsNullOrWhiteSpace(toolChoiceSummary) &&
                 !string.Equals(toolChoiceSummary, "auto", StringComparison.OrdinalIgnoreCase))
        {
            sb.Append("You MUST call the tool named \"").Append(toolChoiceSummary).AppendLine("\".");
        }

        sb.AppendLine();
        foreach (var (name, desc, paramsRaw) in toolEntries)
        {
            sb.Append("- ").Append(name);
            if (!string.IsNullOrWhiteSpace(desc))
                sb.Append(": ").Append(desc);
            sb.AppendLine();
            sb.Append("  parameters: ").AppendLine(paramsRaw);
        }

        return sb.ToString().TrimEnd();
    }

    public static string? ExtractToolChoiceSummary(JsonElement? toolChoiceElement)
    {
        if (!toolChoiceElement.HasValue) return null;
        var el = toolChoiceElement.Value;
        if (el.ValueKind == JsonValueKind.String)
            return el.GetString();

        if (el.ValueKind == JsonValueKind.Object &&
            el.TryGetProperty("function", out var fn) &&
            fn.ValueKind == JsonValueKind.Object &&
            fn.TryGetProperty("name", out var nameProp) &&
            nameProp.ValueKind == JsonValueKind.String)
        {
            return nameProp.GetString();
        }
        return null;
    }

    public static List<(string Role, string Content)> InjectToolsIntoMessages(
        IReadOnlyList<(string Role, string Content)> messages,
        string? toolSystemPrompt)
    {
        var result = new List<(string Role, string Content)>(messages.Count + 1);
        if (string.IsNullOrWhiteSpace(toolSystemPrompt))
        {
            foreach (var m in messages) result.Add(m);
            return result;
        }

        bool merged = false;
        foreach (var m in messages)
        {
            if (!merged && string.Equals(m.Role, "system", StringComparison.OrdinalIgnoreCase))
            {
                string combined = string.IsNullOrWhiteSpace(m.Content)
                    ? toolSystemPrompt
                    : $"{m.Content.TrimEnd()}\n\n{toolSystemPrompt}";
                result.Add(("system", combined));
                merged = true;
            }
            else
            {
                result.Add(m);
            }
        }

        if (!merged)
        {
            result.Insert(0, ("system", toolSystemPrompt));
        }

        return result;
    }

    public static (string Content, List<ParsedToolCall> ToolCalls) ExtractToolCalls(string rawText)
    {
        if (string.IsNullOrWhiteSpace(rawText))
            return (rawText ?? string.Empty, new List<ParsedToolCall>());

        var calls = new List<ParsedToolCall>();
        string cleaned = rawText;

        cleaned = ExtractJsonMatches(cleaned, s_xmlToolCallRegex, calls);
        cleaned = ExtractJsonMatches(cleaned, s_pipeToolCallRegex, calls);
        cleaned = s_gemma4ToolCallRegex.Replace(cleaned, match =>
        {
            string fnName = match.Groups[1].Value.Trim();
            string rawArgs = match.Groups[2].Value.Trim();
            string argsJson = NormalizeGemma4ArgsToJson(rawArgs);
            calls.Add(new ParsedToolCall($"call_{Guid.NewGuid():N}".Substring(0, 14), fnName, argsJson));
            return string.Empty;
        });

        // Remove leaked Gemma4 thought wrapper if response was purely a tool call
        cleaned = cleaned.Replace("<|channel>thought\n<channel|>", string.Empty, StringComparison.Ordinal).Trim();
        return (cleaned, calls);
    }

    private static string ExtractJsonMatches(string text, Regex regex, List<ParsedToolCall> calls)
    {
        return regex.Replace(text, match =>
        {
            string json = match.Groups[1].Value.Trim();
            if (TryParseToolCallJson(json, out string fnName, out string argsJson))
            {
                calls.Add(new ParsedToolCall($"call_{Guid.NewGuid():N}".Substring(0, 14), fnName, argsJson));
                return string.Empty;
            }
            return match.Value;
        });
    }

    private static bool TryParseToolCallJson(string json, out string name, out string argumentsJson)
    {
        name = string.Empty;
        argumentsJson = "{}";
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return false;
            if (!doc.RootElement.TryGetProperty("name", out var nameProp) || nameProp.ValueKind != JsonValueKind.String)
                return false;

            name = nameProp.GetString()?.Trim() ?? string.Empty;
            if (string.IsNullOrEmpty(name)) return false;

            if (doc.RootElement.TryGetProperty("arguments", out var argsProp))
            {
                argumentsJson = argsProp.ValueKind == JsonValueKind.String
                    ? (argsProp.GetString() ?? "{}")
                    : argsProp.GetRawText();
            }
            else if (doc.RootElement.TryGetProperty("parameters", out var paramsProp))
            {
                argumentsJson = paramsProp.ValueKind == JsonValueKind.String
                    ? (paramsProp.GetString() ?? "{}")
                    : paramsProp.GetRawText();
            }
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static string NormalizeGemma4ArgsToJson(string rawArgs)
    {
        // Convert Gemma4 special string delimiters `<|"|>text<|"|>` -> JSON-escaped string literals, and quote unquoted keys.
        const string marker = "<|\"|>";
        var sb = new StringBuilder(rawArgs.Length + 16);
        int pos = 0;
        while (pos < rawArgs.Length)
        {
            int start = rawArgs.IndexOf(marker, pos, StringComparison.Ordinal);
            if (start < 0)
            {
                sb.Append(rawArgs, pos, rawArgs.Length - pos);
                break;
            }
            sb.Append(rawArgs, pos, start - pos);
            int contentStart = start + marker.Length;
            int end = rawArgs.IndexOf(marker, contentStart, StringComparison.Ordinal);
            if (end < 0)
            {
                sb.Append(rawArgs, start, rawArgs.Length - start);
                break;
            }
            string inner = rawArgs.Substring(contentStart, end - contentStart);
            sb.Append('"').Append(EscapeJsonString(inner)).Append('"');
            pos = end + marker.Length;
        }

        string candidate = s_unquotedKeyRegex.Replace(sb.ToString(), "\"$1\":");
        try
        {
            using var doc = JsonDocument.Parse(candidate);
            return doc.RootElement.GetRawText();
        }
        catch (JsonException)
        {
            return candidate;
        }
    }

    private static string EscapeJsonString(string s)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStringValue(s);
        }
        string quoted = Encoding.UTF8.GetString(ms.GetBuffer(), 0, (int)ms.Length);
        return quoted.Length >= 2 ? quoted.Substring(1, quoted.Length - 2) : s;
    }
}
