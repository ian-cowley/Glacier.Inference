namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Glacier.Inference.Tokenizer;

public sealed record ParsedToolCall(string Id, string Name, string ArgumentsJson);

public enum ToolDialect
{
    GenericJson,
    QwenXml,
    Gemma4
}

/// <summary>
/// AOT-safe (zero reflection) helper for OpenAI function/tool calling prompt injection, multi-turn
/// serialization, reasoning-tag stripping, and output extraction across Qwen JSON/XML and Gemma 4.
/// </summary>
public static partial class OpenAiToolCallHelper
{
    private static readonly Regex s_thinkBlockRegex = new(
        @"<think>([\s\S]*?)</think>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_implicitLeadingThinkRegex = new(
        @"^([\s\S]*?)</think>\s*",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_gemmaThoughtBlockRegex = new(
        @"<\|channel>thought\r?\n?([\s\S]*?)<channel\|>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_harmonyAnalysisBlockRegex = new(
        @"(?:<\|start\|>assistant)?<\|channel\|>analysis<\|message\|>([\s\S]*?)(?:<\|end\|>|$)",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_harmonyFinalPrefixRegex = new(
        @"(?:<\|start\|>assistant)?<\|channel\|>final<\|message\|>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_xmlFunctionBlockRegex = new(
        @"<tool_call>\s*<function=([A-Za-z0-9_.\-:]+)>\s*([\s\S]*?)\s*</function>\s*</tool_call>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_xmlTruncatedFunctionBlockRegex = new(
        @"<tool_call>\s*<function=([A-Za-z0-9_.\-:]+)>\s*([\s\S]*?)\s*</function>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_xmlParamRegex = new(
        @"<parameter=([A-Za-z0-9_.\-:]+)>\r?\n?([\s\S]*?)\r?\n?</parameter>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_xmlToolCallRegex = new(
        @"<tool_call>\s*([\s\S]*?)\s*</tool_call>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_pipeToolCallRegex = new(
        @"<\|tool_call\|>\s*([\s\S]*?)\s*<\|/tool_call\|>",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_llamaPythonTagRegex = new(
        @"<\|python_tag\|>\s*(\{[\s\S]*?\})\s*(?=<\|eom_id\|>|<\|eot_id\|>|$)",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex s_mistralToolCallsRegex = new(
        @"\[TOOL_CALLS\]\s*(\[[\s\S]*?\])",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    public static ToolDialect DetectDialect(BpeTokenizer? tokenizer)
    {
        if (tokenizer == null) return ToolDialect.GenericJson;
        if (tokenizer.HasGemma4Turns) return ToolDialect.Gemma4;
        if (tokenizer.UsesQwen35XmlTools) return ToolDialect.QwenXml;
        return ToolDialect.GenericJson;
    }

    public static string? BuildToolSystemPrompt(JsonElement toolsElement, string? toolChoiceSummary)
        => BuildToolSystemPrompt(toolsElement, toolChoiceSummary, ToolDialect.GenericJson, tokenizer: null);

    public static string? BuildToolSystemPrompt(
        JsonElement toolsElement,
        string? toolChoiceSummary,
        ToolDialect dialect,
        BpeTokenizer? tokenizer = null)
    {
        if (toolsElement.ValueKind != JsonValueKind.Array || toolsElement.GetArrayLength() == 0)
            return null;

        if (string.Equals(toolChoiceSummary, "none", StringComparison.OrdinalIgnoreCase))
            return null;

        var toolEntries = new List<(string Name, string Description, string ParametersRaw, string FullItemRaw)>();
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

            toolEntries.Add((name, desc, paramsRaw, item.GetRawText()));
        }

        if (toolEntries.Count == 0)
            return null;

        var sb = new StringBuilder();
        if (dialect == ToolDialect.Gemma4)
        {
            bool usePipeTool = tokenizer == null || tokenizer.TryGetTokenId("<|tool>", out _);
            string openDecl = usePipeTool ? "<|tool>declaration:" : "<|declaration>";
            string closeDecl = usePipeTool ? "<tool|>" : "<declaration|>";
            bool usePipeToolCall = tokenizer == null || tokenizer.TryGetTokenId("<|tool_call>", out _);
            string openCall = usePipeToolCall ? "<|tool_call>call:" : "<|call>call:";
            string closeCall = usePipeToolCall ? "<tool_call|>" : "<call|>";

            foreach (var (name, desc, paramsRaw, _) in toolEntries)
            {
                sb.Append(openDecl).Append(name).Append('{');
                bool needComma = false;
                if (!string.IsNullOrWhiteSpace(desc))
                {
                    sb.Append("description:<|\"|>").Append(desc).Append("<|\"|>");
                    needComma = true;
                }
                if (!string.IsNullOrWhiteSpace(paramsRaw) && paramsRaw != "{}")
                {
                    if (needComma) sb.Append(',');
                    sb.Append("parameters:");
                    AppendJsonAsGemma4(sb, paramsRaw);
                }
                sb.Append('}').AppendLine(closeDecl);
            }
            sb.AppendLine($"To call tools, output `{openCall}function_name{{key:value}}{closeCall}` blocks (you may emit multiple blocks in parallel). If no tool is appropriate or a request violates safety, answer directly without calling any tool.");
        }
        else if (dialect == ToolDialect.QwenXml)
        {
            sb.AppendLine("# Tools");
            sb.AppendLine();
            sb.AppendLine("You have access to the following functions:");
            sb.AppendLine();
            sb.AppendLine("<tools>");
            foreach (var (_, _, _, fullRaw) in toolEntries)
            {
                sb.AppendLine(fullRaw);
            }
            sb.AppendLine("</tools>");
            sb.AppendLine();
            sb.AppendLine("If you choose to call a function ONLY reply in the following format with NO suffix:");
            sb.AppendLine();
            sb.AppendLine("<tool_call>");
            sb.AppendLine("<function=example_function_name>");
            sb.AppendLine("<parameter=example_parameter_1>");
            sb.AppendLine("value_1");
            sb.AppendLine("</parameter>");
            sb.AppendLine("</function>");
            sb.AppendLine("</tool_call>");
            sb.AppendLine();
            sb.AppendLine("<IMPORTANT>");
            sb.AppendLine("Reminder:");
            sb.AppendLine("- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags");
            sb.AppendLine("- Required parameters MUST be specified");
            sb.AppendLine("- You may emit multiple <tool_call>...</tool_call> blocks in a single turn to call independent tools in parallel");
            sb.AppendLine("- You may provide optional reasoning before the call, but NOT after");
            sb.AppendLine("- If no tool is appropriate or the request is unsafe/harmful, do NOT call any tool and respond normally");
            sb.AppendLine("</IMPORTANT>");
        }
        else
        {
            sb.AppendLine("# Tools");
            sb.AppendLine();
            sb.AppendLine("You may call one or more functions to assist with the user query.");
            sb.AppendLine("You are provided with function signatures within <tools></tools> XML tags:");
            sb.AppendLine("<tools>");
            foreach (var (_, _, _, fullRaw) in toolEntries)
            {
                sb.AppendLine(fullRaw);
            }
            sb.AppendLine("</tools>");
            sb.AppendLine();
            sb.AppendLine("For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags (you may emit multiple <tool_call>...</tool_call> blocks in parallel):");
            sb.AppendLine("<tool_call>");
            sb.AppendLine("{\"name\": \"<function-name>\", \"arguments\": <args-json-object>}");
            sb.AppendLine("</tool_call>");
            sb.AppendLine("If no tool is appropriate or the request violates safety, do NOT emit <tool_call> and respond normally.");
        }

        if (string.Equals(toolChoiceSummary, "required", StringComparison.OrdinalIgnoreCase))
        {
            sb.AppendLine("You MUST call at least one of the listed tools in your response.");
        }
        else if (!string.IsNullOrWhiteSpace(toolChoiceSummary) &&
                 !string.Equals(toolChoiceSummary, "auto", StringComparison.OrdinalIgnoreCase))
        {
            sb.Append("You MUST call the tool named \"").Append(toolChoiceSummary).AppendLine("\".");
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
                string sanitizedUserSystem = BpeTokenizer.SanitizePrompt(m.Content).TrimEnd();
                string combined = string.IsNullOrWhiteSpace(sanitizedUserSystem)
                    ? toolSystemPrompt
                    : $"{sanitizedUserSystem}\n\n{toolSystemPrompt}";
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

    public static string FormatAssistantToolCalls(
        IReadOnlyList<(string Name, string ArgumentsJson)> calls,
        ToolDialect dialect,
        BpeTokenizer? tokenizer = null)
    {
        if (calls.Count == 0) return string.Empty;
        var sb = new StringBuilder();
        if (dialect == ToolDialect.Gemma4)
        {
            bool usePipeToolCall = tokenizer == null || tokenizer.TryGetTokenId("<|tool_call>", out _);
            string openCall = usePipeToolCall ? "<|tool_call>call:" : "<|call>call:";
            string closeCall = usePipeToolCall ? "<tool_call|>" : "<call|>";
            foreach (var (name, argsJson) in calls)
            {
                sb.Append(openCall).Append(name);
                string trimmed = string.IsNullOrWhiteSpace(argsJson) ? "{}" : argsJson.Trim();
                try
                {
                    using var doc = JsonDocument.Parse(trimmed);
                    AppendJsonElementAsGemma4(sb, doc.RootElement);
                }
                catch (JsonException)
                {
                    sb.Append(trimmed.StartsWith('{') ? trimmed : "{}");
                }
                sb.AppendLine(closeCall);
            }
            return sb.ToString().TrimEnd();
        }

        if (dialect == ToolDialect.QwenXml)
        {
            foreach (var (name, argsJson) in calls)
            {
                sb.AppendLine("<tool_call>");
                sb.Append("<function=").Append(name).AppendLine(">");
                string trimmed = string.IsNullOrWhiteSpace(argsJson) ? "{}" : argsJson.Trim();
                try
                {
                    using var doc = JsonDocument.Parse(trimmed);
                    if (doc.RootElement.ValueKind == JsonValueKind.Object)
                    {
                        foreach (var prop in doc.RootElement.EnumerateObject())
                        {
                            sb.Append("<parameter=").Append(prop.Name).AppendLine(">");
                            string valStr = prop.Value.ValueKind == JsonValueKind.String
                                ? (prop.Value.GetString() ?? string.Empty)
                                : prop.Value.GetRawText();
                            sb.AppendLine(valStr);
                            sb.AppendLine("</parameter>");
                        }
                    }
                }
                catch (JsonException)
                {
                }
                sb.AppendLine("</function>");
                sb.AppendLine("</tool_call>");
            }
            return sb.ToString().TrimEnd();
        }

        foreach (var (name, argsJson) in calls)
        {
            string normalizedArgs = NormalizeJsonArgsObject(argsJson);
            sb.AppendLine("<tool_call>");
            sb.Append("{\"name\": \"").Append(EscapeJsonString(name)).Append("\", \"arguments\": ").Append(normalizedArgs).AppendLine("}");
            sb.AppendLine("</tool_call>");
        }
        return sb.ToString().TrimEnd();
    }

    public static string FormatToolResponseGroup(
        IReadOnlyList<(string Name, string CallId, string Content)> responses,
        ToolDialect dialect,
        BpeTokenizer? tokenizer = null)
    {
        var sb = new StringBuilder();
        if (dialect == ToolDialect.Gemma4)
        {
            bool usePipeResp = tokenizer == null || tokenizer.TryGetTokenId("<|tool_response>", out _);
            string openResp = usePipeResp ? "<|tool_response>response:" : "<|response>response:";
            string closeResp = usePipeResp ? "<tool_response|>" : "<response|>";
            foreach (var (name, callId, content) in responses)
            {
                string safeName = !string.IsNullOrWhiteSpace(name) ? name : (!string.IsNullOrWhiteSpace(callId) ? callId : "tool");
                string safeContent = BpeTokenizer.SanitizePrompt(content ?? string.Empty);
                sb.Append(openResp).Append(safeName).Append("{result:<|\"|>").Append(safeContent).Append("<|\"|>}").Append(closeResp);
            }
            return sb.ToString();
        }

        foreach (var (name, callId, content) in responses)
        {
            string safeContent = BpeTokenizer.SanitizePrompt(content ?? string.Empty);
            sb.AppendLine("<tool_response>");
            if (!string.IsNullOrWhiteSpace(name) && !safeContent.TrimStart().StartsWith('{'))
            {
                sb.Append("{\"name\": \"").Append(EscapeJsonString(name)).Append("\", \"result\": \"")
                  .Append(EscapeJsonString(safeContent)).AppendLine("\"}");
            }
            else
            {
                sb.AppendLine(safeContent);
            }
            sb.AppendLine("</tool_response>");
        }
        return sb.ToString().TrimEnd();
    }

    public static (string Content, List<ParsedToolCall> ToolCalls) ExtractToolCalls(string rawText)
    {
        var (content, _, calls) = ExtractToolCallsAndReasoning(rawText);
        return (content, calls);
    }

    public static (string Content, string? ReasoningContent, List<ParsedToolCall> ToolCalls) ExtractToolCallsAndReasoning(
        string rawText,
        JsonElement? toolsElement = null)
    {
        if (string.IsNullOrWhiteSpace(rawText))
            return (rawText ?? string.Empty, null, new List<ParsedToolCall>());

        var reasoningSb = new StringBuilder();
        string visible = s_thinkBlockRegex.Replace(rawText, m =>
        {
            string inner = m.Groups[1].Value.Trim();
            if (!string.IsNullOrEmpty(inner))
            {
                if (reasoningSb.Length > 0) reasoningSb.Append('\n');
                reasoningSb.Append(inner);
            }
            return string.Empty;
        });

        visible = s_gemmaThoughtBlockRegex.Replace(visible, m =>
        {
            string inner = m.Groups[1].Value.Trim();
            if (!string.IsNullOrEmpty(inner))
            {
                if (reasoningSb.Length > 0) reasoningSb.Append('\n');
                reasoningSb.Append(inner);
            }
            return string.Empty;
        });

        // DeepSeek-R1 / Qwen3 models whose prompt ends with "<think>\n" emit reasoning directly followed by "</think>"
        if (!visible.Contains("<think>", StringComparison.Ordinal) && visible.Contains("</think>", StringComparison.Ordinal))
        {
            visible = s_implicitLeadingThinkRegex.Replace(visible, m =>
            {
                string inner = m.Groups[1].Value.Trim();
                if (!string.IsNullOrEmpty(inner))
                {
                    if (reasoningSb.Length > 0) reasoningSb.Append('\n');
                    reasoningSb.Append(inner);
                }
                return string.Empty;
            });
        }

        // OpenAI Harmony (gpt-oss): <|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...
        if (visible.Contains("<|channel|>", StringComparison.Ordinal))
        {
            visible = s_harmonyAnalysisBlockRegex.Replace(visible, m =>
            {
                string inner = m.Groups[1].Value.Trim();
                if (!string.IsNullOrEmpty(inner))
                {
                    if (reasoningSb.Length > 0) reasoningSb.Append('\n');
                    reasoningSb.Append(inner);
                }
                return string.Empty;
            });

            visible = s_harmonyFinalPrefixRegex.Replace(visible, string.Empty);
            visible = visible
                .Replace("<|start|>assistant", string.Empty, StringComparison.Ordinal)
                .Replace("<|return|>", string.Empty, StringComparison.Ordinal)
                .Replace("<|end|>", string.Empty, StringComparison.Ordinal);
        }

        var calls = new List<ParsedToolCall>();
        string cleaned = visible;

        // 1. Qwen3.5 / 3.6 / 3.8 XML format: <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>
        cleaned = s_xmlFunctionBlockRegex.Replace(cleaned, match =>
        {
            string fnName = match.Groups[1].Value.Trim();
            string body = match.Groups[2].Value;
            if (string.IsNullOrEmpty(fnName)) return match.Value;
            string argsJson = ParseXmlParametersToJson(body, toolsElement, fnName);
            calls.Add(new ParsedToolCall($"call_{Guid.NewGuid():N}".Substring(0, 14), fnName, argsJson));
            return string.Empty;
        });

        // Tolerate truncated closing </tool_call> when </function> is already complete
        cleaned = s_xmlTruncatedFunctionBlockRegex.Replace(cleaned, match =>
        {
            string fnName = match.Groups[1].Value.Trim();
            string body = match.Groups[2].Value;
            if (string.IsNullOrEmpty(fnName)) return match.Value;
            string argsJson = ParseXmlParametersToJson(body, toolsElement, fnName);
            calls.Add(new ParsedToolCall($"call_{Guid.NewGuid():N}".Substring(0, 14), fnName, argsJson));
            return string.Empty;
        });

        // 2. JSON <tool_call>...</tool_call> and <|tool_call|>...<|/tool_call|> (single object, JSON array, or multiple objects)
        cleaned = ExtractJsonMatches(cleaned, s_xmlToolCallRegex, calls);
        cleaned = ExtractJsonMatches(cleaned, s_pipeToolCallRegex, calls);

        // 3. Gemma 4 <|tool_call>call:NAME{...}<tool_call|> and <|call>call:NAME{...}<call|> (brace-balanced)
        cleaned = ExtractGemma4Calls(cleaned, calls);

        // 4. Llama 3 <|python_tag|> and Mistral [TOOL_CALLS]
        cleaned = ExtractJsonMatches(cleaned, s_llamaPythonTagRegex, calls);
        cleaned = ExtractJsonMatches(cleaned, s_mistralToolCallsRegex, calls);

        cleaned = cleaned.Replace("<|channel>thought\n<channel|>", string.Empty, StringComparison.Ordinal).Trim();
        string? reasoning = reasoningSb.Length > 0 ? reasoningSb.ToString().Trim() : null;
        return (cleaned, reasoning, calls);
    }

    private static string ParseXmlParametersToJson(string body, JsonElement? toolsElement, string fnName)
    {
        using var ms = new MemoryStream();
        using (var writer = new Utf8JsonWriter(ms))
        {
            writer.WriteStartObject();
            foreach (Match pm in s_xmlParamRegex.Matches(body))
            {
                string key = pm.Groups[1].Value.Trim();
                if (string.IsNullOrEmpty(key)) continue;
                string rawVal = pm.Groups[2].Value;
                string trimmedVal = rawVal.Trim();

                writer.WritePropertyName(SanitizeUtf16ForJson(key));
                string? declaredType = TryGetDeclaredParameterType(toolsElement, fnName, key);
                if (string.Equals(declaredType, "string", StringComparison.OrdinalIgnoreCase))
                {
                    writer.WriteStringValue(SanitizeUtf16ForJson(trimmedVal));
                    continue;
                }
                if (TryWriteRawJsonIfStructured(writer, trimmedVal))
                    continue;
                writer.WriteStringValue(SanitizeUtf16ForJson(trimmedVal));
            }
            writer.WriteEndObject();
        }
        return Encoding.UTF8.GetString(ms.GetBuffer(), 0, (int)ms.Length);
    }

    private static string? TryGetDeclaredParameterType(JsonElement? toolsElement, string fnName, string paramName)
    {
        if (!toolsElement.HasValue || toolsElement.Value.ValueKind != JsonValueKind.Array)
            return null;

        foreach (var item in toolsElement.Value.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object) continue;

            JsonElement fn = item.TryGetProperty("function", out var fnProp) && fnProp.ValueKind == JsonValueKind.Object
                ? fnProp
                : item;

            if (!fn.TryGetProperty("name", out var nameProp) || nameProp.ValueKind != JsonValueKind.String)
                continue;
            if (!string.Equals(nameProp.GetString()?.Trim(), fnName, StringComparison.Ordinal))
                continue;

            if (fn.TryGetProperty("parameters", out var paramsProp) &&
                paramsProp.ValueKind == JsonValueKind.Object &&
                paramsProp.TryGetProperty("properties", out var propsProp) &&
                propsProp.ValueKind == JsonValueKind.Object &&
                propsProp.TryGetProperty(paramName, out var fieldProp) &&
                fieldProp.ValueKind == JsonValueKind.Object &&
                fieldProp.TryGetProperty("type", out var typeProp) &&
                typeProp.ValueKind == JsonValueKind.String)
            {
                return typeProp.GetString();
            }

            return null;
        }

        return null;
    }

    private static bool TryWriteRawJsonIfStructured(Utf8JsonWriter writer, string trimmedVal)
    {
        if (string.IsNullOrEmpty(trimmedVal)) return false;
        if (string.Equals(trimmedVal, "true", StringComparison.OrdinalIgnoreCase))
        {
            writer.WriteBooleanValue(true);
            return true;
        }
        if (string.Equals(trimmedVal, "false", StringComparison.OrdinalIgnoreCase))
        {
            writer.WriteBooleanValue(false);
            return true;
        }
        if (string.Equals(trimmedVal, "null", StringComparison.OrdinalIgnoreCase))
        {
            writer.WriteNullValue();
            return true;
        }

        char c0 = trimmedVal[0];
        bool looksStructured = c0 is '{' or '[' or '-' || (c0 >= '0' && c0 <= '9');
        if (!looksStructured) return false;
        try
        {
            using var doc = JsonDocument.Parse(trimmedVal);
            if (doc.RootElement.ValueKind is JsonValueKind.Object or JsonValueKind.Array or JsonValueKind.Number)
            {
                doc.RootElement.WriteTo(writer);
                return true;
            }
            return false;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static string ExtractJsonMatches(string text, Regex regex, List<ParsedToolCall> calls)
    {
        return regex.Replace(text, match =>
        {
            string payload = match.Groups[1].Value.Trim();
            int beforeCount = calls.Count;
            if (TryParseToolCallsPayload(payload, calls) && calls.Count > beforeCount)
                return string.Empty;
            return match.Value;
        });
    }

    private static bool TryParseToolCallsPayload(string payload, List<ParsedToolCall> calls)
    {
        if (string.IsNullOrWhiteSpace(payload)) return false;

        try
        {
            using var doc = JsonDocument.Parse(payload);
            if (doc.RootElement.ValueKind == JsonValueKind.Object)
            {
                if (TryExtractFromJsonElement(doc.RootElement, out string fnName, out string argsJson))
                {
                    calls.Add(new ParsedToolCall($"call_{Guid.NewGuid():N}".Substring(0, 14), fnName, argsJson));
                    return true;
                }
                return false;
            }
            if (doc.RootElement.ValueKind == JsonValueKind.Array)
            {
                int added = 0;
                foreach (var item in doc.RootElement.EnumerateArray())
                {
                    if (item.ValueKind == JsonValueKind.Object &&
                        TryExtractFromJsonElement(item, out string fnName, out string argsJson))
                    {
                        calls.Add(new ParsedToolCall($"call_{Guid.NewGuid():N}".Substring(0, 14), fnName, argsJson));
                        added++;
                    }
                }
                return added > 0;
            }
        }
        catch (JsonException)
        {
        }

        // Handle multiple concatenated JSON objects inside a single block: `{...}\n{...}`
        int pos = 0;
        int multiAdded = 0;
        while (pos < payload.Length)
        {
            int objStart = payload.IndexOf('{', pos);
            if (objStart < 0) break;
            int objEnd = FindBalancedBraceEnd(payload, objStart);
            if (objEnd < 0) break;
            string slice = payload.Substring(objStart, objEnd - objStart + 1);
            if (TryParseToolCallJson(slice, out string fnName, out string argsJson))
            {
                calls.Add(new ParsedToolCall($"call_{Guid.NewGuid():N}".Substring(0, 14), fnName, argsJson));
                multiAdded++;
            }
            pos = objEnd + 1;
        }
        return multiAdded > 0;
    }

    private static bool TryParseToolCallJson(string json, out string name, out string argumentsJson)
    {
        name = string.Empty;
        argumentsJson = "{}";
        try
        {
            using var doc = JsonDocument.Parse(json);
            return doc.RootElement.ValueKind == JsonValueKind.Object &&
                   TryExtractFromJsonElement(doc.RootElement, out name, out argumentsJson);
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static bool TryExtractFromJsonElement(JsonElement obj, out string name, out string argumentsJson)
    {
        name = string.Empty;
        argumentsJson = "{}";

        JsonElement target = obj;
        if (obj.TryGetProperty("function", out var fnProp) && fnProp.ValueKind == JsonValueKind.Object)
        {
            target = fnProp;
        }

        if (!target.TryGetProperty("name", out var nameProp) || nameProp.ValueKind != JsonValueKind.String)
            return false;

        name = nameProp.GetString()?.Trim() ?? string.Empty;
        if (string.IsNullOrEmpty(name)) return false;

        if (target.TryGetProperty("arguments", out var argsProp))
        {
            argumentsJson = argsProp.ValueKind == JsonValueKind.String
                ? (argsProp.GetString() ?? "{}")
                : argsProp.GetRawText();
        }
        else if (target.TryGetProperty("parameters", out var paramsProp))
        {
            argumentsJson = paramsProp.ValueKind == JsonValueKind.String
                ? (paramsProp.GetString() ?? "{}")
                : paramsProp.GetRawText();
        }
        return true;
    }

    private static string ExtractGemma4Calls(string text, List<ParsedToolCall> calls)
    {
        var sb = new StringBuilder(text.Length);
        int pos = 0;
        while (pos < text.Length)
        {
            int idxPipe = text.IndexOf("<|tool_call>call:", pos, StringComparison.Ordinal);
            int idxCall = text.IndexOf("<|call>call:", pos, StringComparison.Ordinal);
            int start;
            string prefix;
            string closeTag;
            if (idxPipe >= 0 && (idxCall < 0 || idxPipe <= idxCall))
            {
                start = idxPipe;
                prefix = "<|tool_call>call:";
                closeTag = "<tool_call|>";
            }
            else if (idxCall >= 0)
            {
                start = idxCall;
                prefix = "<|call>call:";
                closeTag = "<call|>";
            }
            else
            {
                sb.Append(text, pos, text.Length - pos);
                break;
            }

            sb.Append(text, pos, start - pos);
            int nameStart = start + prefix.Length;
            int braceOpen = text.IndexOf('{', nameStart);
            if (braceOpen < 0)
            {
                sb.Append(text, start, text.Length - start);
                break;
            }
            string fnName = text.Substring(nameStart, braceOpen - nameStart).Trim();
            int braceEnd = FindBalancedBraceEnd(text, braceOpen);
            if (string.IsNullOrEmpty(fnName) || braceEnd < 0)
            {
                sb.Append(text, start, prefix.Length);
                pos = nameStart;
                continue;
            }

            string rawArgs = text.Substring(braceOpen, braceEnd - braceOpen + 1);
            string argsJson = NormalizeGemma4ArgsToJson(rawArgs);
            calls.Add(new ParsedToolCall($"call_{Guid.NewGuid():N}".Substring(0, 14), fnName, argsJson));

            int after = braceEnd + 1;
            if (after < text.Length && text.AsSpan(after).StartsWith(closeTag.AsSpan(), StringComparison.Ordinal))
            {
                after += closeTag.Length;
            }
            pos = after;
        }
        return sb.ToString();
    }

    private static int FindBalancedBraceEnd(string s, int openBraceIdx)
    {
        int depth = 0;
        bool inJsonString = false;
        bool inGemmaString = false;
        bool escaped = false;
        const string gemmaQuote = "<|\"|>";

        for (int i = openBraceIdx; i < s.Length; i++)
        {
            if (inGemmaString)
            {
                if (i + gemmaQuote.Length <= s.Length && s.AsSpan(i, gemmaQuote.Length).SequenceEqual(gemmaQuote.AsSpan()))
                {
                    inGemmaString = false;
                    i += gemmaQuote.Length - 1;
                }
                continue;
            }

            if (inJsonString)
            {
                if (escaped) { escaped = false; continue; }
                if (s[i] == '\\') { escaped = true; continue; }
                if (s[i] == '"') { inJsonString = false; }
                continue;
            }

            if (i + gemmaQuote.Length <= s.Length && s.AsSpan(i, gemmaQuote.Length).SequenceEqual(gemmaQuote.AsSpan()))
            {
                inGemmaString = true;
                i += gemmaQuote.Length - 1;
                continue;
            }

            char c = s[i];
            if (c == '"') { inJsonString = true; continue; }
            if (c == '{') depth++;
            else if (c == '}')
            {
                depth--;
                if (depth == 0) return i;
            }
        }
        return -1;
    }

    private static string NormalizeGemma4ArgsToJson(string rawArgs)
    {
        // Step 1: Convert Gemma4 `<|"|>text<|"|>` delimiters to properly escaped JSON string literals.
        const string marker = "<|\"|>";
        var replaced = new StringBuilder(rawArgs.Length + 16);
        int pos = 0;
        while (pos < rawArgs.Length)
        {
            int start = rawArgs.IndexOf(marker, pos, StringComparison.Ordinal);
            if (start < 0)
            {
                replaced.Append(rawArgs, pos, rawArgs.Length - pos);
                break;
            }
            replaced.Append(rawArgs, pos, start - pos);
            int contentStart = start + marker.Length;
            int end = rawArgs.IndexOf(marker, contentStart, StringComparison.Ordinal);
            if (end < 0)
            {
                replaced.Append(rawArgs, start, rawArgs.Length - start);
                break;
            }
            string inner = rawArgs.Substring(contentStart, end - contentStart);
            replaced.Append('"').Append(EscapeJsonString(inner)).Append('"');
            pos = end + marker.Length;
        }

        // Step 2: String-aware unquoted object-key quoting (never mutates inside "..." string values).
        string candidate = QuoteUnquotedObjectKeysOutsideStrings(replaced.ToString());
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

    private static string QuoteUnquotedObjectKeysOutsideStrings(string text)
    {
        var sb = new StringBuilder(text.Length + 16);
        bool inString = false;
        bool escaped = false;
        bool expectKey = false;

        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (inString)
            {
                sb.Append(c);
                if (escaped) { escaped = false; }
                else if (c == '\\') { escaped = true; }
                else if (c == '"') { inString = false; }
                continue;
            }

            if (c == '"')
            {
                inString = true;
                expectKey = false;
                sb.Append(c);
                continue;
            }

            if (c is '{' or ',')
            {
                expectKey = true;
                sb.Append(c);
                continue;
            }

            if (char.IsWhiteSpace(c))
            {
                sb.Append(c);
                continue;
            }

            if (expectKey && (char.IsLetter(c) || c == '_'))
            {
                int end = i + 1;
                while (end < text.Length && (char.IsLetterOrDigit(text[end]) || text[end] is '_' or '-'))
                    end++;
                int afterWs = end;
                while (afterWs < text.Length && char.IsWhiteSpace(text[afterWs]))
                    afterWs++;

                if (afterWs < text.Length && text[afterWs] == ':')
                {
                    sb.Append('"').Append(text, i, end - i).Append('"');
                    i = end - 1;
                    expectKey = false;
                    continue;
                }
            }

            expectKey = false;
            sb.Append(c);
        }

        return sb.ToString();
    }

    private static void AppendJsonAsGemma4(StringBuilder sb, string jsonRaw)
    {
        try
        {
            using var doc = JsonDocument.Parse(jsonRaw);
            AppendJsonElementAsGemma4(sb, doc.RootElement);
        }
        catch (JsonException)
        {
            sb.Append(jsonRaw);
        }
    }

    private static void AppendJsonElementAsGemma4(StringBuilder sb, JsonElement el)
    {
        switch (el.ValueKind)
        {
            case JsonValueKind.Object:
                sb.Append('{');
                bool firstObj = true;
                foreach (var prop in el.EnumerateObject())
                {
                    if (!firstObj) sb.Append(',');
                    firstObj = false;
                    sb.Append(prop.Name).Append(':');
                    AppendJsonElementAsGemma4(sb, prop.Value);
                }
                sb.Append('}');
                break;
            case JsonValueKind.Array:
                sb.Append('[');
                bool firstArr = true;
                foreach (var item in el.EnumerateArray())
                {
                    if (!firstArr) sb.Append(',');
                    firstArr = false;
                    AppendJsonElementAsGemma4(sb, item);
                }
                sb.Append(']');
                break;
            case JsonValueKind.String:
                sb.Append("<|\"|>").Append(el.GetString()).Append("<|\"|>");
                break;
            default:
                sb.Append(el.GetRawText());
                break;
        }
    }

    private static string NormalizeJsonArgsObject(string? argsJson)
    {
        if (string.IsNullOrWhiteSpace(argsJson)) return "{}";
        try
        {
            using var doc = JsonDocument.Parse(argsJson);
            return doc.RootElement.GetRawText();
        }
        catch (JsonException)
        {
            return "{}";
        }
    }

    /// <summary>
    /// Ensures valid RFC 8259 UTF-16 text for JSON encoding: preserves valid surrogate pairs (e.g. U+1F600)
    /// while replacing unpaired high/low UTF-16 surrogates with U+FFFD so <see cref="Utf8JsonWriter"/> never throws.
    /// </summary>
    public static string SanitizeUtf16ForJson(string? s)
    {
        if (string.IsNullOrEmpty(s)) return s ?? string.Empty;

        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (!char.IsSurrogate(c)) continue;

            if (char.IsHighSurrogate(c) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]))
            {
                i++; // Valid surrogate pair
                continue;
            }

            // Slow path: rebuild replacing only lone surrogates with U+FFFD
            var sb = new StringBuilder(s.Length);
            sb.Append(s, 0, i);
            for (int j = i; j < s.Length; j++)
            {
                char ch = s[j];
                if (char.IsHighSurrogate(ch))
                {
                    if (j + 1 < s.Length && char.IsLowSurrogate(s[j + 1]))
                    {
                        sb.Append(ch).Append(s[j + 1]);
                        j++;
                    }
                    else
                    {
                        sb.Append('\uFFFD');
                    }
                }
                else if (char.IsLowSurrogate(ch))
                {
                    sb.Append('\uFFFD');
                }
                else
                {
                    sb.Append(ch);
                }
            }
            return sb.ToString();
        }

        return s;
    }

    private static string EscapeJsonString(string s)
    {
        string safe = SanitizeUtf16ForJson(s);
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStringValue(safe);
        }
        string quoted = Encoding.UTF8.GetString(ms.GetBuffer(), 0, (int)ms.Length);
        return quoted.Length >= 2 ? quoted.Substring(1, quoted.Length - 2) : safe;
    }
}

/// <summary>
/// Stateful streaming filter modeled after Strix's <c>StreamCtx</c> (<c>strix_server.cpp</c>) that:
/// <list type="bullet">
/// <item>Streams visible prose immediately while buffering partial <c>&lt;tool_call&gt;</c> tag prefixes across token boundaries.</item>
/// <item>Suppresses complete and in-flight <c>&lt;tool_call&gt;...&lt;/tool_call&gt;</c> XML/JSON payloads from streamed delta text.</item>
/// <item>Holds trailing unpaired high UTF-16 surrogates across chunk boundaries so multi-piece emojis emit intact.</item>
/// </list>
/// </summary>
public sealed class StreamingToolCallFilter
{
    private const string OpenTag = "<tool_call>";
    private const string CloseTag = "</tool_call>";

    private readonly bool _filterToolXml;
    private readonly StringBuilder _holdBuf = new(64);
    private readonly StringBuilder _fullRaw = new(512);
    private char _pendingHighSurrogate;
    private bool _inToolCall;

    public bool IsInsideToolCall => _inToolCall;
    public string FullRawText => _fullRaw.ToString();

    public StreamingToolCallFilter(bool filterToolXml = true)
    {
        _filterToolXml = filterToolXml;
    }

    public void Reset()
    {
        _holdBuf.Clear();
        _fullRaw.Clear();
        _pendingHighSurrogate = '\0';
        _inToolCall = false;
    }

    /// <summary>
    /// Feeds a streamed text piece and appends any safe, tool-filtered visible prose to <paramref name="visibleOut"/>.
    /// </summary>
    public void Feed(ReadOnlySpan<char> piece, StringBuilder visibleOut)
    {
        ArgumentNullException.ThrowIfNull(visibleOut);
        if (piece.IsEmpty) return;

        _fullRaw.Append(piece);
        if (!_filterToolXml)
        {
            EmitWithSurrogatePairHold(piece, visibleOut);
            return;
        }

        _holdBuf.Append(piece);
        while (_holdBuf.Length > 0)
        {
            string current = _holdBuf.ToString();
            if (_inToolCall)
            {
                int endIdx = current.IndexOf(CloseTag, StringComparison.Ordinal);
                if (endIdx < 0)
                {
                    int keep = CloseTag.Length - 1;
                    if (_holdBuf.Length > keep)
                    {
                        _holdBuf.Remove(0, _holdBuf.Length - keep);
                    }
                    break;
                }
                _holdBuf.Remove(0, endIdx + CloseTag.Length);
                _inToolCall = false;
            }
            else
            {
                int startIdx = current.IndexOf(OpenTag, StringComparison.Ordinal);
                if (startIdx >= 0)
                {
                    if (startIdx > 0)
                    {
                        EmitWithSurrogatePairHold(current.AsSpan(0, startIdx), visibleOut);
                    }
                    _holdBuf.Remove(0, startIdx + OpenTag.Length);
                    _inToolCall = true;
                }
                else
                {
                    int keep = PartialTagSuffixLength(current, OpenTag);
                    int emitLen = current.Length - keep;
                    if (emitLen > 0)
                    {
                        EmitWithSurrogatePairHold(current.AsSpan(0, emitLen), visibleOut);
                        _holdBuf.Remove(0, emitLen);
                    }
                    break;
                }
            }
        }
    }

    /// <summary>
    /// Flushes any trailing non-tool buffered prose and dangling high surrogate at end of generation.
    /// </summary>
    public void Flush(StringBuilder visibleOut)
    {
        ArgumentNullException.ThrowIfNull(visibleOut);
        if (!_inToolCall && _holdBuf.Length > 0)
        {
            EmitWithSurrogatePairHold(_holdBuf.ToString().AsSpan(), visibleOut);
            _holdBuf.Clear();
        }
        if (_pendingHighSurrogate != '\0')
        {
            visibleOut.Append('\uFFFD');
            _pendingHighSurrogate = '\0';
        }
    }

    private void EmitWithSurrogatePairHold(ReadOnlySpan<char> text, StringBuilder visibleOut)
    {
        if (text.IsEmpty) return;

        int start = 0;
        if (_pendingHighSurrogate != '\0')
        {
            if (char.IsLowSurrogate(text[0]))
            {
                visibleOut.Append(_pendingHighSurrogate).Append(text[0]);
                start = 1;
            }
            else
            {
                visibleOut.Append('\uFFFD');
            }
            _pendingHighSurrogate = '\0';
        }

        if (start >= text.Length) return;

        ReadOnlySpan<char> slice = text.Slice(start);
        if (char.IsHighSurrogate(slice[^1]))
        {
            _pendingHighSurrogate = slice[^1];
            slice = slice.Slice(0, slice.Length - 1);
        }

        if (!slice.IsEmpty)
        {
            visibleOut.Append(OpenAiToolCallHelper.SanitizeUtf16ForJson(slice.ToString()));
        }
    }

    private static int PartialTagSuffixLength(string text, string tag)
    {
        int maxTry = Math.Min(text.Length, tag.Length - 1);
        for (int len = maxTry; len >= 1; len--)
        {
            if (text.AsSpan(text.Length - len, len).SequenceEqual(tag.AsSpan(0, len)))
                return len;
        }
        return 0;
    }
}
