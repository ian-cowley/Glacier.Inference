using System.Collections.Generic;
using System.Text.Json;
using Glacier.Inference.Engine;
using Glacier.Inference.Tokenizer;
using Xunit;

namespace Glacier.Inference.Tests;

[Trait("Category", "Smoke")]
public class ToolCallingAndReasoningTests
{
    [Fact]
    public void BpeTokenizer_Gemma4Turn_DoesNotStopOnToolCallOpeningAndRespectsThinkingMode()
    {
        var vocab = new[]
        {
            "<bos>", "<eos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>",
            "<|think|>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
            "<|tool_response>", "<tool_response|>", "Hello", "world"
        };
        var tok = new BpeTokenizer(vocab, eosTokenId: 1, bosTokenId: 0);

        Assert.True(tok.HasGemma4Turns);
        Assert.True(tok.TryGetTokenId("<|tool_call>", out int tcId));
        Assert.False(tok.IsStopToken(tcId));
        Assert.True(tok.TryGetTokenId("<|tool_response>", out int trId));
        Assert.True(tok.IsStopToken(trId));
        Assert.True(tok.IsStopToken(1)); // <eos>
        Assert.True(tok.IsStopToken(3)); // <turn|>

        var msgs = new List<(string Role, string Content)> { ("user", "Hi") };
        string nonThink = tok.FormatConversation(msgs, thinkingMode: false);
        Assert.EndsWith("<|turn>model\n<|channel>thought\n<channel|>", nonThink);
        Assert.DoesNotContain("<|think|>", nonThink);

        string withThink = tok.FormatConversation(msgs, thinkingMode: true);
        Assert.Contains("<|think|>\n", withThink);
        Assert.EndsWith("<|turn>model\n", withThink);
    }

    [Fact]
    public void ExtractToolCallsAndReasoning_ParsesQwenXmlAndStripsThinkingBlocks()
    {
        string raw = "<think>User wants get_weather({\"city\":\"London\"}) inside <tool_call><function=bad><parameter=x>1</parameter></function></tool_call></think>\n" +
                     "<tool_call>\n<function=lookup_metrics>\n<parameter=service>api</parameter>\n<parameter=filters>{\"env\":\"prod\"}</parameter>\n</function>\n</tool_call>\n" +
                     "<tool_call>\n<function=lookup_metrics>\n<parameter=service>auth</parameter>\n<parameter=filters>{\"env\":\"staging\"}</parameter>\n</function>\n</tool_call>";

        var (content, reasoning, calls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(raw);

        Assert.Contains("get_weather", reasoning);
        Assert.Equal(string.Empty, content);
        Assert.Equal(2, calls.Count);
        Assert.Equal("lookup_metrics", calls[0].Name);
        Assert.Equal("{\"service\":\"api\",\"filters\":{\"env\":\"prod\"}}", calls[0].ArgumentsJson);
        Assert.Equal("{\"service\":\"auth\",\"filters\":{\"env\":\"staging\"}}", calls[1].ArgumentsJson);
    }

    [Fact]
    public void ExtractToolCallsAndReasoning_ParsesGemma4NestedObjectsWithoutMutatingStrings()
    {
        string raw = "<|channel>thought\nLet me call both.<channel|>" +
                     "<|tool_call>call:deploy{service:<|\"|>web,port:8080,meta:{a:1}<|\"|>,config:{replicas:2,tags:[<|\"|>blue<|\"|>]}}<tool_call|>";

        var (content, reasoning, calls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(raw);

        Assert.Equal("Let me call both.", reasoning);
        Assert.Equal(string.Empty, content);
        Assert.Single(calls);
        Assert.Equal("deploy", calls[0].Name);

        using var doc = JsonDocument.Parse(calls[0].ArgumentsJson);
        Assert.Equal("web,port:8080,meta:{a:1}", doc.RootElement.GetProperty("service").GetString());
        Assert.Equal(2, doc.RootElement.GetProperty("config").GetProperty("replicas").GetInt32());
    }

    [Fact]
    public void ExtractToolCallsAndReasoning_ParsesParallelArrayInSingleBlock()
    {
        string raw = "<tool_call>[{\"name\":\"a\",\"arguments\":{\"x\":1}},{\"name\":\"b\",\"arguments\":{\"y\":2}}]</tool_call>";
        var (_, _, calls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(raw);
        Assert.Equal(2, calls.Count);
        Assert.Equal("a", calls[0].Name);
        Assert.Equal("b", calls[1].Name);
    }

    [Fact]
    public void ExtractToolCallsAndReasoning_ParsesQwenXmlTypedNumbersBooleansAndSchemaStrings()
    {
        string toolsJson = """
        [
          {
            "type": "function",
            "function": {
              "name": "deploy_service",
              "parameters": {
                "type": "object",
                "properties": {
                  "window_minutes": { "type": "integer" },
                  "offset": { "type": "integer" },
                  "ratio": { "type": "number" },
                  "auto_rollback": { "type": "boolean" },
                  "dry_run": { "type": "boolean" },
                  "optional_note": { "type": "string" },
                  "confirmation_token": { "type": "string" },
                  "flag": { "type": "string" },
                  "pin": { "type": "string" },
                  "release_date": { "type": "string" },
                  "version": { "type": "string" },
                  "latency": { "type": "string" },
                  "stages": { "type": "array" },
                  "meta": { "type": "object" }
                }
              }
            }
          }
        ]
        """;
        using var toolsDoc = JsonDocument.Parse(toolsJson);

        string raw = """
        <tool_call>
        <function=deploy_service>
        <parameter=window_minutes>15</parameter>
        <parameter=offset>-42</parameter>
        <parameter=ratio>3.14</parameter>
        <parameter=auto_rollback>True</parameter>
        <parameter=dry_run>False</parameter>
        <parameter=empty_val>null</parameter>
        <parameter=confirmation_token>12345</parameter>
        <parameter=flag>True</parameter>
        <parameter=pin>007</parameter>
        <parameter=release_date>2026-12-03</parameter>
        <parameter=version>1.2.3</parameter>
        <parameter=latency>15ms</parameter>
        <parameter=stages>[{"percent":10},{"percent":100}]</parameter>
        <parameter=meta>{"env":"prod"}</parameter>
        </function>
        </tool_call>
        """;

        var (_, _, calls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(raw, toolsDoc.RootElement);
        Assert.Single(calls);
        Assert.Equal("deploy_service", calls[0].Name);

        using var argsDoc = JsonDocument.Parse(calls[0].ArgumentsJson);
        var root = argsDoc.RootElement;
        Assert.Equal(JsonValueKind.Number, root.GetProperty("window_minutes").ValueKind);
        Assert.Equal(15, root.GetProperty("window_minutes").GetInt32());
        Assert.Equal(-42, root.GetProperty("offset").GetInt32());
        Assert.Equal(3.14, root.GetProperty("ratio").GetDouble(), 4);
        Assert.Equal(JsonValueKind.True, root.GetProperty("auto_rollback").ValueKind);
        Assert.Equal(JsonValueKind.False, root.GetProperty("dry_run").ValueKind);
        Assert.Equal(JsonValueKind.Null, root.GetProperty("empty_val").ValueKind);
        Assert.Equal(JsonValueKind.Array, root.GetProperty("stages").ValueKind);
        Assert.Equal(JsonValueKind.Object, root.GetProperty("meta").ValueKind);

        // Schema "type": "string" overrides keep numeric/boolean-like values as strings
        Assert.Equal(JsonValueKind.String, root.GetProperty("confirmation_token").ValueKind);
        Assert.Equal("12345", root.GetProperty("confirmation_token").GetString());
        Assert.Equal(JsonValueKind.String, root.GetProperty("flag").ValueKind);
        Assert.Equal("True", root.GetProperty("flag").GetString());

        // Without schema hint, non-JSON tokens (leading zeros, dates, semver, suffixes) stay strings
        var (_, _, noSchemaCalls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(raw);
        using var noSchemaDoc = JsonDocument.Parse(noSchemaCalls[0].ArgumentsJson);
        var nsRoot = noSchemaDoc.RootElement;
        Assert.Equal("007", nsRoot.GetProperty("pin").GetString());
        Assert.Equal("2026-12-03", nsRoot.GetProperty("release_date").GetString());
        Assert.Equal("1.2.3", nsRoot.GetProperty("version").GetString());
        Assert.Equal("15ms", nsRoot.GetProperty("latency").GetString());
        Assert.Equal(JsonValueKind.True, nsRoot.GetProperty("auto_rollback").ValueKind);
        Assert.Equal(15, nsRoot.GetProperty("window_minutes").GetInt32());
    }
}
