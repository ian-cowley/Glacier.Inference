namespace Glacier.Inference.Tests;

using System.Collections.Generic;
using System.Text.Json;
using Glacier.Inference.Engine;
using Xunit;

[Trait("Category", "Smoke")]
public sealed class OpenAiToolCallHelperTests
{
    private const string WeatherToolsJson = """
        [
          {
            "type": "function",
            "function": {
              "name": "get_weather",
              "description": "Get the current weather for a city",
              "parameters": {
                "type": "object",
                "properties": {
                  "location": { "type": "string" }
                },
                "required": ["location"]
              }
            }
          }
        ]
        """;

    [Fact]
    public void BuildToolSystemPrompt_RespectsAutoNoneRequiredAndNamedChoice()
    {
        using var doc = JsonDocument.Parse(WeatherToolsJson);

        string? autoPrompt = OpenAiToolCallHelper.BuildToolSystemPrompt(doc.RootElement, "auto");
        Assert.NotNull(autoPrompt);
        Assert.Contains("get_weather", autoPrompt);
        Assert.Contains("<tool_call>", autoPrompt);

        Assert.Null(OpenAiToolCallHelper.BuildToolSystemPrompt(doc.RootElement, "none"));

        string? reqPrompt = OpenAiToolCallHelper.BuildToolSystemPrompt(doc.RootElement, "required");
        Assert.NotNull(reqPrompt);
        Assert.Contains("MUST call at least one", reqPrompt);

        string? namedPrompt = OpenAiToolCallHelper.BuildToolSystemPrompt(doc.RootElement, "get_weather");
        Assert.NotNull(namedPrompt);
        Assert.Contains("MUST call the tool named \"get_weather\"", namedPrompt);
    }

    [Fact]
    public void ExtractToolCalls_ParsesXmlPipeGemma4AndPlainText()
    {
        // 1. Standard XML tool call
        string xml = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Tokyo\"}}\n</tool_call>";
        var (cleanXml, callsXml) = OpenAiToolCallHelper.ExtractToolCalls(xml);
        Assert.Equal("Let me check.", cleanXml);
        Assert.Single(callsXml);
        Assert.Equal("get_weather", callsXml[0].Name);
        Assert.Contains("Tokyo", callsXml[0].ArgumentsJson);

        // 2. Multiple pipe tool calls
        string multi = "<|tool_call|>{\"name\":\"a\",\"arguments\":{\"x\":1}}<|/tool_call|>\n<|tool_call|>{\"name\":\"b\",\"arguments\":{\"y\":2}}<|/tool_call|>";
        var (cleanMulti, callsMulti) = OpenAiToolCallHelper.ExtractToolCalls(multi);
        Assert.Equal(string.Empty, cleanMulti);
        Assert.Equal(2, callsMulti.Count);
        Assert.Equal("a", callsMulti[0].Name);
        Assert.Equal("b", callsMulti[1].Name);

        // 3. Gemma 4 call syntax
        string gemma4 = "<|channel>thought\n<channel|><|call>call:get_weather{location:<|\"|>Paris<|\"|>}<call|>";
        var (cleanG4, callsG4) = OpenAiToolCallHelper.ExtractToolCalls(gemma4);
        Assert.Equal(string.Empty, cleanG4);
        Assert.Single(callsG4);
        Assert.Equal("get_weather", callsG4[0].Name);
        using (var argDoc = JsonDocument.Parse(callsG4[0].ArgumentsJson))
        {
            Assert.Equal("Paris", argDoc.RootElement.GetProperty("location").GetString());
        }

        // 4. Plain text
        var (cleanPlain, callsPlain) = OpenAiToolCallHelper.ExtractToolCalls("Photosynthesis converts sunlight into chemical energy.");
        Assert.Equal("Photosynthesis converts sunlight into chemical energy.", cleanPlain);
        Assert.Empty(callsPlain);
    }

    [Fact]
    public void StreamingToolCallFilter_SuppressesSplitXmlTagsAndPreservesSurrogatePairs()
    {
        var filter = new StreamingToolCallFilter(filterToolXml: true);
        var visible = new System.Text.StringBuilder();

        // Emoji split across two chunks (\uD83D then \uDE00), plus "<tool_call>" split across "<too" and "l_call>"!
        string[] chunks =
        [
            "Checking weather \uD83D",
            "\uDE00 now.<too",
            "l_call>\n<function=get_weather>\n<parameter=location>\nLondon",
            "\n</parameter>\n</function>\n</tool_",
            "call> Done!"
        ];

        foreach (string c in chunks)
        {
            filter.Feed(c, visible);
        }
        filter.Flush(visible);

        Assert.Equal("Checking weather \uD83D\uDE00 now. Done!", visible.ToString());
        var (content, _, calls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(filter.FullRawText);
        Assert.Equal("Checking weather \uD83D\uDE00 now. Done!", content);
        Assert.Single(calls);
        Assert.Equal("get_weather", calls[0].Name);
        using var args = JsonDocument.Parse(calls[0].ArgumentsJson);
        Assert.Equal("London", args.RootElement.GetProperty("location").GetString());
    }

    [Fact]
    public void ExtractToolCalls_ToleratesTruncatedToolCallTagAndUnpairedSurrogates()
    {
        // Truncated closing </tool_call> after </function>, plus valid surrogate pair AND lone surrogates
        string raw = "Hi\n<tool_call>\n<function=search>\n<parameter=q>\nhello \uD83D\uDE00 bad:\uD800end\uDC00\n</parameter>\n</function>";
        var (content, _, calls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(raw);
        Assert.Equal("Hi", content);
        Assert.Single(calls);
        Assert.Equal("search", calls[0].Name);

        using var args = JsonDocument.Parse(calls[0].ArgumentsJson);
        string? q = args.RootElement.GetProperty("q").GetString();
        Assert.NotNull(q);
        Assert.Contains("\uD83D\uDE00", q);
        Assert.Contains("\uFFFD", q);
        Assert.Equal("hello \uD83D\uDE00 bad:\uFFFDend\uFFFD", q);
    }
}
