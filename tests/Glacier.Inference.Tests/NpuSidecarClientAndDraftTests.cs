namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Hardware;
using Glacier.Inference.Tokenizer;
using Xunit;

public sealed class NpuSidecarClientAndDraftTests
{
    private sealed class MockHttpHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, string?, HttpResponseMessage> _responder;

        public List<(Uri? Uri, string? Body)> Requests { get; } = [];

        public MockHttpHandler(Func<HttpRequestMessage, string?, HttpResponseMessage> responder)
        {
            _responder = responder;
        }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string? body = request.Content != null
                ? await request.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false)
                : null;
            Requests.Add((request.RequestUri, body));
            return _responder(request, body);
        }
    }

    private static BpeTokenizer CreateTestTokenizer()
    {
        var vocab = new List<string>
        {
            "<unk>", "<s>", "</s>",
            "h", "e", "l", "o", "w", "r", "d", "!",
            "\u0120", "he", "ll", "lo", "hello", "\u0120w", "\u0120wo", "\u0120wor", "\u0120world"
        };
        var merges = new[]
        {
            "h e", "l l", "l o", "he ll", "hell o", "h ello",
            "he llo", "hel lo", "h e", "he ll",
            "\u0120 w", "\u0120w o", "\u0120wo r", "\u0120wor l", "\u0120worl d",
            "l o"
        };
        // Explicit deterministic GPT-2 byte-level merges for "hello" and " world"
        var cleanMerges = new[]
        {
            "h e",
            "l o",
            "he l",
            "hel lo",
            "l l",
            "he ll",
            "hell o",
            "\u0120 w",
            "\u0120w o",
            "\u0120wo r",
            "\u0120wor l",
            "\u0120worl d"
        };
        // Add intermediate merged tokens so BpeTokenizer produces "hello" + " world" cleanly
        vocab.Add("hel");
        vocab.Add("hell");
        vocab.Add("\u0120worl");
        return new BpeTokenizer(vocab, cleanMerges, isSentencePiece: false, eosTokenId: 2, bosTokenId: 1);
    }

    [Fact]
    public async Task NpuSidecarClient_GenerateChatAsync_ParsesStreamingSseAndUsage()
    {
        string sseBody =
            "data: {\"choices\":[{\"delta\":{\"content\":\"CPU\"}}]}\n\n" +
            "data: {\"choices\":[{\"delta\":{\"content\":\" cache\"}}]}\n\n" +
            "data: {\"choices\":[{\"delta\":{\"content\":\" speeds reads.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":4,\"total_tokens\":18}}\n\n" +
            "data: [DONE]\n\n";

        using var handler = new MockHttpHandler((req, body) =>
        {
            Assert.Equal("/v1/chat/completions", req.RequestUri?.AbsolutePath);
            using var doc = JsonDocument.Parse(body!);
            Assert.Equal("qwen3.5:4b", doc.RootElement.GetProperty("model").GetString());
            Assert.True(doc.RootElement.GetProperty("stream").GetBoolean());
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(sseBody, Encoding.UTF8, "text/event-stream")
            };
        });

        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625/v1", NpuSidecarRuntime.FastFlowLM, httpClient: http);

        var streamed = new List<string>();
        NpuSidecarResult result = await client.GenerateChatAsync(
            "qwen3.5:4b",
            "What is a CPU cache?",
            maxTokens: 64,
            temperature: 0f,
            onToken: streamed.Add);

        Assert.Equal("CPU cache speeds reads.", result.Text);
        Assert.Equal(["CPU", " cache", " speeds reads."], streamed);
        Assert.Equal("stop", result.FinishReason);
        Assert.Equal("http://127.0.0.1:52625", result.BaseUrl);
        Assert.Equal(NpuSidecarRuntime.FastFlowLM, result.Runtime);
        Assert.Equal(14, result.PromptTokens);
        Assert.Equal(4, result.GeneratedTokens);
        Assert.True(result.TotalDuration >= TimeSpan.Zero);
    }

    [Fact]
    public async Task NpuSidecarClient_CompleteRawAsync_PostsOpenAiCompletionsAndReturnsText()
    {
        const string json = """
            {
              "choices": [
                { "text": " world", "finish_reason": "length" }
              ],
              "usage": { "prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3 }
            }
            """;

        using var handler = new MockHttpHandler((req, body) =>
        {
            Assert.Equal("/v1/completions", req.RequestUri?.AbsolutePath);
            using var doc = JsonDocument.Parse(body!);
            Assert.Equal("qwen3.5:0.8b", doc.RootElement.GetProperty("model").GetString());
            Assert.Equal("hello", doc.RootElement.GetProperty("prompt").GetString());
            Assert.Equal(4, doc.RootElement.GetProperty("max_tokens").GetInt32());
            Assert.False(doc.RootElement.GetProperty("stream").GetBoolean());

            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM, httpClient: http);

        string text = await client.CompleteRawAsync("qwen3.5:0.8b", "hello", maxTokens: 4, temperature: 0f);
        Assert.Equal(" world", text);
    }

    [Fact]
    public void NpuSidecarDraftProvider_Draft_BpeBoundaryTokenizationAndVerification()
    {
        BpeTokenizer tokenizer = CreateTestTokenizer();
        int[] promptIds = tokenizer.Encode("hello");

        const string json = """{"choices":[{"text":" world","finish_reason":"length"}]}""";
        using var handler = new MockHttpHandler((_, body) =>
        {
            using var doc = JsonDocument.Parse(body!);
            Assert.Equal("hello", doc.RootElement.GetProperty("prompt").GetString());
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM, httpClient: http);
        using var provider = new NpuSidecarDraftProvider(client, "qwen3.5:0.8b", tokenizer, ownsClient: false);

        Span<int> draftIds = stackalloc int[4];
        int drafted = provider.Draft(promptIds, maxDraftTokens: 4, draftIds);

        Assert.True(drafted >= 1);
        string decodedDraft = tokenizer.Decode(draftIds[..drafted]);
        Assert.Equal(" world", decodedDraft);
        Assert.Equal(1, provider.TotalRounds);
        Assert.Equal(0, provider.FailedRounds);

        provider.OnVerificationResult(drafted, drafted, 20.0);
        Assert.Equal(drafted, provider.TotalDraftedTokens);
        Assert.Equal(drafted, provider.TotalAcceptedTokens);
    }

    [Fact]
    public void NpuSidecarDraftProvider_CircuitBreaker_BacksOffOnHttpErrorAndZeroAcceptance()
    {
        BpeTokenizer tokenizer = CreateTestTokenizer();
        int[] promptIds = tokenizer.Encode("hello");

        int callCount = 0;
        using var handler = new MockHttpHandler((_, _) =>
        {
            callCount++;
            return new HttpResponseMessage(HttpStatusCode.InternalServerError)
            {
                Content = new StringContent("error", Encoding.UTF8, "text/plain")
            };
        });

        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM, httpClient: http);
        using var provider = new NpuSidecarDraftProvider(client, "qwen3.5:0.8b", tokenizer, cooldownRoundsOnFailure: 3);

        Span<int> buf = stackalloc int[4];
        // First call fails and trips 3-round cooldown
        Assert.Equal(0, provider.Draft(promptIds, 4, buf));
        Assert.Equal(1, callCount);
        Assert.Equal(1, provider.FailedRounds);
        Assert.Equal(1, provider.CircuitBreakerTrips);

        // Next 3 calls are skipped without HTTP calls
        Assert.Equal(0, provider.Draft(promptIds, 4, buf));
        Assert.Equal(0, provider.Draft(promptIds, 4, buf));
        Assert.Equal(0, provider.Draft(promptIds, 4, buf));
        Assert.Equal(1, callCount);

        // Reset clears cooldown immediately
        provider.Reset();
        Assert.Equal(0, provider.Draft(promptIds, 4, buf));
        Assert.Equal(2, callCount);

        // Zero-acceptance rolling window (4 rounds x 4 drafted = 16 drafted, 0 accepted) trips cooldown
        provider.Reset();
        for (int r = 0; r < 4; r++)
            provider.OnVerificationResult(draftedCount: 4, acceptedCount: 0, roundElapsedMs: 10.0);
        Assert.Equal(3, provider.CircuitBreakerTrips);
        Assert.Equal(0, provider.Draft(promptIds, 4, buf));
        Assert.Equal(2, callCount);
    }

    [Fact]
    public void NpuDiscovery_LinuxSysfsTelemetryFormat_PreservesBaseAndAppendsMetadata()
    {
        ulong ram48Gb = 48UL * 1024 * 1024 * 1024;
        var dev = DeviceManager.ParseNpuHardwareId(@"PCI\VEN_1022&DEV_17F0", ram48Gb, index: 1);
        Assert.NotNull(dev);

        string enriched = DeviceManager.FormatNpuLinuxTelemetryNotes(
            dev.SafetyNotes,
            vbnv: "NPU Strix",
            fwVersion: "1.1.2.64",
            devNode: "/dev/accel/accel0");

        Assert.Contains("AMD XDNA 2 NPU", enriched, StringComparison.Ordinal);
        Assert.Contains("vbnv=NPU Strix", enriched, StringComparison.Ordinal);
        Assert.Contains("fw=1.1.2.64", enriched, StringComparison.Ordinal);
        Assert.Contains("node=/dev/accel/accel0", enriched, StringComparison.Ordinal);

        string unchanged = DeviceManager.FormatNpuLinuxTelemetryNotes(dev.SafetyNotes, null, "  ", null);
        Assert.Equal(dev.SafetyNotes, unchanged);
    }
}
