namespace Glacier.Inference.Hardware;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Result and timing metrics from an OpenAI-compatible local NPU sidecar generation request.
/// </summary>
public sealed record NpuSidecarResult(
    string Text,
    string FinishReason,
    string Model,
    string BaseUrl,
    NpuSidecarRuntime Runtime,
    int PromptTokens,
    int GeneratedTokens,
    TimeSpan PromptEvalDuration,
    TimeSpan GenerationDuration,
    TimeSpan TotalDuration)
{
    public double PromptTokensPerSecond =>
        PromptTokens > 0 && PromptEvalDuration.TotalSeconds > 0
            ? PromptTokens / PromptEvalDuration.TotalSeconds
            : 0.0;

    public double GenerationTokensPerSecond =>
        GeneratedTokens > 0 && GenerationDuration.TotalSeconds > 0
            ? GeneratedTokens / GenerationDuration.TotalSeconds
            : (GeneratedTokens > 0 && TotalDuration.TotalSeconds > 0 ? GeneratedTokens / TotalDuration.TotalSeconds : 0.0);
}

internal sealed class NpuChatMessage
{
    [JsonPropertyName("role")]
    public string Role { get; set; } = "user";

    [JsonPropertyName("content")]
    public string Content { get; set; } = string.Empty;
}

internal sealed class NpuStreamOptions
{
    [JsonPropertyName("include_usage")]
    public bool IncludeUsage { get; set; } = true;
}

internal sealed class NpuChatRequest
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("messages")]
    public List<NpuChatMessage> Messages { get; set; } = [];

    [JsonPropertyName("max_tokens")]
    public int MaxTokens { get; set; } = 256;

    [JsonPropertyName("temperature")]
    public float Temperature { get; set; }

    [JsonPropertyName("top_p")]
    public float TopP { get; set; } = 0.9f;

    [JsonPropertyName("stream")]
    public bool Stream { get; set; }

    [JsonPropertyName("stream_options")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NpuStreamOptions? StreamOptions { get; set; }
}

internal sealed class NpuCompletionRequest
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("prompt")]
    public string Prompt { get; set; } = string.Empty;

    [JsonPropertyName("max_tokens")]
    public int MaxTokens { get; set; } = 8;

    [JsonPropertyName("temperature")]
    public float Temperature { get; set; }

    [JsonPropertyName("top_p")]
    public float TopP { get; set; } = 1.0f;

    [JsonPropertyName("stream")]
    public bool Stream { get; set; }
}

internal sealed class NpuUsageInfo
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("completion_tokens")]
    public int CompletionTokens { get; set; }

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; set; }
}

internal sealed class NpuDeltaMessage
{
    [JsonPropertyName("content")]
    public string? Content { get; set; }

    [JsonPropertyName("reasoning_content")]
    public string? ReasoningContent { get; set; }
}

internal sealed class NpuChatChoice
{
    [JsonPropertyName("message")]
    public NpuChatMessage? Message { get; set; }

    [JsonPropertyName("delta")]
    public NpuDeltaMessage? Delta { get; set; }

    [JsonPropertyName("finish_reason")]
    public string? FinishReason { get; set; }
}

internal sealed class NpuCompletionChoice
{
    [JsonPropertyName("text")]
    public string? Text { get; set; }

    [JsonPropertyName("finish_reason")]
    public string? FinishReason { get; set; }
}

internal sealed class NpuChatResponse
{
    [JsonPropertyName("choices")]
    public List<NpuChatChoice>? Choices { get; set; }

    [JsonPropertyName("usage")]
    public NpuUsageInfo? Usage { get; set; }
}

internal sealed class NpuCompletionResponse
{
    [JsonPropertyName("choices")]
    public List<NpuCompletionChoice>? Choices { get; set; }

    [JsonPropertyName("usage")]
    public NpuUsageInfo? Usage { get; set; }
}

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(NpuChatRequest))]
[JsonSerializable(typeof(NpuCompletionRequest))]
[JsonSerializable(typeof(NpuChatResponse))]
[JsonSerializable(typeof(NpuCompletionResponse))]
internal partial class NpuSidecarClientJsonContext : JsonSerializerContext
{
}

/// <summary>
/// Persistent, NativeAOT-compatible OpenAI HTTP client for AMD XDNA 2 / Ryzen AI NPU sidecars
/// (FastFlowLM <c>flm serve</c>, Lemonade Server, or custom OpenAI-compatible local NPU endpoints).
/// </summary>
public sealed class NpuSidecarClient : IDisposable
{
    private readonly HttpClient _http;
    private readonly bool _ownsClient;
    private bool _disposed;

    public string BaseUrl { get; }
    public NpuSidecarRuntime Runtime { get; }

    public NpuSidecarClient(
        string baseUrl,
        NpuSidecarRuntime runtime = NpuSidecarRuntime.Unknown,
        HttpClient? httpClient = null,
        TimeSpan? timeout = null)
    {
        if (string.IsNullOrWhiteSpace(baseUrl))
            throw new ArgumentException("Sidecar base URL is required.", nameof(baseUrl));

        string trimmed = baseUrl.Trim().TrimEnd('/');
        if (trimmed.EndsWith("/v1", StringComparison.OrdinalIgnoreCase))
            trimmed = trimmed[..^3].TrimEnd('/');

        BaseUrl = trimmed;
        Runtime = runtime == NpuSidecarRuntime.Unknown ? InferRuntime(trimmed) : runtime;

        _ownsClient = httpClient == null;
        _http = httpClient ?? new HttpClient(new SocketsHttpHandler
        {
            PooledConnectionLifetime = TimeSpan.FromMinutes(10),
            MaxConnectionsPerServer = 8
        })
        {
            Timeout = timeout ?? TimeSpan.FromSeconds(120)
        };
    }

    /// <summary>
    /// Discovers a live local NPU sidecar (optionally prioritizing <paramref name="explicitUrl"/>) and returns an initialized client plus endpoint metadata.
    /// </summary>
    public static async Task<(NpuSidecarClient Client, NpuSidecarEndpoint Endpoint)> CreateAutoAsync(
        string? explicitUrl = null,
        TimeSpan? probeTimeout = null,
        CancellationToken ct = default)
    {
        var candidates = string.IsNullOrWhiteSpace(explicitUrl)
            ? null
            : NpuSidecarDiscovery.GetDefaultCandidateEndpoints(explicitUrl);

        NpuSidecarEndpoint? endpoint = await NpuSidecarDiscovery.ProbeAsync(
            candidates: candidates,
            perEndpointTimeout: probeTimeout ?? TimeSpan.FromMilliseconds(1500),
            cancellationToken: ct).ConfigureAwait(false);

        if (endpoint == null)
        {
            string targetDesc = string.IsNullOrWhiteSpace(explicitUrl)
                ? "default ports (FLM :52625, Lemonade :8000/:13305)"
                : explicitUrl;
            throw new InvalidOperationException(
                $"No running NPU sidecar found on {targetDesc}. Start 'flm serve <model>' (FastFlowLM) or 'lemonade-server' first.");
        }

        return (new NpuSidecarClient(endpoint.BaseUrl, endpoint.Runtime), endpoint);
    }

    /// <summary>
    /// Runs an SSE-streamed chat completion against <c>/v1/chat/completions</c> so prompt TTFT and decode tok/s are measured directly.
    /// </summary>
    public async Task<NpuSidecarResult> GenerateChatAsync(
        string model,
        string prompt,
        int maxTokens,
        float temperature = 0f,
        float topP = 0.9f,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        var reqPayload = new NpuChatRequest
        {
            Model = model,
            Messages = [new NpuChatMessage { Role = "user", Content = prompt }],
            MaxTokens = Math.Max(1, maxTokens),
            Temperature = temperature,
            TopP = topP,
            Stream = true,
            StreamOptions = new NpuStreamOptions { IncludeUsage = true }
        };

        string reqJson = JsonSerializer.Serialize(reqPayload, NpuSidecarClientJsonContext.Default.NpuChatRequest);
        using var msg = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/v1/chat/completions")
        {
            Content = new StringContent(reqJson, Encoding.UTF8, "application/json")
        };

        long reqStartTimestamp = Stopwatch.GetTimestamp();
        var totalSw = Stopwatch.StartNew();
        using var resp = await _http.SendAsync(msg, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        if (!resp.IsSuccessStatusCode)
        {
            string errBody = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            throw new HttpRequestException($"NPU sidecar returned HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase}): {errBody}");
        }

        var sb = new StringBuilder();
        string finishReason = "stop";
        int promptTokens = 0;
        int completionTokens = 0;
        int streamedChunks = 0;
        bool inReasoning = false;
        long? firstTokenTimestamp = null;

        await using Stream stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var reader = new StreamReader(stream, Encoding.UTF8);

        string? line;
        while ((line = await reader.ReadLineAsync(ct).ConfigureAwait(false)) != null)
        {
            if (string.IsNullOrWhiteSpace(line) || !line.StartsWith("data:", StringComparison.Ordinal))
                continue;

            string data = line.AsSpan(5).Trim().ToString();
            if (data == "[DONE]")
                break;

            NpuChatResponse? chunk;
            try
            {
                chunk = JsonSerializer.Deserialize(data, NpuSidecarClientJsonContext.Default.NpuChatResponse);
            }
            catch (JsonException)
            {
                continue;
            }

            if (chunk == null)
                continue;

            if (chunk.Usage != null)
            {
                if (chunk.Usage.PromptTokens > 0) promptTokens = chunk.Usage.PromptTokens;
                if (chunk.Usage.CompletionTokens > 0) completionTokens = chunk.Usage.CompletionTokens;
            }

            if (chunk.Choices is not { Count: > 0 })
                continue;

            var choice = chunk.Choices[0];
            if (!string.IsNullOrWhiteSpace(choice.FinishReason))
                finishReason = choice.FinishReason;

            string? reasoningPiece = choice.Delta?.ReasoningContent;
            if (!string.IsNullOrEmpty(reasoningPiece))
            {
                firstTokenTimestamp ??= Stopwatch.GetTimestamp();
                streamedChunks++;
                if (!inReasoning)
                {
                    inReasoning = true;
                    EmitChunk("<think>\n", sb, onToken);
                }
                EmitChunk(reasoningPiece, sb, onToken);
            }

            string? contentPiece = choice.Delta?.Content ?? choice.Message?.Content;
            if (!string.IsNullOrEmpty(contentPiece))
            {
                firstTokenTimestamp ??= Stopwatch.GetTimestamp();
                streamedChunks++;
                if (inReasoning)
                {
                    inReasoning = false;
                    EmitChunk("\n</think>\n", sb, onToken);
                }
                EmitChunk(contentPiece, sb, onToken);
            }
        }

        if (inReasoning)
            EmitChunk("\n</think>", sb, onToken);

        totalSw.Stop();

        TimeSpan totalDuration = totalSw.Elapsed;
        TimeSpan promptDuration = firstTokenTimestamp.HasValue
            ? Stopwatch.GetElapsedTime(reqStartTimestamp, firstTokenTimestamp.Value)
            : totalDuration;
        if (promptDuration < TimeSpan.Zero || promptDuration > totalDuration)
            promptDuration = totalDuration;

        TimeSpan genDuration = totalDuration - promptDuration;
        if (genDuration < TimeSpan.Zero)
            genDuration = TimeSpan.Zero;

        int resolvedPromptTokens = promptTokens > 0 ? promptTokens : Math.Max(1, prompt.Length / 4);
        int resolvedGenTokens = completionTokens > 0 ? completionTokens : streamedChunks;

        return new NpuSidecarResult(
            Text: sb.ToString(),
            FinishReason: finishReason,
            Model: model,
            BaseUrl: BaseUrl,
            Runtime: Runtime,
            PromptTokens: resolvedPromptTokens,
            GeneratedTokens: resolvedGenTokens,
            PromptEvalDuration: promptDuration,
            GenerationDuration: genDuration,
            TotalDuration: totalDuration);
    }

    /// <summary>
    /// Executes a non-streaming completion on <c>/v1/completions</c> (used for <c>--raw</c> runs and fast NPU speculative draft proposals).
    /// </summary>
    public async Task<NpuSidecarResult> CompleteAsync(
        string model,
        string prompt,
        int maxTokens,
        float temperature = 0f,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        var reqPayload = new NpuCompletionRequest
        {
            Model = model,
            Prompt = prompt,
            MaxTokens = Math.Max(1, maxTokens),
            Temperature = temperature,
            TopP = 1.0f,
            Stream = false
        };

        string reqJson = JsonSerializer.Serialize(reqPayload, NpuSidecarClientJsonContext.Default.NpuCompletionRequest);
        using var msg = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/v1/completions")
        {
            Content = new StringContent(reqJson, Encoding.UTF8, "application/json")
        };

        var sw = Stopwatch.StartNew();
        using var resp = await _http.SendAsync(msg, HttpCompletionOption.ResponseContentRead, ct).ConfigureAwait(false);
        string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        sw.Stop();

        if (!resp.IsSuccessStatusCode)
            throw new HttpRequestException($"NPU sidecar returned HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase}): {body}");

        var parsed = JsonSerializer.Deserialize(body, NpuSidecarClientJsonContext.Default.NpuCompletionResponse);
        string text = parsed?.Choices is { Count: > 0 } ? (parsed.Choices[0].Text ?? string.Empty) : string.Empty;
        string finish = parsed?.Choices is { Count: > 0 } && !string.IsNullOrWhiteSpace(parsed.Choices[0].FinishReason)
            ? parsed.Choices[0].FinishReason!
            : "stop";

        int pTok = parsed?.Usage?.PromptTokens > 0 ? parsed.Usage.PromptTokens : Math.Max(1, prompt.Length / 4);
        int gTok = parsed?.Usage?.CompletionTokens > 0 ? parsed.Usage.CompletionTokens : Math.Max(1, Math.Min(maxTokens, (text.Length + 3) / 4));

        return new NpuSidecarResult(
            Text: text,
            FinishReason: finish,
            Model: model,
            BaseUrl: BaseUrl,
            Runtime: Runtime,
            PromptTokens: pTok,
            GeneratedTokens: gTok,
            PromptEvalDuration: TimeSpan.Zero,
            GenerationDuration: sw.Elapsed,
            TotalDuration: sw.Elapsed);
    }

    /// <summary>
    /// Returns raw completion text from <c>/v1/completions</c>.
    /// </summary>
    public async Task<string> CompleteRawAsync(
        string model,
        string prompt,
        int maxTokens,
        float temperature = 0f,
        CancellationToken ct = default)
    {
        NpuSidecarResult res = await CompleteAsync(model, prompt, maxTokens, temperature, ct).ConfigureAwait(false);
        return res.Text;
    }

    private static void EmitChunk(string piece, StringBuilder sb, Action<string>? onToken)
    {
        sb.Append(piece);
        onToken?.Invoke(piece);
    }

    private static NpuSidecarRuntime InferRuntime(string url)
    {
        if (Uri.TryCreate(url, UriKind.Absolute, out Uri? uri))
        {
            return uri.Port switch
            {
                52625 => NpuSidecarRuntime.FastFlowLM,
                8000 or 13305 => NpuSidecarRuntime.LemonadeServer,
                _ => NpuSidecarRuntime.CustomOpenAi
            };
        }
        return NpuSidecarRuntime.CustomOpenAi;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_ownsClient)
            _http.Dispose();
    }
}
