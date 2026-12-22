namespace Glacier.Inference.Hardware;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.Http.Headers;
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
    TimeSpan TotalDuration,
    FlmPrefixCacheMetrics? PrefixCache = null,
    NpuServerTimingMetrics? ServerTiming = null)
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

internal sealed class NpuFlmPrefixSavedSlotDto
{
    [JsonPropertyName("slot")]
    public int Slot { get; set; }

    [JsonPropertyName("slot_type")]
    public string? SlotType { get; set; }

    [JsonPropertyName("tokens")]
    public int Tokens { get; set; }

    [JsonPropertyName("kv_from")]
    public int KvFrom { get; set; }

    [JsonPropertyName("bytes")]
    public long Bytes { get; set; }
}

internal sealed class NpuFlmPrefixCacheDto
{
    [JsonPropertyName("lookup")]
    public string? Lookup { get; set; }

    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("matched_tokens")]
    public int MatchedTokens { get; set; }

    [JsonPropertyName("miss_reason")]
    public string? MissReason { get; set; }

    [JsonPropertyName("saved")]
    public List<NpuFlmPrefixSavedSlotDto>? Saved { get; set; }

    [JsonPropertyName("dropped")]
    public int Dropped { get; set; }

    [JsonPropertyName("slots_used")]
    public int SlotsUsed { get; set; }

    [JsonPropertyName("slots_max")]
    public int SlotsMax { get; set; }

    [JsonPropertyName("bytes_used")]
    public long BytesUsed { get; set; }

    [JsonPropertyName("bytes_budget")]
    public long BytesBudget { get; set; }

    [JsonPropertyName("end_snapshots")]
    public JsonElement? EndSnapshots { get; set; }

    [JsonPropertyName("hint")]
    public string? Hint { get; set; }

    // Legacy fallback field names
    [JsonPropertyName("hit_tokens")]
    public int HitTokens { get; set; }

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; set; }
}

internal sealed class NpuPromptTokensDetailsDto
{
    [JsonPropertyName("cached_tokens")]
    public int CachedTokens { get; set; }
}

internal sealed class NpuUsageInfo
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("prompt_tokens_details")]
    public NpuPromptTokensDetailsDto? PromptTokensDetails { get; set; }

    [JsonPropertyName("completion_tokens")]
    public int CompletionTokens { get; set; }

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; set; }

    [JsonPropertyName("load_duration")]
    public double? LoadDuration { get; set; }

    [JsonPropertyName("prefill_duration_ttft")]
    public double? PrefillDurationTtft { get; set; }

    [JsonPropertyName("decoding_duration")]
    public double? DecodingDuration { get; set; }

    [JsonPropertyName("prefill_speed_tps")]
    public double? PrefillSpeedTps { get; set; }

    [JsonPropertyName("decoding_speed_tps")]
    public double? DecodingSpeedTps { get; set; }

    [JsonPropertyName("kv_token_occupancy_rate_percentage")]
    public double? KvTokenOccupancyRatePercentage { get; set; }

    [JsonPropertyName("flm_prefix_cache")]
    public NpuFlmPrefixCacheDto? FlmPrefixCache { get; set; }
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

internal sealed class NpuEmbeddingRequest
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("input")]
    public List<string> Input { get; set; } = [];

    [JsonPropertyName("dimensions")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? Dimensions { get; set; }
}

internal sealed class NpuEmbeddingItemDto
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("embedding")]
    public float[]? Embedding { get; set; }
}

internal sealed class NpuEmbeddingResponse
{
    [JsonPropertyName("model")]
    public string? Model { get; set; }

    [JsonPropertyName("data")]
    public List<NpuEmbeddingItemDto>? Data { get; set; }

    [JsonPropertyName("usage")]
    public NpuUsageInfo? Usage { get; set; }
}

internal sealed class NpuRerankRequest
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("query")]
    public string Query { get; set; } = string.Empty;

    [JsonPropertyName("documents")]
    public List<string> Documents { get; set; } = [];

    [JsonPropertyName("top_n")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? TopN { get; set; }

    [JsonPropertyName("return_documents")]
    public bool ReturnDocuments { get; set; }

    [JsonPropertyName("instruction")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Instruction { get; set; }
}

internal sealed class NpuRerankDocumentDto
{
    [JsonPropertyName("text")]
    public string? Text { get; set; }
}

internal sealed class NpuRerankItemDto
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("relevance_score")]
    public double RelevanceScore { get; set; }

    [JsonPropertyName("document")]
    public NpuRerankDocumentDto? Document { get; set; }
}

internal sealed class NpuRerankResponse
{
    [JsonPropertyName("model")]
    public string? Model { get; set; }

    [JsonPropertyName("results")]
    public List<NpuRerankItemDto>? Results { get; set; }

    [JsonPropertyName("usage")]
    public NpuUsageInfo? Usage { get; set; }
}

internal sealed class NpuTranscriptionResponse
{
    [JsonPropertyName("text")]
    public string? Text { get; set; }

    [JsonPropertyName("language")]
    public string? Language { get; set; }

    [JsonPropertyName("duration")]
    public double? Duration { get; set; }
}

internal sealed class NpuFlmDeviceEntryDto
{
    [JsonPropertyName("device")]
    public string? Device { get; set; }

    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("utilization_percent")]
    public double? UtilizationPercent { get; set; }

    [JsonPropertyName("own_utilization_percent")]
    public double? OwnUtilizationPercent { get; set; }

    [JsonPropertyName("memory_shared_bytes")]
    public long? MemorySharedBytes { get; set; }

    [JsonPropertyName("memory_dedicated_bytes")]
    public long? MemoryDedicatedBytes { get; set; }
}

internal sealed class NpuFlmServerStateDto
{
    [JsonPropertyName("accelerator_busy")]
    public bool AcceleratorBusy { get; set; }

    [JsonPropertyName("queued_requests")]
    public int QueuedRequests { get; set; }
}

internal sealed class NpuFlmDevicesResponse
{
    [JsonPropertyName("devices")]
    public List<NpuFlmDeviceEntryDto>? Devices { get; set; }

    [JsonPropertyName("system_memory_available_bytes")]
    public long? SystemMemoryAvailableBytes { get; set; }

    [JsonPropertyName("sampled_at")]
    public string? SampledAt { get; set; }

    [JsonPropertyName("server")]
    public NpuFlmServerStateDto? Server { get; set; }
}

internal sealed class NpuStatusResponse
{
    [JsonPropertyName("npu_available")]
    public bool NpuAvailable { get; set; }

    [JsonPropertyName("active_requests")]
    public int ActiveRequests { get; set; }

    [JsonPropertyName("message")]
    public string? Message { get; set; }
}

internal sealed class NpuVersionResponse
{
    [JsonPropertyName("version")]
    public string? Version { get; set; }

    [JsonPropertyName("runtime")]
    public string? Runtime { get; set; }
}

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(NpuChatRequest))]
[JsonSerializable(typeof(NpuCompletionRequest))]
[JsonSerializable(typeof(NpuChatResponse))]
[JsonSerializable(typeof(NpuCompletionResponse))]
[JsonSerializable(typeof(NpuEmbeddingRequest))]
[JsonSerializable(typeof(NpuEmbeddingResponse))]
[JsonSerializable(typeof(NpuRerankRequest))]
[JsonSerializable(typeof(NpuRerankResponse))]
[JsonSerializable(typeof(NpuTranscriptionResponse))]
[JsonSerializable(typeof(NpuFlmDevicesResponse))]
[JsonSerializable(typeof(NpuStatusResponse))]
[JsonSerializable(typeof(NpuVersionResponse))]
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
    /// FastFlowLM v1.0.17 note: chat-templated prompts MUST use <c>/v1/chat/completions</c>; <c>/v1/completions</c> is strictly raw prompt continuation.
    /// </summary>
    public Task<NpuSidecarResult> GenerateChatAsync(
        string model,
        string prompt,
        int maxTokens,
        float temperature = 0f,
        float topP = 0.9f,
        Action<string>? onToken = null,
        CancellationToken ct = default) =>
        GenerateChatAsync(model, systemPrompt: null, userPrompt: prompt, maxTokens, temperature, topP, onToken, ct);

    /// <summary>
    /// Runs an SSE-streamed chat completion with an optional system message against <c>/v1/chat/completions</c>.
    /// </summary>
    public async Task<NpuSidecarResult> GenerateChatAsync(
        string model,
        string? systemPrompt,
        string userPrompt,
        int maxTokens,
        float temperature = 0f,
        float topP = 0.9f,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        var messages = new List<NpuChatMessage>(2);
        if (!string.IsNullOrWhiteSpace(systemPrompt))
            messages.Add(new NpuChatMessage { Role = "system", Content = systemPrompt });
        messages.Add(new NpuChatMessage { Role = "user", Content = userPrompt });

        var reqPayload = new NpuChatRequest
        {
            Model = model,
            Messages = messages,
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
        FlmPrefixCacheMetrics? prefixCache = null;
        NpuServerTimingMetrics? serverTiming = null;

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
                if (chunk.Usage.FlmPrefixCache is { } pc)
                    prefixCache = MapPrefixCacheMetrics(pc, chunk.Usage.PromptTokensDetails?.CachedTokens ?? 0);
                if (TryMapServerTiming(chunk.Usage) is { } timing)
                    serverTiming = timing;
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

        int resolvedPromptTokens = promptTokens > 0 ? promptTokens : Math.Max(1, userPrompt.Length / 4);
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
            TotalDuration: totalDuration,
            PrefixCache: prefixCache,
            ServerTiming: serverTiming);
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
        FlmPrefixCacheMetrics? prefixCache = parsed?.Usage?.FlmPrefixCache is { } pc
            ? MapPrefixCacheMetrics(pc, parsed.Usage.PromptTokensDetails?.CachedTokens ?? 0)
            : null;
        NpuServerTimingMetrics? serverTiming = parsed?.Usage != null ? TryMapServerTiming(parsed.Usage) : null;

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
            TotalDuration: sw.Elapsed,
            PrefixCache: prefixCache,
            ServerTiming: serverTiming);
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

    /// <summary>
    /// Computes dense vector embeddings via <c>POST /v1/embeddings</c> (e.g. FastFlowLM v1.0.17
    /// <c>embed-gemma2:740m</c> with optional Matryoshka <paramref name="dimensions"/> = 768/512/256/128).
    /// </summary>
    public async Task<NpuEmbeddingResult> EmbedAsync(
        string model,
        IReadOnlyList<string> inputs,
        int? dimensions = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ArgumentNullException.ThrowIfNull(inputs);
        if (inputs.Count == 0)
            throw new ArgumentException("At least one input text is required for embedding.", nameof(inputs));
        if (dimensions.HasValue && dimensions.Value <= 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions), "Embedding dimensions must be positive.");

        var req = new NpuEmbeddingRequest
        {
            Model = model,
            Input = new List<string>(inputs),
            Dimensions = dimensions
        };

        string reqJson = JsonSerializer.Serialize(req, NpuSidecarClientJsonContext.Default.NpuEmbeddingRequest);
        using var msg = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/v1/embeddings")
        {
            Content = new StringContent(reqJson, Encoding.UTF8, "application/json")
        };

        var sw = Stopwatch.StartNew();
        using var resp = await _http.SendAsync(msg, HttpCompletionOption.ResponseContentRead, ct).ConfigureAwait(false);
        string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        sw.Stop();

        if (!resp.IsSuccessStatusCode)
            throw new HttpRequestException($"NPU sidecar /v1/embeddings returned HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase}): {body}");

        var parsed = JsonSerializer.Deserialize(body, NpuSidecarClientJsonContext.Default.NpuEmbeddingResponse);
        var items = parsed?.Data ?? [];
        items.Sort(static (a, b) => a.Index.CompareTo(b.Index));

        var vectors = new List<float[]>(items.Count);
        for (int i = 0; i < items.Count; i++)
        {
            vectors.Add(items[i].Embedding ?? Array.Empty<float>());
        }

        return new NpuEmbeddingResult(
            Model: parsed?.Model ?? model,
            Embeddings: vectors,
            PromptTokens: parsed?.Usage?.PromptTokens ?? 0,
            TotalTokens: parsed?.Usage?.TotalTokens ?? 0,
            Duration: sw.Elapsed);
    }

    /// <summary>
    /// Reranks candidate documents against a query via FastFlowLM v1.0.17 <c>POST /v1/rerank</c>
    /// (e.g. <c>qwen3-reranker:8b</c>), returning items sorted by descending relevance score.
    /// </summary>
    public async Task<NpuRerankResult> RerankAsync(
        string model,
        string query,
        IReadOnlyList<string> documents,
        int? topN = null,
        bool returnDocuments = false,
        string? instruction = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ArgumentException.ThrowIfNullOrWhiteSpace(query);
        ArgumentNullException.ThrowIfNull(documents);
        if (documents.Count == 0)
            throw new ArgumentException("At least one document is required for reranking.", nameof(documents));
        if (topN.HasValue && topN.Value <= 0)
            throw new ArgumentOutOfRangeException(nameof(topN), "topN must be positive.");

        var req = new NpuRerankRequest
        {
            Model = model,
            Query = query,
            Documents = new List<string>(documents),
            TopN = topN,
            ReturnDocuments = returnDocuments,
            Instruction = string.IsNullOrWhiteSpace(instruction) ? null : instruction
        };

        string reqJson = JsonSerializer.Serialize(req, NpuSidecarClientJsonContext.Default.NpuRerankRequest);
        using var msg = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/v1/rerank")
        {
            Content = new StringContent(reqJson, Encoding.UTF8, "application/json")
        };

        var sw = Stopwatch.StartNew();
        using var resp = await _http.SendAsync(msg, HttpCompletionOption.ResponseContentRead, ct).ConfigureAwait(false);
        string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        sw.Stop();

        if (!resp.IsSuccessStatusCode)
            throw new HttpRequestException($"NPU sidecar /v1/rerank returned HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase}): {body}");

        var parsed = JsonSerializer.Deserialize(body, NpuSidecarClientJsonContext.Default.NpuRerankResponse);
        var rawResults = parsed?.Results ?? [];
        var mapped = new List<NpuRerankItem>(rawResults.Count);
        for (int i = 0; i < rawResults.Count; i++)
        {
            var entry = rawResults[i];
            mapped.Add(new NpuRerankItem(entry.Index, entry.RelevanceScore, entry.Document?.Text));
        }

        mapped.Sort(static (a, b) => b.RelevanceScore.CompareTo(a.RelevanceScore));

        return new NpuRerankResult(
            Model: parsed?.Model ?? model,
            Results: mapped,
            PromptTokens: parsed?.Usage?.PromptTokens ?? 0,
            TotalTokens: parsed?.Usage?.TotalTokens ?? 0,
            Duration: sw.Elapsed);
    }

    /// <summary>
    /// Transcribes an audio buffer via <c>POST /v1/audio/transcriptions</c> (<c>multipart/form-data</c>),
    /// supporting FastFlowLM v1.0.17 <c>parakeet-tdt-v2/v3:0.6b</c> and Whisper ASR models.
    /// </summary>
    public async Task<NpuTranscriptionResult> TranscribeAudioAsync(
        string model,
        ReadOnlyMemory<byte> audioBytes,
        string fileName = "audio.wav",
        string? language = null,
        string? prompt = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        if (audioBytes.IsEmpty)
            throw new ArgumentException("Audio payload must not be empty.", nameof(audioBytes));

        using var multipart = new MultipartFormDataContent();
        using var fileContent = new ByteArrayContent(audioBytes.ToArray());
        fileContent.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
        multipart.Add(fileContent, "file", string.IsNullOrWhiteSpace(fileName) ? "audio.wav" : fileName);
        multipart.Add(new StringContent(model, Encoding.UTF8), "model");
        if (!string.IsNullOrWhiteSpace(language))
            multipart.Add(new StringContent(language, Encoding.UTF8), "language");
        if (!string.IsNullOrWhiteSpace(prompt))
            multipart.Add(new StringContent(prompt, Encoding.UTF8), "prompt");

        using var msg = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/v1/audio/transcriptions")
        {
            Content = multipart
        };

        var sw = Stopwatch.StartNew();
        using var resp = await _http.SendAsync(msg, HttpCompletionOption.ResponseContentRead, ct).ConfigureAwait(false);
        string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        sw.Stop();

        if (!resp.IsSuccessStatusCode)
            throw new HttpRequestException($"NPU sidecar /v1/audio/transcriptions returned HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase}): {body}");

        var parsed = JsonSerializer.Deserialize(body, NpuSidecarClientJsonContext.Default.NpuTranscriptionResponse);
        return new NpuTranscriptionResult(
            Model: model,
            Text: parsed?.Text ?? string.Empty,
            Language: parsed?.Language,
            AudioDurationSeconds: parsed?.Duration,
            Elapsed: sw.Elapsed);
    }

    /// <summary>
    /// Queries real-time NPU/GPU utilization, unified memory availability, and queue depth from
    /// FastFlowLM v1.0.17 <c>GET /v1/flm/devices</c>. Returns null if unsupported or unreachable.
    /// </summary>
    public async Task<NpuDeviceTelemetrySnapshot?> GetDeviceTelemetryAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        try
        {
            using var resp = await _http.GetAsync($"{BaseUrl}/v1/flm/devices", ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
                return null;

            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            var parsed = JsonSerializer.Deserialize(body, NpuSidecarClientJsonContext.Default.NpuFlmDevicesResponse);
            if (parsed == null)
                return null;

            var devices = new List<NpuDeviceMetric>(parsed.Devices?.Count ?? 0);
            if (parsed.Devices != null)
            {
                for (int i = 0; i < parsed.Devices.Count; i++)
                {
                    var d = parsed.Devices[i];
                    bool hasMetrics = d.UtilizationPercent.HasValue || d.OwnUtilizationPercent.HasValue ||
                                      d.MemorySharedBytes.HasValue || d.MemoryDedicatedBytes.HasValue;
                    devices.Add(new NpuDeviceMetric(
                        DeviceKind: d.Device ?? "unknown",
                        Name: d.Name ?? string.Empty,
                        UtilizationPercent: d.UtilizationPercent ?? 0.0,
                        OwnUtilizationPercent: d.OwnUtilizationPercent ?? 0.0,
                        MemorySharedBytes: d.MemorySharedBytes ?? 0L,
                        MemoryDedicatedBytes: d.MemoryDedicatedBytes ?? 0L,
                        HasMetrics: hasMetrics));
                }
            }

            return new NpuDeviceTelemetrySnapshot(
                Devices: devices,
                SystemMemoryAvailableBytes: parsed.SystemMemoryAvailableBytes ?? 0L,
                SampledAt: parsed.SampledAt,
                AcceleratorBusy: parsed.Server?.AcceleratorBusy ?? false,
                QueuedRequests: parsed.Server?.QueuedRequests ?? 0);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Queries FastFlowLM <c>GET /api/npu/status</c>. Returns null if unsupported or unreachable.
    /// </summary>
    public async Task<NpuStatusInfo?> GetNpuStatusAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        try
        {
            using var resp = await _http.GetAsync($"{BaseUrl}/api/npu/status", ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
                return null;

            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            var parsed = JsonSerializer.Deserialize(body, NpuSidecarClientJsonContext.Default.NpuStatusResponse);
            if (parsed == null)
                return null;

            return new NpuStatusInfo(parsed.NpuAvailable, parsed.ActiveRequests, parsed.Message);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Queries server version metadata via <c>GET /v1/version</c> and determines whether FastFlowLM v1.0.17+
    /// capabilities are available. Returns null if unsupported or unreachable.
    /// </summary>
    public async Task<NpuServerVersionInfo?> GetServerVersionAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        try
        {
            using var resp = await _http.GetAsync($"{BaseUrl}/v1/version", ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
                return null;

            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            var parsed = JsonSerializer.Deserialize(body, NpuSidecarClientJsonContext.Default.NpuVersionResponse);
            if (parsed == null || string.IsNullOrWhiteSpace(parsed.Version))
                return null;

            bool supportsV1017 = NpuModelCatalog.IsAtLeastVersion(parsed.Version, 1, 0, 17);
            return new NpuServerVersionInfo(parsed.Version.Trim(), parsed.Runtime, supportsV1017);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
            return null;
        }
    }

    private static FlmPrefixCacheMetrics MapPrefixCacheMetrics(NpuFlmPrefixCacheDto pc, int cachedTokensFallback)
    {
        bool isHit = string.Equals(pc.Lookup, "hit", StringComparison.OrdinalIgnoreCase) ||
                     pc.MatchedTokens > 0 ||
                     pc.HitTokens > 0;
        int hitTokens = pc.MatchedTokens > 0
            ? pc.MatchedTokens
            : (pc.HitTokens > 0 ? pc.HitTokens : (isHit ? cachedTokensFallback : 0));
        int totalTokens = pc.PromptTokens > 0 ? pc.PromptTokens : pc.TotalTokens;

        int endSnapshots = 0;
        if (pc.Saved is { Count: > 0 })
        {
            for (int i = 0; i < pc.Saved.Count; i++)
            {
                if (string.Equals(pc.Saved[i].SlotType, "end", StringComparison.OrdinalIgnoreCase))
                    endSnapshots++;
            }
        }
        else if (pc.EndSnapshots is { ValueKind: JsonValueKind.Number } num && num.TryGetInt32(out int legacyEnd))
        {
            endSnapshots = legacyEnd;
        }

        return new FlmPrefixCacheMetrics(
            HitTokens: hitTokens,
            TotalTokens: totalTokens,
            EndSnapshots: endSnapshots,
            Hint: pc.Hint,
            IsHit: isHit,
            MissReason: pc.MissReason,
            SlotsUsed: pc.SlotsUsed,
            SlotsMax: pc.SlotsMax,
            BytesUsed: pc.BytesUsed,
            BytesBudget: pc.BytesBudget,
            SavedCount: pc.Saved?.Count ?? 0);
    }

    private static NpuServerTimingMetrics? TryMapServerTiming(NpuUsageInfo usage)
    {
        int cached = usage.PromptTokensDetails?.CachedTokens ?? 0;
        if (!usage.LoadDuration.HasValue &&
            !usage.PrefillDurationTtft.HasValue &&
            !usage.DecodingDuration.HasValue &&
            !usage.PrefillSpeedTps.HasValue &&
            !usage.DecodingSpeedTps.HasValue &&
            !usage.KvTokenOccupancyRatePercentage.HasValue &&
            cached <= 0)
        {
            return null;
        }

        return new NpuServerTimingMetrics(
            LoadDurationSeconds: usage.LoadDuration,
            PrefillDurationTtftSeconds: usage.PrefillDurationTtft,
            DecodingDurationSeconds: usage.DecodingDuration,
            PrefillSpeedTps: usage.PrefillSpeedTps,
            DecodingSpeedTps: usage.DecodingSpeedTps,
            KvOccupancyPercent: usage.KvTokenOccupancyRatePercentage,
            CachedPromptTokens: cached);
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
