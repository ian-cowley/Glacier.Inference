namespace Glacier.Inference.Cli;

using System.Text.Json;
using System.Text.Json.Serialization;

// ============================================================================
// Strongly-Typed Source-Generated JSON DTOs for CLI Serve & Benchmark
// 100% Native AOT compatible (zero reflection serialization)
// ============================================================================

public sealed class OllamaTagsResponse
{
    [JsonPropertyName("models")]
    public required OllamaModelEntry[] Models { get; init; }
}

public sealed class OllamaModelEntry
{
    [JsonPropertyName("name")]
    public required string Name { get; init; }

    [JsonPropertyName("model")]
    public required string Model { get; init; }

    [JsonPropertyName("modified_at")]
    public required string ModifiedAt { get; init; }

    [JsonPropertyName("size")]
    public long Size { get; init; }

    [JsonPropertyName("details")]
    public required OllamaModelDetails Details { get; init; }
}

public sealed class OllamaModelDetails
{
    [JsonPropertyName("format")]
    public required string Format { get; init; }

    [JsonPropertyName("family")]
    public required string Family { get; init; }

    [JsonPropertyName("parameter_size")]
    public required string ParameterSize { get; init; }

    [JsonPropertyName("quantization_level")]
    public required string QuantizationLevel { get; init; }
}

public sealed class OllamaGenerateResponse
{
    [JsonPropertyName("model")]
    public required string Model { get; init; }

    [JsonPropertyName("created_at")]
    public required string CreatedAt { get; init; }

    [JsonPropertyName("response")]
    public required string Response { get; init; }

    [JsonPropertyName("done")]
    public bool Done { get; init; }

    [JsonPropertyName("total_duration")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? TotalDuration { get; init; }

    [JsonPropertyName("prompt_eval_count")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PromptEvalCount { get; init; }

    [JsonPropertyName("prompt_eval_duration")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? PromptEvalDuration { get; init; }

    [JsonPropertyName("eval_count")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? EvalCount { get; init; }

    [JsonPropertyName("eval_duration")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? EvalDuration { get; init; }
}

public sealed class OpenAiToolCallDto
{
    [JsonPropertyName("index")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? Index { get; init; }

    [JsonPropertyName("id")]
    public required string Id { get; init; }

    [JsonPropertyName("type")]
    public string Type { get; init; } = "function";

    [JsonPropertyName("function")]
    public required OpenAiToolCallFunctionDto Function { get; init; }
}

public sealed class OpenAiToolCallFunctionDto
{
    [JsonPropertyName("name")]
    public required string Name { get; init; }

    [JsonPropertyName("arguments")]
    public required string Arguments { get; init; }
}

public sealed class OllamaChatMessageDto
{
    [JsonPropertyName("role")]
    public required string Role { get; init; }

    [JsonPropertyName("content")]
    public string? Content { get; init; }

    [JsonPropertyName("reasoning_content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningContent { get; init; }

    [JsonPropertyName("tool_calls")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<OpenAiToolCallDto>? ToolCalls { get; init; }
}

public sealed class OllamaChatResponse
{
    [JsonPropertyName("model")]
    public required string Model { get; init; }

    [JsonPropertyName("created_at")]
    public required string CreatedAt { get; init; }

    [JsonPropertyName("message")]
    public required OllamaChatMessageDto Message { get; init; }

    [JsonPropertyName("done")]
    public bool Done { get; init; }

    [JsonPropertyName("total_duration")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? TotalDuration { get; init; }

    [JsonPropertyName("prompt_eval_count")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PromptEvalCount { get; init; }

    [JsonPropertyName("prompt_eval_duration")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? PromptEvalDuration { get; init; }

    [JsonPropertyName("eval_count")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? EvalCount { get; init; }

    [JsonPropertyName("eval_duration")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? EvalDuration { get; init; }
}

public sealed class OpenAiModelsResponse
{
    [JsonPropertyName("object")]
    public string Object { get; init; } = "list";

    [JsonPropertyName("data")]
    public required OpenAiModelEntry[] Data { get; init; }
}

public sealed class OpenAiModelEntry
{
    [JsonPropertyName("id")]
    public required string Id { get; init; }

    [JsonPropertyName("object")]
    public string Object { get; init; } = "model";

    [JsonPropertyName("created")]
    public long Created { get; init; }

    [JsonPropertyName("owned_by")]
    public string OwnedBy { get; init; } = "glacier";
}

public sealed class OpenAiChatCompletionResponse
{
    [JsonPropertyName("id")]
    public required string Id { get; init; }

    [JsonPropertyName("object")]
    public string Object { get; init; } = "chat.completion";

    [JsonPropertyName("created")]
    public long Created { get; init; }

    [JsonPropertyName("model")]
    public required string Model { get; init; }

    [JsonPropertyName("choices")]
    public required OpenAiChatChoice[] Choices { get; init; }

    [JsonPropertyName("usage")]
    public required OpenAiUsage Usage { get; init; }

    [JsonPropertyName("timings")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public OpenAiTimings? Timings { get; init; }
}

public sealed class OpenAiTimings
{
    [JsonPropertyName("cache_n")]
    public int CacheN { get; init; }

    [JsonPropertyName("prompt_n")]
    public int PromptN { get; init; }

    [JsonPropertyName("prompt_ms")]
    public double PromptMs { get; init; }

    [JsonPropertyName("prompt_per_second")]
    public double PromptPerSecond { get; init; }

    [JsonPropertyName("predicted_n")]
    public int PredictedN { get; init; }

    [JsonPropertyName("predicted_ms")]
    public double PredictedMs { get; init; }

    [JsonPropertyName("predicted_per_second")]
    public double PredictedPerSecond { get; init; }
}

public sealed class OpenAiChatChoice
{
    [JsonPropertyName("index")]
    public int Index { get; init; }

    [JsonPropertyName("message")]
    public required OllamaChatMessageDto Message { get; init; }

    [JsonPropertyName("finish_reason")]
    public required string FinishReason { get; init; }
}

public sealed class OpenAiUsage
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; init; }

    [JsonPropertyName("completion_tokens")]
    public int CompletionTokens { get; init; }

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; init; }
}

public sealed class OpenAiChatChunkResponse
{
    [JsonPropertyName("id")]
    public required string Id { get; init; }

    [JsonPropertyName("object")]
    public string Object { get; init; } = "chat.completion.chunk";

    [JsonPropertyName("created")]
    public long Created { get; init; }

    [JsonPropertyName("model")]
    public required string Model { get; init; }

    [JsonPropertyName("choices")]
    public required OpenAiChatChunkChoice[] Choices { get; init; }

    [JsonPropertyName("usage")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public OpenAiUsage? Usage { get; init; }
}

public sealed class OpenAiChatChunkChoice
{
    [JsonPropertyName("index")]
    public int Index { get; init; }

    [JsonPropertyName("delta")]
    public required OpenAiChatDelta Delta { get; init; }

    [JsonPropertyName("finish_reason")]
    public string? FinishReason { get; init; }
}

public sealed class OpenAiChatDelta
{
    [JsonPropertyName("role")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Role { get; init; }

    [JsonPropertyName("content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Content { get; init; }

    [JsonPropertyName("reasoning_content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningContent { get; init; }

    [JsonPropertyName("tool_calls")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<OpenAiToolCallDto>? ToolCalls { get; init; }
}

public sealed class OllamaBenchRequest
{
    [JsonPropertyName("model")]
    public required string Model { get; init; }

    [JsonPropertyName("prompt")]
    public required string Prompt { get; init; }

    [JsonPropertyName("stream")]
    public bool Stream { get; init; }

    [JsonPropertyName("options")]
    public required OllamaBenchOptions Options { get; init; }
}

public sealed class OllamaBenchOptions
{
    [JsonPropertyName("num_predict")]
    public int NumPredict { get; init; }

    [JsonPropertyName("temperature")]
    public double Temperature { get; init; }
}

public sealed class KlDivergenceCliReport
{
    [JsonPropertyName("passed")]
    public bool Passed { get; init; }

    [JsonPropertyName("mean_kl_divergence")]
    public double MeanKlDivergence { get; init; }

    [JsonPropertyName("max_kl_divergence")]
    public double MaxKlDivergence { get; init; }

    [JsonPropertyName("min_kl_divergence")]
    public double MinKlDivergence { get; init; }

    [JsonPropertyName("top1_agreement_rate")]
    public double Top1AgreementRate { get; init; }

    [JsonPropertyName("top1_matches")]
    public int Top1Matches { get; init; }

    [JsonPropertyName("token_count")]
    public int TokenCount { get; init; }

    [JsonPropertyName("vocab_size")]
    public int VocabSize { get; init; }

    [JsonPropertyName("threshold")]
    public double Threshold { get; init; }

    [JsonPropertyName("max_kl_threshold")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MaxKlThreshold { get; init; }

    [JsonPropertyName("min_top1_agreement")]
    public double MinTop1Agreement { get; init; }

    [JsonPropertyName("has_non_finite_quantized_values")]
    public bool HasNonFiniteQuantizedValues { get; init; }

    [JsonPropertyName("failure_reason")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? FailureReason { get; init; }

    [JsonPropertyName("reference_device")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReferenceDevice { get; init; }

    [JsonPropertyName("candidate_device")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? CandidateDevice { get; init; }

    [JsonPropertyName("duration_ms")]
    public double DurationMs { get; init; }
}

[JsonSerializable(typeof(JsonElement))]
[JsonSerializable(typeof(OllamaTagsResponse))]
[JsonSerializable(typeof(OllamaGenerateResponse))]
[JsonSerializable(typeof(OllamaChatResponse))]
[JsonSerializable(typeof(OpenAiModelsResponse))]
[JsonSerializable(typeof(OpenAiChatCompletionResponse))]
[JsonSerializable(typeof(OpenAiTimings))]
[JsonSerializable(typeof(OpenAiChatChunkResponse))]
[JsonSerializable(typeof(OpenAiToolCallDto))]
[JsonSerializable(typeof(OpenAiToolCallFunctionDto))]
[JsonSerializable(typeof(List<OpenAiToolCallDto>))]
[JsonSerializable(typeof(OllamaBenchRequest))]
[JsonSerializable(typeof(KlDivergenceCliReport))]
public partial class InferenceCliJsonContext : JsonSerializerContext
{
}
