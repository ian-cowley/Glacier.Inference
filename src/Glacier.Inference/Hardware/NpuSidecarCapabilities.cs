namespace Glacier.Inference.Hardware;

using System;
using System.Collections.Generic;
using System.Globalization;

/// <summary>
/// Capability flags for local NPU sidecar models (FastFlowLM v1.0.17+ / Lemonade Server).
/// </summary>
[Flags]
public enum NpuModelCapabilities
{
    None = 0,
    Chat = 1 << 0,
    Completion = 1 << 1,
    Embedding = 1 << 2,
    Rerank = 1 << 3,
    Asr = 1 << 4,
    Decision = 1 << 5,
    Vision = 1 << 6,
    DFlashSpeculative = 1 << 7,
    OgaHipEpGpu = 1 << 8,
    Q1_0Binary = 1 << 9
}

/// <summary>
/// Classified capability metadata for a model advertised by a local NPU sidecar.
/// </summary>
public sealed record NpuModelDescriptor(
    string ModelId,
    NpuModelCapabilities Capabilities,
    bool SupportsNpuOnCurrentOs,
    string? PlatformNotes = null,
    bool? IsInstalled = null,
    int? ContextLength = null,
    string? Device = null);

/// <summary>
/// Version and capability negotiation metadata from <c>GET /v1/version</c>.
/// </summary>
public sealed record NpuServerVersionInfo(
    string Version,
    string? RuntimeName,
    bool SupportsV1017Capabilities);

/// <summary>
/// Per-accelerator utilization and memory snapshot from FastFlowLM v1.0.17 <c>GET /v1/flm/devices</c>.
/// </summary>
public sealed record NpuDeviceMetric(
    string DeviceKind,
    string Name,
    double UtilizationPercent,
    double OwnUtilizationPercent,
    long MemorySharedBytes,
    long MemoryDedicatedBytes,
    bool HasMetrics = true);

/// <summary>
/// Real-time NPU/GPU utilization, unified memory availability, and queue depth from
/// FastFlowLM v1.0.17 <c>GET /v1/flm/devices</c>.
/// </summary>
public sealed record NpuDeviceTelemetrySnapshot(
    IReadOnlyList<NpuDeviceMetric> Devices,
    long SystemMemoryAvailableBytes,
    string? SampledAt,
    bool AcceleratorBusy,
    int QueuedRequests)
{
    public double NpuUtilizationPercent
    {
        get
        {
            for (int i = 0; i < Devices.Count; i++)
            {
                if (string.Equals(Devices[i].DeviceKind, "npu", StringComparison.OrdinalIgnoreCase))
                    return Devices[i].UtilizationPercent;
            }
            return 0.0;
        }
    }

    public double GpuUtilizationPercent
    {
        get
        {
            for (int i = 0; i < Devices.Count; i++)
            {
                if (string.Equals(Devices[i].DeviceKind, "gpu", StringComparison.OrdinalIgnoreCase))
                    return Devices[i].UtilizationPercent;
            }
            return 0.0;
        }
    }
}

/// <summary>
/// Lightweight NPU availability snapshot from FastFlowLM <c>GET /api/npu/status</c>.
/// </summary>
public sealed record NpuStatusInfo(
    bool NpuAvailable,
    int ActiveRequests,
    string? Message);

/// <summary>
/// FastFlowLM v1.0.17 KV prefix-cache hit/miss and slot telemetry parsed from <c>usage.flm_prefix_cache</c>
/// (<c>src/server/prefix_cache_usage.hpp</c>).
/// </summary>
public sealed record FlmPrefixCacheMetrics(
    int HitTokens,
    int TotalTokens,
    int EndSnapshots,
    string? Hint,
    bool IsHit = false,
    string? MissReason = null,
    int SlotsUsed = 0,
    int SlotsMax = 0,
    long BytesUsed = 0,
    long BytesBudget = 0,
    int SavedCount = 0);

/// <summary>
/// Authoritative server-side timing and KV occupancy metrics reported in FastFlowLM v1.0.17 <c>usage</c>.
/// </summary>
public sealed record NpuServerTimingMetrics(
    double? LoadDurationSeconds,
    double? PrefillDurationTtftSeconds,
    double? DecodingDurationSeconds,
    double? PrefillSpeedTps,
    double? DecodingSpeedTps,
    double? KvOccupancyPercent,
    int CachedPromptTokens);

/// <summary>
/// Result from an NPU sidecar <c>POST /v1/embeddings</c> request (e.g. <c>embed-gemma2:740m</c> Matryoshka).
/// </summary>
public sealed record NpuEmbeddingResult(
    string Model,
    IReadOnlyList<float[]> Embeddings,
    int PromptTokens,
    int TotalTokens,
    TimeSpan Duration);

/// <summary>
/// Single scored document entry returned by FastFlowLM v1.0.17 <c>POST /v1/rerank</c> (e.g. <c>qwen3-reranker:8b</c>).
/// </summary>
public sealed record NpuRerankItem(
    int Index,
    double RelevanceScore,
    string? DocumentText = null);

/// <summary>
/// Result from FastFlowLM v1.0.17 <c>POST /v1/rerank</c>.
/// </summary>
public sealed record NpuRerankResult(
    string Model,
    IReadOnlyList<NpuRerankItem> Results,
    int PromptTokens,
    int TotalTokens,
    TimeSpan Duration);

/// <summary>
/// Result from NPU sidecar <c>POST /v1/audio/transcriptions</c> (e.g. <c>parakeet-tdt-v2/v3:0.6b</c> or Whisper).
/// </summary>
public sealed record NpuTranscriptionResult(
    string Model,
    string Text,
    string? Language,
    double? AudioDurationSeconds,
    TimeSpan Elapsed);

/// <summary>
/// FastFlowLM v1.0.17 model family capability classifier and semantic version helper.
/// </summary>
public static class NpuModelCatalog
{
    /// <summary>
    /// Classifies an NPU sidecar model identifier into capability flags and OS-specific NPU notes
    /// covering FastFlowLM v1.0.17's 95-model catalog (Gemma 4 26B, EmbeddingGemma 2, Qwen3-Reranker,
    /// Parakeet-TDT, Flint 1.1, Muse-Glimmer 1.5, Ornith 1.5, Bonsai Q1_0, Sweep-Next-Edit, D1-Omni, OGA-HIPEP).
    /// </summary>
    public static NpuModelDescriptor ClassifyModel(
        string modelId,
        bool? isLinuxOverride = null,
        IReadOnlyList<string>? serverCapabilities = null,
        bool? isInstalled = null,
        int? contextLength = null,
        string? device = null)
    {
        if (string.IsNullOrWhiteSpace(modelId))
            return new NpuModelDescriptor(string.Empty, NpuModelCapabilities.None, SupportsNpuOnCurrentOs: false);

        bool isLinux = isLinuxOverride ?? OperatingSystem.IsLinux();
        string trimmed = modelId.Trim();
        string lower = trimmed.ToLowerInvariant();

        // Parse authoritative capabilities advertised by FastFlowLM v1.0.17 GET /v1/models when available
        NpuModelCapabilities serverCaps = ParseServerCapabilities(serverCapabilities);
        if (serverCaps != NpuModelCapabilities.None)
        {
            if (lower.Contains("dflash", StringComparison.Ordinal))
                serverCaps |= NpuModelCapabilities.DFlashSpeculative;
            if (lower.Contains("bonsai", StringComparison.Ordinal))
                serverCaps |= NpuModelCapabilities.Q1_0Binary;
            if (lower.Contains("oga-hipep", StringComparison.Ordinal) ||
                string.Equals(device, "gpu", StringComparison.OrdinalIgnoreCase))
            {
                serverCaps |= NpuModelCapabilities.OgaHipEpGpu;
            }

            bool supportsNpuFromServer = !serverCaps.HasFlag(NpuModelCapabilities.OgaHipEpGpu);
            string? serverNotes = null;
            if (lower.Contains("parakeet-tdt", StringComparison.Ordinal))
            {
                supportsNpuFromServer = isLinux;
                serverNotes = isLinux
                    ? "Parakeet-TDT runs natively on XDNA 2 NPU under Linux XRT."
                    : "Parakeet-TDT runs on NPU under Linux XRT only; falls back to CPU on Windows/HRX.";
            }
            else if (string.Equals(device, "cpu", StringComparison.OrdinalIgnoreCase))
            {
                supportsNpuFromServer = false;
            }

            return new NpuModelDescriptor(
                trimmed,
                serverCaps,
                supportsNpuFromServer,
                serverNotes,
                isInstalled,
                contextLength,
                device);
        }

        // 1. Reranking models (e.g. qwen3-reranker:8b)
        if (lower.Contains("rerank", StringComparison.Ordinal))
        {
            return new NpuModelDescriptor(
                trimmed,
                NpuModelCapabilities.Rerank,
                SupportsNpuOnCurrentOs: true,
                PlatformNotes: "Standalone rerank model via POST /v1/rerank.",
                IsInstalled: isInstalled,
                ContextLength: contextLength,
                Device: device);
        }

        // 2. Embedding models (e.g. embed-gemma2:740m, embeddinggemma)
        if (lower.Contains("embed", StringComparison.Ordinal))
        {
            NpuModelCapabilities caps = NpuModelCapabilities.Embedding;
            string? note = null;
            if (lower.Contains("gemma2", StringComparison.Ordinal))
            {
                caps |= NpuModelCapabilities.Vision;
                note = "EmbeddingGemma 2 supports 768-d Matryoshka (512/256/128) text/image/audio embeddings.";
            }
            return new NpuModelDescriptor(trimmed, caps, SupportsNpuOnCurrentOs: true, note, isInstalled, contextLength, device);
        }

        // 3. ASR / Audio transcription models (Parakeet-TDT, Whisper, Qwen3-ASR, Cohere Transcribe, R2T2)
        if (lower.Contains("parakeet-tdt", StringComparison.Ordinal))
        {
            return new NpuModelDescriptor(
                trimmed,
                NpuModelCapabilities.Asr,
                SupportsNpuOnCurrentOs: isLinux,
                PlatformNotes: isLinux
                    ? "Parakeet-TDT runs natively on XDNA 2 NPU under Linux XRT."
                    : "Parakeet-TDT runs on NPU under Linux XRT only; falls back to CPU on Windows/HRX.",
                IsInstalled: isInstalled,
                ContextLength: contextLength,
                Device: device);
        }

        if (lower.Contains("whisper", StringComparison.Ordinal) ||
            lower.Contains("-asr", StringComparison.Ordinal) ||
            lower.Contains("transcribe", StringComparison.Ordinal) ||
            lower.StartsWith("r2t2", StringComparison.Ordinal))
        {
            return new NpuModelDescriptor(
                trimmed,
                NpuModelCapabilities.Asr,
                SupportsNpuOnCurrentOs: true,
                IsInstalled: isInstalled,
                ContextLength: contextLength,
                Device: device);
        }

        // 4. Decision / SystemOne models
        if (lower.Contains("systemone", StringComparison.Ordinal) || lower.Contains("decision", StringComparison.Ordinal))
        {
            return new NpuModelDescriptor(
                trimmed,
                NpuModelCapabilities.Decision,
                SupportsNpuOnCurrentOs: true,
                IsInstalled: isInstalled,
                ContextLength: contextLength,
                Device: device);
        }

        // 5. Generative LLMs / VLMs / Speculative DFlash / Bonsai Q1_0 / OGA-HIPEP GPU companions
        NpuModelCapabilities llmCaps = NpuModelCapabilities.Chat | NpuModelCapabilities.Completion;
        string? notes = null;
        bool supportsNpu = true;

        if (lower.Contains("oga-hipep", StringComparison.Ordinal))
        {
            llmCaps |= NpuModelCapabilities.OgaHipEpGpu;
            supportsNpu = false;
            notes = "ROCm HIP-EP GPU companion model designed for concurrent NPU+GPU co-execution (--max-loaded-models 2).";
        }

        if (lower.Contains("dflash", StringComparison.Ordinal))
            llmCaps |= NpuModelCapabilities.DFlashSpeculative;

        if (lower.Contains("bonsai", StringComparison.Ordinal))
        {
            llmCaps |= NpuModelCapabilities.Q1_0Binary;
            notes ??= "1-bit Q1_0 (1.125 bpw) ultra-compact XDNA 2 model.";
        }

        if (lower.Contains("gemma4", StringComparison.Ordinal) ||
            lower.Contains("muse-glimmer", StringComparison.Ordinal) ||
            lower.Contains("d1-omni", StringComparison.Ordinal) ||
            lower.Contains("minicpm-v", StringComparison.Ordinal) ||
            lower.Contains("minicpm_v", StringComparison.Ordinal) ||
            lower.Contains("qwen3vl", StringComparison.Ordinal) ||
            lower.Contains("-vl", StringComparison.Ordinal) ||
            lower.Contains("ocr", StringComparison.Ordinal))
        {
            llmCaps |= NpuModelCapabilities.Vision;
        }

        return new NpuModelDescriptor(trimmed, llmCaps, supportsNpu, notes, isInstalled, contextLength, device);
    }

    private static NpuModelCapabilities ParseServerCapabilities(IReadOnlyList<string>? serverCapabilities)
    {
        if (serverCapabilities is not { Count: > 0 })
            return NpuModelCapabilities.None;

        NpuModelCapabilities caps = NpuModelCapabilities.None;
        for (int i = 0; i < serverCapabilities.Count; i++)
        {
            string? token = serverCapabilities[i]?.Trim();
            if (string.IsNullOrEmpty(token)) continue;

            if (token.Equals("chat", StringComparison.OrdinalIgnoreCase))
                caps |= NpuModelCapabilities.Chat;
            else if (token.Equals("completion", StringComparison.OrdinalIgnoreCase) || token.Equals("completions", StringComparison.OrdinalIgnoreCase))
                caps |= NpuModelCapabilities.Chat | NpuModelCapabilities.Completion;
            else if (token.Equals("embedding", StringComparison.OrdinalIgnoreCase) || token.Equals("embeddings", StringComparison.OrdinalIgnoreCase))
                caps |= NpuModelCapabilities.Embedding;
            else if (token.Equals("rerank", StringComparison.OrdinalIgnoreCase) || token.Equals("reranking", StringComparison.OrdinalIgnoreCase))
                caps |= NpuModelCapabilities.Rerank;
            else if (token.Equals("audio", StringComparison.OrdinalIgnoreCase) || token.Equals("asr", StringComparison.OrdinalIgnoreCase) || token.Equals("transcription", StringComparison.OrdinalIgnoreCase))
                caps |= NpuModelCapabilities.Asr;
            else if (token.Equals("vision", StringComparison.OrdinalIgnoreCase))
                caps |= NpuModelCapabilities.Vision;
            else if (token.Equals("decision", StringComparison.OrdinalIgnoreCase) || token.Equals("systemone", StringComparison.OrdinalIgnoreCase))
                caps |= NpuModelCapabilities.Decision;
        }
        return caps;
    }

    /// <summary>
    /// Parses a FastFlowLM version string (e.g. <c>"1.0.17"</c> or <c>"v1.0.17-rc1"</c>) and returns
    /// true when it is &gt;= 1.0.17 (supporting <c>/v1/flm/devices</c>, <c>/v1/rerank</c>, raw <c>/v1/completions</c>,
    /// and <c>usage.flm_prefix_cache</c>).
    /// </summary>
    public static bool IsAtLeastVersion(string? versionString, int targetMajor, int targetMinor, int targetPatch)
    {
        if (string.IsNullOrWhiteSpace(versionString))
            return false;

        string s = versionString.Trim();
        if (s.StartsWith('v') || s.StartsWith('V'))
            s = s[1..];

        int dashIdx = s.IndexOfAny(['-', '+', ' ']);
        if (dashIdx >= 0)
            s = s[..dashIdx];

        string[] parts = s.Split('.');
        if (parts.Length < 2)
            return false;

        if (!int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int major) ||
            !int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int minor))
        {
            return false;
        }

        int patch = 0;
        if (parts.Length >= 3)
            _ = int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out patch);

        if (major != targetMajor) return major > targetMajor;
        if (minor != targetMinor) return minor > targetMinor;
        return patch >= targetPatch;
    }
}
