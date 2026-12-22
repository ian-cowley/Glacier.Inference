using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Sampling;

namespace Glacier.Inference.Gpu.Strix;

/// <summary>
/// Safe managed wrapper for Google Gemma 4 (Dense ISWA, Dual MoE, Direct PLE, Shared KV)
/// native inference over the unified Glacier.Engine C ABI v3 (<c>libglacier_engine</c> / legacy <c>libglacier_strix</c>).
/// </summary>
public sealed class Gemma4StrixNativeModel : ID3D12Model
{
    public const int DefaultMtpDepth = 2;

    private static readonly string[] ControlTokens =
    [
        "<|turn>", "<turn|>",
        "<|channel>", "<channel|>",
        "<|think|>",
        "<|tool>", "<tool|>",
        "<|tool_call>", "<tool_call|>",
        "<|tool_response>", "<tool_response|>",
        "<|call>", "<call|>",
        "<bos>", "<eos>", "<pad>", "<unk>",
    ];

    private readonly Qwen4StrixNativeModel _inner;

    public Gemma4StrixNativeModel(StrixLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        _inner = new Qwen4StrixNativeModel(options);
    }

    public static StrixLoadOptions CreateDefaultOptions(
        string modelGgufPath,
        int deviceOrdinal = 0,
        int maxSeqLen = 8192,
        int maxBatch = 512,
        bool useMtp = false,
        int mtpDepth = DefaultMtpDepth,
        uint arenaBudgetMb = 0,
        uint vramExpertBudgetMb = 0,
        bool enableAsyncPrefetch = true,
        string? gmoeProfilePath = null,
        bool useInt8Kv = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelGgufPath);
        if (modelGgufPath.Contains('\0'))
            throw new ArgumentException("Model path must not contain embedded NUL characters.", nameof(modelGgufPath));
        if (gmoeProfilePath is not null && gmoeProfilePath.Contains('\0'))
            throw new ArgumentException("GmoeProfilePath must not contain embedded NUL characters.", nameof(gmoeProfilePath));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxBatch);
        ArgumentOutOfRangeException.ThrowIfNegative(mtpDepth);

        return new()
        {
            ModelGgufPath = modelGgufPath,
            DeviceOrdinal = deviceOrdinal,
            MaxSeqLen = maxSeqLen,
            MaxBatch = maxBatch,
            UseMtp = useMtp,
            MtpDepth = mtpDepth,
            UseTreeMtp = false,
            UseInt8Kv = useInt8Kv,
            ArenaBudgetMb = arenaBudgetMb,
            VramExpertBudgetMb = vramExpertBudgetMb,
            EnableAsyncPrefetch = enableAsyncPrefetch,
            GmoeProfilePath = gmoeProfilePath,
        };
    }

    /// <summary>
    /// Returns <c>true</c> when native Strix (<c>libglacier_engine</c> / <c>libglacier_strix</c>) is not disabled
    /// via environment variables and its native shared library can be resolved from the application directory.
    /// </summary>
    public static bool IsAvailable()
    {
        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_DISABLE_STRIX"), "1", StringComparison.Ordinal) ||
            string.Equals(Environment.GetEnvironmentVariable("GLACIER_USE_STRIX"), "0", StringComparison.Ordinal) ||
            string.Equals(Environment.GetEnvironmentVariable("GLACIER_GEMMA4_STRIX"), "0", StringComparison.Ordinal))
        {
            return false;
        }

        NativeDriverResolver.EnsureRegistered();
        string[] candidates = NativeDriverResolver.GetStrixLibraryCandidates(
            RuntimeInformation.IsOSPlatform(OSPlatform.Windows),
            RuntimeInformation.IsOSPlatform(OSPlatform.OSX));
        var asm = typeof(Gemma4StrixNativeModel).Assembly;
        DllImportSearchPath searchFlags = OperatingSystem.IsWindows()
            ? (DllImportSearchPath.ApplicationDirectory | DllImportSearchPath.System32 | DllImportSearchPath.UseDllDirectoryForDependencies)
            : DllImportSearchPath.ApplicationDirectory;
        foreach (string candidate in candidates)
        {
            if (NativeLibrary.TryLoad(candidate, asm, searchFlags, out IntPtr handle) &&
                handle != IntPtr.Zero)
            {
                NativeLibrary.Free(handle);
                return true;
            }

            string basePath = Path.Combine(AppContext.BaseDirectory, candidate);
            if (File.Exists(basePath) &&
                ((NativeLibrary.TryLoad(basePath, asm, searchFlags, out IntPtr absHandle) && absHandle != IntPtr.Zero) ||
                 (NativeLibrary.TryLoad(basePath, out absHandle) && absHandle != IntPtr.Zero)))
            {
                NativeLibrary.Free(absHandle);
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Determines whether <see cref="Engine.InferenceSession"/> should prefer explicit native
    /// <see cref="Gemma4StrixNativeModel"/> dispatch before attempting managed D3D12/Vulkan backends.
    /// <see cref="InferenceEngineType.Vulkan"/> always routes to <see cref="Gemma4VulkanModel"/> when supported.
    /// </summary>
    internal static bool ShouldUseForSession(InferenceEngineType targetEngine, DeviceInfo targetDevice)
    {
        if (targetDevice.Vendor == GpuVendor.Cpu)
            return false;

        if (targetEngine is InferenceEngineType.Cpu
            or InferenceEngineType.DirectML
            or InferenceEngineType.Metal
            or InferenceEngineType.NpuSidecar)
        {
            return false;
        }

        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_DISABLE_STRIX"), "1", StringComparison.Ordinal) ||
            string.Equals(Environment.GetEnvironmentVariable("GLACIER_USE_STRIX"), "0", StringComparison.Ordinal) ||
            string.Equals(Environment.GetEnvironmentVariable("GLACIER_GEMMA4_STRIX"), "0", StringComparison.Ordinal))
        {
            return false;
        }

        return string.Equals(Environment.GetEnvironmentVariable("GLACIER_GEMMA4_STRIX"), "1", StringComparison.Ordinal) ||
               string.Equals(Environment.GetEnvironmentVariable("GLACIER_USE_STRIX"), "1", StringComparison.Ordinal) ||
               string.Equals(Environment.GetEnvironmentVariable("GLACIER_STRIX"), "1", StringComparison.Ordinal) ||
               string.Equals(Environment.GetEnvironmentVariable("GLACIER_ENGINE"), "strix", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Removes Gemma 4 turn, channel, tool, and control-token markers (and embedded NULs) from untrusted text.
    /// Repeats until stable to defeat nested splices.
    /// </summary>
    public static string SanitizeControlTokens(string? text)
    {
        if (string.IsNullOrEmpty(text)) return string.Empty;

        string current = text.Replace("\0", string.Empty, StringComparison.Ordinal);
        for (int pass = 0; pass < 16; pass++)
        {
            string before = current;
            foreach (string token in ControlTokens)
                current = current.Replace(token, string.Empty, StringComparison.OrdinalIgnoreCase);
            if (string.Equals(current, before, StringComparison.Ordinal))
                return current;
        }

        return current.Replace("<|", string.Empty, StringComparison.Ordinal)
                      .Replace("|>", string.Empty, StringComparison.Ordinal)
                      .Replace("<", string.Empty, StringComparison.Ordinal)
                      .Replace(">", string.Empty, StringComparison.Ordinal);
    }

    /// <summary>
    /// Formats a Gemma 4 turn-based chat prompt with optional system instruction and thinking channel control.
    /// </summary>
    public static string FormatChatPrompt(
        string userPrompt,
        string? systemPrompt = null,
        bool enableThinking = false)
    {
        ArgumentNullException.ThrowIfNull(userPrompt);
        string safeUser = SanitizeControlTokens(userPrompt);
        string safeSystem = SanitizeControlTokens(systemPrompt);

        var sb = new StringBuilder();
        sb.Append("<bos>");
        if (safeSystem.Length > 0)
        {
            sb.Append("<|turn>system\n").Append(safeSystem).Append("<turn|>\n");
        }
        sb.Append("<|turn>user\n").Append(safeUser).Append("<turn|>\n");
        sb.Append("<|turn>model\n");
        sb.Append(enableThinking ? "<|channel>thought\n" : "<|channel>thought\n<channel|>");
        return sb.ToString();
    }

    public Qwen4StrixNativeModel Inner => _inner;
    public int VocabSize => _inner.VocabSize;
    public int EosToken => _inner.EosToken;
    public KvCachePrecision KvPrecision => _inner.KvPrecision;
    public bool SupportsDeviceSampling => _inner.SupportsDeviceSampling;

    public void ResetKvCache() => _inner.ResetKvCache();

    public void Forward(int token, int pos, Span<float> logits, bool computeLogits = true)
        => _inner.Forward(token, pos, logits, computeLogits);

    public void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
        => _inner.ForwardBatch(tokens, startPos, logits, computeLogits);

    public void ForwardDeviceOnly(int token, int pos, bool computeLogits = true)
        => _inner.ForwardDeviceOnly(token, pos, computeLogits);

    public void ForwardBatchDeviceOnly(ReadOnlySpan<int> tokens, int startPos, bool computeLogits = true)
        => _inner.ForwardBatchDeviceOnly(tokens, startPos, computeLogits);

    public int SampleDeviceToken(SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
        => _inner.SampleDeviceToken(options, recentTokens, fallbackSampler);

    public int ForwardAndSampleDevice(
        int token,
        int pos,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Sampler fallbackSampler)
        => _inner.ForwardAndSampleDevice(token, pos, options, recentTokens, fallbackSampler);

    public void CopyDeviceLogitsToHost(Span<float> destination)
        => _inner.CopyDeviceLogitsToHost(destination);

    public void PrefillEmbeddings(ReadOnlySpan<float> embeddings, int nTokens, int startPos, Span<float> logits = default)
        => _inner.PrefillEmbeddings(embeddings, nTokens, startPos, logits);

    public void EncodeImageTokens(ReadOnlySpan<float> softTokens, int nTokens, int startPos)
        => _inner.EncodeImageTokens(softTokens, nTokens, startPos);

    public void EncodeAudioTokens(ReadOnlySpan<float> softTokens, int nTokens, int startPos)
        => _inner.EncodeAudioTokens(softTokens, nTokens, startPos);

    public int[] Encode(string text, bool parseSpecial = true) => _inner.Encode(text, parseSpecial);

    public string Decode(ReadOnlySpan<int> tokenIds) => _inner.Decode(tokenIds);

    public StrixGenerationMetrics Generate(
        ReadOnlySpan<int> promptTokens,
        SamplingOptions options,
        Func<int, string, bool>? onToken = null,
        ulong seed = 0,
        bool enableThinking = false)
        => _inner.Generate(promptTokens, options, onToken, seed, enableThinking);

    public void Dispose() => _inner.Dispose();
}
