namespace Glacier.Inference.Gpu.Strix;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Sampling;

/// <summary>
/// Load configuration passed across the C ABI into <c>Glacier.Engine</c> (<c>libglacier_engine</c> / legacy <c>libglacier_strix</c>).
/// </summary>
public sealed class StrixLoadOptions
{
    public required string ModelGgufPath { get; init; }
    public string? EngramGgufPath { get; init; }
    public string? MtpGgufPath { get; init; }
    public string? ShortlistPath { get; init; }
    public string? CsvSvdPath { get; init; }
    public string? ShaderDir { get; init; }
    public string? DFlash2GgufPath { get; init; }
    public string? CacheDiskDir { get; init; }
    public string? SteerPath { get; init; }
    public int DeviceOrdinal { get; init; } = 0;
    public int MaxSeqLen { get; init; } = 8192;
    public int MaxBatch { get; init; } = 512;
    public bool UseMtp { get; init; } = true;
    public int MtpDepth { get; init; } = 2;
    public bool UseTreeMtp { get; init; } = false;
    public bool UseCsvSvd { get; init; } = false;
    public bool UseCpuShortlist { get; init; } = false;
    public float AdaptiveKThreshold { get; init; } = 1.0f;
    public int AdaptiveKMin { get; init; } = 8;
    public int MoeSpecBudget { get; init; } = 0;
    public bool UseInt8Kv { get; init; } = false;

    /// <summary>
    /// PLE Engram direct SSD streaming mode: <c>null</c> = honor <c>STRIX_ENGRAM_DIRECT</c> env (default),
    /// <c>false</c> = mmap, <c>true</c> = direct SSD streaming.
    /// </summary>
    public bool? UseEngramDirect { get; init; } = null;

    /// <summary>Force online Tier-2 FWHT Hadamard rotation (<c>false</c> auto-detects from GGUF metadata).</summary>
    public bool UseHadamard { get; init; } = false;

    /// <summary>
    /// Prompt-Lookup O(1) suffix matcher: <c>null</c> = auto (enabled when <see cref="UseMtp"/> is true),
    /// <c>false</c> = force OFF, <c>true</c> = force ON.
    /// </summary>
    public bool? UsePromptLookup { get; init; } = null;

    /// <summary>Maximum verbatim draft tokens proposed per Prompt-Lookup round (3..7, default 6).</summary>
    public int LookupMax { get; init; } = 6;

    /// <summary>
    /// DFlash2 block-diffusion weight quantization mode: <c>0</c> = BF16, <c>1</c> = Q8_0,
    /// <c>2</c> = Q4_K(big)+Q8_0(small) (default 2).
    /// </summary>
    public int DFlash2Q8 { get; init; } = 2;

    /// <summary>Maximum DFlash2 draft tokens verified per round (1..7, default 5).</summary>
    public int DFlash2Depth { get; init; } = 5;

    /// <summary>
    /// Safe-Fallback Hybrid Drafter Router (DFlash2 &lt;-&gt; blk.40 MTP): <c>null</c> = auto (enabled when both
    /// DFlash2 and MTP are loaded), <c>false</c> = force OFF, <c>true</c> = force ON.
    /// </summary>
    public bool? UseHybridRouter { get; init; } = null;

    /// <summary>Context position threshold at/above which Hybrid Router switches to blk.40 MTP (default 8192).</summary>
    public int DrafterLongCtx { get; init; } = 8192;

    /// <summary>NVMe disk prefix cache budget in GiB (0 = auto min(free/2, 64 GiB), default 64).</summary>
    public int CacheDiskGb { get; init; } = 64;

    /// <summary>When <see cref="SteerPath"/> is set, apply steering only while thinking mode is enabled.</summary>
    public bool SteerThinkingOnly { get; init; } = false;

    /// <summary>Number of tail trunk layers keeping routed MoE experts resident on CPU (0 = all GPU).</summary>
    public int MoeCpuLayers { get; init; } = 0;

    /// <summary>Tier 1/2 host arena budget in MiB (<c>0</c> = auto via OS headroom floor).</summary>
    public uint ArenaBudgetMb { get; init; } = 0;

    /// <summary>Tier 0 resident GPU/UMA expert pool budget in MiB (<c>0</c> = auto).</summary>
    public uint VramExpertBudgetMb { get; init; } = 0;

    /// <summary>Enable asynchronous DMA prefetch for Tier 1/2 MoE expert streaming (default <c>true</c>).</summary>
    public bool EnableAsyncPrefetch { get; init; } = true;

    /// <summary>Optional path to a <c>.gmoe.profile</c> routing histogram file for Tier 0 hot-expert seeding.</summary>
    public string? GmoeProfilePath { get; init; } = null;
}

/// <summary>
/// Telemetry returned by <see cref="Qwen4StrixNativeModel.Generate"/>.
/// </summary>
public readonly record struct StrixGenerationMetrics(
    int PromptTokens,
    int GeneratedTokens,
    double PrefillMs,
    double DecodeMs,
    double PrefillTokPerSec,
    double DecodeTokPerSec,
    double MtpAcceptRate,
    double MtpMeanAcceptLen,
    long MtpRounds,
    long MtpAcceptedTokens);

/// <summary>
/// Thin NativeAOT-compatible <c>[LibraryImport]</c> wrapper bridging <c>Glacier.Inference</c>
/// to the bare-metal C++20 + Vulkan 1.4 RADV + Zen 5 AVX-512 <c>Glacier.Engine</c> (<c>libglacier_engine</c> / legacy <c>libglacier_strix</c>) engine.
/// </summary>
public sealed unsafe partial class Qwen4StrixNativeModel : ID3D12Model
{
    private const string NativeLib = "libglacier_strix";
    internal const int ExpectedAbiVersion = 3;

    [StructLayout(LayoutKind.Sequential)]
    internal struct NativeLoadParams
    {
        public uint StructSize;
        public int DeviceOrdinal;
        public byte* ModelGgufPath;
        public byte* EngramGgufPath;
        public byte* MtpGgufPath;
        public byte* ShortlistPath;
        public byte* CsvSvdPath;
        public byte* ShaderDir;
        public byte* DFlash2GgufPath;
        public byte* CacheDiskDir;
        public byte* SteerPath;
        public int MaxSeqLen;
        public int MaxBatch;
        public int UseMtp;
        public int MtpDepth;
        public int UseTreeMtp;
        public int UseCsvSvd;
        public int UseCpuShortlist;
        public float AdaptiveKThreshold;
        public int AdaptiveKMin;
        public int MoeSpecBudget;
        public int UseInt8Kv;
        public int UseEngramDirect;
        public int UseHadamard;
        public int UsePromptLookup;
        public int LookupMax;
        public int DFlash2Q8;
        public int DFlash2Depth;
        public int UseHybridRouter;
        public int DrafterLongCtx;
        public int CacheDiskGb;
        public int SteerThinkingOnly;
        public int MoeCpuLayers;
        public uint ArenaBudgetMb;
        public uint VramExpertBudgetMb;
        public uint EnableAsyncPrefetch;
        public uint ReservedTierFlags;
        public byte* GmoeProfilePath;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct NativeGenParams
    {
        public int MaxTokens;
        public float Temperature;
        public int TopK;
        public float TopP;
        public ulong Seed;
        public int EnableThinking;
        public int MaxThinkTokens;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct NativeMetrics
    {
        public int PromptTokens;
        public int GeneratedTokens;
        public double PrefillMs;
        public double DecodeMs;
        public double PrefillTokPerSec;
        public double DecodeTokPerSec;
        public double MtpAcceptRate;
        public double MtpMeanAcceptLen;
        public long MtpRounds;
        public long MtpAcceptedTokens;
    }

    [LibraryImport(NativeLib, EntryPoint = "strix_version")]
    private static partial byte* NativeVersion();

    [LibraryImport(NativeLib, EntryPoint = "strix_abi_version")]
    private static partial int NativeAbiVersion();

    [LibraryImport(NativeLib, EntryPoint = "strix_default_load_params")]
    private static partial void NativeDefaultLoadParams(NativeLoadParams* p);

    [LibraryImport(NativeLib, EntryPoint = "strix_default_gen_params")]
    private static partial void NativeDefaultGenParams(NativeGenParams* p);

    [LibraryImport(NativeLib, EntryPoint = "strix_load")]
    private static partial IntPtr NativeLoad(NativeLoadParams* p, byte* errBuf, nuint errBufLen);

    [LibraryImport(NativeLib, EntryPoint = "strix_free")]
    private static partial void NativeFree(IntPtr engine);

    [LibraryImport(NativeLib, EntryPoint = "strix_reset")]
    private static partial void NativeReset(IntPtr engine);

    [LibraryImport(NativeLib, EntryPoint = "strix_prefill")]
    private static partial int NativePrefill(IntPtr engine, int* tokens, int nTokens, int startPos, float* outLogits);

    [LibraryImport(NativeLib, EntryPoint = "strix_step")]
    private static partial int NativeStep(
        IntPtr engine,
        int tokenId,
        int pos,
        NativeGenParams* genParams,
        int* outTokens,
        int maxOut,
        float* outLogits);

    [LibraryImport(NativeLib, EntryPoint = "strix_generate")]
    private static partial int NativeGenerate(
        IntPtr engine,
        int* promptTokens,
        int nPrompt,
        NativeGenParams* genParams,
        delegate* unmanaged[Cdecl]<int, byte*, void*, int> callback,
        void* userData,
        NativeMetrics* outMetrics);

    [LibraryImport(NativeLib, EntryPoint = "strix_prefill_embeddings")]
    private static partial int NativePrefillEmbeddings(IntPtr engine, float* embeddings, int nTokens, int startPos, float* outLogits);

    [LibraryImport(NativeLib, EntryPoint = "strix_encode_image_tokens")]
    private static partial int NativeEncodeImageTokens(IntPtr engine, float* softTokens, int nTokens, int startPos);

    [LibraryImport(NativeLib, EntryPoint = "strix_encode_audio_tokens")]
    private static partial int NativeEncodeAudioTokens(IntPtr engine, float* softTokens, int nTokens, int startPos);

    [LibraryImport(NativeLib, EntryPoint = "strix_vocab_size")]
    private static partial int NativeVocabSize(IntPtr engine);

    [LibraryImport(NativeLib, EntryPoint = "strix_eos_token")]
    private static partial int NativeEosToken(IntPtr engine);

    [LibraryImport(NativeLib, EntryPoint = "strix_encode")]
    private static partial int NativeEncode(IntPtr engine, byte* utf8Text, int parseSpecial, int* outIds, int maxIds);

    [LibraryImport(NativeLib, EntryPoint = "strix_decode")]
    private static partial int NativeDecode(IntPtr engine, int* ids, int nIds, byte* outUtf8, int maxBytes);

    private IntPtr _handle;
    private readonly int _vocabSize;
    private readonly int _eosToken;
    private readonly bool _useInt8Kv;
    private readonly float[] _lastLogits;
    private int _lastSampledToken = -1;
    private bool _disposed;

    public int VocabSize => _vocabSize;
    public int EosToken => _eosToken;
    public KvCachePrecision KvPrecision => ResolveKvPrecision(_useInt8Kv);
    public bool SupportsDeviceSampling => true;

    internal static KvCachePrecision ResolveKvPrecision(bool useInt8Kv)
        => useInt8Kv ? KvCachePrecision.Q8_0 : KvCachePrecision.Fp16;

    internal static void ValidateAbiVersion(int actualAbiVersion, string? nativeVersion)
    {
        if (actualAbiVersion != ExpectedAbiVersion)
        {
            throw new InvalidOperationException(
                $"Glacier.Engine ABI version mismatch: managed wrapper expects ABI v{ExpectedAbiVersion}, " +
                $"but native library '{NativeLib}' (version '{nativeVersion ?? "unknown"}') reported ABI v{actualAbiVersion}. " +
                "Rebuild Glacier.Engine (libglacier_engine / libglacier_strix) and Glacier.Inference from matching commits.");
        }
    }

    internal static void PopulateNativeLoadParams(
        StrixLoadOptions options,
        ref NativeLoadParams nativeParams,
        byte* pModel,
        byte* pEngram,
        byte* pMtp,
        byte* pShortlist,
        byte* pCsvSvd,
        byte* pShaderDir,
        byte* pDflash2,
        byte* pCacheDisk,
        byte* pSteer,
        byte* pGmoeProfile = null)
    {
        nativeParams.StructSize = (uint)sizeof(NativeLoadParams);
        nativeParams.DeviceOrdinal = options.DeviceOrdinal;
        nativeParams.ModelGgufPath = pModel;
        nativeParams.EngramGgufPath = pEngram;
        nativeParams.MtpGgufPath = pMtp;
        nativeParams.ShortlistPath = pShortlist;
        nativeParams.CsvSvdPath = pCsvSvd;
        nativeParams.ShaderDir = pShaderDir;
        nativeParams.DFlash2GgufPath = pDflash2;
        nativeParams.CacheDiskDir = pCacheDisk;
        nativeParams.SteerPath = pSteer;
        nativeParams.MaxSeqLen = options.MaxSeqLen;
        nativeParams.MaxBatch = options.MaxBatch;
        nativeParams.UseMtp = options.UseMtp ? 1 : 0;
        nativeParams.MtpDepth = options.MtpDepth;
        nativeParams.UseTreeMtp = options.UseTreeMtp ? 1 : 0;
        nativeParams.UseCsvSvd = options.UseCsvSvd ? 1 : 0;
        nativeParams.UseCpuShortlist = options.UseCpuShortlist ? 1 : 0;
        nativeParams.AdaptiveKThreshold = options.AdaptiveKThreshold;
        nativeParams.AdaptiveKMin = options.AdaptiveKMin;
        nativeParams.MoeSpecBudget = options.MoeSpecBudget;
        nativeParams.UseInt8Kv = options.UseInt8Kv ? 1 : 0;
        nativeParams.UseEngramDirect = options.UseEngramDirect is null ? -1 : (options.UseEngramDirect.Value ? 1 : 0);
        nativeParams.UseHadamard = options.UseHadamard ? 1 : 0;
        nativeParams.UsePromptLookup = options.UsePromptLookup is null ? -1 : (options.UsePromptLookup.Value ? 1 : 0);
        nativeParams.LookupMax = options.LookupMax;
        nativeParams.DFlash2Q8 = options.DFlash2Q8;
        nativeParams.DFlash2Depth = options.DFlash2Depth;
        nativeParams.UseHybridRouter = options.UseHybridRouter is null ? -1 : (options.UseHybridRouter.Value ? 1 : 0);
        nativeParams.DrafterLongCtx = options.DrafterLongCtx;
        nativeParams.CacheDiskGb = options.CacheDiskGb;
        nativeParams.SteerThinkingOnly = options.SteerThinkingOnly ? 1 : 0;
        nativeParams.MoeCpuLayers = options.MoeCpuLayers;
        nativeParams.ArenaBudgetMb = options.ArenaBudgetMb;
        nativeParams.VramExpertBudgetMb = options.VramExpertBudgetMb;
        nativeParams.EnableAsyncPrefetch = options.EnableAsyncPrefetch ? 1u : 0u;
        nativeParams.ReservedTierFlags = 0u;
        nativeParams.GmoeProfilePath = pGmoeProfile;
    }

    public Qwen4StrixNativeModel(StrixLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrWhiteSpace(options.ModelGgufPath))
            throw new ArgumentException("ModelGgufPath is required.", nameof(options));

        ValidateAbiVersion(NativeAbiVersion(), Marshal.PtrToStringUTF8((IntPtr)NativeVersion()));

        byte[]? modelBytes = ToNullTerminatedUtf8(options.ModelGgufPath);
        byte[]? engramBytes = ToNullTerminatedUtf8(options.EngramGgufPath);
        byte[]? mtpBytes = ToNullTerminatedUtf8(options.MtpGgufPath);
        byte[]? shortlistBytes = ToNullTerminatedUtf8(options.ShortlistPath);
        byte[]? csvSvdBytes = ToNullTerminatedUtf8(options.CsvSvdPath);
        byte[]? shaderDirBytes = ToNullTerminatedUtf8(options.ShaderDir);
        byte[]? dflash2Bytes = ToNullTerminatedUtf8(options.DFlash2GgufPath);
        byte[]? cacheDiskBytes = ToNullTerminatedUtf8(options.CacheDiskDir);
        byte[]? steerBytes = ToNullTerminatedUtf8(options.SteerPath);
        byte[]? gmoeProfileBytes = ToNullTerminatedUtf8(options.GmoeProfilePath);
        byte[] errBuf = new byte[1024];

        fixed (byte* pModel = modelBytes)
        fixed (byte* pEngram = engramBytes)
        fixed (byte* pMtp = mtpBytes)
        fixed (byte* pShortlist = shortlistBytes)
        fixed (byte* pCsvSvd = csvSvdBytes)
        fixed (byte* pShaderDir = shaderDirBytes)
        fixed (byte* pDflash2 = dflash2Bytes)
        fixed (byte* pCacheDisk = cacheDiskBytes)
        fixed (byte* pSteer = steerBytes)
        fixed (byte* pGmoeProfile = gmoeProfileBytes)
        fixed (byte* pErr = errBuf)
        {
            NativeLoadParams nativeParams = default;
            NativeDefaultLoadParams(&nativeParams);
            PopulateNativeLoadParams(
                options,
                ref nativeParams,
                pModel,
                pEngram,
                pMtp,
                pShortlist,
                pCsvSvd,
                pShaderDir,
                pDflash2,
                pCacheDisk,
                pSteer,
                pGmoeProfile);

            _handle = NativeLoad(&nativeParams, pErr, (nuint)errBuf.Length);
            if (_handle == IntPtr.Zero)
            {
                string msg = Marshal.PtrToStringUTF8((IntPtr)pErr) ?? "Unknown strix_load error.";
                throw new InvalidOperationException($"Failed to initialize Glacier.Engine native engine: {msg}");
            }
        }

        _useInt8Kv = options.UseInt8Kv;
        _vocabSize = NativeVocabSize(_handle);
        _eosToken = NativeEosToken(_handle);
        _lastLogits = _vocabSize > 0 ? new float[_vocabSize] : Array.Empty<float>();
    }

    public void ResetKvCache()
    {
        ThrowIfDisposed();
        _lastSampledToken = -1;
        NativeReset(_handle);
    }

    internal static void ValidateLogitsBuffer(int vocabSize, int logitsLength, bool computeLogits)
    {
        if (computeLogits && logitsLength > 0 && logitsLength < vocabSize)
        {
            throw new ArgumentException(
                $"Logits buffer length ({logitsLength}) must be at least VocabSize ({vocabSize}) when computeLogits is true.",
                "logits");
        }
    }

    public void Forward(int token, int pos, Span<float> logits, bool computeLogits = true)
    {
        ThrowIfDisposed();
        ValidateLogitsBuffer(_vocabSize, logits.Length, computeLogits);
        NativeGenParams gp = default;
        NativeDefaultGenParams(&gp);
        gp.Temperature = 0.0f;
        gp.TopK = 1;
        gp.TopP = 1.0f;
        gp.MaxTokens = 1;

        int emittedToken = 0;
        if (computeLogits && !logits.IsEmpty)
        {
            fixed (float* pLogits = logits)
            {
                int rc = NativeStep(_handle, token, pos, &gp, &emittedToken, 1, pLogits);
                if (rc < 0)
                    throw new InvalidOperationException($"strix_step failed with status {rc}.");
            }
        }
        else
        {
            int rc = NativeStep(_handle, token, pos, &gp, &emittedToken, 1, null);
            if (rc < 0)
                throw new InvalidOperationException($"strix_step failed with status {rc}.");
        }
        _lastSampledToken = emittedToken;
    }

    public void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
    {
        ThrowIfDisposed();
        if (tokens.IsEmpty) return;
        ValidateLogitsBuffer(_vocabSize, logits.Length, computeLogits);

        fixed (int* pToks = tokens)
        {
            if (computeLogits && !logits.IsEmpty)
            {
                fixed (float* pLogits = logits)
                {
                    int rc = NativePrefill(_handle, pToks, tokens.Length, startPos, pLogits);
                    if (rc != 0)
                        throw new InvalidOperationException($"strix_prefill failed with status {rc}.");
                }
            }
            else
            {
                int rc = NativePrefill(_handle, pToks, tokens.Length, startPos, null);
                if (rc != 0)
                    throw new InvalidOperationException($"strix_prefill failed with status {rc}.");
            }
        }
    }

    public void ForwardDeviceOnly(int token, int pos, bool computeLogits = true)
    {
        ThrowIfDisposed();
        if (computeLogits && _lastLogits.Length > 0)
        {
            Forward(token, pos, _lastLogits, computeLogits: true);
        }
        else
        {
            Forward(token, pos, Span<float>.Empty, computeLogits: false);
        }
    }

    public void ForwardBatchDeviceOnly(ReadOnlySpan<int> tokens, int startPos, bool computeLogits = true)
    {
        ThrowIfDisposed();
        if (computeLogits && _lastLogits.Length > 0)
        {
            ForwardBatch(tokens, startPos, _lastLogits, computeLogits: true);
        }
        else
        {
            ForwardBatch(tokens, startPos, Span<float>.Empty, computeLogits: false);
        }
    }

    public int SampleDeviceToken(SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(options);
        if (options.Temperature <= Sampler.GreedyTemperatureThreshold && _lastSampledToken >= 0)
        {
            return _lastSampledToken;
        }
        ArgumentNullException.ThrowIfNull(fallbackSampler);
        return fallbackSampler.Sample(_lastLogits, options, recentTokens);
    }

    public int ForwardAndSampleDevice(
        int token,
        int pos,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Sampler fallbackSampler)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(options);

        NativeGenParams gp = default;
        NativeDefaultGenParams(&gp);
        gp.MaxTokens = 1;
        gp.Temperature = options.Temperature;
        gp.TopK = options.TopK;
        gp.TopP = options.TopP;
        gp.Seed = 0;

        int emittedToken = 0;
        int rc = NativeStep(_handle, token, pos, &gp, &emittedToken, 1, null);
        if (rc < 0)
            throw new InvalidOperationException($"strix_step failed with status {rc}.");
        _lastSampledToken = emittedToken;
        return emittedToken;
    }

    public void CopyDeviceLogitsToHost(Span<float> destination)
    {
        ThrowIfDisposed();
        int n = Math.Min(destination.Length, _lastLogits.Length);
        _lastLogits.AsSpan(0, n).CopyTo(destination);
    }

    /// <summary>
    /// High-throughput single-P/Invoke native generation loop (prefill + full MTP-tree decode inside C++).
    /// Return <c>false</c> from <paramref name="onToken"/> to stop early.
    /// </summary>
    public StrixGenerationMetrics Generate(
        ReadOnlySpan<int> promptTokens,
        SamplingOptions options,
        Func<int, string, bool>? onToken = null,
        ulong seed = 0,
        bool enableThinking = false)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(options);

        NativeGenParams gp = default;
        NativeDefaultGenParams(&gp);
        gp.MaxTokens = options.MaxTokens;
        gp.Temperature = options.Temperature;
        gp.TopK = options.TopK;
        gp.TopP = options.TopP;
        gp.Seed = seed;
        gp.EnableThinking = enableThinking ? 1 : 0;
        gp.MaxThinkTokens = options.MaxReasoningTokens;

        NativeMetrics metrics = default;
        GCHandle cbHandle = default;
        TokenCallbackState? cbState = null;
        try
        {
            void* userData = null;
            delegate* unmanaged[Cdecl]<int, byte*, void*, int> cbPtr = null;
            if (onToken is not null)
            {
                cbState = new TokenCallbackState(onToken);
                cbHandle = GCHandle.Alloc(cbState);
                userData = (void*)GCHandle.ToIntPtr(cbHandle);
                cbPtr = &NativeTokenTrampoline;
            }

            fixed (int* pPrompt = promptTokens)
            {
                int rc = NativeGenerate(_handle, pPrompt, promptTokens.Length, &gp, cbPtr, userData, &metrics);
                cbState?.CapturedException?.Throw();
                if (rc < 0)
                    throw new InvalidOperationException($"strix_generate failed with status {rc}.");
            }
        }
        finally
        {
            if (cbHandle.IsAllocated) cbHandle.Free();
        }

        return new StrixGenerationMetrics(
            metrics.PromptTokens,
            metrics.GeneratedTokens,
            metrics.PrefillMs,
            metrics.DecodeMs,
            metrics.PrefillTokPerSec,
            metrics.DecodeTokPerSec,
            metrics.MtpAcceptRate,
            metrics.MtpMeanAcceptLen,
            metrics.MtpRounds,
            metrics.MtpAcceptedTokens);
    }

    /// <summary>
    /// Prefills pre-projected multimodal soft-token embeddings (<c>[nTokens, d_model]</c>, row-major FP32)
    /// into a native Gemma 4 engine via C ABI v3.
    /// </summary>
    public void PrefillEmbeddings(ReadOnlySpan<float> embeddings, int nTokens, int startPos, Span<float> logits = default)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nTokens);
        ArgumentOutOfRangeException.ThrowIfNegative(startPos);
        if (embeddings.Length < nTokens)
            throw new ArgumentException($"Embeddings span length ({embeddings.Length}) is smaller than nTokens ({nTokens}).", nameof(embeddings));
        if (!logits.IsEmpty && logits.Length < _vocabSize)
            throw new ArgumentException($"Logits span length ({logits.Length}) is smaller than vocab size ({_vocabSize}).", nameof(logits));

        fixed (float* pEmb = embeddings)
        fixed (float* pLogits = logits)
        {
            int rc = NativePrefillEmbeddings(_handle, pEmb, nTokens, startPos, logits.IsEmpty ? null : pLogits);
            if (rc < 0)
                throw new InvalidOperationException($"strix_prefill_embeddings failed with status {rc}.");
        }
        if (!logits.IsEmpty)
        {
            logits[.._vocabSize].CopyTo(_lastLogits);
        }
    }

    /// <summary>
    /// Encodes and prefills vision tower soft tokens (<c>[nTokens, d_model]</c>, row-major FP32) into Gemma 4.
    /// </summary>
    public void EncodeImageTokens(ReadOnlySpan<float> softTokens, int nTokens, int startPos)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nTokens);
        ArgumentOutOfRangeException.ThrowIfNegative(startPos);
        if (softTokens.Length < nTokens)
            throw new ArgumentException($"softTokens span length ({softTokens.Length}) is smaller than nTokens ({nTokens}).", nameof(softTokens));

        fixed (float* pTok = softTokens)
        {
            int rc = NativeEncodeImageTokens(_handle, pTok, nTokens, startPos);
            if (rc < 0)
                throw new InvalidOperationException($"strix_encode_image_tokens failed with status {rc}.");
        }
    }

    /// <summary>
    /// Encodes and prefills audio conformer soft tokens (<c>[nTokens, d_model]</c>, row-major FP32) into Gemma 4.
    /// </summary>
    public void EncodeAudioTokens(ReadOnlySpan<float> softTokens, int nTokens, int startPos)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nTokens);
        ArgumentOutOfRangeException.ThrowIfNegative(startPos);
        if (softTokens.Length < nTokens)
            throw new ArgumentException($"softTokens span length ({softTokens.Length}) is smaller than nTokens ({nTokens}).", nameof(softTokens));

        fixed (float* pTok = softTokens)
        {
            int rc = NativeEncodeAudioTokens(_handle, pTok, nTokens, startPos);
            if (rc < 0)
                throw new InvalidOperationException($"strix_encode_audio_tokens failed with status {rc}.");
        }
    }

    public int[] Encode(string text, bool parseSpecial = true)
    {
        ThrowIfDisposed();
        if (string.IsNullOrEmpty(text)) return Array.Empty<int>();
        byte[] utf8 = ToNullTerminatedUtf8(text)!;
        int cap = Math.Max(64, utf8.Length + 16);
        int[] buf = new int[cap];
        fixed (byte* pText = utf8)
        fixed (int* pIds = buf)
        {
            int n = NativeEncode(_handle, pText, parseSpecial ? 1 : 0, pIds, buf.Length);
            if (n < 0)
                throw new InvalidOperationException($"strix_encode failed with status {n}.");
            if (n == buf.Length) return buf;
            return buf.AsSpan(0, n).ToArray();
        }
    }

    public string Decode(ReadOnlySpan<int> tokenIds)
    {
        ThrowIfDisposed();
        if (tokenIds.IsEmpty) return string.Empty;
        byte[] buf = new byte[Math.Max(256, tokenIds.Length * 16)];
        fixed (int* pIds = tokenIds)
        {
            int n;
            fixed (byte* pOut = buf)
            {
                n = NativeDecode(_handle, pIds, tokenIds.Length, pOut, buf.Length);
                if (n < 0)
                    throw new InvalidOperationException($"strix_decode failed with status {n}.");
            }

            if (n >= buf.Length - 1)
            {
                int totalBytes = NativeDecode(_handle, pIds, tokenIds.Length, null, 0);
                if (totalBytes < 0)
                    throw new InvalidOperationException($"strix_decode failed with status {totalBytes}.");
                if (totalBytes > n)
                {
                    buf = new byte[totalBytes + 1];
                    fixed (byte* pOut = buf)
                    {
                        n = NativeDecode(_handle, pIds, tokenIds.Length, pOut, buf.Length);
                        if (n < 0)
                            throw new InvalidOperationException($"strix_decode failed with status {n}.");
                    }
                }
            }

            return Encoding.UTF8.GetString(buf, 0, n);
        }
    }

    private sealed class TokenCallbackState(Func<int, string, bool> callback)
    {
        public Func<int, string, bool> Callback { get; } = callback;
        public ExceptionDispatchInfo? CapturedException { get; set; }
    }

    internal static Exception? InvokeNativeTokenTrampolineForTest(
        Func<int, string, bool> callback,
        int tokenId,
        ReadOnlySpan<byte> nullTerminatedUtf8,
        out int returnCode)
    {
        var state = new TokenCallbackState(callback);
        GCHandle handle = GCHandle.Alloc(state);
        try
        {
            fixed (byte* pUtf8 = nullTerminatedUtf8)
            {
                delegate* unmanaged[Cdecl]<int, byte*, void*, int> fn = &NativeTokenTrampoline;
                returnCode = fn(tokenId, pUtf8, (void*)GCHandle.ToIntPtr(handle));
            }
        }
        finally
        {
            if (handle.IsAllocated) handle.Free();
        }
        return state.CapturedException?.SourceException;
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static int NativeTokenTrampoline(int tokenId, byte* utf8Piece, void* userData)
    {
        if (userData == null) return 0;
        var handle = GCHandle.FromIntPtr((IntPtr)userData);
        if (handle.Target is not TokenCallbackState state) return 0;
        try
        {
            string piece = utf8Piece != null ? (Marshal.PtrToStringUTF8((IntPtr)utf8Piece) ?? string.Empty) : string.Empty;
            return state.Callback(tokenId, piece) ? 0 : 1;
        }
        catch (Exception ex)
        {
            state.CapturedException = ExceptionDispatchInfo.Capture(ex);
            return 1;
        }
    }

    internal static byte[]? ToNullTerminatedUtf8(string? s)
    {
        if (s is null) return null;
        int byteCount = Encoding.UTF8.GetByteCount(s);
        byte[] buf = new byte[byteCount + 1];
        Encoding.UTF8.GetBytes(s, buf);
        buf[byteCount] = 0;
        return buf;
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed || _handle == IntPtr.Zero, this);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_handle != IntPtr.Zero)
        {
            NativeFree(_handle);
            _handle = IntPtr.Zero;
        }
    }
}
