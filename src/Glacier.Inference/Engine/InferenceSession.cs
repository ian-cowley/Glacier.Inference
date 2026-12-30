namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Config;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Gpu.Strix;
using Glacier.Inference.Grammar;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Pipeline;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Target computing hardware for inference execution.
/// </summary>
public enum InferenceDevice
{
    Auto,
    Gpu,
    Cpu
}

/// <summary>
/// Telemetry metrics for a generation session.
/// </summary>
public sealed record GenerationMetrics
{
    public int PromptTokens { get; init; }
    public int CachedPromptTokens { get; init; }
    public int EvaluatedPromptTokens => Math.Max(0, PromptTokens - CachedPromptTokens);
    public int GeneratedTokens { get; init; }
    public TimeSpan PromptEvalDuration { get; init; }
    public TimeSpan GenerationDuration { get; init; }
    public TimeSpan TotalDuration { get; init; }

    public double PromptTokensPerSecond =>
        PromptEvalDuration.TotalSeconds > 0 ? EvaluatedPromptTokens / PromptEvalDuration.TotalSeconds : 0;

    public double GenerationTokensPerSecond =>
        GenerationDuration.TotalSeconds > 0 ? GeneratedTokens / GenerationDuration.TotalSeconds : 0;
}

/// <summary>
/// Result of an autoregressive inference generation.
/// </summary>
public sealed record GenerationResult
{
    public required string Text { get; init; }
    public required GenerationMetrics Metrics { get; init; }
    public required string FinishReason { get; init; }
}

/// <summary>
/// High-performance LLM generation session managing KV cache, model forward passes, and token streaming.
/// Supports both Bare-Metal GPU execution on NVIDIA GPUs and multi-threaded SIMD CPU fallback.
/// </summary>
public sealed class InferenceSession : IDisposable, IClaspSelfSpeculationTarget
{
    private readonly GgufFile _gguf;
    private readonly ModelWeights _weights;
    private readonly GpuContext? _gpu;
    private readonly Qwen2GpuModel? _gpuModel;
    private readonly ID3D12Model? _d3d12Model;
    private readonly ICpuModel? _cpuModel;
    private readonly KVCache? _kvCache;
    private readonly PipelineSession? _pipelineSession;
    private readonly int _maxSeqLen;
    private readonly BpeTokenizer _tokenizer;
    private readonly Sampler _sampler;
    private readonly float[] _logits;
    private readonly PromptPrefixCache _prefixCache = new();
    private LoraAdapterWeights? _lastPrefixLora;
    private bool _deviceLogitsValid;
    private bool _stateDirty;
    private bool _disposed;

    public bool EnablePrefixCache { get; set; } = true;
    public int LastPrefillCachedTokens { get; private set; }
    public string? DiskPrefixCacheDirectory { get; private set; }
    public long DiskPrefixCacheMaxBytes { get; private set; }
    public int DiskPrefixCacheEntryCount => _prefixCache.DiskStore?.EntryCount ?? 0;
    public long DiskPrefixCacheUsedBytes => _prefixCache.DiskStore?.UsedBytes ?? 0;

    public GgufFile Gguf => _gguf;
    public ModelWeights Weights => _weights;
    public BpeTokenizer Tokenizer => _tokenizer;
    public KVCache? KVCache => _kvCache;
    public DeviceInfo Device { get; private set; }
    public InferenceEngineType Engine { get; private set; }
    public string ActiveDevice { get; private set; }
    public string ActiveBackend =>
        Engine == InferenceEngineType.Metal ? "Metal" :
        Engine == InferenceEngineType.Vulkan ? "Vulkan" :
        _gpuModel != null ? "Cuda" :
        (_d3d12Model != null
#if !ANDROID
         || _cpuModel is Gpu.D3D12.Inkling2D3D12Model
#endif
         || Engine == InferenceEngineType.DirectML) ? "Direct3D12" :
        (_pipelineSession != null && _pipelineSession.Stages.Count > 0
            ? (_pipelineSession.Stages[0].Engine == InferenceEngineType.BareMetal ? "Cuda"
               : _pipelineSession.Stages[0].Engine == InferenceEngineType.DirectML ? "Direct3D12"
               : _pipelineSession.Stages[0].Engine == InferenceEngineType.Vulkan ? "Vulkan"
               : _pipelineSession.Stages[0].Engine == InferenceEngineType.Metal ? "Metal"
               : "Cpu")
            : "Cpu");
    public Exception? FallbackException { get; private set; }
    public bool IsGpuAccelerated =>
        _gpuModel != null
        || _d3d12Model != null
        || _pipelineSession != null
#if !ANDROID
        || _cpuModel is Gpu.D3D12.Inkling2D3D12Model
#endif
        || Engine == InferenceEngineType.DirectML
        || Engine == InferenceEngineType.Metal;
    public bool IsPipelineAccelerated => _pipelineSession != null;
    public PipelineSession? PipelineSession => _pipelineSession;

    internal static string FormatVulkanModeDescription(UniversalArchitecture architecture, bool isHybridSsm, bool isMoe, bool tieredMoe = false) =>
        architecture == UniversalArchitecture.Mamba2
            ? $"Mamba-2 Hybrid SSM{(isMoe ? (tieredMoe ? " + Tiered MoE" : " + MoE") : "")}"
            : isHybridSsm
                ? $"Qwen 3.5/3.6 Gated DeltaNet{(isMoe ? (tieredMoe ? " + Tiered MoE (GPU+CPU)" : " + MoE") : "")}"
                : architecture == UniversalArchitecture.Gemma4
                    ? $"Gemma 4 ISWA{(isMoe ? " + Dual MoE" : "")}"
                    : $"Standard Dense{(isMoe ? " + MoE" : "")}";

    internal static string FormatVulkanActiveDevice(string deviceName, UniversalArchitecture architecture, bool isHybridSsm, bool isMoe, bool tieredMoe = false, KvCachePrecision kvPrecision = KvCachePrecision.Fp32) =>
        $"{deviceName} [Engine: Vulkan Compute ({FormatVulkanModeDescription(architecture, isHybridSsm, isMoe, tieredMoe)}) | KV: {kvPrecision.ToDisplayName()} | Arch: {architecture}]";
    public KvCachePrecision KvPrecision =>
        _gpuModel?.KvPrecision
        ?? _d3d12Model?.KvPrecision
        ?? _kvCache?.Precision
        ?? (_cpuModel as Gemma4Model)?.GemmaCache.Precision
        ?? KvCachePrecision.Fp32;
    public Qwen2GpuModel? GpuModel => _gpuModel;
    public ID3D12Model? D3D12Model => _d3d12Model;
    public ICpuModel? CpuModel => _cpuModel;
    public HostRamExpertArena? ExpertArena => _weights.ExpertArena;
    public IHiddenStateSource? HiddenStateSource =>
        (_cpuModel as IHiddenStateSource)
#if !ANDROID
        ?? (_d3d12Model as IHiddenStateSource)
#endif
        ;
    public DirectIoNgramTable? PleTable =>
        (_cpuModel as Qwen3HybridModel)?.PleTable
#if !ANDROID
        ?? (_d3d12Model as Qwen3HybridD3D12Model)?.PleTable
#endif
        ;
    public UniversalArchitecture Architecture => _weights.ArchitectureFamily;
    public int MaxSeqLen => _maxSeqLen;
    public int VocabSize => _weights.VocabSize;
    public int LayerCount => _weights.BlockCount;
    public int HiddenDim => _weights.EmbeddingLength;
    public bool SupportsClaspSelfSpeculation =>
        _pipelineSession == null
        && !IsRingBufferEnabled
        && !HasUnsnapshottableRecurrentState
        && ((_gpuModel != null && _gpuModel.HasContiguousKvCache)
            || (_cpuModel is CpuModelBase cpuBase && cpuBase.SupportsClaspSelfSpeculation && _kvCache != null));
    public bool SupportsLogitVerification => true;
    public bool SupportsPerStepVerificationSnapshots =>
        (_cpuModel?.SupportsPerStepVerificationSnapshots ?? false)
#if !ANDROID
        || (_d3d12Model is Qwen3HybridD3D12Model qhSnap && qhSnap.SupportsPerStepVerificationSnapshots)
        || (_d3d12Model is Qwen35VulkanModel vk35Snap && vk35Snap.SupportsPerStepVerificationSnapshots)
        || (_d3d12Model is Qwen35CudaModel cudaSnap && cudaSnap.SupportsPerStepVerificationSnapshots)
#endif
        ;
    public bool SupportsDeviceVerificationSnapshots =>
#if !ANDROID
        (_d3d12Model is Qwen35VulkanModel vk35DevSnap && vk35DevSnap.SupportsDeviceVerificationSnapshots)
        || (_d3d12Model is Qwen35CudaModel cudaDevSnap && cudaDevSnap.SupportsDeviceVerificationSnapshots);
#else
        false;
#endif
    public int MaxDeviceVerificationBatch =>
#if !ANDROID
        _d3d12Model is Qwen35VulkanModel vk35Dev ? vk35Dev.MaxDeviceVerificationBatch :
        _d3d12Model is Qwen35CudaModel cudaDev ? cudaDev.MaxDeviceVerificationBatch :
#endif
        int.MaxValue;
    public int MoeTailSkipMinRank
    {
        get => _cpuModel?.MoeTailSkipMinRank ?? 0;
        set
        {
            if (_cpuModel != null)
            {
                _cpuModel.MoeTailSkipMinRank = value;
            }
        }
    }
    public bool IsRingBufferEnabled => _kvCache?.IsRingBuffer == true && _cpuModel is not Gemma4Model;
    public long StateSnapshotBytes =>
        _cpuModel?.StateSnapshotBytes
#if !ANDROID
        ?? (_d3d12Model as Qwen3HybridD3D12Model)?.StateSnapshotBytes
        ?? (_d3d12Model as Qwen35VulkanModel)?.StateSnapshotBytes
        ?? (_d3d12Model as Qwen35CudaModel)?.StateSnapshotBytes
#endif
        ?? 0;
    public bool HasUnsnapshottableRecurrentState =>
        StateSnapshotBytes == 0 &&
        (_weights.IsHybridSsm ||
         _weights.ArchitectureFamily == UniversalArchitecture.HybridSsm ||
         (_pipelineSession != null && _weights.IsHybridSsm));
    public bool IsRamOffloadedMoe =>
#if !ANDROID
        _weights.IsMoe && (
            (_d3d12Model is Qwen3HybridD3D12Model qh && qh.TieredMoe)
            || (_d3d12Model is Qwen2D3D12Model q2 && q2.TieredMoe)
            || (_d3d12Model is Qwen35VulkanModel vk && vk.TieredMoe)
        );
#else
        false;
#endif
    public double ExpertVramHitRate =>
#if !ANDROID
        _d3d12Model is Qwen3HybridD3D12Model qh ? (qh.TieredMoe ? qh.GpuExpertExecutionRatio : 1.0) :
        _d3d12Model is Qwen35VulkanModel vk ? vk.ExpertVramHitRate :
        _d3d12Model is Qwen2D3D12Model q2 ? (q2.TieredMoe ? 0.0 : 1.0) :
#endif
        1.0;
    public bool CanOverwriteKvFromPrefix =>
        !IsRingBufferEnabled && StateSnapshotBytes == 0 && !HasUnsnapshottableRecurrentState;

    private void ValidatePositionRange(int startPos, int count, string paramName)
    {
        if (startPos < 0)
            throw new ArgumentOutOfRangeException(paramName, startPos, "Token position must be non-negative.");
        if (count > 0 && !IsRingBufferEnabled && startPos + count > _maxSeqLen)
            throw new ArgumentOutOfRangeException(paramName, startPos, $"Sequence position {startPos + count - 1} exceeds configured MaxSeqLen ({_maxSeqLen}).");
    }

    public InferenceSession(
        string modelPath,
        int maxSeqLen = 4096,
        string? device = null,
        InferenceEngineType engine = InferenceEngineType.Auto,
        KvCachePrecision kvPrecision = KvCachePrecision.Auto,
        string? split = null,
        PleIoMode pleIoMode = PleIoMode.Auto,
        ulong? hostArenaBudgetBytes = null,
        bool? tieredMoe = null,
        int? vramReserveMb = null)
    {
        ulong? explicitVramReserveBytes = WddmVramGuard.ResolveExplicitReserveBytes(vramReserveMb);
        _gguf = GgufFile.Open(modelPath);
        if (Embedding.EmbeddingGemma2Model.IsSupported(_gguf))
        {
            _gguf.Dispose();
            throw new NotSupportedException(
                "'gemma-embedding2' is an encoder-only embedding model. Use Glacier.Inference.Embedding.EmbeddingGemma2Model instead of InferenceSession.");
        }
        _weights = new ModelWeights(_gguf);
        _maxSeqLen = maxSeqLen;
        _tokenizer = new BpeTokenizer(_gguf);
        _sampler = new Sampler();
        _logits = new float[_weights.VocabSize];

        var hwSnapshot = HardwareRuntimeProfiler.CaptureSnapshot();
        var hwPolicy = HardwareRuntimeProfiler.RecommendPolicy(hwSnapshot, _weights);
        PleIoMode resolvedPleIo = pleIoMode == PleIoMode.Auto ? hwPolicy.RecommendedPleIoMode : pleIoMode;

        ulong defaultArenaBudget = hwPolicy.RecommendedHostArenaBytes;
        if (resolvedPleIo == PleIoMode.MemoryMapped && _gguf.TryGetTensor("per_layer_token_embd.weight", out var pleTensorInfo) && pleTensorInfo != null)
        {
            ulong pleBytes = pleTensorInfo.GetByteSize();
            defaultArenaBudget = defaultArenaBudget > pleBytes ? defaultArenaBudget - pleBytes : 0UL;
        }
        ulong effectiveArenaBudget = hostArenaBudgetBytes ?? defaultArenaBudget;

        string? effectiveSplit = split;
        if (effectiveSplit == null && device != null && (device.Contains(',') || device.Contains(':') || device.Equals("auto", StringComparison.OrdinalIgnoreCase)))
        {
            effectiveSplit = device;
        }

        var stageSpecs = !string.IsNullOrEmpty(effectiveSplit)
            ? PipelineSplitConfig.ResolveStages(effectiveSplit, _weights)
            : null;

        if (stageSpecs != null && stageSpecs.Count > 1 && _weights.ArchitectureFamily != UniversalArchitecture.Inkling2)
        {
            _pipelineSession = PipelineSession.Create(_weights, stageSpecs, maxSeqLen, kvPrecision, explicitVramReserveBytes);
            _kvCache = null;
            ActiveDevice = _pipelineSession.TopologyDescription;
            Device = stageSpecs[0].Device;
            Engine = stageSpecs[0].Engine;
        }
        else
        {
            var (targetDevice, targetEngine) = GlacierSettings.ResolveTarget(device, engine != InferenceEngineType.Auto ? engine.ToString() : null);
            Device = targetDevice;
            Engine = targetEngine;

#if !ANDROID
#pragma warning disable GLACIER_EXP001
            bool willRouteHip = !OperatingSystem.IsWindows()
                && _weights.IsHybridSsm
                && !_weights.IsMoe
                && targetDevice.Vendor == GpuVendor.Amd
                && targetEngine != InferenceEngineType.Cpu
                && targetEngine != InferenceEngineType.Vulkan
                && targetEngine != InferenceEngineType.DirectML
                && (targetEngine == InferenceEngineType.BareMetal || (targetEngine == InferenceEngineType.Auto && _weights.PrismHadamard != null))
                && HipContext.IsSupported
                && Qwen35CudaModel.IsSupported(_weights, out _, allowHip: true);
#pragma warning restore GLACIER_EXP001

            if ((OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()) &&
                targetDevice.Vendor == GpuVendor.Apple &&
                targetEngine != InferenceEngineType.Cpu &&
                MetalContext.IsSupported &&
                !Qwen2MetalModel.IsSupported(_weights, out string metalWhyNot))
            {
                GlacierDiagnostics.LogInformation($"[Metal GPU] Not used for this model: {metalWhyNot}. Falling back to the CPU engine.");
            }

            if (!OperatingSystem.IsWindows() && !willRouteHip && targetDevice.Vendor != GpuVendor.Cpu && targetEngine != InferenceEngineType.Cpu && VulkanContext.IsSupported)
            {
                if (_weights.ArchitectureFamily == UniversalArchitecture.Mamba2)
                {
                    if (!Mamba2VulkanModel.IsSupported(_weights, out string vulkanMambaWhyNot))
                        GlacierDiagnostics.LogInformation($"[Vulkan GPU] Not used for this model: {vulkanMambaWhyNot}. Falling back to the CPU engine.");
                }
                else if (_weights.IsHybridSsm)
                {
                    if (!Qwen35VulkanModel.IsSupported(_weights, out string vulkanWhyNot))
                        GlacierDiagnostics.LogInformation($"[Vulkan GPU] Not used for this model: {vulkanWhyNot}. Falling back to the CPU engine.");
                }
                else if (_weights.ArchitectureFamily == UniversalArchitecture.Gemma4)
                {
                    if (!Gemma4VulkanModel.IsSupported(_weights, out string vulkanGemmaWhyNot))
                        GlacierDiagnostics.LogInformation($"[Vulkan GPU] Not used for this model: {vulkanGemmaWhyNot}. Falling back to the CPU engine.");
                }
                else if (!Qwen2VulkanModel.IsSupported(_weights, out string vulkanStdWhyNot))
                {
                    GlacierDiagnostics.LogInformation($"[Vulkan GPU] Not used for this model: {vulkanStdWhyNot}. Falling back to the CPU engine.");
                }
            }
#endif

            void EnsureHostExpertArenaIfNeeded()
            {
                if (_weights.IsMoe && _weights.ExpertArena == null && effectiveArenaBudget > 0)
                {
                    _weights.AttachExpertArena(effectiveArenaBudget, preferUnbufferedIo: true);
                }
            }

            ActiveDevice = string.Empty;
            bool strixLoaded = false;
#if !ANDROID
            bool strixAttempted = false;
            (Gemma4StrixNativeModel? Model, string ActiveDevice) TryCreateGemma4Strix()
            {
                strixAttempted = true;
                if (!Gemma4StrixNativeModel.IsAvailable())
                {
                    GlacierDiagnostics.LogInformation("[Strix Native] Native libglacier_engine / libglacier_strix unavailable or disabled for Gemma 4; falling back to managed backends.");
                    return (null, string.Empty);
                }
                try
                {
                    int vkDevIdx = Qwen35VulkanModel.FindVulkanDevice(targetDevice.Name);
                    if (vkDevIdx < 0) vkDevIdx = Math.Max(0, targetDevice.Index);
                    uint arenaBudgetMb = effectiveArenaBudget > 0
                        ? (uint)Math.Clamp(effectiveArenaBudget / (1024UL * 1024UL), 1UL, uint.MaxValue)
                        : 0u;
                    var strixOptions = Gemma4StrixNativeModel.CreateDefaultOptions(
                        modelPath,
                        deviceOrdinal: vkDevIdx,
                        maxSeqLen: maxSeqLen,
                        arenaBudgetMb: arenaBudgetMb,
                        vramExpertBudgetMb: 0u,
                        enableAsyncPrefetch: true,
                        gmoeProfilePath: Environment.GetEnvironmentVariable("GLACIER_GMOE_PROFILE"),
                        useInt8Kv: kvPrecision == KvCachePrecision.Q8_0);
                    var strixModel = new Gemma4StrixNativeModel(strixOptions);
                    return (strixModel, $"{targetDevice.Name} [Engine: Glacier.Engine Native Strix Vulkan (Gemma 4) | KV: {strixModel.KvPrecision.ToDisplayName()} | Arch: Gemma4]");
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning($"Gemma4 native Strix init failed ({ex.GetType().Name}: {ex.Message}); falling back to managed backends.", ex);
                    FallbackException = ex;
                    return (null, string.Empty);
                }
            }

            if (_weights.ArchitectureFamily == UniversalArchitecture.Gemma4 &&
                Gemma4StrixNativeModel.ShouldUseForSession(targetEngine, targetDevice))
            {
                var (strixModel, strixActiveDevice) = TryCreateGemma4Strix();
                if (strixModel != null)
                {
                    _d3d12Model = strixModel;
                    _kvCache = null;
                    Engine = InferenceEngineType.Vulkan;
                    ActiveDevice = strixActiveDevice;
                    strixLoaded = true;
                }
            }
#endif

            if (strixLoaded)
            {
                // Initialized via Gemma4StrixNativeModel
            }
            else if (_weights.ArchitectureFamily == UniversalArchitecture.Inkling2)
            {
                _kvCache = new KVCache(1, 1, 1, maxSeqLen);
#if !ANDROID
                if (OperatingSystem.IsWindows() && targetDevice.Vendor != GpuVendor.Cpu && targetEngine != InferenceEngineType.Cpu)
                {
                    try
                    {
                        var d3dCtx = new D3D12Context(targetDevice.Index);
                        var fullGpu = new Inkling2D3D12Model(d3dCtx, _weights, maxSeqLen, ownsContext: true, explicitVramReserveBytes);
                        _cpuModel = fullGpu;
                        double gb = fullGpu.PinnedVramBytes / (1024.0 * 1024.0 * 1024.0);
                        double l0Gb = fullGpu.OverflowUploadBytes / (1024.0 * 1024.0 * 1024.0);
                        Device = targetDevice;
                        Engine = InferenceEngineType.DirectML;
                        string memDesc = fullGpu.OverflowMoePhysicalLayers > 0
                            ? $"{gb:F2} GB VRAM + {l0Gb:F2} GB L0"
                            : $"{gb:F2} GB VRAM";
                        string residency = fullGpu.IsFullyGpuResident
                            ? (fullGpu.OverflowMoePhysicalLayers > 0
                                ? $"100% GPU-Resident ({fullGpu.PinnedMoePhysicalLayers} VRAM + {fullGpu.OverflowMoePhysicalLayers} L0, 1 sync/tok)"
                                : "100% GPU-Resident (1 sync/tok)")
                            : $"Full-GPU Attn+KV+LM + MoE {fullGpu.TotalGpuMoePhysicalLayers}/24 phys ({fullGpu.PinnedMoePhysicalLayers} VRAM + {fullGpu.OverflowMoePhysicalLayers} L0, {fullGpu.TotalGpuMoeLogicalPasses}/48 passes)";
                        ActiveDevice = $"{fullGpu.DeviceName} [Engine: Pure C# D3D12 {residency}, {memDesc} | Arch: Inkling2]";
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogWarning($"Inkling2 D3D12 full-GPU init failed ({ex.Message}); falling back to AVX-512 CPU.", ex);
                        _cpuModel = new Inkling2Model(_weights, maxSeqLen);
                        Device = DeviceManager.ResolveDevice("cpu");
                        Engine = InferenceEngineType.Cpu;
                        ActiveDevice = $"{Device.Name} [Engine: Pure C# SIMD AVX2/AVX-512 (Inkling 2 Mini 3-Pass Looped MoE + NVFP4)]";
                    }
                }
                else
#endif
                {
                    _cpuModel = new Inkling2Model(_weights, maxSeqLen);
                    Device = DeviceManager.ResolveDevice("cpu");
                    Engine = InferenceEngineType.Cpu;
                    ActiveDevice = $"{Device.Name} [Engine: Pure C# SIMD AVX2/AVX-512 (Inkling 2 Mini 3-Pass Looped MoE + NVFP4)]";
                }
            }
            else if ((OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()) &&
                     targetDevice.Vendor == GpuVendor.Apple &&
                     targetEngine != InferenceEngineType.Cpu &&
                     MetalContext.IsSupported &&
                     Qwen2MetalModel.IsSupported(_weights, out _))
            {
                try
                {
                    var metalModel = new Qwen2MetalModel(_weights, maxSeqLen, targetDevice.Index, kvPrecision);
                    _d3d12Model = metalModel;
                    _kvCache = null;
                    Engine = InferenceEngineType.Metal;
                    string metalVer = metalModel.SupportsMetal4 ? "Metal 4" : "Metal 3";
                    ActiveDevice = $"{metalModel.DeviceName} [Engine: Pure C# Bare-Metal Apple {metalVer} UMA ({metalModel.ArchString}) | KV: {metalModel.KvPrecision.ToDisplayName()} | Arch: {_weights.ArchitectureFamily}]";
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning($"Metal GPU init failed: {ex.GetType().FullName}: {ex.Message}", ex);
                    FallbackException = ex;
                    var settings = GlacierSettings.Load();
                    if (!settings.FallbackToCpu)
                        throw new InvalidOperationException($"Failed to initialize Apple Metal inference on {targetDevice.Name}: {ex.Message}", ex);

                    _d3d12Model?.Dispose();
                    _d3d12Model = null;
                    EnsureHostExpertArenaIfNeeded();
                    _kvCache = new KVCache(_weights.BlockCount, _weights.HeadCountKv, _weights.HeadDim, maxSeqLen, _weights.ValueDim, precision: kvPrecision);
                    _cpuModel = CpuModelFactory.Create(_weights, maxSeqLen, pleIoMode: resolvedPleIo, kvPrecision: kvPrecision);
                    Device = DeviceManager.ResolveDevice("cpu");
                    Engine = InferenceEngineType.Cpu;
                    ActiveDevice = $"{Device.Name} [Fallback from Apple Metal | Arch: {_weights.ArchitectureFamily}]";
                }
            }
            else if (!_weights.IsHybridSsm && !_weights.IsMla && !_weights.HasTrellisWeights && _weights.PrismHadamard == null &&
                     _weights.ArchitectureFamily is not (UniversalArchitecture.Gemma4 or UniversalArchitecture.Mamba2) &&
                     !_weights.Layers[0].HasFusedQkv && !_weights.Layers[0].HasFusedGateUp &&
                     (_weights.ValueDim == 0 || _weights.ValueDim == _weights.HeadDim) &&
                     targetEngine == InferenceEngineType.BareMetal && GpuContext.IsSupported && targetDevice.Vendor == GpuVendor.Nvidia)
            {
                try
                {
                    _gpu = new GpuContext(targetDevice.Index);
                    _gpuModel = new Qwen2GpuModel(_gpu, _weights, maxSeqLen, kvPrecision, reservedVramBytes: explicitVramReserveBytes ?? 0UL);
                    _kvCache = null; // GPU maintains all KV states in device VRAM
                    string moeLabel = _weights.IsMoe
                        ? (_gpuModel.CpuMoeLayerCount > 0
                            ? $" + Tiered MoE ({_gpuModel.GpuMoeLayerCount}/{_weights.BlockCount} GPU)"
                            : $" + MoE ({_gpuModel.GpuMoeLayerCount}/{_weights.BlockCount} GPU)")
                        : "";
                    ActiveDevice = $"{targetDevice.Name} [Engine: Pure C# Bare-Metal SASS{moeLabel} | KV: {_gpuModel.KvPrecision.ToDisplayName()} | Arch: {_weights.ArchitectureFamily}]";
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning($"GPU init failed: {ex.GetType().FullName}: {ex.Message}", ex);
                    FallbackException = ex;
                    var settings = GlacierSettings.Load();
                    if (!settings.FallbackToCpu)
                        throw new InvalidOperationException($"Failed to initialize Bare-Metal SASS inference on {targetDevice.Name}: {ex.Message}", ex);

                    _gpu?.Dispose();
                    _gpu = null;
                    _gpuModel = null;
                    EnsureHostExpertArenaIfNeeded();
                    _kvCache = new KVCache(_weights.BlockCount, _weights.HeadCountKv, _weights.HeadDim, maxSeqLen, _weights.ValueDim, precision: kvPrecision);
                    _cpuModel = CpuModelFactory.Create(_weights, maxSeqLen, pleIoMode: resolvedPleIo, kvPrecision: kvPrecision);
                    Device = DeviceManager.ResolveDevice("cpu");
                    Engine = InferenceEngineType.Cpu;
                    ActiveDevice = $"{Device.Name} [Fallback from Bare-Metal | Arch: {_weights.ArchitectureFamily}]";
                }
            }
            else if (_weights.IsHybridSsm && !_weights.IsMoe &&
                     targetDevice.Vendor == GpuVendor.Nvidia &&
                     targetEngine != InferenceEngineType.Cpu &&
                     targetEngine != InferenceEngineType.Vulkan &&
                     targetEngine != InferenceEngineType.DirectML &&
                     GpuContext.IsSupported &&
                     Qwen35CudaModel.IsSupported(_weights, out _))
            {
                var cudaModel = new Qwen35CudaModel(_weights, maxSeqLen, targetDevice.Index, kvPrecision);
                _d3d12Model = cudaModel;
                _kvCache = null;
                Engine = InferenceEngineType.BareMetal;
                string cudaQuantTag = _weights.HasTrellisWeights
                    ? "NariQ"
                    : (_weights.PrismHadamard != null ? $"{_weights.OutType}+PrismHadamard" : _weights.OutType.ToString());
                ActiveDevice = $"{cudaModel.DeviceName} [Engine: Pure C# Bare-Metal CUDA SASS (Qwen 3.5/3.8 Gated DeltaNet + {cudaQuantTag}) | KV: {cudaModel.KvPrecision.ToDisplayName()} | Arch: HybridSsm]";
            }
#pragma warning disable GLACIER_EXP001
            else if (!OperatingSystem.IsWindows() &&
                     _weights.IsHybridSsm && !_weights.IsMoe &&
                     targetDevice.Vendor == GpuVendor.Amd &&
                     targetEngine != InferenceEngineType.Cpu &&
                     targetEngine != InferenceEngineType.Vulkan &&
                     targetEngine != InferenceEngineType.DirectML &&
                     (targetEngine == InferenceEngineType.BareMetal || (targetEngine == InferenceEngineType.Auto && _weights.PrismHadamard != null)) &&
                     HipContext.IsSupported &&
                     Qwen35CudaModel.IsSupported(_weights, out _, allowHip: true))
            {
                try
                {
                    var hipModel = new Qwen35CudaModel(_weights, maxSeqLen, targetDevice.Index, kvPrecision, useHip: true);
                    _d3d12Model = hipModel;
                    _kvCache = null;
                    Engine = InferenceEngineType.BareMetal;
                    string hipQuantTag = _weights.PrismHadamard != null ? $"{_weights.OutType}+PrismHadamard" : _weights.OutType.ToString();
                    string archTag = hipModel.ArchString.Split(':')[0];
                    ActiveDevice = $"{hipModel.DeviceName} [Engine: Pure C# Bare-Metal ROCm HIP ({archTag} Wave32 | Qwen 3.5/3.8 Gated DeltaNet + {hipQuantTag}) | KV: {hipModel.KvPrecision.ToDisplayName()} | Arch: HybridSsm]";
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning($"ROCm HIP init failed: {ex.GetType().FullName}: {ex.Message}", ex);
                    FallbackException = ex;
                    var settings = GlacierSettings.Load();
                    if (!settings.FallbackToCpu)
                        throw new InvalidOperationException($"Failed to initialize ROCm HIP inference on {targetDevice.Name}: {ex.Message}", ex);

                    _d3d12Model?.Dispose();
                    _d3d12Model = null;
                    EnsureHostExpertArenaIfNeeded();
                    _kvCache = new KVCache(_weights.BlockCount, _weights.HeadCountKv, _weights.HeadDim, maxSeqLen, _weights.ValueDim, precision: kvPrecision);
                    _cpuModel = CpuModelFactory.Create(_weights, maxSeqLen, pleIoMode: resolvedPleIo, kvPrecision: kvPrecision);
                    Device = DeviceManager.ResolveDevice("cpu");
                    Engine = InferenceEngineType.Cpu;
                    ActiveDevice = $"{Device.Name} [Fallback from ROCm HIP | Arch: {_weights.ArchitectureFamily}]";
                }
            }
#pragma warning restore GLACIER_EXP001
#if !ANDROID
            else if (!_weights.HasTrellisWeights && _weights.PrismHadamard == null && !_weights.IsMla && (_weights.IsHybridSsm || _weights.ArchitectureFamily == UniversalArchitecture.HybridSsm || !_weights.Layers[0].HasFusedQkv) && (targetEngine == InferenceEngineType.BareMetal || targetEngine == InferenceEngineType.DirectML) &&
                     (targetDevice.Vendor == GpuVendor.Amd || targetDevice.Vendor == GpuVendor.Nvidia || targetDevice.Vendor == GpuVendor.Intel) && OperatingSystem.IsWindows())
            {
                try
                {
                    var d3dCtx = new D3D12Context(targetDevice.Index);
                    if (_weights.ArchitectureFamily == UniversalArchitecture.Gemma4)
                    {
                        var gemmaD3d = new Gemma4D3D12Model(d3dCtx, _weights, maxSeqLen, kvPrecision, explicitVramReserveBytes);
                        _d3d12Model = gemmaD3d;
                        ActiveDevice = $"{targetDevice.Name} [Engine: Bare-Metal DirectX 12 Compute (Google Gemma 4 ISWA + Dual MoE) | KV: {gemmaD3d.KvPrecision.ToDisplayName()} | Arch: Gemma 4]";
                    }
                    else if (_weights.IsHybridSsm || _weights.ArchitectureFamily == UniversalArchitecture.HybridSsm)
                    {
                        bool willTieredMoe = tieredMoe ?? false;
                        if (!tieredMoe.HasValue && _weights.IsMoe)
                        {
                            ulong expertBytes = EstimateHybridExpertBytes(_weights);
                            var vramSnap = d3dCtx.QueryVramHeadroom(explicitVramReserveBytes);
                            ulong safeVram = vramSnap.SafeAvailableBytes > 0 ? vramSnap.SafeAvailableBytes : d3dCtx.TotalAccessibleMemory;
                            ulong trunkMargin = 512UL * 1024 * 1024;
                            willTieredMoe = safeVram > 0 && expertBytes + trunkMargin > safeVram;
                        }

                        if (willTieredMoe)
                        {
                            // Pre-populate DDR4 HostRamExpertArena so Hosted MoE slot pre-warming & overflow avoid NVMe page faults
                            EnsureHostExpertArenaIfNeeded();
                        }

                        var qhD3d = new Qwen3HybridD3D12Model(
                            d3dCtx,
                            _weights,
                            maxSeqLen,
                            tieredMoe: tieredMoe,
                            pleIoMode: resolvedPleIo,
                            kvPrecision: kvPrecision,
                            explicitVramReserveBytes: explicitVramReserveBytes);
                        _d3d12Model = qhD3d;

                        if (qhD3d.TieredMoe && _weights.ExpertArena == null)
                        {
                            EnsureHostExpertArenaIfNeeded();
                        }

                        string qhArch = (_weights.HyperConnectionCount > 0 || _weights.PleHashConfig != null)
                            ? "Qwen 3.8 GDN/QSA+PLE"
                            : "Qwen 3.5/3.6 Gated DeltaNet SSM";
                        string qhMoe = _weights.IsMoe
                            ? (qhD3d.TieredMoe ? $" + Hosted MoE ({qhD3d.ActiveHostedMoeSlots}/{qhD3d.HostedMoeSlotCapacity} VRAM slots)" : " + VRAM MoE")
                            : "";
                        ActiveDevice = $"{targetDevice.Name} [Engine: Bare-Metal DirectX 12 Compute ({qhArch}{qhMoe}) | KV: {qhD3d.KvPrecision.ToDisplayName()} | Arch: {_weights.ArchitectureFamily}]";
                    }
                    else
                    {
                        var qwenD3d = new Qwen2D3D12Model(
                            d3dCtx,
                            _weights,
                            maxSeqLen,
                            kvPrecision: kvPrecision,
                            explicitVramReserveBytes: explicitVramReserveBytes);
                        _d3d12Model = qwenD3d;
                        string moeSuffix = _weights.IsMoe ? (qwenD3d.TieredMoe ? " Tiered MoE (GPU+CPU)" : " MoE") : "";
                        ActiveDevice = $"{targetDevice.Name} [Engine: Bare-Metal DirectX 12 Compute (HLSL Wave32{moeSuffix}) | KV: {qwenD3d.KvPrecision.ToDisplayName()} | Arch: {_weights.ArchitectureFamily}]";
                    }
                    _kvCache = null; // GPU maintains all KV states in device VRAM
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning($"GPU init failed: {ex.GetType().FullName}: {ex.Message}", ex);
                    FallbackException = ex;
                    var settings = GlacierSettings.Load();
                    if (!settings.FallbackToCpu)
                        throw new InvalidOperationException($"Failed to initialize Direct3D 12 Compute inference on {targetDevice.Name}: {ex.Message}", ex);

                    _d3d12Model?.Dispose();
                    _d3d12Model = null;
                    EnsureHostExpertArenaIfNeeded();
                    _kvCache = new KVCache(_weights.BlockCount, _weights.HeadCountKv, _weights.HeadDim, maxSeqLen, _weights.ValueDim, precision: kvPrecision);
                    _cpuModel = CpuModelFactory.Create(_weights, maxSeqLen, pleIoMode: resolvedPleIo, kvPrecision: kvPrecision);
                    Device = DeviceManager.ResolveDevice("cpu");
                    Engine = InferenceEngineType.Cpu;
                    ActiveDevice = $"{Device.Name} [Fallback from Direct3D 12 | Arch: {_weights.ArchitectureFamily}]";
                }
            }
#endif
            else if ((!OperatingSystem.IsWindows() || targetEngine == InferenceEngineType.Vulkan || _weights.HasTrellisWeights) && targetDevice.Vendor != GpuVendor.Cpu && targetEngine != InferenceEngineType.Cpu &&
                     VulkanContext.IsSupported &&
                     (Mamba2VulkanModel.IsSupported(_weights, out _) || Qwen35VulkanModel.IsSupported(_weights, out _) || Gemma4VulkanModel.IsSupported(_weights, out _) || Qwen2VulkanModel.IsSupported(_weights, out _)) &&
                     Qwen35VulkanModel.FindVulkanDevice(targetDevice.Name) >= 0)
            {
                try
                {
                    if (_weights.IsMoe && _weights.IsHybridSsm && tieredMoe == true)
                    {
                        EnsureHostExpertArenaIfNeeded();
                    }
                    int devIdx = Qwen35VulkanModel.FindVulkanDevice(targetDevice.Name);
                    ID3D12Model vkModel = _weights.ArchitectureFamily == UniversalArchitecture.Mamba2
                        ? new Mamba2VulkanModel(_weights, maxSeqLen, devIdx)
                        : _weights.IsHybridSsm
                            ? new Qwen35VulkanModel(_weights, maxSeqLen, devIdx, tieredMoe, resolvedPleIo)
                            : _weights.ArchitectureFamily == UniversalArchitecture.Gemma4
                                ? new Gemma4VulkanModel(_weights, maxSeqLen, devIdx)
                                : new Qwen2VulkanModel(_weights, maxSeqLen, devIdx, kvPrecision);
                    if (vkModel is Qwen35VulkanModel vk35Check && vk35Check.TieredMoe && _weights.ExpertArena == null)
                    {
                        EnsureHostExpertArenaIfNeeded();
                    }
                    _d3d12Model = vkModel;
                    _kvCache = null; // GPU maintains all KV / recurrent states in device-visible memory
                    Engine = InferenceEngineType.Vulkan;
                    bool vkTiered = vkModel is Qwen35VulkanModel vk35 && vk35.TieredMoe;
                    string vkName = vkModel is VulkanRunnerBase vrb ? vrb.DeviceName : vkModel is Qwen35VulkanModel m35 ? m35.DeviceName : targetDevice.Name;
                    ActiveDevice = FormatVulkanActiveDevice(vkName, _weights.ArchitectureFamily, _weights.IsHybridSsm, _weights.IsMoe, vkTiered, vkModel.KvPrecision);
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning($"Vulkan GPU init failed: {ex.GetType().FullName}: {ex.Message}", ex);
                    FallbackException = ex;
                    var settings = GlacierSettings.Load();
                    if (!settings.FallbackToCpu)
                        throw new InvalidOperationException($"Failed to initialize Vulkan compute inference on {targetDevice.Name}: {ex.Message}", ex);

                    _d3d12Model?.Dispose();
                    _d3d12Model = null;
                    EnsureHostExpertArenaIfNeeded();
                    _kvCache = new KVCache(_weights.BlockCount, _weights.HeadCountKv, _weights.HeadDim, maxSeqLen, _weights.ValueDim, precision: kvPrecision);
                    _cpuModel = CpuModelFactory.Create(_weights, maxSeqLen, pleIoMode: resolvedPleIo, kvPrecision: kvPrecision);
                    Device = DeviceManager.ResolveDevice("cpu");
                    Engine = InferenceEngineType.Cpu;
                    ActiveDevice = $"{Device.Name} [Fallback from Vulkan | Arch: {_weights.ArchitectureFamily}]";
                }
            }
            else
            {
#if !ANDROID
                if (_weights.ArchitectureFamily == UniversalArchitecture.Gemma4 &&
                    !strixAttempted &&
                    targetDevice.Vendor != GpuVendor.Cpu &&
                    targetEngine != InferenceEngineType.Cpu &&
                    targetEngine != InferenceEngineType.DirectML &&
                    targetEngine != InferenceEngineType.Metal &&
                    targetEngine != InferenceEngineType.NpuSidecar &&
                    Gemma4StrixNativeModel.IsAvailable() &&
                    TryCreateGemma4Strix() is { Model: { } fallbackStrixModel, ActiveDevice: var fallbackStrixDevice })
                {
                    _d3d12Model = fallbackStrixModel;
                    _kvCache = null;
                    Engine = InferenceEngineType.Vulkan;
                    ActiveDevice = fallbackStrixDevice;
                }
                else
                {
#endif
                var settings = GlacierSettings.Load();
                if (!settings.FallbackToCpu && targetDevice.Vendor != GpuVendor.Cpu && targetEngine != InferenceEngineType.Cpu)
                {
                    string reason = _weights.ArchitectureFamily == UniversalArchitecture.Mamba2
                        ? $"Model uses Mamba-2 (Hybrid SSM) architecture which executes via high-performance multi-threaded SIMD AVX2/AVX-512 engine. Specify '--device cpu' or enable CPU fallback."
                        : _weights.IsHybridSsm
                            ? $"Model uses Qwen 3.5/3.6 Gated DeltaNet (Hybrid SSM) architecture which executes via high-performance multi-threaded SIMD AVX2/AVX-512 engine. Specify '--device cpu' or enable CPU fallback."
                            : _weights.ArchitectureFamily == UniversalArchitecture.Gemma4
                                ? $"Model uses Google Gemma 4 (ISWA + Dual MoE) architecture which executes via high-performance multi-threaded SIMD AVX2/AVX-512 engine. Specify '--device cpu' or enable CPU fallback."
                            : targetDevice.Vendor switch
                            {
                                GpuVendor.Amd when !OperatingSystem.IsWindows() =>
                                    $"GPU hardware acceleration on {targetDevice.Name} requires Direct3D 12 on Windows, or on Linux the Vulkan runner, which currently supports Qwen 3.5/3.6 hybrid models with Q4_K/Q5_K/Q6_K/Q8_0 weights and a working Vulkan driver. Specify '--device cpu' or enable CPU fallback.",
                                GpuVendor.Nvidia =>
                                    $"Bare-metal SASS engine is not available for {targetDevice.Name} or requires an unsupported model architecture variant.",
                                _ =>
                                    $"No compatible GPU hardware engine available for device '{targetDevice.Name}' under engine '{targetEngine}' on this operating system."
                            };
                    throw new InvalidOperationException($"Cannot run on {targetDevice.Name} with engine '{targetEngine}': {reason}");
                }

                EnsureHostExpertArenaIfNeeded();
                _kvCache = new KVCache(_weights.BlockCount, _weights.HeadCountKv, _weights.HeadDim, maxSeqLen, _weights.ValueDim, precision: kvPrecision);
                _cpuModel = CpuModelFactory.Create(_weights, maxSeqLen, pleIoMode: resolvedPleIo, kvPrecision: kvPrecision);
                var cpuDevice = DeviceManager.ResolveDevice("cpu");
                if (targetDevice.Vendor != GpuVendor.Cpu || targetEngine != InferenceEngineType.Cpu)
                {
                    Device = cpuDevice;
                    Engine = InferenceEngineType.Cpu;
                }
                string cpuDeviceName = cpuDevice.Name;
                string prefix = targetDevice.Vendor != GpuVendor.Cpu
                    ? $"{cpuDeviceName} [Fallback from {targetDevice.Name} | "
                    : $"{targetDevice.Name} [";
                ActiveDevice = _weights.ArchitectureFamily == UniversalArchitecture.Mamba2
                    ? $"{prefix}Engine: Multi-threaded SIMD AVX2/AVX-512 (Mamba-2 Hybrid SSM)]"
                    : _weights.ArchitectureFamily == UniversalArchitecture.Gemma4
                        ? $"{prefix}Engine: Multi-threaded SIMD AVX2/AVX-512 (Gemma 4 ISWA + Dual MoE)]"
                    : _weights.IsMla
                        ? $"{prefix}Engine: Multi-threaded SIMD AVX2/AVX-512 (DeepSeek MLA)]"
                        : _weights.ArchitectureFamily == UniversalArchitecture.HybridSsm
                            ? $"{prefix}Engine: Multi-threaded SIMD AVX2/AVX-512 (Qwen Gated DeltaNet / Hybrid SSM)]"
                            : _weights.Layers[0].HasFusedQkv
                                ? $"{prefix}Engine: Multi-threaded SIMD AVX2/AVX-512 (Microsoft Phi Fused QKV/SwiGLU)]"
                                : _weights.IsMoe
                                    ? $"{prefix}Engine: Multi-threaded SIMD AVX2/AVX-512 MoE]"
                                    : $"{prefix}Engine: SIMD AVX2/AVX-512 Optimized ({_weights.ArchitectureFamily})]";
#if !ANDROID
                }
#endif
            }
        }
    }

    private static unsafe ulong EstimateHybridExpertBytes(ModelWeights weights)
    {
        int expertFfnDim = weights.ExpertFeedForwardLength;
        int numExperts = weights.ExpertCount;
        int dim = weights.EmbeddingLength;
        if (!weights.IsMoe || expertFfnDim <= 0 || numExperts <= 0) return 0UL;

        ulong total = 0;
        for (int l = 0; l < weights.BlockCount; l++)
        {
            var lw = weights.Layers[l];
            if (lw == null || !lw.IsMoe) continue;

            ulong perExpert = lw.FfnGateUpExpsWeight != null && lw.FfnGateExpsWeight == null
                ? (ulong)(2L * expertFfnDim * GgufTypes.GetRowBytes(lw.FfnGateUpExpsType, dim) +
                          (long)dim * GgufTypes.GetRowBytes(lw.FfnDownExpsType, expertFfnDim))
                : (ulong)((long)expertFfnDim * GgufTypes.GetRowBytes(lw.FfnGateExpsType, dim) +
                          (long)expertFfnDim * GgufTypes.GetRowBytes(lw.FfnUpExpsType, dim) +
                          (long)dim * GgufTypes.GetRowBytes(lw.FfnDownExpsType, expertFfnDim));
            total += (ulong)numExperts * perExpert;
        }
        return total;
    }

    public InferenceSession(string modelPath, int maxSeqLen, InferenceDevice device, KvCachePrecision kvPrecision = KvCachePrecision.Auto, string? split = null, PleIoMode pleIoMode = PleIoMode.Auto)
        : this(modelPath, maxSeqLen, device switch
        {
            InferenceDevice.Gpu => "gpu",
            InferenceDevice.Cpu => "cpu",
            _ => "auto"
        }, device switch
        {
            InferenceDevice.Gpu => (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()) ? InferenceEngineType.Metal : InferenceEngineType.BareMetal,
            InferenceDevice.Cpu => InferenceEngineType.Cpu,
            _ => InferenceEngineType.Auto
        }, kvPrecision: kvPrecision, split: split, pleIoMode: pleIoMode)
    {
    }

    /// <summary>
    /// Generates text autoregressively with real-time token streaming callback.
    /// </summary>
    public Task<GenerationResult> GenerateAsync(
        string prompt,
        SamplingOptions? options = null,
        bool formatChat = true,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        return GenerateAsyncCore(prompt, options, formatChat, onToken, onTokenAsync: null, ct);
    }

    /// <summary>
    /// Generates text autoregressively with an asynchronous backpressure-aware token streaming callback.
    /// </summary>
    public Task<GenerationResult> GenerateAsync(
        string prompt,
        SamplingOptions? options,
        bool formatChat,
        Func<string, ValueTask> onTokenAsync,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(onTokenAsync);
        return GenerateAsyncCore(prompt, options, formatChat, onToken: null, onTokenAsync, ct);
    }

    private async Task<GenerationResult> GenerateAsyncCore(
        string prompt,
        SamplingOptions? options,
        bool formatChat,
        Action<string>? onToken,
        Func<string, ValueTask>? onTokenAsync,
        CancellationToken ct)
    {
        options ??= new SamplingOptions();

        // 1. Format and encode prompt
        string formattedPrompt = formatChat ? _tokenizer.FormatChatML(prompt) : prompt;
        int[] promptTokens = _tokenizer.Encode(formattedPrompt);

        if (promptTokens.Length == 0)
        {
            return new GenerationResult
            {
                Text = "",
                Metrics = new GenerationMetrics(),
                FinishReason = "empty_prompt"
            };
        }

        ValidatePositionRange(0, promptTokens.Length, nameof(prompt));

        var totalStopwatch = Stopwatch.StartNew();
        var promptStopwatch = Stopwatch.StartNew();

        // 2. Prefill prompt tokens (reusing live KV / SSM prefix cache when available)
        PrefillWithPrefixCache(promptTokens, ct);
        promptStopwatch.Stop();


        // 3. Autoregressive token generation loop
        var genStopwatch = Stopwatch.StartNew();
        var recentTokens = new List<int>(options.MaxTokens + 16);
        var responseSb = new StringBuilder();
        string finishReason = "length";

        int maxSeq = _gpuModel != null ? _maxSeqLen : (_d3d12Model != null ? _maxSeqLen : (_kvCache?.MaxSeqLen ?? _maxSeqLen));
        var utf8Decoder = Encoding.UTF8.GetDecoder();
        char[] charBuf = new char[128];

        int maxReasoningTokens = ReasoningBudgetPolicy.ResolveBudget(options.MaxReasoningTokens, options.MaxTokens);
        int thinkId = options.ThinkTokenId >= 0
            ? options.ThinkTokenId
            : (_tokenizer.TryGetTokenId("<think>", out int resolvedThinkId) ? resolvedThinkId : -1);
        int endThinkId = options.EndThinkTokenId >= 0
            ? options.EndThinkTokenId
            : (_tokenizer.TryGetTokenId("</think>", out int resolvedEndThinkId) ? resolvedEndThinkId : -1);
        bool useSingleTokenThinkDelimiters = thinkId >= 0 && endThinkId >= 0;
        bool isGemmaChannel = !useSingleTokenThinkDelimiters && _tokenizer.HasGemma4Turns;
        var thinkTracker = new ReasoningBudgetTracker(thinkId, endThinkId, maxReasoningTokens, promptTokens, formattedPrompt, isGemmaChannel);

        int currentPos = promptTokens.Length;
        int? prefetchedToken = null;
        for (int step = 0; step < options.MaxTokens && (IsRingBufferEnabled || currentPos < maxSeq); step++)
        {
            ct.ThrowIfCancellationRequested();

            // Sample next token
            int nextToken;
            if (prefetchedToken.HasValue)
            {
                nextToken = prefetchedToken.Value;
                prefetchedToken = null;
            }
            else if (_pipelineSession != null)
            {
                nextToken = _pipelineSession.SampleToken(options, CollectionsMarshal.AsSpan(recentTokens), _logits.AsSpan(), _sampler);
            }
            else if (_gpuModel != null && step > 0)
            {
                nextToken = _gpuModel.SampleToken(options, CollectionsMarshal.AsSpan(recentTokens));
            }
            else if (_d3d12Model is { SupportsDeviceSampling: true } devModel && _deviceLogitsValid)
            {
                nextToken = devModel.SampleDeviceToken(options, CollectionsMarshal.AsSpan(recentTokens), _sampler);
            }
            else
            {
                nextToken = _sampler.Sample(_logits.AsSpan(), options, CollectionsMarshal.AsSpan(recentTokens));
            }
            recentTokens.Add(nextToken);

            // Check for stop tokens
            if (_tokenizer.IsStopToken(nextToken) || (_tokenizer.EosTokenId >= 0 && nextToken == _tokenizer.EosTokenId))
            {
                finishReason = $"stop({nextToken})";
                break;
            }

            // Decode token piece safely with stateful UTF-8 decoder (preserves multi-byte characters & emojis across tokens)
            byte[] tokenBytes = _tokenizer.GetTokenBytes(nextToken);
            int charsDecoded = utf8Decoder.GetChars(tokenBytes, 0, tokenBytes.Length, charBuf, 0, flush: false);
            if (charsDecoded > 0)
            {
                string piece = new string(charBuf, 0, charsDecoded);
                responseSb.Append(piece);
                onToken?.Invoke(piece);
                if (onTokenAsync != null)
                {
                    await onTokenAsync(piece).ConfigureAwait(false);
                }
            }

            bool shouldForceCloseThink = useSingleTokenThinkDelimiters
                ? thinkTracker.ObserveTokenAndShouldForceClose(nextToken)
                : thinkTracker.ObserveDecodedTextAndShouldForceClose(responseSb);
            if (!shouldForceCloseThink &&
                options.EnableReasoningLoopGuard &&
                thinkTracker.InThink &&
                !thinkTracker.ForcedThinkClose &&
                thinkTracker.ReasoningTokens >= 24 &&
                Sampler.DetectPeriodicReasoningLoop(CollectionsMarshal.AsSpan(recentTokens), minPeriod: 2, maxPeriod: 64, minRepeats: 4) > 0)
            {
                thinkTracker.MarkForcedClose();
                shouldForceCloseThink = true;
            }

            if (shouldForceCloseThink)
            {
                int[] closeTokens = ReasoningBudgetPolicy.BuildEndThinkTokens(_tokenizer, endThinkId, isGemmaChannel);
                ForwardToken(nextToken, currentPos, computeLogits: closeTokens.Length == 0);
                currentPos++;

                for (int c = 0; c < closeTokens.Length; c++)
                {
                    if (!IsRingBufferEnabled && currentPos >= maxSeq)
                    {
                        break;
                    }

                    int closeTok = closeTokens[c];
                    recentTokens.Add(closeTok);

                    byte[] closeBytes = _tokenizer.GetTokenBytes(closeTok);
                    int closeChars = utf8Decoder.GetChars(closeBytes, 0, closeBytes.Length, charBuf, 0, flush: false);
                    if (closeChars > 0)
                    {
                        string closePiece = new string(charBuf, 0, closeChars);
                        responseSb.Append(closePiece);
                        onToken?.Invoke(closePiece);
                        if (onTokenAsync != null)
                        {
                            await onTokenAsync(closePiece).ConfigureAwait(false);
                        }
                    }

                    bool isLastClose = c == closeTokens.Length - 1;
                    ForwardToken(closeTok, currentPos, computeLogits: isLastClose);
                    currentPos++;
                }
            }
            else if (step + 1 < options.MaxTokens &&
                     (IsRingBufferEnabled || currentPos + 1 < maxSeq) &&
                     _pipelineSession == null &&
                     _gpuModel == null &&
                     _d3d12Model is { SupportsDeviceSampling: true } devFwdModel)
            {
                ValidatePositionRange(currentPos, 1, nameof(currentPos));
                prefetchedToken = devFwdModel.ForwardAndSampleDevice(nextToken, currentPos, options, CollectionsMarshal.AsSpan(recentTokens), _sampler);
                _deviceLogitsValid = true;
                _prefixCache.RecordLiveTokens(currentPos, new ReadOnlySpan<int>(ref nextToken));
                currentPos++;
            }
            else
            {
                // Forward next token
                ForwardToken(nextToken, currentPos, computeLogits: true);
                currentPos++;
            }

            // Yield control briefly
            if ((step & 15) == 0)
            {
                await Task.Yield();
            }
        }

        int flushChars = utf8Decoder.GetChars(Array.Empty<byte>(), 0, 0, charBuf, 0, flush: true);
        if (flushChars > 0)
        {
            string piece = new string(charBuf, 0, flushChars);
            responseSb.Append(piece);
            onToken?.Invoke(piece);
            if (onTokenAsync != null)
            {
                await onTokenAsync(piece).ConfigureAwait(false);
            }
        }

        genStopwatch.Stop();
        totalStopwatch.Stop();
        TrySavePrefixCheckpoint();

        return new GenerationResult
        {
            Text = responseSb.ToString(),
            FinishReason = finishReason,
            Metrics = new GenerationMetrics
            {
                PromptTokens = promptTokens.Length,
                CachedPromptTokens = LastPrefillCachedTokens,
                GeneratedTokens = recentTokens.Count,
                PromptEvalDuration = promptStopwatch.Elapsed,
                GenerationDuration = genStopwatch.Elapsed,
                TotalDuration = totalStopwatch.Elapsed
            }
        };
    }

    public void ClearPrefixCache()
    {
        _prefixCache.ClearAll();
        LastPrefillCachedTokens = 0;
        _lastPrefixLora = _cpuModel?.LoraWeights;
    }

    /// <summary>
    /// Enables or disables the persistent <c>GLCKP1</c> disk prefix cache tier for this session.
    /// Opt-in: passing <see langword="null"/> or whitespace disables disk caching.
    /// </summary>
    public void ConfigureDiskPrefixCache(string? cacheDirectory, double maxGigabytes = 64.0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(cacheDirectory))
        {
            _prefixCache.AttachDiskStore(null);
            DiskPrefixCacheDirectory = null;
            DiskPrefixCacheMaxBytes = 0;
            return;
        }

        long budgetBytes = DiskPrefixCacheStore.ResolveBudgetBytes(cacheDirectory, maxGigabytes);
        byte[] compatHash = DiskPrefixCacheStore.ComputeCompatHash(_weights, KvPrecision, _maxSeqLen, ActiveBackend);
        var gpuCache = (_d3d12Model as IGpuPrefixCacheCapable) ?? ((object?)_gpuModel as IGpuPrefixCacheCapable);
        _prefixCache.AttachGpuPrefixCache(gpuCache is { MaxGpuPrefixSlots: > 0 } ? gpuCache : null);
        var store = new DiskPrefixCacheStore(cacheDirectory, budgetBytes, compatHash, _maxSeqLen);
        _prefixCache.AttachDiskStore(store);
        DiskPrefixCacheDirectory = store.RootDirectory;
        DiskPrefixCacheMaxBytes = store.MaxBytes;
    }

    internal void TruncateLivePrefix(int count) => _prefixCache.TruncateLiveTokens(count);

    internal void TrySavePrefixCheckpoint()
    {
        if (!EnablePrefixCache || IsRingBufferEnabled || _pipelineSession != null || HasUnsnapshottableRecurrentState)
            return;

        if (_prefixCache.LiveTokenCount == 0)
            return;

        var gpuCache = (_d3d12Model as IGpuPrefixCacheCapable) ?? ((object?)_gpuModel as IGpuPrefixCacheCapable);
        if (gpuCache is { MaxGpuPrefixSlots: > 0 })
        {
            _prefixCache.AttachGpuPrefixCache(gpuCache);
            if (_prefixCache.SaveGpuCheckpoint(gpuCache, _prefixCache.LiveTokenCount))
                return;
        }

        long snapBytes = StateSnapshotBytes;
        if (snapBytes <= 0 || snapBytes > _prefixCache.MaxBytes)
            return;

        byte[] snapshot = _prefixCache.AcquireSnapshotBuffer(snapBytes);
        SaveRecurrentState(snapshot);
        _prefixCache.SaveCheckpoint(snapshot);
    }

    private void ForwardBatchRange(ReadOnlySpan<int> tokens, int startPos, bool computeLogits, CancellationToken ct)
    {
        if (tokens.IsEmpty) return;
        _stateDirty = true;

        if (_pipelineSession != null)
        {
            _pipelineSession.ForwardBatch(tokens, startPos, _logits.AsSpan(), computeLogits: computeLogits);
            _prefixCache.RecordLiveTokens(startPos, tokens);
        }
        else if (_gpuModel != null)
        {
            _gpuModel.ForwardBatch(tokens, startPos, _logits.AsSpan(), computeLogits: computeLogits);
            _prefixCache.RecordLiveTokens(startPos, tokens);
        }
        else if (_d3d12Model != null)
        {
            if (_d3d12Model.SupportsDeviceSampling)
            {
                _d3d12Model.ForwardBatchDeviceOnly(tokens, startPos, computeLogits: computeLogits);
                _deviceLogitsValid = computeLogits;
            }
            else
            {
                _d3d12Model.ForwardBatch(tokens, startPos, _logits.AsSpan(), computeLogits: computeLogits);
                _deviceLogitsValid = false;
            }
            _prefixCache.RecordLiveTokens(startPos, tokens);
        }
        else if (_cpuModel != null && _kvCache != null)
        {
            _cpuModel.ForwardBatch(tokens, startPos, _logits.AsSpan(), _kvCache, computeLogits: computeLogits);
            _prefixCache.RecordLiveTokens(startPos, tokens);
        }
        else
        {
            for (int i = 0; i < tokens.Length; i++)
            {
                ct.ThrowIfCancellationRequested();
                bool last = i == tokens.Length - 1;
                ForwardToken(tokens[i], startPos + i, computeLogits: last && computeLogits);
            }
        }
    }

    private void PrefillWithPrefixCache(ReadOnlySpan<int> promptTokens, CancellationToken ct)
    {
        LastPrefillCachedTokens = 0;
        var currentLora = _cpuModel?.LoraWeights;
        if (!ReferenceEquals(currentLora, _lastPrefixLora))
        {
            _prefixCache.ClearAll();
            _lastPrefixLora = currentLora;
        }

        long snapBytes = StateSnapshotBytes;
        bool canReuse = EnablePrefixCache
            && !IsRingBufferEnabled
            && _pipelineSession == null
            && !HasUnsnapshottableRecurrentState
            && promptTokens.Length >= 2;

        var gpuCache = (_d3d12Model as IGpuPrefixCacheCapable) ?? ((object?)_gpuModel as IGpuPrefixCacheCapable);
        _prefixCache.AttachGpuPrefixCache(gpuCache is { MaxGpuPrefixSlots: > 0 } ? gpuCache : null);

        int reuseLen = 0;
        if (canReuse)
        {
            reuseLen = _prefixCache.ComputeReusePlan(promptTokens, snapBytes, out var ckpt, out bool restoreGpuSlot);
            if (reuseLen > 0)
            {
                if (restoreGpuSlot && ckpt != null && ckpt.GpuSlotId >= 0 && _prefixCache.GpuCache != null)
                {
                    if (_prefixCache.GpuCache.TryRestoreGpuPrefixSlot(ckpt.GpuSlotId, reuseLen))
                    {
                        _prefixCache.SetLiveTokens(promptTokens.Slice(0, reuseLen));
                        _stateDirty = true;
                        _deviceLogitsValid = false;
                    }
                    else
                    {
                        ResetKvCache();
                        reuseLen = 0;
                    }
                }
                else
                {
                    if (ckpt != null && ckpt.RecurrentState.Length > 0)
                    {
                        RestoreRecurrentState(ckpt.RecurrentState);
                    }
                    if (_prefixCache.LiveTokenCount < reuseLen)
                    {
                        _prefixCache.SetLiveTokens(promptTokens.Slice(0, reuseLen));
                        _stateDirty = true;
                        _deviceLogitsValid = false;
                    }
                    else
                    {
                        _prefixCache.TruncateLiveTokens(reuseLen);
                    }
                }
            }
            else if (_stateDirty && (snapBytes > 0 || HasUnsnapshottableRecurrentState || IsRingBufferEnabled))
            {
                ResetKvCache();
            }
            else
            {
                _deviceLogitsValid = false;
                _prefixCache.ClearLiveTokens();
            }
        }
        else if (_stateDirty && (snapBytes > 0 || HasUnsnapshottableRecurrentState || IsRingBufferEnabled))
        {
            ResetKvCache();
        }
        else
        {
            _deviceLogitsValid = false;
            _prefixCache.ClearLiveTokens();
        }

        LastPrefillCachedTokens = reuseLen;
        if (EnablePrefixCache && (snapBytes > 0 && snapBytes <= _prefixCache.MaxBytes || _prefixCache.GpuCache != null) && _pipelineSession == null)
        {
            int boundary = PromptPrefixCache.FindSystemBoundary(promptTokens, _tokenizer);
            if (boundary - reuseLen >= 64 && boundary < promptTokens.Length)
            {
                ForwardBatchRange(promptTokens.Slice(reuseLen, boundary - reuseLen), reuseLen, computeLogits: false, ct);
                TrySavePrefixCheckpoint();
                ForwardBatchRange(promptTokens.Slice(boundary), boundary, computeLogits: true, ct);
                if (_prefixCache.GpuCache != null && _prefixCache.LiveTokenCount >= 32)
                    TrySavePrefixCheckpoint();
                return;
            }
        }

        ForwardBatchRange(promptTokens.Slice(reuseLen), reuseLen, computeLogits: true, ct);
        if (EnablePrefixCache && _pipelineSession == null && !IsRingBufferEnabled && !HasUnsnapshottableRecurrentState
            && _prefixCache.GpuCache != null && _prefixCache.LiveTokenCount >= 32)
        {
            TrySavePrefixCheckpoint();
        }
    }

    /// <summary>
    /// Resets the key-value cache and any recurrent model state across all active backends.
    /// </summary>
    public void ResetKvCache()
    {
        _deviceLogitsValid = false;
        _stateDirty = false;
        _prefixCache.ClearLiveTokens();
        _pipelineSession?.ResetKvCache();
        _kvCache?.Reset();
        _cpuModel?.ResetState();
        _gpuModel?.ResetKvCache();
        _d3d12Model?.ResetKvCache();
    }

    /// <summary>
    /// Evaluates prompt tokens and computes initial logits.
    /// </summary>
    public void Prefill(ReadOnlySpan<int> promptTokens)
    {
        if (promptTokens.IsEmpty) return;
        ValidatePositionRange(0, promptTokens.Length, nameof(promptTokens));
        PrefillWithPrefixCache(promptTokens, CancellationToken.None);
    }

    /// <summary>
    /// Samples the next token using the active sampler or GPU reduction kernel.
    /// </summary>
    public int SampleNextToken(SamplingOptions options, ReadOnlySpan<int> recentTokens = default)
    {
        if (_pipelineSession != null)
            return _pipelineSession.SampleToken(options, recentTokens, _logits.AsSpan(), _sampler);

        if (_gpuModel != null)
            return _gpuModel.SampleToken(options, recentTokens);

        if (_d3d12Model is { SupportsDeviceSampling: true } devModel && _deviceLogitsValid)
            return devModel.SampleDeviceToken(options, recentTokens, _sampler);

        return _sampler.Sample(_logits.AsSpan(), options, recentTokens);
    }

    /// <summary>
    /// Samples the next token after applying a packed <c>uint32[(vocab+31)/32]</c> grammar bitmask
    /// BEFORE greedy argmax / Top-K / Top-P renormalization.
    /// </summary>
    public int SampleNextTokenWithBitmask(
        SamplingOptions options,
        ReadOnlySpan<uint> grammarBitmask,
        ReadOnlySpan<int> recentTokens = default,
        Sampler? sampler = null)
    {
        if (grammarBitmask.IsEmpty)
            return SampleNextToken(options, recentTokens);

        CopyCurrentLogits(_logits.AsSpan());
        return (sampler ?? _sampler).Sample(_logits.AsSpan(), options, recentTokens, grammarBitmask);
    }

    /// <summary>
    /// Executes batched candidate token verification.
    /// In GPU mode, evaluates all candidate positions in a single batched transformer pass.
    /// In CPU mode, verifies candidates with cached attention.
    /// </summary>
    public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens)
        => VerifyBatch(tokens, startPos, predictedTokens, perStepSnapshots: null);

    public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens, byte[][]? perStepSnapshots)
    {
        if (tokens.IsEmpty) return;
        ValidatePositionRange(startPos, tokens.Length, nameof(startPos));
        _stateDirty = true;
        _deviceLogitsValid = false;

        if (_pipelineSession != null)
        {
            for (int t = 0; t < tokens.Length; t++)
            {
                ForwardToken(tokens[t], startPos + t, computeLogits: true);
                predictedTokens[t] = _pipelineSession.SampleToken(SamplingOptions.Greedy, default, _logits.AsSpan(), _sampler);
            }
        }
        else if (_gpuModel != null)
        {
            _gpuModel.VerifyBatch(tokens, startPos, predictedTokens);
        }
#if !ANDROID
        else if (_d3d12Model is Qwen3HybridD3D12Model qhD3dVerify)
        {
            qhD3dVerify.VerifyBatch(tokens, startPos, predictedTokens, perStepSnapshots);
        }
#endif
        else if (_d3d12Model is Qwen35VulkanModel vk35Verify)
        {
            vk35Verify.VerifyBatch(tokens, startPos, predictedTokens, perStepSnapshots);
        }
        else if (_d3d12Model is Qwen2VulkanModel vk2Verify && vk2Verify.SupportsBatchVerification)
        {
            vk2Verify.VerifyBatch(tokens, startPos, predictedTokens);
        }
        else if (_d3d12Model is Gemma4VulkanModel vkGemma4Verify && vkGemma4Verify.SupportsBatchVerification)
        {
            vkGemma4Verify.VerifyBatch(tokens, startPos, predictedTokens);
        }
        else if (_d3d12Model is Qwen2MetalModel mtlVerify)
        {
            mtlVerify.VerifyBatch(tokens, startPos, predictedTokens);
        }
        else if (_d3d12Model is Qwen35CudaModel cudaVerify)
        {
            cudaVerify.VerifyBatch(tokens, startPos, predictedTokens, perStepSnapshots);
        }
        else if (_cpuModel is { SupportsBatchVerification: true })
        {
            _cpuModel.VerifyBatch(tokens, startPos, predictedTokens, _kvCache, perStepSnapshots);
        }
        else
        {
            for (int t = 0; t < tokens.Length; t++)
            {
                ForwardToken(tokens[t], startPos + t, computeLogits: true);
                predictedTokens[t] = _sampler.Sample(_logits.AsSpan(), SamplingOptions.Greedy);
            }
            return;
        }
        _prefixCache.RecordLiveTokens(startPos, tokens);
    }

    public void CopyCurrentLogits(Span<float> destination)
    {
        if (destination.Length < _weights.VocabSize)
            throw new ArgumentException($"Destination length {destination.Length} is smaller than vocabulary size {_weights.VocabSize}.", nameof(destination));

        if (_gpuModel != null)
        {
            _gpuModel.CopyLogitsToHost(destination);
        }
        else if (_d3d12Model is { SupportsDeviceSampling: true } devModel && _deviceLogitsValid)
        {
            devModel.CopyDeviceLogitsToHost(destination);
        }
        else
        {
            _logits.AsSpan(0, _weights.VocabSize).CopyTo(destination);
        }
    }

    public void VerifyBatchLogits(ReadOnlySpan<int> tokens, int startPos, Span<float> batchLogitsOut)
        => VerifyBatchLogits(tokens, startPos, batchLogitsOut, perStepSnapshots: null);

    public void VerifyBatchLogits(ReadOnlySpan<int> tokens, int startPos, Span<float> batchLogitsOut, byte[][]? perStepSnapshots)
    {
        if (tokens.IsEmpty) return;
        ValidatePositionRange(startPos, tokens.Length, nameof(startPos));
        _stateDirty = true;
        _deviceLogitsValid = false;
        if (batchLogitsOut.Length < tokens.Length * _weights.VocabSize)
            throw new ArgumentException("batchLogitsOut buffer is too small.", nameof(batchLogitsOut));

        if (_gpuModel != null)
        {
            _gpuModel.VerifyBatchLogits(tokens, startPos, batchLogitsOut);
        }
#if !ANDROID
        else if (_d3d12Model is Qwen3HybridD3D12Model qhD3dLogits)
        {
            qhD3dLogits.VerifyBatchLogits(tokens, startPos, batchLogitsOut, _weights.VocabSize, perStepSnapshots);
        }
#endif
        else if (_d3d12Model is Qwen35VulkanModel vk35Logits)
        {
            vk35Logits.VerifyBatchLogits(tokens, startPos, batchLogitsOut, _weights.VocabSize, perStepSnapshots);
        }
        else if (_d3d12Model is Qwen2VulkanModel vk2Logits && vk2Logits.SupportsBatchVerification)
        {
            vk2Logits.VerifyBatchLogits(tokens, startPos, batchLogitsOut, _weights.VocabSize);
        }
        else if (_d3d12Model is Gemma4VulkanModel vkGemma4Logits && vkGemma4Logits.SupportsBatchVerification)
        {
            vkGemma4Logits.VerifyBatchLogits(tokens, startPos, batchLogitsOut, _weights.VocabSize);
        }
        else if (_d3d12Model is Qwen2MetalModel mtlLogits)
        {
            mtlLogits.VerifyBatchLogits(tokens, startPos, batchLogitsOut);
        }
        else if (_d3d12Model is Qwen35CudaModel cudaLogits)
        {
            cudaLogits.VerifyBatchLogits(tokens, startPos, batchLogitsOut, _weights.VocabSize, perStepSnapshots);
        }
        else if (_cpuModel is { SupportsBatchVerification: true })
        {
            _cpuModel.VerifyBatchLogits(tokens, startPos, batchLogitsOut, _weights.VocabSize, _kvCache, perStepSnapshots);
        }
        else
        {
            for (int t = 0; t < tokens.Length; t++)
            {
                ForwardToken(tokens[t], startPos + t, computeLogits: true);
                _logits.AsSpan(0, _weights.VocabSize).CopyTo(batchLogitsOut.Slice(t * _weights.VocabSize, _weights.VocabSize));
            }
            return;
        }
        _prefixCache.RecordLiveTokens(startPos, tokens);
    }

    public void SaveRecurrentState(Span<byte> destination)
    {
        if (_cpuModel != null)
        {
            _cpuModel.SaveRecurrentState(destination);
        }
#if !ANDROID
        else if (_d3d12Model is Qwen3HybridD3D12Model qhD3d)
        {
            qhD3d.SaveRecurrentState(destination);
        }
#endif
        else if (_d3d12Model is Qwen35VulkanModel vk35)
        {
            vk35.SaveRecurrentState(destination);
        }
        else if (_d3d12Model is Qwen35CudaModel cuda)
        {
            cuda.SaveRecurrentState(destination);
        }
    }

    public void RestoreRecurrentState(ReadOnlySpan<byte> snapshot)
    {
        if (_cpuModel != null)
        {
            _cpuModel.RestoreRecurrentState(snapshot);
        }
#if !ANDROID
        else if (_d3d12Model is Qwen3HybridD3D12Model qhD3d)
        {
            qhD3d.RestoreRecurrentState(snapshot);
        }
#endif
        else if (_d3d12Model is Qwen35VulkanModel vk35)
        {
            vk35.RestoreRecurrentState(snapshot);
        }
        else if (_d3d12Model is Qwen35CudaModel cuda)
        {
            cuda.RestoreRecurrentState(snapshot);
        }
    }

    public void RestoreVerificationSnapshot(int stepIndex)
    {
        if (_d3d12Model is Qwen35VulkanModel vk35)
        {
            vk35.RestoreVerificationSnapshot(stepIndex);
        }
        else if (_d3d12Model is Qwen35CudaModel cuda)
        {
            cuda.RestoreVerificationSnapshot(stepIndex);
        }
        else
        {
            throw new NotSupportedException("Active model does not support device verification snapshots.");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void ForwardToken(int token, int pos, bool computeLogits)
    {
        ValidatePositionRange(pos, 1, nameof(pos));
        _stateDirty = true;
        if (_pipelineSession != null)
        {
            _pipelineSession.Forward(token, pos, computeLogits ? _logits.AsSpan() : Span<float>.Empty, computeLogits);
        }
        else if (_gpuModel != null)
        {
            _gpuModel.Forward(token, pos, null, Span<float>.Empty, computeLogits);
        }
        else if (_d3d12Model != null)
        {
            if (_d3d12Model.SupportsDeviceSampling)
            {
                _d3d12Model.ForwardDeviceOnly(token, pos, computeLogits);
                _deviceLogitsValid = computeLogits;
            }
            else
            {
                _d3d12Model.Forward(token, pos, computeLogits ? _logits.AsSpan() : Span<float>.Empty, computeLogits);
                _deviceLogitsValid = false;
            }
        }
        else
        {
            _cpuModel!.Forward(token, pos, _kvCache!, _logits.AsSpan(), computeLogits);
        }
        _prefixCache.RecordLiveTokens(pos, new ReadOnlySpan<int>(ref token));
    }

    public void ForwardCaptureLayerTrajectory(
        int token,
        int pos,
        Span<float> flatTrajectoryOut,
        Span<float> logitsOut)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidatePositionRange(pos, 1, nameof(pos));
        _stateDirty = true;
        _deviceLogitsValid = false;

        if (_gpuModel != null)
        {
            _gpuModel.ForwardCaptureLayerTrajectory(token, pos, flatTrajectoryOut, logitsOut);
        }
        else if (_cpuModel is CpuModelBase cpuBase && _kvCache != null)
        {
            cpuBase.ForwardCaptureLayerTrajectory(token, pos, _kvCache, flatTrajectoryOut, logitsOut);
        }
        else
        {
            throw new NotSupportedException("Active backend does not support CLaSp layer trajectory capture.");
        }
    }

    public void ForwardLayerSkipDraft(
        int token,
        int pos,
        ReadOnlySpan<bool> activeLayerMask,
        Span<float> logitsOut)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidatePositionRange(pos, 1, nameof(pos));
        _stateDirty = true;
        _deviceLogitsValid = false;

        if (_gpuModel != null)
        {
            _gpuModel.ForwardLayerSkip(token, pos, activeLayerMask, logitsOut);
        }
        else if (_cpuModel is CpuModelBase cpuBase && _kvCache != null)
        {
            cpuBase.ForwardLayerSkip(token, pos, _kvCache, activeLayerMask, logitsOut);
        }
        else
        {
            throw new NotSupportedException("Active backend does not support CLaSp layer-skip drafting.");
        }
    }

    public void AttachLora(string loraPath)
    {
        if (_cpuModel == null)
        {
            throw new NotSupportedException(
                "Runtime LoRA adapter attachment currently requires BackendPreference.Cpu; for GPU inference, merge the adapter offline with Glacier.Tune GgufMerger.");
        }

        uint magic = 0;
        using (var fs = File.OpenRead(loraPath))
        using (var br = new BinaryReader(fs))
        {
            if (fs.Length >= 4) magic = br.ReadUInt32();
        }

        if (magic == Inkling2HeadLoraAdapter.Magic)
        {
#if !ANDROID
            if (_cpuModel is Gpu.D3D12.Inkling2D3D12Model d3d)
            {
                d3d.HeadLora = Inkling2HeadLoraAdapter.Load(loraPath);
                return;
            }
#endif
            throw new NotSupportedException("Inkling-2 head LoRA adapter requires Inkling2D3D12Model.");
        }

        var lora = LoraAdapterWeights.Load(loraPath);
        _cpuModel.LoraWeights = lora;
    }

    /// <summary>
    /// Extracts a normalized vector embedding for the given input text.
    /// Runs directly through the in-process hardware engine with zero IPC serialization.
    /// </summary>
    public void ExtractEmbedding(
        ReadOnlySpan<char> text,
        Span<float> destination,
        PoolingStrategy strategy = PoolingStrategy.LastToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (text.IsEmpty)
        {
            destination.Slice(0, Math.Min(destination.Length, _weights.EmbeddingLength)).Clear();
            return;
        }

        int[] tokens = _tokenizer.Encode(text.ToString());
        ExtractEmbedding(tokens, destination, strategy);
    }

    /// <summary>
    /// Extracts a normalized vector embedding for pre-tokenized inputs.
    /// </summary>
    public void ExtractEmbedding(
        ReadOnlySpan<int> tokens,
        Span<float> destination,
        PoolingStrategy strategy = PoolingStrategy.LastToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidatePositionRange(0, tokens.Length, nameof(tokens));
        ResetKvCache();

        if (_gpuModel != null)
        {
            _gpuModel.ExtractEmbedding(tokens, destination, strategy);
        }
        else if (_d3d12Model is Qwen2MetalModel mtlEmbed)
        {
            mtlEmbed.ExtractEmbedding(tokens, destination, strategy);
        }
        else if (_cpuModel != null && _kvCache != null)
        {
            _cpuModel.ExtractEmbedding(tokens, destination, _kvCache, strategy);
        }
        else
        {
            throw new NotSupportedException("Embedding extraction is not supported on the active engine configuration.");
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _prefixCache.ClearAll();
            _pipelineSession?.Dispose();
            _gpuModel?.Dispose();
            _gpu?.Dispose();
            _d3d12Model?.Dispose();
            _cpuModel?.Dispose();
            _kvCache?.Dispose();
            _weights?.Dispose();
            _gguf?.Dispose();
            _disposed = true;
        }
        GC.SuppressFinalize(this);
    }

    ~InferenceSession()
    {
        Dispose();
    }
}
