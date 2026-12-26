namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;

public sealed unsafe partial class Qwen2GpuModel
{
    private const ulong MoeAutoSafetyMarginBytes = 192UL * 1024 * 1024;
    private const ulong MoeCallerReservedGuardBytes = 0UL;

    public int GpuMoeLayerCount { get; private set; }
    public int CpuMoeLayerCount { get; private set; }

    // GPU MoE scratch buffers
    private IntPtr _dRouterLogits;
    private IntPtr _dRouterLogitsBatch;
    private IntPtr _dMoeActs;          // [topK, expFfnDim] for single-token Q8_1 reuse across experts
    private IntPtr _dMoeGatherX;       // [MaxBatchSize, dim]
    private IntPtr _dMoeGatherOut;     // [MaxBatchSize, dim]
    private IntPtr _dMoeRowIndices;    // [MaxBatchSize] int
    private IntPtr _dMoeRowWeights;    // [MaxBatchSize] float

    // Pinned host staging & CPU-SIMD scratch buffers for Tiered MoE
    private IntPtr _hRouterLogits;
    private IntPtr _hRouterLogitsBatch;
    private IntPtr _hMoeNormX;
    private IntPtr _hMoeOut;
    private IntPtr _hMoeNormXBatch;
    private IntPtr _hMoeOutBatch;

    private float* _cpuMoeNormXSums;
    private float* _cpuMoeGate;
    private float* _cpuMoeUp;
    private float* _cpuMoeAct;
    private float* _cpuMoeActSums;
    private float* _cpuMoeDown;
    private float* _cpuMoeBatchX;
    private float* _cpuMoeBatchXSums;
    private float* _cpuMoeBatchGate;
    private float* _cpuMoeBatchUp;
    private float* _cpuMoeBatchAct;
    private float* _cpuMoeBatchActSums;
    private float* _cpuMoeBatchOut;

    private int[]? _moeBatchIndices;
    private float[]? _moeBatchWeights;
    private int[]? _moeSortedSlots;
    private int[]? _moeGroupTokenIds;
    private float[]? _moeGroupWeights;

    /// <summary>
    /// Computes exact byte size of routed expert weight + bias tensors for a single MoE layer.
    /// </summary>
    public static ulong EstimateExpertLayerVramBytes(ModelWeights weights, int modelLayer)
    {
        ArgumentNullException.ThrowIfNull(weights);
        var lw = weights.Layers[modelLayer];
        if (!lw.IsMoe || weights.ExpertCount <= 0)
            return 0UL;

        int dim = weights.EmbeddingLength;
        int expFfn = weights.ExpertFeedForwardLength;
        int experts = weights.ExpertCount;
        ulong bytes = 0UL;

        if (lw.FfnGateExpsWeight != null)
            bytes += (ulong)GgufTypes.GetRowBytes(lw.FfnGateExpsType, dim) * (ulong)expFfn * (ulong)experts;
        if (lw.FfnUpExpsWeight != null)
            bytes += (ulong)GgufTypes.GetRowBytes(lw.FfnUpExpsType, dim) * (ulong)expFfn * (ulong)experts;
        if (lw.FfnDownExpsWeight != null)
            bytes += (ulong)GgufTypes.GetRowBytes(lw.FfnDownExpsType, expFfn) * (ulong)dim * (ulong)experts;

        if (lw.FfnGateExpsBias != null)
            bytes += (ulong)expFfn * (ulong)experts * sizeof(float);
        if (lw.FfnUpExpsBias != null)
            bytes += (ulong)expFfn * (ulong)experts * sizeof(float);
        if (lw.FfnDownExpsBias != null)
            bytes += (ulong)dim * (ulong)experts * sizeof(float);

        return bytes;
    }

    /// <summary>
    /// Computes exact byte size of all always-GPU-resident weights and scratch buffers (excluding routed MoE experts
    /// and excluding KV caches). For dense models this equals total model + scratch VRAM.
    /// </summary>
    public static ulong EstimateNonExpertVramBytes(
        ModelWeights weights,
        int startLayer = 0,
        int layerCount = -1,
        bool isLastStage = true)
    {
        ArgumentNullException.ThrowIfNull(weights);
        int dim = weights.EmbeddingLength;
        int ffnDim = weights.FeedForwardLength;
        int expFfnDim = weights.IsMoe ? Math.Max(weights.ExpertFeedForwardLength, weights.SharedExpertFeedForwardLength) : 0;
        int scratchFfnDim = Math.Max(ffnDim, expFfnDim);
        int qDim = weights.HeadCount * weights.HeadDim;
        int kvDim = weights.HeadCountKv * weights.HeadDim;
        int count = layerCount < 0 ? weights.BlockCount - startLayer : layerCount;

        ulong weightBytes = 0UL;
        if (isLastStage)
        {
            weightBytes += (ulong)dim * sizeof(float);
            weightBytes += (ulong)GgufTypes.GetRowBytes(weights.OutType, dim) * (ulong)weights.VocabSize;
        }

        for (int l = 0; l < count; l++)
        {
            int modelLayer = startLayer + l;
            var lw = weights.Layers[modelLayer];
            weightBytes += (ulong)dim * sizeof(float) * 2UL; // attn_norm + ffn_norm
            weightBytes += (ulong)GgufTypes.GetRowBytes(lw.QType, dim) * (ulong)qDim;
            weightBytes += (ulong)GgufTypes.GetRowBytes(lw.KType, dim) * (ulong)kvDim;
            weightBytes += (ulong)GgufTypes.GetRowBytes(lw.VType, dim) * (ulong)kvDim;
            weightBytes += (ulong)GgufTypes.GetRowBytes(lw.AttnOutType, qDim) * (ulong)dim;

            if (lw.QBias != null) weightBytes += (ulong)qDim * sizeof(float);
            if (lw.KBias != null) weightBytes += (ulong)kvDim * sizeof(float);
            if (lw.VBias != null) weightBytes += (ulong)kvDim * sizeof(float);
            if (lw.AttnOutBias != null) weightBytes += (ulong)dim * sizeof(float);
            if (lw.AttnQNormWeight != null) weightBytes += (ulong)weights.HeadDim * sizeof(float);
            if (lw.AttnKNormWeight != null) weightBytes += (ulong)weights.HeadDim * sizeof(float);
            if (lw.AttnSinksWeight != null) weightBytes += (ulong)weights.HeadCount * sizeof(float);

            if (lw.IsMoe)
            {
                if (lw.FfnGateInpWeight != null)
                    weightBytes += (ulong)dim * (ulong)weights.ExpertCount * sizeof(float);
                if (lw.FfnGateInpBias != null)
                    weightBytes += (ulong)weights.ExpertCount * sizeof(float);

                if (lw.FfnGateShexpWeight != null)
                {
                    int shexpDim = GetSharedExpertFfnDimStatic(weights, modelLayer);
                    weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnGateShexpType, dim) * (ulong)shexpDim;
                    weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnUpShexpType, dim) * (ulong)shexpDim;
                    weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnDownShexpType, shexpDim) * (ulong)dim;
                    if (lw.FfnGateInpShexpWeight != null)
                        weightBytes += (ulong)dim * sizeof(float);
                }
            }
            else
            {
                weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnGateType, dim) * (ulong)ffnDim;
                weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnUpType, dim) * (ulong)ffnDim;
                weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnDownType, ffnDim) * (ulong)dim;
            }
        }

        // Exact Qwen2GpuModel single + batch + MoE scratch buffers + embd cache
        int maxAttnOut = Math.Max(dim, qDim);
        int maxQ8K = Math.Max(dim, Math.Max(qDim, scratchFfnDim));
        ulong q8DsBytes = (ulong)((maxQ8K + 31) / 32) * 8UL;
        ulong q8KBlocks = (ulong)((maxQ8K + 255) / 256);

        ulong singleScratch =
            ((ulong)dim * 4UL + (ulong)qDim + (ulong)kvDim * 2UL + (ulong)maxAttnOut + (ulong)scratchFfnDim * 3UL + (ulong)weights.VocabSize) * sizeof(float)
            + (ulong)maxQ8K + q8DsBytes + 4096UL;

        int batchCap = GetEffectiveBatchSize(weights);
        int embdCap = weights.IsMoe ? MoeEmbdCacheCapacity : EmbdCacheCapacity;
        ulong batchFloats = (ulong)batchCap * ((ulong)dim * 4UL + (ulong)qDim + (ulong)kvDim * 2UL + (ulong)maxAttnOut + (ulong)scratchFfnDim * 3UL);
        ulong batchScratch =
            batchFloats * sizeof(float)
            + (ulong)batchCap * ((ulong)maxQ8K + q8DsBytes + q8KBlocks * (sizeof(float) + 8UL * sizeof(short)));

        ulong moeScratch = 0UL;
        if (weights.IsMoe)
        {
            moeScratch =
                (ulong)weights.ExpertCount * sizeof(float) * (1UL + (ulong)batchCap)
                + (ulong)Math.Max(1, weights.ExpertUsedCount) * (ulong)expFfnDim * sizeof(float)
                + (ulong)batchCap * (ulong)dim * 2UL * sizeof(float)
                + (ulong)batchCap * 8UL;
        }

        ulong embdCacheBytes = startLayer == 0 ? (ulong)embdCap * (ulong)dim * sizeof(float) : 0UL;
        return weightBytes + singleScratch + batchScratch + moeScratch + embdCacheBytes;
    }

    private static int GetSharedExpertFfnDimStatic(ModelWeights weights, int modelLayer)
    {
        if (weights.Gguf.TryGetTensor($"blk.{modelLayer}.ffn_gate_shexp.weight", out var tShexp) && tShexp != null)
            return (int)tShexp.Dimensions[1];
        return weights.SharedExpertFeedForwardLength > 0
            ? weights.SharedExpertFeedForwardLength
            : weights.ExpertFeedForwardLength * 2;
    }

    private void AllocateMoeResources()
    {
        int expertCount = Math.Max(1, _weights.ExpertCount);
        int topK = Math.Max(1, _weights.ExpertUsedCount);
        int expFfnDim = Math.Max(1, _weights.ExpertFeedForwardLength);

        int batchCap = _effectiveBatchSize;
        _dRouterLogits = _gpu.AllocateDevice((nuint)(expertCount * sizeof(float)));
        _dRouterLogitsBatch = _gpu.AllocateDevice((nuint)((long)batchCap * expertCount * sizeof(float)));
        _dMoeActs = _gpu.AllocateDevice((nuint)((long)topK * expFfnDim * sizeof(float)));
        _dMoeGatherX = _gpu.AllocateDevice((nuint)((long)batchCap * _dim * sizeof(float)));
        _dMoeGatherOut = _gpu.AllocateDevice((nuint)((long)batchCap * _dim * sizeof(float)));
        _dMoeRowIndices = _gpu.AllocateDevice((nuint)(batchCap * sizeof(int)));
        _dMoeRowWeights = _gpu.AllocateDevice((nuint)(batchCap * sizeof(float)));

        CuDriver.Check(CuDriver.MemHostAlloc(out _hRouterLogits, (nuint)(expertCount * sizeof(float)), 0), "MemHostAlloc(routerLogits)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hRouterLogitsBatch, (nuint)((long)batchCap * expertCount * sizeof(float)), 0), "MemHostAlloc(routerLogitsBatch)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hMoeNormX, (nuint)(_dim * sizeof(float)), 0), "MemHostAlloc(moeNormX)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hMoeOut, (nuint)(_dim * sizeof(float)), 0), "MemHostAlloc(moeOut)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hMoeNormXBatch, (nuint)((long)batchCap * _dim * sizeof(float)), 0), "MemHostAlloc(moeNormXBatch)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hMoeOutBatch, (nuint)((long)batchCap * _dim * sizeof(float)), 0), "MemHostAlloc(moeOutBatch)");

        int normChunks = Math.Max(1, (_dim + 31) / 32);
        int expFfnChunks = Math.Max(1, (expFfnDim + 31) / 32);
        _cpuMoeNormXSums = (float*)NativeMemory.AllocZeroed((nuint)(normChunks * sizeof(float)));
        _cpuMoeGate = (float*)NativeMemory.AllocZeroed((nuint)(expFfnDim * sizeof(float)));
        _cpuMoeUp = (float*)NativeMemory.AllocZeroed((nuint)(expFfnDim * sizeof(float)));
        _cpuMoeAct = (float*)NativeMemory.AllocZeroed((nuint)(expFfnDim * sizeof(float)));
        _cpuMoeActSums = (float*)NativeMemory.AllocZeroed((nuint)(expFfnChunks * sizeof(float)));
        _cpuMoeDown = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));

        _cpuMoeBatchX = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * _dim * sizeof(float)));
        _cpuMoeBatchXSums = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * normChunks * sizeof(float)));
        _cpuMoeBatchGate = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * expFfnDim * sizeof(float)));
        _cpuMoeBatchUp = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * expFfnDim * sizeof(float)));
        _cpuMoeBatchAct = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * expFfnDim * sizeof(float)));
        _cpuMoeBatchActSums = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * expFfnChunks * sizeof(float)));
        _cpuMoeBatchOut = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * _dim * sizeof(float)));

        int totalSlots = batchCap * topK;
        _moeBatchIndices = new int[totalSlots];
        _moeBatchWeights = new float[totalSlots];
        _moeSortedSlots = new int[totalSlots];
        _moeGroupTokenIds = new int[batchCap];
        _moeGroupWeights = new float[batchCap];
    }

    private void DisposeMoeResources()
    {
        if (_gpu != null && _gpu.Handle != IntPtr.Zero)
        {
            if (_dRouterLogits != IntPtr.Zero) { _gpu.FreeDevice(_dRouterLogits); _dRouterLogits = IntPtr.Zero; }
            if (_dRouterLogitsBatch != IntPtr.Zero) { _gpu.FreeDevice(_dRouterLogitsBatch); _dRouterLogitsBatch = IntPtr.Zero; }
            if (_dMoeActs != IntPtr.Zero) { _gpu.FreeDevice(_dMoeActs); _dMoeActs = IntPtr.Zero; }
            if (_dMoeGatherX != IntPtr.Zero) { _gpu.FreeDevice(_dMoeGatherX); _dMoeGatherX = IntPtr.Zero; }
            if (_dMoeGatherOut != IntPtr.Zero) { _gpu.FreeDevice(_dMoeGatherOut); _dMoeGatherOut = IntPtr.Zero; }
            if (_dMoeRowIndices != IntPtr.Zero) { _gpu.FreeDevice(_dMoeRowIndices); _dMoeRowIndices = IntPtr.Zero; }
            if (_dMoeRowWeights != IntPtr.Zero) { _gpu.FreeDevice(_dMoeRowWeights); _dMoeRowWeights = IntPtr.Zero; }
        }

        if (_hRouterLogits != IntPtr.Zero) { CuDriver.MemFreeHost(_hRouterLogits); _hRouterLogits = IntPtr.Zero; }
        if (_hRouterLogitsBatch != IntPtr.Zero) { CuDriver.MemFreeHost(_hRouterLogitsBatch); _hRouterLogitsBatch = IntPtr.Zero; }
        if (_hMoeNormX != IntPtr.Zero) { CuDriver.MemFreeHost(_hMoeNormX); _hMoeNormX = IntPtr.Zero; }
        if (_hMoeOut != IntPtr.Zero) { CuDriver.MemFreeHost(_hMoeOut); _hMoeOut = IntPtr.Zero; }
        if (_hMoeNormXBatch != IntPtr.Zero) { CuDriver.MemFreeHost(_hMoeNormXBatch); _hMoeNormXBatch = IntPtr.Zero; }
        if (_hMoeOutBatch != IntPtr.Zero) { CuDriver.MemFreeHost(_hMoeOutBatch); _hMoeOutBatch = IntPtr.Zero; }

        FreeNative(ref _cpuMoeNormXSums);
        FreeNative(ref _cpuMoeGate);
        FreeNative(ref _cpuMoeUp);
        FreeNative(ref _cpuMoeAct);
        FreeNative(ref _cpuMoeActSums);
        FreeNative(ref _cpuMoeDown);
        FreeNative(ref _cpuMoeBatchX);
        FreeNative(ref _cpuMoeBatchXSums);
        FreeNative(ref _cpuMoeBatchGate);
        FreeNative(ref _cpuMoeBatchUp);
        FreeNative(ref _cpuMoeBatchAct);
        FreeNative(ref _cpuMoeBatchActSums);
        FreeNative(ref _cpuMoeBatchOut);
    }

    private static void FreeNative(ref float* ptr)
    {
        if (ptr != null)
        {
            NativeMemory.Free(ptr);
            ptr = null;
        }
    }

    private void UploadTieredMoeExperts(ulong reservedVramBytes)
    {
        int totalMoeLayers = 0;
        for (int l = 0; l < LayerCount; l++)
        {
            if (_weights.Layers[StartLayer + l].IsMoe)
                totalMoeLayers++;
        }
        if (totalMoeLayers == 0)
            return;

        int maxAllowedGpuLayers = totalMoeLayers;
        bool hasExplicitOverride = false;
        string? envOverride = Environment.GetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS");
        if (!string.IsNullOrWhiteSpace(envOverride) && int.TryParse(envOverride, out int parsedOverride))
        {
            maxAllowedGpuLayers = Math.Clamp(parsedOverride, 0, totalMoeLayers);
            hasExplicitOverride = true;
        }

        // On Windows WDDM, cuMemGetInfo conservatively withholds ~650-800 MiB of physical VRAM below nvidia-smi free.
        // When KV pools are already pre-allocated (reservedVramBytes in (0, 64 MiB]) on >= 10 GiB GPUs, allow a bounded
        // 448 MiB slack so the final MoE layer fits cleanly in physical VRAM without spilling to shared host memory.
        var (freeBytes, totalBytes) = _gpu.GetMemoryInfo();
        ulong safetyMargin = reservedVramBytes > 0UL ? MoeCallerReservedGuardBytes : MoeAutoSafetyMarginBytes;
        ulong wddmPostKvSlack = (OperatingSystem.IsWindows()
            && reservedVramBytes > 0UL
            && reservedVramBytes <= 64UL * 1024 * 1024
            && totalBytes >= 10UL * 1024 * 1024 * 1024)
            ? 448UL * 1024 * 1024
            : 0UL;
        ulong effectiveFree = freeBytes + wddmPostKvSlack;
        ulong usableBudget = effectiveFree > (reservedVramBytes + safetyMargin)
            ? effectiveFree - reservedVramBytes - safetyMargin
            : 0UL;

        int dim = _dim;
        int expFfn = _weights.ExpertFeedForwardLength;
        int experts = _weights.ExpertCount;
        int gpuCount = 0;
        int cpuCount = 0;
        ulong usedExpertBytes = 0UL;

        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            var src = _weights.Layers[modelLayer];
            if (!src.IsMoe) continue;

            ulong layerBytes = EstimateExpertLayerVramBytes(_weights, modelLayer);
            bool canFit = gpuCount < maxAllowedGpuLayers
                && src.FfnGateExpsWeight != null
                && src.FfnUpExpsWeight != null
                && src.FfnDownExpsWeight != null
                && layerBytes > 0UL
                && (hasExplicitOverride || usedExpertBytes + layerBytes <= usableBudget);

            if (!canFit)
            {
                cpuCount++;
                continue;
            }

            long gateSlice = (long)expFfn * GgufTypes.GetRowBytes(src.FfnGateExpsType, dim);
            long upSlice = (long)expFfn * GgufTypes.GetRowBytes(src.FfnUpExpsType, dim);
            long downSlice = (long)dim * GgufTypes.GetRowBytes(src.FfnDownExpsType, expFfn);

            nuint gateTotal = checked((nuint)(gateSlice * experts));
            nuint upTotal = checked((nuint)(upSlice * experts));
            nuint downTotal = checked((nuint)(downSlice * experts));

            IntPtr dGateExps = IntPtr.Zero;
            IntPtr dUpExps = IntPtr.Zero;
            IntPtr dDownExps = IntPtr.Zero;
            IntPtr dGateExpsBias = IntPtr.Zero;
            IntPtr dUpExpsBias = IntPtr.Zero;
            IntPtr dDownExpsBias = IntPtr.Zero;

            try
            {
                dGateExps = _gpu.AllocateDevice(gateTotal);
                _gpu.CopyToDevice(dGateExps, (IntPtr)src.FfnGateExpsWeight, gateTotal);

                dUpExps = _gpu.AllocateDevice(upTotal);
                _gpu.CopyToDevice(dUpExps, (IntPtr)src.FfnUpExpsWeight, upTotal);

                dDownExps = _gpu.AllocateDevice(downTotal);
                _gpu.CopyToDevice(dDownExps, (IntPtr)src.FfnDownExpsWeight, downTotal);

                if (src.FfnGateExpsBias != null)
                {
                    nuint bBytes = (nuint)((long)expFfn * experts * sizeof(float));
                    dGateExpsBias = _gpu.AllocateDevice(bBytes);
                    _gpu.CopyToDevice(dGateExpsBias, (IntPtr)src.FfnGateExpsBias, bBytes);
                }
                if (src.FfnUpExpsBias != null)
                {
                    nuint bBytes = (nuint)((long)expFfn * experts * sizeof(float));
                    dUpExpsBias = _gpu.AllocateDevice(bBytes);
                    _gpu.CopyToDevice(dUpExpsBias, (IntPtr)src.FfnUpExpsBias, bBytes);
                }
                if (src.FfnDownExpsBias != null)
                {
                    nuint bBytes = (nuint)((long)dim * experts * sizeof(float));
                    dDownExpsBias = _gpu.AllocateDevice(bBytes);
                    _gpu.CopyToDevice(dDownExpsBias, (IntPtr)src.FfnDownExpsBias, bBytes);
                }

                var cur = _layerWeights[l];
                _layerWeights[l] = new GpuLayerWeights
                {
                    AttnNormWeight = cur.AttnNormWeight,
                    QWeight = cur.QWeight,
                    QBias = cur.QBias,
                    KWeight = cur.KWeight,
                    KBias = cur.KBias,
                    VWeight = cur.VWeight,
                    VBias = cur.VBias,
                    AttnOutWeight = cur.AttnOutWeight,
                    AttnOutBias = cur.AttnOutBias,
                    AttnQNormWeight = cur.AttnQNormWeight,
                    AttnKNormWeight = cur.AttnKNormWeight,
                    AttnSinksWeight = cur.AttnSinksWeight,
                    IsSwa = cur.IsSwa,
                    SlidingWindow = cur.SlidingWindow,
                    FfnNormWeight = cur.FfnNormWeight,
                    IsMoe = true,
                    MoeOnGpu = true,
                    FfnGateInpWeight = cur.FfnGateInpWeight,
                    FfnGateInpBias = cur.FfnGateInpBias,
                    FfnGateExpsWeight = dGateExps,
                    FfnGateExpsBias = dGateExpsBias,
                    FfnUpExpsWeight = dUpExps,
                    FfnUpExpsBias = dUpExpsBias,
                    FfnDownExpsWeight = dDownExps,
                    FfnDownExpsBias = dDownExpsBias,
                    GateExpertSliceBytes = gateSlice,
                    UpExpertSliceBytes = upSlice,
                    DownExpertSliceBytes = downSlice,
                    FfnGateShexpWeight = cur.FfnGateShexpWeight,
                    FfnUpShexpWeight = cur.FfnUpShexpWeight,
                    FfnDownShexpWeight = cur.FfnDownShexpWeight,
                    FfnGateInpShexpWeight = cur.FfnGateInpShexpWeight,
                    SharedExpertFfnDim = cur.SharedExpertFfnDim,
                    FfnGateShexpType = cur.FfnGateShexpType,
                    FfnUpShexpType = cur.FfnUpShexpType,
                    FfnDownShexpType = cur.FfnDownShexpType,
                    QType = cur.QType,
                    KType = cur.KType,
                    VType = cur.VType,
                    AttnOutType = cur.AttnOutType,
                    FfnGateType = src.FfnGateExpsType,
                    FfnUpType = src.FfnUpExpsType,
                    FfnDownType = src.FfnDownExpsType
                };

                usedExpertBytes += layerBytes;
                gpuCount++;
            }
            catch
            {
                _gpu.FreeDevice(dGateExps);
                _gpu.FreeDevice(dUpExps);
                _gpu.FreeDevice(dDownExps);
                _gpu.FreeDevice(dGateExpsBias);
                _gpu.FreeDevice(dUpExpsBias);
                _gpu.FreeDevice(dDownExpsBias);
                cpuCount++;
            }
        }

        GpuMoeLayerCount = gpuCount;
        CpuMoeLayerCount = cpuCount;
        GlacierDiagnostics.LogInformation(
            $"[CUDA MoE] Placed {gpuCount}/{totalMoeLayers} MoE expert layers in VRAM ({usedExpertBytes / (1024 * 1024)} MB; {cpuCount} CPU-SIMD tiered layers, reserved={reservedVramBytes / (1024 * 1024)} MB).");
    }

    private void LaunchGemvMxfp4SwigluOai(
        IntPtr dDst,
        IntPtr dX,
        IntPtr dWGate,
        IntPtr dWUp,
        IntPtr dBiasGate,
        IntPtr dBiasUp,
        int kCols,
        int mRows,
        float alpha = 1.702f,
        float limit = 7.0f,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridSize = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        void** pArgs = stackalloc void*[10];
        pArgs[0] = &dDst;
        pArgs[1] = &dX;
        pArgs[2] = &dWGate;
        pArgs[3] = &dWUp;
        pArgs[4] = &dBiasGate;
        pArgs[5] = &dBiasUp;
        pArgs[6] = &kCols;
        pArgs[7] = &mRows;
        pArgs[8] = &alpha;
        pArgs[9] = &limit;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvMXFP4SwigluOai,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_mxfp4_swiglu_oai)");
    }

    private void LaunchGemvMxfp4WeightedAdd(
        IntPtr dResidual,
        IntPtr dX,
        IntPtr dW,
        IntPtr dBias,
        int kCols,
        int mRows,
        float weight,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridSize = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dResidual;
        pArgs[1] = &dX;
        pArgs[2] = &dW;
        pArgs[3] = &dBias;
        pArgs[4] = &kCols;
        pArgs[5] = &mRows;
        pArgs[6] = &weight;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvMXFP4WeightedAdd,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_mxfp4_weighted_add)");
    }

    private void LaunchSwigluOai(IntPtr dGate, IntPtr dUp, IntPtr dDst, int size, float alpha = 1.702f, float limit = 7.0f, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = (uint)((size + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dGate;
        pArgs[1] = &dUp;
        pArgs[2] = &dDst;
        pArgs[3] = &size;
        pArgs[4] = &alpha;
        pArgs[5] = &limit;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnSwigluOai,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(swiglu_oai)");
    }

    private void LaunchMoeGatherRows(IntPtr dSrc, IntPtr dDst, IntPtr dRowIndices, int dim, int count, IntPtr hStream = default)
    {
        int total = count * dim;
        uint blockSize = 256;
        uint gridSize = (uint)((total + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dRowIndices;
        pArgs[3] = &dim;
        pArgs[4] = &count;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnMoeGatherRows,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(moe_gather_rows)");
    }

    private void LaunchMoeScatterAddRows(IntPtr dSrc, IntPtr dDst, IntPtr dRowIndices, IntPtr dRowWeights, int dim, int count, IntPtr hStream = default)
    {
        int total = count * dim;
        uint blockSize = 256;
        uint gridSize = (uint)((total + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dRowIndices;
        pArgs[3] = &dRowWeights;
        pArgs[4] = &dim;
        pArgs[5] = &count;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnMoeScatterAddRows,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(moe_scatter_add_rows)");
    }

    private void LaunchMoeFfnSingle(int modelLayer, GpuLayerWeights lw, IntPtr stream = default)
    {
        int expertCount = _weights.ExpertCount;
        int topK = _weights.ExpertUsedCount;
        int expFfnDim = _weights.ExpertFeedForwardLength;
        float resScale = _useResidualScale ? _weights.ResidualScale : 1.0f;

        int* selectedIndices = stackalloc int[topK];
        float* selectedWeights = stackalloc float[topK];

        if (lw.MoeOnGpu)
        {
            bool canFusedQ4KSwiglu = !_isGptOss
                && lw.FfnGateType == GgufType.Q4_K
                && lw.FfnUpType == GgufType.Q4_K
                && lw.FfnGateExpsBias == IntPtr.Zero
                && lw.FfnUpExpsBias == IntPtr.Zero
                && CanUseQ8Gemv(GgufType.Q4_K, _dim);

            LaunchAttnOrFfnNorm(lw.FfnNormWeight, canFusedQ4KSwiglu, stream);

            // Compute router logits on GPU and copy tiny [expertCount] vector to pinned host
            LaunchGemv(GgufType.F32, _dRouterLogits, _dNormX, lw.FfnGateInpWeight, _dim, expertCount, lw.FfnGateInpBias, IntPtr.Zero, stream);
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogits, _dRouterLogits, (nuint)(expertCount * sizeof(float)), stream), "MemcpyDtoHAsync(routerLogits)");
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "StreamSynchronize(routerLogits)");

            QuantKernels.SoftmaxTopK((float*)_hRouterLogits, expertCount, topK, selectedIndices, selectedWeights, _weights.NormTopK);

            if (canFusedQ4KSwiglu)
            {
                // Pass 1: reuse the single cached Q8_1 normX across all topK experts' fused Gate+Up+SwiGLU!
                for (int k = 0; k < topK; k++)
                {
                    int e = selectedIndices[k];
                    IntPtr dGateE = lw.FfnGateExpsWeight + (nint)(e * lw.GateExpertSliceBytes);
                    IntPtr dUpE = lw.FfnUpExpsWeight + (nint)(e * lw.UpExpertSliceBytes);
                    IntPtr dActK = _dMoeActs + (nint)((long)k * expFfnDim * sizeof(float));
                    LaunchSwigluFusedQ8(dActK, dGateE, dUpE, _dim, expFfnDim, stream);
                }

                // Pass 2: Down projection + weighted residual accumulate into _dX
                for (int k = 0; k < topK; k++)
                {
                    int e = selectedIndices[k];
                    float w = selectedWeights[k] * resScale;
                    IntPtr dActK = _dMoeActs + (nint)((long)k * expFfnDim * sizeof(float));
                    IntPtr dDownE = lw.FfnDownExpsWeight + (nint)(e * lw.DownExpertSliceBytes);
                    IntPtr dDownBiasE = lw.FfnDownExpsBias != IntPtr.Zero
                        ? lw.FfnDownExpsBias + (nint)((long)e * _dim * sizeof(float))
                        : IntPtr.Zero;
                    LaunchLinearSingle(lw.FfnDownType, _dFfnOut, dActK, dDownE, expFfnDim, _dim, dDownBiasE, IntPtr.Zero, stream);
                    LaunchVecAddWeighted(_dX, _dFfnOut, w, _dim, stream);
                }
            }
            else if (_isGptOss && lw.FfnGateType == GgufType.MXFP4 && lw.FfnUpType == GgufType.MXFP4)
            {
                bool fusedDownMxfp4 = lw.FfnDownType == GgufType.MXFP4;
                for (int k = 0; k < topK; k++)
                {
                    int e = selectedIndices[k];
                    float w = selectedWeights[k] * resScale;
                    IntPtr dGateE = lw.FfnGateExpsWeight + (nint)(e * lw.GateExpertSliceBytes);
                    IntPtr dUpE = lw.FfnUpExpsWeight + (nint)(e * lw.UpExpertSliceBytes);
                    IntPtr dDownE = lw.FfnDownExpsWeight + (nint)(e * lw.DownExpertSliceBytes);
                    IntPtr dGateBiasE = lw.FfnGateExpsBias != IntPtr.Zero
                        ? lw.FfnGateExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                        : IntPtr.Zero;
                    IntPtr dUpBiasE = lw.FfnUpExpsBias != IntPtr.Zero
                        ? lw.FfnUpExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                        : IntPtr.Zero;
                    IntPtr dDownBiasE = lw.FfnDownExpsBias != IntPtr.Zero
                        ? lw.FfnDownExpsBias + (nint)((long)e * _dim * sizeof(float))
                        : IntPtr.Zero;

                    LaunchGemvMxfp4SwigluOai(_dFfnAct, _dNormX, dGateE, dUpE, dGateBiasE, dUpBiasE, _dim, expFfnDim, hStream: stream);
                    if (fusedDownMxfp4)
                    {
                        LaunchGemvMxfp4WeightedAdd(_dX, _dFfnAct, dDownE, dDownBiasE, expFfnDim, _dim, w, stream);
                    }
                    else
                    {
                        LaunchLinearSingle(lw.FfnDownType, _dFfnOut, _dFfnAct, dDownE, expFfnDim, _dim, dDownBiasE, IntPtr.Zero, stream);
                        LaunchVecAddWeighted(_dX, _dFfnOut, w, _dim, stream);
                    }
                }
            }
            else
            {
                for (int k = 0; k < topK; k++)
                {
                    int e = selectedIndices[k];
                    float w = selectedWeights[k] * resScale;
                    IntPtr dGateE = lw.FfnGateExpsWeight + (nint)(e * lw.GateExpertSliceBytes);
                    IntPtr dUpE = lw.FfnUpExpsWeight + (nint)(e * lw.UpExpertSliceBytes);
                    IntPtr dDownE = lw.FfnDownExpsWeight + (nint)(e * lw.DownExpertSliceBytes);
                    IntPtr dGateBiasE = lw.FfnGateExpsBias != IntPtr.Zero
                        ? lw.FfnGateExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                        : IntPtr.Zero;
                    IntPtr dUpBiasE = lw.FfnUpExpsBias != IntPtr.Zero
                        ? lw.FfnUpExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                        : IntPtr.Zero;
                    IntPtr dDownBiasE = lw.FfnDownExpsBias != IntPtr.Zero
                        ? lw.FfnDownExpsBias + (nint)((long)e * _dim * sizeof(float))
                        : IntPtr.Zero;

                    CuDriver.Check(CuDriver.EventRecord(_eventNormDone, stream), "EventRecord(moeNorm)");
                    CuDriver.Check(CuDriver.StreamWaitEvent(_streamK, _eventNormDone, 0), "StreamWaitEvent(moeUp)");

                    LaunchGemv(lw.FfnGateType, _dGate, _dNormX, dGateE, _dim, expFfnDim, dGateBiasE, IntPtr.Zero, stream);
                    LaunchGemv(lw.FfnUpType, _dUp, _dNormX, dUpE, _dim, expFfnDim, dUpBiasE, IntPtr.Zero, _streamK);

                    CuDriver.Check(CuDriver.EventRecord(_eventKDone, _streamK), "EventRecord(moeUpDone)");
                    CuDriver.Check(CuDriver.StreamWaitEvent(stream, _eventKDone, 0), "StreamWaitEvent(moeUpDone)");

                    if (_isGptOss)
                        LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);
                    else
                        LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);

                    LaunchLinearSingle(lw.FfnDownType, _dFfnOut, _dFfnAct, dDownE, expFfnDim, _dim, dDownBiasE, IntPtr.Zero, stream);
                    LaunchVecAddWeighted(_dX, _dFfnOut, w, _dim, stream);
                }
            }
        }
        else
        {
            // Tiered CPU-SIMD expert execution (copies only dim*4 bytes to pinned host RAM!)
            LaunchRmsNorm(_dX, lw.FfnNormWeight, _dNormX, _dim, _weights.RmsNormEps, hStream: stream);
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hMoeNormX, _dNormX, (nuint)(_dim * sizeof(float)), stream), "MemcpyDtoHAsync(moeNormX)");
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "StreamSynchronize(moeNormX)");

            float* hNormX = (float*)_hMoeNormX;
            float* hOut = (float*)_hMoeOut;
            var hostLayer = _weights.Layers[modelLayer];

            QuantKernels.RouterTopK(
                hNormX,
                hostLayer.FfnGateInpWeight,
                hostLayer.FfnGateInpBias,
                _dim,
                expertCount,
                topK,
                selectedIndices,
                selectedWeights,
                _weights.NormTopK);

            float* scaledWeights = stackalloc float[topK];
            for (int k = 0; k < topK; k++)
                scaledWeights[k] = selectedWeights[k] * resScale;

            QuantKernels.ExecuteMoeExpertsCpuSingle(
                hostLayer.FfnGateExpsType, hostLayer.FfnGateExpsWeight, hostLayer.FfnGateExpsBias,
                hostLayer.FfnUpExpsType, hostLayer.FfnUpExpsWeight, hostLayer.FfnUpExpsBias,
                hostLayer.FfnDownExpsType, hostLayer.FfnDownExpsWeight, hostLayer.FfnDownExpsBias,
                hNormX, _cpuMoeNormXSums, hOut,
                selectedIndices, scaledWeights,
                topK, _dim, expFfnDim, _isGptOss);

            CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dFfnOut, _hMoeOut, (nuint)(_dim * sizeof(float)), stream), "MemcpyHtoDAsync(moeOut)");
            LaunchVecAdd(_dX, _dFfnOut, _dim, stream);
        }

        // Optional shared expert (runs directly on GPU if present)
        if (lw.FfnGateShexpWeight != IntPtr.Zero)
        {
            int shexpDim = lw.SharedExpertFfnDim;
            LaunchLinearSingle(lw.FfnGateShexpType, _dGate, _dNormX, lw.FfnGateShexpWeight, _dim, shexpDim, IntPtr.Zero, IntPtr.Zero, stream);
            LaunchLinearSingle(lw.FfnUpShexpType, _dUp, _dNormX, lw.FfnUpShexpWeight, _dim, shexpDim, IntPtr.Zero, IntPtr.Zero, stream);
            LaunchSwiglu(_dGate, _dUp, _dFfnAct, shexpDim, hStream: stream);
            LaunchLinearSingle(lw.FfnDownShexpType, _dFfnOut, _dFfnAct, lw.FfnDownShexpWeight, shexpDim, _dim, IntPtr.Zero, IntPtr.Zero, stream);

            float shexpScale = resScale;
            if (lw.FfnGateInpShexpWeight != IntPtr.Zero)
            {
                LaunchGemv(GgufType.F32, _dRouterLogits, _dNormX, lw.FfnGateInpShexpWeight, _dim, 1, IntPtr.Zero, IntPtr.Zero, stream);
                CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogits, _dRouterLogits, sizeof(float), stream), "MemcpyDtoHAsync(shexpGate)");
                CuDriver.Check(CuDriver.StreamSynchronize(stream), "StreamSynchronize(shexpGate)");
                float gateVal = *(float*)_hRouterLogits;
                shexpScale *= 1.0f / (1.0f + MathF.Exp(-gateVal));
            }
            LaunchVecAddWeighted(_dX, _dFfnOut, shexpScale, _dim, stream);
        }
    }

    private void LaunchMoeFfnBatch(int modelLayer, GpuLayerWeights lw, int batchSize)
    {
        int expertCount = _weights.ExpertCount;
        int topK = _weights.ExpertUsedCount;
        int expFfnDim = _weights.ExpertFeedForwardLength;
        float resScale = _useResidualScale ? _weights.ResidualScale : 1.0f;

        LaunchRmsNormBatch(_dXBatch, lw.FfnNormWeight, _dNormXBatch, _dim, _weights.RmsNormEps, batchSize);

        int[] batchIndices = _moeBatchIndices!;
        float[] batchWeights = _moeBatchWeights!;
        int[] sortedSlots = _moeSortedSlots!;
        int totalSlots = batchSize * topK;

        if (lw.MoeOnGpu)
        {
            // Router GEMM on GPU -> copy [batchSize * expertCount] floats to pinned host
            LaunchGemmBatch(GgufType.F32, _dRouterLogitsBatch, _dNormXBatch, lw.FfnGateInpWeight, _dim, expertCount, batchSize, lw.FfnGateInpBias);
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogitsBatch, _dRouterLogitsBatch, (nuint)((long)batchSize * expertCount * sizeof(float)), IntPtr.Zero), "MemcpyDtoHAsync(routerLogitsBatch)");
            CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "StreamSynchronize(routerLogitsBatch)");

            float* pRouterBatch = (float*)_hRouterLogitsBatch;
            fixed (int* pIdx = batchIndices)
            fixed (float* pW = batchWeights)
            {
                for (int t = 0; t < batchSize; t++)
                {
                    QuantKernels.SoftmaxTopK(
                        pRouterBatch + (long)t * expertCount,
                        expertCount,
                        topK,
                        pIdx + t * topK,
                        pW + t * topK,
                        _weights.NormTopK);
                }
            }

            SortMoESlotsByExpert(batchIndices, sortedSlots, totalSlots);

            int[] groupTok = _moeGroupTokenIds!;
            float[] groupW = _moeGroupWeights!;

            int gStart = 0;
            while (gStart < totalSlots)
            {
                int e = batchIndices[sortedSlots[gStart]];
                int gEnd = gStart + 1;
                while (gEnd < totalSlots && batchIndices[sortedSlots[gEnd]] == e)
                    gEnd++;

                int groupCount = gEnd - gStart;
                IntPtr dGateE = lw.FfnGateExpsWeight + (nint)(e * lw.GateExpertSliceBytes);
                IntPtr dUpE = lw.FfnUpExpsWeight + (nint)(e * lw.UpExpertSliceBytes);
                IntPtr dDownE = lw.FfnDownExpsWeight + (nint)(e * lw.DownExpertSliceBytes);
                IntPtr dGateBiasE = lw.FfnGateExpsBias != IntPtr.Zero
                    ? lw.FfnGateExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                    : IntPtr.Zero;
                IntPtr dUpBiasE = lw.FfnUpExpsBias != IntPtr.Zero
                    ? lw.FfnUpExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                    : IntPtr.Zero;
                IntPtr dDownBiasE = lw.FfnDownExpsBias != IntPtr.Zero
                    ? lw.FfnDownExpsBias + (nint)((long)e * _dim * sizeof(float))
                    : IntPtr.Zero;

                if (groupCount == 1)
                {
                    int slot = sortedSlots[gStart];
                    int tok = slot / topK;
                    float w = batchWeights[slot] * resScale;
                    IntPtr dNormT = _dNormXBatch + (nint)((long)tok * _dim * sizeof(float));
                    IntPtr dXT = _dXBatch + (nint)((long)tok * _dim * sizeof(float));

                    LaunchLinearSingle(lw.FfnGateType, _dGate, dNormT, dGateE, _dim, expFfnDim, dGateBiasE);
                    LaunchLinearSingle(lw.FfnUpType, _dUp, dNormT, dUpE, _dim, expFfnDim, dUpBiasE);
                    if (_isGptOss)
                        LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim);
                    else
                        LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim);
                    LaunchLinearSingle(lw.FfnDownType, _dFfnOut, _dFfnAct, dDownE, expFfnDim, _dim, dDownBiasE);
                    LaunchVecAddWeighted(dXT, _dFfnOut, w, _dim);
                }
                else
                {
                    for (int j = 0; j < groupCount; j++)
                    {
                        int slot = sortedSlots[gStart + j];
                        groupTok[j] = slot / topK;
                        groupW[j] = batchWeights[slot] * resScale;
                    }

                    fixed (int* pTok = groupTok)
                    fixed (float* pGW = groupW)
                    {
                        _gpu.CopyToDevice(_dMoeRowIndices, (IntPtr)pTok, (nuint)(groupCount * sizeof(int)));
                        _gpu.CopyToDevice(_dMoeRowWeights, (IntPtr)pGW, (nuint)(groupCount * sizeof(float)));
                    }

                    LaunchMoeGatherRows(_dNormXBatch, _dMoeGatherX, _dMoeRowIndices, _dim, groupCount);
                    LaunchGemmBatch(lw.FfnGateType, _dGateBatch, _dMoeGatherX, dGateE, _dim, expFfnDim, groupCount, dGateBiasE);
                    LaunchGemmBatch(lw.FfnUpType, _dUpBatch, _dMoeGatherX, dUpE, _dim, expFfnDim, groupCount, dUpBiasE);
                    if (_isGptOss)
                        LaunchSwigluOai(_dGateBatch, _dUpBatch, _dFfnActBatch, groupCount * expFfnDim);
                    else
                        LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, groupCount * expFfnDim);
                    LaunchGemmBatch(lw.FfnDownType, _dMoeGatherOut, _dFfnActBatch, dDownE, expFfnDim, _dim, groupCount, dDownBiasE);
                    LaunchMoeScatterAddRows(_dMoeGatherOut, _dXBatch, _dMoeRowIndices, _dMoeRowWeights, _dim, groupCount);
                }

                gStart = gEnd;
            }
        }
        else
        {
            // Tiered CPU-SIMD batched MoE prefill (grouped MatMulBatch across all tokens!)
            nuint batchBytes = (nuint)((long)batchSize * _dim * sizeof(float));
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hMoeNormXBatch, _dNormXBatch, batchBytes, IntPtr.Zero), "MemcpyDtoHAsync(moeNormXBatch)");
            CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "StreamSynchronize(moeNormXBatch)");

            float* hNormBatch = (float*)_hMoeNormXBatch;
            float* hOutBatch = (float*)_hMoeOutBatch;
            new Span<float>(hOutBatch, batchSize * _dim).Clear();

            var hostLayer = _weights.Layers[modelLayer];
            int normChunks = Math.Max(1, (_dim + 31) / 32);
            int expFfnChunks = Math.Max(1, (expFfnDim + 31) / 32);

            fixed (int* pIdx = batchIndices)
            fixed (float* pW = batchWeights)
            {
                for (int t = 0; t < batchSize; t++)
                {
                    QuantKernels.RouterTopK(
                        hNormBatch + (long)t * _dim,
                        hostLayer.FfnGateInpWeight,
                        hostLayer.FfnGateInpBias,
                        _dim,
                        expertCount,
                        topK,
                        pIdx + t * topK,
                        pW + t * topK,
                        _weights.NormTopK);
                }
            }

            SortMoESlotsByExpert(batchIndices, sortedSlots, totalSlots);

            long gateSlice = (long)expFfnDim * GgufTypes.GetRowBytes(hostLayer.FfnGateExpsType, _dim);
            long upSlice = (long)expFfnDim * GgufTypes.GetRowBytes(hostLayer.FfnUpExpsType, _dim);
            long downSlice = (long)_dim * GgufTypes.GetRowBytes(hostLayer.FfnDownExpsType, expFfnDim);

            int gStart = 0;
            while (gStart < totalSlots)
            {
                int e = batchIndices[sortedSlots[gStart]];
                int gEnd = gStart + 1;
                while (gEnd < totalSlots && batchIndices[sortedSlots[gEnd]] == e)
                    gEnd++;

                int groupCount = gEnd - gStart;
                for (int j = 0; j < groupCount; j++)
                {
                    int tok = sortedSlots[gStart + j] / topK;
                    float* srcRow = hNormBatch + (long)tok * _dim;
                    float* dstRow = _cpuMoeBatchX + (long)j * _dim;
                    Buffer.MemoryCopy(srcRow, dstRow, (ulong)_dim * sizeof(float), (ulong)_dim * sizeof(float));
                    QuantKernels.ComputeBlockSums32(dstRow, _cpuMoeBatchXSums + (long)j * normChunks, _dim);
                }

                QuantKernels.MatMulBatch(hostLayer.FfnGateExpsType, hostLayer.FfnGateExpsWeight + e * gateSlice, _cpuMoeBatchX, _cpuMoeBatchGate, _dim, expFfnDim, groupCount, _cpuMoeBatchXSums);
                QuantKernels.MatMulBatch(hostLayer.FfnUpExpsType, hostLayer.FfnUpExpsWeight + e * upSlice, _cpuMoeBatchX, _cpuMoeBatchUp, _dim, expFfnDim, groupCount, _cpuMoeBatchXSums);

                for (int j = 0; j < groupCount; j++)
                {
                    float* g = _cpuMoeBatchGate + (long)j * expFfnDim;
                    float* u = _cpuMoeBatchUp + (long)j * expFfnDim;
                    if (hostLayer.FfnGateExpsBias != null) AddBiasHost(g, hostLayer.FfnGateExpsBias + (long)e * expFfnDim, expFfnDim);
                    if (hostLayer.FfnUpExpsBias != null) AddBiasHost(u, hostLayer.FfnUpExpsBias + (long)e * expFfnDim, expFfnDim);
                    float* act = _cpuMoeBatchAct + (long)j * expFfnDim;
                    if (_isGptOss)
                        QuantKernels.SwiGLUOai(g, u, act, expFfnDim);
                    else
                        QuantKernels.SwiGLU(g, u, act, expFfnDim);
                    QuantKernels.ComputeBlockSums32(act, _cpuMoeBatchActSums + (long)j * expFfnChunks, expFfnDim);
                }

                QuantKernels.MatMulBatch(hostLayer.FfnDownExpsType, hostLayer.FfnDownExpsWeight + e * downSlice, _cpuMoeBatchAct, _cpuMoeBatchOut, expFfnDim, _dim, groupCount, _cpuMoeBatchActSums);

                for (int j = 0; j < groupCount; j++)
                {
                    int slot = sortedSlots[gStart + j];
                    int tok = slot / topK;
                    float w = batchWeights[slot] * resScale;
                    float* eOut = _cpuMoeBatchOut + (long)j * _dim;
                    if (hostLayer.FfnDownExpsBias != null) AddBiasHost(eOut, hostLayer.FfnDownExpsBias + (long)e * _dim, _dim);
                    QuantKernels.VecAddWeighted(eOut, hOutBatch + (long)tok * _dim, w, _dim);
                }

                gStart = gEnd;
            }

            CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dFfnOutBatch, _hMoeOutBatch, batchBytes, IntPtr.Zero), "MemcpyHtoDAsync(moeOutBatch)");
            LaunchVecAddBatch(_dXBatch, _dFfnOutBatch, batchSize * _dim);
        }

        // Optional shared expert (batched on GPU if present)
        if (lw.FfnGateShexpWeight != IntPtr.Zero)
        {
            int shexpDim = lw.SharedExpertFfnDim;
            LaunchGemmBatch(lw.FfnGateShexpType, _dGateBatch, _dNormXBatch, lw.FfnGateShexpWeight, _dim, shexpDim, batchSize);
            LaunchGemmBatch(lw.FfnUpShexpType, _dUpBatch, _dNormXBatch, lw.FfnUpShexpWeight, _dim, shexpDim, batchSize);
            LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, batchSize * shexpDim);
            LaunchGemmBatch(lw.FfnDownShexpType, _dFfnOutBatch, _dFfnActBatch, lw.FfnDownShexpWeight, shexpDim, _dim, batchSize);

            if (lw.FfnGateInpShexpWeight != IntPtr.Zero)
            {
                LaunchGemmBatch(GgufType.F32, _dRouterLogitsBatch, _dNormXBatch, lw.FfnGateInpShexpWeight, _dim, 1, batchSize);
                CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogitsBatch, _dRouterLogitsBatch, (nuint)(batchSize * sizeof(float)), IntPtr.Zero), "MemcpyDtoHAsync(shexpGateBatch)");
                CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "StreamSynchronize(shexpGateBatch)");
                float* pGate = (float*)_hRouterLogitsBatch;
                for (int t = 0; t < batchSize; t++)
                {
                    float g = 1.0f / (1.0f + MathF.Exp(-pGate[t]));
                    IntPtr dXT = _dXBatch + (nint)((long)t * _dim * sizeof(float));
                    IntPtr dOutT = _dFfnOutBatch + (nint)((long)t * _dim * sizeof(float));
                    LaunchVecAddWeighted(dXT, dOutT, g * resScale, _dim);
                }
            }
            else if (_useResidualScale)
            {
                LaunchVecAddWeighted(_dXBatch, _dFfnOutBatch, resScale, batchSize * _dim);
            }
            else
            {
                LaunchVecAddBatch(_dXBatch, _dFfnOutBatch, batchSize * _dim);
            }
        }
    }

    private static void SortMoESlotsByExpert(int[] batchIndices, int[] sortedSlots, int totalSlots)
    {
        for (int i = 0; i < totalSlots; i++)
            sortedSlots[i] = i;

        for (int i = 1; i < totalSlots; i++)
        {
            int keySlot = sortedSlots[i];
            int keyExp = batchIndices[keySlot];
            int j = i - 1;
            while (j >= 0)
            {
                int prevSlot = sortedSlots[j];
                int prevExp = batchIndices[prevSlot];
                if (prevExp < keyExp || (prevExp == keyExp && prevSlot <= keySlot))
                    break;
                sortedSlots[j + 1] = prevSlot;
                j--;
            }
            sortedSlots[j + 1] = keySlot;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddBiasHost(float* dst, float* bias, int size)
    {
        for (int i = 0; i < size; i++)
            dst[i] += bias[i];
    }
}
