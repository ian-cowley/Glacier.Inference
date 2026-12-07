namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Scheduling;

public sealed unsafe partial class Qwen35VulkanModel
{
    private const ulong TieredSegmentMaxBytes = 256UL * 1024 * 1024;
    private const int TieredMaxStagingSlots = 32;

    private sealed class TieredSlotKernelSets
    {
        public IntPtr GuSwigluQ8Set;
        public IntPtr GateQ8Set;
        public IntPtr UpQ8Set;
        public IntPtr DownQ8Set;
        public IntPtr GateF32Set;
        public IntPtr UpF32Set;
        public IntPtr DownF32Set;
        public IntPtr SwiQ8Set;
        public IntPtr SwiF32Set;
        public IntPtr ActQ8Set;
    }

    private sealed class TieredCpuWorkerScratch
    {
        public readonly float[] Gate;
        public readonly float[] Up;
        public readonly float[] Act;
        public readonly float[] ActSums;
        public readonly float[] Down;
        public readonly float[] Accum;

        public TieredCpuWorkerScratch(int dim, int expertFfnDim)
        {
            Gate = new float[expertFfnDim];
            Up = new float[expertFfnDim];
            Act = new float[expertFfnDim];
            ActSums = new float[Math.Max(1, (expertFfnDim + 31) / 32)];
            Down = new float[dim];
            Accum = new float[dim];
        }
    }

    private readonly struct TieredBatchCpuItem
    {
        public readonly int TokenIndex;
        public readonly int TopKSlot;
        public readonly int ExpertIndex;

        public TieredBatchCpuItem(int tokenIndex, int topKSlot, int expertIndex)
        {
            TokenIndex = tokenIndex;
            TopKSlot = topKSlot;
            ExpertIndex = expertIndex;
        }
    }

    private readonly struct TieredSingleGpuItem
    {
        public readonly int ExpertIndex;
        public readonly int SlotIndex;
        public readonly float Weight;

        public TieredSingleGpuItem(int expertIndex, int slotIndex, float weight)
        {
            ExpertIndex = expertIndex;
            SlotIndex = slotIndex;
            Weight = weight;
        }
    }

    private readonly struct TieredSingleCpuItem
    {
        public readonly int ExpertIndex;
        public readonly float Weight;

        public TieredSingleCpuItem(int expertIndex, float weight)
        {
            ExpertIndex = expertIndex;
            Weight = weight;
        }
    }

    // ---- Tiered MoE slot cache + co-scheduling state ----
    private readonly ulong _explicitVramReserveBytes;
    private GpuResidentSlotManager? _tieredSlotManager;
    private ExpertRoutingProfile? _routingProfile;
    private BandwidthCoScheduler? _coScheduler;
    private TieredMoEMissSplitter? _missSplitter;
    private VulkanCompute.GBuf[]? _expertSegments;
    private VulkanCompute.GBuf? _tieredStagingBuf;
    private VulkanCompute.GBuf? _slotGateTmp, _slotUpTmp, _slotActTmp, _slotActQ8Q, _slotActQ8D, _slotDownTmp;
    private IntPtr _slotSwiQ8Set, _slotSwiF32Set, _slotActQuantSet;
    private IntPtr _tieredCmdBuf, _tieredFence;
    private Dictionary<(int SlotIdx, uint TypeKey), TieredSlotKernelSets>? _slotDescCache;
    private ulong _slotStride, _slotUpOff, _slotDownOff, _slotGateMaxBytes, _slotUpMaxBytes, _slotDownMaxBytes, _slotAlign;
    private int _slotsPerSegment, _stagingSlotCap, _moeLayerCount;
    private long _gpuExpertHitCount, _gpuExpertTransferCount, _cpuExpertOverflowCount;

    // Reusable host staging / execution scratch
    private TieredCpuWorkerScratch[]? _cpuWorkers;
    private float[]? _tieredCpuCombinedOut, _tieredSingleWeightsOut;
    private int[]? _tieredSingleUniqueExp;
    private int[]? _tieredBatchIdxHost;
    private float[]? _tieredBatchTwHost, _tieredBatchNormHost, _tieredBatchNormSums;
    private float[]? _tieredBatchDownFallback;
    private List<TieredBatchCpuItem>? _tieredBatchCpuItems;
    private List<int>? _tieredBatchGpuTokenIdx;
    private List<List<(int TopKSlot, int SlotIndex)>>? _tieredBatchGpuPerToken;
    private bool[]? _tieredBatchSlotIsGpu;
    private IntPtr _bQuantSingleNormSet;
    private bool _tieredStagingMappedByUs, _batchMoeDownMappedByUs;

    /// <summary>Total resident expert slot capacity currently provisioned in Vulkan VRAM.</summary>
    public int HostedMoeSlotCapacity => _tieredSlotManager?.SlotCount ?? 0;

    /// <summary>Active high-water VRAM slot cap dynamically used by the eviction manager.</summary>
    public int ActiveHostedMoeSlots => _tieredSlotManager?.ActiveSlotCount ?? 0;

    /// <summary>Number of VRAM expert slots currently populated with cached routed experts.</summary>
    public int OccupiedHostedMoeSlots => _tieredSlotManager?.OccupiedSlotCount ?? 0;

    /// <summary>Cumulative routed expert slots served directly from resident VRAM cache.</summary>
    public long GpuExpertHitCount => Interlocked.Read(ref _gpuExpertHitCount);

    /// <summary>Cumulative routed expert slots promoted over PCIe and executed on GPU.</summary>
    public long GpuExpertTransferCount => Interlocked.Read(ref _gpuExpertTransferCount);

    /// <summary>Cumulative routed expert slots executed on parallel CPU SIMD overflow.</summary>
    public long CpuExpertOverflowCount => Interlocked.Read(ref _cpuExpertOverflowCount);

    /// <summary>
    /// Ratio of routed expert activations served from resident VRAM cache hits (1.0 when untiered).
    /// </summary>
    public double ExpertVramHitRate
    {
        get
        {
            if (!_tieredMoe) return 1.0;
            long hits = Interlocked.Read(ref _gpuExpertHitCount);
            long xfers = Interlocked.Read(ref _gpuExpertTransferCount);
            long cpu = Interlocked.Read(ref _cpuExpertOverflowCount);
            long total = hits + xfers + cpu;
            if (total > 0) return (double)hits / total;
            return _tieredSlotManager != null ? _tieredSlotManager.HitRatio : 0.0;
        }
    }

    private static ulong AlignUp(ulong value, ulong alignment) =>
        alignment <= 1UL ? value : ((value + alignment - 1UL) & ~(alignment - 1UL));

    private static uint PackLayerQuantKey(GgufType gateT, GgufType upT, GgufType downT) =>
        (uint)gateT | ((uint)upT << 8) | ((uint)downT << 16);

    private static void GetLayerExpertTypes(LayerWeights lw, out GgufType gateT, out GgufType upT, out GgufType downT, out bool fused)
    {
        fused = lw.FfnGateUpExpsWeight != null && lw.FfnGateExpsWeight == null;
        gateT = fused ? lw.FfnGateUpExpsType : lw.FfnGateExpsType;
        upT = fused ? lw.FfnGateUpExpsType : lw.FfnUpExpsType;
        downT = lw.FfnDownExpsType;
    }

    private ulong EstimateTrunkAndKvVramBytes()
    {
        var w = _w;
        int dim = _dim;
        int nH = w.HeadCount;
        int nKv = w.HeadCountKv;
        int kvDim = nKv * HeadDim;
        int qDim = nH * HeadDim;
        int nK = w.SsmGroupCount;
        int nV = w.SsmTimeStepRank;
        int ch = (2 * nK + nV) * StateDim;
        int inner = w.SsmInnerSize;
        ulong total = 0;

        total += (ulong)_vocab * (ulong)GgufTypes.GetRowBytes(w.EmbdType, dim);
        total += (ulong)_vocab * (ulong)GgufTypes.GetRowBytes(w.OutType, dim);
        if (w.OutNormWeight != null) total += (ulong)dim * 4UL;

        int kvElemBytes = _useFp16Kv ? 2 : 4;
        for (int l = 0; l < w.BlockCount; l++)
        {
            var lw = w.Layers[l];
            if (lw == null) continue;
            if (lw.IsGdn)
            {
                if (lw.QkvWeight != null) total += (ulong)ch * (ulong)GgufTypes.GetRowBytes(lw.QkvType, dim);
                if (lw.AttnGateWeight != null) total += (ulong)inner * (ulong)GgufTypes.GetRowBytes(lw.AttnGateType, dim);
                if (lw.SsmOutWeight != null) total += (ulong)dim * (ulong)GgufTypes.GetRowBytes(lw.SsmOutType, inner);
                total += (ulong)(ch * 3L * 4L) + (ulong)(nV * (long)StateDim * StateDim * 4L);
            }
            else
            {
                if (lw.QWeight != null) total += (ulong)(2 * qDim) * (ulong)GgufTypes.GetRowBytes(lw.QType, dim);
                if (lw.KWeight != null) total += (ulong)kvDim * (ulong)GgufTypes.GetRowBytes(lw.KType, dim);
                if (lw.VWeight != null) total += (ulong)kvDim * (ulong)GgufTypes.GetRowBytes(lw.VType, dim);
                if (lw.AttnOutWeight != null) total += (ulong)dim * (ulong)GgufTypes.GetRowBytes(lw.AttnOutType, qDim);
                total += 2UL * (ulong)_maxSeq * (ulong)kvDim * (ulong)kvElemBytes;
            }

            if (lw.IsMoe)
            {
                total += (ulong)w.ExpertCount * (ulong)dim * 4UL;
                int sF = _moeSFmax;
                if (lw.FfnGateShexpWeight != null) total += (ulong)sF * (ulong)GgufTypes.GetRowBytes(lw.FfnGateShexpType, dim);
                if (lw.FfnUpShexpWeight != null) total += (ulong)sF * (ulong)GgufTypes.GetRowBytes(lw.FfnUpShexpType, dim);
                if (lw.FfnDownShexpWeight != null) total += (ulong)dim * (ulong)GgufTypes.GetRowBytes(lw.FfnDownShexpType, sF);
            }
            else
            {
                int ffn = w.FeedForwardLength;
                if (lw.FfnGateWeight != null) total += (ulong)ffn * (ulong)GgufTypes.GetRowBytes(lw.FfnGateType, dim);
                if (lw.FfnUpWeight != null) total += (ulong)ffn * (ulong)GgufTypes.GetRowBytes(lw.FfnUpType, dim);
                if (lw.FfnDownWeight != null) total += (ulong)dim * (ulong)GgufTypes.GetRowBytes(lw.FfnDownType, ffn);
            }
        }

        // Scratch & batch working headroom (~96 MiB)
        total += 96UL * 1024UL * 1024UL;
        return total;
    }

    private void InitTieredMoeResources()
    {
        if (!_tieredMoe) return;

        int dim = _dim;
        int F = _moeF;
        int E = _moeE;
        int topK = _moeTopK;

        _missSplitter = new TieredMoEMissSplitter();
        _routingProfile = new ExpertRoutingProfile(_w.BlockCount, E);
        var hw = HardwareRuntimeProfiler.CaptureSnapshot();
        _coScheduler = HardwareRuntimeProfiler.CreateCalibratedCoScheduler(hw);

        int workerCount = Math.Clamp(Math.Max(topK, Environment.ProcessorCount), 1, 16);
        _cpuWorkers = new TieredCpuWorkerScratch[workerCount];
        for (int i = 0; i < workerCount; i++)
            _cpuWorkers[i] = new TieredCpuWorkerScratch(dim, F);

        _tieredCpuCombinedOut = new float[dim];
        _tieredSingleWeightsOut = new float[topK];
        _tieredSingleUniqueExp = new int[topK];

        // Compute aligned per-slot layout across all MoE layers
        _slotAlign = Math.Max(256UL, _ctx.MinStorageBufferOffsetAlignment);
        ulong maxG = 0, maxU = 0, maxD = 0;
        int moeLayers = 0;
        for (int l = 0; l < _w.BlockCount; l++)
        {
            var lw = _w.Layers[l];
            if (lw == null || !lw.IsMoe) continue;
            moeLayers++;
            GetLayerExpertTypes(lw, out var gT, out var uT, out var dT, out _);
            ulong gb = (ulong)((long)F * GgufTypes.GetRowBytes(gT, dim));
            ulong ub = (ulong)((long)F * GgufTypes.GetRowBytes(uT, dim));
            ulong db = (ulong)((long)dim * GgufTypes.GetRowBytes(dT, F));
            if (gb > maxG) maxG = gb;
            if (ub > maxU) maxU = ub;
            if (db > maxD) maxD = db;
        }
        _moeLayerCount = moeLayers;
        if (moeLayers == 0 || E <= 0 || F <= 0)
            return;

        _slotGateMaxBytes = maxG;
        _slotUpMaxBytes = maxU;
        _slotDownMaxBytes = maxD;
        _slotUpOff = AlignUp(maxG, _slotAlign);
        _slotDownOff = AlignUp(_slotUpOff + maxU, _slotAlign);
        _slotStride = AlignUp(_slotDownOff + maxD, _slotAlign);

        // Allocate dedicated async command buffer + fence from VulkanContext command pool
        var cbAlloc = new VulkanDriver.VkCommandBufferAllocateInfo
        {
            sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool = _ctx.CommandPoolHandle,
            level = 0,
            commandBufferCount = 1
        };
        var cbs = new IntPtr[1];
        VulkanDriver.Check(VulkanDriver.AllocateCommandBuffers(_ctx.DeviceHandle, ref cbAlloc, cbs), "vkAllocateCommandBuffers(tiered)");
        _tieredCmdBuf = cbs[0];

        var fenceInfo = new VulkanDriver.VkFenceCreateInfo { sType = VulkanDriver.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VulkanDriver.Check(VulkanDriver.CreateFence(_ctx.DeviceHandle, ref fenceInfo, IntPtr.Zero, out _tieredFence), "vkCreateFence(tiered)");

        // Determine VRAM slot capacity honoring WDDM safety reserve and optional env overrides
        int totalModelExperts = checked(moeLayers * E);
        int requestedSlots = -1;
        string? envSlots = Environment.GetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS");
        if (!string.IsNullOrWhiteSpace(envSlots) && int.TryParse(envSlots.Trim(), out int parsedSlots))
        {
            requestedSlots = Math.Clamp(parsedSlots, 0, totalModelExperts);
        }

        int slotCount;
        if (requestedSlots >= 0)
        {
            slotCount = requestedSlots;
        }
        else
        {
            ulong availableForSlots;
            string? envBudgetMb = Environment.GetEnvironmentVariable("GLACIER_VK_TIERED_SLOT_BUDGET_MB");
            if (!string.IsNullOrWhiteSpace(envBudgetMb) && ulong.TryParse(envBudgetMb.Trim(), out ulong mb))
            {
                availableForSlots = mb * 1024UL * 1024UL;
            }
            else
            {
                ulong vramTotal = _ctx.DeviceLocalVramBytes;
                ulong guardReserve = WddmVramGuard.CalculateSafetyReserveBytes(
                    vramTotal, OperatingSystem.IsWindows(), !_ctx.PreferDeviceLocalStaging);
                ulong safetyReserve = Math.Max(guardReserve, _explicitVramReserveBytes);
                ulong trunkUsed = EstimateTrunkAndKvVramBytes();
                ulong headroom = vramTotal > safetyReserve + trunkUsed ? (vramTotal - safetyReserve - trunkUsed) : 0UL;
                // Keep 15% buffer on discrete VRAM for Vulkan allocator rounding / driver overhead
                availableForSlots = (headroom * 85UL) / 100UL;
            }

            ulong maxSlotsByMem = _slotStride > 0 ? availableForSlots / _slotStride : 0UL;
            slotCount = (int)Math.Min((ulong)totalModelExperts, maxSlotsByMem);
        }

        if (slotCount <= 0)
        {
            GlacierDiagnostics.LogInformation("[Vulkan TieredMoE] 0 VRAM expert slots budgeted; using parallel CPU SIMD execution.");
            return;
        }

        // Single-expert GPU scratch buffers (fixed descriptor offsets enable 1 cached descriptor set per slot)
        _slotGateTmp = _vk.AllocDeviceOnly(Math.Max(16L, (long)F * 4L), allowArena: false);
        _slotUpTmp = _vk.AllocDeviceOnly(Math.Max(16L, (long)F * 4L), allowArena: false);
        _slotActTmp = _vk.AllocDeviceOnly(Math.Max(16L, (long)F * 4L), allowArena: false);
        _slotDownTmp = _vk.AllocDeviceOnly(Math.Max(16L, (long)dim * 4L), allowArena: false);
        if (_kQuantQ8_1 != null && _enableVkQ8Gemv && _ctx.SupportsIntegerDotProduct)
        {
            long paddedAct = Math.Max(32L, (F + 31L) & ~31L);
            _slotActQ8Q = _vk.AllocDeviceOnly(paddedAct, allowArena: false);
            _slotActQ8D = _vk.AllocDeviceOnly((paddedAct >> 5) * 8L, allowArena: false);
            _slotActQuantSet = _vk.MakeSet(_kQuantQ8_1, _slotActTmp, _slotActQ8Q, _slotActQ8D);
            if (_kSwiQ8 != null && (F & 31) == 0)
                _slotSwiQ8Set = _vk.MakeSet(_kSwiQ8, _slotGateTmp, _slotUpTmp, _slotActQ8Q, _slotActQ8D);
        }
        _slotSwiF32Set = _vk.MakeSet(_kSwi, _slotGateTmp, _slotUpTmp, _slotActTmp);

        // Allocate segmented DEVICE_LOCAL expert cache buffers (each <= 256 MiB)
        _slotsPerSegment = (int)Math.Max(1UL, TieredSegmentMaxBytes / _slotStride);
        int segCount = (slotCount + _slotsPerSegment - 1) / _slotsPerSegment;
        _expertSegments = new VulkanCompute.GBuf[segCount];
        int allocatedSlots = 0;
        for (int s = 0; s < segCount; s++)
        {
            int slotsInSeg = Math.Min(_slotsPerSegment, slotCount - allocatedSlots);
            long segBytes = checked((long)slotsInSeg * (long)_slotStride);
            try
            {
                _expertSegments[s] = _vk.AllocDeviceOnly(segBytes, allowArena: false);
                allocatedSlots += slotsInSeg;
            }
            catch
            {
                Array.Resize(ref _expertSegments, s);
                break;
            }
        }

        slotCount = allocatedSlots;
        if (slotCount <= 0)
        {
            GlacierDiagnostics.LogWarning("[Vulkan TieredMoE] Failed to allocate any VRAM slot segments; falling back to parallel CPU SIMD.");
            return;
        }

        _stagingSlotCap = Math.Min(TieredMaxStagingSlots, Math.Max(topK, Math.Min(slotCount, 16)));
        _tieredStagingBuf = _vk.Alloc(checked((long)_stagingSlotCap * (long)_slotStride), allowArena: false);
        if (_tieredStagingBuf.MappedPtr == IntPtr.Zero && _tieredStagingBuf.Mem != IntPtr.Zero)
        {
            VulkanDriver.Check(
                VulkanDriver.MapMemory(_ctx.DeviceHandle, _tieredStagingBuf.Mem, _tieredStagingBuf.Offset, _tieredStagingBuf.Size, 0u, out IntPtr pStg),
                "vkMapMemory(tiered-staging)");
            _tieredStagingBuf.MappedPtr = pStg;
            _tieredStagingMappedByUs = true;
        }
        _slotDescCache = new Dictionary<(int SlotIdx, uint TypeKey), TieredSlotKernelSets>(slotCount);
        _tieredSlotManager = new GpuResidentSlotManager(
            slotCount,
            (nuint)_slotStride,
            allocateVram: false,
            evictionPolicy: SlotEvictionPolicy.DecayedFrequency,
            routingProfile: _routingProfile);

        PrewarmTieredMoeSlots();

        double slotPoolMb = (slotCount * (double)_slotStride) / (1024.0 * 1024.0);
        GlacierDiagnostics.LogInformation(
            $"[Vulkan TieredMoE] Provisioned {slotCount}/{totalModelExperts} VRAM expert slots ({slotPoolMb:F1} MiB across {_expertSegments.Length} segment(s), stride={_slotStride} B, prewarmed={_tieredSlotManager.OccupiedSlotCount}) + CoScheduler + Parallel CPU Overflow ({workerCount}T).");
    }

    private void PrewarmTieredMoeSlots()
    {
        if (_tieredSlotManager == null || _tieredStagingBuf == null || _expertSegments == null)
            return;

        int cap = _tieredSlotManager.ActiveSlotCount;
        if (cap <= 0) return;

        int nL = _w.BlockCount;
        int E = _moeE;
        int staged = 0;
        var copyRegions = new List<(int SegIdx, VulkanDriver.VkBufferCopy Region)>(_stagingSlotCap);

        void FlushPrewarm()
        {
            if (copyRegions.Count == 0) return;
            RecordAndSubmitTieredCopies(copyRegions);
            copyRegions.Clear();
            staged = 0;
        }

        // Round-robin across MoE layers so every layer receives hot resident experts up front
        int filled = 0;
        for (int e = 0; e < E && filled < cap; e++)
        {
            for (int l = 0; l < nL && filled < cap; l++)
            {
                var lw = _w.Layers[l];
                if (lw == null || !lw.IsMoe) continue;

                _tieredSlotManager.AllocateOrEvictSlot(
                    l, e, ReadOnlySpan<int>.Empty,
                    out int slotIdx, out _, out _, out _);

                int stageIdx = staged++;
                StageExpertToHostStaging(lw, e, stageIdx, out ulong packSize);

                int segIdx = slotIdx / _slotsPerSegment;
                int localSlot = slotIdx % _slotsPerSegment;
                copyRegions.Add((segIdx, new VulkanDriver.VkBufferCopy
                {
                    srcOffset = _tieredStagingBuf.Offset + (ulong)stageIdx * _slotStride,
                    dstOffset = _expertSegments[segIdx].Offset + (ulong)localSlot * _slotStride,
                    size = packSize
                }));
                filled++;

                if (staged >= _stagingSlotCap)
                    FlushPrewarm();
            }
        }
        FlushPrewarm();
    }

    private void RecordAndSubmitTieredCopies(List<(int SegIdx, VulkanDriver.VkBufferCopy Region)> copies)
    {
        if (copies.Count == 0 || _tieredStagingBuf == null || _expertSegments == null) return;
        IntPtr cb = _tieredCmdBuf;
        IntPtr fence = _tieredFence;
        VulkanDriver.Check(VulkanDriver.ResetCommandBuffer(cb, 0), "vkResetCommandBuffer(prewarm)");
        var begin = new VulkanDriver.VkCommandBufferBeginInfo
        {
            sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            flags = VulkanDriver.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        };
        VulkanDriver.Check(VulkanDriver.BeginCommandBuffer(cb, ref begin), "vkBeginCommandBuffer(prewarm)");

        for (int i = 0; i < copies.Count; i++)
        {
            var (segIdx, region) = copies[i];
            VulkanDriver.CmdCopyBuffer(cb, _tieredStagingBuf.Buf, _expertSegments[segIdx].Buf, 1, &region);
        }

        var barrier = new VulkanDriver.VkMemoryBarrier
        {
            sType = 46,
            srcAccessMask = VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT
        };
        VulkanDriver.CmdPipelineBarrier(
            cb,
            VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
            VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &barrier, 0, IntPtr.Zero, 0, IntPtr.Zero);
        VulkanDriver.Check(VulkanDriver.EndCommandBuffer(cb), "vkEndCommandBuffer(prewarm)");

        VulkanDriver.Check(VulkanDriver.ResetFences(_ctx.DeviceHandle, 1, &fence), "vkResetFences(prewarm)");
        var submit = new VulkanDriver.VkSubmitInfo
        {
            sType = VulkanDriver.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            commandBufferCount = 1,
            pCommandBuffers = (IntPtr)(&cb)
        };
        VulkanDriver.Check(VulkanDriver.QueueSubmit(_ctx.ComputeQueueHandle, 1, ref submit, fence), "vkQueueSubmit(prewarm)");
        VulkanDriver.Check(VulkanDriver.WaitForFences(_ctx.DeviceHandle, 1, &fence, 1, ulong.MaxValue), "vkWaitForFences(prewarm)");
    }

    private void StageExpertToHostStaging(LayerWeights lw, int expertIdx, int stagingSlotIdx, out ulong packedBytes)
    {
        int dim = _dim;
        int F = _moeF;
        GetLayerExpertTypes(lw, out var gT, out var uT, out var dT, out bool fused);
        ulong gBytes = (ulong)((long)F * GgufTypes.GetRowBytes(gT, dim));
        ulong uBytes = (ulong)((long)F * GgufTypes.GetRowBytes(uT, dim));
        ulong dBytes = (ulong)((long)dim * GgufTypes.GetRowBytes(dT, F));

        byte* srcGate = fused
            ? lw.FfnGateUpExpsWeight + (long)expertIdx * (long)(gBytes + uBytes)
            : lw.FfnGateExpsWeight + (long)expertIdx * (long)gBytes;
        byte* srcUp = fused
            ? srcGate + gBytes
            : lw.FfnUpExpsWeight + (long)expertIdx * (long)uBytes;
        byte* srcDown = lw.FfnDownExpsWeight + (long)expertIdx * (long)dBytes;

        byte* dstBase = (byte*)_tieredStagingBuf!.MappedPtr + (long)stagingSlotIdx * (long)_slotStride;
        Buffer.MemoryCopy(srcGate, dstBase, gBytes, gBytes);
        Buffer.MemoryCopy(srcUp, dstBase + _slotUpOff, uBytes, uBytes);
        Buffer.MemoryCopy(srcDown, dstBase + _slotDownOff, dBytes, dBytes);
        packedBytes = _slotDownOff + dBytes;
    }

    private TieredSlotKernelSets GetOrCreateSlotKernelSets(int slotIdx, LayerWeights lw)
    {
        GetLayerExpertTypes(lw, out var gT, out var uT, out var dT, out _);
        uint key = PackLayerQuantKey(gT, uT, dT);
        var cacheKey = (slotIdx, key);
        if (_slotDescCache!.TryGetValue(cacheKey, out var cached))
            return cached;

        int segIdx = slotIdx / _slotsPerSegment;
        int localSlot = slotIdx % _slotsPerSegment;
        var seg = _expertSegments![segIdx];
        ulong slotBase = seg.Offset + (ulong)localSlot * _slotStride;

        int dim = _dim;
        int F = _moeF;
        ulong gSize = Math.Max(16UL, (ulong)((long)F * GgufTypes.GetRowBytes(gT, dim)));
        ulong uSize = Math.Max(16UL, (ulong)((long)F * GgufTypes.GetRowBytes(uT, dim)));
        ulong dSize = Math.Max(16UL, (ulong)((long)dim * GgufTypes.GetRowBytes(dT, F)));

        var gateSlice = new VulkanCompute.GBuf { Buf = seg.Buf, Mem = seg.Mem, Size = gSize, Offset = slotBase, Id = seg.Id, IsDeviceOnly = seg.IsDeviceOnly, Owner = _vk };
        var upSlice = new VulkanCompute.GBuf { Buf = seg.Buf, Mem = seg.Mem, Size = uSize, Offset = slotBase + _slotUpOff, Id = seg.Id, IsDeviceOnly = seg.IsDeviceOnly, Owner = _vk };
        var downSlice = new VulkanCompute.GBuf { Buf = seg.Buf, Mem = seg.Mem, Size = dSize, Offset = slotBase + _slotDownOff, Id = seg.Id, IsDeviceOnly = seg.IsDeviceOnly, Owner = _vk };

        int gQi = QIdx(gT), uQi = QIdx(uT), dQi = QIdx(dT);
        var entry = new TieredSlotKernelSets();

        // Fused Gate+Up+SwiGLU+Q8_1
        if (gT == uT && _enableVkQ8Gemv && _enableVkQmvR2 && _kQuantQ8_1 != null &&
            _gQ8Q != null && _gQ8D != null && _slotActQ8Q != null && _slotActQ8D != null &&
            _kMvQ8GuSwigluQ8[gQi] is { } kGuQ8 &&
            (dim & Q8GemvKAlignMask(gT)) == 0 && (F & 31) == 0 &&
            ((_kMvQ8R2[dQi] != null || _kMvQ8[dQi] != null) && (F & Q8GemvKAlignMask(dT)) == 0))
        {
            entry.GuSwigluQ8Set = _vk.MakeSet(kGuQ8, gateSlice, upSlice, _gQ8Q, _gQ8D, _slotActQ8Q, _slotActQ8D);
        }

        // Individual Gate/Up Q8_1 or F32
        var kGQ8 = _kMvQ8R2[gQi] ?? _kMvQ8[gQi];
        if (entry.GuSwigluQ8Set == IntPtr.Zero && _enableVkQ8Gemv && kGQ8 != null && _gQ8Q != null && _gQ8D != null && (dim & Q8GemvKAlignMask(gT)) == 0)
            entry.GateQ8Set = _vk.MakeSet(kGQ8, gateSlice, _gQ8Q, _gQ8D, _slotGateTmp!);
        else if (entry.GuSwigluQ8Set == IntPtr.Zero)
            entry.GateF32Set = _vk.MakeSet(_kMv[gQi], gateSlice, _gNorm, _slotGateTmp!);

        var kUQ8 = _kMvQ8R2[uQi] ?? _kMvQ8[uQi];
        if (entry.GuSwigluQ8Set == IntPtr.Zero && _enableVkQ8Gemv && kUQ8 != null && _gQ8Q != null && _gQ8D != null && (dim & Q8GemvKAlignMask(uT)) == 0)
            entry.UpQ8Set = _vk.MakeSet(kUQ8, upSlice, _gQ8Q, _gQ8D, _slotUpTmp!);
        else if (entry.GuSwigluQ8Set == IntPtr.Zero)
            entry.UpF32Set = _vk.MakeSet(_kMv[uQi], upSlice, _gNorm, _slotUpTmp!);

        // Down Q8_1 or F32
        var kDQ8 = _kMvQ8R2[dQi] ?? _kMvQ8[dQi];
        if (_enableVkQ8Gemv && kDQ8 != null && _slotActQ8Q != null && _slotActQ8D != null && (F & Q8GemvKAlignMask(dT)) == 0)
            entry.DownQ8Set = _vk.MakeSet(kDQ8, downSlice, _slotActQ8Q, _slotActQ8D, _slotDownTmp!);
        else
            entry.DownF32Set = _vk.MakeSet(_kMv[dQi], downSlice, _slotActTmp!, _slotDownTmp!);

        entry.SwiQ8Set = _slotSwiQ8Set;
        entry.SwiF32Set = _slotSwiF32Set;
        entry.ActQ8Set = _slotActQuantSet;

        _slotDescCache[cacheKey] = entry;
        return entry;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CmdEmitBarrier(IntPtr cb, uint srcStage, uint dstStage, uint srcAccess, uint dstAccess)
    {
        var b = new VulkanDriver.VkMemoryBarrier
        {
            sType = 46, // VK_STRUCTURE_TYPE_MEMORY_BARRIER
            srcAccessMask = srcAccess,
            dstAccessMask = dstAccess
        };
        VulkanDriver.CmdPipelineBarrier(cb, srcStage, dstStage, 0, 1, &b, 0, IntPtr.Zero, 0, IntPtr.Zero);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CmdDispatchKernel(IntPtr cb, VulkanCompute.Kernel k, IntPtr set, ReadOnlySpan<uint> push, uint gx, uint gy = 1)
    {
        VulkanDriver.CmdBindPipeline(cb, VulkanDriver.VK_PIPELINE_BIND_POINT_COMPUTE, k.Pipe);
        IntPtr s = set;
        VulkanDriver.CmdBindDescriptorSets(cb, VulkanDriver.VK_PIPELINE_BIND_POINT_COMPUTE, k.Layout, 0, 1, &s, 0, null);
        if (k.PushBytes > 0)
        {
            fixed (uint* p = push)
                VulkanDriver.CmdPushConstants(cb, k.Layout, VulkanDriver.VK_SHADER_STAGE_COMPUTE_BIT, 0, k.PushBytes, p);
        }
        VulkanDriver.CmdDispatch(cb, gx, gy, 1);
    }

    private void RecordSlotExpertCompute(
        IntPtr cb,
        TieredSlotKernelSets sets,
        GgufType gT, GgufType uT, GgufType dT,
        VulkanCompute.GBuf dstBuf,
        ulong dstByteOffset)
    {
        int dim = _dim;
        int F = _moeF;
        int gQi = QIdx(gT), uQi = QIdx(uT), dQi = QIdx(dT);
        bool downUsesQ8 = sets.DownQ8Set != IntPtr.Zero;

        Span<uint> p2 = stackalloc uint[2];
        Span<uint> p1 = stackalloc uint[1];

        if (sets.GuSwigluQ8Set != IntPtr.Zero && downUsesQ8)
        {
            p2[0] = (uint)dim;
            p2[1] = (uint)F;
            CmdDispatchKernel(cb, _kMvQ8GuSwigluQ8[gQi]!, sets.GuSwigluQ8Set, p2, (uint)(F >> 5));
        }
        else
        {
            if (sets.GateQ8Set != IntPtr.Zero)
            {
                var kG = _kMvQ8R2[gQi] ?? _kMvQ8[gQi]!;
                int rowDiv = _kMvQ8R2[gQi] != null ? 8 : 4;
                p2[0] = (uint)dim; p2[1] = (uint)F;
                CmdDispatchKernel(cb, kG, sets.GateQ8Set, p2, (uint)((F + rowDiv - 1) / rowDiv));
            }
            else
            {
                p2[0] = (uint)dim; p2[1] = (uint)F;
                CmdDispatchKernel(cb, _kMv[gQi], sets.GateF32Set, p2, (uint)((F + 3) / 4));
            }

            if (sets.UpQ8Set != IntPtr.Zero)
            {
                var kU = _kMvQ8R2[uQi] ?? _kMvQ8[uQi]!;
                int rowDiv = _kMvQ8R2[uQi] != null ? 8 : 4;
                p2[0] = (uint)dim; p2[1] = (uint)F;
                CmdDispatchKernel(cb, kU, sets.UpQ8Set, p2, (uint)((F + rowDiv - 1) / rowDiv));
            }
            else
            {
                p2[0] = (uint)dim; p2[1] = (uint)F;
                CmdDispatchKernel(cb, _kMv[uQi], sets.UpF32Set, p2, (uint)((F + 3) / 4));
            }

            CmdEmitBarrier(cb,
                VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT,
                VulkanDriver.VK_ACCESS_SHADER_READ_BIT);

            if (downUsesQ8 && sets.SwiQ8Set != IntPtr.Zero)
            {
                p1[0] = (uint)F;
                CmdDispatchKernel(cb, _kSwiQ8!, sets.SwiQ8Set, p1, (uint)(((F >> 5) + 31) / 32));
            }
            else
            {
                p1[0] = (uint)F;
                CmdDispatchKernel(cb, _kSwi, sets.SwiF32Set, p1, (uint)((F + 255) / 256));
                if (downUsesQ8 && sets.ActQ8Set != IntPtr.Zero)
                {
                    CmdEmitBarrier(cb,
                        VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT,
                        VulkanDriver.VK_ACCESS_SHADER_READ_BIT);
                    p2[0] = (uint)F; p2[1] = 1u;
                    CmdDispatchKernel(cb, _kQuantQ8_1!, sets.ActQ8Set, p2, (uint)(((F >> 5) + 31) / 32));
                }
            }
        }

        CmdEmitBarrier(cb,
            VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT,
            VulkanDriver.VK_ACCESS_SHADER_READ_BIT);

        if (downUsesQ8)
        {
            var kD = _kMvQ8R2[dQi] ?? _kMvQ8[dQi]!;
            int rowDiv = _kMvQ8R2[dQi] != null ? 8 : 4;
            int groups = (dim + rowDiv - 1) / rowDiv;
            p2[0] = (uint)F; p2[1] = (uint)dim;
            CmdDispatchKernel(cb, kD, sets.DownQ8Set, p2, (uint)Math.Min(groups, 32768), (uint)((groups + 32767) / 32768));
        }
        else
        {
            int groups = (dim + 3) / 4;
            p2[0] = (uint)F; p2[1] = (uint)dim;
            CmdDispatchKernel(cb, _kMv[dQi], sets.DownF32Set, p2, (uint)Math.Min(groups, 32768), (uint)((groups + 32767) / 32768));
        }

        CmdEmitBarrier(cb,
            VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
            VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT,
            VulkanDriver.VK_ACCESS_TRANSFER_READ_BIT);

        var copyRegion = new VulkanDriver.VkBufferCopy
        {
            srcOffset = _slotDownTmp!.Offset,
            dstOffset = dstByteOffset,
            size = (ulong)dim * 4UL
        };
        VulkanDriver.CmdCopyBuffer(cb, _slotDownTmp.Buf, dstBuf.Buf, 1, &copyRegion);

        CmdEmitBarrier(cb,
            VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
            VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VulkanDriver.VK_ACCESS_TRANSFER_READ_BIT | VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
            VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT | VulkanDriver.VK_ACCESS_SHADER_READ_BIT);
    }

    private void ExecuteTieredCpuMoe(int layerIdx)
    {
        var lw = _w.Layers[layerIdx];
        int dim = _dim;
        int topK = _tieredTopK;
        int expertFfnDim = _tieredExpertFfnDim;
        int numExperts = _moeE;

        int* pIdx = stackalloc int[topK];
        float* pTw = stackalloc float[topK];
        _gIdxHost!.DownloadTo(pIdx, (long)topK * sizeof(int));
        _gTw!.DownloadTo(pTw, (long)topK * sizeof(float));

        // Pure CPU parallel fallback when 0 VRAM slots are provisioned
        if (_tieredSlotManager == null || _tieredSlotManager.ActiveSlotCount <= 0 || _expertSegments == null)
        {
            ExecuteTieredCpuOnlySingleParallel(lw, pIdx, dim, topK, expertFfnDim, numExperts);
            Interlocked.Add(ref _cpuExpertOverflowCount, topK);
            return;
        }

        var idxSpan = new Span<int>(pIdx, topK);
        var twSpan = new Span<float>(pTw, topK);

        var splitter = _missSplitter!;
        var split = splitter.PlanLayerBatch(
            layerIdx,
            batchSize: 1,
            topK,
            numExperts,
            normTopK: false,
            isSpeculativeDraftBatch: false,
            routeTailSkipMinRank: -1,
            TieringExecutionPolicy.Auto,
            idxSpan,
            twSpan,
            _routingProfile,
            _tieredSlotManager,
            _coScheduler,
            _w.ExpertArena,
            maxPcieTransfers: _stagingSlotCap);

        Interlocked.Add(ref _gpuExpertHitCount, split.VramHitRoutedSlots);
        Interlocked.Add(ref _gpuExpertTransferCount, split.PcieTransferRoutedSlots);
        Interlocked.Add(ref _cpuExpertOverflowCount, split.CpuExecuteRoutedSlots);

        var planned = splitter.PlannedExperts;
        var gpuItems = stackalloc TieredSingleGpuItem[topK];
        var cpuItems = stackalloc TieredSingleCpuItem[topK];
        int gpuCount = 0, cpuCount = 0, transferCount = 0;

        for (int i = 0; i < planned.Length; i++)
        {
            ref readonly var ue = ref planned[i];
            if (ue.Disposition == ExpertExecutionDisposition.Skipped) continue;
            if ((ue.Disposition == ExpertExecutionDisposition.VramHit || ue.Disposition == ExpertExecutionDisposition.PcieTransfer) &&
                ue.VramSlotIndex >= 0)
            {
                if (ue.Disposition == ExpertExecutionDisposition.PcieTransfer)
                    transferCount++;
                gpuItems[gpuCount++] = new TieredSingleGpuItem(ue.ExpertIndex, ue.VramSlotIndex, ue.TotalWeightInBatch);
            }
            else
            {
                cpuItems[cpuCount++] = new TieredSingleCpuItem(ue.ExpertIndex, ue.TotalWeightInBatch);
            }
        }

        // 1. Record & asynchronously submit GPU PCIe transfers + VRAM slot expert compute
        long tGpuStart = 0;
        if (gpuCount > 0)
        {
            IntPtr cb = _tieredCmdBuf;
            IntPtr fence = _tieredFence;
            VulkanDriver.Check(VulkanDriver.ResetCommandBuffer(cb, 0), "vkResetCommandBuffer(tiered-1t)");
            var begin = new VulkanDriver.VkCommandBufferBeginInfo
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                flags = VulkanDriver.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
            };
            VulkanDriver.Check(VulkanDriver.BeginCommandBuffer(cb, ref begin), "vkBeginCommandBuffer(tiered-1t)");

            int stageIdx = 0;
            for (int gi = 0; gi < planned.Length; gi++)
            {
                ref readonly var ue = ref planned[gi];
                if (ue.Disposition != ExpertExecutionDisposition.PcieTransfer || ue.VramSlotIndex < 0)
                    continue;
                StageExpertToHostStaging(lw, ue.ExpertIndex, stageIdx, out ulong packSize);
                int segIdx = ue.VramSlotIndex / _slotsPerSegment;
                int localSlot = ue.VramSlotIndex % _slotsPerSegment;
                var copyReg = new VulkanDriver.VkBufferCopy
                {
                    srcOffset = _tieredStagingBuf!.Offset + (ulong)stageIdx * _slotStride,
                    dstOffset = _expertSegments[segIdx].Offset + (ulong)localSlot * _slotStride,
                    size = packSize
                };
                VulkanDriver.CmdCopyBuffer(cb, _tieredStagingBuf.Buf, _expertSegments[segIdx].Buf, 1, &copyReg);
                stageIdx++;
            }

            if (transferCount > 0)
            {
                CmdEmitBarrier(cb,
                    VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
                    VulkanDriver.VK_ACCESS_SHADER_READ_BIT);
            }

            GetLayerExpertTypes(lw, out var gT, out var uT, out var dT, out _);
            for (int gi = 0; gi < gpuCount; gi++)
            {
                var item = gpuItems[gi];
                var sets = GetOrCreateSlotKernelSets(item.SlotIndex, lw);
                ulong dstOff = _gDownOutHost!.Offset + (ulong)gi * (ulong)dim * 4UL;
                RecordSlotExpertCompute(cb, sets, gT, uT, dT, _gDownOutHost, dstOff);
            }

            VulkanDriver.Check(VulkanDriver.EndCommandBuffer(cb), "vkEndCommandBuffer(tiered-1t)");
            VulkanDriver.Check(VulkanDriver.ResetFences(_ctx.DeviceHandle, 1, &fence), "vkResetFences(tiered-1t)");
            tGpuStart = Stopwatch.GetTimestamp();
            var submit = new VulkanDriver.VkSubmitInfo
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                commandBufferCount = 1,
                pCommandBuffers = (IntPtr)(&cb)
            };
            VulkanDriver.Check(VulkanDriver.QueueSubmit(_ctx.ComputeQueueHandle, 1, ref submit, fence), "vkQueueSubmit(tiered-1t)");
        }

        // 2. Execute CPU overflow CONCURRENTLY while GPU runs transfers + GDDR6 expert compute
        if (cpuCount > 0)
        {
            long tCpuStart = Stopwatch.GetTimestamp();
            fixed (float* pNormX = _tieredNormX!, pNormXSums = _tieredNormXSums!, pCpuSum = _tieredCpuCombinedOut!)
            {
                _gNormHost!.DownloadTo(pNormX, (long)dim * sizeof(float));
                GetLayerExpertTypes(lw, out var gT, out var uT, out _, out _);
                if (gT == GgufType.Q4_K || uT == GgufType.Q4_K)
                    QuantKernels.ComputeBlockSums32(pNormX, pNormXSums, dim);

                new Span<float>(pCpuSum, dim).Clear();
                if (cpuCount == 1)
                {
                    var w0 = _cpuWorkers![0];
                    fixed (float* pG = w0.Gate, pU = w0.Up, pA = w0.Act, pAS = w0.ActSums, pD = w0.Down)
                    {
                        TieredMoEMissSplitter.ExecuteCpuSingleExpert(
                            lw, cpuItems[0].ExpertIndex, cpuItems[0].Weight,
                            pNormX, pNormXSums, pCpuSum, dim, expertFfnDim,
                            pG, pU, pA, pAS, pD);
                    }
                }
                else
                {
                    nint nPtr = (nint)pNormX, nSumsPtr = (nint)pNormXSums;
                    int[] localExp = _tieredSingleUniqueExp!;
                    float[] localW = _tieredSingleWeightsOut!;
                    // Temporarily pack items into managed arrays for Parallel.For capture without copying pointers unsafely
                    for (int ci = 0; ci < cpuCount; ci++)
                    {
                        localExp[ci] = cpuItems[ci].ExpertIndex;
                        localW[ci] = cpuItems[ci].Weight;
                    }
                    int usedWorkers = Math.Min(cpuCount, _cpuWorkers!.Length);
                    for (int wi = 0; wi < usedWorkers; wi++)
                        Array.Clear(_cpuWorkers[wi].Accum);

                    Parallel.For(0, cpuCount, new ParallelOptions { MaxDegreeOfParallelism = usedWorkers }, ci =>
                    {
                        var worker = _cpuWorkers[ci % usedWorkers];
                        fixed (float* pG = worker.Gate, pU = worker.Up, pA = worker.Act, pAS = worker.ActSums, pD = worker.Down, pAcc = worker.Accum)
                        {
                            TieredMoEMissSplitter.ExecuteCpuSingleExpert(
                                lw, localExp[ci], localW[ci],
                                (float*)nPtr, (float*)nSumsPtr, pAcc, dim, expertFfnDim,
                                pG, pU, pA, pAS, pD);
                        }
                    });

                    for (int wi = 0; wi < usedWorkers; wi++)
                    {
                        fixed (float* pAcc = _cpuWorkers[wi].Accum)
                            QuantKernels.VecAdd(pAcc, pCpuSum, dim);
                    }
                }
            }
            double cpuElapsedMs = Stopwatch.GetElapsedTime(tCpuStart).TotalMilliseconds;
            _coScheduler?.RecordCpuExecution((long)cpuCount * (long)_slotStride, cpuElapsedMs);
        }

        // 3. Synchronize GPU fence and combine outputs cleanly into gDownOut + gTw
        if (gpuCount > 0)
        {
            IntPtr fence = _tieredFence;
            VulkanDriver.Check(VulkanDriver.WaitForFences(_ctx.DeviceHandle, 1, &fence, 1, ulong.MaxValue), "vkWaitForFences(tiered-1t)");
            double gpuTotalMs = Stopwatch.GetElapsedTime(tGpuStart).TotalMilliseconds;
            if (transferCount > 0)
                _coScheduler?.RecordPcieTransfer((long)transferCount * (long)_slotStride, gpuTotalMs * ((double)transferCount / Math.Max(1, gpuCount + transferCount)));
            _coScheduler?.RecordGpuExecution((long)gpuCount * (long)_slotStride, gpuTotalMs);
        }

        int usedSlots = gpuCount + (cpuCount > 0 ? 1 : 0);
        if (cpuCount > 0)
        {
            fixed (float* pCpuSum = _tieredCpuCombinedOut!)
            {
                long cpuSlotByteOff = (long)gpuCount * dim * sizeof(float);
                if (_gDownOutHost!.MappedPtr != IntPtr.Zero)
                    Buffer.MemoryCopy(pCpuSum, (byte*)_gDownOutHost.MappedPtr + cpuSlotByteOff, (long)dim * sizeof(float), (long)dim * sizeof(float));
                else
                    _ctx.CopyToBuffer(_gDownOutHost.Mem, (IntPtr)pCpuSum, (ulong)dim * 4UL, _gDownOutHost.Offset + (ulong)cpuSlotByteOff);
            }
        }

        if (usedSlots < topK && _gDownOutHost!.MappedPtr != IntPtr.Zero)
        {
            new Span<float>((float*)_gDownOutHost.MappedPtr + (long)usedSlots * dim, (topK - usedSlots) * dim).Clear();
        }

        fixed (float* pNewTw = _tieredSingleWeightsOut!)
        {
            for (int gi = 0; gi < gpuCount; gi++) pNewTw[gi] = gpuItems[gi].Weight;
            if (cpuCount > 0) pNewTw[gpuCount] = 1.0f;
            for (int r = usedSlots; r < topK; r++) pNewTw[r] = 0.0f;
            _gTw.UploadFrom(pNewTw, (long)topK * sizeof(float));
        }
    }

    private void ExecuteTieredCpuOnlySingleParallel(LayerWeights lw, int* pIdx, int dim, int topK, int expertFfnDim, int numExperts)
    {
        fixed (float* pNormX = _tieredNormX!, pNormXSums = _tieredNormXSums!, pDownBatch = _tieredDownOutBatch!)
        {
            _gNormHost!.DownloadTo(pNormX, (long)dim * sizeof(float));
            GetLayerExpertTypes(lw, out var gT, out var uT, out _, out _);
            if (gT == GgufType.Q4_K || uT == GgufType.Q4_K)
                QuantKernels.ComputeBlockSums32(pNormX, pNormXSums, dim);

            for (int k = 0; k < topK; k++)
                _tieredTopKIdx![k] = pIdx[k];

            int usedWorkers = Math.Min(topK, _cpuWorkers!.Length);
            nint nPtr = (nint)pNormX, nSumsPtr = (nint)pNormXSums, batchPtr = (nint)pDownBatch;
            Parallel.For(0, topK, new ParallelOptions { MaxDegreeOfParallelism = usedWorkers }, k =>
            {
                float* dstK = (float*)batchPtr + (long)k * dim;
                new Span<float>(dstK, dim).Clear();
                int expIdx = _tieredTopKIdx![k];
                if ((uint)expIdx >= (uint)numExperts) return;

                var worker = _cpuWorkers[k % usedWorkers];
                fixed (float* pG = worker.Gate, pU = worker.Up, pA = worker.Act, pAS = worker.ActSums, pD = worker.Down)
                {
                    TieredMoEMissSplitter.ExecuteCpuSingleExpert(
                        lw, expIdx, weight: 1.0f,
                        (float*)nPtr, (float*)nSumsPtr, dstK,
                        dim, expertFfnDim, pG, pU, pA, pAS, pD);
                }
            });

            _gDownOutHost!.UploadFrom(pDownBatch, (long)topK * dim * sizeof(float));
        }
    }

    private void InitTieredBatchResources()
    {
        if (!_tieredMoe || _bMoeIdx == null || _bMoeTw == null || _bMoeDownOut == null)
            return;

        int maxP = _batchMax * _moeTopK;
        _tieredBatchIdxHost = new int[maxP];
        _tieredBatchTwHost = new float[maxP];
        _tieredBatchNormHost = new float[_batchMax * _dim];
        _tieredBatchNormSums = new float[_batchMax * Math.Max(1, (_dim + 31) / 32)];
        _tieredBatchSlotIsGpu = new bool[maxP];
        _tieredBatchCpuItems = new List<TieredBatchCpuItem>(maxP);
        _tieredBatchGpuTokenIdx = new List<int>(_batchMax);
        _tieredBatchGpuPerToken = new List<List<(int TopKSlot, int SlotIndex)>>(_batchMax);
        for (int t = 0; t < _batchMax; t++)
            _tieredBatchGpuPerToken.Add(new List<(int, int)>(_moeTopK));

        if (_bMoeDownOut.MappedPtr == IntPtr.Zero && _bMoeDownOut.Mem != IntPtr.Zero && !_bMoeDownOut.IsArenaBacked)
        {
            VulkanDriver.Check(
                VulkanDriver.MapMemory(_ctx.DeviceHandle, _bMoeDownOut.Mem, _bMoeDownOut.Offset, _bMoeDownOut.Size, 0u, out IntPtr pBatchDown),
                "vkMapMemory(tiered-batch-down)");
            _bMoeDownOut.MappedPtr = pBatchDown;
            _batchMoeDownMappedByUs = true;
        }
        if (_bMoeDownOut.MappedPtr == IntPtr.Zero)
            _tieredBatchDownFallback = new float[maxP * _dim];

        if (_kQuantQ8_1 != null && _gQ8Q != null && _gQ8D != null)
            _bQuantSingleNormSet = _vk.MakeSet(_kQuantQ8_1, _gNorm, _gQ8Q, _gQ8D);
    }

    private void ExecuteTieredBatchMoeLayer(int layerIdx, int b)
    {
        var lw = _w.Layers[layerIdx];
        int dim = _dim;
        int topK = _moeTopK;
        int expertFfnDim = _tieredExpertFfnDim;
        int numExperts = _moeE;
        int totalSlots = b * topK;

        var idxArr = _tieredBatchIdxHost!;
        var twArr = _tieredBatchTwHost!;
        var normArr = _tieredBatchNormHost!;
        fixed (int* pIdx = idxArr)
        fixed (float* pTw = twArr, pNormAll = normArr)
        {
            _bMoeIdx!.DownloadTo(pIdx, (long)totalSlots * sizeof(int));
            _bMoeTw!.DownloadTo(pTw, (long)totalSlots * sizeof(float));
            _bNorm!.DownloadTo(pNormAll, (long)b * dim * sizeof(float));
        }

        // Pure CPU parallel batch path if no VRAM slots are available
        if (_tieredSlotManager == null || _tieredSlotManager.ActiveSlotCount <= 0 || _expertSegments == null)
        {
            RunParallelCpuBatchSlots(lw, idxArr, normArr, b, topK, dim, expertFfnDim, numExperts, totalSlots);
            Interlocked.Add(ref _cpuExpertOverflowCount, totalSlots);
            return;
        }

        var splitter = _missSplitter!;
        var split = splitter.PlanLayerBatch(
            layerIdx,
            b,
            topK,
            numExperts,
            normTopK: false,
            isSpeculativeDraftBatch: false,
            routeTailSkipMinRank: -1,
            TieringExecutionPolicy.Auto,
            idxArr.AsSpan(0, totalSlots),
            twArr.AsSpan(0, totalSlots),
            _routingProfile,
            _tieredSlotManager,
            _coScheduler,
            _w.ExpertArena,
            maxPcieTransfers: _stagingSlotCap);

        Interlocked.Add(ref _gpuExpertHitCount, split.VramHitRoutedSlots);
        Interlocked.Add(ref _gpuExpertTransferCount, split.PcieTransferRoutedSlots);
        Interlocked.Add(ref _cpuExpertOverflowCount, split.CpuExecuteRoutedSlots);

        // Ensure promoted weights reach VRAM before GPU token dispatches
        var planned = splitter.PlannedExperts;
        var cpuItems = _tieredBatchCpuItems!;
        cpuItems.Clear();
        var gpuTokenIndices = _tieredBatchGpuTokenIdx!;
        gpuTokenIndices.Clear();

        for (int t = 0; t < b; t++)
            _tieredBatchGpuPerToken![t].Clear();

        for (int t = 0; t < b; t++)
        {
            bool anyGpuForTok = false;
            int tokBase = t * topK;
            for (int k = 0; k < topK; k++)
            {
                int slotFlat = tokBase + k;
                int expIdx = idxArr[slotFlat];
                if ((uint)expIdx >= (uint)numExperts) continue;

                // Resolve expert disposition via missSplitter's planned list
                bool found = false;
                for (int u = 0; u < planned.Length; u++)
                {
                    if (planned[u].ExpertIndex == expIdx)
                    {
                        ref readonly var ue = ref planned[u];
                        if ((ue.Disposition == ExpertExecutionDisposition.VramHit ||
                             ue.Disposition == ExpertExecutionDisposition.PcieTransfer) &&
                            ue.VramSlotIndex >= 0)
                        {
                            _tieredBatchGpuPerToken![t].Add((k, ue.VramSlotIndex));
                            anyGpuForTok = true;
                        }
                        else if (ue.Disposition != ExpertExecutionDisposition.Skipped)
                        {
                            cpuItems.Add(new TieredBatchCpuItem(t, k, expIdx));
                        }
                        found = true;
                        break;
                    }
                }
                if (!found)
                    cpuItems.Add(new TieredBatchCpuItem(t, k, expIdx));
            }
            if (anyGpuForTok)
                gpuTokenIndices.Add(t);
        }

        // 1. If there are more PCIe promotions than _stagingSlotCap, upload extra promotions first
        int totalTransfers = split.PcieTransferUniqueCount;
        bool needGpu = totalTransfers > 0 || gpuTokenIndices.Count > 0;
        long tGpuStart = 0;
        if (needGpu)
        {
            int promotedSoFar = 0;
            var batchCopies = new List<(int SegIdx, VulkanDriver.VkBufferCopy Region)>(_stagingSlotCap);
            if (totalTransfers > _stagingSlotCap)
            {
                for (int u = 0; u < planned.Length; u++)
                {
                    ref readonly var ue = ref planned[u];
                    if (ue.Disposition != ExpertExecutionDisposition.PcieTransfer || ue.VramSlotIndex < 0)
                        continue;
                    int stageIdx = batchCopies.Count;
                    StageExpertToHostStaging(lw, ue.ExpertIndex, stageIdx, out ulong packSize);
                    int segIdx = ue.VramSlotIndex / _slotsPerSegment;
                    int localSlot = ue.VramSlotIndex % _slotsPerSegment;
                    batchCopies.Add((segIdx, new VulkanDriver.VkBufferCopy
                    {
                        srcOffset = _tieredStagingBuf!.Offset + (ulong)stageIdx * _slotStride,
                        dstOffset = _expertSegments[segIdx].Offset + (ulong)localSlot * _slotStride,
                        size = packSize
                    }));
                    promotedSoFar++;
                    if (batchCopies.Count >= _stagingSlotCap && promotedSoFar < totalTransfers)
                    {
                        RecordAndSubmitTieredCopies(batchCopies);
                        batchCopies.Clear();
                    }
                }
                if (batchCopies.Count > 0 && gpuTokenIndices.Count == 0)
                {
                    RecordAndSubmitTieredCopies(batchCopies);
                    batchCopies.Clear();
                }
            }

            IntPtr cb = _tieredCmdBuf;
            IntPtr fence = _tieredFence;
            VulkanDriver.Check(VulkanDriver.ResetCommandBuffer(cb, 0), "vkResetCommandBuffer(tiered-batch)");
            var begin = new VulkanDriver.VkCommandBufferBeginInfo
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                flags = VulkanDriver.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
            };
            VulkanDriver.Check(VulkanDriver.BeginCommandBuffer(cb, ref begin), "vkBeginCommandBuffer(tiered-batch)");

            int tailCopies = 0;
            if (totalTransfers <= _stagingSlotCap && totalTransfers > 0)
            {
                int stageIdx = 0;
                for (int u = 0; u < planned.Length; u++)
                {
                    ref readonly var ue = ref planned[u];
                    if (ue.Disposition != ExpertExecutionDisposition.PcieTransfer || ue.VramSlotIndex < 0)
                        continue;
                    StageExpertToHostStaging(lw, ue.ExpertIndex, stageIdx, out ulong packSize);
                    int segIdx = ue.VramSlotIndex / _slotsPerSegment;
                    int localSlot = ue.VramSlotIndex % _slotsPerSegment;
                    var copyReg = new VulkanDriver.VkBufferCopy
                    {
                        srcOffset = _tieredStagingBuf!.Offset + (ulong)stageIdx * _slotStride,
                        dstOffset = _expertSegments[segIdx].Offset + (ulong)localSlot * _slotStride,
                        size = packSize
                    };
                    VulkanDriver.CmdCopyBuffer(cb, _tieredStagingBuf.Buf, _expertSegments[segIdx].Buf, 1, &copyReg);
                    stageIdx++;
                    tailCopies++;
                }
            }
            else if (batchCopies.Count > 0)
            {
                for (int ci = 0; ci < batchCopies.Count; ci++)
                {
                    var (segIdx, reg) = batchCopies[ci];
                    VulkanDriver.CmdCopyBuffer(cb, _tieredStagingBuf!.Buf, _expertSegments[segIdx].Buf, 1, &reg);
                    tailCopies++;
                }
            }

            if (tailCopies > 0)
            {
                CmdEmitBarrier(cb,
                    VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
                    VulkanDriver.VK_ACCESS_SHADER_READ_BIT);
            }

            GetLayerExpertTypes(lw, out var gT, out var uT, out var dT, out _);
            Span<uint> qPush = stackalloc uint[2];
            for (int ti = 0; ti < gpuTokenIndices.Count; ti++)
            {
                int t = gpuTokenIndices[ti];
                var tokCopy = new VulkanDriver.VkBufferCopy
                {
                    srcOffset = _bNorm!.Offset + (ulong)t * (ulong)dim * 4UL,
                    dstOffset = _gNorm.Offset,
                    size = (ulong)dim * 4UL
                };
                VulkanDriver.CmdCopyBuffer(cb, _bNorm.Buf, _gNorm.Buf, 1, &tokCopy);
                CmdEmitBarrier(cb,
                    VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
                    VulkanDriver.VK_ACCESS_SHADER_READ_BIT);

                if (_bQuantSingleNormSet != IntPtr.Zero && _kQuantQ8_1 != null && (dim & 31) == 0)
                {
                    qPush[0] = (uint)dim;
                    qPush[1] = 1u;
                    CmdDispatchKernel(cb, _kQuantQ8_1, _bQuantSingleNormSet, qPush, (uint)(((dim >> 5) + 31) / 32));
                    CmdEmitBarrier(cb,
                        VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT,
                        VulkanDriver.VK_ACCESS_SHADER_READ_BIT);
                }

                var tokList = _tieredBatchGpuPerToken![t];
                for (int gi = 0; gi < tokList.Count; gi++)
                {
                    var (topKSlot, slotIdx) = tokList[gi];
                    var sets = GetOrCreateSlotKernelSets(slotIdx, lw);
                    ulong dstOff = _bMoeDownOut!.Offset + ((ulong)(t * topK + topKSlot)) * (ulong)dim * 4UL;
                    RecordSlotExpertCompute(cb, sets, gT, uT, dT, _bMoeDownOut, dstOff);
                }
            }

            VulkanDriver.Check(VulkanDriver.EndCommandBuffer(cb), "vkEndCommandBuffer(tiered-batch)");
            VulkanDriver.Check(VulkanDriver.ResetFences(_ctx.DeviceHandle, 1, &fence), "vkResetFences(tiered-batch)");
            tGpuStart = Stopwatch.GetTimestamp();
            var submit = new VulkanDriver.VkSubmitInfo
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                commandBufferCount = 1,
                pCommandBuffers = (IntPtr)(&cb)
            };
            VulkanDriver.Check(VulkanDriver.QueueSubmit(_ctx.ComputeQueueHandle, 1, ref submit, fence), "vkQueueSubmit(tiered-batch)");
        }

        // 2. Concurrently execute CPU overflow items into disjoint [t, k, dim] slices
        if (cpuItems.Count > 0)
        {
            long tCpuStart = Stopwatch.GetTimestamp();
            GetLayerExpertTypes(lw, out var gT, out var uT, out _, out _);
            bool needSums = gT == GgufType.Q4_K || uT == GgufType.Q4_K;
            int sumsPerTok = Math.Max(1, (dim + 31) / 32);

            fixed (float* pNormAll = normArr, pSumsAll = _tieredBatchNormSums!)
            {
                if (needSums)
                {
                    for (int t = 0; t < b; t++)
                        QuantKernels.ComputeBlockSums32(pNormAll + (long)t * dim, pSumsAll + (long)t * sumsPerTok, dim);
                }

                nint nAllPtr = (nint)pNormAll;
                nint sAllPtr = (nint)pSumsAll;
                IntPtr mappedOut = _bMoeDownOut!.MappedPtr;
                int usedWorkers = Math.Min(cpuItems.Count, _cpuWorkers!.Length);

                if (mappedOut != IntPtr.Zero)
                {
                    nint outBase = mappedOut;
                    Parallel.For(0, cpuItems.Count, new ParallelOptions { MaxDegreeOfParallelism = usedWorkers }, idx =>
                    {
                        var item = cpuItems[idx];
                        var worker = _cpuWorkers[idx % usedWorkers];
                        float* nx = (float*)nAllPtr + (long)item.TokenIndex * dim;
                        float* nxs = (float*)sAllPtr + (long)item.TokenIndex * sumsPerTok;
                        fixed (float* pG = worker.Gate, pU = worker.Up, pA = worker.Act, pAS = worker.ActSums, pD = worker.Down, pAcc = worker.Accum)
                        {
                            new Span<float>(pAcc, dim).Clear();
                            TieredMoEMissSplitter.ExecuteCpuSingleExpert(
                                lw, item.ExpertIndex, weight: 1.0f,
                                nx, nxs, pAcc, dim, expertFfnDim,
                                pG, pU, pA, pAS, pD);
                            float* dstSlot = (float*)outBase + (long)(item.TokenIndex * topK + item.TopKSlot) * dim;
                            Buffer.MemoryCopy(pAcc, dstSlot, (long)dim * sizeof(float), (long)dim * sizeof(float));
                        }
                    });
                }
                else
                {
                    fixed (float* pFb = _tieredBatchDownFallback!)
                    {
                        nint fbBase = (nint)pFb;
                        Parallel.For(0, cpuItems.Count, new ParallelOptions { MaxDegreeOfParallelism = usedWorkers }, idx =>
                        {
                            var item = cpuItems[idx];
                            var worker = _cpuWorkers[idx % usedWorkers];
                            float* nx = (float*)nAllPtr + (long)item.TokenIndex * dim;
                            float* nxs = (float*)sAllPtr + (long)item.TokenIndex * sumsPerTok;
                            float* dstSlot = (float*)fbBase + (long)(item.TokenIndex * topK + item.TopKSlot) * dim;
                            new Span<float>(dstSlot, dim).Clear();
                            fixed (float* pG = worker.Gate, pU = worker.Up, pA = worker.Act, pAS = worker.ActSums, pD = worker.Down)
                            {
                                TieredMoEMissSplitter.ExecuteCpuSingleExpert(
                                    lw, item.ExpertIndex, weight: 1.0f,
                                    nx, nxs, dstSlot, dim, expertFfnDim,
                                    pG, pU, pA, pAS, pD);
                            }
                        });
                    }
                }
            }
            double cpuMs = Stopwatch.GetElapsedTime(tCpuStart).TotalMilliseconds;
            _coScheduler?.RecordCpuExecution((long)split.CpuExecuteUniqueCount * (long)_slotStride, cpuMs);
        }

        // 3. Wait for GPU fence and finish any non-mapped slice uploads
        if (needGpu)
        {
            IntPtr fence = _tieredFence;
            VulkanDriver.Check(VulkanDriver.WaitForFences(_ctx.DeviceHandle, 1, &fence, 1, ulong.MaxValue), "vkWaitForFences(tiered-batch)");
            double gpuMs = Stopwatch.GetElapsedTime(tGpuStart).TotalMilliseconds;
            if (totalTransfers > 0)
                _coScheduler?.RecordPcieTransfer((long)totalTransfers * (long)_slotStride, gpuMs * 0.4);
            if (gpuTokenIndices.Count > 0)
                _coScheduler?.RecordGpuExecution((long)split.VramHitUniqueCount * (long)_slotStride, gpuMs);
        }

        if (cpuItems.Count > 0 && _bMoeDownOut!.MappedPtr == IntPtr.Zero)
        {
            fixed (float* pFb = _tieredBatchDownFallback!)
            {
                for (int idx = 0; idx < cpuItems.Count; idx++)
                {
                    var item = cpuItems[idx];
                    long offFloats = (long)(item.TokenIndex * topK + item.TopKSlot) * dim;
                    _ctx.CopyToBuffer(_bMoeDownOut.Mem, (IntPtr)(pFb + offFloats), (ulong)dim * 4UL, _bMoeDownOut.Offset + (ulong)offFloats * 4UL);
                }
            }
        }
    }

    private void RunParallelCpuBatchSlots(
        LayerWeights lw, int[] idxArr, float[] normArr,
        int b, int topK, int dim, int expertFfnDim, int numExperts, int totalSlots)
    {
        GetLayerExpertTypes(lw, out var gT, out var uT, out _, out _);
        bool needSums = gT == GgufType.Q4_K || uT == GgufType.Q4_K;
        int sumsPerTok = Math.Max(1, (dim + 31) / 32);

        fixed (float* pNormAll = normArr, pSumsAll = _tieredBatchNormSums!)
        {
            if (needSums)
            {
                for (int t = 0; t < b; t++)
                    QuantKernels.ComputeBlockSums32(pNormAll + (long)t * dim, pSumsAll + (long)t * sumsPerTok, dim);
            }

            nint nAllPtr = (nint)pNormAll, sAllPtr = (nint)pSumsAll;
            IntPtr mappedOut = _bMoeDownOut!.MappedPtr;
            int usedWorkers = Math.Min(Math.Max(1, totalSlots), _cpuWorkers!.Length);

            if (mappedOut != IntPtr.Zero)
            {
                nint outBase = mappedOut;
                Parallel.For(0, totalSlots, new ParallelOptions { MaxDegreeOfParallelism = usedWorkers }, flatIdx =>
                {
                    int expIdx = idxArr[flatIdx];
                    float* dstSlot = (float*)outBase + (long)flatIdx * dim;
                    if ((uint)expIdx >= (uint)numExperts)
                    {
                        new Span<float>(dstSlot, dim).Clear();
                        return;
                    }
                    int t = flatIdx / topK;
                    var worker = _cpuWorkers[flatIdx % usedWorkers];
                    float* nx = (float*)nAllPtr + (long)t * dim;
                    float* nxs = (float*)sAllPtr + (long)t * sumsPerTok;
                    fixed (float* pG = worker.Gate, pU = worker.Up, pA = worker.Act, pAS = worker.ActSums, pD = worker.Down, pAcc = worker.Accum)
                    {
                        new Span<float>(pAcc, dim).Clear();
                        TieredMoEMissSplitter.ExecuteCpuSingleExpert(
                            lw, expIdx, weight: 1.0f,
                            nx, nxs, pAcc, dim, expertFfnDim,
                            pG, pU, pA, pAS, pD);
                        Buffer.MemoryCopy(pAcc, dstSlot, (long)dim * sizeof(float), (long)dim * sizeof(float));
                    }
                });
            }
            else
            {
                fixed (float* pFb = _tieredBatchDownFallback!)
                {
                    nint fbBase = (nint)pFb;
                    Parallel.For(0, totalSlots, new ParallelOptions { MaxDegreeOfParallelism = usedWorkers }, flatIdx =>
                    {
                        int expIdx = idxArr[flatIdx];
                        float* dstSlot = (float*)fbBase + (long)flatIdx * dim;
                        new Span<float>(dstSlot, dim).Clear();
                        if ((uint)expIdx >= (uint)numExperts) return;
                        int t = flatIdx / topK;
                        var worker = _cpuWorkers[flatIdx % usedWorkers];
                        float* nx = (float*)nAllPtr + (long)t * dim;
                        float* nxs = (float*)sAllPtr + (long)t * sumsPerTok;
                        fixed (float* pG = worker.Gate, pU = worker.Up, pA = worker.Act, pAS = worker.ActSums, pD = worker.Down)
                        {
                            TieredMoEMissSplitter.ExecuteCpuSingleExpert(
                                lw, expIdx, weight: 1.0f,
                                nx, nxs, dstSlot, dim, expertFfnDim,
                                pG, pU, pA, pAS, pD);
                        }
                    });
                    _bMoeDownOut.UploadFrom(pFb, (long)totalSlots * dim * sizeof(float));
                }
            }
        }
    }

    private void DisposeTieredMoe()
    {
        if (_tieredFence != IntPtr.Zero)
        {
            VulkanDriver.DestroyFence(_ctx.DeviceHandle, _tieredFence, IntPtr.Zero);
            _tieredFence = IntPtr.Zero;
        }
        if (_tieredCmdBuf != IntPtr.Zero)
        {
            IntPtr cb = _tieredCmdBuf;
            VulkanDriver.FreeCommandBuffers(_ctx.DeviceHandle, _ctx.CommandPoolHandle, 1, &cb);
            _tieredCmdBuf = IntPtr.Zero;
        }
        _tieredSlotManager?.Dispose();
        _tieredSlotManager = null;
        _slotDescCache?.Clear();
        _slotDescCache = null;

        if (_expertSegments != null)
        {
            for (int i = 0; i < _expertSegments.Length; i++)
                _vk.Free(_expertSegments[i]);
            _expertSegments = null;
        }
        if (_batchMoeDownMappedByUs && _bMoeDownOut != null && _bMoeDownOut.Mem != IntPtr.Zero)
        {
            VulkanDriver.UnmapMemory(_ctx.DeviceHandle, _bMoeDownOut.Mem);
            _bMoeDownOut.MappedPtr = IntPtr.Zero;
            _batchMoeDownMappedByUs = false;
        }
        if (_tieredStagingMappedByUs && _tieredStagingBuf != null && _tieredStagingBuf.Mem != IntPtr.Zero)
        {
            VulkanDriver.UnmapMemory(_ctx.DeviceHandle, _tieredStagingBuf.Mem);
            _tieredStagingBuf.MappedPtr = IntPtr.Zero;
            _tieredStagingMappedByUs = false;
        }
        _vk.Free(_tieredStagingBuf); _tieredStagingBuf = null;
        _vk.Free(_slotGateTmp); _slotGateTmp = null;
        _vk.Free(_slotUpTmp); _slotUpTmp = null;
        _vk.Free(_slotActTmp); _slotActTmp = null;
        _vk.Free(_slotActQ8Q); _slotActQ8Q = null;
        _vk.Free(_slotActQ8D); _slotActQ8D = null;
        _vk.Free(_slotDownTmp); _slotDownTmp = null;
    }
}
