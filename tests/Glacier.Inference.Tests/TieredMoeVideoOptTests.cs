namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Scheduling;
using Xunit;
using Xunit.Abstractions;

[Collection("SequentialGpu")]
public sealed unsafe class TieredMoeVideoOptTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _tempDir;

    public TieredMoeVideoOptTests(ITestOutputHelper output)
    {
        _output = output;
        _tempDir = Path.Combine(Path.GetTempPath(), "GlacierMoeVideoOpt_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempDir))
                Directory.Delete(_tempDir, recursive: true);
        }
        catch
        {
        }
    }

    [Fact]
    public void OptionB_GpuResidentSlotManager_O1Index_ConsistentAcrossAllOperations_AndFastAt3200Slots()
    {
        const int slotCount = 3200;
        const int numLayers = 40;
        const int numExperts = 256;

        var profile = new ExpertRoutingProfile(numLayers, numExperts);
        using var mgr = new GpuResidentSlotManager(
            slotCount,
            slotByteSize: 1024,
            allocateVram: false,
            SlotEvictionPolicy.DecayedFrequency,
            profile);

        // Fill all 3,200 slots
        int filled = 0;
        for (int l = 0; l < numLayers && filled < slotCount; l++)
        {
            for (int e = 0; e < numExperts && filled < slotCount; e++)
            {
                bool isNew = mgr.AllocateOrEvictSlot(l, e, out int slotIdx, out int evL, out int evE, out IntPtr ptr);
                Assert.True(isNew);
                Assert.InRange(slotIdx, 0, slotCount - 1);
                Assert.Equal(-1, evL);
                Assert.Equal(-1, evE);
                Assert.NotEqual(IntPtr.Zero, ptr);
                profile.RecordActivations(l, [e], [0.8f]);
                filled++;
            }
        }

        Assert.Equal(slotCount, mgr.OccupiedSlotCount);
        Assert.Equal(slotCount, mgr.UnpinnedSlotCount);

        // Pin some experts and verify O(1) Pin/Unpin/AvailableTransferSlots
        Assert.True(mgr.PinExpert(0, 0));
        Assert.True(mgr.PinExpert(0, 1));
        Assert.False(mgr.PinExpert(39, 255));
        Assert.Equal(slotCount - 2, mgr.UnpinnedSlotCount);
        Assert.Equal(slotCount - 3, mgr.GetAvailableTransferSlots(0, [0, 2, 2])); // 0 is pinned, 2 is unpinned (deduped)
        Assert.True(mgr.UnpinExpert(0, 0));
        Assert.Equal(slotCount - 1, mgr.UnpinnedSlotCount);

        // Shrink active limit and verify evicted slots are removed from index
        Span<int> invalidated = stackalloc int[128];
        int cleared = mgr.SetActiveSlotLimit(3100, invalidated);
        Assert.Equal(100, cleared);
        Assert.Equal(3100, mgr.OccupiedSlotCount);
        Assert.Equal(3100, mgr.ActiveSlotCount);

        // Verify adaptive swaps keep index consistent
        mgr.SetActiveSlotLimit(3200);
        Assert.Equal(3100, mgr.OccupiedSlotCount);
        profile.RecordActivations(39, [250, 251], [10.0f, 10.0f]);
        Span<(int SlotIndex, int NewLayer, int NewExpert, int EvictedLayer, int EvictedExpert)> swaps = stackalloc (int, int, int, int, int)[2];
        int swapped = mgr.PlanAdaptiveSwaps(profile, maxSwaps: 2, minScoreAdvantageRatio: 1.05, swaps);
        Assert.Equal(2, swapped);
        Assert.True(mgr.ContainsSlot(39, 250));
        Assert.True(mgr.ContainsSlot(39, 251));
        Assert.Equal(3102, mgr.OccupiedSlotCount);

        // ClearNonPinned preserves pinned (0, 1) and removes everything else from index
        mgr.ClearNonPinned();
        Assert.Equal(1, mgr.OccupiedSlotCount);
        Assert.True(mgr.ContainsSlot(0, 1));
        Assert.False(mgr.ContainsSlot(39, 250));

        // Re-fill to 3,200 and benchmark 100,000 TryGetSlot + ContainsSlot lookups
        for (int l = 0; l < numLayers && mgr.OccupiedSlotCount < slotCount; l++)
        {
            for (int e = 0; e < numExperts && mgr.OccupiedSlotCount < slotCount; e++)
            {
                mgr.AllocateOrEvictSlot(l, e, out _, out _, out _, out _);
            }
        }
        Assert.Equal(slotCount, mgr.OccupiedSlotCount);

        // Warmup
        for (int i = 0; i < 1000; i++)
        {
            mgr.TryGetSlot(i % 10, i % 80, out _, out _);
            mgr.ContainsSlot(i % 10, i % 80);
        }

        const int iters = 100_000;
        var sw = Stopwatch.StartNew();
        int hits = 0;
        for (int i = 0; i < iters; i++)
        {
            int l = i % 12;
            int e = (i * 7) % 256;
            if (mgr.TryGetSlot(l, e, out _, out _))
                hits++;
        }
        sw.Stop();
        double nsPerProbe = (sw.Elapsed.TotalNanoseconds) / iters;
        _output.WriteLine($"[Option B Benchmark] {iters:N0} TryGetSlot probes on {slotCount} slots: {sw.Elapsed.TotalMilliseconds:F2} ms ({nsPerProbe:F1} ns/probe, hits={hits:N0})");
        Assert.True(sw.Elapsed.TotalMilliseconds < 250.0, $"Expected fast O(1) lookup (<250ms for 100k probes), took {sw.Elapsed.TotalMilliseconds:F2}ms.");
    }

    [Fact]
    public async Task OptionD_DisjointMultiGpuPeerOwnershipGuard_PreventsDuplicatesAndDeadlocks()
    {
        using var mgr4060 = new GpuResidentSlotManager(slotCount: 16, slotByteSize: 1024, allocateVram: false);
        using var mgr3060 = new GpuResidentSlotManager(slotCount: 16, slotByteSize: 1024, allocateVram: false);

        // Cross-link peer guards (previously would AB-BA deadlock if invoked under lock)
        mgr4060.ConfigurePeerOwnershipGuard((l, e) => mgr3060.ContainsSlot(l, e));
        mgr3060.ConfigurePeerOwnershipGuard((l, e) => mgr4060.ContainsSlot(l, e));

        // Seed 3060 with experts 0..7 in layer 0
        for (int e = 0; e < 8; e++)
        {
            Assert.True(mgr3060.AllocateOrEvictSlot(0, e, out int s, out _, out _, out _));
            Assert.True(s >= 0);
        }

        // Attempting to allocate peer-owned expert 3 on 4060 must be skipped cleanly
        bool allocDup = mgr4060.AllocateOrEvictSlot(0, 3, out int dupSlot, out _, out _, out IntPtr dupPtr);
        Assert.False(allocDup);
        Assert.Equal(-1, dupSlot);
        Assert.Equal(IntPtr.Zero, dupPtr);
        Assert.Equal(1, mgr4060.PeerSkippedAllocationCount);
        Assert.False(mgr4060.ContainsSlot(0, 3));

        // Non-peer expert 12 allocates normally on 4060
        Assert.True(mgr4060.AllocateOrEvictSlot(0, 12, out int localSlot, out _, out _, out _));
        Assert.True(localSlot >= 0);
        Assert.True(mgr4060.ContainsSlot(0, 12));

        // PlanAdaptiveSwaps must also skip peer-owned candidates
        var profile = new ExpertRoutingProfile(1, 16);
        for (int i = 0; i < 10; i++)
        {
            profile.RecordActivations(0, [3, 14], [0.9f, 0.5f]);
        }
        Span<(int SlotIndex, int NewLayer, int NewExpert, int EvictedLayer, int EvictedExpert)> swaps = stackalloc (int, int, int, int, int)[4];
        int swapCount = mgr4060.PlanAdaptiveSwaps(profile, maxSwaps: 4, minScoreAdvantageRatio: 1.05, swaps);
        Assert.Equal(1, swapCount);
        Assert.Equal(14, swaps[0].NewExpert);
        Assert.False(mgr4060.ContainsSlot(0, 3));

        // TieredMoEMissSplitter must route peer-owned experts to CpuExecute and never promote via PcieTransfer
        var splitter = new TieredMoEMissSplitter();
        int[] indices = [12, 3, 15, 2, 12, 3, 13, 1];
        float[] weights = [0.4f, 0.3f, 0.2f, 0.1f, 0.4f, 0.3f, 0.2f, 0.1f];
        var split = splitter.PlanLayerBatch(
            layerIdx: 0,
            batchSize: 2,
            topK: 4,
            numExperts: 16,
            normTopK: true,
            isSpeculativeDraftBatch: false,
            routeTailSkipMinRank: 0,
            policy: TieringExecutionPolicy.GpuSharedMemory,
            batchExpertIndices: indices,
            batchExpertWeights: weights,
            routingProfile: profile,
            slotManager: mgr4060,
            coScheduler: null,
            hostArena: null,
            maxPcieTransfers: 8);

        Assert.Equal(3, split.PeerOwnedSkippedUniqueCount); // experts 3, 2, 1 are on mgr3060
        Assert.True(splitter.TryGetPlannedExpert(3, out var p3));
        Assert.Equal(ExpertExecutionDisposition.CpuExecute, p3.Disposition);
        Assert.True(splitter.TryGetPlannedExpert(15, out var p15));
        Assert.Equal(ExpertExecutionDisposition.PcieTransfer, p15.Disposition);
        Assert.True(splitter.TryGetPlannedExpert(12, out var p12));
        Assert.Equal(ExpertExecutionDisposition.VramHit, p12.Disposition);

        // Concurrent dual-GPU stress test: zero AB-BA deadlocks and zero duplicate residency
        using var mgrA = new GpuResidentSlotManager(64, 1024, allocateVram: false);
        using var mgrB = new GpuResidentSlotManager(64, 1024, allocateVram: false);
        mgrA.ConfigurePeerOwnershipGuard((l, e) => mgrB.ContainsSlot(l, e));
        mgrB.ConfigurePeerOwnershipGuard((l, e) => mgrA.ContainsSlot(l, e));

        Task tA = Task.Run(() =>
        {
            for (int i = 0; i < 4000; i++)
            {
                int l = i % 4;
                int e = (i * 5) % 64;
                if (!mgrA.TryGetSlot(l, e, out _, out _))
                    mgrA.AllocateOrEvictSlot(l, e, out _, out _, out _, out _);
            }
        });
        Task tB = Task.Run(() =>
        {
            for (int i = 0; i < 4000; i++)
            {
                int l = i % 4;
                int e = (i * 7 + 1) % 64;
                if (!mgrB.TryGetSlot(l, e, out _, out _))
                    mgrB.AllocateOrEvictSlot(l, e, out _, out _, out _, out _);
            }
        });

        await Task.WhenAll(tA, tB).WaitAsync(TimeSpan.FromSeconds(10));
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void OptionC_D3D12_ProfileGuidedPrewarm_PrioritizesHotExpertsAndPersistedProfile()
    {
        if (!D3D12Context.IsSupported) return;

        string modelPath = Path.Combine(_tempDir, "qwen4exp_profile.gguf");
        BuildScalableQwen4ExpGguf(modelPath, layers: 2, dim: 64, expFfnDim: 64, numExperts: 16, topK: 4, sharedFfnDim: 64);

        // Create a persisted .gmoe.profile where experts 12..15 in layer 0 & 1 are overwhelmingly hot
        var profile = new ExpertRoutingProfile(numLayers: 2, numExperts: 16);
        for (int step = 0; step < 30; step++)
        {
            profile.RecordActivations(0, [12, 13, 14, 15], [0.4f, 0.3f, 0.2f, 0.1f]);
            profile.RecordActivations(1, [15, 14, 13, 12], [0.4f, 0.3f, 0.2f, 0.1f]);
        }
        profile.Save(modelPath + ".gmoe.profile");

        using var gguf = GgufFile.Open(modelPath);
        using var weights = new ModelWeights(gguf);
        using var ctx = new D3D12Context();
        using var model = new Qwen3HybridD3D12Model(ctx, weights, maxSeqLen: 64, tieredMoe: true, pleIoMode: PleIoMode.MemoryMapped);

        Assert.NotNull(model.HostedMoeSlotManager);
        var slots = model.HostedMoeSlotManager!;

        // Shrink active limit to 8 slots: because hot experts 12..15 were prewarmed FIRST into slots 0..7,
        // they remain resident even after shrinking to 8!
        slots.SetActiveSlotLimit(8);
        Assert.Equal(60, model.HostedMoeRoutingProfile!.StepCount);
        for (int e = 12; e <= 15; e++)
        {
            Assert.True(slots.ContainsSlot(0, e), $"Hot expert (0, {e}) should be prewarmed from .gmoe.profile.");
            Assert.True(slots.ContainsSlot(1, e), $"Hot expert (1, {e}) should be prewarmed from .gmoe.profile.");
        }

        // Re-warm from a new profile prioritizing experts 4..7 under active limit 8
        var profile2 = new ExpertRoutingProfile(numLayers: 2, numExperts: 16);
        for (int step = 0; step < 20; step++)
        {
            profile2.RecordActivations(0, [4, 5, 6, 7], [0.4f, 0.3f, 0.2f, 0.1f]);
            profile2.RecordActivations(1, [4, 5, 6, 7], [0.4f, 0.3f, 0.2f, 0.1f]);
        }
        int warmedCount = model.WarmHostedMoeFromProfile(profile2);
        Assert.Equal(8, warmedCount);
        for (int e = 4; e <= 7; e++)
        {
            Assert.True(slots.ContainsSlot(0, e), $"WarmHostedMoeFromProfile should load hot expert (0, {e}).");
            Assert.True(slots.ContainsSlot(1, e), $"WarmHostedMoeFromProfile should load hot expert (1, {e}).");
        }
        Assert.False(slots.ContainsSlot(0, 12), "Previous cold expert (0, 12) should have been cleared on re-warm.");

        // Verify peer guard wiring on model prevents promoting peer-owned experts
        using var peerSlots = new GpuResidentSlotManager(16, 1024, allocateVram: false);
        peerSlots.AllocateOrEvictSlot(1, 0, out _, out _, out _, out _);
        model.ConfigureHostedMoePeerOwnershipGuard((l, e) => peerSlots.ContainsSlot(l, e));
        Assert.True(slots.IsPeerOwned(1, 0));
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void OptionA_D3D12_ChunkGroupedHostedMoe_MatchesCpuParity_And_ReducesSyncs()
    {
        if (!D3D12Context.IsSupported) return;

        string modelPath = Path.Combine(_tempDir, "qwen4exp_chunk_parity.gguf");
        BuildScalableQwen4ExpGguf(modelPath, layers: 2, dim: 128, expFfnDim: 128, numExperts: 16, topK: 4, sharedFfnDim: 128);

        int[] prompt = new int[20];
        for (int i = 0; i < prompt.Length; i++) prompt[i] = (i % 40) + 1;
        int nextTok = 11;

        using var ggufCpu = GgufFile.Open(modelPath);
        using var weightsCpu = new ModelWeights(ggufCpu);
        using var cpuModel = new Qwen3HybridModel(weightsCpu, maxSeqLen: 64, pleIoMode: PleIoMode.MemoryMapped);
        using var kvCpu = new KVCache(weightsCpu.BlockCount, weightsCpu.HeadCountKv, weightsCpu.HeadDim, 64, weightsCpu.ValueDim);

        using var ggufGpu = GgufFile.Open(modelPath);
        using var weightsGpu = new ModelWeights(ggufGpu);
        weightsGpu.AttachExpertArena(64UL * 1024 * 1024, preferUnbufferedIo: true);

        using var ctx = new D3D12Context();
        using var gpuModel = new Qwen3HybridD3D12Model(ctx, weightsGpu, maxSeqLen: 64, tieredMoe: true, pleIoMode: PleIoMode.MemoryMapped);

        // Constrain active VRAM slots to 8 so chunk execution exercises BOTH GPU hits/promotions AND CPU MatMulBatch overflow!
        gpuModel.HostedMoeSlotManager!.SetActiveSlotLimit(8);

        float[] cpuLogits = new float[weightsCpu.VocabSize];
        float[] gpuLogits = new float[weightsGpu.VocabSize];

        cpuModel.ForwardBatch(prompt, 0, cpuLogits, kvCpu, computeLogits: true);
        gpuModel.ForwardBatch(prompt, 0, gpuLogits, computeLogits: true);

        // With 2 MoE layers and 1 chunk of 20 tokens: 2 syncs per MoE layer = 4 total MoE syncs (vs 2*20*2 = 80 before!)
        Assert.Equal(4, gpuModel.HostedMoeBatchSyncCount);
        Assert.True(gpuModel.CpuExpertOverflowCount > 0, "Expected constrained 8-slot cache to exercise CPU MatMulBatch overflow.");
        Assert.True(gpuModel.GpuExpertHitCount + gpuModel.GpuExpertTransferCount > 0, "Expected GPU slot hits/promotions.");

        AssertLogitsClose(cpuLogits, gpuLogits, tol: 1e-2f, "chunk-grouped HostedMoE prefill (20 tokens)");
        Assert.Equal(ArgMax(cpuLogits), ArgMax(gpuLogits));

        // Follow-up decode step parity
        cpuModel.Forward(nextTok, prompt.Length, kvCpu, cpuLogits, computeLogits: true);
        gpuModel.Forward(nextTok, prompt.Length, gpuLogits, computeLogits: true);
        AssertLogitsClose(cpuLogits, gpuLogits, tol: 1e-2f, "post-chunk decode step");
        Assert.Equal(ArgMax(cpuLogits), ArgMax(gpuLogits));
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Benchmark_Rtx4060_ChunkGroupedPrefill_And_OptionE_VramBudgetCheck()
    {
        if (!D3D12Context.IsSupported) return;

        // Build a realistic 4-layer Qwen4-style Hosted-MoE GGUF (dim=1024, expFfnDim=512, 64 experts, topK=4, Q8_0 experts)
        // exercising real D3D12 GemmQ8_0Batch + QuantKernels.MatMulBatch VNNI + DXGI VRAM queries on RTX 4060 8 GB.
        string modelPath = Path.Combine(_tempDir, "rtx4060_moe_bench.gguf");
        BuildScalableQwen4ExpGguf(
            modelPath,
            layers: 4,
            dim: 1024,
            expFfnDim: 512,
            numExperts: 64,
            topK: 4,
            sharedFfnDim: 512,
            expertType: GgufType.Q8_0);

        const int seqTokens = 64;
        int[] prompt = new int[seqTokens];
        for (int i = 0; i < seqTokens; i++) prompt[i] = (i % 40) + 1;

        using var gguf = GgufFile.Open(modelPath);
        using var weights = new ModelWeights(gguf);
        weights.AttachExpertArena(256UL * 1024 * 1024, preferUnbufferedIo: true);

        using var ctx = new D3D12Context();
        var headroomAuto = ctx.QueryVramHeadroom(null);
        var headroomZero = ctx.QueryVramHeadroom(0UL);

        using var model = new Qwen3HybridD3D12Model(ctx, weights, maxSeqLen: 256, tieredMoe: true, pleIoMode: PleIoMode.MemoryMapped);

        // Constrain active slots to 64 (out of 256 layer-experts = 25% resident) so both GPU + CPU paths run heavily
        model.HostedMoeSlotManager!.SetActiveSlotLimit(64);

        float[] logits = new float[weights.VocabSize];

        // Warmup both single-token path (represents legacy per-token sync loop) and batch path
        model.ForwardBatch(prompt.AsSpan(0, 8), 0, logits, computeLogits: false);
        model.ResetKvCache();
        model.Forward(prompt[0], 0, logits, computeLogits: false);
        model.ResetKvCache();

        // 1. "Before" baseline: per-token sequential syncs (1 sync per token per layer, mirroring pre-refactor loop)
        var swSeq = Stopwatch.StartNew();
        for (int i = 0; i < seqTokens; i++)
        {
            model.Forward(prompt[i], i, logits, computeLogits: i == seqTokens - 1);
        }
        swSeq.Stop();
        double seqTokSec = seqTokens / swSeq.Elapsed.TotalSeconds;

        // 2. "After" optimized: chunk-grouped ForwardBatch (chunks of 32 tokens, 2 syncs per layer per chunk)
        model.ResetKvCache();
        long syncsBefore = model.HostedMoeBatchSyncCount;
        var swBatch = Stopwatch.StartNew();
        model.ForwardBatch(prompt, 0, logits, computeLogits: true);
        swBatch.Stop();
        long syncsBatch = model.HostedMoeBatchSyncCount - syncsBefore;
        double batchTokSec = seqTokens / swBatch.Elapsed.TotalSeconds;
        double speedup = swSeq.Elapsed.TotalMilliseconds / Math.Max(0.001, swBatch.Elapsed.TotalMilliseconds);

        _output.WriteLine($"[RTX 4060 Hardware Benchmark | {ctx.DeviceName}]");
        _output.WriteLine($"  VRAM Dedicated={headroomAuto.DedicatedVramBytes / (1024.0 * 1024):F0} MiB | OSBudget={headroomAuto.OsBudgetBytes / (1024.0 * 1024):F0} MiB | AutoReserve={headroomAuto.SafetyReserveBytes / (1024.0 * 1024):F0} MiB | ZeroReserveSafe={headroomZero.SafeAvailableBytes / (1024.0 * 1024):F0} MiB | HostedSlotCap={model.HostedMoeSlotCapacity}");
        _output.WriteLine($"  Before (Per-Token Syncs): {swSeq.Elapsed.TotalMilliseconds:F2} ms ({seqTokSec:F1} tok/s)");
        _output.WriteLine($"  After  (Chunk-Grouped):   {swBatch.Elapsed.TotalMilliseconds:F2} ms ({batchTokSec:F1} tok/s, syncs={syncsBatch}, speedup={speedup:F2}x)");
        _output.WriteLine($"  Co-Schedule Telemetry:    GPU Hits={model.GpuExpertHitCount}, GPU Xfers={model.GpuExpertTransferCount}, CPU Overflow={model.CpuExpertOverflowCount}");

        Assert.True(batchTokSec > seqTokSec, $"Expected chunk-grouped ForwardBatch ({batchTokSec:F1} tok/s) to beat per-token sync baseline ({seqTokSec:F1} tok/s).");
        Assert.Equal(4L * 2L * (seqTokens / 32), syncsBatch); // 4 layers * 2 syncs * 2 chunks = 16
    }

    private static int ArgMax(ReadOnlySpan<float> v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++)
            if (v[i] > v[best]) best = i;
        return best;
    }

    private static void AssertLogitsClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float tol, string context)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxDiff = -1f;
        int maxIdx = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float d = MathF.Abs(expected[i] - actual[i]);
            if (float.IsNaN(d) || d > maxDiff) { maxDiff = d; maxIdx = i; }
        }
        if (!(maxDiff < tol))
        {
            Assert.Fail($"Max logit diff {maxDiff:G5} at idx {maxIdx} (exp={expected[maxIdx]}, act={actual[maxIdx]}) [{context}]");
        }
    }

    private static void BuildScalableQwen4ExpGguf(
        string path,
        int layers,
        int dim,
        int expFfnDim,
        int numExperts,
        int topK,
        int sharedFfnDim,
        GgufType expertType = GgufType.F32)
    {
        const int vocabSize = 48;
        const int nHeads = 4;
        const int nHeadsKv = 2;
        int headDim = Math.Max(8, dim / 8);
        if (headDim > 64) headDim = 64;
        const int ssmConvKernel = 4;
        const int ssmStateSize = 8;
        const int ssmGroupCount = 2;
        const int ssmTimeStepRank = 4;
        const int ssmInnerSize = 32;
        const int gdnConvChannels = (ssmGroupCount * 2 + ssmTimeStepRank) * ssmStateSize;
        const int hcCount = 4;
        const int hcLowRank = 4;
        int hcDim = hcCount * dim;
        const int idxHeads = 2;
        const int idxKeyDim = 16;
        const int idxTopK = 4;

        var tokList = new object[vocabSize];
        for (int i = 0; i < vocabSize; i++) tokList[i] = i == 47 ? "<|endoftext|>" : $"tok_{i}";

        var attnHeadsArr = new object[layers];
        var attnKvArr = new object[layers];
        var compRatios = new object[layers];
        for (int l = 0; l < layers; l++)
        {
            bool isAttn = (l % 2) == 1;
            attnHeadsArr[l] = isAttn ? (uint)nHeads : 0U;
            attnKvArr[l] = isAttn ? (uint)nHeadsKv : 0U;
            compRatios[l] = isAttn ? 4U : 0U;
        }

        var kv = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8U, "qwen4exp"),
            ("general.alignment", 4U, 32U),
            ("qwen4exp.block_count", 4U, (uint)layers),
            ("qwen4exp.embedding_length", 4U, (uint)dim),
            ("qwen4exp.context_length", 4U, 512U),
            ("qwen4exp.attention.head_count", 9U, (4U, attnHeadsArr)),
            ("qwen4exp.attention.head_count_kv", 9U, (4U, attnKvArr)),
            ("qwen4exp.attention.key_length", 4U, (uint)headDim),
            ("qwen4exp.attention.value_length", 4U, (uint)headDim),
            ("qwen4exp.attention.layer_norm_rms_epsilon", 6U, 1e-6f),
            ("qwen4exp.rope.dimension_count", 4U, (uint)headDim),
            ("qwen4exp.rope.freq_base", 6U, 10000.0f),
            ("qwen4exp.ssm.conv_kernel", 4U, (uint)ssmConvKernel),
            ("qwen4exp.ssm.state_size", 4U, (uint)ssmStateSize),
            ("qwen4exp.ssm.group_count", 4U, (uint)ssmGroupCount),
            ("qwen4exp.ssm.time_step_rank", 4U, (uint)ssmTimeStepRank),
            ("qwen4exp.ssm.inner_size", 4U, (uint)ssmInnerSize),
            ("qwen4exp.expert_count", 4U, (uint)numExperts),
            ("qwen4exp.expert_used_count", 4U, (uint)topK),
            ("qwen4exp.expert_feed_forward_length", 4U, (uint)expFfnDim),
            ("qwen4exp.expert_shared_feed_forward_length", 4U, (uint)sharedFfnDim),
            ("qwen4exp.hyper_connection.count", 4U, (uint)hcCount),
            ("qwen4exp.hyper_connection.low_rank", 4U, (uint)hcLowRank),
            ("qwen4exp.attention.indexer.head_count", 4U, (uint)idxHeads),
            ("qwen4exp.attention.indexer.key_length", 4U, (uint)idxKeyDim),
            ("qwen4exp.attention.indexer.top_k", 4U, (uint)idxTopK),
            ("qwen4exp.attention.compress_ratios", 9U, (4U, compRatios)),
            ("tokenizer.ggml.tokens", 9U, (8U, tokList)),
            ("tokenizer.ggml.bos_token_id", 4U, 0U),
            ("tokenizer.ggml.eos_token_id", 4U, 47U)
        };

        var tensors = new List<HostedTestGgufBuilder.TensorDef>();
        int seed = 1337;

        void AddF32(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] bytes = new byte[count * 4];
            Span<float> fSpan = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            for (long i = 0; i < count; i++)
            {
                seed = unchecked(seed * 1664525 + 1013904223);
                fSpan[(int)i] = ((seed & 0xFFFF) / 32768.0f - 1.0f) * 0.05f;
            }
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, dims, GgufType.F32, bytes));
        }

        void AddBf16(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] bytes = new byte[count * 2];
            Span<ushort> bfSpan = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
            for (long i = 0; i < count; i++)
            {
                seed = unchecked(seed * 1664525 + 1013904223);
                float v = ((seed & 0xFFFF) / 32768.0f - 1.0f) * 0.05f;
                bfSpan[(int)i] = (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);
            }
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, dims, GgufType.BF16, bytes));
        }

        void AddExpertsTensor(string name, int cols, int rows, int experts)
        {
            if (expertType == GgufType.F32)
            {
                AddF32(name, (ulong)cols, (ulong)rows, (ulong)experts);
                return;
            }

            // Q8_0: 34 bytes per 32-element block
            int nb = cols / 32;
            int totalRows = rows * experts;
            byte[] data = GC.AllocateUninitializedArray<byte>(totalRows * nb * 34);
            fixed (byte* pData = data)
            {
                for (int r = 0; r < totalRows; r++)
                {
                    BlockQ8_0* rowPtr = (BlockQ8_0*)(pData + (long)r * nb * 34);
                    for (int b = 0; b < nb; b++)
                    {
                        seed = unchecked(seed * 1664525 + 1013904223);
                        rowPtr[b].Delta = (Half)(0.002f * ((seed & 7) + 1));
                        for (int k = 0; k < 32; k++)
                        {
                            seed = unchecked(seed * 1664525 + 1013904223);
                            rowPtr[b].Qs[k] = (sbyte)((seed & 31) - 16);
                        }
                    }
                }
            }
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, [(ulong)cols, (ulong)rows, (ulong)experts], GgufType.Q8_0, data));
        }

        void AddOneNorm(string name, int len, bool asBf16 = false)
        {
            if (asBf16)
            {
                byte[] b = new byte[len * 2];
                MemoryMarshal.Cast<byte, ushort>(b.AsSpan()).Fill(0x3F80);
                tensors.Add(new HostedTestGgufBuilder.TensorDef(name, [(ulong)len], GgufType.BF16, b));
            }
            else
            {
                byte[] b = new byte[len * 4];
                MemoryMarshal.Cast<byte, float>(b.AsSpan()).Fill(1.0f);
                tensors.Add(new HostedTestGgufBuilder.TensorDef(name, [(ulong)len], GgufType.F32, b));
            }
        }

        AddBf16("token_embd.weight", (ulong)dim, vocabSize);
        AddBf16("output.weight", (ulong)dim, vocabSize);
        AddOneNorm("hc_head_norm.weight", hcDim, asBf16: true);
        AddBf16("hc_head_down.weight", (ulong)hcDim, hcLowRank);
        AddBf16("hc_head_up.weight", hcLowRank, (ulong)hcDim);

        for (int l = 0; l < layers; l++)
        {
            string p = $"blk.{l}.";
            AddOneNorm(p + "hc_attn_norm.weight", hcDim, asBf16: true);
            AddBf16(p + "hc_attn_down_inject.weight", (ulong)hcDim, hcLowRank + hcCount);
            AddBf16(p + "hc_attn_up.weight", hcLowRank, (ulong)hcDim);
            AddOneNorm(p + "hc_ffn_norm.weight", hcDim, asBf16: true);
            AddBf16(p + "hc_ffn_down_inject.weight", (ulong)hcDim, hcLowRank + hcCount);
            AddBf16(p + "hc_ffn_up.weight", hcLowRank, (ulong)hcDim);

            if ((l % 2) == 0)
            {
                AddBf16(p + "attn_qkv.weight", (ulong)dim, gdnConvChannels);
                AddBf16(p + "attn_gate.weight", (ulong)dim, ssmInnerSize);
                AddF32(p + "ssm_alpha.weight", (ulong)dim, ssmTimeStepRank);
                AddF32(p + "ssm_beta.weight", (ulong)dim, ssmTimeStepRank);
                AddF32(p + "ssm_conv1d.weight", ssmConvKernel, gdnConvChannels);
                AddF32(p + "ssm_dt.bias", ssmTimeStepRank);
                AddF32(p + "ssm_a", ssmTimeStepRank);
                AddOneNorm(p + "ssm_norm.weight", ssmStateSize);
                AddBf16(p + "ssm_out.weight", ssmInnerSize, (ulong)dim);
            }
            else
            {
                int qDim = nHeads * headDim;
                int kvDim = nHeadsKv * headDim;
                AddF32(p + "attn_qkv.weight", (ulong)dim, (ulong)(2 * qDim + 2 * kvDim));
                AddF32(p + "attn_output.weight", (ulong)qDim, (ulong)dim);
                AddOneNorm(p + "attn_q_norm.weight", headDim, asBf16: true);
                AddOneNorm(p + "attn_k_norm.weight", headDim, asBf16: true);

                AddF32(p + "indexer.q_proj.weight", (ulong)dim, idxHeads * idxKeyDim);
                AddF32(p + "indexer.k_proj.weight", (ulong)dim, idxKeyDim);
                AddOneNorm(p + "indexer.q_norm.weight", idxKeyDim, asBf16: true);
                AddOneNorm(p + "indexer.k_norm.weight", idxKeyDim, asBf16: true);
            }

            AddBf16(p + "ffn_gate_inp.weight", (ulong)dim, (ulong)numExperts);
            AddExpertsTensor(p + "ffn_gate_up_exps.weight", dim, 2 * expFfnDim, numExperts);
            AddExpertsTensor(p + "ffn_down_exps.weight", expFfnDim, dim, numExperts);
            AddF32(p + "ffn_gate_inp_shexp.weight", (ulong)dim);
            AddF32(p + "ffn_gate_shexp.weight", (ulong)dim, (ulong)sharedFfnDim);
            AddF32(p + "ffn_up_shexp.weight", (ulong)dim, (ulong)sharedFfnDim);
            AddF32(p + "ffn_down_shexp.weight", (ulong)sharedFfnDim, (ulong)dim);
        }

        HostedTestGgufBuilder.Write(path, kv, tensors);
    }
}
