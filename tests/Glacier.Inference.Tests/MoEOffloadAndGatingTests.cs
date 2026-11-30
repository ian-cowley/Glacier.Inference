namespace Glacier.Inference.Tests;

using System;
using Glacier.Inference.Cli;
using Glacier.Inference.Engine;
using Glacier.Inference.Memory;
using Xunit;

[Trait("Category", "Smoke")]
public class MoEOffloadAndGatingTests
{
    [Fact]
    public void CostGatedDraftPolicy_SuspendsDrafting_WhenRamOffloadedMoeHasLowHitRate()
    {
        var policy = new CostGatedDraftPolicy(
            baseVerifyMs: 25.0,
            perDraftVerifyMs: 1.0,
            lookupOverheadMs: 0.05,
            priorLookupAcceptRate: 0.90)
        {
            SuspendDraftingOnRamOffloadedMoe = true,
            MinExpertVramHitRateForDrafting = 0.65
        };

        // Sanity: when not offloaded, prompt lookup is selected.
        policy.UpdateTargetOffloadState(isRamOffloadedMoe: false, expertVramHitRate: 1.0);
        var activeDecision = policy.SelectRoute(maxDraftTokens: 4, hasMtp: true, lookupCandidateCount: 4, matchedNgramLength: 4);
        Assert.NotEqual(DraftRoute.Serial, activeDecision.Route);
        Assert.True(activeDecision.DraftCount > 0);

        // When offloaded with low VRAM hit rate, drafting is suspended to protect host RAM bandwidth.
        policy.UpdateTargetOffloadState(isRamOffloadedMoe: true, expertVramHitRate: 0.25);
        Assert.True(policy.ShouldGateForRamOffload());
        var gatedDecision = policy.SelectRoute(maxDraftTokens: 4, hasMtp: true, lookupCandidateCount: 4, matchedNgramLength: 4);
        Assert.Equal(DraftRoute.Serial, gatedDecision.Route);
        Assert.Equal(0, gatedDecision.DraftCount);

        // When VRAM hit rate recovers above threshold, drafting resumes.
        policy.UpdateTargetOffloadState(isRamOffloadedMoe: true, expertVramHitRate: 0.80);
        Assert.False(policy.ShouldGateForRamOffload());
        var resumedDecision = policy.SelectRoute(maxDraftTokens: 4, hasMtp: true, lookupCandidateCount: 4, matchedNgramLength: 4);
        Assert.NotEqual(DraftRoute.Serial, resumedDecision.Route);
    }

    [Fact]
    public void AdaptiveCompositeDraftProvider_RecordsOffloadGatedBypassRounds()
    {
        var lookup = new PromptLookupDraftProvider(minMatchLength: 2, maxMatchLength: 4);
        var policy = new CostGatedDraftPolicy(baseVerifyMs: 25.0, perDraftVerifyMs: 1.0, priorLookupAcceptRate: 0.90);
        policy.UpdateTargetOffloadState(isRamOffloadedMoe: true, expertVramHitRate: 0.10);

        using var provider = new AdaptiveCompositeDraftProvider(lookup, mtpProvider: null, policy: policy);

        ReadOnlySpan<int> tokens = [10, 20, 30, 40, 10, 20];
        Span<int> draft = stackalloc int[4];
        int drafted = provider.Draft(tokens, maxDraftTokens: 4, draft);

        Assert.Equal(0, drafted);
        Assert.Equal(1, provider.OffloadGatedBypassRounds);
        Assert.Equal(1, provider.SerialBypassRounds);
        Assert.Equal(DraftRoute.Serial, provider.LastDecision.Route);
    }

    [Fact]
    public void TieredMoEMissSplitter_AntiThrashGuard_RoutesDirectlyToCpuWhenSlotsBelowFloor()
    {
        var splitter = new TieredMoEMissSplitter();
        int[] indices = [0, 1];
        float[] weights = [0.6f, 0.4f];

        using var smallCache = new GpuResidentSlotManager(
            slotCount: 4,
            slotByteSize: 1024,
            allocateVram: false,
            SlotEvictionPolicy.Lru);

        var belowFloor = splitter.PlanLayerBatch(
            layerIdx: 0,
            batchSize: 1,
            topK: 2,
            numExperts: 8,
            normTopK: true,
            isSpeculativeDraftBatch: false,
            routeTailSkipMinRank: 0,
            policy: TieringExecutionPolicy.GpuSharedMemory,
            indices,
            weights,
            routingProfile: null,
            slotManager: smallCache,
            coScheduler: null,
            hostArena: null,
            maxPcieTransfers: 8,
            minEffectiveVramSlots: 8);

        Assert.Equal(0, belowFloor.PcieTransferUniqueCount);
        Assert.Equal(2, belowFloor.CpuExecuteUniqueCount);

        using var adequateCache = new GpuResidentSlotManager(
            slotCount: 12,
            slotByteSize: 1024,
            allocateVram: false,
            SlotEvictionPolicy.Lru);

        var aboveFloor = splitter.PlanLayerBatch(
            layerIdx: 0,
            batchSize: 1,
            topK: 2,
            numExperts: 8,
            normTopK: true,
            isSpeculativeDraftBatch: false,
            routeTailSkipMinRank: 0,
            policy: TieringExecutionPolicy.GpuSharedMemory,
            indices,
            weights,
            routingProfile: null,
            slotManager: adequateCache,
            coScheduler: null,
            hostArena: null,
            maxPcieTransfers: 8,
            minEffectiveVramSlots: 8);

        Assert.Equal(2, aboveFloor.PcieTransferUniqueCount);
        Assert.Equal(0, aboveFloor.CpuExecuteUniqueCount);
    }

    [Theory]
    [InlineData(16384, false, 32768, 16384)]
    [InlineData(16384, false, 0, 16384)]
    [InlineData(16384, false, 2048, 2048)]
    [InlineData(4096, true, 2048, 4096)]
    [InlineData(65536, true, 32768, 65536)]
    public void ProgramServe_ResolveEffectiveServeContextLength_ClampsDefaultsSafely(
        int requestedCtx,
        bool userSpecifiedCtx,
        int modelCtxLen,
        int expected)
    {
        int resolved = Program.ResolveEffectiveServeContextLength(requestedCtx, userSpecifiedCtx, modelCtxLen);
        Assert.Equal(expected, resolved);
    }

    [Fact]
    public void ProgramServe_ResolveEffectiveServeKvPrecision_UpgradesLongPagedSessionsToQ8()
    {
        Assert.Equal(KvCachePrecision.Q8_0, Program.ResolveEffectiveServeKvPrecision(KvCachePrecision.Auto, false, 16384, isContinuousBatch: true));
        Assert.Equal(KvCachePrecision.Auto, Program.ResolveEffectiveServeKvPrecision(KvCachePrecision.Auto, false, 4096, isContinuousBatch: true));
        Assert.Equal(KvCachePrecision.Auto, Program.ResolveEffectiveServeKvPrecision(KvCachePrecision.Auto, false, 16384, isContinuousBatch: false));
        Assert.Equal(KvCachePrecision.Fp16, Program.ResolveEffectiveServeKvPrecision(KvCachePrecision.Fp16, true, 16384, isContinuousBatch: true));
    }
}
