namespace Glacier.Inference.Tests;

using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Vortice.Direct3D12;
using Xunit;
using Xunit.Abstractions;

[Collection("SequentialGpu")]
public sealed unsafe class RamTieredKvCacheTests : IDisposable
{
    private const ulong MiB = 1024UL * 1024;
    private const ulong GiB = 1024UL * 1024 * 1024;

    private readonly ITestOutputHelper _output;
    private readonly string _tempDir;

    public RamTieredKvCacheTests(ITestOutputHelper output)
    {
        _output = output;
        _tempDir = Path.Combine(Path.GetTempPath(), "GlacierRamTieredKv_" + Guid.NewGuid().ToString("N"));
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
    public void RamTieredQsaKvPool_FootprintMath_32K_128K_524K_1M_Meets8GbAnd12GbBudgets()
    {
        // Qwen4-35B-A3B geometry: 10 QSA attention layers, 2 KV heads, 256 head_dim, 2,051 max sparse cells/token
        const int qsaLayers = 10;
        const int headsKv = 2;
        const int headDim = 256;
        const int maxSparseWidth = 2051;
        const int residentWindow = 8192;

        int[] contexts = [32_768, 131_072, 524_288, 1_048_576];
        _output.WriteLine("=== Qwen4-35B-A3B (10 QSA layers, 2x256) KV Memory Budget Table ===");
        foreach (int ctxLen in contexts)
        {
            var fp16Full = RamTieredQsaKvPool.EstimateFootprint(qsaLayers, headsKv, headDim, ctxLen, ctxLen, maxSparseWidth, KvCachePrecision.Fp16);
            var q8Full = RamTieredQsaKvPool.EstimateFootprint(qsaLayers, headsKv, headDim, ctxLen, ctxLen, maxSparseWidth, KvCachePrecision.Q8_0);
            var q8Tiered = RamTieredQsaKvPool.EstimateFootprint(qsaLayers, headsKv, headDim, ctxLen, residentWindow, maxSparseWidth, KvCachePrecision.Q8_0);

            _output.WriteLine(
                $"Ctx={ctxLen,7}: FullVRAM_Fp16={fp16Full.FullVramEquivalentBytes / (double)GiB:F3} GiB | " +
                $"FullVRAM_Q8={q8Full.FullVramEquivalentBytes / (double)GiB:F3} GiB | " +
                $"TieredQ8(res={residentWindow}): VRAM={q8Tiered.TotalVramBytes / (double)MiB:F2} MiB (res={q8Tiered.ResidentVramBytes / (double)MiB:F2} + stg={q8Tiered.GpuStagingBytes / (double)MiB:F2}), " +
                $"HostRAM={q8Tiered.MaxHostRamBytes / (double)GiB:F3} GiB, Savings={q8Full.FullVramEquivalentBytes / (double)q8Tiered.TotalVramBytes:F1}x vs Q8 / {fp16Full.FullVramEquivalentBytes / (double)q8Tiered.TotalVramBytes:F1}x vs Fp16");

            // Tiered Q8_0 VRAM must remain < 96 MiB regardless of context length up to 1M
            Assert.True(q8Tiered.TotalVramBytes < 96L * (long)MiB);
            Assert.Equal(272L, q8Tiered.RowBytes);
            Assert.Equal(10_880L, q8Tiered.PerTokenAllLayersBytes);
        }

        // Exact 524K & 1M checks on 32 GB RAM machines
        var f524 = RamTieredQsaKvPool.EstimateFootprint(qsaLayers, headsKv, headDim, 524_288, residentWindow, maxSparseWidth, KvCachePrecision.Q8_0);
        Assert.Equal(5_704_253_440L, f524.MaxHostRamBytes); // 5.3125 GiB (vs 10.00 GiB FP16)
        Assert.True(f524.FullVramEquivalentBytes < 6L * (long)GiB);

        var f1m = RamTieredQsaKvPool.EstimateFootprint(qsaLayers, headsKv, headDim, 1_048_576, residentWindow, maxSparseWidth, KvCachePrecision.Q8_0);
        Assert.Equal(11_408_506_880L, f1m.MaxHostRamBytes); // 10.625 GiB (vs 20.00 GiB FP16)
    }

    [Fact]
    public void KvCachePrecisionAutoPolicy_SelectsFp16ShortAndQ8_0LongOrConstrainedRamVram()
    {
        // 1. Short context (4K / 16K) on roomy 64 GB RAM + 24 GB VRAM -> Fp16
        var shortRoomy = new Qwen3HybridD3D12Model.HybridKvAutoPolicyContext(
            MaxSeqLen: 8192,
            AttentionLayerCount: 10,
            HeadsKv: 2,
            HeadDim: 256,
            IsMoe: true,
            HasQsa: true,
            ModelAndPleBytes: 18UL * GiB,
            TotalPhysicalRamBytes: 64UL * GiB,
            AvailablePhysicalRamBytes: 40UL * GiB,
            SafeVramAvailableBytes: 20UL * GiB,
            IsUnifiedMemoryArchitecture: false);
        Assert.Equal(KvCachePrecision.Fp16, Qwen3HybridD3D12Model.ResolveAutoKvPrecision(shortRoomy));

        // 2. Long context (32K / 128K / 524K / 1M) on 32 GB RAM + 8 GB / 12 GB GPU -> Q8_0
        foreach (int ctxLen in new[] { 32_768, 131_072, 524_288, 1_048_576 })
        {
            var longCtx = shortRoomy with
            {
                MaxSeqLen = ctxLen,
                TotalPhysicalRamBytes = 32UL * GiB,
                AvailablePhysicalRamBytes = 24UL * GiB,
                SafeVramAvailableBytes = 6UL * GiB
            };
            Assert.Equal(KvCachePrecision.Q8_0, Qwen3HybridD3D12Model.ResolveAutoKvPrecision(longCtx));
        }

        // 3. Constrained 32 GB RAM with 16K MoE -> Q8_0
        var constrainedRam16k = shortRoomy with
        {
            MaxSeqLen = 16_384,
            TotalPhysicalRamBytes = 32UL * GiB,
            AvailablePhysicalRamBytes = 10UL * GiB,
            SafeVramAvailableBytes = 6UL * GiB
        };
        Assert.Equal(KvCachePrecision.Q8_0, Qwen3HybridD3D12Model.ResolveAutoKvPrecision(constrainedRam16k));

        // 4. Constrained 8 GB VRAM (e.g. 1.0 GiB safe VRAM left, 16K FP16 KV = 320 MiB > 256 MiB) -> Q8_0
        var constrainedVram = shortRoomy with
        {
            MaxSeqLen = 16_384,
            TotalPhysicalRamBytes = 64UL * GiB,
            AvailablePhysicalRamBytes = 48UL * GiB,
            SafeVramAvailableBytes = 1024UL * MiB
        };
        Assert.Equal(KvCachePrecision.Q8_0, Qwen3HybridD3D12Model.ResolveAutoKvPrecision(constrainedVram));
    }

    [Fact]
    public void ResolveQsaResidentPolicy_HonorsAutoCapAndExplicitOverrides()
    {
        // Short context fits in VRAM -> non-tiered
        var shortRes = Qwen3HybridD3D12Model.ResolveQsaResidentPolicy(
            maxSeqLen: 4096,
            qsaLayerCount: 10,
            headsKv: 2,
            headDim: 256,
            precision: KvCachePrecision.Q8_0,
            safeVramAvailableBytes: 6UL * GiB,
            explicitKvResidentTokens: null);
        Assert.False(shortRes.IsRamTiered);
        Assert.Equal(4096, shortRes.ResidentTokens);

        // 524K auto -> tiered with compact resident window <= 8192
        var longRes = Qwen3HybridD3D12Model.ResolveQsaResidentPolicy(
            maxSeqLen: 524_288,
            qsaLayerCount: 10,
            headsKv: 2,
            headDim: 256,
            precision: KvCachePrecision.Q8_0,
            safeVramAvailableBytes: 6UL * GiB,
            explicitKvResidentTokens: null);
        Assert.True(longRes.IsRamTiered);
        Assert.InRange(longRes.ResidentTokens, 2048, 8192);

        // Explicit 0 -> pure Host-RAM + GPU staging
        var zeroRes = Qwen3HybridD3D12Model.ResolveQsaResidentPolicy(
            maxSeqLen: 524_288,
            qsaLayerCount: 10,
            headsKv: 2,
            headDim: 256,
            precision: KvCachePrecision.Q8_0,
            safeVramAvailableBytes: 6UL * GiB,
            explicitKvResidentTokens: 0);
        Assert.True(zeroRes.IsRamTiered);
        Assert.Equal(0, zeroRes.ResidentTokens);

        // Explicit >= maxSeqLen -> non-tiered
        var fullRes = Qwen3HybridD3D12Model.ResolveQsaResidentPolicy(
            maxSeqLen: 32_768,
            qsaLayerCount: 10,
            headsKv: 2,
            headDim: 256,
            precision: KvCachePrecision.Q8_0,
            safeVramAvailableBytes: 6UL * GiB,
            explicitKvResidentTokens: 32_768);
        Assert.False(fullRes.IsRamTiered);
        Assert.Equal(32_768, fullRes.ResidentTokens);
    }

    [Theory]
    [InlineData(KvCachePrecision.Q8_0, 8)]
    [InlineData(KvCachePrecision.Q8_0, 64)]
    [InlineData(KvCachePrecision.Q8_0, 256)]
    [InlineData(KvCachePrecision.Fp16, 256)]
    [InlineData(KvCachePrecision.Q4_0, 256)]
    public void RamTieredQsaKvPool_EncodeDecode_And_SparseGatherMix_ParityAndRollback(KvCachePrecision precision, int headDim)
    {
        const int layers = 2;
        const int headsKv = 2;
        const int maxSeq = 256;
        const int residentTokens = 32;
        const int pageSize = 32;

        using var pool = new RamTieredQsaKvPool(layers, headsKv, headDim, maxSeq, residentTokens, precision, pageSize);

        var rng = new Random(42 + headDim + (int)precision);
        float[][] kTruth = new float[maxSeq][];
        float[][] vTruth = new float[maxSeq][];

        for (int pos = 0; pos < maxSeq; pos++)
        {
            kTruth[pos] = new float[headsKv * headDim];
            vTruth[pos] = new float[headsKv * headDim];
            for (int i = 0; i < headsKv * headDim; i++)
            {
                kTruth[pos][i] = (float)(rng.NextDouble() * 4.0 - 2.0);
                vTruth[pos][i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            }

            pool.StoreFloatToken(qsaLayer: 1, pos, kTruth[pos], vTruth[pos]);
            pool.MarkVramSlot(qsaLayer: 1, pos);
        }

        // Only [224..255] remain in the 32-slot VRAM ring; [0..223] are spilled in Host RAM
        Assert.False(pool.IsResidentInVram(1, 0, out _));
        Assert.False(pool.IsResidentInVram(1, 223, out _));
        Assert.True(pool.IsResidentInVram(1, 224, out int slot224));
        Assert.Equal(224 % residentTokens, slot224);

        int[] selected = [0, 31, 64, 150, 223, 224, 240, 255];
        uint[] encodedOut = new uint[selected.Length];
        int stageCap = 16;
        byte[] stageK = new byte[headsKv * stageCap * (int)pool.RowBytes];
        byte[] stageV = new byte[headsKv * stageCap * (int)pool.RowBytes];

        fixed (byte* pStgK = stageK, pStgV = stageV)
        {
            pool.GatherSparseSelection(1, selected, encodedOut, pStgK, pStgV, stageCap, out int spilledCount);

            Assert.Equal(5, spilledCount); // 0, 31, 64, 150, 223
            Assert.Equal(3L, pool.VramHitCount); // 224, 240, 255
            Assert.Equal(5L, pool.HostGatherCount);
            Assert.Equal(1L, pool.TotalGatherCalls);

            // Spilled IDs carry StagedIdBit, resident IDs carry raw ring slot
            for (int i = 0; i < 5; i++)
            {
                Assert.True((encodedOut[i] & RamTieredQsaKvPool.StagedIdBit) != 0);
                Assert.Equal((uint)i, encodedOut[i] & ~RamTieredQsaKvPool.StagedIdBit);
            }
            for (int i = 5; i < 8; i++)
            {
                Assert.True((encodedOut[i] & RamTieredQsaKvPool.StagedIdBit) == 0);
                Assert.Equal((uint)(selected[i] % residentTokens), encodedOut[i]);
            }

            // Decode gathered staging rows and verify numerical parity
            float maxTol = precision switch
            {
                KvCachePrecision.Q4_0 => 0.35f,
                KvCachePrecision.Q8_0 => 0.03f,
                KvCachePrecision.Fp16 => 0.005f,
                _ => 1e-5f
            };
            float[] decoded = new float[headDim];
            for (int sIdx = 0; sIdx < spilledCount; sIdx++)
            {
                int origPos = selected[sIdx];
                for (int h = 0; h < headsKv; h++)
                {
                    long rowByteOff = ((long)h * stageCap + sIdx) * pool.RowBytes;
                    var rowSpan = MemoryMarshal.Cast<byte, uint>(stageK.AsSpan((int)rowByteOff, (int)pool.RowBytes));
                    RamTieredQsaKvPool.DecodeRow(rowSpan, decoded, precision);
                    for (int d = 0; d < headDim; d++)
                    {
                        Assert.InRange(MathF.Abs(decoded[d] - kTruth[origPos][h * headDim + d]), 0f, maxTol);
                    }
                }
            }
        }

        // Speculative rollback invalidation must evict >= 240 from VRAM ring tracking while preserving Host RAM
        pool.InvalidateVramFromPosition(240);
        Assert.True(pool.IsResidentInVram(1, 239, out _));
        Assert.False(pool.IsResidentInVram(1, 240, out _));
        float[] kRead = new float[headsKv * headDim];
        float[] vRead = new float[headsKv * headDim];
        Assert.True(pool.TryReadDecodedToken(1, 240, kRead, vRead));
    }

    [Fact]
    public void D3D12_Q8KvAndTieredQsaShaders_CompileCleanly()
    {
        if (!D3D12Context.IsSupported) return;

        using var ctx = new D3D12Context();
        Assert.False(ctx.CompileShader(D3D12Shaders.KvCacheStoreQ8_0).IsEmpty);
        Assert.False(ctx.CompileShader(D3D12Shaders.Qwen3AttentionQ8_0).IsEmpty);
        Assert.False(ctx.CompileShader(D3D12Shaders.Qwen3SparseAttentionQ8_0).IsEmpty);
        Assert.False(ctx.CompileShader(D3D12Shaders.Qwen3SparseAttentionTieredFp32).IsEmpty);
        Assert.False(ctx.CompileShader(D3D12Shaders.Qwen3SparseAttentionTieredF16).IsEmpty);
        Assert.False(ctx.CompileShader(D3D12Shaders.Qwen3SparseAttentionTieredQ8_0).IsEmpty);
        Assert.False(ctx.CompileShader(D3D12Shaders.Qwen3SparseAttentionTieredQ4_0).IsEmpty);
    }

    [Fact]
    public void D3D12_Qwen4Exp_SingleToken_Q8AndRamTieredQsa_MatchCpuFp32AndFullVramFp16()
    {
        if (!D3D12Context.IsSupported) return;

        string modelPath = Path.Combine(_tempDir, "qwen4exp_ram_tiered.gguf");
        HostedTestGgufBuilder.BuildRealLayoutQwen4ExpGguf(modelPath);

        int[] tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

        using var ggufCpu = GgufFile.Open(modelPath);
        using var weightsCpu = new ModelWeights(ggufCpu);
        using var cpuModel = new Qwen3HybridModel(weightsCpu, maxSeqLen: 32, pleIoMode: PleIoMode.MemoryMapped);
        using var kvCpu = new KVCache(weightsCpu.BlockCount, weightsCpu.HeadCountKv, weightsCpu.HeadDim, 32, weightsCpu.ValueDim);

        using var ggufGpu = GgufFile.Open(modelPath);
        using var weightsGpu = new ModelWeights(ggufGpu);
        using var ctx = new D3D12Context();

        using var fullFp16 = new Qwen3HybridD3D12Model(ctx, weightsGpu, maxSeqLen: 32, tieredMoe: false, pleIoMode: PleIoMode.MemoryMapped, kvPrecision: KvCachePrecision.Fp16, kvResidentTokens: null);
        using var fullQ8 = new Qwen3HybridD3D12Model(ctx, weightsGpu, maxSeqLen: 32, tieredMoe: false, pleIoMode: PleIoMode.MemoryMapped, kvPrecision: KvCachePrecision.Q8_0, kvResidentTokens: null);
        using var tieredQ8 = new Qwen3HybridD3D12Model(ctx, weightsGpu, maxSeqLen: 32, tieredMoe: false, pleIoMode: PleIoMode.MemoryMapped, kvPrecision: KvCachePrecision.Q8_0, kvResidentTokens: 4);
        using var tieredZero = new Qwen3HybridD3D12Model(ctx, weightsGpu, maxSeqLen: 32, tieredMoe: false, pleIoMode: PleIoMode.MemoryMapped, kvPrecision: KvCachePrecision.Q8_0, kvResidentTokens: 0);
        using var tieredFp16 = new Qwen3HybridD3D12Model(ctx, weightsGpu, maxSeqLen: 32, tieredMoe: false, pleIoMode: PleIoMode.MemoryMapped, kvPrecision: KvCachePrecision.Fp16, kvResidentTokens: 4);

        Assert.Equal(KvCachePrecision.Fp16, fullFp16.KvPrecision);
        Assert.False(fullFp16.IsRamTieredQsa);

        Assert.Equal(KvCachePrecision.Q8_0, fullQ8.KvPrecision);
        Assert.False(fullQ8.IsRamTieredQsa);

        Assert.Equal(KvCachePrecision.Q8_0, tieredQ8.KvPrecision);
        Assert.True(tieredQ8.IsRamTieredQsa);
        Assert.Equal(4, tieredQ8.KvResidentTokens);
        Assert.NotNull(tieredQ8.RamTieredKvPool);
        Assert.True(tieredQ8.TotalKvCacheBytes < fullFp16.TotalKvCacheBytes);

        Assert.True(tieredZero.IsRamTieredQsa);
        Assert.Equal(0, tieredZero.KvResidentTokens);

        Assert.Equal(KvCachePrecision.Fp16, tieredFp16.KvPrecision);
        Assert.True(tieredFp16.IsRamTieredQsa);

        int vocab = weightsCpu.VocabSize;
        float[] cpuLogits = new float[vocab];
        float[] fp16Logits = new float[vocab];
        float[] q8Logits = new float[vocab];
        float[] tQ8Logits = new float[vocab];
        float[] tZeroLogits = new float[vocab];
        float[] tFp16Logits = new float[vocab];

        for (int pos = 0; pos < tokens.Length; pos++)
        {
            int tok = tokens[pos];
            cpuModel.Forward(tok, pos, kvCpu, cpuLogits, computeLogits: true);
            fullFp16.Forward(tok, pos, fp16Logits, computeLogits: true);
            fullQ8.Forward(tok, pos, q8Logits, computeLogits: true);
            tieredQ8.Forward(tok, pos, tQ8Logits, computeLogits: true);
            tieredZero.Forward(tok, pos, tZeroLogits, computeLogits: true);
            tieredFp16.Forward(tok, pos, tFp16Logits, computeLogits: true);

            AssertParity(cpuLogits, fp16Logits, 0.9999f, 5e-3f, $"fullFp16 pos={pos}");
            AssertParity(fp16Logits, q8Logits, 0.9999f, 5e-3f, $"fullQ8 pos={pos}");
            AssertParity(fp16Logits, tQ8Logits, 0.9999f, 5e-3f, $"tieredQ8 pos={pos}");
            AssertParity(fp16Logits, tZeroLogits, 0.9999f, 5e-3f, $"tieredZero pos={pos}");
            AssertParity(fp16Logits, tFp16Logits, 0.99999f, 1e-3f, $"tieredFp16 pos={pos}");
        }

        Assert.True(tieredQ8.RamTieredKvPool!.HostGatherCount > 0);
        Assert.True(tieredQ8.RamTieredKvPool.VramHitCount > 0);
        Assert.Equal(0L, tieredZero.RamTieredKvPool!.VramHitCount);
        Assert.True(tieredZero.RamTieredKvPool.HostGatherCount > 0);

        _output.WriteLine($"[Qwen4Exp 16-tok SingleToken] tieredQ8 hits={tieredQ8.RamTieredKvPool.VramHitCount}, hostGathers={tieredQ8.RamTieredKvPool.HostGatherCount}, hostAlloc={tieredQ8.RamTieredKvPool.AllocatedHostBytes}B");

        // 2. Batched Prefill + Post-Batch Decode + VerifyBatchLogits + RestoreRecurrentState parity (exercises Batch.cs + Qwen4Exp.cs hooks!)
        cpuModel.ResetState();
        kvCpu.Reset();
        fullFp16.ResetKvCache();
        tieredQ8.ResetKvCache();

        int[] batchPrompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        cpuModel.ForwardBatch(batchPrompt, 0, cpuLogits, kvCpu, computeLogits: true);
        fullFp16.ForwardBatch(batchPrompt, 0, fp16Logits, computeLogits: true);
        tieredQ8.ForwardBatch(batchPrompt, 0, tQ8Logits, computeLogits: true);

        AssertParity(cpuLogits, fp16Logits, 0.9999f, 5e-3f, "batch fullFp16");
        AssertParity(fp16Logits, tQ8Logits, 0.9999f, 5e-3f, "batch tieredQ8");

        // Decode 2 tokens past batch crossing both residentWindow=4 and QSA topK=4
        for (int step = 0; step < 2; step++)
        {
            int pos = batchPrompt.Length + step;
            int tok = 13 + step;
            cpuModel.Forward(tok, pos, kvCpu, cpuLogits, computeLogits: true);
            fullFp16.Forward(tok, pos, fp16Logits, computeLogits: true);
            tieredQ8.Forward(tok, pos, tQ8Logits, computeLogits: true);

            AssertParity(fp16Logits, tQ8Logits, 0.9999f, 5e-3f, $"post-batch decode pos={pos}");
        }

        // Snapshot + VerifyBatchLogits + RestoreRecurrentState rollback on RAM-tiered Q8_0
        byte[] snap = new byte[tieredQ8.StateSnapshotBytes];
        tieredQ8.SaveRecurrentState(snap);
        float[] verifyFlat = new float[2 * vocab];
        byte[][] perStep = [new byte[tieredQ8.StateSnapshotBytes], new byte[tieredQ8.StateSnapshotBytes]];
        tieredQ8.VerifyBatchLogits([15, 16], 14, verifyFlat, vocab, perStep);

        tieredQ8.RestoreRecurrentState(perStep[0]);
        tieredQ8.Forward(17, 15, tQ8Logits, computeLogits: true);

        fullFp16.ResetKvCache();
        fullFp16.ForwardBatch([.. batchPrompt, 13, 14, 15], 0, Span<float>.Empty, computeLogits: false);
        fullFp16.Forward(17, 15, fp16Logits, computeLogits: true);
        AssertParity(fp16Logits, tQ8Logits, 0.9999f, 5e-3f, "rollback post-VerifyBatchLogits tieredQ8");
    }

    [Fact]
    public void D3D12_3Needle_LongContext_Q8TieredQsa_Vs_FullVramFp16_ParityAndRtx4060Benchmark()
    {
        if (!D3D12Context.IsSupported) return;

        // Exact Qwen4-35B-A3B QSA attention dimensions: 32 Q heads, 2 KV heads, 256 head_dim, 2,051 selected cells
        const int nHeadsQ = 32;
        const int nHeadsKv = 2;
        const int headDim = 256;
        const int selectedCount = 2051;
        const int residentWindow = 8192;
        const int benchIters = 100;

        using var ctx = new D3D12Context();
        _output.WriteLine($"GPU Device: {ctx.DeviceName} (DedicatedVRAM={ctx.DedicatedVideoMemory / (double)GiB:F2} GiB)");

        // Compile standard F16 sparse attention + tiered Q8_0 sparse attention
        var stdParams = new RootParameter[]
        {
            new(new RootConstants(0, 0, 6), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
        };
        using var sigStd = ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, stdParams));
        using var psoStdF16 = ctx.CreatePipelineState(sigStd, ctx.CompileShader(D3D12Shaders.Qwen3SparseAttentionF16));

        var tieredParams = new RootParameter[]
        {
            new(new RootConstants(0, 0, 7), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
        };
        using var sigTiered = ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, tieredParams));
        using var psoTieredQ8 = ctx.CreatePipelineState(sigTiered, ctx.CompileShader(D3D12Shaders.Qwen3SparseAttentionTieredQ8_0));

        uint* stdC = stackalloc uint[6];
        uint* pTrC = stackalloc uint[7];

        // 1. 3-Needle Verification across 32K, 128K, 524K, and 1M contexts
        foreach (int seqLen in new[] { 32_768, 131_072, 524_288, 1_048_576 })
        {
            bool runFullVramFp16Baseline = seqLen <= 131_072; // 524K/1M 10-layer Full-VRAM Fp16 exceeds 8 GB GPU VRAM
            int[] needlePositions = [seqLen / 20, seqLen / 2, seqLen - 256]; // Early (spilled), Middle (spilled), Late (resident)
            int[] needleBasisDims = [17, 73, 191];

            using var pool = new RamTieredQsaKvPool(
                layerCount: 1,
                headsKv: nHeadsKv,
                headDim: headDim,
                maxSeqLen: seqLen,
                residentVramTokens: residentWindow,
                precision: KvCachePrecision.Q8_0);

            // Build sparse selection of 2,051 unique cells spread across [0, seqLen): 2 spilled needles + 1,548 spilled distractors + 1 resident needle + 500 resident distractors
            int[] selectedIds = new int[selectedCount];
            var usedIds = new System.Collections.Generic.HashSet<int>(selectedCount);
            int idx = 0;
            usedIds.Add(needlePositions[0]);
            selectedIds[idx++] = needlePositions[0];
            usedIds.Add(needlePositions[1]);
            selectedIds[idx++] = needlePositions[1];
            int spilledSpan = seqLen - residentWindow;
            int spilledStride = Math.Max(13, spilledSpan / 1600);
            int spilledCursor = 11;
            for (int i = 0; i < 1548; i++)
            {
                while (!usedIds.Add(spilledCursor))
                {
                    spilledCursor = (spilledCursor + 1) % spilledSpan;
                }
                selectedIds[idx++] = spilledCursor;
                spilledCursor = (spilledCursor + spilledStride) % spilledSpan;
            }
            usedIds.Add(needlePositions[2]);
            selectedIds[idx++] = needlePositions[2];
            int resCursor = seqLen - residentWindow + 7;
            for (int i = 0; i < 500; i++)
            {
                while (!usedIds.Add(resCursor))
                {
                    resCursor = (seqLen - residentWindow) + ((resCursor - (seqLen - residentWindow) + 13) % residentWindow);
                }
                selectedIds[idx++] = resCursor;
                resCursor = (seqLen - residentWindow) + ((resCursor - (seqLen - residentWindow) + 13) % residentWindow);
            }
            Assert.Equal(selectedCount, idx);
            Array.Sort(selectedIds);

            // Prepare Host-RAM pool + CPU FP32 reference + optional Full-VRAM FP16 baseline
            var rng = new Random(seqLen);
            float[] kRow = new float[nHeadsKv * headDim];
            float[] vRow = new float[nHeadsKv * headDim];
            float[] qVec = new float[nHeadsQ * headDim];
            float[] cpuRefOut = new float[nHeadsQ * headDim];

            for (int h = 0; h < nHeadsQ; h++)
            {
                for (int d = 0; d < headDim; d++) qVec[h * headDim + d] = (float)(rng.NextDouble() * 0.1 - 0.05);
                for (int n = 0; n < 3; n++) qVec[h * headDim + needleBasisDims[n]] = 16.0f;
            }

            RamTieredQsaKvPool.GetRowLayout(headDim, KvCachePrecision.Fp16, out int f16RowUints, out _);
            RamTieredQsaKvPool.GetRowLayout(headDim, KvCachePrecision.Q8_0, out int q8RowUints, out long q8RowBytes);

            ulong resQ8Bytes = Qwen3HybridD3D12Model.ComputeHybridKvLayerBytes(nHeadsKv, headDim, residentWindow, KvCachePrecision.Q8_0);
            using var dResQ8K = ctx.CreateDeviceBuffer(resQ8Bytes);
            using var dResQ8V = ctx.CreateDeviceBuffer(resQ8Bytes);

            ulong stgQ8Bytes = (ulong)nHeadsKv * (ulong)selectedCount * (ulong)q8RowBytes;
            using var dStgQ8K = ctx.CreateDeviceBuffer(stgQ8Bytes);
            using var dStgQ8V = ctx.CreateDeviceBuffer(stgQ8Bytes);
            using var upStgQ8K = ctx.CreateUploadBuffer(stgQ8Bytes);
            using var upStgQ8V = ctx.CreateUploadBuffer(stgQ8Bytes);
            void* pUpStgK = null; void* pUpStgV = null;
            upStgQ8K.Map(0, null, &pUpStgK);
            upStgQ8V.Map(0, null, &pUpStgV);

            ID3D12Resource? dFullF16K = null;
            ID3D12Resource? dFullF16V = null;
            uint[]? fullF16KHost = null;
            uint[]? fullF16VHost = null;
            if (runFullVramFp16Baseline)
            {
                ulong fullF16LayerBytes = Qwen3HybridD3D12Model.ComputeHybridKvLayerBytes(nHeadsKv, headDim, seqLen, KvCachePrecision.Fp16);
                dFullF16K = ctx.CreateDeviceBuffer(fullF16LayerBytes);
                dFullF16V = ctx.CreateDeviceBuffer(fullF16LayerBytes);
                fullF16KHost = new uint[nHeadsKv * seqLen * f16RowUints];
                fullF16VHost = new uint[nHeadsKv * seqLen * f16RowUints];
            }

            uint[] resQ8KHost = new uint[nHeadsKv * residentWindow * q8RowUints];
            uint[] resQ8VHost = new uint[nHeadsKv * residentWindow * q8RowUints];
            uint[] rowF16Buf = new uint[f16RowUints];
            uint[] rowQ8Buf = new uint[q8RowUints];

            // Accumulate CPU FP32 exact online-softmax reference while populating cells
            float scale = 1.0f / MathF.Sqrt(headDim);
            float[] cpuM = new float[nHeadsQ];
            float[] cpuL = new float[nHeadsQ];
            Array.Fill(cpuM, -1e30f);

            for (int si = 0; si < selectedCount; si++)
            {
                int pos = selectedIds[si];
                int needleIdx = Array.IndexOf(needlePositions, pos);
                for (int h = 0; h < nHeadsKv; h++)
                {
                    for (int d = 0; d < headDim; d++)
                    {
                        kRow[h * headDim + d] = (float)(rng.NextDouble() * 0.4 - 0.2);
                        vRow[h * headDim + d] = (float)(rng.NextDouble() * 0.4 - 0.2);
                    }
                    if (needleIdx >= 0)
                    {
                        kRow[h * headDim + needleBasisDims[needleIdx]] = 16.0f;
                        vRow[h * headDim + 0] = (needleIdx + 1) * 10.0f;
                        vRow[h * headDim + 1] = -needleIdx * 5.0f;
                    }

                    if (fullF16KHost != null && fullF16VHost != null)
                    {
                        RamTieredQsaKvPool.EncodeRow(kRow.AsSpan(h * headDim, headDim), rowF16Buf, KvCachePrecision.Fp16);
                        Array.Copy(rowF16Buf, 0, fullF16KHost, (h * seqLen + pos) * f16RowUints, f16RowUints);
                        RamTieredQsaKvPool.EncodeRow(vRow.AsSpan(h * headDim, headDim), rowF16Buf, KvCachePrecision.Fp16);
                        Array.Copy(rowF16Buf, 0, fullF16VHost, (h * seqLen + pos) * f16RowUints, f16RowUints);
                    }

                    if (pos >= seqLen - residentWindow)
                    {
                        int rSlot = pos % residentWindow;
                        RamTieredQsaKvPool.EncodeRow(kRow.AsSpan(h * headDim, headDim), rowQ8Buf, KvCachePrecision.Q8_0);
                        Array.Copy(rowQ8Buf, 0, resQ8KHost, (h * residentWindow + rSlot) * q8RowUints, q8RowUints);
                        RamTieredQsaKvPool.EncodeRow(vRow.AsSpan(h * headDim, headDim), rowQ8Buf, KvCachePrecision.Q8_0);
                        Array.Copy(rowQ8Buf, 0, resQ8VHost, (h * residentWindow + rSlot) * q8RowUints, q8RowUints);
                    }
                }

                // Update CPU FP32 online softmax reference
                int groupSize = nHeadsQ / nHeadsKv;
                for (int qh = 0; qh < nHeadsQ; qh++)
                {
                    int kvh = qh / groupSize;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++)
                        dot += qVec[qh * headDim + d] * kRow[kvh * headDim + d];
                    float st = dot * scale;
                    float mNew = MathF.Max(cpuM[qh], st);
                    float alpha = MathF.Exp(cpuM[qh] - mNew);
                    float wt = MathF.Exp(st - mNew);
                    for (int d = 0; d < headDim; d++)
                        cpuRefOut[qh * headDim + d] = cpuRefOut[qh * headDim + d] * alpha + wt * vRow[kvh * headDim + d];
                    cpuL[qh] = cpuL[qh] * alpha + wt;
                    cpuM[qh] = mNew;
                }

                pool.StoreFloatToken(0, pos, kRow, vRow);
                if (pos >= seqLen - residentWindow)
                {
                    pool.MarkVramSlot(0, pos);
                }
            }
            for (int qh = 0; qh < nHeadsQ; qh++)
            {
                float invL = cpuL[qh] > 0f ? 1.0f / cpuL[qh] : 0f;
                for (int d = 0; d < headDim; d++) cpuRefOut[qh * headDim + d] *= invL;
            }

            ctx.CopyToDevice(dResQ8K, MemoryMarshal.AsBytes(resQ8KHost.AsSpan()));
            ctx.CopyToDevice(dResQ8V, MemoryMarshal.AsBytes(resQ8VHost.AsSpan()));

            using var dQ = ctx.CreateDeviceBuffer((ulong)(nHeadsQ * headDim * sizeof(float)));
            using var dOutTiered = ctx.CreateDeviceBuffer((ulong)(nHeadsQ * headDim * sizeof(float)));
            ctx.CopyToDevice(dQ, MemoryMarshal.AsBytes(qVec.AsSpan()));

            using var dTieredIds = ctx.CreateDeviceBuffer((ulong)(selectedCount * sizeof(uint)));
            using var upTieredIds = ctx.CreateUploadBuffer((ulong)(selectedCount * sizeof(uint)));
            void* pUpIds = null;
            upTieredIds.Map(0, null, &pUpIds);

            double stdLayerMs = 0.0;
            float[]? outF16 = null;
            if (runFullVramFp16Baseline && dFullF16K != null && dFullF16V != null && fullF16KHost != null && fullF16VHost != null)
            {
                ctx.CopyToDevice(dFullF16K, MemoryMarshal.AsBytes(fullF16KHost.AsSpan()));
                ctx.CopyToDevice(dFullF16V, MemoryMarshal.AsBytes(fullF16VHost.AsSpan()));

                using var dOutF16 = ctx.CreateDeviceBuffer((ulong)(nHeadsQ * headDim * sizeof(float)));
                using var dStdIds = ctx.CreateDeviceBuffer((ulong)(selectedCount * sizeof(uint)));
                uint[] stdIdsU32 = Array.ConvertAll(selectedIds, x => (uint)x);
                ctx.CopyToDevice(dStdIds, MemoryMarshal.AsBytes(stdIdsU32.AsSpan()));

                ctx.BeginCommands();
                var cmdStd = ctx.CommandList;
                cmdStd.ResourceBarrierTransition(dStdIds, ResourceStates.Common, ResourceStates.NonPixelShaderResource);
                cmdStd.SetComputeRootSignature(sigStd);
                cmdStd.SetPipelineState(psoStdF16);
                stdC[0] = nHeadsQ; stdC[1] = nHeadsKv; stdC[2] = headDim; stdC[3] = (uint)seqLen; stdC[4] = selectedCount;
                *(float*)&stdC[5] = scale;
                cmdStd.SetComputeRoot32BitConstants(0, 6, (IntPtr)stdC, 0);
                cmdStd.SetComputeRootShaderResourceView(1, dStdIds.GPUVirtualAddress);
                cmdStd.SetComputeRootUnorderedAccessView(2, dQ.GPUVirtualAddress);
                cmdStd.SetComputeRootUnorderedAccessView(3, dFullF16K.GPUVirtualAddress);
                cmdStd.SetComputeRootUnorderedAccessView(4, dFullF16V.GPUVirtualAddress);
                cmdStd.SetComputeRootUnorderedAccessView(5, dOutF16.GPUVirtualAddress);
                cmdStd.Dispatch(nHeadsQ, 1, 1);
                ctx.EndCommandsAndExecute();
                ctx.Synchronize();

                var swStd = Stopwatch.StartNew();
                for (int it = 0; it < benchIters; it++)
                {
                    ctx.BeginCommands();
                    cmdStd = ctx.CommandList;
                    cmdStd.SetComputeRootSignature(sigStd);
                    cmdStd.SetPipelineState(psoStdF16);
                    cmdStd.SetComputeRoot32BitConstants(0, 6, (IntPtr)stdC, 0);
                    cmdStd.SetComputeRootShaderResourceView(1, dStdIds.GPUVirtualAddress);
                    cmdStd.SetComputeRootUnorderedAccessView(2, dQ.GPUVirtualAddress);
                    cmdStd.SetComputeRootUnorderedAccessView(3, dFullF16K.GPUVirtualAddress);
                    cmdStd.SetComputeRootUnorderedAccessView(4, dFullF16V.GPUVirtualAddress);
                    cmdStd.SetComputeRootUnorderedAccessView(5, dOutF16.GPUVirtualAddress);
                    cmdStd.Dispatch(nHeadsQ, 1, 1);
                    ctx.EndCommandsAndExecute();
                    ctx.Synchronize();
                }
                swStd.Stop();
                stdLayerMs = swStd.Elapsed.TotalMilliseconds / benchIters;
                var drrStd = ctx.Device.DeviceRemovedReason;
                if (drrStd.Failure)
                    throw new InvalidOperationException($"StdF16 DeviceRemovedReason={drrStd}");

                outF16 = new float[nHeadsQ * headDim];
                ctx.CopyToHost(MemoryMarshal.AsBytes(outF16.AsSpan()), dOutF16, (ulong)(outF16.Length * sizeof(float)));
            }
            dFullF16K?.Dispose();
            dFullF16V?.Dispose();

            // Warmup & Benchmark Tiered Q8_0 Sparse Attention (Host Gather -> Upload -> CopyBufferRegion -> Shader)
            bool idsInSrv = false;
            bool stgInSrv = false;
            int lastSpilled = 0;
            pTrC[0] = nHeadsQ; pTrC[1] = nHeadsKv; pTrC[2] = headDim; pTrC[3] = residentWindow; pTrC[4] = selectedCount; pTrC[5] = selectedCount;
            *(float*)&pTrC[6] = scale;

            var swTiered = new Stopwatch();
            for (int it = -1; it < benchIters; it++)
            {
                if (it == 0)
                {
                    Assert.Equal(1550, lastSpilled);
                    swTiered.Start();
                }

                pool.GatherSparseSelection(
                    0,
                    selectedIds,
                    new Span<uint>((uint*)pUpIds, selectedCount),
                    (byte*)pUpStgK,
                    (byte*)pUpStgV,
                    selectedCount,
                    out lastSpilled);

                ctx.BeginCommands();
                var cmd = ctx.CommandList;
                cmd.ResourceBarrierTransition(dTieredIds, idsInSrv ? ResourceStates.NonPixelShaderResource : ResourceStates.Common, ResourceStates.CopyDest);
                cmd.CopyBufferRegion(dTieredIds, 0, upTieredIds, 0, (ulong)(selectedCount * sizeof(uint)));
                cmd.ResourceBarrierTransition(dTieredIds, ResourceStates.CopyDest, ResourceStates.NonPixelShaderResource);
                idsInSrv = true;

                if (lastSpilled > 0)
                {
                    ulong headStride = (ulong)selectedCount * (ulong)q8RowBytes;
                    ulong copyBytes = (ulong)lastSpilled * (ulong)q8RowBytes;
                    var stgPrev = stgInSrv ? ResourceStates.NonPixelShaderResource : ResourceStates.Common;
                    cmd.ResourceBarrierTransition(dStgQ8K, stgPrev, ResourceStates.CopyDest);
                    cmd.ResourceBarrierTransition(dStgQ8V, stgPrev, ResourceStates.CopyDest);
                    for (int h = 0; h < nHeadsKv; h++)
                    {
                        ulong off = (ulong)h * headStride;
                        cmd.CopyBufferRegion(dStgQ8K, off, upStgQ8K, off, copyBytes);
                        cmd.CopyBufferRegion(dStgQ8V, off, upStgQ8V, off, copyBytes);
                    }
                    cmd.ResourceBarrierTransition(dStgQ8K, ResourceStates.CopyDest, ResourceStates.NonPixelShaderResource);
                    cmd.ResourceBarrierTransition(dStgQ8V, ResourceStates.CopyDest, ResourceStates.NonPixelShaderResource);
                    stgInSrv = true;
                }

                cmd.SetComputeRootSignature(sigTiered);
                cmd.SetPipelineState(psoTieredQ8);
                cmd.SetComputeRoot32BitConstants(0, 7, (IntPtr)pTrC, 0);
                cmd.SetComputeRootShaderResourceView(1, dTieredIds.GPUVirtualAddress);
                cmd.SetComputeRootShaderResourceView(2, dStgQ8K.GPUVirtualAddress);
                cmd.SetComputeRootShaderResourceView(3, dStgQ8V.GPUVirtualAddress);
                cmd.SetComputeRootUnorderedAccessView(4, dQ.GPUVirtualAddress);
                cmd.SetComputeRootUnorderedAccessView(5, dResQ8K.GPUVirtualAddress);
                cmd.SetComputeRootUnorderedAccessView(6, dResQ8V.GPUVirtualAddress);
                cmd.SetComputeRootUnorderedAccessView(7, dOutTiered.GPUVirtualAddress);
                cmd.Dispatch(nHeadsQ, 1, 1);
                ctx.EndCommandsAndExecute();
                ctx.Synchronize();
                var drr = ctx.Device.DeviceRemovedReason;
                if (drr.Failure)
                    throw new InvalidOperationException($"TieredQ8 iter={it} DeviceRemovedReason={drr}");
            }
            swTiered.Stop();
            double tieredLayerMs = swTiered.Elapsed.TotalMilliseconds / benchIters;

            // Read back and verify 3-needle parity against CPU FP32 (and Full-VRAM Fp16 when available)
            float[] outTiered = new float[nHeadsQ * headDim];
            ctx.CopyToHost(MemoryMarshal.AsBytes(outTiered.AsSpan()), dOutTiered, (ulong)(outTiered.Length * sizeof(float)));

            (float cosCpu, float maxAbsCpu) = ComputeCosineAndMaxAbs(cpuRefOut, outTiered);
            Assert.InRange(outTiered[0], 18.5f, 21.5f);
            Assert.InRange(outTiered[1], -5.8f, -4.2f);
            Assert.True(cosCpu > 0.9999f, $"Ctx={seqLen}: cosine vs CPU FP32 {cosCpu} <= 0.9999");
            Assert.True(maxAbsCpu < 0.15f, $"Ctx={seqLen}: maxAbs vs CPU FP32 {maxAbsCpu} >= 0.15"); // < 0.75% relative on 20.0 needle output (<= 1 Q8_0 LSB at scale 30/127)

            string f16Report = "FullVRAM_Fp16=OOM-skipped(>8GB)";
            if (outF16 != null)
            {
                (float cosF16, float maxAbsF16) = ComputeCosineAndMaxAbs(outF16, outTiered);
                Assert.True(cosF16 > 0.9999f, $"Ctx={seqLen}: cosine vs Fp16 {cosF16} <= 0.9999");
                Assert.True(maxAbsF16 < 0.15f, $"Ctx={seqLen}: maxAbs vs Fp16 {maxAbsF16} >= 0.15");
                f16Report = $"CosVsFp16={cosF16:F6} MaxAbsVsFp16={maxAbsF16:F5} FullVRAM_Fp16={stdLayerMs:F3} ms/layer ({stdLayerMs * 10:F2} ms/10L)";
            }

            upTieredIds.Unmap(0);
            upStgQ8K.Unmap(0);
            upStgQ8V.Unmap(0);

            _output.WriteLine(
                $"[RTX 4060 3-Needle Ctx={seqLen,7}] 3/3 Needles OK | CosVsFp32={cosCpu:F6} MaxAbsVsFp32={maxAbsCpu:F5} | {f16Report} | " +
                $"Tiered_Q8(Gather+PCIe+Attn)={tieredLayerMs:F3} ms/layer ({tieredLayerMs * 10:F2} ms/10L) | HostPool={pool.AllocatedHostBytes / (double)MiB:F1} MiB ({pool.AllocatedPageCount} pages)");
        }
    }

    private static (float Cosine, float MaxAbs) ComputeCosineAndMaxAbs(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        float maxAbs = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            double va = a[i];
            double vb = b[i];
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
            float diff = MathF.Abs(a[i] - b[i]);
            if (diff > maxAbs) maxAbs = diff;
        }
        float cos = (na > 0 && nb > 0) ? (float)(dot / (Math.Sqrt(na) * Math.Sqrt(nb))) : 0f;
        return (cos, maxAbs);
    }

    private static void AssertParity(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float minCosine, float maxAbsTol, string label)
    {
        (float cos, float maxAbs) = ComputeCosineAndMaxAbs(expected, actual);
        Assert.True(cos >= minCosine, $"{label}: cosine {cos:F6} < {minCosine}");
        Assert.True(maxAbs <= maxAbsTol, $"{label}: maxAbs {maxAbs:F6} > {maxAbsTol}");
        Assert.Equal(ArgMax(expected), ArgMax(actual));
    }

    private static int ArgMax(ReadOnlySpan<float> v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++)
            if (v[i] > v[best]) best = i;
        return best;
    }
}
