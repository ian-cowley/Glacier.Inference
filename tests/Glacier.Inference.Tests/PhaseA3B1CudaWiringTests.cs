using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Inference.Tests;

[Collection("SequentialGpu")]
public sealed class PhaseA3B1CudaWiringTests
{
    private readonly ITestOutputHelper _output;

    public PhaseA3B1CudaWiringTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void PrefillPrecision_And_KvTierMode_Parse_And_Display()
    {
        Assert.True(PrefillAttentionPrecisionExtensions.TryParse("auto", out var p0));
        Assert.Equal(PrefillAttentionPrecision.Auto, p0);
        Assert.True(PrefillAttentionPrecisionExtensions.TryParse("fp16", out var p1));
        Assert.Equal(PrefillAttentionPrecision.Fp16, p1);
        Assert.True(PrefillAttentionPrecisionExtensions.TryParse("sage2", out var p2));
        Assert.Equal(PrefillAttentionPrecision.Sage2, p2);
        Assert.Equal("Sage2", p2.ToDisplayName());
        Assert.False(PrefillAttentionPrecisionExtensions.TryParse("invalid_mode", out _));

        Assert.True(KvTierModeExtensions.TryParse("vram", out var t0));
        Assert.Equal(KvTierMode.VramOnly, t0);
        Assert.True(KvTierModeExtensions.TryParse("ram-quest", out var t1));
        Assert.Equal(KvTierMode.RamQuest, t1);
        Assert.Equal("ram-quest", t1.ToDisplayName());
        Assert.False(KvTierModeExtensions.TryParse("bogus", out _));

        using var pool = RamTieredQsaKvPool.TryCreateForModel(layerCount: 4, headsKv: 2, headDim: 64, maxSeqLen: 1024, residentVramTokens: 256, precision: KvCachePrecision.TurboQuant3, pageSize: 128);
        Assert.NotNull(pool);
        var stats = pool!.GetQuestStats();
        Assert.Equal(4, stats.LayerCount);
        Assert.Equal(128, stats.PageSize);
        Assert.Equal(256, stats.ResidentVramTokens);
        Assert.Equal(0, stats.QuestPagesScored);
    }

    [Fact]
    public void Wht64_Transform_Cuda_Matches_Cpu_And_Is_Involution()
    {
        if (!GpuContext.IsSupported) return;

        int kCols = 256;
        int batch = 4;
        var rng = new Random(1337);
        float[] x = new float[batch * kCols];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

        float[] cpuOut = new float[x.Length];
        float[] cpuRoundtrip = new float[x.Length];
        for (int b = 0; b < batch; b++)
        {
            Strixe2Container.TransformWht64Cpu(x.AsSpan(b * kCols, kCols), cpuOut.AsSpan(b * kCols, kCols));
            Strixe2Container.TransformWht64Cpu(cpuOut.AsSpan(b * kCols, kCols), cpuRoundtrip.AsSpan(b * kCols, kCols));
        }

        for (int i = 0; i < x.Length; i++)
            Assert.InRange(MathF.Abs(cpuRoundtrip[i] - x[i]), 0f, 1e-5f);

        using var gpu = new GpuContext(0);
        using var exec = new CudaFlatQuantAndStrixe2(gpu);
        float[] gpuOut = new float[x.Length];
        exec.TransformWht64(x, gpuOut, kCols, batch);

        double cos = CosineSimilarity(cpuOut, gpuOut);
        float maxAbs = MaxAbsDiff(cpuOut, gpuOut);
        _output.WriteLine($"WHT-64 GPU vs CPU: cos={cos:F8}, maxAbs={maxAbs:E3}");
        Assert.True(cos >= 0.999999, $"Expected cos >= 0.999999, got {cos}");
        Assert.True(maxAbs <= 1e-5f, $"Expected maxAbs <= 1e-5, got {maxAbs}");
    }

    [Fact]
    public void Qwen2GpuModel_Sage2Prefill_And_PagedClasp_Match_Baseline_OnCuda()
    {
        if (!GpuContext.IsSupported) return;

        string path = WriteSyntheticDenseGguf(layers: 2, dim: 128, nHeads: 4, nHeadsKv: 2, headDim: 64, ffnDim: 256, vocab: 64);
        try
        {
            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            using var gpu = new GpuContext(0);
            using var model = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: KvCachePrecision.Fp16);

            int[] prompt = new int[16];
            for (int i = 0; i < prompt.Length; i++) prompt[i] = (i * 7 + 3) % 64;

            float[] logitsFp16 = new float[weights.VocabSize];
            model.PrefillPrecision = PrefillAttentionPrecision.Fp16;
            model.ResetKvCache();
            model.ForwardBatch(prompt, 0, logitsFp16, computeLogits: true);

            float[] logitsSage2 = new float[weights.VocabSize];
            model.PrefillPrecision = PrefillAttentionPrecision.Sage2;
            model.ResetKvCache();
            model.ForwardBatch(prompt, 0, logitsSage2, computeLogits: true);

            double cos = CosineSimilarity(logitsFp16, logitsSage2);
            _output.WriteLine($"Qwen2GpuModel Sage2 vs FP16 contiguous prefill (seq=16): cos={cos:F6}");
            Assert.All(logitsSage2, v => Assert.True(float.IsFinite(v)));
            Assert.True(cos >= 0.995, $"Expected Sage2 prefill cos >= 0.995, got {cos:F6}");

            // Verify paged Sage2 prefill + paged CLaSp trajectory & full-mask parity
            int blockSize = 16;
            int totalBlocks = 16;
            int layers = weights.BlockCount;
            long kvBytesPerBlock = (long)layers * weights.HeadCountKv * blockSize * weights.HeadDim * sizeof(ushort);
            IntPtr dKPool = gpu.AllocateDevice((nuint)((long)totalBlocks * kvBytesPerBlock));
            IntPtr dVPool = gpu.AllocateDevice((nuint)((long)totalBlocks * kvBytesPerBlock));
            IntPtr dBlockTable = gpu.AllocateDevice((nuint)(totalBlocks * sizeof(int)));
            try
            {
                int[] bt = new int[totalBlocks];
                for (int i = 0; i < totalBlocks; i++) bt[i] = i;
                unsafe
                {
                    fixed (int* pBt = bt)
                        gpu.CopyToDevice(dBlockTable, (IntPtr)pBt, (nuint)(totalBlocks * sizeof(int)));
                }

                float[] pagedFp16 = new float[weights.VocabSize];
                model.PrefillPrecision = PrefillAttentionPrecision.Fp16;
                model.ForwardPagedBatch(prompt, 0, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Fp16, pagedFp16, computeLogits: true);

                float[] pagedSage2 = new float[weights.VocabSize];
                model.PrefillPrecision = PrefillAttentionPrecision.Sage2;
                model.ForwardPagedBatch(prompt, 0, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Fp16, pagedSage2, computeLogits: true);

                double pagedCos = CosineSimilarity(pagedFp16, pagedSage2);
                _output.WriteLine($"Qwen2GpuModel Sage2 vs FP16 paged prefill (seq=16): cos={pagedCos:F6}");
                Assert.True(pagedCos >= 0.995, $"Expected paged Sage2 cos >= 0.995, got {pagedCos:F6}");

                // Paged CLaSp full-mask vs ForwardPagedToken parity
                float[] singleLogits = new float[weights.VocabSize];
                model.ForwardPagedToken(5, prompt.Length, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Fp16, singleLogits, computeLogits: true);

                float[] traj = new float[(layers + 1) * weights.EmbeddingLength];
                float[] trajLogits = new float[weights.VocabSize];
                model.ForwardCaptureLayerTrajectoryPaged(5, prompt.Length, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Fp16, traj, trajLogits);

                bool[] fullMask = [true, true];
                float[] fullSkipLogits = new float[weights.VocabSize];
                model.ForwardLayerSkipPaged(5, prompt.Length, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Fp16, fullMask, fullSkipLogits);

                bool[] halfMask = [true, false];
                float[] halfSkipLogits = new float[weights.VocabSize];
                model.ForwardLayerSkipPaged(5, prompt.Length, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Fp16, halfMask, halfSkipLogits);

                double trajCos = CosineSimilarity(singleLogits, trajLogits);
                double skipCos = CosineSimilarity(singleLogits, fullSkipLogits);
                _output.WriteLine($"Paged CLaSp trajCos={trajCos:F8}, fullMaskCos={skipCos:F8}");
                Assert.True(trajCos >= 0.999999);
                Assert.True(skipCos >= 0.999999);
                Assert.All(halfSkipLogits, v => Assert.True(float.IsFinite(v)));
            }
            finally
            {
                gpu.FreeDevice(dKPool);
                gpu.FreeDevice(dVPool);
                gpu.FreeDevice(dBlockTable);
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void Eagle3DraftProvider_Works_In_SpeculativeEngine_And_SidecarLoad()
    {
        int hidden = 64;
        int vocab = 32;
        var rng = new Random(42);
        float[] fusionW = new float[3 * hidden * hidden];
        float[] fusionB = new float[hidden];
        float[] lmHead = new float[vocab * hidden];
        for (int i = 0; i < fusionW.Length; i++) fusionW[i] = (float)((rng.NextDouble() - 0.5) * 0.2);
        for (int i = 0; i < fusionB.Length; i++) fusionB[i] = (float)((rng.NextDouble() - 0.5) * 0.1);
        for (int i = 0; i < lmHead.Length; i++) lmHead[i] = (float)((rng.NextDouble() - 0.5) * 0.3);

        var trunk = new StubHiddenStateSource(hidden, vocab);
        using var cpuDraft = Eagle3DraftProvider.FromWeights(trunk, hidden, vocab, fusionW, lmHead, fusionB, preferGpu: false);
        Assert.False(cpuDraft.IsGpuAccelerated);

        int[] history = [1, 2, 3, 4];
        int[] cpuTokens = new int[3];
        int nCpu = cpuDraft.Draft(history, 3, cpuTokens);
        Assert.Equal(3, nCpu);

        float[] cpuProbs = new float[3 * vocab];
        int[] cpuProbTokens = new int[3];
        var sampler = new Sampler(123);
        int nCpuP = cpuDraft.DraftWithProbabilities(history, history, 3, new SamplingOptions { Temperature = 0.8f }, sampler, vocab, cpuProbTokens, cpuProbs);
        Assert.Equal(3, nCpuP);

        if (GpuContext.IsSupported)
        {
            using var gpu = new GpuContext(0);
            using var gpuDraft = Eagle3DraftProvider.FromWeights(trunk, hidden, vocab, fusionW, lmHead, fusionB, preferGpu: true, gpu: gpu);
            Assert.True(gpuDraft.IsGpuAccelerated);

            int[] gpuTokens = new int[3];
            int nGpu = gpuDraft.Draft(history, 3, gpuTokens);
            Assert.Equal(3, nGpu);
            Assert.Equal(cpuTokens, gpuTokens);
            _output.WriteLine($"Eagle3DraftProvider GPU vs CPU greedy 3-step match: [{string.Join(", ", gpuTokens)}]");

            // Also test GGUF sidecar load roundtrip
            string sidecarPath = WriteSyntheticEagle3Sidecar(hidden, vocab, fusionW, fusionB, lmHead);
            string basePath = WriteSyntheticDenseGguf(layers: 1, dim: hidden, nHeads: 2, nHeadsKv: 2, headDim: 32, ffnDim: 128, vocab: vocab);
            try
            {
                using var baseGguf = GgufFile.Open(basePath);
                using var baseWeights = new ModelWeights(baseGguf);
                using var loaded = Eagle3DraftProvider.LoadFromSidecar(trunk, baseWeights, sidecarPath, preferGpu: true, gpu: gpu);
                int[] sidecarTokens = new int[3];
                Assert.Equal(3, loaded.Draft(history, 3, sidecarTokens));
                Assert.Equal(cpuTokens, sidecarTokens);
            }
            finally
            {
                if (File.Exists(sidecarPath)) File.Delete(sidecarPath);
                if (File.Exists(basePath)) File.Delete(basePath);
            }
        }
    }

    [Fact]
    public void Qwen2GpuModel_FlatQuant_And_Strixe2_ColdSlabs_Execute_EndToEnd_OnCuda()
    {
        if (!GpuContext.IsSupported) return;

        string prevSlab = Environment.GetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT") ?? "";
        Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", "4");
        string path = WriteSyntheticMoeGguf(layers: 1, dim: 128, nHeads: 4, nHeadsKv: 2, headDim: 32, expFfn: 128, expertCount: 4, topK: 2, vocab: 32);
        try
        {
            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            using var gpu = new GpuContext(0);
            using var model = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp16);

            Assert.True(model.UsesExpertSlabCache);

            // Attach orthogonal identity Kronecker P_L (8x8), P_R (16x16) so m*n = 128
            int m = 8, n = 16;
            float[] pL = new float[m * m];
            float[] pR = new float[n * n];
            for (int i = 0; i < m; i++) pL[i * m + i] = 1.0f;
            for (int i = 0; i < n; i++) pR[i * n + i] = 1.0f;
            model.AttachFlatQuantKronecker(m, n, pL, pR);
            Assert.True(model.IsFlatQuantEnabled);

            // Build synthetic STRIXE2 cold container covering all 4 experts of layer 0
            byte[] strixeBytes = BuildSyntheticStrixe2Layer(layerId: 0, dim: 128, interDim: 128, nTotal: 4, coldIds: [0u, 1u, 2u, 3u]);
            var container = Strixe2Container.Parse(strixeBytes);
            Assert.True(model.AttachStrixe2ColdLayer(0, container));

            float[] logits1 = new float[weights.VocabSize];
            float[] logits2 = new float[weights.VocabSize];
            // Step 0 triggers cold-miss STRIXE2 CPU + schedules async VRAM slab promotion
            model.Forward(1, 0, kvCache: null, logits: logits1);
            // Step 1..3 hit promoted STRIXE2 HTQ2 VRAM slabs on GPU!
            model.Forward(1, 1, kvCache: null, logits: logits2);
            model.Forward(1, 2, kvCache: null, logits: logits2);

            Assert.All(logits1, v => Assert.True(float.IsFinite(v)));
            Assert.All(logits2, v => Assert.True(float.IsFinite(v)));

            var stats = model.GetExpertSlabCacheStats();
            _output.WriteLine($"STRIXE2 slab stats: layers={stats.Strixe2ColdLayersRegistered}, htq2Hits={stats.Strixe2Htq2SlabHits}, totalHits={stats.Hits}, misses={stats.Misses}");
            Assert.Equal(1, stats.Strixe2ColdLayersRegistered);
            Assert.True(stats.Strixe2Htq2SlabHits > 0, "Expected STRIXE2 HTQ2 GPU slab hits after promotion.");
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", string.IsNullOrEmpty(prevSlab) ? null : prevSlab);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public unsafe void Qwen2GpuModel_Strixe2ColdDirectory_LoadsSafetensorsFactors_And_BatchedPrefill_MatchesSingleToken()
    {
        if (!GpuContext.IsSupported) return;

        string? prevSlab = Environment.GetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT");
        Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", "4");

        string path = WriteSyntheticMoeGguf(layers: 1, dim: 128, nHeads: 4, nHeadsKv: 2, headDim: 32, expFfn: 128, expertCount: 4, topK: 2, vocab: 32);
        string strixeDir = Path.Combine(Path.GetTempPath(), $"glacier_strixe2_dir_{Guid.NewGuid():N}");
        Directory.CreateDirectory(strixeDir);
        try
        {
            byte[] strixeBytes = BuildSyntheticStrixe2Layer(layerId: 0, dim: 128, interDim: 128, nTotal: 4, coldIds: [0u, 1u, 2u, 3u]);
            File.WriteAllBytes(Path.Combine(strixeDir, "layer_00_cold.strixe"), strixeBytes);

            // 1) Fail-fast guard: attaching FlatQuant-absorbed STRIXE2 without flatquant_factors.safetensors must throw!
            using (var ggufGuard = GgufFile.Open(path))
            using (var weightsGuard = new ModelWeights(ggufGuard))
            using (var gpuGuard = new GpuContext(0))
            using (var modelGuard = new Qwen2GpuModel(gpuGuard, weightsGuard, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp16))
            {
                Assert.Throws<InvalidOperationException>(() => modelGuard.AttachStrixe2ColdDirectory(strixeDir));
            }

            // 2) Write real orthogonal per-layer FlatQuant Kronecker factors (signed permutation: P^T P = I)
            int m = 8, n = 16;
            float[] pL = new float[m * m];
            float[] pR = new float[n * n];
            for (int i = 0; i < m; i++) pL[i * m + ((i + 3) % m)] = (i % 2 == 0) ? 1.0f : -1.0f;
            for (int i = 0; i < n; i++) pR[i * n + ((i + 5) % n)] = (i % 2 == 0) ? -1.0f : 1.0f;
            WriteMinimalSafetensors(
                Path.Combine(strixeDir, "flatquant_factors.safetensors"),
                ("blk.0.flatquant_ffn_pl.weight", [m, m], pL),
                ("blk.0.flatquant_ffn_pr.weight", [n, n], pR));

            int[] prompt = [1, 2, 3, 4];
            float[] singleLogits = new float[32];
            float[] batchLogits = new float[32];
            float[] singleHidden = new float[128];
            float[] batchHidden = new float[prompt.Length * 128];

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            using var gpu = new GpuContext(0);
            using var model = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp16, allocateContiguousKvCache: false);

            int attached = model.AttachStrixe2ColdDirectory(strixeDir);
            Assert.Equal(1, attached);
            Assert.True(model.IsFlatQuantEnabled);
            Assert.Equal(1, model.FlatQuantPerLayerCount);
            Assert.True(model.HasFlatQuantForLayer(0));

            int blockSize = 16;
            int totalBlocks = 4;
            var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, 1, 2, 32, 32, blockSize, KvCachePrecision.Fp16);
            IntPtr dK1 = gpu.AllocateDevice(kBytes);
            IntPtr dV1 = gpu.AllocateDevice(vBytes);
            IntPtr dK2 = gpu.AllocateDevice(kBytes);
            IntPtr dV2 = gpu.AllocateDevice(vBytes);
            IntPtr dBt = gpu.AllocateDevice((nuint)(4 * sizeof(int)));
            try
            {
                int[] bt = [0, 1, 2, 3];
                fixed (int* pBt = bt) gpu.CopyToDevice(dBt, (IntPtr)pBt, (nuint)(4 * sizeof(int)));

                // Warm all 4 STRIXE2 slabs into VRAM so BOTH single-token and batched prefill hit GPU STRIXE2 slabs!
                float[] warmLogits = new float[32];
                for (int t = 0; t < prompt.Length; t++)
                    model.ForwardPagedToken(prompt[t], t, dK1, dV1, dBt, blockSize, KvCachePrecision.Fp16, warmLogits);

                // Reset KV1 and run sequential ForwardPagedToken (hits STRIXE2 GPU slabs)
                CuDriver.Check(CuDriver.MemsetD8(dK1, 0, kBytes), "zeroK1");
                CuDriver.Check(CuDriver.MemsetD8(dV1, 0, vBytes), "zeroV1");
                for (int t = 0; t < prompt.Length; t++)
                    model.ForwardPagedToken(prompt[t], t, dK1, dV1, dBt, blockSize, KvCachePrecision.Fp16, t == prompt.Length - 1 ? singleLogits : Span<float>.Empty, computeLogits: t == prompt.Length - 1);
                model.CopyLastHiddenState(singleHidden);

                // Run batched ForwardPagedBatch (hits STRIXE2 GPU slabs inside LaunchMoeFfnBatch!)
                CuDriver.Check(CuDriver.MemsetD8(dK2, 0, kBytes), "zeroK2");
                CuDriver.Check(CuDriver.MemsetD8(dV2, 0, vBytes), "zeroV2");
                model.ForwardPagedBatch(prompt, 0, dK2, dV2, dBt, blockSize, KvCachePrecision.Fp16, batchLogits, computeLogits: true, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, batchHidden);

                double cosLogits = CosineSimilarity(singleLogits, batchLogits);
                double cosHidden = CosineSimilarity(singleHidden, batchHidden.AsSpan((prompt.Length - 1) * 128, 128));
                _output.WriteLine($"STRIXE2+FlatQuant batched prefill vs single-token: cosLogits={cosLogits:F8}, cosHidden={cosHidden:F8}");
                Assert.True(cosLogits > 0.9999, $"STRIXE2 batched prefill diverged from single-token! cosLogits={cosLogits}");
                Assert.True(cosHidden > 0.9999, $"Hidden state capture mismatch! cosHidden={cosHidden}");
            }
            finally
            {
                gpu.FreeDevice(dK1); gpu.FreeDevice(dV1);
                gpu.FreeDevice(dK2); gpu.FreeDevice(dV2);
                gpu.FreeDevice(dBt);
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", string.IsNullOrEmpty(prevSlab) ? null : prevSlab);
            if (File.Exists(path)) File.Delete(path);
            if (Directory.Exists(strixeDir)) Directory.Delete(strixeDir, recursive: true);
        }
    }

    private static void WriteMinimalSafetensors(string path, params (string Name, int[] Shape, float[] Data)[] tensors)
    {
        var sb = new StringBuilder();
        sb.Append('{');
        ulong off = 0;
        for (int i = 0; i < tensors.Length; i++)
        {
            var t = tensors[i];
            ulong len = (ulong)t.Data.Length * sizeof(float);
            if (i > 0) sb.Append(',');
            sb.Append($"\"{t.Name}\":{{\"dtype\":\"F32\",\"shape\":[{string.Join(',', t.Shape)}],\"data_offsets\":[{off},{off + len}]}}");
            off += len;
        }
        sb.Append('}');
        byte[] hdr = Encoding.UTF8.GetBytes(sb.ToString());
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs);
        bw.Write((ulong)hdr.Length);
        bw.Write(hdr);
        foreach (var t in tensors)
            bw.Write(MemoryMarshal.AsBytes(t.Data.AsSpan()));
    }

    private sealed class StubHiddenStateSource : IHiddenStateSource
    {
        private readonly int _dim;
        private readonly int _vocab;
        private readonly float[] _hidden;

        public StubHiddenStateSource(int dim, int vocab)
        {
            _dim = dim;
            _vocab = vocab;
            _hidden = new float[dim];
            for (int i = 0; i < dim; i++) _hidden[i] = MathF.Sin(i * 0.13f);
        }

        public int HiddenDim => _dim;
        public int VocabSize => _vocab;
        public bool SupportsHiddenStateCapture => true;
        public ReadOnlySpan<float> GetLastHiddenState() => _hidden;
        public void CopyTokenEmbedding(int tokenId, Span<float> destination)
        {
            for (int i = 0; i < _dim; i++) destination[i] = MathF.Cos((tokenId + 1) * 0.17f + i * 0.05f);
        }
        public void EnablePositionHistory() { }
        public bool TryGetHiddenStateAt(int position, Span<float> destination)
        {
            for (int i = 0; i < _dim; i++) destination[i] = MathF.Sin((position + 1) * 0.11f + i * 0.07f);
            return true;
        }
    }

    private static byte[] BuildSyntheticStrixe2Layer(uint layerId, int dim, int interDim, uint nTotal, uint[] coldIds)
    {
        int stride = Strixe2Container.ComputeExpertStrideBytes(dim, interDim);
        byte[] buf = new byte[Strixe2Container.HeaderPageBytes + coldIds.Length * stride];
        using (var ms = new MemoryStream(buf, writable: true))
        using (var bw = new BinaryWriter(ms, Encoding.ASCII, leaveOpen: true))
        {
            bw.Write(Encoding.ASCII.GetBytes("STRIXE2\0"));
            bw.Write(2u);
            bw.Write(layerId);
            bw.Write((uint)dim);
            bw.Write((uint)interDim);
            bw.Write(nTotal);
            bw.Write(nTotal - (uint)coldIds.Length);
            bw.Write((uint)coldIds.Length);
            bw.Write((uint)stride);
            bw.Write((ulong)Strixe2Container.HeaderPageBytes);
            bw.Write((ulong)Strixe2Container.HeaderPageBytes);
            bw.Write(Strixe2Container.FlagHasExpertIdMap | Strixe2Container.FlagFlatQuantAbsorbed);
            foreach (uint id in coldIds) bw.Write(id);
        }

        var rng = new Random(99);
        int gateBytes = Strixe2Container.ComputeMatrixPayloadBytes(interDim, dim);
        int downBytes = Strixe2Container.ComputeMatrixPayloadBytes(dim, interDim);
        float[] mat = new float[Math.Max(interDim * dim, dim * interDim)];
        for (int s = 0; s < coldIds.Length; s++)
        {
            int expertBase = Strixe2Container.HeaderPageBytes + s * stride;
            for (int m = 0; m < 3; m++)
            {
                int rows = m == 2 ? dim : interDim;
                int cols = m == 2 ? interDim : dim;
                for (int i = 0; i < rows * cols; i++) mat[i] = (float)((rng.NextDouble() - 0.5) * 0.25);
                int q2Len = rows * (cols >> 2);
                int scLen = rows * (cols >> 6) * sizeof(ushort);
                int off = m switch { 0 => expertBase, 1 => expertBase + gateBytes, _ => expertBase + 2 * gateBytes };
                Strixe2Container.PackHtq2Matrix(
                    mat.AsSpan(0, rows * cols),
                    rows,
                    cols,
                    buf.AsSpan(off, q2Len),
                    MemoryMarshal.Cast<byte, ushort>(buf.AsSpan(off + q2Len, scLen)));
            }
        }
        return buf;
    }

    private static string WriteSyntheticEagle3Sidecar(int hidden, int vocab, float[] fcW, float[] fcB, float[] lmHead)
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_eagle3_sidecar_{Guid.NewGuid():N}.gguf");
        var tensors = new (string Name, ulong[] Dims, float[] Data)[]
        {
            ("eagle3.fc.weight", [(ulong)(3 * hidden), (ulong)hidden], fcW),
            ("eagle3.fc.bias", [(ulong)hidden], fcB),
            ("lm_head.weight", [(ulong)hidden, (ulong)vocab], lmHead)
        };
        WriteMinimalGguf(path, "llama", 1, hidden, 2, 2, hidden / 2, hidden * 2, vocab, 0, 0, tensors);
        return path;
    }

    private static string WriteSyntheticDenseGguf(int layers, int dim, int nHeads, int nHeadsKv, int headDim, int ffnDim, int vocab)
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_a3_dense_{Guid.NewGuid():N}.gguf");
        var rng = new Random(77);
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;
        var list = new System.Collections.Generic.List<(string, ulong[], float[])>
        {
            ("token_embd.weight", [(ulong)dim, (ulong)vocab], RandF32(rng, vocab * dim, 0.2f)),
            ("output_norm.weight", [(ulong)dim], OnesF32(dim)),
            ("output.weight", [(ulong)dim, (ulong)vocab], RandF32(rng, vocab * dim, 0.2f))
        };
        for (int l = 0; l < layers; l++)
        {
            list.Add(($"blk.{l}.attn_norm.weight", [(ulong)dim], OnesF32(dim)));
            list.Add(($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], RandF32(rng, qDim * dim, 0.15f)));
            list.Add(($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], RandF32(rng, kvDim * dim, 0.15f)));
            list.Add(($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], RandF32(rng, kvDim * dim, 0.15f)));
            list.Add(($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], RandF32(rng, dim * qDim, 0.15f)));
            list.Add(($"blk.{l}.ffn_norm.weight", [(ulong)dim], OnesF32(dim)));
            list.Add(($"blk.{l}.ffn_gate.weight", [(ulong)dim, (ulong)ffnDim], RandF32(rng, ffnDim * dim, 0.15f)));
            list.Add(($"blk.{l}.ffn_up.weight", [(ulong)dim, (ulong)ffnDim], RandF32(rng, ffnDim * dim, 0.15f)));
            list.Add(($"blk.{l}.ffn_down.weight", [(ulong)ffnDim, (ulong)dim], RandF32(rng, dim * ffnDim, 0.15f)));
        }
        WriteMinimalGguf(path, "llama", layers, dim, nHeads, nHeadsKv, headDim, ffnDim, vocab, 0, 0, list.ToArray());
        return path;
    }

    private static string WriteSyntheticMoeGguf(int layers, int dim, int nHeads, int nHeadsKv, int headDim, int expFfn, int expertCount, int topK, int vocab)
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_b1_moe_{Guid.NewGuid():N}.gguf");
        var rng = new Random(123);
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;
        var list = new System.Collections.Generic.List<(string, ulong[], float[])>
        {
            ("token_embd.weight", [(ulong)dim, (ulong)vocab], RandF32(rng, vocab * dim, 0.2f)),
            ("output_norm.weight", [(ulong)dim], OnesF32(dim)),
            ("output.weight", [(ulong)dim, (ulong)vocab], RandF32(rng, vocab * dim, 0.2f))
        };
        for (int l = 0; l < layers; l++)
        {
            list.Add(($"blk.{l}.attn_norm.weight", [(ulong)dim], OnesF32(dim)));
            list.Add(($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], RandF32(rng, qDim * dim, 0.15f)));
            list.Add(($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], RandF32(rng, kvDim * dim, 0.15f)));
            list.Add(($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], RandF32(rng, kvDim * dim, 0.15f)));
            list.Add(($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], RandF32(rng, dim * qDim, 0.15f)));
            list.Add(($"blk.{l}.ffn_norm.weight", [(ulong)dim], OnesF32(dim)));
            list.Add(($"blk.{l}.ffn_gate_inp.weight", [(ulong)dim, (ulong)expertCount], RandF32(rng, expertCount * dim, 0.2f)));
            list.Add(($"blk.{l}.ffn_gate_exps.weight", [(ulong)dim, (ulong)expFfn, (ulong)expertCount], RandF32(rng, expertCount * expFfn * dim, 0.12f)));
            list.Add(($"blk.{l}.ffn_up_exps.weight", [(ulong)dim, (ulong)expFfn, (ulong)expertCount], RandF32(rng, expertCount * expFfn * dim, 0.12f)));
            list.Add(($"blk.{l}.ffn_down_exps.weight", [(ulong)expFfn, (ulong)dim, (ulong)expertCount], RandF32(rng, expertCount * dim * expFfn, 0.12f)));
        }
        WriteMinimalGguf(path, "qwen3moe", layers, dim, nHeads, nHeadsKv, headDim, expFfn, vocab, expertCount, topK, list.ToArray());
        return path;
    }

    private static void WriteMinimalGguf(
        string path,
        string arch,
        int layers,
        int dim,
        int nHeads,
        int nHeadsKv,
        int headDim,
        int ffnDim,
        int vocab,
        int expertCount,
        int topK,
        (string Name, ulong[] Dims, float[] Data)[] tensors)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);

        int kvCount = 10 + (expertCount > 0 ? 3 : 0);
        bw.Write(0x46554747u); // GGUF
        bw.Write(3u);
        bw.Write((ulong)tensors.Length);
        bw.Write((ulong)kvCount);

        WriteKvString(bw, "general.architecture", arch);
        WriteKvU32(bw, $"{arch}.block_count", (uint)layers);
        WriteKvU32(bw, $"{arch}.embedding_length", (uint)dim);
        WriteKvU32(bw, $"{arch}.feed_forward_length", (uint)ffnDim);
        WriteKvU32(bw, $"{arch}.attention.head_count", (uint)nHeads);
        WriteKvU32(bw, $"{arch}.attention.head_count_kv", (uint)nHeadsKv);
        WriteKvU32(bw, $"{arch}.attention.key_length", (uint)headDim);
        WriteKvU32(bw, $"{arch}.attention.value_length", (uint)headDim);
        WriteKvU32(bw, $"{arch}.context_length", 1024u);
        WriteKvF32(bw, $"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        if (expertCount > 0)
        {
            WriteKvU32(bw, $"{arch}.expert_count", (uint)expertCount);
            WriteKvU32(bw, $"{arch}.expert_used_count", (uint)topK);
            WriteKvU32(bw, $"{arch}.expert_feed_forward_length", (uint)ffnDim);
        }

        ulong offset = 0;
        foreach (var t in tensors)
        {
            WriteGgufString(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (ulong d in t.Dims) bw.Write(d);
            bw.Write((uint)GgufType.F32);
            bw.Write(offset);
            ulong bytes = (ulong)t.Data.Length * sizeof(float);
            offset = (offset + bytes + 31UL) & ~31UL;
        }

        long pos = fs.Position;
        long pad = ((pos + 31L) & ~31L) - pos;
        for (long i = 0; i < pad; i++) bw.Write((byte)0);

        long dataStart = fs.Position;
        ulong cur = 0;
        foreach (var t in tensors)
        {
            long target = dataStart + (long)cur;
            while (fs.Position < target) bw.Write((byte)0);
            bw.Write(MemoryMarshal.AsBytes(t.Data.AsSpan()));
            ulong bytes = (ulong)t.Data.Length * sizeof(float);
            cur = (cur + bytes + 31UL) & ~31UL;
        }
    }

    private static void WriteGgufString(BinaryWriter bw, string s)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(s);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }
    private static void WriteKvString(BinaryWriter bw, string key, string val)
    {
        WriteGgufString(bw, key);
        bw.Write(8u); // STRING
        WriteGgufString(bw, val);
    }
    private static void WriteKvU32(BinaryWriter bw, string key, uint val)
    {
        WriteGgufString(bw, key);
        bw.Write(4u); // UINT32
        bw.Write(val);
    }
    private static void WriteKvF32(BinaryWriter bw, string key, float val)
    {
        WriteGgufString(bw, key);
        bw.Write(6u); // FLOAT32
        bw.Write(val);
    }
    private static float[] RandF32(Random rng, int len, float scale)
    {
        float[] a = new float[len];
        for (int i = 0; i < len; i++) a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
        return a;
    }
    private static float[] OnesF32(int len)
    {
        float[] a = new float[len];
        Array.Fill(a, 1.0f);
        return a;
    }
    private static double CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-12);
    }
    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }
}
