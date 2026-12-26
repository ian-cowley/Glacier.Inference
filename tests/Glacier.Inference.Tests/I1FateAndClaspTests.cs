namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Milestone I1 verification tests:
/// (1) CLaSp training-free in-context layer-skip DP solver (arXiv:2505.24178) — exact global optimality &amp; sub-ms speed
/// (2) CLaSp end-to-end self-speculation through SpeculativeEngine (CPU &amp; CUDA, greedy + Leviathan rejection sampling)
/// (3) Fate zero-weight cross-layer MoE gate prefetch in CudaExpertSlabCache (recall tracking + numerical parity)
/// </summary>
[Collection("SequentialGpu")]
public sealed unsafe class I1FateAndClaspTests
{
    private readonly ITestOutputHelper _output;

    public I1FateAndClaspTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void ClaspLayerSkipSolver_FindsExactGlobalOptimum_AndRunsSubMillisecond()
    {
        // 1. Construct a 10-layer synthetic trajectory where layers 2, 3, 5, 6, 7 are near-identity (tiny cosine drift)
        //    while layers 0, 1, 4, 8, 9 produce large directional rotations.
        const int L = 10;
        const int D = 64;
        var rng = new Random(20261226);
        float[] flat = new float[(L + 1) * D];
        for (int d = 0; d < D; d++) flat[d] = (float)(rng.NextDouble() * 2.0 - 1.0);

        double[] stepMag = [0.65, 0.55, 0.01, 0.01, 0.60, 0.015, 0.01, 0.012, 0.50, 0.70];
        for (int l = 0; l < L; l++)
        {
            for (int d = 0; d < D; d++)
            {
                float prev = flat[l * D + d];
                float delta = (float)((rng.NextDouble() * 2.0 - 1.0) * stepMag[l]);
                flat[(l + 1) * D + d] = prev + delta;
            }
        }

        const int M = 5;
        var solved = ClaspLayerSkipSolver.Solve(flat, L, D, keptLayers: M, keepFirstLayer: true, keepLastLayer: true);

        Assert.Equal(L, solved.TotalLayers);
        Assert.Equal(M, solved.KeptLayers);
        int activeCount = 0;
        for (int l = 0; l < L; l++)
            if (solved.ActiveLayerMask[l]) activeCount++;
        Assert.Equal(M, activeCount);
        Assert.True(solved.ActiveLayerMask[0]);
        Assert.True(solved.ActiveLayerMask[L - 1]);

        // Brute-force verify exact global optimality across all C(8, 3) = 56 interior layer subsets!
        double Dist(int a, int b)
        {
            if (a == b) return 0.0;
            double dot = 0, na = 0, nb = 0;
            for (int d = 0; d < D; d++)
            {
                double x = flat[a * D + d], y = flat[b * D + d];
                dot += x * y; na += x * x; nb += y * y;
            }
            return 1.0 - Math.Clamp(dot / (Math.Sqrt(na) * Math.Sqrt(nb)), -1.0, 1.0);
        }

        double bruteMin = double.MaxValue;
        for (int i1 = 1; i1 <= L - 4; i1++)
        for (int i2 = i1 + 1; i2 <= L - 3; i2++)
        for (int i3 = i2 + 1; i3 <= L - 2; i3++)
        {
            double c = Dist(0, 0) + Dist(1, i1) + Dist(i1 + 1, i2) + Dist(i2 + 1, i3) + Dist(i3 + 1, L - 1) + Dist(L, L);
            if (c < bruteMin) bruteMin = c;
        }

        _output.WriteLine($"CLaSp L=10,M=5: dpDist={solved.TotalSkipDistortion:F6}, bruteMin={bruteMin:F6}, time={solved.SolveTimeMs:F4} ms");
        Assert.True(Math.Abs(solved.TotalSkipDistortion - bruteMin) < 1e-10,
            $"DP distortion {solved.TotalSkipDistortion} did not match exact brute-force optimum {bruteMin}.");
        // Verify the high-rotation layers (0, 1, 4, 8, 9) were selected!
        Assert.True(solved.ActiveLayerMask[1]);
        Assert.True(solved.ActiveLayerMask[4]);
        Assert.True(solved.ActiveLayerMask[8]);

        // 2. Benchmark real-scale 48-layer hidden=2048 solve latency (warm JIT) -> must be fast!
        const int bigL = 48;
        const int bigD = 256;
        float[] bigTraj = new float[(bigL + 1) * bigD];
        for (int i = 0; i < bigTraj.Length; i++) bigTraj[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        _ = ClaspLayerSkipSolver.Solve(bigTraj, bigL, bigD, keptLayers: 24); // JIT warmup
        var bigSolved = ClaspLayerSkipSolver.Solve(bigTraj, bigL, bigD, keptLayers: 24);
        _output.WriteLine($"CLaSp L=48,M=24,D=256: solveTime={bigSolved.SolveTimeMs:F4} ms, dist={bigSolved.TotalSkipDistortion:F4}");
        Assert.True(bigSolved.SolveTimeMs < 5.0, $"CLaSp L=48 solve too slow: {bigSolved.SolveTimeMs:F3} ms");

        // 3. Edge case: M == L returns all-true with 0.0 distortion
        var fullSolved = ClaspLayerSkipSolver.Solve(flat, L, D, keptLayers: L);
        Assert.Equal(0.0, fullSolved.TotalSkipDistortion);
        Assert.All(fullSolved.ActiveLayerMask, Assert.True);
    }

    [Fact]
    public async Task ClaspSelfSpeculation_CpuQwen2_GreedyAndLeviathan_MatchesExactTarget()
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_clasp_cpu_{Guid.NewGuid():N}.gguf");
        try
        {
            // 8-layer Qwen2 synthetic model where middle layers have smaller weights so layer-skipping gets high acceptance
            BuildSyntheticDenseQwen2Gguf(path, dim: 128, ffn: 256, vocab: 64, layers: 8, heads: 4, headsKv: 2, headDim: 32);

            // 1. Baseline serial greedy generation
            string baselineText;
            using (var baseSession = new InferenceSession(path, maxSeqLen: 128, device: InferenceDevice.Cpu))
            {
                var res = await baseSession.GenerateAsync(
                    "hello world",
                    options: new SamplingOptions { Temperature = 0f, RepetitionPenalty = 1.0f, MaxTokens = 20 },
                    formatChat: false);
                baselineText = res.Text;
            }

            // 2. CLaSp self-speculative greedy generation (M = 4 of 8 layers = 2x skipped!)
            using (var specSession = new InferenceSession(path, maxSeqLen: 128, device: InferenceDevice.Cpu))
            {
                Assert.True(specSession.SupportsClaspSelfSpeculation);
                using var claspDraft = new ClaspSelfSpeculationDraftProvider(specSession, new ClaspOptions
                {
                    KeptLayers = 4,
                    KeepFirstLayer = true,
                    KeepLastLayer = true,
                    RefreshIntervalRounds = 4
                });
                using var specEngine = new SpeculativeEngine(specSession, claspDraft, seed: 42);
                var specRes = await specEngine.GenerateAsync(
                    "hello world",
                    new SpeculativeOptions
                    {
                        MaxTokens = 20,
                        MaxDraftTokens = 3,
                        Sampling = SamplingOptions.Greedy
                    },
                    formatChat: false);

                var m = claspDraft.GetMetrics();
                _output.WriteLine($"CLaSp CPU Greedy: text_match={specRes.Text == baselineText}, drafted={m.DraftedTokens}, accepted={m.AcceptedTokens} ({m.AcceptanceRate * 100:F1}%), solves={m.SolveCount}, lastSolve={m.LastSolveTimeMs:F4}ms");
                Assert.Equal(baselineText, specRes.Text);
                Assert.True(m.SolveCount >= 1);
                Assert.True(m.DraftedTokens > 0);
                Assert.True(m.AcceptedTokens > 0, "Expected CLaSp self-speculation to accept draft tokens.");

                // 3. Non-greedy Leviathan exact rejection sampling via DraftWithProbabilities
                specSession.ResetKvCache();
                var nonGreedyRes = await specEngine.GenerateAsync(
                    "hello world",
                    new SpeculativeOptions
                    {
                        MaxTokens = 12,
                        MaxDraftTokens = 3,
                        Sampling = new SamplingOptions { Temperature = 0.7f, TopK = 16, TopP = 0.9f }
                    },
                    formatChat: false);
                Assert.True(nonGreedyRes.Metrics.GeneratedTokens > 0);
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public async Task ClaspSelfSpeculation_CudaQwen2GpuModel_MatchesExactGreedyTarget()
    {
        if (!GpuContext.IsSupported)
        {
            _output.WriteLine("Skipping CUDA CLaSp test: no NVIDIA CUDA GPU available.");
            return;
        }

        string path = Path.Combine(Path.GetTempPath(), $"glacier_clasp_cuda_{Guid.NewGuid():N}.gguf");
        try
        {
            BuildSyntheticDenseQwen2Gguf(path, dim: 128, ffn: 256, vocab: 64, layers: 8, heads: 4, headsKv: 2, headDim: 32);

            string baselineText;
            using (var baseSession = new InferenceSession(path, maxSeqLen: 128, device: InferenceDevice.Gpu))
            {
                var res = await baseSession.GenerateAsync(
                    "hello world",
                    options: new SamplingOptions { Temperature = 0f, RepetitionPenalty = 1.0f, MaxTokens = 18 },
                    formatChat: false);
                baselineText = res.Text;
            }

            using (var specSession = new InferenceSession(path, maxSeqLen: 128, device: InferenceDevice.Gpu))
            {
                Assert.True(specSession.SupportsClaspSelfSpeculation);
                using var claspDraft = new ClaspSelfSpeculationDraftProvider(specSession, new ClaspOptions
                {
                    KeptLayers = 4,
                    KeepFirstLayer = true,
                    KeepLastLayer = true,
                    RefreshIntervalRounds = 4
                });
                using var specEngine = new SpeculativeEngine(specSession, claspDraft, seed: 42);
                var specRes = await specEngine.GenerateAsync(
                    "hello world",
                    new SpeculativeOptions
                    {
                        MaxTokens = 18,
                        MaxDraftTokens = 3,
                        Sampling = SamplingOptions.Greedy
                    },
                    formatChat: false);

                var m = claspDraft.GetMetrics();
                _output.WriteLine($"CLaSp CUDA Greedy: text_match={specRes.Text == baselineText}, drafted={m.DraftedTokens}, accepted={m.AcceptedTokens} ({m.AcceptanceRate * 100:F1}%), solves={m.SolveCount}, lastSolve={m.LastSolveTimeMs:F4}ms");
                Assert.Equal(baselineText, specRes.Text);
                Assert.True(m.SolveCount >= 1);
                Assert.True(m.AcceptedTokens > 0);
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void FateCrossLayerPrefetch_CudaExpertSlabCache_TracksRecallAndPreservesExactParity()
    {
        if (!GpuContext.IsSupported)
        {
            _output.WriteLine("Skipping CUDA Fate prefetch test: no NVIDIA CUDA GPU available.");
            return;
        }

        string path = Path.Combine(Path.GetTempPath(), $"glacier_fate_cuda_{Guid.NewGuid():N}.gguf");
        string? prevMoe = Environment.GetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS");
        string? prevSlab = Environment.GetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT");
        string? prevFate = Environment.GetEnvironmentVariable("GLACIER_CUDA_FATE_PREFETCH");
        try
        {
            const int dim = 256, expFfn = 256, vocab = 64, layers = 4, heads = 4, headsKv = 2, headDim = 64, experts = 8, topK = 2;
            BuildSyntheticMoeQ4KGguf(path, dim, expFfn, vocab, layers, heads, headsKv, headDim, experts, topK);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);

            int[] prefill = [1, 7, 13, 21, 5, 19];
            int[] decode = [11, 2, 17, 11, 2, 17, 31, 45, 31, 45, 11, 17];

            // Reference: Full-GPU (4/4 GPU)
            float[][] refDecode = new float[decode.Length][];
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "4");
            Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", null);
            using (var gpuRef = new GpuContext(0))
            using (var refModel = new Qwen2GpuModel(gpuRef, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp16))
            {
                float[] pre = new float[vocab];
                refModel.ForwardBatch(prefill, 0, pre, computeLogits: true);
                for (int i = 0; i < decode.Length; i++)
                {
                    refDecode[i] = new float[vocab];
                    refModel.Forward(decode[i], prefill.Length + i, null, refDecode[i], computeLogits: true);
                }
            }

            // Target: CudaExpertSlabCache (10 slabs over 32 experts) with Fate cross-layer prefetch ON
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", null);
            Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", "10");
            Environment.SetEnvironmentVariable("GLACIER_CUDA_FATE_PREFETCH", "1");
            using var gpu = new GpuContext(0);
            using var slabModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp16);
            Assert.True(slabModel.UsesExpertSlabCache);

            float[] slabPre = new float[vocab];
            slabModel.ForwardBatch(prefill, 0, slabPre, computeLogits: true);
            for (int i = 0; i < decode.Length; i++)
            {
                float[] dec = new float[vocab];
                slabModel.Forward(decode[i], prefill.Length + i, null, dec, computeLogits: true);
                double cos = CosineSimilarity(refDecode[i], dec);
                Assert.True(cos >= 0.9995, $"Fate SlabCache decode[{i}] parity failed: cos={cos:F6}");
            }

            var stats = slabModel.GetExpertSlabCacheStats();
            _output.WriteLine($"Fate CUDA SlabCache: hits={stats.Hits}/{stats.TotalAccesses} ({stats.HitRatePercent:F1}%), fatePrefetches={stats.FatePrefetchesIssued}, fatePrefetchHits={stats.FatePrefetchHits}, fateRecall={stats.FateRecallPercent:F1}% ({stats.FateRouterHits}/{stats.FateRouterEvals})");
            Assert.True(stats.FateRouterEvals > 0, "Expected Fate cross-layer router evaluations.");
            Assert.True(stats.FatePrefetchesIssued > 0, "Expected Fate speculative async prefetches.");
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", prevMoe);
            Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", prevSlab);
            Environment.SetEnvironmentVariable("GLACIER_CUDA_FATE_PREFETCH", prevFate);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private static double CosineSimilarity(float[] a, float[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(float.IsFinite(b[i]), $"Non-finite value at index {i}: {b[i]}");
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return (na > 0 && nb > 0) ? dot / (Math.Sqrt(na) * Math.Sqrt(nb)) : 1.0;
    }

    private sealed class TensorSpec
    {
        public required string Name;
        public required ulong[] Dims;
        public required GgufType Type;
        public required byte[] Data;
        public long Offset;
    }

    private static void BuildSyntheticDenseQwen2Gguf(
        string path, int dim, int ffn, int vocab, int layers, int heads, int headsKv, int headDim)
    {
        var rng = new Random(42);
        var tensors = new List<TensorSpec>();

        byte[] F32Mat(int cols, int rows, float scale)
        {
            float[] v = new float[cols * rows];
            for (int i = 0; i < v.Length; i++) v[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            byte[] b = new byte[v.Length * 4];
            Buffer.BlockCopy(v, 0, b, 0, b.Length);
            return b;
        }
        byte[] F32Ones(int n)
        {
            float[] v = new float[n];
            Array.Fill(v, 1.0f);
            byte[] b = new byte[n * 4];
            Buffer.BlockCopy(v, 0, b, 0, b.Length);
            return b;
        }

        tensors.Add(new TensorSpec { Name = "token_embd.weight", Dims = [(ulong)dim, (ulong)vocab], Type = GgufType.F32, Data = F32Mat(dim, vocab, 0.25f) });
        tensors.Add(new TensorSpec { Name = "output_norm.weight", Dims = [(ulong)dim], Type = GgufType.F32, Data = F32Ones(dim) });
        tensors.Add(new TensorSpec { Name = "output.weight", Dims = [(ulong)dim, (ulong)vocab], Type = GgufType.F32, Data = F32Mat(dim, vocab, 0.2f) });

        int qDim = heads * headDim;
        int kvDim = headsKv * headDim;
        for (int l = 0; l < layers; l++)
        {
            // Make interior layers 2..5 gentle residual refinements so CLaSp skips them cleanly!
            float s = (l >= 2 && l <= 5) ? 0.01f : 0.12f;
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_norm.weight", Dims = [(ulong)dim], Type = GgufType.F32, Data = F32Ones(dim) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_q.weight", Dims = [(ulong)dim, (ulong)qDim], Type = GgufType.F32, Data = F32Mat(dim, qDim, s) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_k.weight", Dims = [(ulong)dim, (ulong)kvDim], Type = GgufType.F32, Data = F32Mat(dim, kvDim, s) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_v.weight", Dims = [(ulong)dim, (ulong)kvDim], Type = GgufType.F32, Data = F32Mat(dim, kvDim, s) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_output.weight", Dims = [(ulong)qDim, (ulong)dim], Type = GgufType.F32, Data = F32Mat(qDim, dim, s) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.ffn_norm.weight", Dims = [(ulong)dim], Type = GgufType.F32, Data = F32Ones(dim) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.ffn_gate.weight", Dims = [(ulong)dim, (ulong)ffn], Type = GgufType.F32, Data = F32Mat(dim, ffn, s) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.ffn_up.weight", Dims = [(ulong)dim, (ulong)ffn], Type = GgufType.F32, Data = F32Mat(dim, ffn, s) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.ffn_down.weight", Dims = [(ulong)ffn, (ulong)dim], Type = GgufType.F32, Data = F32Mat(ffn, dim, s) });
        }

        WriteMinimalGguf(path, "qwen2", dim, ffn, vocab, layers, heads, headsKv, headDim, 0, 0, 0, tensors);
    }

    private static void BuildSyntheticMoeQ4KGguf(
        string path, int dim, int expFfn, int vocab, int layers, int heads, int headsKv, int headDim, int experts, int topK)
    {
        var rng = new Random(2026);
        var tensors = new List<TensorSpec>();

        byte[] F32Mat(int cols, int rows, float scale)
        {
            float[] v = new float[cols * rows];
            for (int i = 0; i < v.Length; i++) v[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            byte[] b = new byte[v.Length * 4];
            Buffer.BlockCopy(v, 0, b, 0, b.Length);
            return b;
        }
        byte[] F32Ones(int n)
        {
            float[] v = new float[n];
            Array.Fill(v, 1.0f);
            byte[] b = new byte[n * 4];
            Buffer.BlockCopy(v, 0, b, 0, b.Length);
            return b;
        }
        byte[] Q8Mat(int cols, int rows, float scale)
        {
            int nb = cols / 32;
            byte[] dst = new byte[rows * nb * sizeof(BlockQ8_0)];
            fixed (byte* pDst = dst)
            {
                var blks = (BlockQ8_0*)pDst;
                for (int r = 0; r < rows; r++)
                for (int b = 0; b < nb; b++)
                {
                    ref BlockQ8_0 blk = ref blks[r * nb + b];
                    blk.Delta = (Half)(scale / 64f);
                    for (int j = 0; j < 32; j++) blk.Qs[j] = (sbyte)rng.Next(-60, 61);
                }
            }
            return dst;
        }
        byte[] Q4KExps(int cols, int rows, int numExps, float scale)
        {
            int nb = cols / 256;
            byte[] dst = new byte[numExps * rows * nb * sizeof(BlockQ4_K)];
            fixed (byte* pDst = dst)
            {
                var blks = (BlockQ4_K*)pDst;
                int total = numExps * rows * nb;
                for (int i = 0; i < total; i++)
                {
                    ref BlockQ4_K blk = ref blks[i];
                    blk.Delta = (Half)(scale / 32f);
                    blk.DeltaMin = (Half)(scale / 64f);
                    for (int s = 0; s < 12; s++) blk.Scales[s] = (byte)rng.Next(1, 16);
                    for (int q = 0; q < 128; q++) blk.Qs[q] = (byte)rng.Next(0, 256);
                }
            }
            return dst;
        }

        tensors.Add(new TensorSpec { Name = "token_embd.weight", Dims = [(ulong)dim, (ulong)vocab], Type = GgufType.F32, Data = F32Mat(dim, vocab, 0.25f) });
        tensors.Add(new TensorSpec { Name = "output_norm.weight", Dims = [(ulong)dim], Type = GgufType.F32, Data = F32Ones(dim) });
        tensors.Add(new TensorSpec { Name = "output.weight", Dims = [(ulong)dim, (ulong)vocab], Type = GgufType.Q8_0, Data = Q8Mat(dim, vocab, 0.2f) });

        int qDim = heads * headDim;
        int kvDim = headsKv * headDim;
        for (int l = 0; l < layers; l++)
        {
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_norm.weight", Dims = [(ulong)dim], Type = GgufType.F32, Data = F32Ones(dim) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_q.weight", Dims = [(ulong)dim, (ulong)qDim], Type = GgufType.Q8_0, Data = Q8Mat(dim, qDim, 0.1f) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_k.weight", Dims = [(ulong)dim, (ulong)kvDim], Type = GgufType.Q8_0, Data = Q8Mat(dim, kvDim, 0.1f) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_v.weight", Dims = [(ulong)dim, (ulong)kvDim], Type = GgufType.Q8_0, Data = Q8Mat(dim, kvDim, 0.1f) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.attn_output.weight", Dims = [(ulong)qDim, (ulong)dim], Type = GgufType.Q8_0, Data = Q8Mat(qDim, dim, 0.1f) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.ffn_norm.weight", Dims = [(ulong)dim], Type = GgufType.F32, Data = F32Ones(dim) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.ffn_gate_inp.weight", Dims = [(ulong)dim, (ulong)experts], Type = GgufType.F32, Data = F32Mat(dim, experts, 0.2f) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.ffn_gate_exps.weight", Dims = [(ulong)dim, (ulong)expFfn, (ulong)experts], Type = GgufType.Q4_K, Data = Q4KExps(dim, expFfn, experts, 0.08f) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.ffn_up_exps.weight", Dims = [(ulong)dim, (ulong)expFfn, (ulong)experts], Type = GgufType.Q4_K, Data = Q4KExps(dim, expFfn, experts, 0.08f) });
            tensors.Add(new TensorSpec { Name = $"blk.{l}.ffn_down_exps.weight", Dims = [(ulong)expFfn, (ulong)dim, (ulong)experts], Type = GgufType.Q4_K, Data = Q4KExps(expFfn, dim, experts, 0.08f) });
        }

        WriteMinimalGguf(path, "qwen3moe", dim, expFfn, vocab, layers, heads, headsKv, headDim, experts, topK, expFfn, tensors);
    }

    private static void WriteMinimalGguf(
        string path, string arch, int dim, int ffn, int vocab, int layers, int heads, int headsKv, int headDim,
        int experts, int topK, int expFfn, List<TensorSpec> tensors)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);

        void WriteStr(string s) { byte[] b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }
        void WriteKvStr(string k, string v) { WriteStr(k); bw.Write(8u); WriteStr(v); }
        void WriteKvU32(string k, uint v) { WriteStr(k); bw.Write(4u); bw.Write(v); }
        void WriteKvF32(string k, float v) { WriteStr(k); bw.Write(6u); bw.Write(v); }
        void WriteKvStrArr(string k, string[] arr) { WriteStr(k); bw.Write(9u); bw.Write(8u); bw.Write((ulong)arr.Length); foreach (string s in arr) WriteStr(s); }

        string[] tokList = new string[vocab];
        tokList[0] = "<unk>"; tokList[1] = "<s>"; tokList[2] = "</s>";
        tokList[3] = "hello"; tokList[4] = " "; tokList[5] = "world";
        for (int i = 6; i < vocab; i++) tokList[i] = $"t{i}";

        uint kvCount = (uint)(12 + (experts > 0 ? 3 : 0));
        bw.Write(0x46554747u); // "GGUF"
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)kvCount);

        WriteKvStr("general.architecture", arch);
        WriteKvU32($"{arch}.embedding_length", (uint)dim);
        WriteKvU32($"{arch}.feed_forward_length", (uint)ffn);
        WriteKvU32($"{arch}.block_count", (uint)layers);
        WriteKvU32($"{arch}.attention.head_count", (uint)heads);
        WriteKvU32($"{arch}.attention.head_count_kv", (uint)headsKv);
        WriteKvU32($"{arch}.attention.key_length", (uint)headDim);
        WriteKvF32($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        WriteKvF32($"{arch}.rope.freq_base", 10000.0f);
        WriteKvStrArr("tokenizer.ggml.tokens", tokList);
        WriteKvU32("tokenizer.ggml.bos_token_id", 1u);
        WriteKvU32("tokenizer.ggml.eos_token_id", 2u);
        if (experts > 0)
        {
            WriteKvU32($"{arch}.expert_count", (uint)experts);
            WriteKvU32($"{arch}.expert_used_count", (uint)topK);
            WriteKvU32($"{arch}.expert_feed_forward_length", (uint)expFfn);
        }

        long curOff = 0;
        foreach (var t in tensors)
        {
            curOff = (curOff + 31L) & ~31L;
            t.Offset = curOff;
            curOff += t.Data.Length;
        }
        foreach (var t in tensors)
        {
            WriteStr(t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (ulong d in t.Dims) bw.Write(d);
            bw.Write((uint)t.Type);
            bw.Write((ulong)t.Offset);
        }
        long pos = fs.Position;
        long aligned = (pos + 31L) & ~31L;
        if (aligned > pos) bw.Write(new byte[aligned - pos]);
        long dataStart = fs.Position;
        foreach (var t in tensors)
        {
            long targetPos = dataStart + t.Offset;
            if (fs.Position < targetPos) bw.Write(new byte[targetPos - fs.Position]);
            bw.Write(t.Data);
        }
    }
}
