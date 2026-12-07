namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Parity tests and hardware RTX 4060 benchmarks for:
/// (A) Qwen35CudaModel MoE support verification (NO-GO documented guard)
/// (B) Qwen35VulkanModel Tiered MoE VRAM Expert Slot Cache + Co-Scheduler + Batched Chunk Grouping + Parallel CPU Overflow.
/// </summary>
public unsafe class CudaVulkanTieredMoeTests
{
    private readonly ITestOutputHelper _output;

    public CudaVulkanTieredMoeTests(ITestOutputHelper output) => _output = output;

    private sealed class GgufTensorItem
    {
        public required string Name;
        public required ulong[] Dims;
        public required GgufType Type;
        public required byte[] Data;
        public long Offset;
    }

    [Fact]
    public void Qwen35CudaModel_IsSupported_RejectsMoe_WithClearReason()
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_cuda_moe_reject_{Guid.NewGuid():N}.gguf");
        try
        {
            BuildVulkanQwen35MoeGguf(
                path,
                dim: 256,
                expFfnDim: 256,
                sharedFfnDim: 256,
                vocabSize: 64,
                blockCount: 2,
                numExperts: 8,
                topK: 2,
                gateUpType: GgufType.Q8_0,
                downType: GgufType.Q8_0);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);

            bool supported = Qwen35CudaModel.IsSupported(weights, out string reason);
            Assert.False(supported);
            Assert.Contains("dense", reason, StringComparison.OrdinalIgnoreCase);
            _output.WriteLine($"Qwen35CudaModel.IsSupported(MoE) => false, reason=\"{reason}\"");
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [VulkanFact]
    public void Qwen35VulkanModel_TieredMoe_SlotCache_DecodeAndBatchedPrefill_MatchUntiered()
    {
        if (!VulkanContext.IsSupported) return;

        string path = Path.Combine(Path.GetTempPath(), $"glacier_vk_tiered_parity_{Guid.NewGuid():N}.gguf");
        string? prevSlots = Environment.GetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS");
        try
        {
            const int dim = 256;
            const int expF = 256;
            const int vocab = 64;
            const int nL = 4;
            const int numExperts = 16;
            const int topK = 4;

            BuildVulkanQwen35MoeGguf(
                path,
                dim: dim,
                expFfnDim: expF,
                sharedFfnDim: 256,
                vocabSize: vocab,
                blockCount: nL,
                numExperts: numExperts,
                topK: topK,
                gateUpType: GgufType.Q8_0,
                downType: GgufType.Q8_0);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            Assert.True(Qwen35VulkanModel.IsSupported(weights, out string why), why);

            int[] prefillTokens = [1, 7, 13, 21, 5, 19, 3, 29];
            int[] decodeTokens = [11, 2, 17, 23, 31, 4];

            float[] untieredPrefillLogits = new float[vocab];
            float[][] untieredDecodeLogits = new float[decodeTokens.Length][];

            // 1. Golden baseline: full VRAM untiered Vulkan
            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", null);
            using (var fullVk = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: 0, tieredMoe: false))
            {
                Assert.False(fullVk.TieredMoe);
                Assert.Equal(1.0, fullVk.ExpertVramHitRate);
                fullVk.ForwardBatch(prefillTokens, startPos: 0, untieredPrefillLogits);
                for (int i = 0; i < decodeTokens.Length; i++)
                {
                    untieredDecodeLogits[i] = new float[vocab];
                    fullVk.Forward(decodeTokens[i], prefillTokens.Length + i, untieredDecodeLogits[i]);
                }
            }

            // 2. Forced TieredMoE with 0 VRAM slots (parallel CPU overflow only)
            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", "0");
            using (var cpuOnlyTiered = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: 0, tieredMoe: true))
            {
                Assert.True(cpuOnlyTiered.TieredMoe);
                Assert.Equal(0, cpuOnlyTiered.HostedMoeSlotCapacity);

                float[] cpuPrefillLogits = new float[vocab];
                cpuOnlyTiered.ForwardBatch(prefillTokens, startPos: 0, cpuPrefillLogits);
                AssertLogitParity("CPU-only Tiered Prefill", untieredPrefillLogits, cpuPrefillLogits);

                for (int i = 0; i < decodeTokens.Length; i++)
                {
                    float[] dec = new float[vocab];
                    cpuOnlyTiered.Forward(decodeTokens[i], prefillTokens.Length + i, dec);
                    AssertLogitParity($"CPU-only Tiered Decode[{i}]", untieredDecodeLogits[i], dec);
                }
                Assert.True(cpuOnlyTiered.CpuExpertOverflowCount > 0);
                Assert.Equal(0, cpuOnlyTiered.GpuExpertHitCount);
            }

            // 3. Forced TieredMoE with tight partial slot budget (24 of 64 experts => hits + evictions + PCIe promotions + CPU overflow)
            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", "24");
            using (var slotTiered = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: 0, tieredMoe: true))
            {
                Assert.True(slotTiered.TieredMoe);
                Assert.Equal(24, slotTiered.HostedMoeSlotCapacity);
                Assert.True(slotTiered.OccupiedHostedMoeSlots > 0);

                float[] tieredPrefillLogits = new float[vocab];
                slotTiered.ForwardBatch(prefillTokens, startPos: 0, tieredPrefillLogits);
                AssertLogitParity("Slot-Cached Tiered Prefill", untieredPrefillLogits, tieredPrefillLogits);

                for (int i = 0; i < decodeTokens.Length; i++)
                {
                    float[] dec = new float[vocab];
                    slotTiered.Forward(decodeTokens[i], prefillTokens.Length + i, dec);
                    AssertLogitParity($"Slot-Cached Tiered Decode[{i}]", untieredDecodeLogits[i], dec);
                }

                // Exercise multiple repeated decode passes to trigger VRAM slot hits + evictions + promotions + CPU overflow
                int pos = prefillTokens.Length + decodeTokens.Length;
                for (int r = 0; r < 12; r++)
                {
                    float[] extra = new float[vocab];
                    slotTiered.Forward((r * 7 + 3) % (vocab - 1), pos++, extra);
                }

                _output.WriteLine(
                    $"Tiered Slot Telemetry (cap={slotTiered.HostedMoeSlotCapacity}): " +
                    $"hits={slotTiered.GpuExpertHitCount}, xfers={slotTiered.GpuExpertTransferCount}, " +
                    $"cpu={slotTiered.CpuExpertOverflowCount}, hitRate={slotTiered.ExpertVramHitRate:P1}");

                Assert.True(slotTiered.GpuExpertHitCount > 0, "Expected VRAM slot cache hits.");
                Assert.True(slotTiered.GpuExpertHitCount + slotTiered.GpuExpertTransferCount + slotTiered.CpuExpertOverflowCount > 0);
                Assert.True(slotTiered.ExpertVramHitRate > 0.0);
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", prevSlots);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [VulkanFact]
    public void Qwen35VulkanModel_RealQwen4Exp_MicroModel_TieredSlotCache_MatchesUntiered()
    {
        const string modelPath = @"H:\GlacierModels\micro-qwen4exp\micro-qwen4exp-realqsa-Q4_K_M.gguf";
        if (!VulkanContext.IsSupported || !File.Exists(modelPath))
        {
            _output.WriteLine("Skipped: micro-qwen4exp GGUF not present.");
            return;
        }

        string? prevSlots = Environment.GetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS");
        try
        {
            using var gguf = GgufFile.Open(modelPath);
            using var weights = new ModelWeights(gguf);
            if (!Qwen35VulkanModel.IsSupported(weights, out string why))
            {
                _output.WriteLine($"Skipped: Model not supported on Vulkan: {why}");
                return;
            }

            int vocab = weights.VocabSize;
            int[] prefill = [1, 12, 45, 78, 101, 204, 305, 409];
            int[] decode = [512, 600, 777, 888, 999, 1024];

            float[] refPrefill = new float[vocab];
            float[][] refDecode = new float[decode.Length][];

            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", null);
            using (var untiered = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: 0, tieredMoe: false))
            {
                untiered.ForwardBatch(prefill, 0, refPrefill);
                for (int i = 0; i < decode.Length; i++)
                {
                    refDecode[i] = new float[vocab];
                    untiered.Forward(decode[i], prefill.Length + i, refDecode[i]);
                }
            }

            // Force 32 VRAM slots out of 12 layers * 8 experts = 96 experts (with HC + PLE + QSA active)
            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", "32");
            using (var tiered = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: 0, tieredMoe: true))
            {
                Assert.True(tiered.TieredMoe);
                Assert.Equal(32, tiered.HostedMoeSlotCapacity);

                float[] gotPrefill = new float[vocab];
                tiered.ForwardBatch(prefill, 0, gotPrefill);
                AssertLogitParity("Qwen4Exp Micro Prefill", refPrefill, gotPrefill, minCosine: 0.995f);

                for (int i = 0; i < decode.Length; i++)
                {
                    float[] got = new float[vocab];
                    tiered.Forward(decode[i], prefill.Length + i, got);
                    AssertLogitParity($"Qwen4Exp Micro Decode[{i}]", refDecode[i], got, minCosine: 0.995f);
                }

                _output.WriteLine(
                    $"Qwen4Exp Micro (12L, E=8, HC+PLE+QSA, cap=32/96): " +
                    $"hits={tiered.GpuExpertHitCount}, xfers={tiered.GpuExpertTransferCount}, " +
                    $"cpu={tiered.CpuExpertOverflowCount}, hitRate={tiered.ExpertVramHitRate:P1}");
                Assert.True(tiered.GpuExpertHitCount > 0);
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", prevSlots);
        }
    }

    [VulkanFact]
    public void Qwen35VulkanModel_Qwen4Exp_HcFusedGateUp_TieredSlotCache_MatchesUntiered()
    {
        if (!VulkanContext.IsSupported) return;

        string path = Path.Combine(Path.GetTempPath(), $"glacier_vk_qwen4exp_hc_{Guid.NewGuid():N}.gguf");
        string? prevSlots = Environment.GetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS");
        try
        {
            const int dim = 256;
            const int expF = 256;
            const int vocab = 64;
            const int nL = 4;
            const int numExperts = 16;
            const int topK = 4;

            BuildVulkanQwen35MoeGguf(
                path,
                dim: dim,
                expFfnDim: expF,
                sharedFfnDim: 256,
                vocabSize: vocab,
                blockCount: nL,
                numExperts: numExperts,
                topK: topK,
                gateUpType: GgufType.Q8_0,
                downType: GgufType.Q8_0,
                qwen4Exp: true);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            Assert.True(weights.HyperConnectionCount == 4);
            Assert.True(Qwen35VulkanModel.IsSupported(weights, out string why), why);

            int[] prefill = [2, 9, 14, 27, 6, 18];
            int[] decode = [5, 11, 22, 33, 44];
            float[] refPrefill = new float[vocab];
            float[][] refDecode = new float[decode.Length][];

            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", null);
            using (var untiered = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: 0, tieredMoe: false))
            {
                untiered.ForwardBatch(prefill, 0, refPrefill);
                for (int i = 0; i < decode.Length; i++)
                {
                    refDecode[i] = new float[vocab];
                    untiered.Forward(decode[i], prefill.Length + i, refDecode[i]);
                }
            }

            // Force tight partial VRAM cache (24 / 64 experts) with HC=4 + fused FfnGateUpExps
            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", "24");
            using (var tiered = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: 0, tieredMoe: true))
            {
                Assert.True(tiered.TieredMoe);
                Assert.Equal(24, tiered.HostedMoeSlotCapacity);

                float[] gotPrefill = new float[vocab];
                tiered.ForwardBatch(prefill, 0, gotPrefill);
                AssertLogitParity("Qwen4Exp HC+FusedGateUp Prefill", refPrefill, gotPrefill);

                for (int i = 0; i < decode.Length; i++)
                {
                    float[] got = new float[vocab];
                    tiered.Forward(decode[i], prefill.Length + i, got);
                    AssertLogitParity($"Qwen4Exp HC+FusedGateUp Decode[{i}]", refDecode[i], got);
                }

                _output.WriteLine(
                    $"Qwen4Exp HC+FusedGateUp Telemetry (cap=24/64): " +
                    $"hits={tiered.GpuExpertHitCount}, xfers={tiered.GpuExpertTransferCount}, " +
                    $"cpu={tiered.CpuExpertOverflowCount}, hitRate={tiered.ExpertVramHitRate:P1}");
                Assert.True(tiered.GpuExpertHitCount > 0);
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", prevSlots);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [VulkanFact]
    public void Qwen35VulkanModel_Rtx4060_BeforeAfter_TieredMoe_Benchmark()
    {
        if (!VulkanContext.IsSupported) return;

        // Realistic Qwen3.5-35B-A3B / Qwen4-35B-A3B per-expert geometry:
        // dim=2048, F=512, Q4_K gate/up + Q6_K down (~1.95 MiB/expert), 8/64 experts/layer, 6 layers = 384 experts (~750 MiB)
        string path = Path.Combine(Path.GetTempPath(), $"glacier_vk_rtx4060_bench_{Guid.NewGuid():N}.gguf");
        string? prevSlots = Environment.GetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS");
        try
        {
            const int dim = 2048;
            const int expF = 512;
            const int sharedF = 512;
            const int vocab = 256;
            const int nL = 6;
            const int numExperts = 64;
            const int topK = 8;

            BuildVulkanQwen35MoeGguf(
                path,
                dim: dim,
                expFfnDim: expF,
                sharedFfnDim: sharedF,
                vocabSize: vocab,
                blockCount: nL,
                numExperts: numExperts,
                topK: topK,
                gateUpType: GgufType.Q4_K,
                downType: GgufType.Q6_K);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);

            int[] prefillTokens = new int[32];
            for (int i = 0; i < prefillTokens.Length; i++) prefillTokens[i] = (i * 17 + 5) % vocab;
            int[] decodeTokens = new int[20];
            for (int i = 0; i < decodeTokens.Length; i++) decodeTokens[i] = (i * 13 + 9) % vocab;
            float[] logits = new float[vocab];

            static (double PrefillTokSec, double DecodeTokSec, double HitRate, long Hits, long Xfers, long Cpu, int Cap) RunBench(
                ModelWeights w, int[] pfToks, int[] decToks, float[] lgt, int slotCap)
            {
                Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", slotCap.ToString());
                using var model = new Qwen35VulkanModel(w, maxSeqLen: 128, deviceOrdinal: 0, tieredMoe: true);

                // Warmup 2 decode steps to settle JIT & initial cold cache dynamics
                model.Forward(1, 0, lgt);
                model.Forward(2, 1, lgt);
                model.ResetKvCache();

                long t0 = Stopwatch.GetTimestamp();
                model.ForwardBatch(pfToks, 0, lgt);
                double pfSec = Stopwatch.GetElapsedTime(t0).TotalSeconds;

                int pos = pfToks.Length;
                long t1 = Stopwatch.GetTimestamp();
                for (int i = 0; i < decToks.Length; i++)
                    model.Forward(decToks[i], pos++, lgt);
                double decSec = Stopwatch.GetElapsedTime(t1).TotalSeconds;

                return (pfToks.Length / pfSec, decToks.Length / decSec, model.ExpertVramHitRate,
                    model.GpuExpertHitCount, model.GpuExpertTransferCount, model.CpuExpertOverflowCount,
                    model.HostedMoeSlotCapacity);
            }

            // BEFORE: 0 VRAM slots (0% hit rate, CPU-only routed experts)
            var before = RunBench(weights, prefillTokens, decodeTokens, logits, slotCap: 0);
            // AFTER (50% cache): 192 / 384 slots
            var afterMid = RunBench(weights, prefillTokens, decodeTokens, logits, slotCap: 192);
            // AFTER (83% hot cache): 320 / 384 slots
            var afterHot = RunBench(weights, prefillTokens, decodeTokens, logits, slotCap: 320);

            _output.WriteLine("=== RTX 4060 Vulkan TieredMoE Before/After Benchmark (dim=2048, F=512, Q4_K+Q6_K, E=64, topK=8, 6L) ===");
            _output.WriteLine($"BEFORE  (slots={before.Cap,3}, 0% VRAM):  Prefill={before.PrefillTokSec,6:F2} tok/s | Decode={before.DecodeTokSec,6:F2} tok/s | hitRate={before.HitRate:P1} | gpu={before.Hits}+{before.Xfers}, cpu={before.Cpu}");
            _output.WriteLine($"AFTER50 (slots={afterMid.Cap,3}, 50% cap):  Prefill={afterMid.PrefillTokSec,6:F2} tok/s | Decode={afterMid.DecodeTokSec,6:F2} tok/s | hitRate={afterMid.HitRate:P1} | gpu={afterMid.Hits}+{afterMid.Xfers}, cpu={afterMid.Cpu}");
            _output.WriteLine($"AFTER83 (slots={afterHot.Cap,3}, 83% cap):  Prefill={afterHot.PrefillTokSec,6:F2} tok/s | Decode={afterHot.DecodeTokSec,6:F2} tok/s | hitRate={afterHot.HitRate:P1} | gpu={afterHot.Hits}+{afterHot.Xfers}, cpu={afterHot.Cpu}");
            _output.WriteLine($"Speedup (After83 / Before): Prefill={afterHot.PrefillTokSec / before.PrefillTokSec:F2}x | Decode={afterHot.DecodeTokSec / before.DecodeTokSec:F2}x");

            Assert.True(afterHot.HitRate > 0.25, $"Expected meaningful VRAM slot hit rate, got {afterHot.HitRate:P2}");
            Assert.True(afterHot.Hits > 0);
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_VK_TIERED_SLOTS", prevSlots);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private void AssertLogitParity(string label, float[] expected, float[] actual, float minCosine = 0.999f)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, na = 0, nb = 0;
        float maxDiff = 0f;
        int expArgmax = 0, actArgmax = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i], a = actual[i];
            Assert.False(float.IsNaN(a) || float.IsInfinity(a), $"{label}: non-finite logit at {i}");
            if (e > expected[expArgmax]) expArgmax = i;
            if (a > actual[actArgmax]) actArgmax = i;
            dot += (double)e * a;
            na += (double)e * e;
            nb += (double)a * a;
            float d = MathF.Abs(e - a);
            if (d > maxDiff) maxDiff = d;
        }
        double cos = dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-12);
        _output.WriteLine($"{label}: cos={cos:F6}, maxDiff={maxDiff:F4}, argmax={expArgmax}/{actArgmax}");
        Assert.True(cos >= minCosine, $"{label}: cosine {cos:F6} < {minCosine:F4} (maxDiff={maxDiff:F4})");
        Assert.Equal(expArgmax, actArgmax);
    }

    private static void BuildVulkanQwen35MoeGguf(
        string path,
        int dim,
        int expFfnDim,
        int sharedFfnDim,
        int vocabSize,
        int blockCount,
        int numExperts,
        int topK,
        GgufType gateUpType,
        GgufType downType,
        bool qwen4Exp = false)
    {
        const int headDim = 256;
        const int stateDim = 128;
        const int convKernel = 4;
        const int hcCount = 4;
        const int hcLowRank = 32;
        int hcDim = hcCount * dim;
        int nHeads = Math.Max(2, dim / 128);
        int nHeadsKv = Math.Max(1, nHeads / 2);
        int ssmGroupCount = Math.Max(1, dim / 256);
        int ssmTimeStepRank = Math.Max(2, dim / 128);
        int ssmInnerSize = ssmTimeStepRank * stateDim;
        int gdnConvCh = (2 * ssmGroupCount + ssmTimeStepRank) * stateDim;
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;
        string arch = qwen4Exp ? "qwen4exp" : "qwen35moe";

        var tokList = new object[vocabSize];
        for (int i = 0; i < vocabSize; i++) tokList[i] = i == vocabSize - 1 ? "<|endoftext|>" : $"tok_{i}";

        var kv = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8U, arch),
            ("general.alignment", 4U, 32U),
            ($"{arch}.block_count", 4U, (uint)blockCount),
            ($"{arch}.embedding_length", 4U, (uint)dim),
            ($"{arch}.context_length", 4U, 256U),
            ($"{arch}.attention.head_count", 4U, (uint)nHeads),
            ($"{arch}.attention.head_count_kv", 4U, (uint)nHeadsKv),
            ($"{arch}.attention.key_length", 4U, (uint)headDim),
            ($"{arch}.attention.value_length", 4U, (uint)headDim),
            ($"{arch}.attention.layer_norm_rms_epsilon", 6U, 1e-6f),
            ($"{arch}.rope.dimension_count", 4U, 64U),
            ($"{arch}.rope.freq_base", 6U, 1000000.0f),
            ($"{arch}.full_attention_interval", 4U, 4U),
            ($"{arch}.ssm.conv_kernel", 4U, (uint)convKernel),
            ($"{arch}.ssm.state_size", 4U, (uint)stateDim),
            ($"{arch}.ssm.group_count", 4U, (uint)ssmGroupCount),
            ($"{arch}.ssm.time_step_rank", 4U, (uint)ssmTimeStepRank),
            ($"{arch}.ssm.inner_size", 4U, (uint)ssmInnerSize),
            ($"{arch}.expert_count", 4U, (uint)numExperts),
            ($"{arch}.expert_used_count", 4U, (uint)topK),
            ($"{arch}.expert_feed_forward_length", 4U, (uint)expFfnDim),
            ($"{arch}.expert_shared_feed_forward_length", 4U, (uint)sharedFfnDim),
            ("tokenizer.ggml.tokens", 9U, (8U, tokList)),
            ("tokenizer.ggml.bos_token_id", 4U, 0U),
            ("tokenizer.ggml.eos_token_id", 4U, (uint)(vocabSize - 1))
        };
        if (qwen4Exp)
        {
            kv.Add(("qwen4exp.hyper_connection.count", 4U, (uint)hcCount));
            kv.Add(("qwen4exp.hyper_connection.low_rank", 4U, (uint)hcLowRank));
        }

        var tensors = new List<GgufTensorItem>();
        uint seed = 0x9E3779B9u;

        float NextFloat(float scale = 0.04f)
        {
            seed = seed * 1664525u + 1013904223u;
            return ((seed & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        }

        void AddF32(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] data = new byte[count * 4];
            Span<float> f = MemoryMarshal.Cast<byte, float>(data.AsSpan());
            for (int i = 0; i < count; i++) f[i] = NextFloat();
            tensors.Add(new GgufTensorItem { Name = name, Dims = dims, Type = GgufType.F32, Data = data });
        }

        void AddOnes(string name, int len)
        {
            byte[] data = new byte[len * 4];
            MemoryMarshal.Cast<byte, float>(data.AsSpan()).Fill(1.0f);
            tensors.Add(new GgufTensorItem { Name = name, Dims = [(ulong)len], Type = GgufType.F32, Data = data });
        }

        void AddQuantMat(string name, GgufType t, int cols, int rows, ulong[] dims, float scale = 0.03f)
        {
            long rowBytes = GgufTypes.GetRowBytes(t, cols);
            byte[] data = new byte[(long)rows * rowBytes];

            if (t == GgufType.Q8_0)
            {
                float[] tmp = new float[cols];
                fixed (byte* pDst = data)
                fixed (float* pTmp = tmp)
                {
                    for (int r = 0; r < rows; r++)
                    {
                        for (int c = 0; c < cols; c++) tmp[c] = NextFloat(scale);
                        QuantKernels.QuantizeQ8_0(pTmp, (BlockQ8_0*)(pDst + (long)r * rowBytes), cols);
                    }
                }
            }
            else if (t == GgufType.Q4_K)
            {
                int bpr = cols / 256;
                fixed (byte* pDst = data)
                {
                    for (int r = 0; r < rows; r++)
                    {
                        var blk = (BlockQ4_K*)(pDst + (long)r * rowBytes);
                        for (int b = 0; b < bpr; b++)
                        {
                            blk[b].Delta = (Half)(0.0015f);
                            blk[b].DeltaMin = (Half)(0.0005f);
                            for (int i = 0; i < 12; i++) blk[b].Scales[i] = (byte)(1 + ((r + b + i) & 7));
                            for (int i = 0; i < 128; i++) blk[b].Qs[i] = (byte)((r * 13 + b * 7 + i * 5) & 0xFF);
                        }
                    }
                }
            }
            else if (t == GgufType.Q6_K)
            {
                int bpr = cols / 256;
                fixed (byte* pDst = data)
                {
                    for (int r = 0; r < rows; r++)
                    {
                        var blk = (BlockQ6_K*)(pDst + (long)r * rowBytes);
                        for (int b = 0; b < bpr; b++)
                        {
                            blk[b].Delta = (Half)(0.0015f);
                            for (int i = 0; i < 16; i++) blk[b].Scales[i] = (sbyte)(1 + ((r + b + i) & 3));
                            for (int i = 0; i < 128; i++) blk[b].Ql[i] = (byte)((r * 11 + b * 3 + i) & 0xFF);
                            for (int i = 0; i < 64; i++) blk[b].Qh[i] = (byte)((r * 5 + b + i) & 0xFF);
                        }
                    }
                }
            }
            else
            {
                throw new NotSupportedException($"Unsupported synthetic test quant type {t}.");
            }

            tensors.Add(new GgufTensorItem { Name = name, Dims = dims, Type = t, Data = data });
        }

        AddQuantMat("token_embd.weight", GgufType.Q8_0, dim, vocabSize, [(ulong)dim, (ulong)vocabSize]);
        if (qwen4Exp)
        {
            AddOnes("output_hc_norm.weight", hcDim);
            AddQuantMat("output_hc_down.weight", GgufType.Q8_0, hcDim, hcLowRank, [(ulong)hcDim, (ulong)hcLowRank]);
            AddQuantMat("output_hc_up.weight", GgufType.Q8_0, hcLowRank, hcDim, [(ulong)hcLowRank, (ulong)hcDim]);
        }
        else
        {
            AddOnes("output_norm.weight", dim);
        }
        AddQuantMat("output.weight", GgufType.Q8_0, dim, vocabSize, [(ulong)dim, (ulong)vocabSize]);

        for (int l = 0; l < blockCount; l++)
        {
            string p = $"blk.{l}";
            if (qwen4Exp)
            {
                AddOnes($"{p}.hc_attn_norm.weight", hcDim);
                AddQuantMat($"{p}.hc_attn_down_inject.weight", GgufType.Q8_0, hcDim, hcLowRank + hcCount, [(ulong)hcDim, (ulong)(hcLowRank + hcCount)]);
                AddQuantMat($"{p}.hc_attn_up.weight", GgufType.Q8_0, hcLowRank, hcDim, [(ulong)hcLowRank, (ulong)hcDim]);
                AddOnes($"{p}.hc_ffn_norm.weight", hcDim);
                AddQuantMat($"{p}.hc_ffn_down_inject.weight", GgufType.Q8_0, hcDim, hcLowRank + hcCount, [(ulong)hcDim, (ulong)(hcLowRank + hcCount)]);
                AddQuantMat($"{p}.hc_ffn_up.weight", GgufType.Q8_0, hcLowRank, hcDim, [(ulong)hcLowRank, (ulong)hcDim]);
            }
            else
            {
                AddOnes($"{p}.attn_norm.weight", dim);
                AddOnes($"{p}.post_attention_norm.weight", dim);
            }

            bool isFullAttn = ((l + 1) % 4) == 0;
            if (!isFullAttn)
            {
                AddQuantMat($"{p}.attn_qkv.weight", GgufType.Q8_0, dim, gdnConvCh, [(ulong)dim, (ulong)gdnConvCh]);
                AddQuantMat($"{p}.attn_gate.weight", GgufType.Q8_0, dim, ssmInnerSize, [(ulong)dim, (ulong)ssmInnerSize]);
                AddF32($"{p}.ssm_alpha.weight", (ulong)dim, (ulong)ssmTimeStepRank);
                AddF32($"{p}.ssm_beta.weight", (ulong)dim, (ulong)ssmTimeStepRank);
                AddF32($"{p}.ssm_conv1d.weight", (ulong)convKernel, (ulong)gdnConvCh);
                // Negative A weights so exp(A * softplus(x)) decays cleanly (< 1)
                byte[] aBytes = new byte[ssmTimeStepRank * 4];
                Span<float> aSpan = MemoryMarshal.Cast<byte, float>(aBytes.AsSpan());
                for (int i = 0; i < ssmTimeStepRank; i++) aSpan[i] = -0.25f - 0.05f * (i % 4);
                tensors.Add(new GgufTensorItem { Name = $"{p}.ssm_a", Dims = [(ulong)ssmTimeStepRank], Type = GgufType.F32, Data = aBytes });
                AddF32($"{p}.ssm_dt.bias", (ulong)ssmTimeStepRank);
                AddOnes($"{p}.ssm_norm.weight", stateDim);
                AddQuantMat($"{p}.ssm_out.weight", GgufType.Q8_0, ssmInnerSize, dim, [(ulong)ssmInnerSize, (ulong)dim]);
            }
            else
            {
                AddQuantMat($"{p}.attn_q.weight", GgufType.Q8_0, dim, 2 * qDim, [(ulong)dim, (ulong)(2 * qDim)]);
                AddQuantMat($"{p}.attn_k.weight", GgufType.Q8_0, dim, kvDim, [(ulong)dim, (ulong)kvDim]);
                AddQuantMat($"{p}.attn_v.weight", GgufType.Q8_0, dim, kvDim, [(ulong)dim, (ulong)kvDim]);
                AddOnes($"{p}.attn_q_norm.weight", headDim);
                AddOnes($"{p}.attn_k_norm.weight", headDim);
                AddQuantMat($"{p}.attn_output.weight", GgufType.Q8_0, qDim, dim, [(ulong)qDim, (ulong)dim]);
            }

            // MoE Router + Experts + Shared Expert
            AddF32($"{p}.ffn_gate_inp.weight", (ulong)dim, (ulong)numExperts);
            if (qwen4Exp)
            {
                AddQuantMat($"{p}.ffn_gate_up_exps.weight", gateUpType, dim, numExperts * 2 * expFfnDim, [(ulong)dim, (ulong)(2 * expFfnDim), (ulong)numExperts], scale: 0.015f);
            }
            else
            {
                AddQuantMat($"{p}.ffn_gate_exps.weight", gateUpType, dim, numExperts * expFfnDim, [(ulong)dim, (ulong)expFfnDim, (ulong)numExperts], scale: 0.015f);
                AddQuantMat($"{p}.ffn_up_exps.weight", gateUpType, dim, numExperts * expFfnDim, [(ulong)dim, (ulong)expFfnDim, (ulong)numExperts], scale: 0.015f);
            }
            AddQuantMat($"{p}.ffn_down_exps.weight", downType, expFfnDim, numExperts * dim, [(ulong)expFfnDim, (ulong)dim, (ulong)numExperts], scale: 0.015f);

            AddF32($"{p}.ffn_gate_inp_shexp.weight", (ulong)dim);
            AddQuantMat($"{p}.ffn_gate_shexp.weight", gateUpType, dim, sharedFfnDim, [(ulong)dim, (ulong)sharedFfnDim]);
            AddQuantMat($"{p}.ffn_up_shexp.weight", gateUpType, dim, sharedFfnDim, [(ulong)dim, (ulong)sharedFfnDim]);
            AddQuantMat($"{p}.ffn_down_shexp.weight", downType, sharedFfnDim, dim, [(ulong)sharedFfnDim, (ulong)dim]);
        }

        WriteGguf(path, kv, tensors);
    }

    private static void WriteGguf(string path, List<(string Key, uint Type, object Value)> kv, List<GgufTensorItem> tensors)
    {
        long offset = 0;
        for (int i = 0; i < tensors.Count; i++)
        {
            offset = (offset + 31L) & ~31L;
            tensors[i].Offset = offset;
            offset += tensors[i].Data.Length;
        }

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);
        bw.Write(0x46554747U);
        bw.Write(3U);
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)kv.Count);

        static void WriteStr(BinaryWriter w, string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)b.Length);
            w.Write(b);
        }

        static void WriteVal(BinaryWriter w, uint type, object val)
        {
            switch (type)
            {
                case 4U: w.Write((uint)val); break;
                case 5U: w.Write((int)val); break;
                case 6U: w.Write((float)val); break;
                case 8U: WriteStr(w, (string)val); break;
                case 10U: w.Write((ulong)val); break;
                case 9U:
                {
                    var (et, arr) = ((uint, object[]))val;
                    w.Write(et);
                    w.Write((ulong)arr.Length);
                    for (int j = 0; j < arr.Length; j++) WriteVal(w, et, arr[j]);
                    break;
                }
                default: throw new NotSupportedException($"Unsupported GGUF type {type}.");
            }
        }

        foreach (var (key, type, value) in kv)
        {
            WriteStr(bw, key);
            bw.Write(type);
            WriteVal(bw, type, value);
        }

        foreach (var t in tensors)
        {
            WriteStr(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (ulong d in t.Dims) bw.Write(d);
            bw.Write((uint)t.Type);
            bw.Write((ulong)t.Offset);
        }

        long pos = fs.Position;
        long dataStart = (pos + 31L) & ~31L;
        if (dataStart > pos) bw.Write(new byte[dataStart - pos]);

        for (int i = 0; i < tensors.Count; i++)
        {
            long target = dataStart + tensors[i].Offset;
            if (fs.Position < target) bw.Write(new byte[target - fs.Position]);
            bw.Write(tensors[i].Data);
        }
    }
}
