using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Glacier.Inference.Cli;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tests.VulkanE2E;
using Xunit;

namespace Glacier.Inference.Tests;

public sealed class GpuMtpParityTests : IDisposable
{
    private readonly string _tempDir;

    public GpuMtpParityTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), "glacier_gpu_mtp_tests_" + Guid.NewGuid().ToString("N")[..8]);
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        try { if (Directory.Exists(_tempDir)) Directory.Delete(_tempDir, recursive: true); } catch { }
    }

    [Fact]
    public void AutoEnableFlags_ResolveExpectedModeAndDraftLength()
    {
        Assert.Equal("mtp", Program.ResolveEffectiveSpeculativeMode(null, null, embeddedMtpBlockIndex: 64, noMtp: false));
        Assert.Equal("off", Program.ResolveEffectiveSpeculativeMode(null, null, embeddedMtpBlockIndex: 64, noMtp: true));
        Assert.Equal("off", Program.ResolveEffectiveSpeculativeMode("off", null, embeddedMtpBlockIndex: 64, noMtp: false));
        Assert.Equal("off", Program.ResolveEffectiveSpeculativeMode(null, null, embeddedMtpBlockIndex: -1, noMtp: false));
        Assert.Equal("adaptive", Program.ResolveEffectiveSpeculativeMode(null, "sidecar.gguf", embeddedMtpBlockIndex: -1, noMtp: true));
        Assert.Equal("lookup", Program.ResolveEffectiveSpeculativeMode("lookup", null, embeddedMtpBlockIndex: 64, noMtp: false));
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public async Task GpuMtpDraftProvider_Vulkan_MatchesCpuMtp_AndGreedyGenerationParity()
    {
        string modelPath = Path.Combine(_tempDir, "qwen35_vulkan_mtp.gguf");
        BuildVulkanCompatibleQwen35NextNGguf(modelPath);

        int[] prompt = [1, 3, 5, 7, 9];
        var vocab = 64;

        // 1. CPU reference MtpDraftProvider
        int[] cpuDraft = new int[3];
        int cpuLogitTok;
        using (var ggufCpu = GgufFile.Open(modelPath))
        using (var wCpu = new ModelWeights(ggufCpu))
        using (var cpuModel = new Qwen3HybridModel(wCpu, maxSeqLen: 64, pleIoMode: PleIoMode.MemoryMapped))
        using (var kvCpu = new KVCache(wCpu.BlockCount, wCpu.HeadCountKv, wCpu.HeadDim, 64, wCpu.ValueDim))
        using (var cpuMtp = MtpDraftProvider.TryCreateFromModel(cpuModel, wCpu, maxSeqLen: 64))
        {
            Assert.NotNull(cpuMtp);
            float[] logitsCpu = new float[vocab];
            for (int pos = 0; pos < prompt.Length; pos++)
                cpuModel.Forward(prompt[pos], pos, kvCpu, logitsCpu, computeLogits: true);

            cpuLogitTok = ArgMax(logitsCpu);
            int[] ctxWithNext = [.. prompt, cpuLogitTok];
            int cnt = cpuMtp!.Draft(ctxWithNext, maxDraftTokens: 3, cpuDraft);
            Assert.Equal(3, cnt);
        }

        // 2. Vulkan GpuMtpDraftProvider vs CPU MtpDraftProvider draft parity + greedy SpeculativeEngine == Serial
        using var session = new InferenceSession(
            modelPath,
            maxSeqLen: 64,
            device: null,
            engine: InferenceEngineType.Vulkan,
            kvPrecision: KvCachePrecision.Fp16);

        Assert.IsType<Qwen35VulkanModel>(session.D3D12Model);
        var vkModel = (Qwen35VulkanModel)session.D3D12Model!;

        using var gpuMtp = GpuMtpDraftProvider.TryCreateFromSession(session);
        Assert.NotNull(gpuMtp);
        Assert.True(vkModel.IsGpuMtpEnabled);

        session.ResetKvCache();
        session.Prefill(prompt);
        int vkTok0 = session.SampleNextToken(SamplingOptions.Greedy);
        Assert.Equal(cpuLogitTok, vkTok0);

        int[] vkCtx = [.. prompt, vkTok0];
        int[] gpuDraft = new int[3];
        int gpuCnt = gpuMtp!.Draft(vkCtx, maxDraftTokens: 3, gpuDraft);
        Assert.Equal(3, gpuCnt);
        Assert.Equal(cpuDraft, gpuDraft);

        // Also test multi-round Draft after Reset() + greedy SpeculativeEngine vs non-speculative greedy text
        string promptText = "abcdef";
        session.ResetKvCache();
        var serialRes = await session.GenerateAsync(promptText, new SamplingOptions
        {
            Temperature = 0f,
            TopK = 1,
            RepetitionPenalty = 1.0f,
            MaxTokens = 6
        }, formatChat: false);

        session.ResetKvCache();
        gpuMtp.Reset();
        using var specEngine = new SpeculativeEngine(session, gpuMtp, seed: 42);
        var specRes = await specEngine.GenerateAsync(promptText, new SpeculativeOptions
        {
            MaxTokens = 6,
            MaxDraftTokens = 3,
            Sampling = new SamplingOptions
            {
                Temperature = 0f,
                TopK = 1,
                RepetitionPenalty = 1.0f,
                MaxTokens = 6
            }
        }, formatChat: false);

        Assert.True(serialRes.Metrics.GeneratedTokens > 1, $"Expected >1 generated tokens, got {serialRes.Metrics.GeneratedTokens} (finish={serialRes.FinishReason})");
        Assert.Equal(serialRes.Text, specRes.Text);
        Assert.True(specRes.SpeculativeMetrics.SpeculativeSteps > 0);
    }

    private static int ArgMax(ReadOnlySpan<float> vals)
    {
        int best = 0;
        float bestV = float.NegativeInfinity;
        for (int i = 0; i < vals.Length; i++)
        {
            if (vals[i] > bestV) { bestV = vals[i]; best = i; }
        }
        return best;
    }

    private static void BuildVulkanCompatibleQwen35NextNGguf(string path)
    {
        const int dim = 256;
        const int ffnDim = 256;
        const int vocabSize = 64;
        const int nHeads = 2;
        const int nHeadsKv = 1;
        const int headDim = 256;
        const int ropeDim = 64;
        const int ssmConvKernel = 4;
        const int ssmStateSize = 128;
        const int ssmGroupCount = 2;
        const int ssmTimeStepRank = 2;
        const int ssmInnerSize = 256; // time_step_rank * state_size = 256
        const int gdnConvChannels = (ssmGroupCount * 2 + ssmTimeStepRank) * ssmStateSize; // 768

        var tokList = new object[vocabSize];
        for (int i = 0; i < vocabSize; i++) tokList[i] = i == 63 ? "<|endoftext|>" : $"t{i}";
        tokList[1] = "a";
        tokList[2] = "b";
        tokList[3] = "c";
        tokList[4] = "d";
        tokList[5] = "e";
        tokList[6] = "f";

        var kv = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8U, "qwen35"),
            ("general.alignment", 4U, 32U),
            ("qwen35.block_count", 4U, 3U),
            ("qwen35.embedding_length", 4U, (uint)dim),
            ("qwen35.feed_forward_length", 4U, (uint)ffnDim),
            ("qwen35.context_length", 4U, 128U),
            ("qwen35.attention.head_count", 4U, (uint)nHeads),
            ("qwen35.attention.head_count_kv", 4U, (uint)nHeadsKv),
            ("qwen35.attention.key_length", 4U, (uint)headDim),
            ("qwen35.attention.value_length", 4U, (uint)headDim),
            ("qwen35.attention.layer_norm_rms_epsilon", 6U, 1e-6f),
            ("qwen35.rope.dimension_count", 4U, (uint)ropeDim),
            ("qwen35.rope.freq_base", 6U, 10000.0f),
            ("qwen35.full_attention_interval", 4U, 2U),
            ("qwen35.ssm.conv_kernel", 4U, (uint)ssmConvKernel),
            ("qwen35.ssm.state_size", 4U, (uint)ssmStateSize),
            ("qwen35.ssm.group_count", 4U, (uint)ssmGroupCount),
            ("qwen35.ssm.time_step_rank", 4U, (uint)ssmTimeStepRank),
            ("qwen35.ssm.inner_size", 4U, (uint)ssmInnerSize),
            ("qwen35.nextn_predict_layers", 4U, 1U),
            ("tokenizer.ggml.tokens", 9U, (8U, tokList)),
            ("tokenizer.ggml.bos_token_id", 4U, 0U),
            ("tokenizer.ggml.eos_token_id", 4U, 63U)
        };

        var tensors = new List<HostedTestGgufBuilder.TensorDef>();
        int seed = 9191;

        void AddF16(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] bytes = new byte[count * 2];
            Span<ushort> hSpan = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
            for (long i = 0; i < count; i++)
            {
                seed = unchecked(seed * 1664525 + 1013904223);
                float v = ((seed & 0xFFFF) / 32768.0f - 1.0f) * 0.08f;
                hSpan[(int)i] = BitConverter.HalfToUInt16Bits((Half)v);
            }
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, dims, GgufType.F16, bytes));
        }

        void AddF32(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] bytes = new byte[count * 4];
            Span<float> fSpan = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            for (long i = 0; i < count; i++)
            {
                seed = unchecked(seed * 1664525 + 1013904223);
                fSpan[(int)i] = ((seed & 0xFFFF) / 32768.0f - 1.0f) * 0.08f;
            }
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, dims, GgufType.F32, bytes));
        }

        void AddOneNorm(string name, int len)
        {
            byte[] b = new byte[len * 4];
            MemoryMarshal.Cast<byte, float>(b.AsSpan()).Fill(1.0f);
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, [(ulong)len], GgufType.F32, b));
        }

        void AddDenseFfn(int layerIdx)
        {
            string p = $"blk.{layerIdx}.";
            AddF16(p + "ffn_gate.weight", dim, ffnDim);
            AddF16(p + "ffn_up.weight", dim, ffnDim);
            AddF16(p + "ffn_down.weight", ffnDim, dim);
        }

        AddF16("token_embd.weight", dim, vocabSize);
        AddOneNorm("output_norm.weight", dim);
        AddF16("output.weight", dim, vocabSize);

        // blk.0: GDN + dense FFN
        AddOneNorm("blk.0.attn_norm.weight", dim);
        AddF16("blk.0.attn_qkv.weight", dim, gdnConvChannels);
        AddF16("blk.0.attn_gate.weight", dim, ssmInnerSize);
        AddF32("blk.0.ssm_alpha.weight", dim, ssmTimeStepRank);
        AddF32("blk.0.ssm_beta.weight", dim, ssmTimeStepRank);
        AddF32("blk.0.ssm_conv1d.weight", ssmConvKernel, gdnConvChannels);
        AddF32("blk.0.ssm_dt.bias", ssmTimeStepRank);
        AddF32("blk.0.ssm_a", ssmTimeStepRank);
        AddOneNorm("blk.0.ssm_norm.weight", ssmStateSize);
        AddF16("blk.0.ssm_out.weight", ssmInnerSize, dim);
        AddOneNorm("blk.0.post_attention_norm.weight", dim);
        AddDenseFfn(0);

        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;

        // blk.1: Q-gated Full Attention + dense FFN
        AddOneNorm("blk.1.attn_norm.weight", dim);
        AddF16("blk.1.attn_q.weight", dim, (ulong)(2 * qDim));
        AddF16("blk.1.attn_k.weight", dim, (ulong)kvDim);
        AddF16("blk.1.attn_v.weight", dim, (ulong)kvDim);
        AddF16("blk.1.attn_output.weight", (ulong)qDim, dim);
        AddOneNorm("blk.1.attn_q_norm.weight", headDim);
        AddOneNorm("blk.1.attn_k_norm.weight", headDim);
        AddOneNorm("blk.1.post_attention_norm.weight", dim);
        AddDenseFfn(1);

        // blk.2: Embedded NextN MTP layer + dense FFN
        AddOneNorm("blk.2.attn_norm.weight", dim);
        AddF16("blk.2.attn_q.weight", dim, (ulong)(2 * qDim));
        AddF16("blk.2.attn_k.weight", dim, (ulong)kvDim);
        AddF16("blk.2.attn_v.weight", dim, (ulong)kvDim);
        AddF16("blk.2.attn_output.weight", (ulong)qDim, dim);
        AddOneNorm("blk.2.attn_q_norm.weight", headDim);
        AddOneNorm("blk.2.attn_k_norm.weight", headDim);
        AddOneNorm("blk.2.post_attention_norm.weight", dim);
        AddDenseFfn(2);
        AddOneNorm("blk.2.nextn.enorm.weight", dim);
        AddOneNorm("blk.2.nextn.hnorm.weight", dim);
        AddF16("blk.2.nextn.eh_proj.weight", (ulong)(2 * dim), dim);
        AddOneNorm("blk.2.nextn.shared_head_norm.weight", dim);

        HostedTestGgufBuilder.Write(path, kv, tensors);
    }
}
