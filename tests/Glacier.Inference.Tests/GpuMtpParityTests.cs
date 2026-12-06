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
using Glacier.Inference.Quant;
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

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public async Task Gemma4Vulkan_SidecarMtp_MatchesReferenceAndSerialGreedyParity()
    {
        string basePath = Path.Combine(_tempDir, "gemma4_base.gguf");
        string sidecarPath = Path.Combine(_tempDir, "gemma4_mtp_sidecar.gguf");

        const int dim = 64;
        const int ffnDim = 128;
        const int mtpFfnDim = 128;
        const int vocabSize = 64;
        const int nHeads = 4;
        const int nHeadsKv = 2;
        const int headDim = 32;
        const float softcap = 30.0f;

        BuildVulkanCompatibleGemma4Gguf(basePath, dim, ffnDim, vocabSize, nHeads, nHeadsKv, headDim, softcap);
        BuildGemma4MtpSidecarGguf(sidecarPath, mtpBlockIdx: 2, dim, mtpFfnDim, nHeads, nHeadsKv, headDim);

        int[] prompt = [1, 3, 5, 2];

        using var session = new InferenceSession(
            basePath,
            maxSeqLen: 64,
            device: null,
            engine: InferenceEngineType.Vulkan,
            kvPrecision: KvCachePrecision.Fp32);

        Assert.IsType<Gemma4VulkanModel>(session.D3D12Model);
        var vkModel = (Gemma4VulkanModel)session.D3D12Model!;
        Assert.True(vkModel.SupportsBatchVerification);

        // 1. VerifyBatchLogits parity against single-token Forward
        float[] serialLogits = new float[prompt.Length * vocabSize];
        session.ResetKvCache();
        for (int t = 0; t < prompt.Length; t++)
            vkModel.Forward(prompt[t], t, serialLogits.AsSpan(t * vocabSize, vocabSize), computeLogits: true);

        float[] batchLogits = new float[prompt.Length * vocabSize];
        session.ResetKvCache();
        vkModel.VerifyBatchLogits(prompt, startPos: 0, batchLogits, vocabSize);

        float maxBatchDiff = 0f;
        for (int i = 0; i < serialLogits.Length; i++)
            maxBatchDiff = MathF.Max(maxBatchDiff, MathF.Abs(serialLogits[i] - batchLogits[i]));
        Assert.True(maxBatchDiff < 1e-2f, $"VerifyBatchLogits max diff {maxBatchDiff}");

        // 2. Enable GPU MTP sidecar and verify 3-step draft parity against pure FP32 C# reference
        using var gpuMtp = GpuMtpDraftProvider.TryCreateFromSession(session, sidecarPath);
        Assert.NotNull(gpuMtp);
        Assert.True(vkModel.IsGpuMtpEnabled);

        session.ResetKvCache();
        gpuMtp!.Reset();
        session.Prefill(prompt);
        int tok0 = session.SampleNextToken(SamplingOptions.Greedy);
        int[] ctx = [.. prompt, tok0];

        int[] gpuDraft = new int[3];
        int gpuCount = gpuMtp.Draft(ctx, maxDraftTokens: 3, gpuDraft);
        Assert.Equal(3, gpuCount);

        int[] refDraft = RunGemma4MtpReferenceDraft(session, basePath, sidecarPath, ctx, mtpBlockIdx: 2, draftSteps: 3);
        Assert.Equal(refDraft, gpuDraft);

        // 3. Greedy SpeculativeEngine vs Serial GenerateAsync parity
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

        Assert.True(serialRes.Metrics.GeneratedTokens > 1, $"Expected >1 generated tokens, got {serialRes.Metrics.GeneratedTokens}");
        Assert.Equal(serialRes.Text, specRes.Text);
        Assert.True(specRes.SpeculativeMetrics.SpeculativeSteps > 0);
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public async Task Gemma4Vulkan_PostNormSidecarMtp_MatchesReferenceAndSerialGreedyParity()
    {
        string basePath = Path.Combine(_tempDir, "gemma4_postnorm_base.gguf");
        string sidecarPath = Path.Combine(_tempDir, "gemma4_postnorm_mtp_sidecar.gguf");

        const int dim = 64;
        const int ffnDim = 128;
        const int mtpFfnDim = 128;
        const int vocabSize = 64;
        const int nHeads = 4;
        const int nHeadsKv = 2;
        const int headDim = 32;
        const float softcap = 30.0f;
        float attnScale = 1.0f / MathF.Sqrt(headDim);

        BuildVulkanCompatibleGemma4Gguf(basePath, dim, ffnDim, vocabSize, nHeads, nHeadsKv, headDim, softcap, nonUniformOutNorm: true);
        BuildGemma4MtpSidecarGguf(sidecarPath, mtpBlockIdx: 2, dim, mtpFfnDim, nHeads, nHeadsKv, headDim, attnScale, usePostNormHidden: true);

        int[] prompt = [1, 3, 5, 2];

        using var session = new InferenceSession(
            basePath,
            maxSeqLen: 64,
            device: null,
            engine: InferenceEngineType.Vulkan,
            kvPrecision: KvCachePrecision.Fp32);

        Assert.IsType<Gemma4VulkanModel>(session.D3D12Model);
        var vkModel = (Gemma4VulkanModel)session.D3D12Model!;

        using var gpuMtp = GpuMtpDraftProvider.TryCreateFromSession(session, sidecarPath);
        Assert.NotNull(gpuMtp);
        Assert.True(vkModel.IsGpuMtpEnabled);

        session.ResetKvCache();
        gpuMtp!.Reset();
        session.Prefill(prompt);
        int tok0 = session.SampleNextToken(SamplingOptions.Greedy);
        int[] ctx = [.. prompt, tok0];

        int[] gpuDraft = new int[3];
        int gpuCount = gpuMtp.Draft(ctx, maxDraftTokens: 3, gpuDraft);
        Assert.Equal(3, gpuCount);

        int[] refDraft = RunGemma4MtpReferenceDraft(
            session, basePath, sidecarPath, ctx, mtpBlockIdx: 2, draftSteps: 3,
            attnScale: attnScale, usePostNormHidden: true);
        Assert.Equal(refDraft, gpuDraft);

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

        Assert.True(serialRes.Metrics.GeneratedTokens > 1, $"Expected >1 generated tokens, got {serialRes.Metrics.GeneratedTokens}");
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

    internal static void BuildVulkanCompatibleQwen35NextNGguf(string path)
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

    internal static void BuildVulkanCompatibleGemma4Gguf(
        string path, int dim, int ffnDim, int vocabSize, int nHeads, int nHeadsKv, int headDim, float softcap, bool nonUniformOutNorm = false)
    {
        var tokList = new object[vocabSize];
        for (int i = 0; i < vocabSize; i++) tokList[i] = i == vocabSize - 1 ? "<turn|>" : $"t{i}";
        tokList[1] = "a"; tokList[2] = "b"; tokList[3] = "c"; tokList[4] = "d"; tokList[5] = "e"; tokList[6] = "f";

        var kv = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8U, "gemma4"),
            ("general.alignment", 4U, 32U),
            ("gemma4.block_count", 4U, 2U),
            ("gemma4.context_length", 4U, 128U),
            ("gemma4.embedding_length", 4U, (uint)dim),
            ("gemma4.feed_forward_length", 4U, (uint)ffnDim),
            ("gemma4.attention.head_count", 4U, (uint)nHeads),
            ("gemma4.attention.head_count_kv", 4U, (uint)nHeadsKv),
            ("gemma4.attention.key_length", 4U, (uint)headDim),
            ("gemma4.attention.value_length", 4U, (uint)headDim),
            ("gemma4.attention.key_length_swa", 4U, (uint)headDim),
            ("gemma4.attention.value_length_swa", 4U, (uint)headDim),
            ("gemma4.rope.dimension_count", 4U, (uint)headDim),
            ("gemma4.rope.dimension_count_swa", 4U, (uint)headDim),
            ("gemma4.attention.sliding_window", 4U, 16U),
            ("gemma4.attention.layer_norm_rms_epsilon", 6U, 1e-6f),
            ("gemma4.rope.freq_base", 6U, 1000000.0f),
            ("gemma4.rope.freq_base_swa", 6U, 10000.0f),
            ("gemma4.final_logit_softcapping", 6U, softcap),
            ("tokenizer.ggml.tokens", 9U, (8U, tokList)),
            ("tokenizer.ggml.bos_token_id", 4U, 0U),
            ("tokenizer.ggml.eos_token_id", 4U, (uint)(vocabSize - 1))
        };

        var tensors = new List<HostedTestGgufBuilder.TensorDef>();
        int seed = 4242;
        void AddF16(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] bytes = new byte[count * 2];
            Span<ushort> hSpan = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
            for (long i = 0; i < count; i++)
            {
                seed = unchecked(seed * 1664525 + 1013904223);
                float v = ((seed & 0xFFFF) / 32768.0f - 1.0f) * 0.12f;
                hSpan[(int)i] = BitConverter.HalfToUInt16Bits((Half)v);
            }
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, dims, GgufType.F16, bytes));
        }

        void AddOneNorm(string name, int len)
        {
            byte[] b = new byte[len * 4];
            MemoryMarshal.Cast<byte, float>(b.AsSpan()).Fill(1.0f);
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, [(ulong)len], GgufType.F32, b));
        }

        AddF16("token_embd.weight", (ulong)dim, (ulong)vocabSize);
        if (nonUniformOutNorm)
        {
            byte[] ob = new byte[dim * 4];
            Span<float> os = MemoryMarshal.Cast<byte, float>(ob.AsSpan());
            for (int i = 0; i < dim; i++)
                os[i] = 0.5f + 49.5f * ((float)i / Math.Max(1, dim - 1));
            tensors.Add(new HostedTestGgufBuilder.TensorDef("output_norm.weight", [(ulong)dim], GgufType.F32, ob));
        }
        else
        {
            AddOneNorm("output_norm.weight", dim);
        }
        AddF16("output.weight", (ulong)dim, (ulong)vocabSize);

        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;
        for (int l = 0; l < 2; l++)
        {
            string p = $"blk.{l}.";
            AddOneNorm(p + "attn_norm.weight", dim);
            AddF16(p + "attn_q.weight", (ulong)dim, (ulong)qDim);
            AddF16(p + "attn_k.weight", (ulong)dim, (ulong)kvDim);
            AddF16(p + "attn_v.weight", (ulong)dim, (ulong)kvDim);
            AddF16(p + "attn_output.weight", (ulong)qDim, (ulong)dim);
            AddOneNorm(p + "attn_q_norm.weight", headDim);
            AddOneNorm(p + "attn_k_norm.weight", headDim);
            AddOneNorm(p + "post_attention_norm.weight", dim);
            AddOneNorm(p + "ffn_norm.weight", dim);
            AddF16(p + "ffn_gate.weight", (ulong)dim, (ulong)ffnDim);
            AddF16(p + "ffn_up.weight", (ulong)dim, (ulong)ffnDim);
            AddF16(p + "ffn_down.weight", (ulong)ffnDim, (ulong)dim);
            AddOneNorm(p + "post_ffw_norm_1.weight", dim);
            AddOneNorm(p + "post_ffw_norm.weight", dim);
        }

        HostedTestGgufBuilder.Write(path, kv, tensors);
    }

    private static void BuildGemma4MtpSidecarGguf(
        string path, int mtpBlockIdx, int dim, int ffnDim, int nHeads, int nHeadsKv, int headDim,
        float attnScale = 1.0f, bool usePostNormHidden = false)
    {
        var kv = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8U, "gemma4"),
            ("general.alignment", 4U, 32U),
            ("gemma4.block_count", 4U, (uint)(mtpBlockIdx + 1)),
            ("gemma4.embedding_length", 4U, (uint)dim),
            ("gemma4.feed_forward_length", 4U, (uint)ffnDim),
            ("gemma4.attention.head_count", 4U, (uint)nHeads),
            ("gemma4.attention.head_count_kv", 4U, (uint)nHeadsKv),
            ("gemma4.attention.key_length", 4U, (uint)headDim),
            ("gemma4.attention.value_length", 4U, (uint)headDim),
            ("gemma4.rope.dimension_count", 4U, (uint)headDim),
            ("gemma4.rope.freq_base", 6U, 10000.0f),
            ("gemma4.attention.layer_norm_rms_epsilon", 6U, 1e-6f),
            ("gemma4.mtp.block_index", 4U, (uint)mtpBlockIdx),
            ("gemma4.mtp.v_norm", 4U, 1U),
            ("gemma4.mtp.attn_scale", 6U, attnScale),
            ("gemma4.mtp.use_post_norm_hidden", 4U, usePostNormHidden ? 1U : 0U),
            ("gemma4.mtp.ffn_activation", 8U, "geglu"),
        };

        var tensors = new List<HostedTestGgufBuilder.TensorDef>();
        int seed = 7777;
        void AddF16(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] bytes = new byte[count * 2];
            Span<ushort> hSpan = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
            for (long i = 0; i < count; i++)
            {
                seed = unchecked(seed * 1664525 + 1013904223);
                float v = ((seed & 0xFFFF) / 32768.0f - 1.0f) * 0.12f;
                hSpan[(int)i] = BitConverter.HalfToUInt16Bits((Half)v);
            }
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, dims, GgufType.F16, bytes));
        }

        void AddNorm(string name, int len)
        {
            byte[] b = new byte[len * 4];
            Span<float> fs = MemoryMarshal.Cast<byte, float>(b.AsSpan());
            for (int i = 0; i < len; i++)
            {
                seed = unchecked(seed * 1664525 + 1013904223);
                fs[i] = 0.85f + ((seed & 0xFFFF) / 65536.0f) * 0.30f;
            }
            tensors.Add(new HostedTestGgufBuilder.TensorDef(name, [(ulong)len], GgufType.F32, b));
        }

        string p = $"blk.{mtpBlockIdx}.";
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;

        AddNorm(p + "nextn.enorm.weight", dim);
        AddNorm(p + "nextn.hnorm.weight", dim);
        AddF16(p + "nextn.eh_proj.weight", (ulong)(2 * dim), (ulong)dim);
        AddNorm(p + "nextn.shared_head_norm.weight", dim);
        AddNorm(p + "attn_norm.weight", dim);
        AddF16(p + "attn_q.weight", (ulong)dim, (ulong)qDim);
        AddF16(p + "attn_k.weight", (ulong)dim, (ulong)kvDim);
        AddF16(p + "attn_v.weight", (ulong)dim, (ulong)kvDim);
        AddF16(p + "attn_output.weight", (ulong)qDim, (ulong)dim);
        AddNorm(p + "attn_q_norm.weight", headDim);
        AddNorm(p + "attn_k_norm.weight", headDim);
        AddNorm(p + "ffn_norm.weight", dim);
        AddF16(p + "ffn_gate.weight", (ulong)dim, (ulong)ffnDim);
        AddF16(p + "ffn_up.weight", (ulong)dim, (ulong)ffnDim);
        AddF16(p + "ffn_down.weight", (ulong)ffnDim, (ulong)dim);

        HostedTestGgufBuilder.Write(path, kv, tensors);
    }

    private static unsafe int[] RunGemma4MtpReferenceDraft(
        InferenceSession session, string basePath, string sidecarPath, int[] ctx, int mtpBlockIdx, int draftSteps,
        float attnScale = 1.0f, bool usePostNormHidden = false)
    {
        using var baseGguf = GgufFile.Open(basePath);
        using var baseW = new ModelWeights(baseGguf);
        using var cpuModel = new Gemma4Model(baseW, maxSeqLen: 64);
        using var kvCpu = new KVCache(baseW.BlockCount, baseW.HeadCountKv, baseW.HeadDim, 64, baseW.ValueDim);

        int E = baseW.EmbeddingLength;
        int V = baseW.VocabSize;
        float[] tmpLogits = new float[V];
        float[][] trunkH = new float[ctx.Length - 1][];
        for (int p = 0; p < ctx.Length - 1; p++)
        {
            cpuModel.Forward(ctx[p], p, kvCpu, tmpLogits, computeLogits: false);
            trunkH[p] = cpuModel.GetLastHiddenState().ToArray();
            if (usePostNormHidden)
            {
                float ss = 0f;
                for (int i = 0; i < E; i++) ss += trunkH[p][i] * trunkH[p][i];
                float inv = 1.0f / MathF.Sqrt(ss / E + 1e-6f);
                for (int i = 0; i < E; i++) trunkH[p][i] = trunkH[p][i] * inv * baseW.OutNormWeight[i];
            }
        }

        using var sideGguf = GgufFile.Open(sidecarPath);
        string pfx = $"blk.{mtpBlockIdx}.";

        float[] LoadF32Vec(string name, int len)
        {
            Assert.True(sideGguf.TryGetTensor(name, out var t) && t != null, $"Missing tensor {name}");
            var arr = new float[len];
            fixed (float* dst = arr)
                Buffer.MemoryCopy(sideGguf.GetTensorPointer(t!), dst, (ulong)len * 4, (ulong)len * 4);
            return arr;
        }
        float[] LoadF16Mat(GgufFile g, string name, int rows, int cols)
        {
            Assert.True(g.TryGetTensor(name, out var t) && t != null, $"Missing tensor {name}");
            byte* raw = g.GetTensorPointer(t!);
            var arr = new float[rows * cols];
            for (int r = 0; r < rows; r++)
            {
                fixed (float* dst = arr)
                    QuantKernels.ExtractEmbedding(t!.Type, raw, r, dst + r * cols, cols);
            }
            return arr;
        }
        void RmsNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> w, Span<float> y, float eps = 1e-6f)
        {
            float ss = 0f;
            for (int i = 0; i < x.Length; i++) ss += x[i] * x[i];
            float inv = 1.0f / MathF.Sqrt(ss / x.Length + eps);
            for (int i = 0; i < x.Length; i++) y[i] = x[i] * inv * (w.IsEmpty ? 1.0f : w[i]);
        }
        void MatVec(ReadOnlySpan<float> mat, int rows, int cols, ReadOnlySpan<float> x, Span<float> y)
        {
            for (int r = 0; r < rows; r++)
            {
                float sum = 0f;
                int ro = r * cols;
                for (int c = 0; c < cols; c++) sum += mat[ro + c] * x[c];
                y[r] = sum;
            }
        }
        void ApplyNeoxRope(Span<float> v, int pos, int hd, float theta)
        {
            int half = hd / 2;
            for (int i = 0; i < half; i++)
            {
                float freq = pos / MathF.Pow(theta, (2.0f * i) / hd);
                float c = MathF.Cos(freq), s = MathF.Sin(freq);
                float x1 = v[i], x2 = v[i + half];
                v[i] = x1 * c - x2 * s;
                v[i + half] = x1 * s + x2 * c;
            }
        }

        int nQ = 4, nKv = 2, hd = 32, ffnDim = 128;
        int qDim = nQ * hd, kvDim = nKv * hd;
        float[] enorm = LoadF32Vec(pfx + "nextn.enorm.weight", E);
        float[] hnorm = LoadF32Vec(pfx + "nextn.hnorm.weight", E);
        float[] ehProj = LoadF16Mat(sideGguf, pfx + "nextn.eh_proj.weight", E, 2 * E);
        float[] shNorm = LoadF32Vec(pfx + "nextn.shared_head_norm.weight", E);
        float[] attnNorm = LoadF32Vec(pfx + "attn_norm.weight", E);
        float[] qW = LoadF16Mat(sideGguf, pfx + "attn_q.weight", qDim, E);
        float[] kW = LoadF16Mat(sideGguf, pfx + "attn_k.weight", kvDim, E);
        float[] vW = LoadF16Mat(sideGguf, pfx + "attn_v.weight", kvDim, E);
        float[] oW = LoadF16Mat(sideGguf, pfx + "attn_output.weight", E, qDim);
        float[] qNorm = LoadF32Vec(pfx + "attn_q_norm.weight", hd);
        float[] kNorm = LoadF32Vec(pfx + "attn_k_norm.weight", hd);
        float[] ffnNorm = LoadF32Vec(pfx + "ffn_norm.weight", E);
        float[] gW = LoadF16Mat(sideGguf, pfx + "ffn_gate.weight", ffnDim, E);
        float[] uW = LoadF16Mat(sideGguf, pfx + "ffn_up.weight", ffnDim, E);
        float[] dW = LoadF16Mat(sideGguf, pfx + "ffn_down.weight", E, ffnDim);
        float[] outW = LoadF16Mat(baseGguf, "output.weight", V, E);

        float[] kCache = new float[64 * kvDim];
        float[] vCache = new float[64 * kvDim];
        float embScale = MathF.Sqrt(E);

        int Step(int pos, int tokId, ReadOnlySpan<float> prevH, float[] outH, bool logitsOut)
        {
            float[] emb = new float[E];
            fixed (float* pe = emb) QuantKernels.ExtractEmbedding(baseW.EmbdType, baseW.EmbdWeight, tokId, pe, E);
            for (int i = 0; i < E; i++) emb[i] *= embScale;

            float[] eh = new float[2 * E];
            RmsNorm(emb, enorm, eh.AsSpan(0, E));
            RmsNorm(prevH, hnorm, eh.AsSpan(E, E));
            float[] hidden = new float[E];
            MatVec(ehProj, E, 2 * E, eh, hidden);

            float[] norm = new float[E];
            RmsNorm(hidden, attnNorm, norm);
            float[] q = new float[qDim], k = new float[kvDim], v = new float[kvDim];
            MatVec(qW, qDim, E, norm, q);
            MatVec(kW, kvDim, E, norm, k);
            MatVec(vW, kvDim, E, norm, v);

            for (int h = 0; h < nQ; h++)
            {
                var qh = q.AsSpan(h * hd, hd);
                RmsNorm(qh, qNorm, qh);
                ApplyNeoxRope(qh, pos, hd, 10000.0f);
            }
            for (int h = 0; h < nKv; h++)
            {
                var kh = k.AsSpan(h * hd, hd);
                RmsNorm(kh, kNorm, kh);
                ApplyNeoxRope(kh, pos, hd, 10000.0f);
                var vh = v.AsSpan(h * hd, hd);
                RmsNorm(vh, ReadOnlySpan<float>.Empty, vh);
                kh.CopyTo(kCache.AsSpan(pos * kvDim + h * hd, hd));
                vh.CopyTo(vCache.AsSpan(pos * kvDim + h * hd, hd));
            }

            if (logitsOut)
            {
                float[] attnOut = new float[qDim];
                int group = nQ / nKv;
                for (int h = 0; h < nQ; h++)
                {
                    int kh = h / group;
                    float[] sc = new float[pos + 1];
                    float maxS = float.NegativeInfinity;
                    for (int t = 0; t <= pos; t++)
                    {
                        float dp = 0f;
                        for (int d = 0; d < hd; d++) dp += q[h * hd + d] * kCache[t * kvDim + kh * hd + d];
                        dp *= attnScale;
                        sc[t] = dp;
                        if (dp > maxS) maxS = dp;
                    }
                    float sumExp = 0f;
                    for (int t = 0; t <= pos; t++) { sc[t] = MathF.Exp(sc[t] - maxS); sumExp += sc[t]; }
                    for (int t = 0; t <= pos; t++)
                    {
                        float w = sc[t] / sumExp;
                        for (int d = 0; d < hd; d++) attnOut[h * hd + d] += w * vCache[t * kvDim + kh * hd + d];
                    }
                }
                float[] proj = new float[E];
                MatVec(oW, E, qDim, attnOut, proj);
                for (int i = 0; i < E; i++) hidden[i] += proj[i];

                RmsNorm(hidden, ffnNorm, norm);
                float[] g = new float[ffnDim], u = new float[ffnDim], act = new float[ffnDim];
                MatVec(gW, ffnDim, E, norm, g);
                MatVec(uW, ffnDim, E, norm, u);
                for (int i = 0; i < ffnDim; i++)
                {
                    float x = g[i];
                    float gelu = 0.5f * x * (1.0f + MathF.Tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
                    act[i] = gelu * u[i];
                }
                MatVec(dW, E, ffnDim, act, proj);
                for (int i = 0; i < E; i++) outH[i] = hidden[i] + proj[i];

                RmsNorm(outH, shNorm, norm);
                float[] lg = new float[V];
                MatVec(outW, V, E, norm, lg);
                for (int i = 0; i < V; i++) lg[i] = 30.0f * MathF.Tanh(lg[i] / 30.0f);
                return ArgMax(lg);
            }
            return -1;
        }

        int pairPos = ctx.Length - 2;
        float[] curH = new float[E];
        for (int p = 0; p < pairPos; p++)
            Step(p, ctx[p + 1], trunkH[p], curH, logitsOut: false);

        int[] result = new int[draftSteps];
        float[] hPrev = trunkH[pairPos];
        int tok = ctx[pairPos + 1];
        for (int d = 0; d < draftSteps; d++)
        {
            tok = Step(pairPos + d, tok, hPrev, curH, logitsOut: true);
            result[d] = tok;
            hPrev = curH;
        }
        return result;
    }
}
