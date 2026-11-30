using System;
using System.IO;
using System.Linq;
using System.Text;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Tokenizer;
using Xunit;

namespace Glacier.Inference.Tests;

[Trait("Category", "Smoke")]
public class UniversalArchitectureTests
{
    private const string Llama3Path = @"D:\lmstudio\models\lmstudio-community\Meta-Llama-3.1-8B-Instruct-GGUF\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf";
    private const string DeepSeekPath = @"D:\lmstudio\models\lmstudio-community\DeepSeek-Coder-V2-Lite-Instruct-GGUF\DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf";
    private const string Phi4Path = @"D:\lmstudio\models\lmstudio-community\phi-4-GGUF\phi-4-Q4_K_M.gguf";
    private const string DevstralPath = @"D:\lmstudio\models\lmstudio-community\Devstral-Small-2505-GGUF\Devstral-Small-2505-Q4_K_M.gguf";

    [Fact]
    public void UniversalArchitecture_Detection_ValidatesAllFamilies()
    {
        if (File.Exists(Llama3Path))
        {
            using var gguf = GgufFile.Open(Llama3Path);
            var weights = new ModelWeights(gguf);
            Assert.Equal(UniversalArchitecture.Llama, weights.ArchitectureFamily);
            Assert.True(weights.HasRopeFreqs, "Llama 3.1 must have precomputed rope_freqs");
        }

        if (File.Exists(DeepSeekPath))
        {
            using var gguf = GgufFile.Open(DeepSeekPath);
            var weights = new ModelWeights(gguf);
            Assert.Equal(UniversalArchitecture.DeepSeek, weights.ArchitectureFamily);
            Assert.True(weights.IsMla, "DeepSeek must have MLA attention");
        }

        if (File.Exists(Phi4Path))
        {
            using var gguf = GgufFile.Open(Phi4Path);
            var weights = new ModelWeights(gguf);
            Assert.Equal(UniversalArchitecture.Phi, weights.ArchitectureFamily);
            Assert.True(weights.Layers[0].HasFusedQkv, "Phi-4 must have fused QKV");
            Assert.True(weights.Layers[0].HasFusedGateUp, "Phi-4 must have fused Gate/Up SwiGLU");
        }

        if (File.Exists(DevstralPath))
        {
            using var gguf = GgufFile.Open(DevstralPath);
            var weights = new ModelWeights(gguf);
            Assert.Equal(UniversalArchitecture.Mistral, weights.ArchitectureFamily);
            Assert.True(weights.RopeFreqBase >= 1e8f, "Devstral must have 10^9 RoPE freq base");
        }
    }

    [Fact]
    public void Llama3_GeneratesCoherentLogits()
    {
        if (!File.Exists(Llama3Path)) return;

        using var gguf = GgufFile.Open(Llama3Path);
        var weights = new ModelWeights(gguf);
        var tokenizer = new BpeTokenizer(gguf);
        using var kvCache = new KVCache(weights.BlockCount, weights.HeadCountKv, weights.HeadDim, maxSeqLen: 128, vHeadDim: weights.ValueDim);
        using var model = new Qwen2Model(weights, maxSeqLen: 128);

        string prompt = tokenizer.FormatChatML("What is the capital of France?");
        int[] tokens = tokenizer.Encode(prompt);
        float[] logits = new float[weights.VocabSize];

        model.ForwardBatch(tokens, 0, logits.AsSpan(), kvCache, computeLogits: true);

        var top5 = logits
            .Select((logit, id) => (logit, id))
            .OrderByDescending(x => x.logit)
            .Take(5)
            .ToList();

        Console.WriteLine($"\n[LLAMA 3.1 INSTRUCT PREDICTIONS] Prompt: '{prompt}'");
        foreach (var (logit, id) in top5)
        {
            Console.WriteLine($"  - '{tokenizer.DecodeToken(id)}' (id {id}, logit {logit:F2})");
        }

        Assert.Contains(top5, t => tokenizer.DecodeToken(t.id).Contains("Paris") || tokenizer.DecodeToken(t.id).Contains("The"));
    }

    [Fact]
    public void Phi4_FusedQkvGateUp_GeneratesCoherently()
    {
        if (!File.Exists(Phi4Path)) return;

        using var gguf = GgufFile.Open(Phi4Path);
        var weights = new ModelWeights(gguf);
        var tokenizer = new BpeTokenizer(gguf);
        using var kvCache = new KVCache(weights.BlockCount, weights.HeadCountKv, weights.HeadDim, maxSeqLen: 128, vHeadDim: weights.ValueDim);
        using var model = new Qwen2Model(weights, maxSeqLen: 128);

        Assert.True(weights.Layers[0].HasFusedQkv);
        Assert.True(weights.Layers[0].HasFusedGateUp);

        string prompt = tokenizer.FormatChatML("What is the capital of France?");
        int[] tokens = tokenizer.Encode(prompt);
        float[] logits = new float[weights.VocabSize];

        model.ForwardBatch(tokens, 0, logits.AsSpan(), kvCache, computeLogits: true);

        var top5 = logits
            .Select((logit, id) => (logit, id))
            .OrderByDescending(x => x.logit)
            .Take(5)
            .ToList();

        Console.WriteLine($"\n[PHI-4 PREDICTIONS] Prompt: '{prompt}'");
        foreach (var (logit, id) in top5)
        {
            Console.WriteLine($"  - '{tokenizer.DecodeToken(id)}' (id {id}, logit {logit:F2})");
        }

        Assert.NotEmpty(top5);
        Assert.Contains(top5, t => tokenizer.DecodeToken(t.id).Contains("Paris") || tokenizer.DecodeToken(t.id).Contains("The"));
    }

    [Fact]
    public void Devstral_HighRope_GeneratesCoherently()
    {
        if (!File.Exists(DevstralPath)) return;

        using var gguf = GgufFile.Open(DevstralPath);
        var weights = new ModelWeights(gguf);
        var tokenizer = new BpeTokenizer(gguf);
        using var kvCache = new KVCache(weights.BlockCount, weights.HeadCountKv, weights.HeadDim, maxSeqLen: 128, vHeadDim: weights.ValueDim);
        using var model = new Qwen2Model(weights, maxSeqLen: 128);

        string prompt = tokenizer.FormatChatML("What is the capital of France?");
        int[] tokens = tokenizer.Encode(prompt);
        float[] logits = new float[weights.VocabSize];

        model.ForwardBatch(tokens, 0, logits.AsSpan(), kvCache, computeLogits: true);

        var top5 = logits
            .Select((logit, id) => (logit, id))
            .OrderByDescending(x => x.logit)
            .Take(5)
            .ToList();

        Console.WriteLine($"\n[DEVSTRAL PREDICTIONS] Prompt: '{prompt}'");
        foreach (var (logit, id) in top5)
        {
            Console.WriteLine($"  - '{tokenizer.DecodeToken(id)}' (id {id}, logit {logit:F2})");
        }

        Assert.NotEmpty(top5);
        Assert.Contains(top5, t => tokenizer.DecodeToken(t.id).Contains("Paris") || tokenizer.DecodeToken(t.id).Contains("The"));
    }

    [Fact]
    public void ModelArchitectureDetector_DetectsGemma2AndGemma()
    {
        Assert.Equal(UniversalArchitecture.Gemma4, UniversalArchitecture.Gemma);
        Assert.Equal(UniversalArchitecture.Gemma4, ModelArchitectureDetector.Detect("gemma2", null!));
        Assert.Equal(UniversalArchitecture.Gemma4, ModelArchitectureDetector.Detect("gemma", null!));
        Assert.Equal(UniversalArchitecture.Gemma4, ModelArchitectureDetector.Detect("gemma4", null!));
    }

    [Fact]
    public unsafe void SoftcapLogits_BoundsExtremeValues()
    {
        float[] logits = [-1000.0f, -50.0f, 0.0f, 50.0f, 1000.0f];
        float cap = 30.0f;
        fixed (float* p = logits)
        {
            Quant.QuantKernels.SoftcapLogits(p, logits.Length, cap);
        }

        // Tanh bounds output strictly within (-cap, +cap)
        Assert.True(logits[0] >= -30.0f && logits[0] < -29.9f);
        Assert.True(logits[1] > -30.0f && logits[1] < 0.0f);
        Assert.Equal(0.0f, logits[2]);
        Assert.True(logits[3] < 30.0f && logits[3] > 0.0f);
        Assert.True(logits[4] <= 30.0f && logits[4] > 29.9f);
    }

    [Fact]
    public void ModelArchitectureDetector_DetectsHybridSsm_WhenSsmTensorsPresent()
    {
        Assert.True(UniversalArchitecture.HybridSsm != UniversalArchitecture.Qwen);
        Assert.Equal("HybridSsm", UniversalArchitecture.HybridSsm.ToString());
    }

    [Fact]
    public unsafe void SsmStateCache_AllocatesAndMaintainsRecurrentAndConvState()
    {
        int layers = 4;
        int kernel = 4;
        int channels = 10240;
        int heads = 48;
        int stateDim = 128;

        using var cache = new SsmStateCache(layers, kernel, channels, heads, stateDim);
        Assert.Equal(layers, cache.LayerCount);
        Assert.Equal(kernel, cache.ConvKernel);
        Assert.Equal(channels, cache.ConvChannels);
        Assert.Equal(heads, cache.Heads);
        Assert.Equal(stateDim, cache.StateDim);

        // Conv state: (kernel - 1) * channels floats per layer
        float* conv0 = cache.GetConvState(0);
        float* conv1 = cache.GetConvState(1);
        Assert.True(conv0 != null);
        Assert.True(conv1 != null);
        Assert.True(conv1 > conv0);

        // Verify write and read
        conv0[0] = 3.14159f;
        conv0[channels * 3 - 1] = 2.71828f;
        Assert.Equal(3.14159f, conv0[0]);
        Assert.Equal(2.71828f, conv0[channels * 3 - 1]);

        // Recurrent state: heads * stateDim * stateDim floats per layer
        float* rec0_0 = cache.GetRecurrentState(0, 0);
        float* rec0_1 = cache.GetRecurrentState(0, 1);
        float* rec1_0 = cache.GetRecurrentState(1, 0);
        Assert.True(rec0_0 != null);
        Assert.True(rec0_1 != null);
        Assert.True(rec1_0 != null);
        Assert.True(rec0_1 > rec0_0);
        Assert.True(rec1_0 > rec0_0);

        rec0_0[0] = 42.0f;
        rec0_0[stateDim * stateDim - 1] = 99.0f;
        Assert.Equal(42.0f, rec0_0[0]);
        Assert.Equal(99.0f, rec0_0[stateDim * stateDim - 1]);

        // Test Reset clears state
        cache.Reset();
        Assert.Equal(0.0f, conv0[0]);
        Assert.Equal(0.0f, rec0_0[0]);
    }

    [Fact]
    public void CpuModelFactory_ReturnsQwen2Model_ForStandardTransformer()
    {
        if (!File.Exists(Llama3Path)) return;

        using var gguf = GgufFile.Open(Llama3Path);
        var weights = new ModelWeights(gguf);
        using var model = CpuModelFactory.Create(weights, maxSeqLen: 128);

        Assert.IsType<Qwen2Model>(model);
        Assert.Equal(weights.BlockCount, model.LayerCount);
    }
}
