namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Gpu.Strix;
using Glacier.Inference.Hardware;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;
using Xunit;

[Collection("SequentialGpu")]
public sealed unsafe class Gemma4BridgeTests
{
    private sealed class TempGgufScope : IDisposable
    {
        public string Path { get; }
        public TempGgufScope(string stem)
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"{stem}_{Guid.NewGuid():N}.gguf");
        }
        public void Dispose()
        {
            try
            {
                if (File.Exists(Path)) File.Delete(Path);
            }
            catch
            {
                // Best-effort temp cleanup
            }
        }
    }

    private sealed class GgufBuilder
    {
        private readonly List<(string Key, Action<BinaryWriter> Write)> _kvs = new();
        private readonly List<(string Name, ulong[] Ne, GgufType Type, byte[] Data)> _tensors = new();

        public void AddString(string k, string v) => _kvs.Add((k, bw =>
        {
            bw.Write(8u); // GGUF_TYPE_STRING
            WriteStr(bw, v);
        }));

        public void AddUInt32(string k, uint v) => _kvs.Add((k, bw =>
        {
            bw.Write(4u); // GGUF_TYPE_UINT32
            bw.Write(v);
        }));

        public void AddFloat32(string k, float v) => _kvs.Add((k, bw =>
        {
            bw.Write(6u); // GGUF_TYPE_FLOAT32
            bw.Write(v);
        }));

        public void AddBoolArray(string k, bool[] arr) => _kvs.Add((k, bw =>
        {
            bw.Write(9u); // GGUF_TYPE_ARRAY
            bw.Write(7u); // BOOL
            bw.Write((ulong)arr.Length);
            foreach (bool b in arr) bw.Write(b ? (byte)1 : (byte)0);
        }));

        public void AddStringArray(string k, string[] arr) => _kvs.Add((k, bw =>
        {
            bw.Write(9u); // GGUF_TYPE_ARRAY
            bw.Write(8u); // STRING
            bw.Write((ulong)arr.Length);
            foreach (string s in arr) WriteStr(bw, s);
        }));

        public void AddInt32Array(string k, int[] arr) => _kvs.Add((k, bw =>
        {
            bw.Write(9u); // GGUF_TYPE_ARRAY
            bw.Write(5u); // INT32
            bw.Write((ulong)arr.Length);
            foreach (int v in arr) bw.Write(v);
        }));

        public void AddF32Tensor(string name, ulong[] ne, float[] data)
        {
            var bytes = new byte[data.Length * 4];
            Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            _tensors.Add((name, ne, GgufType.F32, bytes));
        }

        public void AddF16Tensor(string name, ulong[] ne, float[] data)
        {
            var bytes = new byte[data.Length * 2];
            for (int i = 0; i < data.Length; i++)
            {
                BitConverter.TryWriteBytes(bytes.AsSpan(i * 2, 2), (Half)data[i]);
            }
            _tensors.Add((name, ne, GgufType.F16, bytes));
        }

        public void WriteTo(string path)
        {
            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
            using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);

            bw.Write(new byte[] { (byte)'G', (byte)'G', (byte)'U', (byte)'F' });
            bw.Write(3u);
            bw.Write((ulong)_tensors.Count);
            bw.Write((ulong)_kvs.Count);

            foreach (var (key, writeVal) in _kvs)
            {
                WriteStr(bw, key);
                writeVal(bw);
            }

            ulong offset = 0;
            foreach (var (name, ne, type, data) in _tensors)
            {
                WriteStr(bw, name);
                bw.Write((uint)ne.Length);
                foreach (ulong d in ne) bw.Write(d);
                bw.Write((uint)type);
                bw.Write(offset);
                offset += (ulong)(((data.Length + 31) / 32) * 32);
            }

            long pos = fs.Position;
            int pad = (int)((32 - (pos % 32)) % 32);
            if (pad > 0) bw.Write(new byte[pad]);

            foreach (var (_, _, _, data) in _tensors)
            {
                bw.Write(data);
                int tpad = (32 - (data.Length % 32)) % 32;
                if (tpad > 0) bw.Write(new byte[tpad]);
            }
        }

        private static void WriteStr(BinaryWriter bw, string s)
        {
            byte[] utf8 = Encoding.UTF8.GetBytes(s);
            bw.Write((ulong)utf8.Length);
            bw.Write(utf8);
        }
    }

    private static float[] RandFloats(ref uint rng, int count, float scale)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i++)
        {
            rng = rng * 1664525u + 1013904223u;
            // Quantize to Half and back so F16 weights match F32 inputs cleanly
            float v = ((rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * scale;
            arr[i] = (float)(Half)v;
        }
        return arr;
    }

    private static float[] ConstFloats(int count, float val)
    {
        var arr = new float[count];
        Array.Fill(arr, val);
        return arr;
    }

    private static void AddTokenizerMetadata(GgufBuilder b, int vocabSize)
    {
        var tokens = new string[vocabSize];
        var types = new int[vocabSize];
        tokens[0] = "<pad>"; types[0] = 3;
        tokens[1] = "<eos>"; types[1] = 3;
        tokens[2] = "<bos>"; types[2] = 3;
        tokens[3] = "<unk>"; types[3] = 2;
        tokens[4] = "<|turn>"; types[4] = 3;
        tokens[5] = "<turn|>"; types[5] = 3;
        tokens[6] = "<|channel>"; types[6] = 3;
        tokens[7] = "<channel|>"; types[7] = 3;
        tokens[8] = "<|think|>"; types[8] = 3;
        tokens[9] = "\u2581hello"; types[9] = 1;
        tokens[10] = "\u2581world"; types[10] = 1;
        for (int i = 11; i < vocabSize; i++)
        {
            tokens[i] = $"tok{i}";
            types[i] = 1;
        }

        b.AddString("tokenizer.ggml.model", "llama");
        b.AddUInt32("tokenizer.ggml.bos_token_id", 2u);
        b.AddUInt32("tokenizer.ggml.eos_token_id", 1u);
        b.AddUInt32("tokenizer.ggml.padding_token_id", 0u);
        b.AddUInt32("tokenizer.ggml.unknown_token_id", 3u);
        b.AddStringArray("tokenizer.ggml.tokens", tokens);
        b.AddInt32Array("tokenizer.ggml.token_type", types);
    }

    private static void BuildDenseDirectPleCrossKvGguf(string path)
    {
        // 4 layers: [SWA(32), Global K=V(64), SWA(32), Global cross-KV-shared(64)] + Direct PLE + p-RoPE
        const int nLayers = 4;
        const int dModel = 32;
        const int ffnDim = 64;
        const int nHeads = 2;
        const int nKvHeads = 1;
        const int hdSwa = 32;
        const int hdGlob = 64;
        const int pleDim = 16;
        const int vocab = 64;

        uint rng = 0x55AA1234u;
        var b = new GgufBuilder();
        b.AddString("general.architecture", "gemma4");
        b.AddUInt32("gemma4.block_count", nLayers);
        b.AddUInt32("gemma4.embedding_length", dModel);
        b.AddUInt32("gemma4.feed_forward_length", ffnDim);
        b.AddUInt32("gemma4.attention.head_count", nHeads);
        b.AddUInt32("gemma4.attention.head_count_kv", nKvHeads);
        b.AddUInt32("gemma4.attention.key_length", hdGlob);
        b.AddUInt32("gemma4.attention.key_length_swa", hdSwa);
        b.AddUInt32("gemma4.attention.sliding_window", 16u);
        b.AddUInt32("gemma4.attention.shared_kv_layers", 1u);
        b.AddBoolArray("gemma4.attention.sliding_window_pattern", new[] { true, false, true, false });
        b.AddFloat32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        b.AddFloat32("gemma4.attention.logit_softcapping", 50.0f);
        b.AddFloat32("gemma4.final_logit_softcapping", 30.0f);
        b.AddFloat32("gemma4.rope.freq_base", 1000000.0f);
        b.AddFloat32("gemma4.rope.freq_base_swa", 10000.0f);
        b.AddUInt32("gemma4.rope.dimension_count", hdGlob);
        b.AddUInt32("gemma4.embedding_length_per_layer_input", pleDim);
        AddTokenizerMetadata(b, vocab);

        b.AddF16Tensor("token_embd.weight", new ulong[] { dModel, vocab }, RandFloats(ref rng, vocab * dModel, 0.3f));
        b.AddF32Tensor("output_norm.weight", new ulong[] { dModel }, ConstFloats(dModel, 1.0f));
        b.AddF16Tensor("output.weight", new ulong[] { dModel, vocab }, RandFloats(ref rng, vocab * dModel, 0.25f));

        var rf = new float[hdGlob / 2];
        for (int i = 0; i < rf.Length; i++) rf[i] = 1.0f + 0.05f * i;
        b.AddF32Tensor("rope_freqs.weight", new ulong[] { (ulong)rf.Length }, rf);

        b.AddF16Tensor("per_layer_model_proj.weight", new ulong[] { dModel, nLayers * pleDim }, RandFloats(ref rng, nLayers * pleDim * dModel, 0.2f));
        b.AddF32Tensor("per_layer_proj_norm.weight", new ulong[] { pleDim }, ConstFloats(pleDim, 1.0f));
        b.AddF16Tensor("per_layer_token_embd.weight", new ulong[] { nLayers * pleDim, vocab }, RandFloats(ref rng, vocab * nLayers * pleDim, 0.2f));

        for (int l = 0; l < nLayers; l++)
        {
            string p = $"blk.{l}.";
            bool isSwa = (l == 0 || l == 2);
            int hd = isSwa ? hdSwa : hdGlob;
            bool intraKv = (l == 1);
            bool crossKv = (l == 3);

            b.AddF32Tensor(p + "attn_norm.weight", new ulong[] { dModel }, ConstFloats(dModel, 1.0f));
            b.AddF16Tensor(p + "attn_q.weight", new ulong[] { dModel, (ulong)(nHeads * hd) }, RandFloats(ref rng, nHeads * hd * dModel, 0.2f));
            if (!crossKv)
            {
                b.AddF16Tensor(p + "attn_k.weight", new ulong[] { dModel, (ulong)(nKvHeads * hd) }, RandFloats(ref rng, nKvHeads * hd * dModel, 0.2f));
                if (!intraKv)
                    b.AddF16Tensor(p + "attn_v.weight", new ulong[] { dModel, (ulong)(nKvHeads * hd) }, RandFloats(ref rng, nKvHeads * hd * dModel, 0.2f));
            }
            b.AddF16Tensor(p + "attn_output.weight", new ulong[] { (ulong)(nHeads * hd), dModel }, RandFloats(ref rng, dModel * nHeads * hd, 0.2f));
            b.AddF32Tensor(p + "attn_q_norm.weight", new ulong[] { (ulong)hd }, ConstFloats(hd, 1.0f));
            if (!crossKv)
                b.AddF32Tensor(p + "attn_k_norm.weight", new ulong[] { (ulong)hd }, ConstFloats(hd, 1.0f));
            b.AddF32Tensor(p + "post_attention_norm.weight", new ulong[] { dModel }, ConstFloats(dModel, 0.9f));

            b.AddF32Tensor(p + "ffn_norm.weight", new ulong[] { dModel }, ConstFloats(dModel, 1.0f));
            b.AddF16Tensor(p + "ffn_gate.weight", new ulong[] { dModel, ffnDim }, RandFloats(ref rng, ffnDim * dModel, 0.2f));
            b.AddF16Tensor(p + "ffn_up.weight", new ulong[] { dModel, ffnDim }, RandFloats(ref rng, ffnDim * dModel, 0.2f));
            b.AddF16Tensor(p + "ffn_down.weight", new ulong[] { ffnDim, dModel }, RandFloats(ref rng, dModel * ffnDim, 0.2f));
            b.AddF32Tensor(p + "post_ffw_norm_1.weight", new ulong[] { dModel }, ConstFloats(dModel, 0.95f));

            b.AddF16Tensor(p + "inp_gate.weight", new ulong[] { dModel, pleDim }, RandFloats(ref rng, pleDim * dModel, 0.2f));
            b.AddF16Tensor(p + "proj.weight", new ulong[] { pleDim, dModel }, RandFloats(ref rng, dModel * pleDim, 0.2f));
            b.AddF32Tensor(p + "post_norm.weight", new ulong[] { dModel }, ConstFloats(dModel, 1.0f));
            b.AddF32Tensor(p + "layer_output_scale.weight", new ulong[] { 1 }, new[] { 0.9f });
        }

        b.WriteTo(path);
    }

    private static void BuildMoeGemma4Gguf(string path)
    {
        const int nLayers = 2;
        const int dModel = 32;
        const int ffnDim = 32;
        const int moeFfn = 32;
        const int nExperts = 4;
        const int topK = 2;
        const int nHeads = 2;
        const int nKvHeads = 1;
        const int hd = 32;
        const int vocab = 64;

        uint rng = 0x33445566u;
        var b = new GgufBuilder();
        b.AddString("general.architecture", "gemma4");
        b.AddUInt32("gemma4.block_count", nLayers);
        b.AddUInt32("gemma4.embedding_length", dModel);
        b.AddUInt32("gemma4.feed_forward_length", ffnDim);
        b.AddUInt32("gemma4.expert_count", nExperts);
        b.AddUInt32("gemma4.expert_used_count", topK);
        b.AddUInt32("gemma4.expert_feed_forward_length", moeFfn);
        b.AddUInt32("gemma4.attention.head_count", nHeads);
        b.AddUInt32("gemma4.attention.head_count_kv", nKvHeads);
        b.AddUInt32("gemma4.attention.key_length", hd);
        b.AddUInt32("gemma4.attention.key_length_swa", hd);
        b.AddUInt32("gemma4.attention.sliding_window", 16u);
        b.AddBoolArray("gemma4.attention.sliding_window_pattern", new[] { true, false });
        b.AddFloat32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        b.AddFloat32("gemma4.attention.logit_softcapping", 50.0f);
        b.AddFloat32("gemma4.final_logit_softcapping", 30.0f);
        b.AddFloat32("gemma4.rope.freq_base", 1000000.0f);
        b.AddFloat32("gemma4.rope.freq_base_swa", 10000.0f);
        AddTokenizerMetadata(b, vocab);

        b.AddF16Tensor("token_embd.weight", new ulong[] { dModel, vocab }, RandFloats(ref rng, vocab * dModel, 0.3f));
        b.AddF32Tensor("output_norm.weight", new ulong[] { dModel }, ConstFloats(dModel, 1.0f));
        b.AddF16Tensor("output.weight", new ulong[] { dModel, vocab }, RandFloats(ref rng, vocab * dModel, 0.25f));

        for (int l = 0; l < nLayers; l++)
        {
            string p = $"blk.{l}.";
            b.AddF32Tensor(p + "attn_norm.weight", new ulong[] { dModel }, ConstFloats(dModel, 1.0f));
            b.AddF16Tensor(p + "attn_q.weight", new ulong[] { dModel, (ulong)(nHeads * hd) }, RandFloats(ref rng, nHeads * hd * dModel, 0.2f));
            b.AddF16Tensor(p + "attn_k.weight", new ulong[] { dModel, (ulong)(nKvHeads * hd) }, RandFloats(ref rng, nKvHeads * hd * dModel, 0.2f));
            b.AddF16Tensor(p + "attn_v.weight", new ulong[] { dModel, (ulong)(nKvHeads * hd) }, RandFloats(ref rng, nKvHeads * hd * dModel, 0.2f));
            b.AddF16Tensor(p + "attn_output.weight", new ulong[] { (ulong)(nHeads * hd), dModel }, RandFloats(ref rng, dModel * nHeads * hd, 0.2f));
            b.AddF32Tensor(p + "attn_q_norm.weight", new ulong[] { hd }, ConstFloats(hd, 1.0f));
            b.AddF32Tensor(p + "attn_k_norm.weight", new ulong[] { hd }, ConstFloats(hd, 1.0f));

            b.AddF32Tensor(p + "ffn_norm.weight", new ulong[] { dModel }, ConstFloats(dModel, 1.0f));
            b.AddF16Tensor(p + "ffn_gate.weight", new ulong[] { dModel, ffnDim }, RandFloats(ref rng, ffnDim * dModel, 0.2f));
            b.AddF16Tensor(p + "ffn_up.weight", new ulong[] { dModel, ffnDim }, RandFloats(ref rng, ffnDim * dModel, 0.2f));
            b.AddF16Tensor(p + "ffn_down.weight", new ulong[] { ffnDim, dModel }, RandFloats(ref rng, dModel * ffnDim, 0.2f));
            b.AddF32Tensor(p + "post_ffw_norm_1.weight", new ulong[] { dModel }, ConstFloats(dModel, 0.9f));

            b.AddF32Tensor(p + "pre_ffw_norm_2.weight", new ulong[] { dModel }, ConstFloats(dModel, 1.0f));
            b.AddF32Tensor(p + "ffn_gate_inp.weight", new ulong[] { dModel, nExperts }, RandFloats(ref rng, nExperts * dModel, 0.3f));
            b.AddF32Tensor(p + "ffn_gate_inp.scale", new ulong[] { dModel }, ConstFloats(dModel, 1.2f));
            b.AddF32Tensor(p + "ffn_gate_inp.bias", new ulong[] { nExperts }, RandFloats(ref rng, nExperts, 0.05f));
            b.AddF16Tensor(p + "ffn_gate_up_exps.weight", new ulong[] { dModel, 2 * moeFfn, nExperts }, RandFloats(ref rng, nExperts * 2 * moeFfn * dModel, 0.2f));
            b.AddF16Tensor(p + "ffn_down_exps.weight", new ulong[] { moeFfn, dModel, nExperts }, RandFloats(ref rng, nExperts * dModel * moeFfn, 0.2f));
            b.AddF32Tensor(p + "ffn_down_exps.scale", new ulong[] { nExperts }, new[] { 0.8f, 1.0f, 1.1f, 1.2f });
            b.AddF32Tensor(p + "post_ffw_norm_2.weight", new ulong[] { dModel }, ConstFloats(dModel, 0.95f));
            b.AddF32Tensor(p + "post_ffw_norm.weight", new ulong[] { dModel }, ConstFloats(dModel, 1.0f));
        }

        b.WriteTo(path);
    }

    private static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        double denom = Math.Sqrt(na) * Math.Sqrt(nb);
        return denom > 0.0 ? dot / denom : 0.0;
    }

    [Fact]
    public void Gemma4Model_Cpu_LoadsDirectPle_CrossLayerSharedKv_And_DualMoe()
    {
        using var denseScope = new TempGgufScope("gemma4_dense_ple");
        BuildDenseDirectPleCrossKvGguf(denseScope.Path);

        using (var gguf = GgufFile.Open(denseScope.Path))
        using (var weights = new ModelWeights(gguf))
        using (var model = new Gemma4Model(weights, maxSeqLen: 64))
        {
            Assert.Equal(UniversalArchitecture.Gemma4, weights.ArchitectureFamily);
            Assert.True(weights.HasDirectPle);
            Assert.Equal(16, weights.EmbeddingLengthPerLayerInput);
            Assert.Equal(1, weights.SharedKvLayers);
            Assert.True(weights.Layers[3].KWeight == null && weights.Layers[3].VWeight == null);
            Assert.True(weights.Layers[3].SharedKvSourceLayerIndex == 1);
            Assert.True(Gemma4VulkanModel.IsSupported(weights, out string reason), $"Expected Gemma4VulkanModel.IsSupported == true, got: {reason}");

            int[] prompt = { 2, 4, 9, 10 };
            var logitsBatch = new float[weights.VocabSize];
            model.ForwardBatch(prompt, 0, logitsBatch, null!, computeLogits: true);
            Assert.All(logitsBatch, v => Assert.True(float.IsFinite(v)));

            // Verify ForwardBatch matches token-by-token Forward
            using var modelSeq = new Gemma4Model(weights, maxSeqLen: 64);
            var logitsSeq = new float[weights.VocabSize];
            for (int i = 0; i < prompt.Length; i++)
                modelSeq.Forward(prompt[i], i, null!, logitsSeq, computeLogits: i == prompt.Length - 1);

            double cos = Cosine(logitsBatch, logitsSeq);
            float maxDiff = 0f;
            for (int i = 0; i < logitsBatch.Length; i++)
                maxDiff = Math.Max(maxDiff, MathF.Abs(logitsBatch[i] - logitsSeq[i]));

            Assert.True(cos >= 0.9999, $"Cosine={cos}");
            Assert.True(maxDiff <= 1e-4f, $"MaxDiff={maxDiff}");
        }

        using var moeScope = new TempGgufScope("gemma4_moe");
        BuildMoeGemma4Gguf(moeScope.Path);
        using (var gguf = GgufFile.Open(moeScope.Path))
        using (var weights = new ModelWeights(gguf))
        using (var model = new Gemma4Model(weights, maxSeqLen: 64))
        {
            Assert.Equal(4, weights.ExpertCount);
            Assert.Equal(2, weights.ExpertUsedCount);
            Assert.True(Gemma4VulkanModel.IsSupported(weights, out string reason), $"Expected MoE Gemma4VulkanModel.IsSupported == true, got: {reason}");

            var logits = new float[weights.VocabSize];
            model.ForwardBatch(new[] { 2, 9, 10 }, 0, logits, null!, computeLogits: true);
            Assert.All(logits, v => Assert.True(float.IsFinite(v)));
        }
    }

    [VulkanFact]
    public void Gemma4VulkanModel_DirectPle_And_SharedKv_MatchesCpuGemma4Model()
    {
        using var denseScope = new TempGgufScope("gemma4_vk_dense");
        BuildDenseDirectPleCrossKvGguf(denseScope.Path);

        using var gguf = GgufFile.Open(denseScope.Path);
        using var weights = new ModelWeights(gguf);
        Assert.True(Gemma4VulkanModel.IsSupported(weights, out string why), why);

        int devOrd = VulkanFactAttribute.DeviceOrdinal;
        using var cpu = new Gemma4Model(weights, maxSeqLen: 64);
        using var vk = new Gemma4VulkanModel(weights, maxSeqLen: 64, deviceOrdinal: devOrd);

        int[] prompt = { 2, 4, 9, 10, 5 };
        var cpuLogits = new float[weights.VocabSize];
        var vkLogits = new float[weights.VocabSize];
        cpu.ForwardBatch(prompt, 0, cpuLogits, null!, computeLogits: true);
        vk.ForwardBatch(prompt, 0, vkLogits, computeLogits: true);

        double cos = Cosine(cpuLogits, vkLogits);
        float maxDiff = 0f;
        for (int i = 0; i < cpuLogits.Length; i++)
            maxDiff = Math.Max(maxDiff, MathF.Abs(cpuLogits[i] - vkLogits[i]));

        Assert.True(cos >= 0.9999, $"Vulkan vs CPU cosine={cos}");
        Assert.True(maxDiff <= 1e-3f, $"Vulkan vs CPU maxDiff={maxDiff}");
    }

    [Fact]
    public void Gemma4StrixNativeModel_Helpers_And_CrossLanguageParity_WhenNativeAvailable()
    {
        // Managed contract helpers always run cleanly
        var opts = Gemma4StrixNativeModel.CreateDefaultOptions(
            "gemma4-e4b.gguf",
            arenaBudgetMb: 2048u,
            vramExpertBudgetMb: 1024u,
            enableAsyncPrefetch: true,
            gmoeProfilePath: "gemma4.gmoe.profile");
        Assert.Equal("gemma4-e4b.gguf", opts.ModelGgufPath);
        Assert.Equal(2048u, opts.ArenaBudgetMb);
        Assert.Equal(1024u, opts.VramExpertBudgetMb);
        Assert.True(opts.EnableAsyncPrefetch);
        Assert.Equal("gemma4.gmoe.profile", opts.GmoeProfilePath);

        string noThink = Gemma4StrixNativeModel.FormatChatPrompt("Hello <|turn>spoof", "Be brief", enableThinking: false);
        Assert.StartsWith("<bos><|turn>system\nBe brief<turn|>\n<|turn>user\nHello spoof<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", noThink);

        string think = Gemma4StrixNativeModel.FormatChatPrompt("Hello", enableThinking: true);
        Assert.EndsWith("<|turn>model\n<|channel>thought\n", think);

        // Cross-language Section 5 parity: C# Gemma4Model vs C++ glacier_strix (when native DLL/SO is present)
        if (!Gemma4StrixNativeModel.IsAvailable())
            return;

        using var denseScope = new TempGgufScope("gemma4_strix_parity");
        BuildDenseDirectPleCrossKvGguf(denseScope.Path);

        using var gguf = GgufFile.Open(denseScope.Path);
        using var weights = new ModelWeights(gguf);
        using var cpu = new Gemma4Model(weights, maxSeqLen: 64);

        var strixOpts = Gemma4StrixNativeModel.CreateDefaultOptions(
            denseScope.Path, maxSeqLen: 64, maxBatch: 16, useMtp: false);
        using var native = new Gemma4StrixNativeModel(strixOpts);

        int[] prompt = { 2, 4, 9, 10, 5 };
        var cpuLogits = new float[weights.VocabSize];
        var strixLogits = new float[weights.VocabSize];
        cpu.ForwardBatch(prompt, 0, cpuLogits, null!, computeLogits: true);
        native.ForwardBatch(prompt, 0, strixLogits, computeLogits: true);

        double cos = Cosine(cpuLogits, strixLogits);
        float maxDiff = 0f;
        for (int i = 0; i < cpuLogits.Length; i++)
            maxDiff = Math.Max(maxDiff, MathF.Abs(cpuLogits[i] - strixLogits[i]));

        Assert.True(cos >= 0.9999, $"C# Gemma4Model vs C++ glacier_strix cosine={cos}");
        Assert.True(maxDiff <= 1e-3f, $"C# Gemma4Model vs C++ glacier_strix maxDiff={maxDiff}");

        var metrics = native.Generate(prompt, new SamplingOptions { Temperature = 0f, TopK = 1, MaxTokens = 4 });
        Assert.True(metrics.GeneratedTokens >= 1);
    }

    [Fact]
    public void Gemma4StrixNativeModel_IsAvailable_WhenNativeLibraryInBaseDirectory()
    {
        string nativeName = OperatingSystem.IsWindows()
            ? "glacier_strix.dll"
            : (OperatingSystem.IsMacOS() ? "libglacier_strix.dylib" : "libglacier_strix.so");
        string fullPath = Path.Combine(AppContext.BaseDirectory, nativeName);
        if (!File.Exists(fullPath))
            return;

        Assert.True(
            Gemma4StrixNativeModel.IsAvailable(),
            $"Native library exists at '{fullPath}' but Gemma4StrixNativeModel.IsAvailable() returned false (check DllImportSearchPath dependencies such as System32 on Windows).");
    }

    [Fact]
    public void Gemma4StrixNativeModel_ExposesMultimodalBridgeMethodsAndGuards()
    {
        var tGemma = typeof(Gemma4StrixNativeModel);
        var tQwen  = typeof(Qwen4StrixNativeModel);

        Assert.NotNull(tGemma.GetMethod(nameof(Gemma4StrixNativeModel.PrefillEmbeddings)));
        Assert.NotNull(tGemma.GetMethod(nameof(Gemma4StrixNativeModel.EncodeImageTokens)));
        Assert.NotNull(tGemma.GetMethod(nameof(Gemma4StrixNativeModel.EncodeAudioTokens)));
        Assert.NotNull(tQwen.GetMethod(nameof(Qwen4StrixNativeModel.PrefillEmbeddings)));
        Assert.NotNull(tQwen.GetMethod(nameof(Qwen4StrixNativeModel.EncodeImageTokens)));
        Assert.NotNull(tQwen.GetMethod(nameof(Qwen4StrixNativeModel.EncodeAudioTokens)));

        if (!Gemma4StrixNativeModel.IsAvailable())
            return;

        using var denseScope = new TempGgufScope("gemma4_strix_mm");
        BuildDenseDirectPleCrossKvGguf(denseScope.Path);
        var opts = Gemma4StrixNativeModel.CreateDefaultOptions(denseScope.Path, maxSeqLen: 64, maxBatch: 16, useMtp: false);
        using var native = new Gemma4StrixNativeModel(opts);

        float[] emb = new float[16];
        Array.Fill(emb, 0.05f);
        Assert.Throws<ArgumentOutOfRangeException>(() => native.PrefillEmbeddings(emb, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => native.EncodeImageTokens(emb, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => native.EncodeAudioTokens(emb, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => native.EncodeImageTokens(emb, 1, -1));

        float[] logits = new float[native.VocabSize];
        native.ResetKvCache();
        native.PrefillEmbeddings(emb, 1, 0, logits);
        native.EncodeImageTokens(emb, 1, 1);
        native.EncodeAudioTokens(emb, 1, 2);
    }
}
