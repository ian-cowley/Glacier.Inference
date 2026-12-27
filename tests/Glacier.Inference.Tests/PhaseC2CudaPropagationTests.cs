using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Inference.Tests;

[Collection("SequentialGpu")]
public sealed class PhaseC2CudaPropagationTests
{
    private readonly ITestOutputHelper _output;

    public PhaseC2CudaPropagationTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void FrSpec_EmbeddedGemma4_And_LoadFrSpecBinary_Work()
    {
        var top16k = DraftVocabularySubset.LoadEmbeddedGemma4FrSpec(262_144, 16_384);
        Assert.Equal(262_144, top16k.FullVocabSize);
        Assert.Equal(16_384, top16k.SubsetSize);
        Assert.Equal(16_384, top16k.SubsetTokenIds.Length);

        var span16k = top16k.SubsetTokenIds.Span;
        for (int i = 1; i < span16k.Length; i++)
        {
            Assert.True(span16k[i] > span16k[i - 1], "FR-Spec subset token IDs must be strictly sorted and unique.");
        }
        Assert.Equal(0, top16k.FindSubsetIndex(span16k[0]));
        Assert.Equal(span16k.Length - 1, top16k.FindSubsetIndex(span16k[^1]));

        var top32k = DraftVocabularySubset.LoadEmbeddedGemma4FrSpec(262_144, 32_768);
        Assert.Equal(32_768, top32k.SubsetSize);

        var viaHelper = DraftVocabularySubset.CreateForShortlist(262_144, 16_384);
        Assert.NotNull(viaHelper);
        Assert.Equal(16_384, viaHelper!.SubsetSize);

        var genericShort = DraftVocabularySubset.CreateForShortlist(32_000, 4_096);
        Assert.NotNull(genericShort);
        Assert.Equal(4_096, genericShort!.SubsetSize);

        // Round-trip raw uint32 binary and GDVB via LoadFrSpecBinary
        string rawPath = Path.Combine(Path.GetTempPath(), $"frspec_raw_{Guid.NewGuid():N}.bin");
        string gdvbPath = Path.Combine(Path.GetTempPath(), $"frspec_gdvb_{Guid.NewGuid():N}.bin");
        try
        {
            byte[] rawBytes = new byte[8 * sizeof(uint)];
            uint[] ids = [42u, 7u, 100u, 3u, 500u, 19u, 999u, 1u];
            for (int i = 0; i < ids.Length; i++)
                BinaryPrimitives.WriteUInt32LittleEndian(rawBytes.AsSpan(i * 4, 4), ids[i]);
            File.WriteAllBytes(rawPath, rawBytes);

            var loadedRaw = DraftVocabularySubset.LoadFrSpecBinary(rawPath, 1024, shortlistRows: 5);
            Assert.Equal(5, loadedRaw.SubsetSize);
            Assert.True(loadedRaw.ContainsTokenId(42));
            Assert.True(loadedRaw.ContainsTokenId(500));
            Assert.False(loadedRaw.ContainsTokenId(999));

            loadedRaw.SaveBinary(gdvbPath);
            var loadedGdvb = DraftVocabularySubset.LoadFrSpecBinary(gdvbPath, 1024, shortlistRows: 3);
            Assert.Equal(3, loadedGdvb.SubsetSize);
        }
        finally
        {
            if (File.Exists(rawPath)) File.Delete(rawPath);
            if (File.Exists(gdvbPath)) File.Delete(gdvbPath);
        }
    }

    [Fact]
    public unsafe void MoDesTopP_And_MoeSpecBudget_PreserveMass_And_PruneTail()
    {
        // Case 1: MoDES Top-P prunes tail experts and renormalizes kept mass
        int* idx = stackalloc int[4] { 3, 1, 7, 2 };
        float* w = stackalloc float[4] { 0.65f, 0.25f, 0.07f, 0.03f };
        int kept = QuantKernels.ApplyMoDesTopP(idx, w, 4, 0.85f);
        Assert.Equal(2, kept);
        Assert.Equal(3, idx[0]);
        Assert.Equal(1, idx[1]);
        Assert.Equal(-1, idx[2]);
        Assert.Equal(-1, idx[3]);
        Assert.Equal(0f, w[2]);
        Assert.Equal(0f, w[3]);
        Assert.InRange(MathF.Abs((w[0] + w[1]) - 1.0f), 0f, 1e-6f);

        // Case 2: Always keeps k=0 even when modesTopP is tiny
        int* idx2 = stackalloc int[4] { 5, 2, 1, 0 };
        float* w2 = stackalloc float[4] { 0.50f, 0.30f, 0.15f, 0.05f };
        int kept2 = QuantKernels.ApplyMoDesTopP(idx2, w2, 4, 0.10f);
        Assert.Equal(1, kept2);
        Assert.Equal(5, idx2[0]);
        Assert.InRange(MathF.Abs(w2[0] - 1.0f), 0f, 1e-6f);
        Assert.Equal(-1, idx2[1]);

        // Case 3: MoE-Spec verify-only budgeting caps distinct experts while keeping each token's top-1
        int[] batchIdx = [0, 1, 2, 3, 0, 4, 5, 6];
        float[] batchW = [0.60f, 0.20f, 0.15f, 0.05f, 0.50f, 0.30f, 0.12f, 0.08f];
        int activeSlots = QuantKernels.ApplyMoeSpecBudget(batchIdx, batchW, batchSize: 2, topK: 4, expertCount: 8, budget: 3);
        Assert.True(activeSlots < 8);
        Assert.Equal(0, batchIdx[0]); // token 0 top-1 preserved
        Assert.Equal(0, batchIdx[4]); // token 1 top-1 preserved
        float sum0 = batchW[0] + batchW[1] + batchW[2] + batchW[3];
        float sum1 = batchW[4] + batchW[5] + batchW[6] + batchW[7];
        Assert.InRange(MathF.Abs(sum0 - 1.0f), 0f, 1e-5f);
        Assert.InRange(MathF.Abs(sum1 - 1.0f), 0f, 1e-5f);
    }

    [Fact]
    public void PagedTq3Single_Matches_Fp16_OnCuda_Hd64_And_Hd128()
    {
        if (!GpuContext.IsSupported) return;

        foreach (int headDim in new[] { 64, 128 })
        {
            int nHeads = 4;
            int nHeadsKv = 2;
            int dim = nHeads * headDim;
            string path = WriteSyntheticDenseGguf(layers: 2, dim: dim, nHeads: nHeads, nHeadsKv: nHeadsKv, headDim: headDim, ffnDim: dim * 2, vocab: 64);
            try
            {
                using var gguf = GgufFile.Open(path);
                using var weights = new ModelWeights(gguf);
                using var gpu = new GpuContext(0);

                int blockSize = 16;
                int totalBlocks = 16;
                var (kBytesF16, vBytesF16) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, weights.BlockCount, nHeadsKv, headDim, headDim, blockSize, KvCachePrecision.Fp16);
                var (kBytesTq3, vBytesTq3) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, weights.BlockCount, nHeadsKv, headDim, headDim, blockSize, KvCachePrecision.TurboQuant3);

                IntPtr dKF16 = gpu.AllocateDevice(kBytesF16);
                IntPtr dVF16 = gpu.AllocateDevice(vBytesF16);
                IntPtr dKTq3 = gpu.AllocateDevice(kBytesTq3);
                IntPtr dVTq3 = gpu.AllocateDevice(vBytesTq3);
                IntPtr dBt = gpu.AllocateDevice((nuint)(totalBlocks * sizeof(int)));
                try
                {
                    int[] bt = new int[totalBlocks];
                    for (int i = 0; i < totalBlocks; i++) bt[i] = i;
                    unsafe { fixed (int* pBt = bt) gpu.CopyToDevice(dBt, (IntPtr)pBt, (nuint)(totalBlocks * sizeof(int))); }

                    int[] prompt = [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61];
                    int[] decodeTokens = [3, 11, 19, 27, 35, 43, 51, 59];

                    float[] logitsF16 = new float[weights.VocabSize];
                    float[] logitsContigTq3 = new float[weights.VocabSize];
                    float[] logitsPagedTq3 = new float[weights.VocabSize];
                    using (var mF16 = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: KvCachePrecision.Fp16, allocateContiguousKvCache: false))
                    {
                        mF16.ForwardPagedBatch(prompt, 0, dKF16, dVF16, dBt, blockSize, KvCachePrecision.Fp16, Span<float>.Empty, computeLogits: false);
                        for (int i = 0; i < decodeTokens.Length; i++)
                            mF16.ForwardPagedToken(decodeTokens[i], prompt.Length + i, dKF16, dVF16, dBt, blockSize, KvCachePrecision.Fp16, logitsF16, computeLogits: true);
                    }
                    using (var mContigTq3 = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: KvCachePrecision.TurboQuant3, allocateContiguousKvCache: true))
                    {
                        mContigTq3.ForwardBatch(prompt, 0, Span<float>.Empty, computeLogits: false);
                        for (int i = 0; i < decodeTokens.Length; i++)
                            mContigTq3.Forward(decodeTokens[i], prompt.Length + i, null, logitsContigTq3, computeLogits: true);
                    }
                    using (var mTq3 = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: KvCachePrecision.TurboQuant3, allocateContiguousKvCache: false))
                    {
                        mTq3.ForwardPagedBatch(prompt, 0, dKTq3, dVTq3, dBt, blockSize, KvCachePrecision.TurboQuant3, Span<float>.Empty, computeLogits: false);
                        for (int i = 0; i < decodeTokens.Length; i++)
                            mTq3.ForwardPagedToken(decodeTokens[i], prompt.Length + i, dKTq3, dVTq3, dBt, blockSize, KvCachePrecision.TurboQuant3, logitsPagedTq3, computeLogits: true);
                    }

                    double cosContigVsF16 = CosineSimilarity(logitsF16, logitsContigTq3);
                    double cosPagedVsF16 = CosineSimilarity(logitsF16, logitsPagedTq3);
                    double cosPagedVsContig = CosineSimilarity(logitsContigTq3, logitsPagedTq3);
                    float maxDiffPagedVsContig = MaxAbsDiff(logitsContigTq3, logitsPagedTq3);
                    _output.WriteLine($"hd={headDim}: contigTq3_vs_fp16={cosContigVsF16:F6} | pagedTq3_vs_fp16={cosPagedVsF16:F6} | pagedTq3_vs_contigTq3={cosPagedVsContig:F8} (maxAbs={maxDiffPagedVsContig:E3})");
                    Assert.True(cosPagedVsContig >= 0.99999, $"Expected Paged TQ3 == Contiguous TQ3 (hd={headDim}) cos >= 0.99999, got {cosPagedVsContig:F8} (maxAbs={maxDiffPagedVsContig:E3})");
                }
                finally
                {
                    gpu.FreeDevice(dKF16); gpu.FreeDevice(dVF16);
                    gpu.FreeDevice(dKTq3); gpu.FreeDevice(dVTq3);
                    gpu.FreeDevice(dBt);
                }
            }
            finally
            {
                if (File.Exists(path)) File.Delete(path);
            }
        }
    }

    [Fact]
    public void PagedTq3_GptOss_CompactSwa_And_AttnSinks_Matches_ContiguousTq3()
    {
        if (!GpuContext.IsSupported) return;

        int layers = 4;
        int nHeads = 16;
        int nHeadsKv = 2;
        int headDim = 64;
        int dim = 128;
        int ffnDim = 256;
        int vocab = 64;
        int slidingWindow = 128;
        string path = Path.Combine(Path.GetTempPath(), $"glacier_c2_gptoss_{Guid.NewGuid():N}.gguf");
        try
        {
            var rng = new Random(313);
            int qDim = nHeads * headDim;
            int kvDim = nHeadsKv * headDim;
            var tensors = new System.Collections.Generic.List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)>
            {
                ("token_embd.weight", [(ulong)dim, (ulong)vocab], GgufType.F32, FloatsToBytes(RandF32(rng, vocab * dim, 0.2f))),
                ("output_norm.weight", [(ulong)dim], GgufType.F32, FloatsToBytes(OnesF32(dim))),
                ("output.weight", [(ulong)dim, (ulong)vocab], GgufType.F32, FloatsToBytes(RandF32(rng, vocab * dim, 0.1f)))
            };
            for (int l = 0; l < layers; l++)
            {
                float[] sinks = new float[nHeads];
                for (int h = 0; h < nHeads; h++) sinks[h] = 2.0f + (float)(rng.NextDouble() * 8.0);
                tensors.Add(($"blk.{l}.attn_norm.weight", [(ulong)dim], GgufType.F32, FloatsToBytes(OnesF32(dim))));
                tensors.Add(($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], GgufType.F32, FloatsToBytes(RandF32(rng, qDim * dim, 0.08f))));
                tensors.Add(($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], GgufType.F32, FloatsToBytes(RandF32(rng, kvDim * dim, 0.08f))));
                tensors.Add(($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], GgufType.F32, FloatsToBytes(RandF32(rng, kvDim * dim, 0.08f))));
                tensors.Add(($"blk.{l}.attn_sinks.weight", [(ulong)nHeads], GgufType.F32, FloatsToBytes(sinks)));
                tensors.Add(($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], GgufType.F32, FloatsToBytes(RandF32(rng, dim * qDim, 0.08f))));
                tensors.Add(($"blk.{l}.ffn_norm.weight", [(ulong)dim], GgufType.F32, FloatsToBytes(OnesF32(dim))));
                tensors.Add(($"blk.{l}.ffn_gate.weight", [(ulong)dim, (ulong)ffnDim], GgufType.F32, FloatsToBytes(RandF32(rng, ffnDim * dim, 0.08f))));
                tensors.Add(($"blk.{l}.ffn_up.weight", [(ulong)dim, (ulong)ffnDim], GgufType.F32, FloatsToBytes(RandF32(rng, ffnDim * dim, 0.08f))));
                tensors.Add(($"blk.{l}.ffn_down.weight", [(ulong)ffnDim, (ulong)dim], GgufType.F32, FloatsToBytes(RandF32(rng, dim * ffnDim, 0.08f))));
            }
            WriteGgufFileWithSwa(path, "gpt-oss", layers, dim, nHeads, nHeadsKv, headDim, ffnDim, vocab, slidingWindow, tensors);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            using var gpu = new GpuContext(0);

            int blockSize = 16;
            int maxSeq = 256;
            int totalBlocks = 32;
            int fullLayers = Qwen2GpuModel.CountFullAttentionLayers(weights);
            int swaLayers = Qwen2GpuModel.CountSwaLayers(weights);
            int swaBlocksPerSeq = Math.Min(maxSeq / blockSize, Qwen2GpuModel.GetSwaRingBlocksPerSequence(weights, blockSize));
            _output.WriteLine($"gpt-oss synthetic: fullLayers={fullLayers}, swaLayers={swaLayers}, swaBlocksPerSeq={swaBlocksPerSeq}");

            var (kFullB, vFullB) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, fullLayers, nHeadsKv, headDim, headDim, blockSize, KvCachePrecision.TurboQuant3);
            var (kSwaB, vSwaB) = Qwen2GpuModel.GetPagedPoolByteSizes(swaBlocksPerSeq, swaLayers, nHeadsKv, headDim, headDim, blockSize, KvCachePrecision.TurboQuant3);
            var (kAllB, vAllB) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, layers, nHeadsKv, headDim, headDim, blockSize, KvCachePrecision.TurboQuant3);

            IntPtr dKFull = gpu.AllocateDevice(kFullB);
            IntPtr dVFull = gpu.AllocateDevice(vFullB);
            IntPtr dKSwa = gpu.AllocateDevice(kSwaB);
            IntPtr dVSwa = gpu.AllocateDevice(vSwaB);
            IntPtr dKAll = gpu.AllocateDevice(kAllB);
            IntPtr dVAll = gpu.AllocateDevice(vAllB);
            IntPtr dBt = gpu.AllocateDevice((nuint)((maxSeq / blockSize) * sizeof(int)));
            IntPtr dSwaBt = gpu.AllocateDevice((nuint)((maxSeq / blockSize) * sizeof(int)));
            try
            {
                int maxBlocksPerSeq = maxSeq / blockSize;
                int[] bt = new int[maxBlocksPerSeq];
                int[] swaBt = new int[maxBlocksPerSeq];
                for (int i = 0; i < maxBlocksPerSeq; i++)
                {
                    bt[i] = i + 3; // non-zero physical block offset
                    swaBt[i] = i % swaBlocksPerSeq;
                }
                unsafe
                {
                    fixed (int* p = bt) gpu.CopyToDevice(dBt, (IntPtr)p, (nuint)(maxBlocksPerSeq * sizeof(int)));
                    fixed (int* p = swaBt) gpu.CopyToDevice(dSwaBt, (IntPtr)p, (nuint)(maxBlocksPerSeq * sizeof(int)));
                }

                int[] prompt = new int[70];
                for (int i = 0; i < prompt.Length; i++) prompt[i] = (i * 7 + 3) % vocab;
                int[] decode = [5, 11, 17, 23, 29, 35];

                float[] logitsContig = new float[vocab];
                float[] logitsPagedNoSwa = new float[vocab];
                float[] logitsPagedSwa = new float[vocab];
                float[] logitsContigPrefill = new float[vocab];
                float[] logitsPagedSwaPrefill = new float[vocab];

                using (var m = new Qwen2GpuModel(gpu, weights, maxSeqLen: maxSeq, kvPrecision: KvCachePrecision.TurboQuant3, allocateContiguousKvCache: true))
                {
                    m.ForwardBatch(prompt, 0, logitsContigPrefill, computeLogits: true);
                    for (int i = 0; i < decode.Length; i++)
                        m.Forward(decode[i], prompt.Length + i, null, logitsContig, computeLogits: true);
                }
                using (var m = new Qwen2GpuModel(gpu, weights, maxSeqLen: maxSeq, kvPrecision: KvCachePrecision.TurboQuant3, allocateContiguousKvCache: false))
                {
                    m.ForwardPagedBatch(prompt, 0, dKAll, dVAll, dBt, blockSize, KvCachePrecision.TurboQuant3, Span<float>.Empty, computeLogits: false);
                    for (int i = 0; i < decode.Length; i++)
                        m.ForwardPagedToken(decode[i], prompt.Length + i, dKAll, dVAll, dBt, blockSize, KvCachePrecision.TurboQuant3, logitsPagedNoSwa, computeLogits: true);
                }
                using (var m = new Qwen2GpuModel(gpu, weights, maxSeqLen: maxSeq, kvPrecision: KvCachePrecision.TurboQuant3, allocateContiguousKvCache: false))
                {
                    m.ForwardPagedBatch(prompt, 0, dKFull, dVFull, dBt, blockSize, KvCachePrecision.TurboQuant3, logitsPagedSwaPrefill, computeLogits: true, dKSwa, dVSwa, dSwaBt);
                    for (int i = 0; i < decode.Length; i++)
                        m.ForwardPagedToken(decode[i], prompt.Length + i, dKFull, dVFull, dBt, blockSize, KvCachePrecision.TurboQuant3, logitsPagedSwa, computeLogits: true, dKSwa, dVSwa, dSwaBt);
                }

                double cosPrefill = CosineSimilarity(logitsContigPrefill, logitsPagedSwaPrefill);
                double cosNoSwa = CosineSimilarity(logitsContig, logitsPagedNoSwa);
                double cosSwa = CosineSimilarity(logitsContig, logitsPagedSwa);
                _output.WriteLine($"gpt-oss TQ3: prefill_cos={cosPrefill:F8} (max={MaxAbsDiff(logitsContigPrefill, logitsPagedSwaPrefill):E3}) | pagedNoSwa_cos={cosNoSwa:F8} (max={MaxAbsDiff(logitsContig, logitsPagedNoSwa):E3}) | pagedCompactSwa_cos={cosSwa:F8} (max={MaxAbsDiff(logitsContig, logitsPagedSwa):E3})");
                Assert.True(cosPrefill >= 0.99999, $"Prefill mismatch: {cosPrefill:F8}");
                Assert.True(cosNoSwa >= 0.99999, $"PagedNoSwa mismatch: {cosNoSwa:F8}");
                Assert.True(cosSwa >= 0.99999, $"PagedCompactSwa mismatch: {cosSwa:F8}");
            }
            finally
            {
                gpu.FreeDevice(dKFull); gpu.FreeDevice(dVFull);
                gpu.FreeDevice(dKSwa); gpu.FreeDevice(dVSwa);
                gpu.FreeDevice(dKAll); gpu.FreeDevice(dVAll);
                gpu.FreeDevice(dBt); gpu.FreeDevice(dSwaBt);
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Theory]
    [InlineData(64, KvCachePrecision.Fp16)]
    [InlineData(64, KvCachePrecision.Q8_0)]
    [InlineData(64, KvCachePrecision.TurboQuant3)]
    [InlineData(128, KvCachePrecision.TurboQuant3)]
    public void PagedDecodeCudaGraph_Dense_Matches_NonGraph_OnCuda(int headDim, KvCachePrecision precision)
    {
        if (!GpuContext.IsSupported) return;

        int nHeads = 4;
        int nHeadsKv = 2;
        int dim = nHeads * headDim;
        string path = WriteSyntheticDenseGguf(layers: 2, dim: dim, nHeads: nHeads, nHeadsKv: nHeadsKv, headDim: headDim, ffnDim: dim * 2, vocab: 64);
        string? prevNoGraph = Environment.GetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH");
        try
        {
            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            using var gpu = new GpuContext(0);

            int blockSize = 16;
            int totalBlocks = 16;
            var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(
                totalBlocks, weights.BlockCount, nHeadsKv, headDim, headDim, blockSize, precision);

            IntPtr dKGraph = gpu.AllocateDevice(kBytes);
            IntPtr dVGraph = gpu.AllocateDevice(vBytes);
            IntPtr dKRef = gpu.AllocateDevice(kBytes);
            IntPtr dVRef = gpu.AllocateDevice(vBytes);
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

                int[] prompt = [1, 5, 9, 13, 17, 21, 25, 29];
                int[] decodeTokens = [3, 11, 19, 27, 35, 43, 51, 59];

                // 1. Run with Paged CUDA Graph enabled
                Environment.SetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH", null);
                float[] logitsGraph = new float[weights.VocabSize];
                long graphLaunches;
                using (var modelGraph = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: precision, allocateContiguousKvCache: false))
                {
                    modelGraph.ForwardPagedBatch(prompt, 0, dKGraph, dVGraph, dBlockTable, blockSize, precision, Span<float>.Empty, computeLogits: false);
                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        modelGraph.ForwardPagedToken(decodeTokens[i], prompt.Length + i, dKGraph, dVGraph, dBlockTable, blockSize, precision, logitsGraph, computeLogits: i == decodeTokens.Length - 1);
                    }
                    graphLaunches = modelGraph.PagedDecodeGraphLaunches;
                }

                // 2. Run with CUDA Graph disabled
                Environment.SetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH", "1");
                float[] logitsRef = new float[weights.VocabSize];
                long refLaunches;
                using (var modelRef = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: precision, allocateContiguousKvCache: false))
                {
                    modelRef.ForwardPagedBatch(prompt, 0, dKRef, dVRef, dBlockTable, blockSize, precision, Span<float>.Empty, computeLogits: false);
                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        modelRef.ForwardPagedToken(decodeTokens[i], prompt.Length + i, dKRef, dVRef, dBlockTable, blockSize, precision, logitsRef, computeLogits: i == decodeTokens.Length - 1);
                    }
                    refLaunches = modelRef.PagedDecodeGraphLaunches;
                }

                double cos = CosineSimilarity(logitsRef, logitsGraph);
                float maxAbs = MaxAbsDiff(logitsRef, logitsGraph);
                _output.WriteLine($"Paged CUDA Graph ({precision}, hd={headDim}): launches={graphLaunches}, cos={cos:F8}, maxAbs={maxAbs:E3}");

                Assert.Equal(decodeTokens.Length, graphLaunches);
                Assert.Equal(0, refLaunches);
                Assert.All(logitsGraph, v => Assert.True(float.IsFinite(v)));
                Assert.True(cos >= 0.99999, $"Expected cos >= 0.99999, got {cos:F8}");
                Assert.True(maxAbs <= 1e-4f, $"Expected maxAbs <= 1e-4, got {maxAbs:E3}");
            }
            finally
            {
                gpu.FreeDevice(dKGraph);
                gpu.FreeDevice(dVGraph);
                gpu.FreeDevice(dKRef);
                gpu.FreeDevice(dVRef);
                gpu.FreeDevice(dBlockTable);
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH", prevNoGraph);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void PagedDecodeCudaGraph_ZeroSyncMoe_ModesTopP_And_VerifyPagedBatch_Work_OnCuda()
    {
        if (!GpuContext.IsSupported) return;

        string path = WriteSyntheticMoeQ8_0Gguf(layers: 2, dim: 128, nHeads: 4, nHeadsKv: 2, headDim: 64, expFfnDim: 128, expertCount: 8, topK: 4, vocab: 64);
        string? prevNoGraph = Environment.GetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH");
        try
        {
            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            using var gpu = new GpuContext(0);

            int blockSize = 16;
            int totalBlocks = 16;
            var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(
                totalBlocks, weights.BlockCount, 2, 64, 64, blockSize, KvCachePrecision.Q8_0);

            IntPtr dKGraph = gpu.AllocateDevice(kBytes);
            IntPtr dVGraph = gpu.AllocateDevice(vBytes);
            IntPtr dKRef = gpu.AllocateDevice(kBytes);
            IntPtr dVRef = gpu.AllocateDevice(vBytes);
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

                int[] prompt = [2, 6, 10, 14];
                int[] decodeTokens = [4, 8, 12, 16];

                // Graph-enabled MoE with MoDES Top-P = 0.70
                Environment.SetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH", null);
                float[] logitsGraph = new float[weights.VocabSize];
                float[] verifyLogits = new float[3 * weights.VocabSize];
                long graphLaunches;
                using (var modelGraph = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: KvCachePrecision.Q8_0, allocateContiguousKvCache: false))
                {
                    modelGraph.ModesTopP = 0.70f;
                    modelGraph.MoeSpecBudget = 4;
                    modelGraph.ForwardPagedBatch(prompt, 0, dKGraph, dVGraph, dBlockTable, blockSize, KvCachePrecision.Q8_0, Span<float>.Empty, computeLogits: false);
                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        modelGraph.ForwardPagedToken(decodeTokens[i], prompt.Length + i, dKGraph, dVGraph, dBlockTable, blockSize, KvCachePrecision.Q8_0, logitsGraph, computeLogits: i == decodeTokens.Length - 1);
                    }
                    graphLaunches = modelGraph.PagedDecodeGraphLaunches;

                    // Exercise VerifyPagedBatch with opt-in MoeSpecBudget = 4
                    modelGraph.VerifyPagedBatch([20, 24, 28], prompt.Length + decodeTokens.Length, dKGraph, dVGraph, dBlockTable, blockSize, KvCachePrecision.Q8_0, verifyLogits);
                }

                // Non-graph MoE with identical MoDES Top-P = 0.70
                Environment.SetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH", "1");
                float[] logitsRef = new float[weights.VocabSize];
                using (var modelRef = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: KvCachePrecision.Q8_0, allocateContiguousKvCache: false))
                {
                    modelRef.ModesTopP = 0.70f;
                    modelRef.ForwardPagedBatch(prompt, 0, dKRef, dVRef, dBlockTable, blockSize, KvCachePrecision.Q8_0, Span<float>.Empty, computeLogits: false);
                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        modelRef.ForwardPagedToken(decodeTokens[i], prompt.Length + i, dKRef, dVRef, dBlockTable, blockSize, KvCachePrecision.Q8_0, logitsRef, computeLogits: i == decodeTokens.Length - 1);
                    }
                }

                double cos = CosineSimilarity(logitsRef, logitsGraph);
                float maxAbs = MaxAbsDiff(logitsRef, logitsGraph);
                _output.WriteLine($"Zero-Sync MoE Paged CUDA Graph + MoDES(0.70): launches={graphLaunches}, cos={cos:F8}, maxAbs={maxAbs:E3}");

                Assert.Equal(decodeTokens.Length, graphLaunches);
                Assert.All(logitsGraph, v => Assert.True(float.IsFinite(v)));
                Assert.All(verifyLogits, v => Assert.True(float.IsFinite(v)));
                Assert.True(cos >= 0.99999, $"Expected MoE Graph vs Ref cos >= 0.99999, got {cos:F8}");
                Assert.True(maxAbs <= 1e-4f, $"Expected maxAbs <= 1e-4, got {maxAbs:E3}");
            }
            finally
            {
                gpu.FreeDevice(dKGraph);
                gpu.FreeDevice(dVGraph);
                gpu.FreeDevice(dKRef);
                gpu.FreeDevice(dVRef);
                gpu.FreeDevice(dBlockTable);
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH", prevNoGraph);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private static double CosineSimilarity(float[] a, float[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-12);
    }

    private static float MaxAbsDiff(float[] a, float[] b)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (d > m) m = d;
        }
        return m;
    }

    private static string WriteSyntheticDenseGguf(int layers, int dim, int nHeads, int nHeadsKv, int headDim, int ffnDim, int vocab)
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_c2_dense_{Guid.NewGuid():N}.gguf");
        var rng = new Random(177);
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;

        var tensors = new System.Collections.Generic.List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)>
        {
            ("token_embd.weight", [(ulong)dim, (ulong)vocab], GgufType.F32, FloatsToBytes(RandF32(rng, vocab * dim, 0.2f))),
            ("output_norm.weight", [(ulong)dim], GgufType.F32, FloatsToBytes(OnesF32(dim))),
            ("output.weight", [(ulong)dim, (ulong)vocab], GgufType.F32, FloatsToBytes(RandF32(rng, vocab * dim, 0.1f)))
        };

        for (int l = 0; l < layers; l++)
        {
            tensors.Add(($"blk.{l}.attn_norm.weight", [(ulong)dim], GgufType.F32, FloatsToBytes(OnesF32(dim))));
            tensors.Add(($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], GgufType.F32, FloatsToBytes(RandF32(rng, qDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], GgufType.F32, FloatsToBytes(RandF32(rng, kvDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], GgufType.F32, FloatsToBytes(RandF32(rng, kvDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], GgufType.F32, FloatsToBytes(RandF32(rng, dim * qDim, 0.08f))));
            tensors.Add(($"blk.{l}.ffn_norm.weight", [(ulong)dim], GgufType.F32, FloatsToBytes(OnesF32(dim))));
            tensors.Add(($"blk.{l}.ffn_gate.weight", [(ulong)dim, (ulong)ffnDim], GgufType.F32, FloatsToBytes(RandF32(rng, ffnDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.ffn_up.weight", [(ulong)dim, (ulong)ffnDim], GgufType.F32, FloatsToBytes(RandF32(rng, ffnDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.ffn_down.weight", [(ulong)ffnDim, (ulong)dim], GgufType.F32, FloatsToBytes(RandF32(rng, dim * ffnDim, 0.08f))));
        }

        WriteGgufFile(path, "qwen2", layers, dim, nHeads, nHeadsKv, headDim, ffnDim, vocab, expertCount: 0, topK: 0, expFfnDim: 0, tensors);
        return path;
    }

    private static string WriteSyntheticMoeQ8_0Gguf(int layers, int dim, int nHeads, int nHeadsKv, int headDim, int expFfnDim, int expertCount, int topK, int vocab)
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_c2_moe_{Guid.NewGuid():N}.gguf");
        var rng = new Random(233);
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;

        var tensors = new System.Collections.Generic.List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)>
        {
            ("token_embd.weight", [(ulong)dim, (ulong)vocab], GgufType.F32, FloatsToBytes(RandF32(rng, vocab * dim, 0.2f))),
            ("output_norm.weight", [(ulong)dim], GgufType.F32, FloatsToBytes(OnesF32(dim))),
            ("output.weight", [(ulong)dim, (ulong)vocab], GgufType.Q8_0, QuantizeQ8_0(RandF32(rng, vocab * dim, 0.1f)))
        };

        for (int l = 0; l < layers; l++)
        {
            tensors.Add(($"blk.{l}.attn_norm.weight", [(ulong)dim], GgufType.F32, FloatsToBytes(OnesF32(dim))));
            tensors.Add(($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], GgufType.Q8_0, QuantizeQ8_0(RandF32(rng, qDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], GgufType.Q8_0, QuantizeQ8_0(RandF32(rng, kvDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], GgufType.Q8_0, QuantizeQ8_0(RandF32(rng, kvDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], GgufType.Q8_0, QuantizeQ8_0(RandF32(rng, dim * qDim, 0.08f))));
            tensors.Add(($"blk.{l}.ffn_norm.weight", [(ulong)dim], GgufType.F32, FloatsToBytes(OnesF32(dim))));
            tensors.Add(($"blk.{l}.ffn_gate_inp.weight", [(ulong)dim, (ulong)expertCount], GgufType.F32, FloatsToBytes(RandF32(rng, expertCount * dim, 0.4f))));
            tensors.Add(($"blk.{l}.ffn_gate_exps.weight", [(ulong)dim, (ulong)expFfnDim, (ulong)expertCount], GgufType.Q8_0, QuantizeQ8_0(RandF32(rng, expertCount * expFfnDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.ffn_up_exps.weight", [(ulong)dim, (ulong)expFfnDim, (ulong)expertCount], GgufType.Q8_0, QuantizeQ8_0(RandF32(rng, expertCount * expFfnDim * dim, 0.08f))));
            tensors.Add(($"blk.{l}.ffn_down_exps.weight", [(ulong)expFfnDim, (ulong)dim, (ulong)expertCount], GgufType.Q8_0, QuantizeQ8_0(RandF32(rng, expertCount * dim * expFfnDim, 0.08f))));
        }

        WriteGgufFile(path, "qwen3moe", layers, dim, nHeads, nHeadsKv, headDim, expFfnDim, vocab, expertCount, topK, expFfnDim, tensors);
        return path;
    }

    private static void WriteGgufFileWithSwa(
        string path,
        string arch,
        int layers,
        int dim,
        int nHeads,
        int nHeadsKv,
        int headDim,
        int ffnDim,
        int vocab,
        int slidingWindow,
        System.Collections.Generic.List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)> tensors)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);
        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write(12UL);

        WriteKvString(bw, "general.architecture", arch);
        WriteKvU32(bw, $"{arch}.block_count", (uint)layers);
        WriteKvU32(bw, $"{arch}.embedding_length", (uint)dim);
        WriteKvU32(bw, $"{arch}.feed_forward_length", (uint)ffnDim);
        WriteKvU32(bw, $"{arch}.attention.head_count", (uint)nHeads);
        WriteKvU32(bw, $"{arch}.attention.head_count_kv", (uint)nHeadsKv);
        WriteKvU32(bw, $"{arch}.attention.key_length", (uint)headDim);
        WriteKvU32(bw, $"{arch}.attention.value_length", (uint)headDim);
        WriteKvU32(bw, $"{arch}.attention.sliding_window", (uint)slidingWindow);
        WriteKvU32(bw, $"{arch}.context_length", 256u);
        WriteKvF32(bw, $"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        WriteKvF32(bw, $"{arch}.rope.freq_base", 10000f);

        ulong offset = 0;
        foreach (var t in tensors)
        {
            WriteGgufString(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (ulong d in t.Dims) bw.Write(d);
            bw.Write((uint)t.Type);
            bw.Write(offset);
            offset = (offset + (ulong)t.Data.Length + 31UL) & ~31UL;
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
            bw.Write(t.Data);
            cur = (cur + (ulong)t.Data.Length + 31UL) & ~31UL;
        }
    }

    private static void WriteGgufFile(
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
        int expFfnDim,
        System.Collections.Generic.List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)> tensors)
    {
        bool isMoe = expertCount > 0;
        ulong kvCount = isMoe ? 14UL : 11UL;

        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);
        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write(kvCount);

        WriteKvString(bw, "general.architecture", arch);
        WriteKvU32(bw, $"{arch}.block_count", (uint)layers);
        WriteKvU32(bw, $"{arch}.embedding_length", (uint)dim);
        WriteKvU32(bw, $"{arch}.feed_forward_length", (uint)ffnDim);
        WriteKvU32(bw, $"{arch}.attention.head_count", (uint)nHeads);
        WriteKvU32(bw, $"{arch}.attention.head_count_kv", (uint)nHeadsKv);
        WriteKvU32(bw, $"{arch}.attention.key_length", (uint)headDim);
        WriteKvU32(bw, $"{arch}.attention.value_length", (uint)headDim);
        WriteKvU32(bw, $"{arch}.context_length", 128u);
        WriteKvF32(bw, $"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        WriteKvF32(bw, $"{arch}.rope.freq_base", 10000f);
        if (isMoe)
        {
            WriteKvU32(bw, $"{arch}.expert_count", (uint)expertCount);
            WriteKvU32(bw, $"{arch}.expert_used_count", (uint)topK);
            WriteKvU32(bw, $"{arch}.expert_feed_forward_length", (uint)expFfnDim);
        }

        ulong offset = 0;
        foreach (var t in tensors)
        {
            WriteGgufString(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (ulong d in t.Dims) bw.Write(d);
            bw.Write((uint)t.Type);
            bw.Write(offset);
            offset = (offset + (ulong)t.Data.Length + 31UL) & ~31UL;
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
            bw.Write(t.Data);
            cur = (cur + (ulong)t.Data.Length + 31UL) & ~31UL;
        }
    }

    private static byte[] QuantizeQ8_0(float[] data)
    {
        int blocks = data.Length / 32;
        byte[] dst = new byte[blocks * 34];
        for (int b = 0; b < blocks; b++)
        {
            float amax = 0f;
            int baseIdx = b * 32;
            for (int i = 0; i < 32; i++)
            {
                float a = MathF.Abs(data[baseIdx + i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127f;
            Half dh = (Half)d;
            float dq = (float)dh;
            float invD = dq > 0f ? 1f / dq : 0f;
            int outOff = b * 34;
            BinaryPrimitives.WriteUInt16LittleEndian(dst.AsSpan(outOff, 2), BitConverter.HalfToUInt16Bits(dh));
            for (int i = 0; i < 32; i++)
            {
                int q = Math.Clamp((int)MathF.Round(data[baseIdx + i] * invD), -127, 127);
                dst[outOff + 2 + i] = unchecked((byte)(sbyte)q);
            }
        }
        return dst;
    }

    private static byte[] FloatsToBytes(float[] data) => MemoryMarshal.AsBytes(data.AsSpan()).ToArray();
    private static float[] OnesF32(int n) { float[] a = new float[n]; Array.Fill(a, 1f); return a; }
    private static float[] RandF32(Random rng, int n, float scale)
    {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
        return a;
    }
    private static void WriteGgufString(BinaryWriter bw, string s) { byte[] b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }
    private static void WriteKvString(BinaryWriter bw, string k, string v) { WriteGgufString(bw, k); bw.Write(8u); WriteGgufString(bw, v); }
    private static void WriteKvU32(BinaryWriter bw, string k, uint v) { WriteGgufString(bw, k); bw.Write(4u); bw.Write(v); }
    private static void WriteKvF32(BinaryWriter bw, string k, float v) { WriteGgufString(bw, k); bw.Write(6u); bw.Write(v); }
}
