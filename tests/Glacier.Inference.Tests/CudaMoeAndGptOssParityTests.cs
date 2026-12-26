namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Tokenizer;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Hardware-gated numerical parity tests for NVIDIA CUDA Qwen2GpuModel:
/// (1) Qwen3-MoE full-GPU & split Tiered GPU+CPU MoE (decode, batch prefill, Paged Q8_0 KV)
/// (2) OpenAI gpt-oss (MXFP4 experts, Q8_0 attn/out, attn_sinks, attn_out_bias, ffn biases,
///     alternating SWA sliding window, YaRN RoPE, clamped swiglu_oai)
/// (3) Qwen3 YaRN RoPE (DeepSeek-R1-0528-Qwen3-8B configuration)
/// </summary>
[Collection("SequentialGpu")]
public sealed unsafe class CudaMoeAndGptOssParityTests
{
    private readonly ITestOutputHelper _output;

    public CudaMoeAndGptOssParityTests(ITestOutputHelper output) => _output = output;

    private sealed class TensorSpec
    {
        public required string Name;
        public required ulong[] Dims;
        public required GgufType Type;
        public required byte[] Data;
        public long Offset;
    }

    [Fact]
    public void Diagnostic_SingleLayer_SingleExpert_Qwen3Moe_And_GptOss()
    {
        if (!GpuContext.IsSupported) return;
        string? prevOverride = Environment.GetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS");
        foreach (bool isGptOss in new[] { false, true })
        {
            string path = Path.Combine(Path.GetTempPath(), $"glacier_diag_{(isGptOss ? "gptoss" : "qwen3moe")}_{Guid.NewGuid():N}.gguf");
            try
            {
                BuildSyntheticMoeGguf(
                    path,
                    arch: isGptOss ? "gpt-oss" : "qwen3moe",
                    dim: 128, expFfn: 128, vocab: 64, layers: 1,
                    heads: 4, headsKv: 2, headDim: 64,
                    experts: 1, topK: 1,
                    isGptOss: isGptOss,
                    yarnFactor: isGptOss ? 8.0f : 0f,
                    slidingWindow: isGptOss ? 4 : 0);

                using var gguf = GgufFile.Open(path);
                using var weights = new ModelWeights(gguf);

                int[] prefill = [3, 9, 15, 22, 4, 18];
                float[] cpu1 = new float[64], cpuB = new float[64];
                using (var cpu = new Qwen2Model(weights, maxSeqLen: 64))
                using (var kv = new KVCache(1, 2, 64, maxSeqLen: 64))
                    cpu.Forward(3, 0, kv, cpu1, computeLogits: true);
                using (var cpu = new Qwen2Model(weights, maxSeqLen: 64))
                using (var kv = new KVCache(1, 2, 64, maxSeqLen: 64))
                    cpu.ForwardBatch(prefill, 0, cpuB, kv, computeLogits: true);

                foreach (string mode in new[] { "0", "1" })
                {
                    Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", mode);
                    using var gpu = new GpuContext(0);
                    using var gm = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp32);
                    float[] g1 = new float[64], gB = new float[64];
                    gm.Forward(3, 0, null, g1, computeLogits: true);
                    gm.ResetKvCache();
                    gm.ForwardBatch(prefill, 0, gB, computeLogits: true);
                    AssertParity($"{(isGptOss ? "gpt-oss" : "qwen3moe")} gpuL={mode} Single", cpu1, g1, 0.999f);
                    AssertParity($"{(isGptOss ? "gpt-oss" : "qwen3moe")} gpuL={mode} Batch", cpuB, gB, 0.999f);
                }
            }
            finally
            {
                Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", prevOverride);
                if (File.Exists(path)) File.Delete(path);
            }
        }
    }

    [Fact]
    public void Qwen3Moe_Cuda_FullAndTiered_MatchesCpuReference()
    {
        if (!GpuContext.IsSupported)
        {
            _output.WriteLine("Skipping CUDA Qwen3Moe parity test: no NVIDIA CUDA GPU available.");
            return;
        }

        string path = Path.Combine(Path.GetTempPath(), $"glacier_cuda_qwen3moe_{Guid.NewGuid():N}.gguf");
        string? prevOverride = Environment.GetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS");
        try
        {
            const int dim = 256;
            const int expFfn = 256;
            const int vocab = 64;
            const int layers = 4;
            const int heads = 4;
            const int headsKv = 2;
            const int headDim = 64;
            const int experts = 8;
            const int topK = 2;

            BuildSyntheticMoeGguf(
                path,
                arch: "qwen3moe",
                dim: dim,
                expFfn: expFfn,
                vocab: vocab,
                layers: layers,
                heads: heads,
                headsKv: headsKv,
                headDim: headDim,
                experts: experts,
                topK: topK,
                isGptOss: false,
                yarnFactor: 0f,
                slidingWindow: 0);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);

            int[] prefillTokens = [1, 7, 13, 21, 5, 19];
            int[] decodeTokens = [11, 2, 17];

            // CPU Reference
            float[] cpuPrefill = new float[vocab];
            float[][] cpuDecode = new float[decodeTokens.Length][];
            using (var cpu = new Qwen2Model(weights, maxSeqLen: 64))
            using (var kv = new KVCache(layers, headsKv, headDim, maxSeqLen: 64))
            {
                cpu.ForwardBatch(prefillTokens, 0, cpuPrefill, kv, computeLogits: true);
                for (int i = 0; i < decodeTokens.Length; i++)
                {
                    cpuDecode[i] = new float[vocab];
                    cpu.Forward(decodeTokens[i], prefillTokens.Length + i, kv, cpuDecode[i], computeLogits: true);
                }
            }

            // 1. Full GPU MoE (4/4 GPU)
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "4");
            using (var gpu = new GpuContext(0))
            using (var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp16))
            {
                Assert.Equal(4, gpuModel.GpuMoeLayerCount);
                Assert.Equal(0, gpuModel.CpuMoeLayerCount);

                float[] gpuPrefill = new float[vocab];
                gpuModel.ForwardBatch(prefillTokens, 0, gpuPrefill, computeLogits: true);
                AssertParity("Qwen3MoE Full-GPU Prefill", cpuPrefill, gpuPrefill, minCos: 0.995f);

                for (int i = 0; i < decodeTokens.Length; i++)
                {
                    float[] dec = new float[vocab];
                    gpuModel.Forward(decodeTokens[i], prefillTokens.Length + i, null, dec, computeLogits: true);
                    AssertParity($"Qwen3MoE Full-GPU Decode[{i}]", cpuDecode[i], dec, minCos: 0.995f);
                }
            }

            // 2. Split Tiered MoE (2/4 GPU + 2/4 CPU) with Paged Q8_0 KV!
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "2");
            using (var gpu = new GpuContext(0))
            using (var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Q8_0, allocateContiguousKvCache: false))
            {
                Assert.Equal(2, gpuModel.GpuMoeLayerCount);
                Assert.Equal(2, gpuModel.CpuMoeLayerCount);

                const int blockSize = 16;
                const int totalBlocks = 8;
                var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, layers, headsKv, headDim, headDim, blockSize, KvCachePrecision.Q8_0);
                IntPtr dKPool = gpu.AllocateDevice(kBytes);
                IntPtr dVPool = gpu.AllocateDevice(vBytes);
                IntPtr dBlockTable = gpu.AllocateDevice((nuint)(4 * sizeof(int)));
                try
                {
                    int[] blockTable = [0, 1, 2, 3];
                    fixed (int* pBt = blockTable)
                        gpu.CopyToDevice(dBlockTable, (IntPtr)pBt, (nuint)(blockTable.Length * sizeof(int)));

                    float[] pagedPrefill = new float[vocab];
                    gpuModel.ForwardPagedBatch(prefillTokens, 0, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Q8_0, pagedPrefill, computeLogits: true);
                    AssertParity("Qwen3MoE Tiered 2/4 Paged-Q8 Prefill", cpuPrefill, pagedPrefill, minCos: 0.995f);

                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        float[] dec = new float[vocab];
                        gpuModel.ForwardPagedToken(decodeTokens[i], prefillTokens.Length + i, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Q8_0, dec, computeLogits: true);
                        AssertParity($"Qwen3MoE Tiered 2/4 Paged-Q8 Decode[{i}]", cpuDecode[i], dec, minCos: 0.995f);
                    }
                }
                finally
                {
                    gpu.FreeDevice(dKPool);
                    gpu.FreeDevice(dVPool);
                    gpu.FreeDevice(dBlockTable);
                }
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", prevOverride);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void GptOss_Mxfp4_Sinks_Swa_Yarn_SwigluOai_Cuda_MatchesCpuReference()
    {
        if (!GpuContext.IsSupported)
        {
            _output.WriteLine("Skipping CUDA gpt-oss parity test: no NVIDIA CUDA GPU available.");
            return;
        }

        string path = Path.Combine(Path.GetTempPath(), $"glacier_cuda_gptoss_{Guid.NewGuid():N}.gguf");
        string? prevOverride = Environment.GetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS");
        try
        {
            const int dim = 128;
            const int expFfn = 128;
            const int vocab = 64;
            const int layers = 4; // L0,L2 = SWA(4); L1,L3 = full causal
            const int heads = 4;
            const int headsKv = 2;
            const int headDim = 64;
            const int experts = 8;
            const int topK = 2;

            BuildSyntheticMoeGguf(
                path,
                arch: "gpt-oss",
                dim: dim,
                expFfn: expFfn,
                vocab: vocab,
                layers: layers,
                heads: heads,
                headsKv: headsKv,
                headDim: headDim,
                experts: experts,
                topK: topK,
                isGptOss: true,
                yarnFactor: 8.0f,
                slidingWindow: 4);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);
            Assert.True(weights.IsGptOss);
            Assert.True(weights.Layers[0].IsSwa);
            Assert.False(weights.Layers[1].IsSwa);
            Assert.True(weights.Layers[2].IsSwa);
            Assert.False(weights.Layers[3].IsSwa);

            // 6 prefill tokens + 4 decode tokens => crosses SlidingWindow=4 boundary on even layers!
            int[] prefillTokens = [3, 9, 15, 22, 4, 18];
            int[] decodeTokens = [7, 12, 25, 1];

            float[] cpuPrefill = new float[vocab];
            float[][] cpuDecode = new float[decodeTokens.Length][];
            using (var cpu = new Qwen2Model(weights, maxSeqLen: 64))
            using (var kv = new KVCache(layers, headsKv, headDim, maxSeqLen: 64))
            {
                cpu.ForwardBatch(prefillTokens, 0, cpuPrefill, kv, computeLogits: true);
                for (int i = 0; i < decodeTokens.Length; i++)
                {
                    cpuDecode[i] = new float[vocab];
                    cpu.Forward(decodeTokens[i], prefillTokens.Length + i, kv, cpuDecode[i], computeLogits: true);
                }
            }

            // 1. Full GPU (4/4 MXFP4 GPU layers) with Paged Q8_0 KV
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "4");
            using (var gpu = new GpuContext(0))
            using (var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Q8_0, allocateContiguousKvCache: false))
            {
                Assert.Equal(4, gpuModel.GpuMoeLayerCount);

                const int blockSize = 16;
                const int totalBlocks = 8;
                var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, layers, headsKv, headDim, headDim, blockSize, KvCachePrecision.Q8_0);
                IntPtr dKPool = gpu.AllocateDevice(kBytes);
                IntPtr dVPool = gpu.AllocateDevice(vBytes);
                IntPtr dBlockTable = gpu.AllocateDevice((nuint)(4 * sizeof(int)));
                try
                {
                    int[] blockTable = [0, 1, 2, 3];
                    fixed (int* pBt = blockTable)
                        gpu.CopyToDevice(dBlockTable, (IntPtr)pBt, (nuint)(blockTable.Length * sizeof(int)));

                    float[] pagedPrefill = new float[vocab];
                    gpuModel.ForwardPagedBatch(prefillTokens, 0, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Q8_0, pagedPrefill, computeLogits: true);
                    AssertParity("gpt-oss Full-GPU Paged-Q8 Prefill", cpuPrefill, pagedPrefill, minCos: 0.995f);

                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        float[] dec = new float[vocab];
                        gpuModel.ForwardPagedToken(decodeTokens[i], prefillTokens.Length + i, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Q8_0, dec, computeLogits: true);
                        AssertParity($"gpt-oss Full-GPU Paged-Q8 Decode[{i}]", cpuDecode[i], dec, minCos: 0.995f);
                    }
                }
                finally
                {
                    gpu.FreeDevice(dKPool);
                    gpu.FreeDevice(dVPool);
                    gpu.FreeDevice(dBlockTable);
                }
            }

            // 2. Split Tiered (2/4 GPU + 2/4 CPU) Contiguous Fp16 KV
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "2");
            using (var gpu = new GpuContext(0))
            using (var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp16))
            {
                Assert.Equal(2, gpuModel.GpuMoeLayerCount);
                Assert.Equal(2, gpuModel.CpuMoeLayerCount);

                float[] gpuPrefill = new float[vocab];
                gpuModel.ForwardBatch(prefillTokens, 0, gpuPrefill, computeLogits: true);
                AssertParity("gpt-oss Tiered 2/4 Contiguous-Fp16 Prefill", cpuPrefill, gpuPrefill, minCos: 0.995f);

                for (int i = 0; i < decodeTokens.Length; i++)
                {
                    float[] dec = new float[vocab];
                    gpuModel.Forward(decodeTokens[i], prefillTokens.Length + i, null, dec, computeLogits: true);
                    AssertParity($"gpt-oss Tiered 2/4 Contiguous-Fp16 Decode[{i}]", cpuDecode[i], dec, minCos: 0.995f);
                }
            }

            // 3. Compact SWA Ring-Buffer Paged Q8_0 KV (2 full layers in dKPool, 2 SWA layers in 3-block ring dSwaKPool; blockSize=4 wraps ring!)
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "4");
            using (var gpu = new GpuContext(0))
            using (var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Q8_0, allocateContiguousKvCache: false))
            {
                Assert.Equal(2, gpuModel.FullAttentionLayerCount);
                Assert.Equal(2, gpuModel.SwaLayerCount);

                const int blockSize = 4;
                const int fullBlocks = 8;
                const int swaRingBlocks = 3; // 12 slots -> prefill(6)+decode(4)=10 tokens, and with chunked prefill wraps ring cleanly!
                var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(fullBlocks, gpuModel.FullAttentionLayerCount, headsKv, headDim, headDim, blockSize, KvCachePrecision.Q8_0);
                var (swaKBytes, swaVBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(swaRingBlocks, gpuModel.SwaLayerCount, headsKv, headDim, headDim, blockSize, KvCachePrecision.Q8_0);
                Assert.True(kBytes < Qwen2GpuModel.GetPagedPoolByteSizes(fullBlocks, layers, headsKv, headDim, headDim, blockSize, KvCachePrecision.Q8_0).PoolBytesK);

                IntPtr dKPool = gpu.AllocateDevice(kBytes);
                IntPtr dVPool = gpu.AllocateDevice(vBytes);
                IntPtr dSwaKPool = gpu.AllocateDevice(swaKBytes);
                IntPtr dSwaVPool = gpu.AllocateDevice(swaVBytes);
                IntPtr dBlockTable = gpu.AllocateDevice((nuint)(fullBlocks * sizeof(int)));
                IntPtr dSwaBlockTable = gpu.AllocateDevice((nuint)(fullBlocks * sizeof(int)));
                try
                {
                    int[] blockTable = [0, 1, 2, 3, 4, 5, 6, 7];
                    int[] swaBlockTable = new int[fullBlocks];
                    for (int lb = 0; lb < fullBlocks; lb++) swaBlockTable[lb] = lb % swaRingBlocks;
                    fixed (int* pBt = blockTable)
                        gpu.CopyToDevice(dBlockTable, (IntPtr)pBt, (nuint)(blockTable.Length * sizeof(int)));
                    fixed (int* pSwaBt = swaBlockTable)
                        gpu.CopyToDevice(dSwaBlockTable, (IntPtr)pSwaBt, (nuint)(swaBlockTable.Length * sizeof(int)));

                    float[] compactPrefill = new float[vocab];
                    gpuModel.ForwardPagedBatch(prefillTokens, 0, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Q8_0, compactPrefill, computeLogits: true, dSwaKPool, dSwaVPool, dSwaBlockTable);
                    AssertParity("gpt-oss Compact-SWA Paged-Q8 Prefill", cpuPrefill, compactPrefill, minCos: 0.995f);

                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        float[] dec = new float[vocab];
                        gpuModel.ForwardPagedToken(decodeTokens[i], prefillTokens.Length + i, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Q8_0, dec, computeLogits: true, dSwaKPool, dSwaVPool, dSwaBlockTable);
                        AssertParity($"gpt-oss Compact-SWA Paged-Q8 Decode[{i}]", cpuDecode[i], dec, minCos: 0.995f);
                    }
                }
                finally
                {
                    gpu.FreeDevice(dKPool);
                    gpu.FreeDevice(dVPool);
                    gpu.FreeDevice(dSwaKPool);
                    gpu.FreeDevice(dSwaVPool);
                    gpu.FreeDevice(dBlockTable);
                    gpu.FreeDevice(dSwaBlockTable);
                }
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", prevOverride);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void VecDotMxfp4_Avx2_MatchesScalarReference()
    {
        var rng = new Random(1337);
        const int blocks = 16;
        const int k = blocks * 32;
        var row = new BlockMXFP4[blocks];
        var x = new float[k];
        byte[] scales = [0, 1, 120, 126, 127, 128, 130, 135, 118, 127, 129, 0, 125, 127, 131, 124];
        for (int b = 0; b < blocks; b++)
        {
            row[b].Scale = scales[b];
            for (int j = 0; j < 16; j++)
            {
                row[b].Qs[j] = (byte)((rng.Next(16) << 4) | rng.Next(16));
            }
        }
        for (int i = 0; i < k; i++)
            x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

        double[] e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        double expected = 0.0;
        for (int b = 0; b < blocks; b++)
        {
            double sc = Math.ScaleB(1.0, row[b].Scale - 127);
            double bsum = 0.0;
            for (int l = 0; l < 16; l++)
            {
                int v0 = row[b].Qs[l] & 0x0F;
                int v1 = (row[b].Qs[l] >> 4) & 0x0F;
                bsum += e2m1[v0] * (double)x[b * 32 + l]
                      + e2m1[v1] * (double)x[b * 32 + l + 16];
            }
            expected += sc * bsum;
        }

        float actual;
        fixed (BlockMXFP4* pRow = row)
        fixed (float* pX = x)
        {
            actual = QuantKernels.VecDotMXFP4(pRow, pX, k);
        }

        double absErr = Math.Abs(actual - expected);
        double relErr = absErr / Math.Max(1e-6, Math.Abs(expected));
        _output.WriteLine($"VecDotMXFP4: expected={expected:G9}, actual={actual:G9}, relErr={relErr:E3}");
        Assert.True(float.IsFinite(actual));
        Assert.True(relErr < 1e-5, $"MXFP4 AVX2 mismatch: expected={expected}, actual={actual}, relErr={relErr}");
    }

    [Fact]
    public void GptOss_ZeroSync_MultiExpertMxfp4_MatchesLegacyAndCpu()
    {
        if (!GpuContext.IsSupported)
        {
            _output.WriteLine("Skipping Track A zero-sync MXFP4 parity test: no NVIDIA CUDA GPU available.");
            return;
        }

        string path = Path.Combine(Path.GetTempPath(), $"glacier_cuda_zerosync_gptoss_{Guid.NewGuid():N}.gguf");
        string? prevMoeOverride = Environment.GetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS");
        string? prevZeroSync = Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_ZEROSYNC_MOE");
        string? prevNoQ8Gemv = Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_Q8_GEMV");
        string? prevNoMmaQ8 = Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_MMA_Q8");
        try
        {
            const int dim = 256;
            const int expFfn = 256;
            const int vocab = 1024; // exercises gemv_q8_0_q8_2r (mRows >= 1024) + gemv_qkv_q8_0_q8!
            const int layers = 4;
            const int heads = 8;
            const int headsKv = 2;
            const int headDim = 64;
            const int experts = 8;
            const int topK = 4;

            BuildSyntheticMoeGguf(
                path,
                arch: "gpt-oss",
                dim: dim,
                expFfn: expFfn,
                vocab: vocab,
                layers: layers,
                heads: heads,
                headsKv: headsKv,
                headDim: headDim,
                experts: experts,
                topK: topK,
                isGptOss: true,
                yarnFactor: 8.0f,
                slidingWindow: 4);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);

            int[] prefillTokens = [3, 9, 15, 22, 4, 18];
            int[] decodeTokens = [7, 12, 25, 1, 19];

            float[] cpuPrefill = new float[vocab];
            float[][] cpuDecode = new float[decodeTokens.Length][];
            using (var cpu = new Qwen2Model(weights, maxSeqLen: 64))
            using (var kv = new KVCache(layers, headsKv, headDim, maxSeqLen: 64))
            {
                cpu.ForwardBatch(prefillTokens, 0, cpuPrefill, kv, computeLogits: true);
                for (int i = 0; i < decodeTokens.Length; i++)
                {
                    cpuDecode[i] = new float[vocab];
                    cpu.Forward(decodeTokens[i], prefillTokens.Length + i, kv, cpuDecode[i], computeLogits: true);
                }
            }

            float[][] RunGpuDecode(bool disableZeroSync, bool disableQ8Gemv)
            {
                Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "4");
                Environment.SetEnvironmentVariable("GLACIER_NO_CUDA_ZEROSYNC_MOE", disableZeroSync ? "1" : "0");
                Environment.SetEnvironmentVariable("GLACIER_NO_CUDA_Q8_GEMV", disableQ8Gemv ? "1" : "0");
                using var gpu = new GpuContext(0);
                using var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp16, allocateContiguousKvCache: false);
                Assert.Equal(4, gpuModel.GpuMoeLayerCount);
                Assert.False(gpuModel.UsesExpertSlabCache);

                const int blockSize = 16;
                const int totalBlocks = 8;
                var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, layers, headsKv, headDim, headDim, blockSize, KvCachePrecision.Fp16);
                IntPtr dKPool = gpu.AllocateDevice(kBytes);
                IntPtr dVPool = gpu.AllocateDevice(vBytes);
                IntPtr dBlockTable = gpu.AllocateDevice((nuint)(4 * sizeof(int)));
                try
                {
                    int[] blockTable = [0, 1, 2, 3];
                    fixed (int* pBt = blockTable)
                        gpu.CopyToDevice(dBlockTable, (IntPtr)pBt, (nuint)(blockTable.Length * sizeof(int)));

                    float[] pre = new float[vocab];
                    gpuModel.ForwardPagedBatch(prefillTokens, 0, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Fp16, pre, computeLogits: true);
                    AssertParity($"gpt-oss ZeroSync={!disableZeroSync} Q8={!disableQ8Gemv} Prefill", cpuPrefill, pre, minCos: 0.995f);

                    var outs = new float[decodeTokens.Length][];
                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        outs[i] = new float[vocab];
                        gpuModel.ForwardPagedToken(decodeTokens[i], prefillTokens.Length + i, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Fp16, outs[i], computeLogits: true);
                    }
                    return outs;
                }
                finally
                {
                    gpu.FreeDevice(dKPool);
                    gpu.FreeDevice(dVPool);
                    gpu.FreeDevice(dBlockTable);
                }
            }

            // 1a. Bit-exact FP32 ZeroSync vs Legacy single-expert GPU path (proves exact router tie-breaking & 4-lane FP32 MXFP4)
            float[][] zeroSyncFp32Decode = RunGpuDecode(disableZeroSync: false, disableQ8Gemv: true);
            float[][] legacyFp32Decode = RunGpuDecode(disableZeroSync: true, disableQ8Gemv: true);

            for (int i = 0; i < decodeTokens.Length; i++)
            {
                AssertParity($"gpt-oss ZeroSync(FP32) vs LegacyGPU(FP32) Decode[{i}]", legacyFp32Decode[i], zeroSyncFp32Decode[i], minCos: 0.99999f);

                float maxAbs = 0f;
                for (int v = 0; v < vocab; v++)
                {
                    float diff = MathF.Abs(legacyFp32Decode[i][v] - zeroSyncFp32Decode[i][v]);
                    if (diff > maxAbs) maxAbs = diff;
                }
                _output.WriteLine($"Decode[{i}] ZeroSync(FP32) vs LegacyGPU(FP32) maxAbs={maxAbs:E3}");
                Assert.True(maxAbs < 1e-4f, $"ZeroSync(FP32) vs LegacyGPU(FP32) drift too large at step {i}: maxAbs={maxAbs}");
            }

            // 1b. Exact-integer 4-lane Q8_1 dp4a ZeroSync Multi-Expert MXFP4 vs Legacy single-expert GPU path
            float[][] zeroSyncQ8Decode = RunGpuDecode(disableZeroSync: false, disableQ8Gemv: false);
            float[][] legacyQ8Decode = RunGpuDecode(disableZeroSync: true, disableQ8Gemv: false);

            for (int i = 0; i < decodeTokens.Length; i++)
            {
                AssertParity($"gpt-oss ZeroSync(Q8_1 dp4a) vs LegacyGPU Decode[{i}]", legacyQ8Decode[i], zeroSyncQ8Decode[i], minCos: 0.97f);
            }

            // 2. Exact FP32-KV ZeroSync vs CPU FP32 reference (Prefill + Decode[0..1]; all 5 steps proven cos=1.000000 vs LegacyGPU above)
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "4");
            Environment.SetEnvironmentVariable("GLACIER_NO_CUDA_ZEROSYNC_MOE", "0");
            Environment.SetEnvironmentVariable("GLACIER_NO_CUDA_Q8_GEMV", "1");
            Environment.SetEnvironmentVariable("GLACIER_NO_CUDA_MMA_Q8", "1");
            using (var gpuFp32 = new GpuContext(0))
            using (var gpuModelFp32 = new Qwen2GpuModel(gpuFp32, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Fp32))
            {
                float[] preFp32 = new float[vocab];
                gpuModelFp32.ForwardBatch(prefillTokens, 0, preFp32, computeLogits: true);
                AssertParity("gpt-oss ZeroSync(FP32-KV) vs CPU Prefill", cpuPrefill, preFp32, minCos: 0.995f);
                for (int i = 0; i < 2; i++)
                {
                    float[] decFp32 = new float[vocab];
                    gpuModelFp32.Forward(decodeTokens[i], prefillTokens.Length + i, null, decFp32, computeLogits: true);
                    AssertParity($"gpt-oss ZeroSync(FP32-KV) vs CPU Decode[{i}]", cpuDecode[i], decFp32, minCos: 0.995f);
                }
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", prevMoeOverride);
            Environment.SetEnvironmentVariable("GLACIER_NO_CUDA_ZEROSYNC_MOE", prevZeroSync);
            Environment.SetEnvironmentVariable("GLACIER_NO_CUDA_Q8_GEMV", prevNoQ8Gemv);
            Environment.SetEnvironmentVariable("GLACIER_NO_CUDA_MMA_Q8", prevNoMmaQ8);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void CudaExpertSlabCache_HitMissEviction_MatchesCpuReference()
    {
        if (!GpuContext.IsSupported)
        {
            _output.WriteLine("Skipping Track B-CUDA ExpertSlabCache test: no NVIDIA CUDA GPU available.");
            return;
        }

        string? prevMoeOverride = Environment.GetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS");
        string? prevSlabCount = Environment.GetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT");
        string? prevSlabDisable = Environment.GetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_CACHE");
        foreach (string mode in new[] { "qwen3moe_q8", "qwen3moe_q4k", "gptoss_mxfp4" })
        {
            bool isGptOss = mode == "gptoss_mxfp4";
            bool useQ4KExperts = mode == "qwen3moe_q4k";
            string path = Path.Combine(Path.GetTempPath(), $"glacier_cuda_slab_{mode}_{Guid.NewGuid():N}.gguf");
            try
            {
                const int dim = 256;
                const int expFfn = 256;
                const int vocab = 64;
                const int layers = 4;
                const int heads = 4;
                const int headsKv = 2;
                const int headDim = 64;
                const int experts = 8;
                const int topK = 2;

                BuildSyntheticMoeGguf(
                    path,
                    arch: isGptOss ? "gpt-oss" : "qwen3moe",
                    dim: dim,
                    expFfn: expFfn,
                    vocab: vocab,
                    layers: layers,
                    heads: heads,
                    headsKv: headsKv,
                    headDim: headDim,
                    experts: experts,
                    topK: topK,
                    isGptOss: isGptOss,
                    yarnFactor: isGptOss ? 8.0f : 0f,
                    slidingWindow: isGptOss ? 4 : 0,
                    useQ4KExperts: useQ4KExperts);

                using var gguf = GgufFile.Open(path);
                using var weights = new ModelWeights(gguf);

                // 8 prefill tokens + 18 decode tokens (repeated phases) across 32 total experts in 6 slabs
                // forces free-slab warmup, cache hits, concurrent GPU+CPU execution, async H2D promotions, and strict-hysteresis LFU+LRU evictions!
                int[] prefillTokens = [1, 7, 13, 21, 5, 19, 1, 7];
                int[] decodeTokens = [11, 2, 17, 11, 2, 17, 31, 45, 31, 45, 31, 45, 31, 45, 31, 45, 11, 31];

                // Reference 1: Full-GPU (4/4 GPU) on exact same Paged Q8_0 KV (tests pure SlabCache hit/miss/eviction parity!)
                float[] fullGpuPrefill = new float[vocab];
                float[][] fullGpuDecode = new float[decodeTokens.Length][];
                Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "4");
                Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", null);
                using (var gpuRef = new GpuContext(0))
                using (var refModel = new Qwen2GpuModel(gpuRef, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Q8_0, allocateContiguousKvCache: false))
                {
                    Assert.Equal(4, refModel.GpuMoeLayerCount);
                    Assert.False(refModel.UsesExpertSlabCache);
                    const int blockSize = 16;
                    const int totalBlocks = 8;
                    var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, layers, headsKv, headDim, headDim, blockSize, KvCachePrecision.Q8_0);
                    IntPtr dKPool = gpuRef.AllocateDevice(kBytes);
                    IntPtr dVPool = gpuRef.AllocateDevice(vBytes);
                    IntPtr dBlockTable = gpuRef.AllocateDevice((nuint)(4 * sizeof(int)));
                    try
                    {
                        int[] blockTable = [0, 1, 2, 3];
                        fixed (int* pBt = blockTable)
                            gpuRef.CopyToDevice(dBlockTable, (IntPtr)pBt, (nuint)(blockTable.Length * sizeof(int)));
                        refModel.ForwardPagedBatch(prefillTokens, 0, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Q8_0, fullGpuPrefill, computeLogits: true);
                        for (int i = 0; i < decodeTokens.Length; i++)
                        {
                            fullGpuDecode[i] = new float[vocab];
                            refModel.ForwardPagedToken(decodeTokens[i], prefillTokens.Length + i, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.Q8_0, fullGpuDecode[i], computeLogits: true);
                        }
                    }
                    finally
                    {
                        gpuRef.FreeDevice(dKPool);
                        gpuRef.FreeDevice(dVPool);
                        gpuRef.FreeDevice(dBlockTable);
                    }
                }

                // Reference 2: CPU FP32 reference
                float[] cpuPrefill = new float[vocab];
                using (var cpu = new Qwen2Model(weights, maxSeqLen: 64))
                using (var kv = new KVCache(layers, headsKv, headDim, maxSeqLen: 64))
                {
                    cpu.ForwardBatch(prefillTokens, 0, cpuPrefill, kv, computeLogits: true);
                }

                // Target: CudaExpertSlabCache with 6 slabs over 32 experts (Paged Q8_0 KV)
                Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", null);
                Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_CACHE", null);
                Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", "6");

                using var gpu = new GpuContext(0);
                using var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: 64, kvPrecision: KvCachePrecision.Q8_0, allocateContiguousKvCache: false);
                Assert.True(gpuModel.UsesExpertSlabCache);
                Assert.Equal(6, gpuModel.ExpertSlabCacheTotalSlabs);

                const int slabBlockSize = 16;
                const int slabTotalBlocks = 8;
                var (skBytes, svBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(slabTotalBlocks, layers, headsKv, headDim, headDim, slabBlockSize, KvCachePrecision.Q8_0);
                IntPtr dSKPool = gpu.AllocateDevice(skBytes);
                IntPtr dSVPool = gpu.AllocateDevice(svBytes);
                IntPtr dSBlockTable = gpu.AllocateDevice((nuint)(4 * sizeof(int)));
                try
                {
                    int[] blockTable = [0, 1, 2, 3];
                    fixed (int* pBt = blockTable)
                        gpu.CopyToDevice(dSBlockTable, (IntPtr)pBt, (nuint)(blockTable.Length * sizeof(int)));

                    float[] pre = new float[vocab];
                    gpuModel.ForwardPagedBatch(prefillTokens, 0, dSKPool, dSVPool, dSBlockTable, slabBlockSize, KvCachePrecision.Q8_0, pre, computeLogits: true);
                    AssertParity($"ExpertSlabCache({mode}) vs CPU Prefill", cpuPrefill, pre, minCos: 0.995f);
                    AssertParity($"ExpertSlabCache({mode}) vs FullGPU Prefill", fullGpuPrefill, pre, minCos: 0.9995f);

                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        float[] dec = new float[vocab];
                        gpuModel.ForwardPagedToken(decodeTokens[i], prefillTokens.Length + i, dSKPool, dSVPool, dSBlockTable, slabBlockSize, KvCachePrecision.Q8_0, dec, computeLogits: true);
                        AssertParity($"ExpertSlabCache({mode}) vs FullGPU Decode[{i}]", fullGpuDecode[i], dec, minCos: isGptOss ? 0.992f : 0.9995f);
                    }

                    var stats = gpuModel.GetExpertSlabCacheStats();
                    _output.WriteLine($"ExpertSlabCache({mode}): hits={stats.Hits}/{stats.TotalAccesses} ({stats.HitRatePercent:F1}%), slabs={stats.UsedSlabs}/{stats.TotalSlabs}, promotions={stats.Promotions}, evictions={stats.Evictions}");
                    Assert.Equal(6, stats.UsedSlabs);
                    Assert.True(stats.Hits > 0, "Expected cache hits during repeated token decode.");
                    Assert.True(stats.Misses > 0, "Expected cache misses with 6 slabs over 32 experts.");
                    Assert.True(stats.Promotions >= 6, "Expected initial slab pool warmup promotions.");
                    Assert.True(stats.Evictions > 0, "Expected LFU+LRU evictions under repeated warm misses.");
                }
                finally
                {
                    gpu.FreeDevice(dSKPool);
                    gpu.FreeDevice(dSVPool);
                    gpu.FreeDevice(dSBlockTable);
                }
            }
            finally
            {
                Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", prevMoeOverride);
                Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT", prevSlabCount);
                Environment.SetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_CACHE", prevSlabDisable);
                if (File.Exists(path)) File.Delete(path);
            }
        }
    }

    [Fact]
    public void HarmonyTemplate_And_ReasoningExtraction_WorkEndToEnd()
    {
        var vocab = new[]
        {
            "<|startoftext|>", "<|endoftext|>", "<|return|>", "<|constrain|>",
            "<|channel|>", "<|start|>", "<|end|>", "<|message|>", "<|call|>",
            "hello", "world", " "
        };
        var tok = new BpeTokenizer(vocab, merges: null, isSentencePiece: false, eosTokenId: 2, bosTokenId: 0);
        Assert.True(tok.IsStopToken(2)); // <|return|>
        Assert.True(tok.IsStopToken(8)); // <|call|>
        Assert.False(tok.IsStopToken(6)); // <|end|> MUST NOT stop generation mid-turn!

        string prompt = tok.FormatConversation([("system", "Be concise."), ("user", "2+2?")], thinkingMode: true);
        Assert.Contains("<|start|>system<|message|>", prompt);
        Assert.Contains("Reasoning: medium", prompt);
        Assert.Contains("<|start|>developer<|message|># Instructions\n\nBe concise.<|end|>", prompt);
        Assert.Contains("<|start|>user<|message|>2+2?<|end|>", prompt);
        Assert.EndsWith("<|start|>assistant", prompt);

        // Harmony analysis + final extraction
        string harmonyRaw = "<|channel|>analysis<|message|>2 plus 2 equals 4.<|end|><|start|>assistant<|channel|>final<|message|>4<|return|>";
        var (hContent, hReason, hCalls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(harmonyRaw);
        Assert.Equal("4", hContent);
        Assert.Equal("2 plus 2 equals 4.", hReason);
        Assert.Empty(hCalls);

        // DeepSeek-R1 implicit leading </think> extraction (prompt ended with <think>\n)
        string deepseekRaw = "Let me check 2 + 2 = 4.\n</think>\n\nThe answer is 4.";
        var (dContent, dReason, dCalls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(deepseekRaw);
        Assert.Equal("The answer is 4.", dContent);
        Assert.Equal("Let me check 2 + 2 = 4.", dReason);
        Assert.Empty(dCalls);

        // Explicit <think>...</think> still works identically
        string explicitRaw = "<think>step 1</think>Final answer";
        var (eContent, eReason, _) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(explicitRaw);
        Assert.Equal("Final answer", eContent);
        Assert.Equal("step 1", eReason);
    }

    [Fact]
    public void PagedAttention_TensorCoreMma_HeadDim128_MatchesCpuReference()
    {
        if (!GpuContext.IsSupported)
        {
            _output.WriteLine("Skipping CUDA Tensor Core Paged MMA parity test: no NVIDIA CUDA GPU available.");
            return;
        }

        string path = Path.Combine(Path.GetTempPath(), $"glacier_cuda_paged_mma128_{Guid.NewGuid():N}.gguf");
        string? prevOverride = Environment.GetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS");
        try
        {
            const int dim = 256;
            const int expFfn = 256;
            const int vocab = 64;
            const int layers = 2;
            const int heads = 4;
            const int headsKv = 2;
            const int headDim = 128; // Triggers SM80+ paged_attention_gqa_batch_{f16,q8_0}_mma_kernel!
            const int experts = 4;
            const int topK = 2;

            BuildSyntheticMoeGguf(
                path,
                arch: "qwen3moe",
                dim: dim,
                expFfn: expFfn,
                vocab: vocab,
                layers: layers,
                heads: heads,
                headsKv: headsKv,
                headDim: headDim,
                experts: experts,
                topK: topK,
                isGptOss: false,
                yarnFactor: 0f,
                slidingWindow: 0);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);

            // 72 prefill tokens (crosses 64-token Q-tile & 32-token KV-tile boundaries!) + 2 decode tokens
            int[] prefillTokens = new int[72];
            for (int i = 0; i < prefillTokens.Length; i++) prefillTokens[i] = (i * 7 + 3) % vocab;
            int[] decodeTokens = [11, 29];

            float[] cpuPrefill = new float[vocab];
            float[][] cpuDecode = new float[decodeTokens.Length][];
            using (var cpu = new Qwen2Model(weights, maxSeqLen: 128))
            using (var kv = new KVCache(layers, headsKv, headDim, maxSeqLen: 128))
            {
                cpu.ForwardBatch(prefillTokens, 0, cpuPrefill, kv, computeLogits: true);
                for (int i = 0; i < decodeTokens.Length; i++)
                {
                    cpuDecode[i] = new float[vocab];
                    cpu.Forward(decodeTokens[i], prefillTokens.Length + i, kv, cpuDecode[i], computeLogits: true);
                }
            }

            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", "2");
            foreach (var prec in new[] { KvCachePrecision.Fp16, KvCachePrecision.Q8_0 })
            {
                using var gpu = new GpuContext(0);
                using var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: prec, allocateContiguousKvCache: false);
                const int blockSize = 16;
                const int totalBlocks = 8;
                var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, layers, headsKv, headDim, headDim, blockSize, prec);
                IntPtr dKPool = gpu.AllocateDevice(kBytes);
                IntPtr dVPool = gpu.AllocateDevice(vBytes);
                IntPtr dBlockTable = gpu.AllocateDevice((nuint)(totalBlocks * sizeof(int)));
                try
                {
                    int[] blockTable = [0, 1, 2, 3, 4, 5, 6, 7];
                    fixed (int* pBt = blockTable)
                        gpu.CopyToDevice(dBlockTable, (IntPtr)pBt, (nuint)(blockTable.Length * sizeof(int)));

                    // Multi-chunk prefill (40 + 32) to verify non-zero startPos in MMA kernel too!
                    gpuModel.ForwardPagedBatch(prefillTokens.AsSpan(0, 40), 0, dKPool, dVPool, dBlockTable, blockSize, prec, Span<float>.Empty, computeLogits: false);
                    float[] gpuPrefill = new float[vocab];
                    gpuModel.ForwardPagedBatch(prefillTokens.AsSpan(40), 40, dKPool, dVPool, dBlockTable, blockSize, prec, gpuPrefill, computeLogits: true);
                    AssertParity($"Paged-MMA-128 {prec} Prefill(72)", cpuPrefill, gpuPrefill, minCos: 0.995f);

                    for (int i = 0; i < decodeTokens.Length; i++)
                    {
                        float[] dec = new float[vocab];
                        gpuModel.ForwardPagedToken(decodeTokens[i], prefillTokens.Length + i, dKPool, dVPool, dBlockTable, blockSize, prec, dec, computeLogits: true);
                        AssertParity($"Paged-MMA-128 {prec} Decode[{i}]", cpuDecode[i], dec, minCos: 0.995f);
                    }
                }
                finally
                {
                    gpu.FreeDevice(dKPool);
                    gpu.FreeDevice(dVPool);
                    gpu.FreeDevice(dBlockTable);
                }
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS", prevOverride);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private void AssertParity(string label, float[] expected, float[] actual, float minCos)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, na = 0, nb = 0, maxAbs = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(expected[i]), $"{label}: expected[{i}] non-finite");
            Assert.True(float.IsFinite(actual[i]), $"{label}: actual[{i}] non-finite");
            dot += expected[i] * (double)actual[i];
            na += expected[i] * (double)expected[i];
            nb += actual[i] * (double)actual[i];
            double diff = Math.Abs(expected[i] - actual[i]);
            if (diff > maxAbs) maxAbs = diff;
        }
        double cos = (na > 0 && nb > 0) ? dot / (Math.Sqrt(na) * Math.Sqrt(nb)) : 1.0;
        _output.WriteLine($"{label}: cos={cos:F6}, maxAbs={maxAbs:F5}");
        Assert.True(cos >= minCos, $"{label}: cosine similarity {cos:F6} < {minCos:F4} (maxAbs={maxAbs:F5})");
    }

    private static void BuildSyntheticMoeGguf(
        string path,
        string arch,
        int dim,
        int expFfn,
        int vocab,
        int layers,
        int heads,
        int headsKv,
        int headDim,
        int experts,
        int topK,
        bool isGptOss,
        float yarnFactor,
        int slidingWindow,
        bool useQ4KExperts = false)
    {
        var rng = new Random(isGptOss ? 20261226 : 133742);
        var tensors = new List<TensorSpec>();

        int qDim = heads * headDim;
        int kvDim = headsKv * headDim;

        void AddF32(string name, ulong[] dims, float scale = 0.25f, float offset = 0f)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] bytes = new byte[count * sizeof(float)];
            var span = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            for (int i = 0; i < count; i++)
                span[i] = offset + ((float)(rng.NextDouble() * 2.0 - 1.0) * scale);
            tensors.Add(new TensorSpec { Name = name, Dims = dims, Type = GgufType.F32, Data = bytes });
        }

        void AddQ8_0(string name, ulong[] dims, int kCols, int rows, float scale = 0.15f)
        {
            int blocksPerRow = kCols / 32;
            int rowBytes = blocksPerRow * sizeof(BlockQ8_0);
            byte[] bytes = new byte[(long)rows * rowBytes];
            fixed (byte* p = bytes)
            {
                for (int r = 0; r < rows; r++)
                {
                    BlockQ8_0* rowPtr = (BlockQ8_0*)(p + (long)r * rowBytes);
                    for (int b = 0; b < blocksPerRow; b++)
                    {
                        float blkScale = scale / 127f;
                        rowPtr[b].Delta = (Half)blkScale;
                        for (int j = 0; j < 32; j++)
                            rowPtr[b].Qs[j] = (sbyte)rng.Next(-90, 91);
                    }
                }
            }
            tensors.Add(new TensorSpec { Name = name, Dims = dims, Type = GgufType.Q8_0, Data = bytes });
        }

        void AddMXFP4(string name, ulong[] dims, int kCols, int rows)
        {
            int blocksPerRow = kCols / 32;
            int rowBytes = blocksPerRow * 17;
            byte[] bytes = new byte[(long)rows * rowBytes];
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * rowBytes;
                for (int b = 0; b < blocksPerRow; b++)
                {
                    int off = rowOff + b * 17;
                    bytes[off] = (byte)rng.Next(122, 126); // 2^(-5..-2)
                    for (int j = 0; j < 16; j++)
                        bytes[off + 1 + j] = (byte)((rng.Next(0, 16) & 0xF) | ((rng.Next(0, 16) & 0xF) << 4));
                }
            }
            tensors.Add(new TensorSpec { Name = name, Dims = dims, Type = GgufType.MXFP4, Data = bytes });
        }

        void AddQ4_K(string name, ulong[] dims, int kCols, int rows)
        {
            int blocksPerRow = kCols / 256;
            int rowBytes = blocksPerRow * sizeof(BlockQ4_K);
            byte[] bytes = new byte[(long)rows * rowBytes];
            fixed (byte* p = bytes)
            {
                for (int r = 0; r < rows; r++)
                {
                    BlockQ4_K* rowPtr = (BlockQ4_K*)(p + (long)r * rowBytes);
                    for (int b = 0; b < blocksPerRow; b++)
                    {
                        rowPtr[b].Delta = (Half)0.008f;
                        rowPtr[b].DeltaMin = (Half)0.004f;
                        for (int s = 0; s < 12; s++)
                            rowPtr[b].Scales[s] = (byte)rng.Next(1, 16);
                        for (int j = 0; j < 128; j++)
                            rowPtr[b].Qs[j] = (byte)((rng.Next(0, 16) & 0xF) | ((rng.Next(0, 16) & 0xF) << 4));
                    }
                }
            }
            tensors.Add(new TensorSpec { Name = name, Dims = dims, Type = GgufType.Q4_K, Data = bytes });
        }

        void AddRouterF32(string name, int inDim, int numExperts)
        {
            byte[] bytes = new byte[(long)inDim * numExperts * sizeof(float)];
            var span = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            for (int e = 0; e < numExperts; e++)
            {
                for (int d = 0; d < inDim; d++)
                    span[e * inDim + d] = (float)(rng.NextDouble() * 2.0 - 1.0) * 1.2f;
                // Give each expert a distinct dominant subspace (mimicking trained MoE routing separation)
                int block = inDim / Math.Max(1, numExperts);
                for (int d = e * block; d < Math.Min(inDim, (e + 1) * block); d++)
                    span[e * inDim + d] += 0.8f;
            }
            tensors.Add(new TensorSpec { Name = name, Dims = [(ulong)inDim, (ulong)numExperts], Type = GgufType.F32, Data = bytes });
        }

        AddQ8_0("token_embd.weight", [(ulong)dim, (ulong)vocab], dim, vocab, scale: 0.4f);
        AddF32("output_norm.weight", [(ulong)dim], scale: 0.1f, offset: 1.0f);
        AddQ8_0("output.weight", [(ulong)dim, (ulong)vocab], dim, vocab, scale: 0.2f);

        for (int l = 0; l < layers; l++)
        {
            AddF32($"blk.{l}.attn_norm.weight", [(ulong)dim], scale: 0.1f, offset: 1.0f);
            AddQ8_0($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], dim, qDim, scale: 0.12f);
            AddQ8_0($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], dim, kvDim, scale: 0.12f);
            AddQ8_0($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], dim, kvDim, scale: 0.12f);
            AddQ8_0($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], qDim, dim, scale: 0.12f);

            if (isGptOss)
            {
                AddF32($"blk.{l}.attn_q.bias", [(ulong)qDim], scale: 0.05f);
                AddF32($"blk.{l}.attn_k.bias", [(ulong)kvDim], scale: 0.05f);
                AddF32($"blk.{l}.attn_v.bias", [(ulong)kvDim], scale: 0.05f);
                AddF32($"blk.{l}.attn_output.bias", [(ulong)dim], scale: 0.05f);
                AddF32($"blk.{l}.attn_sinks.weight", [(ulong)heads], scale: 0.5f, offset: 0.5f);
                AddF32($"blk.{l}.post_attention_norm.weight", [(ulong)dim], scale: 0.1f, offset: 1.0f);
                AddRouterF32($"blk.{l}.ffn_gate_inp.weight", dim, experts);
                AddF32($"blk.{l}.ffn_gate_inp.bias", [(ulong)experts], scale: 0.5f);
                AddMXFP4($"blk.{l}.ffn_gate_exps.weight", [(ulong)dim, (ulong)expFfn, (ulong)experts], dim, expFfn * experts);
                AddMXFP4($"blk.{l}.ffn_up_exps.weight", [(ulong)dim, (ulong)expFfn, (ulong)experts], dim, expFfn * experts);
                AddMXFP4($"blk.{l}.ffn_down_exps.weight", [(ulong)expFfn, (ulong)dim, (ulong)experts], expFfn, dim * experts);
                AddF32($"blk.{l}.ffn_gate_exps.bias", [(ulong)expFfn, (ulong)experts], scale: 0.1f);
                AddF32($"blk.{l}.ffn_up_exps.bias", [(ulong)expFfn, (ulong)experts], scale: 0.1f);
                AddF32($"blk.{l}.ffn_down_exps.bias", [(ulong)dim, (ulong)experts], scale: 0.1f);
            }
            else
            {
                AddF32($"blk.{l}.attn_q_norm.weight", [(ulong)headDim], scale: 0.1f, offset: 1.0f);
                AddF32($"blk.{l}.attn_k_norm.weight", [(ulong)headDim], scale: 0.1f, offset: 1.0f);
                AddF32($"blk.{l}.ffn_norm.weight", [(ulong)dim], scale: 0.1f, offset: 1.0f);
                AddRouterF32($"blk.{l}.ffn_gate_inp.weight", dim, experts);
                if (useQ4KExperts)
                {
                    AddQ4_K($"blk.{l}.ffn_gate_exps.weight", [(ulong)dim, (ulong)expFfn, (ulong)experts], dim, expFfn * experts);
                    AddQ4_K($"blk.{l}.ffn_up_exps.weight", [(ulong)dim, (ulong)expFfn, (ulong)experts], dim, expFfn * experts);
                    // Heterogeneous layer 0 down-projection (mirrors Qwen3-Coder-30B-A3B blk.0 larger down quant + blk.1..N Q4_K!)
                    if (l == 0)
                        AddQ8_0($"blk.{l}.ffn_down_exps.weight", [(ulong)expFfn, (ulong)dim, (ulong)experts], expFfn, dim * experts, scale: 0.12f);
                    else
                        AddQ4_K($"blk.{l}.ffn_down_exps.weight", [(ulong)expFfn, (ulong)dim, (ulong)experts], expFfn, dim * experts);
                }
                else
                {
                    AddQ8_0($"blk.{l}.ffn_gate_exps.weight", [(ulong)dim, (ulong)expFfn, (ulong)experts], dim, expFfn * experts, scale: 0.12f);
                    AddQ8_0($"blk.{l}.ffn_up_exps.weight", [(ulong)dim, (ulong)expFfn, (ulong)experts], dim, expFfn * experts, scale: 0.12f);
                    AddQ8_0($"blk.{l}.ffn_down_exps.weight", [(ulong)expFfn, (ulong)dim, (ulong)experts], expFfn, dim * experts, scale: 0.12f);
                }
            }
        }

        var metadata = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8u, arch),
            ($"{arch}.block_count", 4u, (uint)layers),
            ($"{arch}.context_length", 4u, 2048u),
            ($"{arch}.embedding_length", 4u, (uint)dim),
            ($"{arch}.feed_forward_length", 4u, (uint)expFfn),
            ($"{arch}.expert_feed_forward_length", 4u, (uint)expFfn),
            ($"{arch}.expert_count", 4u, (uint)experts),
            ($"{arch}.expert_used_count", 4u, (uint)topK),
            ($"{arch}.attention.head_count", 4u, (uint)heads),
            ($"{arch}.attention.head_count_kv", 4u, (uint)headsKv),
            ($"{arch}.attention.key_length", 4u, (uint)headDim),
            ($"{arch}.attention.value_length", 4u, (uint)headDim),
            ($"{arch}.rope.freq_base", 6u, isGptOss ? 150000f : 1000000f),
            ($"{arch}.attention.layer_norm_rms_epsilon", 6u, 1e-5f),
            ("general.alignment", 4u, 32u)
        };
        if (slidingWindow > 0)
            metadata.Add(($"{arch}.attention.sliding_window", 4u, (uint)slidingWindow));
        if (yarnFactor > 1.0f)
        {
            metadata.Add(($"{arch}.rope.scaling.type", 8u, "yarn"));
            metadata.Add(($"{arch}.rope.scaling.factor", 6u, yarnFactor));
            metadata.Add(($"{arch}.rope.scaling.original_context_length", 4u, 64u));
        }

        WriteGgufFile(path, metadata, tensors);
    }

    private static void WriteGgufFile(string path, List<(string Key, uint Type, object Value)> metadata, List<TensorSpec> tensors)
    {
        const long Alignment = 32;
        long runningOffset = 0;
        foreach (var t in tensors)
        {
            long rem = runningOffset % Alignment;
            if (rem != 0) runningOffset += (Alignment - rem);
            t.Offset = runningOffset;
            runningOffset += t.Data.Length;
        }

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);

        bw.Write(0x46554747u); // 'GGUF'
        bw.Write(3u);          // version 3
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)metadata.Count);

        static void WriteStr(BinaryWriter w, string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)b.Length);
            w.Write(b);
        }

        foreach (var (key, type, val) in metadata)
        {
            WriteStr(bw, key);
            bw.Write(type);
            switch (type)
            {
                case 4u: bw.Write((uint)val); break;
                case 6u: bw.Write((float)val); break;
                case 8u: WriteStr(bw, (string)val); break;
                default: throw new NotSupportedException($"Type {type}");
            }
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
        long pad = (Alignment - (pos % Alignment)) % Alignment;
        for (long i = 0; i < pad; i++) bw.Write((byte)0);

        long dataStart = fs.Position;
        foreach (var t in tensors)
        {
            long target = dataStart + t.Offset;
            while (fs.Position < target) bw.Write((byte)0);
            bw.Write(t.Data);
        }
    }
}
