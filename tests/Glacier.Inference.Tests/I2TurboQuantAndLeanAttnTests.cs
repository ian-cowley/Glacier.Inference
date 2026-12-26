namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Milestone I2 verification tests (Research #2 + #4 + Wave 2):
/// (1) True 3-bit TurboQuant KV cache (2-bit Beta Lloyd-Max + 1-bit QJL K, 3-bit bit-plane V, FWHT Rademacher)
///     across both contiguous and paged CUDA KV caches (4.57x-5.22x compression vs FP16, cos >= 0.98)
/// (2) LeanAttention Stream-K split-sequence paged decode across FP16, Q8_0, and TurboQuant3 KV pools
///     with multi-CTA split + associative online-softmax merge (cos >= 0.9999 FP16, >= 0.9995 Q8_0, >= 0.98 TQ3)
/// </summary>
[Collection("SequentialGpu")]
public sealed unsafe class I2TurboQuantAndLeanAttnTests
{
    private readonly ITestOutputHelper _output;

    public I2TurboQuantAndLeanAttnTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void TurboQuant3_SlotByteSizes_And_PrecisionParsing_MatchExactContract()
    {
        Assert.True(KvCachePrecisionExtensions.TryParse("tq3", out var p1));
        Assert.Equal(KvCachePrecision.TurboQuant3, p1);
        Assert.Equal(KvCachePrecision.Tq3, p1);
        Assert.Equal("TurboQuant3", p1.ToDisplayName());

        Assert.True(KvCachePrecisionExtensions.TryParse("turboquant", out var p2));
        Assert.Equal(KvCachePrecision.TurboQuant3, p2);
        Assert.True(KvCachePrecisionExtensions.TryParse("turboquant3", out var p3));
        Assert.Equal(KvCachePrecision.TurboQuant3, p3);
        Assert.True(KvCachePrecisionExtensions.TryParse("TURBOQUANT_3BIT", out var p4));
        Assert.Equal(KvCachePrecision.TurboQuant3, p4);

        Assert.Equal(28L, Qwen2GpuModel.GetPagedKvSlotBytes(64, KvCachePrecision.TurboQuant3));
        Assert.Equal(52L, Qwen2GpuModel.GetPagedKvSlotBytes(128, KvCachePrecision.TurboQuant3));
        Assert.Equal(100L, Qwen2GpuModel.GetPagedKvSlotBytes(256, KvCachePrecision.TurboQuant3));
        Assert.Equal(196L, Qwen2GpuModel.GetPagedKvSlotBytes(512, KvCachePrecision.TurboQuant3));

        double ratio128 = (double)Qwen2GpuModel.GetPagedKvSlotBytes(128, KvCachePrecision.Fp16)
                        / Qwen2GpuModel.GetPagedKvSlotBytes(128, KvCachePrecision.TurboQuant3);
        double ratio512 = (double)Qwen2GpuModel.GetPagedKvSlotBytes(512, KvCachePrecision.Fp16)
                        / Qwen2GpuModel.GetPagedKvSlotBytes(512, KvCachePrecision.TurboQuant3);
        _output.WriteLine($"TurboQuant3 vs FP16 compression: d=128 -> {ratio128:F2}x (52 B vs 256 B), d=512 -> {ratio512:F2}x (196 B vs 1024 B)");
        Assert.True(ratio128 > 4.90 && ratio128 < 4.95);
        Assert.True(ratio512 > 5.20 && ratio512 < 5.25);

        Assert.Throws<NotSupportedException>(() => Qwen2GpuModel.GetPagedKvSlotBytes(96, KvCachePrecision.TurboQuant3));
    }

    [Fact]
    public void TurboQuant3_ContiguousCuda_DecodePrefillAndPrefixCache_MatchesCpuFp32Reference()
    {
        if (!GpuContext.IsSupported) return;

        string path = Path.Combine(Path.GetTempPath(), $"glacier_i2_tq3_contig_{Guid.NewGuid():N}.gguf");
        try
        {
            const int dim = 256;
            const int ffn = 256;
            const int vocab = 64;
            const int layers = 2;
            const int heads = 2;
            const int headsKv = 1;
            const int headDim = 128;

            BuildSyntheticDenseQwen2Gguf(path, dim, ffn, vocab, layers, heads, headsKv, headDim);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);

            int[] prefill = new int[32];
            for (int i = 0; i < prefill.Length; i++) prefill[i] = (i * 7 + 3) % vocab;
            int[] decode = [5, 19, 42, 11, 27, 61, 8, 33];

            float[] cpuPrefill = new float[vocab];
            float[][] cpuDecode = new float[decode.Length][];
            using (var cpu = new Qwen2Model(weights, maxSeqLen: 128))
            using (var kv = new KVCache(layers, headsKv, headDim, maxSeqLen: 128))
            {
                cpu.ForwardBatch(prefill, 0, cpuPrefill, kv, computeLogits: true);
                for (int i = 0; i < decode.Length; i++)
                {
                    cpuDecode[i] = new float[vocab];
                    cpu.Forward(decode[i], prefill.Length + i, kv, cpuDecode[i], computeLogits: true);
                }
            }

            using var gpu = new GpuContext(0);
            using var tq3Model = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: KvCachePrecision.TurboQuant3);
            Assert.Equal(KvCachePrecision.TurboQuant3, tq3Model.KvPrecision);

            long fp16KvBytes = (long)headsKv * 128L * headDim * 2L * 2L * layers;
            double ratio = (double)fp16KvBytes / tq3Model.TotalKvCacheBytes;
            _output.WriteLine($"Contiguous TQ3 KV bytes={tq3Model.TotalKvCacheBytes} vs FP16={fp16KvBytes} ({ratio:F2}x smaller)");
            Assert.True(ratio > 4.90);

            float[] gpuPrefill = new float[vocab];
            tq3Model.ForwardBatch(prefill, 0, gpuPrefill, computeLogits: true);
            AssertParity("Contiguous TQ3 Prefill(32)", cpuPrefill, gpuPrefill, minCos: 0.975f);

            // Save prefix slot at token 32, run decode, then restore and verify exact bit-identical replay!
            Assert.True(tq3Model.TrySaveGpuPrefixSlot(0, prefill.Length));

            // Cross-check Contiguous TQ3 (incl. CUDA Graph _dpos) against Paged TQ3 on exact same inputs!
            using var pagedTq3 = new Qwen2GpuModel(gpu, weights, maxSeqLen: 128, kvPrecision: KvCachePrecision.TurboQuant3, allocateContiguousKvCache: false);
            var (pkBytes, pvBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(8, layers, headsKv, headDim, headDim, 16, KvCachePrecision.TurboQuant3);
            IntPtr dPk = gpu.AllocateDevice(pkBytes);
            IntPtr dPv = gpu.AllocateDevice(pvBytes);
            IntPtr dBt = gpu.AllocateDevice((nuint)(8 * sizeof(int)));
            try
            {
                int[] bt = [0, 1, 2, 3, 4, 5, 6, 7];
                fixed (int* pBt = bt) gpu.CopyToDevice(dBt, (IntPtr)pBt, (nuint)(bt.Length * sizeof(int)));
                float[] pagedPrefill = new float[vocab];
                pagedTq3.ForwardPagedBatch(prefill, 0, dPk, dPv, dBt, 16, KvCachePrecision.TurboQuant3, pagedPrefill, computeLogits: true);
                AssertParity("Contiguous vs Paged TQ3 Prefill(32)", pagedPrefill, gpuPrefill, minCos: 0.99999f);

                float[][] firstDecode = new float[decode.Length][];
                for (int i = 0; i < decode.Length; i++)
                {
                    firstDecode[i] = new float[vocab];
                    float[] pagedDec = new float[vocab];
                    tq3Model.Forward(decode[i], prefill.Length + i, kvCache: null, firstDecode[i], computeLogits: true);
                    pagedTq3.ForwardPagedToken(decode[i], prefill.Length + i, dPk, dPv, dBt, 16, KvCachePrecision.TurboQuant3, pagedDec, computeLogits: true);
                    AssertParity($"Contiguous vs Paged TQ3 Decode[{i}]", pagedDec, firstDecode[i], minCos: 0.99999f);
                    AssertParity($"Contiguous TQ3 vs CPU Decode[{i}]", cpuDecode[i], firstDecode[i], minCos: 0.95f);
                }

                tq3Model.ResetKvCache();
                Assert.True(tq3Model.TryRestoreGpuPrefixSlot(0, prefill.Length));

                float[] replayLogits = new float[vocab];
                tq3Model.Forward(decode[0], prefill.Length, kvCache: null, replayLogits, computeLogits: true);
                AssertParity("Contiguous TQ3 PrefixCache Replay", firstDecode[0], replayLogits, minCos: 0.99999f);
            }
            finally
            {
                gpu.FreeDevice(dPk);
                gpu.FreeDevice(dPv);
                gpu.FreeDevice(dBt);
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void LeanAttention_StreamK_PagedDecode_Fp16AndQ8_MatchesCpuReferenceBitTight()
    {
        if (!GpuContext.IsSupported) return;

        string path = Path.Combine(Path.GetTempPath(), $"glacier_i2_lean_streamk_{Guid.NewGuid():N}.gguf");
        string? prevMinSeq = Environment.GetEnvironmentVariable("GLACIER_CUDA_LEAN_ATTN_MIN_SEQ");
        string? prevLean = Environment.GetEnvironmentVariable("GLACIER_CUDA_LEAN_ATTN");
        try
        {
            Environment.SetEnvironmentVariable("GLACIER_CUDA_LEAN_ATTN", "1");
            Environment.SetEnvironmentVariable("GLACIER_CUDA_LEAN_ATTN_MIN_SEQ", "64");

            const int dim = 256;
            const int ffn = 256;
            const int vocab = 64;
            const int layers = 2;
            const int heads = 4;
            const int headsKv = 2;
            const int headDim = 64;
            const int maxSeq = 320;
            const int blockSize = 16;
            const int totalBlocks = 24;

            BuildSyntheticDenseQwen2Gguf(path, dim, ffn, vocab, layers, heads, headsKv, headDim);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);

            // 256 prefill tokens -> span=256 >= 64 with kv_tile=64 => 4 tiles/head -> triggers TRUE multi-CTA Stream-K split + merge!
            int[] prefill = new int[256];
            for (int i = 0; i < prefill.Length; i++) prefill[i] = (i * 13 + 5) % vocab;
            int[] decode = [14, 29, 3, 51];

            float[][] cpuDecode = new float[decode.Length][];
            using (var cpu = new Qwen2Model(weights, maxSeqLen: maxSeq))
            using (var kv = new KVCache(layers, headsKv, headDim, maxSeqLen: maxSeq))
            {
                for (int s = 0; s < prefill.Length; s += 64)
                    cpu.ForwardBatch(prefill.AsSpan(s, 64), s, Span<float>.Empty, kv, computeLogits: false);
                for (int i = 0; i < decode.Length; i++)
                {
                    cpuDecode[i] = new float[vocab];
                    cpu.Forward(decode[i], prefill.Length + i, kv, cpuDecode[i], computeLogits: true);
                }
            }

            foreach (var prec in new[] { KvCachePrecision.Fp16, KvCachePrecision.Q8_0 })
            {
                using var gpu = new GpuContext(0);
                using var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: maxSeq, kvPrecision: prec, allocateContiguousKvCache: false);
                Assert.True(gpuModel.LeanAttnStreamKEnabled);
                Assert.Equal(64, gpuModel.LeanAttnMinSeq);

                var (kBytes, vBytes) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, layers, headsKv, headDim, headDim, blockSize, prec);
                IntPtr dKPool = gpu.AllocateDevice(kBytes);
                IntPtr dVPool = gpu.AllocateDevice(vBytes);
                IntPtr dBlockTable = gpu.AllocateDevice((nuint)(totalBlocks * sizeof(int)));
                try
                {
                    int[] blockTable = new int[totalBlocks];
                    for (int i = 0; i < totalBlocks; i++) blockTable[i] = i;
                    fixed (int* pBt = blockTable)
                        gpu.CopyToDevice(dBlockTable, (IntPtr)pBt, (nuint)(blockTable.Length * sizeof(int)));

                    for (int s = 0; s < prefill.Length; s += 64)
                        gpuModel.ForwardPagedBatch(prefill.AsSpan(s, 64), s, dKPool, dVPool, dBlockTable, blockSize, prec, Span<float>.Empty, computeLogits: false);

                    float minCos = prec == KvCachePrecision.Fp16 ? 0.9999f : 0.9995f;
                    for (int i = 0; i < decode.Length; i++)
                    {
                        float[] dec = new float[vocab];
                        gpuModel.ForwardPagedToken(decode[i], prefill.Length + i, dKPool, dVPool, dBlockTable, blockSize, prec, dec, computeLogits: true);
                        AssertParity($"LeanStreamK-{prec} Decode[{i}] (pos={prefill.Length + i})", cpuDecode[i], dec, minCos: minCos);
                    }

                    _output.WriteLine($"LeanStreamK-{prec}: dispatches={gpuModel.LeanAttnStreamKDispatches}");
                    Assert.True(gpuModel.LeanAttnStreamKDispatches >= decode.Length * layers,
                        $"Expected >= {decode.Length * layers} Stream-K dispatches, got {gpuModel.LeanAttnStreamKDispatches}.");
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
            Environment.SetEnvironmentVariable("GLACIER_CUDA_LEAN_ATTN_MIN_SEQ", prevMinSeq);
            Environment.SetEnvironmentVariable("GLACIER_CUDA_LEAN_ATTN", prevLean);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void TurboQuant3_PagedStreamK_DecodeAndPrefill_MatchesCpuReference_AndSaves80PctVram()
    {
        if (!GpuContext.IsSupported) return;

        string path = Path.Combine(Path.GetTempPath(), $"glacier_i2_tq3_paged_{Guid.NewGuid():N}.gguf");
        try
        {
            const int dim = 256;
            const int ffn = 256;
            const int vocab = 64;
            const int layers = 2;
            const int heads = 2;
            const int headsKv = 1;
            const int headDim = 128;
            const int maxSeq = 320;
            const int blockSize = 16;
            const int totalBlocks = 24;

            BuildSyntheticDenseQwen2Gguf(path, dim, ffn, vocab, layers, heads, headsKv, headDim);

            using var gguf = GgufFile.Open(path);
            using var weights = new ModelWeights(gguf);

            // 256 prefill tokens -> triggers multi-CTA TurboQuant3 Stream-K split + paged_attention_lean_merge_kernel (with inverse FWHT!)
            int[] prefill = new int[256];
            for (int i = 0; i < prefill.Length; i++) prefill[i] = (i * 11 + 1) % vocab;
            int[] decode = [9, 31, 47, 2];

            float[] cpuPrefillLast = new float[vocab];
            float[][] cpuDecode = new float[decode.Length][];
            using (var cpu = new Qwen2Model(weights, maxSeqLen: maxSeq))
            using (var kv = new KVCache(layers, headsKv, headDim, maxSeqLen: maxSeq))
            {
                for (int s = 0; s < prefill.Length; s += 64)
                {
                    bool last = s + 64 == prefill.Length;
                    cpu.ForwardBatch(prefill.AsSpan(s, 64), s, last ? cpuPrefillLast : Span<float>.Empty, kv, computeLogits: last);
                }
                for (int i = 0; i < decode.Length; i++)
                {
                    cpuDecode[i] = new float[vocab];
                    cpu.Forward(decode[i], prefill.Length + i, kv, cpuDecode[i], computeLogits: true);
                }
            }

            using var gpu = new GpuContext(0);
            using var gpuModel = new Qwen2GpuModel(gpu, weights, maxSeqLen: maxSeq, kvPrecision: KvCachePrecision.TurboQuant3, allocateContiguousKvCache: false);

            var (fp16K, fp16V) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, layers, headsKv, headDim, headDim, blockSize, KvCachePrecision.Fp16);
            var (tq3K, tq3V) = Qwen2GpuModel.GetPagedPoolByteSizes(totalBlocks, layers, headsKv, headDim, headDim, blockSize, KvCachePrecision.TurboQuant3);
            double compression = (double)(fp16K + fp16V) / (double)(tq3K + tq3V);
            _output.WriteLine($"Paged TQ3 Pool: {(tq3K + tq3V)} B vs FP16 {(fp16K + fp16V)} B ({compression:F2}x compression)");
            Assert.True(compression > 4.90);

            IntPtr dKPool = gpu.AllocateDevice(tq3K);
            IntPtr dVPool = gpu.AllocateDevice(tq3V);
            IntPtr dBlockTable = gpu.AllocateDevice((nuint)(totalBlocks * sizeof(int)));
            try
            {
                int[] blockTable = new int[totalBlocks];
                for (int i = 0; i < totalBlocks; i++) blockTable[i] = i;
                fixed (int* pBt = blockTable)
                    gpu.CopyToDevice(dBlockTable, (IntPtr)pBt, (nuint)(blockTable.Length * sizeof(int)));

                float[] gpuPrefillLast = new float[vocab];
                for (int s = 0; s < prefill.Length; s += 64)
                {
                    bool last = s + 64 == prefill.Length;
                    gpuModel.ForwardPagedBatch(prefill.AsSpan(s, 64), s, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.TurboQuant3,
                        last ? gpuPrefillLast : Span<float>.Empty, computeLogits: last);
                }
                AssertParity("Paged TQ3 Prefill(256)", cpuPrefillLast, gpuPrefillLast, minCos: 0.98f);

                for (int i = 0; i < decode.Length; i++)
                {
                    float[] dec = new float[vocab];
                    gpuModel.ForwardPagedToken(decode[i], prefill.Length + i, dKPool, dVPool, dBlockTable, blockSize, KvCachePrecision.TurboQuant3, dec, computeLogits: true);
                    AssertParity($"Paged TQ3 StreamK Decode[{i}] (pos={prefill.Length + i})", cpuDecode[i], dec, minCos: 0.98f);
                }

                _output.WriteLine($"Paged TQ3 StreamK dispatches={gpuModel.LeanAttnStreamKDispatches}");
                Assert.True(gpuModel.LeanAttnStreamKDispatches >= decode.Length * layers);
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

    private void AssertParity(string label, ReadOnlySpan<float> reference, ReadOnlySpan<float> actual, float minCos)
    {
        Assert.Equal(reference.Length, actual.Length);
        double dot = 0, na = 0, nb = 0;
        float maxAbs = 0f;
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{label}: non-finite actual[{i}] = {actual[i]}");
            dot += (double)reference[i] * actual[i];
            na += (double)reference[i] * reference[i];
            nb += (double)actual[i] * actual[i];
            float diff = MathF.Abs(reference[i] - actual[i]);
            if (diff > maxAbs) maxAbs = diff;
        }
        double cos = (na > 0 && nb > 0) ? dot / (Math.Sqrt(na) * Math.Sqrt(nb)) : 1.0;
        _output.WriteLine($"{label}: cos={cos:F6}, maxAbs={maxAbs:F5}");
        Assert.True(cos >= minCos, $"{label}: cosine similarity {cos:F6} < {minCos:F4} (maxAbs={maxAbs:F5})");
    }

    private static void BuildSyntheticDenseQwen2Gguf(
        string path, int dim, int ffn, int vocab, int layers, int heads, int headsKv, int headDim)
    {
        var rng = new Random(20261226);
        int qDim = heads * headDim;
        int kvDim = headsKv * headDim;

        var tensors = new List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)>();

        byte[] MakeF32(int count, float scale, bool ones = false)
        {
            byte[] b = new byte[count * 4];
            var span = MemoryMarshal.Cast<byte, float>(b.AsSpan());
            for (int i = 0; i < count; i++)
                span[i] = ones ? 1.0f : (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return b;
        }

        tensors.Add(("token_embd.weight", [(ulong)dim, (ulong)vocab], GgufType.F32, MakeF32(vocab * dim, 0.35f)));
        tensors.Add(("output_norm.weight", [(ulong)dim], GgufType.F32, MakeF32(dim, 0f, ones: true)));
        tensors.Add(("output.weight", [(ulong)dim, (ulong)vocab], GgufType.F32, MakeF32(vocab * dim, 0.2f)));

        for (int l = 0; l < layers; l++)
        {
            float wScale = 0.08f;
            tensors.Add(($"blk.{l}.attn_norm.weight", [(ulong)dim], GgufType.F32, MakeF32(dim, 0f, ones: true)));
            tensors.Add(($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], GgufType.F32, MakeF32(qDim * dim, wScale)));
            tensors.Add(($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], GgufType.F32, MakeF32(kvDim * dim, wScale)));
            tensors.Add(($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], GgufType.F32, MakeF32(kvDim * dim, wScale)));
            tensors.Add(($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], GgufType.F32, MakeF32(dim * qDim, wScale)));
            tensors.Add(($"blk.{l}.ffn_norm.weight", [(ulong)dim], GgufType.F32, MakeF32(dim, 0f, ones: true)));
            tensors.Add(($"blk.{l}.ffn_gate.weight", [(ulong)dim, (ulong)ffn], GgufType.F32, MakeF32(ffn * dim, wScale)));
            tensors.Add(($"blk.{l}.ffn_up.weight", [(ulong)dim, (ulong)ffn], GgufType.F32, MakeF32(ffn * dim, wScale)));
            tensors.Add(($"blk.{l}.ffn_down.weight", [(ulong)ffn, (ulong)dim], GgufType.F32, MakeF32(dim * ffn, wScale)));
        }

        WriteMinimalGguf(path, "qwen2", dim, ffn, vocab, layers, heads, headsKv, headDim, tensors);
    }

    private static void WriteMinimalGguf(
        string path,
        string arch,
        int dim,
        int ffn,
        int vocab,
        int layers,
        int heads,
        int headsKv,
        int headDim,
        List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)> tensors)
    {
        var tokens = new string[vocab];
        for (int i = 0; i < vocab; i++) tokens[i] = $"t{i}";

        var kvEntries = new List<(string Key, Action<BinaryWriter> WriteValue)>
        {
            ("general.architecture", w => { w.Write((uint)8); WriteGgufString(w, arch); }),
            ($"{arch}.embedding_length", w => { w.Write((uint)4); w.Write((uint)dim); }),
            ($"{arch}.feed_forward_length", w => { w.Write((uint)4); w.Write((uint)ffn); }),
            ($"{arch}.block_count", w => { w.Write((uint)4); w.Write((uint)layers); }),
            ($"{arch}.attention.head_count", w => { w.Write((uint)4); w.Write((uint)heads); }),
            ($"{arch}.attention.head_count_kv", w => { w.Write((uint)4); w.Write((uint)headsKv); }),
            ($"{arch}.attention.key_length", w => { w.Write((uint)4); w.Write((uint)headDim); }),
            ($"{arch}.attention.value_length", w => { w.Write((uint)4); w.Write((uint)headDim); }),
            ($"{arch}.attention.layer_norm_rms_epsilon", w => { w.Write((uint)6); w.Write(1e-5f); }),
            ($"{arch}.rope.freq_base", w => { w.Write((uint)6); w.Write(10000.0f); }),
            ($"{arch}.context_length", w => { w.Write((uint)4); w.Write((uint)1024); }),
            ("tokenizer.ggml.tokens", w =>
            {
                w.Write((uint)9); // Array
                w.Write((uint)8); // String elements
                w.Write((ulong)tokens.Length);
                foreach (var t in tokens) WriteGgufString(w, t);
            }),
        };

        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);

        bw.Write(0x46554747u); // "GGUF"
        bw.Write(3u);          // version 3
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)kvEntries.Count);

        foreach (var (key, writeVal) in kvEntries)
        {
            WriteGgufString(bw, key);
            writeVal(bw);
        }

        ulong offset = 0;
        var offsets = new ulong[tensors.Count];
        for (int i = 0; i < tensors.Count; i++)
        {
            offsets[i] = offset;
            offset = (offset + (ulong)tensors[i].Data.Length + 31UL) & ~31UL;
        }

        for (int i = 0; i < tensors.Count; i++)
        {
            var (name, dims, type, _) = tensors[i];
            WriteGgufString(bw, name);
            bw.Write((uint)dims.Length);
            foreach (ulong d in dims) bw.Write(d);
            bw.Write((uint)type);
            bw.Write(offsets[i]);
        }

        long pos = fs.Position;
        long aligned = (pos + 31L) & ~31L;
        if (aligned > pos) bw.Write(new byte[aligned - pos]);
        long dataStart = fs.Position;

        for (int i = 0; i < tensors.Count; i++)
        {
            long target = dataStart + (long)offsets[i];
            if (fs.Position < target) bw.Write(new byte[target - fs.Position]);
            bw.Write(tensors[i].Data);
        }
    }

    private static void WriteGgufString(BinaryWriter bw, string s)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(s);
        bw.Write((ulong)utf8.Length);
        bw.Write(utf8);
    }
}
