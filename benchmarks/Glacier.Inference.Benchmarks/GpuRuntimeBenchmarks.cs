namespace Glacier.Inference.Benchmarks;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;

public static unsafe class GpuRuntimeBenchmarks
{
    public static void RunAll()
    {
        Console.WriteLine("=== Glacier.Inference GPU Runtime Benchmarks ===");
        Console.WriteLine($"OS: {RuntimeInformation.OSDescription} | .NET: {Environment.Version}");

        var allVkDevices = VulkanContext.IsSupported ? VulkanContext.EnumerateDevices() : new();
        var vkDevices = allVkDevices.FindAll(d => !d.Name.StartsWith("Microsoft Direct3D12", StringComparison.OrdinalIgnoreCase));
        Console.WriteLine($"Vulkan Supported: {VulkanContext.IsSupported} ({allVkDevices.Count} hardware devices, {vkDevices.Count} native)");
        foreach (var d in allVkDevices)
        {
            using var ctx = new VulkanContext(d.Index);
            Console.WriteLine($"  VK[{d.Index}] {ctx.DeviceName} | VRAM={ctx.DeviceLocalVramBytes / (1024.0 * 1024.0):F0} MiB (total={ctx.TotalVramBytes / (1024.0 * 1024.0):F0} MiB) | Staging={ctx.PreferDeviceLocalStaging} | Sg={ctx.SubgroupSize} ReqSg32={ctx.SupportsRequiredSubgroupSize32} IntDot={ctx.SupportsIntegerDotProduct} F16={ctx.SupportsFloat16} CoopMat={ctx.HasCooperativeMatrix} CoopMatI8={ctx.HasCooperativeMatrixInt8Rdna3}");
        }

        Console.WriteLine($"CUDA Supported: {GpuContext.IsSupported}");
        if (GpuContext.IsSupported)
        {
            using var cu = new GpuContext();
            Console.WriteLine($"  CUDA[0] {cu.DeviceName} | Arch={cu.ArchString}");
        }

#pragma warning disable GLACIER_EXP001
        bool hipSupported = HipContext.IsSupported;
        Console.WriteLine($"HIP Supported: {hipSupported}");
        if (hipSupported)
        {
            using var hip = new HipContext();
            Console.WriteLine($"  HIP[0] {hip.DeviceName} | Arch={hip.ArchString} | Wave={hip.WarpSize} | CUs/WGPs={hip.MultiprocessorCount}");
        }
#pragma warning restore GLACIER_EXP001

        string tmpDir = Path.Combine(Path.GetTempPath(), "glacier_gpu_bench_" + Guid.NewGuid().ToString("N")[..8]);
        Directory.CreateDirectory(tmpDir);
        try
        {
            string q35Path = Path.Combine(tmpDir, "qwen35_bench.gguf");
            // Realistic 8-layer Qwen3.5 hybrid (6 GDN + 2 Attn) with dim=1024, nK=8, nV=16, stateDim=128
            BuildSyntheticQwen35Gguf(q35Path, nLayers: 8, dim: 1024, ffnDim: 2048, nHeads: 8, nKv: 2, nK: 8, nV: 16, vocabSize: 1024, q4K: true);

            var runnableVkDevices = vkDevices.FindAll(d =>
                !(RuntimeInformation.IsOSPlatform(OSPlatform.Windows) &&
                  (d.Name.Contains("AMD", StringComparison.OrdinalIgnoreCase) ||
                   d.Name.Contains("Radeon", StringComparison.OrdinalIgnoreCase))));
            foreach (var d in vkDevices)
            {
                if (!runnableVkDevices.Contains(d))
                {
                    Console.WriteLine($"\n--- Skipping Vulkan[{d.Index}] {d.Name} on Windows (AMDVLK LLPC crashes in vkCreateComputePipelines on qmatmat_wmma_q8; use Linux Mesa RADV) ---");
                }
            }

            foreach (var d in runnableVkDevices)
            {
                BenchmarkVulkanModel(d.Index, q35Path);
            }

            if (GpuContext.IsSupported)
            {
                BenchmarkCudaModel(q35Path);
            }

            if (hipSupported)
            {
                BenchmarkHipModel(q35Path);
            }

            foreach (var d in runnableVkDevices)
            {
                BenchmarkVulkanPrefixSwitch(d.Index, d.Name, q35Path);
            }
            if (GpuContext.IsSupported)
            {
                BenchmarkCudaPrefixSwitch(q35Path);
            }
            if (hipSupported)
            {
                BenchmarkHipPrefixSwitch(q35Path);
            }
        }
        finally
        {
            try { Directory.Delete(tmpDir, recursive: true); } catch { }
        }
    }

    private static void BenchmarkVulkanModel(int devOrdinal, string ggufPath)
    {
        using var gguf = GgufFile.Open(ggufPath);
        using var w = new ModelWeights(gguf);
        var swLoad = Stopwatch.StartNew();
        using var model = new Qwen35VulkanModel(w, maxSeqLen: 512, deviceOrdinal: devOrdinal);
        swLoad.Stop();
        Console.WriteLine($"\n--- Vulkan[{devOrdinal}] {model.DeviceName} (Load={swLoad.Elapsed.TotalMilliseconds:F1} ms, SnapBytes={model.StateSnapshotBytes / (1024.0 * 1024.0):F2} MiB) ---");

        // Warmup & TreeWY parity check vs serial Forward
        int[] warmup = [1, 2, 3, 4];
        int[] preds = new int[8];
        model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);
        int vocab = w.VocabSize;
        int[] parityToks = [11, 12, 13, 14, 15, 16];
        float[] serialLogits = new float[parityToks.Length * vocab];
        for (int t = 0; t < parityToks.Length; t++)
            model.Forward(parityToks[t], 4 + t, serialLogits.AsSpan(t * vocab, vocab), computeLogits: true);
        byte[] postAllSnap = new byte[model.StateSnapshotBytes];
        model.SaveRecurrentState(postAllSnap);

        model.ResetKvCache();
        model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);
        float[] verifyLogits = new float[parityToks.Length * vocab];
        model.VerifyBatchLogits(parityToks, 4, verifyLogits, vocab);
        float maxVerifyDiff = 0f;
        for (int i = 0; i < serialLogits.Length; i++)
            maxVerifyDiff = MathF.Max(maxVerifyDiff, MathF.Abs(serialLogits[i] - verifyLogits[i]));

        // Check Accept-All deferred commit parity on next Forward
        float[] nextSerial = new float[vocab];
        float[] nextVerify = new float[vocab];
        model.Forward(17, 4 + parityToks.Length, nextVerify, computeLogits: true);
        model.RestoreRecurrentState(postAllSnap);
        model.Forward(17, 4 + parityToks.Length, nextSerial, computeLogits: true);
        float maxAccDiff = 0f;
        for (int i = 0; i < vocab; i++)
            maxAccDiff = MathF.Max(maxAccDiff, MathF.Abs(nextSerial[i] - nextVerify[i]));

        // Check Restore(2) rollback parity on next Forward
        model.ResetKvCache();
        model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);
        for (int t = 0; t < 3; t++)
            model.Forward(parityToks[t], 4 + t, nextSerial, computeLogits: true);
        model.Forward(77, 7, nextSerial, computeLogits: true);

        model.ResetKvCache();
        model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);
        model.VerifyBatchLogits(parityToks, 4, verifyLogits, vocab);
        model.RestoreVerificationSnapshot(2);
        model.Forward(77, 7, nextVerify, computeLogits: true);
        float maxRestDiff = 0f;
        for (int i = 0; i < vocab; i++)
            maxRestDiff = MathF.Max(maxRestDiff, MathF.Abs(nextSerial[i] - nextVerify[i]));
        Console.WriteLine($"  TreeWY Parity maxDiff: verify={maxVerifyDiff:E2} | acceptAllNext={maxAccDiff:E2} | restore(2)Next={maxRestDiff:E2}");
        if (maxVerifyDiff > 5e-3f || maxAccDiff > 5e-3f || maxRestDiff > 5e-3f)
            throw new InvalidOperationException($"TreeWY parity failed on {model.DeviceName}: verify={maxVerifyDiff}, acc={maxAccDiff}, rest={maxRestDiff}");

        model.ResetKvCache();

        // 1. Single-token decode (warmup + 100 tokens)
        for (int p = 0; p < 8; p++)
            model.ForwardDeviceOnly((p % 100) + 1, p, computeLogits: true);
        model.ResetKvCache();

        const int singleSteps = 100;
        var swTok = Stopwatch.StartNew();
        for (int p = 0; p < singleSteps; p++)
        {
            model.ForwardDeviceOnly((p % 100) + 1, p, computeLogits: true);
        }
        swTok.Stop();
        Console.WriteLine($"  SingleToken ForwardDeviceOnly ({singleSteps} steps): {swTok.Elapsed.TotalMilliseconds / singleSteps:F3} ms/tok ({singleSteps / swTok.Elapsed.TotalSeconds:F1} tok/s)");

        // 1b. Batched prefill (L=64, 5 rounds)
        int[] prefill64 = new int[64];
        for (int i = 0; i < prefill64.Length; i++) prefill64[i] = (i % 100) + 1;
        model.ResetKvCache();
        model.ForwardBatchDeviceOnly(prefill64, 0, computeLogits: true);
        double pp64Ms = 0;
        for (int r = 0; r < 5; r++)
        {
            model.ResetKvCache();
            var swPp = Stopwatch.StartNew();
            model.ForwardBatchDeviceOnly(prefill64, 0, computeLogits: true);
            swPp.Stop();
            pp64Ms += swPp.Elapsed.TotalMilliseconds;
        }
        Console.WriteLine($"  PrefillBatch(L=64): {pp64Ms / 5.0:F3} ms ({64.0 / (pp64Ms / 5000.0):F1} tok/s)");

        // 2. Speculative VerifyBatch(K=4, K=8) + Restore(mid) + Accept-All
        foreach (int k in new[] { 4, 8 })
        {
            int[] draft = new int[k];
            for (int i = 0; i < k; i++) draft[i] = i + 10;

            model.ResetKvCache();
            model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);

            const int iters = 10;
            double verifyRejectMs = 0, verifyOnlyMs = 0, restoreOnlyMs = 0;
            for (int it = 0; it < iters; it++)
            {
                var swV = Stopwatch.StartNew();
                model.VerifyBatch(draft, 4, preds);
                swV.Stop();
                verifyOnlyMs += swV.Elapsed.TotalMilliseconds;

                var swR = Stopwatch.StartNew();
                model.RestoreVerificationSnapshot(k / 2 - 1);
                swR.Stop();
                restoreOnlyMs += swR.Elapsed.TotalMilliseconds;
                verifyRejectMs += swV.Elapsed.TotalMilliseconds + swR.Elapsed.TotalMilliseconds;
            }
            Console.WriteLine($"  VerifyBatch(K={k}) + Restore({k / 2 - 1}): verify={verifyOnlyMs / iters:F3} ms | restore={restoreOnlyMs / iters:F3} ms | total={verifyRejectMs / iters:F3} ms");

            // Accept-all followed by next step
            model.ResetKvCache();
            model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);
            var swAcc = Stopwatch.StartNew();
            for (int it = 0; it < iters; it++)
            {
                int pos = 4 + it * k;
                model.VerifyBatch(draft, pos, preds);
            }
            model.ForwardDeviceOnly(99, 4 + iters * k, computeLogits: true);
            swAcc.Stop();
            Console.WriteLine($"  VerifyBatch(K={k}) Accept-All ({iters} rounds + next step): {swAcc.Elapsed.TotalMilliseconds / iters:F3} ms/round");
        }
    }

    private static void BenchmarkCudaModel(string ggufPath)
    {
        using var gguf = GgufFile.Open(ggufPath);
        using var w = new ModelWeights(gguf);
        var swLoad = Stopwatch.StartNew();
        using var model = new Qwen35CudaModel(w, maxSeqLen: 512);
        swLoad.Stop();
        Console.WriteLine($"\n--- CUDA[0] {model.DeviceName} (Load={swLoad.Elapsed.TotalMilliseconds:F1} ms, SnapBytes={model.StateSnapshotBytes / (1024.0 * 1024.0):F2} MiB) ---");

        int[] warmup = [1, 2, 3, 4];
        int[] preds = new int[8];
        model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);
        model.VerifyBatch([5, 6, 7, 8], 4, preds);
        model.RestoreVerificationSnapshot(1);
        model.ResetKvCache();

        var swTok = Stopwatch.StartNew();
        for (int p = 0; p < 32; p++)
        {
            model.ForwardDeviceOnly((p % 100) + 1, p, computeLogits: true);
        }
        swTok.Stop();
        Console.WriteLine($"  SingleToken ForwardDeviceOnly (32 steps): {swTok.Elapsed.TotalMilliseconds / 32.0:F3} ms/tok ({32.0 / swTok.Elapsed.TotalSeconds:F1} tok/s)");

        int[] prefill64 = new int[64];
        for (int i = 0; i < prefill64.Length; i++) prefill64[i] = (i % 100) + 1;
        model.ResetKvCache();
        model.ForwardBatchDeviceOnly(prefill64, 0, computeLogits: true);
        double pp64Ms = 0;
        for (int r = 0; r < 5; r++)
        {
            model.ResetKvCache();
            var swPp = Stopwatch.StartNew();
            model.ForwardBatchDeviceOnly(prefill64, 0, computeLogits: true);
            swPp.Stop();
            pp64Ms += swPp.Elapsed.TotalMilliseconds;
        }
        Console.WriteLine($"  PrefillBatch(L=64): {pp64Ms / 5.0:F3} ms ({64.0 / (pp64Ms / 5000.0):F1} tok/s)");

        foreach (int k in new[] { 4, 8 })
        {
            int[] draft = new int[k];
            for (int i = 0; i < k; i++) draft[i] = i + 10;

            model.ResetKvCache();
            model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);

            const int iters = 10;
            double verifyOnlyMs = 0, restoreOnlyMs = 0;
            for (int it = 0; it < iters; it++)
            {
                var swV = Stopwatch.StartNew();
                model.VerifyBatch(draft, 4, preds);
                swV.Stop();
                verifyOnlyMs += swV.Elapsed.TotalMilliseconds;

                var swR = Stopwatch.StartNew();
                model.RestoreVerificationSnapshot(k / 2 - 1);
                swR.Stop();
                restoreOnlyMs += swR.Elapsed.TotalMilliseconds;
            }
            Console.WriteLine($"  VerifyBatch(K={k}) + Restore({k / 2 - 1}): verify={verifyOnlyMs / iters:F3} ms | restore={restoreOnlyMs / iters:F3} ms | total={(verifyOnlyMs + restoreOnlyMs) / iters:F3} ms");
        }
    }

    private static void BenchmarkHipModel(string ggufPath)
    {
        using var gguf = GgufFile.Open(ggufPath);
        using var w = new ModelWeights(gguf);
        var swLoad = Stopwatch.StartNew();
        using var model = new Qwen35CudaModel(w, maxSeqLen: 512, deviceOrdinal: 0, kvPrecision: KvCachePrecision.Fp16, useHip: true);
        swLoad.Stop();
        Console.WriteLine($"\n--- HIP[0] {model.DeviceName} ({model.ArchString}, Load={swLoad.Elapsed.TotalMilliseconds:F1} ms, SnapBytes={model.StateSnapshotBytes / (1024.0 * 1024.0):F2} MiB) ---");

        int[] warmup = [1, 2, 3, 4];
        int[] preds = new int[8];
        model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);
        model.VerifyBatch([5, 6, 7, 8], 4, preds);
        model.RestoreVerificationSnapshot(1);
        model.ResetKvCache();

        for (int p = 0; p < 8; p++)
            model.ForwardDeviceOnly((p % 100) + 1, p, computeLogits: true);
        model.ResetKvCache();

        const int singleSteps = 32;
        var swTok = Stopwatch.StartNew();
        for (int p = 0; p < singleSteps; p++)
        {
            model.ForwardDeviceOnly((p % 100) + 1, p, computeLogits: true);
        }
        swTok.Stop();
        Console.WriteLine($"  SingleToken ForwardDeviceOnly ({singleSteps} steps): {swTok.Elapsed.TotalMilliseconds / singleSteps:F3} ms/tok ({singleSteps / swTok.Elapsed.TotalSeconds:F1} tok/s)");

        int[] prefill64 = new int[64];
        for (int i = 0; i < prefill64.Length; i++) prefill64[i] = (i % 100) + 1;
        model.ResetKvCache();
        model.ForwardBatchDeviceOnly(prefill64, 0, computeLogits: true);
        double pp64Ms = 0;
        for (int r = 0; r < 5; r++)
        {
            model.ResetKvCache();
            var swPp = Stopwatch.StartNew();
            model.ForwardBatchDeviceOnly(prefill64, 0, computeLogits: true);
            swPp.Stop();
            pp64Ms += swPp.Elapsed.TotalMilliseconds;
        }
        Console.WriteLine($"  PrefillBatch(L=64): {pp64Ms / 5.0:F3} ms ({64.0 / (pp64Ms / 5000.0):F1} tok/s)");

        foreach (int k in new[] { 4, 8 })
        {
            int[] draft = new int[k];
            for (int i = 0; i < k; i++) draft[i] = i + 10;

            model.ResetKvCache();
            model.ForwardBatchDeviceOnly(warmup, 0, computeLogits: true);

            const int iters = 10;
            double verifyOnlyMs = 0, restoreOnlyMs = 0;
            for (int it = 0; it < iters; it++)
            {
                var swV = Stopwatch.StartNew();
                model.VerifyBatch(draft, 4, preds);
                swV.Stop();
                verifyOnlyMs += swV.Elapsed.TotalMilliseconds;

                var swR = Stopwatch.StartNew();
                model.RestoreVerificationSnapshot(k / 2 - 1);
                swR.Stop();
                restoreOnlyMs += swR.Elapsed.TotalMilliseconds;
            }
            Console.WriteLine($"  VerifyBatch(K={k}) + Restore({k / 2 - 1}): verify={verifyOnlyMs / iters:F3} ms | restore={restoreOnlyMs / iters:F3} ms | total={(verifyOnlyMs + restoreOnlyMs) / iters:F3} ms");
        }
    }

    private static void BenchmarkHipPrefixSwitch(string ggufPath)
    {
        using var gguf = GgufFile.Open(ggufPath);
        using var w = new ModelWeights(gguf);
        using var model = new Qwen35CudaModel(w, maxSeqLen: 512, deviceOrdinal: 0, kvPrecision: KvCachePrecision.Fp16, useHip: true);
        int[] sysA = new int[256];
        for (int i = 0; i < sysA.Length; i++) sysA[i] = (i % 200) + 10;
        model.ForwardBatchDeviceOnly(sysA, 0, computeLogits: true);
        model.TrySaveGpuPrefixSlot(0, sysA.Length);
        int[] sideB = new int[32];
        for (int i = 0; i < sideB.Length; i++) sideB[i] = (i % 100) + 500;
        model.ResetKvCache();
        model.ForwardBatchDeviceOnly(sideB, 0, computeLogits: true);

        const int rounds = 5;
        double restoreMs = 0;
        for (int r = 0; r < rounds; r++)
        {
            var sw = Stopwatch.StartNew();
            model.TryRestoreGpuPrefixSlot(0, sysA.Length);
            sw.Stop();
            restoreMs += sw.Elapsed.TotalMilliseconds;
        }
        Console.WriteLine($"  PrefixRestore [HIP[0]] (L=256 D2D slot): {restoreMs / rounds:F3} ms");
    }

    private static void BenchmarkVulkanPrefixSwitch(int devOrdinal, string devName, string ggufPath)
    {
        using var session = new InferenceSession(ggufPath, maxSeqLen: 512, device: devName, engine: InferenceEngineType.Vulkan, kvPrecision: KvCachePrecision.Fp16);
        RunPrefixSwitchBench($"Vulkan[{devOrdinal}]", session);
    }

    private static void BenchmarkCudaPrefixSwitch(string ggufPath)
    {
        using var session = new InferenceSession(ggufPath, maxSeqLen: 512, device: null, engine: InferenceEngineType.BareMetal, kvPrecision: KvCachePrecision.Fp16);
        RunPrefixSwitchBench("CUDA[0]", session);
    }

    private static void RunPrefixSwitchBench(string label, InferenceSession session)
    {
        // Build a realistic ChatML turn-1 prompt with <|im_end|> boundary at token 128 so Prefill saves checkpoint
        // and also test GenerateAsync saving checkpoint at end of turn 1.
        int eosId = session.Tokenizer.EosTokenId;
        int imEndId = session.Tokenizer.TryGetTokenId("<|im_end|>", out int id1) ? id1 : eosId - 1;
        int[] sysA = new int[256];
        for (int i = 0; i < sysA.Length; i++) sysA[i] = (i % 200) + 10;
        sysA[127] = imEndId;
        int[] sideB = new int[32];
        for (int i = 0; i < sideB.Length; i++) sideB[i] = (i % 100) + 500;
        int[] turnA2 = new int[256 + 16];
        Array.Copy(sysA, turnA2, sysA.Length);
        for (int i = 0; i < 16; i++) turnA2[256 + i] = 300 + i;

        // 1. BEFORE baseline: single-slot live KV wiped by sideB -> full cold re-prefill of turnA2
        session.EnablePrefixCache = false;
        session.ClearPrefixCache();
        session.ResetKvCache();
        session.Prefill(sysA);
        session.Prefill(sideB);
        session.Prefill(turnA2);

        const int rounds = 5;
        double coldTurnA2Ms = 0;
        for (int r = 0; r < rounds; r++)
        {
            session.ResetKvCache();
            session.Prefill(sysA);
            session.Prefill(sideB);
            var swCold = Stopwatch.StartNew();
            session.Prefill(turnA2);
            swCold.Stop();
            coldTurnA2Ms += swCold.Elapsed.TotalMilliseconds;
        }

        // 2. AFTER: multi-slot D2D GPU prefix cache (warm slots preserved across sideB)
        session.EnablePrefixCache = true;
        session.ClearPrefixCache();
        session.ResetKvCache();
        session.Prefill(sysA);
        session.Prefill(sideB);
        session.Prefill(turnA2);

        double prefillAMs = 0, switchRestoreMs = 0;
        int cachedAfterSide = 0;
        for (int r = 0; r < rounds; r++)
        {
            session.ResetKvCache();
            var swS = Stopwatch.StartNew();
            session.Prefill(sysA);
            swS.Stop();
            prefillAMs += swS.Elapsed.TotalMilliseconds;

            // Unrelated side request
            session.Prefill(sideB);

            // Return to Session A
            var swR = Stopwatch.StartNew();
            session.Prefill(turnA2);
            swR.Stop();
            switchRestoreMs += swR.Elapsed.TotalMilliseconds;
            cachedAfterSide = session.LastPrefillCachedTokens;
        }
        Console.WriteLine($"  PrefixSwitch [{label}] (L=256 + 16 new after 32-tok side-req): coldTurnA2={coldTurnA2Ms / rounds:F3} ms (0 cached) | prefillA={prefillAMs / rounds:F3} ms | resumePrefill={switchRestoreMs / rounds:F3} ms (cachedTokens={cachedAfterSide})");
    }

    private static void BuildSyntheticQwen35Gguf(
        string path, int nLayers, int dim, int ffnDim, int nHeads, int nKv, int nK, int nV, int vocabSize, bool q4K)
    {
        const int headDim = 256;
        const int ropeDim = 64;
        const int ssmConvKernel = 4;
        const int ssmStateSize = 128;
        int ssmInnerSize = nV * ssmStateSize;
        int gdnConvChannels = (2 * nK + nV) * ssmStateSize;

        var tokList = new object[vocabSize];
        for (int i = 0; i < vocabSize; i++) tokList[i] = i == vocabSize - 1 ? "<|endoftext|>" : (i == vocabSize - 2 ? "<|im_end|>" : $"t{i}");

        var kv = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8U, "qwen35"),
            ("general.alignment", 4U, 32U),
            ("qwen35.block_count", 4U, (uint)nLayers),
            ("qwen35.embedding_length", 4U, (uint)dim),
            ("qwen35.feed_forward_length", 4U, (uint)ffnDim),
            ("qwen35.context_length", 4U, 512U),
            ("qwen35.attention.head_count", 4U, (uint)nHeads),
            ("qwen35.attention.head_count_kv", 4U, (uint)nKv),
            ("qwen35.attention.key_length", 4U, (uint)headDim),
            ("qwen35.attention.value_length", 4U, (uint)headDim),
            ("qwen35.attention.layer_norm_rms_epsilon", 6U, 1e-6f),
            ("qwen35.rope.dimension_count", 4U, (uint)ropeDim),
            ("qwen35.rope.freq_base", 6U, 10000.0f),
            ("qwen35.full_attention_interval", 4U, 4U),
            ("qwen35.ssm.conv_kernel", 4U, (uint)ssmConvKernel),
            ("qwen35.ssm.state_size", 4U, (uint)ssmStateSize),
            ("qwen35.ssm.group_count", 4U, (uint)nK),
            ("qwen35.ssm.time_step_rank", 4U, (uint)nV),
            ("qwen35.ssm.inner_size", 4U, (uint)ssmInnerSize),
            ("tokenizer.ggml.tokens", 9U, (8U, tokList)),
            ("tokenizer.ggml.bos_token_id", 4U, 0U),
            ("tokenizer.ggml.eos_token_id", 4U, (uint)(vocabSize - 1))
        };

        var tensors = new List<(string Name, ulong[] Dims, GgufType Type, byte[] Bytes)>();
        int seed = 12345;
        void AddMat(string name, int kCols, int nRows, GgufType t)
        {
            long rowBytes = GgufTypes.GetRowBytes(t, kCols);
            byte[] bytes = new byte[nRows * rowBytes];
            if (t == GgufType.F16)
            {
                Span<ushort> hs = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
                for (int i = 0; i < hs.Length; i++)
                {
                    seed = unchecked(seed * 1664525 + 1013904223);
                    float v = ((seed & 0xFFFF) / 32768.0f - 1.0f) * 0.04f;
                    hs[i] = BitConverter.HalfToUInt16Bits((Half)v);
                }
            }
            else if (t == GgufType.Q4_K)
            {
                int nb = kCols / 256;
                for (int r = 0; r < nRows; r++)
                {
                    for (int b = 0; b < nb; b++)
                    {
                        int off = (r * nb + b) * 144;
                        BitConverter.TryWriteBytes(bytes.AsSpan(off, 2), (Half)0.02f);
                        BitConverter.TryWriteBytes(bytes.AsSpan(off + 2, 2), (Half)0.01f);
                        bytes[off + 4] = 0x11;
                        bytes[off + 16] = 0x35;
                    }
                }
            }
            tensors.Add((name, [(ulong)kCols, (ulong)nRows], t, bytes));
        }

        void AddF32(string name, params ulong[] dims)
        {
            long count = 1;
            foreach (ulong d in dims) count *= (long)d;
            byte[] bytes = new byte[count * 4];
            Span<float> fs = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            for (int i = 0; i < fs.Length; i++)
            {
                seed = unchecked(seed * 1664525 + 1013904223);
                fs[i] = ((seed & 0xFFFF) / 32768.0f - 1.0f) * 0.04f;
            }
            tensors.Add((name, dims, GgufType.F32, bytes));
        }

        void AddOneNorm(string name, int len)
        {
            byte[] b = new byte[len * 4];
            MemoryMarshal.Cast<byte, float>(b.AsSpan()).Fill(1.0f);
            tensors.Add((name, [(ulong)len], GgufType.F32, b));
        }

        GgufType wType = q4K ? GgufType.Q4_K : GgufType.F16;
        AddMat("token_embd.weight", dim, vocabSize, wType);
        AddOneNorm("output_norm.weight", dim);
        AddMat("output.weight", dim, vocabSize, wType);

        int qDim = nHeads * headDim;
        int kvDim = nKv * headDim;
        for (int l = 0; l < nLayers; l++)
        {
            string p = $"blk.{l}.";
            AddOneNorm(p + "attn_norm.weight", dim);
            bool isAttn = ((l + 1) % 4) == 0;
            if (!isAttn)
            {
                AddMat(p + "attn_qkv.weight", dim, gdnConvChannels, wType);
                AddMat(p + "attn_gate.weight", dim, ssmInnerSize, wType);
                AddF32(p + "ssm_alpha.weight", (ulong)dim, (ulong)nV);
                AddF32(p + "ssm_beta.weight", (ulong)dim, (ulong)nV);
                AddF32(p + "ssm_conv1d.weight", (ulong)ssmConvKernel, (ulong)gdnConvChannels);
                AddF32(p + "ssm_dt.bias", (ulong)nV);
                AddF32(p + "ssm_a", (ulong)nV);
                AddOneNorm(p + "ssm_norm.weight", ssmStateSize);
                AddMat(p + "ssm_out.weight", ssmInnerSize, dim, wType);
            }
            else
            {
                AddMat(p + "attn_q.weight", dim, 2 * qDim, wType);
                AddMat(p + "attn_k.weight", dim, kvDim, wType);
                AddMat(p + "attn_v.weight", dim, kvDim, wType);
                AddMat(p + "attn_output.weight", qDim, dim, wType);
                AddOneNorm(p + "attn_q_norm.weight", headDim);
                AddOneNorm(p + "attn_k_norm.weight", headDim);
            }
            AddOneNorm(p + "post_attention_norm.weight", dim);
            AddMat(p + "ffn_gate.weight", dim, ffnDim, wType);
            AddMat(p + "ffn_up.weight", dim, ffnDim, wType);
            AddMat(p + "ffn_down.weight", ffnDim, dim, wType);
        }

        WriteGguf(path, kv, tensors);
    }

    private static void WriteGguf(string path, List<(string Key, uint Type, object Value)> kv, List<(string Name, ulong[] Dims, GgufType Type, byte[] Bytes)> tensors)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs);
        bw.Write(0x46554747u); // "GGUF"
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)kv.Count);

        static void WriteStr(BinaryWriter w, string s)
        {
            byte[] b = System.Text.Encoding.UTF8.GetBytes(s);
            w.Write((ulong)b.Length);
            w.Write(b);
        }

        foreach (var (k, t, v) in kv)
        {
            WriteStr(bw, k);
            bw.Write(t);
            switch (t)
            {
                case 4u: bw.Write((uint)v); break;
                case 6u: bw.Write((float)v); break;
                case 8u: WriteStr(bw, (string)v); break;
                case 9u:
                    var (elemT, arrObj) = ((uint, object[]))v;
                    bw.Write(elemT);
                    bw.Write((ulong)arrObj.Length);
                    foreach (var item in arrObj) WriteStr(bw, (string)item);
                    break;
            }
        }

        ulong off = 0;
        foreach (var (name, dims, type, bytes) in tensors)
        {
            WriteStr(bw, name);
            bw.Write((uint)dims.Length);
            foreach (ulong d in dims) bw.Write(d);
            bw.Write((uint)type);
            bw.Write(off);
            off = (off + (ulong)bytes.Length + 31UL) & ~31UL;
        }

        long hdrEnd = fs.Position;
        long dataStart = (hdrEnd + 31L) & ~31L;
        while (fs.Position < dataStart) bw.Write((byte)0);

        foreach (var (_, _, _, bytes) in tensors)
        {
            bw.Write(bytes);
            long next = ((fs.Position - dataStart + 31L) & ~31L) + dataStart;
            while (fs.Position < next) bw.Write((byte)0);
        }
    }
}
