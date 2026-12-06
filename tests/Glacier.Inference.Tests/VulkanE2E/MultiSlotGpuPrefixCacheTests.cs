namespace Glacier.Inference.Tests.VulkanE2E;

using System;
using System.IO;
using System.Linq;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Tests.VulkanE2E.Fixtures;
using Xunit;
using Xunit.Abstractions;

[Trait("Hardware", "Gpu")]
public sealed class MultiSlotGpuPrefixCacheTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _tempDir;

    public MultiSlotGpuPrefixCacheTests(ITestOutputHelper output)
    {
        _out = output;
        _tempDir = Path.Combine(Path.GetTempPath(), $"glacier_prefix_gpu_{Guid.NewGuid():N}");
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempDir))
                Directory.Delete(_tempDir, recursive: true);
        }
        catch { }
    }

    private static IDisposable WithEnv(string key, string? value) => new EnvScope(key, value);

    private sealed class EnvScope : IDisposable
    {
        private readonly string _key;
        private readonly string? _prev;
        public EnvScope(string key, string? value)
        {
            _key = key;
            _prev = Environment.GetEnvironmentVariable(key);
            Environment.SetEnvironmentVariable(key, value);
        }
        public void Dispose() => Environment.SetEnvironmentVariable(_key, _prev);
    }

    [Fact]
    public void Qwen35Vulkan_PreRecordAndTreeWy_LogitParity_NativeDevices()
    {
        if (!VulkanContext.IsSupported) return;
        var nativeDevices = VulkanContext.EnumerateDevices()
            .FindAll(d => !d.Name.StartsWith("Microsoft Direct3D12", StringComparison.OrdinalIgnoreCase));
        if (nativeDevices.Count == 0) return;

        string path = Path.Combine(_tempDir, "qwen35_prerecord_parity.gguf");
        GpuMtpParityTests.BuildVulkanCompatibleQwen35NextNGguf(path);
        using var gguf = GgufFile.Open(path);
        using var weights = new ModelWeights(gguf);

        int[] prompt = Enumerable.Range(0, 48).Select(i => 3 + ((i * 7 + 1) % 50)).ToArray();
        int[] verifyDraft = { 5, 9, 12, 17 };

        foreach (var dev in nativeDevices)
        {
            using var _q8 = dev.Name.Contains("Radeon", StringComparison.OrdinalIgnoreCase)
                ? WithEnv("GLACIER_NO_VK_Q8_GEMM", "1")
                : null;

            float[] dynLogits = new float[weights.VocabSize];
            float[] preLogits = new float[weights.VocabSize];
            float[] serialRefLogits = new float[weights.VocabSize];
            float[] snapRestoredLogits = new float[weights.VocabSize];
            float[] treeWyRestoredLogits = new float[weights.VocabSize];

            using (WithEnv("GLACIER_NO_VK_PRERECORD", "1"))
            using (var mDyn = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: dev.Index))
            {
                mDyn.ForwardBatchDeviceOnly(prompt, 0, computeLogits: false);
                mDyn.Forward(11, prompt.Length, dynLogits, computeLogits: true);
            }

            using (WithEnv("GLACIER_NO_VK_PRERECORD", null))
            using (WithEnv("GLACIER_NO_VK_TREE_WY", "1"))
            using (var mPre = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: dev.Index))
            {
                mPre.ForwardBatchDeviceOnly(prompt, 0, computeLogits: false);
                mPre.Forward(11, prompt.Length, preLogits, computeLogits: true);

                // Also verify F16Snap Verify+Restore baseline
                mPre.ResetKvCache();
                mPre.ForwardBatchDeviceOnly(prompt, 0, computeLogits: false);
                var dummyOut = new int[verifyDraft.Length];
                mPre.VerifyBatch(verifyDraft, prompt.Length, dummyOut);
                mPre.RestoreVerificationSnapshot(1);
                mPre.Forward(21, prompt.Length + 2, snapRestoredLogits, computeLogits: true);
            }

            using (WithEnv("GLACIER_NO_VK_PRERECORD", null))
            using (WithEnv("GLACIER_VK_TREE_WY", "1"))
            using (var mTree = new Qwen35VulkanModel(weights, maxSeqLen: 128, deviceOrdinal: dev.Index))
            {
                mTree.ForwardBatchDeviceOnly(prompt, 0, computeLogits: false);
                mTree.Forward(verifyDraft[0], prompt.Length, serialRefLogits, computeLogits: false);
                mTree.Forward(verifyDraft[1], prompt.Length + 1, serialRefLogits, computeLogits: false);
                mTree.Forward(21, prompt.Length + 2, serialRefLogits, computeLogits: true);

                mTree.ResetKvCache();
                mTree.ForwardBatchDeviceOnly(prompt, 0, computeLogits: false);
                var dummyOut = new int[verifyDraft.Length];
                mTree.VerifyBatch(verifyDraft, prompt.Length, dummyOut);
                mTree.RestoreVerificationSnapshot(1);
                mTree.Forward(21, prompt.Length + 2, treeWyRestoredLogits, computeLogits: true);
            }

            float maxPreDiff = MaxAbsDiff(dynLogits, preLogits);
            float maxTreeVsSerial = MaxAbsDiff(serialRefLogits, treeWyRestoredLogits);
            float maxTreeDiff = MaxAbsDiff(snapRestoredLogits, treeWyRestoredLogits);
            _out.WriteLine($"VK[{dev.Index}] {dev.Name}: preRecordMaxDiff={maxPreDiff:E2}, treeWyVsSerialDiff={maxTreeVsSerial:E2}, treeWyVsF16SnapDiff={maxTreeDiff:E2}");
            Assert.True(maxPreDiff < 1e-5f, $"VK[{dev.Index}] pre-recorded CB parity diff={maxPreDiff}");
            Assert.True(maxTreeVsSerial < 2e-5f, $"VK[{dev.Index}] TreeWY vs serial FP32 restore parity diff={maxTreeVsSerial}");
            Assert.True(maxTreeDiff < 5e-4f, $"VK[{dev.Index}] TreeWY vs F16Snap restore parity diff={maxTreeDiff}");
            Assert.Equal(ArgMax(serialRefLogits), ArgMax(treeWyRestoredLogits));
        }
    }

    [Fact]
    public void Qwen35_VulkanAndCuda_MultiSlotPrefixSwitch_AndLruEviction_Parity()
    {
        string path = Path.Combine(_tempDir, "qwen35_prefix_slots.gguf");
        GpuMtpParityTests.BuildVulkanCompatibleQwen35NextNGguf(path);

        if (VulkanContext.IsSupported)
        {
            var nativeDevices = VulkanContext.EnumerateDevices()
                .FindAll(d => !d.Name.StartsWith("Microsoft Direct3D12", StringComparison.OrdinalIgnoreCase));
            foreach (var dev in nativeDevices)
            {
                using var _q8 = dev.Name.Contains("Radeon", StringComparison.OrdinalIgnoreCase)
                    ? WithEnv("GLACIER_NO_VK_Q8_GEMM", "1")
                    : null;
                using var session = new InferenceSession(path, maxSeqLen: 128, device: dev.Name, engine: InferenceEngineType.Vulkan, kvPrecision: KvCachePrecision.Fp16);
                AssertMultiSlotSwitchAndEviction(session, $"Vulkan[{dev.Index}]", vocabSize: 64);
            }
        }

        if (GpuContext.IsSupported)
        {
            using var session = new InferenceSession(path, maxSeqLen: 128, device: null, engine: InferenceEngineType.BareMetal, kvPrecision: KvCachePrecision.Fp16);
            AssertMultiSlotSwitchAndEviction(session, "CUDA[0]", vocabSize: 64);
        }

        if (Glacier.Inference.Gpu.D3D12.D3D12Context.IsSupported)
        {
            using var session = new InferenceSession(path, maxSeqLen: 128, device: null, engine: InferenceEngineType.DirectML, kvPrecision: KvCachePrecision.Fp16);
            AssertMultiSlotSwitchAndEviction(session, "D3D12[0]", vocabSize: 64);
        }
    }

    [Fact]
    public void Qwen2AndGemma4_VulkanAndCuda_MultiSlotPrefixSwitch_SideRequestPreservesSession()
    {
        // 1. Qwen2 (pure GQA KV): Vulkan native devices + CUDA + D3D12
        using (var qwen2 = VulkanE2ETestFixtures.SyntheticGgufHandle.CreateQwen2(
            dim: 256, ffnDim: 512, headCount: 4, headCountKv: 2, vocabSize: 100,
            embdType: GgufType.F16, weightType: GgufType.Q4_K))
        {
            if (VulkanContext.IsSupported)
            {
                var nativeDevices = VulkanContext.EnumerateDevices()
                    .FindAll(d => !d.Name.StartsWith("Microsoft Direct3D12", StringComparison.OrdinalIgnoreCase));
                foreach (var dev in nativeDevices)
                {
                    using var _q8 = dev.Name.Contains("Radeon", StringComparison.OrdinalIgnoreCase)
                        ? WithEnv("GLACIER_NO_VK_Q8_GEMM", "1")
                        : null;
                    using var session = new InferenceSession(qwen2.Path, maxSeqLen: 64, device: dev.Name, engine: InferenceEngineType.Vulkan, kvPrecision: KvCachePrecision.Fp16);
                    AssertSideRequestResume(session, $"Qwen2-VK[{dev.Index}]", prefixLen: 40, tailLen: 4, sideLen: 20, vocabSize: 100);
                }
            }

            if (GpuContext.IsSupported)
            {
                using var session = new InferenceSession(qwen2.Path, maxSeqLen: 64, device: null, engine: InferenceEngineType.BareMetal, kvPrecision: KvCachePrecision.Fp16);
                AssertSideRequestResume(session, "Qwen2-CUDA[0]", prefixLen: 40, tailLen: 4, sideLen: 20, vocabSize: 100);
            }

            if (Glacier.Inference.Gpu.D3D12.D3D12Context.IsSupported)
            {
                using var session = new InferenceSession(qwen2.Path, maxSeqLen: 64, device: null, engine: InferenceEngineType.DirectML, kvPrecision: KvCachePrecision.Fp16);
                AssertSideRequestResume(session, "Qwen2-D3D12[0]", prefixLen: 40, tailLen: 4, sideLen: 20, vocabSize: 100);
            }
        }

        // 2. Gemma4 (pure KV + softcapping/SWA): Vulkan native devices
        if (VulkanContext.IsSupported)
        {
            string gemmaPath = Path.Combine(_tempDir, "gemma4_prefix.gguf");
            GpuMtpParityTests.BuildVulkanCompatibleGemma4Gguf(
                gemmaPath, dim: 256, ffnDim: 512, vocabSize: 64, nHeads: 4, nHeadsKv: 2, headDim: 64, softcap: 30.0f);
            var nativeDevices = VulkanContext.EnumerateDevices()
                .FindAll(d => !d.Name.StartsWith("Microsoft Direct3D12", StringComparison.OrdinalIgnoreCase));
            foreach (var dev in nativeDevices)
            {
                using var _q8 = dev.Name.Contains("Radeon", StringComparison.OrdinalIgnoreCase)
                    ? WithEnv("GLACIER_NO_VK_Q8_GEMM", "1")
                    : null;
                using var session = new InferenceSession(gemmaPath, maxSeqLen: 128, device: dev.Name, engine: InferenceEngineType.Vulkan, kvPrecision: KvCachePrecision.Fp32);
                AssertSideRequestResume(session, $"Gemma4-VK[{dev.Index}]", prefixLen: 48, tailLen: 4, sideLen: 20, vocabSize: 64);
            }
        }
    }

    private void AssertSideRequestResume(InferenceSession session, string label, int prefixLen, int tailLen, int sideLen, int vocabSize)
    {
        int[] prefixA = Enumerable.Range(0, prefixLen).Select(i => 2 + ((i * 5 + 3) % (vocabSize - 4))).ToArray();
        int[] tail = Enumerable.Range(0, tailLen).Select(i => 4 + ((i * 11 + 1) % (vocabSize - 6))).ToArray();
        int[] fullA = [.. prefixA, .. tail];
        int[] sideB = Enumerable.Range(0, sideLen).Select(i => 3 + ((i * 13 + 7) % (vocabSize - 5))).ToArray();

        // Cold uninterrupted reference for fullA (single batch)
        session.ResetKvCache();
        session.ClearPrefixCache();
        session.Prefill(fullA);
        Assert.Equal(0, session.LastPrefillCachedTokens);
        float[] coldRefLogits = new float[vocabSize];
        session.CopyCurrentLogits(coldRefLogits);

        // Split uninterrupted reference: prefillA -> prefill(fullA) directly (no side request)
        session.ResetKvCache();
        session.ClearPrefixCache();
        session.Prefill(prefixA);
        session.Prefill(fullA);
        Assert.Equal(prefixA.Length, session.LastPrefillCachedTokens);
        float[] splitRefLogits = new float[vocabSize];
        session.CopyCurrentLogits(splitRefLogits);

        // Save Session A prefix, interrupt with unrelated Side-Request B, then resume A
        session.ResetKvCache();
        session.ClearPrefixCache();
        session.Prefill(prefixA);
        session.Prefill(sideB);
        session.Prefill(fullA);
        Assert.Equal(prefixA.Length, session.LastPrefillCachedTokens);

        float[] resumedLogits = new float[vocabSize];
        session.CopyCurrentLogits(resumedLogits);
        float splitDiff = MaxAbsDiff(splitRefLogits, resumedLogits);
        float coldDiff = MaxAbsDiff(coldRefLogits, resumedLogits);
        _out.WriteLine($"{label}: cachedTokens={session.LastPrefillCachedTokens}, splitRestoreMaxDiff={splitDiff:E2}, vsColdMaxDiff={coldDiff:E2}");
        Assert.True(splitDiff < 1e-5f, $"{label} D2D slot restore diverged vs uninterrupted split: maxDiff={splitDiff}");
        Assert.True(coldDiff < 5e-3f, $"{label} resumed logits diverged vs cold: maxDiff={coldDiff}");
        Assert.Equal(ArgMax(coldRefLogits), ArgMax(resumedLogits));
    }

    private void AssertMultiSlotSwitchAndEviction(InferenceSession session, string label, int vocabSize)
    {
        AssertSideRequestResume(session, label, prefixLen: 48, tailLen: 4, sideLen: 24, vocabSize);

        // Exercise > 4 distinct slots (LRU eviction)
        int[][] prefixes = Enumerable.Range(0, 5)
            .Select(s => Enumerable.Range(0, 40).Select(i => 2 + ((i * 3 + s * 11 + 5) % (vocabSize - 4))).ToArray())
            .ToArray();
        int[] tail = { 7, 13, 19 };

        // Cold references computed first for all 5 [prefix + tail] prompts
        float[][] refLogits = new float[5][];
        for (int s = 0; s < 5; s++)
        {
            session.ResetKvCache();
            session.ClearPrefixCache();
            session.Prefill(prefixes[s]);
            session.Prefill([.. prefixes[s], .. tail]);
            Assert.Equal(prefixes[s].Length, session.LastPrefillCachedTokens);
            refLogits[s] = new float[vocabSize];
            session.CopyCurrentLogits(refLogits[s]);
        }

        // Now populate 5 distinct prefix checkpoints (4 GPU slots -> slot for prefixes[0] evicted by prefixes[4])
        session.ResetKvCache();
        session.ClearPrefixCache();
        for (int s = 0; s < 5; s++)
        {
            session.Prefill(prefixes[s]);
        }

        // Check surviving slots: resuming prefixes[1] hits (40 tokens) and saves full1 (evicts prefixes[2]),
        // then resuming prefixes[3] hits (40 tokens) and saves full3 (evicts prefixes[4]).
        foreach (int s in new[] { 1, 3 })
        {
            session.Prefill([.. prefixes[s], .. tail]);
            Assert.Equal(prefixes[s].Length, session.LastPrefillCachedTokens);
            float[] logits = new float[vocabSize];
            session.CopyCurrentLogits(logits);
            float d = MaxAbsDiff(refLogits[s], logits);
            Assert.True(d < 1e-5f, $"{label} LRU surviving slot {s} logit mismatch={d}");
        }

        // Prefix 0 was evicted when prefix 4 was saved, so resuming it falls back cleanly to cold prefill
        session.Prefill([.. prefixes[0], .. tail]);
        Assert.Equal(0, session.LastPrefillCachedTokens);
        float[] logits0 = new float[vocabSize];
        session.CopyCurrentLogits(logits0);
        Assert.True(MaxAbsDiff(refLogits[0], logits0) < 5e-3f, $"{label} evicted slot 0 cold recompute mismatch");
        Assert.Equal(ArgMax(refLogits[0]), ArgMax(logits0));
    }

    private static int ArgMax(float[] a)
    {
        int best = 0;
        for (int i = 1; i < a.Length; i++)
            if (a[i] > a[best]) best = i;
        return best;
    }

    private static float MaxAbsDiff(float[] a, float[] b)
    {
        float max = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (d > max) max = d;
        }
        return max;
    }
}
