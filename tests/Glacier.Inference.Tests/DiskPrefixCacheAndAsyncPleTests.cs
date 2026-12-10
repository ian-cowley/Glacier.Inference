namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Cli;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Xunit;

public sealed unsafe class DiskPrefixCacheAndAsyncPleTests : IDisposable
{
    private readonly string _tempDir;

    public DiskPrefixCacheAndAsyncPleTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), "GlacierDiskCachePle_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempDir))
                Directory.Delete(_tempDir, recursive: true);
        }
        catch
        {
        }
    }

    private static byte[] MakeTestCompat(string model = "qwen3.8-35b-a3b", KvCachePrecision kv = KvCachePrecision.Fp16, int ctx = 16384)
        => DiskPrefixCacheStore.ComputeCompatHashFromDescriptor(model, "qwen4exp", "Q4_K_M", kv, ctx, "Vulkan");

    private static byte[] MakeDeterministicBytes(int length, int seed)
    {
        byte[] data = new byte[length];
        var rng = new Random(seed);
        rng.NextBytes(data);
        return data;
    }

    [Fact]
    public void DiskPrefixCacheStore_SaveLoadRoundTrip_PreservesHeaderTokensAndAllBlobs()
    {
        string cacheDir = Path.Combine(_tempDir, "roundtrip");
        byte[] compat = MakeTestCompat();

        int[] tokens = [101, 202, 303, 404, 505, 606, 707, 808];
        byte[] kvBlob = MakeDeterministicBytes(2048, 11);
        byte[] gdnBlob = MakeDeterministicBytes(512, 22);
        byte[] pleBlob = MakeDeterministicBytes(256, 33);
        byte[] qsaBlob = MakeDeterministicBytes(128, 44);
        byte[] recBlob = MakeDeterministicBytes(64, 55);

        // Plant an orphan .tmp file to verify startup cleanup.
        Directory.CreateDirectory(Path.Combine(cacheDir, "tmp"));
        string orphanTmp = Path.Combine(cacheDir, "tmp", "orphan_crash.tmp");
        File.WriteAllBytes(orphanTmp, [1, 2, 3, 4]);

        var store1 = new DiskPrefixCacheStore(cacheDir, maxBytes: 16L * 1024 * 1024, compat, maxSeqLen: 16384);
        Assert.False(File.Exists(orphanTmp));
        Assert.Equal(0, store1.EntryCount);

        bool saved = store1.TrySave(
            tokens,
            DiskPrefixCacheStore.DiskCheckpointFlags.Boundary | DiskPrefixCacheStore.DiskCheckpointFlags.Fp16Kv,
            kvBlob,
            gdnBlob,
            pleBlob,
            qsaBlob,
            recBlob,
            hitCount: 3);
        Assert.True(saved);
        Assert.Equal(1, store1.EntryCount);
        Assert.True(store1.UsedBytes > 0);
        Assert.True(store1.ContainsExact(tokens));

        // Simulate process restart with a fresh DiskPrefixCacheStore instance.
        var store2 = new DiskPrefixCacheStore(cacheDir, maxBytes: 16L * 1024 * 1024, compat, maxSeqLen: 16384);
        Assert.Equal(1, store2.EntryCount);
        Assert.Equal(store1.UsedBytes, store2.UsedBytes);

        int[] prompt = [101, 202, 303, 404, 505, 606, 707, 808, 909];
        bool loaded = store2.TryLoadLongestMatch(prompt, maxReuseAllowed: prompt.Length - 1, out var payload);
        Assert.True(loaded);
        Assert.Equal(tokens, payload.Tokens);
        Assert.Equal(kvBlob, payload.KvBlob);
        Assert.Equal(gdnBlob, payload.GdnBlob);
        Assert.Equal(pleBlob, payload.PleBlob);
        Assert.Equal(qsaBlob, payload.QsaBlob);
        Assert.Equal(recBlob, payload.RecurrentBlob);
        Assert.True((payload.Header.Flags & DiskPrefixCacheStore.DiskCheckpointFlags.Boundary) != 0);
        Assert.True((payload.Header.Flags & DiskPrefixCacheStore.DiskCheckpointFlags.Fp16Kv) != 0);
        Assert.Equal(3u, payload.Header.HitCount);
    }

    [Fact]
    public void DiskPrefixCacheStore_Sha256CompatMismatch_RejectsIndexAndDirectRead()
    {
        string cacheDir = Path.Combine(_tempDir, "compat_mismatch");
        byte[] compatA = MakeTestCompat(model: "model-a", kv: KvCachePrecision.Fp16, ctx: 16384);
        byte[] compatDiffModel = MakeTestCompat(model: "model-b", kv: KvCachePrecision.Fp16, ctx: 16384);
        byte[] compatDiffKv = MakeTestCompat(model: "model-a", kv: KvCachePrecision.Q8_0, ctx: 16384);
        byte[] compatDiffCtx = MakeTestCompat(model: "model-a", kv: KvCachePrecision.Fp16, ctx: 32768);
        byte[] compatDiffArch = DiskPrefixCacheStore.ComputeCompatHashFromDescriptor("model-a", "llama", "Q4_K_M", KvCachePrecision.Fp16, 16384, "Vulkan");
        byte[] compatDiffQuant = DiskPrefixCacheStore.ComputeCompatHashFromDescriptor("model-a", "qwen4exp", "Q8_0", KvCachePrecision.Fp16, 16384, "Vulkan");

        Assert.NotEqual(compatA, compatDiffModel);
        Assert.NotEqual(compatA, compatDiffKv);
        Assert.NotEqual(compatA, compatDiffCtx);
        Assert.NotEqual(compatA, compatDiffArch);
        Assert.NotEqual(compatA, compatDiffQuant);

        var storeA = new DiskPrefixCacheStore(cacheDir, maxBytes: 1024 * 1024, compatA, maxSeqLen: 32768);
        int[] tokens = [1, 2, 3, 4, 5];
        Assert.True(storeA.TrySave(tokens, DiskPrefixCacheStore.DiskCheckpointFlags.None, [9, 8, 7], [], [], [], []));
        Assert.Equal(1, storeA.EntryCount);

        foreach (byte[] wrongCompat in new[] { compatDiffModel, compatDiffKv, compatDiffCtx, compatDiffArch, compatDiffQuant })
        {
            var wrongStore = new DiskPrefixCacheStore(cacheDir, maxBytes: 1024 * 1024, wrongCompat, maxSeqLen: 32768);
            Assert.Equal(0, wrongStore.EntryCount);
            Assert.False(wrongStore.TryLoadLongestMatch(new[] { 1, 2, 3, 4, 5, 6 }, 5, out _));
        }

        string ckptPath = Directory.EnumerateFiles(Path.Combine(cacheDir, "v1"), "*.ckpt").Single();
        bool ok = DiskPrefixCacheStore.TryReadFullVerified(ckptPath, compatDiffKv, out _, out _, out string? err);
        Assert.False(ok);
        Assert.Contains("compat_hash", err, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void DiskPrefixCacheStore_Crc64BitFlipCorruption_RejectsAndFallsBackToShorterPrefix()
    {
        string cacheDir = Path.Combine(_tempDir, "crc_corrupt");
        byte[] compat = MakeTestCompat();
        var store = new DiskPrefixCacheStore(cacheDir, maxBytes: 1024 * 1024, compat, maxSeqLen: 4096);

        int[] shortTokens = [10, 20, 30, 40];
        int[] longTokens = [10, 20, 30, 40, 50, 60, 70, 80];
        byte[] shortBlob = MakeDeterministicBytes(128, 1);
        byte[] longBlob = MakeDeterministicBytes(256, 2);

        Assert.True(store.TrySave(shortTokens, DiskPrefixCacheStore.DiskCheckpointFlags.None, shortBlob, [], [], [], []));
        Assert.True(store.TrySave(longTokens, DiskPrefixCacheStore.DiskCheckpointFlags.None, longBlob, [], [], [], []));
        Assert.Equal(2, store.EntryCount);

        // Identify the long checkpoint file and flip 1 bit inside its payload.
        string? longFile = null;
        foreach (string path in Directory.EnumerateFiles(Path.Combine(cacheDir, "v1"), "*.ckpt"))
        {
            Assert.True(DiskPrefixCacheStore.TryReadFullVerified(path, compat, out _, out var p, out _));
            if (p.Tokens.Length == longTokens.Length)
            {
                longFile = path;
                break;
            }
        }
        Assert.NotNull(longFile);

        byte[] raw = File.ReadAllBytes(longFile!);
        int payloadOffset = (int)DiskPrefixCacheStore.HeaderBytes + longTokens.Length * 4 + 17;
        raw[payloadOffset] ^= 0x01; // Flip single bit in KV payload
        File.WriteAllBytes(longFile!, raw);

        bool directOk = DiskPrefixCacheStore.TryReadFullVerified(longFile!, compat, out _, out _, out string? err);
        Assert.False(directOk);
        Assert.Contains("CRC64", err, StringComparison.OrdinalIgnoreCase);

        // Also verify trailer bit flip fails CRC64.
        raw[payloadOffset] ^= 0x01; // restore payload bit
        raw[^1] ^= 0x80; // flip bit in CRC64 trailer
        File.WriteAllBytes(longFile!, raw);
        Assert.False(DiskPrefixCacheStore.TryReadFullVerified(longFile!, compat, out _, out _, out string? trailerErr));
        Assert.Contains("CRC64", trailerErr, StringComparison.OrdinalIgnoreCase);

        // TryLoadLongestMatch should purge the corrupt long file and fall back cleanly to shortTokens.
        int[] query = [10, 20, 30, 40, 50, 60, 70, 80, 90];
        bool fallbackLoaded = store.TryLoadLongestMatch(query, query.Length - 1, out var loaded);
        Assert.True(fallbackLoaded);
        Assert.Equal(shortTokens, loaded.Tokens);
        Assert.Equal(shortBlob, loaded.KvBlob);
        Assert.Equal(1, store.EntryCount);
        Assert.False(File.Exists(longFile!));
    }

    [Fact]
    public void DiskPrefixCacheStore_LruByteBudgetEviction_EvictsLeastRecentlyUsedAndReloadEnforcesCap()
    {
        string cacheDir = Path.Combine(_tempDir, "lru_evict");
        byte[] compat = MakeTestCompat();

        int[] tokA = [1, 2, 3, 4];
        int[] tokB = [1, 2, 3, 5];
        int[] tokC = [1, 2, 3, 6];
        byte[] blob = MakeDeterministicBytes(100, 99);

        // Exact size of 1 entry = 128 header + 4*4 tokens + 100 payload + 8 CRC = 252 bytes.
        long singleEntryBytes = DiskPrefixCacheStore.HeaderBytes + 16 + 100 + DiskPrefixCacheStore.TrailerBytes;
        long budgetForTwo = singleEntryBytes * 2 + 16;

        var store = new DiskPrefixCacheStore(cacheDir, maxBytes: budgetForTwo, compat, maxSeqLen: 1024);
        Assert.True(store.TrySave(tokA, DiskPrefixCacheStore.DiskCheckpointFlags.None, blob, [], [], [], []));
        Assert.True(store.TrySave(tokB, DiskPrefixCacheStore.DiskCheckpointFlags.None, blob, [], [], [], []));
        Assert.Equal(2, store.EntryCount);

        // Hit A so B becomes the LRU entry.
        Assert.True(store.TryLoadLongestMatch(new[] { 1, 2, 3, 4, 99 }, 4, out var hitA));
        Assert.Equal(tokA, hitA.Tokens);

        // Saving C must evict B while keeping A and C within byte budget.
        Assert.True(store.TrySave(tokC, DiskPrefixCacheStore.DiskCheckpointFlags.None, blob, [], [], [], []));
        Assert.Equal(2, store.EntryCount);
        Assert.True(store.UsedBytes <= budgetForTwo);
        Assert.True(store.ContainsExact(tokA));
        Assert.False(store.ContainsExact(tokB));
        Assert.True(store.ContainsExact(tokC));
        Assert.Equal(2, Directory.EnumerateFiles(Path.Combine(cacheDir, "v1"), "*.ckpt").Count());

        // Oversized single entry exceeding total budget is rejected without destroying existing entries.
        byte[] oversized = MakeDeterministicBytes((int)budgetForTwo + 64, 77);
        Assert.False(store.TrySave([9, 9, 9, 9], DiskPrefixCacheStore.DiskCheckpointFlags.None, oversized, [], [], [], []));
        Assert.Equal(2, store.EntryCount);

        // Reopening with smaller budget (1 entry) must immediately evict down to cap.
        var smallerStore = new DiskPrefixCacheStore(cacheDir, maxBytes: singleEntryBytes, compat, maxSeqLen: 1024);
        Assert.Equal(1, smallerStore.EntryCount);
        Assert.True(smallerStore.UsedBytes <= singleEntryBytes);
    }

    private sealed class MockDiskCapableGpuPrefixCache : IGpuPrefixCacheCapable
    {
        private sealed class SlotData
        {
            public int TokenCount;
            public byte[] Kv = Array.Empty<byte>();
            public byte[] Gdn = Array.Empty<byte>();
            public byte[] Ple = Array.Empty<byte>();
            public byte[] Qsa = Array.Empty<byte>();
        }

        private readonly Dictionary<int, SlotData> _slots = new();

        public MockDiskCapableGpuPrefixCache(int maxSlots = 2)
        {
            MaxGpuPrefixSlots = maxSlots;
        }

        public int MaxGpuPrefixSlots { get; }
        public bool SupportsDiskPrefixSnapshot => true;

        public byte[] LiveKv { get; set; } = Array.Empty<byte>();
        public byte[] LiveGdn { get; set; } = Array.Empty<byte>();
        public byte[] LivePle { get; set; } = Array.Empty<byte>();
        public byte[] LiveQsa { get; set; } = Array.Empty<byte>();
        public int ExportCalls { get; private set; }
        public int ImportCalls { get; private set; }
        public int RestoreCalls { get; private set; }

        public bool TrySaveGpuPrefixSlot(int slotId, int tokenCount)
        {
            if (slotId < 0 || slotId >= MaxGpuPrefixSlots || tokenCount <= 0) return false;
            _slots[slotId] = new SlotData
            {
                TokenCount = tokenCount,
                Kv = (byte[])LiveKv.Clone(),
                Gdn = (byte[])LiveGdn.Clone(),
                Ple = (byte[])LivePle.Clone(),
                Qsa = (byte[])LiveQsa.Clone(),
            };
            return true;
        }

        public bool TryRestoreGpuPrefixSlot(int slotId, int tokenCount)
        {
            if (!_slots.TryGetValue(slotId, out var slot) || tokenCount <= 0 || tokenCount > slot.TokenCount)
                return false;
            RestoreCalls++;
            LiveKv = (byte[])slot.Kv.Clone();
            LiveGdn = (byte[])slot.Gdn.Clone();
            LivePle = (byte[])slot.Ple.Clone();
            LiveQsa = (byte[])slot.Qsa.Clone();
            return true;
        }

        public void ReleaseGpuPrefixSlot(int slotId) => _slots.Remove(slotId);

        public bool TryExportGpuPrefixSlot(int slotId, out GpuPrefixSlotSnapshot snapshot)
        {
            ExportCalls++;
            if (!_slots.TryGetValue(slotId, out var slot))
            {
                snapshot = default;
                return false;
            }
            snapshot = new GpuPrefixSlotSnapshot
            {
                TokenCount = slot.TokenCount,
                IsFp16Kv = true,
                KvBlob = (byte[])slot.Kv.Clone(),
                GdnBlob = (byte[])slot.Gdn.Clone(),
                PleBlob = (byte[])slot.Ple.Clone(),
                QsaBlob = (byte[])slot.Qsa.Clone(),
            };
            return true;
        }

        public bool TryImportGpuPrefixSlot(int slotId, in GpuPrefixSlotSnapshot snapshot)
        {
            ImportCalls++;
            if (slotId < 0 || slotId >= MaxGpuPrefixSlots || snapshot.TokenCount <= 0)
                return false;
            _slots[slotId] = new SlotData
            {
                TokenCount = snapshot.TokenCount,
                Kv = (byte[])snapshot.KvBlob.Clone(),
                Gdn = (byte[])snapshot.GdnBlob.Clone(),
                Ple = (byte[])snapshot.PleBlob.Clone(),
                Qsa = (byte[])snapshot.QsaBlob.Clone(),
            };
            return true;
        }
    }

    [Fact]
    public void PromptPrefixCache_CrossRestartRestore_RestoresGpuSlotKvGdnPleQsaAndPrefersLongerTier()
    {
        string cacheDir = Path.Combine(_tempDir, "cross_restart");
        byte[] compat = MakeTestCompat();

        int[] sysTokens = [10, 20, 30, 40, 50];
        byte[] kvSnap = MakeDeterministicBytes(1024, 101);
        byte[] gdnSnap = MakeDeterministicBytes(512, 202);
        byte[] pleSnap = MakeDeterministicBytes(256, 303);
        byte[] qsaSnap = MakeDeterministicBytes(192, 404);

        // Session 1: Populate GPU slot and persist to disk.
        var disk1 = new DiskPrefixCacheStore(cacheDir, maxBytes: 16L * 1024 * 1024, compat, maxSeqLen: 4096);
        var gpu1 = new MockDiskCapableGpuPrefixCache(maxSlots: 2)
        {
            LiveKv = kvSnap,
            LiveGdn = gdnSnap,
            LivePle = pleSnap,
            LiveQsa = qsaSnap,
        };
        var cache1 = new PromptPrefixCache();
        cache1.AttachGpuPrefixCache(gpu1);
        cache1.AttachDiskStore(disk1);
        cache1.RecordLiveTokens(0, sysTokens);
        Assert.True(cache1.SaveGpuCheckpoint(gpu1, sysTokens.Length));
        Assert.Equal(1, gpu1.ExportCalls);
        Assert.Equal(1, disk1.EntryCount);

        // Session 2: Fresh process (empty RAM, empty GPU slots, zeroed live GPU buffers).
        var disk2 = new DiskPrefixCacheStore(cacheDir, maxBytes: 16L * 1024 * 1024, compat, maxSeqLen: 4096);
        var gpu2 = new MockDiskCapableGpuPrefixCache(maxSlots: 2);
        var cache2 = new PromptPrefixCache();
        cache2.AttachGpuPrefixCache(gpu2);
        cache2.AttachDiskStore(disk2);

        int[] query = [10, 20, 30, 40, 50, 60, 70];
        int reuseLen = cache2.ComputeReusePlan(query, stateSnapshotBytes: 512, out var ckpt, out bool restoreGpuSlot);
        Assert.Equal(sysTokens.Length, reuseLen);
        Assert.True(restoreGpuSlot);
        Assert.NotNull(ckpt);
        Assert.True(ckpt!.GpuSlotId >= 0);
        Assert.Equal(1, gpu2.ImportCalls);

        Assert.True(gpu2.TryRestoreGpuPrefixSlot(ckpt.GpuSlotId, reuseLen));
        Assert.Equal(kvSnap, gpu2.LiveKv);
        Assert.Equal(gdnSnap, gpu2.LiveGdn);
        Assert.Equal(pleSnap, gpu2.LivePle);
        Assert.Equal(qsaSnap, gpu2.LiveQsa);

        // Subsequent query in Session 2 should hit the now-promoted GPU slot without re-importing from disk.
        int reuseLen2 = cache2.ComputeReusePlan(query, stateSnapshotBytes: 512, out _, out bool restoreGpuSlot2);
        Assert.Equal(sysTokens.Length, reuseLen2);
        Assert.True(restoreGpuSlot2);
        Assert.Equal(1, gpu2.ImportCalls);
    }

    [Fact]
    public void PromptPrefixCache_ShorterGpuSlotAndLongerDiskCheckpoint_PromotesLongerDiskMatch()
    {
        string cacheDir = Path.Combine(_tempDir, "shorter_gpu_longer_disk");
        byte[] compat = MakeTestCompat();

        int[] shortPrefix = [10, 20, 30, 40];
        int[] longPrefix = [10, 20, 30, 40, 50, 60, 70, 80];
        int[] otherPrefix = [91, 92, 93, 94];

        byte[] shortKv = MakeDeterministicBytes(256, 11);
        byte[] longKv = MakeDeterministicBytes(512, 22);
        byte[] longGdn = MakeDeterministicBytes(128, 33);
        byte[] longPle = MakeDeterministicBytes(64, 44);
        byte[] longQsa = MakeDeterministicBytes(32, 55);

        // With 1 GPU slot, saving longPrefix then shortPrefix evicts longPrefix from GPU slot while keeping it on disk.
        var disk = new DiskPrefixCacheStore(cacheDir, maxBytes: 16L * 1024 * 1024, compat, maxSeqLen: 4096);
        var gpu = new MockDiskCapableGpuPrefixCache(maxSlots: 1);
        var cache = new PromptPrefixCache();
        cache.AttachGpuPrefixCache(gpu);
        cache.AttachDiskStore(disk);

        gpu.LiveKv = longKv;
        gpu.LiveGdn = longGdn;
        gpu.LivePle = longPle;
        gpu.LiveQsa = longQsa;
        cache.RecordLiveTokens(0, longPrefix);
        Assert.True(cache.SaveGpuCheckpoint(gpu, longPrefix.Length));

        // Rotate GPU slot with shortPrefix (so GPU slot now holds shortPrefix, live tokens hold otherPrefix).
        gpu.LiveKv = shortKv;
        cache.RecordLiveTokens(0, shortPrefix);
        Assert.True(cache.SaveGpuCheckpoint(gpu, shortPrefix.Length));
        cache.RecordLiveTokens(0, otherPrefix); // live tokens don't match either prefix

        // Query matching longPrefix: must NOT stop early at shorter GPU slot [10,20,30,40]; must promote 8-token disk match!
        int[] query = [10, 20, 30, 40, 50, 60, 70, 80, 90];
        int reuseLen = cache.ComputeReusePlan(query, stateSnapshotBytes: 128, out var ckpt, out bool restoreGpuSlot);
        Assert.Equal(longPrefix.Length, reuseLen);
        Assert.True(restoreGpuSlot);
        Assert.NotNull(ckpt);
        Assert.True(ckpt!.GpuSlotId >= 0);
        Assert.Equal(1, gpu.ImportCalls);

        Assert.True(gpu.TryRestoreGpuPrefixSlot(ckpt.GpuSlotId, reuseLen));
        Assert.Equal(longKv, gpu.LiveKv);
        Assert.Equal(longGdn, gpu.LiveGdn);
        Assert.Equal(longPle, gpu.LivePle);
        Assert.Equal(longQsa, gpu.LiveQsa);
    }

    [Fact]
    public async Task CliServeOptions_RejectInvalidCacheDiskFlags()
    {
        string dummyGguf = Path.Combine(_tempDir, "dummy.gguf");
        File.WriteAllBytes(dummyGguf, [0]);

        int c1 = await Program.Main(["serve", dummyGguf, "--cache-disk"]);
        int c2 = await Program.Main(["serve", dummyGguf, "--cache-disk="]);
        int c3 = await Program.Main(["serve", dummyGguf, "--cache-disk-gb", "bogus"]);
        int c4 = await Program.Main(["serve", dummyGguf, "--cache-disk-gb=-1"]);

        Assert.NotEqual(0, c1);
        Assert.NotEqual(0, c2);
        Assert.NotEqual(0, c3);
        Assert.NotEqual(0, c4);
    }

    [Theory]
    [InlineData(PleIoMode.MemoryMapped)]
    [InlineData(PleIoMode.DirectIo)]
    public void AsyncPleChunkPrefetcher_MultiChunkAndRollback_BitExactParityVsSynchronous(PleIoMode ioMode)
    {
        const int headDim = 32;
        const int rowCount = 400;
        const int padding = 513; // Unaligned offset to exercise page-straddled DirectIo reads
        const int hcCount = 2;
        const int dim = 8;
        const int hcDim = hcCount * dim;

        string plePath = Path.Combine(_tempDir, $"ple_async_{ioMode}.bin");
        DirectIoNgramTable.CreateSyntheticFile(
            plePath,
            rowCount,
            headDim,
            PleRowFormat.Fp8E4M3,
            (r, c) => MathF.Cos((r * 0.17f) - (c * 0.11f)) * 0.7f,
            padding);

        var hashCfg = new PleHashConfig
        {
            NgramSize = 3,
            HeadsPerNgram = 2,
            HeadDim = headDim,
            ConvKernel = 4,
            EosTokenId = 250,
            Multipliers = [13UL, 29UL, 47UL],
            HeadVocabSizes = [89L, 97L, 103L, 111L],
            HeadOffsets = [0L, 89L, 186L, 289L]
        };

        // 100 tokens across chunks [32, 32, 24, 12] including EOS boundary cut tokens (250).
        int[] prompt = new int[100];
        var rng = new Random(1337);
        for (int i = 0; i < prompt.Length; i++)
        {
            prompt[i] = (i == 19 || i == 63) ? hashCfg.EosTokenId : rng.Next(1, 5000);
        }
        int[] chunkSizes = [32, 32, 24, 12];

        int embDim = hashCfg.EmbeddingDim;
        var keyW = new float[hcDim * embDim];
        var valW = new float[dim * embDim];
        var norm = Enumerable.Repeat(1.0f, hcDim).ToArray();
        var convW = Enumerable.Repeat(0.25f, hcDim * 4).ToArray();
        for (int i = 0; i < keyW.Length; i++) keyW[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int i = 0; i < valW.Length; i++) valW[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

        using var tableSync = new DirectIoNgramTable(plePath, padding, rowCount, headDim, PleRowFormat.Fp8E4M3, ioMode, rowCacheCapacity: 64, hashCfg);
        using var tableAsync = new DirectIoNgramTable(plePath, padding, rowCount, headDim, PleRowFormat.Fp8E4M3, ioMode, rowCacheCapacity: 64, hashCfg);
        using var pleSync = new PleLayerProcessor(pleLayerCount: 1, hcCount, dim, hashCfg, 1e-6f);
        using var pleAsync = new PleLayerProcessor(pleLayerCount: 1, hcCount, dim, hashCfg, 1e-6f);
        using var prefetcherSync = new PleChunkPrefetcher(maxBatch: 32, embDim, asyncEnabledOverride: false);
        using var prefetcherAsync = new PleChunkPrefetcher(maxBatch: 32, embDim, asyncEnabledOverride: true);

        Assert.False(prefetcherSync.AsyncEnabled);
        Assert.True(prefetcherAsync.AsyncEnabled);

        float[] rSync = Enumerable.Repeat(0.5f, hcDim).ToArray();
        float[] rAsync = Enumerable.Repeat(0.5f, hcDim).ToArray();
        byte[] rollbackSnap = new byte[pleAsync.StateSnapshotBytes];
        float[] rollbackR = new float[hcDim];
        bool capturedMidRollback = false;

        fixed (float* pKey = keyW, pVal = valW, pNorm = norm, pConv = convW, pRSync = rSync, pRAsync = rAsync)
        {
            var pw = new PleLayerWeights
            {
                PleKeyType = GgufType.F32,
                PleKeyWeight = (byte*)pKey,
                PleValueType = GgufType.F32,
                PleValueWeight = (byte*)pVal,
                PleNormKey = pNorm,
                PleNormQuery = pNorm,
                PleNormConv = pNorm,
                PleConv1dWeight = pConv,
            };

            int offset = 0;
            for (int c = 0; c < chunkSizes.Length; c++)
            {
                int b = chunkSizes[c];
                ReadOnlySpan<int> chunk = prompt.AsSpan(offset, b);
                ReadOnlySpan<int> nextChunk = (c + 1 < chunkSizes.Length)
                    ? prompt.AsSpan(offset + b, chunkSizes[c + 1])
                    : ReadOnlySpan<int>.Empty;

                prefetcherSync.PrepareChunk(tableSync, pleSync.PreviousTokens, chunk, ReadOnlySpan<int>.Empty);
                prefetcherAsync.PrepareChunk(tableAsync, pleAsync.PreviousTokens, chunk, nextChunk);

                // While async prefetch runs in background for nextChunk, execute current chunk's PLE layers.
                for (int t = 0; t < b; t++)
                {
                    pleSync.ExecuteToken(0, pRSync, prefetcherSync.ActiveBuffer + (long)t * embDim, in pw);
                    pleAsync.ExecuteToken(0, pRAsync, prefetcherAsync.ActiveBuffer + (long)t * embDim, in pw);

                    var syncEmb = new ReadOnlySpan<float>(prefetcherSync.ActiveBuffer + (long)t * embDim, embDim);
                    var asyncEmb = new ReadOnlySpan<float>(prefetcherAsync.ActiveBuffer + (long)t * embDim, embDim);
                    Assert.True(syncEmb.SequenceEqual(asyncEmb), $"Embedding mismatch at chunk {c} token {t}");

                    pleSync.PushToken(chunk[t]);
                    pleAsync.PushToken(chunk[t]);
                }

                if (c == 0)
                {
                    // Save snapshot after chunk 0 (while chunk 1 is already prefetching in background!).
                    pleAsync.SaveState(rollbackSnap);
                    rAsync.AsSpan().CopyTo(rollbackR);
                    capturedMidRollback = true;
                }

                offset += b;
            }

            Assert.Equal(chunkSizes.Length - 1, prefetcherAsync.PrefetchHits);
            Assert.Equal(1, prefetcherAsync.PrefetchMisses);
            Assert.Equal(0, prefetcherSync.PrefetchHits);
            Assert.Equal(rSync, rAsync);
            Assert.Equal(pleSync.PreviousTokens.ToArray(), pleAsync.PreviousTokens.ToArray());

            // Test speculative divergence & rollback: prefetch wrong next chunk, roll back state without crashing,
            // and verify deterministic replay produces bit-exact output!
            Assert.True(capturedMidRollback);
            pleAsync.RestoreState(rollbackSnap);
            rollbackR.AsSpan().CopyTo(rAsync);

            int[] wrongChunk = [9991, 9992, 9993, 9994];
            prefetcherAsync.PrepareChunk(tableAsync, pleAsync.PreviousTokens, prompt.AsSpan(32, 32), wrongChunk);
            // Rollback before consuming wrongChunk: invalidate & replay chunk 1 with actual chunk 2.
            pleAsync.RestoreState(rollbackSnap);
            rollbackR.AsSpan().CopyTo(rAsync);
            prefetcherAsync.InvalidateAndDrain();

            // Even if PrepareChunk is called with divergent tokens WITHOUT InvalidateAndDrain,
            // previous-token / token mismatch guard must safely miss and recompute.
            prefetcherAsync.PrepareChunk(tableAsync, pleAsync.PreviousTokens, prompt.AsSpan(32, 32), wrongChunk);
            // Do NOT invalidate — intentionally feed real chunk 2 (mismatching wrongChunk!)
            for (int t = 0; t < 32; t++)
            {
                pleAsync.ExecuteToken(0, pRAsync, prefetcherAsync.ActiveBuffer + (long)t * embDim, in pw);
                pleAsync.PushToken(prompt[32 + t]);
            }
            prefetcherAsync.PrepareChunk(tableAsync, pleAsync.PreviousTokens, prompt.AsSpan(64, 24), prompt.AsSpan(88, 12));
            for (int t = 0; t < 24; t++)
            {
                pleAsync.ExecuteToken(0, pRAsync, prefetcherAsync.ActiveBuffer + (long)t * embDim, in pw);
                pleAsync.PushToken(prompt[64 + t]);
            }
            prefetcherAsync.PrepareChunk(tableAsync, pleAsync.PreviousTokens, prompt.AsSpan(88, 12), ReadOnlySpan<int>.Empty);
            for (int t = 0; t < 12; t++)
            {
                pleAsync.ExecuteToken(0, pRAsync, prefetcherAsync.ActiveBuffer + (long)t * embDim, in pw);
                pleAsync.PushToken(prompt[88 + t]);
            }

            Assert.Equal(rSync, rAsync);
            Assert.Equal(pleSync.PreviousTokens.ToArray(), pleAsync.PreviousTokens.ToArray());
        }
    }

    [Fact]
    public void AsyncPleChunkPrefetcher_EnvOptOut_DisablesPrefetch()
    {
        string? prev = Environment.GetEnvironmentVariable("GLACIER_PLE_ASYNC");
        try
        {
            Environment.SetEnvironmentVariable("GLACIER_PLE_ASYNC", "0");
            using var prefetcher = new PleChunkPrefetcher(maxBatch: 16, pleEmbDim: 64);
            Assert.False(prefetcher.AsyncEnabled);
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_PLE_ASYNC", prev);
        }
    }

    [Fact]
    public void PromptPrefixCache_DiskTierRecurrentState_CrossRestartAndRamPreference()
    {
        string cacheDir = Path.Combine(_tempDir, "recurrent_disk");
        byte[] compat = MakeTestCompat();

        int[] shortPrefix = [1, 2, 3, 4];
        int[] longPrefix = [1, 2, 3, 4, 5, 6, 7, 8];
        byte[] shortState = MakeDeterministicBytes(64, 11);
        byte[] longState = MakeDeterministicBytes(64, 22);
        byte[] shortRamNewer = MakeDeterministicBytes(64, 33);

        var disk1 = new DiskPrefixCacheStore(cacheDir, maxBytes: 1024 * 1024, compat, maxSeqLen: 1024);
        var cache1 = new PromptPrefixCache(maxBytes: 256);
        cache1.AttachDiskStore(disk1);
        cache1.RecordLiveTokens(0, longPrefix);
        Assert.True(cache1.SaveCheckpoint(longState));
        Assert.Equal(1, disk1.EntryCount);

        // Fresh session after restart: empty RAM, reload from disk.
        var disk2 = new DiskPrefixCacheStore(cacheDir, maxBytes: 1024 * 1024, compat, maxSeqLen: 1024);
        var cache2 = new PromptPrefixCache(maxBytes: 256);
        cache2.AttachDiskStore(disk2);

        int[] query = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        int reuseLen = cache2.ComputeReusePlan(query, stateSnapshotBytes: 64, out var ckpt, out bool restoreGpuSlot);
        Assert.Equal(longPrefix.Length, reuseLen);
        Assert.False(restoreGpuSlot);
        Assert.NotNull(ckpt);
        Assert.Equal(longState, ckpt!.RecurrentState);

        // Verify RAM/VRAM is preferred when its match is >= disk length.
        var cache3 = new PromptPrefixCache(maxBytes: 256);
        var disk3 = new DiskPrefixCacheStore(cacheDir, maxBytes: 1024 * 1024, compat, maxSeqLen: 1024);
        Assert.True(disk3.TrySave(shortPrefix, DiskPrefixCacheStore.DiskCheckpointFlags.None, [], [], [], [], shortState));
        cache3.AttachDiskStore(disk3);
        cache3.RecordLiveTokens(0, shortPrefix);
        // Save RAM-only newer short state directly before attaching or via live RAM checkpoint
        cache3.AttachDiskStore(null);
        Assert.True(cache3.SaveCheckpoint(shortRamNewer));
        cache3.AttachDiskStore(disk3);

        int ramPref = cache3.ComputeReusePlan(new[] { 1, 2, 3, 4, 99 }, stateSnapshotBytes: 64, out var ramCkpt, out _);
        Assert.Equal(shortPrefix.Length, ramPref);
        Assert.NotNull(ramCkpt);
        Assert.Equal(shortRamNewer, ramCkpt!.RecurrentState);
    }

    [Fact]
    public void PromptPrefixCache_DefaultOff_DoesNotTouchDiskAndClearAllPreservesDisk()
    {
        var cache = new PromptPrefixCache();
        Assert.Null(cache.DiskStore);
        cache.RecordLiveTokens(0, [10, 20, 30]);
        Assert.True(cache.SaveCheckpoint(new byte[] { 1, 2, 3, 4 }));

        string cacheDir = Path.Combine(_tempDir, "preserve_disk");
        var disk = new DiskPrefixCacheStore(cacheDir, maxBytes: 1024 * 1024, MakeTestCompat());
        Assert.True(disk.TrySave([10, 20, 30], DiskPrefixCacheStore.DiskCheckpointFlags.None, [7, 8], [], [], [], []));
        cache.AttachDiskStore(disk);
        cache.ClearAll();
        Assert.Equal(0, cache.CheckpointCount);
        Assert.Equal(1, disk.EntryCount);
    }
}
