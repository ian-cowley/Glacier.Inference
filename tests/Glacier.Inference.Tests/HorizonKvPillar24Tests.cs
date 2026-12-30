namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Glacier.Inference.Engine;
using Glacier.Inference.Memory;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Comprehensive verification suite for Pillar 24 (HorizonKV Sparse NVMe Paging on 3-Bit TurboQuant):
/// <list type="bullet">
/// <item>Phase 0: GLCKV2 write-once 64-tok 3-bit TurboQuant pages, 4K direct I/O alignment, SHA-256 compat, CRC-64 fail-closed, bounded LRU disk quota, SWA skip</item>
/// <item>Phase 1: Pre-RoPE two-level K_min/K_max bounding-box index, RoPE-aware scoring, >= 99% needle recall at 64K-256K &amp; 1M superblock scan &lt; 100 us</item>
/// <item>Phase 2: Double-buffered async NVMe prefetch, pinned Host RAM LRU, storage throughput auto-gate, active VRAM &lt;= 128 MB at 256K-1M, LeanAttention Stream-K merge parity</item>
/// <item>Phase 3: Instant session resume (&lt; 2 s at 256K without re-prefill) &amp; Pillar 2.14 cold MoE/KV NVMe streaming benchmark</item>
/// </list>
/// </summary>
public sealed class HorizonKvPillar24Tests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _tempDir;

    public HorizonKvPillar24Tests(ITestOutputHelper output)
    {
        _output = output;
        _tempDir = Path.Combine(Path.GetTempPath(), "GlacierHorizonKvP24_" + Guid.NewGuid().ToString("N"));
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

    private static byte[] MakeCompatHash(string model = "gemma4-26b-a4b-qat", KvCachePrecision kv = KvCachePrecision.TurboQuant3, int ctx = 262144)
        => DiskPrefixCacheStore.ComputeCompatHashFromDescriptor(model, "gemma4", "Q4_K_M", kv, ctx, "CUDA");

    // =========================================================================
    // PHASE 0 TESTS: GLCKV2 Paged 3-Bit TurboQuant Store
    // =========================================================================

    [Fact]
    public void Phase0_Glckv2SlotSizes_And_KvTierModeParsing_MatchContract()
    {
        Assert.Equal(28, HorizonKvFormat.GetTurboQuant3SlotBytes(64));
        Assert.Equal(52, HorizonKvFormat.GetTurboQuant3SlotBytes(128));
        Assert.Equal(100, HorizonKvFormat.GetTurboQuant3SlotBytes(256));
        Assert.Equal(196, HorizonKvFormat.GetTurboQuant3SlotBytes(512));
        Assert.Throws<NotSupportedException>(() => HorizonKvFormat.GetTurboQuant3SlotBytes(96));

        // 64 tokens * 8 KV heads * 52 B = 26,624 B per half (K or V)
        Assert.Equal(26_624, 64 * 8 * HorizonKvFormat.GetTurboQuant3SlotBytes(128));

        Assert.True(KvTierModeExtensions.TryParse("horizon", out var m1));
        Assert.Equal(KvTierMode.HorizonNvme, m1);
        Assert.True(KvTierModeExtensions.TryParse("horizon-nvme", out var m2));
        Assert.Equal(KvTierMode.HorizonNvme, m2);
        Assert.Equal("horizon-nvme", m2.ToDisplayName());
    }

    [Fact]
    public void Phase0_Glckv2_64KSyntheticRoundTrip_IsBitExact_And_4KAligned()
    {
        string dir = Path.Combine(_tempDir, "phase0_64k_rt");
        byte[] compat = MakeCompatHash();
        var store = new Glckv2PageStore(dir, compat, maxDiskBytes: 256L * 1024 * 1024);

        const int totalTokens = 65_536; // 64K tokens -> 1,024 blocks of 64 tokens
        const int blocks = totalTokens / HorizonKvConfig.TokensPerBlock;
        const int headsKv = 4;
        const int headDim = 128;
        int slotBytes = HorizonKvFormat.GetTurboQuant3SlotBytes(headDim); // 52 B
        int halfBytes = HorizonKvConfig.TokensPerBlock * headsKv * slotBytes; // 13,312 B
        int boundsBytes = headsKv * headDim * 4;

        var rng = new Random(2400);
        // Spot-check all 1,024 block metadata + exact byte round-trip on 100% of blocks
        var expectedDigests = new ulong[blocks];

        var sw = Stopwatch.StartNew();
        byte[] kBuf = new byte[halfBytes];
        byte[] vBuf = new byte[halfBytes];
        byte[] bBuf = new byte[boundsBytes];

        for (int b = 0; b < blocks; b++)
        {
            FillDeterministic(kBuf, b * 3 + 1);
            FillDeterministic(vBuf, b * 3 + 2);
            FillDeterministic(bBuf, b * 3 + 3);
            expectedDigests[b] = DiskPrefixCacheStore.ComputeCrc64Ecma(
                DiskPrefixCacheStore.ComputeCrc64Ecma(0UL, kBuf), vBuf);

            bool written = store.TryWritePageOnce(
                "sess-64k",
                layerIndex: 0,
                blockIndex: b,
                tokenCount: HorizonKvConfig.TokensPerBlock,
                headsKv: headsKv,
                headDim: headDim,
                packedK: kBuf,
                packedV: vBuf,
                preRopeBoundsFp16: bBuf);
            Assert.True(written);
        }
        sw.Stop();
        double writeMs = sw.Elapsed.TotalMilliseconds;

        Assert.Equal(blocks, store.PageCount);

        // Verify 4K alignment on disk & write-once immutability
        string page0Path = store.GetPageFilePath("sess-64k", 0, 0);
        long page0Len = new FileInfo(page0Path).Length;
        Assert.Equal(0L, page0Len % 4096L);
        byte[] page0OriginalBytes = File.ReadAllBytes(page0Path);

        // Attempt second write with different bytes -> must be write-once no-op!
        Array.Fill(kBuf, (byte)0xEE);
        Assert.True(store.TryWritePageOnce("sess-64k", 0, 0, 64, headsKv, headDim, kBuf, vBuf, bBuf));
        Assert.Equal(1L, store.WriteOnceSkipCount);
        Assert.Equal(page0OriginalBytes, File.ReadAllBytes(page0Path));

        // Verify bit-for-bit round-trip across ALL 1,024 blocks (64K tokens)
        sw.Restart();
        for (int b = 0; b < blocks; b++)
        {
            bool ok = store.TryReadPageVerified("sess-64k", 0, b, out var hdr, out var kOut, out var vOut, out var bOut, out var err);
            Assert.True(ok, $"Block {b} read failed: {err}");
            Assert.Equal((uint)b, hdr.BlockIndex);
            Assert.Equal(64u, hdr.TokenCount);
            Assert.Equal((uint)slotBytes, hdr.SlotBytes);
            Assert.Equal(halfBytes, kOut.Length);
            Assert.Equal(halfBytes, vOut.Length);
            Assert.Equal(boundsBytes, bOut.Length);

            ulong actualDigest = DiskPrefixCacheStore.ComputeCrc64Ecma(
                DiskPrefixCacheStore.ComputeCrc64Ecma(0UL, kOut), vOut);
            Assert.Equal(expectedDigests[b], actualDigest);
        }
        sw.Stop();

        _output.WriteLine($"Phase 0 64K (1,024 x 64-tok pages, d=128, kvh=4, {page0Len} B aligned): write={writeMs:F1} ms, full verify read={sw.Elapsed.TotalMilliseconds:F1} ms");
    }

    [Theory]
    [InlineData(64, 28)]
    [InlineData(128, 52)]
    [InlineData(256, 100)]
    [InlineData(512, 196)]
    public void Phase0_Glckv2_AllSupportedHeadDims_RoundTripBitExact(int headDim, int expectedSlotBytes)
    {
        string dir = Path.Combine(_tempDir, $"phase0_hd_{headDim}");
        byte[] compat = MakeCompatHash();
        var store = new Glckv2PageStore(dir, compat);

        const int headsKv = 2;
        int halfBytes = 64 * headsKv * expectedSlotBytes;
        byte[] k = new byte[halfBytes];
        byte[] v = new byte[halfBytes];
        FillDeterministic(k, headDim + 1);
        FillDeterministic(v, headDim + 2);

        Assert.True(store.TryWritePageOnce("hd-sess", 3, 7, 64, headsKv, headDim, k, v));
        Assert.True(store.TryReadPageVerified("hd-sess", 3, 7, out var hdr, out var kOut, out var vOut, out _, out var err), err);
        Assert.Equal((uint)expectedSlotBytes, hdr.SlotBytes);
        Assert.Equal(k, kOut);
        Assert.Equal(v, vOut);
    }

    [Fact]
    public void Phase0_Glckv2_CorruptedCrc64_And_CompatMismatch_FailClosed()
    {
        string dir = Path.Combine(_tempDir, "phase0_corrupt");
        byte[] compatA = MakeCompatHash(model: "model-alpha");
        byte[] compatB = MakeCompatHash(model: "model-beta");
        var storeA = new Glckv2PageStore(dir, compatA);

        int halfBytes = 64 * 2 * 52;
        byte[] k = new byte[halfBytes];
        byte[] v = new byte[halfBytes];
        FillDeterministic(k, 42);
        FillDeterministic(v, 43);

        Assert.True(storeA.TryWritePageOnce("s1", 0, 5, 64, 2, 128, k, v));
        string pagePath = storeA.GetPageFilePath("s1", 0, 5);

        // 1. Different compat hash fails closed
        byte[] rawGood = File.ReadAllBytes(pagePath);
        Assert.False(HorizonKvFormat.TryVerifyPage(rawGood, compatB, out _, out string? compatErr));
        Assert.Contains("compat_hash", compatErr, StringComparison.OrdinalIgnoreCase);

        // 2. Single-bit flip in payload fails CRC64
        byte[] rawCorruptPayload = (byte[])rawGood.Clone();
        rawCorruptPayload[(int)HorizonKvFormat.HeaderBytes + 123] ^= 0x04;
        File.WriteAllBytes(pagePath, rawCorruptPayload);
        Assert.False(storeA.TryReadPageVerified("s1", 0, 5, out _, out _, out _, out _, out string? crcErr1));
        Assert.Contains("CRC64", crcErr1, StringComparison.OrdinalIgnoreCase);

        // 3. Single-bit flip in trailer fails CRC64
        byte[] rawCorruptTrailer = (byte[])rawGood.Clone();
        rawCorruptTrailer[^1] ^= 0x80;
        File.WriteAllBytes(pagePath, rawCorruptTrailer);
        Assert.False(storeA.TryReadPageVerified("s1", 0, 5, out _, out _, out _, out _, out string? crcErr2));
        Assert.Contains("CRC64", crcErr2, StringComparison.OrdinalIgnoreCase);

        // 4. Truncated non-4K file fails closed
        File.WriteAllBytes(pagePath, rawGood.AsSpan(0, rawGood.Length - 13).ToArray());
        Assert.False(storeA.TryReadPageVerified("s1", 0, 5, out _, out _, out _, out _, out string? truncErr));
        Assert.Contains("4K-aligned", truncErr, StringComparison.OrdinalIgnoreCase);
        Assert.True(storeA.CrcRejectionCount >= 2);
    }

    [Fact]
    public void Phase0_Glckv2_BoundedLruDiskQuota_EvictsOldestPages()
    {
        string dir = Path.Combine(_tempDir, "phase0_lru");
        byte[] compat = MakeCompatHash();
        ulong onePageBytes = HorizonKvFormat.ComputeAlignedPageFileBytes(64, 2, 128, includeBounds: false);
        long budgetForThree = (long)(onePageBytes * 3UL);

        var store = new Glckv2PageStore(dir, compat, maxDiskBytes: budgetForThree);
        int halfBytes = 64 * 2 * 52;
        byte[] k = new byte[halfBytes];
        byte[] v = new byte[halfBytes];

        for (int b = 0; b < 3; b++)
        {
            FillDeterministic(k, b);
            Assert.True(store.TryWritePageOnce("lru", 0, b, 64, 2, 128, k, v));
        }
        Assert.Equal(3, store.PageCount);

        // Touch block 0 so block 1 becomes LRU
        Assert.True(store.TryReadPageVerified("lru", 0, 0, out _, out _, out _, out _, out _));

        // Writing block 3 must evict block 1, keeping 0, 2, 3 within budget
        FillDeterministic(k, 99);
        Assert.True(store.TryWritePageOnce("lru", 0, 3, 64, 2, 128, k, v));
        Assert.Equal(3, store.PageCount);
        Assert.True(store.UsedBytes <= budgetForThree);
        Assert.True(store.ContainsPage("lru", 0, 0));
        Assert.False(store.ContainsPage("lru", 0, 1));
        Assert.True(store.ContainsPage("lru", 0, 2));
        Assert.True(store.ContainsPage("lru", 0, 3));
        Assert.Equal(1L, store.EvictionCount);
    }

    // =========================================================================
    // PHASE 1 TESTS: Pre-RoPE Two-Level Bounding-Box Index & >= 99% Needle Recall
    // =========================================================================

    [Theory]
    [InlineData(65_536, 1_000_000.0f, 32)]
    [InlineData(262_144, 1_000_000.0f, 32)]
    [InlineData(65_536, 10_000.0f, 32)]
    public void Phase1_PreRopeBoundingBoxIndex_NeedleInHaystack_RecallAtLeast99Percent(
        int seqLen,
        float ropeBase,
        int topK)
    {
        const int headDim = 128;
        const int headsKv = 1;
        const int numTrials = 100;
        int numBlocks = seqLen / HorizonKvConfig.TokensPerBlock;

        var index = new HorizonBoundingBoxIndex(
            numLayers: 1,
            headsKv: headsKv,
            headDim: headDim,
            ropeFreqBase: ropeBase,
            isNeoxRope: true);

        // Populate synthetic haystack blocks in pre-RoPE space with realistic key distribution:
        // zero-mean Gaussian-like background keys in [-0.35, +0.35] across all blocks.
        var rng = new Random(seqLen ^ (int)ropeBase);
        float[] blockKeys = new float[HorizonKvConfig.TokensPerBlock * headDim];

        // Plant 100 distinct needles at stratified positions across the full 64K / 256K context!
        var needleBlocks = new int[numTrials];
        var needlePos = new int[numTrials];
        var needleKeysPreRope = new float[numTrials][];

        for (int t = 0; t < numTrials; t++)
        {
            int blk = (int)((long)t * (numBlocks - 2) / numTrials) + 1;
            needleBlocks[t] = blk;
            needlePos[t] = blk * HorizonKvConfig.TokensPerBlock + (t * 17 % HorizonKvConfig.TokensPerBlock);
            float[] nk = new float[headDim];
            // Unit-normalized needle direction scaled to strong semantic match norm (~4.5)
            float sumSq = 0f;
            for (int d = 0; d < headDim; d++)
            {
                float v = (float)(rng.NextDouble() * 2.0 - 1.0);
                nk[d] = v;
                sumSq += v * v;
            }
            float scale = 4.5f / MathF.Sqrt(sumSq);
            for (int d = 0; d < headDim; d++) nk[d] *= scale;
            needleKeysPreRope[t] = nk;
        }

        var needleByBlock = new Dictionary<int, (int LocalTok, float[] Key)>();
        for (int t = 0; t < numTrials; t++)
        {
            needleByBlock[needleBlocks[t]] = (needlePos[t] % HorizonKvConfig.TokensPerBlock, needleKeysPreRope[t]);
        }

        // Index all blocks in pre-RoPE space
        float[] minEnv = new float[headDim];
        float[] maxEnv = new float[headDim];
        for (int b = 0; b < numBlocks; b++)
        {
            // Fast synthetic block envelope (equivalent to min/max over 64 background pre-RoPE tokens)
            for (int d = 0; d < headDim; d++)
            {
                float center = (float)(rng.NextDouble() * 0.2 - 0.1);
                float halfSpread = 0.25f + (float)(rng.NextDouble() * 0.15);
                minEnv[d] = center - halfSpread;
                maxEnv[d] = center + halfSpread;
            }

            if (needleByBlock.TryGetValue(b, out var needle))
            {
                for (int d = 0; d < headDim; d++)
                {
                    if (needle.Key[d] < minEnv[d]) minEnv[d] = needle.Key[d];
                    if (needle.Key[d] > maxEnv[d]) maxEnv[d] = needle.Key[d];
                }
            }

            index.StoreBlockEnvelope(0, b, minEnv, maxEnv);
        }

        // Query at the very end of the 64K / 256K sequence (post-RoPE query matched to each planted needle!)
        int qPos = seqLen;
        int hits = 0;
        float[] qRot = new float[headDim];
        Span<int> selected = stackalloc int[topK];

        var sw = Stopwatch.StartNew();
        for (int t = 0; t < numTrials; t++)
        {
            // Construct post-RoPE query matching needle's post-RoPE key: q_rot = R(needlePos) * needleKeyPreRope
            // (so <q_rot, R(needlePos) * k_pre> = ||k_pre||^2 regardless of query position!)
            index.ApplyRope(needleKeysPreRope[t], qRot, needlePos[t]);

            int count = index.SelectTopKBlocks(
                layer: 0,
                kvHead: 0,
                query: qRot,
                topK: topK,
                minColdBlock: 0,
                maxColdBlockExclusive: numBlocks,
                outBlockIndices: selected,
                queryIsPostRope: true);

            Assert.Equal(topK, count);
            bool found = false;
            for (int i = 0; i < count; i++)
            {
                if (selected[i] == needleBlocks[t])
                {
                    found = true;
                    break;
                }
            }
            if (found) hits++;
        }
        sw.Stop();

        double recall = (double)hits / numTrials;
        _output.WriteLine($"Phase 1 Needle-in-Haystack (seqLen={seqLen}, ropeBase={ropeBase:F0}, K={topK}): recall={recall * 100.0:F1}% ({hits}/{numTrials}), avg select={sw.Elapsed.TotalMilliseconds / numTrials:F3} ms");
        Assert.True(recall >= 0.99, $"Expected >= 99% needle recall at {seqLen}, got {recall * 100.0:F1}%.");
    }

    [Fact]
    public void Phase1_OneMillionTokens_1000Superblocks_SimdScanUnder100Microseconds()
    {
        const int seqLen = 1_024_000; // 1M tokens -> 16,000 blocks -> 1,000 superblocks
        const int numBlocks = seqLen / HorizonKvConfig.TokensPerBlock;
        const int headDim = 128;

        var index = new HorizonBoundingBoxIndex(numLayers: 1, headsKv: 1, headDim: headDim);
        var rng = new Random(1_000_000);
        float[] minE = new float[headDim];
        float[] maxE = new float[headDim];
        float[] query = new float[headDim];
        for (int d = 0; d < headDim; d++) query[d] = (float)(rng.NextDouble() * 2.0 - 1.0);

        // Populate 1,000 superblocks (1 block per superblock is enough to build 1,000 distinct superblocks;
        // also plant a needle at block 12,345 to verify 1M sparse recall!)
        const int needleBlock = 12_345;
        for (int sb = 0; sb < 1000; sb++)
        {
            int blk = sb * HorizonKvConfig.BlocksPerSuperblock;
            for (int d = 0; d < headDim; d++)
            {
                minE[d] = -0.3f;
                maxE[d] = 0.3f;
            }
            index.StoreBlockEnvelope(0, blk, minE, maxE);
        }

        // Plant strong needle at block 12,345 (inside superblock 771)
        for (int d = 0; d < headDim; d++)
        {
            minE[d] = MathF.Min(-0.3f, query[d] * 2.0f);
            maxE[d] = MathF.Max(0.3f, query[d] * 2.0f);
        }
        index.StoreBlockEnvelope(0, needleBlock, minE, maxE);
        Assert.Equal(1000, index.GetSuperblockCount(0));

        float[] sbScores = new float[1000];
        // Warmup JIT
        for (int w = 0; w < 30; w++)
            index.ScanSuperblocksPreRopeDirect(0, 0, query, sbScores);

        const int runs = 25;
        const int innerIters = 20;
        double[] samplesUs = new double[runs];
        var sw = new Stopwatch();
        for (int r = 0; r < runs; r++)
        {
            sw.Restart();
            for (int i = 0; i < innerIters; i++)
            {
                index.ScanSuperblocksPreRopeDirect(0, 0, query, sbScores);
            }
            sw.Stop();
            samplesUs[r] = sw.Elapsed.TotalMicroseconds / innerIters;
        }
        Array.Sort(samplesUs);
        double medianUs = samplesUs[runs / 2];

        Span<int> top32 = stackalloc int[32];
        int foundCount = index.SelectTopKBlocks(0, 0, query, 32, 0, numBlocks, top32, queryIsPostRope: false);
        Assert.Contains(needleBlock, top32.Slice(0, foundCount).ToArray());

        _output.WriteLine($"Phase 1 1M-token (1,000 superblocks, d=128) SIMD superblock scan median: {medianUs:F1} us (gate < 100 us; needle block {needleBlock} recalled)");
        Assert.True(medianUs < 100.0, $"Expected 1M-token superblock scan median < 100 us, got {medianUs:F1} us.");
    }

    [Theory]
    [InlineData(true, 1_000_000.0f)]
    [InlineData(false, 1_000_000.0f)]
    [InlineData(true, 10_000.0f)]
    [InlineData(false, 10_000.0f)]
    public void Phase1_PreRopeBoundingBoxIndex_StrictSoundnessAndMonotonicity_BothLayouts(bool isNeox, float ropeBase)
    {
        const int headDim = 128;
        const int numBlocks = 32; // 2 superblocks (2,048 tokens)
        var index = new HorizonBoundingBoxIndex(1, 1, headDim, ropeFreqBase: ropeBase, isNeoxRope: isNeox);

        var rng = new Random((isNeox ? 1 : 2) * 100003 + (int)ropeBase);
        var allPreK = new float[numBlocks * HorizonKvConfig.TokensPerBlock][];
        float[] blkKeys = new float[HorizonKvConfig.TokensPerBlock * headDim];

        for (int b = 0; b < numBlocks; b++)
        {
            for (int t = 0; t < HorizonKvConfig.TokensPerBlock; t++)
            {
                float[] k = new float[headDim];
                for (int d = 0; d < headDim; d++)
                {
                    float v = (float)(rng.NextDouble() * 1.2 - 0.6);
                    k[d] = v;
                    blkKeys[t * headDim + d] = v;
                }
                allPreK[b * HorizonKvConfig.TokensPerBlock + t] = k;
            }
            index.IndexBlockPreRope(0, b, HorizonKvConfig.TokensPerBlock, blkKeys);
        }

        // Verify true_dot <= blk_ub <= sb_ub for 20 random queries across ALL 32 blocks and sampled positions
        float[] qRot = new float[headDim];
        float[] kRot = new float[headDim];
        byte[] blkEnvBytes = new byte[headDim * 4];
        float[] blkMin = new float[headDim];
        float[] blkMax = new float[headDim];
        float[][] sbMin = [new float[headDim], new float[headDim]];
        float[][] sbMax = [new float[headDim], new float[headDim]];
        for (int sb = 0; sb < 2; sb++)
        {
            Array.Fill(sbMin[sb], float.PositiveInfinity);
            Array.Fill(sbMax[sb], float.NegativeInfinity);
            for (int b = sb * 16; b < (sb + 1) * 16; b++)
            {
                Assert.True(index.TryExportBlockEnvelopeFp16Bytes(0, b, blkEnvBytes));
                var hMin = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(blkEnvBytes.AsSpan(0, headDim * 2));
                var hMax = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(blkEnvBytes.AsSpan(headDim * 2, headDim * 2));
                for (int d = 0; d < headDim; d++)
                {
                    sbMin[sb][d] = MathF.Min(sbMin[sb][d], (float)hMin[d]);
                    sbMax[sb][d] = MathF.Max(sbMax[sb][d], (float)hMax[d]);
                }
            }
        }

        for (int qi = 0; qi < 20; qi++)
        {
            for (int d = 0; d < headDim; d++) qRot[d] = (float)(rng.NextDouble() * 1.2 - 0.6);

            float[] sbUb = new float[2];
            for (int sb = 0; sb < 2; sb++)
            {
                float sbMid = sb * HorizonKvConfig.TokensPerSuperblock + (HorizonKvConfig.TokensPerSuperblock - 1) * 0.5f;
                sbUb[sb] = index.ScoreBoxPreRopeAware(qRot, sbMin[sb], sbMax[sb], sbMid, (HorizonKvConfig.TokensPerSuperblock - 1) * 0.5f, queryIsPostRope: true);
            }

            for (int b = 0; b < numBlocks; b++)
            {
                Assert.True(index.TryExportBlockEnvelopeFp16Bytes(0, b, blkEnvBytes));
                var hMin = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(blkEnvBytes.AsSpan(0, headDim * 2));
                var hMax = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(blkEnvBytes.AsSpan(headDim * 2, headDim * 2));
                for (int d = 0; d < headDim; d++) { blkMin[d] = (float)hMin[d]; blkMax[d] = (float)hMax[d]; }

                float blkMid = b * HorizonKvConfig.TokensPerBlock + (HorizonKvConfig.TokensPerBlock - 1) * 0.5f;
                float blkUb = index.ScoreBoxPreRopeAware(qRot, blkMin, blkMax, blkMid, (HorizonKvConfig.TokensPerBlock - 1) * 0.5f, queryIsPostRope: true);
                int sb = b / 16;

                Assert.True(blkUb <= sbUb[sb] + 1e-3f,
                    $"Monotonicity violated (isNeox={isNeox}, theta={ropeBase}, q={qi}, blk={b}): blkUb={blkUb} > sbUb={sbUb[sb]}");

                for (int t = 0; t < HorizonKvConfig.TokensPerBlock; t += 7)
                {
                    int pos = b * HorizonKvConfig.TokensPerBlock + t;
                    index.ApplyRope(allPreK[pos], kRot, pos);
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += qRot[d] * kRot[d];
                    Assert.True(dot <= blkUb + 1e-3f,
                        $"Soundness violated (isNeox={isNeox}, theta={ropeBase}, q={qi}, pos={pos}): dot={dot} > blkUb={blkUb}");
                }
            }
        }
    }

    // =========================================================================
    // PHASE 2 TESTS: Double-Buffered Async NVMe Prefetch, Host RAM LRU,
    // Storage Auto-Gate, SWA Skip, <= 128 MB VRAM Budget, Stream-K Merge Parity
    // =========================================================================

    [Fact]
    public void Phase2_ActiveVramBudget_Under128MB_At256KTo1M_And_StorageAutoGate()
    {
        // Typical 32-global-layer model (d=128, 8 KV heads) with sink=8, recent=2048, K=32 (2048 cold tok)
        var cfg = new HorizonKvConfig
        {
            ResidentSinkTokens = 8,
            ResidentRecentTokens = 2048,
            TopKColdBlocks = 32,
        };
        long activeVram32Layers = cfg.ComputeActiveKvVramBytes(numGlobalLayers: 32, headsKv: 8, headDim: 128);
        double activeMB32 = activeVram32Layers / (1024.0 * 1024.0);
        _output.WriteLine($"Active KV VRAM (32 global layers, 8 kvh, d=128, sink=8+recent=2048+K=32*64): {activeMB32:F2} MB <= 128 MB (constant up to 1M tokens!)");
        Assert.True(activeVram32Layers <= 128L * 1024 * 1024, $"Expected <= 128 MB active VRAM, got {activeMB32:F2} MB.");

        // Gemma 4 26B-A4B (5 global layers, d=512, 2 KV heads, sink=8, recent=2048, K=32)
        long activeGemma4 = cfg.ComputeActiveKvVramBytes(numGlobalLayers: 5, headsKv: 2, headDim: 512);
        double activeGemmaMB = activeGemma4 / (1024.0 * 1024.0);
        _output.WriteLine($"Active KV VRAM (Gemma 4 26B: 5 global layers, 2 kvh, d=512): {activeGemmaMB:F2} MB <= 128 MB");
        Assert.True(activeGemma4 <= 128L * 1024 * 1024);

        // Storage auto-gate: slow SATA/HDD MUST auto-disable; Gen4 NVMe MUST pass
        var hddProbe = StorageThroughputProbe.EvaluateGate(_tempDir, sequentialReadMBps: 140.0, randomRead32KMBps: 1.8);
        Assert.False(hddProbe.PassedNvmeFloor);
        Assert.Contains("AUTO-DISABLED", hddProbe.Summary);

        var sataProbe = StorageThroughputProbe.EvaluateGate(_tempDir, sequentialReadMBps: 420.0, randomRead32KMBps: 85.0);
        Assert.False(sataProbe.PassedNvmeFloor);

        var nvmeProbe = StorageThroughputProbe.EvaluateGate(_tempDir, sequentialReadMBps: 3500.0, randomRead32KMBps: 1200.0);
        Assert.True(nvmeProbe.PassedNvmeFloor);
        Assert.Contains("ENABLED", nvmeProbe.Summary);

        // Real local Windows storage probe smoke test
        var localProbe = StorageThroughputProbe.ProbeDirectory(_tempDir, probeFileBytes: 1024 * 1024);
        _output.WriteLine($"Local storage probe: {localProbe.Summary}");
        Assert.True(localProbe.SequentialReadMBps > 0.0);
        Assert.True(localProbe.RandomRead32KMBps > 0.0);
    }

    [Fact]
    public void Phase2_GlobalOnlyRouting_DoubleBufferedPrefetch_RamLru_And_StreamKMergeParity()
    {
        string dir = Path.Combine(_tempDir, "phase2_e2e");
        byte[] compat = MakeCompatHash();

        // Hybrid model: Layer 0 = Global, Layer 1 = SWA (sliding_window=128), Layer 2 = Global
        const int numLayers = 3;
        const int headsQ = 4;
        const int headsKv = 2;
        const int headDim = 128;
        const int seqLen = 512; // 8 blocks of 64 tokens; sink=8, recent=128 -> blocks 0..5 spill to NVMe!
        float attnScale = 1.0f / MathF.Sqrt(headDim);

        var config = new HorizonKvConfig
        {
            ResidentSinkTokens = 8,
            ResidentRecentTokens = 128,
            TopKColdBlocks = 16, // >= 6 cold blocks so sparse == exact dense over all blocks for bit-tight Stream-K parity!
            HostLruCacheBytes = 8L * 1024 * 1024,
            SlidingWindowPerLayer = [0, 128, 0],
            RopeFreqBase = 1_000_000.0f,
            IsNeoxRope = true,
        };

        var store = new Glckv2PageStore(dir, compat);
        using var session = new HorizonKvSession("sess-p2", numLayers, headsKv, headDim, config, store);

        // Keep dense FP32 K/V reference for Layer 0 and Layer 2 to verify LeanAttention Stream-K merge parity!
        var denseK = new float[numLayers][,];
        var denseV = new float[numLayers][,];
        for (int l = 0; l < numLayers; l++)
        {
            denseK[l] = new float[seqLen, headsKv * headDim];
            denseV[l] = new float[seqLen, headsKv * headDim];
        }

        var rng = new Random(202624);
        float[] preK = new float[headsKv * headDim];
        float[] postK = new float[headsKv * headDim];
        float[] val = new float[headsKv * headDim];

        for (int pos = 0; pos < seqLen; pos++)
        {
            for (int l = 0; l < numLayers; l++)
            {
                for (int i = 0; i < preK.Length; i++)
                {
                    preK[i] = (float)(rng.NextDouble() * 1.4 - 0.7);
                    val[i] = (float)(rng.NextDouble() * 1.4 - 0.7);
                }
                // Apply RoPE per KV head for post-RoPE K
                for (int h = 0; h < headsKv; h++)
                {
                    session.BoundingBoxIndex.ApplyRope(
                        preK.AsSpan(h * headDim, headDim),
                        postK.AsSpan(h * headDim, headDim),
                        pos);
                }
                for (int i = 0; i < postK.Length; i++)
                {
                    denseK[l][pos, i] = postK[i];
                    denseV[l][pos, i] = val[i];
                }
                session.AppendToken(l, pos, preK, postK, val);
            }
        }

        // Verify global-only routing: Layer 0 & Layer 2 spilled 6 cold blocks each; SWA Layer 1 spilled ZERO!
        Assert.Equal(6, session.GetFlushedColdBlockCount(0));
        Assert.Equal(0, session.GetFlushedColdBlockCount(1));
        Assert.Equal(6, session.GetFlushedColdBlockCount(2));

        // Decode step 1: Layer 0 prefetches Layer 2 (skipping SWA Layer 1 automatically!)
        float[] queryL0 = new float[headsQ * headDim];
        float[] queryL2 = new float[headsQ * headDim];
        for (int i = 0; i < queryL0.Length; i++)
        {
            queryL0[i] = (float)(rng.NextDouble() * 1.4 - 0.7);
            queryL2[i] = (float)(rng.NextDouble() * 1.4 - 0.7);
        }

        float[] outL0 = new float[headsQ * headDim];
        float[] outL2 = new float[headsQ * headDim];

        int fetchedL0 = session.ComputeSparseAttentionStreamK(
            layer: 0, queryL0, headsQ, outL0, attnScale, nextLayerQueryProxy: queryL2);
        Assert.Equal(6, fetchedL0);

        int fetchedL2 = session.ComputeSparseAttentionStreamK(
            layer: 2, queryL2, headsQ, outL2, attnScale);
        Assert.Equal(6, fetchedL2);

        var statsAfterToken1 = session.PagePool.GetStats();
        Assert.True(statsAfterToken1.PrefetchesIssued >= 1);
        Assert.True(statsAfterToken1.PrefetchHits >= 1);
        long nvmeBytesAfterTok1 = statsAfterToken1.NvmeBytesRead;
        Assert.True(nvmeBytesAfterTok1 > 0);

        // Decode step 2 (adjacent token): should hit Pinned Host RAM LRU with ZERO additional NVMe reads!
        float[] outL0Repeat = new float[headsQ * headDim];
        session.ComputeSparseAttentionStreamK(0, queryL0, headsQ, outL0Repeat, attnScale);
        var statsAfterToken2 = session.PagePool.GetStats();
        Assert.Equal(nvmeBytesAfterTok1, statsAfterToken2.NvmeBytesRead);
        Assert.True(statsAfterToken2.RamCacheHits >= 6);
        Assert.Equal(outL0, outL0Repeat);

        // Verify LeanAttention Stream-K sparse merge output matches:
        // (a) Dense 3-bit TurboQuant reference BIT-TIGHT (cos >= 0.99999: proves associative Stream-K merge exactness!)
        // (b) Dense FP32 reference (cos >= 0.975 for 3-bit TQ3 quantization, matching I2TurboQuantAndLeanAttnTests)
        float[] refTq3L0 = ComputeDenseTq3Attention(queryL0, denseK[0], denseV[0], seqLen, headsQ, headsKv, headDim, attnScale);
        float[] refTq3L2 = ComputeDenseTq3Attention(queryL2, denseK[2], denseV[2], seqLen, headsQ, headsKv, headDim, attnScale);
        float[] refFp32L0 = ComputeDenseFp32Attention(queryL0, denseK[0], denseV[0], seqLen, headsQ, headsKv, headDim, attnScale);
        float[] refFp32L2 = ComputeDenseFp32Attention(queryL2, denseK[2], denseV[2], seqLen, headsQ, headsKv, headDim, attnScale);

        double cosTq3L0 = CosineSimilarity(refTq3L0, outL0);
        double cosTq3L2 = CosineSimilarity(refTq3L2, outL2);
        double cosFp32L0 = CosineSimilarity(refFp32L0, outL0);
        double cosFp32L2 = CosineSimilarity(refFp32L2, outL2);
        _output.WriteLine($"Phase 2 Stream-K Sparse Merge vs Dense TQ3: Layer0 cos={cosTq3L0:F6}, Layer2 cos={cosTq3L2:F6} | vs Dense FP32: Layer0 cos={cosFp32L0:F5}, Layer2 cos={cosFp32L2:F5}, PrefetchHits={statsAfterToken2.PrefetchHits}, RamHits={statsAfterToken2.RamCacheHits}");
        Assert.True(cosTq3L0 >= 0.99999, $"Expected Stream-K vs Dense TQ3 Layer 0 cos >= 0.99999, got {cosTq3L0:F6}");
        Assert.True(cosTq3L2 >= 0.99999, $"Expected Stream-K vs Dense TQ3 Layer 2 cos >= 0.99999, got {cosTq3L2:F6}");
        Assert.True(cosFp32L0 >= 0.975, $"Expected Layer 0 vs FP32 cos >= 0.975, got {cosFp32L0:F5}");
        Assert.True(cosFp32L2 >= 0.975, $"Expected Layer 2 vs FP32 cos >= 0.975, got {cosFp32L2:F5}");

        // Verify SWA layer (Layer 1) runs ring attention cleanly with ZERO NVMe reads
        long nvmeBeforeSwa = statsAfterToken2.NvmeBytesRead;
        float[] outSwa = new float[headsQ * headDim];
        int swaColdFetched = session.ComputeSparseAttentionStreamK(1, queryL0, headsQ, outSwa, attnScale);
        Assert.Equal(0, swaColdFetched);
        Assert.Equal(nvmeBeforeSwa, session.PagePool.GetStats().NvmeBytesRead);
        Assert.Contains(outSwa, v => v != 0f);

        // Verify non-multiple-of-64 boundary (append 8 more tokens -> seqLen=520): zero dropped tokens, bit-tight vs Dense TQ3!
        for (int extra = 0; extra < 8; extra++)
        {
            int pos = seqLen + extra;
            for (int i = 0; i < preK.Length; i++)
            {
                preK[i] = (float)(rng.NextDouble() * 1.4 - 0.7);
                val[i] = (float)(rng.NextDouble() * 1.4 - 0.7);
            }
            for (int h = 0; h < headsKv; h++)
                session.BoundingBoxIndex.ApplyRope(preK.AsSpan(h * headDim, headDim), postK.AsSpan(h * headDim, headDim), pos);
            session.AppendToken(0, pos, preK, postK, val);
        }
        Assert.Equal(7, session.GetFlushedColdBlockCount(0)); // Block 6 [384..447] flushed at seqLen=520 (recentStart=392)!

        // Verify storage auto-gate disables NVMe paging cleanly when slow disk is detected
        session.ApplyStorageGateResult(StorageThroughputProbe.EvaluateGate(dir, 100.0, 5.0));
        Assert.False(session.NvmePagingActive);
    }

    // =========================================================================
    // PHASE 3 TESTS: Instant Session Resume (< 2s at 256K) & 2.14 Cold Benchmark
    // =========================================================================

    [Fact]
    public void Phase3_InstantSessionResume_256K_CompletesUnder2Seconds_WithoutRePrefill()
    {
        string dir = Path.Combine(_tempDir, "phase3_resume_256k");
        byte[] compat = MakeCompatHash();
        const int numLayers = 4;
        const int headsKv = 2;
        const int headDim = 128;
        const int seqLen = 262_144; // 256K tokens -> 4,096 blocks per global layer!
        const int blocks = seqLen / HorizonKvConfig.TokensPerBlock;

        var config = new HorizonKvConfig
        {
            ResidentSinkTokens = 8,
            ResidentRecentTokens = 2048,
            TopKColdBlocks = 32,
            SlidingWindowPerLayer = [0, 1024, 0, 1024], // 2 global layers + 2 SWA layers
        };

        var store = new Glckv2PageStore(dir, compat);
        var index = new HorizonBoundingBoxIndex(numLayers, headsKv, headDim, slidingWindowPerLayer: config.SlidingWindowPerLayer);

        // Populate 256K index envelopes across both global layers (4,096 blocks each = 8,192 blocks total!)
        float[] minE = new float[headsKv * headDim];
        float[] maxE = new float[headsKv * headDim];
        for (int i = 0; i < minE.Length; i++) { minE[i] = -0.4f; maxE[i] = 0.4f; }

        const int needleBlock = 2_777;
        float[] needleQ = new float[headDim];
        for (int d = 0; d < headDim; d++) needleQ[d] = (d % 2 == 0) ? 1.0f : -1.0f;

        foreach (int l in new[] { 0, 2 })
        {
            for (int b = 0; b < blocks; b++)
            {
                if (b == needleBlock)
                {
                    float[] nMin = (float[])minE.Clone();
                    float[] nMax = (float[])maxE.Clone();
                    for (int d = 0; d < headDim; d++)
                    {
                        float nv = needleQ[d] * 3.0f;
                        nMin[d] = MathF.Min(nMin[d], nv);
                        nMax[d] = MathF.Max(nMax[d], nv);
                    }
                    index.StoreBlockEnvelope(l, b, nMin, nMax);
                }
                else
                {
                    index.StoreBlockEnvelope(l, b, minE, maxE);
                }
            }
        }

        // Write the needle cold page on disk so resumed session can immediately serve it!
        int slotBytes = HorizonKvFormat.GetTurboQuant3SlotBytes(headDim);
        int halfBytes = 64 * headsKv * slotBytes;
        byte[] needleK = new byte[halfBytes];
        byte[] needleV = new byte[halfBytes];
        FillDeterministic(needleK, 777);
        FillDeterministic(needleV, 778);
        Assert.True(store.TryWritePageOnce("sess-256k", 0, needleBlock, 64, headsKv, headDim, needleK, needleV));

        byte[] sinkBlob = new byte[numLayers * 8 * headsKv * slotBytes * 2];
        byte[] recentBlob = new byte[numLayers * 2048 * headsKv * slotBytes * 2];
        FillDeterministic(sinkBlob, 10);
        FillDeterministic(recentBlob, 20);

        Assert.True(store.TrySaveSessionManifest(
            "sess-256k", numLayers, headsKv, headDim, seqLen,
            sinkTokens: 8, recentStartPos: seqLen - 2048, recentTokenCount: 2048,
            index, sinkBlob, recentBlob));

        // Simulate cold process restart: new Glckv2PageStore + HorizonKvSession.TryResumeSession!
        var sw = Stopwatch.StartNew();
        var store2 = new Glckv2PageStore(dir, compat);
        bool resumed = HorizonKvSession.TryResumeSession("sess-256k", config, store2, out var resumedSession, out string? err);
        Assert.True(resumed, $"Resume failed: {err}");
        Assert.NotNull(resumedSession);

        // Immediately run sparse top-K needle selection on the resumed 256K session with ZERO re-prefill!
        Span<int> top32 = stackalloc int[32];
        int selected = resumedSession!.BoundingBoxIndex.SelectTopKBlocks(0, 0, needleQ, 32, 0, blocks, top32, queryIsPostRope: false);
        sw.Stop();

        resumedSession.Dispose();

        Assert.Equal(seqLen, resumedSession.SeqLen);
        Assert.Contains(needleBlock, top32.Slice(0, selected).ToArray());
        double resumeMs = sw.Elapsed.TotalMilliseconds;
        _output.WriteLine($"Phase 3 256K Instant Session Resume + First Sparse Lookup (no re-prefill): {resumeMs:F1} ms (gate < 2000 ms)");
        Assert.True(resumeMs < 2000.0, $"Expected 256K session resume < 2000 ms, took {resumeMs:F1} ms.");

        // Tampered manifest fails closed on CRC64
        string manifestPath = store2.GetSessionManifestPath("sess-256k");
        byte[] rawM = File.ReadAllBytes(manifestPath);
        rawM[120] ^= 0x10;
        File.WriteAllBytes(manifestPath, rawM);
        Assert.False(store2.TryLoadSessionManifest("sess-256k", out _, out string? badErr));
        Assert.Contains("CRC64", badErr, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Phase3_Pillar214_ColdMoEAndKvAsyncNvmeStreamingBenchmark()
    {
        string dir = Path.Combine(_tempDir, "phase3_bench_214");
        var res = AsyncNvmePagePool.RunColdStreamingBenchmark(
            directory: dir,
            pageBytes: 65_536,   // 64 KiB aligned cold page (KV page or MoE expert slab)
            totalPages: 128,     // 8 MiB cold slab
            readsPerStep: 16,
            steps: 15,
            hostLruBytes: 4L * 1024 * 1024);

        _output.WriteLine(
            $"Phase 3 / Pillar 2.14 Cold NVMe Streaming Bench (Windows local): backend={res.IoBackend}, " +
            $"elapsed={res.ElapsedMs:F1} ms, effective={res.EffectiveThroughputMBps:F1} MB/s, " +
            $"nvme={res.NvmeReadMBps:F1} MB/s, HostRAM LRU hit={res.RamCacheHitRate * 100.0:F1}%");

        Assert.True(res.EffectiveThroughputMBps > 0.0);
        Assert.True(res.RamCacheHitRate > 0.20, $"Expected pinned host RAM LRU hit rate > 20%, got {res.RamCacheHitRate * 100.0:F1}%.");
    }

    private static void FillDeterministic(byte[] buffer, int seed)
    {
        uint x = (uint)(seed * 0x9E3779B9u + 1u);
        for (int i = 0; i < buffer.Length; i++)
        {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            buffer[i] = (byte)x;
        }
    }

    private static float[] ComputeDenseTq3Attention(
        float[] qAll,
        float[,] kAll,
        float[,] vAll,
        int seqLen,
        int headsQ,
        int headsKv,
        int headDim,
        float scale)
    {
        int slotBytes = HorizonKvFormat.GetTurboQuant3SlotBytes(headDim);
        byte[] encK = new byte[seqLen * headsKv * slotBytes];
        byte[] encV = new byte[seqLen * headsKv * slotBytes];
        float[] tmpK = new float[headDim];
        float[] tmpV = new float[headDim];

        for (int t = 0; t < seqLen; t++)
        {
            for (int h = 0; h < headsKv; h++)
            {
                for (int d = 0; d < headDim; d++)
                {
                    tmpK[d] = kAll[t, h * headDim + d];
                    tmpV[d] = vAll[t, h * headDim + d];
                }
                int off = (t * headsKv + h) * slotBytes;
                HorizonKvFormat.EncodeTurboQuant3Vector(tmpK, encK.AsSpan(off, slotBytes), debiasKeyNorm: true);
                HorizonKvFormat.EncodeTurboQuant3Vector(tmpV, encV.AsSpan(off, slotBytes), debiasKeyNorm: false);
            }
        }

        float[] output = new float[headsQ * headDim];
        int groupSize = headsQ / headsKv;
        float[] qRot = new float[headDim];
        float[] acc = new float[headDim];

        for (int qh = 0; qh < headsQ; qh++)
        {
            int kvh = qh / groupSize;
            HorizonKvFormat.RotateForwardPi(qAll.AsSpan(qh * headDim, headDim), qRot, scale);
            Array.Clear(acc);
            float m = float.NegativeInfinity;
            float l = 0f;

            for (int t = 0; t < seqLen; t++)
            {
                int off = (t * headsKv + kvh) * slotBytes;
                float s = HorizonKvFormat.DotTurboQuant3Key(qRot, encK.AsSpan(off, slotBytes), headDim);
                float mNew = MathF.Max(m, s);
                float alpha = float.IsNegativeInfinity(m) ? 0f : MathF.Exp(m - mNew);
                float w = MathF.Exp(s - mNew);
                for (int d = 0; d < headDim; d++) acc[d] *= alpha;
                l = l * alpha + w;
                m = mNew;
                HorizonKvFormat.AccumulateTurboQuant3Value(encV.AsSpan(off, slotBytes), headDim, w, acc);
            }

            float invL = 1.0f / l;
            for (int d = 0; d < headDim; d++) acc[d] *= invL;
            HorizonKvFormat.RotateInversePiInPlace(acc);
            acc.CopyTo(output, qh * headDim);
        }

        return output;
    }

    private static float[] ComputeDenseFp32Attention(
        float[] qAll,
        float[,] kAll,
        float[,] vAll,
        int seqLen,
        int headsQ,
        int headsKv,
        int headDim,
        float scale)
    {
        float[] output = new float[headsQ * headDim];
        int groupSize = headsQ / headsKv;
        float[] scores = new float[seqLen];

        for (int qh = 0; qh < headsQ; qh++)
        {
            int kvh = qh / groupSize;
            float maxS = float.NegativeInfinity;
            for (int t = 0; t < seqLen; t++)
            {
                float dot = 0f;
                for (int d = 0; d < headDim; d++)
                    dot += qAll[qh * headDim + d] * kAll[t, kvh * headDim + d];
                float s = dot * scale;
                scores[t] = s;
                if (s > maxS) maxS = s;
            }

            float sumE = 0f;
            for (int t = 0; t < seqLen; t++)
            {
                scores[t] = MathF.Exp(scores[t] - maxS);
                sumE += scores[t];
            }

            float invSum = 1.0f / sumE;
            for (int t = 0; t < seqLen; t++)
            {
                float w = scores[t] * invSum;
                for (int d = 0; d < headDim; d++)
                    output[qh * headDim + d] += w * vAll[t, kvh * headDim + d];
            }
        }
        return output;
    }

    private static double CosineSimilarity(float[] a, float[] b)
    {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-12);
    }
}
