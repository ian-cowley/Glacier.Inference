namespace Glacier.Inference.Tests;

using System;
using System.Buffers.Binary;
using System.IO;
using System.Linq;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Xunit;

public sealed class TriAttentionTests
{
    private static TriAttentionSidecar CreateSampleSidecar(
        int layers = 2,
        int kvHeads = 2,
        int qHeads = 4,
        int headDim = 64,
        int ropeDim = 32,
        float rVal = 0.92f)
    {
        int freqCount = ropeDim / 2;
        var qCenter = new float[layers * kvHeads * ropeDim];
        var rFreq = new float[layers * kvHeads * freqCount];
        for (int l = 0; l < layers; l++)
        {
            for (int h = 0; h < kvHeads; h++)
            {
                int qBase = (l * kvHeads + h) * ropeDim;
                for (int i = 0; i < ropeDim; i++)
                {
                    qCenter[qBase + i] = ((i + h + l) % 3 == 0) ? 1.0f : -0.25f;
                }
                int rBase = (l * kvHeads + h) * freqCount;
                for (int f = 0; f < freqCount; f++)
                {
                    rFreq[rBase + f] = rVal;
                }
            }
        }
        return new TriAttentionSidecar(layers, kvHeads, qHeads, headDim, ropeDim, qCenter, rFreq);
    }

    private static void ApplyNeoxRopeInPlace(Span<float> vec, int pos, int ropeOffset, int ropeDim, float freqBase = 10000.0f)
    {
        int half = ropeDim / 2;
        for (int f = 0; f < half; f++)
        {
            float invFreq = 1.0f / MathF.Pow(freqBase, (float)(2 * f) / ropeDim);
            float theta = pos * invFreq;
            float c = MathF.Cos(theta);
            float s = MathF.Sin(theta);
            float x0 = vec[ropeOffset + f];
            float x1 = vec[ropeOffset + f + half];
            vec[ropeOffset + f] = x0 * c - x1 * s;
            vec[ropeOffset + f + half] = x0 * s + x1 * c;
        }
    }

    [Fact]
    public void Sidecar_BinaryAndJsonRoundTrip_PreservesGltria01Schema()
    {
        var original = CreateSampleSidecar(layers: 2, kvHeads: 2, qHeads: 8, headDim: 64, ropeDim: 32, rVal: 0.85f);
        string tmpDir = Path.Combine(Path.GetTempPath(), "glacier_triattention_test_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string binPath = Path.Combine(tmpDir, "model.triattention");
            string jsonPath = Path.Combine(tmpDir, "model.triattention.json");

            original.SaveBinary(binPath);
            original.SaveJson(jsonPath);

            byte[] raw = File.ReadAllBytes(binPath);
            Assert.Equal("GLTRIA01", Encoding.ASCII.GetString(raw, 0, 8));
            Assert.Equal(1u, BinaryPrimitives.ReadUInt32LittleEndian(raw.AsSpan(8, 4)));
            Assert.Equal(64 + original.QCenter.Length * 4 + original.RFreq.Length * 4, raw.Length);

            var fromBin = TriAttentionSidecar.Load(binPath);
            var fromJson = TriAttentionSidecar.Load(jsonPath);

            foreach (var loaded in new[] { fromBin, fromJson })
            {
                Assert.Equal(original.NumLayers, loaded.NumLayers);
                Assert.Equal(original.NumKvHeads, loaded.NumKvHeads);
                Assert.Equal(original.NumQHeads, loaded.NumQHeads);
                Assert.Equal(original.HeadDim, loaded.HeadDim);
                Assert.Equal(original.RopeDim, loaded.RopeDim);
                Assert.Equal(original.FreqCount, loaded.FreqCount);
                Assert.True(original.QCenter.Span.SequenceEqual(loaded.QCenter.Span));
                Assert.True(original.RFreq.Span.SequenceEqual(loaded.RFreq.Span));
            }
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void Sidecar_TryLoadFromGguf_ParsesTriAttentionKvKeys()
    {
        const int layers = 1;
        const int kvHeads = 2;
        const int qHeads = 4;
        const int headDim = 32;
        const int ropeDim = 16;
        var expected = CreateSampleSidecar(layers, kvHeads, qHeads, headDim, ropeDim, rVal: 0.77f);

        string tmpPath = Path.Combine(Path.GetTempPath(), "glacier_tria_gguf_" + Guid.NewGuid().ToString("N") + ".gguf");
        try
        {
            using (var ms = new MemoryStream())
            using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
            {
                bw.Write(0x46554747u); // "GGUF"
                bw.Write(3u);          // version 3
                bw.Write(0UL);         // tensorCount
                bw.Write(10UL);        // metadataCount

                void WriteStr(string s)
                {
                    byte[] b = Encoding.UTF8.GetBytes(s);
                    bw.Write((ulong)b.Length);
                    bw.Write(b);
                }

                void WriteU32(string k, uint v)
                {
                    WriteStr(k);
                    bw.Write((uint)GgufValueType.Uint32);
                    bw.Write(v);
                }

                void WriteF32Array(string k, ReadOnlySpan<float> arr)
                {
                    WriteStr(k);
                    bw.Write((uint)GgufValueType.Array);
                    bw.Write((uint)GgufValueType.Float32);
                    bw.Write((ulong)arr.Length);
                    for (int i = 0; i < arr.Length; i++) bw.Write(arr[i]);
                }

                WriteStr("general.architecture");
                bw.Write((uint)GgufValueType.String);
                WriteStr("qwen35");

                WriteU32("qwen35.block_count", layers);
                WriteU32("qwen35.attention.head_count", qHeads);
                WriteU32("qwen35.attention.head_count_kv", kvHeads);
                WriteU32("qwen35.attention.key_length", headDim);
                WriteU32("qwen35.rope.dimension_count", ropeDim);
                WriteU32("triattention.version", 1);
                WriteU32("triattention.rope_dim", ropeDim);
                WriteF32Array("triattention.q_center", expected.QCenter.Span);
                WriteF32Array("triattention.r_freq", expected.RFreq.Span);

                bw.Flush();
                File.WriteAllBytes(tmpPath, ms.ToArray());
            }

            using var gguf = GgufFile.Open(tmpPath);
            var loaded = TriAttentionSidecar.TryLoadFromGguf(gguf);
            Assert.NotNull(loaded);
            Assert.Equal(layers, loaded!.NumLayers);
            Assert.Equal(kvHeads, loaded.NumKvHeads);
            Assert.Equal(ropeDim, loaded.RopeDim);
            Assert.True(expected.QCenter.Span.SequenceEqual(loaded.QCenter.Span));
            Assert.True(expected.RFreq.Span.SequenceEqual(loaded.RFreq.Span));
        }
        finally
        {
            if (File.Exists(tmpPath)) File.Delete(tmpPath);
        }
    }

    [Fact]
    public void ScoreKey_PrefersTrigAlignedOverAntiAligned_AndSupportsPreVsPostRopeEquivalence()
    {
        const int headDim = 64;
        const int ropeDim = 64;
        var qCenter = new float[ropeDim];
        var rFreq = new float[ropeDim / 2];
        for (int i = 0; i < ropeDim; i++) qCenter[i] = (i % 2 == 0) ? 1.0f : 0.5f;
        Array.Fill(rFreq, 0.99f);

        var sidecar = new TriAttentionSidecar(1, 1, 1, headDim, ropeDim, qCenter, rFreq);
        var postOpt = new TriAttentionEvictionOptions { KeysArePostRope = true, IsNeox = true, ScaleBlendByRopeFraction = true };
        var preOpt = new TriAttentionEvictionOptions { KeysArePostRope = false, IsNeox = true, ScaleBlendByRopeFraction = true };
        var postEvictor = new TriAttentionEvictor(sidecar, postOpt);
        var preEvictor = new TriAttentionEvictor(sidecar, preOpt);

        const int currentPos = 50;
        const int keyPos = 12;

        float[] alignedPre = (float[])qCenter.Clone();
        float[] antiAlignedPre = qCenter.Select(v => -v).ToArray();
        float[] alignedPost = (float[])alignedPre.Clone();
        float[] antiAlignedPost = (float[])antiAlignedPre.Clone();
        ApplyNeoxRopeInPlace(alignedPost, keyPos, 0, ropeDim);
        ApplyNeoxRopeInPlace(antiAlignedPost, keyPos, 0, ropeDim);

        float sAlignedPre = preEvictor.ScoreKey(0, 0, currentPos, keyPos, alignedPre);
        float sAntiPre = preEvictor.ScoreKey(0, 0, currentPos, keyPos, antiAlignedPre);
        float sAlignedPost = postEvictor.ScoreKey(0, 0, currentPos, keyPos, alignedPost);
        float sAntiPost = postEvictor.ScoreKey(0, 0, currentPos, keyPos, antiAlignedPost);

        Assert.True(sAlignedPost > sAntiPost + 5.0f, $"Expected aligned ({sAlignedPost}) >> anti-aligned ({sAntiPost})");
        Assert.Equal(sAlignedPre, sAlignedPost, precision: 3);
        Assert.Equal(sAntiPre, sAntiPost, precision: 3);
    }

    [Fact]
    public void ScoreKey_NoPeAndPartialRopeMla_BlendsNormBackupAndRopeSlice()
    {
        const int headDim = 64;
        const int nopeOffset = 32;
        const int ropeDim = 32;
        var sidecar = CreateSampleSidecar(1, 1, 1, headDim, ropeDim, rVal: 0.95f);

        var nopeEvictor = new TriAttentionEvictor(sidecar, new TriAttentionEvictionOptions { RopeDim = 0 });
        float[] smallKey = new float[headDim];
        float[] largeKey = new float[headDim];
        Array.Fill(smallKey, 0.25f);
        Array.Fill(largeKey, 1.50f);

        float expectedSmallNorm = MathF.Sqrt(headDim * 0.25f * 0.25f);
        float expectedLargeNorm = MathF.Sqrt(headDim * 1.50f * 1.50f);
        Assert.Equal(expectedSmallNorm, nopeEvictor.ScoreKey(0, 0, 20, 5, smallKey), precision: 4);
        Assert.Equal(expectedLargeNorm, nopeEvictor.ScoreKey(0, 0, 20, 5, largeKey), precision: 4);

        var mlaEvictor = new TriAttentionEvictor(sidecar, new TriAttentionEvictionOptions
        {
            RopeDim = ropeDim,
            RopeOffset = nopeOffset,
            KeysArePostRope = true,
            ScaleBlendByRopeFraction = true
        });
        float[] alignedMla = new float[headDim];
        sidecar.GetQCenter(0, 0).CopyTo(alignedMla.AsSpan(nopeOffset));
        ApplyNeoxRopeInPlace(alignedMla, 10, nopeOffset, ropeDim);

        float[] orthoMla = new float[headDim];
        sidecar.GetQCenter(0, 0).CopyTo(orthoMla.AsSpan(nopeOffset));
        for (int i = nopeOffset; i < headDim; i++) orthoMla[i] = -orthoMla[i];
        ApplyNeoxRopeInPlace(orthoMla, 10, nopeOffset, ropeDim);

        float mlaAlignedScore = mlaEvictor.ScoreKey(0, 0, 40, 10, alignedMla);
        float mlaOrthoScore = mlaEvictor.ScoreKey(0, 0, 40, 10, orthoMla);
        Assert.True(mlaAlignedScore > mlaOrthoScore);
    }

    [Theory]
    [InlineData(KvCachePrecision.Fp32)]
    [InlineData(KvCachePrecision.Fp16)]
    [InlineData(KvCachePrecision.Fp8)]
    [InlineData(KvCachePrecision.Q8_0)]
    [InlineData(KvCachePrecision.Q4_0)]
    public void KVCache_EvictWithTriAttention_AcrossAllPrecisions_ProtectsSinkPrefixRecentAndNeedles(KvCachePrecision precision)
    {
        const int layers = 1;
        const int kvHeads = 2;
        const int headDim = 64;
        const int maxSeqLen = 64;
        const int sinkCount = 4;
        const int prefixLen = 10;
        const int recentWindow = 8;

        var sidecar = CreateSampleSidecar(layers, kvHeads, 4, headDim, headDim, rVal: 0.95f);
        var options = new TriAttentionEvictionOptions
        {
            SinkTokenCount = sinkCount,
            ProtectedPrefixLength = prefixLen,
            RecentWindowSize = recentWindow,
            KeysArePostRope = true,
            IsNeox = true,
            HeadAggregation = TriAttentionHeadAggregation.Max,
            AutoEvictTargetSlots = 48
        };
        var evictor = new TriAttentionEvictor(sidecar, options);

        using var cache = new KVCache(layers, kvHeads, headDim, maxSeqLen: maxSeqLen, precision: precision);
        cache.AttachTriAttention(evictor);

        var kVec = new float[kvHeads * headDim];
        var vVec = new float[kvHeads * headDim];
        int currentPos = 60;
        int needlePos = 18;

        // Fill positions 0..59 (< maxSeqLen).
        // Middle zone [10..51]: needlePos gets high-norm aligned key; others get anti-aligned tiny keys.
        for (int pos = 0; pos < currentPos; pos++)
        {
            for (int h = 0; h < kvHeads; h++)
            {
                var qSpan = sidecar.GetQCenter(0, h);
                int baseOff = h * headDim;
                float scale = (pos == needlePos) ? 2.5f : -0.35f;
                for (int d = 0; d < headDim; d++)
                {
                    kVec[baseOff + d] = qSpan[d] * scale;
                    vVec[baseOff + d] = (pos * 0.01f) + (d * 0.001f);
                }
                ApplyNeoxRopeInPlace(kVec.AsSpan(baseOff, headDim), pos, 0, headDim);
            }
            cache.Store(0, pos, kVec, vVec);
        }

        Assert.Equal(currentPos, cache.GetActiveSlotCount(0));

        // Evict to budget = 32 active slots.
        int evicted = cache.EvictWithTriAttention(0, currentPos: currentPos - 1, targetActiveSlots: 32);
        Assert.Equal(currentPos - 32, evicted);
        Assert.Equal(32, cache.GetActiveSlotCount(0));
        Assert.Equal(evicted, cache.GetEvictionCount(0));

        // Protected sink [0..4), prompt prefix [0..10), recent window [52..59], and aligned needle (18) must survive!
        Assert.False(cache.HasEvictedWithinPrefix(0, prefixLen));
        Assert.True(cache.GetMinEvictedPosition(0) >= prefixLen);

        var active = new int[32];
        int nActive = cache.GetActivePositions(0, active);
        Assert.Equal(32, nActive);

        for (int p = 0; p < prefixLen; p++)
            Assert.Contains(p, active);
        for (int p = currentPos - recentWindow; p < currentPos; p++)
            Assert.Contains(p, active);
        Assert.Contains(needlePos, active);

        // Verify auto-eviction lets us continue decoding past maxSeqLen (positions 60..75).
        for (int pos = currentPos; pos < 76; pos++)
        {
            Array.Fill(kVec, 0.5f);
            Array.Fill(vVec, 0.25f);
            cache.Store(0, pos, kVec, vVec);
        }

        Assert.True(cache.GetActiveSlotCount(0) <= maxSeqLen);
        float[] readBack = new float[headDim];
        cache.ReadKey(0, 0, needlePos, readBack);
        float needleNorm = MathF.Sqrt(readBack.Sum(x => x * x));
        Assert.True(needleNorm > 5.0f, $"Retained needle key vector should stay intact, got norm={needleNorm}");
    }
}
