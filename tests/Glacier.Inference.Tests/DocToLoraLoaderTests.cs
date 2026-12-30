using System;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Model;
using Xunit;

namespace Glacier.Inference.Tests;

public sealed class DocToLoraLoaderTests
{
    [Fact]
    public void SafeTensorsRoundTrip_MatchesExactReference_AndMeets500MsGate()
    {
        string dir = Directory.CreateTempSubdirectory("glacier_doc2lora_st_").FullName;
        try
        {
            const string baseSha = "abcdef0123456789";
            var synth = DocToLoraHypernetwork.CreateSynthetic(
                baseModelSha256: baseSha,
                layerCount: 2,
                hiddenDim: 32,
                inDim: 16,
                outDim: 16,
                rank: 4,
                alpha: 8.0f,
                projections: [LoraProjection.Q, LoraProjection.V],
                pooling: DocChunkPooling.Mean,
                seed: 77);

            string stPath = Path.Combine(dir, "hyper.safetensors");
            synth.SaveSafeTensors(stPath);

            var loaded = DocToLoraLoader.LoadSafeTensors(stPath, expectedBaseModelSha256: baseSha);
            Assert.Equal(2, loaded.LayerCount);
            Assert.Equal(4, loaded.Rank);
            Assert.Equal(32, loaded.HiddenDim);
            Assert.Equal(4, loaded.Heads.Count);

            int numChunks = 6;
            var chunks = new float[numChunks * 32];
            for (int i = 0; i < chunks.Length; i++) chunks[i] = MathF.Sin(i * 0.13f);

            var res = loaded.GenerateAdapter(chunks, numChunks, expectedBaseModelSha256: baseSha);
            Assert.True(res.ElapsedMs < DocToLoraHypernetworkSchema.ForwardPassLatencyGateMs,
                $"Doc-to-LoRA forward pass took {res.ElapsedMs:F2} ms >= 500 ms gate.");
            Assert.True(res.EstimatedAdapterBytes > 0);
            Assert.Equal(numChunks, res.NumChunks);

            // Validate adapter passes LoraAdapterBank finite/shape verification
            LoraAdapterBank.ValidateFiniteAndShapes(res.Adapter);

            // Compare layer 0 Q.A[0] against exact naive mean-pool + dot reference
            var h0 = loaded.Heads[0];
            float[] pooled = new float[32];
            for (int c = 0; c < numChunks; c++)
                for (int d = 0; d < 32; d++)
                    pooled[d] += chunks[c * 32 + d];
            for (int d = 0; d < 32; d++) pooled[d] /= numChunks;

            float refA0 = h0.Ba![0];
            for (int d = 0; d < 32; d++) refA0 += h0.Wa[d] * pooled[d];
            Assert.Equal(refA0, res.Adapter.GetProjections(0).Q.A![0], 1e-5f);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void PoolingModes_MaxAndLast_ProduceExpectedVectors()
    {
        float[] wa = new float[4 * 2]; // inDim=2, rank=2, hiddenDim=2 -> rowsA=4
        float[] wb = new float[4 * 2]; // rank=2, outDim=2, hiddenDim=2 -> rowsB=4
        wa[0] = 1f; // row 0 picks pooled[0]
        wa[3] = 1f; // row 1 picks pooled[1]
        var headMax = new DocToLoraProjectionHead(0, LoraProjection.Q, 2, 2, 2, 2, wa, null, wb, null);
        var netMax = new DocToLoraHypernetwork("sha", 2, 1, 2, 4f, DocChunkPooling.Max, [headMax]);
        var netLast = new DocToLoraHypernetwork("sha", 2, 1, 2, 4f, DocChunkPooling.Last, [headMax]);

        float[] chunks = [5f, -1f, 2f, 9f]; // chunk0=[5,-1], chunk1=[2,9]
        var maxRes = netMax.GenerateAdapter(chunks, 2);
        var lastRes = netLast.GenerateAdapter(chunks, 2);

        Assert.Equal(5f, maxRes.Adapter.GetProjections(0).Q.A![0], 1e-5f);
        Assert.Equal(9f, maxRes.Adapter.GetProjections(0).Q.A![1], 1e-5f);
        Assert.Equal(2f, lastRes.Adapter.GetProjections(0).Q.A![0], 1e-5f);
        Assert.Equal(9f, lastRes.Adapter.GetProjections(0).Q.A![1], 1e-5f);
    }

    [Fact]
    public void Guards_RejectBadSha_NonFiniteInputs_NonFiniteWeights_AndMalformedSafeTensors()
    {
        var net = DocToLoraHypernetwork.CreateSynthetic("expected-sha", 1, 8, 4, 4, 2, 4f);

        // SHA mismatch
        var validChunks = new float[16];
        Assert.Throws<InvalidOperationException>(() => net.GenerateAdapter(validChunks, 2, "other-sha"));

        // Misaligned chunks
        Assert.Throws<InvalidDataException>(() => net.GenerateAdapter(new float[15], 2));

        // NaN / Inf in input hidden states
        var nanChunks = new float[8];
        nanChunks[3] = float.NaN;
        Assert.Throws<InvalidDataException>(() => net.GenerateAdapter(nanChunks, 1));

        var infChunks = new float[8];
        infChunks[0] = float.NegativeInfinity;
        Assert.Throws<InvalidDataException>(() => net.GenerateAdapter(infChunks, 1));

        // Non-finite weight rejected on construction
        var badWa = new float[4 * 2 * 8];
        badWa[5] = float.NaN;
        Assert.Throws<InvalidDataException>(() =>
            new DocToLoraProjectionHead(0, LoraProjection.Q, 4, 4, 2, 8, badWa, null, new float[2 * 4 * 8], null));

        // Invalid rank (> MaxRank or <= 0)
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new DocToLoraProjectionHead(0, LoraProjection.Q, 4, 4, 0, 8, new float[1], null, new float[1], null));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new DocToLoraProjectionHead(0, LoraProjection.Q, 4, 4, DocToLoraHypernetworkSchema.MaxRank + 1, 8, new float[1], null, new float[1], null));

        // SafeTensors missing paired tensor or bad format metadata
        string dir = Directory.CreateTempSubdirectory("glacier_doc2lora_bad_").FullName;
        try
        {
            string badPath = Path.Combine(dir, "bad.safetensors");
            net.SaveSafeTensors(badPath);
            Assert.Throws<InvalidOperationException>(() => DocToLoraLoader.LoadSafeTensors(badPath, expectedBaseModelSha256: "wrong"));

            // Write SafeTensors with wrong format id
            string header = "{\"__metadata__\":{\"doc2lora.format\":\"wrong-v0\"}}";
            byte[] hb = System.Text.Encoding.UTF8.GetBytes(header);
            string badFmtPath = Path.Combine(dir, "bad_fmt.safetensors");
            using (var fs = File.Create(badFmtPath))
            {
                fs.Write(MemoryMarshal.AsBytes(stackalloc ulong[] { (ulong)hb.Length }));
                fs.Write(hb);
            }
            Assert.Throws<InvalidDataException>(() => DocToLoraLoader.LoadSafeTensors(badFmtPath));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void GgufRoundTrip_AndGuards_MatchExactReference_AndRejectInvalidInputs()
    {
        string dir = Directory.CreateTempSubdirectory("glacier_doc2lora_gguf_").FullName;
        try
        {
            const string baseSha = "fedcba9876543210";
            const int hiddenDim = 8;
            const int inDim = 4;
            const int outDim = 6;
            const int rank = 2;
            const float alpha = 4.0f;
            int rowsA = inDim * rank;
            int rowsB = rank * outDim;

            var wa = new float[rowsA * hiddenDim];
            var wb = new float[rowsB * hiddenDim];
            var ba = new float[rowsA];
            var bb = new float[rowsB];
            for (int i = 0; i < wa.Length; i++) wa[i] = 0.02f * ((i % 7) - 3);
            for (int i = 0; i < wb.Length; i++) wb[i] = 0.03f * ((i % 5) - 2);
            for (int i = 0; i < ba.Length; i++) ba[i] = 0.01f * (i + 1);
            for (int i = 0; i < bb.Length; i++) bb[i] = -0.005f * (i + 1);

            string ggufPath = Path.Combine(dir, "hyper.gguf");
            WriteSyntheticDocToLoraGguf(
                ggufPath,
                DocToLoraHypernetworkSchema.FormatId,
                baseSha,
                hiddenDim,
                layerCount: 1,
                rank,
                alpha,
                pooling: "mean",
                tensors:
                [
                    (DocToLoraHypernetworkSchema.TensorNameWa(0, LoraProjection.Q), [hiddenDim, (ulong)rowsA], wa),
                    (DocToLoraHypernetworkSchema.TensorNameBa(0, LoraProjection.Q), [(ulong)rowsA], ba),
                    (DocToLoraHypernetworkSchema.TensorNameWb(0, LoraProjection.Q), [hiddenDim, (ulong)rowsB], wb),
                    (DocToLoraHypernetworkSchema.TensorNameBb(0, LoraProjection.Q), [(ulong)rowsB], bb)
                ]);

            var loaded = DocToLoraLoader.LoadGguf(ggufPath, expectedBaseModelSha256: baseSha);
            Assert.Equal(1, loaded.LayerCount);
            Assert.Equal(rank, loaded.Rank);
            Assert.Equal(hiddenDim, loaded.HiddenDim);
            Assert.Single(loaded.Heads);
            Assert.Equal(inDim, loaded.Heads[0].InDim);
            Assert.Equal(outDim, loaded.Heads[0].OutDim);

            float[] chunks = new float[2 * hiddenDim];
            for (int i = 0; i < chunks.Length; i++) chunks[i] = MathF.Cos(i * 0.25f);
            var res = loaded.GenerateAdapter(chunks, 2, expectedBaseModelSha256: baseSha);
            Assert.True(res.ElapsedMs < DocToLoraHypernetworkSchema.ForwardPassLatencyGateMs);
            LoraAdapterBank.ValidateFiniteAndShapes(res.Adapter);

            float refA0 = ba[0];
            for (int d = 0; d < hiddenDim; d++)
            {
                float pooledD = 0.5f * (chunks[d] + chunks[hiddenDim + d]);
                refA0 += wa[d] * pooledD;
            }
            Assert.Equal(refA0, res.Adapter.GetProjections(0).Q.A![0], 1e-5f);

            // Base SHA mismatch
            Assert.Throws<InvalidOperationException>(() => DocToLoraLoader.LoadGguf(ggufPath, expectedBaseModelSha256: "wrong-sha"));

            // Wrong format metadata
            string badFmtPath = Path.Combine(dir, "bad_fmt.gguf");
            WriteSyntheticDocToLoraGguf(badFmtPath, "wrong-fmt", baseSha, hiddenDim, 1, rank, alpha, "mean",
                [(DocToLoraHypernetworkSchema.TensorNameWa(0, LoraProjection.Q), [hiddenDim, (ulong)rowsA], wa)]);
            Assert.Throws<InvalidDataException>(() => DocToLoraLoader.LoadGguf(badFmtPath));

            // Rows not divisible by rank
            string badShapePath = Path.Combine(dir, "bad_shape.gguf");
            WriteSyntheticDocToLoraGguf(badShapePath, DocToLoraHypernetworkSchema.FormatId, baseSha, hiddenDim, 1, rank, alpha, "mean",
                [
                    (DocToLoraHypernetworkSchema.TensorNameWa(0, LoraProjection.Q), [hiddenDim, 5], new float[5 * hiddenDim]),
                    (DocToLoraHypernetworkSchema.TensorNameWb(0, LoraProjection.Q), [hiddenDim, (ulong)rowsB], wb)
                ]);
            Assert.Throws<InvalidDataException>(() => DocToLoraLoader.LoadGguf(badShapePath));

            // Non-finite weight in GGUF rejected
            var nanWa = (float[])wa.Clone();
            nanWa[2] = float.NaN;
            string nanPath = Path.Combine(dir, "nan.gguf");
            WriteSyntheticDocToLoraGguf(nanPath, DocToLoraHypernetworkSchema.FormatId, baseSha, hiddenDim, 1, rank, alpha, "mean",
                [
                    (DocToLoraHypernetworkSchema.TensorNameWa(0, LoraProjection.Q), [hiddenDim, (ulong)rowsA], nanWa),
                    (DocToLoraHypernetworkSchema.TensorNameWb(0, LoraProjection.Q), [hiddenDim, (ulong)rowsB], wb)
                ]);
            Assert.Throws<InvalidDataException>(() => DocToLoraLoader.LoadGguf(nanPath));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static void WriteSyntheticDocToLoraGguf(
        string path,
        string formatId,
        string baseSha,
        int hiddenDim,
        int layerCount,
        int rank,
        float alpha,
        string pooling,
        (string Name, ulong[] Dims, float[] Data)[] tensors)
    {
        static void WriteGgufString(BinaryWriter bw, string value)
        {
            byte[] bytes = System.Text.Encoding.UTF8.GetBytes(value);
            bw.Write((ulong)bytes.Length);
            bw.Write(bytes);
        }
        static void WriteKvString(BinaryWriter bw, string key, string value)
        {
            WriteGgufString(bw, key);
            bw.Write(8u); // GGUF_TYPE_STRING
            WriteGgufString(bw, value);
        }
        static void WriteKvUInt32(BinaryWriter bw, string key, uint value)
        {
            WriteGgufString(bw, key);
            bw.Write(4u); // GGUF_TYPE_UINT32
            bw.Write(value);
        }
        static void WriteKvFloat32(BinaryWriter bw, string key, float value)
        {
            WriteGgufString(bw, key);
            bw.Write(6u); // GGUF_TYPE_FLOAT32
            bw.Write(value);
        }

        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs);
        bw.Write(0x46554747u); // 'GGUF'
        bw.Write(3u);          // version 3
        bw.Write((ulong)tensors.Length);
        bw.Write(7UL);         // kv count

        WriteKvString(bw, DocToLoraHypernetworkSchema.MetaFormat, formatId);
        WriteKvString(bw, DocToLoraHypernetworkSchema.MetaBaseModelSha256, baseSha);
        WriteKvUInt32(bw, DocToLoraHypernetworkSchema.MetaHiddenDim, (uint)hiddenDim);
        WriteKvUInt32(bw, DocToLoraHypernetworkSchema.MetaLayerCount, (uint)layerCount);
        WriteKvUInt32(bw, DocToLoraHypernetworkSchema.MetaRank, (uint)rank);
        WriteKvFloat32(bw, DocToLoraHypernetworkSchema.MetaAlpha, alpha);
        WriteKvString(bw, DocToLoraHypernetworkSchema.MetaChunkPool, pooling);

        ulong offset = 0;
        foreach (var (name, dims, data) in tensors)
        {
            WriteGgufString(bw, name);
            bw.Write((uint)dims.Length);
            foreach (ulong d in dims) bw.Write(d);
            bw.Write(0u); // GGML_TYPE_F32
            bw.Write(offset);
            offset = (offset + (ulong)data.LongLength * sizeof(float) + 31UL) & ~31UL;
        }

        long pos = fs.Position;
        long aligned = (pos + 31L) & ~31L;
        for (long p = pos; p < aligned; p++) bw.Write((byte)0);

        foreach (var (_, _, data) in tensors)
        {
            byte[] bytes = MemoryMarshal.AsBytes(data.AsSpan()).ToArray();
            bw.Write(bytes);
            long rem = bytes.LongLength % 32L;
            if (rem != 0)
            {
                for (long p = rem; p < 32L; p++) bw.Write((byte)0);
            }
        }
    }
}
