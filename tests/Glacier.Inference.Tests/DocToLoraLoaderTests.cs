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
}
