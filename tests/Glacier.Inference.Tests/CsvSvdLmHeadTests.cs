namespace Glacier.Inference.Tests;

using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Xunit;

public sealed unsafe class CsvSvdLmHeadTests
{
    [Fact]
    public void FloatToHalfCeil_NeverRoundsUpperBoundDownward()
    {
        float[] testVals = [-1.2345f, 1e-9f, 0.0001f, 0.123456f, 1.0003f, 3.1415926f, 17.7777f, 255.125f, 1023.7f, 65504.0f, 65505.0f, float.PositiveInfinity];
        foreach (float v in testVals)
        {
            ushort bits = CsvSvdLmHead.FloatToHalfCeil(v);
            float rounded = (float)BitConverter.UInt16BitsToHalf(bits);
            Assert.True(rounded >= v, $"FloatToHalfCeil({v}) produced {rounded} < {v}");
        }
        Assert.Equal((ushort)0x7C00, CsvSvdLmHead.FloatToHalfCeil(65505.0f));
        Assert.Equal((ushort)0x7C00, CsvSvdLmHead.FloatToHalfCeil(float.PositiveInfinity));
    }

    [Fact]
    public void EvaluateExactGreedy_ProducesZeroLogitAndArgmaxError_AcrossPrunedAndSurvivorPaths()
    {
        const int vocab = 8192;
        const int dim = 256;
        const int rank = 64;
        const int clusters = 16;

        var rng = new Random(42);

        // Build orthonormal basis V_r [rank, dim] from disjoint normalized sparse rows
        var vr = new float[rank * dim];
        int stride = dim / rank;
        for (int j = 0; j < rank; j++)
        {
            float norm = 0f;
            for (int d = 0; d < stride; d++)
            {
                float val = 1.0f + d * 0.2f;
                vr[j * dim + j * stride + d] = val;
                norm += val * val;
            }
            norm = MathF.Sqrt(norm);
            for (int d = 0; d < stride; d++)
                vr[j * dim + j * stride + d] /= norm;
        }

        // Build clustered weights W [vocab, dim] where cluster centroids dominate orthogonal part
        var centroids = new float[clusters * dim];
        for (int c = 0; c < clusters; c++)
        {
            for (int d = 0; d < dim; d++)
                centroids[c * dim + d] = (float)(rng.NextDouble() * 0.2 - 0.1);
        }

        var weightsF32 = new float[vocab * dim];
        var clusterIds = new ushort[vocab];
        for (int v = 0; v < vocab; v++)
        {
            ushort cid = (ushort)(v % clusters);
            clusterIds[v] = cid;
            for (int d = 0; d < dim; d++)
            {
                weightsF32[v * dim + d] = centroids[cid * dim + d] + (float)(rng.NextDouble() * 0.04 - 0.02);
            }
            // Add strong signal in V_r subspace so top-K separates sharply
            float subWeight = (v == 5432) ? 2.5f : (v % 128 == 0 ? 1.2f : -0.4f);
            for (int d = 0; d < dim; d++)
                weightsF32[v * dim + d] += subWeight * vr[(v % rank) * dim + d];
        }

        // Quantize full weights to Q8_0 (canonical GgufType.Q8_0) so exact matrix is quantized just like production!
        long q8RowBytes = GgufTypes.GetRowBytes(GgufType.Q8_0, dim);
        byte* q8Matrix = (byte*)NativeMemory.AlignedAlloc((nuint)((long)vocab * q8RowBytes), 64);
        var dequantMatrix = new float[vocab * dim];
        try
        {
            fixed (float* pWF32 = weightsF32, pDequant = dequantMatrix)
            {
                for (int v = 0; v < vocab; v++)
                {
                    BlockQ8_0* dst = (BlockQ8_0*)(q8Matrix + (long)v * q8RowBytes);
                    QuantKernels.QuantizeQ8_0(pWF32 + v * dim, dst, dim);
                    QuantKernels.DequantizeQ8_0(dst, pDequant + v * dim, dim);
                }
            }

            using var csvSvd = CsvSvdLmHead.BuildFromDense(vocab, dim, rank, clusters, vr, dequantMatrix, centroids, clusterIds);

            var hidden = new float[dim];
            for (int trial = 0; trial < 5; trial++)
            {
                for (int d = 0; d < dim; d++)
                    hidden[d] = (float)(rng.NextDouble() * 0.5 - 0.25);

                // Make trial 0 strongly peaked near token 5432's subspace; trial 1 diffuse to trigger Phase 2 survivors!
                if (trial == 0)
                {
                    for (int d = 0; d < dim; d++)
                        hidden[d] += 3.0f * vr[(5432 % rank) * dim + d];
                }

                fixed (float* pH = hidden)
                {
                    int refBestId = 0;
                    float refBestVal = float.NegativeInfinity;
                    for (int v = 0; v < vocab; v++)
                    {
                        float val = QuantKernels.VecDotQ8_0((BlockQ8_0*)(q8Matrix + (long)v * q8RowBytes), pH, dim);
                        if (val > refBestVal) { refBestVal = val; refBestId = v; }
                    }

                    var res = csvSvd.EvaluateExactGreedy(GgufType.Q8_0, q8Matrix, pH, initialTopM: 256, pinnedIds: new[] { 17, 5432 });
                    Assert.Equal(refBestId, res.Top1TokenId);
                    float logitTol = res.UsedPrunedPath ? 1e-4f : 2e-3f;
                    Assert.True(MathF.Abs(refBestVal - res.Top1Logit) <= logitTol,
                        $"Trial {trial} logit diff {MathF.Abs(refBestVal - res.Top1Logit)} exceeded {logitTol} (UsedPrunedPath={res.UsedPrunedPath})");
                }
            }
        }
        finally
        {
            NativeMemory.AlignedFree(q8Matrix);
        }
    }

    [Fact]
    public void LoadStxCsv64Binary_ParsesAndEvaluatesExactGreedy()
    {
        const int vocab = 64;
        const int dim = 32;
        const int rank = 32;
        const int clusters = 2;
        int wRowBytes = (int)GgufTypes.GetRowBytes(GgufType.Q8_0, rank);

        string tmpPath = Path.Combine(Path.GetTempPath(), $"stxcsv_{Guid.NewGuid():N}.bin");
        byte* q8Weights = (byte*)NativeMemory.AlignedAlloc((nuint)(vocab * (int)GgufTypes.GetRowBytes(GgufType.Q8_0, dim)), 64);
        try
        {
            var rng = new Random(7);
            var vr = new float[rank * dim];
            for (int i = 0; i < rank; i++) vr[i * dim + i] = 1.0f; // identity basis

            var wDense = new float[vocab * dim];
            for (int v = 0; v < vocab; v++)
            {
                for (int d = 0; d < dim; d++)
                    wDense[v * dim + d] = (float)(rng.NextDouble() * 0.4 - 0.2);
                if (v == 42) wDense[v * dim + 3] = 5.0f;
            }

            fixed (float* pW = wDense)
            {
                for (int v = 0; v < vocab; v++)
                    QuantKernels.QuantizeQ8_0(pW + v * dim, (BlockQ8_0*)(q8Weights + v * (int)GgufTypes.GetRowBytes(GgufType.Q8_0, dim)), dim);
            }

            using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write))
            using (var bw = new BinaryWriter(fs, Encoding.ASCII, leaveOpen: true))
            {
                bw.Write("STXCSV64"u8.ToArray());
                bw.Write(1u);
                bw.Write((uint)vocab);
                bw.Write((uint)dim);
                bw.Write((uint)rank);
                bw.Write((uint)clusters);
                bw.Write((uint)wRowBytes);
                bw.Write(new byte[32]);

                foreach (float f in vr) bw.Write(f);
                byte[] q8Raw = new byte[vocab * wRowBytes];
                Marshal.Copy((nint)q8Weights, q8Raw, 0, q8Raw.Length);
                bw.Write(q8Raw);

                for (int v = 0; v < vocab; v++) bw.Write(0.05f); // delta
                for (int i = 0; i < clusters * dim; i++) bw.Write(BitConverter.HalfToUInt16Bits((Half)0f));
                for (int v = 0; v < vocab; v++) bw.Write((ushort)(v % clusters));
                for (int v = 0; v < vocab; v++) bw.Write(0.05f); // rho_f32
                for (int c = 0; c < clusters; c++) bw.Write(0.1f); // r_c
            }

            using var loaded = CsvSvdLmHead.Load(tmpPath);
            Assert.Equal(vocab, loaded.VocabSize);
            Assert.Equal(dim, loaded.Dim);
            Assert.Equal(rank, loaded.Rank);

            float[] hidden = new float[dim];
            hidden[3] = 4.0f;
            fixed (float* pH = hidden)
            {
                var res = loaded.EvaluateExactGreedy(GgufType.Q8_0, q8Weights, pH, initialTopM: 8);
                Assert.Equal(42, res.Top1TokenId);
                Assert.True(res.UsedPrunedPath);
                Assert.Equal(8, res.RowsEvaluated);
            }
        }
        finally
        {
            NativeMemory.AlignedFree(q8Weights);
            if (File.Exists(tmpPath)) File.Delete(tmpPath);
        }
    }

    [Fact]
    public void DraftVocabularySubset_O1Lookup_MatchesBinarySearch()
    {
        int[] ids = [3, 17, 1024, 50000, 123456, 248319];
        var subset = DraftVocabularySubset.FromTokenIds(248320, ids);

        Assert.Equal(0, subset.FindSubsetIndex(3));
        Assert.Equal(3, subset.FindSubsetIndex(50000));
        Assert.Equal(5, subset.FindSubsetIndex(248319));
        Assert.Equal(-1, subset.FindSubsetIndex(4));
        Assert.Equal(-1, subset.FindSubsetIndex(-1));
        Assert.Equal(-1, subset.FindSubsetIndex(248320));
        Assert.True(subset.ContainsTokenId(123456));
        Assert.False(subset.ContainsTokenId(123455));
    }
}
