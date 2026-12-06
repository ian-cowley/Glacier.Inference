namespace Glacier.Inference.Benchmarks;

using System;
using System.Runtime.InteropServices;
using BenchmarkDotNet.Attributes;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;

[MemoryDiagnoser]
public unsafe class AlgoAfterBenchmarks : IDisposable
{
    private const int AlignedDim = 3072; // divisible by BOTH 256 (Q2_K) and 96 (T-MAC)!
    private const int QuantRows = 512;

    private PromptLookupDraftProvider _lookupInc128K = null!;
    private int[] _draftOut = null!;

    private float[] _x = null!;
    private float[] _y = null!;
    private byte* _q2kMatrix;
    private byte* _tmacPacked;
    private float* _tmacScales;

    private const int Vocab248K = 248320;
    private const int Vocab151K = 151936;
    private const int LmDim = 256;
    private const int LmRank = 64;
    private const int LmClusters = 32;
    private byte* _fullQ8Weights248K;
    private byte* _fullQ8Weights151K;
    private float[] _lmHidden = null!;
    private float[] _fullLogitsOut = null!;
    private CsvSvdLmHead _csvSvd248K = null!;
    private CsvSvdLmHead _csvSvd151K = null!;

    private KVCache _kvQ8 = null!;
    private TriAttentionEvictor _triaEvictor = null!;
    private int[] _kvPositions = null!;
    private float[] _kvScores = null!;

    [GlobalSetup]
    public void Setup()
    {
        _draftOut = new int[8];
        _lookupInc128K = new PromptLookupDraftProvider(minMatchLength: 3, maxMatchLength: 12);
        var hist = new int[131072];
        for (int i = 0; i < hist.Length; i++) hist[i] = unchecked((int)((long)i * 2654435761L) & 0x3FFFF);
        int mid = hist.Length / 4;
        for (int k = 0; k < 8; k++) hist[mid + k] = 9000 + k;
        for (int k = 0; k < 4; k++) hist[hist.Length - 4 + k] = 9000 + k;
        _lookupInc128K.SyncHistory(hist);

        _x = new float[AlignedDim];
        _y = new float[QuantRows];
        for (int i = 0; i < AlignedDim; i++) _x[i] = ((i % 13) - 6) * 0.1f;

        int q2kRowBytes = (int)GgufTypes.GetRowBytes(GgufType.Q2_K, AlignedDim);
        _q2kMatrix = (byte*)NativeMemory.AlignedAlloc((nuint)((long)QuantRows * q2kRowBytes), 64);
        var rng = new Random(42);
        var f32W = new float[QuantRows * AlignedDim];
        for (int i = 0; i < f32W.Length; i++) f32W[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int r = 0; r < QuantRows; r++)
        {
            var blk = (BlockQ2_K*)(_q2kMatrix + (long)r * q2kRowBytes);
            for (int b = 0; b < AlignedDim / 256; b++)
            {
                blk[b].Delta = (Half)0.25f;
                blk[b].DeltaMin = (Half)0.125f;
                for (int s = 0; s < 16; s++) blk[b].Scales[s] = (byte)(0x21 + (s & 3));
                for (int q = 0; q < 64; q++) blk[b].Qs[q] = (byte)((r + b + q * 37) & 0xFF);
            }
        }

        int nTiles = QuantRows / 64;
        int nGroups = AlignedDim / 96;
        _tmacPacked = (byte*)NativeMemory.AlignedAlloc((nuint)(nTiles * nGroups * 8 * 192), 64);
        _tmacScales = (float*)NativeMemory.AlignedAlloc((nuint)(nTiles * nGroups * 64 * sizeof(float)), 64);
        fixed (float* pf = f32W)
        {
            QuantKernels.PackTMac2Bit(pf, QuantRows, AlignedDim, _tmacPacked, _tmacScales);
        }

        // CSV-SVD exactness + latency benchmarks on 151K and 248K vocabs
        var s151 = BuildSyntheticCsvSvd(Vocab151K, LmDim, LmRank, LmClusters, rng);
        _csvSvd151K = s151.Head;
        _fullQ8Weights151K = (byte*)s151.Q8Weights;
        var s248 = BuildSyntheticCsvSvd(Vocab248K, LmDim, LmRank, LmClusters, rng);
        _csvSvd248K = s248.Head;
        _fullQ8Weights248K = (byte*)s248.Q8Weights;
        _lmHidden = new float[LmDim];
        _lmHidden[0] = 3.5f;
        for (int d = 1; d < LmDim; d++) _lmHidden[d] = (float)(rng.NextDouble() * 0.2 - 0.1);
        _fullLogitsOut = new float[Vocab248K];

        // TriAttention KV eviction scoring benchmark (2048 positions, Q8_0)
        var qCenter = new float[2 * 64];
        var rFreq = new float[2 * 32];
        Array.Fill(qCenter, 0.5f);
        Array.Fill(rFreq, 0.9f);
        var sidecar = new TriAttentionSidecar(1, 2, 4, 64, 64, qCenter, rFreq);
        _triaEvictor = new TriAttentionEvictor(sidecar, new TriAttentionEvictionOptions { KeysArePostRope = true });
        _kvQ8 = new KVCache(1, 2, 64, maxSeqLen: 2048, precision: KvCachePrecision.Q8_0);
        var kvVec = new float[2 * 64];
        Array.Fill(kvVec, 0.4f);
        for (int p = 0; p < 2048; p++) _kvQ8.Store(0, p, kvVec, kvVec);
        _kvPositions = new int[2048];
        for (int p = 0; p < 2048; p++) _kvPositions[p] = p;
        _kvScores = new float[2048];
    }

    private static (CsvSvdLmHead Head, nint Q8Weights) BuildSyntheticCsvSvd(int vocab, int dim, int rank, int clusters, Random rng)
    {
        var vr = new float[rank * dim];
        int stride = dim / rank;
        for (int j = 0; j < rank; j++)
        {
            float norm = 0f;
            for (int d = 0; d < stride; d++)
            {
                vr[j * dim + j * stride + d] = 1.0f;
                norm += 1.0f;
            }
            norm = MathF.Sqrt(norm);
            for (int d = 0; d < stride; d++) vr[j * dim + j * stride + d] /= norm;
        }

        var centroids = new float[clusters * dim];
        for (int i = 0; i < centroids.Length; i++) centroids[i] = (float)(rng.NextDouble() * 0.1 - 0.05);

        long rowBytes = GgufTypes.GetRowBytes(GgufType.Q8_0, dim);
        byte* q8 = (byte*)NativeMemory.AlignedAlloc((nuint)((long)vocab * rowBytes), 64);
        var wDense = new float[vocab * dim];
        var clusterIds = new ushort[vocab];
        for (int v = 0; v < vocab; v++)
        {
            ushort cid = (ushort)(v % clusters);
            clusterIds[v] = cid;
            for (int d = 0; d < dim; d++)
                wDense[v * dim + d] = centroids[cid * dim + d] + (float)(rng.NextDouble() * 0.02 - 0.01);
            if (v == vocab / 2) wDense[v * dim + 0] += 4.0f;
        }

        fixed (float* pw = wDense)
        {
            for (int v = 0; v < vocab; v++)
            {
                BlockQ8_0* dst = (BlockQ8_0*)(q8 + (long)v * rowBytes);
                QuantKernels.QuantizeQ8_0(pw + (long)v * dim, dst, dim);
                QuantKernels.DequantizeQ8_0(dst, pw + (long)v * dim, dim);
            }
        }

        var head = CsvSvdLmHead.BuildFromDense(vocab, dim, rank, clusters, vr, wDense, centroids, clusterIds);
        return (head, (nint)q8);
    }

    [Benchmark]
    public int PromptLookup_128K_IncrementalO1()
        => _lookupInc128K.LookupIncremental(4, _draftOut, allow3Gram: false, allow2Gram: false, out _);

    [Benchmark]
    public void MatVecMul_Q2_K_Generic_512x3072()
    {
        fixed (float* px = _x, py = _y)
            QuantKernels.MatVecMul(GgufType.Q2_K, _q2kMatrix, px, py, AlignedDim, QuantRows);
    }

    [Benchmark]
    public void MatVecMul_Q2_K_New_512x3072()
    {
        fixed (float* px = _x, py = _y)
            QuantKernels.MatVecMulQ2_K((BlockQ2_K*)_q2kMatrix, px, py, AlignedDim, QuantRows);
    }

    [Benchmark]
    public void TMacVbmiGemv2Bit_512x3072()
    {
        fixed (float* px = _x, py = _y)
            QuantKernels.TMacVbmiGemv2Bit(_tmacPacked, _tmacScales, px, py, QuantRows, AlignedDim);
    }

    [Benchmark]
    public int FullLmHead_Q8_248K_Argmax()
    {
        fixed (float* ph = _lmHidden, pl = _fullLogitsOut)
        {
            QuantKernels.MatVecMul(GgufType.Q8_0, _fullQ8Weights248K, ph, pl, LmDim, Vocab248K);
            int best = 0;
            float bestVal = float.NegativeInfinity;
            for (int i = 0; i < Vocab248K; i++)
                if (pl[i] > bestVal) { bestVal = pl[i]; best = i; }
            return best;
        }
    }

    [Benchmark]
    public CsvSvdEvalResult CsvSvdLmHead_151K_ExactGreedy()
    {
        fixed (float* ph = _lmHidden)
            return _csvSvd151K.EvaluateExactGreedy(GgufType.Q8_0, _fullQ8Weights151K, ph, initialTopM: 2048);
    }

    [Benchmark]
    public CsvSvdEvalResult CsvSvdLmHead_248K_ExactGreedy()
    {
        fixed (float* ph = _lmHidden)
            return _csvSvd248K.EvaluateExactGreedy(GgufType.Q8_0, _fullQ8Weights248K, ph, initialTopM: 2048);
    }

    [Benchmark]
    public void TriAttention_Score2048Positions_Q8_0()
    {
        _triaEvictor.ScoreHeadPositions(_kvQ8, 0, 0, 2048, _kvPositions, _kvScores);
    }

    public void Dispose()
    {
        _lookupInc128K?.Dispose();
        if (_q2kMatrix != null) NativeMemory.AlignedFree(_q2kMatrix);
        if (_tmacPacked != null) NativeMemory.AlignedFree(_tmacPacked);
        if (_tmacScales != null) NativeMemory.AlignedFree(_tmacScales);
        if (_fullQ8Weights151K != null) NativeMemory.AlignedFree(_fullQ8Weights151K);
        if (_fullQ8Weights248K != null) NativeMemory.AlignedFree(_fullQ8Weights248K);
        _csvSvd151K?.Dispose();
        _csvSvd248K?.Dispose();
        _kvQ8?.Dispose();
    }
}
