namespace Glacier.Inference.Benchmarks;

using System;
using System.IO;
using System.Runtime.InteropServices;
using BenchmarkDotNet.Attributes;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Quant;

[MemoryDiagnoser]
public unsafe class AlgoBaselineBenchmarks : IDisposable
{
    // --- PromptLookup params ---
    private int[] _tokens4KHit = null!;
    private int[] _tokens32KHit = null!;
    private int[] _tokens128KHit = null!;
    private int[] _tokens4KMiss = null!;
    private int[] _tokens32KMiss = null!;
    private int[] _tokens128KMiss = null!;
    private int[] _draftOut = null!;
    private PromptLookupDraftProvider _lookup = null!;

    // --- Ternary / Q2_K params ---
    private const int QuantDim = 3584;
    private const int QuantRows = 512;
    private float[] _x = null!;
    private float[] _y = null!;
    private byte[] _ternaryRow = null!;
    private byte[] _q2kRow = null!;
    private byte[] _q2kMatrix = null!;

    // --- Shortlist params ---
    private const int FullVocab = 248320;
    private const int ShortlistSize = 16384;
    private const int LmHeadDim = 2048;
    private DraftVocabularySubset _subset = null!;
    private PackedDraftOutputHead _packedHead = null!;
    private byte* _fullLmHeadQ4K;
    private float[] _hidden = null!;
    private int[] _probeIds = null!;

    // --- Mmap prefetch params ---
    private string _tempFile = null!;
    private MmapWeightBank _mmapBank = null!;
    private int[] _prefetchExperts = null!;

    [GlobalSetup]
    public void Setup()
    {
        _draftOut = new int[8];
        _lookup = new PromptLookupDraftProvider(minMatchLength: 2, maxMatchLength: 4);

        _tokens4KHit = BuildHistory(4096, includeHit: true);
        _tokens32KHit = BuildHistory(32768, includeHit: true);
        _tokens128KHit = BuildHistory(131072, includeHit: true);
        _tokens4KMiss = BuildHistory(4096, includeHit: false);
        _tokens32KMiss = BuildHistory(32768, includeHit: false);
        _tokens128KMiss = BuildHistory(131072, includeHit: false);

        _x = new float[QuantDim];
        _y = new float[QuantRows];
        for (int i = 0; i < QuantDim; i++) _x[i] = ((i % 13) - 6) * 0.1f;

        int ternaryRowBytes = (int)GgufTypes.GetRowBytes(GgufType.Ternary_1_58, QuantDim);
        _ternaryRow = new byte[ternaryRowBytes];
        fixed (byte* pT = _ternaryRow)
        {
            var pb = (BlockTernary256*)pT;
            for (int b = 0; b < QuantDim / 256; b++)
            {
                pb[b].Delta = (Half)0.5f;
                for (int j = 0; j < 64; j++) pb[b].Qs[j] = (byte)((b * 17 + j * 37) & 0xFF);
            }
        }

        int q2kRowBytes = (int)GgufTypes.GetRowBytes(GgufType.Q2_K, QuantDim);
        _q2kRow = new byte[q2kRowBytes];
        _q2kMatrix = new byte[QuantRows * q2kRowBytes];
        fixed (byte* pQ2 = _q2kRow, pM2 = _q2kMatrix)
        {
            var pb = (BlockQ2_K*)pQ2;
            for (int b = 0; b < QuantDim / 256; b++)
            {
                pb[b].Delta = (Half)0.25f;
                pb[b].DeltaMin = (Half)0.125f;
                for (int s = 0; s < 16; s++) pb[b].Scales[s] = (byte)(0x21 + (s & 3));
                for (int q = 0; q < 64; q++) pb[b].Qs[q] = (byte)((b + q * 53) & 0xFF);
            }
            for (int r = 0; r < QuantRows; r++)
            {
                Buffer.MemoryCopy(pQ2, pM2 + (long)r * q2kRowBytes, q2kRowBytes, q2kRowBytes);
            }
        }

        // Shortlist 16K x 2048 Q4_K
        int[] subsetIds = new int[ShortlistSize];
        for (int i = 0; i < ShortlistSize; i++) subsetIds[i] = i * 15;
        _subset = DraftVocabularySubset.FromTokenIds(FullVocab, subsetIds);

        long lmRowBytes = GgufTypes.GetRowBytes(GgufType.Q4_K, LmHeadDim);
        // Only allocate rows up to max subset id + 1 to keep benchmark setup compact, or full vocab?
        // 248320 * 1152 = 286 MB: allocate full 248320 rows so random token probes are realistic
        long totalLmBytes = (long)FullVocab * lmRowBytes;
        _fullLmHeadQ4K = (byte*)NativeMemory.AllocZeroed((nuint)totalLmBytes);
        for (int i = 0; i < ShortlistSize; i++)
        {
            int tid = subsetIds[i];
            BlockQ4_K* row = (BlockQ4_K*)(_fullLmHeadQ4K + (long)tid * lmRowBytes);
            for (int b = 0; b < LmHeadDim / 256; b++)
            {
                row[b].Delta = (Half)0.05f;
                row[b].DeltaMin = (Half)0.02f;
                row[b].Scales[0] = 3;
                row[b].Qs[0] = (byte)(i & 0xFF);
            }
        }
        _packedHead = new PackedDraftOutputHead(GgufType.Q4_K, _fullLmHeadQ4K, LmHeadDim, FullVocab, _subset);
        _hidden = new float[LmHeadDim];
        for (int i = 0; i < LmHeadDim; i++) _hidden[i] = ((i % 9) - 4) * 0.05f;

        _probeIds = new int[1024];
        for (int i = 0; i < _probeIds.Length; i++) _probeIds[i] = (i * 15) % FullVocab;

        // MmapWeightBank prefetch benchmark (128 experts x 128 KB)
        _tempFile = Path.Combine(Path.GetTempPath(), $"glacier_bench_{Guid.NewGuid():N}.gmoe");
        MmapWeightBank.CreateFile(_tempFile, numLayers: 2, numExperts: 64, expertRawBytes: 128 * 1024, pageAlignment: 4096);
        _mmapBank = new MmapWeightBank(_tempFile);
        _prefetchExperts = new int[16];
        for (int i = 0; i < 16; i++) _prefetchExperts[i] = i * 3;
    }

    private static int[] BuildHistory(int length, bool includeHit)
    {
        var arr = new int[length];
        for (int i = 0; i < length; i++)
        {
            // Unique non-repeating hash-like sequence except at match point
            arr[i] = unchecked((int)((long)i * 2654435761L) & 0x3FFFF);
        }
        if (includeHit && length >= 16)
        {
            // Place a 4-gram match near the middle (worst case for backward scan if at start, typical if at 25%)
            int pos = length / 4;
            arr[pos + 0] = 9001;
            arr[pos + 1] = 9002;
            arr[pos + 2] = 9003;
            arr[pos + 3] = 9004;
            arr[pos + 4] = 9005;
            arr[pos + 5] = 9006;
            arr[pos + 6] = 9007;
            arr[pos + 7] = 9008;

            arr[length - 4] = 9001;
            arr[length - 3] = 9002;
            arr[length - 2] = 9003;
            arr[length - 1] = 9004;
        }
        return arr;
    }

    [Benchmark] public int PromptLookup_4K_Hit() => _lookup.Draft(_tokens4KHit, 4, _draftOut);
    [Benchmark] public int PromptLookup_32K_Hit() => _lookup.Draft(_tokens32KHit, 4, _draftOut);
    [Benchmark] public int PromptLookup_128K_Hit() => _lookup.Draft(_tokens128KHit, 4, _draftOut);

    [Benchmark] public int PromptLookup_4K_Miss() => _lookup.Draft(_tokens4KMiss, 4, _draftOut);
    [Benchmark] public int PromptLookup_32K_Miss() => _lookup.Draft(_tokens32KMiss, 4, _draftOut);
    [Benchmark] public int PromptLookup_128K_Miss() => _lookup.Draft(_tokens128KMiss, 4, _draftOut);

    [Benchmark]
    public float VecDot_Ternary256_3584()
    {
        fixed (byte* pW = _ternaryRow)
        fixed (float* pX = _x)
            return QuantKernels.VecDotTernary256((BlockTernary256*)pW, pX, QuantDim);
    }

    [Benchmark]
    public float VecDot_Q2_K_3584()
    {
        fixed (byte* pW = _q2kRow)
        fixed (float* pX = _x)
            return QuantKernels.VecDotQ2_K((BlockQ2_K*)pW, pX, QuantDim);
    }

    [Benchmark]
    public void MatVecMul_Q2_K_512x3584()
    {
        fixed (byte* pW = _q2kMatrix)
        fixed (float* pX = _x, pY = _y)
            QuantKernels.MatVecMul(GgufType.Q2_K, pW, pX, pY, QuantDim, QuantRows);
    }

    [Benchmark]
    public int DraftSubset_SampleGreedy_16Kx2048()
    {
        fixed (float* pH = _hidden)
            return _packedHead.SampleGreedy(pH);
    }

    [Benchmark]
    public int DraftSubset_FindIndex_1024Probes()
    {
        int acc = 0;
        for (int i = 0; i < _probeIds.Length; i++)
            acc += _subset.FindSubsetIndex(_probeIds[i]);
        return acc;
    }

    [Benchmark]
    public void MmapBank_Prefetch16Experts()
    {
        _mmapBank.PrefetchRange(0, _prefetchExperts);
    }

    public void Dispose()
    {
        _lookup?.Dispose();
        _packedHead?.Dispose();
        if (_fullLmHeadQ4K != null)
        {
            NativeMemory.Free(_fullLmHeadQ4K);
            _fullLmHeadQ4K = null;
        }
        _mmapBank?.Dispose();
        try { if (File.Exists(_tempFile)) File.Delete(_tempFile); } catch { }
    }
}
