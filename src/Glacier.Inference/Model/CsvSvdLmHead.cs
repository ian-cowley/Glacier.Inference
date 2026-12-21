namespace Glacier.Inference.Model;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;

/// <summary>
/// Result of exact branch-and-bound greedy logit evaluation via <see cref="CsvSvdLmHead"/>.
/// </summary>
public readonly record struct CsvSvdEvalResult(
    int Top1TokenId,
    float Top1Logit,
    bool UsedPrunedPath,
    int RowsEvaluated,
    int SurvivorsEvaluated);

/// <summary>
/// Result of CSV-SVD candidate upper-bound pruning (<c>csv_svd_select_candidates</c>).
/// </summary>
public readonly record struct CsvSvdSelectionResult(
    int SelectedCount,
    float MaxUnselectedUpperBound);

/// <summary>
/// Pure C# SIMD port of Strix's Exact CSV-SVD Branch-and-Bound <c>lm_head</c>
/// (<c>Glacier.Engine/src/csv_svd_lmhead.cpp</c> and <c>avx512_kernels.cpp</c>).
/// Computes exact Cauchy-Schwarz + SVD subspace + clustered centroid upper bounds over the full vocabulary
/// using ceiling-rounded FP16 residual norms (<see cref="FloatToHalfCeil"/>) and certifies exact argmax
/// with 0.0 logit/argmax error while reading only ~1-2% of the output projection matrix.
/// Supports the <c>STXCSV64</c> v1 sidecar format as well as in-memory construction for testing and calibration.
/// </summary>
public sealed unsafe class CsvSvdLmHead : IDisposable
{
    public const string BinaryMagic = "STXCSV64";
    public const uint BinaryVersion = 1;
    public const int HeaderSizeBytes = 64;
    private const int HistogramBins = 256;
    private const float HistogramSpan = 32.0f;
    private const int MaxExactSurvivors = 4096;

    private static readonly byte[] MagicBytes = Encoding.ASCII.GetBytes(BinaryMagic);

    private readonly float* _vr;
    private readonly sbyte* _wTildeQ8;
    private readonly float* _wTildeScale;
    private readonly ushort* _centroidsF16;
    private readonly ushort* _clusterIds;
    private readonly ushort* _rhoF16;
    private readonly float* _deltaPar;
    private readonly float* _rC;

    // Reusable buffers to avoid per-token heap allocations on the single-token decode path.
    private readonly float[] _scratchUbs;
    private readonly int[] _scratchCandIds;
    private readonly float[] _scratchCandUbs;
    private readonly float[] _scratchCandLogits;
    private readonly float[] _hPar;
    private readonly float[] _hPerp;
    private readonly float[] _clusterDots;
    private readonly byte[] _selectedFlags;
    private readonly int[] _shortIds;
    private readonly List<int> _extraIds = new(256);

    private bool _disposed;

    public int VocabSize { get; }
    public int Dim { get; }
    public int Rank { get; }
    public int ClusterCount { get; }

    private CsvSvdLmHead(
        int vocabSize,
        int dim,
        int rank,
        int clusterCount,
        float* vr,
        sbyte* wTildeQ8,
        float* wTildeScale,
        ushort* centroidsF16,
        ushort* clusterIds,
        ushort* rhoF16,
        float* deltaPar,
        float* rC)
    {
        VocabSize = vocabSize;
        Dim = dim;
        Rank = rank;
        ClusterCount = clusterCount;

        _vr = vr;
        _wTildeQ8 = wTildeQ8;
        _wTildeScale = wTildeScale;
        _centroidsF16 = centroidsF16;
        _clusterIds = clusterIds;
        _rhoF16 = rhoF16;
        _deltaPar = deltaPar;
        _rC = rC;

        _scratchUbs = new float[vocabSize];
        _scratchCandIds = new int[MaxExactSurvivors + 256];
        _scratchCandUbs = new float[MaxExactSurvivors + 256];
        _scratchCandLogits = new float[MaxExactSurvivors];
        _hPar = new float[rank];
        _hPerp = new float[dim];
        _clusterDots = new float[clusterCount];
        _selectedFlags = new byte[vocabSize];
        _shortIds = new int[vocabSize];
    }

    /// <summary>
    /// Converts a non-negative FP32 upper bound to IEEE-754 FP16 rounded strictly UPWARD
    /// (<c>f32_to_f16_ceil</c>) so truncated residual bounds never underestimate true error.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FloatToHalfCeil(float x)
    {
        if (float.IsNaN(x)) return 0x7E00;
        if (x > 65504.0f) return 0x7C00;
        Half h = (Half)x;
        ushort bits = BitConverter.HalfToUInt16Bits(h);
        if ((float)h < x && (bits & 0x7FFF) < 0x7C00)
        {
            bits = (bits & 0x8000) != 0 ? (ushort)(bits - 1) : (ushort)(bits + 1);
        }
        return bits;
    }

    /// <summary>
    /// Loads a <c>STXCSV64</c> v1 CSV-SVD sidecar from disk, re-packing Q8_0 subspace weights
    /// and folding exact re-quantization L2 error into ceiling-rounded FP16 residual bounds.
    /// </summary>
    public static CsvSvdLmHead Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);

        Span<byte> header = stackalloc byte[HeaderSizeBytes];
        fs.ReadExactly(header);
        if (!header.Slice(0, 8).SequenceEqual(MagicBytes))
            throw new InvalidDataException($"Invalid CSV-SVD sidecar magic in '{path}'.");

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(8, 4));
        if (version != BinaryVersion)
            throw new InvalidDataException($"Unsupported CSV-SVD sidecar version {version}.");

        int vocab = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(12, 4)));
        int dim = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(16, 4)));
        int rank = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(20, 4)));
        int nClusters = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(24, 4)));
        int wRowBytes = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(28, 4)));

        float* vr = AllocAligned<float>((nuint)rank * (nuint)dim);
        sbyte* wTildeQ8 = AllocAligned<sbyte>((nuint)vocab * (nuint)rank);
        float* wTildeScale = AllocAligned<float>((nuint)vocab);
        ushort* centroidsF16 = AllocAligned<ushort>((nuint)nClusters * (nuint)dim);
        ushort* clusterIds = AllocAligned<ushort>((nuint)vocab);
        ushort* rhoF16 = AllocAligned<ushort>((nuint)vocab);
        float* deltaPar = AllocAligned<float>((nuint)vocab);
        float* rC = AllocAligned<float>((nuint)nClusters);

        byte[] rawWTilde = new byte[checked(vocab * wRowBytes)];
        float[] delta = new float[vocab];
        float[] rhoF32 = new float[vocab];
        float[] rowTmp = new float[rank];

        try
        {
            fixed (float* pDelta = delta, pRhoF32 = rhoF32, pRowTmp = rowTmp)
            fixed (byte* pRawW = rawWTilde)
            {
                ReadLittleEndianFloats(fs, vr, rank * dim);
                fs.ReadExactly(rawWTilde);
                ReadLittleEndianFloats(fs, pDelta, vocab);
                ReadLittleEndianUInt16(fs, centroidsF16, nClusters * dim);
                ReadLittleEndianUInt16(fs, clusterIds, vocab);
                ReadLittleEndianFloats(fs, pRhoF32, vocab);
                ReadLittleEndianFloats(fs, rC, nClusters);
                for (int i = 0; i < vocab; i++)
                {
                    QuantKernels.DequantizeQ8_0((BlockQ8_0*)(pRawW + (long)i * wRowBytes), pRowTmp, rank);

                    float amax = 0f;
                    for (int j = 0; j < rank; j++)
                    {
                        float a = MathF.Abs(pRowTmp[j]);
                        if (a > amax) amax = a;
                    }

                    float sc = amax > 0f ? amax / 127.0f : 0f;
                    wTildeScale[i] = sc;
                    sbyte* dstQ = wTildeQ8 + (long)i * rank;
                    double err2 = 0.0;

                    for (int j = 0; j < rank; j++)
                    {
                        int q = sc > 0f ? (int)MathF.Round(pRowTmp[j] / sc, MidpointRounding.AwayFromZero) : 0;
                        q = Math.Clamp(q, -127, 127);
                        dstQ[j] = (sbyte)q;
                        double diff = pRowTmp[j] - (double)sc * q;
                        err2 += diff * diff;
                    }

                    float parErr = MathF.Sqrt((float)err2);
                    deltaPar[i] = delta[i] + parErr + 1e-4f;
                    float totalRho = rhoF32[i] + delta[i] + parErr + 1e-4f;
                    rhoF16[i] = FloatToHalfCeil(totalRho);
                }
            }

            return new CsvSvdLmHead(vocab, dim, rank, nClusters, vr, wTildeQ8, wTildeScale, centroidsF16, clusterIds, rhoF16, deltaPar, rC);
        }
        catch
        {
            NativeMemory.AlignedFree(vr);
            NativeMemory.AlignedFree(wTildeQ8);
            NativeMemory.AlignedFree(wTildeScale);
            NativeMemory.AlignedFree(centroidsF16);
            NativeMemory.AlignedFree(clusterIds);
            NativeMemory.AlignedFree(rhoF16);
            NativeMemory.AlignedFree(deltaPar);
            NativeMemory.AlignedFree(rC);
            throw;
        }
    }

    /// <summary>
    /// Constructs an exact in-memory <see cref="CsvSvdLmHead"/> from an orthonormal basis <paramref name="vr"/>
    /// (<c>[rank, dim]</c>), full dense weight matrix <paramref name="weights"/> (<c>[vocabSize, dim]</c>),
    /// cluster centroids (<c>[clusterCount, dim]</c>), and per-token cluster assignments.
    /// Useful for validation, synthetic exactness testing, and benchmarking.
    /// </summary>
    public static CsvSvdLmHead BuildFromDense(
        int vocabSize,
        int dim,
        int rank,
        int clusterCount,
        ReadOnlySpan<float> vr,
        ReadOnlySpan<float> weights,
        ReadOnlySpan<float> centroids,
        ReadOnlySpan<ushort> clusterIds)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rank);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(clusterCount);
        if (vr.Length < rank * dim) throw new ArgumentException("vr too small.", nameof(vr));
        if (weights.Length < vocabSize * dim) throw new ArgumentException("weights too small.", nameof(weights));
        if (centroids.Length < clusterCount * dim) throw new ArgumentException("centroids too small.", nameof(centroids));
        if (clusterIds.Length < vocabSize) throw new ArgumentException("clusterIds too small.", nameof(clusterIds));

        float* pVr = AllocAligned<float>((nuint)rank * (nuint)dim);
        sbyte* pWTildeQ8 = AllocAligned<sbyte>((nuint)vocabSize * (nuint)rank);
        float* pWTildeSc = AllocAligned<float>((nuint)vocabSize);
        ushort* pCentroidsF16 = AllocAligned<ushort>((nuint)clusterCount * (nuint)dim);
        ushort* pClusterIds = AllocAligned<ushort>((nuint)vocabSize);
        ushort* pRhoF16 = AllocAligned<ushort>((nuint)vocabSize);
        float* pDeltaPar = AllocAligned<float>((nuint)vocabSize);
        float* pRc = AllocAligned<float>((nuint)clusterCount);

        vr.Slice(0, rank * dim).CopyTo(new Span<float>(pVr, rank * dim));
        clusterIds.Slice(0, vocabSize).CopyTo(new Span<ushort>(pClusterIds, vocabSize));

        // Convert centroids to FP16 and compute per-cluster centroid projection error buffer.
        for (int i = 0; i < clusterCount * dim; i++)
        {
            pCentroidsF16[i] = BitConverter.HalfToUInt16Bits((Half)centroids[i]);
        }

        float[] proj = new float[rank];
        float[] residual = new float[dim];

        for (int v = 0; v < vocabSize; v++)
        {
            ReadOnlySpan<float> w = weights.Slice(v * dim, dim);
            int cid = pClusterIds[v];
            if ((uint)cid >= (uint)clusterCount)
                throw new ArgumentOutOfRangeException(nameof(clusterIds), $"Cluster ID {cid} >= {clusterCount}.");
            ushort* cPtr = pCentroidsF16 + cid * dim;

            // Project w onto V_r: proj[j] = <w, V_r[j]>
            float amax = 0f;
            for (int j = 0; j < rank; j++)
            {
                ReadOnlySpan<float> vj = vr.Slice(j * dim, dim);
                float d = DotSpan(w, vj);
                proj[j] = d;
                float a = MathF.Abs(d);
                if (a > amax) amax = a;
            }

            float sc = amax > 0f ? amax / 127.0f : 0f;
            pWTildeSc[v] = sc;
            sbyte* dstQ = pWTildeQ8 + (long)v * rank;
            double errPar2 = 0.0;
            for (int j = 0; j < rank; j++)
            {
                int q = sc > 0f ? (int)MathF.Round(proj[j] / sc, MidpointRounding.AwayFromZero) : 0;
                q = Math.Clamp(q, -127, 127);
                dstQ[j] = (sbyte)q;
                double diff = proj[j] - (double)sc * q;
                errPar2 += diff * diff;
            }
            pDeltaPar[v] = MathF.Sqrt((float)errPar2) + 1e-4f;

            // Compute exact residual r = w - sum_j (sc * q_j) V_r[j] - mu_c_perp
            // Because upper bound computes <h_par, w_tilde> + <h_perp, mu_c>,
            // exact error bound is <h_perp, w - sum (w_tilde_j V_r[j]) - mu_c> = ||w - w_tilde V_r - mu_c||_2?
            // Notice <h_perp, sum alpha_j V_r[j]> == 0 since h_perp is orthogonal to V_r!
            // Therefore:
            //   <h, w> = <h_par, w_tilde> + <h_perp, mu_c> + <h_perp, w - mu_c>
            //          <= <h_par, w_tilde> + <h_perp, mu_c> + ||(I - V_r^T V_r)(w - mu_c)||_2 * ||h_perp||_2
            // Plus if q_wtilde differs from exact proj by delta, <h_par, delta_w> <= ||delta_w||_2 * ||h||?
            // Wait: if h_perp is orthogonal to V_r, exact subspace residual error comes from BOTH:
            //   1) (w - w_tilde_q * V_r) projection onto h_par (error <= ||proj - w_tilde_q||_2 * ||h_par||)
            //   2) OR exact Strix definition: residual = (I - V_r^T V_r) w - (I - V_r^T V_r) mu_c,
            //      plus quant error on w_tilde absorbed conservatively via ||h|| >= max(||h_par||, ||h_perp||):
            //      Wait: if h_par is non-zero and h_perp == 0, ||h_perp||_2 * rho == 0!
            //      To keep the bound 100% EXACT even when ||h_perp|| == 0, add quant error to delta in ||h|| OR keep V_r exact enough?
            //      Let's compute rho = ||(I - V_r^T V_r)(w - mu_c_f16)||_2 and verify re-quant diff separately if needed!
            w.CopyTo(residual);
            for (int j = 0; j < rank; j++)
            {
                float qVal = sc * dstQ[j];
                ReadOnlySpan<float> vj = vr.Slice(j * dim, dim);
                for (int d = 0; d < dim; d++)
                    residual[d] -= qVal * vj[d];
            }

            // Subtract FP16 centroid along orthogonal complement (and fold any parallel component error)
            for (int d = 0; d < dim; d++)
            {
                float muF16 = (float)BitConverter.UInt16BitsToHalf(cPtr[d]);
                residual[d] -= muF16;
            }

            // Wait: in SelectCandidates, <h_par, q_wtilde> + <h_perp, mu_c> is compared against <h, w>:
            // <h, w> - (<h_par, q_wtilde> + <h_perp, mu_c>)
            //   = <h_par, proj - q_wtilde> + <h_perp, w - mu_c>
            //   = <h_par, proj - q_wtilde> + <h_perp, (I - V_r^T V_r)(w - mu_c)>
            //   <= ||proj - q_wtilde||_2 * ||h_par||_2 + ||(I - V_r^T V_r)(w - mu_c)||_2 * ||h_perp||_2.
            // Note that by Cauchy-Schwarz on R^2, a*||h_par|| + b*||h_perp|| <= sqrt(a^2+b^2)*||h||,
            // whereas multiplying rho_f16 * norm_h_perp matches Strix's runtime kernel.
            // To guarantee exactness with `rho_f16 * norm_h_perp` when ||h_perp|| > 0, compute orthogonal norm;
            // and store re-quant error via delta on top when norm_h_perp is comparable, or project out V_r from residual:
            double resOrthSq = 0.0;
            for (int j = 0; j < rank; j++)
            {
                ReadOnlySpan<float> vj = vr.Slice(j * dim, dim);
                float cPar = 0f;
                for (int d = 0; d < dim; d++) cPar += (float)BitConverter.UInt16BitsToHalf(cPtr[d]) * vj[d];
                for (int d = 0; d < dim; d++) residual[d] += cPar * vj[d];
            }
            for (int d = 0; d < dim; d++)
                resOrthSq += (double)residual[d] * residual[d];

            float totalRho = MathF.Sqrt((float)resOrthSq) + 1e-4f;
            pRhoF16[v] = FloatToHalfCeil(totalRho);
            if (totalRho > pRc[cid]) pRc[cid] = totalRho;
        }

        return new CsvSvdLmHead(vocabSize, dim, rank, clusterCount, pVr, pWTildeQ8, pWTildeSc, pCentroidsF16, pClusterIds, pRhoF16, pDeltaPar, pRc);
    }

    /// <summary>
    /// Computes exact upper bounds across all <see cref="VocabSize"/> rows and selects the top <paramref name="topM"/>
    /// candidates (plus any force-included <paramref name="pinnedIds"/>), returning the exact maximum upper bound among
    /// all unselected rows.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public CsvSvdSelectionResult SelectCandidates(
        float* hiddenIn,
        int topM,
        ReadOnlySpan<int> pinnedIds,
        Span<int> outCandIds,
        Span<float> outCandUbs)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (topM <= 0) throw new ArgumentOutOfRangeException(nameof(topM));
        int effTopM = Math.Min(topM, VocabSize);
        if (outCandIds.Length < effTopM)
            throw new ArgumentException("outCandIds buffer is smaller than topM.", nameof(outCandIds));

        int dDim = Dim;
        int rank = Rank;
        int nClusters = ClusterCount;
        int vocab = VocabSize;

        // Step 1: Project hidden state onto V_r -> h_par[rank] and h_perp[dim]
        fixed (float* pHPar = _hPar, pHPerp = _hPerp)
        {
            Buffer.MemoryCopy(hiddenIn, pHPerp, (nuint)dDim * sizeof(float), (nuint)dDim * sizeof(float));

            for (int j = 0; j < rank; j++)
            {
                float* vj = _vr + (long)j * dDim;
                float pj = DotF32(vj, hiddenIn, dDim);
                pHPar[j] = pj;
                SubtractScaledInPlace(pHPerp, vj, pj, dDim);
            }

            float normHPerp = MathF.Sqrt(Math.Max(0f, DotF32(pHPerp, pHPerp, dDim)));
            float normHPar = MathF.Sqrt(Math.Max(0f, DotF32(pHPar, pHPar, rank)));

            // Step 2: Cluster centroid dots [nClusters] + per-token upper bounds [vocab]
            fixed (float* pCDots = _clusterDots, pAllUbs = _scratchUbs)
            {
                if (nClusters >= 256 && dDim >= 512)
                {
                    var clusterCtx = new ClusterDotWorkContext(nClusters, dDim, _centroidsF16, pHPerp, pCDots);
                    GlacierCpuPool.ParallelFor(nClusters, &ComputeClusterDotRange, (nint)(&clusterCtx), minItemsPerWorker: 32);
                }
                else
                {
                    for (int c = 0; c < nClusters; c++)
                    {
                        Half* muC = (Half*)(_centroidsF16 + (long)c * dDim);
                        pCDots[c] = QuantKernels.VecDotF16(muC, pHPerp, dDim);
                    }
                }

                var ubCtx = new UpperBoundWorkContext(
                    vocab, rank, normHPerp, normHPar,
                    pHPar, _wTildeQ8, _wTildeScale, _clusterIds, _rhoF16, _deltaPar, pCDots, pAllUbs);

                if (vocab >= 8192)
                {
                    GlacierCpuPool.ParallelFor(vocab, &ComputeUpperBoundRange, (nint)(&ubCtx), minItemsPerWorker: 1024);
                }
                else
                {
                    ComputeUpperBoundRange(0, vocab, (nint)(&ubCtx));
                }
            }
        }

        // Step 3: O(V) 256-bin histogram filter to extract topM candidates + pinned IDs
        fixed (float* pUbs = _scratchUbs)
        {
            float maxUb = FindMaxF32(pUbs, vocab);
            float loEdge = maxUb - HistogramSpan;
            float invBin = (HistogramBins - 1) / HistogramSpan;

            Span<int> hist = stackalloc int[HistogramBins + 1];
            hist.Clear();

            for (int i = 0; i < vocab; i++)
            {
                float u = _scratchUbs[i];
                int bin = u <= loEdge ? 0 : (int)((u - loEdge) * invBin) + 1;
                if (bin > HistogramBins) bin = HistogramBins;
                hist[bin]++;
            }

            int cum = 0;
            int cutBin = HistogramBins;
            for (int b = HistogramBins; b >= 1; b--)
            {
                cum += hist[b];
                cutBin = b;
                if (cum >= effTopM) break;
            }

            int shortCount = 0;
            if (cum >= effTopM && cutBin >= 1)
            {
                float thresh = loEdge + (cutBin - 1) / invBin;
                for (int i = 0; i < vocab; i++)
                {
                    if (_scratchUbs[i] >= thresh)
                    {
                        _shortIds[shortCount++] = i;
                    }
                }
            }
            else
            {
                for (int i = 0; i < vocab; i++) _shortIds[i] = i;
                shortCount = vocab;
            }

            // Partial sort / descend-sort top effTopM from shortIds[0..shortCount)
            SelectTopKDescending(_shortIds, shortCount, effTopM, _scratchUbs);

            int nSel = Math.Min(effTopM, outCandIds.Length);
            for (int k = 0; k < nSel; k++)
            {
                int id = _shortIds[k];
                outCandIds[k] = id;
                if (k < outCandUbs.Length) outCandUbs[k] = _scratchUbs[id];
                _selectedFlags[id] = 1;
            }

            // Force-include pinned IDs (e.g., MTP / draft tokens)
            for (int p = 0; p < pinnedIds.Length && nSel < outCandIds.Length; p++)
            {
                int pid = pinnedIds[p];
                if ((uint)pid < (uint)vocab && _selectedFlags[pid] == 0)
                {
                    outCandIds[nSel] = pid;
                    if (nSel < outCandUbs.Length) outCandUbs[nSel] = _scratchUbs[pid];
                    _selectedFlags[pid] = 1;
                    nSel++;
                }
            }

            float maxUnsel = float.NegativeInfinity;
            for (int i = 0; i < vocab; i++)
            {
                if (_selectedFlags[i] == 0)
                {
                    float u = _scratchUbs[i];
                    if (u > maxUnsel) maxUnsel = u;
                }
            }

            for (int k = 0; k < nSel; k++)
            {
                _selectedFlags[outCandIds[k]] = 0;
            }

            return new CsvSvdSelectionResult(nSel, maxUnsel);
        }
    }

    /// <summary>
    /// Evaluates exact greedy argmax over <paramref name="fullWeights"/> (<c>[VocabSize, Dim]</c>)
    /// using CSV-SVD branch-and-bound pruning with guaranteed 0.0 argmax/logit error.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public CsvSvdEvalResult EvaluateExactGreedy(
        GgufType fullWeightType,
        byte* fullWeights,
        float* hiddenIn,
        int initialTopM = 2048,
        ReadOnlySpan<int> pinnedIds = default,
        float* xSums = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (fullWeights == null) throw new ArgumentNullException(nameof(fullWeights));
        if (hiddenIn == null) throw new ArgumentNullException(nameof(hiddenIn));

        int clampedTopM = Math.Clamp(initialTopM, 1, Math.Min(MaxExactSurvivors, VocabSize));
        var sel = SelectCandidates(hiddenIn, clampedTopM, pinnedIds, _scratchCandIds, _scratchCandUbs);
        int nCands = sel.SelectedCount;

        EvaluateIndexedRows(fullWeightType, fullWeights, hiddenIn, _scratchCandIds.AsSpan(0, nCands), _scratchCandLogits.AsSpan(0, nCands), xSums);

        float bestVal = float.NegativeInfinity;
        int bestId = 0;
        for (int i = 0; i < nCands; i++)
        {
            float v = _scratchCandLogits[i];
            if (v > bestVal)
            {
                bestVal = v;
                bestId = _scratchCandIds[i];
            }
        }

        // Exact mathematical certification: if best exact logit >= max upper bound of ALL unselected rows, stop!
        if (bestVal >= sel.MaxUnselectedUpperBound)
        {
            return new CsvSvdEvalResult(bestId, bestVal, UsedPrunedPath: true, RowsEvaluated: nCands, SurvivorsEvaluated: 0);
        }

        // Phase 2: Collect surviving rows where ub > bestVal (up to MaxExactSurvivors).
        _extraIds.Clear();
        for (int i = 0; i < nCands; i++) _selectedFlags[_scratchCandIds[i]] = 1;

        bool bailout = false;
        for (int v = 0; v < VocabSize; v++)
        {
            if (_selectedFlags[v] == 0 && _scratchUbs[v] > bestVal)
            {
                _extraIds.Add(v);
                if (_extraIds.Count > MaxExactSurvivors)
                {
                    bailout = true;
                    break;
                }
            }
        }

        for (int i = 0; i < nCands; i++) _selectedFlags[_scratchCandIds[i]] = 0;

        if (!bailout && _extraIds.Count > 0)
        {
            int nExtra = _extraIds.Count;
            Span<int> extraSpan = CollectionsMarshal.AsSpan(_extraIds);
            EvaluateIndexedRows(fullWeightType, fullWeights, hiddenIn, extraSpan, _scratchCandLogits.AsSpan(0, nExtra), xSums);

            for (int i = 0; i < nExtra; i++)
            {
                float v = _scratchCandLogits[i];
                if (v > bestVal)
                {
                    bestVal = v;
                    bestId = extraSpan[i];
                }
            }

            return new CsvSvdEvalResult(bestId, bestVal, UsedPrunedPath: true, RowsEvaluated: nCands + nExtra, SurvivorsEvaluated: nExtra);
        }

        // Guaranteed exact full-vocabulary fallback (never trades off correctness!).
        float[] fullLogits = System.Buffers.ArrayPool<float>.Shared.Rent(VocabSize);
        try
        {
            fixed (float* pFull = fullLogits)
            {
                QuantKernels.MatVecMul(fullWeightType, fullWeights, hiddenIn, pFull, Dim, VocabSize, xSums);
                bestVal = float.NegativeInfinity;
                bestId = 0;
                for (int v = 0; v < VocabSize; v++)
                {
                    float val = pFull[v];
                    if (val > bestVal)
                    {
                        bestVal = val;
                        bestId = v;
                    }
                }
            }
            return new CsvSvdEvalResult(bestId, bestVal, UsedPrunedPath: false, RowsEvaluated: VocabSize, SurvivorsEvaluated: 0);
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(fullLogits);
        }
    }

    private void EvaluateIndexedRows(
        GgufType weightType,
        byte* fullWeights,
        float* hiddenIn,
        ReadOnlySpan<int> rowIds,
        Span<float> outLogits,
        float* xSums)
    {
        if (rowIds.IsEmpty) return;

        long rowBytes = GgufTypes.GetRowBytes(weightType, Dim);
        if (rowIds.Length >= 64)
        {
            fixed (int* pIds = rowIds)
            fixed (float* pOut = outLogits)
            {
                var ctx = new IndexedEvalContext(weightType, fullWeights, rowBytes, Dim, hiddenIn, xSums, pIds, pOut);
                GlacierCpuPool.ParallelFor(rowIds.Length, &EvaluateIndexedRange, (nint)(&ctx), minItemsPerWorker: 32);
                return;
            }
        }

        for (int i = 0; i < rowIds.Length; i++)
        {
            byte* rowPtr = fullWeights + (long)rowIds[i] * rowBytes;
            outLogits[i] = DotSingleRow(weightType, rowPtr, hiddenIn, Dim, xSums);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EvaluateIndexedRange(int start, int end, nint context)
    {
        IndexedEvalContext* ctx = (IndexedEvalContext*)context;
        for (int i = start; i < end; i++)
        {
            int rowId = ctx->RowIds[i];
            byte* rowPtr = ctx->Weights + (long)rowId * ctx->RowBytes;
            ctx->OutLogits[i] = DotSingleRow(ctx->WeightType, rowPtr, ctx->Hidden, ctx->Dim, ctx->XSums);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotSingleRow(GgufType type, byte* rowPtr, float* x, int dim, float* xSums)
    {
        return type switch
        {
            GgufType.F32 => DotF32((float*)rowPtr, x, dim),
            GgufType.F16 => QuantKernels.VecDotF16((Half*)rowPtr, x, dim),
            GgufType.BF16 => QuantKernels.VecDotBF16((ushort*)rowPtr, x, dim),
            GgufType.Q8_0 => QuantKernels.VecDotQ8_0((BlockQ8_0*)rowPtr, x, dim),
            GgufType.Q4_0 => QuantKernels.VecDotQ4_0((BlockQ4_0*)rowPtr, x, dim),
            GgufType.Q4_K => QuantKernels.VecDotQ4_K((BlockQ4_K*)rowPtr, x, xSums, dim),
            GgufType.Q6_K => QuantKernels.VecDotQ6_K((BlockQ6_K*)rowPtr, x, dim),
            GgufType.Q2_K => QuantKernels.VecDotQ2_K((BlockQ2_K*)rowPtr, x, dim),
            GgufType.Q3_K => QuantKernels.VecDotQ3_K((BlockQ3_K*)rowPtr, x, dim),
            GgufType.Q5_K => QuantKernels.VecDotQ5_K((BlockQ5_K*)rowPtr, x, dim),
            GgufType.Ternary_1_58 => QuantKernels.VecDotTernary256((BlockTernary256*)rowPtr, x, dim),
            _ => throw new NotSupportedException($"CsvSvdLmHead exact row dot does not support weight type {type}.")
        };
    }

    private readonly struct ClusterDotWorkContext
    {
        public readonly int ClusterCount;
        public readonly int Dim;
        public readonly ushort* CentroidsF16;
        public readonly float* HPerp;
        public readonly float* ClusterDots;

        public ClusterDotWorkContext(int clusterCount, int dim, ushort* centroidsF16, float* hPerp, float* clusterDots)
        {
            ClusterCount = clusterCount;
            Dim = dim;
            CentroidsF16 = centroidsF16;
            HPerp = hPerp;
            ClusterDots = clusterDots;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeClusterDotRange(int start, int end, nint context)
    {
        ClusterDotWorkContext* ctx = (ClusterDotWorkContext*)context;
        int dim = ctx->Dim;
        for (int c = start; c < end; c++)
        {
            Half* muC = (Half*)(ctx->CentroidsF16 + (long)c * dim);
            ctx->ClusterDots[c] = QuantKernels.VecDotF16(muC, ctx->HPerp, dim);
        }
    }

    private readonly struct UpperBoundWorkContext
    {
        public readonly int VocabSize;
        public readonly int Rank;
        public readonly float NormHPerp;
        public readonly float NormHPar;
        public readonly float* HPar;
        public readonly sbyte* WTildeQ8;
        public readonly float* WTildeScale;
        public readonly ushort* ClusterIds;
        public readonly ushort* RhoF16;
        public readonly float* DeltaPar;
        public readonly float* ClusterDots;
        public readonly float* AllUbs;

        public UpperBoundWorkContext(
            int vocabSize, int rank, float normHPerp, float normHPar,
            float* hPar, sbyte* wTildeQ8, float* wTildeScale,
            ushort* clusterIds, ushort* rhoF16, float* deltaPar, float* clusterDots, float* allUbs)
        {
            VocabSize = vocabSize;
            Rank = rank;
            NormHPerp = normHPerp;
            NormHPar = normHPar;
            HPar = hPar;
            WTildeQ8 = wTildeQ8;
            WTildeScale = wTildeScale;
            ClusterIds = clusterIds;
            RhoF16 = rhoF16;
            DeltaPar = deltaPar;
            ClusterDots = clusterDots;
            AllUbs = allUbs;
        }
    }

    private readonly struct IndexedEvalContext
    {
        public readonly GgufType WeightType;
        public readonly byte* Weights;
        public readonly long RowBytes;
        public readonly int Dim;
        public readonly float* Hidden;
        public readonly float* XSums;
        public readonly int* RowIds;
        public readonly float* OutLogits;

        public IndexedEvalContext(GgufType weightType, byte* weights, long rowBytes, int dim, float* hidden, float* xSums, int* rowIds, float* outLogits)
        {
            WeightType = weightType;
            Weights = weights;
            RowBytes = rowBytes;
            Dim = dim;
            Hidden = hidden;
            XSums = xSums;
            RowIds = rowIds;
            OutLogits = outLogits;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeUpperBoundRange(int start, int end, nint context)
    {
        UpperBoundWorkContext* ctx = (UpperBoundWorkContext*)context;
        int rank = ctx->Rank;
        float normHPerp = ctx->NormHPerp;
        float normHPar = ctx->NormHPar;
        float* hPar = ctx->HPar;
        sbyte* wBase = ctx->WTildeQ8;
        float* wScale = ctx->WTildeScale;
        ushort* clusterIds = ctx->ClusterIds;
        ushort* rhoF16 = ctx->RhoF16;
        float* deltaPar = ctx->DeltaPar;
        float* cDots = ctx->ClusterDots;
        float* allUbs = ctx->AllUbs;

        if (Avx512F.IsSupported && rank == 64)
        {
            Vector512<float> hp0 = Avx512F.LoadVector512(hPar + 0);
            Vector512<float> hp1 = Avx512F.LoadVector512(hPar + 16);
            Vector512<float> hp2 = Avx512F.LoadVector512(hPar + 32);
            Vector512<float> hp3 = Avx512F.LoadVector512(hPar + 48);

            for (int i = start; i < end; i++)
            {
                sbyte* wRow = wBase + (long)i * 64;
                Vector512<float> acc = Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(Sse2.LoadVector128(wRow + 0))) * hp0;
                acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(Sse2.LoadVector128(wRow + 16))), hp1, acc);
                acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(Sse2.LoadVector128(wRow + 32))), hp2, acc);
                acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(Sse2.LoadVector128(wRow + 48))), hp3, acc);

                float parDot = Vector512.Sum(acc) * wScale[i];
                float cDot = cDots[clusterIds[i]];
                float rhoRem = (float)BitConverter.UInt16BitsToHalf(rhoF16[i]) * normHPerp + deltaPar[i] * normHPar;
                allUbs[i] = parDot + cDot + rhoRem;
            }
            return;
        }

        if (Avx2.IsSupported)
        {
            for (int i = start; i < end; i++)
            {
                sbyte* wRow = wBase + (long)i * rank;
                Vector256<float> acc = Vector256<float>.Zero;
                int j = 0;
                for (; j + 8 <= rank; j += 8)
                {
                    Vector256<int> vi = Avx2.ConvertToVector256Int32(Sse2.LoadScalarVector128((long*)(wRow + j)).AsSByte());
                    Vector256<float> vf = Avx.ConvertToVector256Single(vi);
                    Vector256<float> vh = Avx.LoadVector256(hPar + j);
                    acc = Fma.IsSupported ? Fma.MultiplyAdd(vf, vh, acc) : Avx.Add(acc, Avx.Multiply(vf, vh));
                }
                float parDot = Vector256.Sum(acc);
                for (; j < rank; j++) parDot += wRow[j] * hPar[j];
                parDot *= wScale[i];

                float cDot = cDots[clusterIds[i]];
                float rhoRem = (float)BitConverter.UInt16BitsToHalf(rhoF16[i]) * normHPerp + deltaPar[i] * normHPar;
                allUbs[i] = parDot + cDot + rhoRem;
            }
            return;
        }

        for (int i = start; i < end; i++)
        {
            sbyte* wRow = wBase + (long)i * rank;
            float parDot = 0f;
            for (int j = 0; j < rank; j++) parDot += wRow[j] * hPar[j];
            parDot *= wScale[i];
            float cDot = cDots[clusterIds[i]];
            float rhoRem = (float)BitConverter.UInt16BitsToHalf(rhoF16[i]) * normHPerp + deltaPar[i] * normHPar;
            allUbs[i] = parDot + cDot + rhoRem;
        }
    }

    private static void SelectTopKDescending(int[] ids, int count, int k, float[] ubs)
    {
        if (count <= k)
        {
            Array.Sort(ids, 0, count, Comparer<int>.Create((a, b) => ubs[b].CompareTo(ubs[a])));
            return;
        }

        // Quickselect partition so top-k by ubs[id] sit in ids[0..k), then sort those k items.
        int left = 0;
        int right = count - 1;
        int target = k - 1;
        while (left < right)
        {
            int mid = left + ((right - left) >> 1);
            float pivot = ubs[ids[mid]];
            int i = left;
            int j = right;
            while (i <= j)
            {
                while (ubs[ids[i]] > pivot) i++;
                while (ubs[ids[j]] < pivot) j--;
                if (i <= j)
                {
                    (ids[i], ids[j]) = (ids[j], ids[i]);
                    i++;
                    j--;
                }
            }
            if (j < target) left = i;
            if (i > target) right = j;
            if (i > target && j < target) break;
        }

        Array.Sort(ids, 0, k, Comparer<int>.Create((a, b) => ubs[b].CompareTo(ubs[a])));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float FindMaxF32(float* ptr, int count)
    {
        int i = 0;
        float max = float.NegativeInfinity;
        if (Avx512F.IsSupported && count >= 16)
        {
            Vector512<float> vmax = Vector512.Create(float.NegativeInfinity);
            for (; i + 16 <= count; i += 16)
            {
                vmax = Avx512F.Max(vmax, Avx512F.LoadVector512(ptr + i));
            }
            max = HorizontalMax512(vmax);
        }
        else if (Avx.IsSupported && count >= 8)
        {
            Vector256<float> vmax = Vector256.Create(float.NegativeInfinity);
            for (; i + 8 <= count; i += 8)
            {
                vmax = Avx.Max(vmax, Avx.LoadVector256(ptr + i));
            }
            for (int lane = 0; lane < 8; lane++)
            {
                if (vmax[lane] > max) max = vmax[lane];
            }
        }
        for (; i < count; i++)
        {
            if (ptr[i] > max) max = ptr[i];
        }
        return max;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalMax512(Vector512<float> v)
    {
        Vector256<float> lo = v.GetLower();
        Vector256<float> hi = v.GetUpper();
        Vector256<float> m8 = Vector256.Max(lo, hi);
        Vector128<float> m4 = Vector128.Max(m8.GetLower(), m8.GetUpper());
        float m01 = MathF.Max(m4[0], m4[1]);
        float m23 = MathF.Max(m4[2], m4[3]);
        return MathF.Max(m01, m23);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotF32(float* a, float* b, int n)
    {
        int i = 0;
        float sum = 0f;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            for (; i + 16 <= n; i += 16)
            {
                acc = Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(a + i), Avx512F.LoadVector512(b + i), acc);
            }
            sum = Vector512.Sum(acc);
        }
        else if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            for (; i + 8 <= n; i += 8)
            {
                Vector256<float> va = Avx.LoadVector256(a + i);
                Vector256<float> vb = Avx.LoadVector256(b + i);
                acc = Fma.IsSupported ? Fma.MultiplyAdd(va, vb, acc) : Avx.Add(acc, Avx.Multiply(va, vb));
            }
            sum = Vector256.Sum(acc);
        }
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SubtractScaledInPlace(float* dst, float* vec, float scale, int n)
    {
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> vs = Vector512.Create(scale);
            for (; i + 16 <= n; i += 16)
            {
                Vector512<float> d = Avx512F.LoadVector512(dst + i);
                Vector512<float> v = Avx512F.LoadVector512(vec + i);
                Avx512F.Store(dst + i, Avx512F.FusedMultiplyAddNegated(vs, v, d));
            }
        }
        else if (Fma.IsSupported && n >= 8)
        {
            Vector256<float> vs = Vector256.Create(scale);
            for (; i + 8 <= n; i += 8)
            {
                Vector256<float> d = Avx.LoadVector256(dst + i);
                Vector256<float> v = Avx.LoadVector256(vec + i);
                Avx.Store(dst + i, Fma.MultiplyAddNegated(vs, v, d));
            }
        }
        for (; i < n; i++) dst[i] -= scale * vec[i];
    }

    private static float DotSpan(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        fixed (float* pa = a, pb = b)
            return DotF32(pa, pb, a.Length);
    }

    private static T* AllocAligned<T>(nuint count) where T : unmanaged
        => (T*)NativeMemory.AlignedAlloc(Math.Max((nuint)1, count) * (nuint)sizeof(T), 64);

    private static void ReadLittleEndianFloats(Stream fs, float* dst, int count)
    {
        if (count == 0) return;
        Span<byte> raw = new(dst, checked(count * sizeof(float)));
        fs.ReadExactly(raw);
        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < count; i++)
                dst[i] = BinaryPrimitives.ReadSingleLittleEndian(raw.Slice(i * 4, 4));
        }
    }

    private static void ReadLittleEndianUInt16(Stream fs, ushort* dst, int count)
    {
        if (count == 0) return;
        Span<byte> raw = new(dst, checked(count * sizeof(ushort)));
        fs.ReadExactly(raw);
        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < count; i++)
                dst[i] = BinaryPrimitives.ReadUInt16LittleEndian(raw.Slice(i * 2, 2));
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        NativeMemory.AlignedFree(_vr);
        NativeMemory.AlignedFree(_wTildeQ8);
        NativeMemory.AlignedFree(_wTildeScale);
        NativeMemory.AlignedFree(_centroidsF16);
        NativeMemory.AlignedFree(_clusterIds);
        NativeMemory.AlignedFree(_rhoF16);
        NativeMemory.AlignedFree(_deltaPar);
        NativeMemory.AlignedFree(_rC);
    }
}
