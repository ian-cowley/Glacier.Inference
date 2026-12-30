namespace Glacier.Inference.Memory;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

/// <summary>
/// Two-level <b>pre-RoPE</b> bounding-box index and SIMD-accelerated sparse Top-K block selector
/// for Pillar 24 HorizonKV (<c>64</c>-token blocks grouped into <c>16</c>-block / <c>1,024</c>-token superblocks).
/// <para>
/// Envelopes (<c>K_min</c>, <c>K_max</c>) are stored in FP16 in <b>pre-RoPE space</b> so relative RoPE
/// rotations across a 64-token block never smear directional bounds toward zero. During query scoring,
/// the post-RoPE query is rotated back by the block/superblock midpoint and combined with a sound
/// residual-rotation frequency envelope so the upper bound never misses a needle token.
/// </para>
/// </summary>
public sealed class HorizonBoundingBoxIndex
{
    public const int TokensPerBlock = HorizonKvConfig.TokensPerBlock;           // 64
    public const int BlocksPerSuperblock = HorizonKvConfig.BlocksPerSuperblock; // 16
    public const int TokensPerSuperblock = HorizonKvConfig.TokensPerSuperblock; // 1,024

    private readonly int _numLayers;
    private readonly int _headsKv;
    private readonly int _headDim;
    private readonly int _ropeDim;
    private readonly float _ropeFreqBase;
    private readonly bool _isNeoxRope;
    private readonly int[] _slidingWindowPerLayer;
    private readonly float[] _invFreqs;

    // Per global layer: dynamic list of 64-token blocks and 1,024-token superblocks.
    // Stored in flat FP16 buffers per block: [headsKv * headDim] for K_min and [headsKv * headDim] for K_max.
    // Also keeps float32 mirrored superblock envelopes for sub-100us AVX2/AVX-512 superblock scanning at 1M tokens.
    private readonly LayerIndex?[] _layers;

    private sealed class LayerIndex
    {
        public int BlockCount;
        public int BlockCapacity;
        public Half[] BlockMinFp16 = Array.Empty<Half>(); // [BlockCapacity, headsKv, headDim]
        public Half[] BlockMaxFp16 = Array.Empty<Half>(); // [BlockCapacity, headsKv, headDim]
        public float[] BlockMinF32 = Array.Empty<float>();
        public float[] BlockMaxF32 = Array.Empty<float>();
        public bool[] BlockPresent = Array.Empty<bool>();

        public int SuperblockCount;
        public int SuperblockCapacity;
        public Half[] SuperMinFp16 = Array.Empty<Half>(); // [SuperblockCapacity, headsKv, headDim]
        public Half[] SuperMaxFp16 = Array.Empty<Half>();
        public float[] SuperMinF32 = Array.Empty<float>();
        public float[] SuperMaxF32 = Array.Empty<float>();
    }

    public int NumLayers => _numLayers;
    public int HeadsKv => _headsKv;
    public int HeadDim => _headDim;
    public int RopeDim => _ropeDim;
    public float RopeFreqBase => _ropeFreqBase;
    public bool IsNeoxRope => _isNeoxRope;

    public HorizonBoundingBoxIndex(
        int numLayers,
        int headsKv,
        int headDim,
        float ropeFreqBase = 1_000_000.0f,
        int ropeDimensionCount = 0,
        bool isNeoxRope = true,
        int[]? slidingWindowPerLayer = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numLayers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headsKv);
        if (headDim is not (64 or 128 or 256 or 512))
            throw new ArgumentOutOfRangeException(nameof(headDim), "headDim must be 64, 128, 256, or 512.");

        _numLayers = numLayers;
        _headsKv = headsKv;
        _headDim = headDim;
        _ropeFreqBase = ropeFreqBase > 0f ? ropeFreqBase : 1_000_000.0f;
        _ropeDim = ropeDimensionCount > 0 ? Math.Min(ropeDimensionCount, headDim) : headDim;
        _isNeoxRope = isNeoxRope;

        _slidingWindowPerLayer = new int[numLayers];
        if (slidingWindowPerLayer != null)
        {
            int n = Math.Min(numLayers, slidingWindowPerLayer.Length);
            Array.Copy(slidingWindowPerLayer, _slidingWindowPerLayer, n);
        }

        int halfRope = _ropeDim / 2;
        _invFreqs = new float[halfRope];
        for (int i = 0; i < halfRope; i++)
        {
            _invFreqs[i] = MathF.Pow(_ropeFreqBase, -2.0f * i / _ropeDim);
        }

        _layers = new LayerIndex?[numLayers];
        for (int l = 0; l < numLayers; l++)
        {
            if (_slidingWindowPerLayer[l] <= 0)
            {
                _layers[l] = new LayerIndex();
            }
        }
    }

    public bool IsGlobalLayer(int layer) => (uint)layer < (uint)_numLayers && _layers[layer] != null;

    public int GetBlockCount(int layer) => IsGlobalLayer(layer) ? _layers[layer]!.BlockCount : 0;

    public int GetSuperblockCount(int layer) => IsGlobalLayer(layer) ? _layers[layer]!.SuperblockCount : 0;

    /// <summary>
    /// Computes per-dimension FP16 <c>K_min</c> / <c>K_max</c> envelopes from a 64-token block of
    /// <b>pre-RoPE</b> keys shaped <c>[tokenCount, headsKv, headDim]</c> and registers both the block
    /// and its parent 16-block (<c>1,024</c>-token) superblock.
    /// </summary>
    public void IndexBlockPreRope(
        int layer,
        int blockIndex,
        int tokenCount,
        ReadOnlySpan<float> preRopeKeys)
    {
        if (!IsGlobalLayer(layer))
            return; // Skip SWA local layers!
        if (blockIndex < 0)
            throw new ArgumentOutOfRangeException(nameof(blockIndex));
        if (tokenCount <= 0 || tokenCount > TokensPerBlock)
            throw new ArgumentOutOfRangeException(nameof(tokenCount));

        int stridePerTok = _headsKv * _headDim;
        if (preRopeKeys.Length < tokenCount * stridePerTok)
            throw new ArgumentException("preRopeKeys span too small for tokenCount * headsKv * headDim.", nameof(preRopeKeys));

        Span<float> mins = stridePerTok <= 4096 ? stackalloc float[stridePerTok] : new float[stridePerTok];
        Span<float> maxs = stridePerTok <= 4096 ? stackalloc float[stridePerTok] : new float[stridePerTok];

        preRopeKeys.Slice(0, stridePerTok).CopyTo(mins);
        preRopeKeys.Slice(0, stridePerTok).CopyTo(maxs);

        for (int t = 1; t < tokenCount; t++)
        {
            ReadOnlySpan<float> row = preRopeKeys.Slice(t * stridePerTok, stridePerTok);
            for (int i = 0; i < stridePerTok; i++)
            {
                float v = row[i];
                if (v < mins[i]) mins[i] = v;
                if (v > maxs[i]) maxs[i] = v;
            }
        }

        StoreBlockEnvelope(layer, blockIndex, mins, maxs);
    }

    /// <summary>
    /// Stores precomputed per-dimension <c>K_min</c> / <c>K_max</c> envelopes for a 64-token block
    /// (quantized to FP16 on storage with outward rounding for soundness) and updates its parent superblock.
    /// </summary>
    public void StoreBlockEnvelope(
        int layer,
        int blockIndex,
        ReadOnlySpan<float> kMin,
        ReadOnlySpan<float> kMax)
    {
        if (!IsGlobalLayer(layer))
            return;

        int elemCount = _headsKv * _headDim;
        if (kMin.Length < elemCount || kMax.Length < elemCount)
            throw new ArgumentException("Envelope spans smaller than headsKv * headDim.");

        LayerIndex idx = _layers[layer]!;
        EnsureBlockCapacity(idx, blockIndex + 1);

        int blkOff = blockIndex * elemCount;
        for (int i = 0; i < elemCount; i++)
        {
            // Conservative outward FP16 rounding ensures FP16 box is always a superset of FP32 bounds.
            Half hMin = RoundDownToHalf(kMin[i]);
            Half hMax = RoundUpToHalf(kMax[i]);
            idx.BlockMinFp16[blkOff + i] = hMin;
            idx.BlockMaxFp16[blkOff + i] = hMax;
            idx.BlockMinF32[blkOff + i] = (float)hMin;
            idx.BlockMaxF32[blkOff + i] = (float)hMax;
        }

        idx.BlockPresent[blockIndex] = true;
        if (blockIndex + 1 > idx.BlockCount)
            idx.BlockCount = blockIndex + 1;

        UpdateSuperblockFromBlock(idx, blockIndex);
    }

    /// <summary>
    /// Stores pre-quantized FP16 <c>K_min</c> / <c>K_max</c> bytes (as persisted inside <c>GLCKV2</c> pages
    /// or <c>GLCKVS1</c> session index files) directly into the block and superblock tiers.
    /// </summary>
    public void StoreBlockEnvelopeFp16Bytes(int layer, int blockIndex, ReadOnlySpan<byte> boundsFp16)
    {
        if (!IsGlobalLayer(layer))
            return;

        int elemCount = _headsKv * _headDim;
        int expectedBytes = elemCount * 4;
        if (boundsFp16.Length < expectedBytes)
            throw new ArgumentException($"Expected {expectedBytes} FP16 bound bytes, got {boundsFp16.Length}.");

        LayerIndex idx = _layers[layer]!;
        EnsureBlockCapacity(idx, blockIndex + 1);

        ReadOnlySpan<Half> srcMin = MemoryMarshal.Cast<byte, Half>(boundsFp16.Slice(0, elemCount * 2));
        ReadOnlySpan<Half> srcMax = MemoryMarshal.Cast<byte, Half>(boundsFp16.Slice(elemCount * 2, elemCount * 2));

        int blkOff = blockIndex * elemCount;
        srcMin.CopyTo(idx.BlockMinFp16.AsSpan(blkOff, elemCount));
        srcMax.CopyTo(idx.BlockMaxFp16.AsSpan(blkOff, elemCount));
        for (int i = 0; i < elemCount; i++)
        {
            idx.BlockMinF32[blkOff + i] = (float)srcMin[i];
            idx.BlockMaxF32[blkOff + i] = (float)srcMax[i];
        }

        idx.BlockPresent[blockIndex] = true;
        if (blockIndex + 1 > idx.BlockCount)
            idx.BlockCount = blockIndex + 1;

        UpdateSuperblockFromBlock(idx, blockIndex);
    }

    /// <summary>Exports FP16 <c>K_min</c> + <c>K_max</c> bytes for one block to embed inside a <c>GLCKV2</c> page.</summary>
    public bool TryExportBlockEnvelopeFp16Bytes(int layer, int blockIndex, Span<byte> destination)
    {
        if (!IsGlobalLayer(layer))
            return false;
        LayerIndex idx = _layers[layer]!;
        if ((uint)blockIndex >= (uint)idx.BlockCount || !idx.BlockPresent[blockIndex])
            return false;

        int elemCount = _headsKv * _headDim;
        if (destination.Length < elemCount * 4)
            return false;

        int blkOff = blockIndex * elemCount;
        MemoryMarshal.AsBytes(idx.BlockMinFp16.AsSpan(blkOff, elemCount)).CopyTo(destination.Slice(0, elemCount * 2));
        MemoryMarshal.AsBytes(idx.BlockMaxFp16.AsSpan(blkOff, elemCount)).CopyTo(destination.Slice(elemCount * 2, elemCount * 2));
        return true;
    }

    /// <summary>
    /// Applies standard RoPE rotation at <paramref name="position"/> (positive for forward RoPE,
    /// negative for inverse midpoint rotation) to a single head vector.
    /// </summary>
    public void ApplyRope(ReadOnlySpan<float> src, Span<float> dst, float position)
    {
        src.Slice(0, _headDim).CopyTo(dst.Slice(0, _headDim));
        if (position == 0f) return;

        int half = _ropeDim / 2;
        if (_isNeoxRope)
        {
            for (int i = 0; i < half; i++)
            {
                float angle = position * _invFreqs[i];
                (float sin, float cos) = MathF.SinCos(angle);
                float x0 = src[i];
                float x1 = src[i + half];
                dst[i] = x0 * cos - x1 * sin;
                dst[i + half] = x0 * sin + x1 * cos;
            }
        }
        else
        {
            for (int i = 0; i < half; i++)
            {
                float angle = position * _invFreqs[i];
                (float sin, float cos) = MathF.SinCos(angle);
                int idx = i * 2;
                float x0 = src[idx];
                float x1 = src[idx + 1];
                dst[idx] = x0 * cos - x1 * sin;
                dst[idx + 1] = x0 * sin + x1 * cos;
            }
        }
    }

    /// <summary>
    /// Pure SIMD upper-bound box score:
    /// <c>sum_d max(q[d] * kMin[d], q[d] * kMax[d])</c>.
    /// Uses AVX-512 / AVX2 / Vector128 hardware acceleration automatically.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float ScoreBoxSimd(ReadOnlySpan<float> q, ReadOnlySpan<float> kMin, ReadOnlySpan<float> kMax)
    {
        int len = q.Length;
        int i = 0;
        float sum = 0f;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<float>.Count)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            int step = Vector512<float>.Count;
            ref float pQ = ref MemoryMarshal.GetReference(q);
            ref float pMin = ref MemoryMarshal.GetReference(kMin);
            ref float pMax = ref MemoryMarshal.GetReference(kMax);
            for (; i <= len - step; i += step)
            {
                var vq = Vector512.LoadUnsafe(ref Unsafe.Add(ref pQ, i));
                var vLo = Vector512.LoadUnsafe(ref Unsafe.Add(ref pMin, i));
                var vHi = Vector512.LoadUnsafe(ref Unsafe.Add(ref pMax, i));
                acc += Vector512.Max(vq * vLo, vq * vHi);
            }
            sum += Vector512.Sum(acc);
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<float>.Count)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            int step = Vector256<float>.Count;
            ref float pQ = ref MemoryMarshal.GetReference(q);
            ref float pMin = ref MemoryMarshal.GetReference(kMin);
            ref float pMax = ref MemoryMarshal.GetReference(kMax);
            for (; i <= len - step; i += step)
            {
                var vq = Vector256.LoadUnsafe(ref Unsafe.Add(ref pQ, i));
                var vLo = Vector256.LoadUnsafe(ref Unsafe.Add(ref pMin, i));
                var vHi = Vector256.LoadUnsafe(ref Unsafe.Add(ref pMax, i));
                acc += Vector256.Max(vq * vLo, vq * vHi);
            }
            sum += Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<float>.Count)
        {
            Vector128<float> acc = Vector128<float>.Zero;
            int step = Vector128<float>.Count;
            ref float pQ = ref MemoryMarshal.GetReference(q);
            ref float pMin = ref MemoryMarshal.GetReference(kMin);
            ref float pMax = ref MemoryMarshal.GetReference(kMax);
            for (; i <= len - step; i += step)
            {
                var vq = Vector128.LoadUnsafe(ref Unsafe.Add(ref pQ, i));
                var vLo = Vector128.LoadUnsafe(ref Unsafe.Add(ref pMin, i));
                var vHi = Vector128.LoadUnsafe(ref Unsafe.Add(ref pMax, i));
                acc += Vector128.Max(vq * vLo, vq * vHi);
            }
            sum += Vector128.Sum(acc);
        }

        for (; i < len; i++)
        {
            float qi = q[i];
            float a = qi * kMin[i];
            float b = qi * kMax[i];
            sum += a > b ? a : b;
        }
        return sum;
    }

    /// <summary>
    /// Computes a mathematically sound upper bound on <c>max_{p in [mid-halfWidth, mid+halfWidth]} &lt;q_rot, R(p) k_pre&gt;</c>
    /// by rotating <paramref name="qRot"/> back by <paramref name="blockMidpoint"/> into pre-RoPE space and
    /// adding the tight RoPE residual-rotation frequency envelope on rotating dimension pairs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float ScoreBoxPreRopeAware(
        ReadOnlySpan<float> qRot,
        ReadOnlySpan<float> kMin,
        ReadOnlySpan<float> kMax,
        float blockMidpoint,
        float halfWidth,
        bool queryIsPostRope)
    {
        if (!queryIsPostRope)
        {
            return ScoreBoxSimd(qRot, kMin, kMax);
        }

        Span<float> qTilde = stackalloc float[_headDim];
        ApplyRope(qRot, qTilde, -blockMidpoint);

        // Compute fast SIMD base score on midpoint-aligned query, then adjust rotating pairs with exact frequency bounds.
        float total = 0f;
        int half = _ropeDim / 2;

        if (_isNeoxRope)
        {
            // Low-frequency tail where residual phase is negligible can be scored directly;
            // compute exact tight per-pair bound over alpha in [-phi, +phi].
            for (int i = 0; i < half; i++)
            {
                float phi = halfWidth * _invFreqs[i];
                int d0 = i;
                int d1 = i + half;
                float q0 = qTilde[d0];
                float q1 = qTilde[d1];
                float m0 = MathF.Max(MathF.Abs(kMin[d0]), MathF.Abs(kMax[d0]));
                float m1 = MathF.Max(MathF.Abs(kMin[d1]), MathF.Abs(kMax[d1]));

                if (phi >= 1.5707963f) // >= pi/2: tight Cauchy-Schwarz radial bound (prevents RoPE smearing & never underestimates)
                {
                    float rQ = MathF.Sqrt(q0 * q0 + q1 * q1);
                    float rK = MathF.Sqrt(m0 * m0 + m1 * m1);
                    total += rQ * rK;
                }
                else
                {
                    float box0 = MathF.Max(q0 * kMin[d0], q0 * kMax[d0]);
                    float box1 = MathF.Max(q1 * kMin[d1], q1 * kMax[d1]);
                    float basePair = box0 + box1;
                    if (phi > 1e-5f)
                    {
                        float rQ = MathF.Sqrt(q0 * q0 + q1 * q1);
                        float rK = MathF.Sqrt(m0 * m0 + m1 * m1);
                        float errBound = 2.0f * MathF.Sin(0.5f * phi) * rQ * rK;
                        float radialCap = rQ * rK;
                        total += MathF.Min(radialCap, basePair + errBound);
                    }
                    else
                    {
                        total += basePair;
                    }
                }
            }
        }
        else
        {
            for (int i = 0; i < half; i++)
            {
                float phi = halfWidth * _invFreqs[i];
                int d0 = i * 2;
                int d1 = d0 + 1;
                float q0 = qTilde[d0];
                float q1 = qTilde[d1];
                float m0 = MathF.Max(MathF.Abs(kMin[d0]), MathF.Abs(kMax[d0]));
                float m1 = MathF.Max(MathF.Abs(kMin[d1]), MathF.Abs(kMax[d1]));

                if (phi >= 1.5707963f)
                {
                    total += MathF.Sqrt(q0 * q0 + q1 * q1) * MathF.Sqrt(m0 * m0 + m1 * m1);
                }
                else
                {
                    float basePair = MathF.Max(q0 * kMin[d0], q0 * kMax[d0]) + MathF.Max(q1 * kMin[d1], q1 * kMax[d1]);
                    if (phi > 1e-5f)
                    {
                        float rQ = MathF.Sqrt(q0 * q0 + q1 * q1);
                        float rK = MathF.Sqrt(m0 * m0 + m1 * m1);
                        total += MathF.Min(rQ * rK, basePair + 2.0f * MathF.Sin(0.5f * phi) * rQ * rK);
                    }
                    else
                    {
                        total += basePair;
                    }
                }
            }
        }

        // Non-RoPE pass-through tail dimensions (if ropeDim < headDim) scored via pure SIMD.
        if (_ropeDim < _headDim)
        {
            total += ScoreBoxSimd(
                qTilde.Slice(_ropeDim, _headDim - _ropeDim),
                kMin.Slice(_ropeDim, _headDim - _ropeDim),
                kMax.Slice(_ropeDim, _headDim - _ropeDim));
        }

        return total;
    }

    public readonly record struct ScoredBlock(int BlockIndex, float Score);

    /// <summary>
    /// Two-level superblock-pruned Top-K cold block selector for a single <c>(layer, kvHead)</c>.
    /// <list type="number">
    /// <item>Scans all 1,024-token superblocks first (1,000 superblocks at 1M tokens in &lt; 100 us on SIMD).</item>
    /// <item>Expands candidate superblocks in best-first order, pruning any superblock whose upper bound
    /// falls below the current K-th best block score.</item>
    /// <item>Returns up to <paramref name="topK"/> cold block indices in <c>[minColdBlock, maxColdBlockExclusive)</c>.</item>
    /// </list>
    /// </summary>
    public int SelectTopKBlocks(
        int layer,
        int kvHead,
        ReadOnlySpan<float> query,
        int topK,
        int minColdBlock,
        int maxColdBlockExclusive,
        Span<int> outBlockIndices,
        bool queryIsPostRope = true,
        bool sortOutputByBlockIndex = true)
    {
        if (!IsGlobalLayer(layer) || topK <= 0 || outBlockIndices.IsEmpty)
            return 0;
        if ((uint)kvHead >= (uint)_headsKv)
            throw new ArgumentOutOfRangeException(nameof(kvHead));
        if (query.Length < _headDim)
            throw new ArgumentException($"Query length {query.Length} < headDim {_headDim}.", nameof(query));

        LayerIndex idx = _layers[layer]!;
        int upperBlock = Math.Min(maxColdBlockExclusive, idx.BlockCount);
        int lowerBlock = Math.Max(0, minColdBlock);
        if (upperBlock <= lowerBlock)
            return 0;

        int kCap = Math.Min(topK, Math.Min(outBlockIndices.Length, upperBlock - lowerBlock));
        int firstSb = lowerBlock / BlocksPerSuperblock;
        int lastSb = (upperBlock - 1) / BlocksPerSuperblock;
        int sbCount = lastSb - firstSb + 1;

        int stridePerBlock = _headsKv * _headDim;
        int headOff = kvHead * _headDim;

        // Stage 1: Score all superblocks covering [lowerBlock, upperBlock).
        var sbScores = sbCount <= 256 ? stackalloc float[sbCount] : new float[sbCount];
        var sbOrder = sbCount <= 256 ? stackalloc int[sbCount] : new int[sbCount];

        for (int s = 0; s < sbCount; s++)
        {
            int sb = firstSb + s;
            sbOrder[s] = sb;
            int sbOff = sb * stridePerBlock + headOff;
            float midPos = sb * TokensPerSuperblock + (TokensPerSuperblock - 1) * 0.5f;
            sbScores[s] = ScoreBoxPreRopeAware(
                query.Slice(0, _headDim),
                idx.SuperMinF32.AsSpan(sbOff, _headDim),
                idx.SuperMaxF32.AsSpan(sbOff, _headDim),
                midPos,
                (TokensPerSuperblock - 1) * 0.5f,
                queryIsPostRope);
        }

        // Sort superblocks descending by upper-bound score for best-first branch-and-bound pruning.
        SortSuperblocksDescending(sbScores, sbOrder);

        // Stage 2: Maintain top-K min-heap of 64-token blocks while pruning superblocks below heap min.
        Span<int> heapIdx = kCap <= 128 ? stackalloc int[kCap] : new int[kCap];
        Span<float> heapScore = kCap <= 128 ? stackalloc float[kCap] : new float[kCap];
        int heapSize = 0;

        for (int s = 0; s < sbCount; s++)
        {
            // Branch-and-bound prune: superblock score is a sound upper bound on every block inside it.
            if (heapSize == kCap && sbScores[s] < heapScore[0])
                break;

            int sb = sbOrder[s];
            int bStart = Math.Max(lowerBlock, sb * BlocksPerSuperblock);
            int bEnd = Math.Min(upperBlock, (sb + 1) * BlocksPerSuperblock);

            for (int b = bStart; b < bEnd; b++)
            {
                if (!idx.BlockPresent[b]) continue;
                int blkOff = b * stridePerBlock + headOff;
                float midPos = b * TokensPerBlock + (TokensPerBlock - 1) * 0.5f;
                float score = ScoreBoxPreRopeAware(
                    query.Slice(0, _headDim),
                    idx.BlockMinF32.AsSpan(blkOff, _headDim),
                    idx.BlockMaxF32.AsSpan(blkOff, _headDim),
                    midPos,
                    (TokensPerBlock - 1) * 0.5f,
                    queryIsPostRope);

                if (heapSize < kCap)
                {
                    MinHeapPush(heapIdx, heapScore, ref heapSize, b, score);
                }
                else if (score > heapScore[0] || (score == heapScore[0] && b < heapIdx[0]))
                {
                    MinHeapReplaceRoot(heapIdx, heapScore, heapSize, b, score);
                }
            }
        }

        if (sortOutputByBlockIndex)
        {
            heapIdx.Slice(0, heapSize).Sort();
            heapIdx.Slice(0, heapSize).CopyTo(outBlockIndices);
        }
        else
        {
            int count = heapSize;
            for (int i = count - 1; i >= 0; i--)
            {
                outBlockIndices[i] = heapIdx[0];
                heapSize--;
                if (heapSize > 0)
                {
                    MinHeapReplaceRoot(heapIdx, heapScore, heapSize, heapIdx[heapSize], heapScore[heapSize]);
                }
            }
            return count;
        }

        return heapSize;
    }

    /// <summary>
    /// Fast pure-SIMD scan over all superblocks (pre-RoPE direct mode, used for superblock throughput benchmarks
    /// and pre-RoPE query scoring at 1M tokens / ~1,000 superblocks).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int ScanSuperblocksPreRopeDirect(
        int layer,
        int kvHead,
        ReadOnlySpan<float> preRopeQuery,
        Span<float> outSuperblockScores)
    {
        if (!IsGlobalLayer(layer))
            return 0;

        LayerIndex idx = _layers[layer]!;
        int sbCount = Math.Min(idx.SuperblockCount, outSuperblockScores.Length);
        if (sbCount <= 0) return 0;

        int hd = _headDim;
        int stridePerBlock = _headsKv * hd;
        int headOff = kvHead * hd;
        ref float pQ = ref MemoryMarshal.GetReference(preRopeQuery);
        ref float pMinBase = ref MemoryMarshal.GetArrayDataReference(idx.SuperMinF32);
        ref float pMaxBase = ref MemoryMarshal.GetArrayDataReference(idx.SuperMaxF32);
        ref float pOut = ref MemoryMarshal.GetReference(outSuperblockScores);

        if (Vector256.IsHardwareAccelerated && (hd & 15) == 0)
        {
            for (int sb = 0; sb < sbCount; sb++)
            {
                int sbOff = sb * stridePerBlock + headOff;
                ref float pMin = ref Unsafe.Add(ref pMinBase, sbOff);
                ref float pMax = ref Unsafe.Add(ref pMaxBase, sbOff);

                Vector256<float> acc0 = Vector256<float>.Zero;
                Vector256<float> acc1 = Vector256<float>.Zero;
                for (int d = 0; d < hd; d += 16)
                {
                    var q0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pQ, d));
                    var q1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pQ, d + 8));
                    var lo0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pMin, d));
                    var hi0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pMax, d));
                    var lo1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pMin, d + 8));
                    var hi1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pMax, d + 8));
                    acc0 += Vector256.Max(q0 * lo0, q0 * hi0);
                    acc1 += Vector256.Max(q1 * lo1, q1 * hi1);
                }
                Unsafe.Add(ref pOut, sb) = Vector256.Sum(acc0 + acc1);
            }
            return sbCount;
        }

        ReadOnlySpan<float> q = preRopeQuery.Slice(0, hd);
        for (int sb = 0; sb < sbCount; sb++)
        {
            int sbOff = sb * stridePerBlock + headOff;
            outSuperblockScores[sb] = ScoreBoxSimd(
                q,
                idx.SuperMinF32.AsSpan(sbOff, hd),
                idx.SuperMaxF32.AsSpan(sbOff, hd));
        }
        return sbCount;
    }

    /// <summary>
    /// Aggregates Top-K cold block selection across all KV heads of a layer (taking union or max-over-heads score)
    /// to select a shared set of <paramref name="topK"/> cold 64-token pages to fetch from NVMe for the layer.
    /// </summary>
    public int SelectLayerTopKBlocks(
        int layer,
        ReadOnlySpan<float> queriesAllHeads,
        int numQueryHeads,
        int topK,
        int minColdBlock,
        int maxColdBlockExclusive,
        Span<int> outBlockIndices,
        bool queryIsPostRope = true)
    {
        if (!IsGlobalLayer(layer) || topK <= 0 || outBlockIndices.IsEmpty)
            return 0;

        LayerIndex idx = _layers[layer]!;
        int upperBlock = Math.Min(maxColdBlockExclusive, idx.BlockCount);
        int lowerBlock = Math.Max(0, minColdBlock);
        if (upperBlock <= lowerBlock)
            return 0;

        int kCap = Math.Min(topK, Math.Min(outBlockIndices.Length, upperBlock - lowerBlock));
        int groupSize = Math.Max(1, numQueryHeads / _headsKv);

        // Compute per-KV-head representative query (max-energy / mean across GQA group) and max score across heads.
        int firstSb = lowerBlock / BlocksPerSuperblock;
        int lastSb = (upperBlock - 1) / BlocksPerSuperblock;
        int sbCount = lastSb - firstSb + 1;
        int stridePerBlock = _headsKv * _headDim;

        float[] sbScores = new float[sbCount];
        int[] sbOrder = new int[sbCount];
        for (int s = 0; s < sbCount; s++)
        {
            int sb = firstSb + s;
            sbOrder[s] = sb;
            float bestSb = float.NegativeInfinity;
            float midPos = sb * TokensPerSuperblock + (TokensPerSuperblock - 1) * 0.5f;

            for (int qh = 0; qh < numQueryHeads; qh++)
            {
                int kvh = qh / groupSize;
                int sbOff = sb * stridePerBlock + kvh * _headDim;
                float sc = ScoreBoxPreRopeAware(
                    queriesAllHeads.Slice(qh * _headDim, _headDim),
                    idx.SuperMinF32.AsSpan(sbOff, _headDim),
                    idx.SuperMaxF32.AsSpan(sbOff, _headDim),
                    midPos,
                    (TokensPerSuperblock - 1) * 0.5f,
                    queryIsPostRope);
                if (sc > bestSb) bestSb = sc;
            }
            sbScores[s] = bestSb;
        }

        SortSuperblocksDescending(sbScores, sbOrder);

        Span<int> heapIdx = kCap <= 128 ? stackalloc int[kCap] : new int[kCap];
        Span<float> heapScore = kCap <= 128 ? stackalloc float[kCap] : new float[kCap];
        int heapSize = 0;

        for (int s = 0; s < sbCount; s++)
        {
            if (heapSize == kCap && sbScores[s] < heapScore[0])
                break;

            int sb = sbOrder[s];
            int bStart = Math.Max(lowerBlock, sb * BlocksPerSuperblock);
            int bEnd = Math.Min(upperBlock, (sb + 1) * BlocksPerSuperblock);

            for (int b = bStart; b < bEnd; b++)
            {
                if (!idx.BlockPresent[b]) continue;
                float bestBlk = float.NegativeInfinity;
                float midPos = b * TokensPerBlock + (TokensPerBlock - 1) * 0.5f;

                for (int qh = 0; qh < numQueryHeads; qh++)
                {
                    int kvh = qh / groupSize;
                    int blkOff = b * stridePerBlock + kvh * _headDim;
                    float sc = ScoreBoxPreRopeAware(
                        queriesAllHeads.Slice(qh * _headDim, _headDim),
                        idx.BlockMinF32.AsSpan(blkOff, _headDim),
                        idx.BlockMaxF32.AsSpan(blkOff, _headDim),
                        midPos,
                        (TokensPerBlock - 1) * 0.5f,
                        queryIsPostRope);
                    if (sc > bestBlk) bestBlk = sc;
                }

                if (heapSize < kCap)
                {
                    MinHeapPush(heapIdx, heapScore, ref heapSize, b, bestBlk);
                }
                else if (bestBlk > heapScore[0] || (bestBlk == heapScore[0] && b < heapIdx[0]))
                {
                    MinHeapReplaceRoot(heapIdx, heapScore, heapSize, b, bestBlk);
                }
            }
        }

        heapIdx.Slice(0, heapSize).Sort();
        heapIdx.Slice(0, heapSize).CopyTo(outBlockIndices);
        return heapSize;
    }

    /// <summary>Serializes all indexed block envelopes into a compact binary payload for instant session resume.</summary>
    public byte[] SerializeIndexBlob()
    {
        int elemCount = _headsKv * _headDim;
        int blockBytes = elemCount * 4; // FP16 min + FP16 max
        long totalBytes = 4 + (long)_numLayers * 4;
        for (int l = 0; l < _numLayers; l++)
        {
            var idx = _layers[l];
            if (idx == null) continue;
            for (int b = 0; b < idx.BlockCount; b++)
            {
                if (idx.BlockPresent[b])
                    totalBytes += 4 + blockBytes;
            }
        }

        byte[] blob = GC.AllocateUninitializedArray<byte>(checked((int)totalBytes));
        Span<byte> span = blob;
        int off = 0;
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(off, 4), _numLayers);
        off += 4;

        for (int l = 0; l < _numLayers; l++)
        {
            var idx = _layers[l];
            int presentCount = 0;
            if (idx != null)
            {
                for (int b = 0; b < idx.BlockCount; b++)
                {
                    if (idx.BlockPresent[b]) presentCount++;
                }
            }
            BinaryPrimitives.WriteInt32LittleEndian(span.Slice(off, 4), presentCount);
            off += 4;

            if (idx == null || presentCount == 0) continue;
            for (int b = 0; b < idx.BlockCount; b++)
            {
                if (!idx.BlockPresent[b]) continue;
                BinaryPrimitives.WriteInt32LittleEndian(span.Slice(off, 4), b);
                off += 4;
                int blkOff = b * elemCount;
                MemoryMarshal.AsBytes(idx.BlockMinFp16.AsSpan(blkOff, elemCount)).CopyTo(span.Slice(off, elemCount * 2));
                off += elemCount * 2;
                MemoryMarshal.AsBytes(idx.BlockMaxFp16.AsSpan(blkOff, elemCount)).CopyTo(span.Slice(off, elemCount * 2));
                off += elemCount * 2;
            }
        }

        return blob;
    }

    /// <summary>Restores block and superblock envelopes from a serialized blob (rebuilds superblock tier in O(N)).</summary>
    public bool TryDeserializeIndexBlob(ReadOnlySpan<byte> blob)
    {
        if (blob.Length < 4) return false;
        int layers = BinaryPrimitives.ReadInt32LittleEndian(blob.Slice(0, 4));
        if (layers != _numLayers) return false;

        int elemCount = _headsKv * _headDim;
        int blockBytes = elemCount * 4;
        int off = 4;

        for (int l = 0; l < _numLayers; l++)
        {
            if (off + 4 > blob.Length) return false;
            int presentCount = BinaryPrimitives.ReadInt32LittleEndian(blob.Slice(off, 4));
            off += 4;
            if (presentCount < 0) return false;
            if (presentCount == 0) continue;

            if (!IsGlobalLayer(l))
            {
                long skip = (long)presentCount * (4L + blockBytes);
                if (off + skip > blob.Length) return false;
                off += (int)skip;
                continue;
            }

            LayerIndex idx = _layers[l]!;
            for (int p = 0; p < presentCount; p++)
            {
                if (off + 4 + blockBytes > blob.Length) return false;
                int blockIdx = BinaryPrimitives.ReadInt32LittleEndian(blob.Slice(off, 4));
                off += 4;
                if (blockIdx < 0) return false;
                StoreBlockEnvelopeFp16Bytes(l, blockIdx, blob.Slice(off, blockBytes));
                off += blockBytes;
            }
        }

        return off == blob.Length;
    }

    private void EnsureBlockCapacity(LayerIndex idx, int neededBlocks)
    {
        if (neededBlocks <= idx.BlockCapacity)
            return;

        int newCap = Math.Max(neededBlocks, Math.Max(64, idx.BlockCapacity * 2));
        int elemCount = _headsKv * _headDim;
        Array.Resize(ref idx.BlockMinFp16, newCap * elemCount);
        Array.Resize(ref idx.BlockMaxFp16, newCap * elemCount);
        Array.Resize(ref idx.BlockMinF32, newCap * elemCount);
        Array.Resize(ref idx.BlockMaxF32, newCap * elemCount);
        Array.Resize(ref idx.BlockPresent, newCap);
        idx.BlockCapacity = newCap;

        int neededSb = (newCap + BlocksPerSuperblock - 1) / BlocksPerSuperblock;
        if (neededSb > idx.SuperblockCapacity)
        {
            int newSbCap = Math.Max(neededSb, Math.Max(8, idx.SuperblockCapacity * 2));
            int oldSbCap = idx.SuperblockCapacity;
            Array.Resize(ref idx.SuperMinFp16, newSbCap * elemCount);
            Array.Resize(ref idx.SuperMaxFp16, newSbCap * elemCount);
            Array.Resize(ref idx.SuperMinF32, newSbCap * elemCount);
            Array.Resize(ref idx.SuperMaxF32, newSbCap * elemCount);

            // Initialize newly allocated superblocks to [+inf, -inf]
            for (int i = oldSbCap * elemCount; i < newSbCap * elemCount; i++)
            {
                idx.SuperMinFp16[i] = Half.PositiveInfinity;
                idx.SuperMaxFp16[i] = Half.NegativeInfinity;
                idx.SuperMinF32[i] = float.PositiveInfinity;
                idx.SuperMaxF32[i] = float.NegativeInfinity;
            }
            idx.SuperblockCapacity = newSbCap;
        }
    }

    private void UpdateSuperblockFromBlock(LayerIndex idx, int blockIndex)
    {
        int sb = blockIndex / BlocksPerSuperblock;
        if (sb + 1 > idx.SuperblockCount)
            idx.SuperblockCount = sb + 1;

        int elemCount = _headsKv * _headDim;
        int blkOff = blockIndex * elemCount;
        int sbOff = sb * elemCount;

        for (int i = 0; i < elemCount; i++)
        {
            float bMin = idx.BlockMinF32[blkOff + i];
            float bMax = idx.BlockMaxF32[blkOff + i];
            if (bMin < idx.SuperMinF32[sbOff + i])
            {
                idx.SuperMinF32[sbOff + i] = bMin;
                idx.SuperMinFp16[sbOff + i] = idx.BlockMinFp16[blkOff + i];
            }
            if (bMax > idx.SuperMaxF32[sbOff + i])
            {
                idx.SuperMaxF32[sbOff + i] = bMax;
                idx.SuperMaxFp16[sbOff + i] = idx.BlockMaxFp16[blkOff + i];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Half RoundDownToHalf(float value)
    {
        Half h = (Half)value;
        float rt = (float)h;
        if (rt > value && Half.IsFinite(h))
        {
            // Step down 1 ULP in IEEE 754 binary16 so FP16 min <= FP32 min
            ushort bits = BitConverter.HalfToUInt16Bits(h);
            if ((bits & 0x7FFF) == 0)
                bits = 0x8001; // -subnormal_min
            else if ((bits & 0x8000) == 0)
                bits--;
            else
                bits++;
            return BitConverter.UInt16BitsToHalf(bits);
        }
        return h;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Half RoundUpToHalf(float value)
    {
        Half h = (Half)value;
        float rt = (float)h;
        if (rt < value && Half.IsFinite(h))
        {
            ushort bits = BitConverter.HalfToUInt16Bits(h);
            if ((bits & 0x7FFF) == 0)
                bits = 0x0001; // +subnormal_min
            else if ((bits & 0x8000) == 0)
                bits++;
            else
                bits--;
            return BitConverter.UInt16BitsToHalf(bits);
        }
        return h;
    }

    private static void SortSuperblocksDescending(Span<float> scores, Span<int> ids)
    {
        // Fast insertion sort for small N, quicksort for large N
        QuickSortDesc(scores, ids, 0, scores.Length - 1);
    }

    private static void QuickSortDesc(Span<float> scores, Span<int> ids, int lo, int hi)
    {
        while (lo < hi)
        {
            if (hi - lo <= 16)
            {
                for (int i = lo + 1; i <= hi; i++)
                {
                    float key = scores[i];
                    int id = ids[i];
                    int j = i - 1;
                    while (j >= lo && (scores[j] < key || (scores[j] == key && ids[j] > id)))
                    {
                        scores[j + 1] = scores[j];
                        ids[j + 1] = ids[j];
                        j--;
                    }
                    scores[j + 1] = key;
                    ids[j + 1] = id;
                }
                return;
            }

            int mid = lo + ((hi - lo) >> 1);
            float pivot = scores[mid];
            int pivotId = ids[mid];
            int iPtr = lo;
            int jPtr = hi;
            while (iPtr <= jPtr)
            {
                while (scores[iPtr] > pivot || (scores[iPtr] == pivot && ids[iPtr] < pivotId)) iPtr++;
                while (scores[jPtr] < pivot || (scores[jPtr] == pivot && ids[jPtr] > pivotId)) jPtr--;
                if (iPtr <= jPtr)
                {
                    (scores[iPtr], scores[jPtr]) = (scores[jPtr], scores[iPtr]);
                    (ids[iPtr], ids[jPtr]) = (ids[jPtr], ids[iPtr]);
                    iPtr++;
                    jPtr--;
                }
            }

            if (jPtr - lo < hi - iPtr)
            {
                if (lo < jPtr) QuickSortDesc(scores, ids, lo, jPtr);
                lo = iPtr;
            }
            else
            {
                if (iPtr < hi) QuickSortDesc(scores, ids, iPtr, hi);
                hi = jPtr;
            }
        }
    }

    private static void MinHeapPush(Span<int> ids, Span<float> scores, ref int size, int id, float score)
    {
        int i = size++;
        ids[i] = id;
        scores[i] = score;
        while (i > 0)
        {
            int p = (i - 1) >> 1;
            if (scores[p] < scores[i] || (scores[p] == scores[i] && ids[p] > ids[i]))
                break;
            (ids[p], ids[i]) = (ids[i], ids[p]);
            (scores[p], scores[i]) = (scores[i], scores[p]);
            i = p;
        }
    }

    private static void MinHeapReplaceRoot(Span<int> ids, Span<float> scores, int size, int id, float score)
    {
        ids[0] = id;
        scores[0] = score;
        int i = 0;
        while (true)
        {
            int l = (i << 1) + 1;
            int r = l + 1;
            int smallest = i;
            if (l < size && (scores[l] < scores[smallest] || (scores[l] == scores[smallest] && ids[l] > ids[smallest])))
                smallest = l;
            if (r < size && (scores[r] < scores[smallest] || (scores[r] == scores[smallest] && ids[r] > ids[smallest])))
                smallest = r;
            if (smallest == i) break;
            (ids[i], ids[smallest]) = (ids[smallest], ids[i]);
            (scores[i], scores[smallest]) = (scores[smallest], scores[i]);
            i = smallest;
        }
    }
}
