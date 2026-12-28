namespace Glacier.Inference.Quant;

using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Glacier.Inference.Gguf;

public static unsafe partial class QuantKernels
{
    /// <summary>
    /// Quantizes an unquantized FP32 weight array into 1.58-bit Ternary super-blocks (BlockTernary256).
    /// Uses BitNet b1.58 absolute-mean threshold scaling:
    /// d = mean(|W|), threshold = 0.5 * d.
    /// Weights are mapped to {-1, 0, +1} encoded as 2 bits (00=0, 01=+1, 10=-1, 11=0).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeTernary256(float* src, BlockTernary256* dst, int k)
    {
        int nb = k / QK_K;
        for (int b = 0; b < nb; b++)
        {
            float* srcBlock = src + b * QK_K;

            // 1. Calculate absolute mean scale d = (1 / 256) * sum(|w_i|)
            float absSum = 0f;
            for (int i = 0; i < QK_K; i++)
            {
                absSum += MathF.Abs(srcBlock[i]);
            }
            float d = absSum / QK_K;
            if (d < 1e-8f) d = 1e-8f;

            dst[b].Delta = (Half)d;
            dst[b].Pad = 0;

            float threshold = 0.5f * d;

            // 2. Quantize 256 weights into 64 bytes (4 weights per byte)
            for (int j = 0; j < 64; j++)
            {
                float w0 = srcBlock[j * 4 + 0];
                float w1 = srcBlock[j * 4 + 1];
                float w2 = srcBlock[j * 4 + 2];
                float w3 = srcBlock[j * 4 + 3];

                byte c0 = (byte)(w0 > threshold ? 1 : (w0 < -threshold ? 2 : 0));
                byte c1 = (byte)(w1 > threshold ? 1 : (w1 < -threshold ? 2 : 0));
                byte c2 = (byte)(w2 > threshold ? 1 : (w2 < -threshold ? 2 : 0));
                byte c3 = (byte)(w3 > threshold ? 1 : (w3 < -threshold ? 2 : 0));

                dst[b].Qs[j] = (byte)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
            }
        }
    }

    /// <summary>
    /// Span overload for QuantizeTernary256.
    /// </summary>
    public static void QuantizeTernary256(ReadOnlySpan<float> src, Span<BlockTernary256> dst)
    {
        fixed (float* pSrc = src)
        fixed (BlockTernary256* pDst = dst)
        {
            QuantizeTernary256(pSrc, pDst, src.Length);
        }
    }

    /// <summary>
    /// Dequantizes 1.58-bit Ternary super-blocks back into an FP32 array.
    /// Uses branchless sign reconstruction: val = ((code &amp; 1) - ((code &gt;&gt; 1) &amp; 1)) * d.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DequantizeTernary256(BlockTernary256* src, float* dst, int k)
    {
        int nb = k / QK_K;
        for (int b = 0; b < nb; b++)
        {
            float d = (float)src[b].Delta;
            float* dstBlock = dst + b * QK_K;

            for (int j = 0; j < 64; j++)
            {
                byte q = src[b].Qs[j];
                int c0 = q & 3;
                int c1 = (q >> 2) & 3;
                int c2 = (q >> 4) & 3;
                int c3 = (q >> 6) & 3;

                dstBlock[j * 4 + 0] = ((c0 & 1) - ((c0 >> 1) & 1)) * d;
                dstBlock[j * 4 + 1] = ((c1 & 1) - ((c1 >> 1) & 1)) * d;
                dstBlock[j * 4 + 2] = ((c2 & 1) - ((c2 >> 1) & 1)) * d;
                dstBlock[j * 4 + 3] = ((c3 & 1) - ((c3 >> 1) & 1)) * d;
            }
        }
    }

    /// <summary>
    /// Span overload for DequantizeTernary256.
    /// </summary>
    public static void DequantizeTernary256(ReadOnlySpan<BlockTernary256> src, Span<float> dst)
    {
        fixed (BlockTernary256* pSrc = src)
        fixed (float* pDst = dst)
        {
            DequantizeTernary256(pSrc, pDst, dst.Length);
        }
    }

    /// <summary>
    /// Multiplication-free vector dot product for 1.58-bit Ternary weights.
    /// The inner loop performs purely additions and subtractions of activation values (x),
    /// requiring only 1 scalar multiplication per super-block of 256 weights.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotTernary256(BlockTernary256* row, float* x, int k)
    {
        int nb = k / QK_K;
        if (Avx512F.IsSupported && Ssse3.IsSupported)
        {
            return VecDotTernary256_Avx512(row, x, nb);
        }
        if (Avx2.IsSupported && Ssse3.IsSupported)
        {
            return VecDotTernary256_Avx2(row, x, nb);
        }
        return VecDotTernary256_Scalar(row, x, nb);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float VecDotTernary256_Avx512(BlockTernary256* row, float* x, int nb)
    {
        float totalSum = 0f;
        Vector128<byte> mask03 = Vector128.Create((byte)0x03);
        Vector128<sbyte> lut16 = Vector128.Create(
            (sbyte)0, 1, -1, 0, 0, 1, -1, 0,
            0, 1, -1, 0, 0, 1, -1, 0);

        for (int b = 0; b < nb; b++)
        {
            float d = (float)row[b].Delta;
            byte* qs = row[b].Qs;
            float* xb = x + b * QK_K;

            Vector512<float> acc0 = Vector512<float>.Zero;
            Vector512<float> acc1 = Vector512<float>.Zero;
            Vector512<float> acc2 = Vector512<float>.Zero;
            Vector512<float> acc3 = Vector512<float>.Zero;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                Vector128<byte> raw = Vector128.Load(qs + chunk * 16);
                Vector128<sbyte> c0 = (raw & mask03).AsSByte();
                Vector128<sbyte> c1 = (Sse2.ShiftRightLogical(raw.AsUInt16(), 2).AsByte() & mask03).AsSByte();
                Vector128<sbyte> c2 = (Sse2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask03).AsSByte();
                Vector128<sbyte> c3 = (Sse2.ShiftRightLogical(raw.AsUInt16(), 6).AsByte() & mask03).AsSByte();

                Vector128<sbyte> w0 = Ssse3.Shuffle(lut16, c0);
                Vector128<sbyte> w1 = Ssse3.Shuffle(lut16, c1);
                Vector128<sbyte> w2 = Ssse3.Shuffle(lut16, c2);
                Vector128<sbyte> w3 = Ssse3.Shuffle(lut16, c3);

                Vector128<short> d01Lo = Sse2.UnpackLow(w0, w1).AsInt16();
                Vector128<short> d23Lo = Sse2.UnpackLow(w2, w3).AsInt16();
                Vector128<short> d01Hi = Sse2.UnpackHigh(w0, w1).AsInt16();
                Vector128<short> d23Hi = Sse2.UnpackHigh(w2, w3).AsInt16();

                Vector128<sbyte> g0 = Sse2.UnpackLow(d01Lo, d23Lo).AsSByte();
                Vector128<sbyte> g1 = Sse2.UnpackHigh(d01Lo, d23Lo).AsSByte();
                Vector128<sbyte> g2 = Sse2.UnpackLow(d01Hi, d23Hi).AsSByte();
                Vector128<sbyte> g3 = Sse2.UnpackHigh(d01Hi, d23Hi).AsSByte();

                float* xc = xb + chunk * 64;
                acc0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(g0)), Avx512F.LoadVector512(xc + 0), acc0);
                acc1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(g1)), Avx512F.LoadVector512(xc + 16), acc1);
                acc2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(g2)), Avx512F.LoadVector512(xc + 32), acc2);
                acc3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(g3)), Avx512F.LoadVector512(xc + 48), acc3);
            }

            Vector512<float> sum512 = (acc0 + acc1) + (acc2 + acc3);
            totalSum += Vector512.Sum(sum512) * d;
        }

        return totalSum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float VecDotTernary256_Avx2(BlockTernary256* row, float* x, int nb)
    {
        float totalSum = 0f;
        Vector128<byte> mask03 = Vector128.Create((byte)0x03);
        Vector128<sbyte> lut16 = Vector128.Create(
            (sbyte)0, 1, -1, 0, 0, 1, -1, 0,
            0, 1, -1, 0, 0, 1, -1, 0);

        for (int b = 0; b < nb; b++)
        {
            float d = (float)row[b].Delta;
            byte* qs = row[b].Qs;
            float* xb = x + b * QK_K;

            Vector256<float> acc0 = Vector256<float>.Zero;
            Vector256<float> acc1 = Vector256<float>.Zero;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                Vector128<byte> raw = Vector128.Load(qs + chunk * 16);
                Vector128<sbyte> c0 = (raw & mask03).AsSByte();
                Vector128<sbyte> c1 = (Sse2.ShiftRightLogical(raw.AsUInt16(), 2).AsByte() & mask03).AsSByte();
                Vector128<sbyte> c2 = (Sse2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask03).AsSByte();
                Vector128<sbyte> c3 = (Sse2.ShiftRightLogical(raw.AsUInt16(), 6).AsByte() & mask03).AsSByte();

                Vector128<sbyte> w0 = Ssse3.Shuffle(lut16, c0);
                Vector128<sbyte> w1 = Ssse3.Shuffle(lut16, c1);
                Vector128<sbyte> w2 = Ssse3.Shuffle(lut16, c2);
                Vector128<sbyte> w3 = Ssse3.Shuffle(lut16, c3);

                Vector128<short> d01Lo = Sse2.UnpackLow(w0, w1).AsInt16();
                Vector128<short> d23Lo = Sse2.UnpackLow(w2, w3).AsInt16();
                Vector128<short> d01Hi = Sse2.UnpackHigh(w0, w1).AsInt16();
                Vector128<short> d23Hi = Sse2.UnpackHigh(w2, w3).AsInt16();

                Vector128<sbyte> g0 = Sse2.UnpackLow(d01Lo, d23Lo).AsSByte();
                Vector128<sbyte> g1 = Sse2.UnpackHigh(d01Lo, d23Lo).AsSByte();
                Vector128<sbyte> g2 = Sse2.UnpackLow(d01Hi, d23Hi).AsSByte();
                Vector128<sbyte> g3 = Sse2.UnpackHigh(d01Hi, d23Hi).AsSByte();

                float* xc = xb + chunk * 64;
                Accumulate16_Avx2(g0, xc + 0, ref acc0, ref acc1);
                Accumulate16_Avx2(g1, xc + 16, ref acc0, ref acc1);
                Accumulate16_Avx2(g2, xc + 32, ref acc0, ref acc1);
                Accumulate16_Avx2(g3, xc + 48, ref acc0, ref acc1);
            }

            totalSum += Vector256.Sum(acc0 + acc1) * d;
        }

        return totalSum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Accumulate16_Avx2(Vector128<sbyte> g, float* x, ref Vector256<float> acc0, ref Vector256<float> acc1)
    {
        Vector256<float> f0 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(g));
        Vector256<float> f1 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(g, 8)));
        Vector256<float> x0 = Avx.LoadVector256(x);
        Vector256<float> x1 = Avx.LoadVector256(x + 8);
        if (Fma.IsSupported)
        {
            acc0 = Fma.MultiplyAdd(f0, x0, acc0);
            acc1 = Fma.MultiplyAdd(f1, x1, acc1);
        }
        else
        {
            acc0 = Avx.Add(acc0, Avx.Multiply(f0, x0));
            acc1 = Avx.Add(acc1, Avx.Multiply(f1, x1));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float VecDotTernary256_Scalar(BlockTernary256* row, float* x, int nb)
    {
        float totalSum = 0f;

        for (int b = 0; b < nb; b++)
        {
            float d = (float)row[b].Delta;
            float blockAcc = 0f;
            float* xBlock = x + b * QK_K;

            for (int j = 0; j < 64; j++)
            {
                byte q = row[b].Qs[j];
                int c0 = q & 3;
                int c1 = (q >> 2) & 3;
                int c2 = (q >> 4) & 3;
                int c3 = (q >> 6) & 3;

                if (c0 == 1) blockAcc += xBlock[j * 4 + 0];
                else if (c0 == 2) blockAcc -= xBlock[j * 4 + 0];

                if (c1 == 1) blockAcc += xBlock[j * 4 + 1];
                else if (c1 == 2) blockAcc -= xBlock[j * 4 + 1];

                if (c2 == 1) blockAcc += xBlock[j * 4 + 2];
                else if (c2 == 2) blockAcc -= xBlock[j * 4 + 2];

                if (c3 == 1) blockAcc += xBlock[j * 4 + 3];
                else if (c3 == 2) blockAcc -= xBlock[j * 4 + 3];
            }

            totalSum += blockAcc * d;
        }

        return totalSum;
    }

    // =========================================================================
    // Strix 3-Weight AVX-512 VBMI T-MAC 2-bit GEMV (tmac_vbmi_gemv_2bit)
    // Layout:
    //   nRows % 64 == 0 (interleaved 64-row tiles), nCols % 96 == 0 (nGroups = nCols / 96).
    //   packedWeights: [nRows/64, nGroups, 8 quads, 192 bytes] (2.00 bpw: 4 x 6-bit triple indices in 3 x 64B).
    //   groupScales:   [nRows/64, nGroups, 64] FP32 per-row group scales; levels {-3, -1, 1, 3}.
    // =========================================================================

    private static ReadOnlySpan<sbyte> TMac2BitLevels => [-3, -1, 1, 3];

    /// <summary>
    /// Packs FP32 weights (<c>[nRows, nCols]</c>, <c>nRows % 64 == 0</c>, <c>nCols % 96 == 0</c>)
    /// into Strix's 2.00 bpw interleaved 64-row T-MAC layout for <see cref="TMacVbmiGemv2Bit(byte*, float*, float*, float*, int, int)"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackTMac2Bit(
        float* weightsF32,
        int nRows,
        int nCols,
        byte* packedWeightsOut,
        float* groupScalesOut)
    {
        if (nRows <= 0 || nCols <= 0 || (nRows % 64) != 0 || (nCols % 96) != 0)
            throw new ArgumentException("PackTMac2Bit requires nRows % 64 == 0 and nCols % 96 == 0.");

        int nTiles = nRows / 64;
        int nGroups = nCols / 96;

        for (int tile = 0; tile < nTiles; tile++)
        {
            byte* wTile = packedWeightsOut + (long)tile * nGroups * (8 * 192);
            float* sTile = groupScalesOut + (long)tile * nGroups * 64;

            for (int g = 0; g < nGroups; g++)
            {
                byte* wg = wTile + (long)g * (8 * 192);
                float* sg = sTile + (long)g * 64;

                for (int r = 0; r < 64; r++)
                {
                    float* srcRow = weightsF32 + (long)(tile * 64 + r) * nCols + g * 96;
                    float amax = 0f;
                    for (int c = 0; c < 96; c++)
                    {
                        float a = MathF.Abs(srcRow[c]);
                        if (a > amax) amax = a;
                    }
                    float scale = amax > 0f ? amax / 3.0f : 0f;
                    sg[r] = scale;
                    float invScale = scale > 0f ? 1.0f / scale : 0f;

                    for (int q = 0; q < 8; q++)
                    {
                        byte* p = wg + q * 192;
                        float* xq = srcRow + q * 12;

                        int idx0 = EncodeTriple2Bit(xq + 0, invScale);
                        int idx1 = EncodeTriple2Bit(xq + 3, invScale);
                        int idx2 = EncodeTriple2Bit(xq + 6, invScale);
                        int idx3 = EncodeTriple2Bit(xq + 9, invScale);

                        p[0 + r] = (byte)(idx0 | ((idx3 & 0x03) << 6));
                        p[64 + r] = (byte)(idx1 | ((idx3 & 0x0C) << 4));
                        p[128 + r] = (byte)(idx2 | ((idx3 & 0x30) << 2));
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int EncodeTriple2Bit(float* w, float invScale)
    {
        int q0 = QuantizeLevel2Bit(w[0] * invScale);
        int q1 = QuantizeLevel2Bit(w[1] * invScale);
        int q2 = QuantizeLevel2Bit(w[2] * invScale);
        return q0 | (q1 << 2) | (q2 << 4);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int QuantizeLevel2Bit(float v)
    {
        if (v < -2.0f) return 0; // -3
        if (v < 0.0f) return 1;  // -1
        if (v < 2.0f) return 2;  // +1
        return 3;                // +3
    }

    [StructLayout(LayoutKind.Sequential, Size = 2080)]
    private struct TMacActGroup96
    {
        public fixed sbyte Lut[32 * 64];
        public fixed float Scale[8];
    }

    [ThreadStatic]
    private static byte* s_tmacActScratch;
    [ThreadStatic]
    private static nuint s_tmacActScratchBytes;

    // Static 64-entry level tables for exact vectorized 3-weight LUT construction (levels {-3, -1, +1, +3}):
    // index idx in [0..63]: q0 = idx & 3, q1 = (idx >> 2) & 3, q2 = (idx >> 4) & 3.
    private static readonly float[] TMacLvl0 = CreateTMacLvlTable(0);
    private static readonly float[] TMacLvl1 = CreateTMacLvlTable(2);
    private static readonly float[] TMacLvl2 = CreateTMacLvlTable(4);

    private static float[] CreateTMacLvlTable(int shift)
    {
        var arr = new float[64];
        ReadOnlySpan<sbyte> lv = [-3, -1, 1, 3];
        for (int i = 0; i < 64; i++)
            arr[i] = lv[(i >> shift) & 3];
        return arr;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void BuildLut3Int8(float a0, float a1, float a2, float invScale, sbyte* lut)
    {
        float s0 = a0 * invScale;
        float s1 = a1 * invScale;
        float s2 = a2 * invScale;

        if (Avx512F.IsSupported && Avx512BW.IsSupported)
        {
            var vs0 = Vector512.Create(s0);
            var vs1 = Vector512.Create(s1);
            var vs2 = Vector512.Create(s2);
            var vMin = Vector512.Create(-31);
            var vMax = Vector512.Create(31);

            fixed (float* pL0 = TMacLvl0, pL1 = TMacLvl1, pL2 = TMacLvl2)
            {
                for (int k = 0; k < 64; k += 16)
                {
                    var v2 = Vector512.Load(pL2 + k) * vs2;
                    var v12 = Avx512F.FusedMultiplyAdd(Vector512.Load(pL1 + k), vs1, v2);
                    var v012 = Avx512F.FusedMultiplyAdd(Vector512.Load(pL0 + k), vs0, v12);
                    var qi = Avx512F.Min(Avx512F.Max(Avx512F.ConvertToVector512Int32(Vector512.Round(v012)), vMin), vMax);
                    Avx512F.ConvertToVector128SByteWithSaturation(qi).Store(lut + k);
                }
            }
            return;
        }

        var levels = TMac2BitLevels;
        for (int q2 = 0; q2 < 4; q2++)
        {
            float base2 = levels[q2] * s2;
            int off2 = q2 * 16;
            for (int q1 = 0; q1 < 4; q1++)
            {
                float base12 = base2 + levels[q1] * s1;
                int off1 = off2 + q1 * 4;
                for (int q0 = 0; q0 < 4; q0++)
                {
                    int val = (int)MathF.Round(base12 + levels[q0] * s0);
                    if (val < -31) val = -31;
                    else if (val > 31) val = 31;
                    lut[off1 + q0] = (sbyte)val;
                }
            }
        }
    }

    private readonly struct TMacLutBuildContext
    {
        public readonly float* XIn;
        public readonly TMacActGroup96* ActGroups;

        public TMacLutBuildContext(float* xIn, TMacActGroup96* actGroups)
        {
            XIn = xIn;
            ActGroups = actGroups;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TMacBuildLutGroupRange(int startGroup, int endGroup, nint context)
    {
        TMacLutBuildContext* ctx = (TMacLutBuildContext*)context;
        float* xIn = ctx->XIn;
        TMacActGroup96* actGroups = ctx->ActGroups;

        for (int g = startGroup; g < endGroup; g++)
        {
            float* xg = xIn + (long)g * 96;
            TMacActGroup96* ag = actGroups + g;

            for (int q = 0; q < 8; q++)
            {
                float* xq = xg + q * 12;
                float maxTri = 0f;
                for (int t = 0; t < 4; t++)
                {
                    float s = 3.0f * (MathF.Abs(xq[t * 3 + 0]) + MathF.Abs(xq[t * 3 + 1]) + MathF.Abs(xq[t * 3 + 2]));
                    if (s > maxTri) maxTri = s;
                }
                float sc = maxTri / 31.0f;
                float isc = sc > 0f ? 1.0f / sc : 0f;
                ag->Scale[q] = sc;
                for (int t = 0; t < 4; t++)
                {
                    BuildLut3Int8(xq[t * 3 + 0], xq[t * 3 + 1], xq[t * 3 + 2], isc, ag->Lut + (q * 4 + t) * 64);
                }
            }
        }
    }

    /// <summary>
    /// Executes Strix's 3-weight LUT 2-bit T-MAC GEMV (<c>tmac_vbmi_gemv_2bit</c>) using
    /// <see cref="Avx512Vbmi.PermuteVar64x8(Vector512{sbyte}, Vector512{sbyte})"/> on x86 Zen 4/5 hardware
    /// with portable fallback on other architectures.
    /// <para>
    /// Strictly for weights already quantized to 2-bit T-MAC layout; never silently degrades Q4 weights.
    /// </para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TMacVbmiGemv2Bit(
        byte* packedWeights,
        float* groupScales,
        float* xIn,
        float* yOut,
        int nRows,
        int nCols) =>
        TMacVbmiGemv2Bit(packedWeights, groupScales, xIn, yOut, nRows, nCols, useDualBusPool: false, dualBusMaxThreads: 0);

    /// <summary>
    /// Executes Strix's 3-weight LUT 2-bit T-MAC GEMV with optional dispatch onto <see cref="DualBusCpuMoePool"/>
    /// (capped pinned physical cores for concurrent GPU+CPU MoE overlap on hybrid laptops).
    /// Zero per-call OS heap allocations via a thread-local 64B-aligned activation LUT slab.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TMacVbmiGemv2Bit(
        byte* packedWeights,
        float* groupScales,
        float* xIn,
        float* yOut,
        int nRows,
        int nCols,
        bool useDualBusPool,
        int dualBusMaxThreads = 0)
    {
        if (packedWeights == null || groupScales == null || xIn == null || yOut == null)
            return;
        if (nRows <= 0 || nCols <= 0 || (nRows % 64) != 0 || (nCols % 96) != 0)
            throw new ArgumentException("TMacVbmiGemv2Bit requires nRows % 64 == 0 and nCols % 96 == 0.");

        int nGroups = nCols / 96;
        int nTiles = nRows / 64;

        nuint needBytes = (nuint)((long)nGroups * sizeof(TMacActGroup96));
        if (needBytes > s_tmacActScratchBytes)
        {
            byte* newBuf = (byte*)NativeMemory.AlignedAlloc(needBytes, 64);
            if (s_tmacActScratch != null) NativeMemory.AlignedFree(s_tmacActScratch);
            s_tmacActScratch = newBuf;
            s_tmacActScratchBytes = needBytes;
        }
        TMacActGroup96* actGroups = (TMacActGroup96*)s_tmacActScratch;

        var lutCtx = new TMacLutBuildContext(xIn, actGroups);
        if (nGroups >= 8)
        {
            if (useDualBusPool)
                DualBusCpuMoePool.ParallelFor(nGroups, &TMacBuildLutGroupRange, (nint)(&lutCtx), minItemsPerWorker: 2, maxWorkers: dualBusMaxThreads);
            else
                GlacierCpuPool.ParallelFor(nGroups, &TMacBuildLutGroupRange, (nint)(&lutCtx), minItemsPerWorker: 2);
        }
        else
        {
            TMacBuildLutGroupRange(0, nGroups, (nint)(&lutCtx));
        }

        var ctx = new TMacGemvContext(packedWeights, groupScales, actGroups, yOut, nGroups);
        if (nTiles >= 4)
        {
            if (useDualBusPool)
                DualBusCpuMoePool.ParallelFor(nTiles, &TMacGemvTileRange, (nint)(&ctx), minItemsPerWorker: 1, maxWorkers: dualBusMaxThreads);
            else
                GlacierCpuPool.ParallelFor(nTiles, &TMacGemvTileRange, (nint)(&ctx), minItemsPerWorker: 1);
        }
        else
        {
            TMacGemvTileRange(0, nTiles, (nint)(&ctx));
        }
    }

    private readonly struct TMacGemvContext
    {
        public readonly byte* PackedWeights;
        public readonly float* GroupScales;
        public readonly TMacActGroup96* ActGroups;
        public readonly float* YOut;
        public readonly int NGroups;

        public TMacGemvContext(byte* packedWeights, float* groupScales, TMacActGroup96* actGroups, float* yOut, int nGroups)
        {
            PackedWeights = packedWeights;
            GroupScales = groupScales;
            ActGroups = actGroups;
            YOut = yOut;
            NGroups = nGroups;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TMacGemvTileRange(int startTile, int endTile, nint context)
    {
        TMacGemvContext* ctx = (TMacGemvContext*)context;
        int nGroups = ctx->NGroups;
        byte* packedWeights = ctx->PackedWeights;
        float* groupScales = ctx->GroupScales;
        TMacActGroup96* actPtr = ctx->ActGroups;
        float* yOut = ctx->YOut;

        if (Avx512Vbmi.IsSupported && Avx512F.IsSupported && Avx512BW.IsSupported)
        {
            Vector512<sbyte> m3f = Vector512.Create((sbyte)0x3F);
            Vector512<sbyte> m03 = Vector512.Create((sbyte)0x03);
            Vector512<sbyte> m0c = Vector512.Create((sbyte)0x0C);
            Vector512<sbyte> m30 = Vector512.Create((sbyte)0x30);

            for (int tile = startTile; tile < endTile; tile++)
            {
                Vector512<float> f0 = Vector512<float>.Zero;
                Vector512<float> f1 = Vector512<float>.Zero;
                Vector512<float> f2 = Vector512<float>.Zero;
                Vector512<float> f3 = Vector512<float>.Zero;

                byte* wTile = packedWeights + (long)tile * nGroups * (8 * 192);
                float* sTile = groupScales + (long)tile * nGroups * 64;

                for (int g = 0; g < nGroups; g++)
                {
                    byte* wg = wTile + (long)g * (8 * 192);
                    float* sg = sTile + (long)g * 64;
                    TMacActGroup96* ag = actPtr + g;

                    Vector512<float> ws0 = Avx512F.LoadVector512(sg + 0);
                    Vector512<float> ws1 = Avx512F.LoadVector512(sg + 16);
                    Vector512<float> ws2 = Avx512F.LoadVector512(sg + 32);
                    Vector512<float> ws3 = Avx512F.LoadVector512(sg + 48);

                    for (int q = 0; q < 8; q++)
                    {
                        byte* p = wg + q * 192;
                        Vector512<sbyte> b0 = Vector512.Load(p + 0).AsSByte();
                        Vector512<sbyte> b1 = Vector512.Load(p + 64).AsSByte();
                        Vector512<sbyte> b2 = Vector512.Load(p + 128).AsSByte();

                        Vector512<sbyte> idx0 = b0 & m3f;
                        Vector512<sbyte> idx1 = b1 & m3f;
                        Vector512<sbyte> idx2 = b2 & m3f;
                        Vector512<sbyte> idx3 =
                            (Avx512BW.ShiftRightLogical(b0.AsUInt16(), 6).AsSByte() & m03) |
                            (Avx512BW.ShiftRightLogical(b1.AsUInt16(), 4).AsSByte() & m0c) |
                            (Avx512BW.ShiftRightLogical(b2.AsUInt16(), 2).AsSByte() & m30);

                        Vector512<sbyte> lut0 = Vector512.Load(ag->Lut + (q * 4 + 0) * 64);
                        Vector512<sbyte> lut1 = Vector512.Load(ag->Lut + (q * 4 + 1) * 64);
                        Vector512<sbyte> lut2 = Vector512.Load(ag->Lut + (q * 4 + 2) * 64);
                        Vector512<sbyte> lut3 = Vector512.Load(ag->Lut + (q * 4 + 3) * 64);

                        Vector512<sbyte> s8 =
                            Avx512BW.Add(
                                Avx512BW.Add(Avx512Vbmi.PermuteVar64x8(lut0, idx0), Avx512Vbmi.PermuteVar64x8(lut1, idx1)),
                                Avx512BW.Add(Avx512Vbmi.PermuteVar64x8(lut2, idx2), Avx512Vbmi.PermuteVar64x8(lut3, idx3)));

                        Vector512<float> asVec = Vector512.Create(ag->Scale[q]);
                        Vector128<sbyte> c0 = Avx512F.ExtractVector128(s8.AsInt32(), 0).AsSByte();
                        Vector128<sbyte> c1 = Avx512F.ExtractVector128(s8.AsInt32(), 1).AsSByte();
                        Vector128<sbyte> c2 = Avx512F.ExtractVector128(s8.AsInt32(), 2).AsSByte();
                        Vector128<sbyte> c3 = Avx512F.ExtractVector128(s8.AsInt32(), 3).AsSByte();

                        f0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(c0)), ws0 * asVec, f0);
                        f1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(c1)), ws1 * asVec, f1);
                        f2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(c2)), ws2 * asVec, f2);
                        f3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(c3)), ws3 * asVec, f3);
                    }
                }

                float* yt = yOut + (long)tile * 64;
                Avx512F.Store(yt + 0, f0);
                Avx512F.Store(yt + 16, f1);
                Avx512F.Store(yt + 32, f2);
                Avx512F.Store(yt + 48, f3);
            }
            return;
        }

        // Portable scalar LUT fallback for non-AVX512VBMI platforms (e.g., ARM64/Android).
        for (int tile = startTile; tile < endTile; tile++)
        {
            byte* wTile = packedWeights + (long)tile * nGroups * (8 * 192);
            float* sTile = groupScales + (long)tile * nGroups * 64;
            float* yt = yOut + (long)tile * 64;
            new Span<float>(yt, 64).Clear();

            for (int g = 0; g < nGroups; g++)
            {
                byte* wg = wTile + (long)g * (8 * 192);
                float* sg = sTile + (long)g * 64;
                TMacActGroup96* ag = actPtr + g;

                for (int q = 0; q < 8; q++)
                {
                    byte* p = wg + q * 192;
                    sbyte* l0 = ag->Lut + (q * 4 + 0) * 64;
                    sbyte* l1 = ag->Lut + (q * 4 + 1) * 64;
                    sbyte* l2 = ag->Lut + (q * 4 + 2) * 64;
                    sbyte* l3 = ag->Lut + (q * 4 + 3) * 64;
                    float qScale = ag->Scale[q];

                    for (int r = 0; r < 64; r++)
                    {
                        byte b0 = p[0 + r], b1 = p[64 + r], b2 = p[128 + r];
                        int i0 = b0 & 0x3F;
                        int i1 = b1 & 0x3F;
                        int i2 = b2 & 0x3F;
                        int i3 = ((b0 >> 6) & 0x03) | ((b1 >> 4) & 0x0C) | ((b2 >> 2) & 0x30);
                        int sum = l0[i0] + l1[i1] + l2[i2] + l3[i3];
                        yt[r] += sum * qScale * sg[r];
                    }
                }
            }
        }
    }
}
