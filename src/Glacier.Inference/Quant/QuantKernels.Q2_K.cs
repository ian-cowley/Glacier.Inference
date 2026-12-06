namespace Glacier.Inference.Quant;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics.Arm;

public static unsafe partial class QuantKernels
{
    /// <summary>
    /// Computes dot product between a Q2_K quantized row and a float vector x of length k.
    /// Super-block size = 256 elements in 84 bytes (~2.625 bits per weight).
    /// Used in advanced variable quantization (GEMQ / BitsMoE) for ultra-compact cold experts.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ2_K(BlockQ2_K* row, float* x, int k)
    {
        int nb = k / QK_K;
        if (Avx512F.IsSupported)
        {
            return VecDotQ2_K_Avx512(row, x, nb);
        }
        if (Avx2.IsSupported)
        {
            return VecDotQ2_K_Avx2(row, x, nb);
        }
        return VecDotQ2_K_Scalar(row, x, nb);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float VecDotQ2_K_Avx512(BlockQ2_K* row, float* x, int nb)
    {
        float sum = 0f;
        var mask03 = Vector256.Create((byte)0x03);

        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            float min = (float)row[i].DeltaMin;
            byte* q = row[i].Qs;
            byte* sc = row[i].Scales;

            int isIdx = 0;
            for (int n = 0; n < QK_K; n += 128)
            {
                Vector256<byte> raw32 = Vector256.Load(q);
                Vector256<byte> p0 = raw32 & mask03;
                Vector256<byte> p1 = Vector256.ShiftRightLogical(raw32.AsUInt16(), 2).AsByte() & mask03;
                Vector256<byte> p2 = Vector256.ShiftRightLogical(raw32.AsUInt16(), 4).AsByte() & mask03;
                Vector256<byte> p3 = Vector256.ShiftRightLogical(raw32.AsUInt16(), 6).AsByte() & mask03;

                sum += AccumulateQ2_K_Plane32_Avx512(p0, sc[isIdx], sc[isIdx + 1], d, min, x);
                sum += AccumulateQ2_K_Plane32_Avx512(p1, sc[isIdx + 2], sc[isIdx + 3], d, min, x + 32);
                sum += AccumulateQ2_K_Plane32_Avx512(p2, sc[isIdx + 4], sc[isIdx + 5], d, min, x + 64);
                sum += AccumulateQ2_K_Plane32_Avx512(p3, sc[isIdx + 6], sc[isIdx + 7], d, min, x + 96);

                x += 128;
                q += 32;
                isIdx += 8;
            }
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float AccumulateQ2_K_Plane32_Avx512(
        Vector256<byte> qPlane,
        byte sc0,
        byte sc1,
        float d,
        float min,
        float* x)
    {
        Vector512<float> fq0 = Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(qPlane.GetLower()));
        Vector512<float> fq1 = Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(qPlane.GetUpper()));
        Vector512<float> vx0 = Avx512F.LoadVector512(x);
        Vector512<float> vx1 = Avx512F.LoadVector512(x + 16);

        float dl0 = d * (sc0 & 0x0F);
        float ml0 = min * (sc0 >> 4);
        float dl1 = d * (sc1 & 0x0F);
        float ml1 = min * (sc1 >> 4);

        return (dl0 * Vector512.Sum(fq0 * vx0) - ml0 * Vector512.Sum(vx0))
             + (dl1 * Vector512.Sum(fq1 * vx1) - ml1 * Vector512.Sum(vx1));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float VecDotQ2_K_Avx2(BlockQ2_K* row, float* x, int nb)
    {
        float sum = 0f;
        var mask03 = Vector256.Create((byte)0x03);

        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            float min = (float)row[i].DeltaMin;
            byte* q = row[i].Qs;
            byte* sc = row[i].Scales;

            int isIdx = 0;
            for (int n = 0; n < QK_K; n += 128)
            {
                Vector256<byte> raw32 = Vector256.Load(q);
                Vector256<byte> p0 = raw32 & mask03;
                Vector256<byte> p1 = Vector256.ShiftRightLogical(raw32.AsUInt16(), 2).AsByte() & mask03;
                Vector256<byte> p2 = Vector256.ShiftRightLogical(raw32.AsUInt16(), 4).AsByte() & mask03;
                Vector256<byte> p3 = Vector256.ShiftRightLogical(raw32.AsUInt16(), 6).AsByte() & mask03;

                sum += AccumulateQ2_K_Plane32_Avx2(p0, sc[isIdx], sc[isIdx + 1], d, min, x);
                sum += AccumulateQ2_K_Plane32_Avx2(p1, sc[isIdx + 2], sc[isIdx + 3], d, min, x + 32);
                sum += AccumulateQ2_K_Plane32_Avx2(p2, sc[isIdx + 4], sc[isIdx + 5], d, min, x + 64);
                sum += AccumulateQ2_K_Plane32_Avx2(p3, sc[isIdx + 6], sc[isIdx + 7], d, min, x + 96);

                x += 128;
                q += 32;
                isIdx += 8;
            }
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float AccumulateQ2_K_Plane32_Avx2(
        Vector256<byte> qPlane,
        byte sc0,
        byte sc1,
        float d,
        float min,
        float* x)
    {
        Vector128<byte> lo16 = qPlane.GetLower();
        Vector128<byte> hi16 = qPlane.GetUpper();

        Vector256<float> fq0a = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(lo16));
        Vector256<float> fq0b = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(lo16, 8)));
        Vector256<float> fq1a = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(hi16));
        Vector256<float> fq1b = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(hi16, 8)));

        Vector256<float> vx0a = Avx.LoadVector256(x);
        Vector256<float> vx0b = Avx.LoadVector256(x + 8);
        Vector256<float> vx1a = Avx.LoadVector256(x + 16);
        Vector256<float> vx1b = Avx.LoadVector256(x + 24);

        float dl0 = d * (sc0 & 0x0F);
        float ml0 = min * (sc0 >> 4);
        float dl1 = d * (sc1 & 0x0F);
        float ml1 = min * (sc1 >> 4);

        float dot0 = Vector256.Sum(fq0a * vx0a + fq0b * vx0b);
        float sumX0 = Vector256.Sum(vx0a + vx0b);
        float dot1 = Vector256.Sum(fq1a * vx1a + fq1b * vx1b);
        float sumX1 = Vector256.Sum(vx1a + vx1b);

        return (dl0 * dot0 - ml0 * sumX0) + (dl1 * dot1 - ml1 * sumX1);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float VecDotQ2_K_Scalar(BlockQ2_K* row, float* x, int nb)
    {
        float sum = 0f;

        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            float min = (float)row[i].DeltaMin;
            byte* q = row[i].Qs;
            byte* sc = row[i].Scales;

            int is_idx = 0;
            for (int n = 0; n < QK_K; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; ++j)
                {
                    byte scaleByte0 = sc[is_idx++];
                    float dl0 = d * (scaleByte0 & 0x0F);
                    float ml0 = min * (scaleByte0 >> 4);

                    float sub0 = 0f;
                    for (int l = 0; l < 16; ++l)
                    {
                        int qVal = (q[l + 0] >> shift) & 3;
                        sub0 += (dl0 * qVal - ml0) * x[l];
                    }
                    sum += sub0;
                    x += 16;

                    byte scaleByte1 = sc[is_idx++];
                    float dl1 = d * (scaleByte1 & 0x0F);
                    float ml1 = min * (scaleByte1 >> 4);

                    float sub1 = 0f;
                    for (int l = 0; l < 16; ++l)
                    {
                        int qVal = (q[l + 16] >> shift) & 3;
                        sub1 += (dl1 * qVal - ml1) * x[l];
                    }
                    sum += sub1;
                    x += 16;

                    shift += 2;
                }
                q += 32;
            }
        }

        return sum;
    }

    /// <summary>
    /// Multi-row SIMD matrix-vector multiplication <c>y = W * x</c> for Q2_K weights (<c>[nRows, k]</c>).
    /// Precomputes 16-element activation sums once across all rows and dispatches 4-row parallel workers.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatVecMulQ2_K(BlockQ2_K* weightData, float* x, float* y, int k, int nRows)
    {
        if (nRows <= 0 || k <= 0) return;
        int nb = k / QK_K;
        int blocksPerRow = nb;

        if (nRows >= 64)
        {
            var ctx = new MatVecQ2KContext(weightData, x, y, k, nb, blocksPerRow);
            GlacierCpuPool.ParallelFor(nRows, &MatVecQ2KRange, (nint)(&ctx), minItemsPerWorker: 16);
            return;
        }

        for (int r = 0; r < nRows; r++)
        {
            y[r] = VecDotQ2_K(weightData + (long)r * blocksPerRow, x, k);
        }
    }

    private readonly struct MatVecQ2KContext
    {
        public readonly BlockQ2_K* Weights;
        public readonly float* X;
        public readonly float* Y;
        public readonly int K;
        public readonly int Nb;
        public readonly int BlocksPerRow;

        public MatVecQ2KContext(BlockQ2_K* weights, float* x, float* y, int k, int nb, int blocksPerRow)
        {
            Weights = weights;
            X = x;
            Y = y;
            K = k;
            Nb = nb;
            BlocksPerRow = blocksPerRow;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MatVecQ2KRange(int start, int end, nint context)
    {
        MatVecQ2KContext* ctx = (MatVecQ2KContext*)context;
        int r = start;
        int nb = ctx->Nb;
        int stride = ctx->BlocksPerRow;
        BlockQ2_K* basePtr = ctx->Weights;
        float* x = ctx->X;
        float* y = ctx->Y;

        if (Avx512F.IsSupported)
        {
            for (; r + 4 <= end; r += 4)
            {
                VecDot4Q2_K_Avx512(
                    basePtr + (long)r * stride,
                    basePtr + (long)(r + 1) * stride,
                    basePtr + (long)(r + 2) * stride,
                    basePtr + (long)(r + 3) * stride,
                    x,
                    nb,
                    out y[r],
                    out y[r + 1],
                    out y[r + 2],
                    out y[r + 3]);
            }
        }

        for (; r < end; r++)
        {
            y[r] = VecDotQ2_K(basePtr + (long)r * stride, x, ctx->K);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VecDot4Q2_K_Avx512(
        BlockQ2_K* r0, BlockQ2_K* r1, BlockQ2_K* r2, BlockQ2_K* r3,
        float* x, int nb,
        out float y0, out float y1, out float y2, out float y3)
    {
        float acc0 = 0f, acc1 = 0f, acc2 = 0f, acc3 = 0f;
        var mask03 = Vector256.Create((byte)0x03);

        for (int i = 0; i < nb; i++)
        {
            float d0 = (float)r0[i].Delta, m0 = (float)r0[i].DeltaMin;
            float d1 = (float)r1[i].Delta, m1 = (float)r1[i].DeltaMin;
            float d2 = (float)r2[i].Delta, m2 = (float)r2[i].DeltaMin;
            float d3 = (float)r3[i].Delta, m3 = (float)r3[i].DeltaMin;

            byte* q0Base = r0[i].Qs, s0Base = r0[i].Scales;
            byte* q1Base = r1[i].Qs, s1Base = r1[i].Scales;
            byte* q2Base = r2[i].Qs, s2Base = r2[i].Scales;
            byte* q3Base = r3[i].Qs, s3Base = r3[i].Scales;

            for (int half = 0; half < 2; half++)
            {
                int qOff = half * 32;
                int sOff = half * 8;

                Vector256<byte> raw0 = Vector256.Load(q0Base + qOff);
                Vector256<byte> raw1 = Vector256.Load(q1Base + qOff);
                Vector256<byte> raw2 = Vector256.Load(q2Base + qOff);
                Vector256<byte> raw3 = Vector256.Load(q3Base + qOff);

                for (int sh = 0; sh < 4; sh++)
                {
                    int shiftBits = sh * 2;
                    Vector512<float> vxLo = Avx512F.LoadVector512(x);
                    Vector512<float> vxHi = Avx512F.LoadVector512(x + 16);
                    float sumXLo = Vector512.Sum(vxLo);
                    float sumXHi = Vector512.Sum(vxHi);

                    Vector256<byte> p0 = (shiftBits == 0 ? raw0 : Vector256.ShiftRightLogical(raw0.AsUInt16(), shiftBits).AsByte()) & mask03;
                    Vector256<byte> p1 = (shiftBits == 0 ? raw1 : Vector256.ShiftRightLogical(raw1.AsUInt16(), shiftBits).AsByte()) & mask03;
                    Vector256<byte> p2 = (shiftBits == 0 ? raw2 : Vector256.ShiftRightLogical(raw2.AsUInt16(), shiftBits).AsByte()) & mask03;
                    Vector256<byte> p3 = (shiftBits == 0 ? raw3 : Vector256.ShiftRightLogical(raw3.AsUInt16(), shiftBits).AsByte()) & mask03;

                    int sbIdx = sOff + sh * 2;
                    acc0 += DotQ2KPairKnownXSums(p0, s0Base[sbIdx], s0Base[sbIdx + 1], d0, m0, vxLo, vxHi, sumXLo, sumXHi);
                    acc1 += DotQ2KPairKnownXSums(p1, s1Base[sbIdx], s1Base[sbIdx + 1], d1, m1, vxLo, vxHi, sumXLo, sumXHi);
                    acc2 += DotQ2KPairKnownXSums(p2, s2Base[sbIdx], s2Base[sbIdx + 1], d2, m2, vxLo, vxHi, sumXLo, sumXHi);
                    acc3 += DotQ2KPairKnownXSums(p3, s3Base[sbIdx], s3Base[sbIdx + 1], d3, m3, vxLo, vxHi, sumXLo, sumXHi);
                    x += 32;
                }
            }
        }

        y0 = acc0; y1 = acc1; y2 = acc2; y3 = acc3;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotQ2KPairKnownXSums(
        Vector256<byte> qPlane,
        byte sc0,
        byte sc1,
        float d,
        float min,
        Vector512<float> vxLo,
        Vector512<float> vxHi,
        float sumXLo,
        float sumXHi)
    {
        Vector512<float> fq0 = Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(qPlane.GetLower()));
        Vector512<float> fq1 = Vector512.ConvertToSingle(Avx512F.ConvertToVector512Int32(qPlane.GetUpper()));
        float dl0 = d * (sc0 & 0x0F);
        float ml0 = min * (sc0 >> 4);
        float dl1 = d * (sc1 & 0x0F);
        float ml1 = min * (sc1 >> 4);
        return (dl0 * Vector512.Sum(fq0 * vxLo) - ml0 * sumXLo)
             + (dl1 * Vector512.Sum(fq1 * vxHi) - ml1 * sumXHi);
    }

    /// <summary>
    /// Dequantizes a Q2_K block row into target float destination.
    /// Super-block size = 256 elements in 84 bytes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DequantizeQ2_K(BlockQ2_K* row, float* dst, int k)
    {
        int nb = k / QK_K;
        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            float min = (float)row[i].DeltaMin;
            byte* q = row[i].Qs;
            byte* sc = row[i].Scales;

            int is_idx = 0;
            for (int n = 0; n < QK_K; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; ++j)
                {
                    byte scaleByte0 = sc[is_idx++];
                    float dl0 = d * (scaleByte0 & 0x0F);
                    float ml0 = min * (scaleByte0 >> 4);

                    for (int l = 0; l < 16; ++l)
                    {
                        int qVal = (q[l + 0] >> shift) & 3;
                        dst[l] = dl0 * qVal - ml0;
                    }
                    dst += 16;

                    byte scaleByte1 = sc[is_idx++];
                    float dl1 = d * (scaleByte1 & 0x0F);
                    float ml1 = min * (scaleByte1 >> 4);

                    for (int l = 0; l < 16; ++l)
                    {
                        int qVal = (q[l + 16] >> shift) & 3;
                        dst[l] = dl1 * qVal - ml1;
                    }
                    dst += 16;

                    shift += 2;
                }
                q += 32;
            }
        }
    }
}
