namespace Glacier.Inference.Quant;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Glacier.Inference.Gguf;

public static unsafe partial class QuantKernels
{
    private static readonly bool UseQ8Vnni =
        Environment.GetEnvironmentVariable("GLACIER_CPU_VNNI") != "0";

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanUseQ8Vnni(GgufType type, int nCols) =>
        UseQ8Vnni &&
        (nCols & 63) == 0 &&
        (Avx512BW.IsSupported || Avx2.IsSupported) &&
        type is GgufType.Q4_K or GgufType.Q6_K or GgufType.Q8_0 or GgufType.Q4_0 or GgufType.Q2_0;

    private static bool IsAvx512BwPath
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Avx512BW.IsSupported;
    }

    private static bool IsAvx512Q8_0Path
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Avx512BW.IsSupported && AvxVnni.IsSupported;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<int> DotU8S8_64(Vector512<byte> wU8, Vector512<sbyte> qxS8, Vector512<short> vOnes16)
    {
        // Valid for wU8 in [0..63] and qxS8 in [-127..127]: max pair sum = 2*63*127 = 16002 < 32767.
        var prod16 = Avx512BW.MultiplyAddAdjacent(wU8, qxS8);
        return Avx512BW.MultiplyAddAdjacent(prod16, vOnes16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<int> DotU8S8_64_Unbiased(Vector512<byte> wU8, Vector512<sbyte> qxS8)
    {
        // Always uses AvxVnni 256-bit pairs (no int16 intermediate overflow even when wU8 is 0..255).
        var lo = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, wU8.GetLower(), qxS8.GetLower());
        var hi = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, wU8.GetUpper(), qxS8.GetUpper());
        return Vector512.Create(lo, hi);
    }

    // =========================================================================
    // Activation Quantization: float[k] -> BlockQ8Act64[k / 64]
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeQ8Act64(float* x, BlockQ8Act64* dst, int k)
    {
        int nb = k >> 6;
        if (Avx512F.IsSupported && Avx512BW.IsSupported)
        {
            var vAbsMask = Vector512.Create(0x7FFFFFFF).AsSingle();
            var vMaxI32 = Vector512.Create(127);
            var vMinI32 = Vector512.Create(-127);

            for (int i = 0; i < nb; i++)
            {
                float* xp = x + (i << 6);
                BlockQ8Act64* blk = dst + i;

                var v0 = Vector512.Load(xp + 0);
                var v1 = Vector512.Load(xp + 16);
                var v2 = Vector512.Load(xp + 32);
                var v3 = Vector512.Load(xp + 48);

                var absLo = Avx512F.Max(v0 & vAbsMask, v1 & vAbsMask);
                var absHi = Avx512F.Max(v2 & vAbsMask, v3 & vAbsMask);
                float amaxLo = HorizontalMax512(absLo);
                float amaxHi = HorizontalMax512(absHi);

                float scaleLo = amaxLo / 127.0f;
                float scaleHi = amaxHi / 127.0f;
                float invLo = amaxLo > 1e-30f ? 127.0f / amaxLo : 0.0f;
                float invHi = amaxHi > 1e-30f ? 127.0f / amaxHi : 0.0f;

                var vInvLo = Vector512.Create(invLo);
                var vInvHi = Vector512.Create(invHi);

                var qi0 = Avx512F.Min(Avx512F.Max(Avx512F.ConvertToVector512Int32(Vector512.Round(v0 * vInvLo)), vMinI32), vMaxI32);
                var qi1 = Avx512F.Min(Avx512F.Max(Avx512F.ConvertToVector512Int32(Vector512.Round(v1 * vInvLo)), vMinI32), vMaxI32);
                var qi2 = Avx512F.Min(Avx512F.Max(Avx512F.ConvertToVector512Int32(Vector512.Round(v2 * vInvHi)), vMinI32), vMaxI32);
                var qi3 = Avx512F.Min(Avx512F.Max(Avx512F.ConvertToVector512Int32(Vector512.Round(v3 * vInvHi)), vMinI32), vMaxI32);

                Avx512F.ConvertToVector128SByteWithSaturation(qi0).Store(blk->Qs + 0);
                Avx512F.ConvertToVector128SByteWithSaturation(qi1).Store(blk->Qs + 16);
                Avx512F.ConvertToVector128SByteWithSaturation(qi2).Store(blk->Qs + 32);
                Avx512F.ConvertToVector128SByteWithSaturation(qi3).Store(blk->Qs + 48);

                blk->ScaleLo = scaleLo;
                blk->ScaleHi = scaleHi;
                blk->SumXLo = Vector512.Sum(v0 + v1);
                blk->SumXHi = Vector512.Sum(v2 + v3);

                int s0 = Vector512.Sum(qi0);
                int s1 = Vector512.Sum(qi1);
                int s2 = Vector512.Sum(qi2);
                int s3 = Vector512.Sum(qi3);
                blk->SumQ0 = (short)s0;
                blk->SumQ1 = (short)s1;
                blk->SumQ2 = (short)s2;
                blk->SumQ3 = (short)s3;
                blk->SumQLo32 = s0 + s1;
                blk->SumQHi32 = s2 + s3;
            }
            return;
        }

        if (Avx2.IsSupported)
        {
            var vAbsMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            var vMaxI32 = Vector256.Create(127);
            var vMinI32 = Vector256.Create(-127);

            for (int i = 0; i < nb; i++)
            {
                float* xp = x + (i << 6);
                BlockQ8Act64* blk = dst + i;

                var v0 = Vector256.Load(xp + 0);
                var v1 = Vector256.Load(xp + 8);
                var v2 = Vector256.Load(xp + 16);
                var v3 = Vector256.Load(xp + 24);
                var v4 = Vector256.Load(xp + 32);
                var v5 = Vector256.Load(xp + 40);
                var v6 = Vector256.Load(xp + 48);
                var v7 = Vector256.Load(xp + 56);

                var maxLo = Avx.Max(Avx.Max(v0 & vAbsMask, v1 & vAbsMask), Avx.Max(v2 & vAbsMask, v3 & vAbsMask));
                var maxHi = Avx.Max(Avx.Max(v4 & vAbsMask, v5 & vAbsMask), Avx.Max(v6 & vAbsMask, v7 & vAbsMask));
                float amaxLo = HorizontalMax256(maxLo);
                float amaxHi = HorizontalMax256(maxHi);

                float scaleLo = amaxLo / 127.0f;
                float scaleHi = amaxHi / 127.0f;
                float invLo = amaxLo > 1e-30f ? 127.0f / amaxLo : 0.0f;
                float invHi = amaxHi > 1e-30f ? 127.0f / amaxHi : 0.0f;
                var vInvLo = Vector256.Create(invLo);
                var vInvHi = Vector256.Create(invHi);

                var q0 = Avx2.Min(Avx2.Max(Avx.ConvertToVector256Int32(Vector256.Round(v0 * vInvLo)), vMinI32), vMaxI32);
                var q1 = Avx2.Min(Avx2.Max(Avx.ConvertToVector256Int32(Vector256.Round(v1 * vInvLo)), vMinI32), vMaxI32);
                var q2 = Avx2.Min(Avx2.Max(Avx.ConvertToVector256Int32(Vector256.Round(v2 * vInvLo)), vMinI32), vMaxI32);
                var q3 = Avx2.Min(Avx2.Max(Avx.ConvertToVector256Int32(Vector256.Round(v3 * vInvLo)), vMinI32), vMaxI32);
                var q4 = Avx2.Min(Avx2.Max(Avx.ConvertToVector256Int32(Vector256.Round(v4 * vInvHi)), vMinI32), vMaxI32);
                var q5 = Avx2.Min(Avx2.Max(Avx.ConvertToVector256Int32(Vector256.Round(v5 * vInvHi)), vMinI32), vMaxI32);
                var q6 = Avx2.Min(Avx2.Max(Avx.ConvertToVector256Int32(Vector256.Round(v6 * vInvHi)), vMinI32), vMaxI32);
                var q7 = Avx2.Min(Avx2.Max(Avx.ConvertToVector256Int32(Vector256.Round(v7 * vInvHi)), vMinI32), vMaxI32);

                StorePacked16(q0, q1, blk->Qs + 0);
                StorePacked16(q2, q3, blk->Qs + 16);
                StorePacked16(q4, q5, blk->Qs + 32);
                StorePacked16(q6, q7, blk->Qs + 48);

                blk->ScaleLo = scaleLo;
                blk->ScaleHi = scaleHi;
                blk->SumXLo = Vector256.Sum((v0 + v1) + (v2 + v3));
                blk->SumXHi = Vector256.Sum((v4 + v5) + (v6 + v7));

                int s0 = Vector256.Sum(q0 + q1);
                int s1 = Vector256.Sum(q2 + q3);
                int s2 = Vector256.Sum(q4 + q5);
                int s3 = Vector256.Sum(q6 + q7);
                blk->SumQ0 = (short)s0;
                blk->SumQ1 = (short)s1;
                blk->SumQ2 = (short)s2;
                blk->SumQ3 = (short)s3;
                blk->SumQLo32 = s0 + s1;
                blk->SumQHi32 = s2 + s3;
            }
            return;
        }

        for (int i = 0; i < nb; i++)
        {
            float* xp = x + (i << 6);
            BlockQ8Act64* blk = dst + i;

            float amaxLo = 0f, sumXLo = 0f;
            for (int j = 0; j < 32; j++)
            {
                float v = xp[j];
                sumXLo += v;
                float av = MathF.Abs(v);
                if (av > amaxLo) amaxLo = av;
            }
            float amaxHi = 0f, sumXHi = 0f;
            for (int j = 32; j < 64; j++)
            {
                float v = xp[j];
                sumXHi += v;
                float av = MathF.Abs(v);
                if (av > amaxHi) amaxHi = av;
            }

            float invLo = amaxLo > 1e-30f ? 127.0f / amaxLo : 0f;
            float invHi = amaxHi > 1e-30f ? 127.0f / amaxHi : 0f;
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = 0; j < 16; j++)
            {
                int a = Math.Clamp((int)MathF.Round(xp[j] * invLo), -127, 127);
                int b = Math.Clamp((int)MathF.Round(xp[j + 16] * invLo), -127, 127);
                int c = Math.Clamp((int)MathF.Round(xp[j + 32] * invHi), -127, 127);
                int d = Math.Clamp((int)MathF.Round(xp[j + 48] * invHi), -127, 127);
                blk->Qs[j] = (sbyte)a; s0 += a;
                blk->Qs[j + 16] = (sbyte)b; s1 += b;
                blk->Qs[j + 32] = (sbyte)c; s2 += c;
                blk->Qs[j + 48] = (sbyte)d; s3 += d;
            }
            blk->ScaleLo = amaxLo / 127.0f;
            blk->ScaleHi = amaxHi / 127.0f;
            blk->SumXLo = sumXLo;
            blk->SumXHi = sumXHi;
            blk->SumQ0 = (short)s0;
            blk->SumQ1 = (short)s1;
            blk->SumQ2 = (short)s2;
            blk->SumQ3 = (short)s3;
            blk->SumQLo32 = s0 + s1;
            blk->SumQHi32 = s2 + s3;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StorePacked16(Vector256<int> q0, Vector256<int> q1, sbyte* dst)
    {
        var p16 = Avx2.PackSignedSaturate(q0, q1);
        p16 = Avx2.Permute4x64(p16.AsInt64(), 0xD8).AsInt16();
        var p8 = Avx2.PackSignedSaturate(p16, p16);
        p8 = Avx2.Permute4x64(p8.AsInt64(), 0xD8).AsSByte();
        p8.GetLower().Store(dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalMax512(Vector512<float> v)
    {
        var h256 = Avx.Max(v.GetLower(), v.GetUpper());
        return HorizontalMax256(h256);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalMax256(Vector256<float> v)
    {
        var h128 = Sse.Max(v.GetLower(), v.GetUpper());
        var s1 = Sse.Max(h128, Sse.MoveHighToLow(h128, h128));
        var s2 = Sse.Max(s1, Sse.Shuffle(s1, s1, 0x55));
        return s2.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> MakeScale2x32(float lo, float hi) =>
        Vector512.Create(Vector256.Create(lo), Vector256.Create(hi));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> MakeScale4x16(float s0, float s1, float s2, float s3) =>
        Vector512.Create(
            Vector256.Create(Vector128.Create(s0), Vector128.Create(s1)),
            Vector256.Create(Vector128.Create(s2), Vector128.Create(s3)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> DotU8S8_32_Avx2(Vector256<byte> wU8, Vector256<sbyte> qxS8, Vector256<short> vOnes16)
    {
        if (AvxVnni.IsSupported)
            return AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, wU8, qxS8);
        var prod16 = Avx2.MultiplyAddAdjacent(wU8, qxS8);
        return Avx2.MultiplyAddAdjacent(prod16, vOnes16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> DotS8S8_32_Avx2(Vector256<sbyte> wS8, Vector256<sbyte> qxS8, Vector256<short> vOnes16)
    {
        // qxS8 is strictly in [-127, 127], so Avx2.Sign(qxS8, wS8) never overflows and pair product <= 128*127*2 < 32767.
        var wAbs = Avx2.Abs(wS8);
        var qSigned = Avx2.Sign(qxS8, wS8);
        var prod16 = Avx2.MultiplyAddAdjacent(wAbs, qSigned);
        return Avx2.MultiplyAddAdjacent(prod16, vOnes16);
    }

    // =========================================================================
    // AVX-512 VNNI & AVX2 MatVecMul (1-row tail & 4-row tiled) Dispatch
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float ComputeDotQ8(GgufType type, byte* rowPtr, BlockQ8Act64* qx, int nCols) =>
        type switch
        {
            GgufType.Q4_K => VecDotQ4_K_Q8((BlockQ4_K*)rowPtr, qx, nCols),
            GgufType.Q6_K => VecDotQ6_K_Q8((BlockQ6_K*)rowPtr, qx, nCols),
            GgufType.Q8_0 => VecDotQ8_0_Q8((BlockQ8_0*)rowPtr, qx, nCols),
            GgufType.Q4_0 => VecDotQ4_0_Q8((BlockQ4_0*)rowPtr, qx, nCols),
            GgufType.Q2_0 => VecDotQ2_0_Q8((BlockQ2_0*)rowPtr, qx, nCols),
            GgufType.GgmlQ2_0 => VecDotGgmlQ2_0_Q8((BlockGgmlQ2_0*)rowPtr, qx, nCols),
            _ => throw new NotSupportedException($"Unsupported Q8 VNNI type: {type}")
        };

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ComputeDot4RowsQ8(
        GgufType type,
        byte* r0, byte* r1, byte* r2, byte* r3,
        BlockQ8Act64* qx, int nCols,
        out float y0, out float y1, out float y2, out float y3)
    {
        switch (type)
        {
            case GgufType.Q4_K:
                VecDot4RowsQ4_K_Q8((BlockQ4_K*)r0, (BlockQ4_K*)r1, (BlockQ4_K*)r2, (BlockQ4_K*)r3, qx, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q6_K:
                VecDot4RowsQ6_K_Q8((BlockQ6_K*)r0, (BlockQ6_K*)r1, (BlockQ6_K*)r2, (BlockQ6_K*)r3, qx, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q8_0:
                VecDot4RowsQ8_0_Q8((BlockQ8_0*)r0, (BlockQ8_0*)r1, (BlockQ8_0*)r2, (BlockQ8_0*)r3, qx, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q4_0:
                VecDot4RowsQ4_0_Q8((BlockQ4_0*)r0, (BlockQ4_0*)r1, (BlockQ4_0*)r2, (BlockQ4_0*)r3, qx, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q2_0:
                VecDot4RowsQ2_0_Q8((BlockQ2_0*)r0, (BlockQ2_0*)r1, (BlockQ2_0*)r2, (BlockQ2_0*)r3, qx, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.GgmlQ2_0:
                VecDot4RowsGgmlQ2_0_Q8((BlockGgmlQ2_0*)r0, (BlockGgmlQ2_0*)r1, (BlockGgmlQ2_0*)r2, (BlockGgmlQ2_0*)r3, qx, nCols, out y0, out y1, out y2, out y3);
                break;
            default:
                throw new NotSupportedException($"Unsupported Q8 VNNI type: {type}");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ComputeDot4BatchQ8(
        GgufType type,
        byte* rowPtr,
        BlockQ8Act64* qx0, BlockQ8Act64* qx1, BlockQ8Act64* qx2, BlockQ8Act64* qx3,
        int nCols,
        out float y0, out float y1, out float y2, out float y3)
    {
        switch (type)
        {
            case GgufType.Q4_K:
                VecDot4BatchQ4_K_Q8((BlockQ4_K*)rowPtr, qx0, qx1, qx2, qx3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q6_K:
                VecDot4BatchQ6_K_Q8((BlockQ6_K*)rowPtr, qx0, qx1, qx2, qx3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q8_0:
                VecDot4BatchQ8_0_Q8((BlockQ8_0*)rowPtr, qx0, qx1, qx2, qx3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q4_0:
                VecDot4BatchQ4_0_Q8((BlockQ4_0*)rowPtr, qx0, qx1, qx2, qx3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q2_0:
                VecDot4BatchQ2_0_Q8((BlockQ2_0*)rowPtr, qx0, qx1, qx2, qx3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.GgmlQ2_0:
                VecDot4BatchGgmlQ2_0_Q8((BlockGgmlQ2_0*)rowPtr, qx0, qx1, qx2, qx3, nCols, out y0, out y1, out y2, out y3);
                break;
            default:
                throw new NotSupportedException($"Unsupported Q8 VNNI type: {type}");
        }
    }

    // =========================================================================
    // 1. Q4_K (VNNI / AVX2 Q8)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DecodeQ4KSubScales(byte* scales, int isIdx, out byte sc0, out byte m0, out byte sc1, out byte m1)
    {
        if (isIdx < 4)
        {
            sc0 = (byte)(scales[isIdx] & 63);
            m0 = (byte)(scales[isIdx + 4] & 63);
            sc1 = (byte)(scales[isIdx + 1] & 63);
            m1 = (byte)(scales[isIdx + 5] & 63);
        }
        else
        {
            sc0 = (byte)((scales[isIdx + 4] & 0x0F) | ((scales[isIdx - 4] >> 6) << 4));
            m0 = (byte)((scales[isIdx + 4] >> 4) | ((scales[isIdx] >> 6) << 4));
            sc1 = (byte)((scales[isIdx + 5] & 0x0F) | ((scales[isIdx - 3] >> 6) << 4));
            m1 = (byte)((scales[isIdx + 5] >> 4) | ((scales[isIdx + 1] >> 6) << 4));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<byte> UnpackQ4K64(byte* q, Vector256<byte> mask0F)
    {
        var raw = Vector256.Load(q);
        return Vector512.Create(raw & mask0F, Vector256.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask0F);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ4_K_Q8(BlockQ4_K* row, BlockQ8Act64* qx, int k)
    {
        int nb = k / QK_K;
        float minSum = 0f;

        if (IsAvx512BwPath)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var ones16 = Vector512.Create((short)1);
            var acc = Vector512<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                float min = (float)row[i].DeltaMin;
                byte* scales = row[i].Scales;
                byte* q = row[i].Qs;
                BlockQ8Act64* qBlk = qx + (i << 2);

                for (int g = 0; g < 4; g++)
                {
                    DecodeQ4KSubScales(scales, g * 2, out byte sc0, out byte m0, out byte sc1, out byte m1);
                    BlockQ8Act64* qb = qBlk + g;
                    var dotI32 = DotU8S8_64(UnpackQ4K64(q + g * 32, mask0F), Vector512.Load(qb->Qs), ones16);
                    var vScale = MakeScale2x32(d * sc0 * qb->ScaleLo, d * sc1 * qb->ScaleHi);
                    acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dotI32), vScale, acc);
                    minSum += min * (m0 * qb->SumXLo + m1 * qb->SumXHi);
                }
            }
            return Vector512.Sum(acc) - minSum;
        }

        if (Avx2.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var ones16 = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                float min = (float)row[i].DeltaMin;
                byte* scales = row[i].Scales;
                byte* q = row[i].Qs;
                BlockQ8Act64* qBlk = qx + (i << 2);

                for (int g = 0; g < 4; g++)
                {
                    DecodeQ4KSubScales(scales, g * 2, out byte sc0, out byte m0, out byte sc1, out byte m1);
                    BlockQ8Act64* qb = qBlk + g;
                    var raw = Vector256.Load(q + g * 32);
                    var loDot = DotU8S8_32_Avx2(raw & mask0F, Vector256.Load(qb->Qs), ones16);
                    var hiDot = DotU8S8_32_Avx2(Avx2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask0F, Vector256.Load(qb->Qs + 32), ones16);
                    var sLo = Vector256.Create(d * sc0 * qb->ScaleLo);
                    var sHi = Vector256.Create(d * sc1 * qb->ScaleHi);
                    acc = Fma.IsSupported
                        ? Fma.MultiplyAdd(Vector256.ConvertToSingle(hiDot), sHi, Fma.MultiplyAdd(Vector256.ConvertToSingle(loDot), sLo, acc))
                        : acc + Vector256.ConvertToSingle(loDot) * sLo + Vector256.ConvertToSingle(hiDot) * sHi;
                    minSum += min * (m0 * qb->SumXLo + m1 * qb->SumXHi);
                }
            }
            return Vector256.Sum(acc) - minSum;
        }

        return 0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4RowsQ4_K_Q8(
        BlockQ4_K* r0, BlockQ4_K* r1, BlockQ4_K* r2, BlockQ4_K* r3,
        BlockQ8Act64* qx, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        int nb = k / QK_K;
        float min0 = 0f, min1 = 0f, min2 = 0f, min3 = 0f;

        if (IsAvx512BwPath)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var ones16 = Vector512.Create((short)1);
            var a0 = Vector512<float>.Zero;
            var a1 = Vector512<float>.Zero;
            var a2 = Vector512<float>.Zero;
            var a3 = Vector512<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                if (Sse.IsSupported && i + 2 < nb)
                {
                    Sse.Prefetch0(r0 + i + 2);
                    Sse.Prefetch0(r1 + i + 2);
                    Sse.Prefetch0(r2 + i + 2);
                    Sse.Prefetch0(r3 + i + 2);
                }
                // Convert all 8 FP16 block scales (d0..d3, dn0..dn3) at once via branchless exact SIMD.
                var vH = Vector128.Create(
                    *(ushort*)&r0[i].Delta, *(ushort*)&r0[i].DeltaMin,
                    *(ushort*)&r1[i].Delta, *(ushort*)&r1[i].DeltaMin,
                    *(ushort*)&r2[i].Delta, *(ushort*)&r2[i].DeltaMin,
                    *(ushort*)&r3[i].Delta, *(ushort*)&r3[i].DeltaMin);
                var vD = ConvertF16ToF32_256(vH);
                float d0 = vD.GetElement(0), dn0 = vD.GetElement(1);
                float d1 = vD.GetElement(2), dn1 = vD.GetElement(3);
                float d2 = vD.GetElement(4), dn2 = vD.GetElement(5);
                float d3 = vD.GetElement(6), dn3 = vD.GetElement(7);
                BlockQ8Act64* qBlk = qx + (i << 2);

                for (int g = 0; g < 4; g++)
                {
                    BlockQ8Act64* qb = qBlk + g;
                    var vQx = Vector512.Load(qb->Qs);
                    float sLo = qb->ScaleLo, sHi = qb->ScaleHi;
                    float xLo = qb->SumXLo, xHi = qb->SumXHi;

                    DecodeQ4KSubScales(r0[i].Scales, g * 2, out byte scA0, out byte mA0, out byte scB0, out byte mB0);
                    a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ4K64(r0[i].Qs + g * 32, mask0F), vQx, ones16)), MakeScale2x32(d0 * scA0 * sLo, d0 * scB0 * sHi), a0);
                    min0 += dn0 * (mA0 * xLo + mB0 * xHi);

                    DecodeQ4KSubScales(r1[i].Scales, g * 2, out byte scA1, out byte mA1, out byte scB1, out byte mB1);
                    a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ4K64(r1[i].Qs + g * 32, mask0F), vQx, ones16)), MakeScale2x32(d1 * scA1 * sLo, d1 * scB1 * sHi), a1);
                    min1 += dn1 * (mA1 * xLo + mB1 * xHi);

                    DecodeQ4KSubScales(r2[i].Scales, g * 2, out byte scA2, out byte mA2, out byte scB2, out byte mB2);
                    a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ4K64(r2[i].Qs + g * 32, mask0F), vQx, ones16)), MakeScale2x32(d2 * scA2 * sLo, d2 * scB2 * sHi), a2);
                    min2 += dn2 * (mA2 * xLo + mB2 * xHi);

                    DecodeQ4KSubScales(r3[i].Scales, g * 2, out byte scA3, out byte mA3, out byte scB3, out byte mB3);
                    a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ4K64(r3[i].Qs + g * 32, mask0F), vQx, ones16)), MakeScale2x32(d3 * scA3 * sLo, d3 * scB3 * sHi), a3);
                    min3 += dn3 * (mA3 * xLo + mB3 * xHi);
                }
            }

            y0 = Vector512.Sum(a0) - min0;
            y1 = Vector512.Sum(a1) - min1;
            y2 = Vector512.Sum(a2) - min2;
            y3 = Vector512.Sum(a3) - min3;
            return;
        }

        y0 = VecDotQ4_K_Q8(r0, qx, k);
        y1 = VecDotQ4_K_Q8(r1, qx, k);
        y2 = VecDotQ4_K_Q8(r2, qx, k);
        y3 = VecDotQ4_K_Q8(r3, qx, k);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4BatchQ4_K_Q8(
        BlockQ4_K* row,
        BlockQ8Act64* qx0, BlockQ8Act64* qx1, BlockQ8Act64* qx2, BlockQ8Act64* qx3,
        int k, out float y0, out float y1, out float y2, out float y3)
    {
        int nb = k / QK_K;
        float min0 = 0f, min1 = 0f, min2 = 0f, min3 = 0f;

        if (IsAvx512BwPath)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var ones16 = Vector512.Create((short)1);
            var a0 = Vector512<float>.Zero;
            var a1 = Vector512<float>.Zero;
            var a2 = Vector512<float>.Zero;
            var a3 = Vector512<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                float min = (float)row[i].DeltaMin;
                byte* scales = row[i].Scales;
                byte* q = row[i].Qs;
                int off = i << 2;

                for (int g = 0; g < 4; g++)
                {
                    DecodeQ4KSubScales(scales, g * 2, out byte sc0, out byte m0, out byte sc1, out byte m1);
                    float d1 = d * sc0, d2 = d * sc1, mn0 = min * m0, mn1 = min * m1;
                    var w64 = UnpackQ4K64(q + g * 32, mask0F);

                    BlockQ8Act64* b0 = qx0 + off + g;
                    a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w64, Vector512.Load(b0->Qs), ones16)), MakeScale2x32(d1 * b0->ScaleLo, d2 * b0->ScaleHi), a0);
                    min0 += mn0 * b0->SumXLo + mn1 * b0->SumXHi;

                    BlockQ8Act64* b1 = qx1 + off + g;
                    a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w64, Vector512.Load(b1->Qs), ones16)), MakeScale2x32(d1 * b1->ScaleLo, d2 * b1->ScaleHi), a1);
                    min1 += mn0 * b1->SumXLo + mn1 * b1->SumXHi;

                    BlockQ8Act64* b2 = qx2 + off + g;
                    a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w64, Vector512.Load(b2->Qs), ones16)), MakeScale2x32(d1 * b2->ScaleLo, d2 * b2->ScaleHi), a2);
                    min2 += mn0 * b2->SumXLo + mn1 * b2->SumXHi;

                    BlockQ8Act64* b3 = qx3 + off + g;
                    a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w64, Vector512.Load(b3->Qs), ones16)), MakeScale2x32(d1 * b3->ScaleLo, d2 * b3->ScaleHi), a3);
                    min3 += mn0 * b3->SumXLo + mn1 * b3->SumXHi;
                }
            }

            y0 = Vector512.Sum(a0) - min0;
            y1 = Vector512.Sum(a1) - min1;
            y2 = Vector512.Sum(a2) - min2;
            y3 = Vector512.Sum(a3) - min3;
            return;
        }

        if (Avx2.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var ones16 = Vector256.Create((short)1);
            var a0 = Vector256<float>.Zero;
            var a1 = Vector256<float>.Zero;
            var a2 = Vector256<float>.Zero;
            var a3 = Vector256<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                float min = (float)row[i].DeltaMin;
                byte* scales = row[i].Scales;
                byte* q = row[i].Qs;
                int off = i << 2;

                for (int g = 0; g < 4; g++)
                {
                    DecodeQ4KSubScales(scales, g * 2, out byte sc0, out byte m0, out byte sc1, out byte m1);
                    float d1 = d * sc0, d2 = d * sc1, mn0 = min * m0, mn1 = min * m1;
                    var raw = Vector256.Load(q + g * 32);
                    var wLo = raw & mask0F;
                    var wHi = Avx2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask0F;

                    BlockQ8Act64* b0 = qx0 + off + g;
                    var ld0 = DotU8S8_32_Avx2(wLo, Vector256.Load(b0->Qs), ones16);
                    var hd0 = DotU8S8_32_Avx2(wHi, Vector256.Load(b0->Qs + 32), ones16);
                    var sLo0 = Vector256.Create(d1 * b0->ScaleLo); var sHi0 = Vector256.Create(d2 * b0->ScaleHi);
                    a0 = Fma.IsSupported ? Fma.MultiplyAdd(Vector256.ConvertToSingle(hd0), sHi0, Fma.MultiplyAdd(Vector256.ConvertToSingle(ld0), sLo0, a0)) : a0 + Vector256.ConvertToSingle(ld0) * sLo0 + Vector256.ConvertToSingle(hd0) * sHi0;
                    min0 += mn0 * b0->SumXLo + mn1 * b0->SumXHi;

                    BlockQ8Act64* b1 = qx1 + off + g;
                    var ld1 = DotU8S8_32_Avx2(wLo, Vector256.Load(b1->Qs), ones16);
                    var hd1 = DotU8S8_32_Avx2(wHi, Vector256.Load(b1->Qs + 32), ones16);
                    var sLo1 = Vector256.Create(d1 * b1->ScaleLo); var sHi1 = Vector256.Create(d2 * b1->ScaleHi);
                    a1 = Fma.IsSupported ? Fma.MultiplyAdd(Vector256.ConvertToSingle(hd1), sHi1, Fma.MultiplyAdd(Vector256.ConvertToSingle(ld1), sLo1, a1)) : a1 + Vector256.ConvertToSingle(ld1) * sLo1 + Vector256.ConvertToSingle(hd1) * sHi1;
                    min1 += mn0 * b1->SumXLo + mn1 * b1->SumXHi;

                    BlockQ8Act64* b2 = qx2 + off + g;
                    var ld2 = DotU8S8_32_Avx2(wLo, Vector256.Load(b2->Qs), ones16);
                    var hd2 = DotU8S8_32_Avx2(wHi, Vector256.Load(b2->Qs + 32), ones16);
                    var sLo2 = Vector256.Create(d1 * b2->ScaleLo); var sHi2 = Vector256.Create(d2 * b2->ScaleHi);
                    a2 = Fma.IsSupported ? Fma.MultiplyAdd(Vector256.ConvertToSingle(hd2), sHi2, Fma.MultiplyAdd(Vector256.ConvertToSingle(ld2), sLo2, a2)) : a2 + Vector256.ConvertToSingle(ld2) * sLo2 + Vector256.ConvertToSingle(hd2) * sHi2;
                    min2 += mn0 * b2->SumXLo + mn1 * b2->SumXHi;

                    BlockQ8Act64* b3 = qx3 + off + g;
                    var ld3 = DotU8S8_32_Avx2(wLo, Vector256.Load(b3->Qs), ones16);
                    var hd3 = DotU8S8_32_Avx2(wHi, Vector256.Load(b3->Qs + 32), ones16);
                    var sLo3 = Vector256.Create(d1 * b3->ScaleLo); var sHi3 = Vector256.Create(d2 * b3->ScaleHi);
                    a3 = Fma.IsSupported ? Fma.MultiplyAdd(Vector256.ConvertToSingle(hd3), sHi3, Fma.MultiplyAdd(Vector256.ConvertToSingle(ld3), sLo3, a3)) : a3 + Vector256.ConvertToSingle(ld3) * sLo3 + Vector256.ConvertToSingle(hd3) * sHi3;
                    min3 += mn0 * b3->SumXLo + mn1 * b3->SumXHi;
                }
            }
            y0 = Vector256.Sum(a0) - min0;
            y1 = Vector256.Sum(a1) - min1;
            y2 = Vector256.Sum(a2) - min2;
            y3 = Vector256.Sum(a3) - min3;
            return;
        }

        y0 = y1 = y2 = y3 = 0f;
    }

    // =========================================================================
    // 2. Q6_K (VNNI / AVX2 Q8)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UnpackQ6K128(
        byte* ql, byte* qh,
        Vector256<byte> mask0F, Vector256<byte> mask03,
        out Vector512<byte> w0, out Vector512<byte> w1)
    {
        var ql0 = Vector256.Load(ql);
        var ql1 = Vector256.Load(ql + 32);
        var qh0 = Vector256.Load(qh);

        var q1 = (ql0 & mask0F) | ((qh0 & mask03) << 4);
        var q2 = (ql1 & mask0F) | ((Vector256.ShiftRightLogical(qh0.AsUInt16(), 2).AsByte() & mask03) << 4);
        var q3 = (Vector256.ShiftRightLogical(ql0.AsUInt16(), 4).AsByte() & mask0F) | ((Vector256.ShiftRightLogical(qh0.AsUInt16(), 4).AsByte() & mask03) << 4);
        var q4 = (Vector256.ShiftRightLogical(ql1.AsUInt16(), 4).AsByte() & mask0F) | ((Vector256.ShiftRightLogical(qh0.AsUInt16(), 6).AsByte() & mask03) << 4);

        w0 = Vector512.Create(q1, q2);
        w1 = Vector512.Create(q3, q4);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ6_K_Q8(BlockQ6_K* row, BlockQ8Act64* qx, int k)
    {
        int nb = k / QK_K;
        float biasSum = 0f;

        if (IsAvx512BwPath)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var mask03 = Vector256.Create((byte)0x03);
            var ones16 = Vector512.Create((short)1);
            var acc = Vector512<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                byte* ql = row[i].Ql;
                byte* qh = row[i].Qh;
                sbyte* sc = row[i].Scales;
                BlockQ8Act64* qBlk = qx + (i << 2);

                for (int h = 0; h < 2; h++)
                {
                    UnpackQ6K128(ql + h * 64, qh + h * 32, mask0F, mask03, out var w0, out var w1);
                    sbyte* scH = sc + h * 8;

                    BlockQ8Act64* qa = qBlk + h * 2;
                    float ds0 = d * scH[0] * qa->ScaleLo, ds1 = d * scH[1] * qa->ScaleLo;
                    float ds2 = d * scH[2] * qa->ScaleHi, ds3 = d * scH[3] * qa->ScaleHi;
                    var dot0 = DotU8S8_64(w0, Vector512.Load(qa->Qs), ones16);
                    acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dot0), MakeScale4x16(ds0, ds1, ds2, ds3), acc);
                    biasSum += ds0 * qa->SumQ0 + ds1 * qa->SumQ1 + ds2 * qa->SumQ2 + ds3 * qa->SumQ3;

                    BlockQ8Act64* qb = qa + 1;
                    float ds4 = d * scH[4] * qb->ScaleLo, ds5 = d * scH[5] * qb->ScaleLo;
                    float ds6 = d * scH[6] * qb->ScaleHi, ds7 = d * scH[7] * qb->ScaleHi;
                    var dot1 = DotU8S8_64(w1, Vector512.Load(qb->Qs), ones16);
                    acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dot1), MakeScale4x16(ds4, ds5, ds6, ds7), acc);
                    biasSum += ds4 * qb->SumQ0 + ds5 * qb->SumQ1 + ds6 * qb->SumQ2 + ds7 * qb->SumQ3;
                }
            }
            return Vector512.Sum(acc) - 32.0f * biasSum;
        }

        if (Avx2.IsSupported)
        {
            var mask0F = Vector256.Create((byte)0x0F);
            var mask03 = Vector256.Create((byte)0x03);
            var ones16 = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                byte* ql = row[i].Ql;
                byte* qh = row[i].Qh;
                sbyte* sc = row[i].Scales;
                BlockQ8Act64* qBlk = qx + (i << 2);

                for (int h = 0; h < 2; h++)
                {
                    var ql0 = Vector256.Load(ql + h * 64);
                    var ql1 = Vector256.Load(ql + h * 64 + 32);
                    var qh0 = Vector256.Load(qh + h * 32);
                    var q1 = (ql0 & mask0F) | ((qh0 & mask03) << 4);
                    var q2 = (ql1 & mask0F) | ((Avx2.ShiftRightLogical(qh0.AsUInt16(), 2).AsByte() & mask03) << 4);
                    var q3 = (Avx2.ShiftRightLogical(ql0.AsUInt16(), 4).AsByte() & mask0F) | ((Avx2.ShiftRightLogical(qh0.AsUInt16(), 4).AsByte() & mask03) << 4);
                    var q4 = (Avx2.ShiftRightLogical(ql1.AsUInt16(), 4).AsByte() & mask0F) | ((Avx2.ShiftRightLogical(qh0.AsUInt16(), 6).AsByte() & mask03) << 4);

                    sbyte* scH = sc + h * 8;
                    BlockQ8Act64* qa = qBlk + h * 2;
                    BlockQ8Act64* qb = qa + 1;

                    float f0 = d * scH[0] * qa->ScaleLo, f1 = d * scH[1] * qa->ScaleLo, f2 = d * scH[2] * qa->ScaleHi, f3 = d * scH[3] * qa->ScaleHi;
                    var da0 = DotU8S8_32_Avx2(q1, Vector256.Load(qa->Qs), ones16);
                    var da1 = DotU8S8_32_Avx2(q2, Vector256.Load(qa->Qs + 32), ones16);
                    var vsa0 = Vector256.Create(Vector128.Create(f0), Vector128.Create(f1));
                    var vsa1 = Vector256.Create(Vector128.Create(f2), Vector128.Create(f3));
                    acc = Fma.IsSupported
                        ? Fma.MultiplyAdd(Vector256.ConvertToSingle(da1), vsa1, Fma.MultiplyAdd(Vector256.ConvertToSingle(da0), vsa0, acc))
                        : acc + Vector256.ConvertToSingle(da0) * vsa0 + Vector256.ConvertToSingle(da1) * vsa1;
                    biasSum += f0 * qa->SumQ0 + f1 * qa->SumQ1 + f2 * qa->SumQ2 + f3 * qa->SumQ3;

                    float f4 = d * scH[4] * qb->ScaleLo, f5 = d * scH[5] * qb->ScaleLo, f6 = d * scH[6] * qb->ScaleHi, f7 = d * scH[7] * qb->ScaleHi;
                    var db0 = DotU8S8_32_Avx2(q3, Vector256.Load(qb->Qs), ones16);
                    var db1 = DotU8S8_32_Avx2(q4, Vector256.Load(qb->Qs + 32), ones16);
                    var vsb0 = Vector256.Create(Vector128.Create(f4), Vector128.Create(f5));
                    var vsb1 = Vector256.Create(Vector128.Create(f6), Vector128.Create(f7));
                    acc = Fma.IsSupported
                        ? Fma.MultiplyAdd(Vector256.ConvertToSingle(db1), vsb1, Fma.MultiplyAdd(Vector256.ConvertToSingle(db0), vsb0, acc))
                        : acc + Vector256.ConvertToSingle(db0) * vsb0 + Vector256.ConvertToSingle(db1) * vsb1;
                    biasSum += f4 * qb->SumQ0 + f5 * qb->SumQ1 + f6 * qb->SumQ2 + f7 * qb->SumQ3;
                }
            }
            return Vector256.Sum(acc) - 32.0f * biasSum;
        }

        return 0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4RowsQ6_K_Q8(
        BlockQ6_K* r0, BlockQ6_K* r1, BlockQ6_K* r2, BlockQ6_K* r3,
        BlockQ8Act64* qx, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512BwPath)
        {
            y0 = VecDotQ6_K_Q8(r0, qx, k); y1 = VecDotQ6_K_Q8(r1, qx, k);
            y2 = VecDotQ6_K_Q8(r2, qx, k); y3 = VecDotQ6_K_Q8(r3, qx, k);
            return;
        }

        int nb = k / QK_K;
        var mask0F = Vector256.Create((byte)0x0F);
        var mask03 = Vector256.Create((byte)0x03);
        var ones16 = Vector512.Create((short)1);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

        for (int i = 0; i < nb; i++)
        {
            if (Sse.IsSupported && i + 1 < nb)
            {
                byte* p0n = (byte*)(r0 + i + 1); Sse.Prefetch0(p0n); Sse.Prefetch0(p0n + 64); Sse.Prefetch0(p0n + 128);
                byte* p1n = (byte*)(r1 + i + 1); Sse.Prefetch0(p1n); Sse.Prefetch0(p1n + 64); Sse.Prefetch0(p1n + 128);
                byte* p2n = (byte*)(r2 + i + 1); Sse.Prefetch0(p2n); Sse.Prefetch0(p2n + 64); Sse.Prefetch0(p2n + 128);
                byte* p3n = (byte*)(r3 + i + 1); Sse.Prefetch0(p3n); Sse.Prefetch0(p3n + 64); Sse.Prefetch0(p3n + 128);
            }
            float d0 = (float)r0[i].Delta, d1 = (float)r1[i].Delta, d2 = (float)r2[i].Delta, d3 = (float)r3[i].Delta;
            BlockQ8Act64* qBlk = qx + (i << 2);

            for (int h = 0; h < 2; h++)
            {
                BlockQ8Act64* qa = qBlk + h * 2;
                BlockQ8Act64* qb = qa + 1;
                var vQa = Vector512.Load(qa->Qs);
                var vQb = Vector512.Load(qb->Qs);

                BlockQ6_K* p0 = r0 + i;
                UnpackQ6K128(p0->Ql + h * 64, p0->Qh + h * 32, mask0F, mask03, out var w0a, out var w1a);
                sbyte* scH0 = p0->Scales + h * 8;
                float u0 = d0 * scH0[0] * qa->ScaleLo, u1 = d0 * scH0[1] * qa->ScaleLo, u2 = d0 * scH0[2] * qa->ScaleHi, u3 = d0 * scH0[3] * qa->ScaleHi;
                float u4 = d0 * scH0[4] * qb->ScaleLo, u5 = d0 * scH0[5] * qb->ScaleLo, u6 = d0 * scH0[6] * qb->ScaleHi, u7 = d0 * scH0[7] * qb->ScaleHi;
                a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w0a, vQa, ones16)), MakeScale4x16(u0, u1, u2, u3), a0);
                a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w1a, vQb, ones16)), MakeScale4x16(u4, u5, u6, u7), a0);
                b0 += u0 * qa->SumQ0 + u1 * qa->SumQ1 + u2 * qa->SumQ2 + u3 * qa->SumQ3 + u4 * qb->SumQ0 + u5 * qb->SumQ1 + u6 * qb->SumQ2 + u7 * qb->SumQ3;

                BlockQ6_K* p1 = r1 + i;
                UnpackQ6K128(p1->Ql + h * 64, p1->Qh + h * 32, mask0F, mask03, out var w0b, out var w1b);
                sbyte* scH1 = p1->Scales + h * 8;
                u0 = d1 * scH1[0] * qa->ScaleLo; u1 = d1 * scH1[1] * qa->ScaleLo; u2 = d1 * scH1[2] * qa->ScaleHi; u3 = d1 * scH1[3] * qa->ScaleHi;
                u4 = d1 * scH1[4] * qb->ScaleLo; u5 = d1 * scH1[5] * qb->ScaleLo; u6 = d1 * scH1[6] * qb->ScaleHi; u7 = d1 * scH1[7] * qb->ScaleHi;
                a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w0b, vQa, ones16)), MakeScale4x16(u0, u1, u2, u3), a1);
                a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w1b, vQb, ones16)), MakeScale4x16(u4, u5, u6, u7), a1);
                b1 += u0 * qa->SumQ0 + u1 * qa->SumQ1 + u2 * qa->SumQ2 + u3 * qa->SumQ3 + u4 * qb->SumQ0 + u5 * qb->SumQ1 + u6 * qb->SumQ2 + u7 * qb->SumQ3;

                BlockQ6_K* p2 = r2 + i;
                UnpackQ6K128(p2->Ql + h * 64, p2->Qh + h * 32, mask0F, mask03, out var w0c, out var w1c);
                sbyte* scH2 = p2->Scales + h * 8;
                u0 = d2 * scH2[0] * qa->ScaleLo; u1 = d2 * scH2[1] * qa->ScaleLo; u2 = d2 * scH2[2] * qa->ScaleHi; u3 = d2 * scH2[3] * qa->ScaleHi;
                u4 = d2 * scH2[4] * qb->ScaleLo; u5 = d2 * scH2[5] * qb->ScaleLo; u6 = d2 * scH2[6] * qb->ScaleHi; u7 = d2 * scH2[7] * qb->ScaleHi;
                a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w0c, vQa, ones16)), MakeScale4x16(u0, u1, u2, u3), a2);
                a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w1c, vQb, ones16)), MakeScale4x16(u4, u5, u6, u7), a2);
                b2 += u0 * qa->SumQ0 + u1 * qa->SumQ1 + u2 * qa->SumQ2 + u3 * qa->SumQ3 + u4 * qb->SumQ0 + u5 * qb->SumQ1 + u6 * qb->SumQ2 + u7 * qb->SumQ3;

                BlockQ6_K* p3 = r3 + i;
                UnpackQ6K128(p3->Ql + h * 64, p3->Qh + h * 32, mask0F, mask03, out var w0d, out var w1d);
                sbyte* scH3 = p3->Scales + h * 8;
                u0 = d3 * scH3[0] * qa->ScaleLo; u1 = d3 * scH3[1] * qa->ScaleLo; u2 = d3 * scH3[2] * qa->ScaleHi; u3 = d3 * scH3[3] * qa->ScaleHi;
                u4 = d3 * scH3[4] * qb->ScaleLo; u5 = d3 * scH3[5] * qb->ScaleLo; u6 = d3 * scH3[6] * qb->ScaleHi; u7 = d3 * scH3[7] * qb->ScaleHi;
                a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w0d, vQa, ones16)), MakeScale4x16(u0, u1, u2, u3), a3);
                a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w1d, vQb, ones16)), MakeScale4x16(u4, u5, u6, u7), a3);
                b3 += u0 * qa->SumQ0 + u1 * qa->SumQ1 + u2 * qa->SumQ2 + u3 * qa->SumQ3 + u4 * qb->SumQ0 + u5 * qb->SumQ1 + u6 * qb->SumQ2 + u7 * qb->SumQ3;
            }
        }

        y0 = Vector512.Sum(a0) - 32.0f * b0;
        y1 = Vector512.Sum(a1) - 32.0f * b1;
        y2 = Vector512.Sum(a2) - 32.0f * b2;
        y3 = Vector512.Sum(a3) - 32.0f * b3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4BatchQ6_K_Q8(
        BlockQ6_K* row,
        BlockQ8Act64* qx0, BlockQ8Act64* qx1, BlockQ8Act64* qx2, BlockQ8Act64* qx3,
        int k, out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512BwPath)
        {
            y0 = VecDotQ6_K_Q8(row, qx0, k); y1 = VecDotQ6_K_Q8(row, qx1, k);
            y2 = VecDotQ6_K_Q8(row, qx2, k); y3 = VecDotQ6_K_Q8(row, qx3, k);
            return;
        }

        int nb = k / QK_K;
        var mask0F = Vector256.Create((byte)0x0F);
        var mask03 = Vector256.Create((byte)0x03);
        var ones16 = Vector512.Create((short)1);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            byte* ql = row[i].Ql;
            byte* qh = row[i].Qh;
            sbyte* sc = row[i].Scales;
            int off = i << 2;

            for (int h = 0; h < 2; h++)
            {
                UnpackQ6K128(ql + h * 64, qh + h * 32, mask0F, mask03, out var w0, out var w1);
                sbyte* scH = sc + h * 8;
                float ds0 = d * scH[0], ds1 = d * scH[1], ds2 = d * scH[2], ds3 = d * scH[3];
                float ds4 = d * scH[4], ds5 = d * scH[5], ds6 = d * scH[6], ds7 = d * scH[7];

                BlockQ8Act64* qa0 = qx0 + off + h * 2; BlockQ8Act64* qb0 = qa0 + 1;
                float u0 = ds0 * qa0->ScaleLo, u1 = ds1 * qa0->ScaleLo, u2 = ds2 * qa0->ScaleHi, u3 = ds3 * qa0->ScaleHi;
                float u4 = ds4 * qb0->ScaleLo, u5 = ds5 * qb0->ScaleLo, u6 = ds6 * qb0->ScaleHi, u7 = ds7 * qb0->ScaleHi;
                a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w0, Vector512.Load(qa0->Qs), ones16)), MakeScale4x16(u0, u1, u2, u3), a0);
                a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w1, Vector512.Load(qb0->Qs), ones16)), MakeScale4x16(u4, u5, u6, u7), a0);
                b0 += u0 * qa0->SumQ0 + u1 * qa0->SumQ1 + u2 * qa0->SumQ2 + u3 * qa0->SumQ3 + u4 * qb0->SumQ0 + u5 * qb0->SumQ1 + u6 * qb0->SumQ2 + u7 * qb0->SumQ3;

                BlockQ8Act64* qa1 = qx1 + off + h * 2; BlockQ8Act64* qb1 = qa1 + 1;
                u0 = ds0 * qa1->ScaleLo; u1 = ds1 * qa1->ScaleLo; u2 = ds2 * qa1->ScaleHi; u3 = ds3 * qa1->ScaleHi;
                u4 = ds4 * qb1->ScaleLo; u5 = ds5 * qb1->ScaleLo; u6 = ds6 * qb1->ScaleHi; u7 = ds7 * qb1->ScaleHi;
                a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w0, Vector512.Load(qa1->Qs), ones16)), MakeScale4x16(u0, u1, u2, u3), a1);
                a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w1, Vector512.Load(qb1->Qs), ones16)), MakeScale4x16(u4, u5, u6, u7), a1);
                b1 += u0 * qa1->SumQ0 + u1 * qa1->SumQ1 + u2 * qa1->SumQ2 + u3 * qa1->SumQ3 + u4 * qb1->SumQ0 + u5 * qb1->SumQ1 + u6 * qb1->SumQ2 + u7 * qb1->SumQ3;

                BlockQ8Act64* qa2 = qx2 + off + h * 2; BlockQ8Act64* qb2 = qa2 + 1;
                u0 = ds0 * qa2->ScaleLo; u1 = ds1 * qa2->ScaleLo; u2 = ds2 * qa2->ScaleHi; u3 = ds3 * qa2->ScaleHi;
                u4 = ds4 * qb2->ScaleLo; u5 = ds5 * qb2->ScaleLo; u6 = ds6 * qb2->ScaleHi; u7 = ds7 * qb2->ScaleHi;
                a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w0, Vector512.Load(qa2->Qs), ones16)), MakeScale4x16(u0, u1, u2, u3), a2);
                a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w1, Vector512.Load(qb2->Qs), ones16)), MakeScale4x16(u4, u5, u6, u7), a2);
                b2 += u0 * qa2->SumQ0 + u1 * qa2->SumQ1 + u2 * qa2->SumQ2 + u3 * qa2->SumQ3 + u4 * qb2->SumQ0 + u5 * qb2->SumQ1 + u6 * qb2->SumQ2 + u7 * qb2->SumQ3;

                BlockQ8Act64* qa3 = qx3 + off + h * 2; BlockQ8Act64* qb3 = qa3 + 1;
                u0 = ds0 * qa3->ScaleLo; u1 = ds1 * qa3->ScaleLo; u2 = ds2 * qa3->ScaleHi; u3 = ds3 * qa3->ScaleHi;
                u4 = ds4 * qb3->ScaleLo; u5 = ds5 * qb3->ScaleLo; u6 = ds6 * qb3->ScaleHi; u7 = ds7 * qb3->ScaleHi;
                a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w0, Vector512.Load(qa3->Qs), ones16)), MakeScale4x16(u0, u1, u2, u3), a3);
                a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(w1, Vector512.Load(qb3->Qs), ones16)), MakeScale4x16(u4, u5, u6, u7), a3);
                b3 += u0 * qa3->SumQ0 + u1 * qa3->SumQ1 + u2 * qa3->SumQ2 + u3 * qa3->SumQ3 + u4 * qb3->SumQ0 + u5 * qb3->SumQ1 + u6 * qb3->SumQ2 + u7 * qb3->SumQ3;
            }
        }

        y0 = Vector512.Sum(a0) - 32.0f * b0;
        y1 = Vector512.Sum(a1) - 32.0f * b1;
        y2 = Vector512.Sum(a2) - 32.0f * b2;
        y3 = Vector512.Sum(a3) - 32.0f * b3;
    }

    // =========================================================================
    // 3. Q8_0 (VNNI XOR-0x80 / AVX2 Abs-Sign Q8)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ8_0_Q8(BlockQ8_0* row, BlockQ8Act64* qx, int k)
    {
        int nb64 = k >> 6;
        if (IsAvx512Q8_0Path)
        {
            var vXor80 = Vector512.Create((byte)0x80);
            var acc = Vector512<float>.Zero;
            float bias = 0f;

            for (int i = 0; i < nb64; i++)
            {
                BlockQ8_0* bLo = row + (i << 1);
                BlockQ8_0* bHi = bLo + 1;
                BlockQ8Act64* qb = qx + i;
                var wU8 = Vector512.Create(Vector256.Load((byte*)bLo->Qs), Vector256.Load((byte*)bHi->Qs)) ^ vXor80;
                var dotI32 = DotU8S8_64_Unbiased(wU8, Vector512.Load(qb->Qs));
                float sLo = (float)bLo->Delta * qb->ScaleLo;
                float sHi = (float)bHi->Delta * qb->ScaleHi;
                acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dotI32), MakeScale2x32(sLo, sHi), acc);
                bias += sLo * qb->SumQLo32 + sHi * qb->SumQHi32;
            }
            return Vector512.Sum(acc) - 128.0f * bias;
        }

        if (Avx2.IsSupported)
        {
            var ones16 = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;

            for (int i = 0; i < nb64; i++)
            {
                BlockQ8_0* bLo = row + (i << 1);
                BlockQ8_0* bHi = bLo + 1;
                BlockQ8Act64* qb = qx + i;
                var dLo = DotS8S8_32_Avx2(Vector256.Load(bLo->Qs), Vector256.Load(qb->Qs), ones16);
                var dHi = DotS8S8_32_Avx2(Vector256.Load(bHi->Qs), Vector256.Load(qb->Qs + 32), ones16);
                var sLo = Vector256.Create((float)bLo->Delta * qb->ScaleLo);
                var sHi = Vector256.Create((float)bHi->Delta * qb->ScaleHi);
                acc = Fma.IsSupported
                    ? Fma.MultiplyAdd(Vector256.ConvertToSingle(dHi), sHi, Fma.MultiplyAdd(Vector256.ConvertToSingle(dLo), sLo, acc))
                    : acc + Vector256.ConvertToSingle(dLo) * sLo + Vector256.ConvertToSingle(dHi) * sHi;
            }
            return Vector256.Sum(acc);
        }

        return 0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4RowsQ8_0_Q8(
        BlockQ8_0* r0, BlockQ8_0* r1, BlockQ8_0* r2, BlockQ8_0* r3,
        BlockQ8Act64* qx, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512Q8_0Path)
        {
            y0 = VecDotQ8_0_Q8(r0, qx, k); y1 = VecDotQ8_0_Q8(r1, qx, k);
            y2 = VecDotQ8_0_Q8(r2, qx, k); y3 = VecDotQ8_0_Q8(r3, qx, k);
            return;
        }

        int nb64 = k >> 6;
        var vXor80 = Vector512.Create((byte)0x80);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

        for (int i = 0; i < nb64; i++)
        {
            int idx = i << 1;
            BlockQ8Act64* qb = qx + i;
            var vQx = Vector512.Load(qb->Qs);
            float scLo = qb->ScaleLo, scHi = qb->ScaleHi;
            int sumLo = qb->SumQLo32, sumHi = qb->SumQHi32;

            BlockQ8_0* p0L = r0 + idx, p0H = p0L + 1;
            float u0L = (float)p0L->Delta * scLo, u0H = (float)p0H->Delta * scHi;
            a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64_Unbiased(Vector512.Create(Vector256.Load((byte*)p0L->Qs), Vector256.Load((byte*)p0H->Qs)) ^ vXor80, vQx)), MakeScale2x32(u0L, u0H), a0);
            b0 += u0L * sumLo + u0H * sumHi;

            BlockQ8_0* p1L = r1 + idx, p1H = p1L + 1;
            float u1L = (float)p1L->Delta * scLo, u1H = (float)p1H->Delta * scHi;
            a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64_Unbiased(Vector512.Create(Vector256.Load((byte*)p1L->Qs), Vector256.Load((byte*)p1H->Qs)) ^ vXor80, vQx)), MakeScale2x32(u1L, u1H), a1);
            b1 += u1L * sumLo + u1H * sumHi;

            BlockQ8_0* p2L = r2 + idx, p2H = p2L + 1;
            float u2L = (float)p2L->Delta * scLo, u2H = (float)p2H->Delta * scHi;
            a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64_Unbiased(Vector512.Create(Vector256.Load((byte*)p2L->Qs), Vector256.Load((byte*)p2H->Qs)) ^ vXor80, vQx)), MakeScale2x32(u2L, u2H), a2);
            b2 += u2L * sumLo + u2H * sumHi;

            BlockQ8_0* p3L = r3 + idx, p3H = p3L + 1;
            float u3L = (float)p3L->Delta * scLo, u3H = (float)p3H->Delta * scHi;
            a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64_Unbiased(Vector512.Create(Vector256.Load((byte*)p3L->Qs), Vector256.Load((byte*)p3H->Qs)) ^ vXor80, vQx)), MakeScale2x32(u3L, u3H), a3);
            b3 += u3L * sumLo + u3H * sumHi;
        }

        y0 = Vector512.Sum(a0) - 128.0f * b0;
        y1 = Vector512.Sum(a1) - 128.0f * b1;
        y2 = Vector512.Sum(a2) - 128.0f * b2;
        y3 = Vector512.Sum(a3) - 128.0f * b3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4BatchQ8_0_Q8(
        BlockQ8_0* row,
        BlockQ8Act64* qx0, BlockQ8Act64* qx1, BlockQ8Act64* qx2, BlockQ8Act64* qx3,
        int k, out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512Q8_0Path)
        {
            y0 = VecDotQ8_0_Q8(row, qx0, k); y1 = VecDotQ8_0_Q8(row, qx1, k);
            y2 = VecDotQ8_0_Q8(row, qx2, k); y3 = VecDotQ8_0_Q8(row, qx3, k);
            return;
        }

        int nb64 = k >> 6;
        var vXor80 = Vector512.Create((byte)0x80);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

        for (int i = 0; i < nb64; i++)
        {
            BlockQ8_0* pLo = row + (i << 1), pHi = pLo + 1;
            var wU8 = Vector512.Create(Vector256.Load((byte*)pLo->Qs), Vector256.Load((byte*)pHi->Qs)) ^ vXor80;
            float dLo = (float)pLo->Delta, dHi = (float)pHi->Delta;

            BlockQ8Act64* t0 = qx0 + i; float s0L = dLo * t0->ScaleLo, s0H = dHi * t0->ScaleHi;
            a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64_Unbiased(wU8, Vector512.Load(t0->Qs))), MakeScale2x32(s0L, s0H), a0);
            b0 += s0L * t0->SumQLo32 + s0H * t0->SumQHi32;

            BlockQ8Act64* t1 = qx1 + i; float s1L = dLo * t1->ScaleLo, s1H = dHi * t1->ScaleHi;
            a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64_Unbiased(wU8, Vector512.Load(t1->Qs))), MakeScale2x32(s1L, s1H), a1);
            b1 += s1L * t1->SumQLo32 + s1H * t1->SumQHi32;

            BlockQ8Act64* t2 = qx2 + i; float s2L = dLo * t2->ScaleLo, s2H = dHi * t2->ScaleHi;
            a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64_Unbiased(wU8, Vector512.Load(t2->Qs))), MakeScale2x32(s2L, s2H), a2);
            b2 += s2L * t2->SumQLo32 + s2H * t2->SumQHi32;

            BlockQ8Act64* t3 = qx3 + i; float s3L = dLo * t3->ScaleLo, s3H = dHi * t3->ScaleHi;
            a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64_Unbiased(wU8, Vector512.Load(t3->Qs))), MakeScale2x32(s3L, s3H), a3);
            b3 += s3L * t3->SumQLo32 + s3H * t3->SumQHi32;
        }

        y0 = Vector512.Sum(a0) - 128.0f * b0;
        y1 = Vector512.Sum(a1) - 128.0f * b1;
        y2 = Vector512.Sum(a2) - 128.0f * b2;
        y3 = Vector512.Sum(a3) - 128.0f * b3;
    }

    // =========================================================================
    // 4. Q4_0 (VNNI / AVX2 Q8)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<byte> UnpackQ4_0Pair64(byte* qLo, byte* qHi, Vector128<byte> mask0F)
    {
        var r0 = Vector128.Load(qLo);
        var r1 = Vector128.Load(qHi);
        var lo0 = r0 & mask0F;
        var hi0 = Vector128.ShiftRightLogical(r0.AsUInt16(), 4).AsByte() & mask0F;
        var lo1 = r1 & mask0F;
        var hi1 = Vector128.ShiftRightLogical(r1.AsUInt16(), 4).AsByte() & mask0F;
        return Vector512.Create(Vector256.Create(lo0, hi0), Vector256.Create(lo1, hi1));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ4_0_Q8(BlockQ4_0* row, BlockQ8Act64* qx, int k)
    {
        int nb64 = k >> 6;
        float bias = 0f;

        if (IsAvx512BwPath)
        {
            var mask0F = Vector128.Create((byte)0x0F);
            var ones16 = Vector512.Create((short)1);
            var acc = Vector512<float>.Zero;

            for (int i = 0; i < nb64; i++)
            {
                BlockQ4_0* bLo = row + (i << 1), bHi = bLo + 1;
                BlockQ8Act64* qb = qx + i;
                var wU8 = UnpackQ4_0Pair64(bLo->Qs, bHi->Qs, mask0F);
                var dotI32 = DotU8S8_64(wU8, Vector512.Load(qb->Qs), ones16);
                float sLo = (float)bLo->Delta * qb->ScaleLo, sHi = (float)bHi->Delta * qb->ScaleHi;
                acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dotI32), MakeScale2x32(sLo, sHi), acc);
                bias += sLo * qb->SumQLo32 + sHi * qb->SumQHi32;
            }
            return Vector512.Sum(acc) - 8.0f * bias;
        }

        if (Avx2.IsSupported)
        {
            var mask0F = Vector128.Create((byte)0x0F);
            var ones16 = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;

            for (int i = 0; i < nb64; i++)
            {
                BlockQ4_0* bLo = row + (i << 1), bHi = bLo + 1;
                BlockQ8Act64* qb = qx + i;
                var r0 = Vector128.Load(bLo->Qs);
                var r1 = Vector128.Load(bHi->Qs);
                var wLo = Vector256.Create(r0 & mask0F, Vector128.ShiftRightLogical(r0.AsUInt16(), 4).AsByte() & mask0F);
                var wHi = Vector256.Create(r1 & mask0F, Vector128.ShiftRightLogical(r1.AsUInt16(), 4).AsByte() & mask0F);
                var dLo = DotU8S8_32_Avx2(wLo, Vector256.Load(qb->Qs), ones16);
                var dHi = DotU8S8_32_Avx2(wHi, Vector256.Load(qb->Qs + 32), ones16);
                float sLo = (float)bLo->Delta * qb->ScaleLo, sHi = (float)bHi->Delta * qb->ScaleHi;
                acc = Fma.IsSupported
                    ? Fma.MultiplyAdd(Vector256.ConvertToSingle(dHi), Vector256.Create(sHi), Fma.MultiplyAdd(Vector256.ConvertToSingle(dLo), Vector256.Create(sLo), acc))
                    : acc + Vector256.ConvertToSingle(dLo) * Vector256.Create(sLo) + Vector256.ConvertToSingle(dHi) * Vector256.Create(sHi);
                bias += sLo * qb->SumQLo32 + sHi * qb->SumQHi32;
            }
            return Vector256.Sum(acc) - 8.0f * bias;
        }

        return 0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4RowsQ4_0_Q8(
        BlockQ4_0* r0, BlockQ4_0* r1, BlockQ4_0* r2, BlockQ4_0* r3,
        BlockQ8Act64* qx, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512BwPath)
        {
            y0 = VecDotQ4_0_Q8(r0, qx, k); y1 = VecDotQ4_0_Q8(r1, qx, k);
            y2 = VecDotQ4_0_Q8(r2, qx, k); y3 = VecDotQ4_0_Q8(r3, qx, k);
            return;
        }

        int nb64 = k >> 6;
        var mask0F = Vector128.Create((byte)0x0F);
        var ones16 = Vector512.Create((short)1);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

        for (int i = 0; i < nb64; i++)
        {
            int idx = i << 1;
            if (Sse.IsSupported && i + 2 < nb64)
            {
                Sse.Prefetch0(r0 + idx + 4);
                Sse.Prefetch0(r1 + idx + 4);
                Sse.Prefetch0(r2 + idx + 4);
                Sse.Prefetch0(r3 + idx + 4);
            }
            BlockQ8Act64* qb = qx + i;
            var vQx = Vector512.Load(qb->Qs);
            float scLo = qb->ScaleLo, scHi = qb->ScaleHi;
            int sumLo = qb->SumQLo32, sumHi = qb->SumQHi32;

            BlockQ4_0* p0L = r0 + idx, p0H = p0L + 1;
            BlockQ4_0* p1L = r1 + idx, p1H = p1L + 1;
            BlockQ4_0* p2L = r2 + idx, p2H = p2L + 1;
            BlockQ4_0* p3L = r3 + idx, p3H = p3L + 1;

            // Convert all 8 FP16 block scales at once via branchless exact SIMD (avoids 8 scalar Half casts per iter).
            var vH = Vector128.Create(
                *(ushort*)&p0L->Delta, *(ushort*)&p0H->Delta,
                *(ushort*)&p1L->Delta, *(ushort*)&p1H->Delta,
                *(ushort*)&p2L->Delta, *(ushort*)&p2H->Delta,
                *(ushort*)&p3L->Delta, *(ushort*)&p3H->Delta);
            var vD = ConvertF16ToF32_256(vH) * Vector256.Create(scLo, scHi, scLo, scHi, scLo, scHi, scLo, scHi);

            float s0L = vD.GetElement(0), s0H = vD.GetElement(1);
            a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ4_0Pair64(p0L->Qs, p0H->Qs, mask0F), vQx, ones16)), MakeScale2x32(s0L, s0H), a0);
            b0 += s0L * sumLo + s0H * sumHi;

            float s1L = vD.GetElement(2), s1H = vD.GetElement(3);
            a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ4_0Pair64(p1L->Qs, p1H->Qs, mask0F), vQx, ones16)), MakeScale2x32(s1L, s1H), a1);
            b1 += s1L * sumLo + s1H * sumHi;

            float s2L = vD.GetElement(4), s2H = vD.GetElement(5);
            a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ4_0Pair64(p2L->Qs, p2H->Qs, mask0F), vQx, ones16)), MakeScale2x32(s2L, s2H), a2);
            b2 += s2L * sumLo + s2H * sumHi;

            float s3L = vD.GetElement(6), s3H = vD.GetElement(7);
            a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ4_0Pair64(p3L->Qs, p3H->Qs, mask0F), vQx, ones16)), MakeScale2x32(s3L, s3H), a3);
            b3 += s3L * sumLo + s3H * sumHi;
        }

        y0 = Vector512.Sum(a0) - 8.0f * b0;
        y1 = Vector512.Sum(a1) - 8.0f * b1;
        y2 = Vector512.Sum(a2) - 8.0f * b2;
        y3 = Vector512.Sum(a3) - 8.0f * b3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4BatchQ4_0_Q8(
        BlockQ4_0* row,
        BlockQ8Act64* qx0, BlockQ8Act64* qx1, BlockQ8Act64* qx2, BlockQ8Act64* qx3,
        int k, out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512BwPath)
        {
            y0 = VecDotQ4_0_Q8(row, qx0, k); y1 = VecDotQ4_0_Q8(row, qx1, k);
            y2 = VecDotQ4_0_Q8(row, qx2, k); y3 = VecDotQ4_0_Q8(row, qx3, k);
            return;
        }

        int nb64 = k >> 6;
        var mask0F = Vector128.Create((byte)0x0F);
        var ones16 = Vector512.Create((short)1);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

        for (int i = 0; i < nb64; i++)
        {
            BlockQ4_0* pLo = row + (i << 1), pHi = pLo + 1;
            var wU8 = UnpackQ4_0Pair64(pLo->Qs, pHi->Qs, mask0F);
            float dLo = (float)pLo->Delta, dHi = (float)pHi->Delta;

            BlockQ8Act64* t0 = qx0 + i; float s0L = dLo * t0->ScaleLo, s0H = dHi * t0->ScaleHi;
            a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t0->Qs), ones16)), MakeScale2x32(s0L, s0H), a0);
            b0 += s0L * t0->SumQLo32 + s0H * t0->SumQHi32;

            BlockQ8Act64* t1 = qx1 + i; float s1L = dLo * t1->ScaleLo, s1H = dHi * t1->ScaleHi;
            a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t1->Qs), ones16)), MakeScale2x32(s1L, s1H), a1);
            b1 += s1L * t1->SumQLo32 + s1H * t1->SumQHi32;

            BlockQ8Act64* t2 = qx2 + i; float s2L = dLo * t2->ScaleLo, s2H = dHi * t2->ScaleHi;
            a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t2->Qs), ones16)), MakeScale2x32(s2L, s2H), a2);
            b2 += s2L * t2->SumQLo32 + s2H * t2->SumQHi32;

            BlockQ8Act64* t3 = qx3 + i; float s3L = dLo * t3->ScaleLo, s3H = dHi * t3->ScaleHi;
            a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t3->Qs), ones16)), MakeScale2x32(s3L, s3H), a3);
            b3 += s3L * t3->SumQLo32 + s3H * t3->SumQHi32;
        }

        y0 = Vector512.Sum(a0) - 8.0f * b0;
        y1 = Vector512.Sum(a1) - 8.0f * b1;
        y2 = Vector512.Sum(a2) - 8.0f * b2;
        y3 = Vector512.Sum(a3) - 8.0f * b3;
    }

    // =========================================================================
    // 5. Q2_0 (64-element strided, VNNI / AVX2 Q8)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<byte> UnpackQ2_0_64(byte* q, Vector128<byte> mask03)
    {
        var raw = Vector128.Load(q);
        var q0 = raw & mask03;
        var q1 = Sse2.ShiftRightLogical(raw.AsUInt16(), 2).AsByte() & mask03;
        var q2 = Sse2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask03;
        var q3 = Sse2.ShiftRightLogical(raw.AsUInt16(), 6).AsByte() & mask03;
        return Vector512.Create(Vector256.Create(q0, q1), Vector256.Create(q2, q3));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotQ2_0_Q8(BlockQ2_0* row, BlockQ8Act64* qx, int k)
    {
        int nb = k >> 6;
        float minSum = 0f;

        if (IsAvx512BwPath)
        {
            var mask03 = Vector128.Create((byte)0x03);
            var ones16 = Vector512.Create((short)1);
            var acc = Vector512<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                float m = (float)row[i].Min;
                BlockQ8Act64* qb = qx + i;
                var wU8 = UnpackQ2_0_64(row[i].Qs, mask03);
                var dotI32 = DotU8S8_64(wU8, Vector512.Load(qb->Qs), ones16);
                acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dotI32), MakeScale2x32(d * qb->ScaleLo, d * qb->ScaleHi), acc);
                minSum += m * (qb->SumXLo + qb->SumXHi);
            }
            return Vector512.Sum(acc) + minSum;
        }

        if (Avx2.IsSupported)
        {
            var mask03 = Vector128.Create((byte)0x03);
            var ones16 = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                float m = (float)row[i].Min;
                BlockQ8Act64* qb = qx + i;
                var raw = Vector128.Load(row[i].Qs);
                var q0 = raw & mask03;
                var q1 = Sse2.ShiftRightLogical(raw.AsUInt16(), 2).AsByte() & mask03;
                var q2 = Sse2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask03;
                var q3 = Sse2.ShiftRightLogical(raw.AsUInt16(), 6).AsByte() & mask03;

                var dLo = DotU8S8_32_Avx2(Vector256.Create(q0, q1), Vector256.Load(qb->Qs), ones16);
                var dHi = DotU8S8_32_Avx2(Vector256.Create(q2, q3), Vector256.Load(qb->Qs + 32), ones16);
                var sLo = Vector256.Create(d * qb->ScaleLo);
                var sHi = Vector256.Create(d * qb->ScaleHi);
                acc = Fma.IsSupported
                    ? Fma.MultiplyAdd(Vector256.ConvertToSingle(dHi), sHi, Fma.MultiplyAdd(Vector256.ConvertToSingle(dLo), sLo, acc))
                    : acc + Vector256.ConvertToSingle(dLo) * sLo + Vector256.ConvertToSingle(dHi) * sHi;
                minSum += m * (qb->SumXLo + qb->SumXHi);
            }
            return Vector256.Sum(acc) + minSum;
        }

        return 0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4RowsQ2_0_Q8(
        BlockQ2_0* r0, BlockQ2_0* r1, BlockQ2_0* r2, BlockQ2_0* r3,
        BlockQ8Act64* qx, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512BwPath)
        {
            y0 = VecDotQ2_0_Q8(r0, qx, k); y1 = VecDotQ2_0_Q8(r1, qx, k);
            y2 = VecDotQ2_0_Q8(r2, qx, k); y3 = VecDotQ2_0_Q8(r3, qx, k);
            return;
        }

        int nb = k >> 6;
        var mask03 = Vector128.Create((byte)0x03);
        var ones16 = Vector512.Create((short)1);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float m0 = 0f, m1 = 0f, m2 = 0f, m3 = 0f;

        for (int i = 0; i < nb; i++)
        {
            BlockQ8Act64* qb = qx + i;
            var vQx = Vector512.Load(qb->Qs);
            float sLo = qb->ScaleLo, sHi = qb->ScaleHi;
            float sumX = qb->SumXLo + qb->SumXHi;

            BlockQ2_0* b0 = r0 + i; float d0 = (float)b0->Delta;
            a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ2_0_64(b0->Qs, mask03), vQx, ones16)), MakeScale2x32(d0 * sLo, d0 * sHi), a0);
            m0 += (float)b0->Min * sumX;

            BlockQ2_0* b1 = r1 + i; float d1 = (float)b1->Delta;
            a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ2_0_64(b1->Qs, mask03), vQx, ones16)), MakeScale2x32(d1 * sLo, d1 * sHi), a1);
            m1 += (float)b1->Min * sumX;

            BlockQ2_0* b2 = r2 + i; float d2 = (float)b2->Delta;
            a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ2_0_64(b2->Qs, mask03), vQx, ones16)), MakeScale2x32(d2 * sLo, d2 * sHi), a2);
            m2 += (float)b2->Min * sumX;

            BlockQ2_0* b3 = r3 + i; float d3 = (float)b3->Delta;
            a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackQ2_0_64(b3->Qs, mask03), vQx, ones16)), MakeScale2x32(d3 * sLo, d3 * sHi), a3);
            m3 += (float)b3->Min * sumX;
        }

        y0 = Vector512.Sum(a0) + m0;
        y1 = Vector512.Sum(a1) + m1;
        y2 = Vector512.Sum(a2) + m2;
        y3 = Vector512.Sum(a3) + m3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4BatchQ2_0_Q8(
        BlockQ2_0* row,
        BlockQ8Act64* qx0, BlockQ8Act64* qx1, BlockQ8Act64* qx2, BlockQ8Act64* qx3,
        int k, out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512BwPath)
        {
            y0 = VecDotQ2_0_Q8(row, qx0, k); y1 = VecDotQ2_0_Q8(row, qx1, k);
            y2 = VecDotQ2_0_Q8(row, qx2, k); y3 = VecDotQ2_0_Q8(row, qx3, k);
            return;
        }

        int nb = k >> 6;
        var mask03 = Vector128.Create((byte)0x03);
        var ones16 = Vector512.Create((short)1);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float m0 = 0f, m1 = 0f, m2 = 0f, m3 = 0f;

        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            float m = (float)row[i].Min;
            var wU8 = UnpackQ2_0_64(row[i].Qs, mask03);

            BlockQ8Act64* t0 = qx0 + i;
            a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t0->Qs), ones16)), MakeScale2x32(d * t0->ScaleLo, d * t0->ScaleHi), a0);
            m0 += m * (t0->SumXLo + t0->SumXHi);

            BlockQ8Act64* t1 = qx1 + i;
            a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t1->Qs), ones16)), MakeScale2x32(d * t1->ScaleLo, d * t1->ScaleHi), a1);
            m1 += m * (t1->SumXLo + t1->SumXHi);

            BlockQ8Act64* t2 = qx2 + i;
            a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t2->Qs), ones16)), MakeScale2x32(d * t2->ScaleLo, d * t2->ScaleHi), a2);
            m2 += m * (t2->SumXLo + t2->SumXHi);

            BlockQ8Act64* t3 = qx3 + i;
            a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t3->Qs), ones16)), MakeScale2x32(d * t3->ScaleLo, d * t3->ScaleHi), a3);
            m3 += m * (t3->SumXLo + t3->SumXHi);
        }

        y0 = Vector512.Sum(a0) + m0;
        y1 = Vector512.Sum(a1) + m1;
        y2 = Vector512.Sum(a2) + m2;
        y3 = Vector512.Sum(a3) + m3;
    }

    // =========================================================================
    // 6. GgmlQ2_0 (Type 42: 64 consecutive elements, {-1,0,+1,+2} * Delta)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UnpackGgmlQ2_0_Halves(byte* q, Vector128<byte> mask03, out Vector256<byte> lo256, out Vector256<byte> hi256)
    {
        var raw = Vector128.Load(q);
        var c0 = raw & mask03;
        var c1 = Sse2.ShiftRightLogical(raw.AsUInt16(), 2).AsByte() & mask03;
        var c2 = Sse2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask03;
        var c3 = Sse2.ShiftRightLogical(raw.AsUInt16(), 6).AsByte() & mask03;

        var p01Lo = Sse2.UnpackLow(c0, c1).AsUInt16();
        var p23Lo = Sse2.UnpackLow(c2, c3).AsUInt16();
        var p01Hi = Sse2.UnpackHigh(c0, c1).AsUInt16();
        var p23Hi = Sse2.UnpackHigh(c2, c3).AsUInt16();

        lo256 = Vector256.Create(Sse2.UnpackLow(p01Lo, p23Lo).AsByte(), Sse2.UnpackHigh(p01Lo, p23Lo).AsByte());
        hi256 = Vector256.Create(Sse2.UnpackLow(p01Hi, p23Hi).AsByte(), Sse2.UnpackHigh(p01Hi, p23Hi).AsByte());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<byte> UnpackGgmlQ2_0_64(byte* q, Vector128<byte> mask03)
    {
        UnpackGgmlQ2_0_Halves(q, mask03, out var lo256, out var hi256);
        return Vector512.Create(lo256, hi256);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float VecDotGgmlQ2_0_Q8(BlockGgmlQ2_0* row, BlockQ8Act64* qx, int k)
    {
        int nb = k >> 6;
        float bias = 0f;

        if (IsAvx512BwPath)
        {
            var mask03 = Vector128.Create((byte)0x03);
            var ones16 = Vector512.Create((short)1);
            var acc = Vector512<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                BlockQ8Act64* qb = qx + i;
                var wU8 = UnpackGgmlQ2_0_64(row[i].Qs, mask03);
                var dotI32 = DotU8S8_64(wU8, Vector512.Load(qb->Qs), ones16);
                float sLo = d * qb->ScaleLo, sHi = d * qb->ScaleHi;
                acc = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dotI32), MakeScale2x32(sLo, sHi), acc);
                bias += sLo * qb->SumQLo32 + sHi * qb->SumQHi32;
            }
            return Vector512.Sum(acc) - bias;
        }

        if (Avx2.IsSupported)
        {
            var mask03 = Vector128.Create((byte)0x03);
            var ones16 = Vector256.Create((short)1);
            var acc = Vector256<float>.Zero;

            for (int i = 0; i < nb; i++)
            {
                float d = (float)row[i].Delta;
                BlockQ8Act64* qb = qx + i;
                UnpackGgmlQ2_0_Halves(row[i].Qs, mask03, out var lo256, out var hi256);
                var dLo = DotU8S8_32_Avx2(lo256, Vector256.Load(qb->Qs), ones16);
                var dHi = DotU8S8_32_Avx2(hi256, Vector256.Load(qb->Qs + 32), ones16);
                float sLo = d * qb->ScaleLo, sHi = d * qb->ScaleHi;
                acc = Fma.IsSupported
                    ? Fma.MultiplyAdd(Vector256.ConvertToSingle(dHi), Vector256.Create(sHi), Fma.MultiplyAdd(Vector256.ConvertToSingle(dLo), Vector256.Create(sLo), acc))
                    : acc + Vector256.ConvertToSingle(dLo) * Vector256.Create(sLo) + Vector256.ConvertToSingle(dHi) * Vector256.Create(sHi);
                bias += sLo * qb->SumQLo32 + sHi * qb->SumQHi32;
            }
            return Vector256.Sum(acc) - bias;
        }

        return 0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4RowsGgmlQ2_0_Q8(
        BlockGgmlQ2_0* r0, BlockGgmlQ2_0* r1, BlockGgmlQ2_0* r2, BlockGgmlQ2_0* r3,
        BlockQ8Act64* qx, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512BwPath)
        {
            y0 = VecDotGgmlQ2_0_Q8(r0, qx, k); y1 = VecDotGgmlQ2_0_Q8(r1, qx, k);
            y2 = VecDotGgmlQ2_0_Q8(r2, qx, k); y3 = VecDotGgmlQ2_0_Q8(r3, qx, k);
            return;
        }

        int nb = k >> 6;
        var mask03 = Vector128.Create((byte)0x03);
        var ones16 = Vector512.Create((short)1);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

        for (int i = 0; i < nb; i++)
        {
            BlockQ8Act64* qb = qx + i;
            var vQx = Vector512.Load(qb->Qs);
            float scLo = qb->ScaleLo, scHi = qb->ScaleHi;
            int sumLo = qb->SumQLo32, sumHi = qb->SumQHi32;

            BlockGgmlQ2_0* g0 = r0 + i; float d0 = (float)g0->Delta, s0L = d0 * scLo, s0H = d0 * scHi;
            a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackGgmlQ2_0_64(g0->Qs, mask03), vQx, ones16)), MakeScale2x32(s0L, s0H), a0);
            b0 += s0L * sumLo + s0H * sumHi;

            BlockGgmlQ2_0* g1 = r1 + i; float d1 = (float)g1->Delta, s1L = d1 * scLo, s1H = d1 * scHi;
            a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackGgmlQ2_0_64(g1->Qs, mask03), vQx, ones16)), MakeScale2x32(s1L, s1H), a1);
            b1 += s1L * sumLo + s1H * sumHi;

            BlockGgmlQ2_0* g2 = r2 + i; float d2 = (float)g2->Delta, s2L = d2 * scLo, s2H = d2 * scHi;
            a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackGgmlQ2_0_64(g2->Qs, mask03), vQx, ones16)), MakeScale2x32(s2L, s2H), a2);
            b2 += s2L * sumLo + s2H * sumHi;

            BlockGgmlQ2_0* g3 = r3 + i; float d3 = (float)g3->Delta, s3L = d3 * scLo, s3H = d3 * scHi;
            a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(UnpackGgmlQ2_0_64(g3->Qs, mask03), vQx, ones16)), MakeScale2x32(s3L, s3H), a3);
            b3 += s3L * sumLo + s3H * sumHi;
        }

        y0 = Vector512.Sum(a0) - b0;
        y1 = Vector512.Sum(a1) - b1;
        y2 = Vector512.Sum(a2) - b2;
        y3 = Vector512.Sum(a3) - b3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecDot4BatchGgmlQ2_0_Q8(
        BlockGgmlQ2_0* row,
        BlockQ8Act64* qx0, BlockQ8Act64* qx1, BlockQ8Act64* qx2, BlockQ8Act64* qx3,
        int k, out float y0, out float y1, out float y2, out float y3)
    {
        if (!IsAvx512BwPath)
        {
            y0 = VecDotGgmlQ2_0_Q8(row, qx0, k); y1 = VecDotGgmlQ2_0_Q8(row, qx1, k);
            y2 = VecDotGgmlQ2_0_Q8(row, qx2, k); y3 = VecDotGgmlQ2_0_Q8(row, qx3, k);
            return;
        }

        int nb = k >> 6;
        var mask03 = Vector128.Create((byte)0x03);
        var ones16 = Vector512.Create((short)1);
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            var wU8 = UnpackGgmlQ2_0_64(row[i].Qs, mask03);

            BlockQ8Act64* t0 = qx0 + i; float s0L = d * t0->ScaleLo, s0H = d * t0->ScaleHi;
            a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t0->Qs), ones16)), MakeScale2x32(s0L, s0H), a0);
            b0 += s0L * t0->SumQLo32 + s0H * t0->SumQHi32;

            BlockQ8Act64* t1 = qx1 + i; float s1L = d * t1->ScaleLo, s1H = d * t1->ScaleHi;
            a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t1->Qs), ones16)), MakeScale2x32(s1L, s1H), a1);
            b1 += s1L * t1->SumQLo32 + s1H * t1->SumQHi32;

            BlockQ8Act64* t2 = qx2 + i; float s2L = d * t2->ScaleLo, s2H = d * t2->ScaleHi;
            a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t2->Qs), ones16)), MakeScale2x32(s2L, s2H), a2);
            b2 += s2L * t2->SumQLo32 + s2H * t2->SumQHi32;

            BlockQ8Act64* t3 = qx3 + i; float s3L = d * t3->ScaleLo, s3H = d * t3->ScaleHi;
            a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(DotU8S8_64(wU8, Vector512.Load(t3->Qs), ones16)), MakeScale2x32(s3L, s3H), a3);
            b3 += s3L * t3->SumQLo32 + s3H * t3->SumQHi32;
        }

        y0 = Vector512.Sum(a0) - b0;
        y1 = Vector512.Sum(a1) - b1;
        y2 = Vector512.Sum(a2) - b2;
        y3 = Vector512.Sum(a3) - b3;
    }
}
