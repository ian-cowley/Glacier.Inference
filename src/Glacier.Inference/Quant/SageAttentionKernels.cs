namespace Glacier.Inference.Quant;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

/// <summary>
/// Quantized prefill precision modes for <see cref="SageAttentionKernels"/>
/// (SageAttention2 <c>arXiv:2411.10958</c> &amp; SageAttention3 <c>arXiv:2505.11594</c>).
/// </summary>
public enum SagePrecisionMode
{
    /// <summary>SmoothK symmetric per-token INT8 <c>QK^T</c> + SmoothV FP8 E4M3 <c>PV</c> with FP32 accumulation.</summary>
    Int8Fp8 = 0,

    /// <summary>SmoothK symmetric block-32 INT4 <c>QK^T</c> + SmoothV FP8 E4M3 <c>PV</c> with FP32 accumulation.</summary>
    Int4Fp8 = 1,

    /// <summary>
    /// SmoothK two-level NVFP4 (block-16 E2M1 + per-block FP8 E4M3 scale + global FP32 scale) <c>QK^T</c>
    /// + SmoothV FP8 E4M3 <c>PV</c> (no blind Hadamard rotation on block-16 NVFP4).
    /// </summary>
    Nvfp4TwoLevel = 2,
}

/// <summary>
/// SageAttention2/3 quantized prefill attention kernels with:
/// <list type="bullet">
///   <item>Exact OCP FP8 E4M3FN conversion (saturating to <c>±448.0f</c>, <c>0x7F/0xFF</c> = NaN, exact subnormals).</item>
///   <item>Exact FP4 E2M1 + two-level NVFP4 block-16 microscaling (without blind Hadamard rotation).</item>
///   <item>SmoothK and SmoothV channel-mean centering before quantization.</item>
///   <item>Tiled online-softmax GQA prefill attention with pooled scratch memory.</item>
/// </list>
/// </summary>
public static class SageAttentionKernels
{
    /// <summary>Block size for symmetric INT4 <c>QK^T</c> quantization.</summary>
    public const int Int4BlockSize = 32;

    /// <summary>Micro-block size for two-level NVFP4 (<c>E2M1 + E4M3</c>) quantization.</summary>
    public const int Nvfp4BlockSize = 16;

    /// <summary>Maximum representable finite magnitude in OCP FP8 E4M3FN.</summary>
    public const float Fp8E4M3MaxValue = 448.0f;

    /// <summary>Maximum representable finite magnitude in FP4 E2M1.</summary>
    public const float Fp4E2M1MaxValue = 6.0f;

    private static readonly float[] s_fp8E4M3Lut = BuildFp8E4M3Lut();

    /// <summary>Exact 16-entry FP4 E2M1 decode table (<c>code &amp; 0xF</c>).</summary>
    private static readonly float[] s_fp4E2M1Lut =
    [
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    ];

    private static readonly float[] s_fp4PosThresholds = [0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f];

    // =========================================================================
    // 1. OCP FP8 E4M3FN CONVERSION
    // =========================================================================

    /// <summary>Encodes an IEEE-754 <see cref="float"/> to OCP FP8 E4M3FN (finite overflow saturates to <c>±448</c>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static byte FloatToFp8E4M3(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        byte sign = (byte)((bits >> 24) & 0x80u);
        uint absBits = bits & 0x7FFFFFFFu;

        // NaN -> 0x7F (canonical E4M3 NaN).
        if (absBits > 0x7F800000u)
            return 0x7F;

        float absVal = BitConverter.UInt32BitsToSingle(absBits);
        // E4M3FN has no Infinity: clamp ±Inf and > 448 to max finite ±448 (0x7E / 0xFE).
        if (absVal >= Fp8E4M3MaxValue)
            return (byte)(sign | 0x7E);

        // Zero or strictly below half of smallest subnormal (2^-10 = 0.0009765625).
        if (absVal <= 0.0f)
            return sign;

        // Smallest normal in E4M3 is 2^-6 (0.015625). Subnormals are k * 2^-9 for k in 0..7.
        if (absVal < 0.015625f)
        {
            int k = (int)MathF.Round(absVal * 512.0f, MidpointRounding.ToEven);
            if (k >= 8)
                return (byte)(sign | 0x08); // Rounds up to smallest normal 2^-6.
            return (byte)(sign | (byte)k);
        }

        int expUnbiased = (int)((absBits >> 23) & 0xFFu) - 127;
        int e = expUnbiased + 7; // E4M3 bias = 7, normal e in [1..15]
        uint mant23 = absBits & 0x7FFFFFu;

        // Round-to-nearest-even from 23 mantissa bits down to 3 mantissa bits (shift 20).
        uint m = mant23 >> 20;
        uint rem = mant23 & 0xFFFFFu;
        const uint half = 1u << 19;
        if (rem > half || (rem == half && (m & 1u) != 0u))
        {
            m++;
            if (m == 8u)
            {
                m = 0;
                e++;
            }
        }

        // e=15, m=7 is reserved for NaN in E4M3FN; saturate to e=15, m=6 (448.0f).
        if (e > 15 || (e == 15 && m >= 7u))
            return (byte)(sign | 0x7E);

        return (byte)(sign | (byte)(e << 3) | (byte)m);
    }

    /// <summary>Decodes an OCP FP8 E4M3FN byte to IEEE-754 <see cref="float"/> via precomputed LUT.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Fp8E4M3ToFloat(byte code) => s_fp8E4M3Lut[code];

    private static float[] BuildFp8E4M3Lut()
    {
        var lut = new float[256];
        for (int i = 0; i < 256; i++)
        {
            bool neg = (i & 0x80) != 0;
            int e = (i >> 3) & 0x0F;
            int m = i & 0x07;
            if (e == 15 && m == 7)
            {
                lut[i] = float.NaN;
                continue;
            }
            float val;
            if (e == 0)
            {
                val = m * (1.0f / 512.0f); // m * 2^-9
            }
            else
            {
                val = (1.0f + m * 0.125f) * MathF.ScaleB(1.0f, e - 7);
            }
            lut[i] = neg ? -val : val;
        }
        return lut;
    }

    // =========================================================================
    // 2. FP4 E2M1 & TWO-LEVEL NVFP4 (BLOCK-16 E2M1 + E4M3 + GLOBAL FP32)
    // =========================================================================

    /// <summary>Encodes a finite <see cref="float"/> to the nearest 4-bit FP4 E2M1 code (ties-to-even).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static byte FloatToFp4E2M1(float value)
    {
        if (!float.IsFinite(value)) return 0;
        byte sign = float.IsNegative(value) ? (byte)0x08 : (byte)0x00;
        float a = MathF.Abs(value);

        // Ties-to-even boundaries between [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
        // Even codes (LSB=0) win ties: 0 (0.0), 2 (1.0), 4 (2.0), 6 (4.0).
        byte mag;
        if (a <= s_fp4PosThresholds[0]) mag = 0;        // <= 0.25 -> 0
        else if (a < s_fp4PosThresholds[1]) mag = 1;    // < 0.75  -> 0.5
        else if (a <= s_fp4PosThresholds[2]) mag = 2;   // <= 1.25 -> 1.0
        else if (a < s_fp4PosThresholds[3]) mag = 3;    // < 1.75  -> 1.5
        else if (a <= s_fp4PosThresholds[4]) mag = 4;   // <= 2.5  -> 2.0
        else if (a < s_fp4PosThresholds[5]) mag = 5;    // < 3.5   -> 3.0
        else if (a <= s_fp4PosThresholds[6]) mag = 6;   // <= 5.0  -> 4.0
        else mag = 7;                                   // > 5.0   -> 6.0

        return (byte)(sign | mag);
    }

    /// <summary>Decodes a 4-bit FP4 E2M1 code (<c>code &amp; 0xF</c>) to <see cref="float"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Fp4E2M1ToFloat(int code) => s_fp4E2M1Lut[code & 0x0F];

    /// <summary>Packed byte count for two-level NVFP4 payload (<c>length / 2</c> bytes).</summary>
    public static int Nvfp4PackedBytes(int length)
    {
        if (length <= 0 || length % Nvfp4BlockSize != 0)
            throw new ArgumentException($"Length ({length}) must be a positive multiple of {Nvfp4BlockSize}.", nameof(length));
        return length >> 1;
    }

    /// <summary>
    /// Quantizes <paramref name="source"/> using SageAttention3 two-level NVFP4 microscaling
    /// (global FP32 scale + per-16-element FP8 E4M3 block scale + packed 4-bit E2M1 codes, no blind Hadamard rotation).
    /// </summary>
    public static float QuantizeNvfp4TwoLevel(
        ReadOnlySpan<float> source,
        Span<byte> packedCodes,
        Span<byte> blockScalesFp8)
    {
        int len = source.Length;
        if (len <= 0 || len % Nvfp4BlockSize != 0)
            throw new ArgumentException($"Source length ({len}) must be a positive multiple of {Nvfp4BlockSize}.", nameof(source));
        int blocks = len / Nvfp4BlockSize;
        if (packedCodes.Length < (len >> 1))
            throw new ArgumentException($"packedCodes must hold at least {len >> 1} bytes.", nameof(packedCodes));
        if (blockScalesFp8.Length < blocks)
            throw new ArgumentException($"blockScalesFp8 must hold at least {blocks} bytes.", nameof(blockScalesFp8));

        float tensorMax = 0f;
        for (int i = 0; i < len; i++)
        {
            if (float.IsFinite(source[i]))
            {
                float a = MathF.Abs(source[i]);
                if (a > tensorMax) tensorMax = a;
            }
        }

        if (tensorMax == 0f)
        {
            packedCodes.Slice(0, len >> 1).Clear();
            blockScalesFp8.Slice(0, blocks).Clear();
            return 0f;
        }

        // globalScale maps tensorMax onto E2M1_max * E4M3_max = 6 * 448 = 2688.
        float globalScale = tensorMax / (Fp4E2M1MaxValue * Fp8E4M3MaxValue);
        if (globalScale < 1e-37f) globalScale = 1e-37f;
        float invGlobalScale = 1.0f / globalScale;

        for (int b = 0; b < blocks; b++)
        {
            int off = b * Nvfp4BlockSize;
            float blockMax = 0f;
            for (int i = 0; i < Nvfp4BlockSize; i++)
            {
                float v = source[off + i];
                if (float.IsFinite(v))
                {
                    float a = MathF.Abs(v);
                    if (a > blockMax) blockMax = a;
                }
            }

            if (blockMax == 0f)
            {
                blockScalesFp8[b] = 0;
                packedCodes.Slice(b * 8, 8).Clear();
                continue;
            }

            float rawBlockScale = (blockMax / Fp4E2M1MaxValue) * invGlobalScale;
            byte fp8Scale = FloatToFp8E4M3(rawBlockScale);
            float decBlockScale = Fp8E4M3ToFloat(fp8Scale);
            if (!float.IsFinite(decBlockScale) || decBlockScale == 0f)
            {
                // Underflowed subnormal: bump to smallest positive E4M3 subnormal (0x01 = 2^-9).
                fp8Scale = 0x01;
                decBlockScale = Fp8E4M3ToFloat(0x01);
            }
            blockScalesFp8[b] = fp8Scale;

            float effScale = decBlockScale * globalScale;
            int pOff = b * 8;
            for (int i = 0; i < 8; i++)
            {
                // Divide directly by effScale to avoid 1/effScale overflowing to +Inf on tiny normal FP32 inputs.
                float v0 = (effScale > 0f && float.IsFinite(source[off + 2 * i])) ? source[off + 2 * i] / effScale : 0f;
                float v1 = (effScale > 0f && float.IsFinite(source[off + 2 * i + 1])) ? source[off + 2 * i + 1] / effScale : 0f;
                byte c0 = FloatToFp4E2M1(v0);
                byte c1 = FloatToFp4E2M1(v1);
                packedCodes[pOff + i] = (byte)(c0 | (c1 << 4));
            }
        }

        return globalScale;
    }

    /// <summary>Dequantizes a two-level NVFP4 vector into <paramref name="destination"/>.</summary>
    public static void DequantizeNvfp4TwoLevel(
        ReadOnlySpan<byte> packedCodes,
        ReadOnlySpan<byte> blockScalesFp8,
        float globalScale,
        Span<float> destination)
    {
        int len = destination.Length;
        if (len <= 0 || len % Nvfp4BlockSize != 0)
            throw new ArgumentException($"Destination length ({len}) must be a positive multiple of {Nvfp4BlockSize}.", nameof(destination));
        int blocks = len / Nvfp4BlockSize;
        if (packedCodes.Length < (len >> 1))
            throw new ArgumentException($"packedCodes must hold at least {len >> 1} bytes.", nameof(packedCodes));
        if (blockScalesFp8.Length < blocks)
            throw new ArgumentException($"blockScalesFp8 must hold at least {blocks} bytes.", nameof(blockScalesFp8));

        for (int b = 0; b < blocks; b++)
        {
            float effScale = Fp8E4M3ToFloat(blockScalesFp8[b]) * globalScale;
            int off = b * Nvfp4BlockSize;
            int pOff = b * 8;
            for (int i = 0; i < 8; i++)
            {
                byte p = packedCodes[pOff + i];
                destination[off + 2 * i] = s_fp4E2M1Lut[p & 0x0F] * effScale;
                destination[off + 2 * i + 1] = s_fp4E2M1Lut[p >> 4] * effScale;
            }
        }
    }

    /// <summary>Computes the dot product of two two-level NVFP4 vectors without materializing them.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float DotNvfp4TwoLevel(
        ReadOnlySpan<byte> qPacked, ReadOnlySpan<byte> qScalesFp8, float qGlobalScale,
        ReadOnlySpan<byte> kPacked, ReadOnlySpan<byte> kScalesFp8, float kGlobalScale,
        int dim)
    {
        if (dim <= 0 || dim % Nvfp4BlockSize != 0)
            throw new ArgumentException($"Dimension ({dim}) must be a positive multiple of {Nvfp4BlockSize}.", nameof(dim));
        int blocks = dim / Nvfp4BlockSize;
        if (qPacked.Length < (dim >> 1) || kPacked.Length < (dim >> 1))
            throw new ArgumentException("Packed NVFP4 buffer too small.");
        if (qScalesFp8.Length < blocks || kScalesFp8.Length < blocks)
            throw new ArgumentException("NVFP4 block scale buffer too small.");

        double total = 0.0;
        double gProd = (double)qGlobalScale * kGlobalScale;
        for (int b = 0; b < blocks; b++)
        {
            float bScale = Fp8E4M3ToFloat(qScalesFp8[b]) * Fp8E4M3ToFloat(kScalesFp8[b]);
            if (bScale == 0f) continue;

            int pOff = b * 8;
            float blockAcc = 0f;
            for (int i = 0; i < 8; i++)
            {
                byte qp = qPacked[pOff + i];
                byte kp = kPacked[pOff + i];
                blockAcc += s_fp4E2M1Lut[qp & 0x0F] * s_fp4E2M1Lut[kp & 0x0F];
                blockAcc += s_fp4E2M1Lut[qp >> 4] * s_fp4E2M1Lut[kp >> 4];
            }
            total += (double)blockAcc * bScale;
        }
        return (float)(total * gProd);
    }

    // =========================================================================
    // 3. SMOOTHK / SMOOTHV CHANNEL-MEAN CENTERING
    // =========================================================================

    /// <summary>Computes the FP64-accumulated per-channel mean across <paramref name="seqLen"/> contiguous vectors.</summary>
    public static void ComputeChannelMean(ReadOnlySpan<float> matrix, int seqLen, int dim, Span<float> meanOut)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seqLen);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);
        int total = checked(seqLen * dim);
        if (matrix.Length < total) throw new ArgumentException("Input matrix too small.", nameof(matrix));
        if (meanOut.Length < dim) throw new ArgumentException("Mean output span too small.", nameof(meanOut));

        double[] acc = ArrayPool<double>.Shared.Rent(dim);
        try
        {
            acc.AsSpan(0, dim).Clear();
            for (int t = 0; t < seqLen; t++)
            {
                ReadOnlySpan<float> row = matrix.Slice(t * dim, dim);
                for (int d = 0; d < dim; d++)
                {
                    if (float.IsFinite(row[d])) acc[d] += row[d];
                }
            }
            double inv = 1.0 / seqLen;
            for (int d = 0; d < dim; d++) meanOut[d] = (float)(acc[d] * inv);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(acc);
        }
    }

    /// <summary>Subtracts per-channel <paramref name="mean"/> from every row of <paramref name="src"/> into <paramref name="dst"/>.</summary>
    public static void SubtractChannelMean(ReadOnlySpan<float> src, ReadOnlySpan<float> mean, int seqLen, int dim, Span<float> dst)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seqLen);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);
        int total = checked(seqLen * dim);
        if (src.Length < total || dst.Length < total) throw new ArgumentException("Matrix buffer too small.");
        if (mean.Length < dim) throw new ArgumentException("Mean buffer too small.", nameof(mean));
        if (mean.Slice(0, dim).Overlaps(dst.Slice(0, total)))
            throw new ArgumentException("Mean span must not overlap destination span.", nameof(mean));

        for (int t = 0; t < seqLen; t++)
        {
            int off = t * dim;
            for (int d = 0; d < dim; d++)
            {
                float v = src[off + d];
                dst[off + d] = float.IsFinite(v) ? (v - mean[d]) : 0f;
            }
        }
    }

    // =========================================================================
    // 4. SAGEATTENTION2/3 QUANTIZED GQA PREFILL
    // =========================================================================

    /// <summary>
    /// Runs FP32 reference GQA prefill attention (<c>[seqQ, numQHeads, headDim]</c> x <c>[seqK, numKvHeads, headDim]</c>).
    /// </summary>
    public static void PrefillAttentionFp32Reference(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        Span<float> output,
        int seqQ,
        int seqK,
        int numQHeads,
        int numKvHeads,
        int headDim,
        bool causal = true,
        int queryOffset = 0,
        float attnScale = float.NaN)
    {
        ValidatePrefillArgs(q.Length, k.Length, v.Length, output.Length, seqQ, seqK, numQHeads, numKvHeads, headDim, queryOffset, SagePrecisionMode.Int8Fp8);
        CheckNoOverlap(q, k, v, output, seqQ, numQHeads, headDim);
        if (seqQ == 0) return;

        float scale = ResolveScale(attnScale, headDim);
        int groupSize = numQHeads / numKvHeads;
        int qRowStride = checked(numQHeads * headDim);
        int kvRowStride = checked(numKvHeads * headDim);
        output.Slice(0, checked(seqQ * qRowStride)).Clear();
        if (seqK == 0) return;

        for (int hq = 0; hq < numQHeads; hq++)
        {
            int hkv = hq / groupSize;
            for (int qi = 0; qi < seqQ; qi++)
            {
                int kLimit = causal ? (int)Math.Min(seqK, (long)queryOffset + qi + 1) : seqK;
                Span<float> outRow = output.Slice(qi * qRowStride + hq * headDim, headDim);
                if (kLimit <= 0) continue;

                ReadOnlySpan<float> qRow = q.Slice(qi * qRowStride + hq * headDim, headDim);
                float m = float.NegativeInfinity;
                float l = 0f;

                for (int ki = 0; ki < kLimit; ki++)
                {
                    ReadOnlySpan<float> kRow = k.Slice(ki * kvRowStride + hkv * headDim, headDim);
                    ReadOnlySpan<float> vRow = v.Slice(ki * kvRowStride + hkv * headDim, headDim);

                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++) dot += (double)qRow[d] * kRow[d];
                    float s = (float)(dot * scale);

                    float mNew = MathF.Max(m, s);
                    float alpha = float.IsNegativeInfinity(m) ? 0f : MathF.Exp(m - mNew);
                    float w = MathF.Exp(s - mNew);
                    for (int d = 0; d < headDim; d++) outRow[d] = outRow[d] * alpha + w * vRow[d];
                    l = l * alpha + w;
                    m = mNew;
                }

                if (l > 0f)
                {
                    float invL = 1.0f / l;
                    for (int d = 0; d < headDim; d++) outRow[d] *= invL;
                }
            }
        }
    }

    /// <summary>
    /// Runs SageAttention2/3 quantized GQA prefill attention using SmoothK + quantized <c>QK^T</c>
    /// (<see cref="SagePrecisionMode.Int8Fp8"/>, <see cref="SagePrecisionMode.Int4Fp8"/>, or <see cref="SagePrecisionMode.Nvfp4TwoLevel"/>)
    /// and SmoothV + FP8 E4M3 <c>PV</c> accumulated in FP32 with exact <c>mu_V</c> restoration.
    /// </summary>
    public static void PrefillAttention(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        Span<float> output,
        int seqQ,
        int seqK,
        int numQHeads,
        int numKvHeads,
        int headDim,
        SagePrecisionMode mode = SagePrecisionMode.Int8Fp8,
        bool causal = true,
        int queryOffset = 0,
        float attnScale = float.NaN)
    {
        ValidatePrefillArgs(q.Length, k.Length, v.Length, output.Length, seqQ, seqK, numQHeads, numKvHeads, headDim, queryOffset, mode);
        CheckNoOverlap(q, k, v, output, seqQ, numQHeads, headDim);
        if (seqQ == 0) return;

        float scale = ResolveScale(attnScale, headDim);
        int groupSize = numQHeads / numKvHeads;
        int qRowStride = checked(numQHeads * headDim);
        int kvRowStride = checked(numKvHeads * headDim);
        output.Slice(0, checked(seqQ * qRowStride)).Clear();
        if (seqK == 0) return;

        // Per-head pooled scratch buffers (reused across all KV heads).
        int kvMatLen = checked(seqK * headDim);
        float[] muK = ArrayPool<float>.Shared.Rent(headDim);
        float[] muV = ArrayPool<float>.Shared.Rent(headDim);
        float[] kHead = ArrayPool<float>.Shared.Rent(kvMatLen);
        float[] vHead = ArrayPool<float>.Shared.Rent(kvMatLen);
        float[] kCentered = ArrayPool<float>.Shared.Rent(kvMatLen);
        byte[] vFp8 = ArrayPool<byte>.Shared.Rent(kvMatLen);
        float[] vScales = ArrayPool<float>.Shared.Rent(seqK);
        float[] accRow = ArrayPool<float>.Shared.Rent(headDim);

        try
        {
            for (int hkv = 0; hkv < numKvHeads; hkv++)
            {
                // Gather KV head into contiguous [seqK, headDim].
                for (int ki = 0; ki < seqK; ki++)
                {
                    k.Slice(ki * kvRowStride + hkv * headDim, headDim).CopyTo(kHead.AsSpan(ki * headDim, headDim));
                    v.Slice(ki * kvRowStride + hkv * headDim, headDim).CopyTo(vHead.AsSpan(ki * headDim, headDim));
                }

                // SmoothK & SmoothV channel-mean centering (mu_K cancels inside softmax; mu_V restored after PV).
                ComputeChannelMean(kHead.AsSpan(0, kvMatLen), seqK, headDim, muK.AsSpan(0, headDim));
                SubtractChannelMean(kHead.AsSpan(0, kvMatLen), muK.AsSpan(0, headDim), seqK, headDim, kCentered.AsSpan(0, kvMatLen));

                ComputeChannelMean(vHead.AsSpan(0, kvMatLen), seqK, headDim, muV.AsSpan(0, headDim));
                for (int ki = 0; ki < seqK; ki++)
                {
                    int rOff = ki * headDim;
                    float amax = 0f;
                    for (int d = 0; d < headDim; d++)
                    {
                        float vc = vHead[rOff + d] - muV[d];
                        vHead[rOff + d] = float.IsFinite(vc) ? vc : 0f;
                        float a = MathF.Abs(vHead[rOff + d]);
                        if (a > amax) amax = a;
                    }
                    float vs = amax > 0f ? (amax / Fp8E4M3MaxValue) : 0f;
                    vScales[ki] = vs;
                    if (vs > 0f)
                    {
                        for (int d = 0; d < headDim; d++)
                        {
                            // Divide directly by vs to avoid 1/vs overflowing to +Inf on tiny normal FP32 inputs.
                            vFp8[rOff + d] = FloatToFp8E4M3(vHead[rOff + d] / vs);
                        }
                    }
                    else
                    {
                        vFp8.AsSpan(rOff, headDim).Clear();
                    }
                }

                switch (mode)
                {
                    case SagePrecisionMode.Int8Fp8:
                        PrefillKvHeadInt8(
                            q, output, kCentered.AsSpan(0, kvMatLen), vFp8.AsSpan(0, kvMatLen), vScales.AsSpan(0, seqK),
                            muV.AsSpan(0, headDim), accRow.AsSpan(0, headDim),
                            hkv, groupSize, seqQ, seqK, qRowStride, headDim, causal, queryOffset, scale);
                        break;
                    case SagePrecisionMode.Int4Fp8:
                        PrefillKvHeadInt4(
                            q, output, kCentered.AsSpan(0, kvMatLen), vFp8.AsSpan(0, kvMatLen), vScales.AsSpan(0, seqK),
                            muV.AsSpan(0, headDim), accRow.AsSpan(0, headDim),
                            hkv, groupSize, seqQ, seqK, qRowStride, headDim, causal, queryOffset, scale);
                        break;
                    case SagePrecisionMode.Nvfp4TwoLevel:
                        PrefillKvHeadNvfp4(
                            q, output, kCentered.AsSpan(0, kvMatLen), vFp8.AsSpan(0, kvMatLen), vScales.AsSpan(0, seqK),
                            muV.AsSpan(0, headDim), accRow.AsSpan(0, headDim),
                            hkv, groupSize, seqQ, seqK, qRowStride, headDim, causal, queryOffset, scale);
                        break;
                    default:
                        throw new ArgumentOutOfRangeException(nameof(mode), mode, "Unknown SagePrecisionMode.");
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(muK);
            ArrayPool<float>.Shared.Return(muV);
            ArrayPool<float>.Shared.Return(kHead);
            ArrayPool<float>.Shared.Return(vHead);
            ArrayPool<float>.Shared.Return(kCentered);
            ArrayPool<byte>.Shared.Return(vFp8);
            ArrayPool<float>.Shared.Return(vScales);
            ArrayPool<float>.Shared.Return(accRow);
        }
    }

    private static void PrefillKvHeadInt8(
        ReadOnlySpan<float> q,
        Span<float> output,
        ReadOnlySpan<float> kCentered,
        ReadOnlySpan<byte> vFp8,
        ReadOnlySpan<float> vScales,
        ReadOnlySpan<float> muV,
        Span<float> accRow,
        int hkv, int groupSize, int seqQ, int seqK, int qRowStride, int headDim,
        bool causal, int queryOffset, float scale)
    {
        sbyte[] kQ = ArrayPool<sbyte>.Shared.Rent(checked(seqK * headDim));
        float[] kScales = ArrayPool<float>.Shared.Rent(seqK);
        sbyte[] qQ = ArrayPool<sbyte>.Shared.Rent(headDim);
        try
        {
            for (int ki = 0; ki < seqK; ki++)
            {
                kScales[ki] = QuantizeRowInt8(kCentered.Slice(ki * headDim, headDim), kQ.AsSpan(ki * headDim, headDim));
            }

            for (int g = 0; g < groupSize; g++)
            {
                int hq = hkv * groupSize + g;
                for (int qi = 0; qi < seqQ; qi++)
                {
                    int kLimit = causal ? (int)Math.Min(seqK, (long)queryOffset + qi + 1) : seqK;
                    if (kLimit <= 0) continue;

                    float qScale = QuantizeRowInt8(q.Slice(qi * qRowStride + hq * headDim, headDim), qQ.AsSpan(0, headDim));
                    float qScaleEff = qScale * scale;
                    accRow.Clear();
                    float m = float.NegativeInfinity;
                    float l = 0f;

                    for (int ki = 0; ki < kLimit; ki++)
                    {
                        int dotI = DotInt8Simd(qQ.AsSpan(0, headDim), kQ.AsSpan(ki * headDim, headDim));
                        float s = dotI * (qScaleEff * kScales[ki]);
                        UpdateOnlineSoftmaxFp8V(s, vFp8.Slice(ki * headDim, headDim), vScales[ki], headDim, accRow, ref m, ref l);
                    }

                    FinalizeRowWithMuV(accRow, l, muV, output.Slice(qi * qRowStride + hq * headDim, headDim));
                }
            }
        }
        finally
        {
            ArrayPool<sbyte>.Shared.Return(kQ);
            ArrayPool<float>.Shared.Return(kScales);
            ArrayPool<sbyte>.Shared.Return(qQ);
        }
    }

    private static void PrefillKvHeadInt4(
        ReadOnlySpan<float> q,
        Span<float> output,
        ReadOnlySpan<float> kCentered,
        ReadOnlySpan<byte> vFp8,
        ReadOnlySpan<float> vScales,
        ReadOnlySpan<float> muV,
        Span<float> accRow,
        int hkv, int groupSize, int seqQ, int seqK, int qRowStride, int headDim,
        bool causal, int queryOffset, float scale)
    {
        int blocksPerRow = (headDim + Int4BlockSize - 1) / Int4BlockSize;
        int packedPerRow = (headDim + 1) >> 1;
        byte[] kPacked = ArrayPool<byte>.Shared.Rent(checked(seqK * packedPerRow));
        float[] kScales = ArrayPool<float>.Shared.Rent(checked(seqK * blocksPerRow));
        byte[] qPacked = ArrayPool<byte>.Shared.Rent(packedPerRow);
        float[] qScales = ArrayPool<float>.Shared.Rent(blocksPerRow);
        try
        {
            for (int ki = 0; ki < seqK; ki++)
            {
                QuantizeRowInt4(
                    kCentered.Slice(ki * headDim, headDim),
                    kPacked.AsSpan(ki * packedPerRow, packedPerRow),
                    kScales.AsSpan(ki * blocksPerRow, blocksPerRow));
            }

            for (int g = 0; g < groupSize; g++)
            {
                int hq = hkv * groupSize + g;
                for (int qi = 0; qi < seqQ; qi++)
                {
                    int kLimit = causal ? (int)Math.Min(seqK, (long)queryOffset + qi + 1) : seqK;
                    if (kLimit <= 0) continue;

                    QuantizeRowInt4(
                        q.Slice(qi * qRowStride + hq * headDim, headDim),
                        qPacked.AsSpan(0, packedPerRow),
                        qScales.AsSpan(0, blocksPerRow));

                    accRow.Clear();
                    float m = float.NegativeInfinity;
                    float l = 0f;

                    for (int ki = 0; ki < kLimit; ki++)
                    {
                        float s = scale * DotInt4(
                            qPacked.AsSpan(0, packedPerRow), qScales.AsSpan(0, blocksPerRow),
                            kPacked.AsSpan(ki * packedPerRow, packedPerRow), kScales.AsSpan(ki * blocksPerRow, blocksPerRow),
                            headDim);
                        UpdateOnlineSoftmaxFp8V(s, vFp8.Slice(ki * headDim, headDim), vScales[ki], headDim, accRow, ref m, ref l);
                    }

                    FinalizeRowWithMuV(accRow, l, muV, output.Slice(qi * qRowStride + hq * headDim, headDim));
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(kPacked);
            ArrayPool<float>.Shared.Return(kScales);
            ArrayPool<byte>.Shared.Return(qPacked);
            ArrayPool<float>.Shared.Return(qScales);
        }
    }

    private static void PrefillKvHeadNvfp4(
        ReadOnlySpan<float> q,
        Span<float> output,
        ReadOnlySpan<float> kCentered,
        ReadOnlySpan<byte> vFp8,
        ReadOnlySpan<float> vScales,
        ReadOnlySpan<float> muV,
        Span<float> accRow,
        int hkv, int groupSize, int seqQ, int seqK, int qRowStride, int headDim,
        bool causal, int queryOffset, float scale)
    {
        int blocksPerRow = headDim / Nvfp4BlockSize;
        int packedPerRow = headDim >> 1;
        byte[] kPacked = ArrayPool<byte>.Shared.Rent(checked(seqK * packedPerRow));
        byte[] kBlockScales = ArrayPool<byte>.Shared.Rent(checked(seqK * blocksPerRow));
        float[] kGlobalScales = ArrayPool<float>.Shared.Rent(seqK);
        byte[] qPacked = ArrayPool<byte>.Shared.Rent(packedPerRow);
        byte[] qBlockScales = ArrayPool<byte>.Shared.Rent(blocksPerRow);
        try
        {
            for (int ki = 0; ki < seqK; ki++)
            {
                kGlobalScales[ki] = QuantizeNvfp4TwoLevel(
                    kCentered.Slice(ki * headDim, headDim),
                    kPacked.AsSpan(ki * packedPerRow, packedPerRow),
                    kBlockScales.AsSpan(ki * blocksPerRow, blocksPerRow));
            }

            for (int g = 0; g < groupSize; g++)
            {
                int hq = hkv * groupSize + g;
                for (int qi = 0; qi < seqQ; qi++)
                {
                    int kLimit = causal ? (int)Math.Min(seqK, (long)queryOffset + qi + 1) : seqK;
                    if (kLimit <= 0) continue;

                    float qGlobal = QuantizeNvfp4TwoLevel(
                        q.Slice(qi * qRowStride + hq * headDim, headDim),
                        qPacked.AsSpan(0, packedPerRow),
                        qBlockScales.AsSpan(0, blocksPerRow));

                    accRow.Clear();
                    float m = float.NegativeInfinity;
                    float l = 0f;

                    for (int ki = 0; ki < kLimit; ki++)
                    {
                        float s = scale * DotNvfp4TwoLevel(
                            qPacked.AsSpan(0, packedPerRow), qBlockScales.AsSpan(0, blocksPerRow), qGlobal,
                            kPacked.AsSpan(ki * packedPerRow, packedPerRow), kBlockScales.AsSpan(ki * blocksPerRow, blocksPerRow), kGlobalScales[ki],
                            headDim);
                        UpdateOnlineSoftmaxFp8V(s, vFp8.Slice(ki * headDim, headDim), vScales[ki], headDim, accRow, ref m, ref l);
                    }

                    FinalizeRowWithMuV(accRow, l, muV, output.Slice(qi * qRowStride + hq * headDim, headDim));
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(kPacked);
            ArrayPool<byte>.Shared.Return(kBlockScales);
            ArrayPool<float>.Shared.Return(kGlobalScales);
            ArrayPool<byte>.Shared.Return(qPacked);
            ArrayPool<byte>.Shared.Return(qBlockScales);
        }
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UpdateOnlineSoftmaxFp8V(
        float score,
        ReadOnlySpan<byte> vFp8Row,
        float vScale,
        int headDim,
        Span<float> accRow,
        ref float m,
        ref float l)
    {
        if (!float.IsFinite(score)) return;
        float mNew = MathF.Max(m, score);
        float alpha = float.IsNegativeInfinity(m) ? 0f : MathF.Exp(m - mNew);
        float w = MathF.Exp(score - mNew);
        float ws = w * vScale;

        for (int d = 0; d < headDim; d++)
        {
            accRow[d] = accRow[d] * alpha + ws * s_fp8E4M3Lut[vFp8Row[d]];
        }
        l = l * alpha + w;
        m = mNew;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FinalizeRowWithMuV(ReadOnlySpan<float> accRow, float l, ReadOnlySpan<float> muV, Span<float> dst)
    {
        if (l > 0f && float.IsFinite(l))
        {
            float invL = 1.0f / l;
            for (int d = 0; d < dst.Length; d++)
            {
                dst[d] = accRow[d] * invL + muV[d];
            }
        }
        else
        {
            dst.Clear();
        }
    }

    private static float QuantizeRowInt8(ReadOnlySpan<float> src, Span<sbyte> dst)
    {
        float amax = 0f;
        for (int i = 0; i < src.Length; i++)
        {
            if (float.IsFinite(src[i]))
            {
                float a = MathF.Abs(src[i]);
                if (a > amax) amax = a;
            }
        }
        if (amax == 0f)
        {
            dst.Clear();
            return 0f;
        }
        float scale = amax / 127.0f;
        if (scale <= 0f)
        {
            dst.Clear();
            return 0f;
        }
        for (int i = 0; i < src.Length; i++)
        {
            // Divide directly by scale to avoid reciprocal overflow on tiny normal FP32 inputs.
            float v = float.IsFinite(src[i]) ? src[i] / scale : 0f;
            float r = MathF.Round(v, MidpointRounding.ToEven);
            dst[i] = float.IsFinite(r) ? (sbyte)Math.Clamp((int)r, -127, 127) : (sbyte)0;
        }
        return scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int DotInt8Simd(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> b)
    {
        int i = 0;
        int n = a.Length;
        int total = 0;
        ref sbyte rA = ref MemoryMarshal.GetReference(a);
        ref sbyte rB = ref MemoryMarshal.GetReference(b);

        if (Avx2.IsSupported && Vector256.IsHardwareAccelerated && n >= 16)
        {
            var acc = Vector256<int>.Zero;
            int limit = n - 16;
            for (; i <= limit; i += 16)
            {
                var va = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref rA, (nuint)i));
                var vb = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref rB, (nuint)i));
                acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(va, vb));
            }
            total = Vector256.Sum(acc);
        }

        for (; i < n; i++)
        {
            total += a[i] * b[i];
        }
        return total;
    }

    private static void QuantizeRowInt4(ReadOnlySpan<float> src, Span<byte> packed, Span<float> scales)
    {
        int dim = src.Length;
        int blocks = (dim + Int4BlockSize - 1) / Int4BlockSize;
        packed.Clear();
        for (int b = 0; b < blocks; b++)
        {
            int off = b * Int4BlockSize;
            int count = Math.Min(Int4BlockSize, dim - off);
            float amax = 0f;
            for (int i = 0; i < count; i++)
            {
                if (float.IsFinite(src[off + i]))
                {
                    float a = MathF.Abs(src[off + i]);
                    if (a > amax) amax = a;
                }
            }
            float scale = amax > 0f ? (amax / 7.0f) : 0f;
            scales[b] = scale;
            if (scale <= 0f) continue;
            for (int i = 0; i < count; i++)
            {
                // Divide directly by scale to avoid reciprocal overflow on tiny normal FP32 inputs.
                float v = float.IsFinite(src[off + i]) ? src[off + i] / scale : 0f;
                float r = MathF.Round(v, MidpointRounding.ToEven);
                int q = (float.IsFinite(r) ? Math.Clamp((int)r, -7, 7) : 0) + 8; // [1..15]
                int idx = off + i;
                int byteIdx = idx >> 1;
                if ((idx & 1) == 0) packed[byteIdx] |= (byte)q;
                else packed[byteIdx] |= (byte)(q << 4);
            }
        }
    }

    private static float DotInt4(
        ReadOnlySpan<byte> qPacked, ReadOnlySpan<float> qScales,
        ReadOnlySpan<byte> kPacked, ReadOnlySpan<float> kScales,
        int dim)
    {
        int blocks = (dim + Int4BlockSize - 1) / Int4BlockSize;
        float total = 0f;
        for (int b = 0; b < blocks; b++)
        {
            float bs = qScales[b] * kScales[b];
            if (bs == 0f) continue;
            int off = b * Int4BlockSize;
            int count = Math.Min(Int4BlockSize, dim - off);
            int acc = 0;
            for (int i = 0; i < count; i++)
            {
                int idx = off + i;
                int byteIdx = idx >> 1;
                int qCode = ((idx & 1) == 0 ? (qPacked[byteIdx] & 0x0F) : (qPacked[byteIdx] >> 4)) - 8;
                int kCode = ((idx & 1) == 0 ? (kPacked[byteIdx] & 0x0F) : (kPacked[byteIdx] >> 4)) - 8;
                acc += qCode * kCode;
            }
            total += acc * bs;
        }
        return total;
    }

    private static float ResolveScale(float attnScale, int headDim)
    {
        float scale = float.IsNaN(attnScale) ? (1.0f / MathF.Sqrt(headDim)) : attnScale;
        if (!float.IsFinite(scale))
            throw new ArgumentOutOfRangeException(nameof(attnScale), attnScale, "Attention scale must be finite (or NaN for default).");
        return scale;
    }

    private static void ValidatePrefillArgs(
        int qLen, int kLen, int vLen, int outLen,
        int seqQ, int seqK, int numQHeads, int numKvHeads, int headDim,
        int queryOffset, SagePrecisionMode mode)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(seqQ);
        ArgumentOutOfRangeException.ThrowIfNegative(seqK);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numQHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numKvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        ArgumentOutOfRangeException.ThrowIfNegative(queryOffset);
        if (!Enum.IsDefined(mode))
            throw new ArgumentOutOfRangeException(nameof(mode), mode, "Unknown SagePrecisionMode.");
        if (numQHeads % numKvHeads != 0)
            throw new ArgumentException($"numQHeads ({numQHeads}) must be divisible by numKvHeads ({numKvHeads}).");
        if (mode == SagePrecisionMode.Nvfp4TwoLevel && headDim % Nvfp4BlockSize != 0)
            throw new ArgumentException($"headDim ({headDim}) must be a multiple of {Nvfp4BlockSize} for Nvfp4TwoLevel.");

        int needQ = checked(seqQ * numQHeads * headDim);
        int needKv = checked(seqK * numKvHeads * headDim);
        if (qLen < needQ) throw new ArgumentException($"Query span too small ({qLen} < {needQ}).");
        if (kLen < needKv) throw new ArgumentException($"Key span too small ({kLen} < {needKv}).");
        if (vLen < needKv) throw new ArgumentException($"Value span too small ({vLen} < {needKv}).");
        if (outLen < needQ) throw new ArgumentException($"Output span too small ({outLen} < {needQ}).");
    }

    private static void CheckNoOverlap(
        ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> output, int seqQ, int numQHeads, int headDim)
    {
        if (seqQ == 0) return;
        Span<float> outSlice = output.Slice(0, checked(seqQ * numQHeads * headDim));
        if (outSlice.Overlaps(q) || outSlice.Overlaps(k) || outSlice.Overlaps(v))
            throw new ArgumentException("Output span must not overlap input Q, K, or V spans.", nameof(output));
    }
}
