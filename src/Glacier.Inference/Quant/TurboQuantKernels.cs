namespace Glacier.Inference.Quant;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

/// <summary>Scalar KV/weight quantization formats that influence the rotation policy.</summary>
public enum KvQuantFormat
{
    /// <summary>Symmetric INT4 with 32-element scale groups (outlier-sensitive; rotation helps).</summary>
    Int4B32 = 0,

    /// <summary>OCP MXFP4 with 32-element power-of-two (E8M0) scale groups (shared-exponent; rotation helps).</summary>
    Mxfp4B32E8M0 = 1,

    /// <summary>NVFP4 with 16-element E4M3 scale groups (fine-grained scales already absorb outliers; blind rotation hurts).</summary>
    Nvfp4B16E4M3 = 2,
}

/// <summary>
/// TurboQuant primitives (RFC #5): block-64 orthonormal Walsh-Hadamard rotation followed by a 3-bit / 4-bit
/// symmetric scalar quantizer, plus a rotated-domain inner-product estimator
/// (<c>&lt;q,k&gt; = &lt;Hq,Hk&gt;</c> because <c>H</c> is orthonormal and symmetric).
/// All routines are allocation-free on the hot path (<c>stackalloc</c> scratch of at most 64 elements).
/// </summary>
public static class TurboQuantKernels
{
    /// <summary>Rotation / quantization block size in elements.</summary>
    public const int BlockSize = 64;

    private const float HadamardScale = 0.125f; // 1 / sqrt(64)

    /// <summary>
    /// Empirical conditional Hadamard policy: rotate for <see cref="KvQuantFormat.Int4B32"/> and
    /// <see cref="KvQuantFormat.Mxfp4B32E8M0"/>; bypass blind rotation for <see cref="KvQuantFormat.Nvfp4B16E4M3"/>.
    /// </summary>
    public static bool ShouldRotate(KvQuantFormat format) => format switch
    {
        KvQuantFormat.Int4B32 => true,
        KvQuantFormat.Mxfp4B32E8M0 => true,
        KvQuantFormat.Nvfp4B16E4M3 => false,
        _ => throw new ArgumentOutOfRangeException(nameof(format), format, "Unknown KV quantization format."),
    };

    /// <summary>Packed bytes for one 64-element block at the given bit width (4-bit: 32 B, 3-bit: 24 B).</summary>
    public static int PackedBytesPerBlock(int bits)
    {
        ValidateBits(bits);
        return bits == 4 ? 32 : 24;
    }

    /// <summary>Packed payload bytes for <paramref name="length"/> elements (must be a multiple of 64).</summary>
    public static int PackedBytes(int length, int bits)
    {
        ValidateLength(length);
        return checked(length / BlockSize * PackedBytesPerBlock(bits));
    }

    /// <summary>In-place orthonormal 64-point Walsh-Hadamard transform (self-inverse, AVX2/SIMD accelerated).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void HadamardBlock64(Span<float> block)
    {
        if (block.Length != BlockSize)
            throw new ArgumentException($"Block must contain exactly {BlockSize} elements.", nameof(block));

        float maxAbs = 0f;
        for (int i = 0; i < BlockSize; i++)
        {
            float a = MathF.Abs(block[i]);
            if (a > maxAbs) maxAbs = a;
        }
        if (maxAbs == 0f || !float.IsFinite(maxAbs))
            return;

        // Pre-scale extreme finite inputs so 6 butterfly stages (up to 64x growth)
        // cannot overflow intermediate sums to ±Infinity before the 1/8 scale.
        bool prescale = maxAbs > 1e35f;
        float finalScale = prescale ? HadamardScale * maxAbs : HadamardScale;

        if (Avx2.IsSupported && Vector256.IsHardwareAccelerated)
        {
            ref float r = ref MemoryMarshal.GetReference(block);
            var v0 = Vector256.LoadUnsafe(ref r, 0);
            var v1 = Vector256.LoadUnsafe(ref r, 8);
            var v2 = Vector256.LoadUnsafe(ref r, 16);
            var v3 = Vector256.LoadUnsafe(ref r, 24);
            var v4 = Vector256.LoadUnsafe(ref r, 32);
            var v5 = Vector256.LoadUnsafe(ref r, 40);
            var v6 = Vector256.LoadUnsafe(ref r, 48);
            var v7 = Vector256.LoadUnsafe(ref r, 56);

            if (prescale)
            {
                // Divide directly by maxAbs (never multiply by 1/maxAbs, which is subnormal for maxAbs > 8.5e37f).
                var vMax = Vector256.Create(maxAbs);
                v0 = Avx.Divide(v0, vMax);
                v1 = Avx.Divide(v1, vMax);
                v2 = Avx.Divide(v2, vMax);
                v3 = Avx.Divide(v3, vMax);
                v4 = Avx.Divide(v4, vMax);
                v5 = Avx.Divide(v5, vMax);
                v6 = Avx.Divide(v6, vMax);
                v7 = Avx.Divide(v7, vMax);
            }

            var sign1 = Vector256.Create(0f, -0.0f, 0f, -0.0f, 0f, -0.0f, 0f, -0.0f);
            var sign2 = Vector256.Create(0f, 0f, -0.0f, -0.0f, 0f, 0f, -0.0f, -0.0f);
            var sign4 = Vector256.Create(0f, 0f, 0f, 0f, -0.0f, -0.0f, -0.0f, -0.0f);

            // h = 1, 2, 4 in-register per 8-float lane.
            v0 = Fwht8Avx2(v0, sign1, sign2, sign4);
            v1 = Fwht8Avx2(v1, sign1, sign2, sign4);
            v2 = Fwht8Avx2(v2, sign1, sign2, sign4);
            v3 = Fwht8Avx2(v3, sign1, sign2, sign4);
            v4 = Fwht8Avx2(v4, sign1, sign2, sign4);
            v5 = Fwht8Avx2(v5, sign1, sign2, sign4);
            v6 = Fwht8Avx2(v6, sign1, sign2, sign4);
            v7 = Fwht8Avx2(v7, sign1, sign2, sign4);

            // h = 8
            var a0 = Avx.Add(v0, v1); var a1 = Avx.Subtract(v0, v1);
            var a2 = Avx.Add(v2, v3); var a3 = Avx.Subtract(v2, v3);
            var a4 = Avx.Add(v4, v5); var a5 = Avx.Subtract(v4, v5);
            var a6 = Avx.Add(v6, v7); var a7 = Avx.Subtract(v6, v7);

            // h = 16
            var b0 = Avx.Add(a0, a2); var b1 = Avx.Add(a1, a3);
            var b2 = Avx.Subtract(a0, a2); var b3 = Avx.Subtract(a1, a3);
            var b4 = Avx.Add(a4, a6); var b5 = Avx.Add(a5, a7);
            var b6 = Avx.Subtract(a4, a6); var b7 = Avx.Subtract(a5, a7);

            // h = 32 + scale
            var vScale = Vector256.Create(finalScale);
            Avx.Multiply(Avx.Add(b0, b4), vScale).StoreUnsafe(ref r, 0);
            Avx.Multiply(Avx.Add(b1, b5), vScale).StoreUnsafe(ref r, 8);
            Avx.Multiply(Avx.Add(b2, b6), vScale).StoreUnsafe(ref r, 16);
            Avx.Multiply(Avx.Add(b3, b7), vScale).StoreUnsafe(ref r, 24);
            Avx.Multiply(Avx.Subtract(b0, b4), vScale).StoreUnsafe(ref r, 32);
            Avx.Multiply(Avx.Subtract(b1, b5), vScale).StoreUnsafe(ref r, 40);
            Avx.Multiply(Avx.Subtract(b2, b6), vScale).StoreUnsafe(ref r, 48);
            Avx.Multiply(Avx.Subtract(b3, b7), vScale).StoreUnsafe(ref r, 56);
            return;
        }

        HadamardBlock64ScalarCore(block, prescale, maxAbs, finalScale);
    }

    /// <summary>Scalar reference implementation of <see cref="HadamardBlock64"/>.</summary>
    internal static void HadamardBlock64Scalar(Span<float> block)
    {
        if (block.Length != BlockSize)
            throw new ArgumentException($"Block must contain exactly {BlockSize} elements.", nameof(block));

        float maxAbs = 0f;
        for (int i = 0; i < BlockSize; i++)
        {
            float a = MathF.Abs(block[i]);
            if (a > maxAbs) maxAbs = a;
        }
        if (maxAbs == 0f || !float.IsFinite(maxAbs))
            return;

        bool prescale = maxAbs > 1e35f;
        float finalScale = prescale ? HadamardScale * maxAbs : HadamardScale;
        HadamardBlock64ScalarCore(block, prescale, maxAbs, finalScale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Fwht8Avx2(
        Vector256<float> v,
        Vector256<float> sign1,
        Vector256<float> sign2,
        Vector256<float> sign4)
    {
        v = Avx.Add(Avx.Xor(v, sign1), Avx.Permute(v, 0xB1));
        v = Avx.Add(Avx.Xor(v, sign2), Avx.Permute(v, 0x4E));
        v = Avx.Add(Avx.Xor(v, sign4), Avx2.Permute2x128(v, v, 0x01));
        return v;
    }

    private static void HadamardBlock64ScalarCore(Span<float> block, bool prescale, float maxAbs, float finalScale)
    {
        if (prescale)
        {
            for (int i = 0; i < BlockSize; i++)
                block[i] /= maxAbs;
        }

        for (int h = 1; h < BlockSize; h <<= 1)
        {
            for (int i = 0; i < BlockSize; i += h << 1)
            {
                for (int j = i; j < i + h; j++)
                {
                    float a = block[j];
                    float b = block[j + h];
                    block[j] = a + b;
                    block[j + h] = a - b;
                }
            }
        }

        for (int i = 0; i < BlockSize; i++)
            block[i] *= finalScale;
    }

    /// <summary>Applies <see cref="HadamardBlock64"/> to every 64-element block of <paramref name="data"/>.</summary>
    public static void HadamardInPlace(Span<float> data)
    {
        ValidateLength(data.Length);
        for (int off = 0; off < data.Length; off += BlockSize)
            HadamardBlock64(data.Slice(off, BlockSize));
    }

    /// <summary>
    /// Copies <paramref name="query"/> to <paramref name="destination"/>, rotating it when <paramref name="rotate"/> is set,
    /// so it can be used with <see cref="DotRotated"/>.
    /// </summary>
    public static void PrepareQuery(ReadOnlySpan<float> query, Span<float> destination, bool rotate)
    {
        ValidateLength(query.Length);
        if (destination.Length < query.Length)
            throw new ArgumentException("Destination is shorter than query.", nameof(destination));
        query.CopyTo(destination);
        if (rotate) HadamardInPlace(destination.Slice(0, query.Length));
    }

    /// <summary>
    /// Quantizes <paramref name="source"/> (length multiple of 64) into packed codes plus one float scale per block.
    /// Non-finite inputs are quantized as zero.
    /// </summary>
    public static void Quantize(ReadOnlySpan<float> source, Span<byte> packed, Span<float> scales, int bits, bool rotate)
    {
        ValidateBits(bits);
        ValidateLength(source.Length);
        int blocks = source.Length / BlockSize;
        int bytesPerBlock = PackedBytesPerBlock(bits);
        if (packed.Length < checked(blocks * bytesPerBlock))
            throw new ArgumentException("Packed buffer too small.", nameof(packed));
        if (scales.Length < blocks)
            throw new ArgumentException("Scale buffer too small.", nameof(scales));

        int qmax = bits == 4 ? 7 : 3;
        int offset = bits == 4 ? 8 : 4;
        Span<float> tmp = stackalloc float[BlockSize];
        Span<int> codes = stackalloc int[BlockSize];

        for (int b = 0; b < blocks; b++)
        {
            ReadOnlySpan<float> src = source.Slice(b * BlockSize, BlockSize);
            float blockMax = 0f;
            for (int i = 0; i < BlockSize; i++)
            {
                float v = float.IsFinite(src[i]) ? src[i] : 0f;
                tmp[i] = v;
                float a = MathF.Abs(v);
                if (a > blockMax) blockMax = a;
            }

            // Pre-scale extreme finite blocks before Hadamard rotation so neither butterfly
            // sums nor rotated amplitudes overflow to ±Infinity (which would produce NaN codes).
            float preScale = (rotate && blockMax > 1e35f) ? blockMax : 1f;
            if (preScale != 1f)
            {
                for (int i = 0; i < BlockSize; i++)
                    tmp[i] /= preScale;
            }

            if (rotate) HadamardBlock64(tmp);

            float amax = 0f;
            for (int i = 0; i < BlockSize; i++)
            {
                float a = MathF.Abs(tmp[i]);
                if (a > amax) amax = a;
            }

            float scaleNorm = (float.IsFinite(amax) && amax > 0f) ? amax / qmax : 0f;
            // Ensure qmax * scale remains strictly finite so Dequantize never overflows to ±Infinity.
            float maxFiniteScale = MathF.BitDecrement(float.MaxValue / qmax);
            float scale = scaleNorm * preScale;
            if (!float.IsFinite(scale) || scale > maxFiniteScale)
                scale = maxFiniteScale;
            scales[b] = scale;
            float inv = scaleNorm > 0f ? 1f / scaleNorm : 0f;
            for (int i = 0; i < BlockSize; i++)
            {
                float r = MathF.Round(tmp[i] * inv, MidpointRounding.ToEven);
                int q = float.IsFinite(r) ? (int)Math.Clamp(r, -qmax, qmax) : 0;
                codes[i] = q + offset;
            }

            PackBlock(codes, packed.Slice(b * bytesPerBlock, bytesPerBlock), bits);
        }
    }

    /// <summary>
    /// Dequantizes into <paramref name="destination"/>. When <paramref name="rotated"/> is set the codes were produced with
    /// rotation and the inverse rotation is applied so the output lives in the original domain.
    /// </summary>
    public static void Dequantize(ReadOnlySpan<byte> packed, ReadOnlySpan<float> scales, Span<float> destination, int bits, bool rotated)
    {
        ValidateBits(bits);
        ValidateLength(destination.Length);
        int blocks = destination.Length / BlockSize;
        int bytesPerBlock = PackedBytesPerBlock(bits);
        if (packed.Length < checked(blocks * bytesPerBlock))
            throw new ArgumentException("Packed buffer too small.", nameof(packed));
        if (scales.Length < blocks)
            throw new ArgumentException("Scale buffer too small.", nameof(scales));

        int offset = bits == 4 ? 8 : 4;
        Span<int> codes = stackalloc int[BlockSize];
        for (int b = 0; b < blocks; b++)
        {
            UnpackBlock(packed.Slice(b * bytesPerBlock, bytesPerBlock), bits, codes);
            Span<float> dst = destination.Slice(b * BlockSize, BlockSize);
            float scale = scales[b];
            for (int i = 0; i < BlockSize; i++)
                dst[i] = (codes[i] - offset) * scale;
            if (rotated) HadamardBlock64(dst);
        }
    }

    /// <summary>
    /// Dot product between a (pre-rotated, see <see cref="PrepareQuery"/>) query and a quantized vector without materializing it.
    /// Uses portable <see cref="Vector256"/> / <see cref="Vector128"/> SIMD accumulation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float DotRotated(ReadOnlySpan<float> queryPrepared, ReadOnlySpan<byte> packed, ReadOnlySpan<float> scales, int bits)
    {
        ValidateBits(bits);
        ValidateLength(queryPrepared.Length);
        int blocks = queryPrepared.Length / BlockSize;
        int bytesPerBlock = PackedBytesPerBlock(bits);
        if (packed.Length < checked(blocks * bytesPerBlock))
            throw new ArgumentException("Packed buffer too small.", nameof(packed));
        if (scales.Length < blocks)
            throw new ArgumentException("Scale buffer too small.", nameof(scales));

        int offset = bits == 4 ? 8 : 4;
        Span<int> codes = stackalloc int[BlockSize];
        ref int rCodes = ref MemoryMarshal.GetReference(codes);
        float total = 0f;

        if (Vector256.IsHardwareAccelerated)
        {
            var vOffset = Vector256.Create(offset);
            for (int b = 0; b < blocks; b++)
            {
                UnpackBlock(packed.Slice(b * bytesPerBlock, bytesPerBlock), bits, codes);
                ref float rQ = ref MemoryMarshal.GetReference(queryPrepared.Slice(b * BlockSize, BlockSize));
                var vAcc = Vector256<float>.Zero;
                for (int i = 0; i < BlockSize; i += 8)
                {
                    var vCode = Vector256.ConvertToSingle(Vector256.Subtract(Vector256.LoadUnsafe(ref rCodes, (nuint)i), vOffset));
                    vAcc += Vector256.LoadUnsafe(ref rQ, (nuint)i) * vCode;
                }
                total += Vector256.Sum(vAcc) * scales[b];
            }
            return total;
        }

        if (Vector128.IsHardwareAccelerated)
        {
            var vOffset = Vector128.Create(offset);
            for (int b = 0; b < blocks; b++)
            {
                UnpackBlock(packed.Slice(b * bytesPerBlock, bytesPerBlock), bits, codes);
                ref float rQ = ref MemoryMarshal.GetReference(queryPrepared.Slice(b * BlockSize, BlockSize));
                var vAcc = Vector128<float>.Zero;
                for (int i = 0; i < BlockSize; i += 4)
                {
                    var vCode = Vector128.ConvertToSingle(Vector128.Subtract(Vector128.LoadUnsafe(ref rCodes, (nuint)i), vOffset));
                    vAcc += Vector128.LoadUnsafe(ref rQ, (nuint)i) * vCode;
                }
                total += Vector128.Sum(vAcc) * scales[b];
            }
            return total;
        }

        return DotRotatedScalar(queryPrepared, packed, scales, bits);
    }

    /// <summary>Scalar reference implementation for <see cref="DotRotated"/>.</summary>
    internal static float DotRotatedScalar(ReadOnlySpan<float> queryPrepared, ReadOnlySpan<byte> packed, ReadOnlySpan<float> scales, int bits)
    {
        ValidateBits(bits);
        ValidateLength(queryPrepared.Length);
        int blocks = queryPrepared.Length / BlockSize;
        int bytesPerBlock = PackedBytesPerBlock(bits);
        if (packed.Length < checked(blocks * bytesPerBlock))
            throw new ArgumentException("Packed buffer too small.", nameof(packed));
        if (scales.Length < blocks)
            throw new ArgumentException("Scale buffer too small.", nameof(scales));

        int offset = bits == 4 ? 8 : 4;
        Span<int> codes = stackalloc int[BlockSize];
        float total = 0f;
        for (int b = 0; b < blocks; b++)
        {
            UnpackBlock(packed.Slice(b * bytesPerBlock, bytesPerBlock), bits, codes);
            ReadOnlySpan<float> q = queryPrepared.Slice(b * BlockSize, BlockSize);
            float acc = 0f;
            for (int i = 0; i < BlockSize; i++)
                acc += q[i] * (codes[i] - offset);
            total += acc * scales[b];
        }
        return total;
    }

    /// <summary>
    /// Accumulates <c>weight * dequant_rotated(vector)</c> into <paramref name="accumulatorRotated"/> (still in the rotated domain).
    /// Uses portable <see cref="Vector256"/> / <see cref="Vector128"/> SIMD accumulation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void AccumulateRotated(ReadOnlySpan<byte> packed, ReadOnlySpan<float> scales, float weight, Span<float> accumulatorRotated, int bits)
    {
        ValidateBits(bits);
        ValidateLength(accumulatorRotated.Length);
        int blocks = accumulatorRotated.Length / BlockSize;
        int bytesPerBlock = PackedBytesPerBlock(bits);
        if (packed.Length < checked(blocks * bytesPerBlock))
            throw new ArgumentException("Packed buffer too small.", nameof(packed));
        if (scales.Length < blocks)
            throw new ArgumentException("Scale buffer too small.", nameof(scales));

        int offset = bits == 4 ? 8 : 4;
        Span<int> codes = stackalloc int[BlockSize];
        ref int rCodes = ref MemoryMarshal.GetReference(codes);

        if (Vector256.IsHardwareAccelerated)
        {
            var vOffset = Vector256.Create(offset);
            for (int b = 0; b < blocks; b++)
            {
                UnpackBlock(packed.Slice(b * bytesPerBlock, bytesPerBlock), bits, codes);
                var vWs = Vector256.Create(weight * scales[b]);
                ref float rAcc = ref MemoryMarshal.GetReference(accumulatorRotated.Slice(b * BlockSize, BlockSize));
                for (int i = 0; i < BlockSize; i += 8)
                {
                    var vCode = Vector256.ConvertToSingle(Vector256.Subtract(Vector256.LoadUnsafe(ref rCodes, (nuint)i), vOffset));
                    (Vector256.LoadUnsafe(ref rAcc, (nuint)i) + vWs * vCode).StoreUnsafe(ref rAcc, (nuint)i);
                }
            }
            return;
        }

        if (Vector128.IsHardwareAccelerated)
        {
            var vOffset = Vector128.Create(offset);
            for (int b = 0; b < blocks; b++)
            {
                UnpackBlock(packed.Slice(b * bytesPerBlock, bytesPerBlock), bits, codes);
                var vWs = Vector128.Create(weight * scales[b]);
                ref float rAcc = ref MemoryMarshal.GetReference(accumulatorRotated.Slice(b * BlockSize, BlockSize));
                for (int i = 0; i < BlockSize; i += 4)
                {
                    var vCode = Vector128.ConvertToSingle(Vector128.Subtract(Vector128.LoadUnsafe(ref rCodes, (nuint)i), vOffset));
                    (Vector128.LoadUnsafe(ref rAcc, (nuint)i) + vWs * vCode).StoreUnsafe(ref rAcc, (nuint)i);
                }
            }
            return;
        }

        AccumulateRotatedScalar(packed, scales, weight, accumulatorRotated, bits);
    }

    /// <summary>Scalar reference implementation for <see cref="AccumulateRotated"/>.</summary>
    internal static void AccumulateRotatedScalar(ReadOnlySpan<byte> packed, ReadOnlySpan<float> scales, float weight, Span<float> accumulatorRotated, int bits)
    {
        ValidateBits(bits);
        ValidateLength(accumulatorRotated.Length);
        int blocks = accumulatorRotated.Length / BlockSize;
        int bytesPerBlock = PackedBytesPerBlock(bits);
        if (packed.Length < checked(blocks * bytesPerBlock))
            throw new ArgumentException("Packed buffer too small.", nameof(packed));
        if (scales.Length < blocks)
            throw new ArgumentException("Scale buffer too small.", nameof(scales));

        int offset = bits == 4 ? 8 : 4;
        Span<int> codes = stackalloc int[BlockSize];
        for (int b = 0; b < blocks; b++)
        {
            UnpackBlock(packed.Slice(b * bytesPerBlock, bytesPerBlock), bits, codes);
            float ws = weight * scales[b];
            Span<float> acc = accumulatorRotated.Slice(b * BlockSize, BlockSize);
            for (int i = 0; i < BlockSize; i++)
                acc[i] += ws * (codes[i] - offset);
        }
    }

    /// <summary>Signal-to-noise ratio in dB between a reference and a reconstruction.</summary>
    public static double SnrDb(ReadOnlySpan<float> reference, ReadOnlySpan<float> reconstruction)
    {
        if (reference.Length != reconstruction.Length)
            throw new ArgumentException("Length mismatch.");
        double sig = 0, noise = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            double r = reference[i];
            double d = r - reconstruction[i];
            sig += r * r;
            noise += d * d;
        }
        if (noise <= 0) return double.PositiveInfinity;
        if (sig <= 0) return double.NegativeInfinity;
        return 10.0 * Math.Log10(sig / noise);
    }

    /// <summary>Cosine similarity between two vectors (0 when either is the zero vector).</summary>
    public static double CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException("Length mismatch.");
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return na > 0 && nb > 0 ? dot / Math.Sqrt(na * nb) : 0.0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackBlock(ReadOnlySpan<int> codes, Span<byte> dst, int bits)
    {
        if (bits == 4)
        {
            for (int i = 0; i < 32; i++)
                dst[i] = (byte)(codes[2 * i] | (codes[2 * i + 1] << 4));
            return;
        }

        // 3-bit: 8 codes -> 24 bits (3 bytes, little endian)
        for (int g = 0; g < 8; g++)
        {
            int bitsAcc = 0;
            for (int j = 0; j < 8; j++)
                bitsAcc |= (codes[g * 8 + j] & 0x7) << (3 * j);
            dst[g * 3 + 0] = (byte)(bitsAcc & 0xFF);
            dst[g * 3 + 1] = (byte)((bitsAcc >> 8) & 0xFF);
            dst[g * 3 + 2] = (byte)((bitsAcc >> 16) & 0xFF);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UnpackBlock(ReadOnlySpan<byte> src, int bits, Span<int> codes)
    {
        if (bits == 4)
        {
            for (int i = 0; i < 32; i++)
            {
                codes[2 * i] = src[i] & 0x0F;
                codes[2 * i + 1] = src[i] >> 4;
            }
            return;
        }

        for (int g = 0; g < 8; g++)
        {
            int bitsAcc = src[g * 3] | (src[g * 3 + 1] << 8) | (src[g * 3 + 2] << 16);
            for (int j = 0; j < 8; j++)
                codes[g * 8 + j] = (bitsAcc >> (3 * j)) & 0x7;
        }
    }

    private static void ValidateBits(int bits)
    {
        if (bits != 3 && bits != 4)
            throw new ArgumentOutOfRangeException(nameof(bits), bits, "TurboQuant supports 3-bit or 4-bit codes.");
    }

    private static void ValidateLength(int length)
    {
        if (length <= 0 || length % BlockSize != 0)
            throw new ArgumentException($"Length ({length}) must be a positive multiple of {BlockSize}.");
    }
}
