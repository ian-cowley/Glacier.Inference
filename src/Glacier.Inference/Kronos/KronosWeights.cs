namespace Glacier.Inference.Kronos;

using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Glacier.Inference.Format;

/// <summary>
/// Fast SIMD linear layer storing either FP32 rows or on-the-fly Q8_0 (block size 32) quantized rows.
/// </summary>
public sealed unsafe class KronosLinear
{
    public int OutFeatures { get; }
    public int InFeatures { get; }
    public bool IsQuantizedQ8 { get; }

    internal readonly float[]? WeightF32;
    internal readonly sbyte[]? WeightQ8;
    internal readonly float[]? WeightScales;
    internal readonly float[]? Bias;

    private KronosLinear(int outFeatures, int inFeatures, float[]? weightF32, sbyte[]? weightQ8, float[]? weightScales, float[]? bias)
    {
        OutFeatures = outFeatures;
        InFeatures = inFeatures;
        WeightF32 = weightF32;
        WeightQ8 = weightQ8;
        WeightScales = weightScales;
        Bias = bias;
        IsQuantizedQ8 = weightQ8 != null;
    }

    public static KronosLinear FromFp32(ReadOnlySpan<float> weight, int outFeatures, int inFeatures, ReadOnlySpan<float> bias = default, KronosQuantMode quant = KronosQuantMode.Fp32)
    {
        if (weight.Length != outFeatures * inFeatures)
            throw new ArgumentException($"Expected {outFeatures * inFeatures} weights, got {weight.Length}.", nameof(weight));
        float[]? b = bias.IsEmpty ? null : bias.ToArray();
        if (quant == KronosQuantMode.Q8_0 && (inFeatures & 31) == 0)
        {
            int blocksPerRow = inFeatures >> 5;
            var q = new sbyte[weight.Length];
            var sc = new float[outFeatures * blocksPerRow];
            for (int r = 0; r < outFeatures; r++)
            {
                int rowOff = r * inFeatures;
                int sOff = r * blocksPerRow;
                for (int blk = 0; blk < blocksPerRow; blk++)
                {
                    int off = rowOff + (blk << 5);
                    float amax = 0f;
                    for (int j = 0; j < 32; j++)
                    {
                        float v = MathF.Abs(weight[off + j]);
                        if (v > amax) amax = v;
                    }
                    float d = amax / 127.0f;
                    float invD = amax > 0f ? 127.0f / amax : 0f;
                    sc[sOff + blk] = d;
                    for (int j = 0; j < 32; j++)
                    {
                        int qv = (int)MathF.Round(weight[off + j] * invD);
                        q[off + j] = (sbyte)Math.Clamp(qv, -127, 127);
                    }
                }
            }
            return new KronosLinear(outFeatures, inFeatures, null, q, sc, b);
        }
        return new KronosLinear(outFeatures, inFeatures, weight.ToArray(), null, null, b);
    }

    /// <summary>
    /// Quantizes a batch of <paramref name="rows"/> FP32 input vectors (length <paramref name="inFeatures"/>) into Q8_0 for fast MatMul/MatVec.
    /// </summary>
    public static void QuantizeInputQ8(ReadOnlySpan<float> x, int inFeatures, int rows, Span<sbyte> dstQ, Span<float> dstScales)
    {
        int blocksPerRow = inFeatures >> 5;
        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * inFeatures;
            int sOff = r * blocksPerRow;
            for (int blk = 0; blk < blocksPerRow; blk++)
            {
                int off = rowOff + (blk << 5);
                float amax = 0f;
                for (int j = 0; j < 32; j++)
                {
                    float a = MathF.Abs(x[off + j]);
                    if (a > amax) amax = a;
                }
                float d = amax / 127.0f;
                float invD = amax > 0f ? 127.0f / amax : 0f;
                dstScales[sOff + blk] = d;
                for (int j = 0; j < 32; j++)
                {
                    int qv = (int)MathF.Round(x[off + j] * invD);
                    dstQ[off + j] = (sbyte)Math.Clamp(qv, -127, 127);
                }
            }
        }
    }

    public void ForwardVec(ReadOnlySpan<float> x, Span<float> y, Span<sbyte> scratchQ8 = default, Span<float> scratchScales = default)
    {
        int n = OutFeatures, k = InFeatures;
        if (IsQuantizedQ8)
        {
            int blkCount = k >> 5;
            sbyte[]? rentedQ = null;
            float[]? rentedS = null;
            Span<sbyte> xq = scratchQ8.Length >= k ? scratchQ8 : (rentedQ = new sbyte[k]);
            Span<float> xs = scratchScales.Length >= blkCount ? scratchScales : (rentedS = new float[blkCount]);
            QuantizeInputQ8(x, k, 1, xq, xs);

            fixed (sbyte* pw = WeightQ8, px = xq)
            fixed (float* pws = WeightScales, pxs = xs, pb = Bias, py = y)
            {
                for (int r = 0; r < n; r++)
                {
                    float sum = DotQ8Row(pw + r * k, pws + r * blkCount, px, pxs, blkCount);
                    if (pb != null) sum += pb[r];
                    py[r] = sum;
                }
            }
            return;
        }

        fixed (float* pw = WeightF32, px = x, pb = Bias, py = y)
        {
            for (int r = 0; r < n; r++)
            {
                float sum = DotF32(pw + r * k, px, k);
                if (pb != null) sum += pb[r];
                py[r] = sum;
            }
        }
    }

    public void ForwardBatch(ReadOnlySpan<float> x, int batchRows, Span<float> y)
    {
        if (batchRows == 1)
        {
            ForwardVec(x.Slice(0, InFeatures), y.Slice(0, OutFeatures));
            return;
        }

        int n = OutFeatures, k = InFeatures;
        if (IsQuantizedQ8)
        {
            int blkCount = k >> 5;
            var xq = new sbyte[batchRows * k];
            var xs = new float[batchRows * blkCount];
            QuantizeInputQ8(x, k, batchRows, xq, xs);
            fixed (sbyte* pw = WeightQ8, px = xq)
            fixed (float* pws = WeightScales, pxs = xs, pb = Bias, py = y)
            {
                for (int r = 0; r < n; r++)
                {
                    sbyte* wRow = pw + r * k;
                    float* wsRow = pws + r * blkCount;
                    float bVal = pb != null ? pb[r] : 0f;
                    for (int t = 0; t < batchRows; t++)
                    {
                        py[t * n + r] = bVal + DotQ8Row(wRow, wsRow, px + t * k, pxs + t * blkCount, blkCount);
                    }
                }
            }
            return;
        }

        fixed (float* pw = WeightF32, px = x, pb = Bias, py = y)
        {
            for (int r = 0; r < n; r++)
            {
                float* wRow = pw + r * k;
                float bVal = pb != null ? pb[r] : 0f;
                for (int t = 0; t < batchRows; t++)
                {
                    py[t * n + r] = bVal + DotF32(wRow, px + t * k, k);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotF32(float* a, float* b, int len)
    {
        int i = 0;
        float sum = 0f;
        if (Avx2.IsSupported && Fma.IsSupported && len >= 32)
        {
            Vector256<float> acc0 = Vector256<float>.Zero;
            Vector256<float> acc1 = Vector256<float>.Zero;
            Vector256<float> acc2 = Vector256<float>.Zero;
            Vector256<float> acc3 = Vector256<float>.Zero;
            for (; i + 32 <= len; i += 32)
            {
                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc0);
                acc1 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), acc1);
                acc2 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), acc2);
                acc3 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), acc3);
            }
            acc0 = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));
            sum += HSum256(acc0);
        }
        if (Avx.IsSupported && len - i >= 8)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            for (; i + 8 <= len; i += 8)
                acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
            sum += HSum256(acc);
        }
        for (; i < len; i++)
            sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotQ8Row(sbyte* w, float* ws, sbyte* x, float* xs, int blkCount)
    {
        float sum = 0f;
        if (Avx2.IsSupported)
        {
            Vector256<short> ones = Vector256.Create((short)1);
            for (int blk = 0; blk < blkCount; blk++)
            {
                int off = blk << 5;
                Vector256<sbyte> vw = Avx.LoadVector256(w + off);
                Vector256<sbyte> vx = Avx.LoadVector256(x + off);
                Vector256<byte> ax = Avx2.Abs(vx);
                Vector256<sbyte> sw = Avx2.Sign(vw, vx);
                Vector256<short> prod16 = Avx2.MultiplyAddAdjacent(ax, sw);
                Vector256<int> prod32 = Avx2.MultiplyAddAdjacent(prod16, ones);
                int isum = HSumInt32(prod32);
                sum += (ws[blk] * xs[blk]) * isum;
            }
            return sum;
        }
        for (int blk = 0; blk < blkCount; blk++)
        {
            int off = blk << 5;
            int isum = 0;
            for (int j = 0; j < 32; j++) isum += w[off + j] * x[off + j];
            sum += (ws[blk] * xs[blk]) * isum;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HSum256(Vector256<float> v)
    {
        Vector128<float> lo = v.GetLower();
        Vector128<float> hi = v.GetUpper();
        Vector128<float> s = Sse.Add(lo, hi);
        Vector128<float> shuf = Sse.MoveHighToLow(s, s);
        s = Sse.Add(s, shuf);
        shuf = Sse.Shuffle(s, s, 0x55);
        s = Sse.AddScalar(s, shuf);
        return s.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HSumInt32(Vector256<int> v)
    {
        Vector128<int> s = Sse2.Add(v.GetLower(), v.GetUpper());
        s = Sse2.Add(s, Sse2.Shuffle(s, 0x4E));
        s = Sse2.Add(s, Sse2.Shuffle(s, 0xB1));
        return s.ToScalar();
    }
}

internal static unsafe class KronosSafetensorsHelper
{
    public static float[] ReadF32(SafetensorsFile sf, string name)
    {
        if (!sf.Tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Missing tensor '{name}' in '{sf.FilePath}'.");
        int count = checked((int)info.ElementCount);
        var arr = new float[count];
        byte* ptr = sf.GetTensorPointer(name);
        if (info.Dtype == "F32")
        {
            fixed (float* dst = arr)
                Buffer.MemoryCopy(ptr, dst, (long)count * sizeof(float), (long)count * sizeof(float));
        }
        else if (info.Dtype == "F16")
        {
            ushort* src = (ushort*)ptr;
            for (int i = 0; i < count; i++) arr[i] = (float)BitConverter.UInt16BitsToHalf(src[i]);
        }
        else if (info.Dtype == "BF16")
        {
            ushort* src = (ushort*)ptr;
            for (int i = 0; i < count; i++) arr[i] = BitConverter.UInt32BitsToSingle((uint)src[i] << 16);
        }
        else
        {
            throw new NotSupportedException($"Unsupported Kronos tensor dtype '{info.Dtype}' for '{name}'.");
        }
        return arr;
    }

    public static KronosLinear LoadLinear(SafetensorsFile sf, string prefix, bool hasBias, KronosQuantMode quant)
    {
        if (!sf.Tensors.TryGetValue($"{prefix}.weight", out var wInfo) || wInfo.Shape.Length != 2)
            throw new InvalidDataException($"Expected 2D weight tensor '{prefix}.weight' in '{sf.FilePath}'.");
        int outF = checked((int)wInfo.Shape[0]);
        int inF = checked((int)wInfo.Shape[1]);
        float[] w = ReadF32(sf, $"{prefix}.weight");
        float[]? b = hasBias ? ReadF32(sf, $"{prefix}.bias") : null;
        return KronosLinear.FromFp32(w, outF, inF, b ?? ReadOnlySpan<float>.Empty, quant);
    }

    public static void RmsNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, Span<float> dst, float eps = 1e-5f)
    {
        double ss = 0.0;
        for (int i = 0; i < x.Length; i++) ss += (double)x[i] * x[i];
        float inv = 1.0f / MathF.Sqrt((float)(ss / x.Length) + eps);
        for (int i = 0; i < x.Length; i++) dst[i] = x[i] * inv * weight[i];
    }

    public static void ApplyNeoxRoPE(Span<float> vec, int nHeads, int headDim, int pos, ReadOnlySpan<float> invFreq)
    {
        int half = headDim >> 1;
        for (int h = 0; h < nHeads; h++)
        {
            int baseOff = h * headDim;
            for (int i = 0; i < half; i++)
            {
                float theta = pos * invFreq[i];
                float c = MathF.Cos(theta);
                float s = MathF.Sin(theta);
                float x1 = vec[baseOff + i];
                float x2 = vec[baseOff + i + half];
                vec[baseOff + i] = x1 * c - x2 * s;
                vec[baseOff + i + half] = x2 * c + x1 * s;
            }
        }
    }

    public static float[] ComputeInvFreq(int headDim, float baseFreq = 10000.0f)
    {
        int half = headDim >> 1;
        var inv = new float[half];
        for (int i = 0; i < half; i++)
            inv[i] = 1.0f / MathF.Pow(baseFreq, (2.0f * i) / headDim);
        return inv;
    }
}
