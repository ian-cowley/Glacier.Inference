namespace Glacier.Inference.Embedding;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;

/// <summary>
/// Image preprocessing for EmbeddingGemma 2 (matches the Hugging Face <c>Gemma4ImageProcessor</c>):
/// aspect-preserving "floor to a multiple of 48" target size under a soft-token budget, SIMD-accelerated
/// PIL-style bicubic resize, 1/255 rescale and 16x16 patchification in (py, px, channel) order.
/// </summary>
public static unsafe class Gemma4ImagePreprocessor
{
    public const int PatchSize = 16;
    public const int PoolKernel = 3;

    /// <summary>Soft-token budget for still images (HF default 280); video frames use 140.</summary>
    public const int DefaultMaxSoftTokens = 280;

    /// <summary>Target pixel size for an input image (multiples of 48 so the 3x3 pooling grid is exact).</summary>
    public static (int Height, int Width) TargetSize(int height, int width, int maxSoftTokens = DefaultMaxSoftTokens)
    {
        int maxPatches = maxSoftTokens * PoolKernel * PoolKernel;
        double factor = Math.Sqrt((double)maxPatches * PatchSize * PatchSize / ((double)height * width));
        int side = PoolKernel * PatchSize; // 48
        int th = (int)Math.Floor(factor * height / side) * side;
        int tw = (int)Math.Floor(factor * width / side) * side;
        int maxSide = maxPatches / (PoolKernel * PoolKernel) * side;
        if (th == 0 && tw == 0) { th = side; tw = side; }
        else if (th == 0) { th = side; tw = Math.Min((int)Math.Floor((double)width / height) * side, maxSide); if (tw == 0) tw = side; }
        else if (tw == 0) { tw = side; th = Math.Min((int)Math.Floor((double)height / width) * side, maxSide); if (th == 0) th = side; }
        return (th, tw);
    }

    /// <summary>
    /// Converts packed RGB8 (row-major, 3 bytes per pixel) into patches [P, 768] in [0,1] plus the patch grid.
    /// </summary>
    public static float[] Preprocess(ReadOnlySpan<byte> rgb, int width, int height, int maxSoftTokens,
        out int gridH, out int gridW)
    {
        if (rgb.Length != width * height * 3) throw new ArgumentException("rgb must contain width*height*3 bytes.", nameof(rgb));
        var (th, tw) = TargetSize(height, width, maxSoftTokens);
        byte[]? rentedPix = null;
        ReadOnlySpan<byte> pixSpan;
        if (th == height && tw == width)
        {
            pixSpan = rgb;
        }
        else
        {
            rentedPix = ResizeBicubic(rgb, width, height, tw, th);
            pixSpan = rentedPix;
        }

        gridH = th / PatchSize;
        gridW = tw / PatchSize;
        int gH = gridH;
        int gW = gridW;
        const int pd = PatchSize * PatchSize * 3; // 768
        const float inv255 = 1f / 255f;
        var patches = new float[(long)gH * gW * pd];

        fixed (byte* pPix = pixSpan)
        fixed (float* pPatches = patches)
        {
            nint pixPtr = (nint)pPix;
            nint outPtr = (nint)pPatches;
            int strideBytes = tw * 3;

            Parallel.For(0, gH, gy =>
            {
                byte* srcBase = (byte*)pixPtr + (nint)(gy * PatchSize) * strideBytes;
                float* dstBase = (float*)outPtr + (nint)(gy * gW) * pd;

                for (int gx = 0; gx < gW; gx++)
                {
                    byte* patchSrc = srcBase + (nint)(gx * PatchSize * 3);
                    float* patchDst = dstBase + (nint)gx * pd;

                    for (int py = 0; py < PatchSize; py++)
                    {
                        byte* sRow = patchSrc + (nint)py * strideBytes;
                        float* dRow = patchDst + py * (PatchSize * 3);
                        Convert48BytesToFloatScaled(sRow, dRow, inv255);
                    }
                }
            });
        }

        return patches;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Convert48BytesToFloatScaled(byte* src, float* dst, float scale)
    {
        // PatchSize * 3 = 48 bytes per patch row -> 3 x 16 (AVX-512) or 6 x 8 (AVX2) or 12 x 4 (Vec128)
        int i = 0;
        if (Vector512.IsHardwareAccelerated)
        {
            var vScale = Vector512.Create(scale);
            for (; i <= 48 - 16; i += 16)
            {
                var vBytes = Vector128.Load(src + i);
                var (u16Lo, u16Hi) = Vector128.Widen(vBytes);
                var vU16 = Vector256.Create(u16Lo, u16Hi);
                var (u32Lo, u32Hi) = Vector256.Widen(vU16);
                var vI32 = Vector512.Create(u32Lo, u32Hi).AsInt32();
                (Vector512.ConvertToSingle(vI32) * vScale).Store(dst + i);
            }
            return;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var vScale = Vector256.Create(scale);
            for (; i <= 48 - 8; i += 8)
            {
                var vU16 = Vector128.Create(
                    (ushort)src[i + 0], (ushort)src[i + 1], (ushort)src[i + 2], (ushort)src[i + 3],
                    (ushort)src[i + 4], (ushort)src[i + 5], (ushort)src[i + 6], (ushort)src[i + 7]);
                var (u32Lo, u32Hi) = Vector128.Widen(vU16);
                var vI32 = Vector256.Create(u32Lo, u32Hi).AsInt32();
                (Vector256.ConvertToSingle(vI32) * vScale).Store(dst + i);
            }
            return;
        }
        for (; i < 48; i++)
            dst[i] = src[i] * scale;
    }

    // ---------------------------------------------------------------- PIL-compatible bicubic (a = -0.5, antialiased)

    private static double Cubic(double x)
    {
        const double a = -0.5;
        x = Math.Abs(x);
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    }

    private static (int[] starts, int[] counts, int[] offsets, double[] weights) BuildFlatCoefficients(int inSize, int outSize)
    {
        double scale = (double)inSize / outSize;
        double filterScale = Math.Max(scale, 1.0);
        double support = 2.0 * filterScale;
        var starts = new int[outSize];
        var counts = new int[outSize];
        var offsets = new int[outSize];

        int totalWeights = 0;
        for (int i = 0; i < outSize; i++)
        {
            double center = (i + 0.5) * scale;
            int xmin = Math.Max(0, (int)(center - support + 0.5));
            int xmax = Math.Min(inSize, (int)(center + support + 0.5));
            int n = xmax - xmin;
            starts[i] = xmin;
            counts[i] = n;
            offsets[i] = totalWeights;
            totalWeights += n;
        }

        var weights = new double[totalWeights];
        for (int i = 0; i < outSize; i++)
        {
            double center = (i + 0.5) * scale;
            int xmin = starts[i];
            int n = counts[i];
            int off = offsets[i];
            double sum = 0.0;
            for (int j = 0; j < n; j++)
            {
                double w = Cubic((j + xmin - center + 0.5) / filterScale);
                weights[off + j] = w;
                sum += w;
            }
            if (sum != 0.0)
            {
                double invSum = 1.0 / sum;
                for (int j = 0; j < n; j++) weights[off + j] *= invSum;
            }
        }
        return (starts, counts, offsets, weights);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte Clip(double v) => (byte)Math.Clamp((int)Math.Round(v, MidpointRounding.AwayFromZero), 0, 255);

    /// <summary>
    /// Separable PIL-compatible bicubic resize: horizontal pass then contiguous SIMD vertical pass,
    /// each rounded to uint8 in IEEE-754 double precision for exact Pillow parity.
    /// </summary>
    public static byte[] ResizeBicubic(ReadOnlySpan<byte> src, int sw, int sh, int dw, int dh)
    {
        var (hx0, hxn, hOff, hWeights) = BuildFlatCoefficients(sw, dw);
        var (vy0, vyn, vOff, vWeights) = BuildFlatCoefficients(sh, dh);

        int tmpBytes = checked(sh * dw * 3);
        byte[] tmp = ArrayPool<byte>.Shared.Rent(tmpBytes);
        var dst = new byte[checked(dh * dw * 3)];

        try
        {
            fixed (byte* pSrc = src)
            fixed (byte* pTmp = tmp)
            fixed (byte* pDst = dst)
            fixed (double* pHw = hWeights)
            fixed (double* pVw = vWeights)
            {
                nint srcPtr = (nint)pSrc;
                nint tmpPtr = (nint)pTmp;
                nint dstPtr = (nint)pDst;
                nint hwPtr = (nint)pHw;
                nint vwPtr = (nint)pVw;
                int srcRowStride = sw * 3;
                int dstRowStride = dw * 3;

                // Horizontal pass: process R, G, B together per tap using direct pointer access
                Parallel.For(0, sh, y =>
                {
                    byte* sRow = (byte*)srcPtr + (nint)y * srcRowStride;
                    byte* tRow = (byte*)tmpPtr + (nint)y * dstRowStride;
                    double* hw = (double*)hwPtr;

                    for (int x = 0; x < dw; x++)
                    {
                        int s = hx0[x];
                        int n = hxn[x];
                        double* w = hw + hOff[x];
                        byte* sp = sRow + s * 3;

                        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
                        for (int j = 0; j < n; j++)
                        {
                            double wj = w[j];
                            int o = j * 3;
                            acc0 += wj * sp[o];
                            acc1 += wj * sp[o + 1];
                            acc2 += wj * sp[o + 2];
                        }

                        int d = x * 3;
                        tRow[d] = Clip(acc0);
                        tRow[d + 1] = Clip(acc1);
                        tRow[d + 2] = Clip(acc2);
                    }
                });

                // Vertical pass: contiguous row-major Vector512<double> / Vector256<double> / Vector128<double> FMA
                Parallel.For(
                    0,
                    dh,
                    () => ArrayPool<double>.Shared.Rent(dstRowStride),
                    (y, _, rowAcc) =>
                    {
                        int s = vy0[y];
                        int n = vyn[y];
                        double* w = (double*)vwPtr + vOff[y];
                        byte* tBase = (byte*)tmpPtr;
                        byte* dRow = (byte*)dstPtr + (nint)y * dstRowStride;

                        fixed (double* pAcc = rowAcc)
                        {
                            new Span<double>(pAcc, dstRowStride).Clear();

                            for (int j = 0; j < n; j++)
                            {
                                double wj = w[j];
                                byte* tRow = tBase + (nint)(s + j) * dstRowStride;
                                AccumulateWeightedByteRowDoubleSimd(pAcc, tRow, wj, dstRowStride);
                            }

                            for (int k = 0; k < dstRowStride; k++)
                                dRow[k] = Clip(pAcc[k]);
                        }
                        return rowAcc;
                    },
                    rowAcc => ArrayPool<double>.Shared.Return(rowAcc));
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(tmp);
        }

        return dst;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateWeightedByteRowDoubleSimd(double* acc, byte* src, double weight, int count)
    {
        int k = 0;
        if (Vector512.IsHardwareAccelerated && count >= 8)
        {
            var vw = Vector512.Create(weight);
            for (; k <= count - 8; k += 8)
            {
                var v = Vector512.Create(
                    (double)src[k + 0], (double)src[k + 1], (double)src[k + 2], (double)src[k + 3],
                    (double)src[k + 4], (double)src[k + 5], (double)src[k + 6], (double)src[k + 7]);
                Vector512.FusedMultiplyAdd(v, vw, Vector512.Load(acc + k)).Store(acc + k);
            }
        }
        if (Vector256.IsHardwareAccelerated && k <= count - 4)
        {
            var vw = Vector256.Create(weight);
            for (; k <= count - 4; k += 4)
            {
                var v = Vector256.Create(
                    (double)src[k + 0], (double)src[k + 1], (double)src[k + 2], (double)src[k + 3]);
                Vector256.FusedMultiplyAdd(v, vw, Vector256.Load(acc + k)).Store(acc + k);
            }
        }
        if (Vector128.IsHardwareAccelerated && k <= count - 2)
        {
            var vw = Vector128.Create(weight);
            for (; k <= count - 2; k += 2)
            {
                var v = Vector128.Create((double)src[k], (double)src[k + 1]);
                Vector128.FusedMultiplyAdd(v, vw, Vector128.Load(acc + k)).Store(acc + k);
            }
        }
        for (; k < count; k++)
            acc[k] += weight * src[k];
    }
}

/// <summary>
/// Gemma 4 vision encoder + multimodal embedder as used by EmbeddingGemma 2 (weights from the <c>mmproj</c> GGUF).
/// 16 pre/post-norm transformer layers over 16x16 patches with learned x/y position tables and axial 2-D RoPE,
/// 3x3 average pooling, then <c>RMSNorm → Linear(768→512)</c> producing soft tokens for the text tower.
/// Accelerated with cache-blocked <see cref="QuantKernels.SgemmNT"/> patch/attention GEMMs,
/// precomputed axial 2-D RoPE tables, pooled activation buffers, and portable Vector512/256/128 SIMD.
/// </summary>
internal sealed unsafe class Gemma4VisionTower : IDisposable
{
    private const int Hidden = 768, Heads = 12, HeadDim = 64, Ffn = 3072, OutDim = 512, PosTable = 10240;
    private const float Eps = 1e-6f;

    private sealed class Block
    {
        public required Gemma2Linear Q, K, V, O, Gate, Up, Down;
        public required float[] Ln1, QNorm, KNorm, PostAttn, Ln2, PostFfn;
    }

    private readonly GgufFile _gguf;
    private readonly int _layers;
    private readonly float[] _patchW;       // [768 out][768 in] in (py, px, c) order
    private readonly float* _posX, _posY;   // [10240, 768] each (inside the mapped GGUF)
    private readonly Block[] _blocks;
    private readonly Gemma2Linear _proj;
    private readonly float[] _invFreq = new float[16];
    private readonly object _gate = new();

    public static bool IsVisionMmproj(GgufFile g) => g.Tensors.ContainsKey("v.patch_embd.weight") && g.Tensors.ContainsKey("mm.input_projection.weight");

    public Gemma4VisionTower(GgufFile mmproj)
    {
        _gguf = mmproj;
        uint rawLayers = mmproj.GetMetadataUInt32("clip.vision.block_count", 16);
        if (rawLayers == 0 || rawLayers > 256)
            throw new InvalidDataException($"Invalid clip.vision.block_count ({rawLayers}): expected 1..256.");
        _layers = (int)rawLayers;

        // ggml dims [16,16,3,768] = (px fastest, py, c, out); HF flat order is (py, px, c).
        var pe = Gemma2Tensors.Require(mmproj, "v.patch_embd.weight");
        if ((uint)pe.Type != Gemma2Tensors.F32) throw new NotSupportedException("Vision patch embedding must be F32.");
        if (pe.ElementCount < (ulong)Hidden * (ulong)Hidden)
            throw new InvalidDataException($"Vision patch embedding too small ({pe.ElementCount} < {Hidden * Hidden}).");
        float* raw = (float*)mmproj.GetTensorPointer(pe);
        _patchW = new float[Hidden * Hidden];
        for (int o = 0; o < Hidden; o++)
            for (int c = 0; c < 3; c++)
                for (int py = 0; py < 16; py++)
                    for (int px = 0; px < 16; px++)
                        _patchW[o * Hidden + (py * 16 + px) * 3 + c] = raw[(((long)o * 3 + c) * 16 + py) * 16 + px];

        var pt = Gemma2Tensors.Require(mmproj, "v.position_embd.weight");
        if ((uint)pt.Type != Gemma2Tensors.F32) throw new NotSupportedException("Vision position table must be F32.");
        ulong requiredPosElems = checked(2UL * (ulong)PosTable * (ulong)Hidden);
        if (pt.ElementCount < requiredPosElems)
            throw new InvalidDataException($"Vision position table too small ({pt.ElementCount} < {requiredPosElems}).");
        _posX = (float*)mmproj.GetTensorPointer(pt);
        _posY = _posX + (long)PosTable * Hidden;

        _blocks = new Block[_layers];
        for (int i = 0; i < _layers; i++)
        {
            string p = $"v.blk.{i}.";
            _blocks[i] = new Block
            {
                Q = Gemma2Linear.Load(mmproj, p + "attn_q.weight", Hidden, Hidden),
                K = Gemma2Linear.Load(mmproj, p + "attn_k.weight", Hidden, Hidden),
                V = Gemma2Linear.Load(mmproj, p + "attn_v.weight", Hidden, Hidden),
                O = Gemma2Linear.Load(mmproj, p + "attn_out.weight", Hidden, Hidden),
                Gate = Gemma2Linear.Load(mmproj, p + "ffn_gate.weight", Hidden, Ffn),
                Up = Gemma2Linear.Load(mmproj, p + "ffn_up.weight", Hidden, Ffn),
                Down = Gemma2Linear.Load(mmproj, p + "ffn_down.weight", Ffn, Hidden),
                Ln1 = Gemma2Tensors.LoadVector(mmproj, p + "ln1.weight", Hidden),
                QNorm = Gemma2Tensors.LoadVector(mmproj, p + "attn_q_norm.weight", HeadDim),
                KNorm = Gemma2Tensors.LoadVector(mmproj, p + "attn_k_norm.weight", HeadDim),
                PostAttn = Gemma2Tensors.LoadVector(mmproj, p + "attn_post_norm.weight", Hidden),
                Ln2 = Gemma2Tensors.LoadVector(mmproj, p + "ln2.weight", Hidden),
                PostFfn = Gemma2Tensors.LoadVector(mmproj, p + "ffn_post_norm.weight", Hidden),
            };
        }
        _proj = Gemma2Linear.Load(mmproj, "mm.input_projection.weight", Hidden, OutDim);
        for (int i = 0; i < 16; i++) _invFreq[i] = (float)Math.Pow(100.0, -i / 16.0);
    }

    /// <summary>Checkpoints for validation (null unless requested).</summary>
    public sealed class Trace
    {
        public float[]? PatchEmbed, Layer0, EncoderOut, TowerOut;
    }

    /// <summary>patches [P, 768] in [0,1] on a gridH x gridW patch grid (both multiples of 3) → soft tokens [P/9, 512].</summary>
    public float[] Encode(float[] patches, int gridH, int gridW, Trace? trace = null)
    {
        if (gridH % 3 != 0 || gridW % 3 != 0) throw new ArgumentException("Patch grid must be a multiple of 3 in both directions.");
        int P = gridH * gridW;
        if (patches.Length != (long)P * Hidden) throw new ArgumentException("patches length does not match grid.");
        if (gridH > PosTable || gridW > PosTable) throw new ArgumentException("Image too large for the position table.");

        lock (_gate)
        {
            int hiddenElems = checked(P * Hidden);
            int ffnElems = checked(P * Ffn);

            // Precompute axial 2-D RoPE cos/sin tables ONCE for the entire grid (eliminates ~31M trig calls/image)
            var cosX = new float[gridW * 16];
            var sinX = new float[gridW * 16];
            for (int col = 0; col < gridW; col++)
            {
                int off = col * 16;
                for (int j = 0; j < 16; j++)
                {
                    float ang = col * _invFreq[j];
                    cosX[off + j] = MathF.Cos(ang);
                    sinX[off + j] = MathF.Sin(ang);
                }
            }

            var cosY = new float[gridH * 16];
            var sinY = new float[gridH * 16];
            for (int row = 0; row < gridH; row++)
            {
                int off = row * 16;
                for (int j = 0; j < 16; j++)
                {
                    float ang = row * _invFreq[j];
                    cosY[off + j] = MathF.Cos(ang);
                    sinY[off + j] = MathF.Sin(ang);
                }
            }

            var pool = ArrayPool<float>.Shared;
            float[] h = pool.Rent(hiddenElems);
            float[] x = pool.Rent(hiddenElems);
            float[] normed = pool.Rent(hiddenElems);
            float[] tmp = pool.Rent(hiddenElems);
            float[] q = pool.Rent(hiddenElems);
            float[] k = pool.Rent(hiddenElems);
            float[] v = pool.Rent(hiddenElems);
            float[] att = pool.Rent(hiddenElems);
            float[] gate = pool.Rent(ffnElems);
            float[] up = pool.Rent(ffnElems);

            // Pooled attention buffers: Q/K/V packed head-major [Heads, P, 64] & V^T [Heads, 64, P]
            float[] qHeadMajor = pool.Rent(hiddenElems);
            float[] kHeadMajor = pool.Rent(hiddenElems);
            float[] vTransposed = pool.Rent(hiddenElems);
            float[] oHeadMajor = pool.Rent(hiddenElems);
            int scoreTileQ = Math.Min(256, P);
            float[] scoreTile = pool.Rent(checked(scoreTileQ * P));

            try
            {
                // 1. Scale patches [0, 1] -> [-1, 1] via SIMD, then single cache-blocked AVX-512 SgemmNT
                RescaleUnitToSignedSimd(patches, x, hiddenElems);
                fixed (float* px = x, ph = h, pw = _patchW)
                {
                    QuantKernels.SgemmNT(px, pw, ph, P, Hidden, Hidden, bias: null, accumulate: false);

                    nint iph = (nint)ph;
                    nint iposX = (nint)_posX;
                    nint iposY = (nint)_posY;
                    Parallel.For(0, P, t =>
                    {
                        float* hi = (float*)iph + (nint)t * Hidden;
                        int col = t % gridW, row = t / gridW;
                        float* ax = (float*)iposX + (nint)col * Hidden;
                        float* ay = (float*)iposY + (nint)row * Hidden;
                        AddTwoVectorsInPlaceSimd(hi, ax, ay, Hidden);
                    });
                }

                if (trace != null) trace.PatchEmbed = h.AsSpan(0, hiddenElems).ToArray();

                fixed (float* pCosX = cosX, pSinX = sinX, pCosY = cosY, pSinY = sinY)
                {
                    nint cosXPtr = (nint)pCosX, sinXPtr = (nint)pSinX;
                    nint cosYPtr = (nint)pCosY, sinYPtr = (nint)pSinY;

                    for (int l = 0; l < _layers; l++)
                    {
                        var b = _blocks[l];
                        RmsRows(h, b.Ln1, normed, P, Hidden);
                        fixed (float* pn = normed, pq = q, pk = k, pv = v)
                        {
                            b.Q.MatMul(pn, P, pq);
                            b.K.MatMul(pn, P, pk);
                            b.V.MatMul(pn, P, pv);

                            nint qPtr = (nint)pq, kPtr = (nint)pk, vPtr = (nint)pv;
                            fixed (float* pQNorm = b.QNorm, pKNorm = b.KNorm)
                            {
                                nint qNormPtr = (nint)pQNorm, kNormPtr = (nint)pKNorm;
                                Parallel.For(0, P, t =>
                                {
                                    int col = t % gridW, row = t / gridW;
                                    float* cx = (float*)cosXPtr + col * 16;
                                    float* sx = (float*)sinXPtr + col * 16;
                                    float* cy = (float*)cosYPtr + row * 16;
                                    float* sy = (float*)sinYPtr + row * 16;
                                    float* qRow = (float*)qPtr + (nint)t * Hidden;
                                    float* kRow = (float*)kPtr + (nint)t * Hidden;
                                    float* vRow = (float*)vPtr + (nint)t * Hidden;
                                    float* qn = (float*)qNormPtr;
                                    float* kn = (float*)kNormPtr;

                                    for (int hd = 0; hd < Heads; hd++)
                                    {
                                        int hOff = hd * HeadDim;
                                        RmsHead64Simd(qRow + hOff, qn);
                                        Rope2DHead64Simd(qRow + hOff, cx, sx, cy, sy);
                                        RmsHead64Simd(kRow + hOff, kn);
                                        Rope2DHead64Simd(kRow + hOff, cx, sx, cy, sy);
                                        RmsHead64Simd(vRow + hOff, null);
                                    }
                                });
                            }
                        }

                        AttentionSgemm(q, k, v, att, P, qHeadMajor, kHeadMajor, vTransposed, oHeadMajor, scoreTile, scoreTileQ);

                        fixed (float* pa = att, pt = tmp) b.O.MatMul(pa, P, pt);
                        RmsRows(tmp, b.PostAttn, tmp, P, Hidden);
                        AddIntoSimd(h, tmp, hiddenElems);

                        RmsRows(h, b.Ln2, normed, P, Hidden);
                        fixed (float* pn = normed, pg = gate, pu = up)
                        {
                            b.Gate.MatMul(pn, P, pg);
                            b.Up.MatMul(pn, P, pu);
                        }

                        Parallel.For(0, (ffnElems + 65535) / 65536, blk =>
                        {
                            int s = blk * 65536, e = Math.Min(ffnElems, s + 65536);
                            for (int i = s; i < e; i++)
                                gate[i] = Gemma2CpuBackend.GeluTanh(gate[i]) * up[i];
                        });

                        fixed (float* pg = gate, pt = tmp) b.Down.MatMul(pg, P, pt);
                        RmsRows(tmp, b.PostFfn, tmp, P, Hidden);
                        AddIntoSimd(h, tmp, hiddenElems);

                        if (l == 0 && trace != null) trace.Layer0 = h.AsSpan(0, hiddenElems).ToArray();
                    }
                }

                if (trace != null) trace.EncoderOut = h.AsSpan(0, hiddenElems).ToArray();

                // 3x3 average pooling (row-major over the pooled grid), then * sqrt(hidden).
                int ph2 = gridH / 3, pw2 = gridW / 3, N = ph2 * pw2;
                var pooled = new float[(long)N * Hidden];
                float sc = MathF.Sqrt(Hidden) / 9f;

                fixed (float* pH = h, pPooled = pooled)
                {
                    nint hPtr = (nint)pH, pooledPtr = (nint)pPooled;
                    Parallel.For(0, ph2, oy =>
                    {
                        float* srcH = (float*)hPtr;
                        float* dstP = (float*)pooledPtr;
                        for (int ox = 0; ox < pw2; ox++)
                        {
                            float* dst = dstP + (nint)(oy * pw2 + ox) * Hidden;
                            for (int dy = 0; dy < 3; dy++)
                            {
                                for (int dx = 0; dx < 3; dx++)
                                {
                                    float* src = srcH + (nint)((oy * 3 + dy) * gridW + ox * 3 + dx) * Hidden;
                                    AddRowInPlaceSimd(dst, src, Hidden);
                                }
                            }
                            ScaleRowInPlaceSimd(dst, sc, Hidden);
                        }
                    });
                }

                if (trace != null) trace.TowerOut = (float[])pooled.Clone();

                // Embedder: RMSNorm (no weight) -> Linear 768 -> 512
                RmsRows(pooled, null, pooled, N, Hidden);
                var soft = new float[(long)N * OutDim];
                fixed (float* pp = pooled, ps = soft) _proj.MatMul(pp, N, ps);
                return soft;
            }
            finally
            {
                pool.Return(h);
                pool.Return(x);
                pool.Return(normed);
                pool.Return(tmp);
                pool.Return(q);
                pool.Return(k);
                pool.Return(v);
                pool.Return(att);
                pool.Return(gate);
                pool.Return(up);
                pool.Return(qHeadMajor);
                pool.Return(kHeadMajor);
                pool.Return(vTransposed);
                pool.Return(oHeadMajor);
                pool.Return(scoreTile);
            }
        }
    }

    // ------------------------------------------------------------------ SIMD & SgemmNT kernels

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RescaleUnitToSignedSimd(float[] src, float[] dst, int count)
    {
        fixed (float* pSrc = src, pDst = dst)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && count >= 16)
            {
                var vTwo = Vector512.Create(2f);
                var vNegOne = Vector512.Create(-1f);
                for (; i <= count - 16; i += 16)
                    Vector512.FusedMultiplyAdd(Vector512.Load(pSrc + i), vTwo, vNegOne).Store(pDst + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= count - 8)
            {
                var vTwo = Vector256.Create(2f);
                var vNegOne = Vector256.Create(-1f);
                for (; i <= count - 8; i += 8)
                    Vector256.FusedMultiplyAdd(Vector256.Load(pSrc + i), vTwo, vNegOne).Store(pDst + i);
            }
            if (Vector128.IsHardwareAccelerated && i <= count - 4)
            {
                var vTwo = Vector128.Create(2f);
                var vNegOne = Vector128.Create(-1f);
                for (; i <= count - 4; i += 4)
                    Vector128.FusedMultiplyAdd(Vector128.Load(pSrc + i), vTwo, vNegOne).Store(pDst + i);
            }
            for (; i < count; i++) pDst[i] = 2f * pSrc[i] - 1f;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddTwoVectorsInPlaceSimd(float* dst, float* a, float* b, int len)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            for (; i <= len - 16; i += 16)
                (Vector512.Load(dst + i) + Vector512.Load(a + i) + Vector512.Load(b + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            for (; i <= len - 8; i += 8)
                (Vector256.Load(dst + i) + Vector256.Load(a + i) + Vector256.Load(b + i)).Store(dst + i);
        }
        if (Vector128.IsHardwareAccelerated && i <= len - 4)
        {
            for (; i <= len - 4; i += 4)
                (Vector128.Load(dst + i) + Vector128.Load(a + i) + Vector128.Load(b + i)).Store(dst + i);
        }
        for (; i < len; i++) dst[i] += a[i] + b[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddRowInPlaceSimd(float* dst, float* src, int len)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            for (; i <= len - 16; i += 16)
                (Vector512.Load(dst + i) + Vector512.Load(src + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            for (; i <= len - 8; i += 8)
                (Vector256.Load(dst + i) + Vector256.Load(src + i)).Store(dst + i);
        }
        if (Vector128.IsHardwareAccelerated && i <= len - 4)
        {
            for (; i <= len - 4; i += 4)
                (Vector128.Load(dst + i) + Vector128.Load(src + i)).Store(dst + i);
        }
        for (; i < len; i++) dst[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleRowInPlaceSimd(float* dst, float scale, int len)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vs = Vector512.Create(scale);
            for (; i <= len - 16; i += 16)
                (Vector512.Load(dst + i) * vs).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vs = Vector256.Create(scale);
            for (; i <= len - 8; i += 8)
                (Vector256.Load(dst + i) * vs).Store(dst + i);
        }
        if (Vector128.IsHardwareAccelerated && i <= len - 4)
        {
            var vs = Vector128.Create(scale);
            for (; i <= len - 4; i += 4)
                (Vector128.Load(dst + i) * vs).Store(dst + i);
        }
        for (; i < len; i++) dst[i] *= scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RmsRows(float[] src, float[]? w, float[] dst, int rows, int len)
    {
        fixed (float* pSrc = src, pDst = dst, pW = w)
        {
            nint srcPtr = (nint)pSrc, dstPtr = (nint)pDst, wPtr = (nint)pW;
            Parallel.For(0, rows, r =>
            {
                float* sRow = (float*)srcPtr + (nint)r * len;
                float* dRow = (float*)dstPtr + (nint)r * len;
                float* weight = (float*)wPtr;

                double ss = SumSquaresDoubleSimd(sRow, len);
                float scale = (float)(1.0 / Math.Sqrt(ss / len + Eps));
                ScaleWeightedSimd(sRow, dRow, weight, scale, len);
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SumSquaresDoubleSimd(float* x, int len)
    {
        double acc = 0.0;
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vLo = Vector512<double>.Zero;
            var vHi = Vector512<double>.Zero;
            for (; i <= len - 16; i += 16)
            {
                var vx = Vector512.Load(x + i);
                var (lo, hi) = Vector512.Widen(vx);
                vLo = Vector512.FusedMultiplyAdd(lo, lo, vLo);
                vHi = Vector512.FusedMultiplyAdd(hi, hi, vHi);
            }
            acc += Vector512.Sum(vLo + vHi);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vLo = Vector256<double>.Zero;
            var vHi = Vector256<double>.Zero;
            for (; i <= len - 8; i += 8)
            {
                var vx = Vector256.Load(x + i);
                var (lo, hi) = Vector256.Widen(vx);
                vLo = Vector256.FusedMultiplyAdd(lo, lo, vLo);
                vHi = Vector256.FusedMultiplyAdd(hi, hi, vHi);
            }
            acc += Vector256.Sum(vLo + vHi);
        }
        if (Vector128.IsHardwareAccelerated && i <= len - 4)
        {
            var vLo = Vector128<double>.Zero;
            var vHi = Vector128<double>.Zero;
            for (; i <= len - 4; i += 4)
            {
                var vx = Vector128.Load(x + i);
                var (lo, hi) = Vector128.Widen(vx);
                vLo = Vector128.FusedMultiplyAdd(lo, lo, vLo);
                vHi = Vector128.FusedMultiplyAdd(hi, hi, vHi);
            }
            acc += Vector128.Sum(vLo + vHi);
        }
        for (; i < len; i++) acc += (double)x[i] * x[i];
        return acc;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleWeightedSimd(float* src, float* dst, float* w, float scale, int len)
    {
        int i = 0;
        if (w == null)
        {
            if (Vector512.IsHardwareAccelerated && len >= 16)
            {
                var vs = Vector512.Create(scale);
                for (; i <= len - 16; i += 16)
                    (Vector512.Load(src + i) * vs).Store(dst + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= len - 8)
            {
                var vs = Vector256.Create(scale);
                for (; i <= len - 8; i += 8)
                    (Vector256.Load(src + i) * vs).Store(dst + i);
            }
            if (Vector128.IsHardwareAccelerated && i <= len - 4)
            {
                var vs = Vector128.Create(scale);
                for (; i <= len - 4; i += 4)
                    (Vector128.Load(src + i) * vs).Store(dst + i);
            }
            for (; i < len; i++) dst[i] = src[i] * scale;
        }
        else
        {
            if (Vector512.IsHardwareAccelerated && len >= 16)
            {
                var vs = Vector512.Create(scale);
                for (; i <= len - 16; i += 16)
                    (Vector512.Load(src + i) * vs * Vector512.Load(w + i)).Store(dst + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= len - 8)
            {
                var vs = Vector256.Create(scale);
                for (; i <= len - 8; i += 8)
                    (Vector256.Load(src + i) * vs * Vector256.Load(w + i)).Store(dst + i);
            }
            if (Vector128.IsHardwareAccelerated && i <= len - 4)
            {
                var vs = Vector128.Create(scale);
                for (; i <= len - 4; i += 4)
                    (Vector128.Load(src + i) * vs * Vector128.Load(w + i)).Store(dst + i);
            }
            for (; i < len; i++) dst[i] = src[i] * scale * w[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RmsHead64Simd(float* head, float* w)
    {
        double ss = SumSquaresDoubleSimd(head, HeadDim);
        float s = (float)(1.0 / Math.Sqrt(ss / HeadDim + Eps));
        ScaleWeightedSimd(head, head, w, s, HeadDim);
    }

    /// <summary>Axial 2-D RoPE using precomputed cos/sin tables: dims 0..31 rotate with x, dims 32..63 with y.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Rope2DHead64Simd(float* head, float* cosX, float* sinX, float* cosY, float* sinY)
    {
        ApplyHalfRope16Simd(head, cosX, sinX);
        ApplyHalfRope16Simd(head + 32, cosY, sinY);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyHalfRope16Simd(float* halfHead, float* cos16, float* sin16)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var u = Vector512.Load(halfHead);
            var w = Vector512.Load(halfHead + 16);
            var c = Vector512.Load(cos16);
            var s = Vector512.Load(sin16);
            (u * c - w * s).Store(halfHead);
            Vector512.FusedMultiplyAdd(w, c, u * s).Store(halfHead + 16);
            return;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            for (int j = 0; j < 16; j += 8)
            {
                var u = Vector256.Load(halfHead + j);
                var w = Vector256.Load(halfHead + 16 + j);
                var c = Vector256.Load(cos16 + j);
                var s = Vector256.Load(sin16 + j);
                (u * c - w * s).Store(halfHead + j);
                Vector256.FusedMultiplyAdd(w, c, u * s).Store(halfHead + 16 + j);
            }
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            for (int j = 0; j < 16; j += 4)
            {
                var u = Vector128.Load(halfHead + j);
                var w = Vector128.Load(halfHead + 16 + j);
                var c = Vector128.Load(cos16 + j);
                var s = Vector128.Load(sin16 + j);
                (u * c - w * s).Store(halfHead + j);
                Vector128.FusedMultiplyAdd(w, c, u * s).Store(halfHead + 16 + j);
            }
            return;
        }
        for (int j = 0; j < 16; j++)
        {
            float c = cos16[j], s = sin16[j];
            float u = halfHead[j], w = halfHead[j + 16];
            halfHead[j] = u * c - w * s;
            halfHead[j + 16] = w * c + u * s;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddIntoSimd(float[] dst, float[] src, int count)
    {
        fixed (float* pDst = dst, pSrc = src)
        {
            nint dPtr = (nint)pDst, sPtr = (nint)pSrc;
            int chunks = (count + 65535) / 65536;
            Parallel.For(0, chunks, blk =>
            {
                int s = blk * 65536;
                int len = Math.Min(count - s, 65536);
                AddRowInPlaceSimd((float*)dPtr + s, (float*)sPtr + s, len);
            });
        }
    }

    /// <summary>
    /// Cache-blocked <see cref="QuantKernels.SgemmNT"/> tiled bidirectional multi-head attention
    /// (scale 1.0, 12 MHA heads of dim 64): packs Q/K/V head-major and executes both Q*K^T and P*V via SgemmNT.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AttentionSgemm(
        float[] q, float[] k, float[] v, float[] o, int P,
        float[] qHeadMajor, float[] kHeadMajor, float[] vTransposed, float[] oHeadMajor,
        float[] scoreTile, int tileQ)
    {
        fixed (float* pQ = q, pK = k, pV = v, pO = o)
        fixed (float* pQH = qHeadMajor, pKH = kHeadMajor, pVT = vTransposed, pOH = oHeadMajor, pScores = scoreTile)
        {
            nint qPtr = (nint)pQ, kPtr = (nint)pK, vPtr = (nint)pV, oPtr = (nint)pO;
            nint qhPtr = (nint)pQH, khPtr = (nint)pKH, vtPtr = (nint)pVT, ohPtr = (nint)pOH;
            nint scPtr = (nint)pScores;
            int headPlane = P * HeadDim;

            // 1. Pack Q/K into [Heads, P, 64] and V^T into [Heads, 64, P] in parallel across tokens
            Parallel.For(0, P, t =>
            {
                float* qTok = (float*)qPtr + (nint)t * Hidden;
                float* kTok = (float*)kPtr + (nint)t * Hidden;
                float* vTok = (float*)vPtr + (nint)t * Hidden;
                float* qhBase = (float*)qhPtr;
                float* khBase = (float*)khPtr;
                float* vtBase = (float*)vtPtr;

                for (int h = 0; h < Heads; h++)
                {
                    int hOff = h * HeadDim;
                    nint dstOff = (nint)h * headPlane + (nint)t * HeadDim;
                    Buffer.MemoryCopy(qTok + hOff, qhBase + dstOff, HeadDim * sizeof(float), HeadDim * sizeof(float));
                    Buffer.MemoryCopy(kTok + hOff, khBase + dstOff, HeadDim * sizeof(float), HeadDim * sizeof(float));

                    float* vtHead = vtBase + (nint)h * headPlane;
                    float* vHead = vTok + hOff;
                    for (int d = 0; d < HeadDim; d++)
                        vtHead[(nint)d * P + t] = vHead[d];
                }
            });

            // 2. Per-head tiled Q*K^T -> Softmax -> P*V via multi-threaded cache-blocked SgemmNT
            for (int h = 0; h < Heads; h++)
            {
                float* qh = pQH + (nint)h * headPlane;
                float* kh = pKH + (nint)h * headPlane;
                float* vt = pVT + (nint)h * headPlane;
                float* oh = pOH + (nint)h * headPlane;

                for (int q0 = 0; q0 < P; q0 += tileQ)
                {
                    int curQ = Math.Min(tileQ, P - q0);

                    // scores[curQ, P] = Q_h[q0..q0+curQ, 64] * K_h[0..P, 64]^T
                    QuantKernels.SgemmNT(qh + (nint)q0 * HeadDim, kh, pScores, curQ, P, HeadDim, bias: null, accumulate: false);

                    // Row-wise softmax in parallel across query rows of tile
                    Parallel.For(0, curQ, rq =>
                    {
                        float* row = (float*)scPtr + (nint)rq * P;
                        float max = float.NegativeInfinity;
                        for (int j = 0; j < P; j++)
                        {
                            float val = row[j];
                            if (val > max) max = val;
                        }
                        float sum = 0f;
                        for (int j = 0; j < P; j++)
                        {
                            float e = MathF.Exp(row[j] - max);
                            row[j] = e;
                            sum += e;
                        }
                        ScaleRowInPlaceSimd(row, 1f / sum, P);
                    });

                    // O_h[q0..q0+curQ, 64] = probs[curQ, P] * V_h^T[64, P]^T
                    QuantKernels.SgemmNT(pScores, vt, oh + (nint)q0 * HeadDim, curQ, HeadDim, P, bias: null, accumulate: false);
                }
            }

            // 3. Scatter [Heads, P, 64] -> [P, 12*64]
            Parallel.For(0, P, t =>
            {
                float* oTok = (float*)oPtr + (nint)t * Hidden;
                float* ohBase = (float*)ohPtr;
                for (int h = 0; h < Heads; h++)
                {
                    Buffer.MemoryCopy(
                        ohBase + (nint)h * headPlane + (nint)t * HeadDim,
                        oTok + h * HeadDim,
                        HeadDim * sizeof(float),
                        HeadDim * sizeof(float));
                }
            });
        }
    }

    public void Dispose()
    {
        _proj.Dispose();
        foreach (var b in _blocks)
        { b.Q.Dispose(); b.K.Dispose(); b.V.Dispose(); b.O.Dispose(); b.Gate.Dispose(); b.Up.Dispose(); b.Down.Dispose(); }
        _gguf.Dispose();
    }
}
