namespace Glacier.Inference.Embedding;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;

/// <summary>
/// Audio preprocessing for EmbeddingGemma 2 (matches Hugging Face <c>Gemma4AudioFeatureExtractor</c>):
/// 16 kHz mono float32, left-pad 160 zeros, 320-sample periodic Hann window, 160 hop size, 512-pt real FFT,
/// 128-bin HTK mel filterbank (0-8000 Hz), natural log(mel + 1e-3).
/// Accelerated with cached FFT/Hann tables, SIMD radix-2 butterflies, zero-alloc per-frame stack FFT,
/// and cache-blocked <see cref="QuantKernels.SgemmNT"/> mel projection.
/// </summary>
public static unsafe class Gemma4AudioPreprocessor
{
    public const int SampleRate = 16000;
    public const int WindowSize = 320;
    public const int HopSize = 160;
    public const int FftSize = 512;
    public const int FftBins = FftSize / 2 + 1; // 257
    public const int MelBins = 128;

    private static readonly float[] HannWindow = ComputeHannWindow();
    private static readonly int[] BitRev512 = ComputeBitReversal(FftSize);
    private static readonly float[][] StageCos = ComputeStageTwiddles(FftSize, isSin: false);
    private static readonly float[][] StageSin = ComputeStageTwiddles(FftSize, isSin: true);
    private static readonly Lazy<float[]> HtkMelFiltersTransposed = new(ComputeMelFiltersTransposed);

    private static float[] ComputeHannWindow()
    {
        var w = new float[WindowSize];
        for (int n = 0; n < WindowSize; n++)
            w[n] = (float)(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * n / WindowSize));
        return w;
    }

    private static int[] ComputeBitReversal(int n)
    {
        var rev = new int[n];
        int j = 0;
        for (int i = 0; i < n; i++)
        {
            rev[i] = j;
            int k = n >> 1;
            while (k > 0 && k <= j) { j -= k; k >>= 1; }
            j += k;
        }
        return rev;
    }

    private static float[][] ComputeStageTwiddles(int n, bool isSin)
    {
        int stages = 0;
        for (int len = 2; len <= n; len <<= 1) stages++;
        var tables = new float[stages][];
        int sIdx = 0;
        for (int len = 2; len <= n; len <<= 1, sIdx++)
        {
            int half = len >> 1;
            var t = new float[half];
            double angleStep = -2.0 * Math.PI / len;
            for (int k = 0; k < half; k++)
            {
                double ang = k * angleStep;
                t[k] = (float)(isSin ? Math.Sin(ang) : Math.Cos(ang));
            }
            tables[sIdx] = t;
        }
        return tables;
    }

    /// <summary>Computes transposed [MelBins, FftBins] HTK mel filterbank for direct SgemmNT projection.</summary>
    private static float[] ComputeMelFiltersTransposed()
    {
        static double HtkHzToMel(double hz) => 2595.0 * Math.Log10(1.0 + hz / 700.0);
        static double HtkMelToHz(double mel) => 700.0 * (Math.Pow(10.0, mel / 2595.0) - 1.0);

        double melMin = HtkHzToMel(0.0);
        double melMax = HtkHzToMel(8000.0);
        var melPoints = new double[MelBins + 2];
        for (int i = 0; i < MelBins + 2; i++)
            melPoints[i] = melMin + (melMax - melMin) * i / (MelBins + 1);

        var hzPoints = new double[MelBins + 2];
        for (int i = 0; i < MelBins + 2; i++) hzPoints[i] = HtkMelToHz(melPoints[i]);

        var fftFreqs = new double[FftBins];
        for (int k = 0; k < FftBins; k++) fftFreqs[k] = 8000.0 * k / (FftBins - 1);

        var weightsT = new float[MelBins * FftBins];
        for (int i = 0; i < MelBins; i++)
        {
            double lower = hzPoints[i], center = hzPoints[i + 1], upper = hzPoints[i + 2];
            int rowOff = i * FftBins;
            for (int k = 0; k < FftBins; k++)
            {
                double f = fftFreqs[k];
                if (f >= lower && f <= center)
                    weightsT[rowOff + k] = (float)((f - lower) / (center - lower));
                else if (f >= center && f <= upper)
                    weightsT[rowOff + k] = (float)((upper - f) / (upper - center));
            }
        }
        return weightsT;
    }

    /// <summary>
    /// Computes [T, 128] log-mel spectrogram from 16kHz mono audio samples.
    /// </summary>
    public static float[] ExtractLogMel(ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty) return Array.Empty<float>();

        // Left pad 160 zeros
        const int leftPad = 160;
        int totalLen = audio.Length + leftPad;
        if (totalLen < 321) return Array.Empty<float>();

        int nFrames = (totalLen - 321) / HopSize + 1;
        var pool = ArrayPool<float>.Shared;
        float[] padded = pool.Rent(totalLen);
        float[] magBatch = pool.Rent(checked(nFrames * FftBins));
        var logMel = new float[checked(nFrames * MelBins)];

        try
        {
            padded.AsSpan(0, leftPad).Clear();
            audio.CopyTo(padded.AsSpan(leftPad));

            float[] melT = HtkMelFiltersTransposed.Value;

            fixed (float* pPad = padded, pWin = HannWindow, pMag = magBatch, pMelT = melT, pOut = logMel)
            fixed (int* pBitRev = BitRev512)
            {
                nint padPtr = (nint)pPad;
                nint winPtr = (nint)pWin;
                nint magPtr = (nint)pMag;
                nint revPtr = (nint)pBitRev;

                Parallel.For(0, nFrames, fr =>
                {
                    float* src = (float*)padPtr + (nint)fr * HopSize;
                    float* win = (float*)winPtr;
                    int* rev = (int*)revPtr;

                    float* winBuf = stackalloc float[FftSize];
                    float* re = stackalloc float[FftSize];
                    float* im = stackalloc float[FftSize];

                    // SIMD Hann windowing [0..320) + zero-pad [320..512)
                    MultiplyWindow320Simd(src, win, winBuf);
                    new Span<float>(winBuf + WindowSize, FftSize - WindowSize).Clear();
                    new Span<float>(im, FftSize).Clear();

                    // Bit-reversal permutation into re[0..512)
                    for (int i = 0; i < FftSize; i++)
                        re[i] = winBuf[rev[i]];

                    // SIMD Radix-2 Cooley-Tukey FFT
                    FftSimd512(re, im);

                    // SIMD magnitude for bins [0..257)
                    float* dstMag = (float*)magPtr + (nint)fr * FftBins;
                    ComputeMagnitude257Simd(re, im, dstMag);
                });

                // Batch mel filterbank projection via cache-blocked SgemmNT: [nFrames, 257] * [128, 257]^T
                QuantKernels.SgemmNT(pMag, pMelT, pOut, nFrames, MelBins, FftBins, bias: null, accumulate: false);

                // Natural log(mel + 1e-3)
                int totalMel = nFrames * MelBins;
                nint outPtr = (nint)pOut;
                if (totalMel >= 8192)
                {
                    int chunks = (totalMel + 4095) / 4096;
                    Parallel.For(0, chunks, c =>
                    {
                        float* p = (float*)outPtr;
                        int start = c * 4096;
                        int end = Math.Min(totalMel, start + 4096);
                        for (int i = start; i < end; i++)
                            p[i] = MathF.Log(MathF.Max(p[i], 0f) + 1e-3f);
                    });
                }
                else
                {
                    for (int i = 0; i < totalMel; i++)
                        pOut[i] = MathF.Log(MathF.Max(pOut[i], 0f) + 1e-3f);
                }
            }
        }
        finally
        {
            pool.Return(padded);
            pool.Return(magBatch);
        }

        return logMel;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MultiplyWindow320Simd(float* src, float* win, float* dst)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated)
        {
            for (; i <= WindowSize - 16; i += 16)
                (Vector512.Load(src + i) * Vector512.Load(win + i)).Store(dst + i);
            return;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            for (; i <= WindowSize - 8; i += 8)
                (Vector256.Load(src + i) * Vector256.Load(win + i)).Store(dst + i);
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            for (; i <= WindowSize - 4; i += 4)
                (Vector128.Load(src + i) * Vector128.Load(win + i)).Store(dst + i);
            return;
        }
        for (; i < WindowSize; i++) dst[i] = src[i] * win[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FftSimd512(float* re, float* im)
    {
        // Stages 0..8 for N = 512 (len = 2, 4, 8, 16, 32, 64, 128, 256, 512)
        for (int stage = 0; stage < StageCos.Length; stage++)
        {
            int half = 1 << stage;
            int len = half << 1;

            fixed (float* sCos = StageCos[stage], sSin = StageSin[stage])
            {
                if (Vector512.IsHardwareAccelerated && half >= 16)
                {
                    for (int i = 0; i < FftSize; i += len)
                    {
                        float* rLo = re + i;
                        float* iLo = im + i;
                        float* rHi = rLo + half;
                        float* iHi = iLo + half;

                        for (int k = 0; k < half; k += 16)
                        {
                            var c = Vector512.Load(sCos + k);
                            var s = Vector512.Load(sSin + k);
                            var ur = Vector512.Load(rLo + k);
                            var ui = Vector512.Load(iLo + k);
                            var vr = Vector512.Load(rHi + k);
                            var vi = Vector512.Load(iHi + k);

                            var tr = vr * c - vi * s;
                            var ti = Vector512.FusedMultiplyAdd(vr, s, vi * c);
                            (ur + tr).Store(rLo + k);
                            (ui + ti).Store(iLo + k);
                            (ur - tr).Store(rHi + k);
                            (ui - ti).Store(iHi + k);
                        }
                    }
                }
                else if (Vector256.IsHardwareAccelerated && half >= 8)
                {
                    for (int i = 0; i < FftSize; i += len)
                    {
                        float* rLo = re + i;
                        float* iLo = im + i;
                        float* rHi = rLo + half;
                        float* iHi = iLo + half;

                        for (int k = 0; k < half; k += 8)
                        {
                            var c = Vector256.Load(sCos + k);
                            var s = Vector256.Load(sSin + k);
                            var ur = Vector256.Load(rLo + k);
                            var ui = Vector256.Load(iLo + k);
                            var vr = Vector256.Load(rHi + k);
                            var vi = Vector256.Load(iHi + k);

                            var tr = vr * c - vi * s;
                            var ti = Vector256.FusedMultiplyAdd(vr, s, vi * c);
                            (ur + tr).Store(rLo + k);
                            (ui + ti).Store(iLo + k);
                            (ur - tr).Store(rHi + k);
                            (ui - ti).Store(iHi + k);
                        }
                    }
                }
                else if (Vector128.IsHardwareAccelerated && half >= 4)
                {
                    for (int i = 0; i < FftSize; i += len)
                    {
                        float* rLo = re + i;
                        float* iLo = im + i;
                        float* rHi = rLo + half;
                        float* iHi = iLo + half;

                        for (int k = 0; k < half; k += 4)
                        {
                            var c = Vector128.Load(sCos + k);
                            var s = Vector128.Load(sSin + k);
                            var ur = Vector128.Load(rLo + k);
                            var ui = Vector128.Load(iLo + k);
                            var vr = Vector128.Load(rHi + k);
                            var vi = Vector128.Load(iHi + k);

                            var tr = vr * c - vi * s;
                            var ti = Vector128.FusedMultiplyAdd(vr, s, vi * c);
                            (ur + tr).Store(rLo + k);
                            (ui + ti).Store(iLo + k);
                            (ur - tr).Store(rHi + k);
                            (ui - ti).Store(iHi + k);
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < FftSize; i += len)
                    {
                        for (int k = 0; k < half; k++)
                        {
                            float c = sCos[k], s = sSin[k];
                            float vr = re[i + half + k], vi = im[i + half + k];
                            float tr = vr * c - vi * s;
                            float ti = vr * s + vi * c;
                            re[i + half + k] = re[i + k] - tr;
                            im[i + half + k] = im[i + k] - ti;
                            re[i + k] += tr;
                            im[i + k] += ti;
                        }
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ComputeMagnitude257Simd(float* re, float* im, float* dst)
    {
        int k = 0;
        if (Vector512.IsHardwareAccelerated)
        {
            for (; k <= FftBins - 16; k += 16)
            {
                var vr = Vector512.Load(re + k);
                var vi = Vector512.Load(im + k);
                Vector512.Sqrt(Vector512.FusedMultiplyAdd(vr, vr, vi * vi)).Store(dst + k);
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            for (; k <= FftBins - 8; k += 8)
            {
                var vr = Vector256.Load(re + k);
                var vi = Vector256.Load(im + k);
                Vector256.Sqrt(Vector256.FusedMultiplyAdd(vr, vr, vi * vi)).Store(dst + k);
            }
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            for (; k <= FftBins - 4; k += 4)
            {
                var vr = Vector128.Load(re + k);
                var vi = Vector128.Load(im + k);
                Vector128.Sqrt(Vector128.FusedMultiplyAdd(vr, vr, vi * vi)).Store(dst + k);
            }
        }
        for (; k < FftBins; k++)
            dst[k] = MathF.Sqrt(re[k] * re[k] + im[k] * im[k]);
    }
}

/// <summary>
/// Conformer audio tower + multimodal embedder for EmbeddingGemma 2 (weights from the <c>mmproj</c> GGUF).
/// SubSampleConvProjection, 12 Conformer blocks with chunked relative attention and causal light conv,
/// 1024→1536 output projection with bias, and RMSNorm → 1536→512 soft token projection.
/// Accelerated with cache-blocked <see cref="QuantKernels.SgemmNT"/> subsample convolutions,
/// contiguous tap-major causal depthwise conv, pooled buffers, and portable Vector512/256/128 SIMD.
/// </summary>
internal sealed unsafe class Gemma4AudioTower : IDisposable
{
    private const int Hidden = 1024, Heads = 8, HeadDim = 128, Ffn = 4096;
    private const int ConvKernel = 5, LeftPad = 4, ChunkSize = 12, ContextSize = 24, RelPositions = 13;
    private const int OutProjDim = 1536, SoftDim = 512;
    private const float Eps = 1e-6f;

    private sealed class ClippedLinear : IDisposable
    {
        public Gemma2Linear Lin;
        public float InMin, InMax, OutMin, OutMax;
        public bool HasClip;

        public ClippedLinear(GgufFile gguf, string name, int inDim, int outDim, bool clip = true)
        {
            Lin = Gemma2Linear.Load(gguf, name + ".weight", inDim, outDim);
            HasClip = clip && gguf.Tensors.ContainsKey(name + ".input_min");
            if (HasClip)
            {
                InMin = Gemma2Tensors.LoadVector(gguf, name + ".input_min", 1)[0];
                InMax = Gemma2Tensors.LoadVector(gguf, name + ".input_max", 1)[0];
                OutMin = Gemma2Tensors.LoadVector(gguf, name + ".output_min", 1)[0];
                OutMax = Gemma2Tensors.LoadVector(gguf, name + ".output_max", 1)[0];
            }
        }

        public void MatMul(float* input, int n, float* output)
        {
            if (HasClip)
                ClampInPlaceSimd(input, (long)n * Lin.In, InMin, InMax);

            Lin.MatMul(input, n, output);

            if (HasClip)
                ClampInPlaceSimd(output, (long)n * Lin.Out, OutMin, OutMax);
        }

        public void Dispose() => Lin.Dispose();
    }

    private sealed class ConformerBlock : IDisposable
    {
        public required ClippedLinear Ff1Up, Ff1Down, Ff2Up, Ff2Down;
        public required ClippedLinear Q, K, V, Post, ConvPw1, ConvPw2;
        public required Gemma2Linear KRel;
        public required float[] Ff1PreNorm, Ff1PostNorm, Ff2PreNorm, Ff2PostNorm;
        public required float[] AttnPreNorm, AttnPostNorm;
        public required float[] ConvPreNorm, ConvNorm;
        public required float[] ConvDwTapMajor; // [5, 1024] contiguous tap rows for AVX-512 causal depthwise conv
        public required float[] PerDimScale;    // [128]
        public required float[] NormOut;

        public void Dispose()
        {
            Ff1Up.Dispose(); Ff1Down.Dispose(); Ff2Up.Dispose(); Ff2Down.Dispose();
            Q.Dispose(); K.Dispose(); V.Dispose(); Post.Dispose(); ConvPw1.Dispose(); ConvPw2.Dispose();
            KRel.Dispose();
        }
    }

    private readonly GgufFile _gguf;
    private readonly int _layers;
    // Subsample conv projection
    private readonly float[] _w0;    // [128, 9]
    private readonly float[] _ln0;   // [128]
    private readonly float[] _w1T;   // [32, 9 * 128] in (oc, ky, kx, ic) order for direct SgemmNT on channel-fastest c0
    private readonly float[] _ln1;   // [32]
    private readonly Gemma2Linear _subProj; // [1024, 1024]
    private readonly float[] _relPosTable;  // [13, 1024]

    private readonly ConformerBlock[] _blocks;
    private readonly Gemma2Linear _outProj; // [1024, 1536]
    private readonly float[] _outProjBias;  // [1536]
    private readonly Gemma2Linear _softProj; // [1536, 512]
    private readonly object _gate = new();

    public static bool IsAudioMmproj(GgufFile g) =>
        g.Tensors.ContainsKey("a.conv1d.0.weight") && g.Tensors.ContainsKey("mm.a.input_projection.weight");

    public Gemma4AudioTower(GgufFile mmproj)
    {
        _gguf = mmproj;
        uint rawLayers = mmproj.GetMetadataUInt32("clip.audio.block_count", 12);
        if (rawLayers == 0 || rawLayers > 256)
            throw new InvalidDataException($"Invalid clip.audio.block_count ({rawLayers}): expected 1..256.");
        _layers = (int)rawLayers;

        _w0 = LoadRawFloats(mmproj, "a.conv1d.0.weight", 128 * 1 * 3 * 3);
        _ln0 = Gemma2Tensors.LoadVector(mmproj, "a.conv1d.0.norm.weight", 128);

        float[] w1Raw = LoadRawFloats(mmproj, "a.conv1d.1.weight", 32 * 128 * 3 * 3);
        _w1T = new float[32 * 9 * 128];
        for (int oc = 0; oc < 32; oc++)
            for (int ic = 0; ic < 128; ic++)
                for (int ky = 0; ky < 3; ky++)
                    for (int kx = 0; kx < 3; kx++)
                        _w1T[(oc * 9 + ky * 3 + kx) * 128 + ic] = w1Raw[((oc * 128 + ic) * 3 + ky) * 3 + kx];

        _ln1 = Gemma2Tensors.LoadVector(mmproj, "a.conv1d.1.norm.weight", 32);

        _subProj = Gemma2Linear.Load(mmproj, "a.input_projection.weight", Hidden, Hidden);

        // Rel pos table: 13 rows of [sin(p*inv), cos(p*inv)], p = 12..0
        _relPosTable = new float[RelPositions * Hidden];
        for (int p = 0; p < RelPositions; p++)
        {
            int pos = 12 - p;
            for (int i = 0; i < 512; i++)
            {
                double inv = Math.Exp(-i * Math.Log(10000.0) / 511.0);
                double angle = pos * inv;
                _relPosTable[p * Hidden + i] = (float)Math.Sin(angle);
                _relPosTable[p * Hidden + 512 + i] = (float)Math.Cos(angle);
            }
        }

        _blocks = new ConformerBlock[_layers];
        for (int i = 0; i < _layers; i++)
        {
            string p = $"a.blk.{i}.";
            float[] rawDw = LoadRawFloats(mmproj, p + "conv_dw.weight", Hidden * ConvKernel);
            var tapMajorDw = new float[ConvKernel * Hidden];
            for (int ch = 0; ch < Hidden; ch++)
                for (int tap = 0; tap < ConvKernel; tap++)
                    tapMajorDw[tap * Hidden + ch] = rawDw[ch * ConvKernel + tap];

            _blocks[i] = new ConformerBlock
            {
                Ff1PreNorm = Gemma2Tensors.LoadVector(mmproj, p + "ffn_norm.weight", Hidden),
                Ff1Up = new ClippedLinear(mmproj, p + "ffn_up", Hidden, Ffn),
                Ff1Down = new ClippedLinear(mmproj, p + "ffn_down", Ffn, Hidden),
                Ff1PostNorm = Gemma2Tensors.LoadVector(mmproj, p + "ffn_post_norm.weight", Hidden),

                AttnPreNorm = Gemma2Tensors.LoadVector(mmproj, p + "attn_pre_norm.weight", Hidden),
                Q = new ClippedLinear(mmproj, p + "attn_q", Hidden, Hidden),
                K = new ClippedLinear(mmproj, p + "attn_k", Hidden, Hidden),
                V = new ClippedLinear(mmproj, p + "attn_v", Hidden, Hidden),
                KRel = Gemma2Linear.Load(mmproj, p + "attn_k_rel.weight", Hidden, Hidden),
                PerDimScale = Gemma2Tensors.LoadVector(mmproj, p + "per_dim_scale.weight", HeadDim),
                Post = new ClippedLinear(mmproj, p + "attn_out", Hidden, Hidden),
                AttnPostNorm = Gemma2Tensors.LoadVector(mmproj, p + "attn_post_norm.weight", Hidden),

                ConvPreNorm = Gemma2Tensors.LoadVector(mmproj, p + "conv_norm.weight", Hidden),
                ConvPw1 = new ClippedLinear(mmproj, p + "conv_pw1", Hidden, 2048),
                ConvDwTapMajor = tapMajorDw,
                ConvNorm = Gemma2Tensors.LoadVector(mmproj, p + "norm_conv.weight", Hidden),
                ConvPw2 = new ClippedLinear(mmproj, p + "conv_pw2", Hidden, Hidden),

                Ff2PreNorm = Gemma2Tensors.LoadVector(mmproj, p + "ffn_norm_1.weight", Hidden),
                Ff2Up = new ClippedLinear(mmproj, p + "ffn_up_1", Hidden, Ffn),
                Ff2Down = new ClippedLinear(mmproj, p + "ffn_down_1", Ffn, Hidden),
                Ff2PostNorm = Gemma2Tensors.LoadVector(mmproj, p + "ffn_post_norm_1.weight", Hidden),

                NormOut = Gemma2Tensors.LoadVector(mmproj, p + "ln2.weight", Hidden),
            };
        }

        _outProj = Gemma2Linear.Load(mmproj, "a.pre_encode.out.weight", Hidden, OutProjDim);
        _outProjBias = Gemma2Tensors.LoadVector(mmproj, "a.pre_encode.out.bias", OutProjDim);
        _softProj = Gemma2Linear.Load(mmproj, "mm.a.input_projection.weight", OutProjDim, SoftDim);
    }

    /// <summary>
    /// Encodes log-mel features [T, 128] into soft tokens [T'', 512].
    /// </summary>
    public float[] Encode(float[] logMel, int numFrames)
    {
        if (numFrames == 0) return Array.Empty<float>();

        lock (_gate)
        {
            // 1. SubSampleConvProjection
            float[] h = Subsample(logMel, numFrames, out int tSub);

            int hiddenElems = checked(tSub * Hidden);
            int ffnElems = checked(tSub * Ffn);
            int pw1Elems = checked(tSub * 2048);

            var pool = ArrayPool<float>.Shared;
            float[] tmpH = pool.Rent(hiddenElems);
            float[] residual = pool.Rent(hiddenElems);
            float[] ffnBuf = pool.Rent(ffnElems);
            float[] q = pool.Rent(hiddenElems);
            float[] k = pool.Rent(hiddenElems);
            float[] v = pool.Rent(hiddenElems);
            float[] attnOut = pool.Rent(hiddenElems);
            float[] pw1Out = pool.Rent(pw1Elems);
            float[] gluOut = pool.Rent(hiddenElems);
            float[] dwOut = pool.Rent(hiddenElems);
            float[] relKeys = pool.Rent(RelPositions * Hidden);
            float[] qScaleVec = pool.Rent(HeadDim);

            try
            {
                float qScale = (float)(Math.Pow(HeadDim, -0.5) / Math.Log(2.0));
                float kScale = (float)(Math.Log(1.0 + Math.E) / Math.Log(2.0));

                for (int l = 0; l < _layers; l++)
                {
                    var b = _blocks[l];

                    // FFN1: h + 0.5 * post_norm(ffw2(silu(ffw1(pre_norm(h)))))
                    RmsRows(h, b.Ff1PreNorm, tmpH, tSub, Hidden);
                    fixed (float* pt = tmpH, pf = ffnBuf)
                    {
                        b.Ff1Up.MatMul(pt, tSub, pf);
                        ApplySiluInPlace(pf, ffnElems);
                        b.Ff1Down.MatMul(pf, tSub, pt);
                    }
                    RmsRows(tmpH, b.Ff1PostNorm, tmpH, tSub, Hidden);
                    AddScaledInPlaceSimd(h, tmpH, 0.5f, hiddenElems);

                    // Attention
                    h.AsSpan(0, hiddenElems).CopyTo(residual.AsSpan(0, hiddenElems));
                    RmsRows(h, b.AttnPreNorm, tmpH, tSub, Hidden);
                    fixed (float* pt = tmpH, pq = q, pk = k, pv = v, po = attnOut, pqs = qScaleVec)
                    {
                        b.Q.MatMul(pt, tSub, pq);
                        b.K.MatMul(pt, tSub, pk);
                        b.V.MatMul(pt, tSub, pv);

                        for (int d = 0; d < HeadDim; d++) pqs[d] = qScale * b.PerDimScale[d];
                        ScaleQkSimd(pq, pk, pqs, kScale, tSub);

                        ChunkedRelativeAttention(pq, pk, pv, b.KRel, relKeys, po, tSub);
                        b.Post.MatMul(po, tSub, pt);
                    }
                    RmsRows(tmpH, b.AttnPostNorm, tmpH, tSub, Hidden);
                    AddVectorsSimd(residual, tmpH, h, hiddenElems);

                    // LConv1d
                    h.AsSpan(0, hiddenElems).CopyTo(residual.AsSpan(0, hiddenElems));
                    RmsRows(h, b.ConvPreNorm, tmpH, tSub, Hidden);
                    fixed (float* pt = tmpH, ppw1 = pw1Out, pglu = gluOut, pdw = dwOut)
                    {
                        b.ConvPw1.MatMul(pt, tSub, ppw1);

                        // GLU: first 1024 * sigmoid(second 1024)
                        for (int t = 0; t < tSub; t++)
                        {
                            float* srcA = ppw1 + (nint)t * 2048;
                            float* srcB = srcA + Hidden;
                            float* dstG = pglu + (nint)t * Hidden;
                            for (int d = 0; d < Hidden; d++)
                                dstG[d] = srcA[d] * Sigmoid(srcB[d]);
                        }

                        // Depthwise Causal Conv1d: kernel 5, left pad 4 (SIMD across 1024 channels per time step)
                        CausalDepthwiseConvSimd(pglu, b.ConvDwTapMajor, pdw, tSub);
                    }
                    RmsRows(dwOut, b.ConvNorm, dwOut, tSub, Hidden);
                    fixed (float* pdw = dwOut, pt = tmpH)
                    {
                        ApplySiluInPlace(pdw, hiddenElems);
                        b.ConvPw2.MatMul(pdw, tSub, pt);
                    }
                    AddVectorsSimd(residual, tmpH, h, hiddenElems);

                    // FFN2: h + 0.5 * post_norm(ffw2(silu(ffw1(pre_norm(h)))))
                    RmsRows(h, b.Ff2PreNorm, tmpH, tSub, Hidden);
                    fixed (float* pt = tmpH, pf = ffnBuf)
                    {
                        b.Ff2Up.MatMul(pt, tSub, pf);
                        ApplySiluInPlace(pf, ffnElems);
                        b.Ff2Down.MatMul(pf, tSub, pt);
                    }
                    RmsRows(tmpH, b.Ff2PostNorm, tmpH, tSub, Hidden);
                    AddScaledInPlaceSimd(h, tmpH, 0.5f, hiddenElems);

                    // Final layer norm
                    RmsRows(h, b.NormOut, h, tSub, Hidden);
                }

                // Output projection: 1024 -> 1536 with bias
                var towerOut = new float[checked(tSub * OutProjDim)];
                fixed (float* ph = h, po = towerOut, pb = _outProjBias)
                {
                    _outProj.MatMul(ph, tSub, po);
                    for (int t = 0; t < tSub; t++)
                        AddRowInPlaceSimd(po + (nint)t * OutProjDim, pb, OutProjDim);
                }

                // Embedder: RMSNorm (no weight) -> Linear 1536 -> 512
                RmsRows(towerOut, null, towerOut, tSub, OutProjDim);
                var softTokens = new float[checked(tSub * SoftDim)];
                fixed (float* pt = towerOut, ps = softTokens)
                {
                    _softProj.MatMul(pt, tSub, ps);
                }
                return softTokens;
            }
            finally
            {
                pool.Return(tmpH);
                pool.Return(residual);
                pool.Return(ffnBuf);
                pool.Return(q);
                pool.Return(k);
                pool.Return(v);
                pool.Return(attnOut);
                pool.Return(pw1Out);
                pool.Return(gluOut);
                pool.Return(dwOut);
                pool.Return(relKeys);
                pool.Return(qScaleVec);
            }
        }
    }

    // ---------------------------------------------------------------- subsample conv (im2col + SgemmNT)

    internal float[] Subsample(float[] logMel, int T, out int tOut)
    {
        var pool = ArrayPool<float>.Shared;

        // Conv0: [1, T, 128] -> [T1, 64, 128] via im2col [T1*64, 9] * _w0 [128, 9]^T
        int t1 = (T - 1) / 2 + 1;
        const int f1 = 64;
        int m0 = checked(t1 * f1);
        int c0Len = checked(m0 * 128);
        int t2 = (t1 - 1) / 2 + 1;
        const int f2 = 32;
        int m1 = checked(t2 * f2);
        int c1Len = checked(m1 * 32);

        float[] col0 = pool.Rent(checked(m0 * 9));
        float[] c0 = pool.Rent(c0Len);
        float[] col1 = pool.Rent(checked(m1 * 9 * 128));
        float[] c1 = pool.Rent(c1Len);

        try
        {
            fixed (float* pMel = logMel, pCol0 = col0, pW0 = _w0, pC0 = c0, pLn0 = _ln0)
            {
                nint melPtr = (nint)pMel, col0Ptr = (nint)pCol0;
                Parallel.For(0, t1, yt =>
                {
                    float* mel = (float*)melPtr;
                    float* colBase = (float*)col0Ptr + (nint)yt * f1 * 9;
                    int inT = yt * 2;
                    for (int xf = 0; xf < f1; xf++)
                    {
                        float* c9 = colBase + xf * 9;
                        int inF = xf * 2;
                        for (int ky = 0; ky < 3; ky++)
                        {
                            int pt = inT - 1 + ky;
                            if ((uint)pt >= (uint)T)
                            {
                                c9[ky * 3 + 0] = 0f;
                                c9[ky * 3 + 1] = 0f;
                                c9[ky * 3 + 2] = 0f;
                                continue;
                            }
                            float* melRow = mel + (nint)pt * 128;
                            for (int kx = 0; kx < 3; kx++)
                            {
                                int pf = inF - 1 + kx;
                                c9[ky * 3 + kx] = ((uint)pf < 128u) ? melRow[pf] : 0f;
                            }
                        }
                    }
                });

                QuantKernels.SgemmNT(pCol0, pW0, pC0, m0, 128, 9, bias: null, accumulate: false);

                // LayerNorm0 over 128 channels + ReLU (parallelized + SIMD)
                LayerNormReluRowsSimd(pC0, pLn0, m0, 128);
            }

            // Conv1: [T1, 64, 128] -> [T2, 32, 32] via contiguous im2col [T2*32, 9*128] * _w1T [32, 9*128]^T
            fixed (float* pC0 = c0, pCol1 = col1, pW1T = _w1T, pC1 = c1, pLn1 = _ln1)
            {
                nint c0Ptr = (nint)pC0, col1Ptr = (nint)pCol1;
                Parallel.For(0, t2, yt =>
                {
                    float* src0 = (float*)c0Ptr;
                    float* colBase = (float*)col1Ptr + (nint)yt * f2 * (9 * 128);
                    int inT = yt * 2;
                    for (int xf = 0; xf < f2; xf++)
                    {
                        float* dstCol = colBase + (nint)xf * (9 * 128);
                        int inF = xf * 2;
                        for (int ky = 0; ky < 3; ky++)
                        {
                            int pt = inT - 1 + ky;
                            bool validT = (uint)pt < (uint)t1;
                            for (int kx = 0; kx < 3; kx++)
                            {
                                float* tapDst = dstCol + (ky * 3 + kx) * 128;
                                int pf = inF - 1 + kx;
                                if (validT && (uint)pf < (uint)f1)
                                {
                                    float* srcVec = src0 + (nint)(pt * f1 + pf) * 128;
                                    Buffer.MemoryCopy(srcVec, tapDst, 128 * sizeof(float), 128 * sizeof(float));
                                }
                                else
                                {
                                    new Span<float>(tapDst, 128).Clear();
                                }
                            }
                        }
                    }
                });

                QuantKernels.SgemmNT(pCol1, pW1T, pC1, m1, 32, 9 * 128, bias: null, accumulate: false);

                // LayerNorm1 over 32 channels + ReLU (parallelized + SIMD)
                LayerNormReluRowsSimd(pC1, pLn1, m1, 32);
            }

            // Reshape [t2, 32_freq, 32_ch] -> [t2, 1024] -> Linear 1024 -> 1024
            var subOut = new float[checked(t2 * Hidden)];
            fixed (float* pc1 = c1, pso = subOut)
            {
                _subProj.MatMul(pc1, t2, pso);
            }
            tOut = t2;
            return subOut;
        }
        finally
        {
            pool.Return(col0);
            pool.Return(c0);
            pool.Return(col1);
            pool.Return(c1);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void LayerNormReluRowsSimd(float* data, float* weight, int rows, int channels)
    {
        nint dPtr = (nint)data, wPtr = (nint)weight;
        Parallel.For(0, rows, i =>
        {
            float* row = (float*)dPtr + (nint)i * channels;
            float* w = (float*)wPtr;

            double sum = 0.0;
            double sumSq = 0.0;
            int c = 0;
            if (Vector512.IsHardwareAccelerated && channels >= 16)
            {
                var vSumLo = Vector512<double>.Zero;
                var vSumHi = Vector512<double>.Zero;
                var vSqLo = Vector512<double>.Zero;
                var vSqHi = Vector512<double>.Zero;
                for (; c <= channels - 16; c += 16)
                {
                    var vx = Vector512.Load(row + c);
                    var (lo, hi) = Vector512.Widen(vx);
                    vSumLo += lo;
                    vSumHi += hi;
                    vSqLo = Vector512.FusedMultiplyAdd(lo, lo, vSqLo);
                    vSqHi = Vector512.FusedMultiplyAdd(hi, hi, vSqHi);
                }
                sum += Vector512.Sum(vSumLo + vSumHi);
                sumSq += Vector512.Sum(vSqLo + vSqHi);
            }
            if (Vector256.IsHardwareAccelerated && c <= channels - 8)
            {
                var vSumLo = Vector256<double>.Zero;
                var vSumHi = Vector256<double>.Zero;
                var vSqLo = Vector256<double>.Zero;
                var vSqHi = Vector256<double>.Zero;
                for (; c <= channels - 8; c += 8)
                {
                    var vx = Vector256.Load(row + c);
                    var (lo, hi) = Vector256.Widen(vx);
                    vSumLo += lo;
                    vSumHi += hi;
                    vSqLo = Vector256.FusedMultiplyAdd(lo, lo, vSqLo);
                    vSqHi = Vector256.FusedMultiplyAdd(hi, hi, vSqHi);
                }
                sum += Vector256.Sum(vSumLo + vSumHi);
                sumSq += Vector256.Sum(vSqLo + vSqHi);
            }
            for (; c < channels; c++)
            {
                double val = row[c];
                sum += val;
                sumSq += val * val;
            }

            double mean = sum / channels;
            double variance = Math.Max(0.0, (sumSq / channels) - mean * mean);
            float invStd = (float)(1.0 / Math.Sqrt(variance + Eps));
            float meanF = (float)mean;

            int k = 0;
            if (Vector512.IsHardwareAccelerated && channels >= 16)
            {
                var vMean = Vector512.Create(meanF);
                var vInv = Vector512.Create(invStd);
                var vZero = Vector512<float>.Zero;
                for (; k <= channels - 16; k += 16)
                {
                    var v = (Vector512.Load(row + k) - vMean) * vInv * Vector512.Load(w + k);
                    Vector512.Max(vZero, v).Store(row + k);
                }
            }
            if (Vector256.IsHardwareAccelerated && k <= channels - 8)
            {
                var vMean = Vector256.Create(meanF);
                var vInv = Vector256.Create(invStd);
                var vZero = Vector256<float>.Zero;
                for (; k <= channels - 8; k += 8)
                {
                    var v = (Vector256.Load(row + k) - vMean) * vInv * Vector256.Load(w + k);
                    Vector256.Max(vZero, v).Store(row + k);
                }
            }
            for (; k < channels; k++)
            {
                float v = (row[k] - meanF) * invStd * w[k];
                row[k] = v > 0f ? v : 0f;
            }
        });
    }

    // ---------------------------------------------------------------- chunked relative attention (SIMD)

    private void ChunkedRelativeAttention(
        float* q, float* k, float* v,
        Gemma2Linear kRel, float[] relKeys,
        float* output, int seqLen)
    {
        fixed (float* pr = _relPosTable, prk = relKeys)
        {
            kRel.MatMul(pr, RelPositions, prk);

            int numBlocks = (seqLen + ChunkSize - 1) / ChunkSize;
            nint qPtr = (nint)q, kPtr = (nint)k, vPtr = (nint)v, oPtr = (nint)output, rkPtr = (nint)prk;

            Parallel.For(0, numBlocks * Heads, idx =>
            {
                int b = idx / Heads;
                int h = idx % Heads;
                int hOff = h * HeadDim;

                int qStart = b * ChunkSize;
                int qCount = Math.Min(ChunkSize, seqLen - qStart);
                int ctxStart = b * ChunkSize - 12;

                float* pQ = (float*)qPtr;
                float* pK = (float*)kPtr;
                float* pV = (float*)vPtr;
                float* pO = (float*)oPtr;
                float* pRelK = (float*)rkPtr;

                float* bdRaw = stackalloc float[ChunkSize * RelPositions];
                float* bdShifted = stackalloc float[ChunkSize * ContextSize];
                float* scores = stackalloc float[ContextSize];
                new Span<float>(bdRaw, ChunkSize * RelPositions).Clear();
                new Span<float>(bdShifted, ChunkSize * ContextSize).Clear();

                // 1. Compute bd_raw: [qCount, 13] using SIMD 128-float dot products
                for (int qi = 0; qi < qCount; qi++)
                {
                    int gq = qStart + qi;
                    float* qHead = pQ + (nint)gq * Hidden + hOff;
                    for (int pos = 0; pos < RelPositions; pos++)
                    {
                        float* rkHead = pRelK + (nint)pos * Hidden + hOff;
                        bdRaw[qi * RelPositions + pos] = Dot128Simd(qHead, rkHead);
                    }
                }

                // 2. Rel-shift bd_raw -> bdShifted [ChunkSize, ContextSize]
                for (int qi = 0; qi < ChunkSize; qi++)
                {
                    for (int ki = 0; ki < ContextSize; ki++)
                    {
                        int flat = qi * ContextSize + ki;
                        int r = flat / (ContextSize + 1);
                        int c = flat % (ContextSize + 1);
                        if (c < RelPositions && r < ChunkSize)
                            bdShifted[qi * ContextSize + ki] = bdRaw[r * RelPositions + c];
                    }
                }

                // 3. Attention scores (ac + bd) -> softcap 50 -> softmax -> weighted V sum (SIMD)
                for (int qi = 0; qi < qCount; qi++)
                {
                    int gq = qStart + qi;
                    float* qHead = pQ + (nint)gq * Hidden + hOff;
                    float max = float.NegativeInfinity;

                    for (int ki = 0; ki < ContextSize; ki++)
                    {
                        int gk = ctxStart + ki;
                        bool valid = gk >= 0 && gk < seqLen && gk <= gq && (gq - gk) < 12;
                        if (!valid)
                        {
                            scores[ki] = -1e9f;
                            if (-1e9f > max) max = -1e9f;
                            continue;
                        }

                        float* kHead = pK + (nint)gk * Hidden + hOff;
                        float s = Dot128Simd(qHead, kHead) + bdShifted[qi * ContextSize + ki];
                        float capped = 50.0f * MathF.Tanh(s / 50.0f);
                        scores[ki] = capped;
                        if (capped > max) max = capped;
                    }

                    double sum = 0.0;
                    for (int ki = 0; ki < ContextSize; ki++)
                    {
                        float e = MathF.Exp(scores[ki] - max);
                        scores[ki] = e;
                        sum += e;
                    }
                    float invSum = (float)(1.0 / sum);
                    for (int ki = 0; ki < ContextSize; ki++) scores[ki] *= invSum;

                    float* outHead = pO + (nint)gq * Hidden + hOff;
                    new Span<float>(outHead, HeadDim).Clear();

                    for (int ki = 0; ki < ContextSize; ki++)
                    {
                        int gk = ctxStart + ki;
                        if (gk < 0 || gk >= seqLen) continue;
                        float weight = scores[ki];
                        float* vHead = pV + (nint)gk * Hidden + hOff;
                        Axpy128Simd(outHead, vHead, weight);
                    }
                }
            });
        }
    }

    // ---------------------------------------------------------------- depthwise causal conv (contiguous SIMD)

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void CausalDepthwiseConvSimd(float* input, float[] weightTapMajor, float* output, int seqLen)
    {
        fixed (float* pW = weightTapMajor)
        {
            nint inPtr = (nint)input, outPtr = (nint)output, wPtr = (nint)pW;
            Parallel.For(0, seqLen, t =>
            {
                float* pIn = (float*)inPtr;
                float* pOut = (float*)outPtr + (nint)t * Hidden;
                float* w0 = (float*)wPtr;
                float* w1 = w0 + Hidden;
                float* w2 = w1 + Hidden;
                float* w3 = w2 + Hidden;
                float* w4 = w3 + Hidden;

                float* x4 = pIn + (nint)t * Hidden;
                float* x3 = t >= 1 ? pIn + (nint)(t - 1) * Hidden : null;
                float* x2 = t >= 2 ? pIn + (nint)(t - 2) * Hidden : null;
                float* x1 = t >= 3 ? pIn + (nint)(t - 3) * Hidden : null;
                float* x0 = t >= 4 ? pIn + (nint)(t - 4) * Hidden : null;

                int c = 0;
                if (Vector512.IsHardwareAccelerated)
                {
                    if (t >= 4)
                    {
                        for (; c <= Hidden - 16; c += 16)
                        {
                            var acc = Vector512.Load(x4 + c) * Vector512.Load(w4 + c);
                            acc = Vector512.FusedMultiplyAdd(Vector512.Load(x3! + c), Vector512.Load(w3 + c), acc);
                            acc = Vector512.FusedMultiplyAdd(Vector512.Load(x2! + c), Vector512.Load(w2 + c), acc);
                            acc = Vector512.FusedMultiplyAdd(Vector512.Load(x1! + c), Vector512.Load(w1 + c), acc);
                            acc = Vector512.FusedMultiplyAdd(Vector512.Load(x0! + c), Vector512.Load(w0 + c), acc);
                            acc.Store(pOut + c);
                        }
                    }
                    else
                    {
                        for (; c <= Hidden - 16; c += 16)
                        {
                            var acc = Vector512.Load(x4 + c) * Vector512.Load(w4 + c);
                            if (x3 != null) acc = Vector512.FusedMultiplyAdd(Vector512.Load(x3 + c), Vector512.Load(w3 + c), acc);
                            if (x2 != null) acc = Vector512.FusedMultiplyAdd(Vector512.Load(x2 + c), Vector512.Load(w2 + c), acc);
                            if (x1 != null) acc = Vector512.FusedMultiplyAdd(Vector512.Load(x1 + c), Vector512.Load(w1 + c), acc);
                            acc.Store(pOut + c);
                        }
                    }
                }
                else if (Vector256.IsHardwareAccelerated)
                {
                    for (; c <= Hidden - 8; c += 8)
                    {
                        var acc = Vector256.Load(x4 + c) * Vector256.Load(w4 + c);
                        if (x3 != null) acc = Vector256.FusedMultiplyAdd(Vector256.Load(x3 + c), Vector256.Load(w3 + c), acc);
                        if (x2 != null) acc = Vector256.FusedMultiplyAdd(Vector256.Load(x2 + c), Vector256.Load(w2 + c), acc);
                        if (x1 != null) acc = Vector256.FusedMultiplyAdd(Vector256.Load(x1 + c), Vector256.Load(w1 + c), acc);
                        if (x0 != null) acc = Vector256.FusedMultiplyAdd(Vector256.Load(x0 + c), Vector256.Load(w0 + c), acc);
                        acc.Store(pOut + c);
                    }
                }
                else if (Vector128.IsHardwareAccelerated)
                {
                    for (; c <= Hidden - 4; c += 4)
                    {
                        var acc = Vector128.Load(x4 + c) * Vector128.Load(w4 + c);
                        if (x3 != null) acc = Vector128.FusedMultiplyAdd(Vector128.Load(x3 + c), Vector128.Load(w3 + c), acc);
                        if (x2 != null) acc = Vector128.FusedMultiplyAdd(Vector128.Load(x2 + c), Vector128.Load(w2 + c), acc);
                        if (x1 != null) acc = Vector128.FusedMultiplyAdd(Vector128.Load(x1 + c), Vector128.Load(w1 + c), acc);
                        if (x0 != null) acc = Vector128.FusedMultiplyAdd(Vector128.Load(x0 + c), Vector128.Load(w0 + c), acc);
                        acc.Store(pOut + c);
                    }
                }
                for (; c < Hidden; c++)
                {
                    float acc = x4[c] * w4[c];
                    if (x3 != null) acc += x3[c] * w3[c];
                    if (x2 != null) acc += x2[c] * w2[c];
                    if (x1 != null) acc += x1[c] * w1[c];
                    if (x0 != null) acc += x0[c] * w0[c];
                    pOut[c] = acc;
                }
            });
        }
    }

    // ---------------------------------------------------------------- SIMD helpers

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ClampInPlaceSimd(float* data, long count, float minVal, float maxVal)
    {
        long i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            var vMin = Vector512.Create(minVal);
            var vMax = Vector512.Create(maxVal);
            for (; i <= count - 16; i += 16)
                Vector512.Max(vMin, Vector512.Min(vMax, Vector512.Load(data + i))).Store(data + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            var vMin = Vector256.Create(minVal);
            var vMax = Vector256.Create(maxVal);
            for (; i <= count - 8; i += 8)
                Vector256.Max(vMin, Vector256.Min(vMax, Vector256.Load(data + i))).Store(data + i);
        }
        if (Vector128.IsHardwareAccelerated && i <= count - 4)
        {
            var vMin = Vector128.Create(minVal);
            var vMax = Vector128.Create(maxVal);
            for (; i <= count - 4; i += 4)
                Vector128.Max(vMin, Vector128.Min(vMax, Vector128.Load(data + i))).Store(data + i);
        }
        for (; i < count; i++)
            data[i] = Math.Clamp(data[i], minVal, maxVal);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleQkSimd(float* pq, float* pk, float* qScaleHead128, float kScale, int tSub)
    {
        nint qPtr = (nint)pq, kPtr = (nint)pk, qsPtr = (nint)qScaleHead128;
        Parallel.For(0, tSub, t =>
        {
            float* qTok = (float*)qPtr + (nint)t * Hidden;
            float* kTok = (float*)kPtr + (nint)t * Hidden;
            float* qScale = (float*)qsPtr;

            for (int hd = 0; hd < Heads; hd++)
            {
                float* qh = qTok + hd * HeadDim;
                float* kh = kTok + hd * HeadDim;
                int d = 0;
                if (Vector512.IsHardwareAccelerated)
                {
                    var vKs = Vector512.Create(kScale);
                    for (; d < HeadDim; d += 16)
                    {
                        (Vector512.Load(qh + d) * Vector512.Load(qScale + d)).Store(qh + d);
                        (Vector512.Load(kh + d) * vKs).Store(kh + d);
                    }
                }
                else if (Vector256.IsHardwareAccelerated)
                {
                    var vKs = Vector256.Create(kScale);
                    for (; d < HeadDim; d += 8)
                    {
                        (Vector256.Load(qh + d) * Vector256.Load(qScale + d)).Store(qh + d);
                        (Vector256.Load(kh + d) * vKs).Store(kh + d);
                    }
                }
                else if (Vector128.IsHardwareAccelerated)
                {
                    var vKs = Vector128.Create(kScale);
                    for (; d < HeadDim; d += 4)
                    {
                        (Vector128.Load(qh + d) * Vector128.Load(qScale + d)).Store(qh + d);
                        (Vector128.Load(kh + d) * vKs).Store(kh + d);
                    }
                }
                else
                {
                    for (; d < HeadDim; d++)
                    {
                        qh[d] *= qScale[d];
                        kh[d] *= kScale;
                    }
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Dot128Simd(float* a, float* b)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var acc0 = Vector512.Load(a) * Vector512.Load(b);
            var acc1 = Vector512.Load(a + 16) * Vector512.Load(b + 16);
            acc0 = Vector512.FusedMultiplyAdd(Vector512.Load(a + 32), Vector512.Load(b + 32), acc0);
            acc1 = Vector512.FusedMultiplyAdd(Vector512.Load(a + 48), Vector512.Load(b + 48), acc1);
            acc0 = Vector512.FusedMultiplyAdd(Vector512.Load(a + 64), Vector512.Load(b + 64), acc0);
            acc1 = Vector512.FusedMultiplyAdd(Vector512.Load(a + 80), Vector512.Load(b + 80), acc1);
            acc0 = Vector512.FusedMultiplyAdd(Vector512.Load(a + 96), Vector512.Load(b + 96), acc0);
            acc1 = Vector512.FusedMultiplyAdd(Vector512.Load(a + 112), Vector512.Load(b + 112), acc1);
            return Vector512.Sum(acc0 + acc1);
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            for (int d = 0; d < HeadDim; d += 16)
            {
                acc0 = Vector256.FusedMultiplyAdd(Vector256.Load(a + d), Vector256.Load(b + d), acc0);
                acc1 = Vector256.FusedMultiplyAdd(Vector256.Load(a + d + 8), Vector256.Load(b + d + 8), acc1);
            }
            return Vector256.Sum(acc0 + acc1);
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var acc = Vector128<float>.Zero;
            for (int d = 0; d < HeadDim; d += 4)
                acc = Vector128.FusedMultiplyAdd(Vector128.Load(a + d), Vector128.Load(b + d), acc);
            return Vector128.Sum(acc);
        }
        double sum = 0.0;
        for (int d = 0; d < HeadDim; d++) sum += (double)a[d] * b[d];
        return (float)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Axpy128Simd(float* dst, float* src, float alpha)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var va = Vector512.Create(alpha);
            for (int d = 0; d < HeadDim; d += 16)
                Vector512.FusedMultiplyAdd(va, Vector512.Load(src + d), Vector512.Load(dst + d)).Store(dst + d);
            return;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var va = Vector256.Create(alpha);
            for (int d = 0; d < HeadDim; d += 8)
                Vector256.FusedMultiplyAdd(va, Vector256.Load(src + d), Vector256.Load(dst + d)).Store(dst + d);
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var va = Vector128.Create(alpha);
            for (int d = 0; d < HeadDim; d += 4)
                Vector128.FusedMultiplyAdd(va, Vector128.Load(src + d), Vector128.Load(dst + d)).Store(dst + d);
            return;
        }
        for (int d = 0; d < HeadDim; d++) dst[d] += alpha * src[d];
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

                double ss = 0.0;
                int i = 0;
                if (Vector512.IsHardwareAccelerated && len >= 16)
                {
                    var vLo = Vector512<double>.Zero;
                    var vHi = Vector512<double>.Zero;
                    for (; i <= len - 16; i += 16)
                    {
                        var vx = Vector512.Load(sRow + i);
                        var (lo, hi) = Vector512.Widen(vx);
                        vLo = Vector512.FusedMultiplyAdd(lo, lo, vLo);
                        vHi = Vector512.FusedMultiplyAdd(hi, hi, vHi);
                    }
                    ss += Vector512.Sum(vLo + vHi);
                }
                if (Vector256.IsHardwareAccelerated && i <= len - 8)
                {
                    var vLo = Vector256<double>.Zero;
                    var vHi = Vector256<double>.Zero;
                    for (; i <= len - 8; i += 8)
                    {
                        var vx = Vector256.Load(sRow + i);
                        var (lo, hi) = Vector256.Widen(vx);
                        vLo = Vector256.FusedMultiplyAdd(lo, lo, vLo);
                        vHi = Vector256.FusedMultiplyAdd(hi, hi, vHi);
                    }
                    ss += Vector256.Sum(vLo + vHi);
                }
                for (; i < len; i++) ss += (double)sRow[i] * sRow[i];

                float s = (float)(1.0 / Math.Sqrt(ss / len + Eps));
                int k = 0;
                if (weight == null)
                {
                    if (Vector512.IsHardwareAccelerated && len >= 16)
                    {
                        var vs = Vector512.Create(s);
                        for (; k <= len - 16; k += 16) (Vector512.Load(sRow + k) * vs).Store(dRow + k);
                    }
                    if (Vector256.IsHardwareAccelerated && k <= len - 8)
                    {
                        var vs = Vector256.Create(s);
                        for (; k <= len - 8; k += 8) (Vector256.Load(sRow + k) * vs).Store(dRow + k);
                    }
                    for (; k < len; k++) dRow[k] = sRow[k] * s;
                }
                else
                {
                    if (Vector512.IsHardwareAccelerated && len >= 16)
                    {
                        var vs = Vector512.Create(s);
                        for (; k <= len - 16; k += 16) (Vector512.Load(sRow + k) * vs * Vector512.Load(weight + k)).Store(dRow + k);
                    }
                    if (Vector256.IsHardwareAccelerated && k <= len - 8)
                    {
                        var vs = Vector256.Create(s);
                        for (; k <= len - 8; k += 8) (Vector256.Load(sRow + k) * vs * Vector256.Load(weight + k)).Store(dRow + k);
                    }
                    for (; k < len; k++) dRow[k] = sRow[k] * s * weight[k];
                }
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddScaledInPlaceSimd(float[] dst, float[] src, float scale, int count)
    {
        fixed (float* pDst = dst, pSrc = src)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && count >= 16)
            {
                var vs = Vector512.Create(scale);
                for (; i <= count - 16; i += 16)
                    Vector512.FusedMultiplyAdd(Vector512.Load(pSrc + i), vs, Vector512.Load(pDst + i)).Store(pDst + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= count - 8)
            {
                var vs = Vector256.Create(scale);
                for (; i <= count - 8; i += 8)
                    Vector256.FusedMultiplyAdd(Vector256.Load(pSrc + i), vs, Vector256.Load(pDst + i)).Store(pDst + i);
            }
            if (Vector128.IsHardwareAccelerated && i <= count - 4)
            {
                var vs = Vector128.Create(scale);
                for (; i <= count - 4; i += 4)
                    Vector128.FusedMultiplyAdd(Vector128.Load(pSrc + i), vs, Vector128.Load(pDst + i)).Store(pDst + i);
            }
            for (; i < count; i++) pDst[i] += scale * pSrc[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddVectorsSimd(float[] a, float[] b, float[] dst, int count)
    {
        fixed (float* pa = a, pb = b, pd = dst)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && count >= 16)
            {
                for (; i <= count - 16; i += 16)
                    (Vector512.Load(pa + i) + Vector512.Load(pb + i)).Store(pd + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= count - 8)
            {
                for (; i <= count - 8; i += 8)
                    (Vector256.Load(pa + i) + Vector256.Load(pb + i)).Store(pd + i);
            }
            if (Vector128.IsHardwareAccelerated && i <= count - 4)
            {
                for (; i <= count - 4; i += 4)
                    (Vector128.Load(pa + i) + Vector128.Load(pb + i)).Store(pd + i);
            }
            for (; i < count; i++) pd[i] = pa[i] + pb[i];
        }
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplySiluInPlace(float* data, int count)
    {
        if (count < 8192)
        {
            for (int i = 0; i < count; i++) data[i] = Silu(data[i]);
            return;
        }
        nint ptr = (nint)data;
        int chunks = (count + 4095) / 4096;
        Parallel.For(0, chunks, c =>
        {
            float* p = (float*)ptr;
            int s = c * 4096;
            int e = Math.Min(count, s + 4096);
            for (int i = s; i < e; i++) p[i] = Silu(p[i]);
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Silu(float x) => x * Sigmoid(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Sigmoid(float x) => 1.0f / (1.0f + MathF.Exp(-x));

    private static float[] LoadRawFloats(GgufFile gguf, string name, int totalFloats)
    {
        if (totalFloats < 0)
            throw new ArgumentOutOfRangeException(nameof(totalFloats));
        if (!gguf.Tensors.TryGetValue(name, out var info))
            throw new InvalidOperationException($"Tensor '{name}' not found.");
        if (info.ElementCount < (ulong)totalFloats)
            throw new InvalidDataException($"Tensor '{name}' has {info.ElementCount} elements, need at least {totalFloats}.");
        var res = new float[totalFloats];
        fixed (float* p = res)
            Gemma2Tensors.DequantRow(gguf.GetTensorPointer(info), (uint)info.Type, 0, totalFloats, p);
        return res;
    }

    public void Dispose()
    {
        _subProj.Dispose();
        _outProj.Dispose();
        _softProj.Dispose();
        foreach (var b in _blocks) b.Dispose();
        _gguf.Dispose();
    }
}
