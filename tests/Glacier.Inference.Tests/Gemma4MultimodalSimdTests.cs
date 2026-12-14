namespace Glacier.Inference.Tests;

using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using Glacier.Inference.Embedding;
using Glacier.Inference.Gguf;
using Xunit;
using Xunit.Abstractions;

[Collection("SequentialGpu")]
public unsafe sealed class Gemma4MultimodalSimdTests
{
    private readonly ITestOutputHelper _output;

    public Gemma4MultimodalSimdTests(ITestOutputHelper output) => _output = output;

    private static double ComputeCosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        if (na <= 1e-18 || nb <= 1e-18) return 0.0;
        return dot / Math.Sqrt(na * nb);
    }

    private static double ComputeByteCosine(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        Assert.Equal(a.Length, b.Length);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double fa = a[i], fb = b[i];
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
        return dot / Math.Sqrt(na * nb);
    }

    // ------------------------------------------------------------------ Scalar Oracles (Pre-Wave-3 Reference)

    private static byte[] ResizeBicubicScalarOracle(byte[] srcArr, int sw, int sh, int dw, int dh)
    {
        static double Cubic(double x)
        {
            const double a = -0.5;
            x = Math.Abs(x);
            if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
            return 0.0;
        }

        static (int[] start, int[] count, double[][] w) Coeffs(int inSize, int outSize)
        {
            double scale = (double)inSize / outSize;
            double filterScale = Math.Max(scale, 1.0);
            double support = 2.0 * filterScale;
            var starts = new int[outSize];
            var counts = new int[outSize];
            var ws = new double[outSize][];
            for (int i = 0; i < outSize; i++)
            {
                double center = (i + 0.5) * scale;
                int xmin = Math.Max(0, (int)(center - support + 0.5));
                int xmax = Math.Min(inSize, (int)(center + support + 0.5));
                int n = xmax - xmin;
                var w = new double[n];
                double sum = 0.0;
                for (int j = 0; j < n; j++) { w[j] = Cubic((j + xmin - center + 0.5) / filterScale); sum += w[j]; }
                if (sum != 0) for (int j = 0; j < n; j++) w[j] /= sum;
                starts[i] = xmin; counts[i] = n; ws[i] = w;
            }
            return (starts, counts, ws);
        }

        static byte Clip(double v) => (byte)Math.Clamp((int)Math.Round(v, MidpointRounding.AwayFromZero), 0, 255);

        var (hx0, hxn, hw) = Coeffs(sw, dw);
        var (vy0, vyn, vw) = Coeffs(sh, dh);
        var tmp = new byte[sh * dw * 3];
        Parallel.For(0, sh, y =>
        {
            for (int x = 0; x < dw; x++)
                for (int c = 0; c < 3; c++)
                {
                    double acc = 0; var w = hw[x]; int s = hx0[x];
                    for (int j = 0; j < hxn[x]; j++) acc += w[j] * srcArr[(y * sw + s + j) * 3 + c];
                    tmp[(y * dw + x) * 3 + c] = Clip(acc);
                }
        });
        var dst = new byte[dh * dw * 3];
        Parallel.For(0, dh, y =>
        {
            var w = vw[y]; int s = vy0[y];
            for (int x = 0; x < dw; x++)
                for (int c = 0; c < 3; c++)
                {
                    double acc = 0;
                    for (int j = 0; j < vyn[y]; j++) acc += w[j] * tmp[((s + j) * dw + x) * 3 + c];
                    dst[(y * dw + x) * 3 + c] = Clip(acc);
                }
        });
        return dst;
    }

    private static float[] ExtractLogMelScalarOracle(ReadOnlySpan<float> audio)
    {
        const int leftPad = 160, windowSize = 320, hopSize = 160, fftSize = 512, fftBins = 257, melBins = 128;
        int totalLen = audio.Length + leftPad;
        int nFrames = (totalLen - 321) / hopSize + 1;
        var padded = new float[totalLen];
        audio.CopyTo(padded.AsSpan(leftPad));

        var window = new float[windowSize];
        for (int n = 0; n < windowSize; n++)
            window[n] = (float)(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * n / windowSize));

        static double HzToMel(double hz) => 2595.0 * Math.Log10(1.0 + hz / 700.0);
        static double MelToHz(double mel) => 700.0 * (Math.Pow(10.0, mel / 2595.0) - 1.0);
        double melMin = HzToMel(0.0), melMax = HzToMel(8000.0);
        var hzPoints = new double[melBins + 2];
        for (int i = 0; i < melBins + 2; i++) hzPoints[i] = MelToHz(melMin + (melMax - melMin) * i / (melBins + 1));
        var melFilters = new float[fftBins, melBins];
        for (int i = 0; i < melBins; i++)
        {
            double lo = hzPoints[i], mid = hzPoints[i + 1], hi = hzPoints[i + 2];
            for (int k = 0; k < fftBins; k++)
            {
                double f = 8000.0 * k / (fftBins - 1);
                if (f >= lo && f <= mid) melFilters[k, i] = (float)((f - lo) / (mid - lo));
                else if (f >= mid && f <= hi) melFilters[k, i] = (float)((hi - f) / (hi - mid));
            }
        }

        var cosTable = new float[fftSize / 2];
        var sinTable = new float[fftSize / 2];
        for (int i = 0; i < fftSize / 2; i++)
        {
            double angle = -2.0 * Math.PI * i / fftSize;
            cosTable[i] = (float)Math.Cos(angle);
            sinTable[i] = (float)Math.Sin(angle);
        }

        var logMel = new float[nFrames * melBins];
        Parallel.For(0, nFrames, fr =>
        {
            int start = fr * hopSize;
            var re = new float[fftSize];
            var im = new float[fftSize];
            for (int n = 0; n < windowSize; n++) re[n] = padded[start + n] * window[n];

            int j = 0;
            for (int i = 0; i < fftSize - 1; i++)
            {
                if (i < j) { (re[i], re[j]) = (re[j], re[i]); (im[i], im[j]) = (im[j], im[i]); }
                int k = fftSize >> 1;
                while (k <= j) { j -= k; k >>= 1; }
                j += k;
            }
            for (int len = 2; len <= fftSize; len <<= 1)
            {
                int half = len >> 1, step = fftSize / len;
                for (int i = 0; i < fftSize; i += len)
                    for (int k = 0; k < half; k++)
                    {
                        float c = cosTable[k * step], s = sinTable[k * step];
                        float tr = re[i + half + k] * c - im[i + half + k] * s;
                        float ti = re[i + half + k] * s + im[i + half + k] * c;
                        re[i + half + k] = re[i + k] - tr;
                        im[i + half + k] = im[i + k] - ti;
                        re[i + k] += tr;
                        im[i + k] += ti;
                    }
            }

            Span<float> mag = stackalloc float[fftBins];
            for (int k = 0; k < fftBins; k++) mag[k] = MathF.Sqrt(re[k] * re[k] + im[k] * im[k]);

            int outOff = fr * melBins;
            for (int m = 0; m < melBins; m++)
            {
                double sum = 0.0;
                for (int k = 0; k < fftBins; k++) sum += (double)mag[k] * melFilters[k, m];
                logMel[outOff + m] = MathF.Log((float)sum + 1e-3f);
            }
        });
        return logMel;
    }

    // ------------------------------------------------------------------ 1. Bicubic Resize SIMD Parity & Speedup

    [Fact]
    public void Gemma4ImagePreprocessor_ResizeBicubic_SimdMatchesScalarOracleAndAccelerates()
    {
        const int sw = 1024, sh = 768, dw = 768, dh = 576;
        var src = new byte[sw * sh * 3];
        var rng = new Random(101);
        rng.NextBytes(src);

        // Warmup JIT
        byte[] refOut = ResizeBicubicScalarOracle(src, sw, sh, dw, dh);
        byte[] simdOut = Gemma4ImagePreprocessor.ResizeBicubic(src, sw, sh, dw, dh);

        Assert.Equal(refOut.Length, simdOut.Length);
        int maxByteDiff = 0;
        for (int i = 0; i < refOut.Length; i++)
            maxByteDiff = Math.Max(maxByteDiff, Math.Abs(refOut[i] - simdOut[i]));
        double cos = ComputeByteCosine(refOut, simdOut);

        const int iters = 3;
        var swScalar = Stopwatch.StartNew();
        for (int it = 0; it < iters; it++) _ = ResizeBicubicScalarOracle(src, sw, sh, dw, dh);
        swScalar.Stop();

        var swSimd = Stopwatch.StartNew();
        for (int it = 0; it < iters; it++) _ = Gemma4ImagePreprocessor.ResizeBicubic(src, sw, sh, dw, dh);
        swSimd.Stop();

        double scalarMs = swScalar.Elapsed.TotalMilliseconds / iters;
        double simdMs = swSimd.Elapsed.TotalMilliseconds / iters;
        double speedup = scalarMs / Math.Max(simdMs, 1e-6);

        _output.WriteLine($"[Gemma4 Bicubic {sw}x{sh}->{dw}x{dh}] Scalar={scalarMs:F2} ms, Simd={simdMs:F2} ms, Speedup={speedup:F2}x, MaxByteDiff={maxByteDiff}, Cos={cos:F8}");
        Assert.True(maxByteDiff <= 1, $"Expected PIL bicubic SIMD parity <= 1 LSB, got {maxByteDiff}.");
        Assert.True(cos >= 0.99999, $"Expected bicubic cosine >= 0.99999, got {cos:F6}.");
        Assert.True(simdMs < scalarMs, $"Expected SIMD bicubic ({simdMs:F2} ms) < scalar ({scalarMs:F2} ms).");
    }

    // ------------------------------------------------------------------ 2. Log-Mel FFT/Mel SIMD+SgemmNT Parity & Speedup

    [Fact]
    public void Gemma4AudioPreprocessor_ExtractLogMel_SimdSgemmMatchesScalarOracleAndAccelerates()
    {
        // 5 seconds at 16 kHz = 80,000 samples -> 499 frames x 128 bins
        const int sampleCount = 16000 * 5;
        var audio = new float[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            float t = i / 16000f;
            float f = 180f + 900f * (t / 5f);
            audio[i] = 0.45f * MathF.Sin(2f * MathF.PI * f * t)
                     + 0.25f * MathF.Sin(2f * MathF.PI * 1450f * t)
                     + 0.10f * MathF.Cos(2f * MathF.PI * 3800f * t);
        }

        // Warmup JIT
        float[] refMel = ExtractLogMelScalarOracle(audio);
        float[] simdMel = Gemma4AudioPreprocessor.ExtractLogMel(audio);

        Assert.Equal(refMel.Length, simdMel.Length);
        float maxAbs = 0f;
        float maxLinearMelErr = 0f;
        for (int i = 0; i < refMel.Length; i++)
        {
            Assert.True(float.IsFinite(simdMel[i]));
            maxAbs = MathF.Max(maxAbs, MathF.Abs(refMel[i] - simdMel[i]));
            // Undo ln(mel + 1e-3) to measure true pre-log FFT+SgemmNT mel filterbank accuracy
            // (near silent bins mel ~= 0, d/dx ln(x + 1e-3) = 1000 amplifies 1e-6 FP32 FMA rounding to ~1e-3)
            float linDiff = MathF.Abs(MathF.Exp(refMel[i]) - MathF.Exp(simdMel[i]));
            maxLinearMelErr = MathF.Max(maxLinearMelErr, linDiff);
        }
        double cos = ComputeCosine(refMel, simdMel);

        const int iters = 5;
        var swScalar = Stopwatch.StartNew();
        for (int it = 0; it < iters; it++) _ = ExtractLogMelScalarOracle(audio);
        swScalar.Stop();

        var swSimd = Stopwatch.StartNew();
        for (int it = 0; it < iters; it++) _ = Gemma4AudioPreprocessor.ExtractLogMel(audio);
        swSimd.Stop();

        double scalarMs = swScalar.Elapsed.TotalMilliseconds / iters;
        double simdMs = swSimd.Elapsed.TotalMilliseconds / iters;
        double speedup = scalarMs / Math.Max(simdMs, 1e-6);

        _output.WriteLine($"[Gemma4 LogMel 5s/{refMel.Length / 128}f] Scalar={scalarMs:F2} ms, Simd+SgemmNT={simdMs:F2} ms, Speedup={speedup:F2}x, MaxLinearMelErr={maxLinearMelErr:E3}, MaxLogAbsErr={maxAbs:E3}, Cos={cos:F8}");
        Assert.True(maxLinearMelErr < 5e-5f, $"Expected pre-log FFT+SgemmNT mel error < 5e-5, got {maxLinearMelErr:E3}.");
        Assert.True(maxAbs < 5e-3f, $"Expected LogMel SIMD+SgemmNT MaxLogAbsErr < 5e-3, got {maxAbs:E3}.");
        Assert.True(cos >= 0.99999, $"Expected LogMel cosine >= 0.99999, got {cos:F6}.");
        Assert.True(simdMs < scalarMs, $"Expected SIMD+SgemmNT LogMel ({simdMs:F2} ms) < scalar ({scalarMs:F2} ms).");
    }

    // ------------------------------------------------------------------ 3. Live Real-Weight Vision Tower Parity & Benchmark

    [EmbeddingGemma2VisionFact]
    public void Gemma4VisionTower_RealWeights_PatchEmbedParityAndLiveIngestionBenchmark()
    {
        string modelPath = EmbeddingGemma2ModelLocator.Path!;
        string mmprojPath = EmbeddingGemma2MmprojLocator.Path!;

        // Deterministic synthetic 224x224 RGB image
        const int w = 224, h = 224;
        var rgb = new byte[w * h * 3];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int idx = (y * w + x) * 3;
                rgb[idx + 0] = (byte)(30 + (x * 200) / w);
                rgb[idx + 1] = (byte)(40 + (y * 180) / h);
                rgb[idx + 2] = (byte)(128 + (int)(80 * MathF.Sin((x + y) * 0.05f)));
            }

        var swPrep = Stopwatch.StartNew();
        float[] patches = Gemma4ImagePreprocessor.Preprocess(rgb, w, h, Gemma4ImagePreprocessor.DefaultMaxSoftTokens, out int gh, out int gw);
        swPrep.Stop();
        int pCount = gh * gw;
        const int hidden = 768;

        // 1. Verify SgemmNT PatchEmbed against exact scalar reference on real v.patch_embd.weight + v.position_embd.weight
        using (var mmproj = GgufFile.Open(mmprojPath))
        using (var tower = new Gemma4VisionTower(mmproj))
        {
            var pe = mmproj.Tensors["v.patch_embd.weight"];
            float* rawW = (float*)mmproj.GetTensorPointer(pe);
            var patchW = new float[hidden * hidden];
            for (int o = 0; o < hidden; o++)
                for (int c = 0; c < 3; c++)
                    for (int py = 0; py < 16; py++)
                        for (int px = 0; px < 16; px++)
                            patchW[o * hidden + (py * 16 + px) * 3 + c] = rawW[(((long)o * 3 + c) * 16 + py) * 16 + px];

            var pt = mmproj.Tensors["v.position_embd.weight"];
            float* posX = (float*)mmproj.GetTensorPointer(pt);
            float* posY = posX + 10240L * hidden;

            var xSigned = new float[patches.Length];
            for (int i = 0; i < xSigned.Length; i++) xSigned[i] = 2f * patches[i] - 1f;

            var scalarPatchOut = new float[pCount * hidden];
            var swScalarPatch = Stopwatch.StartNew();
            nint ipxPos = (nint)posX, ipyPos = (nint)posY;
            Parallel.For(0, pCount, t =>
            {
                int col = t % gw, row = t / gw;
                float* ax = (float*)ipxPos + (long)col * hidden;
                float* ay = (float*)ipyPos + (long)row * hidden;
                int xBase = t * hidden;
                for (int o = 0; o < hidden; o++)
                {
                    double acc = 0.0;
                    int wBase = o * hidden;
                    for (int k = 0; k < hidden; k++) acc += (double)xSigned[xBase + k] * patchW[wBase + k];
                    scalarPatchOut[xBase + o] = (float)acc + ax[o] + ay[o];
                }
            });
            swScalarPatch.Stop();

            var trace = new Gemma4VisionTower.Trace();
            var swTower = Stopwatch.StartNew();
            float[] soft = tower.Encode(patches, gh, gw, trace);
            swTower.Stop();

            Assert.NotNull(trace.PatchEmbed);
            double patchCos = ComputeCosine(scalarPatchOut, trace.PatchEmbed!);
            float maxPatchErr = 0f;
            for (int i = 0; i < scalarPatchOut.Length; i++)
                maxPatchErr = MathF.Max(maxPatchErr, MathF.Abs(scalarPatchOut[i] - trace.PatchEmbed![i]));

            _output.WriteLine($"[Gemma4 Vision Real mmproj ({gh}x{gw}={pCount} patches)] Prep={swPrep.ElapsedMilliseconds}ms, ScalarPatchOnly={swScalarPatch.ElapsedMilliseconds}ms, FullTower16L={swTower.ElapsedMilliseconds}ms, PatchCos={patchCos:F8}, MaxPatchErr={maxPatchErr:E3}");
            Assert.True(patchCos >= 0.9999, $"Real mmproj Vision PatchEmbed cosine {patchCos:F6} < 0.9999.");
            Assert.True(soft.Length == (pCount / 9) * 512);
            Assert.All(soft, v => Assert.True(float.IsFinite(v)));
        }

        // 2. End-to-end live EmbeddingGemma2Model image embedding (and HF golden check if fixture present)
        using var model = EmbeddingGemma2Model.Load(modelPath, new EmbeddingGemma2Options { Device = EmbeddingDevice.Cpu });
        model.AttachMultimodalProjector(mmprojPath);

        string goldenInputPath = Path.Combine(AppContext.BaseDirectory, "TestData", "vision", "img224x224_input.u8");
        string goldenJsonPath = Path.Combine(AppContext.BaseDirectory, "TestData", "vision", "embeddings.json");
        byte[] evalRgb = File.Exists(goldenInputPath) ? File.ReadAllBytes(goldenInputPath) : rgb;

        var swE2e = Stopwatch.StartNew();
        float[] emb1 = model.EmbedImage(evalRgb, 224, 224);
        swE2e.Stop();
        float[] emb2 = model.EmbedImage(evalRgb, 224, 224);

        Assert.Equal(768, emb1.Length);
        Assert.InRange(emb1.Sum(v => v * v), 0.999f, 1.001f);
        Assert.True(ComputeCosine(emb1, emb2) >= 0.99999);

        if (File.Exists(goldenInputPath) && File.Exists(goldenJsonPath))
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(goldenJsonPath));
            float[] gold = doc.RootElement.GetProperty("img224x224").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            double goldCos = ComputeCosine(emb1, gold);
            _output.WriteLine($"[Gemma4 Vision E2E Live CPU] Elapsed={swE2e.ElapsedMilliseconds}ms, CosVsHfGolden={goldCos:F6}");
            Assert.True(goldCos > 0.99, $"Live Vision E2E cosine vs HF golden {goldCos:F5} <= 0.99.");
        }
        else
        {
            _output.WriteLine($"[Gemma4 Vision E2E Live CPU] Elapsed={swE2e.ElapsedMilliseconds}ms");
        }
    }

    // ------------------------------------------------------------------ 4. Live Real-Weight Audio Tower Parity & Benchmark

    [EmbeddingGemma2VisionFact]
    public void Gemma4AudioTower_RealWeights_SubsampleParitySpeedupAndLiveIngestionBenchmark()
    {
        string modelPath = EmbeddingGemma2ModelLocator.Path!;
        string mmprojPath = EmbeddingGemma2MmprojLocator.Path!;

        // 2 seconds of 16 kHz speech-band signal (or golden audio_input.f32 if present)
        string audioFixturePath = Path.Combine(AppContext.BaseDirectory, "TestData", "multimodal", "audio_input.f32");
        float[] audio;
        if (File.Exists(audioFixturePath))
        {
            byte[] raw = File.ReadAllBytes(audioFixturePath);
            audio = new float[raw.Length / 4];
            Buffer.BlockCopy(raw, 0, audio, 0, raw.Length);
        }
        else
        {
            audio = new float[16000 * 2];
            for (int i = 0; i < audio.Length; i++)
                audio[i] = 0.5f * MathF.Sin(2f * MathF.PI * 440f * i / 16000f);
        }

        float[] logMel = Gemma4AudioPreprocessor.ExtractLogMel(audio);
        int numFrames = logMel.Length / Gemma4AudioPreprocessor.MelBins;

        // 1. Direct scalar Subsample Conv0+LN0+Conv1+LN1 oracle vs SIMD+SgemmNT Subsample on real mmproj weights
        using (var mmproj = GgufFile.Open(mmprojPath))
        using (var tower = new Gemma4AudioTower(mmproj))
        {
            float[] LoadFloats(string name, int count)
            {
                var info = mmproj.Tensors[name];
                var arr = new float[count];
                fixed (float* p = arr)
                    Gemma2Tensors.DequantRow(mmproj.GetTensorPointer(info), (uint)info.Type, 0, count, p);
                return arr;
            }

            float[] w0 = LoadFloats("a.conv1d.0.weight", 128 * 9);
            float[] ln0 = LoadFloats("a.conv1d.0.norm.weight", 128);
            float[] w1 = LoadFloats("a.conv1d.1.weight", 32 * 128 * 9);
            float[] ln1 = LoadFloats("a.conv1d.1.norm.weight", 32);

            // Warmup SIMD Subsample
            float[] simdSub = tower.Subsample(logMel, numFrames, out int tSub);

            var swScalarSub = Stopwatch.StartNew();
            int t1 = (numFrames - 1) / 2 + 1;
            const int f1 = 64;
            var c0 = new float[t1 * f1 * 128];
            Parallel.For(0, t1, yt =>
            {
                int inT = yt * 2;
                for (int xf = 0; xf < f1; xf++)
                {
                    int inF = xf * 2;
                    for (int oc = 0; oc < 128; oc++)
                    {
                        double sum = 0;
                        for (int ky = 0; ky < 3; ky++)
                        {
                            int pt = inT - 1 + ky;
                            if (pt < 0 || pt >= numFrames) continue;
                            for (int kx = 0; kx < 3; kx++)
                            {
                                int pf = inF - 1 + kx;
                                if (pf < 0 || pf >= 128) continue;
                                sum += (double)logMel[pt * 128 + pf] * w0[(oc * 3 + ky) * 3 + kx];
                            }
                        }
                        c0[(yt * f1 + xf) * 128 + oc] = (float)sum;
                    }
                }
            });
            for (int i = 0; i < t1 * f1; i++)
            {
                int b = i * 128;
                double mean = 0; for (int c = 0; c < 128; c++) mean += c0[b + c]; mean /= 128.0;
                double v = 0; for (int c = 0; c < 128; c++) { double d = c0[b + c] - mean; v += d * d; }
                float inv = (float)(1.0 / Math.Sqrt(v / 128.0 + 1e-6f));
                for (int c = 0; c < 128; c++) c0[b + c] = Math.Max(0f, (float)((c0[b + c] - mean) * inv) * ln0[c]);
            }
            int t2 = (t1 - 1) / 2 + 1;
            const int f2 = 32;
            var c1 = new float[t2 * f2 * 32];
            Parallel.For(0, t2, yt =>
            {
                int inT = yt * 2;
                for (int xf = 0; xf < f2; xf++)
                {
                    int inF = xf * 2;
                    for (int oc = 0; oc < 32; oc++)
                    {
                        double sum = 0;
                        for (int ic = 0; ic < 128; ic++)
                            for (int ky = 0; ky < 3; ky++)
                            {
                                int pt = inT - 1 + ky;
                                if (pt < 0 || pt >= t1) continue;
                                for (int kx = 0; kx < 3; kx++)
                                {
                                    int pf = inF - 1 + kx;
                                    if (pf < 0 || pf >= f1) continue;
                                    sum += (double)c0[(pt * f1 + pf) * 128 + ic] * w1[((oc * 128 + ic) * 3 + ky) * 3 + kx];
                                }
                            }
                        c1[(yt * f2 + xf) * 32 + oc] = (float)sum;
                    }
                }
            });
            for (int i = 0; i < t2 * f2; i++)
            {
                int b = i * 32;
                double mean = 0; for (int c = 0; c < 32; c++) mean += c1[b + c]; mean /= 32.0;
                double v = 0; for (int c = 0; c < 32; c++) { double d = c1[b + c] - mean; v += d * d; }
                float inv = (float)(1.0 / Math.Sqrt(v / 32.0 + 1e-6f));
                for (int c = 0; c < 32; c++) c1[b + c] = Math.Max(0f, (float)((c1[b + c] - mean) * inv) * ln1[c]);
            }
            using var subProj = Gemma2Linear.Load(mmproj, "a.input_projection.weight", 1024, 1024);
            var scalarSub = new float[t2 * 1024];
            fixed (float* pc1 = c1, pso = scalarSub) subProj.MatMul(pc1, t2, pso);
            swScalarSub.Stop();

            var swSimdSub = Stopwatch.StartNew();
            simdSub = tower.Subsample(logMel, numFrames, out tSub);
            swSimdSub.Stop();

            Assert.Equal(t2, tSub);
            double subCos = ComputeCosine(scalarSub, simdSub);
            float maxSubErr = 0f;
            for (int i = 0; i < scalarSub.Length; i++)
                maxSubErr = MathF.Max(maxSubErr, MathF.Abs(scalarSub[i] - simdSub[i]));

            double subSpeedup = swScalarSub.Elapsed.TotalMilliseconds / Math.Max(swSimdSub.Elapsed.TotalMilliseconds, 1e-6);
            _output.WriteLine($"[Gemma4 Audio Subsample ({numFrames}f->{tSub}t)] Scalar={swScalarSub.Elapsed.TotalMilliseconds:F2} ms, SgemmNT+Simd={swSimdSub.Elapsed.TotalMilliseconds:F2} ms, Speedup={subSpeedup:F2}x, Cos={subCos:F8}, MaxErr={maxSubErr:E3}");
            Assert.True(subCos >= 0.9999, $"Real mmproj Audio Subsample cosine {subCos:F6} < 0.9999.");
            Assert.True(swSimdSub.ElapsedTicks < swScalarSub.ElapsedTicks, "Expected SgemmNT+Simd Subsample to beat scalar Subsample.");
        }

        // 2. End-to-end live EmbeddingGemma2Model audio embedding
        using var model = EmbeddingGemma2Model.Load(modelPath, new EmbeddingGemma2Options { Device = EmbeddingDevice.Cpu });
        model.AttachMultimodalProjector(mmprojPath);

        var swE2e = Stopwatch.StartNew();
        float[] emb1 = model.EmbedAudio(audio);
        swE2e.Stop();
        float[] emb2 = model.EmbedAudio(audio);

        Assert.Equal(768, emb1.Length);
        Assert.InRange(emb1.Sum(v => v * v), 0.999f, 1.001f);
        Assert.True(ComputeCosine(emb1, emb2) >= 0.99999);

        string goldenJsonPath = Path.Combine(AppContext.BaseDirectory, "TestData", "multimodal", "embeddings.json");
        if (File.Exists(audioFixturePath) && File.Exists(goldenJsonPath))
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(goldenJsonPath));
            float[] gold = doc.RootElement.GetProperty("audio").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            double goldCos = ComputeCosine(emb1, gold);
            _output.WriteLine($"[Gemma4 Audio E2E Live CPU] Elapsed={swE2e.ElapsedMilliseconds}ms, CosVsHfGolden={goldCos:F6}");
            Assert.True(goldCos > 0.985, $"Live Audio E2E cosine vs HF golden {goldCos:F5} <= 0.985.");
        }
        else
        {
            _output.WriteLine($"[Gemma4 Audio E2E Live CPU] Elapsed={swE2e.ElapsedMilliseconds}ms");
        }
    }
}
