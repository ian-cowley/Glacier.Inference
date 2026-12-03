namespace Glacier.Inference.Kronos;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading.Tasks;

/// <summary>
/// Input OHLCV bar for Kronos inference.
/// </summary>
public readonly record struct KronosOhlcvBar(long UnixSeconds, double Open, double High, double Low, double Close, double Volume);

/// <summary>
/// Aggregated multi-path financial forecast matching <c>kronos_server.py</c> / <c>KronosForecastClient</c>.
/// </summary>
public sealed record KronosForecastSummary(
    string Ticker,
    string ModelId,
    string AsOfDate,
    int KPaths,
    double LatencyMs,
    double ExpRet5DPct,
    double MedRet5DPct,
    double ProbUp5D,
    double P15Mae5DPct,
    double P85Mfe5DPct,
    double PredVol5DPct,
    double RrSkew);

/// <summary>
/// Pure C# <c>KronosPredictor</c> supporting exact deterministic verification and high-speed parallel
/// Monte Carlo sampling with prefix-shared KV caching.
/// </summary>
public sealed class KronosPredictor : IDisposable
{
    public const int DefaultMaxContext = 512;
    public const float DefaultClip = 5.0f;

    public KronosTokenizerModel Tokenizer { get; }
    public KronosTransformerModel Model { get; }
    public KronosQuantMode QuantMode { get; }
    public int MaxContext { get; }
    public float Clip { get; }

    private KronosPredictor(KronosTokenizerModel tokenizer, KronosTransformerModel model, KronosQuantMode quant, int maxContext, float clip)
    {
        Tokenizer = tokenizer;
        Model = model;
        QuantMode = quant;
        MaxContext = maxContext;
        Clip = clip;
    }

    public static KronosPredictor Load(
        string modelDir,
        string tokenizerDir,
        KronosQuantMode quant = KronosQuantMode.Fp32,
        int maxContext = DefaultMaxContext,
        float clip = DefaultClip)
    {
        var tokenizer = KronosTokenizerModel.Load(tokenizerDir, quant);
        var model = KronosTransformerModel.Load(modelDir, quant);
        return new KronosPredictor(tokenizer, model, quant, maxContext, clip);
    }

    /// <summary>
    /// Normalizes OHLCVA bars (zero/missing volume -> amount, per-column mean &amp; population std, clip [-5, 5]).
    /// Returns normalized flattened <c>[n, 6]</c>, column means, and column population stds.
    /// </summary>
    public static void NormalizeBars(
        ReadOnlySpan<KronosOhlcvBar> bars,
        float clip,
        out float[] normalized,
        out double[] mean,
        out double[] std)
    {
        int n = bars.Length;
        normalized = new float[n * 6];
        mean = new double[6];
        std = new double[6];

        var raw = new float[n * 6];
        for (int i = 0; i < n; i++)
        {
            var b = bars[i];
            float o = (float)b.Open;
            float h = (float)b.High;
            float l = (float)b.Low;
            float c = (float)b.Close;
            float v = MathF.Max(0f, (float)b.Volume);
            float amt = v * ((o + h + l + c) * 0.25f);
            int off = i * 6;
            raw[off + 0] = o;
            raw[off + 1] = h;
            raw[off + 2] = l;
            raw[off + 3] = c;
            raw[off + 4] = v;
            raw[off + 5] = amt;
            for (int col = 0; col < 6; col++) mean[col] += raw[off + col];
        }
        for (int col = 0; col < 6; col++) mean[col] /= n;

        for (int i = 0; i < n; i++)
        {
            int off = i * 6;
            for (int col = 0; col < 6; col++)
            {
                double diff = raw[off + col] - mean[col];
                std[col] += diff * diff;
            }
        }
        for (int col = 0; col < 6; col++) std[col] = Math.Sqrt(std[col] / n);

        for (int i = 0; i < n; i++)
        {
            int off = i * 6;
            for (int col = 0; col < 6; col++)
            {
                float z = (float)((raw[off + col] - mean[col]) / (std[col] + 1e-5));
                normalized[off + col] = Math.Clamp(z, -clip, clip);
            }
        }
    }

    public static KronosTimestamp[] BuildFutureWeekdayTimestamps(long lastUnixSeconds, int predLen)
    {
        var dt = DateTimeOffset.FromUnixTimeSeconds(lastUnixSeconds).UtcDateTime;
        var dst = new KronosTimestamp[predLen];
        int written = 0;
        while (written < predLen)
        {
            dt = dt.AddDays(1);
            if (dt.DayOfWeek is DayOfWeek.Saturday or DayOfWeek.Sunday) continue;
            dst[written++] = KronosTimestamp.FromDateTime(dt);
        }
        return dst;
    }

    /// <summary>
    /// Generates <paramref name="kPaths"/> forecast paths of length <paramref name="predLen"/> (each <c>[predLen * 6]</c> denormalized OHLCVA).
    /// When <paramref name="temperature"/> &lt;= 0, runs deterministic greedy decoding across 1 path.
    /// </summary>
    public float[][] PredictPaths(
        ReadOnlySpan<KronosOhlcvBar> bars,
        int predLen = 5,
        int kPaths = 24,
        double temperature = 1.0,
        double topP = 0.9,
        int seed = 0)
    {
        if (bars.Length < 1) throw new ArgumentException("At least 1 bar is required.", nameof(bars));
        if (predLen < 1) throw new ArgumentOutOfRangeException(nameof(predLen));
        if (kPaths < 1) throw new ArgumentOutOfRangeException(nameof(kPaths));

        int winStart = Math.Max(0, bars.Length - 256);
        var windowBars = bars.Slice(winStart);
        int histLen = windowBars.Length;

        NormalizeBars(windowBars, Clip, out float[] normX, out double[] mean, out double[] std);

        var xStamps = new KronosTimestamp[histLen];
        for (int i = 0; i < histLen; i++)
            xStamps[i] = KronosTimestamp.FromUnixSeconds(windowBars[i].UnixSeconds);
        var yStamps = BuildFutureWeekdayTimestamps(windowBars[^1].UnixSeconds, predLen);

        var histS1 = new int[histLen];
        var histS2 = new int[histLen];
        Tokenizer.Encode(normX, histLen, histS1, histS2);

        // Prefix fits completely inside MaxContext when histLen + predLen <= MaxContext (normal 256 + 5 <= 512).
        int ctxTake = Math.Min(histLen, MaxContext);
        ReadOnlySpan<int> ctxS1 = histS1.AsSpan(histLen - ctxTake, ctxTake);
        ReadOnlySpan<int> ctxS2 = histS2.AsSpan(histLen - ctxTake, ctxTake);
        ReadOnlySpan<KronosTimestamp> ctxStamps = xStamps.AsSpan(histLen - ctxTake, ctxTake);

        var modelPrefix = Model.PrefillPrefix(ctxS1, ctxS2, ctxStamps, ctxTake);
        var tokDecPrefix = Tokenizer.PrefillDecoderPrefix(ctxS1, ctxS2, ctxTake);

        bool deterministic = temperature <= 0.0;
        int actualPaths = deterministic ? 1 : kPaths;
        var results = new float[actualPaths][];

        void RunPath(int pIdx)
        {
            var rng = deterministic ? null : new Random(seed != 0 ? HashCode.Combine(seed, pIdx) : Random.Shared.Next());
            int d = Model.Config.DModel;
            int v1 = Model.Config.VocabS1;
            int v2 = Model.Config.VocabS2;
            var pathState = Model.CreatePathState(predLen, ctxTake + predLen);

            var genS1 = new int[predLen];
            var genS2 = new int[predLen];
            var curContext = new float[d];
            var s1Logits = new float[v1];
            var s2Logits = new float[v2];

            // Step 0 uses shared prefix's last token context & s1 logits
            modelPrefix.LastS1Logits.AsSpan().CopyTo(s1Logits);
            modelPrefix.ContextPrefix.AsSpan((ctxTake - 1) * d, d).CopyTo(curContext);

            for (int step = 0; step < predLen; step++)
            {
                if (step > 0)
                {
                    int pos = ctxTake + step - 1;
                    int suffixSlot = step - 1;
                    Model.DecodeS1Step(
                        modelPrefix, pathState,
                        genS1[step - 1], genS2[step - 1], yStamps[step - 1],
                        pos, suffixSlot, curContext, s1Logits);
                }

                int tokS1 = deterministic ? ArgMax(s1Logits) : SampleTopP(s1Logits, temperature, topP, rng!);
                genS1[step] = tokS1;

                Model.DecodeS2WithPrefix(modelPrefix, step == 0 ? null : pathState, ctxTake + step, curContext, tokS1, s2Logits);
                int tokS2 = deterministic ? ArgMax(s2Logits) : SampleTopP(s2Logits, temperature, topP, rng!);
                genS2[step] = tokS2;
            }

            var normPred = new float[predLen * 6];
            Tokenizer.DecodeForecastWithPrefix(tokDecPrefix, genS1, genS2, predLen, normPred);

            var denorm = new float[predLen * 6];
            for (int t = 0; t < predLen; t++)
            {
                int off = t * 6;
                for (int col = 0; col < 6; col++)
                    denorm[off + col] = (float)(normPred[off + col] * (std[col] + 1e-5) + mean[col]);
            }
            results[pIdx] = denorm;
        }

        if (actualPaths == 1)
        {
            RunPath(0);
        }
        else
        {
            Parallel.For(0, actualPaths, RunPath);
        }
        return results;
    }

    /// <summary>
    /// End-to-end prediction matching <c>kronos_server.py</c> summary metrics for <c>KronosForecastClient.cs</c>.
    /// </summary>
    public KronosForecastSummary Forecast(
        string ticker,
        ReadOnlySpan<KronosOhlcvBar> bars,
        int predLen = 5,
        int kPaths = 24,
        double temperature = 1.0,
        double topP = 0.9,
        string modelId = "NeoQuasar/Kronos-base",
        int seed = 0)
    {
        var clean = new List<KronosOhlcvBar>(bars.Length);
        for (int i = 0; i < bars.Length; i++)
        {
            var b = bars[i];
            if (b.Close > 0 && b.High > 0 && b.Low > 0 && b.Open > 0) clean.Add(b);
        }
        if (clean.Count < 60)
            throw new ArgumentException("Need at least 60 valid OHLC bars.", nameof(bars));

        clean.Sort((a, b) => a.UnixSeconds.CompareTo(b.UnixSeconds));
        int skip = Math.Max(0, clean.Count - 256);
        var window = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(clean).Slice(skip);

        var sw = System.Diagnostics.Stopwatch.StartNew();
        float[][] paths = PredictPaths(window, predLen, kPaths, temperature, topP, seed);
        sw.Stop();

        double entryPx = window[^1].Close;
        string asOfDate = DateTimeOffset.FromUnixTimeSeconds(window[^1].UnixSeconds).UtcDateTime.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);

        int m = paths.Length;
        var endRets = new double[m];
        var maes = new double[m];
        var mfes = new double[m];
        var vols = new double[m];

        double sumEnd = 0.0, sumVol = 0.0;
        int upCount = 0;
        for (int p = 0; p < m; p++)
        {
            float[] path = paths[p];
            double minL = double.PositiveInfinity, maxH = double.NegativeInfinity, prevC = entryPx, sumLogSq = 0.0;
            for (int t = 0; t < predLen; t++)
            {
                int off = t * 6;
                double h = Math.Max(1e-6, path[off + 1]);
                double l = Math.Max(1e-6, path[off + 2]);
                double c = Math.Max(1e-6, path[off + 3]);
                if (l < minL) minL = l;
                if (h > maxH) maxH = h;
                double lr = Math.Log(c / prevC);
                sumLogSq += lr * lr;
                prevC = c;
            }
            double er = (prevC / entryPx - 1.0) * 100.0;
            endRets[p] = er;
            if (er > 0.0) upCount++;
            maes[p] = (minL / entryPx - 1.0) * 100.0;
            mfes[p] = (maxH / entryPx - 1.0) * 100.0;
            double pv = Math.Sqrt(sumLogSq) * 100.0;
            vols[p] = pv;
            sumEnd += er;
            sumVol += pv;
        }

        double p15Mae = Percentile(maes, 15.0);
        double p85Mfe = Percentile(mfes, 85.0);
        return new KronosForecastSummary(
            Ticker: ticker.Trim().ToUpperInvariant(),
            ModelId: modelId,
            AsOfDate: asOfDate,
            KPaths: m,
            LatencyMs: Math.Round(sw.Elapsed.TotalMilliseconds, 1),
            ExpRet5DPct: Math.Round(sumEnd / m, 4),
            MedRet5DPct: Math.Round(Percentile(endRets, 50.0), 4),
            ProbUp5D: Math.Round((double)upCount / m, 4),
            P15Mae5DPct: Math.Round(p15Mae, 4),
            P85Mfe5DPct: Math.Round(p85Mfe, 4),
            PredVol5DPct: Math.Round(sumVol / m, 4),
            RrSkew: Math.Round(p85Mfe / Math.Max(0.5, Math.Abs(p15Mae)), 4));
    }

    private static double Percentile(double[] values, double q)
    {
        var copy = (double[])values.Clone();
        Array.Sort(copy);
        if (copy.Length == 1) return copy[0];
        double pos = (q / 100.0) * (copy.Length - 1);
        int lo = (int)Math.Floor(pos);
        int hi = Math.Min(lo + 1, copy.Length - 1);
        double frac = pos - lo;
        return copy[lo] * (1.0 - frac) + copy[hi] * frac;
    }

    private static int ArgMax(ReadOnlySpan<float> logits)
    {
        int best = 0;
        float bestVal = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                best = i;
            }
        }
        return best;
    }

    private static int SampleTopP(ReadOnlySpan<float> logits, double temperature, double topP, Random rng)
    {
        int n = logits.Length;
        float invT = (float)(1.0 / Math.Max(1e-6, temperature));
        var scaled = new float[n];
        float maxL = float.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            float v = logits[i] * invT;
            scaled[i] = v;
            if (v > maxL) maxL = v;
        }

        // Exact softmax over vocabulary (1024 entries), sort descending for nucleus filtering
        var indices = new int[n];
        var probs = new float[n];
        double sumExp = 0.0;
        for (int i = 0; i < n; i++)
        {
            indices[i] = i;
            float e = MathF.Exp(scaled[i] - maxL);
            probs[i] = e;
            sumExp += e;
        }
        float invSum = (float)(1.0 / sumExp);
        for (int i = 0; i < n; i++) probs[i] *= invSum;

        if (topP < 1.0)
        {
            Array.Sort(probs, indices, Comparer<float>.Create((a, b) => b.CompareTo(a)));
            double cum = 0.0;
            int keep = 0;
            for (int i = 0; i < n; i++)
            {
                cum += probs[i];
                keep = i + 1;
                if (cum > topP && i >= 0) break;
            }
            double keptSum = 0.0;
            for (int i = 0; i < keep; i++) keptSum += probs[i];
            double r = rng.NextDouble() * keptSum;
            double acc = 0.0;
            for (int i = 0; i < keep; i++)
            {
                acc += probs[i];
                if (acc >= r) return indices[i];
            }
            return indices[keep - 1];
        }

        double rAll = rng.NextDouble();
        double accAll = 0.0;
        for (int i = 0; i < n; i++)
        {
            accAll += probs[i];
            if (accAll >= rAll) return i;
        }
        return n - 1;
    }

    public void Dispose()
    {
        Tokenizer.Dispose();
        Model.Dispose();
    }
}
