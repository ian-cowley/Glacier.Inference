namespace Glacier.Inference.Cli;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Kronos;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;

public static partial class Program
{
    private static async Task<int> RunKronosAsync(string[] args)
    {
        if (args.Length == 0 || HasHelpFlag(args))
        {
            PrintKronosHelp();
            return args.Length == 0 ? 1 : 0;
        }

        string sub = args[0].ToLowerInvariant();
        string[] subArgs = args[1..];
        return sub switch
        {
            "serve" => await RunKronosServeAsync(subArgs),
            "bench" => RunKronosBench(subArgs),
            "predict" => RunKronosPredictOnce(subArgs),
            _ => throw new ArgumentException($"Unknown kronos subcommand '{sub}'. Supported: serve, bench, predict.")
        };
    }

    private static void PrintKronosHelp()
    {
        Console.WriteLine("Usage: glacier-ai kronos <serve|bench|predict> [options]");
        Console.WriteLine();
        Console.WriteLine("Subcommands:");
        Console.WriteLine("  serve    Start HTTP prediction server (GET /health, POST /predict matching :5080 API)");
        Console.WriteLine("  bench    Benchmark pure C# Kronos prefill/sampling latency across k_paths and quant modes");
        Console.WriteLine("  predict  Run one-shot prediction (deterministic when --temperature 0)");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  --model-dir <path>      Directory containing Kronos model config.json + model.safetensors");
        Console.WriteLine("  --tokenizer-dir <path>  Directory containing Kronos tokenizer config.json + model.safetensors");
        Console.WriteLine("  --quant <fp32|q8_0>     Linear projection precision (default: q8_0 for serve, fp32 for parity)");
        Console.WriteLine("  --host <ip>             Bind host for serve (default: 0.0.0.0)");
        Console.WriteLine("  --port <port>           Bind port for serve (default: 5080)");
        Console.WriteLine("  --bars <int>            Number of synthetic bars for bench (default: 256)");
        Console.WriteLine("  --pred-len <int>        Forecast horizon bars (default: 5)");
        Console.WriteLine("  --k-paths <int>         Monte Carlo paths (default: 24)");
        Console.WriteLine("  --temperature <float>   Sampling temperature (0 = greedy deterministic)");
        Console.WriteLine("  --top-p <float>         Nucleus sampling threshold (default: 0.9)");
        Console.WriteLine("  --input-json <path>     JSON file matching POST /predict payload for one-shot predict");
    }

    private static (string modelDir, string tokenizerDir, KronosQuantMode quant) ParseKronosModelArgs(string[] args, KronosQuantMode defaultQuant)
    {
        string? modelDir = Environment.GetEnvironmentVariable("GLACIER_KRONOS_MODEL_DIR");
        string? tokDir = Environment.GetEnvironmentVariable("GLACIER_KRONOS_TOKENIZER_DIR");
        KronosQuantMode quant = defaultQuant;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--model-dir" when i + 1 < args.Length:
                    modelDir = args[++i];
                    break;
                case "--tokenizer-dir" when i + 1 < args.Length:
                    tokDir = args[++i];
                    break;
                case "--quant" when i + 1 < args.Length:
                    string qv = args[++i].ToLowerInvariant();
                    quant = qv is "q8" or "q8_0" ? KronosQuantMode.Q8_0 :
                            qv is "fp32" or "f32" ? KronosQuantMode.Fp32 :
                            throw new ArgumentException($"Unsupported --quant '{qv}' (use fp32 or q8_0).");
                    break;
            }
        }

        if (string.IsNullOrWhiteSpace(modelDir) || !Directory.Exists(modelDir))
            throw new DirectoryNotFoundException($"Missing or invalid --model-dir: '{modelDir ?? "(null)"}'.");
        if (string.IsNullOrWhiteSpace(tokDir) || !Directory.Exists(tokDir))
            throw new DirectoryNotFoundException($"Missing or invalid --tokenizer-dir: '{tokDir ?? "(null)"}'.");

        return (modelDir, tokDir, quant);
    }

    private static async Task<int> RunKronosServeAsync(string[] args)
    {
        var (modelDir, tokDir, quant) = ParseKronosModelArgs(args, KronosQuantMode.Q8_0);
        string host = "127.0.0.1";
        int port = 5080;
        string? apiKey = Environment.GetEnvironmentVariable("GLACIER_API_KEY");
        string modelId = "NeoQuasar/Kronos-base";
        string tokenizerId = "NeoQuasar/Kronos-Tokenizer-base";

        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--host" && i + 1 < args.Length) host = args[++i];
            else if (args[i] == "--port" && i + 1 < args.Length)
            {
                if (!int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out int p) || p < 1 || p > 65535)
                    throw new ArgumentException("--port must be between 1 and 65535.");
                port = p;
            }
            else if (args[i] == "--model-id" && i + 1 < args.Length) modelId = args[++i];
            else if (args[i] == "--api-key" && i + 1 < args.Length) apiKey = args[++i];
        }

        if (!IsLoopbackHost(host) && string.IsNullOrWhiteSpace(apiKey))
            throw new InvalidOperationException($"Binding Kronos server to non-loopback host '{host}' requires --api-key or GLACIER_API_KEY.");

        var loadSw = Stopwatch.StartNew();
        using var predictor = KronosPredictor.Load(modelDir, tokDir, quant);
        loadSw.Stop();
        Console.WriteLine($"[Kronos] Loaded pure-C# {modelId} (quant={quant}) in {loadSw.ElapsedMilliseconds} ms.");

        const int MaxCacheEntries = 512;
        const int MaxPredLen = 64;
        const int MaxKPaths = 256;
        const int MaxInputBars = 4096;
        var startedAt = DateTime.UtcNow;
        var cache = new ConcurrentDictionary<string, (DateTime CachedAt, KronosForecastSummary Summary)>(StringComparer.OrdinalIgnoreCase);
        var cacheTtl = TimeSpan.FromHours(6);
        string dtypeLabel = quant == KronosQuantMode.Q8_0 ? "q8_0_simd" : "float32_simd";
        byte[]? apiKeyBytes = string.IsNullOrWhiteSpace(apiKey) ? null : Encoding.UTF8.GetBytes(apiKey);

        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.ClearProviders();
        var app = builder.Build();

        app.MapGet("/health", async (HttpContext ctx) =>
        {
            DateTime now = DateTime.UtcNow;
            foreach (var kv in cache)
            {
                if ((now - kv.Value.CachedAt) >= cacheTtl) cache.TryRemove(kv.Key, out _);
            }
            byte[] json = BuildHealthJson(modelId, tokenizerId, dtypeLabel, cache.Count, Math.Round((now - startedAt).TotalSeconds, 1));
            ctx.Response.ContentType = "application/json";
            await ctx.Response.Body.WriteAsync(json, ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapPost("/predict", async (HttpContext ctx) =>
        {
            if (apiKeyBytes != null)
            {
                string auth = ctx.Request.Headers.Authorization.ToString();
                string token = auth.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase) ? auth[7..].Trim() : string.Empty;
                byte[] tokenBytes = Encoding.UTF8.GetBytes(token);
                if (tokenBytes.Length != apiKeyBytes.Length || !CryptographicOperations.FixedTimeEquals(tokenBytes, apiKeyBytes))
                {
                    ctx.Response.StatusCode = 401;
                    ctx.Response.ContentType = "application/json";
                    await ctx.Response.Body.WriteAsync(BuildDetailErrorJson("Unauthorized."), ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }
            }

            JsonDocument doc;
            try
            {
                doc = await JsonDocument.ParseAsync(ctx.Request.Body, cancellationToken: ctx.RequestAborted).ConfigureAwait(false);
            }
            catch (JsonException)
            {
                ctx.Response.StatusCode = 400;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.Body.WriteAsync(BuildDetailErrorJson("Malformed JSON payload."), ctx.RequestAborted).ConfigureAwait(false);
                return;
            }

            using (doc)
            {
                var root = doc.RootElement;
                if (root.ValueKind != JsonValueKind.Object)
                {
                    ctx.Response.StatusCode = 400;
                    ctx.Response.ContentType = "application/json";
                    await ctx.Response.Body.WriteAsync(BuildDetailErrorJson("Expected JSON object."), ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }

                string ticker;
                int predLen, kPaths;
                double temp, topP;
                bool forceRefresh;
                List<KronosOhlcvBar> bars;
                try
                {
                    ticker = root.TryGetProperty("ticker", out var tEl) && tEl.ValueKind == JsonValueKind.String
                        ? (tEl.GetString() ?? "UNKNOWN").Trim().ToUpperInvariant()
                        : "UNKNOWN";
                    predLen = root.TryGetProperty("pred_len", out var plEl) ? plEl.GetInt32() : 5;
                    kPaths = root.TryGetProperty("k_paths", out var kpEl) ? kpEl.GetInt32() : 24;
                    temp = root.TryGetProperty("temperature", out var tpEl) ? tpEl.GetDouble() : 1.0;
                    topP = root.TryGetProperty("top_p", out var ppEl) ? ppEl.GetDouble() : 0.9;
                    forceRefresh = root.TryGetProperty("force_refresh", out var frEl) && frEl.ValueKind == JsonValueKind.True;

                    if (predLen < 1 || predLen > MaxPredLen || kPaths < 1 || kPaths > MaxKPaths ||
                        !double.IsFinite(temp) || temp < 0.0 || temp > 10.0 ||
                        !double.IsFinite(topP) || topP <= 0.0 || topP > 1.0)
                    {
                        ctx.Response.StatusCode = 400;
                        ctx.Response.ContentType = "application/json";
                        await ctx.Response.Body.WriteAsync(BuildDetailErrorJson($"Parameters out of range (pred_len 1..{MaxPredLen}, k_paths 1..{MaxKPaths}, temperature 0..10, top_p (0,1])."), ctx.RequestAborted).ConfigureAwait(false);
                        return;
                    }

                    if (!root.TryGetProperty("bars", out var barsEl) || barsEl.ValueKind != JsonValueKind.Array)
                    {
                        ctx.Response.StatusCode = 400;
                        ctx.Response.ContentType = "application/json";
                        await ctx.Response.Body.WriteAsync(BuildDetailErrorJson("Missing 'bars' array."), ctx.RequestAborted).ConfigureAwait(false);
                        return;
                    }
                    if (barsEl.GetArrayLength() > MaxInputBars)
                    {
                        ctx.Response.StatusCode = 400;
                        ctx.Response.ContentType = "application/json";
                        await ctx.Response.Body.WriteAsync(BuildDetailErrorJson($"Too many bars (max {MaxInputBars})."), ctx.RequestAborted).ConfigureAwait(false);
                        return;
                    }

                    bars = ParseBarsArray(barsEl);
                }
                catch (Exception ex) when (ex is InvalidOperationException or FormatException or OverflowException or JsonException)
                {
                    ctx.Response.StatusCode = 400;
                    ctx.Response.ContentType = "application/json";
                    await ctx.Response.Body.WriteAsync(BuildDetailErrorJson("Invalid field type or value in JSON payload."), ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }

                var clean = bars.Where(b => b.Close > 0 && b.High > 0 && b.Low > 0 && b.Open > 0).OrderBy(b => b.UnixSeconds).ToList();
                if (clean.Count < 60)
                {
                    ctx.Response.StatusCode = 400;
                    ctx.Response.ContentType = "application/json";
                    await ctx.Response.Body.WriteAsync(BuildDetailErrorJson("Need at least 60 valid OHLC bars"), ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }

                if (clean.Count > 256) clean = clean.GetRange(clean.Count - 256, 256);
                long lastTs = clean[^1].UnixSeconds;
                long minTs = DateTimeOffset.MinValue.ToUnixTimeSeconds();
                long maxTs = DateTimeOffset.MaxValue.ToUnixTimeSeconds();
                if (lastTs < minTs || lastTs > maxTs)
                {
                    ctx.Response.StatusCode = 400;
                    ctx.Response.ContentType = "application/json";
                    await ctx.Response.Body.WriteAsync(BuildDetailErrorJson("Bar timestamp out of range."), ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }

                string asOfDate = DateTimeOffset.FromUnixTimeSeconds(lastTs).UtcDateTime.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
                string cacheKey = $"{ticker}|{asOfDate}:{lastTs}|{predLen}|{kPaths}";

                if (!forceRefresh && cache.TryGetValue(cacheKey, out var hit) && (DateTime.UtcNow - hit.CachedAt) < cacheTtl)
                {
                    ctx.Response.ContentType = "application/json";
                    await ctx.Response.Body.WriteAsync(BuildForecastJson(hit.Summary, cached: true, latencyOverride: 0.2), ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }

                var summary = await Task.Run(
                    () => predictor.Forecast(ticker, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(clean), predLen, kPaths, temp, topP, modelId),
                    ctx.RequestAborted).ConfigureAwait(false);

                DateTime now = DateTime.UtcNow;
                if (cache.Count >= MaxCacheEntries)
                {
                    foreach (var kv in cache)
                    {
                        if ((now - kv.Value.CachedAt) >= cacheTtl) cache.TryRemove(kv.Key, out _);
                    }
                    if (cache.Count >= MaxCacheEntries)
                    {
                        var oldest = cache.OrderBy(kv => kv.Value.CachedAt).FirstOrDefault();
                        if (oldest.Key != null) cache.TryRemove(oldest.Key, out _);
                    }
                }
                cache[cacheKey] = (now, summary);

                ctx.Response.ContentType = "application/json";
                await ctx.Response.Body.WriteAsync(BuildForecastJson(summary, cached: false, latencyOverride: null), ctx.RequestAborted).ConfigureAwait(false);
            }
        });

        Console.WriteLine($"[Kronos] Listening on http://{host}:{port}");
        await app.RunAsync($"http://{host}:{port}").ConfigureAwait(false);
        return 0;
    }

    private static int RunKronosPredictOnce(string[] args)
    {
        var (modelDir, tokDir, quant) = ParseKronosModelArgs(args, KronosQuantMode.Fp32);
        string? inputJson = null;
        int predLen = 5, kPaths = 24;
        double temp = 1.0, topP = 0.9;
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--input-json" && i + 1 < args.Length) inputJson = args[++i];
            else if (args[i] == "--pred-len" && i + 1 < args.Length) predLen = int.Parse(args[++i], CultureInfo.InvariantCulture);
            else if (args[i] == "--k-paths" && i + 1 < args.Length) kPaths = int.Parse(args[++i], CultureInfo.InvariantCulture);
            else if (args[i] == "--temperature" && i + 1 < args.Length) temp = double.Parse(args[++i], CultureInfo.InvariantCulture);
            else if (args[i] == "--top-p" && i + 1 < args.Length) topP = double.Parse(args[++i], CultureInfo.InvariantCulture);
        }

        using var predictor = KronosPredictor.Load(modelDir, tokDir, quant);
        KronosOhlcvBar[] bars;
        string ticker = "SYNTH";
        if (!string.IsNullOrWhiteSpace(inputJson))
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(inputJson));
            var root = doc.RootElement;
            if (root.TryGetProperty("ticker", out var tEl)) ticker = tEl.GetString() ?? "SYNTH";
            if (root.TryGetProperty("pred_len", out var plEl)) predLen = plEl.GetInt32();
            if (root.TryGetProperty("k_paths", out var kpEl)) kPaths = kpEl.GetInt32();
            if (root.TryGetProperty("temperature", out var tpEl)) temp = tpEl.GetDouble();
            if (root.TryGetProperty("top_p", out var ppEl)) topP = ppEl.GetDouble();
            bars = ParseBarsArray(root.GetProperty("bars")).ToArray();
        }
        else
        {
            bars = BuildSyntheticBars(256);
        }

        float[][] paths = predictor.PredictPaths(bars, predLen, kPaths, temp, topP, seed: 42);
        var summary = predictor.Forecast(ticker, bars, predLen, kPaths, temp, topP, seed: 42);

        Console.WriteLine(System.Text.Encoding.UTF8.GetString(BuildPredictCliJson(summary, quant, predLen, paths)));
        return 0;
    }

    private static byte[] BuildHealthJson(string modelId, string tokenizerId, string dtypeLabel, int cacheEntries, double uptimeSec)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("status", "ok");
            w.WriteString("model", modelId);
            w.WriteString("tokenizer", tokenizerId);
            w.WriteString("device", "cpu:avx2");
            w.WriteString("gpu", "Pure C# .NET 10 SIMD (Prefix-Shared KV)");
            w.WriteString("dtype", dtypeLabel);
            w.WriteNumber("vram_allocated_mb", 0.0);
            w.WriteNumber("cache_entries", cacheEntries);
            w.WriteNumber("uptime_sec", uptimeSec);
            w.WriteEndObject();
        }
        return ms.ToArray();
    }

    private static byte[] BuildDetailErrorJson(string detail)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("detail", detail);
            w.WriteEndObject();
        }
        return ms.ToArray();
    }

    private static byte[] BuildForecastJson(KronosForecastSummary summary, bool cached, double? latencyOverride)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("ticker", summary.Ticker);
            w.WriteString("model", summary.ModelId);
            w.WriteString("as_of_date", summary.AsOfDate);
            w.WriteNumber("k_paths", summary.KPaths);
            w.WriteBoolean("cached", cached);
            w.WriteNumber("latency_ms", latencyOverride ?? summary.LatencyMs);
            w.WriteNumber("exp_ret_5d_pct", summary.ExpRet5DPct);
            w.WriteNumber("med_ret_5d_pct", summary.MedRet5DPct);
            w.WriteNumber("prob_up_5d", summary.ProbUp5D);
            w.WriteNumber("p15_mae_5d_pct", summary.P15Mae5DPct);
            w.WriteNumber("p85_mfe_5d_pct", summary.P85Mfe5DPct);
            w.WriteNumber("pred_vol_5d_pct", summary.PredVol5DPct);
            w.WriteNumber("rr_skew", summary.RrSkew);
            w.WriteEndObject();
        }
        return ms.ToArray();
    }

    private static byte[] BuildPredictCliJson(KronosForecastSummary summary, KronosQuantMode quant, int predLen, float[][] paths)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms, new JsonWriterOptions { Indented = true }))
        {
            w.WriteStartObject();
            w.WriteString("ticker", summary.Ticker);
            w.WriteString("quant", quant.ToString());
            w.WriteNumber("pred_len", predLen);
            w.WriteNumber("k_paths", paths.Length);
            w.WriteNumber("latency_ms", summary.LatencyMs);
            w.WriteNumber("exp_ret_5d_pct", summary.ExpRet5DPct);
            w.WriteNumber("med_ret_5d_pct", summary.MedRet5DPct);
            w.WriteNumber("prob_up_5d", summary.ProbUp5D);
            w.WriteNumber("p15_mae_5d_pct", summary.P15Mae5DPct);
            w.WriteNumber("p85_mfe_5d_pct", summary.P85Mfe5DPct);
            w.WriteNumber("pred_vol_5d_pct", summary.PredVol5DPct);
            w.WriteNumber("rr_skew", summary.RrSkew);
            w.WriteStartArray("path0");
            for (int t = 0; t < predLen; t++)
            {
                w.WriteStartObject();
                w.WriteNumber("o", Math.Round(paths[0][t * 6 + 0], 5));
                w.WriteNumber("h", Math.Round(paths[0][t * 6 + 1], 5));
                w.WriteNumber("l", Math.Round(paths[0][t * 6 + 2], 5));
                w.WriteNumber("c", Math.Round(paths[0][t * 6 + 3], 5));
                w.WriteEndObject();
            }
            w.WriteEndArray();
            w.WriteEndObject();
        }
        return ms.ToArray();
    }

    private static int RunKronosBench(string[] args)
    {
        var (modelDir, tokDir, quant) = ParseKronosModelArgs(args, KronosQuantMode.Q8_0);
        int nBars = 256, predLen = 5, kPaths = 24, reps = 5;
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--bars" && i + 1 < args.Length) nBars = int.Parse(args[++i], CultureInfo.InvariantCulture);
            else if (args[i] == "--pred-len" && i + 1 < args.Length) predLen = int.Parse(args[++i], CultureInfo.InvariantCulture);
            else if (args[i] == "--k-paths" && i + 1 < args.Length) kPaths = int.Parse(args[++i], CultureInfo.InvariantCulture);
            else if (args[i] == "--reps" && i + 1 < args.Length) reps = int.Parse(args[++i], CultureInfo.InvariantCulture);
        }

        var loadSw = Stopwatch.StartNew();
        using var predictor = KronosPredictor.Load(modelDir, tokDir, quant);
        loadSw.Stop();

        var bars = BuildSyntheticBars(nBars);
        // Warmup
        _ = predictor.Forecast("BENCH", bars, predLen, kPaths, temperature: 1.0, topP: 0.9, seed: 1);

        var latencies = new double[reps];
        KronosForecastSummary? last = null;
        for (int r = 0; r < reps; r++)
        {
            var sw = Stopwatch.StartNew();
            last = predictor.Forecast("BENCH", bars, predLen, kPaths, temperature: 1.0, topP: 0.9, seed: r + 10);
            sw.Stop();
            latencies[r] = sw.Elapsed.TotalMilliseconds;
        }
        Array.Sort(latencies);
        Console.WriteLine($"Kronos Bench | quant={quant} | load={loadSw.ElapsedMilliseconds}ms | bars={nBars} | pred_len={predLen} | k_paths={kPaths}");
        Console.WriteLine($"  Median Latency: {latencies[reps / 2]:F1} ms | Min: {latencies[0]:F1} ms | Max: {latencies[^1]:F1} ms");
        if (last != null)
            Console.WriteLine($"  Sample Summary: exp_ret={last.ExpRet5DPct:F4}% prob_up={last.ProbUp5D:F4} p15_mae={last.P15Mae5DPct:F4}% p85_mfe={last.P85Mfe5DPct:F4}%");
        return 0;
    }

    private static List<KronosOhlcvBar> ParseBarsArray(JsonElement arr)
    {
        var list = new List<KronosOhlcvBar>(arr.GetArrayLength());
        foreach (var el in arr.EnumerateArray())
        {
            long ts = el.GetProperty("ts").GetInt64();
            double o = el.GetProperty("o").GetDouble();
            double h = el.GetProperty("h").GetDouble();
            double l = el.GetProperty("l").GetDouble();
            double c = el.GetProperty("c").GetDouble();
            double v = el.TryGetProperty("v", out var vEl) ? vEl.GetDouble() : 0.0;
            list.Add(new KronosOhlcvBar(ts, o, h, l, c, v));
        }
        return list;
    }

    private static KronosOhlcvBar[] BuildSyntheticBars(int count)
    {
        var bars = new KronosOhlcvBar[count];
        var start = new DateTimeOffset(2025, 1, 2, 0, 0, 0, TimeSpan.Zero);
        double px = 150.0;
        var dt = start;
        int i = 0;
        while (i < count)
        {
            if (dt.DayOfWeek is not DayOfWeek.Saturday and not DayOfWeek.Sunday)
            {
                double delta = Math.Sin(i * 0.17) * 1.2 + Math.Cos(i * 0.07) * 0.6;
                double o = px;
                double c = Math.Max(10.0, px + delta);
                double h = Math.Max(o, c) + 0.9 + Math.Abs(Math.Sin(i * 0.31)) * 0.8;
                double l = Math.Min(o, c) - 0.9 - Math.Abs(Math.Cos(i * 0.23)) * 0.8;
                double v = 1_500_000 + Math.Abs(Math.Sin(i * 0.13)) * 600_000;
                bars[i++] = new KronosOhlcvBar(dt.ToUnixTimeSeconds(), o, h, l, c, v);
                px = c;
            }
            dt = dt.AddDays(1);
        }
        return bars;
    }
}
