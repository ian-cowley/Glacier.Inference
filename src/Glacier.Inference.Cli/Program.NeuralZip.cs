namespace Glacier.Inference.Cli;

using System;
using System.IO;
using System.Text;
using Glacier.Inference.Compression;
using Glacier.Inference.Engine;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;

public static partial class Program
{
    private static void PrintZipHelp()
    {
        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("glacier-ai zip - Lossless neural compression using deterministic quantized CDFs + RangeEncoder");
        Console.ResetColor();
        Console.WriteLine();
        Console.WriteLine("Usage:");
        Console.WriteLine("  glacier-ai zip <input> <output.gnz> --model <model.gguf> [options]");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  -m, --model <path>                   GGUF model file (required)");
        Console.WriteLine("  --seal <passphrase-env>              Seal .gnz inside GlacierEnvelope (.gpqc) using passphrase from env var");
        Console.WriteLine("  --no-online-temp                     Disable online causal temperature calibration");
        Console.WriteLine("  --precision-bits <8..30>             Override fixed-point CDF precision bits (default: auto >= 256x vocab)");
        Console.WriteLine("  -c, --ctx <len>                      Maximum context sequence length (default: 2048)");
        Console.WriteLine("  --device <id|name>                   Target GPU/CPU");
        Console.WriteLine("  --engine <baremetal|vulkan|directml|cpu|auto> Execution engine (default: auto)");
        Console.WriteLine("  --kv-precision <auto|fp16|fp8|q8_0|q4_0|fp32> KV-cache precision (default: auto)");
    }

    private static void PrintUnzipHelp()
    {
        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("glacier-ai unzip - Lossless neural decompression with BLAKE3 integrity verification");
        Console.ResetColor();
        Console.WriteLine();
        Console.WriteLine("Usage:");
        Console.WriteLine("  glacier-ai unzip <input.gnz> <output> --model <model.gguf> [options]");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  -m, --model <path>                   Exact GGUF model file used during compression (required)");
        Console.WriteLine("  --seal <passphrase-env>              Decrypt sealed .gpqc archive using passphrase from env var");
        Console.WriteLine("  -c, --ctx <len>                      Maximum context sequence length (default: 2048)");
        Console.WriteLine("  --device <id|name>                   Target GPU/CPU");
        Console.WriteLine("  --engine <baremetal|vulkan|directml|cpu|auto> Execution engine (default: auto)");
        Console.WriteLine("  --kv-precision <auto|fp16|fp8|q8_0|q4_0|fp32> KV-cache precision (default: auto)");
    }

    private static void PrintSurprisalHelp()
    {
        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("glacier-ai surprisal - Compute neural bits-per-byte and rank highest-surprisal anomalous lines");
        Console.ResetColor();
        Console.WriteLine();
        Console.WriteLine("Usage:");
        Console.WriteLine("  glacier-ai surprisal <input> --model <model.gguf> [options]");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  -m, --model <path>                   GGUF model file (required)");
        Console.WriteLine("  --top <n>                            Number of highest-surprisal lines to display (default: 10)");
        Console.WriteLine("  -c, --ctx <len>                      Maximum context sequence length (default: 2048)");
        Console.WriteLine("  --device <id|name>                   Target GPU/CPU");
        Console.WriteLine("  --engine <baremetal|vulkan|directml|cpu|auto> Execution engine (default: auto)");
        Console.WriteLine("  --kv-precision <auto|fp16|fp8|q8_0|q4_0|fp32> KV-cache precision (default: auto)");
    }

    private static int RunZip(string[] args)
    {
        if (args.Length == 0 || HasHelpFlag(args))
        {
            PrintZipHelp();
            return args.Length == 0 ? 1 : 0;
        }

        string? inputPath = null;
        string? outputPath = null;
        string? modelPath = null;
        string? sealEnvVar = null;
        int? precisionBits = null;
        bool enableOnlineTemp = true;
        int maxSeqLen = 2048;
        string? device = null;
        string? engineStr = null;
        string? kvPrecisionStr = null;

        for (int i = 0; i < args.Length; i++)
        {
            string flag = args[i];
            if (flag is "-m" or "--model")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                modelPath = val;
            }
            else if (flag == "--seal")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                sealEnvVar = val;
            }
            else if (flag == "--no-online-temp")
            {
                enableOnlineTemp = false;
            }
            else if (flag == "--precision-bits")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val) || !int.TryParse(val, out int bits))
                {
                    Console.Error.WriteLine("[Error] --precision-bits requires an integer in [8, 30].");
                    return 1;
                }
                precisionBits = bits;
            }
            else if (flag is "-c" or "--ctx" or "--context-length")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val) || !int.TryParse(val, out int ctx) || ctx <= 0)
                {
                    Console.Error.WriteLine("[Error] --ctx requires a positive integer.");
                    return 1;
                }
                maxSeqLen = ctx;
            }
            else if (flag == "--device")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                device = val;
            }
            else if (flag is "--engine" or "--backend")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                engineStr = val;
            }
            else if (flag == "--kv-precision")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                kvPrecisionStr = val;
            }
            else if (flag.StartsWith("-", StringComparison.Ordinal))
            {
                Console.Error.WriteLine($"[Error] Unknown option '{flag}' for 'zip'.");
                return 1;
            }
            else if (inputPath == null)
            {
                inputPath = flag;
            }
            else if (outputPath == null)
            {
                outputPath = flag;
            }
            else
            {
                Console.Error.WriteLine($"[Error] Unexpected positional argument '{flag}'.");
                return 1;
            }
        }

        if (string.IsNullOrWhiteSpace(inputPath) || string.IsNullOrWhiteSpace(outputPath) || string.IsNullOrWhiteSpace(modelPath))
        {
            Console.Error.WriteLine("[Error] Usage: glacier-ai zip <input> <output.gnz> --model <model.gguf> [--seal <passphrase-env>]");
            return 1;
        }
        if (!File.Exists(inputPath))
        {
            Console.Error.WriteLine($"[Error] Input file not found: {inputPath}");
            return 1;
        }
        if (!File.Exists(modelPath))
        {
            Console.Error.WriteLine($"[Error] Model file not found: {modelPath}");
            return 1;
        }

        string? sealPassphrase = null;
        if (!string.IsNullOrWhiteSpace(sealEnvVar))
        {
            sealPassphrase = Environment.GetEnvironmentVariable(sealEnvVar);
            if (string.IsNullOrEmpty(sealPassphrase))
            {
                Console.Error.WriteLine($"[Error] Environment variable '{sealEnvVar}' specified by --seal is not set or empty.");
                return 1;
            }
        }

        var engine = ParseEngineOrAuto(engineStr);
        var kvPrecision = ParseKvPrecisionOrAuto(kvPrecisionStr);
        using var session = new InferenceSession(modelPath, maxSeqLen, device, engine, kvPrecision);

        int resolvedPrecision = precisionBits ?? DeterministicCdfQuantizer.ComputeRecommendedPrecisionBits(session.VocabSize);
        var adaptOpts = enableOnlineTemp
            ? new OnlineAdaptationOptions { EnableTemperatureCalibration = true, EnableCacheMixing = false }
            : OnlineAdaptationOptions.Disabled;
        var provider = new NeuralProbabilityProvider(session, resolvedPrecision, adaptOpts, autoResetOnMaxSeqLen: true);

        byte[] payload = File.ReadAllBytes(inputPath);
        string text = Encoding.UTF8.GetString(payload);
        int[] tokens = text.Length == 0 ? Array.Empty<int>() : session.Tokenizer.Encode(text);
        bool useBos = session.Tokenizer.BosTokenId >= 0;

        NeuralZipCompressResult res = NeuralZipArchive.Compress(
            payload,
            tokens,
            provider,
            useBosToken: useBos,
            enableOnlineTemperature: enableOnlineTemp,
            sealPassphrase: sealPassphrase.AsSpan());

        string? outDir = Path.GetDirectoryName(Path.GetFullPath(outputPath));
        if (!string.IsNullOrEmpty(outDir))
        {
            Directory.CreateDirectory(outDir);
        }
        File.WriteAllBytes(outputPath, res.ArchiveBytes);

        Console.WriteLine($"[NeuralZip] Compressed '{inputPath}' -> '{outputPath}'");
        Console.WriteLine($"  Model:       {Path.GetFileName(modelPath)} ({session.ActiveBackend}, Vocab={session.VocabSize:N0}, {res.PrecisionBits}-bit CDF)");
        Console.WriteLine($"  Size:        {res.RawBytes:N0} B -> {res.ArchiveBytes.Length:N0} B ({res.CompressionRatio:F2}x, {res.BitsPerByte:F3} bpb){(res.IsSealed ? $" [Sealed .gpqc; unsealed={res.UnsealedArchiveBytes:N0} B]" : "")}");
        Console.WriteLine($"  Tokens:      {res.TokenCount:N0} @ {res.TokensPerSecond:F1} tok/s ({res.Elapsed.TotalSeconds:F2}s) | Shannon={res.TheoreticalSurprisalBits / Math.Max(1, res.RawBytes):F3} bpb");
        Console.WriteLine($"  BLAKE3:      {Convert.ToHexString(res.Blake3Hash)}");
        return 0;
    }

    private static int RunUnzip(string[] args)
    {
        if (args.Length == 0 || HasHelpFlag(args))
        {
            PrintUnzipHelp();
            return args.Length == 0 ? 1 : 0;
        }

        string? inputPath = null;
        string? outputPath = null;
        string? modelPath = null;
        string? sealEnvVar = null;
        int maxSeqLen = 2048;
        string? device = null;
        string? engineStr = null;
        string? kvPrecisionStr = null;

        for (int i = 0; i < args.Length; i++)
        {
            string flag = args[i];
            if (flag is "-m" or "--model")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                modelPath = val;
            }
            else if (flag == "--seal")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                sealEnvVar = val;
            }
            else if (flag is "-c" or "--ctx" or "--context-length")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val) || !int.TryParse(val, out int ctx) || ctx <= 0)
                {
                    Console.Error.WriteLine("[Error] --ctx requires a positive integer.");
                    return 1;
                }
                maxSeqLen = ctx;
            }
            else if (flag == "--device")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                device = val;
            }
            else if (flag is "--engine" or "--backend")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                engineStr = val;
            }
            else if (flag == "--kv-precision")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                kvPrecisionStr = val;
            }
            else if (flag.StartsWith("-", StringComparison.Ordinal))
            {
                Console.Error.WriteLine($"[Error] Unknown option '{flag}' for 'unzip'.");
                return 1;
            }
            else if (inputPath == null)
            {
                inputPath = flag;
            }
            else if (outputPath == null)
            {
                outputPath = flag;
            }
            else
            {
                Console.Error.WriteLine($"[Error] Unexpected positional argument '{flag}'.");
                return 1;
            }
        }

        if (string.IsNullOrWhiteSpace(inputPath) || string.IsNullOrWhiteSpace(outputPath) || string.IsNullOrWhiteSpace(modelPath))
        {
            Console.Error.WriteLine("[Error] Usage: glacier-ai unzip <input.gnz> <output> --model <model.gguf> [--seal <passphrase-env>]");
            return 1;
        }
        if (!File.Exists(inputPath))
        {
            Console.Error.WriteLine($"[Error] Archive file not found: {inputPath}");
            return 1;
        }
        if (!File.Exists(modelPath))
        {
            Console.Error.WriteLine($"[Error] Model file not found: {modelPath}");
            return 1;
        }

        string? sealPassphrase = null;
        if (!string.IsNullOrWhiteSpace(sealEnvVar))
        {
            sealPassphrase = Environment.GetEnvironmentVariable(sealEnvVar);
            if (string.IsNullOrEmpty(sealPassphrase))
            {
                Console.Error.WriteLine($"[Error] Environment variable '{sealEnvVar}' specified by --seal is not set or empty.");
                return 1;
            }
        }

        byte[] archiveBytes = File.ReadAllBytes(inputPath);
        var engine = ParseEngineOrAuto(engineStr);
        var kvPrecision = ParseKvPrecisionOrAuto(kvPrecisionStr);
        using var session = new InferenceSession(modelPath, maxSeqLen, device, engine, kvPrecision);

        NeuralZipDecompressResult res = NeuralZipArchive.Decompress(
            archiveBytes,
            providerFactory: (precBits, enableTemp) =>
            {
                var opts = enableTemp
                    ? new OnlineAdaptationOptions { EnableTemperatureCalibration = true, EnableCacheMixing = false }
                    : OnlineAdaptationOptions.Disabled;
                return new NeuralProbabilityProvider(session, precBits, opts, autoResetOnMaxSeqLen: true);
            },
            tokenToBytes: tok => session.Tokenizer.GetTokenBytes(tok),
            sealPassphrase: sealPassphrase.AsSpan());

        string? outDir = Path.GetDirectoryName(Path.GetFullPath(outputPath));
        if (!string.IsNullOrEmpty(outDir))
        {
            Directory.CreateDirectory(outDir);
        }
        File.WriteAllBytes(outputPath, res.PayloadBytes);

        Console.WriteLine($"[NeuralZip] Decompressed '{inputPath}' -> '{outputPath}'{(res.WasSealed ? " [Unsealed .gpqc]" : "")}");
        Console.WriteLine($"  Restored:    {res.PayloadBytes.Length:N0} B ({res.TokenCount:N0} tokens @ {res.TokensPerSecond:F1} tok/s, {res.Elapsed.TotalSeconds:F2}s)");
        Console.WriteLine($"  BLAKE3:      {Convert.ToHexString(res.Blake3Hash)} (VERIFIED EXACT)");
        return 0;
    }

    private static int RunSurprisal(string[] args)
    {
        if (args.Length == 0 || HasHelpFlag(args))
        {
            PrintSurprisalHelp();
            return args.Length == 0 ? 1 : 0;
        }

        string? inputPath = null;
        string? modelPath = null;
        int topK = 10;
        int maxSeqLen = 2048;
        string? device = null;
        string? engineStr = null;
        string? kvPrecisionStr = null;

        for (int i = 0; i < args.Length; i++)
        {
            string flag = args[i];
            if (flag is "-m" or "--model")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                modelPath = val;
            }
            else if (flag == "--top")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val) || !int.TryParse(val, out int k) || k <= 0)
                {
                    Console.Error.WriteLine("[Error] --top requires a positive integer.");
                    return 1;
                }
                topK = k;
            }
            else if (flag is "-c" or "--ctx" or "--context-length")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val) || !int.TryParse(val, out int ctx) || ctx <= 0)
                {
                    Console.Error.WriteLine("[Error] --ctx requires a positive integer.");
                    return 1;
                }
                maxSeqLen = ctx;
            }
            else if (flag == "--device")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                device = val;
            }
            else if (flag is "--engine" or "--backend")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                engineStr = val;
            }
            else if (flag == "--kv-precision")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                kvPrecisionStr = val;
            }
            else if (flag.StartsWith("-", StringComparison.Ordinal))
            {
                Console.Error.WriteLine($"[Error] Unknown option '{flag}' for 'surprisal'.");
                return 1;
            }
            else if (inputPath == null)
            {
                inputPath = flag;
            }
            else
            {
                Console.Error.WriteLine($"[Error] Unexpected positional argument '{flag}'.");
                return 1;
            }
        }

        if (string.IsNullOrWhiteSpace(inputPath) || string.IsNullOrWhiteSpace(modelPath))
        {
            Console.Error.WriteLine("[Error] Usage: glacier-ai surprisal <input> --model <model.gguf> [--top 10]");
            return 1;
        }
        if (!File.Exists(inputPath))
        {
            Console.Error.WriteLine($"[Error] Input file not found: {inputPath}");
            return 1;
        }
        if (!File.Exists(modelPath))
        {
            Console.Error.WriteLine($"[Error] Model file not found: {modelPath}");
            return 1;
        }

        var engine = ParseEngineOrAuto(engineStr);
        var kvPrecision = ParseKvPrecisionOrAuto(kvPrecisionStr);
        using var session = new InferenceSession(modelPath, maxSeqLen, device, engine, kvPrecision);

        int precBits = DeterministicCdfQuantizer.ComputeRecommendedPrecisionBits(session.VocabSize);
        var provider = new NeuralProbabilityProvider(session, precBits, OnlineAdaptationOptions.Disabled, autoResetOnMaxSeqLen: true);
        int nlTok = session.Tokenizer.TryGetTokenId("\n", out int resolvedNl) ? resolvedNl : -1;

        string text = File.ReadAllText(inputPath, Encoding.UTF8);
        SurprisalReport report = NeuralZipArchive.AnalyzeLineSurprisal(
            text,
            line => session.Tokenizer.Encode(line),
            provider,
            useBosToken: session.Tokenizer.BosTokenId >= 0,
            newlineTokenId: nlTok,
            topK: topK);

        Console.WriteLine($"[Surprisal] '{inputPath}' ({report.ByteCount:N0} B, {report.TokenCount:N0} tokens @ {report.TokensPerSecond:F1} tok/s)");
        Console.WriteLine($"  Total Surprisal:  {report.TotalBits:F1} bits ({report.BitsPerByte:F3} bpb | {report.ImpliedCompressionRatio:F2}x implied ratio)");
        Console.WriteLine($"  Top {report.TopAnomalousLines.Count} Highest-Surprisal Lines (Anomalies):");
        foreach (var e in report.TopAnomalousLines)
        {
            string preview = e.LineText.Length > 72 ? e.LineText[..72] + "..." : e.LineText;
            Console.WriteLine($"    L{e.LineNumber,-5} {e.BitsPerChar,6:F3} b/ch ({e.SurprisalBits,6:F1} bits) | {preview}");
        }
        return 0;
    }

    private static InferenceEngineType ParseEngineOrAuto(string? engineStr)
    {
        if (string.IsNullOrWhiteSpace(engineStr))
            return InferenceEngineType.Auto;

        return engineStr.ToLowerInvariant() switch
        {
            "auto" => InferenceEngineType.Auto,
            "baremetal" or "cuda" or "hip" or "rocm" => InferenceEngineType.BareMetal,
            "metal" or "apple" or "mps" => InferenceEngineType.Metal,
            "vulkan" => InferenceEngineType.Vulkan,
            "directml" or "d3d12" => InferenceEngineType.DirectML,
            "cpu" => InferenceEngineType.Cpu,
            _ => InferenceEngineType.Auto
        };
    }

    private static KvCachePrecision ParseKvPrecisionOrAuto(string? kvStr)
    {
        if (string.IsNullOrWhiteSpace(kvStr))
            return KvCachePrecision.Auto;

        return kvStr.ToLowerInvariant() switch
        {
            "auto" => KvCachePrecision.Auto,
            "fp16" => KvCachePrecision.Fp16,
            "fp8" => KvCachePrecision.Fp8,
            "q8_0" or "q8" => KvCachePrecision.Q8_0,
            "q4_0" or "q4" => KvCachePrecision.Q4_0,
            "fp32" => KvCachePrecision.Fp32,
            _ => KvCachePrecision.Auto
        };
    }
}
