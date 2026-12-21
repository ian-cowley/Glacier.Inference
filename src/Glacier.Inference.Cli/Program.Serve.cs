namespace Glacier.Inference.Cli;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Net.Http.Json;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Glacier.Inference.Config;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Embedding;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;
using Glacier.Media;
using Glacier.Media.Audio;
using Glacier.Media.Audio.Kitten;
using Glacier.Media.Image.Gguf;
using Glacier.Media.Video;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Server;

public static partial class Program
{
    private static readonly ConditionalWeakTable<InferenceSession, SemaphoreSlim> s_sessionLocks = new();

    private static async Task<int> RunServeAsync(string[] args)
    {
        if (args.Length == 0 || HasHelpFlag(args))
        {
            PrintServeHelp();
            return args.Length == 0 ? 1 : 0;
        }

        string? modelPath = null;
        int port = 11434;
        string host = "127.0.0.1";
        string? apiKey = Environment.GetEnvironmentVariable("GLACIER_API_KEY");
        string? device = null;
        string? engineStr = null;
        string? kvPrecisionStr = null;
        string? split = null;
        string? pleIoStr = null;
        double? hostArenaGib = null;
        bool? tieredMoeOverride = null;
        int maxSeqLen = DefaultServeContextLength;
        bool userSpecifiedCtx = false;
        bool userSpecifiedKv = false;
        bool mmprojCpu = false;
        int defaultMaxThinkTokens = ReasoningBudgetPolicy.AutoBudgetSentinel;
        bool? defaultEnableThinking = null;
        bool enableSleepMemory = false;
        int sleepBudget = 400;
        string? sleepCheckpointPath = null;
        int? totalBlocks = null;
        int? maxBatch = null;
        string? speculativeStr = null;
        string? draftModelPath = null;
        string? draftVocabStr = null;
        string? draftUrl = null;
        int? draftTokens = null;
        bool noMtp = false;
        int dflashSteps = 3;
        int moeTailSkip = 0;
        bool noPrefixCache = false;
        string? cacheDiskDir = null;
        double cacheDiskGb = 64.0;
        var loraSpecs = new List<(string Name, string Path)>();
        var seenLoraNames = new HashSet<string>(StringComparer.Ordinal);
        string? ttsModelPath = null;
        string? ttsVoicesPath = null;
        string? fluxModelPath = null;
        string? wanModelPath = null;
        string? embedModelPath = null;
        string? embedMmprojPath = null;
        string? mediaDeviceStr = null;

        for (int i = 0; i < args.Length; i++)
        {
            string flag = args[i];
            if (flag is "-m" or "--model")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                modelPath = val;
            }
            else if (flag == "--port")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                if (!int.TryParse(val, out int p) || p < 1 || p > 65535)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.WriteLine("Error: --port must be a valid port number between 1 and 65535.");
                    Console.ResetColor();
                    return 1;
                }
                port = p;
            }
            else if (flag == "--host")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                host = val;
            }
            else if (flag == "--api-key")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                Console.ForegroundColor = ConsoleColor.Yellow;
                Console.WriteLine("WARNING: Specifying --api-key on the command line is deprecated for security reasons.");
                Console.WriteLine("         Set the GLACIER_API_KEY environment variable instead.");
                Console.ResetColor();
                apiKey = val;
            }
            else if (flag is "-d" or "--device")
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
                userSpecifiedKv = true;
            }
            else if (flag.StartsWith("--kv-precision=", StringComparison.Ordinal))
            {
                kvPrecisionStr = flag["--kv-precision=".Length..];
                userSpecifiedKv = true;
            }
            else if (flag == "--mmproj-cpu")
            {
                mmprojCpu = true;
            }
            else if (flag == "--lora" || flag.StartsWith("--lora=", StringComparison.Ordinal))
            {
                string loraSpec;
                if (flag == "--lora")
                {
                    if (!TryRequireFlagValue(args, ref i, flag, out loraSpec)) return 1;
                }
                else
                {
                    loraSpec = flag["--lora=".Length..];
                }

                if (!TryParseLoraSpec(loraSpec, out var loraName, out var loraPath, out var loraError))
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine(loraError);
                    Console.ResetColor();
                    return 1;
                }
                if (!seenLoraNames.Add(loraName))
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine($"Error: Duplicate --lora adapter name '{loraName}'. Use '<name>=<path>' to assign distinct names.");
                    Console.ResetColor();
                    return 1;
                }
                loraSpecs.Add((loraName, loraPath));
            }
            else if (flag is "--blocks" or "--kv-blocks")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                if (!int.TryParse(val, out int blkVal) || blkVal <= 0)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine("Error: --blocks must be a positive integer.");
                    Console.ResetColor();
                    return 1;
                }
                totalBlocks = blkVal;
            }
            else if (flag is "-b" or "--batch-size")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                if (!int.TryParse(val, out int bsVal) || bsVal <= 0)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine("Error: --batch-size must be a positive integer.");
                    Console.ResetColor();
                    return 1;
                }
                maxBatch = bsVal;
            }
            else if (flag == "--split")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                split = val;
            }
            else if (flag == "--ple-io")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                pleIoStr = val;
            }
            else if (flag is "--host-arena-gb" or "--host-arena-gib")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                if (!double.TryParse(val, System.Globalization.CultureInfo.InvariantCulture, out double arenaGib) || arenaGib < 0)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine($"Error: Invalid {flag} '{val}'.");
                    Console.ResetColor();
                    return 1;
                }
                hostArenaGib = arenaGib;
            }
            else if (flag == "--tiered-moe")
                tieredMoeOverride = true;
            else if (flag == "--no-tiered-moe")
                tieredMoeOverride = false;
            else if (flag == "--max-think-tokens" || flag.StartsWith("--max-think-tokens=", StringComparison.Ordinal))
            {
                string val;
                if (flag == "--max-think-tokens")
                {
                    if (!TryRequireFlagValue(args, ref i, flag, out val)) return 1;
                }
                else
                {
                    val = flag["--max-think-tokens=".Length..];
                }

                if (!TryParseCliThinkBudget(val, out int parsedThink))
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine("Error: --max-think-tokens must be 'auto', 'off', '-1', '0', or a positive integer.");
                    Console.ResetColor();
                    return 1;
                }
                defaultMaxThinkTokens = parsedThink;
            }
            else if (flag == "--reasoning" || flag.StartsWith("--reasoning=", StringComparison.Ordinal))
            {
                string val;
                if (flag == "--reasoning")
                {
                    if (!TryRequireFlagValue(args, ref i, flag, out val)) return 1;
                }
                else
                {
                    val = flag["--reasoning=".Length..];
                }
                if (val.Equals("off", StringComparison.OrdinalIgnoreCase) || val.Equals("false", StringComparison.OrdinalIgnoreCase))
                    defaultEnableThinking = false;
                else if (val.Equals("on", StringComparison.OrdinalIgnoreCase) || val.Equals("true", StringComparison.OrdinalIgnoreCase))
                    defaultEnableThinking = true;
                else if (val.Equals("auto", StringComparison.OrdinalIgnoreCase))
                    defaultEnableThinking = null;
                else
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine($"Error: --reasoning must be 'off', 'on', or 'auto' (got '{val}').");
                    Console.ResetColor();
                    return 1;
                }
            }
            else if (flag == "--sleep-memory")
                enableSleepMemory = true;
            else if (flag == "--sleep-budget")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                if (!int.TryParse(val, out int sbVal) || sbVal <= 0)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.WriteLine("Error: --sleep-budget must be a positive integer.");
                    Console.ResetColor();
                    return 1;
                }
                sleepBudget = sbVal;
                enableSleepMemory = true;
            }
            else if (flag == "--sleep-checkpoint" || flag.StartsWith("--sleep-checkpoint=", StringComparison.Ordinal))
            {
                if (flag == "--sleep-checkpoint")
                {
                    if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                    sleepCheckpointPath = val;
                }
                else
                {
                    sleepCheckpointPath = flag["--sleep-checkpoint=".Length..];
                }
            }
            else if (flag is "-c" or "--ctx" or "--context-length")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                if (!int.TryParse(val, out int cLen) || cLen <= 0)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.WriteLine("Error: Context length must be a positive integer.");
                    Console.ResetColor();
                    return 1;
                }
                maxSeqLen = cLen;
                userSpecifiedCtx = true;
            }
            else if (flag == "--speculative")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                speculativeStr = val;
            }
            else if (flag.StartsWith("--speculative=", StringComparison.Ordinal))
            {
                speculativeStr = flag["--speculative=".Length..];
            }
            else if (flag is "--draft-tokens" or "--mtp-draft-n")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                if (!int.TryParse(val, out int dt) || dt < 0)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine($"Error: Invalid {flag} '{val}'.");
                    Console.ResetColor();
                    return 1;
                }
                draftTokens = dt;
            }
            else if (flag.StartsWith("--mtp-draft-n=", StringComparison.Ordinal))
            {
                if (!int.TryParse(flag["--mtp-draft-n=".Length..], out int dt) || dt < 0)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine($"Error: Invalid {flag}.");
                    Console.ResetColor();
                    return 1;
                }
                draftTokens = dt;
            }
            else if (flag == "--no-mtp")
            {
                noMtp = true;
            }
            else if (flag == "--draft-model")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                draftModelPath = val;
            }
            else if (flag == "--draft-vocab")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                draftVocabStr = val;
            }
            else if (flag == "--draft-url")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                draftUrl = val;
            }
            else if (flag == "--dflash-steps")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                if (!int.TryParse(val, out int ds) || ds <= 0)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine($"Error: Invalid {flag} '{val}'.");
                    Console.ResetColor();
                    return 1;
                }
                dflashSteps = ds;
            }
            else if (flag == "--moe-tail-skip")
            {
                if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                if (!int.TryParse(val, out int mts))
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine($"Error: Invalid {flag} '{val}'.");
                    Console.ResetColor();
                    return 1;
                }
                moeTailSkip = Math.Max(0, mts);
            }
            else if (flag == "--no-prefix-cache")
            {
                noPrefixCache = true;
            }
            else if (flag == "--cache-disk" || flag.StartsWith("--cache-disk=", StringComparison.Ordinal))
            {
                if (flag == "--cache-disk")
                {
                    if (!TryRequireFlagValue(args, ref i, flag, out string val)) return 1;
                    cacheDiskDir = val;
                }
                else
                {
                    cacheDiskDir = flag["--cache-disk=".Length..];
                }
                if (string.IsNullOrWhiteSpace(cacheDiskDir))
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine("Error: --cache-disk requires a non-empty directory path.");
                    Console.ResetColor();
                    return 1;
                }
            }
            else if (flag == "--cache-disk-gb" || flag.StartsWith("--cache-disk-gb=", StringComparison.Ordinal))
            {
                string rawVal;
                if (flag == "--cache-disk-gb")
                {
                    if (!TryRequireFlagValue(args, ref i, flag, out rawVal)) return 1;
                }
                else
                {
                    rawVal = flag["--cache-disk-gb=".Length..];
                }
                if (!double.TryParse(rawVal, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double gb) ||
                    double.IsNaN(gb) || double.IsInfinity(gb) || gb < 0.0)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.Error.WriteLine($"Error: Invalid --cache-disk-gb '{rawVal}'. Expected a non-negative number.");
                    Console.ResetColor();
                    return 1;
                }
                cacheDiskGb = gb;
            }
            else if (TryMatchServeOption(args, ref i, flag, "--tts-model", out string? parsedTtsModel, out bool ttsModelErr))
            {
                if (ttsModelErr) return 1;
                ttsModelPath = parsedTtsModel;
            }
            else if (TryMatchServeOption(args, ref i, flag, "--tts-voices", out string? parsedTtsVoices, out bool ttsVoicesErr))
            {
                if (ttsVoicesErr) return 1;
                ttsVoicesPath = parsedTtsVoices;
            }
            else if (TryMatchServeOption(args, ref i, flag, "--flux-model", out string? parsedFluxModel, out bool fluxModelErr))
            {
                if (fluxModelErr) return 1;
                fluxModelPath = parsedFluxModel;
            }
            else if (TryMatchServeOption(args, ref i, flag, "--wan-model", out string? parsedWanModel, out bool wanModelErr))
            {
                if (wanModelErr) return 1;
                wanModelPath = parsedWanModel;
            }
            else if (TryMatchServeOption(args, ref i, flag, "--embed-model", out string? parsedEmbedModel, out bool embedModelErr))
            {
                if (embedModelErr) return 1;
                embedModelPath = parsedEmbedModel;
            }
            else if (TryMatchServeOption(args, ref i, flag, "--embed-mmproj", out string? parsedEmbedMmproj, out bool embedMmprojErr))
            {
                if (embedMmprojErr) return 1;
                embedMmprojPath = parsedEmbedMmproj;
            }
            else if (TryMatchServeOption(args, ref i, flag, "--media-device", out string? parsedMediaDevice, out bool mediaDeviceErr))
            {
                if (mediaDeviceErr) return 1;
                mediaDeviceStr = parsedMediaDevice;
            }
            else if (!flag.StartsWith("-", StringComparison.Ordinal) && modelPath == null)
            {
                modelPath = flag;
            }
            else
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.Error.WriteLine($"Error: Unknown option or unexpected argument '{flag}'.");
                Console.ResetColor();
                return 1;
            }
        }

        bool hasMediaFlags =
            !string.IsNullOrWhiteSpace(ttsModelPath) ||
            !string.IsNullOrWhiteSpace(fluxModelPath) ||
            !string.IsNullOrWhiteSpace(wanModelPath) ||
            !string.IsNullOrWhiteSpace(embedModelPath);

        if (string.IsNullOrEmpty(modelPath) && hasMediaFlags)
        {
            return await RunStandaloneMediaServeAsync(
                host,
                port,
                apiKey,
                ttsModelPath,
                ttsVoicesPath,
                fluxModelPath,
                wanModelPath,
                embedModelPath,
                embedMmprojPath,
                mediaDeviceStr);
        }

        if (string.IsNullOrEmpty(modelPath))
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.WriteLine("Error: Model file path required.");
            Console.ResetColor();
            Console.WriteLine();
            PrintServeHelp();
            return 1;
        }

        InferenceEngineType engine = InferenceEngineType.Auto;
        if (!string.IsNullOrWhiteSpace(engineStr))
        {
            string trimmed = engineStr.Trim().ToLowerInvariant();
            if (trimmed is "rocm" or "hip" or "cuda" or "sass")
            {
                engine = InferenceEngineType.BareMetal;
            }
            else if (trimmed is "metal" or "apple" or "mps")
            {
                engine = InferenceEngineType.Metal;
            }
            else if (Enum.TryParse<InferenceEngineType>(engineStr, ignoreCase: true, out var parsedEngine))
            {
                engine = parsedEngine;
            }
            else
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine($"Error: Unknown engine '{engineStr}'. Valid values: Auto, Cpu, BareMetal (or cuda/hip/rocm), Metal, Vulkan, DirectML.");
                Console.ResetColor();
                return 1;
            }
        }

        if (!TryParseKvPrecisionArg(kvPrecisionStr, out var kvPrecision, out var kvError))
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.Error.WriteLine(kvError);
            Console.ResetColor();
            return 1;
        }

        if (!File.Exists(modelPath))
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.Error.WriteLine($"Error: Model file not found: '{modelPath}'.");
            Console.ResetColor();
            return 1;
        }

        if (!userSpecifiedCtx)
        {
            using var metaGguf = GgufFile.Open(modelPath);
            maxSeqLen = ResolveEffectiveServeContextLength(maxSeqLen, userSpecifiedCtx, metaGguf.ContextLength);
        }

        bool useSpeculative = (!string.IsNullOrWhiteSpace(speculativeStr) &&
                               !speculativeStr.Equals("off", StringComparison.OrdinalIgnoreCase) &&
                               !speculativeStr.Equals("none", StringComparison.OrdinalIgnoreCase)) ||
                              !string.IsNullOrWhiteSpace(draftModelPath);
        bool useContinuousBatch = !useSpeculative && CanUseContinuousBatchEngine(modelPath, apiKey, split, device, engine);
        kvPrecision = ResolveEffectiveServeKvPrecision(kvPrecision, userSpecifiedKv, maxSeqLen, useContinuousBatch);

        if ((host == "0.0.0.0" || host == "::") && string.IsNullOrEmpty(apiKey))
        {
            Console.ForegroundColor = ConsoleColor.Yellow;
            Console.WriteLine("╔═════════════════════════════════════════════════════════════════════════╗");
            Console.WriteLine("║ ⚠️  SECURITY NOTICE: SERVER IS BOUND TO ALL NETWORK INTERFACES WITHOUT  ║");
            Console.WriteLine("║     AUTHENTICATION! ANYONE WITH NETWORK ACCESS CAN RUN INFERENCE.       ║");
            Console.WriteLine("║     TO PROTECT THIS ENDPOINT: Provide --api-key or set GLACIER_API_KEY.  ║");
            Console.WriteLine("╚═════════════════════════════════════════════════════════════════════════╝");
            Console.ResetColor();
        }

        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("=======================================================================");
        Console.WriteLine("            GLACIER.INFERENCE HIGH-PERFORMANCE HTTP SERVER            ");
        Console.WriteLine("        Ollama & OpenAI Compatible | Sub-100ms Cold Start | Pure C#    ");
        Console.WriteLine("=======================================================================");
        Console.ResetColor();
        Console.WriteLine($"Model:        {Path.GetFileName(modelPath)}");
        Console.WriteLine($"Endpoint:     http://{host}:{port}");
        Console.WriteLine($"Context Len:  {maxSeqLen}");
        Console.WriteLine($"KV Precision: {kvPrecision}");
        if (mmprojCpu)
            Console.WriteLine("Vision Proj:  CPU (forced via --mmproj-cpu to preserve VRAM for MoE/KV)");
        if (!string.IsNullOrEmpty(split))
            Console.WriteLine($"Pipeline Split: {split}");
        Console.WriteLine($"Reasoning:    {(defaultEnableThinking.HasValue ? (defaultEnableThinking.Value ? "on" : "off") : "auto")}");
        Console.WriteLine($"Think Budget: {(defaultMaxThinkTokens < 0 ? "auto" : defaultMaxThinkTokens == 0 ? "unlimited/off" : $"{defaultMaxThinkTokens} tokens")}");
        if (enableSleepMemory)
            Console.WriteLine($"Sleep Memory: Enabled (budget={sleepBudget} tokens{(string.IsNullOrWhiteSpace(sleepCheckpointPath) ? "" : $", checkpoint={sleepCheckpointPath}")})");
        if (loraSpecs.Count > 0)
            Console.WriteLine($"LoRA Adapters:{string.Join(", ", loraSpecs.Select(l => l.Name))}");
        Console.WriteLine();

        if (useContinuousBatch)
        {
            Console.WriteLine(">> Initializing Glacier.Serve ContinuousBatchEngine...");
            string modelName = Path.GetFileNameWithoutExtension(modelPath);
            int resolvedBlocks = totalBlocks ?? Math.Max(1024, ((maxSeqLen + 15) / 16) * 2);
            int resolvedBatch = maxBatch ?? 16;
            bool useGpu = !string.Equals(device, "cpu", StringComparison.OrdinalIgnoreCase) && engine != InferenceEngineType.Cpu;

            await using Glacier.Serve.Daemons.SleepMemoryService? batchSleepMemory = enableSleepMemory
                ? new Glacier.Serve.Daemons.SleepMemoryService(sleepBudget)
                : null;
            if (batchSleepMemory != null && !string.IsNullOrWhiteSpace(sleepCheckpointPath))
            {
                string ckptPath = sleepCheckpointPath;
                batchSleepMemory.Daemon.ConsolidationCompleted += _ => batchSleepMemory.ExpansionBank.Save(ckptPath);
            }

            using var batchEngine = new ContinuousBatchEngine(
                modelPath,
                totalKvBlocks: resolvedBlocks,
                maxBatchSize: resolvedBatch,
                maxSeqLen: maxSeqLen,
                useGpu: useGpu,
                defaultMaxReasoningTokens: defaultMaxThinkTokens,
                kvCachePrecision: kvPrecision);

            foreach (var (loraName, loraPath) in loraSpecs)
            {
                batchEngine.LoadLoraAdapter(loraName, loraPath);
            }

            if (batchSleepMemory != null)
            {
                batchEngine.AttachSleepMemory(batchSleepMemory);
            }

            Console.WriteLine($"Backend:      {batchEngine.ActiveBackend}");
            Console.WriteLine($"Paged KV:     {batchEngine.KvPrecision.ToDisplayName()} ({resolvedBlocks} blocks, maxBatch={resolvedBatch})");
            var loadedAdapters = batchEngine.GetLoadedLoraAdapters();
            if (loadedAdapters.Count > 0)
            {
                Console.WriteLine($"Loaded LoRA:  {string.Join(", ", loadedAdapters)}");
            }

            var serveBuilder = GlacierServeApp.CreateBuilder()
                .UseHost(host)
                .UsePort(port);
            if (!string.IsNullOrEmpty(apiKey))
            {
                Console.WriteLine("API Auth:     Enabled (Bearer)");
                serveBuilder.UseBearerAuth(apiKey);
            }
            using var serveApp = serveBuilder.Build();
            serveApp.MapInference(batchEngine, modelName, batchSleepMemory);
            using OpenAiMediaService? batchMediaService = hasMediaFlags
                ? CreateCliOpenAiMediaService(ttsModelPath, ttsVoicesPath, fluxModelPath, wanModelPath, embedModelPath, embedMmprojPath, mediaDeviceStr)
                : null;
            if (batchMediaService != null)
            {
                serveApp.MapOpenAiMediaEndpoints(batchMediaService);
                PrintMediaServeSummary(batchMediaService);
            }

            using var cts = new CancellationTokenSource();
            Console.CancelKeyPress += (_, e) =>
            {
                e.Cancel = true;
                cts.Cancel();
            };

            await serveApp.StartAsync(cts.Token);

            Console.ForegroundColor = ConsoleColor.Green;
            Console.WriteLine($"\n>>> Glacier.Serve continuous-batching server running on http://{host}:{port}");
            Console.WriteLine("    Compatible with Ollama CLI, LangChain, AutoGen, and OpenAI SDKs!");
            Console.ResetColor();

            try
            {
                await Task.Delay(Timeout.Infinite, cts.Token);
            }
            catch (TaskCanceledException)
            {
            }

            return 0;
        }

        if (loraSpecs.Count > 1)
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.Error.WriteLine("Error: Multiple --lora adapters require dense CPU/CUDA ContinuousBatchEngine (omit --api-key, --split, and DirectML/Vulkan).");
            Console.ResetColor();
            return 1;
        }

        string? attachedLoraName = null;
        if (loraSpecs.Count == 1)
        {
            attachedLoraName = loraSpecs[0].Name;
            (device, engine) = ResolveSingleLoraTarget(hasLora: true, device, engine);
        }

        Console.WriteLine(">> Initializing inference session...");
        await using Glacier.Serve.Daemons.SleepMemoryService? sleepMemory = enableSleepMemory
            ? new Glacier.Serve.Daemons.SleepMemoryService(sleepBudget)
            : null;
        if (sleepMemory != null && !string.IsNullOrWhiteSpace(sleepCheckpointPath))
        {
            string ckptPath = sleepCheckpointPath;
            sleepMemory.Daemon.ConsolidationCompleted += _ => sleepMemory.ExpansionBank.Save(ckptPath);
        }

        PleIoMode pleIoMode = ParsePleIoMode(pleIoStr);
        ulong? hostArenaBudgetBytes = hostArenaGib.HasValue ? (ulong)(hostArenaGib.Value * 1024.0 * 1024 * 1024) : null;
        using var session = new InferenceSession(modelPath, maxSeqLen: maxSeqLen, device: device, engine: engine, kvPrecision: kvPrecision, split: split, pleIoMode: pleIoMode, hostArenaBudgetBytes: hostArenaBudgetBytes, tieredMoe: tieredMoeOverride);
        session.EnablePrefixCache = !noPrefixCache;
        if (!noPrefixCache && !string.IsNullOrWhiteSpace(cacheDiskDir))
        {
            session.ConfigureDiskPrefixCache(cacheDiskDir, cacheDiskGb);
        }
        session.MoeTailSkipMinRank = moeTailSkip;
        if (loraSpecs.Count == 1)
        {
            session.AttachLora(loraSpecs[0].Path);
        }

        var hwSnapshot = HardwareRuntimeProfiler.CaptureSnapshot();
        var hwPolicy = HardwareRuntimeProfiler.RecommendPolicy(hwSnapshot, session.Weights);
        bool allowAutoMtp = !session.Weights.IsMoe &&
            (session.Weights.PrismHadamard == null || session.D3D12Model is Glacier.Inference.Gpu.Qwen35VulkanModel);
        string effectiveSpecMode = ResolveEffectiveSpeculativeMode(speculativeStr, draftModelPath, session.Weights.EmbeddedMtpBlockIndex, noMtp, allowAutoMtp);
        int resolvedDraftTokens = ResolveEffectiveDraftTokens(draftTokens, session, hwPolicy, effectiveSpecMode);
        using var draftBundle = CreateDraftBundle(session, effectiveSpecMode, draftModelPath, draftVocabStr, resolvedDraftTokens, dflashSteps, draftUrl);
        Console.WriteLine($"Prefix Cache: {(session.EnablePrefixCache ? "enabled" : "disabled")}{(session.DiskPrefixCacheDirectory != null ? $" (disk={session.DiskPrefixCacheDirectory}, loaded={session.DiskPrefixCacheEntryCount}, budget={session.DiskPrefixCacheMaxBytes / (1024.0 * 1024.0 * 1024.0):F1} GiB)" : "")}");
        if (draftBundle.Provider != null)
        {
            string mtpEngineTag = draftBundle.GpuMtp != null ? ", mtp=gpu" : (draftBundle.Mtp != null ? ", mtp=cpu" : "");
            Console.WriteLine($"Speculative:  mode={effectiveSpecMode}, draftTokens={resolvedDraftTokens}{mtpEngineTag}{(dflashSteps != 3 ? $", dflashSteps={dflashSteps}" : "")}");
        }
        if (moeTailSkip > 0)
            Console.WriteLine($"MoE TailSkip: minRank={moeTailSkip}");

        using OpenAiMediaService? pathBMediaService = hasMediaFlags
            ? CreateCliOpenAiMediaService(ttsModelPath, ttsVoicesPath, fluxModelPath, wanModelPath, embedModelPath, embedMmprojPath, mediaDeviceStr)
            : null;
        await using var app = CreateServeApp(session, modelPath, apiKey, host, port, defaultMaxThinkTokens, sleepMemory, attachedLoraName, draftBundle.Provider, resolvedDraftTokens, dflashSteps, defaultEnableThinking);
        if (pathBMediaService != null)
        {
            MapAspNetOpenAiMediaEndpoints(app, pathBMediaService);
            PrintMediaServeSummary(pathBMediaService);
        }

        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine($"\n>>> Glacier.Inference server running on http://{host}:{port}");
        Console.WriteLine("    Compatible with Ollama CLI, LangChain, AutoGen, and OpenAI SDKs!");
        Console.ResetColor();

        await app.RunAsync();
        return 0;
    }

    internal const int DefaultServeContextLength = 16384;

    internal static int ResolveEffectiveServeContextLength(int requestedCtx, bool userSpecifiedCtx, int modelContextLength)
    {
        if (userSpecifiedCtx)
            return requestedCtx;

        if (modelContextLength > 0 && modelContextLength < requestedCtx)
            return modelContextLength;

        return requestedCtx;
    }

    internal static KvCachePrecision ResolveEffectiveServeKvPrecision(
        KvCachePrecision requestedKv,
        bool userSpecifiedKv,
        int effectiveCtx,
        bool isContinuousBatch)
    {
        if (userSpecifiedKv && requestedKv != KvCachePrecision.Auto)
            return requestedKv;

        if (isContinuousBatch && effectiveCtx >= 8192)
            return KvCachePrecision.Q8_0;

        return requestedKv;
    }

    internal static bool FixedTimeTokenEquals(string provided, string expected)
    {
        byte[] a = SHA256.HashData(Encoding.UTF8.GetBytes(provided));
        byte[] b = SHA256.HashData(Encoding.UTF8.GetBytes(expected));
        return CryptographicOperations.FixedTimeEquals(a, b);
    }

    internal static bool CanUseContinuousBatchEngine(
        string modelPath,
        string? apiKey,
        string? split,
        string? device,
        InferenceEngineType engine)
    {
        _ = apiKey;
        if (!string.IsNullOrEmpty(split))
            return false;

        if (engine is not (InferenceEngineType.Auto or InferenceEngineType.BareMetal or InferenceEngineType.Cpu))
            return false;

        bool deviceSupported = string.IsNullOrWhiteSpace(device)
            || device.Equals("auto", StringComparison.OrdinalIgnoreCase)
            || device.Equals("cpu", StringComparison.OrdinalIgnoreCase)
            || device.Equals("gpu", StringComparison.OrdinalIgnoreCase)
            || device.Contains("nvidia", StringComparison.OrdinalIgnoreCase);
        if (!deviceSupported)
            return false;

        if (!File.Exists(modelPath))
            return false;

        using var gguf = GgufFile.Open(modelPath);
        if (gguf.IsMoe || gguf.IsMla || gguf.IsHybridSsm)
            return false;

        if (gguf.Architecture is not ("llama" or "qwen2" or "qwen3" or "mistral" or "codellama"))
            return false;

        if (gguf.Tensors.ContainsKey("blk.0.ssm_in.weight")
            || gguf.Tensors.ContainsKey("blk.0.attn_qkv.weight")
            || gguf.Tensors.ContainsKey("blk.0.ffn_gate_up.weight")
            || gguf.Tensors.ContainsKey("blk.0.attn_sinks")
            || gguf.Tensors.ContainsKey("blk.0.hc_attn_norm.weight"))
            return false;

        return true;
    }

    public static WebApplication CreateServeApp(
        InferenceSession session,
        string modelPath,
        string? apiKey = null,
        string host = "127.0.0.1",
        int port = 11434,
        int defaultMaxThinkTokens = ReasoningBudgetPolicy.AutoBudgetSentinel,
        Glacier.Serve.Daemons.SleepMemoryService? sleepMemory = null,
        string? attachedLoraName = null,
        IDraftProvider? draftProvider = null,
        int maxDraftTokens = 4,
        int dflashSteps = 3,
        bool? defaultEnableThinking = null)
    {
        var appBuilder = WebApplication.CreateBuilder();
        appBuilder.Services.Configure<Microsoft.AspNetCore.Server.Kestrel.Core.KestrelServerOptions>(options =>
        {
            options.Limits.MaxRequestBodySize = 32 * 1024 * 1024; // 32 MB request body limit
        });
        var app = appBuilder.Build();
        if (port >= 0)
        {
            app.Urls.Add($"http://{host}:{port}");
        }

        ConfigureServeEndpoints(app, session, modelPath, apiKey, defaultMaxThinkTokens, sleepMemory, attachedLoraName, draftProvider, maxDraftTokens, dflashSteps, defaultEnableThinking);
        return app;
    }

    public static void ConfigureServeEndpoints(
        WebApplication app,
        InferenceSession session,
        string modelPath,
        string? apiKey = null,
        int defaultMaxThinkTokens = ReasoningBudgetPolicy.AutoBudgetSentinel,
        Glacier.Serve.Daemons.SleepMemoryService? sleepMemory = null,
        string? attachedLoraName = null,
        IDraftProvider? draftProvider = null,
        int maxDraftTokens = 4,
        int dflashSteps = 3,
        bool? defaultEnableThinking = null)
    {
        var inferenceLock = s_sessionLocks.GetValue(session, static _ => new SemaphoreSlim(1, 1));
        string modelName = Path.GetFileNameWithoutExtension(modelPath);
        ToolDialect toolDialect = OpenAiToolCallHelper.DetectDialect(session.Tokenizer);
        bool modelHasThinkTag = session.Tokenizer.TryGetTokenId("<think>", out _) || session.Tokenizer.TryGetTokenId("<|think|>", out _);

        async Task<GenerationResult> GenerateServeAsync(
            string promptText,
            SamplingOptions samplingOptions,
            bool formatChat,
            ChannelWriter<string>? streamWriter,
            CancellationToken ct)
        {
            if (draftProvider != null)
            {
                using var specEngine = new SpeculativeEngine(session, draftProvider);
                Action<string>? onSpecToken = streamWriter == null
                    ? null
                    : piece => streamWriter.WriteAsync(piece, ct).AsTask().GetAwaiter().GetResult();
                var specResult = await specEngine.GenerateAsync(
                    promptText,
                    new SpeculativeOptions
                    {
                        MaxTokens = samplingOptions.MaxTokens,
                        MaxDraftTokens = maxDraftTokens,
                        MinNgramMatch = 2,
                        MaxNgramMatch = 4,
                        Sampling = samplingOptions,
                        DFlashDiffusionSteps = Math.Max(1, dflashSteps)
                    },
                    formatChat: formatChat,
                    onToken: onSpecToken,
                    ct: ct).ConfigureAwait(false);
                return new GenerationResult
                {
                    Text = specResult.Text,
                    Metrics = specResult.Metrics,
                    FinishReason = specResult.FinishReason
                };
            }

            if (streamWriter != null)
            {
                return await session.GenerateAsync(
                    promptText,
                    samplingOptions,
                    formatChat: formatChat,
                    onTokenAsync: token => streamWriter.WriteAsync(token, ct),
                    ct: ct).ConfigureAwait(false);
            }

            return await session.GenerateAsync(promptText, samplingOptions, formatChat: formatChat, ct: ct).ConfigureAwait(false);
        }
        LoraAdapterWeights? configuredLoraWeights = null;
        if (!string.IsNullOrWhiteSpace(attachedLoraName) && session.CpuModel != null)
        {
            configuredLoraWeights = session.CpuModel.LoraWeights;
            session.CpuModel.LoraWeights = null;
        }

        // Calculate actual parameter count and quantization level from tensors
        ulong totalParams = 0;
        foreach (var t in session.Gguf.TensorList)
        {
            totalParams += t.ElementCount;
        }
        string paramSize = totalParams >= 1_000_000_000
            ? $"{totalParams / 1_000_000_000.0:F1}B"
            : totalParams >= 1_000_000
                ? $"{totalParams / 1_000_000.0:F1}M"
                : $"{totalParams}";

        string quantLevel = "F16";
        if (session.Gguf.TensorList.Count > 0)
        {
            var dominant = session.Gguf.TensorList
                .GroupBy(t => t.Type)
                .OrderByDescending(g => g.Count())
                .FirstOrDefault()?.Key;
            if (dominant.HasValue)
                quantLevel = dominant.Value.ToString();
        }

        if (!string.IsNullOrEmpty(apiKey))
        {
            Console.WriteLine("API Auth:     Enabled (Bearer / x-api-key)");
            app.Use(async (context, next) =>
            {
                string? authHeader = context.Request.Headers.Authorization.FirstOrDefault();
                string? xApiKey = context.Request.Headers["x-api-key"].FirstOrDefault();

                bool authorized = false;
                if (!string.IsNullOrEmpty(authHeader) && authHeader.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
                {
                    string token = authHeader.Substring(7).Trim();
                    authorized = FixedTimeTokenEquals(token, apiKey);
                }
                else if (!string.IsNullOrEmpty(xApiKey))
                {
                    authorized = FixedTimeTokenEquals(xApiKey, apiKey);
                }

                if (!authorized)
                {
                    context.Response.StatusCode = StatusCodes.Status401Unauthorized;
                    await context.Response.WriteAsync("Unauthorized: Invalid or missing API key.", context.RequestAborted);
                    return;
                }

                await next();
            });
        }

        // 1. GET /api/tags (Ollama compatible tags list)
        app.MapGet("/api/tags", async (HttpContext ctx) =>
        {
            long size = new FileInfo(modelPath).Length;
            string modifiedAt = DateTime.UtcNow.ToString("o");
            var details = new OllamaModelDetails
            {
                Format = "gguf",
                Family = session.Gguf.Architecture,
                ParameterSize = paramSize,
                QuantizationLevel = quantLevel
            };

            var models = new List<OllamaModelEntry>(2)
            {
                new OllamaModelEntry
                {
                    Name = modelName,
                    Model = modelName,
                    ModifiedAt = modifiedAt,
                    Size = size,
                    Details = details
                }
            };
            if (!string.IsNullOrWhiteSpace(attachedLoraName))
            {
                string loraModel = $"{modelName}:{attachedLoraName}";
                models.Add(new OllamaModelEntry
                {
                    Name = loraModel,
                    Model = loraModel,
                    ModifiedAt = modifiedAt,
                    Size = size,
                    Details = details
                });
            }

            await ctx.Response.WriteAsJsonAsync(
                new OllamaTagsResponse { Models = models.ToArray() },
                InferenceCliJsonContext.Default.OllamaTagsResponse,
                cancellationToken: ctx.RequestAborted);
        });

        // 2. POST /api/generate (Ollama streaming & non-streaming)
        app.MapPost("/api/generate", async (HttpContext ctx) =>
        {
            JsonElement req;
            try
            {
                req = await ctx.Request.ReadFromJsonAsync(InferenceCliJsonContext.Default.JsonElement, ctx.RequestAborted);
            }
            catch (JsonException)
            {
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsync("Invalid JSON payload.", ctx.RequestAborted);
                return;
            }
            catch (BadHttpRequestException)
            {
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsync("Bad request or body size limit exceeded.", ctx.RequestAborted);
                return;
            }

            string prompt = req.TryGetProperty("prompt", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() ?? "" : "";
            string rawPromptForSleep = prompt;
            if (sleepMemory != null)
            {
                prompt = await sleepMemory.ConsolidatePromptAsync(prompt, ctx.RequestAborted);
            }
            bool stream = !req.TryGetProperty("stream", out var s) || s.ValueKind != JsonValueKind.False;

            if (string.IsNullOrEmpty(prompt))
            {
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsync("Prompt is required.", ctx.RequestAborted);
                return;
            }

            string? reqModelGen = req.TryGetProperty("model", out var mgProp) && mgProp.ValueKind == JsonValueKind.String
                ? mgProp.GetString()?.Trim()
                : null;
            string? rawReqLoraGen = req.TryGetProperty("lora", out var lgProp) && lgProp.ValueKind == JsonValueKind.String
                ? lgProp.GetString()
                : null;
            var (loraErrStatusGen, loraErrTypeGen, loraErrMsgGen, selectedLoraGen) =
                ResolvePathBLoraRequest(reqModelGen, rawReqLoraGen, modelName, attachedLoraName);
            if (loraErrStatusGen.HasValue)
            {
                await WritePathBApiErrorAsync(ctx, loraErrStatusGen.Value, loraErrMsgGen!, loraErrTypeGen!);
                return;
            }

            if (!TryParseSamplingOptionsInternal(req, defaultMaxThinkTokens, out var options, out _, out string? budgetErr))
            {
                await WritePathBApiErrorAsync(ctx, StatusCodes.Status400BadRequest, budgetErr!, "invalid_request_error");
                return;
            }

            await inferenceLock.WaitAsync(ctx.RequestAborted);
            CancellationTokenSource? genCts = null;
            Task<GenerationResult>? genTask = null;
            try
            {
                if (session.CpuModel != null && !string.IsNullOrWhiteSpace(attachedLoraName))
                {
                    session.CpuModel.LoraWeights = selectedLoraGen != null ? configuredLoraWeights : null;
                }
                if (!stream)
                {
                    var result = await GenerateServeAsync(prompt, options, formatChat: true, streamWriter: null, ct: ctx.RequestAborted);
                    sleepMemory?.RecordTurnCompletion(rawPromptForSleep, result.Text);
                    var respObj = new OllamaGenerateResponse
                    {
                        Model = modelName,
                        CreatedAt = DateTime.UtcNow.ToString("o"),
                        Response = result.Text,
                        Done = true,
                        TotalDuration = (long)(result.Metrics.TotalDuration.TotalSeconds * 1e9),
                        PromptEvalCount = result.Metrics.EvaluatedPromptTokens,
                        PromptEvalDuration = (long)(result.Metrics.PromptEvalDuration.TotalSeconds * 1e9),
                        EvalCount = result.Metrics.GeneratedTokens,
                        EvalDuration = (long)(result.Metrics.GenerationDuration.TotalSeconds * 1e9)
                    };
                    await ctx.Response.WriteAsJsonAsync(respObj, InferenceCliJsonContext.Default.OllamaGenerateResponse, cancellationToken: ctx.RequestAborted);
                    return;
                }

                ctx.Response.ContentType = "application/x-ndjson";
                var channel = Channel.CreateBounded<string>(new BoundedChannelOptions(128)
                {
                    SingleWriter = true,
                    SingleReader = true,
                    FullMode = BoundedChannelFullMode.Wait
                });
                genCts = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);
                CancellationToken genToken = genCts.Token;
                genTask = Task.Run(async () =>
                {
                    try
                    {
                        return await GenerateServeAsync(
                            prompt,
                            options,
                            formatChat: true,
                            streamWriter: channel.Writer,
                            ct: genToken);
                    }
                    finally
                    {
                        channel.Writer.Complete();
                    }
                });

                await foreach (var token in channel.Reader.ReadAllAsync(genToken))
                {
                    var chunk = new OllamaGenerateResponse
                    {
                        Model = modelName,
                        CreatedAt = DateTime.UtcNow.ToString("o"),
                        Response = token,
                        Done = false
                    };
                    await ctx.Response.WriteAsync(JsonSerializer.Serialize(chunk, InferenceCliJsonContext.Default.OllamaGenerateResponse) + "\n", genToken);
                    await ctx.Response.Body.FlushAsync(genToken);
                }

                var genResult = await genTask;
                sleepMemory?.RecordTurnCompletion(rawPromptForSleep, genResult.Text);
                var finalChunk = new OllamaGenerateResponse
                {
                    Model = modelName,
                    CreatedAt = DateTime.UtcNow.ToString("o"),
                    Response = "",
                    Done = true,
                    TotalDuration = (long)(genResult.Metrics.TotalDuration.TotalSeconds * 1e9),
                    PromptEvalCount = genResult.Metrics.EvaluatedPromptTokens,
                    PromptEvalDuration = (long)(genResult.Metrics.PromptEvalDuration.TotalSeconds * 1e9),
                    EvalCount = genResult.Metrics.GeneratedTokens,
                    EvalDuration = (long)(genResult.Metrics.GenerationDuration.TotalSeconds * 1e9)
                };
                await ctx.Response.WriteAsync(JsonSerializer.Serialize(finalChunk, InferenceCliJsonContext.Default.OllamaGenerateResponse) + "\n", genToken);
                await ctx.Response.Body.FlushAsync(genToken);
            }
            finally
            {
                if (genCts != null)
                {
                    try { genCts.Cancel(); }
                    catch (ObjectDisposedException) { }
                }
                if (genTask != null)
                {
                    try
                    {
                        await genTask.ConfigureAwait(false);
                    }
                    catch (OperationCanceledException)
                    {
                    }
                    catch (ChannelClosedException)
                    {
                    }
                    catch (Exception) when (genCts?.IsCancellationRequested == true)
                    {
                    }
                }
                genCts?.Dispose();
                if (session.CpuModel != null && !string.IsNullOrWhiteSpace(attachedLoraName))
                {
                    session.CpuModel.LoraWeights = null;
                }
                inferenceLock.Release();
            }
        });

        // 3. POST /v1/chat/completions (OpenAI compatible)
        app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
        {
            JsonElement req;
            try
            {
                req = await ctx.Request.ReadFromJsonAsync(InferenceCliJsonContext.Default.JsonElement, ctx.RequestAborted);
            }
            catch (JsonException)
            {
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsync("Invalid JSON payload.", ctx.RequestAborted);
                return;
            }
            catch (BadHttpRequestException)
            {
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsync("Bad request or body size limit exceeded.", ctx.RequestAborted);
                return;
            }

            var messages = ParseMessages(req, toolDialect, session.Tokenizer);
            if (messages.Count == 0)
            {
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsync("Messages array required.", ctx.RequestAborted);
                return;
            }

            string? reqModel = req.TryGetProperty("model", out var mProp) && mProp.ValueKind == JsonValueKind.String
                ? mProp.GetString()?.Trim()
                : null;
            string? rawReqLora = req.TryGetProperty("lora", out var lProp) && lProp.ValueKind == JsonValueKind.String
                ? lProp.GetString()
                : null;

            var (loraErrStatus, loraErrType, loraErrMsg, selectedLora) =
                ResolvePathBLoraRequest(reqModel, rawReqLora, modelName, attachedLoraName);
            if (loraErrStatus.HasValue)
            {
                await WritePathBApiErrorAsync(ctx, loraErrStatus.Value, loraErrMsg!, loraErrType!);
                return;
            }

            string responseModel = !string.IsNullOrWhiteSpace(reqModel)
                ? reqModel
                : (!string.IsNullOrWhiteSpace(selectedLora) ? $"{modelName}:{selectedLora}" : modelName);

            bool stream = req.TryGetProperty("stream", out var s) && (s.ValueKind == JsonValueKind.True || (s.ValueKind != JsonValueKind.False && s.GetBoolean()));
            bool includeUsage = req.TryGetProperty("stream_options", out var soProp)
                && soProp.ValueKind == JsonValueKind.Object
                && soProp.TryGetProperty("include_usage", out var iuProp)
                && iuProp.ValueKind == JsonValueKind.True;
            if (!TryParseSamplingOptionsInternal(req, defaultMaxThinkTokens, out var options, out bool? explicitEnableThinking, out ReasoningEffortMode effortMode, out string? budgetErr))
            {
                await WritePathBApiErrorAsync(ctx, StatusCodes.Status400BadRequest, budgetErr!, "invalid_request_error");
                return;
            }
            string rawLastUser = ExtractLastUserMessage(messages);
            if (sleepMemory != null)
            {
                messages = await sleepMemory.ConsolidateMessagesAsync(messages, ctx.RequestAborted);
            }
            string? toolChoiceSummary = OpenAiToolCallHelper.ExtractToolChoiceSummary(
                req.TryGetProperty("tool_choice", out var tcProp) ? tcProp : (JsonElement?)null);
            bool hasToolsProp = req.TryGetProperty("tools", out var toolsProp);
            string? toolSystemPrompt = hasToolsProp
                ? OpenAiToolCallHelper.BuildToolSystemPrompt(toolsProp, toolChoiceSummary, toolDialect, session.Tokenizer)
                : null;
            bool hasTools = !string.IsNullOrEmpty(toolSystemPrompt);
            JsonElement? toolsSchema = hasTools && hasToolsProp ? toolsProp : null;
            if (hasTools)
            {
                messages = OpenAiToolCallHelper.InjectToolsIntoMessages(messages, toolSystemPrompt);
            }
            bool thinkingMode = explicitEnableThinking ?? defaultEnableThinking ?? modelHasThinkTag;
            if (effortMode == ReasoningEffortMode.Draft && thinkingMode)
            {
                messages = ReasoningBudgetPolicy.ApplyReasoningEffortToMessages(messages, effortMode);
            }
            string formattedPrompt = session.Tokenizer.FormatConversation(messages, thinkingMode: thinkingMode, sanitizeSystemAndTools: !hasTools);
            string completionId = $"chatcmpl-{Guid.NewGuid():N}";
            long createdTimestamp = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

            await inferenceLock.WaitAsync(ctx.RequestAborted);
            CancellationTokenSource? genCts = null;
            Task<GenerationResult>? genTask = null;
            try
            {
                if (session.CpuModel != null && !string.IsNullOrWhiteSpace(attachedLoraName))
                {
                    session.CpuModel.LoraWeights = selectedLora != null ? configuredLoraWeights : null;
                }
                if (!stream)
                {
                    var result = await GenerateServeAsync(formattedPrompt, options, formatChat: false, streamWriter: null, ct: ctx.RequestAborted);
                    sleepMemory?.RecordTurnCompletion(rawLastUser, result.Text);
                    var (cleanText, reasoningContent, parsedCalls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(result.Text, toolsSchema);
                    string? outContent = !thinkingMode || !string.IsNullOrEmpty(reasoningContent) ? cleanText : result.Text;
                    string finishReason = NormalizeOpenAiFinishReason(result.FinishReason);
                    List<OpenAiToolCallDto>? outToolCalls = null;
                    if (hasTools && parsedCalls.Count > 0)
                    {
                        outContent = string.IsNullOrEmpty(cleanText) ? null : cleanText;
                        finishReason = "tool_calls";
                        outToolCalls = new List<OpenAiToolCallDto>(parsedCalls.Count);
                        for (int i = 0; i < parsedCalls.Count; i++)
                        {
                            var pc = parsedCalls[i];
                            outToolCalls.Add(new OpenAiToolCallDto
                            {
                                Id = pc.Id,
                                Type = "function",
                                Function = new OpenAiToolCallFunctionDto { Name = pc.Name, Arguments = pc.ArgumentsJson }
                            });
                        }
                    }
                    var resp = new OpenAiChatCompletionResponse
                    {
                        Id = completionId,
                        Created = createdTimestamp,
                        Model = responseModel,
                        Choices =
                        [
                            new OpenAiChatChoice
                            {
                                Index = 0,
                                Message = new OllamaChatMessageDto
                                {
                                    Role = "assistant",
                                    Content = outContent,
                                    ReasoningContent = reasoningContent,
                                    ToolCalls = outToolCalls
                                },
                                FinishReason = finishReason
                            }
                        ],
                        Usage = new OpenAiUsage
                        {
                            PromptTokens = result.Metrics.PromptTokens,
                            CompletionTokens = result.Metrics.GeneratedTokens,
                            TotalTokens = result.Metrics.PromptTokens + result.Metrics.GeneratedTokens
                        },
                        Timings = new OpenAiTimings
                        {
                            CacheN = result.Metrics.CachedPromptTokens,
                            PromptN = result.Metrics.EvaluatedPromptTokens,
                            PromptMs = result.Metrics.PromptEvalDuration.TotalMilliseconds,
                            PromptPerSecond = result.Metrics.PromptTokensPerSecond,
                            PredictedN = result.Metrics.GeneratedTokens,
                            PredictedMs = result.Metrics.GenerationDuration.TotalMilliseconds,
                            PredictedPerSecond = result.Metrics.GenerationTokensPerSecond
                        }
                    };
                    await ctx.Response.WriteAsJsonAsync(resp, InferenceCliJsonContext.Default.OpenAiChatCompletionResponse, cancellationToken: ctx.RequestAborted);
                    return;
                }

                ctx.Response.ContentType = "text/event-stream";
                ctx.Response.Headers.CacheControl = "no-cache";

                var channel = Channel.CreateBounded<string>(new BoundedChannelOptions(128)
                {
                    SingleWriter = true,
                    SingleReader = true,
                    FullMode = BoundedChannelFullMode.Wait
                });
                genCts = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);
                CancellationToken genToken = genCts.Token;
                genTask = Task.Run(async () =>
                {
                    try
                    {
                        return await GenerateServeAsync(
                            formattedPrompt,
                            options,
                            formatChat: false,
                            streamWriter: channel.Writer,
                            ct: genToken);
                    }
                    finally
                    {
                        channel.Writer.Complete();
                    }
                });

                // Initial chunk with assistant role
                var initialChunk = new OpenAiChatChunkResponse
                {
                    Id = completionId,
                    Created = createdTimestamp,
                    Model = responseModel,
                    Choices =
                    [
                        new OpenAiChatChunkChoice
                        {
                            Index = 0,
                            Delta = new OpenAiChatDelta { Role = "assistant", Content = "" },
                            FinishReason = null
                        }
                    ]
                };
                await ctx.Response.WriteAsync($"data: {JsonSerializer.Serialize(initialChunk, InferenceCliJsonContext.Default.OpenAiChatChunkResponse)}\n\n", genToken);
                await ctx.Response.Body.FlushAsync(genToken);

                await foreach (var token in channel.Reader.ReadAllAsync(genToken))
                {
                    if (hasTools) continue;
                    var chunk = new OpenAiChatChunkResponse
                    {
                        Id = completionId,
                        Created = createdTimestamp,
                        Model = responseModel,
                        Choices =
                        [
                            new OpenAiChatChunkChoice
                            {
                                Index = 0,
                                Delta = new OpenAiChatDelta { Content = token },
                                FinishReason = null
                            }
                        ]
                    };
                    await ctx.Response.WriteAsync($"data: {JsonSerializer.Serialize(chunk, InferenceCliJsonContext.Default.OpenAiChatChunkResponse)}\n\n", genToken);
                    await ctx.Response.Body.FlushAsync(genToken);
                }

                var genResult = await genTask;
                sleepMemory?.RecordTurnCompletion(rawLastUser, genResult.Text);
                string finalReason = NormalizeOpenAiFinishReason(genResult.FinishReason);
                if (hasTools)
                {
                    var (cleanText, reasoningText, parsedCalls) = OpenAiToolCallHelper.ExtractToolCallsAndReasoning(genResult.Text, toolsSchema);
                    if (!string.IsNullOrEmpty(reasoningText))
                    {
                        var rChunk = new OpenAiChatChunkResponse
                        {
                            Id = completionId,
                            Created = createdTimestamp,
                            Model = responseModel,
                            Choices = [new OpenAiChatChunkChoice { Index = 0, Delta = new OpenAiChatDelta { ReasoningContent = reasoningText }, FinishReason = null }]
                        };
                        await ctx.Response.WriteAsync($"data: {JsonSerializer.Serialize(rChunk, InferenceCliJsonContext.Default.OpenAiChatChunkResponse)}\n\n", genToken);
                    }
                    if (!string.IsNullOrEmpty(cleanText))
                    {
                        var textChunk = new OpenAiChatChunkResponse
                        {
                            Id = completionId,
                            Created = createdTimestamp,
                            Model = responseModel,
                            Choices = [new OpenAiChatChunkChoice { Index = 0, Delta = new OpenAiChatDelta { Content = cleanText }, FinishReason = null }]
                        };
                        await ctx.Response.WriteAsync($"data: {JsonSerializer.Serialize(textChunk, InferenceCliJsonContext.Default.OpenAiChatChunkResponse)}\n\n", genToken);
                    }
                    if (parsedCalls.Count > 0)
                    {
                        finalReason = "tool_calls";
                        var streamCalls = new List<OpenAiToolCallDto>(parsedCalls.Count);
                        for (int i = 0; i < parsedCalls.Count; i++)
                        {
                            var pc = parsedCalls[i];
                            streamCalls.Add(new OpenAiToolCallDto
                            {
                                Index = i,
                                Id = pc.Id,
                                Type = "function",
                                Function = new OpenAiToolCallFunctionDto { Name = pc.Name, Arguments = pc.ArgumentsJson }
                            });
                        }
                        var tcChunk = new OpenAiChatChunkResponse
                        {
                            Id = completionId,
                            Created = createdTimestamp,
                            Model = responseModel,
                            Choices = [new OpenAiChatChunkChoice { Index = 0, Delta = new OpenAiChatDelta { ToolCalls = streamCalls }, FinishReason = null }]
                        };
                        await ctx.Response.WriteAsync($"data: {JsonSerializer.Serialize(tcChunk, InferenceCliJsonContext.Default.OpenAiChatChunkResponse)}\n\n", genToken);
                    }
                }
                var finalChunk = new OpenAiChatChunkResponse
                {
                    Id = completionId,
                    Created = createdTimestamp,
                    Model = responseModel,
                    Choices =
                    [
                        new OpenAiChatChunkChoice
                        {
                            Index = 0,
                            Delta = new OpenAiChatDelta(),
                            FinishReason = finalReason
                        }
                    ]
                };
                await ctx.Response.WriteAsync($"data: {JsonSerializer.Serialize(finalChunk, InferenceCliJsonContext.Default.OpenAiChatChunkResponse)}\n\n", genToken);
                if (includeUsage)
                {
                    var usageChunk = new OpenAiChatChunkResponse
                    {
                        Id = completionId,
                        Created = createdTimestamp,
                        Model = responseModel,
                        Choices = [],
                        Usage = new OpenAiUsage
                        {
                            PromptTokens = genResult.Metrics.PromptTokens,
                            CompletionTokens = genResult.Metrics.GeneratedTokens,
                            TotalTokens = genResult.Metrics.PromptTokens + genResult.Metrics.GeneratedTokens
                        }
                    };
                    await ctx.Response.WriteAsync($"data: {JsonSerializer.Serialize(usageChunk, InferenceCliJsonContext.Default.OpenAiChatChunkResponse)}\n\n", genToken);
                }
                await ctx.Response.WriteAsync("data: [DONE]\n\n", genToken);
                await ctx.Response.Body.FlushAsync(genToken);
            }
            finally
            {
                if (genCts != null)
                {
                    try { genCts.Cancel(); }
                    catch (ObjectDisposedException) { }
                }
                if (genTask != null)
                {
                    try
                    {
                        await genTask.ConfigureAwait(false);
                    }
                    catch (OperationCanceledException)
                    {
                    }
                    catch (ChannelClosedException)
                    {
                    }
                    catch (Exception) when (genCts?.IsCancellationRequested == true)
                    {
                    }
                }
                genCts?.Dispose();
                if (session.CpuModel != null && !string.IsNullOrWhiteSpace(attachedLoraName))
                {
                    session.CpuModel.LoraWeights = null;
                }
                inferenceLock.Release();
            }
        });

        // 4. GET /v1/models (OpenAI models endpoint; base model ID first per Glacier.Studio contract)
        app.MapGet("/v1/models", async (HttpContext ctx) =>
        {
            long now = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
            var data = new List<OpenAiModelEntry>(2)
            {
                new OpenAiModelEntry
                {
                    Id = modelName,
                    Created = now
                }
            };
            if (!string.IsNullOrWhiteSpace(attachedLoraName))
            {
                data.Add(new OpenAiModelEntry
                {
                    Id = $"{modelName}:{attachedLoraName}",
                    Created = now,
                    OwnedBy = "glacier-lora"
                });
            }
            await ctx.Response.WriteAsJsonAsync(
                new OpenAiModelsResponse { Data = data.ToArray() },
                InferenceCliJsonContext.Default.OpenAiModelsResponse,
                cancellationToken: ctx.RequestAborted);
        });

        // 4b. GET /api/sleep/status & POST /api/sleep/trigger (Promoted Glacier.Serve SleepMemoryService)
        app.MapGet("/api/sleep/status", async (HttpContext ctx) =>
        {
            var payload = sleepMemory != null
                ? sleepMemory.GetStatus()
                : new Glacier.Serve.Serialization.SleepMemoryStatusResponse { Enabled = false, TokenBudget = 0, State = "Disabled" };
            string json = JsonSerializer.Serialize(payload, Glacier.Serve.Serialization.ServeJsonContext.Default.SleepMemoryStatusResponse);
            ctx.Response.ContentType = "application/json; charset=utf-8";
            await ctx.Response.WriteAsync(json, ctx.RequestAborted);
        });

        app.MapPost("/api/sleep/trigger", async (HttpContext ctx) =>
        {
            if (sleepMemory == null)
            {
                string disabledJson = JsonSerializer.Serialize(
                    new Glacier.Serve.Serialization.SleepMemoryStatusResponse { Enabled = false, TokenBudget = 0, State = "Disabled" },
                    Glacier.Serve.Serialization.ServeJsonContext.Default.SleepMemoryStatusResponse);
                ctx.Response.StatusCode = 400;
                ctx.Response.ContentType = "application/json; charset=utf-8";
                await ctx.Response.WriteAsync(disabledJson, ctx.RequestAborted);
                return;
            }

            await sleepMemory.TriggerSleepAsync(ctx.RequestAborted);
            string json = JsonSerializer.Serialize(
                sleepMemory.GetStatus(),
                Glacier.Serve.Serialization.ServeJsonContext.Default.SleepMemoryStatusResponse);
            ctx.Response.ContentType = "application/json; charset=utf-8";
            await ctx.Response.WriteAsync(json, ctx.RequestAborted);
        });

        // 4c. GET /v1/sleep/status & POST /v1/sleep/trigger (Glacier.Studio contract)
        app.MapGet("/v1/sleep/status", async (HttpContext ctx) =>
        {
            var daemon = sleepMemory?.Daemon;
            var status = new Glacier.Serve.Serialization.SleepStatusResponse
            {
                Enabled = daemon != null,
                State = daemon != null ? daemon.CurrentState.ToString() : "Disabled",
                CompletedCycles = daemon?.CompletedSleepCycles ?? 0,
                TotalDreamsConsolidated = daemon?.TotalDreamsConsolidated ?? 0,
                PendingDreams = daemon?.PendingDreamCount ?? 0
            };
            string json = JsonSerializer.Serialize(status, Glacier.Serve.Serialization.ServeJsonContext.Default.SleepStatusResponse);
            ctx.Response.ContentType = "application/json; charset=utf-8";
            await ctx.Response.WriteAsync(json, ctx.RequestAborted);
        });

        app.MapPost("/v1/sleep/trigger", async (HttpContext ctx) =>
        {
            if (sleepMemory == null)
            {
                string disabledJson = JsonSerializer.Serialize(
                    new Glacier.Serve.Serialization.SleepTriggerResponse { Triggered = false, State = "Disabled" },
                    Glacier.Serve.Serialization.ServeJsonContext.Default.SleepTriggerResponse);
                ctx.Response.ContentType = "application/json; charset=utf-8";
                await ctx.Response.WriteAsync(disabledJson, ctx.RequestAborted);
                return;
            }

            var result = await sleepMemory.TriggerSleepAsync(ctx.RequestAborted);
            var daemon = sleepMemory.Daemon;
            var resp = result == null
                ? new Glacier.Serve.Serialization.SleepTriggerResponse
                {
                    Triggered = false,
                    State = daemon.CurrentState.ToString()
                }
                : new Glacier.Serve.Serialization.SleepTriggerResponse
                {
                    Triggered = true,
                    State = daemon.CurrentState.ToString(),
                    ExpertSlotIndex = result.ExpertSlotIndex,
                    TotalDreams = result.TotalDreamsGenerated,
                    AcceptedDreams = result.TotalDreamsAccepted,
                    AcceptanceRate = result.AcceptanceRate,
                    InitialLoss = result.InitialGkdLoss,
                    FinalLoss = result.FinalGkdLoss,
                    SynapticPruningSucceeded = result.SynapticPruningSucceeded
                };
            string json = JsonSerializer.Serialize(resp, Glacier.Serve.Serialization.ServeJsonContext.Default.SleepTriggerResponse);
            ctx.Response.ContentType = "application/json; charset=utf-8";
            await ctx.Response.WriteAsync(json, ctx.RequestAborted);
        });

        // 5. POST /api/chat (Ollama chat endpoint)
        app.MapPost("/api/chat", async (HttpContext ctx) =>
        {
            JsonElement req;
            try
            {
                req = await ctx.Request.ReadFromJsonAsync(InferenceCliJsonContext.Default.JsonElement, ctx.RequestAborted);
            }
            catch (JsonException)
            {
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsync("Invalid JSON payload.", ctx.RequestAborted);
                return;
            }
            catch (BadHttpRequestException)
            {
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsync("Bad request or body size limit exceeded.", ctx.RequestAborted);
                return;
            }

            var messages = ParseMessages(req, toolDialect, session.Tokenizer);
            if (messages.Count == 0)
            {
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsync("Messages array required.", ctx.RequestAborted);
                return;
            }

            string? reqModelChat = req.TryGetProperty("model", out var mcProp) && mcProp.ValueKind == JsonValueKind.String
                ? mcProp.GetString()?.Trim()
                : null;
            string? rawReqLoraChat = req.TryGetProperty("lora", out var lcProp) && lcProp.ValueKind == JsonValueKind.String
                ? lcProp.GetString()
                : null;
            var (loraErrStatusChat, loraErrTypeChat, loraErrMsgChat, selectedLoraChat) =
                ResolvePathBLoraRequest(reqModelChat, rawReqLoraChat, modelName, attachedLoraName);
            if (loraErrStatusChat.HasValue)
            {
                await WritePathBApiErrorAsync(ctx, loraErrStatusChat.Value, loraErrMsgChat!, loraErrTypeChat!);
                return;
            }

            bool stream = !req.TryGetProperty("stream", out var s) || s.ValueKind != JsonValueKind.False;
            if (!TryParseSamplingOptionsInternal(req, defaultMaxThinkTokens, out var options, out bool? explicitEnableThinking, out ReasoningEffortMode effortMode, out string? budgetErr))
            {
                await WritePathBApiErrorAsync(ctx, StatusCodes.Status400BadRequest, budgetErr!, "invalid_request_error");
                return;
            }
            string rawLastUser = ExtractLastUserMessage(messages);
            if (sleepMemory != null)
            {
                messages = await sleepMemory.ConsolidateMessagesAsync(messages, ctx.RequestAborted);
            }
            string? toolChoiceSummary = OpenAiToolCallHelper.ExtractToolChoiceSummary(
                req.TryGetProperty("tool_choice", out var tcProp) ? tcProp : (JsonElement?)null);
            bool hasToolsProp = req.TryGetProperty("tools", out var toolsProp);
            string? toolSystemPrompt = hasToolsProp
                ? OpenAiToolCallHelper.BuildToolSystemPrompt(toolsProp, toolChoiceSummary, toolDialect, session.Tokenizer)
                : null;
            bool hasTools = !string.IsNullOrEmpty(toolSystemPrompt);
            JsonElement? toolsSchema = hasTools && hasToolsProp ? toolsProp : null;
            if (hasTools)
            {
                messages = OpenAiToolCallHelper.InjectToolsIntoMessages(messages, toolSystemPrompt);
            }
            bool thinkingMode = explicitEnableThinking ?? defaultEnableThinking ?? modelHasThinkTag;
            if (effortMode == ReasoningEffortMode.Draft && thinkingMode)
            {
                messages = ReasoningBudgetPolicy.ApplyReasoningEffortToMessages(messages, effortMode);
            }
            string formattedPrompt = session.Tokenizer.FormatConversation(messages, thinkingMode: thinkingMode, sanitizeSystemAndTools: !hasTools);

            await inferenceLock.WaitAsync(ctx.RequestAborted);
            CancellationTokenSource? genCts = null;
            Task<GenerationResult>? genTask = null;
            try
            {
                if (session.CpuModel != null && !string.IsNullOrWhiteSpace(attachedLoraName))
                {
                    session.CpuModel.LoraWeights = selectedLoraChat != null ? configuredLoraWeights : null;
                }
                if (!stream)
                {
                    var result = await GenerateServeAsync(formattedPrompt, options, formatChat: false, streamWriter: null, ct: ctx.RequestAborted);
                    sleepMemory?.RecordTurnCompletion(rawLastUser, result.Text);
                    var respObj = new OllamaChatResponse
                    {
                        Model = modelName,
                        CreatedAt = DateTime.UtcNow.ToString("o"),
                        Message = new OllamaChatMessageDto { Role = "assistant", Content = result.Text },
                        Done = true,
                        TotalDuration = (long)(result.Metrics.TotalDuration.TotalSeconds * 1e9),
                        PromptEvalCount = result.Metrics.EvaluatedPromptTokens,
                        PromptEvalDuration = (long)(result.Metrics.PromptEvalDuration.TotalSeconds * 1e9),
                        EvalCount = result.Metrics.GeneratedTokens,
                        EvalDuration = (long)(result.Metrics.GenerationDuration.TotalSeconds * 1e9)
                    };
                    await ctx.Response.WriteAsJsonAsync(respObj, InferenceCliJsonContext.Default.OllamaChatResponse, cancellationToken: ctx.RequestAborted);
                    return;
                }

                ctx.Response.ContentType = "application/x-ndjson";
                var channel = Channel.CreateBounded<string>(new BoundedChannelOptions(128)
                {
                    SingleWriter = true,
                    SingleReader = true,
                    FullMode = BoundedChannelFullMode.Wait
                });
                genCts = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);
                CancellationToken genToken = genCts.Token;
                genTask = Task.Run(async () =>
                {
                    try
                    {
                        return await GenerateServeAsync(
                            formattedPrompt,
                            options,
                            formatChat: false,
                            streamWriter: channel.Writer,
                            ct: genToken);
                    }
                    finally
                    {
                        channel.Writer.Complete();
                    }
                });

                await foreach (var token in channel.Reader.ReadAllAsync(genToken))
                {
                    var chunk = new OllamaChatResponse
                    {
                        Model = modelName,
                        CreatedAt = DateTime.UtcNow.ToString("o"),
                        Message = new OllamaChatMessageDto { Role = "assistant", Content = token },
                        Done = false
                    };
                    await ctx.Response.WriteAsync(JsonSerializer.Serialize(chunk, InferenceCliJsonContext.Default.OllamaChatResponse) + "\n", genToken);
                    await ctx.Response.Body.FlushAsync(genToken);
                }

                var genResult = await genTask;
                sleepMemory?.RecordTurnCompletion(rawLastUser, genResult.Text);
                var finalChunk = new OllamaChatResponse
                {
                    Model = modelName,
                    CreatedAt = DateTime.UtcNow.ToString("o"),
                    Message = new OllamaChatMessageDto { Role = "assistant", Content = "" },
                    Done = true,
                    TotalDuration = (long)(genResult.Metrics.TotalDuration.TotalSeconds * 1e9),
                    PromptEvalCount = genResult.Metrics.EvaluatedPromptTokens,
                    PromptEvalDuration = (long)(genResult.Metrics.PromptEvalDuration.TotalSeconds * 1e9),
                    EvalCount = genResult.Metrics.GeneratedTokens,
                    EvalDuration = (long)(genResult.Metrics.GenerationDuration.TotalSeconds * 1e9)
                };
                await ctx.Response.WriteAsync(JsonSerializer.Serialize(finalChunk, InferenceCliJsonContext.Default.OllamaChatResponse) + "\n", genToken);
                await ctx.Response.Body.FlushAsync(genToken);
            }
            finally
            {
                if (genCts != null)
                {
                    try { genCts.Cancel(); }
                    catch (ObjectDisposedException) { }
                }
                if (genTask != null)
                {
                    try
                    {
                        await genTask.ConfigureAwait(false);
                    }
                    catch (OperationCanceledException)
                    {
                    }
                    catch (ChannelClosedException)
                    {
                    }
                    catch (Exception) when (genCts?.IsCancellationRequested == true)
                    {
                    }
                }
                genCts?.Dispose();
                if (session.CpuModel != null && !string.IsNullOrWhiteSpace(attachedLoraName))
                {
                    session.CpuModel.LoraWeights = null;
                }
                inferenceLock.Release();
            }
        });
    }

    public static (int? ErrorStatusCode, string? ErrorType, string? ErrorMessage, string? SelectedLora) ResolvePathBLoraRequest(
        string? reqModel,
        string? rawReqLora,
        string modelName,
        string? attachedLoraName)
    {
        string? explicitLora = null;
        if (rawReqLora != null)
        {
            if (string.IsNullOrWhiteSpace(rawReqLora))
            {
                return (
                    StatusCodes.Status400BadRequest,
                    "invalid_request_error",
                    "LoRA adapter name cannot be empty or whitespace.",
                    null);
            }
            explicitLora = rawReqLora.Trim();
        }

        string? modelLora = null;
        string trimmedModel = reqModel?.Trim() ?? string.Empty;
        if (!string.IsNullOrEmpty(trimmedModel) &&
            !string.Equals(trimmedModel, modelName, StringComparison.OrdinalIgnoreCase))
        {
            int colonIdx = trimmedModel.LastIndexOf(':');
            if (colonIdx >= 0)
            {
                string basePart = trimmedModel[..colonIdx].Trim();
                string adapterPart = trimmedModel[(colonIdx + 1)..].Trim();
                if (string.IsNullOrEmpty(basePart) || string.IsNullOrEmpty(adapterPart))
                {
                    return (
                        StatusCodes.Status400BadRequest,
                        "invalid_request_error",
                        $"Invalid model:adapter specifier '{trimmedModel}'.",
                        null);
                }
                modelLora = adapterPart;
            }
        }

        if (modelLora != null && explicitLora != null &&
            !string.Equals(modelLora, explicitLora, StringComparison.Ordinal))
        {
            return (
                StatusCodes.Status400BadRequest,
                "invalid_request_error",
                $"Conflicting LoRA adapter selection between model '{trimmedModel}' ('{modelLora}') and lora '{explicitLora}'.",
                null);
        }

        string? selectedLora = explicitLora ?? modelLora;
        if (selectedLora != null &&
            !string.Equals(selectedLora, attachedLoraName, StringComparison.Ordinal))
        {
            return (
                StatusCodes.Status404NotFound,
                "model_not_found",
                $"LoRA adapter '{selectedLora}' is not loaded on this server.",
                null);
        }

        return (null, null, null, selectedLora);
    }

    private static async Task WritePathBApiErrorAsync(HttpContext ctx, int statusCode, string message, string errorType)
    {
        var err = new Glacier.Serve.Serialization.ApiErrorResponse
        {
            Error = new Glacier.Serve.Serialization.ApiErrorDetail
            {
                Message = message,
                Type = errorType
            }
        };
        string errJson = JsonSerializer.Serialize(err, Glacier.Serve.Serialization.ServeJsonContext.Default.ApiErrorResponse);
        ctx.Response.StatusCode = statusCode;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(errJson, ctx.RequestAborted);
    }

    private static bool TryParseCliThinkBudget(string? raw, out int parsed)
    {
        if (string.IsNullOrWhiteSpace(raw))
        {
            parsed = 0;
            return false;
        }
        if (int.TryParse(raw.Trim(), out int intVal) && intVal == ReasoningBudgetPolicy.AutoBudgetSentinel)
        {
            parsed = ReasoningBudgetPolicy.AutoBudgetSentinel;
            return true;
        }
        return ReasoningBudgetPolicy.TryParseSetting(raw, out parsed);
    }

    public static SamplingOptions ParseSamplingOptions(JsonElement req, int defaultMaxThinkTokens = ReasoningBudgetPolicy.AutoBudgetSentinel)
    {
        if (!TryParseSamplingOptionsInternal(req, defaultMaxThinkTokens, out var options, out _, out _, out string? error))
        {
            throw new ArgumentOutOfRangeException(nameof(req), error);
        }
        return options;
    }

    private static bool TryParseSamplingOptionsInternal(
        JsonElement req,
        int defaultMaxThinkTokens,
        out SamplingOptions options,
        out bool? explicitEnableThinking,
        out string? errorMessage)
        => TryParseSamplingOptionsInternal(req, defaultMaxThinkTokens, out options, out explicitEnableThinking, out _, out errorMessage);

    private static bool TryParseSamplingOptionsInternal(
        JsonElement req,
        int defaultMaxThinkTokens,
        out SamplingOptions options,
        out bool? explicitEnableThinking,
        out ReasoningEffortMode effortMode,
        out string? errorMessage)
    {
        options = new SamplingOptions();
        explicitEnableThinking = null;
        effortMode = ReasoningEffortMode.Unspecified;
        errorMessage = null;

        if (req.TryGetProperty("temperature", out var tempProp) && tempProp.TryGetSingle(out float temp))
            options.Temperature = temp;
        if (req.TryGetProperty("top_p", out var topPProp) && topPProp.TryGetSingle(out float topP))
            options.TopP = topP;
        if (req.TryGetProperty("top_k", out var topKProp) && topKProp.TryGetInt32(out int topK))
            options.TopK = topK;
        if (req.TryGetProperty("max_tokens", out var maxTokProp) && maxTokProp.TryGetInt32(out int maxTok))
            options.MaxTokens = maxTok;
        else if (req.TryGetProperty("max_completion_tokens", out var maxCompProp) && maxCompProp.TryGetInt32(out int maxComp))
            options.MaxTokens = maxComp;
        if (req.TryGetProperty("repetition_penalty", out var repProp) && repProp.TryGetSingle(out float rep))
            options.RepetitionPenalty = rep;

        // Check nested Ollama "options" object
        if (req.TryGetProperty("options", out var subOpt) && subOpt.ValueKind == JsonValueKind.Object)
        {
            if (subOpt.TryGetProperty("temperature", out var subTemp) && subTemp.TryGetSingle(out float st))
                options.Temperature = st;
            if (subOpt.TryGetProperty("top_p", out var subTopP) && subTopP.TryGetSingle(out float sp))
                options.TopP = sp;
            if (subOpt.TryGetProperty("top_k", out var subTopK) && subTopK.TryGetInt32(out int sk))
                options.TopK = sk;
            if (subOpt.TryGetProperty("num_predict", out var subNum) && subNum.TryGetInt32(out int np))
                options.MaxTokens = np;
            if (subOpt.TryGetProperty("repeat_penalty", out var subRep) && subRep.TryGetSingle(out float sr))
                options.RepetitionPenalty = sr;
        }

        explicitEnableThinking = TryExtractEnableThinking(req);
        if (!explicitEnableThinking.HasValue &&
            req.TryGetProperty("options", out var optsForEnable) &&
            optsForEnable.ValueKind == JsonValueKind.Object)
        {
            explicitEnableThinking = TryExtractEnableThinking(optsForEnable);
        }

        string? rawEffort = TryExtractReasoningEffort(req);
        if (string.IsNullOrWhiteSpace(rawEffort) &&
            req.TryGetProperty("options", out var optsForEffort) &&
            optsForEffort.ValueKind == JsonValueKind.Object)
        {
            rawEffort = TryExtractReasoningEffort(optsForEffort);
        }
        if (!ReasoningBudgetPolicy.TryParseReasoningEffort(rawEffort, out effortMode))
        {
            errorMessage = $"Unsupported reasoning_effort '{rawEffort}'. Valid values: off, low, medium, high, draft.";
            return false;
        }
        explicitEnableThinking = ReasoningBudgetPolicy.ResolveEffectiveEnableThinking(explicitEnableThinking, effortMode);

        int configuredThinkBudget = defaultMaxThinkTokens;
        bool hasExplicitThinkBudget = false;
        if (!TryExtractThinkBudget(req, out hasExplicitThinkBudget, out int rootThinkBudget, out errorMessage))
        {
            return false;
        }
        if (hasExplicitThinkBudget)
        {
            configuredThinkBudget = rootThinkBudget;
        }
        if (req.TryGetProperty("options", out var optsForThink) && optsForThink.ValueKind == JsonValueKind.Object)
        {
            if (!TryExtractThinkBudget(optsForThink, out bool hasNestedThinkBudget, out int nestedThinkBudget, out errorMessage))
            {
                return false;
            }
            if (!hasExplicitThinkBudget && hasNestedThinkBudget)
            {
                hasExplicitThinkBudget = true;
                configuredThinkBudget = nestedThinkBudget;
            }
        }

        if (!hasExplicitThinkBudget && explicitEnableThinking.HasValue)
        {
            configuredThinkBudget = explicitEnableThinking.Value ? ReasoningBudgetPolicy.AutoBudgetSentinel : 0;
        }

        options.MaxReasoningTokens = ReasoningBudgetPolicy.ResolveBudget(configuredThinkBudget, options.MaxTokens);
        return true;
    }

    private static string? TryExtractReasoningEffort(JsonElement obj)
    {
        if (obj.TryGetProperty("chat_template_kwargs", out var kwargsProp)
            && kwargsProp.ValueKind == JsonValueKind.Object
            && kwargsProp.TryGetProperty("reasoning_effort", out var kwargsEffort)
            && kwargsEffort.ValueKind == JsonValueKind.String)
        {
            string? val = kwargsEffort.GetString();
            if (!string.IsNullOrWhiteSpace(val)) return val;
        }

        if (obj.TryGetProperty("reasoning_effort", out var effortProp)
            && effortProp.ValueKind == JsonValueKind.String)
        {
            return effortProp.GetString();
        }

        return null;
    }

    private static string ExtractLastUserMessage(List<(string Role, string Content)> messages)
    {
        for (int i = messages.Count - 1; i >= 0; i--)
        {
            if (messages[i].Role.Equals("user", StringComparison.OrdinalIgnoreCase))
            {
                return messages[i].Content;
            }
        }
        return messages.Count > 0 ? messages[^1].Content : "";
    }

    private static bool? TryExtractEnableThinking(JsonElement obj)
    {
        if (obj.TryGetProperty("chat_template_kwargs", out var kwargsProp)
            && kwargsProp.ValueKind == JsonValueKind.Object
            && kwargsProp.TryGetProperty("enable_thinking", out var kwargsEnableThinking))
        {
            if (kwargsEnableThinking.ValueKind == JsonValueKind.False) return false;
            if (kwargsEnableThinking.ValueKind == JsonValueKind.True) return true;
        }

        if (obj.TryGetProperty("enable_thinking", out var enableThinkingProp))
        {
            if (enableThinkingProp.ValueKind == JsonValueKind.False) return false;
            if (enableThinkingProp.ValueKind == JsonValueKind.True) return true;
        }

        return null;
    }

    private static bool TryExtractThinkBudget(JsonElement obj, out bool found, out int budget, out string? errorMessage)
    {
        found = false;
        budget = 0;
        errorMessage = null;

        foreach (string propName in new[] { "max_think_tokens", "max_thinking_tokens", "reasoning_budget" })
        {
            if (!obj.TryGetProperty(propName, out var prop) || prop.ValueKind == JsonValueKind.Null)
                continue;

            int parsedValue;
            if (prop.ValueKind == JsonValueKind.Number)
            {
                if (!prop.TryGetInt32(out int numVal))
                {
                    errorMessage = $"Invalid '{propName}': must be a valid 32-bit integer >= {ReasoningBudgetPolicy.AutoBudgetSentinel}.";
                    return false;
                }
                if (numVal < ReasoningBudgetPolicy.AutoBudgetSentinel)
                {
                    errorMessage = $"Reasoning budget '{propName}' ({numVal}) must be >= {ReasoningBudgetPolicy.AutoBudgetSentinel}.";
                    return false;
                }
                parsedValue = numVal;
            }
            else if (prop.ValueKind == JsonValueKind.False)
            {
                parsedValue = 0;
            }
            else if (prop.ValueKind == JsonValueKind.True)
            {
                parsedValue = ReasoningBudgetPolicy.AutoBudgetSentinel;
            }
            else if (prop.ValueKind == JsonValueKind.String)
            {
                string? raw = prop.GetString();
                if (!TryParseCliThinkBudget(raw, out parsedValue))
                {
                    errorMessage = $"Invalid reasoning budget '{raw}' for '{propName}'.";
                    return false;
                }
            }
            else
            {
                errorMessage = $"Unsupported JSON token '{prop.ValueKind}' for '{propName}'.";
                return false;
            }

            if (!found)
            {
                found = true;
                budget = parsedValue;
            }
        }

        return true;
    }

    private static List<(string Role, string Content)> ParseMessages(JsonElement req)
        => ParseMessages(req, ToolDialect.GenericJson, tokenizer: null);

    private static List<(string Role, string Content)> ParseMessages(
        JsonElement req,
        ToolDialect toolDialect,
        Glacier.Inference.Tokenizer.BpeTokenizer? tokenizer)
    {
        var list = new List<(string Role, string Content)>();
        if (!req.TryGetProperty("messages", out var messages) || messages.ValueKind != JsonValueKind.Array)
            return list;

        var pendingToolResponses = new List<(string Name, string CallId, string Content)>();

        void FlushPendingTools()
        {
            if (pendingToolResponses.Count == 0) return;
            list.Add(("tool_user", OpenAiToolCallHelper.FormatToolResponseGroup(pendingToolResponses, toolDialect, tokenizer)));
            pendingToolResponses.Clear();
        }

        foreach (var m in messages.EnumerateArray())
        {
            string role = m.TryGetProperty("role", out var r) ? r.GetString() ?? "user" : "user";
            string content = "";
            if (m.TryGetProperty("content", out var c))
            {
                if (c.ValueKind == JsonValueKind.String)
                {
                    content = c.GetString() ?? "";
                }
                else if (c.ValueKind == JsonValueKind.Array)
                {
                    var sb = new StringBuilder();
                    foreach (var part in c.EnumerateArray())
                    {
                        if (part.TryGetProperty("type", out var typeProp) &&
                            typeProp.GetString() == "text" &&
                            part.TryGetProperty("text", out var textProp))
                        {
                            sb.Append(textProp.GetString());
                        }
                    }
                    content = sb.ToString();
                }
            }

            if (string.Equals(role, "tool", StringComparison.OrdinalIgnoreCase))
            {
                string callId = m.TryGetProperty("tool_call_id", out var tcid) && tcid.ValueKind == JsonValueKind.String
                    ? tcid.GetString() ?? ""
                    : "";
                string toolName = m.TryGetProperty("name", out var tn) && tn.ValueKind == JsonValueKind.String
                    ? tn.GetString() ?? ""
                    : "";
                pendingToolResponses.Add((toolName, callId, content));
                continue;
            }

            FlushPendingTools();

            if (m.TryGetProperty("tool_calls", out var tcArray) &&
                tcArray.ValueKind == JsonValueKind.Array &&
                tcArray.GetArrayLength() > 0)
            {
                var calls = new List<(string Name, string ArgumentsJson)>();
                foreach (var tc in tcArray.EnumerateArray())
                {
                    if (tc.TryGetProperty("function", out var fn) && fn.ValueKind == JsonValueKind.Object)
                    {
                        string fnName = fn.TryGetProperty("name", out var np) ? np.GetString() ?? "" : "";
                        string fnArgs = fn.TryGetProperty("arguments", out var ap)
                            ? (ap.ValueKind == JsonValueKind.String ? ap.GetString() ?? "{}" : ap.GetRawText())
                            : "{}";
                        if (!string.IsNullOrEmpty(fnName))
                            calls.Add((fnName, fnArgs));
                    }
                }
                if (calls.Count > 0)
                {
                    string formattedCalls = OpenAiToolCallHelper.FormatAssistantToolCalls(calls, toolDialect, tokenizer);
                    content = string.IsNullOrWhiteSpace(content)
                        ? formattedCalls
                        : $"{content.TrimEnd()}\n{formattedCalls}";
                }
            }

            list.Add((role, content));
        }

        FlushPendingTools();
        return list;
    }

    internal static string NormalizeOpenAiFinishReason(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return "stop";

        string trimmed = raw.Trim();
        return trimmed switch
        {
            "stop" or "length" or "tool_calls" or "content_filter" or "function_call" => trimmed,
            _ => "stop"
        };
    }

    // =========================================================================
    // Additive Unified OpenAI Multimodal Serving (Glacier.Serve + Glacier.Media)
    // =========================================================================

    private static bool TryMatchServeOption(
        string[] args,
        ref int index,
        string flag,
        string optionName,
        out string? value,
        out bool hasError)
    {
        value = null;
        hasError = false;
        if (flag == optionName)
        {
            if (!TryRequireFlagValue(args, ref index, flag, out string val))
            {
                hasError = true;
                return true;
            }
            value = val;
            return true;
        }
        string prefix = optionName + "=";
        if (flag.StartsWith(prefix, StringComparison.Ordinal))
        {
            value = flag[prefix.Length..];
            if (string.IsNullOrWhiteSpace(value))
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.Error.WriteLine($"Error: {optionName} requires a non-empty value.");
                Console.ResetColor();
                hasError = true;
            }
            return true;
        }
        return false;
    }

    private static async Task<int> RunStandaloneMediaServeAsync(
        string host,
        int port,
        string? apiKey,
        string? ttsModelPath,
        string? ttsVoicesPath,
        string? fluxModelPath,
        string? wanModelPath,
        string? embedModelPath,
        string? embedMmprojPath,
        string? mediaDeviceStr)
    {
        using OpenAiMediaService mediaService = CreateCliOpenAiMediaService(
            ttsModelPath,
            ttsVoicesPath,
            fluxModelPath,
            wanModelPath,
            embedModelPath,
            embedMmprojPath,
            mediaDeviceStr);

        var serveBuilder = GlacierServeApp.CreateBuilder()
            .UseHost(host)
            .UsePort(port);
        if (!string.IsNullOrEmpty(apiKey))
        {
            Console.WriteLine("API Auth:     Enabled (Bearer)");
            serveBuilder.UseBearerAuth(apiKey);
        }

        using var serveApp = serveBuilder.Build();
        serveApp.MapOpenAiMediaEndpoints(mediaService);
        PrintMediaServeSummary(mediaService);

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) =>
        {
            e.Cancel = true;
            cts.Cancel();
        };

        await serveApp.StartAsync(cts.Token);

        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine($"\n>>> Glacier.Serve unified multimodal server running on http://{host}:{port}");
        Console.WriteLine("    Endpoints: /v1/audio/speech, /v1/audio/transcriptions, /v1/images/generations, /v1/videos/generations, /v1/embeddings, /v1/media/capabilities");
        Console.ResetColor();

        try
        {
            await Task.Delay(Timeout.Infinite, cts.Token);
        }
        catch (TaskCanceledException)
        {
        }

        return 0;
    }

    private static OpenAiMediaService CreateCliOpenAiMediaService(
        string? ttsModelPath,
        string? ttsVoicesPath,
        string? fluxModelPath,
        string? wanModelPath,
        string? embedModelPath,
        string? embedMmprojPath,
        string? mediaDeviceStr)
    {
        MediaDevicePreference mediaDevice = OpenAiMediaService.ParseDevicePreference(mediaDeviceStr);
        ISpeechSynthesizer? synthesizer = null;
        string ttsModelId = "kitten-tts";
        DiffusionGgufPipeline? imagePipeline = null;
        string imageModelId = "flux-schnell";
        VideoGenerationPipeline? videoPipeline = null;
        string videoModelId = "wan-2.1";
        EmbeddingGemma2Model? embeddingModel = null;
        string embedModelId = "embeddinggemma-2";

        try
        {
            if (!string.IsNullOrWhiteSpace(ttsModelPath))
            {
                string trimmedTts = ttsModelPath.Trim();
                if (trimmedTts.Equals("procedural", StringComparison.OrdinalIgnoreCase) ||
                    trimmedTts.Equals("formant", StringComparison.OrdinalIgnoreCase))
                {
                    synthesizer = new ProceduralFormantTtsEngine();
                    ttsModelId = "procedural-formant";
                }
                else if (trimmedTts.Equals("kokoro", StringComparison.OrdinalIgnoreCase))
                {
                    synthesizer = new KokoroTtsEngine();
                    ttsModelId = "kokoro-formant";
                }
                else
                {
                    string resolvedVoices = !string.IsNullOrWhiteSpace(ttsVoicesPath)
                        ? ttsVoicesPath
                        : ResolveCompanionFile(trimmedTts, "kitten-voices.safetensors", "voices.safetensors")
                            ?? throw new FileNotFoundException(
                                $"TTS voices pack not found alongside '{trimmedTts}'. Pass --tts-voices <path>.");
                    string? configPath = ResolveCompanionFile(trimmedTts, "config.json");
                    synthesizer = new KittenTtsEngine(trimmedTts, resolvedVoices, configPath);
                    ttsModelId = Path.GetFileNameWithoutExtension(trimmedTts);
                }
            }

            if (!string.IsNullOrWhiteSpace(fluxModelPath))
            {
                var fluxModel = DiffusionGgufModel.Open(fluxModelPath);
                try
                {
                    imagePipeline = new DiffusionGgufPipeline(fluxModel);
                    imageModelId = Path.GetFileNameWithoutExtension(fluxModelPath);
                }
                catch
                {
                    fluxModel.Dispose();
                    throw;
                }
            }

            if (!string.IsNullOrWhiteSpace(wanModelPath))
            {
                videoPipeline = new VideoGenerationPipeline(modelPath: wanModelPath);
                videoModelId = Path.GetFileNameWithoutExtension(wanModelPath);
            }

            if (!string.IsNullOrWhiteSpace(embedModelPath))
            {
                var embedOpts = new EmbeddingGemma2Options
                {
                    Device = mediaDevice == MediaDevicePreference.Cpu ? EmbeddingDevice.Cpu : EmbeddingDevice.Auto
                };
                embeddingModel = EmbeddingGemma2Model.Load(embedModelPath, embedOpts);
                embedModelId = Path.GetFileNameWithoutExtension(embedModelPath);
                if (!string.IsNullOrWhiteSpace(embedMmprojPath))
                {
                    embeddingModel.AttachMultimodalProjector(embedMmprojPath);
                }
            }

            return new OpenAiMediaService(new OpenAiMediaServiceOptions
            {
                SpeechSynthesizer = synthesizer,
                TtsModelId = ttsModelId,
                ImagePipeline = imagePipeline,
                ImageModelId = imageModelId,
                VideoPipeline = videoPipeline,
                VideoModelId = videoModelId,
                EmbeddingModel = embeddingModel,
                EmbeddingModelId = embedModelId,
                PreferredDevice = mediaDevice
            });
        }
        catch
        {
            synthesizer?.Dispose();
            imagePipeline?.Dispose();
            videoPipeline?.Dispose();
            embeddingModel?.Dispose();
            throw;
        }
    }

    private static string? ResolveCompanionFile(string primaryPath, params string[] candidateNames)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(primaryPath));
        if (string.IsNullOrEmpty(dir)) return null;
        foreach (string name in candidateNames)
        {
            string candidate = Path.Combine(dir, name);
            if (File.Exists(candidate))
                return candidate;
        }
        return null;
    }

    private static void PrintMediaServeSummary(OpenAiMediaService service)
    {
        Glacier.Serve.Serialization.MediaCapabilitiesResponse caps = service.GetCapabilities();
        Console.WriteLine($"Media Topo:   {caps.Topology} (DiT={caps.DitDevice}, VAE={caps.VaeDevice}, Overlap={caps.SupportsConcurrentStageOverlap})");
        if (caps.Engines.TtsLoaded)
            Console.WriteLine($"Media TTS:    {caps.Engines.TtsModel} ({caps.Engines.TtsBackend}, {caps.Engines.TtsSampleRate} Hz, neural={caps.Engines.TtsNeural})");
        if (caps.Engines.SttLoaded)
            Console.WriteLine($"Media STT:    {caps.Engines.SttModel} ({caps.Engines.SttBackend}, local={caps.Engines.SttLocal})");
        if (caps.Engines.ImageLoaded)
            Console.WriteLine($"Media Image:  {caps.Engines.ImageModel} ({caps.Engines.ImageBackend})");
        if (caps.Engines.VideoLoaded)
            Console.WriteLine($"Media Video:  {caps.Engines.VideoModel} ({caps.Engines.VideoBackend})");
        if (caps.Engines.EmbeddingsLoaded)
            Console.WriteLine($"Media Embed:  {caps.Engines.EmbeddingsModel} ({caps.Engines.EmbeddingsBackend}, {caps.Engines.EmbeddingsDimensions}d, img={caps.Engines.EmbeddingsSupportsImages}, aud={caps.Engines.EmbeddingsSupportsAudio})");
    }

    private static void MapAspNetOpenAiMediaEndpoints(WebApplication app, OpenAiMediaService service)
    {
        app.MapPost("/v1/audio/speech", async (HttpContext ctx) =>
        {
            await ExecuteAspNetMediaAsync(ctx, async () =>
            {
                Glacier.Serve.Serialization.OpenAiSpeechRequest? req = await ctx.Request.ReadFromJsonAsync(
                    Glacier.Serve.Serialization.ServeJsonContext.Default.OpenAiSpeechRequest,
                    ctx.RequestAborted);
                if (req == null)
                    throw new ArgumentException("Invalid JSON request body for /v1/audio/speech.");

                MediaBinaryResponse res = await service.SynthesizeSpeechAsync(req, ctx.RequestAborted);
                await WriteAspNetMediaBinaryAsync(ctx, res);
            });
        });

        app.MapPost("/v1/audio/transcriptions", async (HttpContext ctx) =>
        {
            await ExecuteAspNetMediaAsync(ctx, async () =>
            {
                using var bodyMs = new MemoryStream();
                await ctx.Request.Body.CopyToAsync(bodyMs, ctx.RequestAborted);
                byte[] rawBody = bodyMs.ToArray();
                if (rawBody.Length == 0)
                    throw new ArgumentException("Request body must contain audio data.");

                string? contentType = ctx.Request.ContentType;
                ReadOnlyMemory<byte> audioBytes = rawBody;
                string? fileName = null;
                string? fileContentType = contentType;
                string? language = ctx.Request.Query["language"].FirstOrDefault();
                string? responseFormat = ctx.Request.Query["response_format"].FirstOrDefault();
                int sampleRate = int.TryParse(ctx.Request.Query["sample_rate"].FirstOrDefault(), out int qSr) && qSr > 0
                    ? qSr
                    : MediaRagInterop.EmbeddingAudioSampleRate;

                if (!string.IsNullOrEmpty(contentType) &&
                    contentType.Contains("multipart/form-data", StringComparison.OrdinalIgnoreCase))
                {
                    string? boundary = OpenAiMediaEndpoints.ExtractMultipartBoundary(contentType);
                    if (string.IsNullOrEmpty(boundary))
                        throw new ArgumentException("Missing multipart/form-data boundary parameter.");

                    var parsed = OpenAiMediaEndpoints.ParseMultipartFormData(rawBody, boundary);
                    if (parsed.FileBytes.IsEmpty)
                        throw new ArgumentException("Multipart request is missing required audio 'file' part.");

                    audioBytes = parsed.FileBytes;
                    fileName = parsed.FileName;
                    fileContentType = parsed.FileContentType;
                    if (parsed.Fields.TryGetValue("language", out string? fl) && !string.IsNullOrWhiteSpace(fl))
                        language = fl;
                    if (parsed.Fields.TryGetValue("response_format", out string? ff) && !string.IsNullOrWhiteSpace(ff))
                        responseFormat = ff;
                    if (parsed.Fields.TryGetValue("sample_rate", out string? fsr) && int.TryParse(fsr, out int parsedSr) && parsedSr > 0)
                        sampleRate = parsedSr;
                }

                MediaBinaryResponse res = await service.TranscribeAudioAsync(
                    audioBytes,
                    fileName,
                    fileContentType,
                    language,
                    responseFormat,
                    sampleRate,
                    ctx.RequestAborted);
                await WriteAspNetMediaBinaryAsync(ctx, res);
            });
        });

        app.MapPost("/v1/images/generations", async (HttpContext ctx) =>
        {
            await ExecuteAspNetMediaAsync(ctx, async () =>
            {
                Glacier.Serve.Serialization.OpenAiImageGenerationRequest? req = await ctx.Request.ReadFromJsonAsync(
                    Glacier.Serve.Serialization.ServeJsonContext.Default.OpenAiImageGenerationRequest,
                    ctx.RequestAborted);
                if (req == null)
                    throw new ArgumentException("Invalid JSON request body for /v1/images/generations.");

                MediaBinaryResponse res = await service.GenerateImagesAsync(req, ctx.RequestAborted);
                await WriteAspNetMediaBinaryAsync(ctx, res);
            });
        });

        app.MapPost("/v1/videos/generations", async (HttpContext ctx) =>
        {
            await ExecuteAspNetMediaAsync(ctx, async () =>
            {
                Glacier.Serve.Serialization.OpenAiVideoGenerationRequest? req = await ctx.Request.ReadFromJsonAsync(
                    Glacier.Serve.Serialization.ServeJsonContext.Default.OpenAiVideoGenerationRequest,
                    ctx.RequestAborted);
                if (req == null)
                    throw new ArgumentException("Invalid JSON request body for /v1/videos/generations.");

                MediaBinaryResponse res = await service.GenerateVideoAsync(req, ctx.RequestAborted);
                await WriteAspNetMediaBinaryAsync(ctx, res);
            });
        });

        app.MapPost("/v1/embeddings", async (HttpContext ctx) =>
        {
            await ExecuteAspNetMediaAsync(ctx, async () =>
            {
                Glacier.Serve.Serialization.OpenAiEmbeddingRequest? req = await ctx.Request.ReadFromJsonAsync(
                    Glacier.Serve.Serialization.ServeJsonContext.Default.OpenAiEmbeddingRequest,
                    ctx.RequestAborted);
                if (req == null)
                    throw new ArgumentException("Invalid JSON request body for /v1/embeddings.");

                Glacier.Serve.Serialization.OpenAiEmbeddingResponse res = await service.CreateEmbeddingsAsync(req, ctx.RequestAborted);
                byte[] payload = JsonSerializer.SerializeToUtf8Bytes(res, Glacier.Serve.Serialization.ServeJsonContext.Default.OpenAiEmbeddingResponse);
                await WriteAspNetMediaBinaryAsync(ctx, new MediaBinaryResponse(payload, "application/json; charset=utf-8"));
            });
        });

        app.MapGet("/v1/media/capabilities", async (HttpContext ctx) =>
        {
            await ExecuteAspNetMediaAsync(ctx, async () =>
            {
                Glacier.Serve.Serialization.MediaCapabilitiesResponse caps = service.GetCapabilities();
                byte[] payload = JsonSerializer.SerializeToUtf8Bytes(caps, Glacier.Serve.Serialization.ServeJsonContext.Default.MediaCapabilitiesResponse);
                await WriteAspNetMediaBinaryAsync(ctx, new MediaBinaryResponse(payload, "application/json; charset=utf-8"));
            });
        });
    }

    private static async Task ExecuteAspNetMediaAsync(HttpContext ctx, Func<Task> action)
    {
        try
        {
            await action();
        }
        catch (MediaServiceUnavailableException ex)
        {
            await WritePathBApiErrorAsync(ctx, StatusCodes.Status503ServiceUnavailable, ex.Message, "service_unavailable");
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or InvalidDataException or JsonException or BadHttpRequestException)
        {
            await WritePathBApiErrorAsync(ctx, StatusCodes.Status400BadRequest, ex.Message, "invalid_request_error");
        }
        catch (NotSupportedException ex)
        {
            await WritePathBApiErrorAsync(ctx, StatusCodes.Status501NotImplemented, ex.Message, "not_implemented");
        }
    }

    private static async Task WriteAspNetMediaBinaryAsync(HttpContext ctx, MediaBinaryResponse res)
    {
        ctx.Response.StatusCode = res.StatusCode;
        ctx.Response.ContentType = res.ContentType;
        ctx.Response.ContentLength = res.Payload.Length;
        await ctx.Response.Body.WriteAsync(res.Payload, ctx.RequestAborted);
    }
}
