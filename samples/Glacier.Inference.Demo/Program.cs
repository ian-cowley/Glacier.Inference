using System;
using System.IO;
using Glacier.Inference.Engine;
using Glacier.Inference.Hardware;
using Glacier.Inference.Sampling;

string? modelPath = null;
string prompt = "Explain quicksort in C#.";

for (int i = 0; i < args.Length; i++)
{
    if ((args[i] == "--model" || args[i] == "-m") && i + 1 < args.Length)
        modelPath = args[++i];
    else if ((args[i] == "--prompt" || args[i] == "-p") && i + 1 < args.Length)
        prompt = args[++i];
}

// 1. Hardware & SIMD Capability Probe (runs offline with zero model weights)
HardwareRuntimeSnapshot snapshot = HardwareRuntimeProfiler.CaptureSnapshot();
Console.WriteLine($"OS: {snapshot.OsDescription}");
Console.WriteLine($"CPU: {snapshot.CpuName} ({snapshot.LogicalCores} threads, SIMD: {snapshot.ActiveSimdTier})");
Console.WriteLine($"Host RAM: {snapshot.AvailableRamGb:F1} / {snapshot.TotalRamGb:F1} GiB free");
Console.WriteLine($"Active Device: {snapshot.ActiveDevice.Name} ({snapshot.ActiveDevice.RecommendedEngine})");

Console.WriteLine("\nDetected Devices:");
foreach (DeviceInfo dev in DeviceManager.GetDevices())
{
    Console.WriteLine(
        $"  [{dev.Index}] {dev.Name} | Vendor={dev.Vendor} | NPU={dev.IsNpu} | " +
        $"VRAM={dev.DedicatedVramGb:F2} GiB | Recommended={dev.RecommendedEngine}");
}

// 2. Offline Sampler & Prompt Formatting Demonstration
var sampler = new Sampler(seed: 42);
float[] rawLogits = [0.2f, 4.5f, float.NaN, 3.8f, 1.1f, float.PositiveInfinity, 2.7f, -1.2f];
int repaired = Sampler.SanitizeLogits(rawLogits);

int greedyToken = sampler.Sample((float[])rawLogits.Clone(), SamplingOptions.Greedy);
var topPOptions = new SamplingOptions { Temperature = 0.7f, TopK = 4, TopP = 0.9f, RepetitionPenalty = 1.1f, MaxTokens = 128 };
int sampledToken = sampler.Sample((float[])rawLogits.Clone(), topPOptions, recentTokens: [3, 4]);

string chatMlPrompt = $"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
Console.WriteLine($"\nSampler check: repaired={repaired} non-finite logits, greedyId={greedyToken}, topPId={sampledToken}");
Console.WriteLine($"Formatted ChatML prompt ({chatMlPrompt.Length} chars):\n{chatMlPrompt}");

// 3. Optional live GGUF generation when --model <path.gguf> is supplied
if (!string.IsNullOrWhiteSpace(modelPath))
{
    if (!File.Exists(modelPath))
    {
        Console.Error.WriteLine($"Model file not found: {modelPath}");
        return 1;
    }

    using var session = new InferenceSession(modelPath);
    Console.WriteLine($"Loaded {Path.GetFileName(modelPath)} on {session.ActiveDevice}");
    await session.GenerateAsync(prompt, topPOptions, onToken: Console.Write);
    Console.WriteLine();
}
else
{
    Console.WriteLine("Pass --model <path.gguf> to run end-to-end token streaming.");
}

return 0;
