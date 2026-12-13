# Getting Started with Glacier.Inference

This guide shows how to install `Glacier.Inference` (either as an embedded .NET 10 library or via the `glacier-ai` global CLI) and stream your first local GGUF completion.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) or newer
- A local GGUF model checkpoint (for example `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` or `Qwen3-4B-Instruct-Q4_K_M.gguf`)
- Optional OS GPU driver (NVIDIA CUDA, Direct3D 12, Vulkan 1.1/1.3, or AMD ROCm/HIP); otherwise CPU AVX-512 / AVX2 / NEON runs automatically

## Step 1: Install the CLI or Library

Choose either the standalone CLI tool or the NuGet library for C# applications:

```bash
# Option A: Global CLI
dotnet tool install --global Glacier.Inference.Cli

# Option B: Embedded C# library
dotnet new console -n InferenceQuickStart
cd InferenceQuickStart
dotnet add package Glacier.Inference
```

## Step 2: Run from the Terminal (`glacier-ai`)

Inspect detected GPUs and CPU SIMD features, then run a prompt or start an OpenAI/Ollama-compatible server:

```bash
glacier-ai devices
glacier-ai run "models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" "Explain quicksort in C#."
glacier-ai serve "models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" --port 11434 --host 127.0.0.1
```

## Step 3: Stream Tokens from C#

If using the library directly, replace `Program.cs` with:

```csharp
using Glacier.Inference.Engine;
using Glacier.Inference.Sampling;

using var session = new InferenceSession("models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf");

var options = new SamplingOptions
{
    Temperature = 0.7f,
    TopP = 0.9f,
    MaxTokens = 128
};

await session.GenerateAsync("Explain quicksort in C#.", options, onToken: token =>
{
    Console.Write(token);
});
```

## Step 4: Run the Demo & Repository Tests

From a clone of `Glacier.Inference`, run the offline hardware/SIMD probe and sampler demo (or pass `--model <path.gguf>`), then run the unit suite:

```bash
dotnet run -c Release --project samples/Glacier.Inference.Demo/Glacier.Inference.Demo.csproj
dotnet test Glacier.Inference.slnx -c Release
```

## Next Steps

- Read the [User Manual](../manual.md) for CLI flags, HTTP auth (`GLACIER_API_KEY`), `--split` multi-GPU execution, and multimodal audio/image/video commands.
- Explore [Speculative Decoding](../manual/speculative-decoding.md) and [Memory Pipelines & NPU](../manual/memory-pipelines-and-npu.md).
- Review [Architecture](../architecture.md) and [Benchmarks](../benchmarks.md) for backend trade-offs and physical hardware speeds.
