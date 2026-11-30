![Glacier.Inference Banner](docs/images/glacier_inference_universal_banner.jpg)

# Glacier.Inference

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![.NET 10](https://img.shields.io/badge/.NET-10.0-purple.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Inference.svg)](https://www.nuget.org/packages/Glacier.Inference/)

`Glacier.Inference` is a local AI inference runtime, standalone CLI (`glacier-ai`), and OpenAI/Ollama-compatible HTTP server written in pure C# for .NET 10.

If you want to run open-weight LLMs, embeddings, image generation, video synthesis, or local text-to-speech on Windows, Linux, or Android—or embed model execution directly inside a C# app without installing Python, PyTorch, or the CUDA Toolkit—`Glacier.Inference` handles model loading and hardware acceleration in-process by calling your installed OS GPU drivers (`nvcuda.dll`, `d3d12.dll`, Vulkan, AMD HIP) or multi-core CPU SIMD.

## Install

```bash
# Embed inside a C# application
dotnet add package Glacier.Inference

# Install the CLI tool globally
dotnet tool install --global Glacier.Inference.Cli
```

## Quick Start

### Stream Tokens From C#

```csharp
using Glacier.Inference.Engine;
using Glacier.Inference.Sampling;

using var session = new InferenceSession("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf");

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

### Run or Serve From the Terminal

```bash
glacier-ai devices
glacier-ai run "models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" "Explain quicksort in C#."
glacier-ai serve "models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" --port 11434 --host 127.0.0.1
```

## What You Can Do

| Workload | Supported Models & Formats (GGUF / Safetensors) |
| :--- | :--- |
| **Chat & Reasoning LLMs** | Llama 3 / 3.1 / 3.2 / 3.3, DeepSeek-V2 / V3 / R1, Qwen 2.5 / 3 / 3.5 / 3.6 / 3.8 (`TRL1..TRL6`), Gemma 4, Phi-3 / Phi-4, Mistral / Devstral |
| **OpenAI & Ollama API Server** | Drop-in `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/api/chat`, `/api/generate`, `/api/tags` with optional `GLACIER_API_KEY` auth |
| **Multimodal Embeddings** | EmbeddingGemma 2 (`EmbeddingGemma2Model`) across text, audio, image, and video inputs |
| **Image & Video Generation** | FLUX.1 Schnell/Dev diffusion (`glacier-ai image`) and Wan 2.1 video synthesis to APNG/GIF/AVI (`glacier-ai video`) |
| **Speech Synthesis & STT** | KittenTTS neural speech synthesis, Kokoro acoustic formant TTS, and OpenAI-compatible Whisper STT (`glacier-ai voice`) |

## Platform & Compatibility

- Targets Windows, Linux, and Android on `.NET 10`, with Native AOT support and zero external C++ runtime installers.
- Automatically selects NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`), Direct3D 12 (Windows), Vulkan 1.1/1.3, AMD HIP (`amdhip64.dll` / `/dev/kfd`), multi-GPU `--split`, or AVX-512 / AVX2 / ARM64 NEON CPU SIMD.
- On Linux, `Qwen35VulkanModel` accelerates hybrid Qwen 3.5/3.6/3.8 models (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and NariQ `TRL1..TRL6`) with FP16 KV caching, batched cooperative-matrix (WMMA) and Wave32 Q8 MoE prefill, and GPU speculative MTP decoding; unsupported tensor formats such as `IQ4_XS` log a clear reason and fall back to CPU execution.

## Benchmarks

Every number below comes from executed runs on physical machines using greedy decoding (`--temp 0`, `--ctx 4096`) or BenchmarkDotNet (`ShortRun`). Full CLI flags, prompt text, and environment switches live in [benchmarks.md](docs/benchmarks.md).

### GPU End-to-End LLM Speeds

| Model | Hardware & Backend | Prompt Read | Typing Speed | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `Qwen3.6-35B-A3B` (`Q4_K_M`, MoE + MTP-3) | Radeon 890M 64 GB Linux (Vulkan) | `343 tok/s` | **34.1–43.8 tok/s** | Beats `llama.cpp` plain (`14.7 tok/s`) and V2 MTP (`40.6 tok/s`) on code (`Code256`: `10.50 s` wall) |
| `Gemma-4-26B-A4B-it` (`Q4_K_M`, MoE) | Radeon 890M 64 GB Linux (Vulkan) | `285.4 tok/s` | **29.0 tok/s** | `llama.cpp` Vulkan V2 baseline: `147.2` read / `15.9 tok/s` |
| `Ternary-Bonsai-2.5` (`Q2_0`, 27B + MTP-4) | RTX 3060 12 GB Windows (CUDA) | `216.7 tok/s` | **56.7 tok/s** | `60.0%` draft accept, `3.41x` speedup, `0` fallbacks (`4.83 s` answer) |
| `TwIL-8B` (`Q4_K_M`, 40-layer Granite) | RTX 3060 12 GB Windows (CUDA `Q8_K` + `MMA_Q8K`) | `365.8–1,002.8 tok/s` | **46.7–48.5 tok/s** | `Q8_K` INT32-accumulated Tensor Core prefill + FlashAttention (`llama.cpp`: `1,447` read / `51.6 tok/s`) |
| `Qwen2.5-7B-Instruct` (`Q4_K_M`) | RTX 4060 8 GB Laptop (CUDA `Q8_K` + `MMA_Q8K`) | `1,317.6 tok/s` | **51.1 tok/s** | Prefill at 128 tok (`64` tok: `1,021.1 tok/s`); `+11.6%` decode over FP32 (`45.8 tok/s`) |
| `Qwen3-4B-Instruct-2507` (`Q4_K_M`) | RTX 3060 12 GB Windows (CUDA Graph) | `114.2 tok/s` | **71.0 tok/s** | `glacier-ai bench`, 128 tokens |

### CPU Microbenchmarks (Ryzen AI 9 HX 370, .NET 10.0.15, Dim = 3584)

| Kernel | Mean Latency | Allocated | Notes |
| :--- | :---: | :---: | :--- |
| `VecDotF32` | `137.6 ns` | `0 B` | Single-row FP32 AVX-512 dot product ([benchmarks.md](docs/benchmarks.md)) |
| `VecDotQ8_0` | `353.6 ns` | `0 B` | Quantized `Q8_0` dot product |
| `VecDotQ4_K` | `425.2 ns` | `0 B` | Quantized `Q4_K` dot product |
| `VecDotF16` | `505.1 ns` | `0 B` | **9.3x** faster via bit-exact AVX-512 widening |
| `MatVecMul_Q8_0` | `245.5 us` | `5.32 KB` | `3584×3584` multithreaded CPU GEMV |
| `MatVecMul_Q4_K` | `284.3 us` | `5.54 KB` | `3584×3584` multithreaded CPU GEMV |

Reproduce CPU microbenchmarks locally:

```bash
dotnet run --project benchmarks/Glacier.Inference.Benchmarks/Glacier.Inference.Benchmarks.csproj -c Release -- --job short --filter *
```

## Documentation

- [User Manual](docs/manual.md) — installation options, full C# & CLI reference, HTTP server auth, `--split` multi-GPU, VRAM sizing, image/video/voice, systemd setup, and troubleshooting
- [Architecture](docs/architecture.md) — memory-mapped loading, ring-buffer KV cache, quantization blocks, HAL backends, and ADRs
- [Benchmarks](docs/benchmarks.md) — cross-machine physical runs, multimodal VAE timings, and BenchmarkDotNet tables
- [Vulkan Backend Notes](docs/VULKAN_BACKEND.md) — Linux RADV kernel pipeline, memory placement constraints, and re-quantization measurements
- [MLA Decoupled RoPE](docs/explanation/mla_decoupled_rope.md) & [YaRN RoPE Scaling](docs/explanation/yarn_rope_scaling.md) — positional encoding specs
- [Chat Formatting Protocols](docs/reference/chat_formatting_protocols.md) — ChatML and model template rules
- [Changelog](CHANGELOG.md) — release history

## License & Credits

Licensed under the [MIT License](LICENSE).

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
