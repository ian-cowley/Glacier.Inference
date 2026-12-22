![Glacier.Inference Banner](assets/banner.jpg)

# Glacier.Inference

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Inference.svg)](https://www.nuget.org/packages/Glacier.Inference/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Inference` is a local AI inference runtime, standalone CLI (`glacier-ai`), and OpenAI/Ollama-compatible HTTP server written in pure C# for `.NET 10+`.

It runs open-weight LLMs (Llama 3, DeepSeek-V2/V3/R1, Qwen 2.5–3.8 including `TRL1..TRL6`, Gemma 4, Phi-3/4, Mistral), `EmbeddingGemma 2` multimodal embeddings, `FLUX.1` / `Wan 2.1` diffusion media, and `Kokoro` / `KittenTTS` / `Whisper` audio directly on Windows, Linux, macOS, and Android. Model weights memory-map via unmanaged `NativeMemory` spans and dispatch onto installed OS GPU/NPU drivers (`nvcuda.dll`, `d3d12.dll`, Vulkan 1.1/1.3, AMD HIP, Apple Silicon Metal 4 `MTLGPUFamilyApple11` zero-copy UMA, and AMD XDNA 2 NPU sidecars) or multi-core CPU SIMD (`AVX-512`, `AVX2`, `NEON`) with zero Python or CUDA Toolkit installs.

![Glacier.Inference Overview](assets/overview.jpg)

## Quick Start

```bash
dotnet add package Glacier.Inference
# Or install the standalone CLI tool globally:
dotnet tool install --global Glacier.Inference.Cli
```

```csharp
using Glacier.Inference.Engine;
using Glacier.Inference.Sampling;

using var session = new InferenceSession("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf");
await session.GenerateAsync(
    "Explain quicksort in C#.",
    new SamplingOptions { Temperature = 0.7f, TopP = 0.9f, MaxTokens = 128 },
    onToken: Console.Write);
```

```bash
glacier-ai devices
glacier-ai run "models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" "Explain quicksort in C#."
glacier-ai serve "models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" --port 11434 --host 127.0.0.1

# Co-hosted or standalone OpenAI multimodal serving (/v1/audio/*, /v1/images/*, /v1/videos/*, /v1/embeddings, /v1/media/capabilities)
glacier-ai serve --port 11434 --tts-model "models/kitten/kitten-nano.safetensors" --tts-voices "models/kitten/kitten-voices.safetensors" --embed-model "models/embeddinggemma-2-Q8_0.gguf" --embed-mmproj "models/mmproj-embeddinggemma-2-Q8_0.gguf" --media-device auto

# Wave 1-3 FLUX image & Wan video CLI flags (solvers, CFG-Zero*/APG, TaylorSeer, Img2Img/I2V/FLF2V, QOI/Y4M/MJPEG, DivPrune)
glacier-ai image generate "crystal glacier at dawn" --solver unipc2m --guidance-mode cfg_zero_star --forecaster teacache --codec qoi --out dawn.qoi
glacier-ai video generate "aerial fjord flyover" --solver unipc2m --guidance-mode cfg_zero_star --image start.png --last-image end.png --strength 0.75 --format y4m --out fjord.y4m
glacier-ai video query frames_dir "Describe motion" --compress divprune --keep-ratio 0.25
```

## Highlights

### Performance at a Glance (One Line Per Machine)

Measured on physical hardware with deterministic greedy decoding (`--temp 0`, `--ctx 4096`):

![Glacier.Inference Local LLM Fleet Speed at a Glance](assets/llm-fleet-at-a-glance.svg)

| Model | Machine & Accelerator | Time to First Token (`TTFT`) | Tokens/sec (`tok/s`) | Time to Complete |
| :--- | :--- | ---: | ---: | :--- |
| **`Qwen3-4B-Instruct`** (`Q4_K_M`, `2.37 GB`) | **Win11 Laptop** · NVIDIA RTX 4060 8 GB (CUDA) | **`56.0 ms`** *(`1,196.6 pp`)* | **`85.9 tok/s`** | **`1.55 s`** *(128-token C# answer)* |
| **`Qwen3-4B`** / **`TwIL-8B`** (`Q4_K_M`) | **Beast Desktop** · NVIDIA RTX 3060 12 GB (CUDA) | **`90.0 ms`** *(`494.6 ms` @ `516`p)* | **`71.0`** / **`48.2 tok/s`** | **`3.23 s`** *(128-token `8B` answer)* |
| **`Ternary-Bonsai-2.5`** (`27B Q2_0`, MTP-4) | **Beast Desktop** · NVIDIA RTX 3060 12 GB (CUDA) | **`140.6 ms`** *(`405.1 pp`)* | **`59.4 tok/s`** | **`4.83 s`** *(256-token answer · V2 `157/200`)* |
| **`Qwen3-4B-Instruct`** (`Q4_K_M`, `2.37 GB`) | **Apple M6 Mac Mini** · Metal 4 GPU (`Apple11`, 32 GiB UMA) | **`237.3 ms`** *(`282.4 pp`)* | **`45.6 tok/s`** | **`3.05 s`** *(128-token C# answer · `80.5%` UMA BW)* |
| **`Qwen3.6-35B-A3B`** (`Q4_K_M` MoE, MTP-3) | **EVO-X1 Workstation** · AMD Radeon 890M 64 GB (Linux Vulkan) | **`239.1 ms`** *(`280.2 pp`)* | **`43.4 tok/s`** *(`33.5` plain)* | **`403.3 s`** *(full 30-task V2 suite · `171/200`)* |
| **`bonsai:8b`** (`Q1_0`) / **`qwen3:0.6b`** (`Q4NX`) | **Ryzen AI 9 HX 370** · AMD XDNA 2 NPU (`FastFlowLM v1.0.17`) | **`322.8 ms`** / **`414.0 ms`** | **`39.2`** / **`101.4 tok/s`** | **`41.4 ms`** *(Linux) / **`53.7 ms`** (Win11) `256d` embed* |
| **`Qwen3.5-35B-A3B`** (MoE) / **`Qwen3-4B`** | **MinisForum64** · AMD Radeon 680M 64 GB (Win11 Vulkan / D3D12) | `130.8` / `92.5 tok/s` prefill | **`24.4`** / **`20.0 tok/s`** | **`441.9 s`** *(12-task V3 suite · beats `llama.cpp`)* |

- **Long-Context & Tiered MoE Efficiency:** `RamTieredQsaKvPool` (`Q8_0` sparse KV) holds **1M-token context** inside **`87.13 MiB` VRAM** (`1.72 ms/layer`, `235.1x` VRAM saved vs FP16 OOM), while `TieredMoe` and 4-slot D2D GPU prefix caching cut multi-turn context switches up to **`4.30x`**.
- **Zero-Allocation Hot Paths:** Batched Metal 4 single-`MTLCommandBuffer` forward passes (`8.0x` lower dispatch overhead), CUDA Graph replay + device-side sampling, `VkMegaArena` sub-allocation, and AVX-512 / ARM64 NEON SIMD kernels (`0 B` steady managed allocations).

Full model matrices (`Gemma-4-26B`/`31B`, `NariQ`, AMD HIP vs Vulkan `v1.14.0`, `v1.15.0` `Gemma 4` multimodal SIMD, `FLUX.1`, `EmbeddingGemma 2`, `Kokoro`, and CLI reproduction commands) live in [docs/benchmarks.md](docs/benchmarks.md).

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — install `glacier-ai` or NuGet package and stream your first prompt
- [User Manual](docs/manual.md) — CLI reference, HTTP server auth, `--split` multi-GPU, VRAM sizing, image/video/voice, and systemd
- [Specialized Manuals](docs/manual/speculative-decoding.md) — [Speculative Decoding](docs/manual/speculative-decoding.md), [Memory Pipelines & NPU](docs/manual/memory-pipelines-and-npu.md), [Embeddings & Media](docs/manual/embeddings-and-media.md), [Evaluation & Formats](docs/manual/continuum-evaluation-and-formats.md)
- [Architecture](docs/architecture.md) & [Vulkan Backend Notes](docs/VULKAN_BACKEND.md) — mmap weight banks, HAL backends, `TriAttention`, and RADV memory layout
- [Benchmarks](docs/benchmarks.md), [Demo Sample](samples/Glacier.Inference.Demo/Program.cs) & [Changelog](CHANGELOG.md) — complete hardware/BenchmarkDotNet runs, offline probe demo, and release history

## Part of the Glacier Ecosystem

`Glacier.Inference` is the core model execution runtime inside the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

| Repository | Integration |
| :--- | :--- |
| **[Glacier.Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)** | Catalog, Rosetta Stone, architecture blueprint, and multi-package tutorials across all Glacier repos |
| **[Glacier.Serve](https://github.com/ian-cowley/Glacier.Serve)** | Native AOT HTTP server with continuous batching, OpenAI, and KServe v2 endpoints |
| **[Glacier.Engine](https://github.com/ian-cowley/Glacier.Engine)** | Bare-metal C++20/Vulkan engine (formerly `Glacier.Strix`) bound by `Qwen4StrixNativeModel` on AMD Strix Point |
| **[Glacier.Quant](https://github.com/ian-cowley/Glacier.Quant)** | Supplies `GLTRIA01` TriAttention sidecars, `STXCSV64` LM heads, and block kernels |
| **[Glacier.Tune](https://github.com/ian-cowley/Glacier.Tune)** | Fine-tunes LoRA/DPO adapters and merges standalone GGUFs over shared `NativeGpuDriver` |

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))

Developed by Ian Cowley, Antigravity (Google DeepMind), and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
