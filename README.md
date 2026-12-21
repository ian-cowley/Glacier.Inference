![Glacier.Inference Banner](assets/banner.jpg)

# Glacier.Inference

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Inference.svg)](https://www.nuget.org/packages/Glacier.Inference/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Inference` is a local AI inference runtime, standalone CLI (`glacier-ai`), and OpenAI/Ollama-compatible HTTP server written in pure C# for `.NET 10+`.

It runs open-weight LLMs (Llama 3, DeepSeek-V2/V3/R1, Qwen 2.5–3.8 including `TRL1..TRL6`, Gemma 4, Phi-3/4, Mistral), `EmbeddingGemma 2` multimodal embeddings, `FLUX.1` / `Wan 2.1` diffusion media, and `Kokoro` / `KittenTTS` / `Whisper` audio directly on Windows, Linux, and Android. Model weights memory-map via unmanaged `NativeMemory` spans and dispatch onto installed OS GPU drivers (`nvcuda.dll`, `d3d12.dll`, Vulkan 1.1/1.3, AMD HIP) or multi-core CPU SIMD (`AVX-512`, `AVX2`, `NEON`) with zero Python or CUDA Toolkit installs.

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

Measured with greedy decoding (`--temp 0`, `--ctx 4096`) and BenchmarkDotNet (`ShortRun`) across physical machines:

| Model / Kernel | Hardware & Backend | Prompt Read (`pp`) / Latency | Typing Speed (`tg`) / Speedup | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`Qwen3.6-35B-A3B`** (`Q4_K_M`, MTP-3) | Radeon 890M 64 GB Linux (Vulkan) | `305.5–411.7` (`622.3` pk) | **39.1–43.2 tok/s** | V2 **`171/200`** (`20/20` tools, `403.3 s` vs `llama.cpp` `158/200`) |
| **`Gemma-4-26B-A4B-it`** (`UD-Q4_K_M`) | Radeon 890M 64 GB Linux (Vulkan) | `313.6–360.0 tok/s` | **13.5–15.7 tok/s** (`21.9` pk) | V2 **`182/200`**, V3 **`135/180`** (beats `llama.cpp` `120/180`) |
| **`Qwen3.5-35B-A3B`** (`Q4_K_M`, MoE) | Radeon 680M 64 GB Win (Vulkan) | `73.1–130.8 tok/s` | **23.8–24.4 tok/s** | Beats `llama.cpp` V2 (**`143/200`**), V3 (**`90/180`**), & `tg` |
| **`Ternary-Bonsai-2.5`** (`Q2_0`, 27B, MTP-4) | RTX 3060 12 GB Win (CUDA) | `326.1–405.1 tok/s` | **56.7–59.4 tok/s** | Matches `llama.cpp` MTP-4 (`59.4`); V2 **`157/200`** vs `145` |
| **`Qwen2.5-7B-Instruct`** (`Q4_K_M`) | RTX 4060 8 GB Win (`MMA_Q8K`) | `1,317.6 tok/s` | **51.1 tok/s** | `+11.6%` decode vs FP32 (`45.8`); `Qwen3-4B` RTX 3060: **71.0 tok/s** |
| **`RamTieredQsaKvPool`** (`Q8_0` QSA KV) | RTX 4060 8 GB Win (D3D12) | `87.13 MiB` VRAM (`32K–1M`) | **1.666 ms/L** (`524K`), **1.720** (`1M`) | `3/3` needles at `1M` (`235.1x` VRAM saved vs FP16 OOM) |
| **`TieredMoe` & D3D12 Hosted MoE** | RTX 4060 8 GB Win (Vk / D3D12) | `2.26x pp` / `4.87x pp` | **1.95x tg** (`212.31` synthetic) | `VkMegaArena` `101.3x` `AllocStorm`, `9.17x` `qsa_flash_attn`, `4.30x` prefix switch |
| **CPU `R4` & Kernels (`Dim=3584`)** | Ryzen AI 9 HX 370 (`.NET 10.0.15`) | `VecDotF32` `137.6 ns` (`0 B`) | **1.56x** `Q8_0_R4`, **83.5x** O(1) lookup | **9.3x** `VecDotF16`/`Ternary256`, **1.50x** `CsvSvdLmHead` exact argmax |
| **FP32 `SgemmNT` & `Gemma 4` SIMD (`v1.15.0`)** | Ryzen AI 9 HX 370 (AVX-512) | `155.1–178.8 GFLOPS` (`0 B`) | **7.77x** Subsample, **4.02x** LogMel | **1.78x** Bicubic; Vision HF golden **`0.999942`**, Audio `0.988144` |

Every full model table (`TwIL-8B`, `Gemma-4-31B`, `NariQ`, `v1.15.0` `SgemmNT` & `Gemma 4` multimodal SIMD, AMD HIP vs Vulkan `v1.14.0`, V2/V3 4-host sweeps, `FLUX.1`, `EmbeddingGemma 2`, `Kokoro`, and CLI reproduction flags) is preserved in [docs/benchmarks.md](docs/benchmarks.md).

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
