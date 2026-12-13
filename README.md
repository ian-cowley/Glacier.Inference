![Glacier.Inference Banner](assets/banner.jpg)

# Glacier.Inference

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Inference.svg)](https://www.nuget.org/packages/Glacier.Inference/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Inference` is a local AI inference runtime, standalone CLI (`glacier-ai`), and OpenAI/Ollama-compatible HTTP server written in pure C# for .NET 10+.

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
- Automatically selects NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`), Direct3D 12 (Windows), Vulkan 1.1/1.3, multi-arch Wave32/Wave64 AMD HIP (`amdhip64_7.dll` / `libamdhip64.so.7` across `gfx1150`, `gfx1100`, `gfx1200`, `gfx90a`, `gfx942`), multi-GPU `--split`, or AVX-512 / AVX2 / ARM64 NEON CPU SIMD.
- On Linux APUs, `Glacier.Strix` and `Qwen35VulkanModel` keep small-batch consumer APU decode on Vulkan 1.4 RADV (`1.268 ms/tok` vs `1.993 ms/tok` HIP on EVO-X1 Radeon 890M); AMD HIP serves CDNA data-center GPUs, Windows AMD fallback, `30x` faster cold start (`45.0 ms` vs `1,358.3 ms`), and shared `NativeGpuDriver` interop with `Glacier.Tune`.
- On Linux, `Qwen35VulkanModel` accelerates hybrid Qwen 3.5/3.6/3.8 models (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and NariQ `TRL1..TRL6`) with FP16 KV caching, batched cooperative-matrix (WMMA) and Wave32 Q8 MoE prefill, GPU speculative MTP decoding, and segmented `DEVICE_LOCAL` VRAM expert slot caching (`Qwen35VulkanModel.TieredMoe`) with concurrent CPU SIMD overflow; unsupported tensor formats such as `IQ4_XS` log a clear reason and fall back to CPU execution. For `Qwen4-35B-A3B` on AMD Strix Point APUs, `Qwen4StrixNativeModel` provides a NativeAOT `[LibraryImport]` P/Invoke bridge (`StrixLoadOptions`) to `libglacier_strix`.
- On Windows Direct3D 12, `Qwen3HybridD3D12Model` pairs chunk-grouped Hosted MoE execution, `O(1)` `GpuResidentSlotManager` tracking, and RAM-tiered `Q8_0` QSA KV pooling (`RamTieredQsaKvPool` + VRAM/RAM-aware `KvCachePrecision.Auto`) to run `524K–1M` contexts inside `8 GB` VRAM GPUs.
- On CPU and unmanaged KV caches, `TriAttentionSidecar` (`GLTRIA01` v1 / `triattention.*` GGUF metadata) and `TriAttentionEvictor` support cosine/pre-RoPE decode-time KV cache eviction across `Fp32`/`Fp16`/`Fp8`/`Q8_0`/`Q4_0`, alongside `CsvSvdLmHead` (`STXCSV64`) and `O(1)` `PromptLookupDraftProvider` + `HybridLookupMtpDraftProvider`.

## Benchmarks

Every number below comes from executed runs on physical machines using greedy decoding (`--temp 0`, `--ctx 4096`) or BenchmarkDotNet (`ShortRun`). Full CLI flags, prompt text, and environment switches live in [benchmarks.md](docs/benchmarks.md).

### GPU End-to-End LLM Speeds

| Model | Hardware & Backend | Prompt Read | Typing Speed | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `Qwen3.6-35B-A3B` (`Q4_K_M`, MoE + MTP-3) | Radeon 890M 64 GB Linux (Vulkan) | `305.5–411.7 tok/s` (`622.3` peak) | **39.1–43.2 tok/s** | V2 suite: **`171/200`** (`20/20` tools, `403.3 s` vs `llama.cpp` `158/200` / `464.6 s`) |
| `Gemma-4-26B-A4B-it` (`UD-Q4_K_M`, MoE) | Radeon 890M 64 GB Linux (Vulkan) | `313.6–360.0 tok/s` | **13.5–15.7 tok/s** (`21.9` peak) | V2 **`182/200`** (`2.45x` `llama.cpp` `pp`), V3 **`135/180`** (beats `llama.cpp` `120/180`) |
| `Gemma-4-31B-it` (`UD-Q4_K_XL`, Dense) | Radeon 890M 64 GB Linux (Vulkan) | `73.8–86.9 tok/s` | **3.4–3.9 tok/s** | Ties `llama.cpp` accuracy (`179/200` V2, `135/180` V3) with zero device-loss crashes |
| `Qwen3.5-35B-A3B` (`Q4_K_M`, MoE) | Radeon 680M 64 GB Windows (Vulkan) | `73.1–130.8 tok/s` | **23.8–24.4 tok/s** | Beats `llama.cpp` across V2 (**`143/200`** vs `134`), V3 (**`90/180`** vs `75`), `tg`, & `22.8%` V3 wall |
| `Ternary-Bonsai-2.5` (`Q2_0`, 27B + MTP-4) | Radeon 890M 64 GB Linux (ROCm HIP) | `100.6–121.8 tok/s` | **14.2–15.1 tok/s** | V2 **`151/200`** (ties `llama.cpp`), V3 `105/180`; `Code256` `15.1 tok/s` (`3.28x` MTP) |
| `TwIL-8B` (`Q4_K_M`, 40-layer Granite) | Radeon 890M 64 GB Linux (Vulkan) | `351.3–424.6 tok/s` | **14.0–16.3 tok/s** | `Code256` `+23.3%` read / `+11.8%` decode; `Debug256` `+2.1%` read / `-3.8%` decode vs `llama.cpp` (`285.0–416.0` / `14.6`) |
| `TwIL-8B` (`Q4_K_M`, 40-layer Granite) | RTX 3060 12 GB Windows (CUDA `Q8_K` + `MMA_Q8K`) | `1,410.5 tok/s` (`1,503.6` batch) | **47.9–48.2 tok/s** (`50.0` kernel) | `-2.5%` prefill and `-3.1%` kernel decode vs `llama.cpp` (`1,447.3` read / `51.6 tok/s`); CLI decode includes `~0.8 ms/tok` host loop |
| `Ternary-Bonsai-2.5` (`Q2_0`, 27B + MTP-4) | RTX 3060 12 GB Windows (CUDA) | `326.1–405.1 tok/s` | **56.7–59.4 tok/s** | Matches `llama.cpp` MTP-4 decode (`59.4 tok/s`), `2.20x` W14 (`27.0`), V2 **`157/200`** vs `145/200` |
| `Qwen3.8-27B-NariQ` (`2.5` / `3.0 bpw`) | RTX 3060 12 GB Windows (CUDA Graph) | `216.2` / `173.0 tok/s` | **22.4** / **21.5 tok/s** (`23.8` graph) | V2 **`156/200`** (`672.6 s` vs `llama.cpp` `691.0 s`) / **`165/200`** (`120/180` V3) |
| `Qwen2.5-7B-Instruct` (`Q4_K_M`) | RTX 4060 8 GB Laptop (CUDA `Q8_K` + `MMA_Q8K`) | `1,317.6 tok/s` | **51.1 tok/s** | Prefill at 128 tok (`64` tok: `1,021.1 tok/s`); `+11.6%` decode over FP32 (`45.8 tok/s`) |
| `Qwen3-4B-Instruct-2507` (`Q4_K_M`) | RTX 3060 12 GB Windows (CUDA Graph) | `114.2 tok/s` | **71.0 tok/s** | `glacier-ai bench`, 128 tokens |

Runtime highlights (`Machine B` RTX 4060 + Radeon 890M, [benchmarks.md](docs/benchmarks.md)):
- **Multi-slot D2D GPU prefix cache** (Vulkan `vkCmdCopyBuffer`, CUDA `cuMemcpyDtoDAsync`, D3D12 `CopyBufferRegion`, 4 LRU slots): cuts side-request prefix resume (`L=256 + 16` after 32-tok interruption on synthetic 8-layer Qwen3.5) from `6.53 -> 2.47 ms` on RTX 4060 Vulkan (**2.65x**), `22.67 -> 5.27 ms` on Radeon 890M (**4.30x**), and `10.04 -> 3.61 ms` on CUDA (**2.78x**) with `0.00` D2D restore diff.
- **Vulkan runtime & QSA FlashAttention**: `VkMegaArena` 16 MiB slab allocator (`101.3x` faster `AllocStorm` on RTX 4060, `12.0x` on Radeon 890M), Wave32 `qsa_flash_attn` (`0.195 ms` vs `1.789 ms` = **9.17x** on RTX 4060; `0.244 ms` vs `1.493 ms` = **6.12x** on Radeon 890M, `maxDiff <= 4.31e-9`), pre-recorded secondary command buffers (`1.13x` single-token `ForwardDeviceOnly` on RTX 4060), and auto-gated zero-copy `TreeWY` DeltaNet verify (`-87.4%` snapshot VRAM).
- **Tiered MoE & Long-Context `Q8_0` QSA KV (`v1.12.0`, RTX 4060 8 GB)**:
  - **D3D12 Chunk-Grouped Hosted MoE** (`Qwen3HybridD3D12Model`): `4.87x` prefill speedup (`335.4 -> 1,633.9 tok/s`, reducing per-token syncs from `2*chunkSize` to `2`/layer), `O(1)` 3,200-slot lookup (`55.5 ns/probe`), `.gmoe.profile` prewarming, and lock-free multi-GPU disjoint peer guard.
  - **RAM-Tiered `Q8_0` QSA KV Pool (`RamTieredQsaKvPool`)**: Pins QSA VRAM to **`87.13 MiB`** across `32K–1M` context (`235.1x` savings vs `20.00 GiB` FP16 at `1M`), passing `3/3` needles at `524K` (`1.666 ms/layer`) and `1M` (`1.720 ms/layer`, `cos >= 0.999966`) on 8 GB VRAM where Full-VRAM FP16 OOMs.
  - **Vulkan VRAM Expert Slot Cache (`Qwen35VulkanModel.TieredMoe`)**: Async `_tieredCmdBuf`/`_tieredFence` + `Parallel.For` CPU overflow delivers **`2.26x` prefill** (`180.09 -> 406.63 tok/s`) and **`1.95x` decode** (`108.60 -> 212.31 tok/s`) at `90.9%` hit rate (`cos=1.000000`).
- **Vulkan Adaptive `R`/WG, Shared-Expert Overlap & `CostGatedDraftPolicy` (`v1.13.1`):** Default-enabled adaptive rows-per-workgroup (`GLACIER_VK_MV_ADAPT`, `WG_TARGET=1024`) + MoE shared-expert overlap (`GLACIER_VK_SHARED_OVERLAP`), lifting Fedora RADV 890M `Qwen3.6-35B-A3B` MoE **`+3.30%`** (`28.32 -> 29.26 tok/s`, `GreedyExact=True`) and `Qwen3.5-4B` **`+0.74%`** (`27.55 -> 27.76 tok/s`, `GreedyExact=True`), alongside `CostGatedDraftPolicy` `MaxContextForDFlash=8192` + 8-pass DFlash probation.
- **CPU `R4` Repacking, Streaming Prefetch & CUDA Host-Loop Fusion**: Opt-in `GLACIER_CPU_REPACK=1` (`RepackedWeightKernels`) converts `Q8_0` (`0%` size overhead) and `Q4_K` (`+2.7%` size overhead) dense CPU matrices into 64B-aligned 4-row-interleaved strips (`+18.7%–35.2%` on `Q8_0`, `+11.9%–23.5%` on `Q4_K` Cold-DRAM), paired with `Sse.Prefetch0` in `VecDot4RowsQ4_K_Q8`/`VecDot4RowsQ6_K_Q8` (`+14%–25%` Cold-DRAM on `Q6_K`). On CUDA, `Qwen2GpuModel` captures `argmax_kernel` + pinned 4B D2H inside `_graphExecLogits` (`0.0003 ms/call` greedy) and pairs with pinned async `CudaDeviceSampler` shortlist transfers (`-16% to -28%` vs 608 KB logits copy+sample on `151,936` vocab), alongside pinned host staging in `Qwen35CudaModel.ForwardCore`.

### CPU Microbenchmarks (Ryzen AI 9 HX 370, .NET 10.0.15, Dim = 3584)

| Kernel | Mean Latency | Allocated | Notes |
| :--- | :---: | :---: | :--- |
| `VecDotF32` | `137.6 ns` | `0 B` | Single-row FP32 AVX-512 dot product ([benchmarks.md](docs/benchmarks.md)) |
| `VecDotQ8_0` | `353.6 ns` | `0 B` | Quantized `Q8_0` dot product |
| `VecDotQ4_K` | `425.2 ns` | `0 B` | Quantized `Q4_K` dot product |
| `VecDotF16` | `505.1 ns` | `0 B` | **9.3x** faster via bit-exact AVX-512 widening |
| `MatVecMul_Q8_0` | `194.3 us` | `0 B` | `3584×3584` multithreaded CPU GEMV (stock layout) |
| `MatVecMul_Q8_0_R4` | `124.4 us` | `0 B` | `3584×3584` 64B-aligned 4-row-interleaved (`GLACIER_CPU_REPACK=1`, **1.56x**) |
| `MatVecMul_Q4_K` | `121.6 us` | `0 B` | `3584×3584` multithreaded CPU GEMV (with `Sse.Prefetch0`) |
| `MatVecMul_Q4_K_R4` | `101.5 us` | `0 B` | `3584×3584` 64B-aligned 4-row-interleaved (`GLACIER_CPU_REPACK=1`, **1.20x**) |
| `MatVecMul_Q6_K` | `164.5 us` | `0 B` | `3584×3584` multithreaded CPU GEMV (`Sse.Prefetch0` `+14%–25%` Cold-DRAM) |
| `VecDot_Ternary256_3584` | `224.1 ns` | `0 B` | **9.3x** faster via AVX-512 bit-exact ternary dot (`2.093 us -> 224.1 ns`) |
| `MatVecMul_Q2_K_New_512x3072` | `68.50 us` | `0 B` | 4-row parallel AVX-512 Q2_K (`MatVecMul_Q2_K_512x3584`: `263.25 -> 93.18 us`, **2.83x**) |
| `PromptLookup_128K_IncrementalO1` | `15.50 ns` | `0 B` | O(1) LZ77 hash-chain lookup (128K history miss: `590.62 -> 7.075 us`, **83.5x**) |
| `DraftSubset_FindIndex_1024Probes` | `724.8 ns` | `0 B` | L2/L3-resident O(1) shortlist index (**27.8x** vs binary search) |
| `CsvSvdLmHead_248K_ExactGreedy` | `1,359.94 us` | `176 B` | Exact branch-and-bound argmax (`dim=256`, **1.50x** vs full `Q8_0` `2,043.09 us`) |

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
