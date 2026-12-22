# Glacier.Inference Benchmarks

Every number below comes from an actual run on physical hardware or a BenchmarkDotNet (`ShortRun`) harness. Approximated baselines are excluded.

## Reading the Numbers

If you are new to LLM benchmarks, `pp` (**prompt processing**) is how fast the model reads your input prompt, and `tg` (**token generation**) is how fast it types the answer. The tables in Section 2 pair both rates with wall-clock user times:

- **Time to First Word:** how long it takes from starting prompt evaluation until the first answer token appears (`prompt_tokens / pp`).
- **Typing Speed (`tg`):** steady output rate in tokens per second once generation begins.
- **Total Answer Time:** time from prompt start to the final generated token (Time to First Word + generation time).
- **Full Wall Time:** full CLI process time from launch to exit, including GGUF mmap and GPU weight upload.

## 1. BenchmarkDotNet CPU Microbenchmarks (`net10.0`, `.NET 10.0.15`)

Measured on **AMD Ryzen AI 9 HX 370 w/ Radeon 890M (12 physical cores / 24 logical threads, AVX-512), Windows 11 (`10.0.26300.9974`), .NET SDK `11.0.100`, BenchmarkDotNet `v0.15.8` (`ShortRun`)**:

```bash
dotnet run --project benchmarks/Glacier.Inference.Benchmarks/Glacier.Inference.Benchmarks.csproj -c Release -- --job short --filter *
```

### SIMD Dot Products & RMSNorm (`SimdDotBenchmarks`)

| Method | Dim | Mean | StdDev | Ratio vs F32 | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `VecDotF32` | 3584 | 137.6 ns | 0.18 ns | 1.00 | 0 B |
| `VecDotQ8_0` | 3584 | 353.6 ns | 0.38 ns | 2.57 | 0 B |
| `VecDotQ4_0` | 3584 | 406.1 ns | 2.81 ns | 2.95 | 0 B |
| `VecDotQ4_K` | 3584 | 425.2 ns | 3.34 ns | 3.09 | 0 B |
| `VecDotQ6_K` | 3584 | 612.4 ns | 1.99 ns | 4.45 | 0 B |
| `VecDotMXFP4` | 3584 | 1,077.2 ns | 7.23 ns | 7.83 | 0 B |
| `VecDotIQ4_XS` | 3584 | 1,508.9 ns | 17.37 ns | 10.96 | 0 B |
| `VecDotF16` | 3584 | 505.1 ns | 7.67 ns | 3.67 | 0 B |
| `RMSNorm` | 3584 | 432.0 ns | 1.79 ns | 3.14 | 0 B |
| `VecDotF32` | 4096 | 155.3 ns | 0.82 ns | 1.00 | 0 B |
| `VecDotQ8_0` | 4096 | 400.4 ns | 1.38 ns | 2.58 | 0 B |
| `VecDotQ4_0` | 4096 | 460.6 ns | 3.54 ns | 2.97 | 0 B |
| `VecDotQ4_K` | 4096 | 485.8 ns | 4.18 ns | 3.13 | 0 B |
| `VecDotQ6_K` | 4096 | 700.0 ns | 1.24 ns | 4.51 | 0 B |
| `VecDotMXFP4` | 4096 | 1,216.7 ns | 1.84 ns | 7.83 | 0 B |
| `VecDotIQ4_XS` | 4096 | 1,736.1 ns | 16.12 ns | 11.18 | 0 B |
| `VecDotF16` | 4096 | 570.6 ns | 2.94 ns | 3.67 | 0 B |
| `RMSNorm` | 4096 | 520.5 ns | 2.23 ns | 3.35 | 0 B |

### Multithreaded GEMV & Batched GEMM (`GemvBenchmarks`)

| Method | Dim | Mean | StdDev | Allocated |
| :--- | ---: | ---: | ---: | ---: |
| `MatVecMul_Q8_0` | 3584 | 194.3 us | 4.91 us | 0 B |
| `MatVecMul_Q8_0_R4` | 3584 | **124.4 us** | 1.98 us | 0 B |
| `MatVecMul_Q4_K` | 3584 | 121.6 us | 1.29 us | 0 B |
| `MatVecMul_Q4_K_R4` | 3584 | **101.5 us** | 1.49 us | 0 B |
| `MatVecMul_Q6_K` | 3584 | 164.5 us | 2.54 us | 0 B |
| `MatMulBatch_Q4_K_Batch8` | 3584 | 578.1 us | 11.29 us | 0 B |
| `MatMulBatch_Q4_K_Batch32` | 3584 | 2,202.3 us | 31.79 us | 0 B |
| `MatVecMul_TRL2` | 3584 | 654.5 us | 6.65 us | 0 B |
| `MatVecMul_TRL3` | 3584 | 696.3 us | 18.68 us | 0 B |
| `MatVecMul_Q8_0` | 4096 | 249.7 us | 8.80 us | 0 B |
| `MatVecMul_Q8_0_R4` | 4096 | **162.9 us** | 2.41 us | 0 B |
| `MatVecMul_Q4_K` | 4096 | 169.0 us | 5.85 us | 0 B |
| `MatVecMul_Q4_K_R4` | 4096 | **143.8 us** | 5.75 us | 0 B |
| `MatVecMul_Q6_K` | 4096 | 225.2 us | 2.87 us | 0 B |
| `MatMulBatch_Q4_K_Batch8` | 4096 | 749.2 us | 32.27 us | 0 B |
| `MatMulBatch_Q4_K_Batch32` | 4096 | 2,613.1 us | 53.63 us | 0 B |
| `MatVecMul_TRL2` | 4096 | 954.9 us | 14.75 us | 0 B |
| `MatVecMul_TRL3` | 4096 | 999.0 us | 12.66 us | 0 B |

### Cold-DRAM CPU Prefetch, `R4` Repacking & CUDA Host-Loop Measurements (Machine B)

Measured on Machine B (`AMD Ryzen AI 9 HX 370` across `16 × 4096×4096` matrices totaling `144–272 MiB` to defeat the 24 MiB L3 cache, and `NVIDIA RTX 4060 Laptop` `sm_89` on a `151,936`-vocab peaked synthetic `Qwen2GpuModel`):

| Kernel / Path | Baseline | Optimized | Delta / Notes |
| :--- | :---: | :---: | :--- |
| `VecDot4RowsQ6_K_Q8` (`Sse.Prefetch0(i + 1)`) | `314.4–359.9 us` (`38.2–43.8 GB/s`) | **`261.4–270.7 us` (`50.8–52.6 GB/s`)** | **`+14% to +25%`** Cold-DRAM (`Warm-L3` unchanged: `206.7–208.3 us`) |
| `VecDot4RowsQ4_K_Q8` (`Sse.Prefetch0(i + 2)`) | `236.0–243.3 us` (`38.8–40.0 GB/s`) | **`223.9–225.9 us` (`41.8–42.1 GB/s`)** | **`+5% to +7%`** Cold-DRAM (`Warm-L3`: `151.3–151.4 us`) |
| `Q8_0_R4` (`GLACIER_CPU_REPACK=1`) | Warm `280.9 us` / Cold `279.7 us` | **Warm `182.1 us` / Cold `227.4 us`** | **`+35.2%`** Warm-L3, **`+18.7%–21.6%`** Cold-DRAM (`0%` size overhead, `8.7 ms` repack, `maxDiff=9.92e-5`) |
| `Q4_K_R4` (`GLACIER_CPU_REPACK=1`) | Warm `155.9 us` / Cold `222.8 us` | **Warm `137.4 us` / Cold `170.5 us`** | **`+11.9%`** Warm-L3, **`+23.5%`** Cold-DRAM on top of prefetch (`+2.7%` size overhead, `4.4 ms` repack, `maxDiff=0.0`) |
| `Qwen2GpuModel` Graph-Fused Greedy Argmax (`RTX 4060`) | Full logits copy / host argmax | **`0.0003 ms/call`** (`SampleToken`) | `argmax_kernel` + pinned 4B async D2H inside `_graphExecLogits`; `16/16` token-exact vs `GLACIER_CUDA_NO_GRAPH=1` |
| `Qwen2GpuModel` + `CudaDeviceSampler` (`151,936` vocab, `RTX 4060`) | `0.1548–0.1712 ms/call` (`608 KB` host copy) | **`0.1226–0.1299 ms/call`** | **`-16% to -28%`** (`0` full-logits D2H copy; pinned async shortlist/penalty buffers) |

Rejected after testing: `Sse.Prefetch0` in `VecDot4RowsQ8_0_Q8` (`-2.5%` Warm-L3 regression), `Q4_0` prefetch (neutral), `MatVecQ8Worker` next-row-quad prefetch (regressed `Q4_K` Warm-L3 `146 -> 167.8 us`), and `Q4_0_R4` repacking (`+1.4%` Warm-L3, `-3.2%` Cold-DRAM).

### Token Sampler (`SamplerBenchmarks`)

| Method | VocabSize | Mean | Median | StdDev | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Sample_Greedy` | 32,000 | 32.33 us | 32.50 us | 1.756 us | 0 B |
| `Sample_RepetitionPenalty_TopK40` | 32,000 | 62.75 us | 62.55 us | 0.917 us | 88 B |
| `Sample_TopK40_TopP` | 32,000 | 122.17 us | 80.50 us | 76.275 us | 88 B |
| `Sample_TopK100_TopP` | 32,000 | 127.70 us | 113.40 us | 28.663 us | 88 B |
| `Sample_Greedy` | 151,936 | 89.90 us | 89.70 us | 2.007 us | 0 B |
| `Sample_TopK40_TopP` | 151,936 | 135.08 us | 134.65 us | 1.021 us | 88 B |
| `Sample_RepetitionPenalty_TopK40` | 151,936 | 190.90 us | 191.20 us | 7.554 us | 88 B |
| `Sample_TopK100_TopP` | 151,936 | 226.07 us | 247.50 us | 51.417 us | 88 B |

### Algorithmic, Quantization & Prefetch Upgrades (`AlgoBaselineBenchmarks` / `AlgoAfterBenchmarks`)

Measured on the same Ryzen AI 9 HX 370 host (`BenchmarkDotNet v0.15.8`, `ShortRun`, `.NET 10.0.15`, `X64 RyuJIT x86-64-v4`):

| Benchmark | Before | After | Speedup | Allocated |
| :--- | ---: | ---: | :---: | ---: |
| `PromptLookup_4K_Hit` | 2.270 us | **180.7 ns** | 12.6x | 0 B |
| `PromptLookup_32K_Hit` | 17.984 us | **1.150 us** | 15.6x | 0 B |
| `PromptLookup_128K_Hit` | 72.944 us | **6.821 us** | 10.7x | 0 B |
| `PromptLookup_4K_Miss` | 9.887 us | **172.9 ns** | 57.2x | 0 B |
| `PromptLookup_32K_Miss` | 85.918 us | **1.399 us** | 61.4x | 0 B |
| `PromptLookup_128K_Miss` | 590.620 us | **7.075 us** | 83.5x | 0 B |
| `PromptLookup_128K_IncrementalO1` *(pre-indexed)* | — | **15.50 ns** | — | 0 B |
| `VecDot_Ternary256_3584` *(AVX-512 vs scalar)* | 2.093 us | **224.1 ns** | 9.3x | 0 B |
| `VecDot_Q2_K_3584` *(AVX-512 vs scalar)* | 2.946 us | **956.4 ns** | 3.1x | 0 B |
| `MatVecMul_Q2_K_512x3584` | 263.250 us | **93.18 us** | 2.83x | 0 B |
| `MatVecMul_Q2_K_Generic_512x3072` vs `MatVecMul_Q2_K_New_512x3072` | 80.72 us | **68.50 us** | 1.18x | 0 B |
| `TMacVbmiGemv2Bit_512x3072` *(`Avx512Vbmi`, 2.00 bpw)* | — | **95.32 us** | — | 0 B |
| `DraftSubset_SampleGreedy_16Kx2048` | 767.695 us | **661.40 us** | 1.16x | 0 B |
| `DraftSubset_FindIndex_1024Probes` | 20.172 us | **724.8 ns** | 27.8x | 0 B |
| `MmapBank_Prefetch16Experts` *(batched syscall)* | 132.666 us | **74.73 us** | 1.78x | 0 B |
| `FullLmHead_Q8_248K_Argmax` (`dim=256`) vs `CsvSvdLmHead_248K_ExactGreedy` | 2,043.09 us | **1,359.94 us** | 1.50x | 176 B |
| `CsvSvdLmHead_151K_ExactGreedy` (`dim=256`, exact) | — | **1,136.44 us** | — | 176 B |
| `TriAttention_Score2048Positions_Q8_0` | — | **40.44 us** | — | 0 B |

### GPU Runtime, Multi-Slot Prefix Cache & Vulkan Microkernel Upgrades (`GpuRuntimeBenchmarks` / `VulkanKernelMicrobenchTests`)

Measured on Machine B (`NVIDIA GeForce RTX 4060 Laptop GPU` + `AMD Radeon(TM) 890M Graphics`, `.NET 10.0.15`, SDK `11.0.100`) with `GLACIER_NO_VK_Q8_GEMM=1` on synthetic 8-layer `Q4_K` hybrid Qwen3.5 (`--gpu-bench`, `dim=1024, nK=8, nV=16, stateDim=128`) and isolated Vulkan microkernels (`VulkanKernelMicrobenchTests`):

| Benchmark & Device | Before | After | Speedup / Outcome |
| :--- | ---: | ---: | :---: |
| `VK[0] RTX 4060` — `AllocStorm (300x 16–512 KiB)` *(`VkMegaArena` 16 MiB slabs)* | `86.08 ms` | **`0.85 ms`** | **`101.3x`** |
| `VK[2] Radeon 890M` — `AllocStorm (300x 16–512 KiB)` *(`VkMegaArena` 16 MiB slabs)* | `78.95 ms` | **`6.59 ms`** | **`12.0x`** |
| `VK[0] RTX 4060` — `qsa_flash_attn` (`nH=16, sel=2048, hd=256`, `maxDiff=3.73e-9`) | `1.789 ms` | **`0.195 ms`** | **`9.17x`** *(F16: `1.360 -> 0.142 ms`, **9.58x**, `maxDiff=2.62e-9`)* |
| `VK[2] Radeon 890M` — `qsa_flash_attn` (`nH=16, sel=2048, hd=256`, `maxDiff=4.31e-9`) | `1.493 ms` | **`0.244 ms`** | **`6.12x`** *(F16: `1.516 -> 0.235 ms`, **6.45x**, `maxDiff=2.68e-9`)* |
| `VK[0] RTX 4060` — `SingleToken ForwardDeviceOnly` *(100 steps, Pre-Recorded Secondary CBs)* | `1.031 ms/tok` (`970.1 tok/s`) | **`0.910 ms/tok` (`1,099.3 tok/s`)** | **`1.13x`** *(`0.00` diff)* |
| `VK[2] Radeon 890M` — `SingleToken ForwardDeviceOnly` *(100 steps, Pre-Recorded Secondary CBs)* | `1.230 ms/tok` (`813.1 tok/s`) | `1.166–1.258 ms/tok` (`794.6–857.4 tok/s`) | Neutral (`~1.00x–1.05x`, `0.00` diff) |
| `VK[0] RTX 4060` — `PrefixSwitch` (`L=256 + 16` after 32-tok side-req, 4 D2D slots) | `6.531 ms` (`0` cached) | **`2.465 ms` (`256` cached)** | **`2.65x`** *(`0.00` restore diff)* |
| `VK[2] Radeon 890M` — `PrefixSwitch` (`L=256 + 16` after 32-tok side-req, 4 D2D slots) | `22.669 ms` (`0` cached) | **`5.271 ms` (`256` cached)** | **`4.30x`** *(`0.00` restore diff)* |
| `CUDA[0] RTX 4060` — `PrefixSwitch` (`L=256 + 16` after 32-tok side-req, 4 D2D slots) | `10.044 ms` (`0` cached) | **`3.607 ms` (`256` cached)** | **`2.78x`** *(`0.00` restore diff)* |
| `Vulkan TreeWY Speculative Verify` *(zero-copy `U/K/gamma` WY factors, `MaxVerifySlots=8`)* | `6.28 MiB` F16Snap | **`0.79 MiB` (`-87.4%` snap VRAM)** | Auto-gated under tight VRAM / `GLACIER_VK_TREE_WY=1`; `K=4+Restore(1)` `2.274 ms` vs `2.641 ms` (`1.16x`) on 890M (`2.393` vs `2.214 ms` on 4060), `0.00` `restore(2)Next` diff (`2.98e-7`/`4.77e-7` vs serial FP32) |

- **Kept**: `VkMegaArena` 16 MiB slab sub-allocator (`<= 2 MiB` non-evictable allocations; dedicated allocations for LRU prefix slots to avoid slab leaks), Wave32 `qsa_flash_attn` + `qsa_flash_attn_f16`, pre-recorded secondary command buffers (`StepSegment` in `ForwardDeviceOnly` & `ForwardAndSampleDevice`), multi-slot D2D GPU prefix cache (`IGpuPrefixCacheCapable` across Vulkan/CUDA/D3D12 with 4 LRU slots), and auto-gated zero-copy `TreeWY` DeltaNet verify/commit.
- **Dropped / Reverted**: Unused Vulkan `VK_KHR_buffer_device_address` (BDA) device/buffer address plumbing (`0` BDA shader callers in `Glacier.Inference`; reverted from `VulkanContext`, `VulkanDriver`, and `VulkanCompute`).

### Tiered MoE (`Qwen35VulkanModel.TieredMoe`) & Long-Context `Q8_0` QSA KV (`RamTieredQsaKvPool`) Upgrades (`v1.12.0`, RTX 4060 Laptop 8 GB)

Measured cleanly in isolation on Machine B (`NVIDIA GeForce RTX 4060 Laptop GPU`, `7.77 GiB` usable VRAM, `32 GB` system RAM, `.NET 10`) covering `Qwen3HybridD3D12Model` chunk-grouped Hosted MoE, `O(1)` `GpuResidentSlotManager`, `Qwen35VulkanModel.TieredMoe` segmented VRAM expert slot caching, and `RamTieredQsaKvPool` (`VirtualLock` pinned `Q8_0` host pages + `8,192`-token resident VRAM ring + `2,051`-cell sparse gather staging):

| Track & Benchmark | Before / Baseline | After / Tiered | Speedup / Outcome |
| :--- | :---: | :---: | :---: |
| **D3D12 Chunk-Grouped Hosted MoE** (`4L`, `dim=1024, F=512, E=64, topK=4, 64 slots, 64 tok`) | `190.84 ms` (`335.4 tok/s`, per-token syncs) | **`39.17 ms` (`1,633.9 tok/s`, `16` syncs)** | **`4.87x`** *(`maxDiff < 1e-2f`)* |
| **O(1) `GpuResidentSlotManager` Probe** (`3,200` slots, `100k` probes) | Linear `O(N)` scan | **`5.55 ms` (`55.5 ns/probe`)** | `O(1)` `_residentIndex` |
| **Vulkan `Qwen35VulkanModel.TieredMoe`** (`6L`, `dim=2048, F=512, Q4_K+Q6_K, E=64, topK=8`) | `slots=0` (`0%` hit): `180.09 pp / 108.60 tg` | `slots=320` (`90.9%` hit): **`406.63 pp / 212.31 tg`** | **`2.26x pp` / `1.95x tg`** *(`cos=1.000000`)* |
| **`RamTieredQsaKvPool` `Q8_0` QSA KV (`32K`)** (`32Q x 2KV x 256`, `2,051` sel, `res=8192`) | Full-VRAM `Fp16`: `1.741 ms/L` | Tiered `Q8_0`: `2.319 ms/L` (`87.13 MiB` VRAM, `32.9 MiB` RAM) | **`3/3` needles**, `cos=0.999968` |
| **`RamTieredQsaKvPool` `Q8_0` QSA KV (`128K`)** | Full-VRAM `Fp16`: `1.279 ms/L` | Tiered `Q8_0`: `1.980 ms/L` (`87.13 MiB` VRAM, `130.7 MiB` RAM) | **`3/3` needles**, `cos=0.999975` |
| **`RamTieredQsaKvPool` `Q8_0` QSA KV (`524K`)** | Full-VRAM `Fp16`: **`OOM (>8 GB)`** | Tiered `Q8_0`: **`1.666 ms/L`** (`87.13 MiB` VRAM, `525.9 MiB` RAM) | **`3/3` needles**, `cos=0.999975` |
| **`RamTieredQsaKvPool` `Q8_0` QSA KV (`1M`)** | Full-VRAM `Fp16`: **`OOM (>8 GB)`** | Tiered `Q8_0`: **`1.720 ms/L`** (`87.13 MiB` VRAM, `1,051.9 MiB` RAM) | **`3/3` needles**, `cos=0.999966` (`235.1x` VRAM saved) |

### AMD HIP Wave32/Wave64 vs Vulkan 1.4 RADV & CUDA (`v1.14.0`, `--gpu-bench`)

Measured on **EVO-X1 (Fedora Linux 45, Radeon 890M `gfx1150`, Mesa RADV `STRIX1` vs ROCm 7.2 `libamdhip64.so.7`)** and **Machine B (Windows 11, RTX 4060 `sm_89` vs Radeon 890M `amdhip64_7.dll`)** using the synthetic 8-layer `Q4_K` hybrid `Qwen3.5` harness (`dim=1024, nK=8, nV=16, stateDim=128`):

| Host & Backend | Cold Load | Single-Token `ForwardDeviceOnly` | `PrefillBatch (L=64)` | `VerifyBatch (K=4)+Restore(1)` | `VerifyBatch (K=8)+Restore(3)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EVO-X1 Linux — `VK[0]` Radeon 890M (`RADV STRIX1`)** | `1,358.3 ms` | **`1.268 ms/tok` (`788.6 tok/s`)** | **`4.275 ms` (`14,971.9 tok/s`)** | **`2.876 ms`** (`0.175 ms` restore) | **`2.790 ms`** (`0.156 ms` restore) |
| **EVO-X1 Linux — `HIP[0]` Radeon 890M (`gfx1150`)** | **`45.0 ms`** | `1.993 ms/tok` (`501.7 tok/s`) | `9.647 ms` (`6,634.3 tok/s`) | `4.197 ms` (**`0.018 ms`** restore) | `5.438 ms` (**`0.015 ms`** restore) |
| **Machine B Win11 — `CUDA[0]` RTX 4060 (`sm_89`)** | `104.6 ms` | **`0.782 ms/tok` (`1,279.5 tok/s`)** | **`3.075 ms` (`20,813.5 tok/s`)** | `2.343 ms` (`0.087 ms` restore) | **`2.785 ms`** (`0.081 ms` restore) |
| **Machine B Win11 — `VK[0]` RTX 4060 (`Vulkan`)** | `456.5 ms` | `0.911 ms/tok` (`1,097.7 tok/s`) | `4.110 ms` (`15,571.8 tok/s`) | **`2.170 ms`** (`0.163 ms` restore) | `3.372 ms` (`0.160 ms` restore) |
| **Machine B Win11 — `HIP[0]` Radeon 890M (`amdhip64_7`)** | `426.6 ms` | `3.930 ms/tok` (`254.5 tok/s`) | `10.735 ms` (`5,961.6 tok/s`) | `5.139 ms` (**`0.011 ms`** restore) | `7.350 ms` (**`0.010 ms`** restore) |

- **Why `Glacier.Engine` (formerly `Glacier.Strix`) keeps Vulkan 1.4 RADV on Linux APUs:** On identical EVO-X1 hardware, Vulkan 1.4 RADV beats ROCm HIP by **`1.57x`** on single-token decode (`1.268` vs `1.993 ms/tok`) and **`2.26x`** on `L=64` prefill (`4.275` vs `9.647 ms`).
- **Where AMD HIP excels:** HIP cuts cold kernel load **`30.2x`** on Linux (`45.0` vs `1,358.3 ms`), speeds D2D verification/prefix restore **`9.7x–10.4x`** (`0.015–0.018 ms` vs `0.156–0.175 ms`; `L=256` prefix restore `0.344 ms` on Linux / `0.346 ms` on Windows), avoids the Windows AMDVLK LLPC pipeline crash on `qmatmat_wmma_q8`, runs CDNA (`gfx90a`/`gfx942`) GPUs, and shares `NativeGpuDriver` with `Glacier.Tune`.

### Cache-Blocked FP32 `SgemmNT` & `Gemma 4` Multimodal SIMD (`v1.15.0`, Machine B)

Measured on Machine B (`AMD Ryzen AI 9 HX 370`, 12C/24T AVX-512, `.NET 10.0.15`) using `SgemmNtTests` (`256x512x512`, 20 iterations) and `Gemma4MultimodalSimdTests` against real local `mmproj-embeddinggemma-2-Q8_0.gguf` weights:

| Kernel / Path | Workload | Before (Scalar) | After (`v1.15.0` SIMD + `SgemmNT`) | Speedup & Numerical Parity |
| :--- | :--- | :---: | :---: | :--- |
| **`QuantKernels.SgemmNT`** | `256x512x512` FP32 `A * B^T + bias` (`0 B` alloc) | — | **`155.1–178.8 GFLOPS`** | `maxAbsErr <= 1e-4` across odd/blocked shapes (`14/14` tests) |
| **`Gemma4AudioTower.Subsample`** | `199 frames -> 50 tokens` (`mmproj` Q8_0) | `39.83 ms` | **`5.13 ms`** | **`7.77x`**, `Cos = 1.00000000`, `MaxErr = 1.526e-5` (live E2E `419 ms`, HF golden **`0.988144`**) |
| **`Gemma4AudioPreprocessor.ExtractLogMel`** | `5 s` (`499` frames @ `16 kHz`) | `3.55 ms` | **`0.88 ms`** | **`4.02x`**, `Cos = 1.00000000`, `MaxLinearMelErr = 2.670e-5` |
| **`Gemma4ImagePreprocessor.ResizeBicubic`** | `1024x768 -> 768x576` RGB8 | `6.83 ms` | **`3.84 ms`** | **`1.78x`**, `Cos = 1.00000000`, `MaxByteDiff = 1` |
| **`Gemma4VisionTower.Encode`** | `48x48` (`2,304` patches, `mmproj` Q8_0) | Reference scalar | `SgemmNT` + axial 2-D RoPE + tiled attn | `PatchCos = 1.00000000`, `MaxPatchErr = 3.052e-5`, live E2E HF golden **`0.999942`** |

---

## 2. Real-World GPU Suite & Reproducibility Parameters (Nov 2026)

### Test Hardware & OS State

- **Machine A (Windows 11 desktop):** NVIDIA GeForce RTX 3060 12 GB GDDR6 (`360 GB/s`), CUDA `nvcuda.dll`.
- **Machine B (Windows 11 laptop):** AMD Ryzen AI 9 HX 370 + NVIDIA RTX 4060 Laptop 8 GB (`256 GB/s`) + `.NET 10.0.15`.
- **Machine C (Fedora 43 workstation):** AMD Ryzen AI 9 HX 370 + AMD Radeon 890M (`gfx1150`, Mesa RADV `STRIX1`, `46.6–64 GB` LPDDR5X UMA, `/sys/class/drm/card*/device/power_dpm_force_performance_level` pinned to `high`).

### Standard Prompts Used

| Label | Tokens Out (`-n`) | Prompt Summary |
| :--- | :---: | :--- |
| **`Code256`** | `256` | `"Write a thread-safe C# generic LRU cache class LruCache<TKey, TValue> with O(1) TryGet and Put, capacity eviction, and a short usage example. Output clean C# code only."` |
| **`Debug256`** | `256` | Multi-line C# `AsyncConnectionPool` concurrency and deadlock code review (`~352–416` prompt tokens depending on tokenizer) listing 3 bugs and fixed code |
| **`QA200`** / **`QA128`** | `200` / `128` | `"Explain how PostgreSQL MVCC works, why VACUUM is needed, and three practical signs of table bloat in production."` |

### Exact CLI Parameters Used

| Flag | Value Used | Effect |
| :--- | :--- | :--- |
| `--engine` | `cuda`, `vulkan`, `d3d12`, `cpu`, or `auto` | Forces or auto-selects the execution backend |
| `--ctx` | `4096` | Allocates a 4,096-token context window |
| `--kv-precision` | `auto` (default) | Resolves to `fp16` on `<= 4096` context (`fp8` above `4096` on CUDA; `fp16` on Vulkan) |
| `--temp` | `0` | Deterministic greedy sampling (`Raw=False` chat template applied unless `--raw` is passed) |
| `-n` | `128`, `200`, or `256` | Maximum tokens to generate per run |
| `-p` | Quote or file prompt | Input prompt passed to `glacier-ai bench` |
| `--raw` | Omitted (`false`) | Keeps model chat template wrapping active (`--raw` skips wrapping) |
| `--speculative` | `mtp` (when enabled) | Enables Next-Token Multi-Token Prediction verification on GPU |
| `--mtp-draft-n` | `3` (Vulkan MoE) or `4` (CUDA Bonsai) | Number of speculative draft tokens proposed per step |

Reproduce directly from CLI:

```powershell
# Machine A — TwIL-8B CUDA (1-row/warp Q8_1 dp4a + Q5_K/Q6_K Tensor Core MMA)
glacier-ai bench D:\NariQ\models\TwIL-8B-Q4_K_M-balanced.gguf --engine cuda --ctx 4096 --temp 0 -n 256 -p "Write a thread-safe C# generic LRU cache class LruCache<TKey, TValue> with O(1) TryGet and Put, capacity eviction, and a short usage example. Output clean C# code only."

# Machine A — Ternary-Bonsai-2.5 27B CUDA + MTP-4
glacier-ai bench D:\NariQ\models\Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf --engine cuda --ctx 4096 --temp 0 -n 256 --speculative mtp --mtp-draft-n 4 -p "Explain how PostgreSQL MVCC works, why VACUUM is needed, and three practical signs of table bloat in production."
```

```bash
# Machine C — Qwen3.6-35B-A3B Linux Vulkan + MTP-3 (with DPM pinned to high)
glacier-ai bench ~/models/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf --engine vulkan --ctx 4096 --temp 0 --speculative mtp --mtp-draft-n 3 -n 256 -p "Explain how PostgreSQL MVCC works, why VACUUM is needed, and three practical signs of table bloat in production."
```

### GPU Runtime Environment Toggles

All production optimizations in `Gpu/` and `Gpu/Vulkan/` default to enabled unless overridden:

| Variable | Default | Set to `"1"` Effect |
| :--- | :---: | :--- |
| `GLACIER_NO_CUDA_Q8_GEMV` | off (`Q8_1` ON) | Falls back to FP32 activation GEMV on CUDA `Qwen2GpuModel` |
| `GLACIER_CUDA_NO_GRAPH` | off (Graph ON) | Disables CUDA Graph capture/replay |
| `GLACIER_NO_CUDA_MMA` | off (MMA ON) | Disables CUDA Tensor Core prefill kernels |
| `GLACIER_NO_CUDA_MMA_Q8` | off (`MMA_Q8` ON) | Disables INT8 Tensor Core `mma_q8` prefill (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`), falling back to FP16 MMA |
| `GLACIER_NO_CUDA_MMA_Q8K` | off (`MMA_Q8K` ON) | Disables `Q8_K` 256-element superblock integer-accumulated Tensor Core prefill, falling back to `Q8_1` `mma_q8` |
| `GLACIER_NO_CUDA_FLASH_ATTN` | off (`FlashAttn` ON) | Disables tiled shared-memory FlashAttention prefill on CUDA `Qwen2GpuModel` |
| `GLACIER_NO_CUDA_FLASH_ATTN_MMA` | off (`FlashAttn MMA` ON) | Disables `sm_80+` Tensor Core `attention_gqa_batch_f16_mma` prefill (`batch >= 32`, `headDim == 128`) |
| `GLACIER_CUDA_GEMV_1R` | off (`2r` LM Head ON) | Disables `2-row/warp` `Q6_K` GEMV on large LM Heads (`vocab >= 32,768`) |
| `GLACIER_CUDA_F16_MMA_FAST` | off (opt-in) | Uses on-the-fly FP16 dequant Tensor Core prefill instead of INT8 `mma_q8` |
| `GLACIER_CUDA_DEQUANT_F16_MMA` | off (opt-in) | Dequantizes weights into FP16 scratch buffers for async-copy FP16 Tensor Core prefill |
| `GLACIER_CUDA_FUSED_QKV` | off (3-stream ON) | Opts into single-launch fused `Q4_K` `Q8_1` QKV GEMV (`gemv_qkv_q4_k_q8`) |
| `GLACIER_NO_Q2_Q8` | off (`Q8` ON) | Disables Q8-quantized `GgmlQ2_0` CUDA GEMV/batch kernels |
| `GLACIER_Q2_B5_SMEM` | off | Enables shared-memory `Q2` `b5` variant on `Qwen35CudaModel` |
| `GLACIER_NO_WMMA_PREFILL` | off (WMMA ON) | Disables Vulkan cooperative-matrix prefill kernels |
| `GLACIER_NO_VK_Q8_GEMV` | off (`Q8_1` ON) | Falls back to FP32 activation `qmatvec` in Vulkan |
| `GLACIER_NO_VK_Q8_GEMM` | off (`Q8_1` ON) | Falls back to FP32 activation `qmatmat` in Vulkan |
| `GLACIER_NO_VK_WMMA_I8` | off (`i8` ON) | Disables integer cooperative-matrix Vulkan shaders |
| `GLACIER_NO_QMM_B4` | off (`b4` ON) | Disables `qmatmat_b4` Vulkan shader path |
| `GLACIER_NO_DEVICE_SAMPLING` | off (GPU argmax + sampler ON) | Disables graph-fused greedy argmax and `CudaDeviceSampler` GPU shortlist sampling on `Qwen2GpuModel` / `Qwen35CudaModel`, downloading full logits to host CPU |
| `GLACIER_CPU_REPACK` | off (opt-in) | `"1"` repacks eligible `Q8_0` (`AvxVnni`) and `Q4_K` (`Avx512BW`) CPU dense weights into 64B-aligned 4-row-interleaved (`R4`) buffers at model load |
| `GLACIER_NO_HIP_GRAPH` | off (HIP Graph ON) | Disables HIP graph capture on AMD ROCm |
| `GLACIER_FP32_KV` | off (`FP16`/`Auto`) | Forces `FP32` KV cache instead of `FP16` |
| `GLACIER_CUDA_PROFILE` | off | Prints per-layer / per-kernel CUDA micro-timings during model warmup |
| `GLACIER_VK_PROFILE` | off | Prints per-dispatch Vulkan timing breakdown |
| `GLACIER_VK_MV_ADAPT` | on (`1`) | Adaptive `R`/WG (`WG_TARGET=1024`, identical `R` across `1`/`B`-token dispatches; `"0"` disables) |
| `GLACIER_VK_SHARED_OVERLAP` | on (`1`) | Overlaps shared-expert gate/up/down beside MoE router/routed experts (`"0"` disables) |

### Measured End-to-End Runs vs `llama.cpp`

#### Machine A — NVIDIA RTX 3060 12 GB (CUDA)

| Model & Suite Task | Engine Mode | Time to First Word | Prompt Read (`pp`) | Typing Speed (`tg`) | Total Answer Time | Full Wall Time | Output Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TwIL-8B` — `Code256`** | `Glacier` FP32 (`NO_CUDA_Q8_GEMV=1`) | `0.10 s` | `471.92 tok/s` | `38.52 tok/s` | `6.65 s` | `9.72 s` | Repeats `{"task": ...}` JSON prefix |
| **`TwIL-8B` — `Code256`** | `Glacier` `Q8_K` + FlashAttn + `MMA_Q8K` (initial) | `0.09 s` | `545.24 tok/s` | `48.52 tok/s` | `5.36 s` | — | Up from `495.16` pp / `46.50` tg |
| **`TwIL-8B` — `Debug256`** | `Glacier` FP32 (`NO_CUDA_Q8_GEMV=1`) | `0.55 s` | `639.37 tok/s` | `35.84 tok/s` | `7.14 s` | `10.70 s` | Clean English concurrency review |
| **`TwIL-8B` — `Debug256`** | `Glacier` `Q8_K` + FlashAttn + `MMA_Q8K` (initial) | `0.26 s` | `941.42 tok/s` | `46.85 tok/s` | `5.73 s` | — | **+22.0%** prefill over `771.67 tok/s` (`Q8_1`) |
| **`TwIL-8B` — `QA200`** | `Glacier` `Q8_K` + FlashAttn + `MMA_Q8K` (initial) | `0.08 s` | `365.77 tok/s` | `47.83 tok/s` | `4.26 s` | — | Clean MVCC answer (up from `320.59` pp / `46.45` tg) |
| **`TwIL-8B` — `Prompt516_Gen128`** | `Glacier` `Q8_K` + FlashAttn + `MMA_Q8K` | `0.49 s` | `1,002.76 tok/s` | `46.78 tok/s` | `3.23 s` | — | `516` prompt / `128` generated (`494.6 ms` prefill) |
| **`TwIL-8B` — Fused `Q8_K` + FlashAttn MMA** | **`Glacier` CUDA (Current)** | — | **`1,410.48 tok/s`** | **`47.85–48.22 tok/s`** | — | — | Warmed `496`-tok batch hits **`1,503.6 tok/s`**; `50.0 tok/s` kernel-only (`-2.5%` pp, `-3.1%` kernel tg vs `llama.cpp`; `~0.8 ms/tok` CLI host loop) |
| **`TwIL-8B` (30-task V2 suite)** | `llama.cpp` CUDA reference | — | `1,447.3 tok/s` | `51.6 tok/s` | — | — | Reference from 30-task V2 suite |
| **`Bonsai-2.5` (27B) — `Code256`** | **`Glacier` CUDA + MTP-4 (Current)** | — | **`405.05 tok/s`** | **`54.31 tok/s`** | — | — | `60.0%` accept (`3.41x`), `0` fallbacks; `-1.4%` prefill vs `llama.cpp` (earlier short-prompt run: `216.73 pp` / `56.70 tg`, `4.83 s` answer) |
| **`Bonsai-2.5` (27B) (V2 suite)** | `llama.cpp` CUDA + MTP-4 ref | — | `410.8 tok/s` | `59.4 tok/s` | — | — | Reference from 30-task V2 suite (`-8.6%` decode gap vs custom `llama.cpp` `Q2_0` path) |
| **`Qwen3.8-27B-NariQ` (`2.5` / `3.0 bpw`)** | **`Glacier` CUDA Graph (Current)** | — | **`140–168`** / **`117–134 tok/s`** | **`22.79`** (`23.8` graph) / **`21.71 tok/s`** | — | — | Within `-0.8%` (`2.5 bpw`) and `-4.4%` (`3.0 bpw`) of `nari-llama.cpp` (`24.0` / `22.7 tok/s`) |

*Bare `TwIL-8B` (`granite`) prompts without a model-specific system message emit a brief `<extra_ {"task": ...}` header before `</think>` on `Code256`; both `Debug256` and `QA200` answer directly.*

#### Machine B — NVIDIA RTX 4060 Laptop 8 GB (CUDA Kernel Profile & Determinism)

`ProfileForwardPassBreakdown` & `ProfileBatchedPrefill` (`Qwen2.5-7B-Instruct` `Q4_K_M`, 28 layers + 152K vocab LM head):

- **Before (`2-row/warp Q8_1` across layers):** `23.68 ms/token` (`42.2 tok/s`) due to register pressure cutting layer occupancy.
- **FP32 baseline (`GLACIER_NO_CUDA_Q8_GEMV=1`):** `21.81 ms/token` (`45.8 tok/s`).
- **After (`1-row/warp Q8_1` layers + `2-row/warp Q6_K` LM Head + vectorized FP16 decode attention):** **`19.58 ms/token` (`51.1 tok/s`)**, `+11.6%` faster than FP32 (`28` layers: `18.05 ms`, `152K` LM head: `1.53 ms`).
- **Batched prefill (`ProfileBatchedPrefill`, `Q8_K` INT32-accumulated `mma_q8k` + FlashAttention):** `545.0 tok/s` (`58.71 ms`) at `32` tokens, `1,021.1 tok/s` (`62.68 ms`) at `64` tokens, and **`1,317.6 tok/s`** (`97.15 ms`, up to `1,319.5 tok/s`) at `128` tokens (`+21.0%` over initial `1,088.6 tok/s`).
- **Determinism & parity:** Replacing `atomicAdd` in all 5 RMSNorm CUDA kernels with tree-based `block_reduce_sum` keeps FP32 sequential and batched prefill aligned within `0.05` (`GLACIER_NO_CUDA_Q8_GEMV=1`); default `Q8_1` sequential vs FP32 batched matches argmax token (`9707`, `18.0230` vs `17.7315`, `MaxDiff = 1.836574`).

#### Machine C — AMD Radeon 890M (Fedora 43 Vulkan RADV `STRIX1` & ROCm HIP, `DPM: high`)

All Machine C measurements below come from direct paired runs against `llama.cpp` on the same workstation with `power_dpm_force_performance_level` pinned to `high`:

| Model & Suite Task | Engine Mode | Prefill Latency | Prompt Read (`pp`) | Typing Speed (`tg`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`TwIL-8B` — `Code256`** | **`Glacier` Vulkan** | `136.6 ms` | **`351.33 tok/s`** | **`16.32 tok/s`** | `llama.cpp` Vulkan: `285.0 pp / 14.6 tg` (**`+23.3%` pp, `+11.8%` tg**) |
| **`TwIL-8B` — `Debug256`** | **`Glacier` Vulkan** | `829.0 ms` | **`424.60 tok/s`** | **`14.04 tok/s`** | `llama.cpp` Vulkan: `416.0 pp / 14.6 tg` (`+2.1%` pp, `-3.8%` tg) |
| **`Qwen3.6-35B-A3B` — `QA200`** | **`Glacier` Vulkan Plain** | `186.5 ms` | **`268.10 tok/s`** | **`33.49 tok/s`** | `llama.cpp` plain: `118.0 pp / 14.6 tg` (**`+127.2%` pp, `+129.4%` tg**) |
| **`Qwen3.6-35B-A3B` — `Code256`** | **`Glacier` Vulkan Plain** | `222.9 ms` | **`300.52 tok/s`** | **`33.39 tok/s`** | `llama.cpp` plain: `152.6 pp / 14.7 tg` (**`+96.9%` pp, `+127.1%` tg**) |
| **`Qwen3.6-35B-A3B` — `Code256`** | **`Glacier` Vulkan + MTP-3** | `239.1 ms` | **`280.24 tok/s`** | **`43.38 tok/s`** | `78.9%` accept (`3.37x`, `0` fallbacks); `2.95x` `llama.cpp` plain and beats V2 MTP (`40.6 tg`) |
| **`Qwen3.6-35B-A3B` — `Debug256`** | **`Glacier` Vulkan Plain** | `668.5 ms` | **`622.32 tok/s`** | **`32.96 tok/s`** | `llama.cpp` plain: `452.1 pp / 14.6 tg` (**`+37.6%` pp, `+125.8%` tg**) |
| **`Qwen3.6-35B-A3B` (`v1.13.1`, Adaptive `R` + Shared Overlap)** | **`Glacier` Vulkan (`1.13.1` vs `1.13.0`)** | — | — | **`29.26 tok/s`** | **`+3.30%`** (`28.32 -> 29.26`, `GreedyExact=True`); `Qwen3.5-4B` `27.55 -> 27.76` (**`+0.74%`**) |
| **`Gemma-4-26B-A4B-it` (`UD-Q4_K_M`) — `QA200`** | **`Glacier` Vulkan** | `190.7 ms` | **`178.27 tok/s`** | **`21.87 tok/s`** | `llama.cpp` Vulkan: `69.2 pp / 10.1 tg` (**`2.58x` pp, `2.17x` tg**) |
| **`Gemma-4-26B-A4B-it` (`UD-Q4_K_M`) — `Code256`** | **`Glacier` Vulkan** | `230.6 ms` | **`247.13 tok/s`** | **`21.03 tok/s`** | `llama.cpp` Vulkan: `85.5 pp / 10.1 tg` (**`2.89x` pp, `2.08x` tg**) |
| **`Gemma-4-26B-A4B-it` (`UD-Q4_K_M`) — `Debug256`** | **`Glacier` Vulkan** | `1,183.0 ms` | **`367.72 tok/s`** | **`16.85 tok/s`** | `llama.cpp` Vulkan: `154.3 pp / 10.0 tg` (**`2.38x` pp, `1.69x` tg**) |
| **`Bonsai-2.5` (27B `Q2_0`) — `Code256`** | **`Glacier` ROCm HIP + MTP-4** | `816.1 ms` | **`82.10 tok/s`** | **`15.12 tok/s`** | `57.1%` accept (`3.28x`, `0` fallbacks); `llama.cpp` `77.3 pp / 9.9 tg` (**`+6.2%` pp, `+52.7%` tg**) |
| **`Bonsai-2.5` (27B `Q2_0`) — `Debug256`** | **`Glacier` ROCm HIP + MTP-4** | `3,414.9 ms` | **`121.82 tok/s`** | **`11.37 tok/s`** | `39.0%` accept (`2.56x`, `0` fallbacks); `llama.cpp` `125.5 pp / 9.8 tg` (`-2.9%` pp, **`+16.0%` tg**) |

---

### 2.1 Multi-Host V2 (`200-pt`, 30 tasks) & V3 (`180-pt`, 12 tasks) Evaluation Suite vs `llama.cpp` (Dec 2026)

All Wave 15c/15b runs used `glacier-ai serve --ctx 8192 --reasoning off` evaluated with `eval_grand_suite_v2.py` (`200` pts, `30` tasks) and `eval_v3_weakness_gauntlet.py` (`180` pts, `12` tasks) using `--tool-mode native --max-tokens 1800`.

#### Machine C — Strix Halo (`AMD Radeon 890M gfx1150`, Linux)

| Model & Backend | Engine | V2 Score (`tool`) | V2 `tg` / `pp` | V2 Wall | V3 Score | V3 `tg` / `pp` | V3 Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.6-35B-A3B` MTP-3** (Vk) | **`Glacier` W15c** | **`171/200`** (`20`) | **`43.22`** / `305.46` | **`403.3 s`** | `75/180` | `39.09` / **`411.71`** | **`212.7 s`** |
| `Qwen3.6-35B-A3B` MTP-3 (Vk) | `Glacier` W14 | `156/200` (`13`) | `43.51` / `280.31` | `392.3 s` | `90/180` | `39.15` / `403.82` | `210.3 s` |
| `Qwen3.6-35B-A3B` MTP-3 (Vk) | `llama.cpp` | `158/200` (`20`) | `40.58` / `323.92` | `464.6 s` | `90/180` | `41.01` / `400.21` | `225.1 s` |
| **`Gemma-4-26B-A4B-it`** (Vk) | **`Glacier` W15b** | **`182/200`** (`20`) | `15.66` / **`360.02`** | `1019.3 s` | **`135/180`** | `13.47` / **`313.60`** | `645.7 s` |
| `Gemma-4-26B-A4B-it` (Vk) | `Glacier` W14 | `144/200` (`6`) | `15.82` / `414.57` | `951.9 s` | `0/180` (`-4`) | `0.0` / `0.0` | `21.7 s` |
| `Gemma-4-26B-A4B-it` (Vk) | `llama.cpp` | `188/200` (`20`) | `15.95` / `147.24` | `851.5 s` | `120/180` | `15.73` / `161.48` | `477.2 s` |
| **`Gemma-4-31B-it`** (Vk) | **`Glacier` W15b** | **`179/200`** (`20`) | `3.90` / `86.88` | `3254.7 s` | **`135/180`** | `3.44` / `73.81` | `2434.1 s` |
| `Gemma-4-31B-it` (Vk) | `llama.cpp` | `179/200` (`20`) | `4.84` / `91.81` | `2451.5 s` | `135/180` | `4.77` / `101.40` | `1311.3 s` |
| **`Bonsai-2.5` (`Q2_0`, 27B)** (ROCm) | **`Glacier` W15c (`MTP-3`)** | **`151/200`** (`20`) | `14.63` / `100.57` | `1286.0 s` | **`105/180`** | `14.20` / `105.70` | `587.1 s` |
| `Bonsai-2.5` (`Q2_0`, 27B) (ROCm) | `llama.cpp` | `151/200` (`20`) | `21.03` / `123.72` | `780.7 s` | — | — | — |
| **`NariQ-3.0bpw`** (Vk) | **`Glacier` W15b** | `151/200` (`6`) | `6.25` / `36.75` | `2725.9 s` | `105/180` | `6.21` / `40.38` | `1398.5 s` |

#### Machine A — `beast` (`NVIDIA RTX 3060 12 GB`, CUDA Windows)

| Model & Backend | Engine | V2 Score (`tool`) | V2 `tg` / `pp` | V2 Wall | V3 Score | V3 `tg` / `pp` | V3 Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Bonsai-2.5 MTP-4`** (CUDA) | **`Glacier` W15c** | **`157/200`** (`20`) | **`59.44`** / **`326.13`** | **`322.5 s`** | **`105/180`** | **`56.71`** / `352.39` | **`162.0 s`** |
| `Bonsai-2.5 MTP-4` (CUDA) | `Glacier` W14 | `157/200` (`20`) | `27.03` / `317.53` | `690.2 s` | `105/180` | `27.49` / `336.87` | `274.2 s` |
| `Bonsai-2.5` (CUDA `mtp4` / `plain`) | `llama.cpp` | `145/200` / `151/200` (`20`) | `59.44` / `410.77` (`33.04` plain) | `294.7 s` / `494.4 s` | `105/180` (plain) | `32.48` / `477.80` | `165.8 s` |
| **`NariQ-3.0bpw`** (CUDA) | **`Glacier` W15c** | **`165/200`** (`20`) | **`21.50`** / `172.95` | `785.1 s` | **`120/180`** | `20.79` / `171.15` | `408.4 s` |
| `NariQ-3.0bpw` (CUDA) | `Glacier` W14 (`V3 prompt`) | `148/200` (`7`) | `21.49` / `163.15` | `800.7 s` | `135/180` | `20.63` / `159.90` | `435.8 s` |
| `NariQ-3.0bpw` (CUDA) | `llama.cpp` | `172/200` (`20`) | `21.33` / `256.44` | `710.2 s` | `120/180` | `22.24` / `303.75` | `333.2 s` |
| **`NariQ-2.5bpw`** (CUDA) | **`Glacier` W15c** | **`156/200`** (`20`) | `22.37` / `216.24` | **`672.6 s`** | **`105/180`** | `21.30` / `216.88` | `457.2 s` |
| `NariQ-2.5bpw` (CUDA) | `llama.cpp` | `165/200` (`20`) | `23.00` / `272.23` | `691.0 s` | `120/180` | `22.69` / `288.14` | `322.7 s` |

#### Machine D — `minisforum64` (`AMD Radeon 680M RDNA2`, Vulkan Windows)

| Model & Backend | Engine | V2 Score (`tool`) | V2 `tg` / `pp` | V2 Wall | V3 Score | V3 `tg` / `pp` | V3 Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-35B-A3B`** (Vk) | **`Glacier` W15c** | **`143/200`** (`20`) | **`24.40`** / `73.12` | `881.0 s` | **`90/180`** | **`23.80`** / **`130.84`** | **`441.9 s`** |
| `Qwen3.5-35B-A3B` (Vk) | `Glacier` W14 (`V3 prompt`) | `135/200` (`20`) | `24.04` / `66.90` | `869.8 s` | `75/180` | `23.52` / `129.37` | `432.1 s` |
| `Qwen3.5-35B-A3B` (Vk) | `llama.cpp` | `134/200` (`20`) | `22.32` / `116.38` | `796.2 s` | `75/180` | `21.84` / `118.95` | `572.5 s` |
| **`Bonsai-2.5 MTP-2`** (Vk) | **`Glacier` W15c** | **`151/200`** (`20`) | `11.42` / `23.39` | `1886.8 s` | **`105/180`** | `10.64` / `32.47` | `1110.1 s` |
| `Bonsai-2.5 MTP-2` (Vk) | `llama.cpp` | `157/200` (`20`) | `11.76` / `41.86` | `1583.3 s` | `105/180` | `13.15` / `39.59` | `1078.7 s` |
| **`NariQ-3.0bpw`** (Vk) | **`Glacier` W15b** | `158/200` (`13`) | **`4.03`** / `8.25` | `4971.1 s` | **`75/180`** (no TDR) | `4.04` / `8.83` | `3358.2 s` |

#### Server Micro-Bench TTFT Snapshot (`w15b`)

| Host & Model | Short Prompt TTFT (`tg` / `pp`) | `550`-Token Prompt TTFT (`pp` / `tg`) | Tool-Call Wall |
| :--- | :---: | :---: | :---: |
| **Machine C — `Gemma-4-26B` Vulkan** | `228.4 ms` (`19.17 tg` / `135.7 pp`) | `1773.5 ms` (`310.7 pp` / `14.16 tg`) | `1.08 s` |
| **Machine A — `Bonsai-2.5 MTP-4` CUDA** | `140.6 ms` (`45.71 tg` / `213.4 pp`) | `1352.7 ms` (`406.6 pp` / `30.26 tg`) | `1.02 s` |
| **Machine C — `NariQ-3.0bpw` Vulkan** | `902.5 ms` (`5.40 tg` / `33.2 pp`) | `12966.0 ms` (`42.4 pp` / `5.58 tg`) | `11.35 s` |
| **Machine D — `NariQ-3.0bpw` Vulkan** | `2936.0 ms` (`2.25 tg` / `10.2 pp`) | `64246.0 ms` (`8.6 pp` / `2.47 tg`) | `43.91 s` |

---

## 3. Earlier Hardware Baselines Across Test Machines

- **Machine A (Windows 11 desktop):** NVIDIA GeForce RTX 3060 12 GB GDDR6 (`360 GB/s`), CUDA `nvcuda.dll` + Vulkan 1.3.
- **Machine B (Windows 11 laptop):** AMD Ryzen AI 9 HX 370 + NVIDIA RTX 4060 Laptop 8 GB (`256 GB/s`) + AMD Radeon 890M (`15.5 GB` DWM UMA), `32 GB` RAM.
- **Machine C (Fedora 43 workstation):** AMD Ryzen AI 9 HX 370 + AMD Radeon 890M (`64 GB` LPDDR5X, `47 GB` usable VRAM, Mesa RADV / HIP).
- **Machine D (Windows 11 mini PC):** AMD Ryzen 9 6900HX + AMD Radeon 680M, `64 GB` DDR5-4800.
- **Machine E (Android 14 phone):** Snapdragon 888+ / Adreno 660 GPU, `8 GB` LPDDR5.

### Discrete NVIDIA GPUs (Machine A & Machine B)

| Machine & Backend | Model & Quant | Size | Prefill | Decode | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **RTX 3060 (CUDA)** | `Qwen3-4B-Instruct-2507` (`Q4_K_M`) | 2.33 GB | 114.18 / 122.03 tok/s | **71.03** / 62.19 tok/s | CUDA Graph ON / OFF (`glacier-ai bench`, 128 tok, +14.2%) |
| **RTX 3060 (CUDA)** | `Qwen2.5-7B-Instruct-1M` (`Q4_K_M`) | 4.36 GB | 57.41 / 62.55 tok/s | 39.45 / 44.77 tok/s | CUDA Graph ON / OFF (graph capture amortized after ~46 tok) |
| **RTX 3060 (CUDA)** | `DeepSeek-R1-Distill-Qwen-7B` (`Q4_K_M`) | 4.68 GB | 65.53 tok/s | 45.19 tok/s | Turnaround: 1.33 s |
| **RTX 3060 (CUDA)** | `Qwen3.8-27B-NariQ` (`TRL2/3 2.5bpw`) | 7.86 GB | — | **19.7 tok/s** FullGraph / **19.1–19.2** live | `nari-llama.cpp`: 24.0 tok/s; FullGraph step: 50.78 ms |
| **RTX 3060 (CUDA)** | `Qwen3.8-27B-NariQ` (`TRL2/3/4 3.0bpw`) | 9.43 GB | — | **17.9 tok/s** live (128-tok) | `nari-llama.cpp`: 22.7 tok/s |
| **RTX 3060 (Vulkan 1.3)** | `Qwen3.8-27B-NariQ` (`TRL2/3 2.5bpw`) | 7.86 GB | — | **8.8 tok/s** live (64 & 128 tok) | `staging=True, dp4a=True, sgShfl=True` |
| **RTX 4060 (CUDA)** | `Qwen2.5-7B-Instruct` (`Q4_K_M`) | 4.36 GB | 93.50–106.71 tok/s | **42.90–64.05 tok/s** | 3.34 s 7B cold load; 1,447 ms VRAM upload (`3.01 GB/s`) |
| **RTX 4060 (CUDA)** | `Qwen3-4B-Instruct` (`Q4_K_M`) | 2.33 GB | 156.25 tok/s | **64.08 tok/s** | 0.44 s turnaround |
| **RTX 4060 (CUDA)** | `Meta-Llama-3.1-8B-Instruct` (`Q4_K_M`) | 4.58 GB | 91.80 tok/s | **44.05 tok/s** | 0.58 s turnaround |
| **RTX 4060 (CUDA)** | `DeepSeek-R1-Distill-Qwen-7B` (`Q4_K_M`) | 4.68 GB | — | **41.92–42.40 tok/s** | Ollama on same RTX 4060: 43.20 tok/s gen (50-tok wall: 1.41s vs 3.64s) |
| **RTX 4060 (D3D12)** | `Qwen3.5-9B` (`Q4_K_M`, GDN SSM) | 5.63 GB | 78.40 tok/s | **28.80 tok/s** | 0.73 s turnaround |

### Integrated AMD APUs & Host CPU (Machine B, C, D)

| Machine & Backend | Model & Quant | Size | Prefill | Decode | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Machine B (890M D3D12 UMA)** | `Qwen3-4B-Instruct` (`Q4_K_M`) | 2.33 GB | 94.20 tok/s | **19.67 tok/s** | 1.13 s turnaround |
| **Machine B (890M D3D12 UMA)** | `google_gemma-4-E4B-it` (`Q4_K_S`) | 4.54 GB | 42.10 tok/s | **19.60 tok/s** | 1.27 s turnaround |
| **Machine B (890M D3D12 UMA)** | `Qwen3-30B-A3B` (`Q3_K_L`, MoE) | 13.58 GB | 22.14 tok/s | **19.12 tok/s** | 8/128 experts active; 34.7 s cold load |
| **Machine B (890M D3D12 UMA)** | `ERNIE-4.5-21B-A3B` (`Q4_K_M`, MoE) | 14.20 GB | 21.33 tok/s | **18.81 tok/s** | 6/64 experts active; 38.8 s cold load |
| **Machine B (890M D3D12 UMA)** | `Qwen3.5-9B` (`Q4_K_M`, GDN SSM) | 5.63 GB | 36.20 tok/s | **11.50–12.00 tok/s** | Bit-exact parity with CUDA across 32 layers |
| **Machine B (890M D3D12 UMA)** | `Qwen2.5-7B` (`Q4_K_M`) / `14B` (`Q4_K_M`) | 4.68 / 8.37 GB | 48.45 / 24.98 tok/s | 11.33 / 6.47 tok/s | 4.46 s upload on 7B |
| **Machine C (890M Linux Vulkan)** | `Qwen2.5-Coder-7B` (`Q4_K_M`) | 4.36 GiB | 369.34 tok/s | **20.04 tok/s** | HIP on same host: 253.60 pp / 17.66 tg |
| **Machine C (890M Linux Vulkan)** | `Gemma-4-26B-A4B-it` (`Q4_K_M`, MoE) | 15.63 GiB | 285.41 tok/s | **29.00 tok/s** | HIP on same host: 103.16 pp / 12.12 tg |
| **Machine C (890M Linux Vulkan)** | `Qwen3.6-35B-A3B-UD` (`Q4_K_M`) | 20.6 GiB | — | **9.4 tok/s** (9.2–9.6) | 24T CPU: 2.7 tok/s; `llama.cpp` Vulkan: 10.4 tok/s; see [VULKAN_BACKEND.md](VULKAN_BACKEND.md) |
| **Machine C (890M Linux Vulkan)** | `Qwen3.8-27B-NariQ` (`2.5bpw`) | 7.86 GB | — | **2.1 tok/s** live | `dp4a=True, sgShfl=True, staging=False` |
| **Machine B (Ryzen AI 9 CPU)** | `Meta-Llama-3.1-8B` / `Qwen3-4B` / `gpt-oss-20b` / `Gemma-4-26B` | — | 6.35 / 6.01 / 3.36 / 1.85 tok/s | 4.76 / 4.38 / 4.08 / 0.80 tok/s | AVX-512 host CPU |
| **Machine D (680M D3D12)** | `Qwen2.5-1.5B` / `Qwen3-4B` (`Q4_K_M`) | 0.98 / 2.33 GB | 216.0 / 92.47 tok/s | **35.30** / **19.98 tok/s** | Ollama Vulkan on 1.5B: 151.4 pp / 43.60 tg |

### Isolated NariQ FFN Microbenchmarks (`5120 x 17408`, `NariQGpuParityTests` on Machine B)

| Accelerator & Backend | `TRL2` | `TRL3` |
| :--- | :---: | :---: |
| NVIDIA RTX 4060 Laptop (CUDA) | 169.2 us (`125.6 GB/s`) | 240.6 us (`132.5 GB/s`) |
| NVIDIA RTX 4060 Laptop (Vulkan 1.3) | 1,011.8 us (`21.0 GB/s`) | 1,020.4 us (`31.2 GB/s`) |
| AMD Radeon 890M Laptop (Vulkan 1.3) | 783.5 us (`27.1 GB/s`) / Split-K `17408x5120` 689.3 us | 857.9 us (`37.2 GB/s`) |

## 4. Multimodal & Generative Media Runs

### FLUX.1 Schnell (`flux1-schnell-Q4_K_S.gguf` + `ae.safetensors`, RTX 4060)

| Mode & Resolution | DiT 4-Step Trajectory | VAE Decode | Total Runtime |
| :--- | ---: | ---: | ---: |
| `512x512` (Initial CPU VAE baseline) | 94.6 s | 121.2 s | 227.8 s |
| `512x512` (In-VRAM GPU Resident) | 69.8 s | **4.8 s** | **111.1 s** |
| `1024x1024` (Monolithic VAE) | 412.3 s | 566.8 s | 1,014.3 s |
| `1024x1024` (`2x2` Tiled `544x544` VAE) | 412.3 s | **22.6 s** | **435.0 s** |

### EmbeddingGemma 2 on Mobile Edge (Machine E: Snapdragon 888+ / Adreno 660)

| Workload | Kryo 680 CPU (AdvSIMD) | Adreno 660 GPU (Vulkan) | Cosine Similarity vs CPU |
| :--- | ---: | ---: | :---: |
| Cold Startup (mmap + SPIR-V compile) | 2,153 ms | 4,050 ms | — |
| Text Embedding (11 tokens) | 1,379 ms | 1,364 ms | `1.000000` |
| Audio Embedding (1.0 s @ 16 kHz) | 8,017 ms | 8,198 ms | `1.000000` |
| Vision Embedding (`224x224`) | 317.2 s | 314.2 s | `1.000000` |
| Video Embedding (2 frames `224x224`) | 277.1 s | 268.6 s | `1.000000` |

### Voice Synthesis (`KokoroTtsEngine` / Formant Acoustics, Ryzen AI 9 HX 370)

| Profile | Audio Duration | Wall Time | Real-Time Factor | Estimated F0 | Clipping |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `af_heart` (US Female) | 5.38 s | 32 ms | 163.5x | 203.4 Hz | 0 samples |
| `am_adam` (US Male) | 6.23 s | 35 ms | 175.1x | 105.3 Hz | 0 samples |
| `bf_emma` (UK Female) | 5.40 s | 31 ms | 172.1x | 210.5 Hz | 0 samples |
| `bm_george` (UK Male) | 6.43 s | 34 ms | 185.9x | 110.6 Hz | 0 samples |

---

## 5. Apple Silicon M6 Metal 4 (`Qwen2MetalModel`) & AMD XDNA 2 NPU (`FastFlowLM v1.0.17`) Runs (Dec 2026)

### 5.1 Apples-to-Apples `Qwen3-4B` Developer Prompt: Apple M6 Metal 4 vs M6 ARM64 CPU vs Win11 RTX 4060 CUDA

- **Model:** `Glacier-Grandmaster-4B-Q4_K_M.gguf` (`Qwen3-4B-Instruct-2507`, `qwen3` architecture, `36` layers, `Q4_K` blocks + tied `Q6_K` `token_embd`/LM head, `2.37 GB` file / `2.363 GB` weights)
- **Workload:** Standard C# `LruCache<TKey, TValue>` developer prompt (`67` prompt tokens, `128` generated tokens, `--ctx 4096 --temp 0 -n 128`, FP16 KV cache)
- **Batched Metal 4 Dispatch (`MetalContext.BeginBatch` / `EndBatchAndWait`):** Encodes all ~325 transformer dispatches plus device `argmax_f32` into one `MTLCommandBuffer` (`200`-dispatch microbenchmark: `26.64 ms` -> **`3.34 ms`**, **`8.0x`** faster, `133.2` -> **`16.7 us/dispatch`**, `maxAbsErr = 0`).

| Platform & Engine | Cold / Warm Load | TTFT (`67` tok) | Prompt `tok/s` | Decode `tok/s` (`128` tok) | 128-Tok Time to Complete | Effective BW & Parity Notes |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **Apple M6 Mac Mini — Metal 4 GPU** *(`Apple11`, 12 GPU cores, 32 GiB Zero-Copy UMA, FP16 KV)* | `700 / 264 ms` | **`237.3 ms`** *(`238.8–240.5 ms`)* | **`282.37 tok/s`** | **`45.56 tok/s`** *(`2,809.5 ms`)* | **`3.05 s`** | **`107.7 GB/s`** sustained (`80.5%` of M6 `133.8 GB/s` UMA roofline); **`36.5x`** faster TTFT, **`10.2x`** faster decode, **`12.3x`** faster total vs M6 CPU |
| **Apple M6 Mac Mini — ARM64 CPU NEON** *(12 threads, `--engine cpu`)* | `48 / 47 ms` | `8,663.7 ms` | `7.73 tok/s` | `4.46 tok/s` *(`28,705.4 ms`)* | `37.37 s` | **100% character-for-character greedy match** across all `128` tokens with M6 Metal 4 GPU |
| **Win11 Host Laptop — NVIDIA RTX 4060 Laptop GPU** *(8 GB GDDR6, CUDA SASS, FP16 KV)* | `2,778 / 940 ms` | **`56.0 ms`** *(`68.9 ms` cold)* | **`1,196.56 tok/s`** | **`85.93 tok/s`** *(`1,489.5 ms`)* | **`1.55 s`** | **`203.1 GB/s`** sustained (`79.3%` of RTX 4060 Laptop `256 GB/s` GDDR6 peak) |

Isolated Apple M6 Metal 4 (`Apple11`) resident kernel medians (`Glacier.Inference v1.16.0`, `macOS 27.3.0`, `.NET 10.0.16` Arm64, `MTLResourceStorageModeShared` zero-copy UMA):

| Metal 4 Kernel | Shape | Warmup / Iters | Median | p95 | Throughput | vs Port Base |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| `matvec_fp16` | `4096x4096` | `5 / 40` | `363.30 us` | `391.90 us` | **`92.45 GB/s`** | `1.11x` |
| `matvec_q8_0` | `4096x4096` | `5 / 40` | `253.60 us` | `286.90 us` | **`70.42 GB/s`** | `1.21x` |
| `matvec_q4_k` *(packed 128B/simdgroup `uint`)* | `4096x4096` | `5 / 40` | `185.25 us` | `191.60 us` | **`51.12 GB/s`** | **`1.30x`** |
| `gemm_f16_simdgroup_f32` | `512x512x512` | `5 / 40` | `197.75 us` | `215.40 us` | **`1.357 TFLOPS`** | **`1.27x`** |
| `gqa_decode_attention_f32` *(`simd_sum` Flash-Decoding)* | `Hq=32, Hkv=8, D=128, seq=512` | `5 / 40` | `141.75 us` | `169.30 us` | **`29.82 GB/s`** | **`6.31x`** |
| `rmsnorm_f32` | `16x4096` | `5 / 50` | `109.55 us` | `141.40 us` | **`4.935 GB/s`** | `1.06x` |

### 5.2 AMD Ryzen AI 9 HX 370 XDNA 2 NPU Sidecar Runs (`FastFlowLM v1.0.17`, Windows 11 & Fedora 45 Linux)

Measured via `NpuSidecarClient` (`127.0.0.1:52625`, `Release` harness) paired with `XdnaRuntimeProbe.Probe()` (Windows XRT `2.21.0.8679` / driver `32.0.20102.4480` `aie2p`; Fedora 45 Linux kernel `7.3.8-300.fc45.x86_64` `/dev/accel/accel0` `DRM_IOCTL_AMDXDNA_GET_INFO` `8x6` AIE2P tiles, FW `1.1.2.64`, `1267 MHz` MP-NPU / `1800 MHz` H-Clock, XRT `2.28.0.9187`):

| Host & OS | Model | Workload | Prompt / Gen Tok | TTFT | Prefill `tok/s` | Decode `tok/s` | Notes |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| **Win11 Laptop** *(HX 370 XDNA 2)* | **`qwen3:0.6b`** (`Q4NX`) | Short chat SSE | `45 / 82` | `832.6–843.3 ms` | `53.4–54.0` | **`99.6–101.4`** | Client SSE timing |
| **Win11 Laptop** *(HX 370 XDNA 2)* | **`qwen3:0.6b`** (`Q4NX`) | Long prefill SSE | `552 / 32` | `994.0 ms` | **`555.3`** | **`89.8`** | Client SSE timing |
| **Win11 Laptop** *(HX 370 XDNA 2)* | **`qwen3:0.6b`** (`Q4NX`) | Non-stream burst | `44 / 91` | **`414.0 ms`** | `106.3` | `70.7` | Server `usage.*_tps` |
| **Win11 Laptop** *(HX 370 XDNA 2)* | **`bonsai:8b`** (`Q1_0`) | Short chat SSE | `45 / 128` | **`322.8–328.8 ms`** | `136.9–139.4` | **`39.2`** | `finish=length` (`128` tok) |
| **Win11 Laptop** *(HX 370 XDNA 2)* | **`bonsai:8b`** (`Q1_0`) | Long prefill SSE | `552 / 56` | `687.1 ms` | **`803.3`** | **`37.3`** | Client SSE timing |
| **Win11 Laptop** *(HX 370 XDNA 2)* | **`bonsai:8b`** (`Q1_0`) | Non-stream burst | `375 / 131` | `383.4 ms` | **`978.2`** | `36.6` | **`40.68%` NPU utilization** (`/v1/flm/devices`) |
| **Win11 Laptop** *(HX 370 XDNA 2)* | **`embed-gemma2:740m`** | `/v1/embeddings` | `30` tok (`2` / `1` in) | — | — | — | **`110.0 ms`** (`dim=768`) · **`53.7 ms`** (`dim=256` Matryoshka) |
| **EVO-X1 Fedora 45** *(HX 370 XDNA 2)* | **`qwen3.5:0.8b`** (`Q4NX`) | Long chat SSE | `756 / 192` | `636.7–653.6 ms` | **`1,156.6–1,187.3`** | **`53.6–53.8`** | `finish=length` |
| **EVO-X1 Fedora 45** *(HX 370 XDNA 2)* | **`qwen3.5:0.8b`** (`Q4NX`) | Short chat SSE / Non-stream | `56 / 192` · `12 / 16` | `424.4` · **`280.5 ms`** | `132.0` · `42.8` | **`53.1`** · `47.0` | Server `usage.*_tps` on non-stream |
| **EVO-X1 Fedora 45** *(HX 370 XDNA 2)* | **`qwen3.5:4b`** (`Q4NX`) | Long chat SSE | `756 / 192` | `628.0–699.3 ms` | **`1,081.1–1,203.8`** | **`19.7–19.8`** | `finish=length` |
| **EVO-X1 Fedora 45** *(HX 370 XDNA 2)* | **`qwen3.5:4b`** (`Q4NX`) | Short chat SSE / Non-stream | `56 / 192` · `12 / 9` | `492.9` · **`180.2 ms`** | `113.6` · `66.6` | **`20.2`** · `16.5` | Server `usage.*_tps` on non-stream |
| **EVO-X1 Fedora 45** *(HX 370 XDNA 2)* | **`embed-gemma2:740m`** | `/v1/embeddings` | `31` tok (`2` / `1` in) | — | — | — | **`88.6 ms`** (`dim=768`) · **`41.4 ms`** (`dim=256` Matryoshka) |
