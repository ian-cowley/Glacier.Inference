# Glacier.Inference Architecture

`Glacier.Inference` targets `.NET 10` (with Native AOT support and `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`) and runs autoregressive transformers, multimodal embedding encoders, and diffusion pipelines using unmanaged memory (`NativeMemory.AllocZeroed`) plus direct operating system driver P/Invoke (`nvcuda.dll` / `libcuda.so.1`, `d3d12.dll`, `vulkan-1.dll` / `libvulkan.so.1`, `amdhip64.dll`).

## System Context & Data Flow

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TD
    subgraph WeightBank ["1. Memory-Mapped Model Ingestion (GGUF & Safetensors)"]
        W1[GGUF v2/v3 / Safetensors File] --> W2[MemoryMappedFile Base Pointer: byte*]
        W2 --> W3[Header & Tensor Descriptor Parser]
        W3 --> W4[Super-Block Weights: Q4_K, Q8_0, Q2_0, IQ3_S, TRL2..TRL6, BlockTernary256]
    end

    subgraph Memory ["2. Unmanaged KV Cache"]
        K1[Logical Position t] --> K2[Ring Slot = t mod EffectiveWindowSize]
        K2 --> K3[NativeMemory.AllocZeroed Unmanaged Arena]
        K3 --> K4[GQA Strides: layer x headKv x slot]
    end

    subgraph Core ["3. Forward Pass & Sampling"]
        T1[RMSNorm & Quantized GEMV / MatMul] --> T2[1D / 2D / 3D RoPE & Attention / Gated DeltaNet]
        T2 --> K1
        T2 --> T3[SwiGLU / GeLU FFN & Residual Sums]
        T3 --> S1[Sampler & Speculative Verification]
    end

    subgraph HAL ["4. Compute Backends"]
        H1[Direct3D 12 Wave32 HLSL]
        H2[Vulkan 1.1 / 1.3 SPIR-V]
        H3[NVIDIA SASS Driver + CUDA Graphs]
        H4[AMD ROCm / HIP]
        H5[AVX-512 / AVX2 / ARM64 NEON SIMD]
    end

    W4 -.-> T1
    HAL -.-> T1
    HAL -.-> T2
    HAL -.-> T3
```

## Subsystems

### 1. Memory-Mapped Storage, SIMD Quantization & `CsvSvdLmHead` (`Gguf/`, `Memory/`, `Quant/`, `Model/`)
- **`GgufFile`, `SafetensorsFile` & `MmapWeightBank`:** Map model weight files directly via `MemoryMappedFile` so tensor lookups slice raw unmanaged pointers (`byte*`) without copying multi-gigabyte payloads onto the managed GC heap. Cleanup paths call `SafeMemoryMappedViewHandle.ReleasePointer()` under narrowed disposal exception handlers (`ObjectDisposedException` / `InvalidOperationException`). `MmapWeightBank.PrefetchRange` / `PrefetchBatch` prefetch up to 64 speculative MoE experts in a single `PrefetchVirtualMemory` / `madvise(MADV_WILLNEED)` syscall (`1.78x` faster 16-expert prefetch).
- **Quantization Block Formats (`BlockTypes` / `QuantKernels`):**
  - `BlockQ8_0`: 32 elements in 34 bytes (FP16 scale + 32 signed 8-bit ints).
  - `BlockQ4_K`: 256 elements in 144 bytes (4.50 bits/weight).
  - `BlockQ6_K`: 256 elements in 210 bytes (6.56 bits/weight).
  - `BlockQ2_K`: 256 elements in 84 bytes (~2.625 bits/weight), accelerated via AVX-512/AVX2 `VecDotQ2_K` (`3.1x`) and 4-row `MatVecMulQ2_K` (`2.83x`).
  - `BlockQ2_0`: 64 elements in 20 bytes (2.50 bits/weight), 4-byte aligned for Direct3D 12 coalesced loads.
  - `BlockIQ3_S`: 256 elements in 110 bytes (3.44 bits/weight) with codebook indexing.
  - `BlockTernary256`: 256 elements in 68 bytes for 1.58-bit BitNet models, accelerated via AVX-512 `VecDotTernary256` (`9.3x`) and `Avx512Vbmi` 2-bit LUT kernels (`PackTMac2Bit` / `TMacVbmiGemv2Bit`); `VecDotF16` uses branchless IEEE-754 AVX-512/AVX2 widening (`9.3x`).
  - `TRL1..TRL6` (`NariQ` trellis quantization) via `TrellisKernels` and GPU decode kernels (`Qwen35CudaModel` / `TrellisVulkanRunner`).
- **`CsvSvdLmHead` (`Model/CsvSvdLmHead.cs`):** Ports `STXCSV64` v1 low-rank SVD (`_vr`) + INT8 parallel projection (`_wTildeQ8`) + FP16 orthogonal centroids (`_centroidsF16`) and ceiling-rounded FP16 residual norms (`FloatToHalfCeil`) with a 256-bin histogram filter and sparse exact evaluation (`CsvSvdEvalResult` / `CsvSvdSelectionResult`), certifying exact greedy argmax (`0.0` error) at `1.50x` speedup over full `Q8_0` at `248K` vocabulary.

### 2. Unmanaged KV Cache, `TriAttention` & `RamTieredQsaKvPool` (`Memory/`)
- **`KVCache` & `TriAttention` (`TriAttentionSidecar`, `TriAttentionEvictor`):** Key and Value states live in contiguous unmanaged arenas allocated via `NativeMemory.AllocZeroed((nuint)totalBytes)` indexed by `(layer * layerStride) + (head * headStride) + (slot * slotStride)`. When ring-buffer or sliding-window mode is active, logical sequence positions wrap modulo `EffectiveWindowSize`. Attaching a `TriAttentionEvictor` (`AttachTriAttention`) enables decode-time sparse slot eviction across `Fp32`/`Fp16`/`Fp8`/`Q8_0`/`Q4_0` using calibrated pre-RoPE query centers (`q_center`) and Mean Resultant Lengths (`r_freq` from `GLTRIA01` v1 or `triattention.*` GGUF keys), blending trigonometric scoring `S_trig(k, delta)` with `||k||_2` while protecting `SinkTokenCount`, `RecentWindowSize`, and `ProtectedPrefixLength`.
- **`RamTieredQsaKvPool` & `KvCachePrecision.Auto`:** On `Qwen3HybridD3D12Model`, `ResolveAutoKvPrecision` switches `KvCachePrecision.Auto` to `Q8_0` above `16,384` tokens or under tight RAM/VRAM budgets. `RamTieredQsaKvPool` maintains an `8,192`-token resident VRAM ring plus `VirtualLock`-pinned `1,024`-token `Q8_0` host pages and a `2,051`-cell sparse gather staging buffer (`StagedIdBit = 0x8000_0000u` + `[branch] if (is_staged)` HLSL shaders), pinning QSA KV VRAM to `87.13 MiB` across `32K–1M` contexts inside `8 GB` VRAM.

### 3. Hardware Abstraction Layer (`Hardware/`, `Gpu/`)
- **`CuDriver`, `Qwen2GpuModel` & `Qwen35CudaModel`:** Direct P/Invoke bindings to `nvcuda.dll` / `libcuda.so.1` launching embedded cubin/PTX kernels (`Q8_K` MMA, FlashAttention, `Qwen35CudaModel.PrefixCache` 4-slot D2D `cuMemcpyDtoDAsync`, and CUDA Graph capture).
- **`D3D12ComputeEngine` & `Qwen3HybridD3D12Model`:** Direct3D 12 compute pipelines using HLSL Wave32 shaders, disk-cached shader bytecode, `D3D12PrefixSlotCache` (4-slot D2D `CopyBufferRegion`), chunk-grouped Hosted MoE (`ExecuteHostedMoeBatchChunk`, reducing syncs from `2*chunkSize` to `2`/layer), `O(1)` `GpuResidentSlotManager` (`_residentIndex` + `ConfigurePeerOwnershipGuard` multi-GPU disjoint guard), and `.gmoe.profile` startup prewarming (`WarmHostedMoeFromProfile`).
- **`HipDriver`, `HipContext` & `NativeGpuDriver`:** Direct bindings to `amdhip64_7.dll` / `amdhip64_6.dll` / `amdhip64.dll` on Windows and `libamdhip64.so` on Linux run a unified `-mcode-object-version=5` `.hsaco` bundle across Wave32 (`gfx1150`, `gfx1100`, `gfx1200`) and Wave64 (`gfx90a`, `gfx942`). `hip_compat.cuh`, `common.cuh`, and `gemm_mma*.cuh` use `warpSize` wave helpers, 32-lane sub-warp shuffles, ISA-guarded `wmma`/`sudot4` paths, and scalar/`dp4a` fallbacks; `trellis.cuh` stays on CUDA/Vulkan (`TrellisVulkanRunner`) and AMD HIP keeps `Q8_0`/`Fp16` KV caches (`gfx942` FNUZ FP8 differs from OCP E4M3). `NativeGpuDriver` exposes a unified CUDA/HIP backend contract to `Glacier.Tune`. `Glacier.Engine` (formerly `Glacier.Strix`) keeps small-batch APU decode on Vulkan 1.4 RADV, where EVO-X1 measurements beat HIP by `1.57x` on single-token latency.
- **`VulkanContext`, `VulkanCompute` & `Qwen35VulkanModel`:** Direct bindings to `vulkan-1.dll` / `libvulkan.so.1` dispatching embedded SPIR-V kernels, backed by `VkMegaArena` (16 MiB slab sub-allocator for `<= 2 MiB` non-evictable buffers), pre-recorded secondary command buffers, zero-copy `TreeWY` DeltaNet verify (`gdn_conv_tree_snap` / `gdn_tree_wy_verify` / `gdn_tree_wy_commit`), 4-slot D2D `PrefixCache` (`IGpuPrefixCacheCapable`, `VulkanKvPrefixSlotCache`, `Qwen35VulkanModel.PrefixCache`), Wave32 `qsa_flash_attn`, and `Qwen35VulkanModel.TieredMoe` segmented `DEVICE_LOCAL` VRAM expert slot caching (`WddmVramGuard`, async `_tieredCmdBuf`/`_tieredFence` overlapped with `Parallel.For` `TieredMoEMissSplitter.ExecuteCpuSingleExpert`). Full details are documented in [VULKAN_BACKEND.md](VULKAN_BACKEND.md).
- **`Qwen4StrixNativeModel` & `Gemma4StrixNativeModel` (`Gpu/Strix/`):** NativeAOT `[LibraryImport("libglacier_strix")]` P/Invoke bridge (resolved to `libglacier_engine` first, with legacy `libglacier_strix` fallback) targeting **ABI v3** (`192 B` `NativeLoadParams` with `arena_budget_mb`, `vram_expert_budget_mb`, `enable_async_prefetch`, and `gmoe_profile_path`) over the bare-metal C++20 `Glacier.Engine` runtime (Vulkan 1.4 RADV, Apple Silicon Metal 4, and Zen 5 AVX-512 / ARM64 NEON). Both wrappers expose additive multimodal entry points (`PrefillEmbeddings`, `EncodeImageTokens`, `EncodeAudioTokens`), while managed `Gemma4Model.cs` / `Gemma4VulkanModel.cs` support Direct Token-Indexed PLE (`E2B`/`E4B`) and cross-layer `shared_kv_layers`.
- **`MultiGpu` Pipeline Splitting (`--split`):** Places transformer layers `0..K-1` on one accelerator and `K..L-1` on another, transferring hidden states through pinned unmanaged memory.

### 4. Speculative Decoding, Sampling & Diffusion Media
- **`SpeculativeEngine`, `PromptLookupDraftProvider` & `HybridLookupMtpDraftProvider`:** `PromptLookupDraftProvider` indexes prompt/history tokens in `O(1)` 4/3/2-gram LZ77 hash chains; `HybridLookupMtpDraftProvider` enforces a 4-gram cold-probe guard with streak-unlocked 3-gram fallback before delegating to MTP, DFlash, or a detached draft model (`DraftVocabularySubset` `O(1)` `STXSL16K`/`GDVB` shortlist) and verifying in a batched target pass (`VerifyBatch` + `TreeWY`).
- **`Sampler`:** Single-pass greedy argmax (`0 B` managed allocation) and temperature / Top-K / Top-P / repetition-penalty sampling using stack-allocated candidate heaps for `K <= 128`.
- **Diffusion Pipelines (`FLUX.1` & `Wan 2.1`):** Flow-matching Euler ODE solvers coupled with tiled VAE decoding (splitting high-resolution image latents into overlapping `544x544` tiles with linear feather blending) and 3D causal VAE output (`APNG`, `GIF`, `AVI`).

## Windows TDR Safety & Memory Placement Constraints

- **Windows Display Driver Watchdog (TDR):** Display GPUs halt single compute dispatches exceeding ~2 seconds (`DXGI_ERROR_DEVICE_RESET`). Cooperative Direct3D 12 prefill chunks prompts into bounded 32-token micro-batches, and display-attached cards default away from long un-preempted SASS passes unless selected explicitly.
- **Unified Memory Carve-Out on APUs:** On integrated Radeon 890M GPUs (Linux RADV), only the BIOS frame-buffer carve-out streams at full carve-out speed (~85 GB/s), whereas larger allocations spill into GTT (~16–30 GB/s). Prioritizing heavily read buffers such as the output head and re-quantizing dense projections helps keep active working sets inside the faster pool. See [VULKAN_BACKEND.md](VULKAN_BACKEND.md) for measurements.

## Core Design Decisions

1. **Direct OS Driver P/Invoke over C++ Wrapper Libraries:** Binding directly to `nvcuda.dll`, `d3d12.dll`, `amdhip64_7.dll`, and Vulkan avoids bundling multi-gigabyte CUDA/ROCm toolkits inside application installers, at the cost of maintaining ABI tests against driver updates.
2. **Unmanaged Buffers for Hot Paths:** Using `NativeMemory` spans eliminates Gen0/1/2 heap churn during matrix-vector decode (`SimdDotBenchmarks` records 0 B managed allocation across all dot-product and RMSNorm paths).
3. **Standalone Embedded SPIR-V Vulkan Runner:** Shipping pre-compiled SPIR-V resources avoids runtime GLSL compiler dependencies on Linux and Android while keeping `Qwen35VulkanModel` free of optional Vulkan extensions.
