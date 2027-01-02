# Changelog

All notable changes to Glacier.Inference are recorded here. Versions follow the package version in
`src/Glacier.Inference/Glacier.Inference.csproj` (with CLI-only tool releases noted on `Glacier.Inference.Cli`).

> **Note:** `ian-cowley/Glacier.Strix` has been renamed in-place to `ian-cowley/Glacier.Engine` (historical entries below retain the name used at release time).

## [1.19.10] - 2027-01-02

### Added
- **Apple Silicon Metal Hard Memory Guardrails (`MetalDriver.cs`, `MetalContext.cs`, `MetalMemoryGuardTests.cs`):**
  - Added `MTLDevice.currentAllocatedSize` (`MetalDriver.GetCurrentAllocatedSize`) and macOS-isolated `libSystem.B.dylib` `mach_host_self`/`host_statistics64` (104-word macOS 27.3 layout with 38-word legacy fallback, port-deallocated cleanly) + `sysctlbyname("hw.memsize")` exposing `TryGetMacOsMemoryPressure`.
  - Added `ComputeSafeWorkingSetBudget` (default 78% recommended working set / physical RAM minus 6 GiB OS reserve; `19,936.1 MiB` on 32 GiB M6), `CurrentAllocatedBytes`, `TrackedAllocatedBytes`, `CanAllocate`, `TryAllocateSlice`, and `GetMemoryTelemetrySummary`; enforced pre-allocation guards in `AllocateSlice` (`InsufficientMemoryException`) and `TryCreateBufferNoCopy` (`false`).
- **Metal 4 MPP `Q5_K` GEMMs (`MetalInferenceKernels.cs`):** Added `mpp_gemm_q5_k_f32x`, `mpp_gemm_q5_k_f16x`, `mpp_gemm_q5_k_f32x_epi`, and `mpp_gemm_q5_k_f16x_epi` wired into `LinearGemm` and `TryLinearGemmHalfX` (`<= 12 KiB` TG memory). Verified live on Apple M6 Metal 4 (`17/17` passed, `MPP Q5_K cos=1.000000`, `0` warnings) and Windows (`188/188` passed).

## [1.19.9] - 2027-01-02

### Added & Optimized
- **`128x128x32` `cp.async` INT8 Tensor-Core GEMMs (`gemm_mma_kquants_q8.cuh`):** Added `sm_80+` `gemm_q4_k_mma_q8_128x128`, `gemm_q5_k_mma_q8_128x128` (`sQH[128][9]` SMEM), and `gemm_q8_0_mma_q8_128x128` (all `REG:128, STACK:0`, bit-exact `cos=1.000000, maxErr=0.0`, `35–38 TOPS`; `Q8_0` `1.43x` faster than FP16).
- **`SageAttention2++`, `SpargeAttn`, Warp `PV-skip` & Fast VAE Spatial Attention (`attention_paged_train.cuh`):** Added `sage2_compute_k_mean_f16`, `sage2_quant_qk_f16_to_s8`, `attention_bidirectional_sage2_batch`, `sparge_block_means_f16`, single-pass `sScores[1024]` `sparge_build_tile_mask_f32` (`41 -> 27 ms`), warp `PV-skip` (`-8.1%`), and `wan_spatial_attention_fast` (`SelfAttn 943 -> 471–501 ms`, `~1.9–2.0x`).
- **Fused Wan Diffusion Ops & `32x33` Coalesced Transpose (`ops_diffusion.cuh`, `conv3d_implicit_gemm.cuh`):** Added Wave32/Wave64-safe `wan_rmsnorm_rope3d_f16` (`4.39 ms`), `wan_adaln_q8_1_f16` (`3.71/5.39 ms`), and `wan_gelu_q8_1_f16` (`1.88 ms`), plus `32x33` padded coalesced SMEM transpose (`194.9–226.8 GB/s` GDDR6, no `HW <= 65535` cap).
- **Rebuilt Dual-Vendor Kernel Bundles:** Rebuilt `kernels.cubin` (`32,663,632` B) and 5-arch COV5 `kernels_gfx1150.hsaco` (`10,509,752` B; `gfx1150`/`gfx1100`/`gfx1200`/`gfx90a`/`gfx942`).

## [1.19.8] - 2027-01-02

### Added & Changed
- **InfiniteTalk Tensor-Core MMA FlashAttention & L-RoPE Kernels (`attention_paged_train.cuh`, `ops_diffusion.cuh`):**
  - Added `sm_80+` `BR=128/BC=32` Q-in-registers Tensor-Core MMA kernels `attention_bidirectional_flash_f16_batch`, batched `attention_cross_flash_f16_batch` (`numBatches=1` text/CLIP, `numBatches=N_t` per-frame audio), and single-pass online-softmax `infinitetalk_ref_attn_map_f16` (`~96x` speedup on RTX 4060 Block 0 `RefMap`), each with Wave32/Wave64-safe HIP fallbacks.
  - Added `infinitetalk_lrope_pos_from_map` (in-VRAM min/max normalize + PyTorch argmax tie-break, zero D2H sync), `rope_1d_positions_f32` (adjacent-pair `rotate_half` 1D RoPE), and stream-ordered async `zero_f32_buf`.
- **GridY-Safe NHWC/NCHW Conversions (`conv3d_implicit_gemm.cuh`):** Added `nchw_f32_to_nhwc_f16` and `nhwc_f32_to_nchw_f32` without `HW <= 65535` `gridY` limits for high-resolution Video VAE tensors.
- **5D GGUF Tensor Support (`GgufFile.cs`):** Raised `MaxDimensionsCount` from `4` to `8` for 5D Conv3D `patch_embedding.weight` (`[2, 2, 1, 36, 5120]`) in `Wan2.1-I2V-14B` GGUFs.
- **Rebuilt GPU Kernel Bundles:** Rebuilt `kernels.cubin` (`31,338,344` B) and 5-arch COV5 `kernels_gfx1150.hsaco` (`10,341,016` B; `gfx1150`/`gfx1100`/`gfx1200`/`gfx90a`/`gfx942`), plus Radeon 890M HIP runtime symbol and Wave32 parity coverage in `HipKernelParityTests.cs`.

## [1.19.7] - 2026-12-31

### Added & Optimized (`PR #132`)
- **Moonshot 2A+2B Matrix-Core FA2, HIP `Q4_K`, Fused `Q8_1` & Metal 4 MPP:**
  - Added hardware Matrix-Core FlashAttention-2 in `attention_paged_train.cuh` (`SM80+` Tensor Core `BR=32/BC=32`, `65.89x` speedup `1.90 ms` / `10.90 TFLOPS` on RTX 4060, `~10 s` off Beast RTX 3060 `DenoiseMs`; RDNA 3/3.5 Wave32 WMMA FA2 `79.64 -> 14.47 ms`, `5.50x` on Radeon 890M; gated on `num_kv_tokens >= 32` for exact FP32 tiny-KV parity).
  - Added AMD HIP coalesced 8-threads/row `gemm_q4_k_mma_q8` (`2.67x–3.37x` FFN speedup on Radeon 890M).
  - Added fused DiT `Q8_1` activation kernels (`flux_adaln_q8_1_f32`, `flux_gelu_q8_1_f32`, `rms_norm_q8_1_batch`, `cos=0.999986–0.999993`) and GPU-resident 2D upscaler kernels (`group_norm_silu_nhwc_f32`, `pixel_shuffle_2x_nhwc_f32`, `spatial_2d_only` Conv3D flag).
  - Rebuilt `kernels.cubin` (`30,315,944` B) and 5-arch `kernels_gfx1150.hsaco` (`10,216,784` B).
  - Unlocked Apple Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerators (`14.73 TF` FP16, `36.66 TOPS` INT8, `14.91–16.29 TF` fused `Q4_K`, `12 KiB` TG, `simdgroup_matrix` fallback on pre-Metal-4 Macs).

## [1.19.6] - 2026-12-30

### Added & Optimized (`PR #130`)
- **Tensor Core / WMMA Implicit-GEMM Conv3D & Metal 4 NoCopy UMA:** Added `conv3d_implicit_gemm.cuh` (`11`-arg HIP 5.7+-safe `conv3d_k3_implicit_f16_mma` with `SM80+` `cp.async+ldmatrix+mma.sync` `128x128x32` `40 KiB`, `SM75` `wmma`, Wave32 RDNA3/3.5 `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` guarded by `GLACIER_HIP_HAS_RDNA3_WMMA`, and universal Wave32/Wave64 `8x8` fallback) plus fused NHWC VAE kernels (`per_channel_rmsnorm_silu_nhwc_f32_to_f16`, `vae_upsample3d_residual_nhwc_f32`, `vae_unpatchify_rgb24_nhwc_f32`, `vae_replicate_first_frame_nhwc_f32`, `vae_downsample3d_residual_nhwc_f32`).
- Rebuilt `kernels.cubin` (`29,528,136` B) and 5-arch `kernels_gfx1150.hsaco` (`9,953,056` B, COV5).
- Added Apple Metal 4 zero-copy `newBufferWithBytesNoCopy` UMA APIs (`GetPageSize`, `GetMaxBufferLength`, `CreateBufferNoCopy`/`TryCreateBufferNoCopy`) and vectorized `uint4` `LoaderQ4KHalf` with `16x16` simdgroup epilogue in `MetalInferenceKernels`.

## [1.19.5] - 2026-12-30

### Added & Optimized (`PR #128`)
- **3-Platform LTX-2 Acceleration Kernels:** Added Wave32/Wave64-safe GPU Video VAE kernels (`vae_upsample3d_residual_f32`, `vae_unpatchify_rgb24_f32`, `vae_replicate_first_frame_f32`, `vae_downsample3d_residual_f32`), fused `rmsnorm_rope_split_headband_f32`, Gemma 3 GPU kernels (`gemma_rmsnorm_f32`, `gemma_gelu_mul_f32`, `gemma_causal_gqa_attn_f32`), vectorized `float4` `flux_adaln_kernel` and `flux_residual_gated`, rebuilt `kernels.cubin` and 5-arch `kernels_gfx1150.hsaco` (COV5), plus Apple Silicon Metal 4 async pipelined batches (`EndBatchAsync`/`WaitAndReleaseBatch`) and `64x64x32` FP16 `simdgroup_matrix -> FP32` accumulator `LinearGemm`.

## [1.19.4] - 2026-12-30

### Added & Fixed (`PR #126`)
- Added Wave32/Wave64-clean GPU Video VAE kernels (`conv3d_im2col_f32`, `conv3d_scatter_ch_first_f32`, `per_channel_rmsnorm_silu_f32`), fixed Wave64 shared-memory zero-init in `flux_qk_norm_rope` and `flux_adaln_kernel`, and rebuilt `kernels.cubin` and 5-arch `kernels_gfx1150.hsaco` (COV5).

## [1.19.3] - 2026-12-30

### Added (`PR #124`)
- Added Wave32/Wave64-clean tiled shared-memory FlashAttention kernels `attention_bidirectional_flash_batch` and `attention_cross_flash_batch` (`Br=32`, `Bc=16`, 4-lane sub-warp XOR butterfly dot reduce, `16 KiB` static shared memory) for LTX-2/FLUX/Wan diffusion transformers.

## [1.19.2] - 2026-12-30

### Added (`PR #122`)
- Added head-banded split-half RoPE kernel `rope_split_headband_in_vram` (`ops_diffusion.cuh` + rebuilt `kernels.cubin`) matching Lightricks LTX-2 split RoPE over `inner_dim` where each head receives `[num_tokens, n_heads, head_dim/2]`.

## [1.19.1] - 2026-12-30

### Added (`PR #120`)
- Added in-VRAM split-half Rotary Position Embedding kernel `rope_split_in_vram` (`ops_diffusion.cuh` + rebuilt `kernels.cubin`) for zero-host-roundtrip LTX-2 3D video and 1D audio split RoPE (Wave32/Wave64 HIP-clean).

## [1.19.0] - 2026-12-30

### Added (`PR #114`, `PR #116`, `PR #118`)
- **Pillar 24 — `HorizonKV`:** 3-bit TurboQuant NVMe paging (`GLCKV2` container, Pre-RoPE bounding-box index, instant 256K resume, CUDA Stream-K sparse attention kernels, monotonic RoPE interval envelope, `< 100 us` median gate).
- **Pillar 25 — Speculative-Safe Zero-Overhead Grammar Decoding:** `IGrammarConstraint`, clean-room byte-level BPE FSM/PDA + optional `libllguidance` C-ABI, LRU cache, `<think>` dormancy gate, `qwen_xml_body` envelope, fused pre-TopK/TopP GPU bitmask kernels across CUDA/Metal 4/D3D12/Vulkan + embedded `sample_grammar_bitmask.spv`, CoW branching & O(1) rollback in `SpeculativeEngine`/DFlash/MTP, and FlashCUA RIL CFG.
- **Pillar 26 — Context-to-Weights:** Hot-swap zero-alloc `LoraAdapterBank`, `DocToLoraLoader`, and TTT-E2E sliding-window LoRA prototype + eval harness.

## [1.18.4] - 2026-12-28

### Added
- **Pure-CUDA `SVDQuant` (`Nunchaku`) Fused `W4A4` + FP16 Rank-32 (`svdquant.cuh`, `CudaSvdQuant.cs` — PR #109):**
  - Zero-`cuBLAS` `IMMA.16864.S4` + `HMMA.16816.F16` in-register epilogue fusion (`g64`/`g128`, 2-stage `cp.async`, 8-wide L2 CTA swizzle, optional fused FP32 bias, `sm_75` fallback) + pure-C# `SvdQuantizer` and `CudaSvdQuantRunner` (`ForwardFp16` / `ForwardFp32`) for `FLUX.1` / `Wan 2.1` diffusion (`3.6x–3.75x` VRAM reduction, `1.78x–4.92x` vs `cuBLAS FP16 TC`).
- **CUDA `STRIXE2` `HTQ2-LUT256-DP4A` (`i3_research_kernels.cuh`, `Qwen2GpuModel*.cs`, `FlatQuantAndStrixe2.cs` — PR #106):**
  - Fused `wht64_to_q8_64_kernel` + 2-row/warp `gemv_strixe2_htq2_dp4a_kernel` (`1 KiB` SMEM LUT, `LDG.E.128`, `16x glacier_dp4a`, Zero-`I2F` `0x4B400000`, zero `STRIXE2` format change), delivering `3.14x–3.81x` speedup (`90.5%` RTX 4060 GDDR6 peak, `282.4 GB/s` phys / `564.9 GB/s` Q4eq on RTX 3060).
- **Hardware-Clamped L2 Persistence & Cooperative Drafter Wiring (`CuDriver.L2AndCoop.cs`, `CudaDrafterL2Pinning.cs`, `Qwen35CudaModel.Mtp.cs`, `CudaEagle3DraftHead.cs` — PR #106):**
  - Enforces `WindowBytes * HitRatio <= MaxPersistingL2Bytes` (`<= 22 MiB` on Ada RTX 4060, graceful no-op on zero-cap GPUs), packs raw CUDA MTP drafter weights into a single 256B-aligned L2-pinned arena, and adds validated `cuLaunchCooperativeKernel` multi-stage drafter execution (`coop_drafter_stages_kernel`).

### Fixed
- **D3D12 `Gemma4` `attnScale = 1.0f` & `TrellisVulkanRunner.MatMulBatch` (PR #104):** Fixed `Gemma4D3D12Model` attention scale, Q4_0 D3D12 parity test reference, and added single-command-buffer batched `NariQ` Vulkan prefill (`4.25x–5.62x`).
- **Monorepo `CS0436` Test Contract Collision (`tests/Glacier.Inference.Tests/E2E/ClusterProtocolContracts.cs`):** Scoped test-only wire protocol contract types to `internal` under `Glacier.Inference.Tests.E2E.ClusterProtocol` so both standalone CI (`-p:UseLocalProjectReferences=false`) and local monorepo (`-p:UseLocalProjectReferences=true`) builds compile with `0` warnings against `Glacier.Cluster 1.6.0`.

## [1.18.3] - 2026-12-27

### Added
- **Paged Single-Token Zero-Sync Decode CUDA Graphs (`Qwen2GpuModel.Forward.cs`, `Qwen2GpuModel.Kernels.cs`, `ops_kv_cache.cuh`, `attention_paged_train.cuh`, `turboquant_lean_attn.cuh`):**
  - Added `_dpos` paged KV store (`paged_kv_cache_store_{f16,q4_0,q8_0,tq3}_dpos`) and paged attention (`paged_attention_gqa_{f16,q8_0,q4_0}_ext_dpos`, `paged_attention_tq3_single_dpos`, `paged_attention_{tq3,lean}_streamk_*_dpos`) CUDA/HIP kernels plus `CuDriver.MemsetD8Async`.
  - Wired `EnsurePagedDecodeGraph` / `EnqueuePagedDecodeForward` into `Qwen2GpuModel.ForwardPagedToken` and enabled zero-sync full-GPU MoE graph capture (`CanCaptureDecodeGraph`, `CanCaptureZeroSyncMoeLayer`), eliminating ~280 per-token WDDM kernel launches on dense and full-GPU MoE models (`gpt-oss-20b-MXFP4`) with lossless parity and `PagedDecodeGraphLaunches` telemetry.
- **Zero-Barrier Warp-Register `TQ3` Decode & Projection-Debiased 3-Bit Beta Lloyd-Max `K` (`turboquant_lean_attn.cuh`):**
  - Added zero-barrier warp-register `tq3_fwht64_reg` / `tq3_fwht128_reg` (`glacier_subwarp_shfl_xor(..., WARP_SIZE)`, Wave32/Wave64 HIP-clean), register-cached `tq3_accum_slot_reg<2/4>`, and fast single-CTA `paged_attention_tq3_single_{kernel,dpos}` (`1` `__syncthreads()` per head for `head_dim` 64/128, automatically used for SWA and `<= 512`-token contexts).
  - Upgraded `TQ3` key encoding from `2-bit MSE + 1-bit QJL` to projection-debiased pure `3-bit Beta Lloyd-Max` (`k_norm / <y, y_hat>`) in the exact same `28/52/100/196 B` layout, cutting key score variance by `1.87x`, eliminating random QJL sign spikes and attention-sink shrinkage bias on `head_dim=64` sink models (`gpt-oss-20b-MXFP4`), and halving Q/K FWHT and inner-loop warp-shuffle work.
- **Normalized Within-Top-K `MoDES` Top-P & Opt-In `MoE-Spec` Verify Budgeting (`ops.cuh`, `gemv_q8.cuh`, `gemv.cuh`, `QuantKernels.Ops.cs`, `Qwen2GpuModel.Moe.cs`):**
  - Added `moe_router_topk_modes_kernel` + skipped-expert guards (`idx < 0` / `w == 0`) across MXFP4/`Q4_K`/`Q8_0` multi-expert kernels and `QuantKernels.ApplyMoDesTopP` for `CudaExpertSlabCache` / CPU MoE (`Qwen2GpuModel.ModesTopP`).
  - Added opt-in verify-only `QuantKernels.ApplyMoeSpecBudget` + `Qwen2GpuModel.VerifyPagedBatch` (`Qwen2GpuModel.MoeSpecBudget`).
- **Embedded `FR-Spec` Top-32K Draft Vocabulary (`DraftVocabularySubset.cs`):**
  - Embedded `frspec.gemma4_top32k.bin` (`32,768` little-endian `uint32` token IDs) and added `DraftVocabularySubset.LoadFrSpecBinary`, `LoadEmbeddedGemma4FrSpec`, and `CreateForShortlist`.

## [1.18.2] - 2026-12-26

### Fixed
- **Per-Layer `FlatQuant` Kronecker Factors & `STRIXE2` Batched Prefill Dispatch (`Qwen2GpuModel`, `Qwen2GpuModel.Moe.cs`, `Qwen2GpuModel.Kernels.cs`):**
  - Added per-layer FlatQuant Kronecker support (`AttachFlatQuantKroneckerForLayer`, `AttachFlatQuantFactorsSafetensors`, `HasFlatQuantForLayer`) and automatic `flatquant_factors.safetensors` loading inside `AttachStrixe2ColdDirectory`, plus a fail-fast `InvalidOperationException` guard when a `STRIXE2` cold layer sets `FlagFlatQuantAbsorbed` (`flags & 0x2`) without matching per-layer `(P_L, P_R)` factors.
  - Fixed `LaunchMoeFfnBatch` to dispatch `ExpertSlabQuantTag.Strixe2Htq2` VRAM slabs through per-layer `FlatQuant` + `WHT-64` + `gemv_strixe2_htq2_kernel` instead of feeding `HTQ2` bitplanes into native `Q4_K`/`Q8_0` GEMM kernels (eliminating prompt prefill KV corruption / token collapse).
- **GPU `P-EAGLE` / `EAGLE-3` Hidden-State Capture & Context Sharing (`Qwen2GpuModel.Forward.cs`, `Eagle3DraftProvider.cs`):**
  - Added `Qwen2GpuModel.CopyLastHiddenState(Span<float>)`, `ForwardPagedBatch(..., Span<float> hiddenStatesOut)`, and `Qwen2GpuModel.Gpu` so CUDA paged runners capture trunk hidden states for `Eagle3DraftProvider` and share a single CUDA context (~`350 MiB` VRAM saved).
  - Added `blk.0.nextn.lm_head.weight` recognition in `Eagle3DraftProvider.LoadFromSidecar`.

## [1.18.1] - 2026-12-26

### Added
- **Phase B2-CrossBackend Propagation:**
  - **D3D12 True 3-bit `TurboQuant` (`TQ3`) + `LeanAttention` Stream-K (`D3D12Shaders.SageAndTurboQuant.cs`):** Added `cs_5_0` HLSL shaders `TurboQuant3KvStore`, `TurboQuant3LeanAttentionStreamK`, and `LeanAttentionStreamKMerge` (D3DCompiler verified).
  - **Vulkan True 3-bit `TurboQuant` (`TQ3`) + `LeanAttention` Stream-K (`Gpu/Vulkan/Shaders/`):** Added GLSL 4.50 shaders and embedded precompiled SPIR-V binaries `tq3_kv_store.spv`, `tq3_lean_attn_streamk.spv`, and `lean_attn_merge.spv`.
  - **Apple Metal 4 True 3-bit `TurboQuant` (`TQ3`) + `LeanAttention` Stream-K (`MetalInferenceKernels.cs`):** Added MSL 3.1/4 kernels `kv_cache_store_tq3_f32`, `gqa_decode_tq3_lean_streamk`, and `lean_attn_streamk_merge_f32` (`<= 1.5 KiB` TG memory, zero `double`) with dispatch APIs.
  - **Cross-Backend Dynamic `ExpertSlabCache` + `Fate` Prefetch (`DynamicExpertSlabManager.cs`):** Added backend-agnostic Strata LFU+LRU slab cache, Fate cross-layer router prefetch/recall tracking, and `STRIXE2` cold-expert `HTQ2` lifecycle with `HipExpertSlabTransport` (`NativeGpuDriver`) and `DelegateExpertSlabTransport` (Vulkan / D3D12).

## [1.18.0] - 2026-12-26

### Added
- **Phase A3 + B1-CUDA Runtime Wiring:**
  - **Zero-Host-Roundtrip `SageAttention2++` GPU Prefill (`PrefillAttentionPrecision.Sage2`):** Added GPU `sage_attn2_smooth_kv_means_kernel` and wired `PrefillPrecision` directly into `Qwen2GpuModel` contiguous and paged prefill paths with reusable GPU scratch buffers.
  - **First-Class `Eagle3DraftProvider` (`IDraftProvider`):** Wrapped GPU `CudaEagle3DraftHead` (with automatic CPU `Eagle3FusionDraftHead` fallback) and GGUF sidecar loader (`LoadFromSidecar`) for `SpeculativeEngine` and continuous-batching serving.
  - **Live `FlatQuant` Kronecker Rotation & `STRIXE2` `2.25 bpw` Cold-Expert `HTQ2` Slabs:** Added `wht64_transform_f32_kernel`, `AttachFlatQuantKronecker` / GGUF auto-load, `AttachStrixe2ColdLayer` / `AttachStrixe2ColdDirectory`, `ExpertSlabQuantTag.Strixe2Htq2` in `CudaExpertSlabCache`, and mixed native/`STRIXE2` GPU+CPU MoE execution in `Qwen2GpuModel.Moe.cs`.
  - **Paged CLaSp Self-Speculation & `KvTierMode.RamQuest`:** Added `ForwardCaptureLayerTrajectoryPaged` and `ForwardLayerSkipPaged` on `Qwen2GpuModel` plus `KvTierMode` (`vram` / `ram-quest`), `QuestKvStats`, and `RamTieredQsaKvPool.TryCreateForModel`.

## [1.17.7] - 2026-12-26

### Added
- **Milestone I3 (`PR #88`):**
  - **SageAttention2++ SmoothK INT8 `dp4a` + SmoothV Prefill (`CudaSageAttention2`):** Added bare-metal CUDA/HIP `sage_attn2_{quant_q,smooth_quant_k,prefill_int8_dp4a}_kernel` prefill kernels.
  - **GPU P-EAGLE / EAGLE-3 Parallel Draft Head (`CudaEagle3DraftHead`):** Added GPU parallel multi-step feature fusion & LM-head projection (`eagle3_{fuse_rmsnorm,lmhead_logits}_kernel`).
  - **FlatQuant Kronecker Rotation & Frozen `STRIXE2` SoA HTQ2 (`2.25 bpw`):** Added `FlatQuantConfig`, `Strixe2Container`, and `CudaFlatQuantAndStrixe2` (`P_L x P_R^T` rotation and cold-expert parser/CUDA GEMV).
  - **Quest Page Pruning & MFlashKV 2-Layer Async Lookahead (`RamTieredQsaKvPool`):** Added page-level min/max key-bound pruning and 2-layer async lookahead prefetch.

## [1.17.6] - 2026-12-26

### Added
- **Milestone I2 (`PR #86`):**
  - **True 3-bit TurboQuant KV Cache (`KvCachePrecision.TurboQuant3` / `Tq3`):** Added orthonormal Rademacher + FWHT 2-bit Beta Lloyd-Max MSE + 1-bit QJL unbiased residual inner-product correction for `K` and 3-bit bit-plane rotated `V` with single post-softmax inverse FWHT (`4.57x–5.22x` VRAM compression vs FP16 across `head_dim 64/128/256/512`).
  - **LeanAttention Stream-K Split-Sequence Paged Decode (`turboquant_lean_attn.cuh`):** Added CUDA and Wave32/Wave64-clean HIP Stream-K paged decode across `FP16`, `Q8_0`, and `TurboQuant3` with 64-bit tile mapping, associative online-softmax merge, attention sinks, and SWA.
  - **Wave 2 Compact SWA Ring-Buffer KV (`Gemma4D3D12Model`):** Propagated compact SWA ring-buffer KV storage to D3D12 Gemma 4 (up to `94%` KV VRAM savings at 32K).

## [1.17.5] - 2026-12-26

### Added
- **Milestone I1 (`PR #84`):**
  - **Fate Zero-Weight Cross-Layer MoE Gate Prefetch:** Overlapped `h_L -> W_router_{L+1}` CPU prediction with thrash-proof 2x-hysteresis async `_copyStream` H2D prefetch and `FateRecallPercent` telemetry in `ExpertSlabCacheStats`.
  - **CLaSp Training-Free In-Context Layer-Skip Self-Speculation:** Added exact `O(L^2 * M)` sub-0.1 ms DP solver (`ClaspLayerSkipSolver`), `ClaspSelfSpeculationDraftProvider` (`IDraftProvider` for greedy + Leviathan `SpeculativeEngine` with zero extra weights or KV RAM), and `IClaspSelfSpeculationTarget` across `CpuModelBase`, `Qwen2GpuModel`, and `InferenceSession`.

## [1.17.4] - 2026-12-26

### Changed & Optimized
- **4-Lane `Q8_1` `dp4a` MXFP4 & Branchless `Q8_0` CUDA Kernels (`PR #82`):** Replaced 16-lane FP32 MXFP4 MoE kernels with exact-integer 4-lane `Q8_1` `dp4a` MXFP4 kernels using a 512 B shared-memory byte LUT (`gemv_mxfp4_q8`, `gemv_mxfp4_q8_moe_gate_up_swiglu_oai`, `gemv_mxfp4_q8_moe_down_reduce`, plus 4-lane `float4` FP32 fallback) and branchless 4-lane 8-weights/lane `Q8_0` `dp4a` kernels (`gemv_q8_0_q8`, `gemv_qkv_q8_0_q8`, `gemv_q8_0_q8_moe_{swiglu,down_reduce}`).
- **Async Overlapping `CudaExpertSlabCache`:** Added dedicated async H2D copy stream with GPU-side event wait (zero CPU stall), concurrent GPU-hit/CPU-miss execution, zero-alloc thread-local CPU MoE scratch, strict LFU hysteresis, per-layer eviction cap, 65K decay, shallow-layer retention priority, and Windows WDDM 512 MiB slab headroom.

## [1.17.3] - 2026-12-26

### Added
- **Track A Zero-Sync Multi-Expert CUDA MoE Fusion (`PR #80`):** Added `moe_router_topk_softmax_kernel`, coalesced pure-ALU E2M1 MXFP4 multi-expert kernels, unified multi-expert `Q4_K`/`Q8_0` MoE kernels, `gemv_q8_0_q8_2r`, and fused `gemv_qkv_q8_0_q8`.
- **Track B-CUDA Dynamic Expert Slab Cache (`CudaExpertSlabCache`):** Added Strata-style per-expert LFU+LRU VRAM slab cache with pinned async staging ring, thrash-proof admission, prefill warmup, and telemetry.
- **HIP Wave32/Wave64 Parity:** Added Wave32/Wave64 HIP-clean `gemm_mxfp4_batch` and router kernels.

## [1.17.2] - 2026-12-26

### Added & Changed
- **SM80+ Tensor Core FlashAttention-2 Paged Prefill (`PR #78`):** Added `paged_attention_gqa_batch_{f16,q8_0}_mma_kernel` (`mma.sync.m16n8k16` + `ldmatrix.x4.trans`) plus SM75 shared-memory Flash-Tiled Paged Prefill fallback.
- **WDDM VRAM Budgeting:** Honored explicit `GLACIER_CUDA_GPU_MOE_LAYERS` overrides and switched to post-KV WDDM VRAM budgeting for 24/24 GPU `gpt-oss-20b-MXFP4` fit.

## [1.17.1] - 2026-12-26

### Added & Changed
- **Compact SWA-128 Paged KV & Fused MXFP4 (`PR #76`):** Added compact SWA ring-buffer PagedAttention overloads, trimmed MoE batch/embedding scratch (`~780 MiB` recovered), added fused MXFP4 CUDA kernels (`gemv_mxfp4_swiglu_oai`, `gemv_mxfp4_weighted_add`), and added 2-barrier fused `Q8` CPU-SIMD Tiered MoE + AVX2+FMA `VecDotMXFP4`.
- **Reasoning Parsers:** Added OpenAI Harmony chat template & channel reasoning parser and DeepSeek implicit leading `</think>` extraction.

## [1.17.0] - 2026-12-26

### Added
- **Native CUDA Tiered MoE & OpenAI `gpt-oss` MXFP4 (`PR #74`):** Added VRAM-budgeted automatic GPU/CPU expert placement for `Qwen3-MoE` and `gpt-oss`, YaRN/`inv_freq` RoPE CUDA kernels, attention sinks + alternating sliding window + Split-KV PagedAttention kernels, OpenAI clamped SwiGLU (`swiglu_oai`), MXFP4 batched GEMM + `gemv_mxfp4` E8M0 scale parity, and `attn_output.bias` fusion in `Qwen2GpuModel`.

## [1.16.3] - 2026-12-25

### Added
- **LFM3 / LFM2 Model Metadata & Weights (`PR #71`, `PR #72`):** Added `ShortConvLCache` GGUF metadata and `LayerWeights` ShortConv + standard GQA `AttnGate` loading with safe `post_attention_norm` and `KeyLengthSwa` guards.

## [1.16.2] - 2026-12-24

### Added & Fixed
- **Qwen3-TTS FP16 SpeechDecoder GPU Kernels (`PR #69`):** Added CUDA/HIP `audio_decoder.cuh` kernels (`SnakeBeta`, causal im2col/col2im, causal hist update, Wave32+Wave64-safe WMMA 64x64) and rebuilt `kernels.cubin` and `kernels_gfx1150.hsaco`.
- **Security Hygiene (`PR #67`):** Aligned bounce CLI help default to loopback and sanitized manual example IPs.

## [1.16.1] - 2026-12-22

### Added & Changed
- **Gemma 4 Native Multimodal C ABI v3 (`PR #57`, `PR #63`, `PR #65`):** Implemented `GLACIER-SPEC-18` (`Gemma4StrixNativeModel` ABI v3, Direct PLE, shared KV), exposed `PrefillEmbeddings`, `EncodeImageTokens`, and `EncodeAudioTokens` bridge methods, and added architecture docs.
- **Pillar 17 Metal 4 & CUDA/HIP Kernel Wave (`PR #59`, `PR #61`):** Promoted Pillar 17 Metal 4 MSL and RTX 4060 CUDA GEMM/GEMV winners (`gemm_q4_k_swiglu_batch`, `gemm_q5_k_batch`, `gemm_q6_k_batch`, `gemv_q4_k_q8_2r`) and rebuilt `kernels.cubin` + 5-arch HIP `kernels_gfx1150.hsaco`.

## [1.16.0] - 2026-12-21

### Added
- Bare-metal Apple Silicon Metal 4 driver and LLM inference kernels (`MetalDriver.cs`, `MetalContext.cs`, `MetalInferenceKernels.cs`, `NativeGpuDriver.cs`, `DeviceManager.cs`, `DeviceInfo.cs`, `InferenceEngineType.cs`, CLI wiring, and `MetalInferenceBackendTests.cs`) covering `matvec_fp16`, `matvec_q8_0`, `matvec_q4_k`, `gemm_f16_simdgroup_f32`, `rmsnorm_f32`, and `gqa_decode_attention_f32`.
- Since `v1.15.1`: SIMD TurboQuant attention (`TurboQuantKernels.cs`, `TurboQuantKvCache.cs`), SageAttention2/3 prefill (`SageAttentionKernels.cs`), and D3D12 shaders (`D3D12Shaders.SageAndTurboQuant.cs`).

### Changed
- Updated `Glacier.Strix` references to `Glacier.Engine` across docs, source files, and tests; `NativeDriverResolver` now adds `IsEngineLibraryName` and probes `glacier_engine`/`libglacier_engine` before legacy `glacier_strix`/`libglacier_strix` candidates.
- Bumped `Glacier.Codec` dependency `1.7.0 -> 1.8.0`.

### Verified Apple M6 Benchmarks
Measured on `MTLGPUFamilyApple11`, `macOS 27.3.0`, `.NET 10.0.16`, Release, warm UMA resident (`DOTNET_GCHeapHardLimit=0x200000000`):
- `matvec_fp16` (`4096x4096`): `83.49 GB/s` (median `0.4023 ms`).
- `matvec_q8_0` (`4096x4096`): `58.33 GB/s` (median `0.3061 ms`).
- `matvec_q4_k` (`4096x4096`): `39.26 GB/s` (median `0.2412 ms`).
- `gemm_f16_simdgroup_f32` (`512x512x512`): `1.070 TFLOPS` (median `0.2509 ms`).
- `rmsnorm_f32` (`16x4096`): `4.637 GB/s` (median `0.1166 ms`).
- `gqa_decode_attention_f32` (`H_q=32,H_kv=8,D=128,seq=512`): `4.725 GB/s` (median `0.8945 ms`).

## [1.15.1] - 2026-12-14

### Added & Changed (`Glacier.Inference.Cli`)
- **Unified Multimodal OpenAI Server Wiring (`Program.Serve.cs`):** Added `--tts-model`, `--tts-voices`, `--flux-model`, `--wan-model`, `--embed-model`, `--embed-mmproj`, and `--media-device` flags to `glacier-ai serve`, wiring `Glacier.Serve` `OpenAiMediaService` and `MapOpenAiMediaEndpoints` (`/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/images/generations`, `/v1/videos/generations`, multimodal `/v1/embeddings`, and `/v1/media/capabilities`) in co-hosted LLM + Media mode (both continuous-batching `GlacierServeApp` and ASP.NET Core paths) as well as standalone media-only mode when `-m` is omitted.
- **Wave 1–3 Media CLI Controls (`Program.Media.cs`):**
  - `glacier-ai image generate`: exposed `--negative-prompt`, `--cfg`/`--guidance`, `--solver` (`euler|heun|midpoint|dpm++2m|unipc2m`), `--guidance-mode` (`standard|cfg_zero_star|apg`), `--forecaster` (`none|fbcache|teacache|taylorseer`), `--device` (`auto|cuda|hip|cpu`), `--image`/`--init-image` + `--strength` (FLUX SDEdit Img2Img), `--codec` (`png|bmp|qoi`), and `--no-evict`.
  - `glacier-ai video generate`: exposed `--model`/`-m`, `--vae`, `--t5`, `--negative-prompt`, `--solver`, `--guidance-mode`, `--forecaster`, `--device`, `--last-image` (FLF2V dual-frame anchoring), `--strength`, and `--format` (`apng|gif|avi|mjpeg|y4m|all`).
  - `glacier-ai video query`: exposed `--compress` (`none|divprune|tome`) and `--keep-ratio` temporal visual token compression flags.
- **Dependency Alignment:** Aligned `Glacier.Media` (`1.2.0`) and `Glacier.Serve` (`1.11.0`) in `Directory.Packages.props`.

## [1.15.0] - 2026-12-14

### Added & Changed
- **Cache-Blocked FP32 `QuantKernels.SgemmNT` (`Quant/QuantKernels.MatMul.cs`, `SgemmNtTests`):** Added public cache-blocked FP32 matrix multiplication `C[M, N] = A[M, K] * B^T[N, K] (+ bias)` with optional accumulation, adaptive `Mc`/`Nc`/`Kc` tiling, thread-local packed `B` panels, AVX-512 (`8x16` FMA) / AVX2 (`8x8` FMA) / `Vector128` (`4x4` FMA) / scalar microkernels, and `GlacierCpuPool` parallelization with zero steady-state heap allocations. Measured **`155.1–178.8 GFLOPS`** (`256x512x512`) on Ryzen AI 9 HX 370 (`.NET 10.0.15`), verified within `<= 1e-4` across odd and blocked shapes (`14/14` passing in `SgemmNtTests`).
- **Portable SIMD + `SgemmNT` Gemma 4 Vision & Audio Towers (`Embedding/Gemma4VisionTower.cs`, `Embedding/Gemma4AudioTower.cs`, `Gemma4MultimodalSimdTests`):** Replaced scalar hot loops with cross-TFM portable `Vector512`/`Vector256`/`Vector128` SIMD (compiling cleanly on both `net10.0` and `net10.0-android`) and `QuantKernels.SgemmNT`:
  - `Gemma4ImagePreprocessor.ResizeBicubic` (`1024x768 -> 768x576`): zero-copy horizontal pass + contiguous `Vector512<double>` vertical FMA (`6.83 -> 3.84 ms`, **`1.78x`**, `MaxByteDiff = 1`, `Cos = 1.00000000`).
  - `Gemma4VisionTower` (`mmproj-embeddinggemma-2-Q8_0.gguf`, `48x48 = 2,304` patches): `SgemmNT` patch embed, precomputed axial 2-D RoPE tables, head-major tiled `SgemmNT` attention, and pooled scratch (`PatchCos = 1.00000000`, `MaxPatchErr = 3.052e-5`, live E2E **`CosVsHfGolden = 0.999942`**).
  - `Gemma4AudioPreprocessor.ExtractLogMel` (`5 s / 499 frames` at `16 kHz`): cached window/mel/twiddle tables, stackalloc SIMD radix-2 FFT, and single `SgemmNT` mel filterbank (`3.55 -> 0.88 ms`, **`4.02x`**, `MaxLinearMelErr = 2.670e-5`, `Cos = 1.00000000`).
  - `Gemma4AudioTower.Subsample` (`199 frames -> 50 tokens` on `mmproj-embeddinggemma-2-Q8_0.gguf`): im2col + `SgemmNT` `Conv0`/`Conv1` + parallel SIMD `LayerNormRelu`, plus contiguous tap-major `CausalDepthwiseConvSimd`, stackalloc SIMD `ChunkedRelativeAttention`, and SIMD `ClippedLinear` (`39.83 -> 5.13 ms`, **`7.77x`**, `Cos = 1.00000000`, `MaxErr = 1.526e-5`; live E2E `419 ms`, **`CosVsHfGolden = 0.988144`**).
- **Loopback HTTP Proxy Bypass in `NpuSidecarDiscovery` (`Hardware/NpuSidecarDiscovery.cs`):** Added `CreateProbeHttpClient` and `LoopbackBypassProxy` (`UseProxy = false` when all candidate endpoints are loopback; selective loopback bypass over `HttpClient.DefaultProxy` for mixed candidate lists) so local `127.0.0.1` / `localhost` / `::1` NPU sidecar probes never route through inherited `HTTP_PROXY`/`HTTPS_PROXY` settings.

## [1.14.0] - 2026-12-13

### Added & Changed
- **Multi-Architecture Wave32 + Wave64 AMD HIP Kernels (`Gpu/Kernels/`):** Updated `hip_compat.cuh`, `common.cuh`, `gemm_mma*.cuh`, `ops*.cuh`, `attention.cuh`, and `qwen35*.cuh` for Wave32 (`gfx1150`, `gfx1100`, `gfx1200`) and Wave64 (`gfx90a`, `gfx942`). Added `GLACIER_HIP_WAVEFRONT_SIZE`, `warpSize`-safe `glacier_wave_shfl_*` helpers, explicit-width 32-lane `glacier_subwarp_shfl_*` helpers, `GLACIER_HIP_HAS_RDNA3_WMMA`, `GLACIER_HIP_HAS_SUDOT4` / `GLACIER_HIP_HAS_SDOT4`, and FP32/DP4A fallbacks for RDNA 2, RDNA 4, and CDNA.
- **Reproducible HIP Code Object V5 Bundle (`build_kernels_hip.sh`):** Added `build_kernels_hip.sh` compiling with `hipcc --genco -mcode-object-version=5` across five architectures (`gfx1150`, `gfx1100`, `gfx1200`, `gfx90a`, `gfx942`) into unified `kernels_gfx1150.hsaco` (`5,059,616` bytes), tested on both Linux `libamdhip64.so.7` and Windows `amdhip64_7.dll` / `amdhip64.dll`.
- **HIP Driver Fixes & Public `NativeGpuDriver` Contract (`Gpu/`, `Glacier.Inference.csproj`):** Updated `NativeDriverResolver` and `HipDriver` to prefer `amdhip64_7.dll -> amdhip64_6.dll -> amdhip64.dll` on Windows, fixed ROCm device attribute constants (`Major=23`, `Minor=61`, `MpCount=63`, `WarpSize=87`), added `hipDeviceSynchronize` fallback on code `801` in `HipContext.Synchronize`, added `HipContext.WarpSize` and `MultiprocessorCount`, exposed public `NativeGpuDriver` (`IsCudaSupported`, `IsHipSupported`, `WrapHip`, `Synchronize`, `CopyToDevice`, `CopyToHost`, `MemcpyDtoD`), and added `InternalsVisibleTo` for `Glacier.Tune`.
- **Kernel R&D Boundaries & Benchmarks (`HipKernelParityTests`, `GpuRuntimeBenchmarks`):** Left `trellis.cuh` (NVIDIA PTX MMA/async copy; AMD uses `TrellisVulkanRunner`) and FP8 KV (`ops_kv_cache.cuh`; no RDNA 3 hardware convert and `gfx942` FNUZ bias-8 mismatch vs OCP E4M3; AMD HIP uses `Q8_0`/`Fp16` KV) on existing paths. Measured EVO-X1 Radeon 890M (`gfx1150`) `Qwen3.5` Q4_K (`8L, dim=512..1024`): HIP loads in `45.0 ms` vs RADV `1,358.3 ms` (`30.2x`), while Vulkan 1.4 RADV leads decode (`1.268 ms/tok` vs `1.993 ms/tok`) and `L=64` prefill (`4.275 ms` vs `9.647 ms`), keeping `Glacier.Strix` small-batch APU decode on Vulkan 1.4 RADV.

## [1.13.1] - 2026-12-09

### Added & Changed
- **Vulkan Adaptive Rows-Per-Workgroup & Shared-Expert Overlap (`VulkanRunnerBase`, `Qwen35VulkanModel`, `qmatvec*`/`qmatmat*` SPIR-V Shaders):** Default-enabled adaptive row reduction (`GLACIER_VK_MV_ADAPT`, opt-out `=0`; `GLACIER_VK_MV_WG_TARGET=1024`) halving `R` when `N / R < wgTarget` identically across 1-token and multi-token dispatches, plus shared-expert gate/up/down overlap beside MoE router (`GLACIER_VK_SHARED_OVERLAP`, opt-out `=0`). Measured on Fedora RADV 890M: **+3.30%** on `Qwen3.6-35B-A3B` MoE (`28.32 -> 29.26 tok/s`, `GreedyExact=True`) and **+0.74%** on `Qwen3.5-4B` (`27.55 -> 27.76 tok/s`, `GreedyExact=True`); Windows RTX 4060 `Qwen3.5-4B` neutral (`69.10 -> 69.17 tok/s`, `GreedyExact=True`).
- **Context-Gated & Probationary DFlash/MTP Draft Policy (`CostGatedDraftPolicy`, `AdaptiveCompositeDraftProvider`):** Added `MaxContextForDFlash = 8192` (`GLACIER_DFLASH_MAX_CONTEXT`, routing `kv_pos >= 8192` directly to MTP) and 8-pass DFlash probation (`GLACIER_DFLASH_PROBATION_PASSES=8`, `GLACIER_DFLASH_PROBATION_MIN_TPP=2.50`) switching the remainder of a turn to MTP when average emitted tokens/pass falls below `2.50`.

## [1.13.0] - 2026-12-09

### Added
- **NeuralZip Lossless Neural Compression (`Glacier.Inference.Compression`):** Added `DeterministicCdfQuantizer`, `INextTokenLogitProvider`, `OnlineLogitAdapter`, `NeuralProbabilityProvider`, and `TokenSurprisalScorer` for exact neural arithmetic coding and bits-per-byte surprisal scoring.
- **`glacier-ai` CLI NeuralZip & Surprisal Commands (`Glacier.Inference.Cli`):** Added first-class Native AOT `zip`, `unzip`, and `surprisal` commands (`GNZ1` 48-byte header with 32-byte BLAKE3 checksum, `Glacier.Codec 1.7.0` `RangeEncoder`/`RangeDecoder`, and optional `GlacierEnvelope` `.gpqc` Argon2id + AES-256-GCM-SIV sealing via environment variable).

### Added & Changed
- **CPU `Sse.Prefetch0` in `Q4_K` & `Q6_K` GEMV (`QuantKernels.Vnni.cs`):** Added surgical software prefetch (`i + 2` in `VecDot4RowsQ4_K_Q8`, `i + 1` in `VecDot4RowsQ6_K_Q8`). Measured on Ryzen AI 9 HX 370 Cold-DRAM sweeps (`144–272 MiB`): `Q6_K` improves `+14% to +25%` (`314.4–359.9 -> 261.4–270.7 us`, Warm-L3 unchanged) and `Q4_K` improves `+5% to +7%` (`236.0–243.3 -> 223.9–225.9 us`). (`Q8_0`, `Q4_0`, and row-quad worker prefetch regressed or measured neutral and were left out.)
- **64B-Aligned 4-Row-Interleaved CPU Weight Repacking (`RepackedWeightKernels`, `RepackedWeightRegistry`, `QuantKernels.MatMul.cs`, `CpuModelBase`, `RepackedWeightKernelsTests`):** Added `Q8_0_R4` (`AvxVnni`, `0%` bloat) and `Q4_K_R4` (`Avx512BW`, `+2.7%` size) native 64B-aligned repacked buffers gated behind `GLACIER_CPU_REPACK=1`, dispatched via `RepackedWeightRegistry` and freed cleanly on model disposal (`MatVecMul_Q8_0_R4` `194.3 -> 124.4 us` / `1.56x`, `MatVecMul_Q4_K_R4` `121.6 -> 101.5 us` / `1.20x` at `dim=3584`; Cold-DRAM `+18.7%–21.6%` on `Q8_0_R4` and `+23.5%` on `Q4_K_R4`).
- **CUDA Graph-Fused Greedy Argmax, Pinned Staging & GPU Shortlist Sampling (`Qwen2GpuModel`, `CudaDeviceSampler`, `Qwen35CudaModel`):** Captured `argmax_kernel` + pinned 4B `MemcpyDtoHAsync` directly inside `_graphExecLogits` (`0.0003 ms/call` `SampleToken(Greedy)`, `16/16` token-exact vs `GLACIER_CUDA_NO_GRAPH=1`), activated pinned `_hXPinned`/`_hPosPinned` in `ForwardStage`, wired `CudaDeviceSampler` with pinned async shortlist/penalty buffers for non-greedy sampling (`-16% to -28%` vs 608 KB logits copy+sample on `151,936` vocab), and added pinned `_hEmbPinned`/`_hPosPinned` in `Qwen35CudaModel.ForwardCore`.

## [1.12.0] - 2026-12-07

### Added
- **Chunk-Grouped D3D12 Hosted MoE, `O(1)` Slot Tracking & Multi-GPU Disjoint Guard (`Qwen3HybridD3D12Model`, `GpuResidentSlotManager`, `TieredMoEMissSplitter`):**
  - Replaced per-token sync serialization in `ExecuteHostedMoeBatchChunk` (`2*chunkSize` syncs/layer) with chunk-level `(expert, token)` grouping, batched shared-expert projections, and concurrent CPU SIMD overflow (`4.87x` isolated RTX 4060 speedup: `335.4 -> 1,633.9 tok/s`).
  - Replaced `O(N)` linear slot scans in `GpuResidentSlotManager` with `O(1)` `_residentIndex` (`55.5 ns/probe` across 3,200 slots), added `.gmoe.profile` profile-guided prewarming (`WarmHostedMoeFromProfile`), and added lock-free `ConfigurePeerOwnershipGuard` / `IsPeerOwned` disjoint multi-GPU expert caching.
- **RAM-Tiered `Q8_0` QSA KV Pool & Long-Context `Auto` Policy (`RamTieredQsaKvPool`, `Qwen3HybridD3D12Model`, `D3D12Shaders.Qwen4Exp`):**
  - Added `RamTieredQsaKvPool` (`VirtualLock` pinned 1,024-token `Q8_0` host pages + `8,192`-token resident VRAM ring + `2,051`-cell sparse gather staging = constant **`87.13 MiB`** VRAM across `32K–1M`, saving `235.1x` VRAM vs `20.00 GiB` Full-VRAM FP16 at `1M`), `[branch] if (is_staged)` tiered QSA HLSL shaders, and VRAM/RAM-aware `ResolveAutoKvPrecision` (`Q8_0` above `16K` or tight RAM/VRAM). Verified `3/3` needles and `cos >= 0.999966` across `32K–1M` on RTX 4060 8 GB (`1.666–2.319 ms/layer`).
- **Vulkan Tiered MoE VRAM Expert Slot Cache (`Qwen35VulkanModel.TieredMoe`):**
  - Added segmented `DEVICE_LOCAL` VRAM expert slot caching, WDDM safety reserve via `WddmVramGuard`, cached per-`(slotIdx, quantKey)` descriptor sets (split & fused `FfnGateUpExps`), async `_tieredCmdBuf`/`_tieredFence` overlapped with `Parallel.For` CPU overflow, and chunk-batched prefill (`2.26x` prefill `180.09 -> 406.63 tok/s`, `1.95x` decode `108.60 -> 212.31 tok/s` at `90.9%` hit rate on RTX 4060, `cos=1.000000`).

## [1.11.0] - 2026-12-06

### Added
- **TriAttention Decode-Time KV Eviction (`TriAttentionSidecar`, `TriAttentionEvictor`, `KVCache`):** Added pre-RoPE Q/K trigonometric distance scoring + Mean Resultant Length `R_f` adaptive norm backup (`GLTRIA01` v1 binary + JSON + `triattention.*` GGUF KV keys), partial-RoPE/NoPE/MLA support, sink + recent window + `ProtectedPrefixLength` protection, and sparse slot eviction across `Fp32`/`Fp16`/`Fp8`/`Q8_0`/`Q4_0`.
- **O(1) LZ77 Hash-Chain PromptLookup & Hybrid Chaining (`PromptLookupDraftProvider`, `HybridLookupMtpDraftProvider`):** Ported O(1) 4/3/2-gram hash chains (`15.50 ns` incremental, `10.7x–83.5x` faster lookup at 4K–128K), strict 4-gram cold-probe guard, streak-unlocked 3-gram fallback, and confidence-scaled draft length with MTP/draft-model fallback.
- **Exact CSV-SVD Branch-and-Bound `lm_head` & L3 Shortlist (`CsvSvdLmHead`, `DraftVocabularySubset`):** Ported `STXCSV64` v1 + ceiling-rounded FP16 residual bounds (`FloatToHalfCeil` -> `0x7C00` above `65504.0f`) with AVX-512/AVX2 pruning (`1.50x` faster at 248K vocab with `0.0` exact argmax error) and `STXSL16K` v1 L3-resident shortlist (`27.8x` faster index probe).
- **SIMD Ternary / Q2_K / T-MAC VBMI & Batched OS Prefetch:** Added AVX-512/AVX2 `VecDotTernary256` (`9.3x`), `PackTMac2Bit`/`TMacVbmiGemv2Bit`, `VecDotQ2_K` (`3.1x`) / 4-row `MatVecMulQ2_K` (`2.83x`), and single-syscall batched `PrefetchVirtualMemory`/`madvise(MADV_WILLNEED)` (`1.78x` faster 16-expert prefetch).
- **Streaming Qwen4 XML & RFC 8259 Surrogate Hardening (`OpenAiToolCallHelper`):** Added `StreamingToolCallFilter` suppressing split `<tool_call>...</tool_call>` blocks and buffering trailing high surrogates, plus `SanitizeUtf16ForJson`.
- **VulkanMegaArena, Pre-Recorded Secondary CBs & `qsa_flash_attn` (`VulkanCompute`, `Qwen35VulkanModel`):** Added 2 MiB slab sub-allocator (`12.0x–101.3x` faster alloc storm), pre-recorded secondary CBs (`1.13x` RTX 4060 single-token), and embedded `qsa_flash_attn` / `qsa_flash_attn_f16` SPIR-V (`6.12x–9.58x`).
- **Zero-Copy Vulkan TreeWY DeltaNet Verify & Multi-Slot D2D Prefix Cache:** Added `gdn_tree_wy_verify`/`commit`/`gdn_conv_tree_snap` (`-87.4%` verify snap VRAM, `1.16x` Radeon 890M `K=4+Restore(1)`) and multi-slot device-to-device (`vkCmdCopyBuffer`/CUDA/D3D12) KV + recurrent state backup/restore (`2.65x–4.30x` faster prefix switch across RTX 4060, Radeon 890M, and CUDA).

## [1.10.3] - 2026-12-03

### Added
- **Native Multi-Dialect Tool Calling & Reasoning Controls (`OpenAiToolCallHelper`, `BpeTokenizer`, `Program.Serve.cs`):**
  - Added `--reasoning off|on|auto` (`glacier-ai serve`), `reasoning_content` extraction (`<think>` and Gemma-4 `<|channel>thought`), native Qwen 3.5/3.6/3.8 XML (`<tool_call><function=...>`) and Gemma-4 (`<|tool_call>call:...`) dialects, schema-aware JSON parameter typing (parsing JSON numbers and case-insensitive `true`/`false`/`null` while preserving explicit schema `"type": "string"` values, leading-zero codes, dates, semver, and suffixed strings — lifting all tested Wave 15c models to `20/20` on V2 `tool_calling`), speculative reasoning budget/loop guard (`SpeculativeEngine`), and batched KV resets.
- **CUDA & ROCm Throughput & Correctness (`TrellisCudaRunner`, `Qwen35CudaModel`, `TrellisKernels`):**
  - Fixed `NariQ-2.5bpw` `HasPout` output pointer selection (`5/200 -> 156/200` V2), added 64-row MMA chunking (`DispatchDevice*`) and multi-row `ComputeSplitKb`, optimized `DecodeEmbeddingRow` to decode only the target local row (`16x` less CPU work) with pinned async batch embeddings, fixed MTP Q8-KV scale allocation, added adaptive VRAM verify snapshot slots (`_verifyDeviceSlotCount`), and wired `EnsureVerifyGraph` reuse into `VerifyBatchLogits` (`Bonsai-2.5 MTP-4` RTX 3060 V2 jumps `27.03 -> 59.44 tok/s`, `690.2s -> 322.5s`, `157/200` vs `llama.cpp` MTP-4 `145/200`).
- **Vulkan Stability & Speed (`VulkanCompute`, `Gemma4VulkanModel`, `Qwen35VulkanModel`, SPIR-V Shaders):**
  - Added `_deviceLost` fail-fast on Vulkan `-4`, Gemma-4 dense `_batchMax = 128` + mid-batch flushes + Wave32 DP4A MoE decode (`Gemma-4-26B` Strix Halo `182/200` V2 & `135/180` V3 beating `llama.cpp` `120/180` at `360.0 tok/s` V2 prefill; `Gemma-4-31B` `0/200 -> 179/200` V2 & `135/180` V3 tying `llama.cpp`), tighter WDDM Trellis flush cadence (`NariQ-3.0bpw` RDNA2 V3 `15/180` TDR -> `75/180`), `HasCooperativeMatrixInt8Rdna3` capability guard on `trellis_gemm_cm`, Prism Q8 WMMA/DP4A, and `ShouldUseMoeQ8Dp4a` (`pCount >= 64u`, `Qwen3.5-35B` RDNA2 `143/200` V2 / `90/180` V3 at `24.40 tok/s`; `Qwen3.6-35B MTP-3` Strix Halo `171/200` V2 at `43.22 tok/s`).
  - Added newly compiled SPIR-V compute shaders (`gqa_flash_prefill`, `attn_flash_qgate`, `qmatmat_moe_dp4a`, `qmatvec_q8_r2`, `prism_hadamard_*`, `gdn_rec_chunk_snap_f16`, and variants) plus `glacier-ai kronos` CLI/engine support (`Kronos/`).

### Fixed
- **Gemma-4 Tool-Call Stop Tokens (`BpeTokenizer`):** Restored `<|tool_response>` and `<|response>` as stop tokens (while keeping `<|tool_call>` active) so Gemma-4 stops cleanly immediately after emitting tool calls.

## [1.10.2] - 2026-11-30

### Added
- **INT8 Tensor Core `mma_q8` prefill & `9.3x` faster CPU `F16` SIMD (`gemm_mma_kquants_q8.cuh`, `gemv_q8.cuh`, `QuantKernels`):**
  - Added double-buffered `128x64` INT8 Tensor Core prefill kernels (`gemm_q4_k_mma_q8`, `gemm_q5_k_mma_q8`, `gemm_q6_k_mma_q8`, `gemm_q8_0_mma_q8`) with `quantize_q8_1_batch` shared quantization across `QKV` / `Gate+Up` and full HIP `gfx1150` `wmma_i32_16x16x16_iu8_w32` parity, wired into both `Qwen2GpuModel` and `Qwen35CudaModel` (`TwIL-8B` RTX 3060 `Debug256` reaches **`771.67 tok/s`** pp, **15.1x** over baseline and **+17.1%** over FP16 MMA; `~404`-tok prefill reaches `717.64` vs `626.65 tok/s`; `Qwen2.5-7B` RTX 4060 reaches `1,088.6 tok/s` at 128 tok). Also added opt-in `gemv_qkv_q4_k_q8` (`GLACIER_CUDA_FUSED_QKV=1`) and `GLACIER_NO_CUDA_MMA_Q8=1` toggle.
  - Replaced scalar `Half` loops in `VecDotF16`, `DequantizeF16`, and `AccumulateScaledF16` with branchless bit-exact AVX-512 / AVX2 IEEE-754 widening (`VecDotF16` at dim `3584` drops from `4,713.3 ns` to **`505.1 ns`**, **`9.3x`** faster with `0 B` allocated; verified against all `65,536` half-precision bit patterns).
- **CUDA `Q8_1` decode & Tensor Core `Q5_K`/`Q6_K` prefill (`gemv_q8.cuh`, `gemm_mma_kquants.cuh`):**
  - Added fused `rms_norm_q8_1_kernel` plus 1-row/warp (4 rows/block) INT8 `dp4a` kernels (`gemv_q4_k_q8`, `gemv_q4_k_q8_swiglu`, `gemv_q5_k_q8`, `gemv_q6_k_q8`, `gemv_q8_0_q8`) with `uint4` `__ldg` header loads and warp-shuffle `qh` dedup (`Qwen2.5-7B` RTX 4060 full step down to `19.81–19.99 ms` / `50.0–50.5 tok/s`, `+10.3%` vs FP32; `TwIL-8B` RTX 3060 decode `43.0–47.1 tok/s`).
  - Added hardware `64x64x32` WMMA kernels `gemm_q5_k_mma` and `gemm_q6_k_mma` (`TwIL-8B` `Debug256` prompt read on RTX 3060 jumped from `51 tok/s` -> `294.4 tok/s` -> `644.1 tok/s`, `12.6x`).
- **Generic/Granite transformer parity on CUDA & Vulkan KV precision inheritance:**
  - Wired `AttentionScale`, `EmbeddingScale`, `ResidualScale`, `LogitScale`, and interleaved RoPE across `Qwen2GpuModel`; fixed `Qwen2VulkanModel.KvPrecision` override (`public override`) and unlocked Wave32 Q8 MoE WMMA prefill (`MoeQ8Wmma=3`) plus `4096` MoE batch pair cap in `Qwen35VulkanModel` (`Qwen3.6-35B-A3B` Fedora RADV STRIX1 reaches `34.1–43.8 tok/s` with MTP-3).

### Fixed
- **Deterministic RMSNorm across CUDA kernels (`ops.cuh`, `gemv_q8.cuh`):** Replaced warp-order `atomicAdd` reductions in all 5 RMSNorm kernels with tree-based `block_reduce_sum` and scoped the 8-lane shuffle mask in `q8_quantize_lane8_pack`, eliminating run-to-run `rintf` jitter under `Q8_1` (`TestBatchedPromptPrefillVsSequential` matches bit-for-bit across runs).

### Changed
- **Zero-behavior-change GPU source & kernel split:** Split oversized `.cuh` headers (`ops_kv_cache.cuh`, `ops_diffusion.cuh`, `attention_paged_train.cuh`, `qwen35_attention.cuh`) and C# partial classes (`Qwen35VulkanModel.*.cs`, `Qwen35CudaModel.*.cs`, `Qwen3HybridD3D12Model.*.cs`) with 100% identical CUDA symbol exports (`1,010/1,010`), clean ROCm `hipcc` compile (`740 KB`), `0` build warnings across `net10.0` + `net10.0-android`, and verified remote runs on RTX 3060 + Radeon 890M.

## [1.10.0] - 2026-11-26

### Added
- **Full NariQ (`TRL1..TRL6`) support across CPU, CUDA, and Vulkan (`Qwen3.8-27B-NariQ`):**
  - Added `GGML_TYPE_TRL1..TRL6` format metadata, `TrellisKernels` (Sylvester & Paley/Kronecker Hadamard RHT, permutation indices, 16-band mixed-bitrate LM head + `vocab_gather`, CPU row-by-row embedding decode), `Qwen35CudaModel` + `TrellisCudaRunner` (`trellis.cuh` + `qwen35.cuh`), and Vulkan NariQ runner (`TrellisVulkanRunner`).
  - CUDA SASS & fusion optimizations (`kernels.cubin`): zero-`>>2` unsigned `IDP.4A.U8.U8` decode, `PRMT` shift-sharing bit unpacking (`40` regs), 8-warp Split-K (`trellis_gemv_splitk8`), dynamic SMEM + warp-shuffle FWHT, fused `trellis_pre_rht_swiglu` & `q35_add_rmsnorm`, GDN state write elimination, and 3-stream CUDA Graph capture (`19.7 tok/s` FullGraph / `19.2 tok/s` live on RTX 3060 `2.5bpw`; `17.9 tok/s` live on `3.0bpw`).
- **Vulkan 1.3 upgrade (`dotPacked4x8EXT`, subgroup shuffles, Split-K, and discrete `DEVICE_LOCAL` placement):**
  - Negotiates Vulkan 1.3 (with Vulkan 1.1 SWAR fallback), adds `trellis_gemv_dp4a.spv`, `trellis_gemv_splitk_dp4a.spv`, `trellis_pre_rht_128.spv`, and `trellis_post_rht_128.spv` (using `vec2` loads, zero-`>>2` / zero-`I2F` IEEE-754 `dotPacked4x8EXT`, branchless `bitfieldExtract` `TRL2/TRL3/TRL4`, and subgroup-shuffle butterflies), and places static weights in `DEVICE_LOCAL` VRAM across `VulkanRunnerBase`, `Qwen2VulkanModel`, `Gemma4VulkanModel`, `Mamba2VulkanModel`, and `Qwen35VulkanModel` (`8.8 tok/s` RTX 3060 `--engine vulkan`, `2.1 tok/s` live / `2.8 tok/s` est. profile Fedora Radeon 890M on `2.5bpw`).
- **CUDA Graph capture for standard transformers (`Qwen2GpuModel`):**
  - Added 9 device-position (`_dPos`) RoPE/KV-cache/GQA kernels in `ops.cuh` / `attention.cuh` and single/multi-stream graph capture (`GLACIER_CUDA_NO_GRAPH=1` disables), delivering `71.03 tok/s` vs `62.19 tok/s` (`+14.2%`) on RTX 3060 `Qwen3-4B`.
- **Vulkan compute runner for Qwen 3.5 / 3.6 hybrid models** (`Qwen35VulkanModel`): Gated DeltaNet, full attention (QK-norm, partial RoPE,
  KV cache, Q gate) and dense or MoE FFN as Vulkan compute kernels with embedded SPIR-V. It is the GPU path on Linux, works on any
  hardware Vulkan device, and needs no ROCm or CUDA install. Supports `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and `TRL1..TRL6` weights. On a Radeon 890M,
  Qwen3.6-35B-A3B decodes at about 9.4 tok/s (individual runs 9.4 to 15.2), against 2.7 tok/s on the CPU engine, and Qwen3.5-4B at
  about 21.8 tok/s against 1.9. Greedy output is token-identical to the CPU engine on both. See `docs/VULKAN_BACKEND.md`.
- `InferenceSession` selects the Vulkan runner automatically on non-Windows platforms and logs why it was not used when a model is
  unsupported (the check, including weight types, runs before any GPU memory is allocated).
- `Qwen35VulkanModel.ProfileReport()` for per-kernel timing.
- `VulkanKernelTests`: every kernel validated against the CPU or a managed reference (skipped without a hardware Vulkan device);
  `GgufFileTests.Open_FollowsSymlinks_AndUsesTargetFileLength`.
- `docs/VULKAN_BACKEND.md`, ADR-007 and risk R-4 in `ARCHITECTURE.md`, new benchmark sections in `README.md` and `BENCHMARKS.md`,
  `.gitattributes` for shader sources and SPIR-V.

### Fixed
- **Qwen 3.5 / 3.6 garbage output on the CPU engine and the Direct3D 12 Gated DeltaNet shader.** V-heads were mapped to Q/K-heads by
  grouping (`h / ratio`); the model layout (and llama.cpp) tiles them (`h % nK`). It affects every model whose `ssm_time_step_rank`
  exceeds `ssm_group_count`, such as Qwen3.6-27B and Qwen3.6-35B-A3B. The Direct3D 12 fix has not been run on those two models.
- **GGUF files opened through a symlink were rejected on Linux/macOS** ("Header metadata counts exceed available bytes"): the length of
  the link, not of its target, was used for bounds checking. This broke HuggingFace cache layouts (`snapshots/<rev>/x.gguf` pointing
  into `blobs/`).

### Changed
- The "GPU hardware acceleration requires Direct3D 12 on Windows" error for AMD GPUs on Linux now describes the Vulkan runner.

### Known limitations
- The Vulkan runner processes prompt tokens one at a time (no batched prefill) and does not support `IQ*`, `Q2_K`, `Q3_K` or `F16` weight
  matrices (for example, Qwen3.6-27B `UD-Q4_K_XL` contains `IQ4_XS` and runs on the CPU engine).
- On unified-memory APUs, decode speed depends on memory placement (BIOS frame-buffer carve-out versus system-memory GTT); see
  `docs/VULKAN_BACKEND.md` section 5.
