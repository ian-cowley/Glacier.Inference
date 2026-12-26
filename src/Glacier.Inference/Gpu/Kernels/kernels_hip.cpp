// Glacier.Inference Native AMD ROCm / HIP Multi-Arch Kernels
// Targets: Wave32 (gfx1150, gfx1100, gfx1200) + Wave64 (gfx90a, gfx942), Code Object V5.
// Built reproducibly via build_kernels_hip.sh -> kernels_gfx1150.hsaco.
// Excludes NVIDIA-only PTX/inline-asm kernels (trellis.cuh) and NVIDIA-only OCP FP8 KV kernels.

#include "common.cuh"
#include "gemv.cuh"
#include "gemv_q8.cuh"
#include "ops.cuh"
#include "ops_kv_cache.cuh"
#include "ops_diffusion.cuh"
#include "attention.cuh"
#include "attention_paged_train.cuh"
#include "turboquant_lean_attn.cuh"
#include "i3_research_kernels.cuh"
#include "gemm_batch.cuh"
#include "gemm_mma.cuh"
#include "gemm_mma_kquants.cuh"
#include "gemm_mma_kquants_q8.cuh"
#include "gemm_mma_q8k.cuh"
#include "gemm_f16_mma_async.cuh"
#include "qwen35.cuh"
#include "qwen35_attention.cuh"
#include "audio_decoder.cuh"
