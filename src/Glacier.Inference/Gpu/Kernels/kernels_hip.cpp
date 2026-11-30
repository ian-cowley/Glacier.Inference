// Glacier.Inference Native AMD ROCm / HIP Kernels (RDNA 3.5 gfx1150 Wave32)
// Compiled with:
//   hipcc --genco --offload-arch=gfx1150 -O3 -D__HIP_PLATFORM_AMD__ -I. kernels_hip.cpp -o kernels_gfx1150.hsaco
// Excludes NVIDIA-only PTX kernels (trellis.cuh) and NVIDIA-only FP8 KV kernels.

#include "common.cuh"
#include "gemv.cuh"
#include "gemv_q8.cuh"
#include "ops.cuh"
#include "ops_kv_cache.cuh"
#include "ops_diffusion.cuh"
#include "attention.cuh"
#include "attention_paged_train.cuh"
#include "gemm_batch.cuh"
#include "gemm_mma.cuh"
#include "gemm_mma_kquants.cuh"
#include "gemm_mma_kquants_q8.cuh"
#include "gemm_mma_q8k.cuh"
#include "gemm_f16_mma_async.cuh"
#include "qwen35.cuh"
#include "qwen35_attention.cuh"
