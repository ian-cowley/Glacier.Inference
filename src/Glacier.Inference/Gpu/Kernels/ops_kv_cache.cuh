// Glacier.Inference High-Performance CUDA Kernels
// Contiguous & Paged KV-Cache Store Kernels (FP32, FP16, FP8, Q4_0, Q8_0)
#pragma once

#include "common.cuh"

extern "C" {

// =========================================================================
// 8. KV Cache Store Kernel: writes K and V vectors for current pos (FP32)
// Layout in VRAM per layer: [n_heads_kv, max_seq_len, head_dim]
// =========================================================================
__device__ __forceinline__ void kv_cache_store_impl(
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    if (pos < 0 || pos >= max_seq_len) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_heads_kv * head_dim;
    if (idx >= total) return;

    int h = idx / head_dim;
    int d = idx % head_dim;

    size_t offset = ((size_t)h * max_seq_len + pos) * head_dim + d;
    k_cache[offset] = k[idx];
    v_cache[offset] = v[idx];
}

__global__ void kv_cache_store_kernel(
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    kv_cache_store_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, pos);
}

__global__ void kv_cache_store_dpos(
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos
) {
    kv_cache_store_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, *d_pos);
}

// =========================================================================
// 8b. FP16 KV Cache Store Kernel
// =========================================================================
__device__ __forceinline__ void kv_cache_store_f16_impl(
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    if (pos < 0 || pos >= max_seq_len) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_heads_kv * head_dim;
    if (idx >= total) return;

    int h = idx / head_dim;
    int d = idx % head_dim;

    size_t offset = ((size_t)h * max_seq_len + pos) * head_dim + d;
    k_cache[offset] = __float2half(k[idx]);
    v_cache[offset] = __float2half(v[idx]);
}

__global__ void kv_cache_store_f16(
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    kv_cache_store_f16_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, pos);
}

__global__ void kv_cache_store_f16_dpos(
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos
) {
    kv_cache_store_f16_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, *d_pos);
}

#ifndef __HIP_PLATFORM_AMD__
// =========================================================================
// 8c. FP8 (e4m3) KV Cache Store Kernel
// =========================================================================
__device__ __forceinline__ void kv_cache_store_fp8_impl(
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    if (pos < 0 || pos >= max_seq_len) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_heads_kv * head_dim;
    if (idx >= total) return;

    int h = idx / head_dim;
    int d = idx % head_dim;

    size_t offset = ((size_t)h * max_seq_len + pos) * head_dim + d;
    k_cache[offset] = __nv_fp8_e4m3(k[idx]);
    v_cache[offset] = __nv_fp8_e4m3(v[idx]);
}

__global__ void kv_cache_store_fp8(
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    kv_cache_store_fp8_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, pos);
}

__global__ void kv_cache_store_fp8_dpos(
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos
) {
    kv_cache_store_fp8_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, *d_pos);
}
#endif

// =========================================================================
// 8d. Packed 4-Bit (Q4_0) KV Cache Store Kernel (1 warp per 32-elem BlockQ4_0)
// =========================================================================
__device__ __forceinline__ void quantize_warp_q4_0(float val, int lane_id, BlockQ4_0* dst_blk) {
    float amax = isfinite(val) ? fabsf(val) : (isinf(val) ? 458528.0f : 0.0f);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, glacier_subwarp_shfl_xor(amax, offset, WARP_SIZE));
    }
    amax = fminf(amax, 458528.0f);

    half dh = __float2half(amax / 7.0f);
    float d_quant = __half2float(dh);
    if (!isfinite(d_quant)) {
        d_quant = 65504.0f;
        dh = __float2half(65504.0f);
    }
    float inv_d = (d_quant > 0.0f) ? (1.0f / d_quant) : 0.0f;

    int q;
    if (isnan(val)) {
        q = 8;
    } else if (isinf(val)) {
        q = (val > 0.0f) ? 15 : 0;
    } else {
        q = (d_quant > 0.0f) ? (__float2int_rn(val * inv_d) + 8) : 8;
        q = min(max(q, 0), 15);
    }

    int q_hi = glacier_subwarp_shfl_down(q, 16, WARP_SIZE);
    if (lane_id < 16) {
        dst_blk->qs[lane_id] = (uint8_t)((q & 0x0F) | ((q_hi & 0x0F) << 4));
    }
    if (lane_id == 0) {
        dst_blk->d = dh;
    }
}

__device__ __forceinline__ void kv_cache_store_q4_0_impl(
    BlockQ4_0* __restrict__ k_cache,
    BlockQ4_0* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    if (pos < 0 || pos >= max_seq_len) return;
    int blocks_per_head = (head_dim + 31) >> 5;
    int total_blocks = n_heads_kv * blocks_per_head;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane_id = threadIdx.x & 31;
    if (warp_id >= total_blocks) return;

    int h = warp_id / blocks_per_head;
    int b = warp_id % blocks_per_head;
    int d = b * 32 + lane_id;

    float k_val = (d < head_dim) ? k[(size_t)h * head_dim + d] : 0.0f;
    float v_val = (d < head_dim) ? v[(size_t)h * head_dim + d] : 0.0f;

    size_t dst_idx = ((size_t)h * max_seq_len + pos) * blocks_per_head + b;
    quantize_warp_q4_0(k_val, lane_id, &k_cache[dst_idx]);
    quantize_warp_q4_0(v_val, lane_id, &v_cache[dst_idx]);
}

__global__ void kv_cache_store_q4_0(
    BlockQ4_0* __restrict__ k_cache,
    BlockQ4_0* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    kv_cache_store_q4_0_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, pos);
}

__global__ void kv_cache_store_q4_0_dpos(
    BlockQ4_0* __restrict__ k_cache,
    BlockQ4_0* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos
) {
    kv_cache_store_q4_0_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, *d_pos);
}

// =========================================================================
// 17. Batched KV Cache Store Kernel
// =========================================================================
__global__ void kv_cache_store_batch(
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int start_pos,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int kv_dim = n_heads_kv * head_dim;
    int total = kv_dim * batch_size;
    if (idx >= total) return;

    int t = idx / kv_dim;
    int sub_idx = idx % kv_dim;
    int h = sub_idx / head_dim;
    int d = sub_idx % head_dim;
    int pos = start_pos + t;
    if (pos < 0 || pos >= max_seq_len) return;

    size_t offset = ((size_t)h * max_seq_len + pos) * head_dim + d;
    k_cache[offset] = k[idx];
    v_cache[offset] = v[idx];
}

// =========================================================================
// 17b. Batched FP16 KV Cache Store Kernel
// =========================================================================
__global__ void kv_cache_store_batch_f16(
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int start_pos,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int kv_dim = n_heads_kv * head_dim;
    int total = kv_dim * batch_size;
    if (idx >= total) return;

    int t = idx / kv_dim;
    int sub_idx = idx % kv_dim;
    int h = sub_idx / head_dim;
    int d = sub_idx % head_dim;
    int pos = start_pos + t;
    if (pos < 0 || pos >= max_seq_len) return;

    size_t offset = ((size_t)h * max_seq_len + pos) * head_dim + d;
    k_cache[offset] = __float2half(k[idx]);
    v_cache[offset] = __float2half(v[idx]);
}

#ifndef __HIP_PLATFORM_AMD__
// =========================================================================
// 17c. Batched FP8 (e4m3) KV Cache Store Kernel
// =========================================================================
__global__ void kv_cache_store_batch_fp8(
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int start_pos,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int kv_dim = n_heads_kv * head_dim;
    int total = kv_dim * batch_size;
    if (idx >= total) return;

    int t = idx / kv_dim;
    int sub_idx = idx % kv_dim;
    int h = sub_idx / head_dim;
    int d = sub_idx % head_dim;
    int pos = start_pos + t;
    if (pos < 0 || pos >= max_seq_len) return;

    size_t offset = ((size_t)h * max_seq_len + pos) * head_dim + d;
    k_cache[offset] = __nv_fp8_e4m3(k[idx]);
    v_cache[offset] = __nv_fp8_e4m3(v[idx]);
}
#endif

// =========================================================================
// 17d-q4. Batched Packed 4-Bit (Q4_0) KV Cache Store Kernel
// =========================================================================
__global__ void kv_cache_store_batch_q4_0(
    BlockQ4_0* __restrict__ k_cache,
    BlockQ4_0* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int start_pos,
    int batch_size
) {
    int blocks_per_head = (head_dim + 31) >> 5;
    int blocks_per_token = n_heads_kv * blocks_per_head;
    int total_blocks = batch_size * blocks_per_token;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane_id = threadIdx.x & 31;
    if (warp_id >= total_blocks) return;

    int t = warp_id / blocks_per_token;
    int rem = warp_id % blocks_per_token;
    int h = rem / blocks_per_head;
    int b = rem % blocks_per_head;
    int pos = start_pos + t;
    if (pos < 0 || pos >= max_seq_len) return;

    int d = b * 32 + lane_id;
    size_t src_idx = ((size_t)t * n_heads_kv + h) * head_dim + d;
    float k_val = (d < head_dim) ? k[src_idx] : 0.0f;
    float v_val = (d < head_dim) ? v[src_idx] : 0.0f;

    size_t dst_idx = ((size_t)h * max_seq_len + pos) * blocks_per_head + b;
    quantize_warp_q4_0(k_val, lane_id, &k_cache[dst_idx]);
    quantize_warp_q4_0(v_val, lane_id, &v_cache[dst_idx]);
}

// =========================================================================
// 17d. PagedAttention FP16 KV Cache Store Kernel (Single-Token)
// Pool layout: [num_blocks, num_layers, n_heads_kv, block_size, dim]
// =========================================================================
__device__ __forceinline__ void paged_kv_cache_store_f16_impl(
    const float* __restrict__ k,
    const float* __restrict__ v,
    half* __restrict__ k_pool,
    half* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    if (pos < 0 || block_size <= 0) return;
    int max_dim = (head_dim > v_head_dim) ? head_dim : v_head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_heads_kv * max_dim;
    if (idx >= total) return;

    int h = idx / max_dim;
    int d = idx % max_dim;
    int logical_block = pos / block_size;
    int offset_in_block = pos % block_size;
    int phys_block = block_table[logical_block];
    if (phys_block < 0) return;

    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h) * block_size + offset_in_block;
    if (d < head_dim) {
        k_pool[head_slot * head_dim + d] = __float2half(k[(size_t)h * head_dim + d]);
    }
    if (d < v_head_dim) {
        v_pool[head_slot * v_head_dim + d] = __float2half(v[(size_t)h * v_head_dim + d]);
    }
}

__global__ void paged_kv_cache_store_f16_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    half* __restrict__ k_pool,
    half* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    paged_kv_cache_store_f16_impl(k, v, k_pool, v_pool, block_table, pos, layer, num_layers, n_heads_kv, head_dim, v_head_dim, block_size);
}

__global__ void paged_kv_cache_store_f16_dpos(
    const float* __restrict__ k,
    const float* __restrict__ v,
    half* __restrict__ k_pool,
    half* __restrict__ v_pool,
    const int* __restrict__ block_table,
    const int* __restrict__ d_pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    paged_kv_cache_store_f16_impl(k, v, k_pool, v_pool, block_table, *d_pos, layer, num_layers, n_heads_kv, head_dim, v_head_dim, block_size);
}

// =========================================================================
// 17e. PagedAttention FP16 KV Cache Store Kernel (Batched Prefill)
// =========================================================================
__global__ void paged_kv_cache_store_batch_f16_kernel(
    const float* __restrict__ k_batch,
    const float* __restrict__ v_batch,
    half* __restrict__ k_pool,
    half* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int start_pos,
    int batch_size,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    if (batch_size <= 0 || block_size <= 0) return;
    int max_dim = (head_dim > v_head_dim) ? head_dim : v_head_dim;
    int per_token = n_heads_kv * max_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * per_token;
    if (idx >= total) return;

    int t = idx / per_token;
    int rem = idx % per_token;
    int h = rem / max_dim;
    int d = rem % max_dim;
    int pos = start_pos + t;
    if (pos < 0) return;

    int logical_block = pos / block_size;
    int offset_in_block = pos % block_size;
    int phys_block = block_table[logical_block];
    if (phys_block < 0) return;

    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h) * block_size + offset_in_block;
    if (d < head_dim) {
        k_pool[head_slot * head_dim + d] = __float2half(k_batch[((size_t)t * n_heads_kv + h) * head_dim + d]);
    }
    if (d < v_head_dim) {
        v_pool[head_slot * v_head_dim + d] = __float2half(v_batch[((size_t)t * n_heads_kv + h) * v_head_dim + d]);
    }
}

// =========================================================================
// 17f. PagedAttention Q4_0 / Q8_0 KV Cache Store Kernels (1 warp per 32-elem block)
// Pool layout: [num_blocks, num_layers, n_heads_kv, block_size, blocks_per_head]
// =========================================================================
__device__ __forceinline__ void quantize_warp_q8_0(float val, int lane_id, BlockQ8_0* dst_blk) {
    float amax = isfinite(val) ? fabsf(val) : (isinf(val) ? 8319008.0f : 0.0f);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, glacier_subwarp_shfl_xor(amax, offset, WARP_SIZE));
    }
    amax = fminf(amax, 8319008.0f);

    half dh = __float2half(amax / 127.0f);
    float d_quant = __half2float(dh);
    if (!isfinite(d_quant)) {
        d_quant = 65504.0f;
        dh = __float2half(65504.0f);
    }
    float inv_d = (d_quant > 0.0f) ? (1.0f / d_quant) : 0.0f;

    int q;
    if (isnan(val)) {
        q = 0;
    } else if (isinf(val)) {
        q = (val > 0.0f) ? 127 : -127;
    } else {
        q = (d_quant > 0.0f) ? __float2int_rn(val * inv_d) : 0;
        q = min(max(q, -127), 127);
    }

    dst_blk->qs[lane_id] = (int8_t)q;
    if (lane_id == 0) {
        dst_blk->d = dh;
    }
}

__device__ __forceinline__ void paged_kv_cache_store_q4_0_impl(
    const float* __restrict__ k,
    const float* __restrict__ v,
    BlockQ4_0* __restrict__ k_pool,
    BlockQ4_0* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    if (pos < 0 || block_size <= 0) return;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;
    int max_blocks_per_head = (k_blocks_per_head > v_blocks_per_head) ? k_blocks_per_head : v_blocks_per_head;
    int total_blocks = n_heads_kv * max_blocks_per_head;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane_id = threadIdx.x & 31;
    if (warp_id >= total_blocks) return;

    int logical_block = pos / block_size;
    int offset_in_block = pos % block_size;
    int phys_block = block_table[logical_block];
    if (phys_block < 0) return;

    int h = warp_id / max_blocks_per_head;
    int b = warp_id % max_blocks_per_head;
    int d = b * 32 + lane_id;
    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h) * block_size + offset_in_block;

    if (b < k_blocks_per_head) {
        float k_val = (d < head_dim) ? k[(size_t)h * head_dim + d] : 0.0f;
        quantize_warp_q4_0(k_val, lane_id, &k_pool[head_slot * k_blocks_per_head + b]);
    }
    if (b < v_blocks_per_head) {
        float v_val = (d < v_head_dim) ? v[(size_t)h * v_head_dim + d] : 0.0f;
        quantize_warp_q4_0(v_val, lane_id, &v_pool[head_slot * v_blocks_per_head + b]);
    }
}

__global__ void paged_kv_cache_store_q4_0_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    BlockQ4_0* __restrict__ k_pool,
    BlockQ4_0* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    paged_kv_cache_store_q4_0_impl(k, v, k_pool, v_pool, block_table, pos, layer, num_layers, n_heads_kv, head_dim, v_head_dim, block_size);
}

__global__ void paged_kv_cache_store_q4_0_dpos(
    const float* __restrict__ k,
    const float* __restrict__ v,
    BlockQ4_0* __restrict__ k_pool,
    BlockQ4_0* __restrict__ v_pool,
    const int* __restrict__ block_table,
    const int* __restrict__ d_pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    paged_kv_cache_store_q4_0_impl(k, v, k_pool, v_pool, block_table, *d_pos, layer, num_layers, n_heads_kv, head_dim, v_head_dim, block_size);
}

__global__ void paged_kv_cache_store_batch_q4_0_kernel(
    const float* __restrict__ k_batch,
    const float* __restrict__ v_batch,
    BlockQ4_0* __restrict__ k_pool,
    BlockQ4_0* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int start_pos,
    int batch_size,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    if (batch_size <= 0 || block_size <= 0) return;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;
    int max_blocks_per_head = (k_blocks_per_head > v_blocks_per_head) ? k_blocks_per_head : v_blocks_per_head;
    int blocks_per_token = n_heads_kv * max_blocks_per_head;
    int total_blocks = batch_size * blocks_per_token;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane_id = threadIdx.x & 31;
    if (warp_id >= total_blocks) return;

    int t = warp_id / blocks_per_token;
    int rem = warp_id % blocks_per_token;
    int h = rem / max_blocks_per_head;
    int b = rem % max_blocks_per_head;
    int pos = start_pos + t;
    if (pos < 0) return;

    int logical_block = pos / block_size;
    int offset_in_block = pos % block_size;
    int phys_block = block_table[logical_block];
    if (phys_block < 0) return;

    int d = b * 32 + lane_id;
    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h) * block_size + offset_in_block;

    if (b < k_blocks_per_head) {
        float k_val = (d < head_dim) ? k_batch[((size_t)t * n_heads_kv + h) * head_dim + d] : 0.0f;
        quantize_warp_q4_0(k_val, lane_id, &k_pool[head_slot * k_blocks_per_head + b]);
    }
    if (b < v_blocks_per_head) {
        float v_val = (d < v_head_dim) ? v_batch[((size_t)t * n_heads_kv + h) * v_head_dim + d] : 0.0f;
        quantize_warp_q4_0(v_val, lane_id, &v_pool[head_slot * v_blocks_per_head + b]);
    }
}

__device__ __forceinline__ void paged_kv_cache_store_q8_0_impl(
    const float* __restrict__ k,
    const float* __restrict__ v,
    BlockQ8_0* __restrict__ k_pool,
    BlockQ8_0* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    if (pos < 0 || block_size <= 0) return;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;
    int max_blocks_per_head = (k_blocks_per_head > v_blocks_per_head) ? k_blocks_per_head : v_blocks_per_head;
    int total_blocks = n_heads_kv * max_blocks_per_head;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane_id = threadIdx.x & 31;
    if (warp_id >= total_blocks) return;

    int logical_block = pos / block_size;
    int offset_in_block = pos % block_size;
    int phys_block = block_table[logical_block];
    if (phys_block < 0) return;

    int h = warp_id / max_blocks_per_head;
    int b = warp_id % max_blocks_per_head;
    int d = b * 32 + lane_id;
    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h) * block_size + offset_in_block;

    if (b < k_blocks_per_head) {
        float k_val = (d < head_dim) ? k[(size_t)h * head_dim + d] : 0.0f;
        quantize_warp_q8_0(k_val, lane_id, &k_pool[head_slot * k_blocks_per_head + b]);
    }
    if (b < v_blocks_per_head) {
        float v_val = (d < v_head_dim) ? v[(size_t)h * v_head_dim + d] : 0.0f;
        quantize_warp_q8_0(v_val, lane_id, &v_pool[head_slot * v_blocks_per_head + b]);
    }
}

__global__ void paged_kv_cache_store_q8_0_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    BlockQ8_0* __restrict__ k_pool,
    BlockQ8_0* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    paged_kv_cache_store_q8_0_impl(k, v, k_pool, v_pool, block_table, pos, layer, num_layers, n_heads_kv, head_dim, v_head_dim, block_size);
}

__global__ void paged_kv_cache_store_q8_0_dpos(
    const float* __restrict__ k,
    const float* __restrict__ v,
    BlockQ8_0* __restrict__ k_pool,
    BlockQ8_0* __restrict__ v_pool,
    const int* __restrict__ block_table,
    const int* __restrict__ d_pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    paged_kv_cache_store_q8_0_impl(k, v, k_pool, v_pool, block_table, *d_pos, layer, num_layers, n_heads_kv, head_dim, v_head_dim, block_size);
}

__global__ void paged_kv_cache_store_batch_q8_0_kernel(
    const float* __restrict__ k_batch,
    const float* __restrict__ v_batch,
    BlockQ8_0* __restrict__ k_pool,
    BlockQ8_0* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int start_pos,
    int batch_size,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size
) {
    if (batch_size <= 0 || block_size <= 0) return;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;
    int max_blocks_per_head = (k_blocks_per_head > v_blocks_per_head) ? k_blocks_per_head : v_blocks_per_head;
    int blocks_per_token = n_heads_kv * max_blocks_per_head;
    int total_blocks = batch_size * blocks_per_token;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane_id = threadIdx.x & 31;
    if (warp_id >= total_blocks) return;

    int t = warp_id / blocks_per_token;
    int rem = warp_id % blocks_per_token;
    int h = rem / max_blocks_per_head;
    int b = rem % max_blocks_per_head;
    int pos = start_pos + t;
    if (pos < 0) return;

    int logical_block = pos / block_size;
    int offset_in_block = pos % block_size;
    int phys_block = block_table[logical_block];
    if (phys_block < 0) return;

    int d = b * 32 + lane_id;
    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h) * block_size + offset_in_block;

    if (b < k_blocks_per_head) {
        float k_val = (d < head_dim) ? k_batch[((size_t)t * n_heads_kv + h) * head_dim + d] : 0.0f;
        quantize_warp_q8_0(k_val, lane_id, &k_pool[head_slot * k_blocks_per_head + b]);
    }
    if (b < v_blocks_per_head) {
        float v_val = (d < v_head_dim) ? v_batch[((size_t)t * n_heads_kv + h) * v_head_dim + d] : 0.0f;
        quantize_warp_q8_0(v_val, lane_id, &v_pool[head_slot * v_blocks_per_head + b]);
    }
}

} // extern "C"
