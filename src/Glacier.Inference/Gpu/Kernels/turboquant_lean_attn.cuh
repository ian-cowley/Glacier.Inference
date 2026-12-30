// Glacier.Inference High-Performance CUDA / HIP Kernels
// Milestone I2:
//   1. True 3-Bit TurboQuant KV Cache (arXiv:2504.19874):
//      - Exact 3-bit Beta-distribution Lloyd-Max codebooks for head_dim in {64, 128, 256, 512}
//      - K: orthonormal Rademacher+FWHT Pi(k) -> 3-bit Beta Lloyd-Max bit-plane packed (1.87x lower score variance than 2+1 QJL, 0 random sign spikes on hd=64 / attn_sinks!)
//      - V: orthonormal Rademacher+FWHT Pi(v) -> 3-bit Beta Lloyd-Max bit-plane packed (inverse-rotated Pi^T once after softmax!)
//      - Packed stride per (pos, h_kv): (1 + 3 * (head_dim / 32)) uint32_t words:
//        28 B (d=64, 4.57x vs FP16), 52 B (d=128, 4.92x), 100 B (d=256, 5.12x), 196 B (d=512, 5.22x)
//   2. LeanAttention Stream-K Split-Sequence Decode (arXiv:2405.10480):
//      - Persistent CTA split-sequence paged decode for FP16, Q8_0, and TurboQuant3 KV pools
//      - 64-bit tile-to-CTA mapping (zero 32-bit overflow), associative online-softmax merge + attention sinks + SWA
//
// Wave32 (CUDA / AMD RDNA) & Wave64 (AMD CDNA) safe via glacier_subwarp_shfl_xor(..., 32).
#pragma once

#include "common.cuh"

#define TQ3_SEED_PI  0x51A7F3C1u

// Exact 3-bit Beta-distribution Lloyd-Max centroids (scaled by sqrt(d)) matching Metal 4 & Vulkan shaders
__device__ __forceinline__ float tq3_beta3_centroid(int hd, uint32_t idx, float inv_sqrt_d) {
    const float mag_idx = (idx >= 4u) ? (float)(idx - 4u) : (float)(3u - idx);
    int m = (int)mag_idx;
    float c;
    if (hd <= 64) {
        c = (m == 0) ? 0.244316f : (m == 1) ? 0.751995f : (m == 2) ? 1.331041f : 2.113078f;
    } else if (hd <= 128) {
        c = (m == 0) ? 0.245515f : (m == 1) ? 0.756223f : (m == 2) ? 1.340248f : 2.134700f;
    } else if (hd <= 256) {
        c = (m == 0) ? 0.246021f : (m == 1) ? 0.757731f : (m == 2) ? 1.344144f : 2.145686f;
    } else {
        c = (m == 0) ? 0.247019f : (m == 1) ? 0.760219f : (m == 2) ? 1.347982f : 2.152806f;
    }
    return ((idx >= 4u) ? c : -c) * inv_sqrt_d;
}

__device__ __forceinline__ uint32_t tq3_quant3(float y_scaled, int hd) {
    float b0 = (hd <= 64) ? 1.722060f : (hd <= 128) ? 1.737474f : (hd <= 256) ? 1.744915f : 1.750394f;
    float b1 = (hd <= 64) ? 1.041518f : (hd <= 128) ? 1.048236f : (hd <= 256) ? 1.050938f : 1.054101f;
    float b2 = (hd <= 64) ? 0.498156f : (hd <= 128) ? 0.500869f : (hd <= 256) ? 0.501876f : 0.503619f;
    float a = fabsf(y_scaled);
    uint32_t mag = (a < b2) ? 0u : ((a < b1) ? 1u : ((a < b0) ? 2u : 3u));
    return (y_scaled < 0.0f) ? (3u - mag) : (4u + mag);
}

__device__ __forceinline__ float tq3_rademacher(uint32_t idx, uint32_t seed) {
    uint32_t x = (idx + 1u) * 0x9E3779B9u ^ seed;
    x ^= x >> 16u;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13u;
    x *= 0xC2B2AE35u;
    x ^= x >> 16u;
    return (x & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float tq3_subwarp_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += glacier_subwarp_shfl_xor(val, offset, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ uint32_t tq3_pack_half2(float a, float b) {
    float ca = isfinite(a) ? fminf(fmaxf(a, -65504.0f), 65504.0f) : 0.0f;
    float cb = isfinite(b) ? fminf(fmaxf(b, -65504.0f), 65504.0f) : 0.0f;
    __half2 h2 = __halves2half2(__float2half(ca), __float2half(cb));
    uint32_t u;
    memcpy(&u, &h2, sizeof(uint32_t));
    return u;
}

__device__ __forceinline__ float2 tq3_unpack_half2(uint32_t u) {
    __half2 h2;
    memcpy(&h2, &u, sizeof(uint32_t));
    return __half22float2(h2);
}

__device__ __forceinline__ float tq3_decode3_branchless(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t lane,
    float v0, float v1, float v2, float v3) {
    uint32_t pos = (b2 >> lane) & 1u;
    uint32_t q01 = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1u);
    uint32_t mag = pos ? q01 : (3u - q01);
    float m01 = (mag & 1u) ? v1 : v0;
    float m23 = (mag & 1u) ? v3 : v2;
    float val = (mag & 2u) ? m23 : m01;
    return pos ? val : -val;
}

// In-place normalized Walsh-Hadamard Transform in shared buffer s_buf[0..hd-1] (blockDim.x == 128, hd in {64,128,256,512})
__device__ __forceinline__ void tq3_fwht_normalized(float* s_buf, int hd, int tid) {
    float inv_sqrt_d = rsqrtf((float)hd);
    int half_count = hd >> 1;
    for (int step = 1; step < hd; step <<= 1) {
        for (int pair = tid; pair < half_count; pair += 128) {
            int blk = pair / step;
            int off = pair - blk * step;
            int i0 = blk * (step << 1) + off;
            int i1 = i0 + step;
            float a = s_buf[i0];
            float b = s_buf[i1];
            s_buf[i0] = a + b;
            s_buf[i1] = a - b;
        }
        __syncthreads();
    }
    for (int d = tid; d < hd; d += 128) {
        s_buf[d] *= inv_sqrt_d;
    }
    __syncthreads();
}

// Zero-barrier warp-register normalized FWHT-64 (32-lane subwarp: lane holds d=lane and d=lane+32)
__device__ __forceinline__ void tq3_fwht64_reg(float& v0, float& v1, int lane) {
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float o0 = glacier_subwarp_shfl_xor(v0, step, WARP_SIZE);
        float o1 = glacier_subwarp_shfl_xor(v1, step, WARP_SIZE);
        bool hi = (lane & step) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    float a = v0;
    float b = v1;
    v0 = (a + b) * 0.125f;
    v1 = (a - b) * 0.125f;
}

// Zero-barrier warp-register normalized FWHT-128 (32-lane subwarp: lane holds d=lane+{0,32,64,96})
__device__ __forceinline__ void tq3_fwht128_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float o0 = glacier_subwarp_shfl_xor(v0, step, WARP_SIZE);
        float o1 = glacier_subwarp_shfl_xor(v1, step, WARP_SIZE);
        float o2 = glacier_subwarp_shfl_xor(v2, step, WARP_SIZE);
        float o3 = glacier_subwarp_shfl_xor(v3, step, WARP_SIZE);
        bool hi = (lane & step) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    float a0 = v0 + v1, b0 = v0 - v1;
    float a1 = v2 + v3, b1 = v2 - v3;
    const float inv_sqrt128 = 0.08838834764831845f;
    v0 = (a0 + a1) * inv_sqrt128;
    v1 = (b0 + b1) * inv_sqrt128;
    v2 = (a0 - a1) * inv_sqrt128;
    v3 = (b0 - b1) * inv_sqrt128;
}

// Encode one (K, V) head vector of length hd in {64,128,256,512} into packed TurboQuant3 words.
// Requires blockDim.x == 128, s_buf[512], s_red[4].
__device__ __forceinline__ void tq3_pack_kv_block(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint32_t* __restrict__ k_dst,
    uint32_t* __restrict__ v_dst,
    int hd,
    float* s_buf,
    float* s_red
) {
    const int tid = (int)threadIdx.x;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int blocks32 = hd >> 5;
    const float sqrt_d = sqrtf((float)hd);
    const float inv_sqrt_d = rsqrtf((float)hd);

    // --- A. Encode K: 3-bit Beta Lloyd-Max bit-plane packed in rotated domain + exact projection debiasing ---
    {
        float sum_sq = 0.0f;
        for (int d = tid; d < hd; d += 128) {
            float raw = k_in[d];
            float val = isfinite(raw) ? raw : 0.0f;
            s_buf[d] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = tq3_subwarp_sum(sum_sq);
        if (lane == 0) s_red[sg] = sum_sq;
        __syncthreads();
        float k_norm = sqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        float inv_k_norm = (k_norm > 1e-12f) ? (1.0f / k_norm) : 0.0f;

        for (int d = tid; d < hd; d += 128) {
            s_buf[d] = (s_buf[d] * inv_k_norm) * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
        }
        __syncthreads();
        tq3_fwht_normalized(s_buf, hd, tid);

        // Pack 3-bit centroids and accumulate exact projection <y, y_hat> to eliminate attention-sink shrinkage bias
        float proj_part = 0.0f;
        for (int b = tid; b < blocks32; b += 128) {
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u;
            int base = b * 32;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                float y = s_buf[base + i];
                uint32_t q = tq3_quant3(y * sqrt_d, hd);
                proj_part = fmaf(y, tq3_beta3_centroid(hd, q, inv_sqrt_d), proj_part);
                b0 |= ((q & 1u) << i);
                b1 |= (((q >> 1u) & 1u) << i);
                b2 |= (((q >> 2u) & 1u) << i);
            }
            k_dst[1 + b * 3 + 0] = b0;
            k_dst[1 + b * 3 + 1] = b1;
            k_dst[1 + b * 3 + 2] = b2;
        }
        proj_part = tq3_subwarp_sum(proj_part);
        if (lane == 0) s_red[sg] = proj_part;
        __syncthreads();
        if (tid == 0) {
            float proj = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            float k_norm_unbiased = (proj > 0.5f) ? (k_norm / proj) : k_norm;
            k_dst[0] = tq3_pack_half2(k_norm_unbiased, 0.0f);
        }
        __syncthreads();
    }

    // --- B. Encode V: 3-bit Beta Lloyd-Max bit-plane packed in rotated domain ---
    {
        float sum_sq = 0.0f;
        for (int d = tid; d < hd; d += 128) {
            float raw = v_in[d];
            float val = isfinite(raw) ? raw : 0.0f;
            s_buf[d] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = tq3_subwarp_sum(sum_sq);
        if (lane == 0) s_red[sg] = sum_sq;
        __syncthreads();
        float v_norm = sqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        float inv_v_norm = (v_norm > 1e-12f) ? (1.0f / v_norm) : 0.0f;

        if (tid == 0) {
            v_dst[0] = tq3_pack_half2(v_norm, 0.0f);
        }

        for (int d = tid; d < hd; d += 128) {
            s_buf[d] = (s_buf[d] * inv_v_norm) * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
        }
        __syncthreads();
        tq3_fwht_normalized(s_buf, hd, tid);

        for (int b = tid; b < blocks32; b += 128) {
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u;
            int base = b * 32;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                uint32_t q = tq3_quant3(s_buf[base + i] * sqrt_d, hd);
                b0 |= ((q & 1u) << i);
                b1 |= (((q >> 1u) & 1u) << i);
                b2 |= (((q >> 2u) & 1u) << i);
            }
            v_dst[1 + b * 3 + 0] = b0;
            v_dst[1 + b * 3 + 1] = b1;
            v_dst[1 + b * 3 + 2] = b2;
        }
    }
}

// =========================================================================
// 1. Contiguous & Paged TurboQuant 3-Bit KV Cache Store Kernels
//    Block = 128 threads; Grid = (n_heads_kv) or (n_heads_kv, batch_size)
// =========================================================================
extern "C" {
__device__ __forceinline__ void kv_cache_store_tq3_impl(
    uint32_t* __restrict__ k_cache,
    uint32_t* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    int h = (int)blockIdx.x;
    if (h >= n_heads_kv || pos < 0 || pos >= max_seq_len) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512) return;

    __shared__ float s_buf[512];
    __shared__ float s_red[4];

    int slot_words = 1 + 3 * (head_dim >> 5);
    size_t dst_off = (((size_t)h * max_seq_len) + (size_t)pos) * (size_t)slot_words;
    size_t src_off = (size_t)h * (size_t)head_dim;

    tq3_pack_kv_block(k + src_off, v + src_off, k_cache + dst_off, v_cache + dst_off, head_dim, s_buf, s_red);
}

__global__ void kv_cache_store_tq3_kernel(
    uint32_t* __restrict__ k_cache,
    uint32_t* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos
) {
    kv_cache_store_tq3_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, pos);
}

__global__ void kv_cache_store_tq3_dpos(
    uint32_t* __restrict__ k_cache,
    uint32_t* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos
) {
    kv_cache_store_tq3_impl(k_cache, v_cache, k, v, n_heads_kv, head_dim, max_seq_len, *d_pos);
}

__global__ void kv_cache_store_batch_tq3_kernel(
    uint32_t* __restrict__ k_cache,
    uint32_t* __restrict__ v_cache,
    const float* __restrict__ k_batch,
    const float* __restrict__ v_batch,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int start_pos,
    int batch_size
) {
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    if (h >= n_heads_kv || t >= batch_size) return;
    int pos = start_pos + t;
    if (pos < 0 || pos >= max_seq_len) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512) return;

    __shared__ float s_buf[512];
    __shared__ float s_red[4];

    int slot_words = 1 + 3 * (head_dim >> 5);
    size_t dst_off = (((size_t)h * max_seq_len) + (size_t)pos) * (size_t)slot_words;
    size_t src_off = ((size_t)t * n_heads_kv + h) * (size_t)head_dim;

    tq3_pack_kv_block(k_batch + src_off, v_batch + src_off, k_cache + dst_off, v_cache + dst_off, head_dim, s_buf, s_red);
}

__device__ __forceinline__ void paged_kv_cache_store_tq3_impl(
    const float* __restrict__ k,
    const float* __restrict__ v,
    uint32_t* __restrict__ k_pool,
    uint32_t* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int block_size
) {
    int h = (int)blockIdx.x;
    if (h >= n_heads_kv || pos < 0 || block_size <= 0) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512) return;

    int logical_block = pos / block_size;
    int offset_in_block = pos % block_size;
    int phys_block = block_table[logical_block];
    if (phys_block < 0) return;

    __shared__ float s_buf[512];
    __shared__ float s_red[4];

    int slot_words = 1 + 3 * (head_dim >> 5);
    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h) * block_size + offset_in_block;
    size_t dst_off = head_slot * (size_t)slot_words;
    size_t src_off = (size_t)h * (size_t)head_dim;

    tq3_pack_kv_block(k + src_off, v + src_off, k_pool + dst_off, v_pool + dst_off, head_dim, s_buf, s_red);
}

__global__ void paged_kv_cache_store_tq3_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    uint32_t* __restrict__ k_pool,
    uint32_t* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int block_size
) {
    paged_kv_cache_store_tq3_impl(k, v, k_pool, v_pool, block_table, pos, layer, num_layers, n_heads_kv, head_dim, block_size);
}

__global__ void paged_kv_cache_store_tq3_dpos(
    const float* __restrict__ k,
    const float* __restrict__ v,
    uint32_t* __restrict__ k_pool,
    uint32_t* __restrict__ v_pool,
    const int* __restrict__ block_table,
    const int* __restrict__ d_pos,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int block_size
) {
    paged_kv_cache_store_tq3_impl(k, v, k_pool, v_pool, block_table, *d_pos, layer, num_layers, n_heads_kv, head_dim, block_size);
}

__global__ void paged_kv_cache_store_batch_tq3_kernel(
    const float* __restrict__ k_batch,
    const float* __restrict__ v_batch,
    uint32_t* __restrict__ k_pool,
    uint32_t* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int start_pos,
    int batch_size,
    int layer,
    int num_layers,
    int n_heads_kv,
    int head_dim,
    int block_size
) {
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    if (h >= n_heads_kv || t >= batch_size || block_size <= 0) return;
    int pos = start_pos + t;
    if (pos < 0) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512) return;

    int logical_block = pos / block_size;
    int offset_in_block = pos % block_size;
    int phys_block = block_table[logical_block];
    if (phys_block < 0) return;

    __shared__ float s_buf[512];
    __shared__ float s_red[4];

    int slot_words = 1 + 3 * (head_dim >> 5);
    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h) * block_size + offset_in_block;
    size_t dst_off = head_slot * (size_t)slot_words;
    size_t src_off = ((size_t)t * n_heads_kv + h) * (size_t)head_dim;

    tq3_pack_kv_block(k_batch + src_off, v_batch + src_off, k_pool + dst_off, v_pool + dst_off, head_dim, s_buf, s_red);
}

} // extern "C"

// =========================================================================
// 2. Shared TQ3 Single-Step 3-Bit K Score + 3-Bit V Online Softmax Helper
// =========================================================================
template <int BLOCKS32>
__device__ __forceinline__ void tq3_accum_slot(
    const uint32_t* __restrict__ kp,
    const uint32_t* __restrict__ vp,
    const float* s_qrot,
    int lane,
    float v0, float v1, float v2, float v3,
    float& m_val,
    float& l_val,
    float (&acc)[BLOCKS32]
) {
    float k_norm = tq3_unpack_half2(kp[0]).x;

    float dp = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS32; ++b) {
        int d = (b << 5) + lane;
        uint32_t kb0 = kp[1 + b * 3 + 0];
        uint32_t kb1 = kp[1 + b * 3 + 1];
        uint32_t kb2 = kp[1 + b * 3 + 2];
        float k_val = tq3_decode3_branchless(kb0, kb1, kb2, (uint32_t)lane, v0, v1, v2, v3);
        dp = fmaf(s_qrot[d], k_val, dp);
    }

    float score = k_norm * tq3_subwarp_sum(dp);

    float m_new = fmaxf(m_val, score);
    float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
    float w = expf(score - m_new);
    l_val = l_val * alpha + w;
    m_val = m_new;

    float v_norm = tq3_unpack_half2(vp[0]).x;
    float wv = w * v_norm;
    #pragma unroll
    for (int b = 0; b < BLOCKS32; ++b) {
        uint32_t b0 = vp[1 + b * 3 + 0];
        uint32_t b1 = vp[1 + b * 3 + 1];
        uint32_t b2 = vp[1 + b * 3 + 2];
        float v_val = tq3_decode3_branchless(b0, b1, b2, (uint32_t)lane, v0, v1, v2, v3);
        acc[b] = fmaf(v_val, wv, acc[b] * alpha);
    }
}

// Register-cached Q variant for BLOCKS32 in {2, 4} (hd in {64, 128}): zero shared-memory reads inside KV loop!
template <int BLOCKS32>
__device__ __forceinline__ void tq3_accum_slot_reg(
    const uint32_t* __restrict__ kp,
    const uint32_t* __restrict__ vp,
    const float (&qrot_reg)[BLOCKS32],
    int lane,
    float v0, float v1, float v2, float v3,
    float& m_val,
    float& l_val,
    float (&acc)[BLOCKS32]
) {
    float k_norm = tq3_unpack_half2(kp[0]).x;

    float dp = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS32; ++b) {
        uint32_t kb0 = kp[1 + b * 3 + 0];
        uint32_t kb1 = kp[1 + b * 3 + 1];
        uint32_t kb2 = kp[1 + b * 3 + 2];
        float k_val = tq3_decode3_branchless(kb0, kb1, kb2, (uint32_t)lane, v0, v1, v2, v3);
        dp = fmaf(qrot_reg[b], k_val, dp);
    }

    float score = k_norm * tq3_subwarp_sum(dp);

    float m_new = fmaxf(m_val, score);
    float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
    float w = expf(score - m_new);
    l_val = l_val * alpha + w;
    m_val = m_new;

    float v_norm = tq3_unpack_half2(vp[0]).x;
    float wv = w * v_norm;
    #pragma unroll
    for (int b = 0; b < BLOCKS32; ++b) {
        uint32_t b0 = vp[1 + b * 3 + 0];
        uint32_t b1 = vp[1 + b * 3 + 1];
        uint32_t b2 = vp[1 + b * 3 + 2];
        float v_val = tq3_decode3_branchless(b0, b1, b2, (uint32_t)lane, v0, v1, v2, v3);
        acc[b] = fmaf(v_val, wv, acc[b] * alpha);
    }
}

// =========================================================================
// 3. Contiguous TurboQuant 3-Bit GQA Attention (Single-Token, dpos, Batched)
//    Block = 128 threads (4 subwarps); Grid = (n_heads_q) or (n_heads_q, batch_size)
// =========================================================================
extern "C" {
__device__ __forceinline__ void attention_gqa_tq3_impl(
    const float* __restrict__ q_head,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    float* __restrict__ out_head,
    const float* __restrict__ attn_sinks,
    int h,
    int h_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    int sliding_window,
    float attn_scale
) {
    if (pos < 0 || pos >= max_seq_len) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512) return;

    __shared__ float s_qrot[512];
    __shared__ float s_acc[4 * 512];
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int tid = (int)threadIdx.x;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int blocks32 = head_dim >> 5;
    const int slot_words = 1 + 3 * blocks32;
    const int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    // Pre-rotate Q ONCE: s_qrot = Pi(q * attn_scale)
    for (int d = tid; d < head_dim; d += 128) {
        s_qrot[d] = (q_head[d] * attn_scale) * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
    }
    __syncthreads();
    tq3_fwht_normalized(s_qrot, head_dim, tid);

    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const float v0 = tq3_beta3_centroid(head_dim, 4u, inv_sqrt_d);
    const float v1 = tq3_beta3_centroid(head_dim, 5u, inv_sqrt_d);
    const float v2 = tq3_beta3_centroid(head_dim, 6u, inv_sqrt_d);
    const float v3 = tq3_beta3_centroid(head_dim, 7u, inv_sqrt_d);

    float m_val = -1e30f;
    float l_val = 0.0f;
    const size_t head_base = (size_t)h_kv * (size_t)max_seq_len * (size_t)slot_words;

    if (blocks32 == 16) {
        float acc16[16];
        #pragma unroll
        for (int b = 0; b < 16; ++b) acc16[b] = 0.0f;
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = head_base + (size_t)t * (size_t)slot_words;
            tq3_accum_slot<16>(k_cache + off, v_cache + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc16);
        }
        #pragma unroll
        for (int b = 0; b < 16; ++b) s_acc[sg * 512 + (b << 5) + lane] = acc16[b];
    } else if (blocks32 == 8) {
        float acc8[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) acc8[b] = 0.0f;
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = head_base + (size_t)t * (size_t)slot_words;
            tq3_accum_slot<8>(k_cache + off, v_cache + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc8);
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) s_acc[sg * 512 + (b << 5) + lane] = acc8[b];
    } else if (blocks32 == 4) {
        float acc4[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) acc4[b] = 0.0f;
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = head_base + (size_t)t * (size_t)slot_words;
            tq3_accum_slot<4>(k_cache + off, v_cache + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc4);
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) s_acc[sg * 512 + (b << 5) + lane] = acc4[b];
    } else {
        float acc2[2] = { 0.0f, 0.0f };
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = head_base + (size_t)t * (size_t)slot_words;
            tq3_accum_slot<2>(k_cache + off, v_cache + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc2);
        }
        s_acc[sg * 512 + lane] = acc2[0];
        s_acc[sg * 512 + 32 + lane] = acc2[1];
    }

    if (lane == 0) {
        s_m[sg] = m_val;
        s_l[sg] = l_val;
    }
    __syncthreads();

    float g_max = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
    }
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
    float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3
              + ((attn_sinks != nullptr) ? expf(attn_sinks[h] - g_max) : 0.0f);
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    for (int d = tid; d < head_dim; d += 128) {
        float merged = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                     + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
        s_qrot[d] = merged * inv_l;
    }
    __syncthreads();
    tq3_fwht_normalized(s_qrot, head_dim, tid);
    for (int d = tid; d < head_dim; d += 128) {
        out_head[d] = s_qrot[d] * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
    }
}

__global__ void attention_gqa_tq3_kernel(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    float* __restrict__ attn_out,
    const float* __restrict__ attn_sinks,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    int sliding_window,
    float attn_scale
) {
    int h = (int)blockIdx.x;
    if (h >= n_heads_q) return;
    int h_kv = h / (n_heads_q / n_heads_kv);
    size_t q_off = (size_t)h * (size_t)head_dim;
    attention_gqa_tq3_impl(q + q_off, k_cache, v_cache, attn_out + q_off, attn_sinks, h, h_kv, head_dim, max_seq_len, pos, sliding_window, attn_scale);
}

__global__ void attention_gqa_tq3_dpos(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    float* __restrict__ attn_out,
    const float* __restrict__ attn_sinks,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos,
    int sliding_window,
    float attn_scale
) {
    int h = (int)blockIdx.x;
    if (h >= n_heads_q) return;
    int h_kv = h / (n_heads_q / n_heads_kv);
    size_t q_off = (size_t)h * (size_t)head_dim;
    attention_gqa_tq3_impl(q + q_off, k_cache, v_cache, attn_out + q_off, attn_sinks, h, h_kv, head_dim, max_seq_len, *d_pos, sliding_window, attn_scale);
}

__global__ void attention_gqa_batch_tq3_kernel(
    const float* __restrict__ q_batch,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    float* __restrict__ attn_out_batch,
    const float* __restrict__ attn_sinks,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int chunk_start_pos,
    int batch_size,
    int sliding_window,
    float attn_scale
) {
    int h = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (h >= n_heads_q || b >= batch_size) return;
    int pos = chunk_start_pos + b;
    int h_kv = h / (n_heads_q / n_heads_kv);
    size_t q_off = ((size_t)b * n_heads_q + h) * (size_t)head_dim;
    attention_gqa_tq3_impl(q_batch + q_off, k_cache, v_cache, attn_out_batch + q_off, attn_sinks, h, h_kv, head_dim, max_seq_len, pos, sliding_window, attn_scale);
}

// =========================================================================
// 4. Paged TurboQuant 3-Bit Batched Prefill Attention
//    Block = 128 threads; Grid = (n_heads_q, batch_size)
// =========================================================================
__global__ void paged_attention_gqa_batch_tq3_kernel(
    const float* __restrict__ q_batch,
    const uint32_t* __restrict__ k_pool,
    const uint32_t* __restrict__ v_pool,
    float* __restrict__ attn_out_batch,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    int start_pos,
    int batch_size,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    float attn_scale
) {
    int h = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (h >= n_heads_q || b >= batch_size || block_size <= 0) return;
    int pos = start_pos + b;
    if (pos < 0) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512) return;

    __shared__ float s_qrot[512];
    __shared__ float s_acc[4 * 512];
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int tid = (int)threadIdx.x;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int h_kv = h / (n_heads_q / n_heads_kv);
    const int blocks32 = head_dim >> 5;
    const int slot_words = 1 + 3 * blocks32;
    const int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const size_t q_off = ((size_t)b * n_heads_q + h) * (size_t)head_dim;

    for (int d = tid; d < head_dim; d += 128) {
        s_qrot[d] = (q_batch[q_off + d] * attn_scale) * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
    }
    __syncthreads();
    tq3_fwht_normalized(s_qrot, head_dim, tid);

    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const float v0 = tq3_beta3_centroid(head_dim, 4u, inv_sqrt_d);
    const float v1 = tq3_beta3_centroid(head_dim, 5u, inv_sqrt_d);
    const float v2 = tq3_beta3_centroid(head_dim, 6u, inv_sqrt_d);
    const float v3 = tq3_beta3_centroid(head_dim, 7u, inv_sqrt_d);

    float m_val = -1e30f;
    float l_val = 0.0f;

    auto get_slot_off = [&](int t) -> size_t {
        int phys_block = block_table[t / block_size];
        if (phys_block < 0) return (size_t)-1;
        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + (t % block_size);
        return head_slot * (size_t)slot_words;
    };

    if (blocks32 == 16) {
        float acc16[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc16[i] = 0.0f;
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = get_slot_off(t);
            if (off != (size_t)-1)
                tq3_accum_slot<16>(k_pool + off, v_pool + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc16);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_acc[sg * 512 + (i << 5) + lane] = acc16[i];
    } else if (blocks32 == 8) {
        float acc8[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc8[i] = 0.0f;
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = get_slot_off(t);
            if (off != (size_t)-1)
                tq3_accum_slot<8>(k_pool + off, v_pool + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc8);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_acc[sg * 512 + (i << 5) + lane] = acc8[i];
    } else if (blocks32 == 4) {
        float acc4[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc4[i] = 0.0f;
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = get_slot_off(t);
            if (off != (size_t)-1)
                tq3_accum_slot<4>(k_pool + off, v_pool + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc4);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_acc[sg * 512 + (i << 5) + lane] = acc4[i];
    } else {
        float acc2[2] = { 0.0f, 0.0f };
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = get_slot_off(t);
            if (off != (size_t)-1)
                tq3_accum_slot<2>(k_pool + off, v_pool + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc2);
        }
        s_acc[sg * 512 + lane] = acc2[0];
        s_acc[sg * 512 + 32 + lane] = acc2[1];
    }

    if (lane == 0) {
        s_m[sg] = m_val;
        s_l[sg] = l_val;
    }
    __syncthreads();

    float g_max = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
    }
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
    float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3
              + ((attn_sinks != nullptr) ? expf(attn_sinks[h] - g_max) : 0.0f);
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    for (int d = tid; d < head_dim; d += 128) {
        float merged = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                     + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
        s_qrot[d] = merged * inv_l;
    }
    __syncthreads();
    tq3_fwht_normalized(s_qrot, head_dim, tid);
    for (int d = tid; d < head_dim; d += 128) {
        attn_out_batch[q_off + d] = s_qrot[d] * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
    }
}

// =========================================================================
// 4b. Fast Single-CTA Paged TurboQuant 3-Bit Decode (Zero-Barrier Register FWHT for hd=64/128)
//     Block = 128 threads (4 subwarps); Grid = (n_heads_q, 1, 1).
//     Ideal for SWA layers and short/medium contexts (effective span <= 512): 1 __syncthreads() total!
// =========================================================================
__device__ __forceinline__ void paged_attention_tq3_single_impl(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_pool,
    const uint32_t* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    int pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    float attn_scale
) {
    int h = (int)blockIdx.x;
    if (h >= n_heads_q || pos < 0 || block_size <= 0) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512) return;

    const int tid = (int)threadIdx.x;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int h_kv = h / (n_heads_q / n_heads_kv);
    const int blocks32 = head_dim >> 5;
    const int slot_words = 1 + 3 * blocks32;
    const int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const size_t q_off = (size_t)h * (size_t)head_dim;

    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const float v0 = tq3_beta3_centroid(head_dim, 4u, inv_sqrt_d);
    const float v1 = tq3_beta3_centroid(head_dim, 5u, inv_sqrt_d);
    const float v2 = tq3_beta3_centroid(head_dim, 6u, inv_sqrt_d);
    const float v3 = tq3_beta3_centroid(head_dim, 7u, inv_sqrt_d);

    auto get_slot_off = [&](int t) -> size_t {
        int phys_block = block_table[t / block_size];
        if (phys_block < 0) return (size_t)-1;
        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + (t % block_size);
        return head_slot * (size_t)slot_words;
    };

    __shared__ float s_m[4];
    __shared__ float s_l[4];

    if (blocks32 == 2) {
        // Zero-barrier warp-register path for head_dim == 64 (only 1 __syncthreads() in entire kernel!)
        __shared__ float s_acc64[4 * 64];
        float qrot[2];
        qrot[0] = (q[q_off + lane] * attn_scale) * tq3_rademacher((uint32_t)lane, TQ3_SEED_PI);
        qrot[1] = (q[q_off + lane + 32] * attn_scale) * tq3_rademacher((uint32_t)(lane + 32), TQ3_SEED_PI);
        tq3_fwht64_reg(qrot[0], qrot[1], lane);

        float m_val = -1e30f;
        float l_val = 0.0f;
        float acc2[2] = { 0.0f, 0.0f };
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = get_slot_off(t);
            if (off != (size_t)-1)
                tq3_accum_slot_reg<2>(k_pool + off, v_pool + off, qrot, lane, v0, v1, v2, v3, m_val, l_val, acc2);
        }
        s_acc64[sg * 64 + lane] = acc2[0];
        s_acc64[sg * 64 + 32 + lane] = acc2[1];
        if (lane == 0) {
            s_m[sg] = m_val;
            s_l[sg] = l_val;
        }
        __syncthreads();

        if (sg == 0) {
            float g_max = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
            }
            float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
            float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
            float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
            float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
            float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3
                      + ((attn_sinks != nullptr) ? expf(attn_sinks[h] - g_max) : 0.0f);
            float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

            float o0 = (s_acc64[0 * 64 + lane] * w0 + s_acc64[1 * 64 + lane] * w1
                      + s_acc64[2 * 64 + lane] * w2 + s_acc64[3 * 64 + lane] * w3) * inv_l;
            float o1 = (s_acc64[0 * 64 + 32 + lane] * w0 + s_acc64[1 * 64 + 32 + lane] * w1
                      + s_acc64[2 * 64 + 32 + lane] * w2 + s_acc64[3 * 64 + 32 + lane] * w3) * inv_l;
            tq3_fwht64_reg(o0, o1, lane);
            attn_out[q_off + lane] = o0 * tq3_rademacher((uint32_t)lane, TQ3_SEED_PI);
            attn_out[q_off + 32 + lane] = o1 * tq3_rademacher((uint32_t)(lane + 32), TQ3_SEED_PI);
        }
        return;
    }

    if (blocks32 == 4) {
        // Zero-barrier warp-register path for head_dim == 128 (only 1 __syncthreads() in entire kernel!)
        __shared__ float s_acc128[4 * 128];
        float qrot[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int d = (b << 5) + lane;
            qrot[b] = (q[q_off + d] * attn_scale) * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
        }
        tq3_fwht128_reg(qrot[0], qrot[1], qrot[2], qrot[3], lane);

        float m_val = -1e30f;
        float l_val = 0.0f;
        float acc4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = get_slot_off(t);
            if (off != (size_t)-1)
                tq3_accum_slot_reg<4>(k_pool + off, v_pool + off, qrot, lane, v0, v1, v2, v3, m_val, l_val, acc4);
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) s_acc128[sg * 128 + (b << 5) + lane] = acc4[b];
        if (lane == 0) {
            s_m[sg] = m_val;
            s_l[sg] = l_val;
        }
        __syncthreads();

        if (sg == 0) {
            float g_max = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
            }
            float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
            float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
            float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
            float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
            float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3
                      + ((attn_sinks != nullptr) ? expf(attn_sinks[h] - g_max) : 0.0f);
            float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

            float o[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int d = (b << 5) + lane;
                o[b] = (s_acc128[0 * 128 + d] * w0 + s_acc128[1 * 128 + d] * w1
                      + s_acc128[2 * 128 + d] * w2 + s_acc128[3 * 128 + d] * w3) * inv_l;
            }
            tq3_fwht128_reg(o[0], o[1], o[2], o[3], lane);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int d = (b << 5) + lane;
                attn_out[q_off + d] = o[b] * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
            }
        }
        return;
    }

    // Shared-memory path for head_dim == 256 / 512
    __shared__ float s_qrot[512];
    __shared__ float s_acc[4 * 512];

    for (int d = tid; d < head_dim; d += 128) {
        s_qrot[d] = (q[q_off + d] * attn_scale) * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
    }
    __syncthreads();
    tq3_fwht_normalized(s_qrot, head_dim, tid);

    float m_val = -1e30f;
    float l_val = 0.0f;

    if (blocks32 == 16) {
        float acc16[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc16[i] = 0.0f;
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = get_slot_off(t);
            if (off != (size_t)-1)
                tq3_accum_slot<16>(k_pool + off, v_pool + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc16);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_acc[sg * 512 + (i << 5) + lane] = acc16[i];
    } else {
        float acc8[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc8[i] = 0.0f;
        for (int t = t_start + sg; t <= pos; t += 4) {
            size_t off = get_slot_off(t);
            if (off != (size_t)-1)
                tq3_accum_slot<8>(k_pool + off, v_pool + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc8);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_acc[sg * 512 + (i << 5) + lane] = acc8[i];
    }

    if (lane == 0) {
        s_m[sg] = m_val;
        s_l[sg] = l_val;
    }
    __syncthreads();

    float g_max = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
    }
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
    float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3
              + ((attn_sinks != nullptr) ? expf(attn_sinks[h] - g_max) : 0.0f);
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    for (int d = tid; d < head_dim; d += 128) {
        float merged = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                     + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
        s_qrot[d] = merged * inv_l;
    }
    __syncthreads();
    tq3_fwht_normalized(s_qrot, head_dim, tid);
    for (int d = tid; d < head_dim; d += 128) {
        attn_out[q_off + d] = s_qrot[d] * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
    }
}

__global__ void paged_attention_tq3_single_kernel(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_pool,
    const uint32_t* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    int pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    float attn_scale
) {
    paged_attention_tq3_single_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, block_size, attn_scale);
}

__global__ void paged_attention_tq3_single_dpos(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_pool,
    const uint32_t* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    const int* __restrict__ d_pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    float attn_scale
) {
    paged_attention_tq3_single_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, *d_pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, block_size, attn_scale);
}

// =========================================================================
// 5. LeanAttention Stream-K Split-Sequence Paged Decode (TurboQuant3 KV)
//    Persistent CTA Grid = (num_ctas, 1, 1), Block = 128 (4 subwarps)
//    64-bit tile mapping prevents 32-bit overflow at long context / large GQA.
// =========================================================================
__device__ __forceinline__ void paged_attention_tq3_streamk_impl(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_pool,
    const uint32_t* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    unsigned int* __restrict__ task_counts,
    int pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    if (pos < 0 || block_size <= 0 || n_heads_q <= 0 || n_heads_kv <= 0) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512) return;

    const uint32_t cid = (uint32_t)blockIdx.x;
    const uint32_t req_ctas = (uint32_t)(num_ctas > 0 ? num_ctas : 1);
    if (cid >= req_ctas) return;

    const int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const uint32_t span = (uint32_t)(pos - t_start + 1);
    const uint32_t tile_sz = (uint32_t)(kv_tile >= 32 ? kv_tile : 32);
    const uint32_t tiles_per_head = (span + tile_sz - 1u) / tile_sz;
    const uint64_t total_tiles = (uint64_t)(uint32_t)n_heads_q * (uint64_t)tiles_per_head;
    const uint32_t eff_ctas = (total_tiles < (uint64_t)req_ctas) ? (uint32_t)total_tiles : req_ctas;
    if (cid >= eff_ctas) return;

    const uint64_t t0_64 = ((uint64_t)cid * total_tiles) / (uint64_t)eff_ctas;
    const uint64_t t1_64 = ((uint64_t)(cid + 1u) * total_tiles) / (uint64_t)eff_ctas;
    if (t0_64 >= t1_64) return;

    __shared__ float s_qrot[512];
    __shared__ float s_acc[4 * 512];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ uint32_t s_slot;

    const int tid = (int)threadIdx.x;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int blocks32 = head_dim >> 5;
    const int slot_words = 1 + 3 * blocks32;
    const int group_size = n_heads_q / n_heads_kv;

    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const float v0 = tq3_beta3_centroid(head_dim, 4u, inv_sqrt_d);
    const float v1 = tq3_beta3_centroid(head_dim, 5u, inv_sqrt_d);
    const float v2 = tq3_beta3_centroid(head_dim, 6u, inv_sqrt_d);
    const float v3 = tq3_beta3_centroid(head_dim, 7u, inv_sqrt_d);

    uint64_t cur_tile = t0_64;
    while (cur_tile < t1_64) {
        const uint32_t h = (uint32_t)(cur_tile / (uint64_t)tiles_per_head);
        const uint32_t local_lo = (uint32_t)(cur_tile - (uint64_t)h * (uint64_t)tiles_per_head);
        const uint64_t head_end = (uint64_t)(h + 1u) * (uint64_t)tiles_per_head;
        const uint64_t run_end = (t1_64 < head_end) ? t1_64 : head_end;
        const uint32_t local_hi = (uint32_t)(run_end - (uint64_t)h * (uint64_t)tiles_per_head);
        const bool full_task = (local_lo == 0u && local_hi == tiles_per_head);

        const int h_kv = (int)h / group_size;
        const int p_lo = t_start + (int)(local_lo * tile_sz);
        const int p_hi_excl = (local_hi == tiles_per_head)
            ? (pos + 1)
            : min(pos + 1, t_start + (int)(local_hi * tile_sz));

        const size_t q_off = (size_t)h * (size_t)head_dim;

        float m_val = -1e30f;
        float l_val = 0.0f;

        auto get_slot_off = [&](int t) -> size_t {
            int phys_block = block_table[t / block_size];
            if (phys_block < 0) return (size_t)-1;
            size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + (t % block_size);
            return head_slot * (size_t)slot_words;
        };

        if (blocks32 == 2) {
            float qrot[2];
            qrot[0] = (q[q_off + lane] * attn_scale) * tq3_rademacher((uint32_t)lane, TQ3_SEED_PI);
            qrot[1] = (q[q_off + lane + 32] * attn_scale) * tq3_rademacher((uint32_t)(lane + 32), TQ3_SEED_PI);
            tq3_fwht64_reg(qrot[0], qrot[1], lane);

            float acc2[2] = { 0.0f, 0.0f };
            for (int t = p_lo + sg; t < p_hi_excl; t += 4) {
                size_t off = get_slot_off(t);
                if (off != (size_t)-1)
                    tq3_accum_slot_reg<2>(k_pool + off, v_pool + off, qrot, lane, v0, v1, v2, v3, m_val, l_val, acc2);
            }
            s_acc[sg * 512 + lane] = acc2[0];
            s_acc[sg * 512 + 32 + lane] = acc2[1];
        } else if (blocks32 == 4) {
            float qrot[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = (i << 5) + lane;
                qrot[i] = (q[q_off + d] * attn_scale) * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
            }
            tq3_fwht128_reg(qrot[0], qrot[1], qrot[2], qrot[3], lane);

            float acc4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int t = p_lo + sg; t < p_hi_excl; t += 4) {
                size_t off = get_slot_off(t);
                if (off != (size_t)-1)
                    tq3_accum_slot_reg<4>(k_pool + off, v_pool + off, qrot, lane, v0, v1, v2, v3, m_val, l_val, acc4);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_acc[sg * 512 + (i << 5) + lane] = acc4[i];
        } else {
            for (int d = tid; d < head_dim; d += 128) {
                s_qrot[d] = (q[q_off + d] * attn_scale) * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
            }
            __syncthreads();
            tq3_fwht_normalized(s_qrot, head_dim, tid);

            if (blocks32 == 16) {
                float acc16[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc16[i] = 0.0f;
                for (int t = p_lo + sg; t < p_hi_excl; t += 4) {
                    size_t off = get_slot_off(t);
                    if (off != (size_t)-1)
                        tq3_accum_slot<16>(k_pool + off, v_pool + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc16);
                }
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_acc[sg * 512 + (i << 5) + lane] = acc16[i];
            } else {
                float acc8[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc8[i] = 0.0f;
                for (int t = p_lo + sg; t < p_hi_excl; t += 4) {
                    size_t off = get_slot_off(t);
                    if (off != (size_t)-1)
                        tq3_accum_slot<8>(k_pool + off, v_pool + off, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc8);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_acc[sg * 512 + (i << 5) + lane] = acc8[i];
            }
        }

        if (lane == 0) {
            s_m[sg] = m_val;
            s_l[sg] = l_val;
        }
        __syncthreads();

        float g_max = (full_task && attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
        }
        float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
        float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;

        if (full_task) {
            if (attn_sinks != nullptr) g_l += expf(attn_sinks[h] - g_max);
            float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            if (blocks32 == 2) {
                if (sg == 0) {
                    float o0 = (s_acc[0 * 512 + lane] * w0 + s_acc[1 * 512 + lane] * w1
                              + s_acc[2 * 512 + lane] * w2 + s_acc[3 * 512 + lane] * w3) * inv_l;
                    float o1 = (s_acc[0 * 512 + 32 + lane] * w0 + s_acc[1 * 512 + 32 + lane] * w1
                              + s_acc[2 * 512 + 32 + lane] * w2 + s_acc[3 * 512 + 32 + lane] * w3) * inv_l;
                    tq3_fwht64_reg(o0, o1, lane);
                    attn_out[q_off + lane] = o0 * tq3_rademacher((uint32_t)lane, TQ3_SEED_PI);
                    attn_out[q_off + 32 + lane] = o1 * tq3_rademacher((uint32_t)(lane + 32), TQ3_SEED_PI);
                }
            } else if (blocks32 == 4) {
                if (sg == 0) {
                    float o[4];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        int d = (b << 5) + lane;
                        o[b] = (s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                              + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3) * inv_l;
                    }
                    tq3_fwht128_reg(o[0], o[1], o[2], o[3], lane);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        int d = (b << 5) + lane;
                        attn_out[q_off + d] = o[b] * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
                    }
                }
            } else {
                for (int d = tid; d < head_dim; d += 128) {
                    float merged = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                                 + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
                    s_qrot[d] = merged * inv_l;
                }
                __syncthreads();
                tq3_fwht_normalized(s_qrot, head_dim, tid);
                for (int d = tid; d < head_dim; d += 128) {
                    attn_out[q_off + d] = s_qrot[d] * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
                }
            }
        } else {
            if (tid == 0) {
                s_slot = atomicAdd(&task_counts[h], 1u);
                if (s_slot < (uint32_t)max_splits) {
                    size_t p_idx = (size_t)h * (size_t)max_splits + s_slot;
                    partial_m[p_idx] = g_max;
                    partial_l[p_idx] = g_l;
                }
            }
            __syncthreads();
            if (s_slot < (uint32_t)max_splits) {
                float* dst_p = partial_o + ((size_t)h * (size_t)max_splits + s_slot) * (size_t)head_dim;
                for (int d = tid; d < head_dim; d += 128) {
                    dst_p[d] = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                             + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
                }
            }
        }
        __syncthreads();
        cur_tile = run_end;
    }
}

__global__ void paged_attention_tq3_streamk_kernel(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_pool,
    const uint32_t* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    unsigned int* __restrict__ task_counts,
    int pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    paged_attention_tq3_streamk_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, partial_m, partial_l, partial_o, task_counts, pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, block_size, num_ctas, kv_tile, max_splits, attn_scale);
}

__global__ void paged_attention_tq3_streamk_dpos(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_pool,
    const uint32_t* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    unsigned int* __restrict__ task_counts,
    const int* __restrict__ d_pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    paged_attention_tq3_streamk_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, partial_m, partial_l, partial_o, task_counts, *d_pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, block_size, num_ctas, kv_tile, max_splits, attn_scale);
}

// =========================================================================
// 6. LeanAttention Stream-K Split-Sequence Paged Decode (FP16 KV)
//    Supports head_dim <= 512 (64/128/256/512), attention sinks, SWA, GQA.
// =========================================================================
__device__ __forceinline__ void paged_attention_lean_streamk_f16_impl(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    unsigned int* __restrict__ task_counts,
    int pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    if (pos < 0 || block_size <= 0 || n_heads_q <= 0 || n_heads_kv <= 0 || head_dim <= 0 || head_dim > 512) return;

    const uint32_t cid = (uint32_t)blockIdx.x;
    const uint32_t req_ctas = (uint32_t)(num_ctas > 0 ? num_ctas : 1);
    if (cid >= req_ctas) return;

    const int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const uint32_t span = (uint32_t)(pos - t_start + 1);
    const uint32_t tile_sz = (uint32_t)(kv_tile >= 32 ? kv_tile : 32);
    const uint32_t tiles_per_head = (span + tile_sz - 1u) / tile_sz;
    const uint64_t total_tiles = (uint64_t)(uint32_t)n_heads_q * (uint64_t)tiles_per_head;
    const uint32_t eff_ctas = (total_tiles < (uint64_t)req_ctas) ? (uint32_t)total_tiles : req_ctas;
    if (cid >= eff_ctas) return;

    const uint64_t t0_64 = ((uint64_t)cid * total_tiles) / (uint64_t)eff_ctas;
    const uint64_t t1_64 = ((uint64_t)(cid + 1u) * total_tiles) / (uint64_t)eff_ctas;
    if (t0_64 >= t1_64) return;

    __shared__ float s_acc[4 * 512];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ uint32_t s_slot;

    const int tid = (int)threadIdx.x;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int group_size = n_heads_q / n_heads_kv;
    const int chunks = (head_dim + 31) >> 5;

    uint64_t cur_tile = t0_64;
    while (cur_tile < t1_64) {
        const uint32_t h = (uint32_t)(cur_tile / (uint64_t)tiles_per_head);
        const uint32_t local_lo = (uint32_t)(cur_tile - (uint64_t)h * (uint64_t)tiles_per_head);
        const uint64_t head_end = (uint64_t)(h + 1u) * (uint64_t)tiles_per_head;
        const uint64_t run_end = (t1_64 < head_end) ? t1_64 : head_end;
        const uint32_t local_hi = (uint32_t)(run_end - (uint64_t)h * (uint64_t)tiles_per_head);
        const bool full_task = (local_lo == 0u && local_hi == tiles_per_head);

        const int h_kv = (int)h / group_size;
        const int p_lo = t_start + (int)(local_lo * tile_sz);
        const int p_hi_excl = (local_hi == tiles_per_head)
            ? (pos + 1)
            : min(pos + 1, t_start + (int)(local_hi * tile_sz));

        const size_t q_off = (size_t)h * (size_t)head_dim;
        float m_val = -1e30f;
        float l_val = 0.0f;

        if (head_dim == 128) {
            int d0 = lane * 4;
            float4 qv = *((const float4*)(q + q_off + d0));
            float4 accv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int t = p_lo + sg; t < p_hi_excl; t += 4) {
                int phys_block = block_table[t / block_size];
                if (phys_block < 0) continue;
                size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + (t % block_size);
                size_t kv_base = head_slot * 128 + d0;
                uint2 ku = *((const uint2*)(k_pool + kv_base));
                uint2 vu = *((const uint2*)(v_pool + kv_base));
                __half2 kh0, kh1, vh0, vh1;
                memcpy(&kh0, &ku.x, sizeof(uint32_t));
                memcpy(&kh1, &ku.y, sizeof(uint32_t));
                memcpy(&vh0, &vu.x, sizeof(uint32_t));
                memcpy(&vh1, &vu.y, sizeof(uint32_t));
                float2 kf0 = __half22float2(kh0);
                float2 kf1 = __half22float2(kh1);
                float2 vf0 = __half22float2(vh0);
                float2 vf1 = __half22float2(vh1);

                float dot_part = fmaf(qv.x, kf0.x, fmaf(qv.y, kf0.y, fmaf(qv.z, kf1.x, qv.w * kf1.y)));
                float score = tq3_subwarp_sum(dot_part) * attn_scale;
                float m_new = fmaxf(m_val, score);
                float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float w = expf(score - m_new);
                l_val = l_val * alpha + w;
                m_val = m_new;
                accv.x = fmaf(w, vf0.x, accv.x * alpha);
                accv.y = fmaf(w, vf0.y, accv.y * alpha);
                accv.z = fmaf(w, vf1.x, accv.z * alpha);
                accv.w = fmaf(w, vf1.y, accv.w * alpha);
            }
            s_acc[sg * 512 + d0 + 0] = accv.x;
            s_acc[sg * 512 + d0 + 1] = accv.y;
            s_acc[sg * 512 + d0 + 2] = accv.z;
            s_acc[sg * 512 + d0 + 3] = accv.w;
        } else {
            float q_reg[16];
            float acc[16];
            for (int c = 0; c < chunks; ++c) {
                int d = (c << 5) + lane;
                q_reg[c] = (d < head_dim) ? q[q_off + d] : 0.0f;
                acc[c] = 0.0f;
            }
            for (int t = p_lo + sg; t < p_hi_excl; t += 4) {
                int phys_block = block_table[t / block_size];
                if (phys_block < 0) continue;
                size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + (t % block_size);
                size_t kv_base = head_slot * (size_t)head_dim;
                float dot_part = 0.0f;
                for (int c = 0; c < chunks; ++c) {
                    int d = (c << 5) + lane;
                    if (d < head_dim) dot_part = fmaf(q_reg[c], __half2float(k_pool[kv_base + d]), dot_part);
                }
                float score = tq3_subwarp_sum(dot_part) * attn_scale;
                float m_new = fmaxf(m_val, score);
                float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float w = expf(score - m_new);
                l_val = l_val * alpha + w;
                m_val = m_new;
                for (int c = 0; c < chunks; ++c) {
                    int d = (c << 5) + lane;
                    float vv = (d < head_dim) ? __half2float(v_pool[kv_base + d]) : 0.0f;
                    acc[c] = fmaf(w, vv, acc[c] * alpha);
                }
            }
            for (int c = 0; c < chunks; ++c) {
                int d = (c << 5) + lane;
                if (d < head_dim) s_acc[sg * 512 + d] = acc[c];
            }
        }

        if (lane == 0) {
            s_m[sg] = m_val;
            s_l[sg] = l_val;
        }
        __syncthreads();

        float g_max = (full_task && attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
        }
        float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
        float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;

        if (full_task) {
            if (attn_sinks != nullptr) g_l += expf(attn_sinks[h] - g_max);
            float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            for (int d = tid; d < head_dim; d += 128) {
                float merged = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                             + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
                attn_out[q_off + d] = merged * inv_l;
            }
        } else {
            if (tid == 0) {
                s_slot = atomicAdd(&task_counts[h], 1u);
                if (s_slot < (uint32_t)max_splits) {
                    size_t p_idx = (size_t)h * (size_t)max_splits + s_slot;
                    partial_m[p_idx] = g_max;
                    partial_l[p_idx] = g_l;
                }
            }
            __syncthreads();
            if (s_slot < (uint32_t)max_splits) {
                float* dst_p = partial_o + ((size_t)h * (size_t)max_splits + s_slot) * (size_t)head_dim;
                for (int d = tid; d < head_dim; d += 128) {
                    dst_p[d] = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                             + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
                }
            }
        }
        __syncthreads();
        cur_tile = run_end;
    }
}

__global__ void paged_attention_lean_streamk_f16_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    unsigned int* __restrict__ task_counts,
    int pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    paged_attention_lean_streamk_f16_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, partial_m, partial_l, partial_o, task_counts, pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, block_size, num_ctas, kv_tile, max_splits, attn_scale);
}

__global__ void paged_attention_lean_streamk_f16_dpos(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    unsigned int* __restrict__ task_counts,
    const int* __restrict__ d_pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    paged_attention_lean_streamk_f16_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, partial_m, partial_l, partial_o, task_counts, *d_pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, block_size, num_ctas, kv_tile, max_splits, attn_scale);
}

// =========================================================================
// 7. LeanAttention Stream-K Split-Sequence Paged Decode (Q8_0 KV)
// =========================================================================
__device__ __forceinline__ void paged_attention_lean_streamk_q8_0_impl(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    unsigned int* __restrict__ task_counts,
    int pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    if (pos < 0 || block_size <= 0 || n_heads_q <= 0 || n_heads_kv <= 0 || head_dim <= 0 || head_dim > 512) return;

    const uint32_t cid = (uint32_t)blockIdx.x;
    const uint32_t req_ctas = (uint32_t)(num_ctas > 0 ? num_ctas : 1);
    if (cid >= req_ctas) return;

    const int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const uint32_t span = (uint32_t)(pos - t_start + 1);
    const uint32_t tile_sz = (uint32_t)(kv_tile >= 32 ? kv_tile : 32);
    const uint32_t tiles_per_head = (span + tile_sz - 1u) / tile_sz;
    const uint64_t total_tiles = (uint64_t)(uint32_t)n_heads_q * (uint64_t)tiles_per_head;
    const uint32_t eff_ctas = (total_tiles < (uint64_t)req_ctas) ? (uint32_t)total_tiles : req_ctas;
    if (cid >= eff_ctas) return;

    const uint64_t t0_64 = ((uint64_t)cid * total_tiles) / (uint64_t)eff_ctas;
    const uint64_t t1_64 = ((uint64_t)(cid + 1u) * total_tiles) / (uint64_t)eff_ctas;
    if (t0_64 >= t1_64) return;

    __shared__ float s_acc[4 * 512];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ uint32_t s_slot;

    const int tid = (int)threadIdx.x;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int group_size = n_heads_q / n_heads_kv;
    const int blocks_per_head = (head_dim + 31) >> 5;

    uint64_t cur_tile = t0_64;
    while (cur_tile < t1_64) {
        const uint32_t h = (uint32_t)(cur_tile / (uint64_t)tiles_per_head);
        const uint32_t local_lo = (uint32_t)(cur_tile - (uint64_t)h * (uint64_t)tiles_per_head);
        const uint64_t head_end = (uint64_t)(h + 1u) * (uint64_t)tiles_per_head;
        const uint64_t run_end = (t1_64 < head_end) ? t1_64 : head_end;
        const uint32_t local_hi = (uint32_t)(run_end - (uint64_t)h * (uint64_t)tiles_per_head);
        const bool full_task = (local_lo == 0u && local_hi == tiles_per_head);

        const int h_kv = (int)h / group_size;
        const int p_lo = t_start + (int)(local_lo * tile_sz);
        const int p_hi_excl = (local_hi == tiles_per_head)
            ? (pos + 1)
            : min(pos + 1, t_start + (int)(local_hi * tile_sz));

        const size_t q_off = (size_t)h * (size_t)head_dim;
        float q_reg[16];
        float acc[16];
        for (int b = 0; b < blocks_per_head; ++b) {
            int d = (b << 5) + lane;
            q_reg[b] = (d < head_dim) ? q[q_off + d] : 0.0f;
            acc[b] = 0.0f;
        }

        float m_val = -1e30f;
        float l_val = 0.0f;

        for (int t = p_lo + sg; t < p_hi_excl; t += 4) {
            int phys_block = block_table[t / block_size];
            if (phys_block < 0) continue;
            size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + (t % block_size);
            size_t blk_base = head_slot * (size_t)blocks_per_head;

            float dot_part = 0.0f;
            for (int b = 0; b < blocks_per_head; ++b) {
                int d = (b << 5) + lane;
                if (d < head_dim) {
                    const BlockQ8_0* kb = &k_pool[blk_base + b];
                    dot_part = fmaf(q_reg[b], __half2float(kb->d) * (float)kb->qs[lane], dot_part);
                }
            }
            float score = tq3_subwarp_sum(dot_part) * attn_scale;
            float m_new = fmaxf(m_val, score);
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float w = expf(score - m_new);
            l_val = l_val * alpha + w;
            m_val = m_new;

            for (int b = 0; b < blocks_per_head; ++b) {
                int d = (b << 5) + lane;
                if (d < head_dim) {
                    const BlockQ8_0* vb = &v_pool[blk_base + b];
                    acc[b] = fmaf(w, __half2float(vb->d) * (float)vb->qs[lane], acc[b] * alpha);
                }
            }
        }

        for (int b = 0; b < blocks_per_head; ++b) {
            int d = (b << 5) + lane;
            if (d < head_dim) s_acc[sg * 512 + d] = acc[b];
        }
        if (lane == 0) {
            s_m[sg] = m_val;
            s_l[sg] = l_val;
        }
        __syncthreads();

        float g_max = (full_task && attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
        }
        float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
        float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;

        if (full_task) {
            if (attn_sinks != nullptr) g_l += expf(attn_sinks[h] - g_max);
            float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            for (int d = tid; d < head_dim; d += 128) {
                float merged = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                             + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
                attn_out[q_off + d] = merged * inv_l;
            }
        } else {
            if (tid == 0) {
                s_slot = atomicAdd(&task_counts[h], 1u);
                if (s_slot < (uint32_t)max_splits) {
                    size_t p_idx = (size_t)h * (size_t)max_splits + s_slot;
                    partial_m[p_idx] = g_max;
                    partial_l[p_idx] = g_l;
                }
            }
            __syncthreads();
            if (s_slot < (uint32_t)max_splits) {
                float* dst_p = partial_o + ((size_t)h * (size_t)max_splits + s_slot) * (size_t)head_dim;
                for (int d = tid; d < head_dim; d += 128) {
                    dst_p[d] = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                             + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
                }
            }
        }
        __syncthreads();
        cur_tile = run_end;
    }
}

__global__ void paged_attention_lean_streamk_q8_0_kernel(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    unsigned int* __restrict__ task_counts,
    int pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    paged_attention_lean_streamk_q8_0_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, partial_m, partial_l, partial_o, task_counts, pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, block_size, num_ctas, kv_tile, max_splits, attn_scale);
}

__global__ void paged_attention_lean_streamk_q8_0_dpos(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    unsigned int* __restrict__ task_counts,
    const int* __restrict__ d_pos,
    int sliding_window,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int block_size,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    paged_attention_lean_streamk_q8_0_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, partial_m, partial_l, partial_o, task_counts, *d_pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, block_size, num_ctas, kv_tile, max_splits, attn_scale);
}

// =========================================================================
// 8. LeanAttention Stream-K Associative Online-Softmax Merge Kernel
//    Grid = (n_heads_q, 1, 1), Block = 128.
//    When apply_tq3_inv != 0, applies inverse Pi^T (FWHT + Rademacher) ONCE.
// =========================================================================
__global__ void paged_attention_lean_merge_kernel(
    float* __restrict__ attn_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const unsigned int* __restrict__ task_counts,
    const float* __restrict__ attn_sinks,
    int n_heads_q,
    int head_dim,
    int max_splits,
    int apply_tq3_inv
) {
    const int h = (int)blockIdx.x;
    if (h >= n_heads_q || head_dim <= 0 || head_dim > 512) return;

    const uint32_t raw_cnt = task_counts[h];
    if (raw_cnt == 0u) return; // full_task CTA already wrote final attn_out directly!
    const uint32_t count = (raw_cnt < (uint32_t)max_splits) ? raw_cnt : (uint32_t)max_splits;

    const int tid = (int)threadIdx.x;
    const size_t base_p = (size_t)h * (size_t)max_splits;

    float g_max = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    for (uint32_t s = 0u; s < count; ++s) {
        if (partial_l[base_p + s] > 0.0f) {
            g_max = fmaxf(g_max, partial_m[base_p + s]);
        }
    }

    float g_l = (attn_sinks != nullptr) ? expf(attn_sinks[h] - g_max) : 0.0f;
    for (uint32_t s = 0u; s < count; ++s) {
        float ls = partial_l[base_p + s];
        if (ls > 0.0f) {
            g_l += ls * expf(partial_m[base_p + s] - g_max);
        }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    if (apply_tq3_inv != 0 && head_dim == 64) {
        if (tid < 32) {
            float o0 = 0.0f, o1 = 0.0f;
            for (uint32_t s = 0u; s < count; ++s) {
                float ls = partial_l[base_p + s];
                if (ls > 0.0f) {
                    float w = expf(partial_m[base_p + s] - g_max);
                    size_t row_off = (base_p + s) * 64;
                    o0 = fmaf(w, partial_o[row_off + tid], o0);
                    o1 = fmaf(w, partial_o[row_off + 32 + tid], o1);
                }
            }
            o0 *= inv_l;
            o1 *= inv_l;
            tq3_fwht64_reg(o0, o1, tid);
            attn_out[(size_t)h * 64 + tid] = o0 * tq3_rademacher((uint32_t)tid, TQ3_SEED_PI);
            attn_out[(size_t)h * 64 + 32 + tid] = o1 * tq3_rademacher((uint32_t)(tid + 32), TQ3_SEED_PI);
        }
        return;
    }

    if (apply_tq3_inv != 0 && head_dim == 128) {
        if (tid < 32) {
            float o[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t s = 0u; s < count; ++s) {
                float ls = partial_l[base_p + s];
                if (ls > 0.0f) {
                    float w = expf(partial_m[base_p + s] - g_max);
                    size_t row_off = (base_p + s) * 128;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        o[b] = fmaf(w, partial_o[row_off + (b << 5) + tid], o[b]);
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) o[b] *= inv_l;
            tq3_fwht128_reg(o[0], o[1], o[2], o[3], tid);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int d = (b << 5) + tid;
                attn_out[(size_t)h * 128 + d] = o[b] * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
            }
        }
        return;
    }

    __shared__ float s_buf[512];
    for (int d = tid; d < head_dim; d += 128) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < count; ++s) {
            float ls = partial_l[base_p + s];
            if (ls > 0.0f) {
                float w = expf(partial_m[base_p + s] - g_max);
                acc = fmaf(w, partial_o[(base_p + s) * (size_t)head_dim + d], acc);
            }
        }
        s_buf[d] = acc * inv_l;
    }

    if (apply_tq3_inv != 0) {
        __syncthreads();
        tq3_fwht_normalized(s_buf, head_dim, tid);
        for (int d = tid; d < head_dim; d += 128) {
            attn_out[(size_t)h * (size_t)head_dim + d] = s_buf[d] * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
        }
    } else {
        for (int d = tid; d < head_dim; d += 128) {
            attn_out[(size_t)h * (size_t)head_dim + d] = s_buf[d];
        }
    }
}

// =========================================================================
// 9. Pillar 24 HorizonKV Sparse NVMe Paging:
//    (a) horizonkv_bbox_score_blocks_kernel: GPU upper-bound scorer over FP16
//        pre-RoPE bounding boxes with optional midpoint inverse-RoPE + exact
//        monotonic [uMin,uMax]x[vMin,vMax] interval rotation envelope (matching
//        Metal horizonkv_bbox_score_blocks & CPU HorizonBoundingBoxIndex).
//        Falls back to direct pre-RoPE sum_d max(q*K_min, q*K_max) when
//        rope_dim <= 0 || rope_theta <= 0.0f.
//    (b) horizonkv_tq3_sparse_streamk_kernel: LeanAttention Stream-K decode
//        over resident sink + recent window + staged 64-tok cold GLCKV2 pages.
//        Emits partials directly into paged_attention_lean_merge_kernel(..., apply_tq3_inv=1).
// =========================================================================
__global__ void horizonkv_bbox_score_blocks_kernel(
    const float* __restrict__ q_in,          // [n_heads_q, head_dim] (post-RoPE if rope_dim > 0, else pre-RoPE)
    const half* __restrict__ k_min_fp16,     // [num_boxes, n_heads_kv, head_dim]
    const half* __restrict__ k_max_fp16,     // [num_boxes, n_heads_kv, head_dim]
    float* __restrict__ out_scores,          // [n_heads_q, num_boxes]
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int num_boxes,
    int box_span_tokens,                     // 64 for blocks, 1024 for superblocks
    int rope_dim,                            // 0 = direct pre-RoPE, >0 = active RoPE dims
    float rope_theta,                        // e.g. 1000000.0f (<=0 disables RoPE)
    int is_neox                              // 1 = half-split NeoX pairs, 0 = interleaved pairs
) {
    const int box_idx = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    if (box_idx >= num_boxes || h >= n_heads_q || n_heads_kv <= 0 || head_dim <= 0) return;

    const int lane = (int)threadIdx.x & 31;
    const int sg = (int)threadIdx.x >> 5;
    if (sg > 0) return; // 1 subwarp (32 lanes) per (head, box)

    const int h_kv = h / (n_heads_q / n_heads_kv);
    const size_t q_off = (size_t)h * (size_t)head_dim;
    const size_t b_off = ((size_t)box_idx * (size_t)n_heads_kv + (size_t)h_kv) * (size_t)head_dim;

    float acc = 0.0f;
    const int eff_rope = (rope_dim > 0 && rope_theta > 0.0f) ? min(rope_dim, head_dim) : 0;

    if (eff_rope <= 0) {
        for (int d = lane; d < head_dim; d += 32) {
            float qv = q_in[q_off + d];
            float lo = __half2float(k_min_fp16[b_off + d]);
            float hi = __half2float(k_max_fp16[b_off + d]);
            acc += fmaxf(qv * lo, qv * hi);
        }
    } else {
        const int span = (box_span_tokens > 0) ? box_span_tokens : 64;
        const float half_w = 0.5f * (float)(span - 1);
        const float mid_pos = (float)box_idx * (float)span + half_w;
        const int half_rope = eff_rope >> 1;
        const float kPi = 3.14159265358979323846f;

        for (int i = lane; i < half_rope; i += 32) {
            const int d0 = (is_neox != 0) ? i : (i << 1);
            const int d1 = (is_neox != 0) ? (i + half_rope) : (d0 + 1);
            const float inv_freq = powf(rope_theta, -2.0f * (float)i / (float)eff_rope);

            // Inverse midpoint RoPE: (u, v) = R(-mid_pos) * (q0, q1)
            const float q0 = q_in[q_off + d0];
            const float q1 = q_in[q_off + d1];
            float sm, cm;
            sincosf(-mid_pos * inv_freq, &sm, &cm);
            const float u = q0 * cm - q1 * sm;
            const float v = q0 * sm + q1 * cm;

            const float a_min = __half2float(k_min_fp16[b_off + d0]);
            const float a_max = __half2float(k_max_fp16[b_off + d0]);
            const float b_min = __half2float(k_min_fp16[b_off + d1]);
            const float b_max = __half2float(k_max_fp16[b_off + d1]);

            const float m0 = fmaxf(fabsf(a_min), fabsf(a_max));
            const float m1 = fmaxf(fabsf(b_min), fabsf(b_max));
            const float r_q = hypotf(u, v);
            const float r_k = hypotf(m0, m1);
            const float radial_cap = r_q * r_k;

            const float phi = half_w * inv_freq;
            if (phi >= kPi) {
                acc += radial_cap;
            } else if (phi <= 1e-6f) {
                const float du = fmaxf(u * a_min, u * a_max);
                const float dv = fmaxf(v * b_min, v * b_max);
                acc += fminf(radial_cap, du + dv);
            } else {
                float sp, cp;
                sincosf(phi, &sp, &cp);
                const float uc = u * cp, vs = v * sp, us = u * sp, vc = v * cp;
                const float u_plus = uc - vs, u_minus = uc + vs;
                const float v_plus = us + vc, v_minus = vc - us;
                const float rc = r_q * cp;

                const float u_max = (u >= rc) ? r_q : fmaxf(u_plus, u_minus);
                const float u_min = (-u >= rc) ? -r_q : fminf(u_plus, u_minus);
                const float v_max = (v >= rc) ? r_q : fmaxf(v_plus, v_minus);
                const float v_min = (-v >= rc) ? -r_q : fminf(v_plus, v_minus);

                const float du = fmaxf(
                    fmaxf(u_min * a_min, u_min * a_max),
                    fmaxf(u_max * a_min, u_max * a_max));
                const float dv = fmaxf(
                    fmaxf(v_min * b_min, v_min * b_max),
                    fmaxf(v_max * b_min, v_max * b_max));
                acc += fminf(radial_cap, du + dv);
            }
        }

        // Pass-through non-RoPE tail dimensions if eff_rope < head_dim
        for (int d = eff_rope + lane; d < head_dim; d += 32) {
            float qv = q_in[q_off + d];
            float lo = __half2float(k_min_fp16[b_off + d]);
            float hi = __half2float(k_max_fp16[b_off + d]);
            acc += fmaxf(qv * lo, qv * hi);
        }
    }

    float total = tq3_subwarp_sum(acc);
    if (lane == 0) {
        out_scores[(size_t)h * (size_t)num_boxes + (size_t)box_idx] = total;
    }
}

__global__ void horizonkv_tq3_sparse_streamk_kernel(
    const float* __restrict__ q,             // [n_heads_q, head_dim]
    const uint32_t* __restrict__ k_sink,     // [sink_len, n_heads_kv, slot_words]
    const uint32_t* __restrict__ v_sink,     // [sink_len, n_heads_kv, slot_words]
    const uint32_t* __restrict__ k_recent,   // [recent_len, n_heads_kv, slot_words]
    const uint32_t* __restrict__ v_recent,   // [recent_len, n_heads_kv, slot_words]
    const uint32_t* __restrict__ k_cold,     // [num_cold_blocks * 64, n_heads_kv, slot_words]
    const uint32_t* __restrict__ v_cold,     // [num_cold_blocks * 64, n_heads_kv, slot_words]
    float* __restrict__ attn_out,            // [n_heads_q, head_dim]
    const float* __restrict__ attn_sinks,    // optional [n_heads_q] logit sink
    float* __restrict__ partial_m,           // [n_heads_q, max_splits]
    float* __restrict__ partial_l,           // [n_heads_q, max_splits]
    float* __restrict__ partial_o,           // [n_heads_q, max_splits, head_dim]
    unsigned int* __restrict__ task_counts,  // [n_heads_q]
    int sink_len,
    int recent_len,
    int num_cold_blocks,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int num_ctas,
    int kv_tile,
    int max_splits,
    float attn_scale
) {
    if (n_heads_q <= 0 || n_heads_kv <= 0) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512) return;

    const int cold_tokens = (num_cold_blocks > 0) ? (num_cold_blocks * 64) : 0;
    const int eff_sink = (sink_len > 0) ? sink_len : 0;
    const int eff_recent = (recent_len > 0) ? recent_len : 0;
    const int total_tokens = eff_sink + eff_recent + cold_tokens;
    if (total_tokens <= 0) return;

    const uint32_t cid = (uint32_t)blockIdx.x;
    const uint32_t req_ctas = (uint32_t)(num_ctas > 0 ? num_ctas : 1);
    if (cid >= req_ctas) return;

    const uint32_t tile_sz = (uint32_t)(kv_tile >= 64 ? kv_tile : 64);
    const uint32_t tiles_per_head = ((uint32_t)total_tokens + tile_sz - 1u) / tile_sz;
    const uint64_t total_tiles = (uint64_t)(uint32_t)n_heads_q * (uint64_t)tiles_per_head;
    const uint32_t eff_ctas = (total_tiles < (uint64_t)req_ctas) ? (uint32_t)total_tiles : req_ctas;
    if (cid >= eff_ctas) return;

    const uint64_t t0_64 = ((uint64_t)cid * total_tiles) / (uint64_t)eff_ctas;
    const uint64_t t1_64 = ((uint64_t)(cid + 1u) * total_tiles) / (uint64_t)eff_ctas;
    if (t0_64 >= t1_64) return;

    __shared__ float s_qrot[512];
    __shared__ float s_acc[4 * 512];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ uint32_t s_slot;

    const int tid = (int)threadIdx.x;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int group_size = n_heads_q / n_heads_kv;
    const int blocks32 = head_dim >> 5;
    const int slot_words = 1 + 3 * blocks32;
    const size_t row_words = (size_t)n_heads_kv * (size_t)slot_words;

    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const float v0 = tq3_beta3_centroid(head_dim, 4u, inv_sqrt_d);
    const float v1 = tq3_beta3_centroid(head_dim, 5u, inv_sqrt_d);
    const float v2 = tq3_beta3_centroid(head_dim, 6u, inv_sqrt_d);
    const float v3 = tq3_beta3_centroid(head_dim, 7u, inv_sqrt_d);

    uint64_t cur_tile = t0_64;
    while (cur_tile < t1_64) {
        const uint32_t h = (uint32_t)(cur_tile / (uint64_t)tiles_per_head);
        const uint32_t local_lo = (uint32_t)(cur_tile - (uint64_t)h * (uint64_t)tiles_per_head);
        const uint64_t head_end = (uint64_t)(h + 1u) * (uint64_t)tiles_per_head;
        const uint64_t run_end = (t1_64 < head_end) ? t1_64 : head_end;
        const uint32_t local_hi = (uint32_t)(run_end - (uint64_t)h * (uint64_t)tiles_per_head);
        const bool full_task = (local_lo == 0u && local_hi == tiles_per_head);

        const int h_kv = (int)h / group_size;
        const size_t kvh_off = (size_t)h_kv * (size_t)slot_words;
        const int p_lo = (int)(local_lo * tile_sz);
        const int p_hi_excl = (local_hi == tiles_per_head)
            ? total_tokens
            : min(total_tokens, (int)(local_hi * tile_sz));

        const size_t q_off = (size_t)h * (size_t)head_dim;
        for (int d = tid; d < head_dim; d += 128) {
            s_qrot[d] = (q[q_off + d] * attn_scale) * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
        }
        __syncthreads();
        tq3_fwht_normalized(s_qrot, head_dim, tid);

        float m_val = -1e30f;
        float l_val = 0.0f;

        auto resolve_kv = [&](int idx, const uint32_t*& kp, const uint32_t*& vp) {
            if (idx < eff_sink) {
                size_t off = (size_t)idx * row_words + kvh_off;
                kp = k_sink + off;
                vp = v_sink + off;
            } else if (idx < eff_sink + eff_recent) {
                int r = idx - eff_sink;
                size_t off = (size_t)r * row_words + kvh_off;
                kp = k_recent + off;
                vp = v_recent + off;
            } else {
                int c = idx - (eff_sink + eff_recent);
                size_t off = (size_t)c * row_words + kvh_off;
                kp = k_cold + off;
                vp = v_cold + off;
            }
        };

        if (blocks32 == 16) {
            float acc16[16];
            #pragma unroll
            for (int b = 0; b < 16; ++b) acc16[b] = 0.0f;
            for (int idx = p_lo + sg; idx < p_hi_excl; idx += 4) {
                const uint32_t* kp; const uint32_t* vp;
                resolve_kv(idx, kp, vp);
                tq3_accum_slot<16>(kp, vp, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc16);
            }
            #pragma unroll
            for (int b = 0; b < 16; ++b) s_acc[sg * 512 + (b << 5) + lane] = acc16[b];
        } else if (blocks32 == 8) {
            float acc8[8];
            #pragma unroll
            for (int b = 0; b < 8; ++b) acc8[b] = 0.0f;
            for (int idx = p_lo + sg; idx < p_hi_excl; idx += 4) {
                const uint32_t* kp; const uint32_t* vp;
                resolve_kv(idx, kp, vp);
                tq3_accum_slot<8>(kp, vp, s_qrot, lane, v0, v1, v2, v3, m_val, l_val, acc8);
            }
            #pragma unroll
            for (int b = 0; b < 8; ++b) s_acc[sg * 512 + (b << 5) + lane] = acc8[b];
        } else if (blocks32 == 4) {
            float acc4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float qrot4[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) qrot4[b] = s_qrot[(b << 5) + lane];
            for (int idx = p_lo + sg; idx < p_hi_excl; idx += 4) {
                const uint32_t* kp; const uint32_t* vp;
                resolve_kv(idx, kp, vp);
                tq3_accum_slot_reg<4>(kp, vp, qrot4, lane, v0, v1, v2, v3, m_val, l_val, acc4);
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) s_acc[sg * 512 + (b << 5) + lane] = acc4[b];
        } else {
            float acc2[2] = { 0.0f, 0.0f };
            float qrot2[2] = { s_qrot[lane], s_qrot[32 + lane] };
            for (int idx = p_lo + sg; idx < p_hi_excl; idx += 4) {
                const uint32_t* kp; const uint32_t* vp;
                resolve_kv(idx, kp, vp);
                tq3_accum_slot_reg<2>(kp, vp, qrot2, lane, v0, v1, v2, v3, m_val, l_val, acc2);
            }
            s_acc[sg * 512 + lane] = acc2[0];
            s_acc[sg * 512 + 32 + lane] = acc2[1];
        }

        if (lane == 0) {
            s_m[sg] = m_val;
            s_l[sg] = l_val;
        }
        __syncthreads();

        float g_max = (full_task && attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
        }
        float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
        float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;

        if (full_task) {
            if (attn_sinks != nullptr) g_l += expf(attn_sinks[h] - g_max);
            float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            for (int d = tid; d < head_dim; d += 128) {
                float merged = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                             + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
                s_qrot[d] = merged * inv_l;
            }
            __syncthreads();
            tq3_fwht_normalized(s_qrot, head_dim, tid);
            for (int d = tid; d < head_dim; d += 128) {
                attn_out[q_off + d] = s_qrot[d] * tq3_rademacher((uint32_t)d, TQ3_SEED_PI);
            }
        } else {
            if (tid == 0) {
                s_slot = atomicAdd(&task_counts[h], 1u);
                if (s_slot < (uint32_t)max_splits) {
                    size_t p_idx = (size_t)h * (size_t)max_splits + s_slot;
                    partial_m[p_idx] = g_max;
                    partial_l[p_idx] = g_l;
                }
            }
            __syncthreads();
            if (s_slot < (uint32_t)max_splits) {
                float* dst_p = partial_o + ((size_t)h * (size_t)max_splits + s_slot) * (size_t)head_dim;
                for (int d = tid; d < head_dim; d += 128) {
                    dst_p[d] = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                             + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
                }
            }
        }
        __syncthreads();
        cur_tile = run_end;
    }
}

} // extern "C"
