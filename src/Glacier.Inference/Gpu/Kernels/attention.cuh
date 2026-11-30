// Glacier.Inference High-Performance CUDA Kernels
// Multi-head & Grouped-Query FlashAttention-2 Kernels (Single-Token, Batched, & Paged)
// Features online register-tracked softmax, fused QK dot-product + scaling + softmax + V reduction
#pragma once

#include "common.cuh"

#define MAX_ATTN_CHUNKS 16

extern "C" {

// =========================================================================
// 9. GQA Attention Kernel (FP32)
// 1 block per Q head (blockIdx.x = h, 0..n_heads_q - 1)
// Supports arbitrary head_dim (e.g. 64, 80, 96, 128, 256, 512) and warp-aligned blockDim.x
// =========================================================================
__device__ __forceinline__ void attention_gqa_impl(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ attn_out,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q[(size_t)h * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * k_cache[kv_base + d];
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * v_cache[kv_base + d];
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * head_dim + d] = acc[c] * inv_l;
    }
}

__global__ void attention_gqa_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ attn_out,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    float attn_scale
) {
    attention_gqa_impl(q, k_cache, v_cache, attn_out, n_heads_q, n_heads_kv, head_dim, max_seq_len, pos, attn_scale);
}

__global__ void attention_gqa_dpos(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ attn_out,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos,
    float attn_scale
) {
    attention_gqa_impl(q, k_cache, v_cache, attn_out, n_heads_q, n_heads_kv, head_dim, max_seq_len, *d_pos, attn_scale);
}

// =========================================================================
// 9e. FP16 GQA Attention Kernel (2x VRAM compression, lossless)
// =========================================================================
__device__ __forceinline__ float attn_warp_allreduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ void attention_gqa_f16_impl(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ attn_out,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    // 4- or 8-warp Split-KV Flash-Decoding fast path for head_dim <= 128:
    // vectorized LDG.64 loads (head_dim == 128) / LDG.32 (head_dim == 64), lane-0 expf broadcast, single merge.
    if (head_dim <= 128 && (blockDim.x == 128 || blockDim.x == 256)) {
        int num_warps = blockDim.x >> 5;
        int warp_id = tid >> 5;
        int lane_id = tid & 31;

        __shared__ float s_m[8];
        __shared__ float s_l[8];
        __shared__ float s_acc[8][128];

        float m = -1e30f;
        float l = 0.0f;

        if (head_dim == 128) {
            int d0 = lane_id * 4;
            float4 qv = ((const float4*)(q + (size_t)h * 128))[lane_id];
            float4 accv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            for (int t = warp_id; t <= pos; t += num_warps) {
                size_t kv_base = ((size_t)h_kv * max_seq_len + t) * 128 + d0;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                uint2 ku = __ldg((const uint2*)(k_cache + kv_base));
                uint2 vu = __ldg((const uint2*)(v_cache + kv_base));
#else
                uint2 ku = *((const uint2*)(k_cache + kv_base));
                uint2 vu = *((const uint2*)(v_cache + kv_base));
#endif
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
                float s_t = attn_warp_allreduce_sum(dot_part) * attn_scale;

                float alpha = 0.0f;
                float w_t = 0.0f;
                if (lane_id == 0) {
                    float m_new = fmaxf(m, s_t);
                    alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    w_t = expf(s_t - m_new);
                    l = l * alpha + w_t;
                    m = m_new;
                }
                alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
                w_t = __shfl_sync(0xFFFFFFFFu, w_t, 0);

                accv.x = fmaf(w_t, vf0.x, accv.x * alpha);
                accv.y = fmaf(w_t, vf0.y, accv.y * alpha);
                accv.z = fmaf(w_t, vf1.x, accv.z * alpha);
                accv.w = fmaf(w_t, vf1.y, accv.w * alpha);
            }

            if (lane_id == 0) {
                s_m[warp_id] = m;
                s_l[warp_id] = l;
            }
            s_acc[warp_id][d0 + 0] = accv.x;
            s_acc[warp_id][d0 + 1] = accv.y;
            s_acc[warp_id][d0 + 2] = accv.z;
            s_acc[warp_id][d0 + 3] = accv.w;
        } else if (head_dim == 64) {
            int d0 = lane_id * 2;
            float2 qv = ((const float2*)(q + (size_t)h * 64))[lane_id];
            float2 accv = make_float2(0.0f, 0.0f);

            for (int t = warp_id; t <= pos; t += num_warps) {
                size_t kv_base = ((size_t)h_kv * max_seq_len + t) * 64 + d0;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                uint32_t ku = __ldg((const uint32_t*)(k_cache + kv_base));
                uint32_t vu = __ldg((const uint32_t*)(v_cache + kv_base));
#else
                uint32_t ku = *((const uint32_t*)(k_cache + kv_base));
                uint32_t vu = *((const uint32_t*)(v_cache + kv_base));
#endif
                __half2 kh, vh;
                memcpy(&kh, &ku, sizeof(uint32_t));
                memcpy(&vh, &vu, sizeof(uint32_t));
                float2 kf = __half22float2(kh);
                float2 vf = __half22float2(vh);

                float dot_part = fmaf(qv.x, kf.x, qv.y * kf.y);
                float s_t = attn_warp_allreduce_sum(dot_part) * attn_scale;

                float alpha = 0.0f;
                float w_t = 0.0f;
                if (lane_id == 0) {
                    float m_new = fmaxf(m, s_t);
                    alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    w_t = expf(s_t - m_new);
                    l = l * alpha + w_t;
                    m = m_new;
                }
                alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
                w_t = __shfl_sync(0xFFFFFFFFu, w_t, 0);

                accv.x = fmaf(w_t, vf.x, accv.x * alpha);
                accv.y = fmaf(w_t, vf.y, accv.y * alpha);
            }

            if (lane_id == 0) {
                s_m[warp_id] = m;
                s_l[warp_id] = l;
            }
            s_acc[warp_id][d0 + 0] = accv.x;
            s_acc[warp_id][d0 + 1] = accv.y;
        } else {
            float q_reg[4];
            float acc[4];
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int d = lane_id + c * 32;
                q_reg[c] = (d < head_dim) ? q[(size_t)h * head_dim + d] : 0.0f;
                acc[c] = 0.0f;
            }

            for (int t = warp_id; t <= pos; t += num_warps) {
                size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
                float dot_part = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    int d = lane_id + c * 32;
                    if (d < head_dim) {
                        dot_part += q_reg[c] * __half2float(k_cache[kv_base + d]);
                    }
                }

                float s_t = attn_warp_allreduce_sum(dot_part) * attn_scale;
                float alpha = 0.0f;
                float w_t = 0.0f;
                if (lane_id == 0) {
                    float m_new = fmaxf(m, s_t);
                    alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    w_t = expf(s_t - m_new);
                    l = l * alpha + w_t;
                    m = m_new;
                }
                alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
                w_t = __shfl_sync(0xFFFFFFFFu, w_t, 0);

                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    int d = lane_id + c * 32;
                    float v_val = (d < head_dim) ? __half2float(v_cache[kv_base + d]) : 0.0f;
                    acc[c] = fmaf(w_t, v_val, acc[c] * alpha);
                }
            }

            if (lane_id == 0) {
                s_m[warp_id] = m;
                s_l[warp_id] = l;
            }
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int d = lane_id + c * 32;
                if (d < head_dim) {
                    s_acc[warp_id][d] = acc[c];
                }
            }
        }
        __syncthreads();

        if (tid < head_dim) {
            float m_all = -1e30f;
            for (int w = 0; w < num_warps; w++) {
                if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
            }
            float num = 0.0f;
            float den = 0.0f;
            for (int w = 0; w < num_warps; w++) {
                float lw = s_l[w];
                if (lw > 0.0f) {
                    float scale_w = expf(s_m[w] - m_all);
                    num += scale_w * s_acc[w][tid];
                    den += scale_w * lw;
                }
            }
            attn_out[(size_t)h * head_dim + tid] = (den > 0.0f) ? (num / den) : 0.0f;
        }
        return;
    }

    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q[(size_t)h * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * __half2float(k_cache[kv_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * __half2float(v_cache[kv_base + d]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * head_dim + d] = acc[c] * inv_l;
    }
}

__global__ void attention_gqa_f16(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ attn_out,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    float attn_scale
) {
    attention_gqa_f16_impl(q, k_cache, v_cache, attn_out, n_heads_q, n_heads_kv, head_dim, max_seq_len, pos, attn_scale);
}

__global__ void attention_gqa_f16_dpos(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ attn_out,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos,
    float attn_scale
) {
    attention_gqa_f16_impl(q, k_cache, v_cache, attn_out, n_heads_q, n_heads_kv, head_dim, max_seq_len, *d_pos, attn_scale);
}

#ifndef __HIP_PLATFORM_AMD__
// =========================================================================
// 9f. Native FP8 (e4m3) GQA Attention Kernel (4x VRAM compression, Ada sm_89 silicon)
// =========================================================================
__device__ __forceinline__ void attention_gqa_fp8_impl(
    const float* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    float* __restrict__ attn_out,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q[(size_t)h * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * float(k_cache[kv_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * float(v_cache[kv_base + d]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * head_dim + d] = acc[c] * inv_l;
    }
}

__global__ void attention_gqa_fp8(
    const float* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    float* __restrict__ attn_out,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    float attn_scale
) {
    attention_gqa_fp8_impl(q, k_cache, v_cache, attn_out, n_heads_q, n_heads_kv, head_dim, max_seq_len, pos, attn_scale);
}

__global__ void attention_gqa_fp8_dpos(
    const float* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    float* __restrict__ attn_out,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos,
    float attn_scale
) {
    attention_gqa_fp8_impl(q, k_cache, v_cache, attn_out, n_heads_q, n_heads_kv, head_dim, max_seq_len, *d_pos, attn_scale);
}
#endif

// =========================================================================
// 9f-q4. Packed 4-Bit (Q4_0) GQA Attention Kernel
// =========================================================================
__device__ __forceinline__ void attention_gqa_q4_0_impl(
    const float* __restrict__ q,
    const BlockQ4_0* __restrict__ k_cache,
    const BlockQ4_0* __restrict__ v_cache,
    float* __restrict__ attn_out,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int blocks_per_head = (head_dim + 31) >> 5;

    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q[(size_t)h * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t <= pos; t++) {
        size_t kv_blk_base = ((size_t)h_kv * max_seq_len + t) * blocks_per_head;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* k_blk = &k_cache[kv_blk_base + blk];
            float k_d = __half2float(k_blk->d);
            int q_nib = (k_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            dot_part += q_reg[c] * (k_d * (float)(q_nib - 8));
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* v_blk = &v_cache[kv_blk_base + blk];
            float v_d = __half2float(v_blk->d);
            int q_nib = (v_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            acc[c] = acc[c] * alpha + w_t * (v_d * (float)(q_nib - 8));
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * head_dim + d] = acc[c] * inv_l;
    }
}

__global__ void attention_gqa_q4_0(
    const float* __restrict__ q,
    const BlockQ4_0* __restrict__ k_cache,
    const BlockQ4_0* __restrict__ v_cache,
    float* __restrict__ attn_out,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int pos,
    float attn_scale
) {
    attention_gqa_q4_0_impl(q, k_cache, v_cache, attn_out, n_heads_q, n_heads_kv, head_dim, max_seq_len, pos, attn_scale);
}

__global__ void attention_gqa_q4_0_dpos(
    const float* __restrict__ q,
    const BlockQ4_0* __restrict__ k_cache,
    const BlockQ4_0* __restrict__ v_cache,
    float* __restrict__ attn_out,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    const int* __restrict__ d_pos,
    float attn_scale
) {
    attention_gqa_q4_0_impl(q, k_cache, v_cache, attn_out, n_heads_q, n_heads_kv, head_dim, max_seq_len, *d_pos, attn_scale);
}

// =========================================================================
// 9b. Batched GQA Attention Kernel
// 2D grid: blockIdx.x = h (0..n_heads_q - 1), blockIdx.y = b (0..batch_size - 1)
// =========================================================================
__global__ void attention_gqa_batch(
    const float* __restrict__ q_batch,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ attn_out_batch,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int chunk_start_pos,
    int batch_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size) return;

    int pos = chunk_start_pos + b;
    if (pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q_batch[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * k_cache[kv_base + d];
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * v_cache[kv_base + d];
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[q_base + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 9g. Batched FP16 GQA Attention Kernel
// =========================================================================
__global__ void attention_gqa_batch_f16(
    const float* __restrict__ q_batch,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ attn_out_batch,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int chunk_start_pos,
    int batch_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size) return;

    int pos = chunk_start_pos + b;
    if (pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;

    if (head_dim <= 128 && blockDim.x == 128) {
        int warp_id = tid >> 5;
        int lane_id = tid & 31;

        float q_reg[4];
        float acc[4];
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane_id + c * 32;
            q_reg[c] = (d < head_dim) ? q_batch[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }

        float m = -1e30f;
        float l = 0.0f;

        for (int t = warp_id; t <= pos; t += 4) {
            size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
            float dot_part = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int d = lane_id + c * 32;
                if (d < head_dim) {
                    dot_part += q_reg[c] * __half2float(k_cache[kv_base + d]);
                }
            }

            float s_t = attn_warp_allreduce_sum(dot_part) * attn_scale;
            float m_new = fmaxf(m, s_t);
            float alpha = expf(m - m_new);
            float w_t = expf(s_t - m_new);

            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int d = lane_id + c * 32;
                float v_val = (d < head_dim) ? __half2float(v_cache[kv_base + d]) : 0.0f;
                acc[c] = acc[c] * alpha + w_t * v_val;
            }
            l = l * alpha + w_t;
            m = m_new;
        }

        __shared__ float s_m[4];
        __shared__ float s_l[4];
        __shared__ float s_acc[4][128];
        if (lane_id == 0) {
            s_m[warp_id] = m;
            s_l[warp_id] = l;
        }
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane_id + c * 32;
            if (d < head_dim) {
                s_acc[warp_id][d] = acc[c];
            }
        }
        __syncthreads();

        if (tid < head_dim) {
            float m_all = -1e30f;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
            }
            float num = 0.0f;
            float den = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                float lw = s_l[w];
                if (lw > 0.0f) {
                    float scale_w = expf(s_m[w] - m_all);
                    num += scale_w * s_acc[w][tid];
                    den += scale_w * lw;
                }
            }
            attn_out_batch[q_base + tid] = (den > 0.0f) ? (num / den) : 0.0f;
        }
        return;
    }

    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q_batch[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * __half2float(k_cache[kv_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * __half2float(v_cache[kv_base + d]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[q_base + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 9g-flash. Tiled FlashAttention Causal Prefill (FP16 KV, head_dim <= 128)
// Dispatch: Grid = (n_heads_q, (batch_size + 7) / 8, 1), Block = 256 (8 warps)
// 8 query tokens share a 32-token K/V shared-memory tile -> 8x lower KV global reads!
// =========================================================================
__global__ void attention_gqa_batch_f16_flash(
    const float* __restrict__ q_batch,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ attn_out_batch,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int chunk_start_pos,
    int batch_size,
    float attn_scale
) {
    (void)scores_buf;
    int h = (int)blockIdx.x;
    if (h >= n_heads_q || head_dim > 128) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int q0 = (int)blockIdx.y * 8;
    int qIdx = q0 + warp;
    int pos = chunk_start_pos + qIdx;
    bool validQ = (qIdx < batch_size) && (pos >= 0) && (pos < max_seq_len);
    int h_kv = h / (n_heads_q / n_heads_kv);

    __shared__ __align__(16) half sK[32][136];
    __shared__ __align__(16) half sV[32][136];

    size_t kvHeadBase = (size_t)h_kv * max_seq_len * head_dim;
    int myKvLen = validQ ? (pos + 1) : 0;
    int maxEnd = chunk_start_pos + min(batch_size, q0 + 8);
    int maxBlockKv = min(max_seq_len, maxEnd);
    if (maxBlockKv <= 0) return;

    if (head_dim == 128) {
        size_t q_base = ((size_t)qIdx * n_heads_q + h) * 128;
        int d0 = lane * 4;
        float4 qv = validQ
            ? *((const float4*)(q_batch + q_base + d0))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 accv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m = -1e30f;
        float l = 0.0f;

        for (int p0 = 0; p0 < maxBlockKv; p0 += 32) {
            int cnt = min(32, maxBlockKv - p0);
            for (int u = warp; u < cnt; u += 8) {
                int tPos = p0 + u;
                if (tPos >= 0) {
                    size_t kvOff = kvHeadBase + (size_t)tPos * 128 + d0;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                    *((uint2*)&sK[u][d0]) = __ldg((const uint2*)(k_cache + kvOff));
                    *((uint2*)&sV[u][d0]) = __ldg((const uint2*)(v_cache + kvOff));
#else
                    *((uint2*)&sK[u][d0]) = *((const uint2*)(k_cache + kvOff));
                    *((uint2*)&sV[u][d0]) = *((const uint2*)(v_cache + kvOff));
#endif
                }
            }
            __syncthreads();

            if (validQ) {
                int causCnt = min(cnt, max(0, myKvLen - p0));
                for (int u = 0; u < causCnt; u++) {
                    uint2 ku = *((const uint2*)&sK[u][d0]);
                    __half2 kh0, kh1;
                    memcpy(&kh0, &ku.x, sizeof(uint32_t));
                    memcpy(&kh1, &ku.y, sizeof(uint32_t));
                    float2 kf0 = __half22float2(kh0);
                    float2 kf1 = __half22float2(kh1);

                    float dot_part = fmaf(qv.x, kf0.x, fmaf(qv.y, kf0.y, fmaf(qv.z, kf1.x, qv.w * kf1.y)));
                    float s_t = attn_warp_allreduce_sum(dot_part) * attn_scale;

                    float alpha = 0.0f;
                    float w_t = 0.0f;
                    if (lane == 0) {
                        float m_new = fmaxf(m, s_t);
                        alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                        w_t = expf(s_t - m_new);
                        l = l * alpha + w_t;
                        m = m_new;
                    }
                    alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
                    w_t = __shfl_sync(0xFFFFFFFFu, w_t, 0);

                    uint2 vu = *((const uint2*)&sV[u][d0]);
                    __half2 vh0, vh1;
                    memcpy(&vh0, &vu.x, sizeof(uint32_t));
                    memcpy(&vh1, &vu.y, sizeof(uint32_t));
                    float2 vf0 = __half22float2(vh0);
                    float2 vf1 = __half22float2(vh1);

                    accv.x = fmaf(w_t, vf0.x, accv.x * alpha);
                    accv.y = fmaf(w_t, vf0.y, accv.y * alpha);
                    accv.z = fmaf(w_t, vf1.x, accv.z * alpha);
                    accv.w = fmaf(w_t, vf1.y, accv.w * alpha);
                }
            }
            __syncthreads();
        }

        if (validQ) {
            float invL = __shfl_sync(0xFFFFFFFFu, (l > 0.0f) ? (1.0f / l) : 0.0f, 0);
            float4 outv = make_float4(accv.x * invL, accv.y * invL, accv.z * invL, accv.w * invL);
            *((float4*)(attn_out_batch + q_base + d0)) = outv;
        }
        return;
    }

    size_t q_base = ((size_t)qIdx * n_heads_q + h) * head_dim;
    float q_reg[4];
    float acc[4];
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = lane + c * 32;
        q_reg[c] = (validQ && d < head_dim) ? q_batch[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m = -1e30f;
    float l = 0.0f;

    for (int p0 = 0; p0 < maxBlockKv; p0 += 32) {
        int cnt = min(32, maxBlockKv - p0);
        for (int u = warp; u < cnt; u += 8) {
            int tPos = p0 + u;
            if (tPos >= 0) {
                size_t kvOff = kvHeadBase + (size_t)tPos * head_dim;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    int d = lane + c * 32;
                    if (d < head_dim) {
                        sK[u][d] = k_cache[kvOff + d];
                        sV[u][d] = v_cache[kvOff + d];
                    }
                }
            }
        }
        __syncthreads();

        if (validQ) {
            int causCnt = min(cnt, max(0, myKvLen - p0));
            for (int u = 0; u < causCnt; u++) {
                float dot_part = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    int d = lane + c * 32;
                    if (d < head_dim) {
                        dot_part = fmaf(q_reg[c], __half2float(sK[u][d]), dot_part);
                    }
                }
                float s_t = attn_warp_allreduce_sum(dot_part) * attn_scale;

                float alpha = 0.0f;
                float w_t = 0.0f;
                if (lane == 0) {
                    float m_new = fmaxf(m, s_t);
                    alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    w_t = expf(s_t - m_new);
                    l = l * alpha + w_t;
                    m = m_new;
                }
                alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
                w_t = __shfl_sync(0xFFFFFFFFu, w_t, 0);

                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    int d = lane + c * 32;
                    if (d < head_dim) {
                        acc[c] = fmaf(w_t, __half2float(sV[u][d]), acc[c] * alpha);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (validQ) {
        float invL = __shfl_sync(0xFFFFFFFFu, (l > 0.0f) ? (1.0f / l) : 0.0f, 0);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < head_dim) {
                attn_out_batch[q_base + d] = acc[c] * invL;
            }
        }
    }
}

#ifndef __HIP_PLATFORM_AMD__
// =========================================================================
// 9h. Batched Native FP8 (e4m3) GQA Attention Kernel
// =========================================================================
__global__ void attention_gqa_batch_fp8(
    const float* __restrict__ q_batch,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    float* __restrict__ attn_out_batch,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int chunk_start_pos,
    int batch_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size) return;

    int pos = chunk_start_pos + b;
    if (pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q_batch[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * float(k_cache[kv_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * float(v_cache[kv_base + d]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[q_base + d] = acc[c] * inv_l;
    }
}
#endif

// =========================================================================
// 9h-q4. Batched Packed 4-Bit (Q4_0) GQA Attention Kernel
// =========================================================================
__global__ void attention_gqa_batch_q4_0(
    const float* __restrict__ q_batch,
    const BlockQ4_0* __restrict__ k_cache,
    const BlockQ4_0* __restrict__ v_cache,
    float* __restrict__ attn_out_batch,
    float* __restrict__ scores_buf,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int chunk_start_pos,
    int batch_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size) return;

    int pos = chunk_start_pos + b;
    if (pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int blocks_per_head = (head_dim + 31) >> 5;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q_batch[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t <= pos; t++) {
        size_t kv_blk_base = ((size_t)h_kv * max_seq_len + t) * blocks_per_head;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* k_blk = &k_cache[kv_blk_base + blk];
            float k_d = __half2float(k_blk->d);
            int q_nib = (k_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            dot_part += q_reg[c] * (k_d * (float)(q_nib - 8));
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* v_blk = &v_cache[kv_blk_base + blk];
            float v_d = __half2float(v_blk->d);
            int q_nib = (v_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            acc[c] = acc[c] * alpha + w_t * (v_d * (float)(q_nib - 8));
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[q_base + d] = acc[c] * inv_l;
    }
}

} // extern "C"
