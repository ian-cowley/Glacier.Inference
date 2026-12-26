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
        val += glacier_subwarp_shfl_xor(val, offset, WARP_SIZE);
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
            const float attn_scale_log2 = attn_scale * 1.4426950408889634f;

            auto kv_step = [&](const uint2 ku, const uint2 vu) {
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
                float s_t_log2 = attn_warp_allreduce_sum(dot_part) * attn_scale_log2;

                float alpha = 0.0f;
                float w_t = 0.0f;
                if (lane_id == 0) {
                    float m_new = fmaxf(m, s_t_log2);
                    alpha = (l > 0.0f) ? exp2f(m - m_new) : 0.0f;
                    w_t = exp2f(s_t_log2 - m_new);
                    l = l * alpha + w_t;
                    m = m_new;
                }
                alpha = glacier_subwarp_shfl(alpha, 0, WARP_SIZE);
                w_t = glacier_subwarp_shfl(w_t, 0, WARP_SIZE);

                accv.x = fmaf(w_t, vf0.x, accv.x * alpha);
                accv.y = fmaf(w_t, vf0.y, accv.y * alpha);
                accv.z = fmaf(w_t, vf1.x, accv.z * alpha);
                accv.w = fmaf(w_t, vf1.y, accv.w * alpha);
            };

            const size_t kv_head_base = (size_t)h_kv * max_seq_len * 128 + d0;
            const size_t kv_stride = (size_t)num_warps * 128;
            int t = warp_id;
            for (; t + num_warps <= pos; t += num_warps * 2) {
                size_t kv0 = kv_head_base + (size_t)t * 128;
                size_t kv1 = kv0 + kv_stride;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                uint2 ku0 = __ldg((const uint2*)(k_cache + kv0));
                uint2 vu0 = __ldg((const uint2*)(v_cache + kv0));
                uint2 ku1 = __ldg((const uint2*)(k_cache + kv1));
                uint2 vu1 = __ldg((const uint2*)(v_cache + kv1));
#else
                uint2 ku0 = *((const uint2*)(k_cache + kv0));
                uint2 vu0 = *((const uint2*)(v_cache + kv0));
                uint2 ku1 = *((const uint2*)(k_cache + kv1));
                uint2 vu1 = *((const uint2*)(v_cache + kv1));
#endif
                kv_step(ku0, vu0);
                kv_step(ku1, vu1);
            }
            if (t <= pos) {
                size_t kv0 = kv_head_base + (size_t)t * 128;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                uint2 ku0 = __ldg((const uint2*)(k_cache + kv0));
                uint2 vu0 = __ldg((const uint2*)(v_cache + kv0));
#else
                uint2 ku0 = *((const uint2*)(k_cache + kv0));
                uint2 vu0 = *((const uint2*)(v_cache + kv0));
#endif
                kv_step(ku0, vu0);
            }

            if (lane_id == 0) {
                s_m[warp_id] = m * 0.6931471805599453f;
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
                alpha = glacier_subwarp_shfl(alpha, 0, WARP_SIZE);
                w_t = glacier_subwarp_shfl(w_t, 0, WARP_SIZE);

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
                alpha = glacier_subwarp_shfl(alpha, 0, WARP_SIZE);
                w_t = glacier_subwarp_shfl(w_t, 0, WARP_SIZE);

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
                    alpha = glacier_subwarp_shfl(alpha, 0, WARP_SIZE);
                    w_t = glacier_subwarp_shfl(w_t, 0, WARP_SIZE);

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
            float invL = glacier_subwarp_shfl((l > 0.0f) ? (1.0f / l) : 0.0f, 0, WARP_SIZE);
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
                alpha = glacier_subwarp_shfl(alpha, 0, WARP_SIZE);
                w_t = glacier_subwarp_shfl(w_t, 0, WARP_SIZE);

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
        float invL = glacier_subwarp_shfl((l > 0.0f) ? (1.0f / l) : 0.0f, 0, WARP_SIZE);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < head_dim) {
                attn_out_batch[q_base + d] = acc[c] * invL;
            }
        }
    }
}

// =========================================================================
// 9g-mma. Tensor Core FlashAttention-2 Causal Prefill (sm_80+, head_dim == 128, FP16 KV)
// Dispatch: Grid = (n_heads_q, (batch_size + 63) / 64, 1), Block = 128 (4 warps x 16 Q tokens)
// =========================================================================
__global__ void __launch_bounds__(128, 2) attention_gqa_batch_f16_mma(
    const float* __restrict__ q_batch,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ attn_out_batch,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int max_seq_len,
    int chunk_start_pos,
    int batch_size,
    float attn_scale
) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int h = (int)blockIdx.x;
    if (h >= n_heads_q || head_dim != 128) return;

    int tid = (int)threadIdx.x; // 0..127
    int warp = tid >> 5;        // 0..3
    int lane = tid & 31;        // 0..31
    int groupID = lane >> 2;    // 0..7
    int tInG = lane & 3;        // 0..3

    int q0 = (int)blockIdx.y * 64;
    int qStart = q0 + warp * 16;
    int qRow0 = qStart + groupID;
    int qRow1 = qRow0 + 8;
    int pos0 = chunk_start_pos + qRow0;
    int pos1 = chunk_start_pos + qRow1;
    bool valid0 = (qRow0 < batch_size) && (pos0 >= 0) && (pos0 < max_seq_len);
    bool valid1 = (qRow1 < batch_size) && (pos1 >= 0) && (pos1 < max_seq_len);

    int h_kv = h / (n_heads_q / n_heads_kv);
    size_t kvHeadBase = (size_t)h_kv * max_seq_len * 128;

    int maxEnd = chunk_start_pos + min(batch_size, q0 + 64);
    int maxBlockKv = min(max_seq_len, maxEnd);
    if (maxBlockKv <= 0) return;

    __shared__ __align__(16) half sK[32][136];
    __shared__ __align__(16) half sV[32][136];

    // Load warp's 16x128 FP32 Q tile directly into 8 m16n8k16 FP16 A-fragments (32 uint32 regs)
    uint32_t qReg[8][4];
    size_t qOff0 = ((size_t)qRow0 * n_heads_q + h) * 128;
    size_t qOff1 = ((size_t)qRow1 * n_heads_q + h) * 128;
    #pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        int dA = ks * 16 + tInG * 2;
        if (valid0) {
            float2 v0a = __ldg((const float2*)(q_batch + qOff0 + dA));
            float2 v0b = __ldg((const float2*)(q_batch + qOff0 + dA + 8));
            __half2 h0a = __float22half2_rn(v0a);
            __half2 h0b = __float22half2_rn(v0b);
            memcpy(&qReg[ks][0], &h0a, sizeof(uint32_t));
            memcpy(&qReg[ks][2], &h0b, sizeof(uint32_t));
        } else {
            qReg[ks][0] = 0u;
            qReg[ks][2] = 0u;
        }
        if (valid1) {
            float2 v1a = __ldg((const float2*)(q_batch + qOff1 + dA));
            float2 v1b = __ldg((const float2*)(q_batch + qOff1 + dA + 8));
            __half2 h1a = __float22half2_rn(v1a);
            __half2 h1b = __float22half2_rn(v1b);
            memcpy(&qReg[ks][1], &h1a, sizeof(uint32_t));
            memcpy(&qReg[ks][3], &h1b, sizeof(uint32_t));
        } else {
            qReg[ks][1] = 0u;
            qReg[ks][3] = 0u;
        }
    }

    float oAcc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; j++)
        #pragma unroll
        for (int r = 0; r < 4; r++)
            oAcc[j][r] = 0.0f;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    const float scaleLog2e = attn_scale * 1.4426950408889634f;

    int ldColBase = (lane >= 16) ? 8 : 0;
    int ldRowBase = ((lane & 8) != 0 ? 8 : 0) + (lane & 7);

    for (int p0 = 0; p0 < maxBlockKv; p0 += 32) {
        int cnt = min(32, maxBlockKv - p0);
        int ldD = lane * 4;
        #pragma unroll
        for (int u = warp; u < 32; u += 4) {
            if (u < cnt) {
                size_t kvOff = kvHeadBase + (size_t)(p0 + u) * 128 + ldD;
                *((uint2*)&sK[u][ldD]) = __ldg((const uint2*)(k_cache + kvOff));
                *((uint2*)&sV[u][ldD]) = __ldg((const uint2*)(v_cache + kvOff));
            } else {
                *((uint2*)&sK[u][ldD]) = make_uint2(0u, 0u);
                *((uint2*)&sV[u][ldD]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (__any_sync(0xFFFFFFFFu, valid0 || valid1)) {
            float s[4][4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                s[j][0] = 0.0f; s[j][1] = 0.0f; s[j][2] = 0.0f; s[j][3] = 0.0f;
            }

            // 1. S = Q * K^T (16 x 32 via m16n8k16)
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                int dK = ks * 16 + tInG * 2;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int kvRow = j * 8 + groupID;
                    uint32_t b0 = *((const uint32_t*)&sK[kvRow][dK]);
                    uint32_t b1 = *((const uint32_t*)&sK[kvRow][dK + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(s[j][0]), "+f"(s[j][1]), "+f"(s[j][2]), "+f"(s[j][3])
                        : "r"(qReg[ks][0]), "r"(qReg[ks][1]), "r"(qReg[ks][2]), "r"(qReg[ks][3]),
                          "r"(b0), "r"(b1));
                }
            }

            // 2. Causal mask + branch-free base-2 online softmax over 32 KV columns
            float mx0 = -1e30f;
            float mx1 = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int kv0 = p0 + j * 8 + tInG * 2;
                int kv1 = kv0 + 1;
                float a00 = (valid0 && kv0 < p0 + cnt && kv0 <= pos0) ? (s[j][0] * scaleLog2e) : -1e30f;
                float a01 = (valid0 && kv1 < p0 + cnt && kv1 <= pos0) ? (s[j][1] * scaleLog2e) : -1e30f;
                float a10 = (valid1 && kv0 < p0 + cnt && kv0 <= pos1) ? (s[j][2] * scaleLog2e) : -1e30f;
                float a11 = (valid1 && kv1 < p0 + cnt && kv1 <= pos1) ? (s[j][3] * scaleLog2e) : -1e30f;
                s[j][0] = a00; s[j][1] = a01; s[j][2] = a10; s[j][3] = a11;
                mx0 = fmaxf(mx0, fmaxf(a00, a01));
                mx1 = fmaxf(mx1, fmaxf(a10, a11));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));

            bool act0 = (mx0 > -1e20f);
            float m_new0 = act0 ? fmaxf(m0, mx0) : m0;
            float alpha0 = (act0 && l0 > 0.0f) ? exp2f(m0 - m_new0) : (act0 ? 0.0f : 1.0f);
            float rsum0 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float e0 = (act0 && s[j][0] > -1e20f) ? exp2f(s[j][0] - m_new0) : 0.0f;
                float e1 = (act0 && s[j][1] > -1e20f) ? exp2f(s[j][1] - m_new0) : 0.0f;
                s[j][0] = e0;
                s[j][1] = e1;
                rsum0 += e0 + e1;
            }
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
            l0 = l0 * alpha0 + rsum0;
            m0 = m_new0;

            bool act1 = (mx1 > -1e20f);
            float m_new1 = act1 ? fmaxf(m1, mx1) : m1;
            float alpha1 = (act1 && l1 > 0.0f) ? exp2f(m1 - m_new1) : (act1 ? 0.0f : 1.0f);
            float rsum1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float e2 = (act1 && s[j][2] > -1e20f) ? exp2f(s[j][2] - m_new1) : 0.0f;
                float e3 = (act1 && s[j][3] > -1e20f) ? exp2f(s[j][3] - m_new1) : 0.0f;
                s[j][2] = e2;
                s[j][3] = e3;
                rsum1 += e2 + e3;
            }
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
            l1 = l1 * alpha1 + rsum1;
            m1 = m_new1;

            // Rescale O accumulators and pack P directly into FP16 A-fragments (zero SMEM roundtrip)
            #pragma unroll
            for (int n = 0; n < 16; n++) {
                oAcc[n][0] *= alpha0;
                oAcc[n][1] *= alpha0;
                oAcc[n][2] *= alpha1;
                oAcc[n][3] *= alpha1;
            }

            uint32_t pA[2][4];
            #pragma unroll
            for (int kh = 0; kh < 2; kh++) {
                __half2 h01 = __halves2half2(__float2half_rn(s[kh * 2 + 0][0]), __float2half_rn(s[kh * 2 + 0][1]));
                __half2 h23 = __halves2half2(__float2half_rn(s[kh * 2 + 0][2]), __float2half_rn(s[kh * 2 + 0][3]));
                __half2 h45 = __halves2half2(__float2half_rn(s[kh * 2 + 1][0]), __float2half_rn(s[kh * 2 + 1][1]));
                __half2 h67 = __halves2half2(__float2half_rn(s[kh * 2 + 1][2]), __float2half_rn(s[kh * 2 + 1][3]));
                memcpy(&pA[kh][0], &h01, sizeof(uint32_t));
                memcpy(&pA[kh][1], &h23, sizeof(uint32_t));
                memcpy(&pA[kh][2], &h45, sizeof(uint32_t));
                memcpy(&pA[kh][3], &h67, sizeof(uint32_t));
            }

            // 3. O += P * V (16 x 128 in 8 pairs of n8 tiles using hardware ldmatrix.x4.trans)
            #pragma unroll
            for (int nPair = 0; nPair < 8; nPair++) {
                int nBase = nPair * 16;
                #pragma unroll
                for (int kh = 0; kh < 2; kh++) {
                    uint32_t sAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[kh * 16 + ldRowBase][nBase + ldColBase]));
                    uint32_t vb0, vb1, vb2, vb3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                        : "r"(sAddr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(oAcc[nPair * 2 + 0][0]), "+f"(oAcc[nPair * 2 + 0][1]),
                          "+f"(oAcc[nPair * 2 + 0][2]), "+f"(oAcc[nPair * 2 + 0][3])
                        : "r"(pA[kh][0]), "r"(pA[kh][1]), "r"(pA[kh][2]), "r"(pA[kh][3]),
                          "r"(vb0), "r"(vb1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(oAcc[nPair * 2 + 1][0]), "+f"(oAcc[nPair * 2 + 1][1]),
                          "+f"(oAcc[nPair * 2 + 1][2]), "+f"(oAcc[nPair * 2 + 1][3])
                        : "r"(pA[kh][0]), "r"(pA[kh][1]), "r"(pA[kh][2]), "r"(pA[kh][3]),
                          "r"(vb2), "r"(vb3));
                }
            }
        }
        __syncthreads();
    }

    float invL0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float invL1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (valid0) {
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            int d0 = n * 8 + tInG * 2;
            float2 outv = make_float2(oAcc[n][0] * invL0, oAcc[n][1] * invL0);
            *((float2*)(attn_out_batch + qOff0 + d0)) = outv;
        }
    }
    if (valid1) {
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            int d0 = n * 8 + tInG * 2;
            float2 outv = make_float2(oAcc[n][2] * invL1, oAcc[n][3] * invL1);
            *((float2*)(attn_out_batch + qOff1 + d0)) = outv;
        }
    }
#else
    (void)q_batch; (void)k_cache; (void)v_cache; (void)attn_out_batch;
    (void)n_heads_q; (void)n_heads_kv; (void)head_dim; (void)max_seq_len;
    (void)chunk_start_pos; (void)batch_size; (void)attn_scale;
#endif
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

// =========================================================================
// 9z. Extended GQA Attention Kernels with Attention Sinks & Sliding Window
// =========================================================================
__device__ __forceinline__ void attention_gqa_ext_impl(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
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

    float m = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    float l = (attn_sinks != nullptr) ? 1.0f : 0.0f;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    for (int t = t_start; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * k_cache[kv_base + d];
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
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

__global__ void attention_gqa_ext_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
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
    attention_gqa_ext_impl(q, k_cache, v_cache, attn_out, attn_sinks, n_heads_q, n_heads_kv, head_dim, max_seq_len, pos, sliding_window, attn_scale);
}

__global__ void attention_gqa_ext_dpos(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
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
    attention_gqa_ext_impl(q, k_cache, v_cache, attn_out, attn_sinks, n_heads_q, n_heads_kv, head_dim, max_seq_len, *d_pos, sliding_window, attn_scale);
}

__device__ __forceinline__ void attention_gqa_f16_ext_impl(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    if (head_dim <= 128 && (blockDim.x == 128 || blockDim.x == 256)) {
        int num_warps = blockDim.x >> 5;
        int warp_id = tid >> 5;
        int lane_id = tid & 31;

        __shared__ float s_m[8];
        __shared__ float s_l[8];
        __shared__ float s_acc[8][128];

        float q_reg[4];
        float acc[4];
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane_id + c * 32;
            q_reg[c] = (d < head_dim) ? q[(size_t)h * head_dim + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m = -1e30f;
        float l = 0.0f;

        for (int t = t_start + warp_id; t <= pos; t += num_warps) {
            size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
            float dot_part = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int d = lane_id + c * 32;
                if (d < head_dim) {
                    dot_part = fmaf(q_reg[c], __half2float(k_cache[kv_base + d]), dot_part);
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
            alpha = glacier_subwarp_shfl(alpha, 0, WARP_SIZE);
            w_t = glacier_subwarp_shfl(w_t, 0, WARP_SIZE);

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
            if (d < head_dim) s_acc[warp_id][d] = acc[c];
        }
        __syncthreads();

        if (tid < head_dim) {
            float m_all = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
            for (int w = 0; w < num_warps; w++) {
                if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
            }
            float num = 0.0f;
            float den = (attn_sinks != nullptr) ? expf(attn_sinks[h] - m_all) : 0.0f;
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

    float m = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    float l = (attn_sinks != nullptr) ? 1.0f : 0.0f;

    for (int t = t_start; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * __half2float(k_cache[kv_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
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

__global__ void attention_gqa_f16_ext(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    attention_gqa_f16_ext_impl(q, k_cache, v_cache, attn_out, attn_sinks, n_heads_q, n_heads_kv, head_dim, max_seq_len, pos, sliding_window, attn_scale);
}

__global__ void attention_gqa_f16_ext_dpos(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    attention_gqa_f16_ext_impl(q, k_cache, v_cache, attn_out, attn_sinks, n_heads_q, n_heads_kv, head_dim, max_seq_len, *d_pos, sliding_window, attn_scale);
}

__global__ void attention_gqa_batch_ext(
    const float* __restrict__ q_batch,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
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
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size) return;

    int pos = chunk_start_pos + b;
    if (pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q_batch[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    float l = (attn_sinks != nullptr) ? 1.0f : 0.0f;

    for (int t = t_start; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * k_cache[kv_base + d];
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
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

__global__ void attention_gqa_batch_f16_ext(
    const float* __restrict__ q_batch,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size) return;

    int pos = chunk_start_pos + b;
    if (pos < 0 || pos >= max_seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q_batch[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    float l = (attn_sinks != nullptr) ? 1.0f : 0.0f;

    for (int t = t_start; t <= pos; t++) {
        size_t kv_base = ((size_t)h_kv * max_seq_len + t) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * __half2float(k_cache[kv_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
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

} // extern "C"
