// Glacier.Inference High-Performance CUDA Kernels
// PagedAttention, Training Backward/Forward, Bidirectional, Cross Attention & 3D RoPE
#pragma once

#include "common.cuh"

#ifndef MAX_ATTN_CHUNKS
#define MAX_ATTN_CHUNKS 16
#endif

extern "C" {

// =========================================================================
// 9p. PagedAttention FP16 GQA Single-Token Kernel
// Pool layout: [num_blocks, num_layers, n_heads_kv, block_size, dim]
// =========================================================================
__global__ void paged_attention_gqa_f16_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || block_size <= 0) return;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_base = head_slot * head_dim;
        size_t v_base = head_slot * v_head_dim;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * __half2float(k_pool[k_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * __half2float(v_pool[v_base + d]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * v_head_dim + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 9q. PagedAttention FP16 GQA Batched Prefill Kernel
// 2D grid: blockIdx.x = h (0..n_heads_q - 1), blockIdx.y = b (0..batch_size - 1)
// =========================================================================
__global__ void paged_attention_gqa_batch_f16_kernel(
    const float* __restrict__ q_batch,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
    float* __restrict__ attn_out_batch,
    const int* __restrict__ block_table,
    int start_pos,
    int batch_size,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size || block_size <= 0) return;

    int pos = start_pos + b;
    if (pos < 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    size_t out_base = ((size_t)b * n_heads_q + h) * v_head_dim;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_base = head_slot * head_dim;
        size_t v_base = head_slot * v_head_dim;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * __half2float(k_pool[k_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * __half2float(v_pool[v_base + d]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[out_base + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 9r. PagedAttention Q4_0 GQA Single-Token Kernel
// Pool layout: [num_blocks, num_layers, n_heads_kv, block_size, blocks_per_head]
// =========================================================================
__global__ void paged_attention_gqa_q4_0_kernel(
    const float* __restrict__ q,
    const BlockQ4_0* __restrict__ k_pool,
    const BlockQ4_0* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || block_size <= 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_blk_base = head_slot * k_blocks_per_head;
        size_t v_blk_base = head_slot * v_blocks_per_head;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* k_blk = &k_pool[k_blk_base + blk];
            float k_d = __half2float(k_blk->d);
            int q_nib = (k_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            dot_part += q_reg[c] * (k_d * (float)(q_nib - 8));
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* v_blk = &v_pool[v_blk_base + blk];
            float v_d = __half2float(v_blk->d);
            int q_nib = (v_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            acc[c] = acc[c] * alpha + w_t * (v_d * (float)(q_nib - 8));
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * v_head_dim + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 9s. PagedAttention Q4_0 GQA Batched Prefill Kernel
// 2D grid: blockIdx.x = h (0..n_heads_q - 1), blockIdx.y = b (0..batch_size - 1)
// =========================================================================
__global__ void paged_attention_gqa_batch_q4_0_kernel(
    const float* __restrict__ q_batch,
    const BlockQ4_0* __restrict__ k_pool,
    const BlockQ4_0* __restrict__ v_pool,
    float* __restrict__ attn_out_batch,
    const int* __restrict__ block_table,
    int start_pos,
    int batch_size,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size || block_size <= 0) return;

    int pos = start_pos + b;
    if (pos < 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    size_t out_base = ((size_t)b * n_heads_q + h) * v_head_dim;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_blk_base = head_slot * k_blocks_per_head;
        size_t v_blk_base = head_slot * v_blocks_per_head;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* k_blk = &k_pool[k_blk_base + blk];
            float k_d = __half2float(k_blk->d);
            int q_nib = (k_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            dot_part += q_reg[c] * (k_d * (float)(q_nib - 8));
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* v_blk = &v_pool[v_blk_base + blk];
            float v_d = __half2float(v_blk->d);
            int q_nib = (v_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            acc[c] = acc[c] * alpha + w_t * (v_d * (float)(q_nib - 8));
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[out_base + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 9t. PagedAttention Q8_0 GQA Single-Token Kernel
// =========================================================================
__global__ void paged_attention_gqa_q8_0_kernel(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
    float* __restrict__ attn_out,
    const int* __restrict__ block_table,
    int pos,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || block_size <= 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_blk_base = head_slot * k_blocks_per_head;
        size_t v_blk_base = head_slot * v_blocks_per_head;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ8_0* k_blk = &k_pool[k_blk_base + blk];
            dot_part += q_reg[c] * (__half2float(k_blk->d) * (float)k_blk->qs[elem]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ8_0* v_blk = &v_pool[v_blk_base + blk];
            acc[c] = acc[c] * alpha + w_t * (__half2float(v_blk->d) * (float)v_blk->qs[elem]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * v_head_dim + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 9u. PagedAttention Q8_0 GQA Batched Prefill Kernel
// 2D grid: blockIdx.x = h (0..n_heads_q - 1), blockIdx.y = b (0..batch_size - 1)
// =========================================================================
__global__ void paged_attention_gqa_batch_q8_0_kernel(
    const float* __restrict__ q_batch,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
    float* __restrict__ attn_out_batch,
    const int* __restrict__ block_table,
    int start_pos,
    int batch_size,
    int layer,
    int num_layers,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size || block_size <= 0) return;

    int pos = start_pos + b;
    if (pos < 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    size_t out_base = ((size_t)b * n_heads_q + h) * v_head_dim;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_blk_base = head_slot * k_blocks_per_head;
        size_t v_blk_base = head_slot * v_blocks_per_head;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ8_0* k_blk = &k_pool[k_blk_base + blk];
            dot_part += q_reg[c] * (__half2float(k_blk->d) * (float)k_blk->qs[elem]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ8_0* v_blk = &v_pool[v_blk_base + blk];
            acc[c] = acc[c] * alpha + w_t * (__half2float(v_blk->d) * (float)v_blk->qs[elem]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[out_base + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 9v. Extended PagedAttention Kernels (Attention Sinks + Sliding Window + Split-KV)
// =========================================================================
__device__ __forceinline__ void paged_attention_gqa_f16_ext_impl(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || block_size <= 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    if (head_dim <= 128 && v_head_dim == head_dim && (blockDim.x == 128 || blockDim.x == 256)) {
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
            int logical_block = t / block_size;
            int offset_in_block = t % block_size;
            int phys_block = block_table[logical_block];
            if (phys_block < 0) continue;

            size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
            size_t kv_base = head_slot * head_dim;

            float dot_part = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int d = lane_id + c * 32;
                if (d < head_dim) {
                    dot_part = fmaf(q_reg[c], __half2float(k_pool[kv_base + d]), dot_part);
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
                float v_val = (d < head_dim) ? __half2float(v_pool[kv_base + d]) : 0.0f;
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
            attn_out[(size_t)h * v_head_dim + tid] = (den > 0.0f) ? (num / den) : 0.0f;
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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_base = head_slot * head_dim;
        size_t v_base = head_slot * v_head_dim;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * __half2float(k_pool[k_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * __half2float(v_pool[v_base + d]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * v_head_dim + d] = acc[c] * inv_l;
    }
}

__global__ void paged_attention_gqa_f16_ext_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    paged_attention_gqa_f16_ext_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, v_head_dim, block_size, attn_scale);
}

__global__ void paged_attention_gqa_f16_ext_dpos(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    paged_attention_gqa_f16_ext_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, *d_pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, v_head_dim, block_size, attn_scale);
}

__global__ void paged_attention_gqa_batch_f16_ext_kernel(
    const float* __restrict__ q_batch,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size || block_size <= 0) return;

    int pos = start_pos + b;
    if (pos < 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    size_t out_base = ((size_t)b * n_heads_q + h) * v_head_dim;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_base = head_slot * head_dim;
        size_t v_base = head_slot * v_head_dim;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * __half2float(k_pool[k_base + d]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * __half2float(v_pool[v_base + d]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[out_base + d] = acc[c] * inv_l;
    }
}

__device__ __forceinline__ void paged_attention_gqa_q8_0_ext_impl(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || block_size <= 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    if (head_dim <= 128 && v_head_dim == head_dim && (blockDim.x == 128 || blockDim.x == 256)) {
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
            int logical_block = t / block_size;
            int offset_in_block = t % block_size;
            int phys_block = block_table[logical_block];
            if (phys_block < 0) continue;

            size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
            size_t kv_blk_base = head_slot * k_blocks_per_head;

            float dot_part = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                if (c < k_blocks_per_head) {
                    const BlockQ8_0* k_blk = &k_pool[kv_blk_base + c];
                    dot_part = fmaf(q_reg[c], __half2float(k_blk->d) * (float)k_blk->qs[lane_id], dot_part);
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
                if (c < k_blocks_per_head) {
                    const BlockQ8_0* v_blk = &v_pool[kv_blk_base + c];
                    float v_val = __half2float(v_blk->d) * (float)v_blk->qs[lane_id];
                    acc[c] = fmaf(w_t, v_val, acc[c] * alpha);
                }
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
            attn_out[(size_t)h * v_head_dim + tid] = (den > 0.0f) ? (num / den) : 0.0f;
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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_blk_base = head_slot * k_blocks_per_head;
        size_t v_blk_base = head_slot * v_blocks_per_head;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ8_0* k_blk = &k_pool[k_blk_base + blk];
            dot_part += q_reg[c] * (__half2float(k_blk->d) * (float)k_blk->qs[elem]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ8_0* v_blk = &v_pool[v_blk_base + blk];
            acc[c] = acc[c] * alpha + w_t * (__half2float(v_blk->d) * (float)v_blk->qs[elem]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * v_head_dim + d] = acc[c] * inv_l;
    }
}

__global__ void paged_attention_gqa_q8_0_ext_kernel(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    paged_attention_gqa_q8_0_ext_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, v_head_dim, block_size, attn_scale);
}

__global__ void paged_attention_gqa_q8_0_ext_dpos(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    paged_attention_gqa_q8_0_ext_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, *d_pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, v_head_dim, block_size, attn_scale);
}

__global__ void paged_attention_gqa_batch_q8_0_ext_kernel(
    const float* __restrict__ q_batch,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size || block_size <= 0) return;

    int pos = start_pos + b;
    if (pos < 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    size_t out_base = ((size_t)b * n_heads_q + h) * v_head_dim;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_blk_base = head_slot * k_blocks_per_head;
        size_t v_blk_base = head_slot * v_blocks_per_head;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ8_0* k_blk = &k_pool[k_blk_base + blk];
            dot_part += q_reg[c] * (__half2float(k_blk->d) * (float)k_blk->qs[elem]);
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ8_0* v_blk = &v_pool[v_blk_base + blk];
            acc[c] = acc[c] * alpha + w_t * (__half2float(v_blk->d) * (float)v_blk->qs[elem]);
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[out_base + d] = acc[c] * inv_l;
    }
}

__device__ __forceinline__ void paged_attention_gqa_q4_0_ext_impl(
    const float* __restrict__ q,
    const BlockQ4_0* __restrict__ k_pool,
    const BlockQ4_0* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    if (h >= n_heads_q || pos < 0 || block_size <= 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_blk_base = head_slot * k_blocks_per_head;
        size_t v_blk_base = head_slot * v_blocks_per_head;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* k_blk = &k_pool[k_blk_base + blk];
            float k_d = __half2float(k_blk->d);
            int q_nib = (k_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            dot_part += q_reg[c] * (k_d * (float)(q_nib - 8));
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* v_blk = &v_pool[v_blk_base + blk];
            float v_d = __half2float(v_blk->d);
            int q_nib = (v_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            acc[c] = acc[c] * alpha + w_t * (v_d * (float)(q_nib - 8));
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[(size_t)h * v_head_dim + d] = acc[c] * inv_l;
    }
}

__global__ void paged_attention_gqa_q4_0_ext_kernel(
    const float* __restrict__ q,
    const BlockQ4_0* __restrict__ k_pool,
    const BlockQ4_0* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    paged_attention_gqa_q4_0_ext_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, v_head_dim, block_size, attn_scale);
}

__global__ void paged_attention_gqa_q4_0_ext_dpos(
    const float* __restrict__ q,
    const BlockQ4_0* __restrict__ k_pool,
    const BlockQ4_0* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    paged_attention_gqa_q4_0_ext_impl(q, k_pool, v_pool, attn_out, block_table, attn_sinks, *d_pos, sliding_window, layer, num_layers, n_heads_q, n_heads_kv, head_dim, v_head_dim, block_size, attn_scale);
}

__global__ void paged_attention_gqa_batch_q4_0_ext_kernel(
    const float* __restrict__ q_batch,
    const BlockQ4_0* __restrict__ k_pool,
    const BlockQ4_0* __restrict__ v_pool,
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
    int v_head_dim,
    int block_size,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads_q || b >= batch_size || block_size <= 0) return;

    int pos = start_pos + b;
    if (pos < 0) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int k_blocks_per_head = (head_dim + 31) >> 5;
    int v_blocks_per_head = (v_head_dim + 31) >> 5;
    int t_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    size_t q_base = ((size_t)b * n_heads_q + h) * head_dim;
    size_t out_base = ((size_t)b * n_heads_q + h) * v_head_dim;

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
        int logical_block = t / block_size;
        int offset_in_block = t % block_size;
        int phys_block = block_table[logical_block];
        if (phys_block < 0) continue;

        size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
        size_t k_blk_base = head_slot * k_blocks_per_head;
        size_t v_blk_base = head_slot * v_blocks_per_head;

        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* k_blk = &k_pool[k_blk_base + blk];
            float k_d = __half2float(k_blk->d);
            int q_nib = (k_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            dot_part += q_reg[c] * (k_d * (float)(q_nib - 8));
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;
        float m_new = fmaxf(m, s_t);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            int blk = d >> 5;
            int elem = d & 31;
            const BlockQ4_0* v_blk = &v_pool[v_blk_base + blk];
            float v_d = __half2float(v_blk->d);
            int q_nib = (v_blk->qs[elem & 15] >> ((elem >> 4) << 2)) & 0x0F;
            acc[c] = acc[c] * alpha + w_t * (v_d * (float)(q_nib - 8));
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < v_head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out_batch[out_base + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 9w. Flash-Tiled PagedAttention Batched Prefill Kernels (FP16 & Q8_0)
// Eliminates the O(N^2) uncoalesced KV L2-thrash cliff at 8K-36K context:
//   - 256 threads = 8 warps = TILE_Q = 8 query tokens per block (grid.x = n_heads_q, grid.y = ceil(batch/8))
//   - Cooperatively loads & dequantizes each physical KV block (<= 16 tokens) ONCE into shared memory
//     s_K[16][128] + s_V[16][128] (16 KiB) with 100% coalesced loads and 1 barrier per 16 tokens
//   - Warp-only shuffle reductions (0 block barriers per token!) + full attn_sinks & sliding_window support
// =========================================================================
__global__ void paged_attention_gqa_batch_f16_flash_kernel(
    const float* __restrict__ q_batch,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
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
    int h = blockIdx.x;
    int b0 = blockIdx.y * 8;
    if (h >= n_heads_q || b0 >= batch_size || block_size <= 0 || block_size > 16 || head_dim > 128) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    int b = b0 + warp_id;
    int pos_b = start_pos + b;
    bool valid_b = (b < batch_size && pos_b >= 0);
    int t_start_b = (sliding_window > 0 && pos_b >= sliding_window) ? (pos_b - sliding_window + 1) : 0;

    float q_reg[4];
    float acc[4];
    size_t q_base = valid_b ? (((size_t)b * n_heads_q + h) * head_dim) : 0;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = lane_id + c * 32;
        q_reg[c] = (valid_b && d < head_dim) ? q_batch[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    float l = (attn_sinks != nullptr) ? 1.0f : 0.0f;

    int b_last = min(batch_size - 1, b0 + 7);
    int min_pos = start_pos + b0;
    int max_pos = start_pos + b_last;
    if (max_pos < 0) return;

    int block_t_min = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    int lb_start = block_t_min / block_size;
    int lb_end = max_pos / block_size;
    int kv_elems = block_size * head_dim;

    __shared__ float s_K[16][128];
    __shared__ float s_V[16][128];

    for (int lb = lb_start; lb <= lb_end; lb++) {
        int phys_block = block_table[lb];
        if (phys_block < 0) continue;

        size_t blk_head_base = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size;
        for (int idx = tid; idx < kv_elems; idx += 256) {
            int j = idx / head_dim;
            int d = idx - j * head_dim;
            size_t elem_off = (blk_head_base + j) * head_dim + d;
            s_K[j][d] = __half2float(k_pool[elem_off]);
            s_V[j][d] = __half2float(v_pool[elem_off]);
        }
        __syncthreads();

        if (valid_b) {
            int t_base = lb * block_size;
            int j_lo = max(0, t_start_b - t_base);
            int j_hi = min(block_size - 1, pos_b - t_base);
            for (int j = j_lo; j <= j_hi; j++) {
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    int d = lane_id + c * 32;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[c], s_K[j][d], dot);
                    }
                }
                float s_t = attn_warp_allreduce_sum(dot) * attn_scale;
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
                    if (d < head_dim) {
                        acc[c] = fmaf(w_t, s_V[j][d], acc[c] * alpha);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_b) {
        float inv_l = (lane_id == 0 && l > 0.0f) ? (1.0f / l) : 0.0f;
        inv_l = glacier_subwarp_shfl(inv_l, 0, WARP_SIZE);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane_id + c * 32;
            if (d < head_dim) {
                attn_out_batch[q_base + d] = acc[c] * inv_l;
            }
        }
    }
}

__global__ void paged_attention_gqa_batch_q8_0_flash_kernel(
    const float* __restrict__ q_batch,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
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
    int h = blockIdx.x;
    int b0 = blockIdx.y * 8;
    if (h >= n_heads_q || b0 >= batch_size || block_size <= 0 || block_size > 16 || head_dim > 128) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;
    int k_blocks_per_head = (head_dim + 31) >> 5;

    int b = b0 + warp_id;
    int pos_b = start_pos + b;
    bool valid_b = (b < batch_size && pos_b >= 0);
    int t_start_b = (sliding_window > 0 && pos_b >= sliding_window) ? (pos_b - sliding_window + 1) : 0;

    float q_reg[4];
    float acc[4];
    size_t q_base = valid_b ? (((size_t)b * n_heads_q + h) * head_dim) : 0;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = lane_id + c * 32;
        q_reg[c] = (valid_b && d < head_dim) ? q_batch[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
    float l = (attn_sinks != nullptr) ? 1.0f : 0.0f;

    int b_last = min(batch_size - 1, b0 + 7);
    int min_pos = start_pos + b0;
    int max_pos = start_pos + b_last;
    if (max_pos < 0) return;

    int block_t_min = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    int lb_start = block_t_min / block_size;
    int lb_end = max_pos / block_size;
    int kv_elems = block_size * head_dim;

    __shared__ float s_K[16][128];
    __shared__ float s_V[16][128];

    for (int lb = lb_start; lb <= lb_end; lb++) {
        int phys_block = block_table[lb];
        if (phys_block < 0) continue;

        size_t blk_head_base = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size;
        for (int idx = tid; idx < kv_elems; idx += 256) {
            int j = idx / head_dim;
            int d = idx - j * head_dim;
            int qblk = d >> 5;
            int elem = d & 31;
            size_t slot_blk = (blk_head_base + j) * k_blocks_per_head + qblk;
            const BlockQ8_0* kb = &k_pool[slot_blk];
            const BlockQ8_0* vb = &v_pool[slot_blk];
            s_K[j][d] = __half2float(kb->d) * (float)kb->qs[elem];
            s_V[j][d] = __half2float(vb->d) * (float)vb->qs[elem];
        }
        __syncthreads();

        if (valid_b) {
            int t_base = lb * block_size;
            int j_lo = max(0, t_start_b - t_base);
            int j_hi = min(block_size - 1, pos_b - t_base);
            for (int j = j_lo; j <= j_hi; j++) {
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    int d = lane_id + c * 32;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[c], s_K[j][d], dot);
                    }
                }
                float s_t = attn_warp_allreduce_sum(dot) * attn_scale;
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
                    if (d < head_dim) {
                        acc[c] = fmaf(w_t, s_V[j][d], acc[c] * alpha);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_b) {
        float inv_l = (lane_id == 0 && l > 0.0f) ? (1.0f / l) : 0.0f;
        inv_l = glacier_subwarp_shfl(inv_l, 0, WARP_SIZE);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane_id + c * 32;
            if (d < head_dim) {
                attn_out_batch[q_base + d] = acc[c] * inv_l;
            }
        }
    }
}

// =========================================================================
// 9w-mma. Tensor Core FlashAttention-2 Paged Prefill (sm_80+, head_dim == 128, FP16 & Q8_0 KV)
// Dispatch: Grid = (n_heads_q, (batch_size + 63) / 64, 1), Block = 128 (4 warps x 16 Q tokens)
// Achieves 30-50x speedup on 8K-36K long-context prefill via mma.sync.m16n8k16 + ldmatrix.x4.trans.
// =========================================================================
__global__ void __launch_bounds__(128, 2) paged_attention_gqa_batch_f16_mma_kernel(
    const float* __restrict__ q_batch,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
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
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int h = (int)blockIdx.x;
    if (h >= n_heads_q || head_dim != 128 || block_size <= 0) return;

    int tid = (int)threadIdx.x; // 0..127
    int warp = tid >> 5;        // 0..3
    int lane = tid & 31;        // 0..31
    int groupID = lane >> 2;    // 0..7
    int tInG = lane & 3;        // 0..3

    int q0 = (int)blockIdx.y * 64;
    int qStart = q0 + warp * 16;
    int qRow0 = qStart + groupID;
    int qRow1 = qRow0 + 8;
    int pos0 = start_pos + qRow0;
    int pos1 = start_pos + qRow1;
    bool valid0 = (qRow0 < batch_size) && (pos0 >= 0);
    bool valid1 = (qRow1 < batch_size) && (pos1 >= 0);
    int tStart0 = (sliding_window > 0 && pos0 >= sliding_window) ? (pos0 - sliding_window + 1) : 0;
    int tStart1 = (sliding_window > 0 && pos1 >= sliding_window) ? (pos1 - sliding_window + 1) : 0;

    int h_kv = h / (n_heads_q / n_heads_kv);
    int maxBlockKv = start_pos + min(batch_size, q0 + 64);
    if (maxBlockKv <= 0) return;
    int minPosBlock = start_pos + q0;
    int pStart = (sliding_window > 0 && minPosBlock >= sliding_window) ? (minPosBlock - sliding_window + 1) : 0;
    pStart = (pStart / 32) * 32;

    __shared__ __align__(16) half sK[32][136];
    __shared__ __align__(16) half sV[32][136];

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

    const float log2e = 1.4426950408889634f;
    float m0 = (attn_sinks != nullptr) ? (attn_sinks[h] * log2e) : -1e30f;
    float l0 = (attn_sinks != nullptr) ? 1.0f : 0.0f;
    float m1 = m0;
    float l1 = l0;
    const float scaleLog2e = attn_scale * log2e;

    int ldColBase = (lane >= 16) ? 8 : 0;
    int ldRowBase = ((lane & 8) != 0 ? 8 : 0) + (lane & 7);

    for (int p0 = pStart; p0 < maxBlockKv; p0 += 32) {
        int cnt = min(32, maxBlockKv - p0);
        int ldD = lane * 4;
        #pragma unroll
        for (int u = warp; u < 32; u += 4) {
            if (u < cnt) {
                int t = p0 + u;
                int phys_block = block_table[t / block_size];
                if (phys_block >= 0) {
                    int offset_in_block = t % block_size;
                    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
                    size_t kvOff = head_slot * 128 + ldD;
                    *((uint2*)&sK[u][ldD]) = __ldg((const uint2*)(k_pool + kvOff));
                    *((uint2*)&sV[u][ldD]) = __ldg((const uint2*)(v_pool + kvOff));
                } else {
                    *((uint2*)&sK[u][ldD]) = make_uint2(0u, 0u);
                    *((uint2*)&sV[u][ldD]) = make_uint2(0u, 0u);
                }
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

            float mx0 = -1e30f;
            float mx1 = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int kv0 = p0 + j * 8 + tInG * 2;
                int kv1 = kv0 + 1;
                float a00 = (valid0 && kv0 < p0 + cnt && kv0 >= tStart0 && kv0 <= pos0) ? (s[j][0] * scaleLog2e) : -1e30f;
                float a01 = (valid0 && kv1 < p0 + cnt && kv1 >= tStart0 && kv1 <= pos0) ? (s[j][1] * scaleLog2e) : -1e30f;
                float a10 = (valid1 && kv0 < p0 + cnt && kv0 >= tStart1 && kv0 <= pos1) ? (s[j][2] * scaleLog2e) : -1e30f;
                float a11 = (valid1 && kv1 < p0 + cnt && kv1 >= tStart1 && kv1 <= pos1) ? (s[j][3] * scaleLog2e) : -1e30f;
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
            *((float2*)(attn_out_batch + qOff0 + d0)) = make_float2(oAcc[n][0] * invL0, oAcc[n][1] * invL0);
        }
    }
    if (valid1) {
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            int d0 = n * 8 + tInG * 2;
            *((float2*)(attn_out_batch + qOff1 + d0)) = make_float2(oAcc[n][2] * invL1, oAcc[n][3] * invL1);
        }
    }
#else
    (void)q_batch; (void)k_pool; (void)v_pool; (void)attn_out_batch;
    (void)block_table; (void)attn_sinks; (void)start_pos; (void)batch_size;
    (void)sliding_window; (void)layer; (void)num_layers; (void)n_heads_q;
    (void)n_heads_kv; (void)head_dim; (void)block_size; (void)attn_scale;
#endif
}

__global__ void __launch_bounds__(128, 2) paged_attention_gqa_batch_q8_0_mma_kernel(
    const float* __restrict__ q_batch,
    const BlockQ8_0* __restrict__ k_pool,
    const BlockQ8_0* __restrict__ v_pool,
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
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int h = (int)blockIdx.x;
    if (h >= n_heads_q || head_dim != 128 || block_size <= 0) return;

    int tid = (int)threadIdx.x; // 0..127
    int warp = tid >> 5;        // 0..3
    int lane = tid & 31;        // 0..31
    int groupID = lane >> 2;    // 0..7
    int tInG = lane & 3;        // 0..3

    int q0 = (int)blockIdx.y * 64;
    int qStart = q0 + warp * 16;
    int qRow0 = qStart + groupID;
    int qRow1 = qRow0 + 8;
    int pos0 = start_pos + qRow0;
    int pos1 = start_pos + qRow1;
    bool valid0 = (qRow0 < batch_size) && (pos0 >= 0);
    bool valid1 = (qRow1 < batch_size) && (pos1 >= 0);
    int tStart0 = (sliding_window > 0 && pos0 >= sliding_window) ? (pos0 - sliding_window + 1) : 0;
    int tStart1 = (sliding_window > 0 && pos1 >= sliding_window) ? (pos1 - sliding_window + 1) : 0;

    int h_kv = h / (n_heads_q / n_heads_kv);
    int maxBlockKv = start_pos + min(batch_size, q0 + 64);
    if (maxBlockKv <= 0) return;
    int minPosBlock = start_pos + q0;
    int pStart = (sliding_window > 0 && minPosBlock >= sliding_window) ? (minPosBlock - sliding_window + 1) : 0;
    pStart = (pStart / 32) * 32;

    __shared__ __align__(16) half sK[32][136];
    __shared__ __align__(16) half sV[32][136];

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

    const float log2e = 1.4426950408889634f;
    float m0 = (attn_sinks != nullptr) ? (attn_sinks[h] * log2e) : -1e30f;
    float l0 = (attn_sinks != nullptr) ? 1.0f : 0.0f;
    float m1 = m0;
    float l1 = l0;
    const float scaleLog2e = attn_scale * log2e;

    int ldColBase = (lane >= 16) ? 8 : 0;
    int ldRowBase = ((lane & 8) != 0 ? 8 : 0) + (lane & 7);
    int ldD = lane * 4;
    int qblk = ldD >> 5;
    int qelem = ldD & 31;

    for (int p0 = pStart; p0 < maxBlockKv; p0 += 32) {
        int cnt = min(32, maxBlockKv - p0);
        #pragma unroll
        for (int u = warp; u < 32; u += 4) {
            if (u < cnt) {
                int t = p0 + u;
                int phys_block = block_table[t / block_size];
                if (phys_block >= 0) {
                    int offset_in_block = t % block_size;
                    size_t head_slot = (((size_t)phys_block * num_layers + layer) * n_heads_kv + h_kv) * block_size + offset_in_block;
                    size_t slot_blk = head_slot * 4 + qblk;
                    const BlockQ8_0* kb = &k_pool[slot_blk];
                    const BlockQ8_0* vb = &v_pool[slot_blk];
                    float kd = __half2float(kb->d);
                    float vd = __half2float(vb->d);
                    __half2 kh0 = __floats2half2_rn(kd * (float)kb->qs[qelem + 0], kd * (float)kb->qs[qelem + 1]);
                    __half2 kh1 = __floats2half2_rn(kd * (float)kb->qs[qelem + 2], kd * (float)kb->qs[qelem + 3]);
                    __half2 vh0 = __floats2half2_rn(vd * (float)vb->qs[qelem + 0], vd * (float)vb->qs[qelem + 1]);
                    __half2 vh1 = __floats2half2_rn(vd * (float)vb->qs[qelem + 2], vd * (float)vb->qs[qelem + 3]);
                    uint2 kp, vp;
                    memcpy(&kp.x, &kh0, sizeof(uint32_t));
                    memcpy(&kp.y, &kh1, sizeof(uint32_t));
                    memcpy(&vp.x, &vh0, sizeof(uint32_t));
                    memcpy(&vp.y, &vh1, sizeof(uint32_t));
                    *((uint2*)&sK[u][ldD]) = kp;
                    *((uint2*)&sV[u][ldD]) = vp;
                } else {
                    *((uint2*)&sK[u][ldD]) = make_uint2(0u, 0u);
                    *((uint2*)&sV[u][ldD]) = make_uint2(0u, 0u);
                }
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

            float mx0 = -1e30f;
            float mx1 = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int kv0 = p0 + j * 8 + tInG * 2;
                int kv1 = kv0 + 1;
                float a00 = (valid0 && kv0 < p0 + cnt && kv0 >= tStart0 && kv0 <= pos0) ? (s[j][0] * scaleLog2e) : -1e30f;
                float a01 = (valid0 && kv1 < p0 + cnt && kv1 >= tStart0 && kv1 <= pos0) ? (s[j][1] * scaleLog2e) : -1e30f;
                float a10 = (valid1 && kv0 < p0 + cnt && kv0 >= tStart1 && kv0 <= pos1) ? (s[j][2] * scaleLog2e) : -1e30f;
                float a11 = (valid1 && kv1 < p0 + cnt && kv1 >= tStart1 && kv1 <= pos1) ? (s[j][3] * scaleLog2e) : -1e30f;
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
            *((float2*)(attn_out_batch + qOff0 + d0)) = make_float2(oAcc[n][0] * invL0, oAcc[n][1] * invL0);
        }
    }
    if (valid1) {
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            int d0 = n * 8 + tInG * 2;
            *((float2*)(attn_out_batch + qOff1 + d0)) = make_float2(oAcc[n][2] * invL1, oAcc[n][3] * invL1);
        }
    }
#else
    (void)q_batch; (void)k_pool; (void)v_pool; (void)attn_out_batch;
    (void)block_table; (void)attn_sinks; (void)start_pos; (void)batch_size;
    (void)sliding_window; (void)layer; (void)num_layers; (void)n_heads_q;
    (void)n_heads_kv; (void)head_dim; (void)block_size; (void)attn_scale;
#endif
}

// =========================================================================
// 9i. Training Causal GQA Attention Forward Kernel
// =========================================================================
__global__ void attention_causal_gqa_train_fwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    float* __restrict__ probs,
    int seq_len,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    float attn_scale
) {
    int h = blockIdx.x;
    int i = blockIdx.y;
    if (h >= n_heads_q || i >= seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    size_t q_base = ((size_t)i * n_heads_q + h) * head_dim;
    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    extern __shared__ float s_mem[];
    float* s_scores = s_mem + 4; // Preserves caller dynamic shared-memory offset (4 + seq_len floats)

    float m = -1e30f;
    float l = 0.0f;

    for (int j = 0; j <= i; j++) {
        size_t kv_base = ((size_t)j * n_heads_kv + h_kv) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * k[kv_base + d];
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        if (probs != nullptr && tid == 0) {
            s_scores[j] = s_t;
        }

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * v[kv_base + d];
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    __syncthreads();

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[q_base + d] = acc[c] * inv_l;
    }

    if (probs != nullptr) {
        for (int j = tid; j <= i; j += blockDim.x) {
            size_t p_offset = ((size_t)h * seq_len + i) * seq_len + j;
            probs[p_offset] = expf(s_scores[j] - m) * inv_l;
        }
        for (int j = i + 1 + tid; j < seq_len; j += blockDim.x) {
            size_t p_offset = ((size_t)h * seq_len + i) * seq_len + j;
            probs[p_offset] = 0.0f;
        }
    }
}

// =========================================================================
// 9j. Training Causal GQA Attention Backward Kernel: dQ and dS
// =========================================================================
__global__ void attention_causal_gqa_train_bwd_dq_ds(
    const float* __restrict__ d_out,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ probs,
    float* __restrict__ dq,
    float* __restrict__ ds_out,
    int seq_len,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    float attn_scale
) {
    int h = blockIdx.x;
    int i = blockIdx.y;
    if (h >= n_heads_q || i >= seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int h_kv = h / group_size;

    size_t out_base = ((size_t)i * n_heads_q + h) * head_dim;
    float dout_reg[MAX_ATTN_CHUNKS];
    float acc_dq[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        dout_reg[c] = (d < head_dim) ? d_out[out_base + d] : 0.0f;
        acc_dq[c] = 0.0f;
    }

    extern __shared__ float s_bwd_mem[];
    float* s_dp = s_bwd_mem + 4; // Preserves caller dynamic shared-memory offset

    // 1. Compute dP_{ij} = sum_d dOut_{id} * V_{jd} for j <= i
    for (int j = 0; j <= i; j++) {
        size_t kv_base = ((size_t)j * n_heads_kv + h_kv) * head_dim;
        float prod = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            prod += dout_reg[c] * v[kv_base + d];
        }
        float dp_j = block_reduce_sum(prod);
        if (tid == 0) {
            s_dp[j] = dp_j;
        }
    }
    __syncthreads();

    // 2. Compute dotPdP = sum_{j<=i} P_{ij} * dP_{ij}
    float my_dot = 0.0f;
    for (int j = tid; j <= i; j += blockDim.x) {
        size_t p_offset = ((size_t)h * seq_len + i) * seq_len + j;
        my_dot += probs[p_offset] * s_dp[j];
    }
    float dotPdP = block_reduce_sum(my_dot);

    // 3. Compute dS_{ij} and accumulate into dQ_{id} = sum_{j<=i} dS_{ij} * K_{jd}
    for (int j = 0; j <= i; j++) {
        size_t p_offset = ((size_t)h * seq_len + i) * seq_len + j;
        float p_val = probs[p_offset];
        float ds_val = p_val * (s_dp[j] - dotPdP) * attn_scale;

        if (tid == 0) {
            ds_out[p_offset] = ds_val;
        }

        size_t kv_base = ((size_t)j * n_heads_kv + h_kv) * head_dim;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc_dq[c] += ds_val * k[kv_base + d];
        }
    }

    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        dq[out_base + d] = acc_dq[c];
    }
}

// =========================================================================
// 9k. Training Causal GQA Attention Backward Kernel: dK and dV
// =========================================================================
__global__ void attention_causal_gqa_train_bwd_dk_dv(
    const float* __restrict__ q,
    const float* __restrict__ d_out,
    const float* __restrict__ probs,
    const float* __restrict__ ds_buf,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int seq_len,
    int n_heads_q,
    int n_heads_kv,
    int head_dim
) {
    int kv_h = blockIdx.x;
    int j = blockIdx.y;
    if (kv_h >= n_heads_kv || j >= seq_len) return;

    int tid = threadIdx.x;
    int group_size = n_heads_q / n_heads_kv;
    int start_h = kv_h * group_size;
    int end_h = start_h + group_size;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc_dk = 0.0f;
        float acc_dv = 0.0f;

        for (int h = start_h; h < end_h; h++) {
            for (int i = j; i < seq_len; i++) {
                size_t p_offset = ((size_t)h * seq_len + i) * seq_len + j;
                float ds_val = ds_buf[p_offset];
                float p_val = probs[p_offset];

                size_t q_offset = ((size_t)i * n_heads_q + h) * head_dim + d;
                acc_dk += ds_val * q[q_offset];
                acc_dv += p_val * d_out[q_offset];
            }
        }

        size_t kv_offset = ((size_t)j * n_heads_kv + kv_h) * head_dim + d;
        dk[kv_offset] = acc_dk;
        dv[kv_offset] = acc_dv;
    }
}

// =========================================================================
// 12. Bidirectional Full Multi-Head Self-Attention for Diffusion Transformers (FLUX.1 / SD3)
// =========================================================================
__global__ void attention_bidirectional_batch(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int n_heads,
    int head_dim,
    int num_tokens,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads || b >= num_tokens) return;

    int tid = threadIdx.x;
    size_t q_base = ((size_t)b * n_heads + h) * head_dim;

    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t < num_tokens; t++) {
        size_t kv_base = ((size_t)t * n_heads + h) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * k[kv_base + d];
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * v[kv_base + d];
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[q_base + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 13. Cross Multi-Head Attention for Wan 2.1 Video DiT
// =========================================================================
__global__ void attention_cross_batch(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int n_heads,
    int head_dim,
    int num_q_tokens,
    int num_kv_tokens,
    float attn_scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads || b >= num_q_tokens) return;

    int tid = threadIdx.x;
    size_t q_base = ((size_t)b * n_heads + h) * head_dim;

    float q_reg[MAX_ATTN_CHUNKS];
    float acc[MAX_ATTN_CHUNKS];
    #pragma unroll
    for (int c = 0; c < MAX_ATTN_CHUNKS; c++) {
        int d = tid + c * blockDim.x;
        q_reg[c] = (d < head_dim) ? q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t < num_kv_tokens; t++) {
        size_t kv_base = ((size_t)t * n_heads + h) * head_dim;
        float dot_part = 0.0f;
        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            dot_part += q_reg[c] * k[kv_base + d];
        }

        float s_t = block_reduce_sum(dot_part) * attn_scale;

        float m_new = fmaxf(m, s_t);
        float alpha = expf(m - m_new);
        float w_t = expf(s_t - m_new);

        for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
            acc[c] = acc[c] * alpha + w_t * v[kv_base + d];
        }
        l = l * alpha + w_t;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = tid, c = 0; d < head_dim && c < MAX_ATTN_CHUNKS; d += blockDim.x, c++) {
        attn_out[q_base + d] = acc[c] * inv_l;
    }
}

// =========================================================================
// 14. 3D Rotary Position Embedding (3D-RoPE) In-Place in GPU VRAM
// =========================================================================
__global__ void rope_3d_in_vram(
    float* __restrict__ qk,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int total_tokens,
    int n_heads,
    int head_dim
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int p = threadIdx.x; // 0..63

    if (t >= total_tokens || h >= n_heads || p >= 64) return;

    float c = rope_cos[(size_t)t * 64 + p];
    float s = rope_sin[(size_t)t * 64 + p];

    float2* qk2 = (float2*)qk;
    size_t pair_idx = ((size_t)t * n_heads + h) * 64 + p;
    float2 v = qk2[pair_idx];

    float2 res;
    res.x = v.x * c - v.y * s;
    res.y = v.x * s + v.y * c;

    qk2[pair_idx] = res;
}

// =========================================================================
// 15. Tiled Shared-Memory FlashAttention (Bidirectional & Cross)
// 32 query tokens per block (4 lanes/token x 32 = 128 threads), Bc=16 KV tile
// Static shared memory: 16 * 128 * 4 * 2 = 16 KiB (Wave32 + Wave64 HIP-clean)
// Requires head_dim <= 128 (uses 4-lane sub-warp butterfly XOR reduce, 0 barriers/dot)
// Grid: (n_heads, (num_q_tokens + 31) / 32, 1), Block: (128, 1, 1)
// =========================================================================
__device__ __forceinline__ void attention_flash_core(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int n_heads,
    int head_dim,
    int num_q_tokens,
    int num_kv_tokens,
    float attn_scale
) {
    constexpr int BR = 32;
    constexpr int BC = 16;
    constexpr int MAX_HD = 128;

    int h = blockIdx.x;
    int q_tile = blockIdx.y * BR;
    if (h >= n_heads || q_tile >= num_q_tokens) return;

    int tid = threadIdx.x;          // 0..127
    int q_local = tid >> 2;         // 0..31
    int lane4 = tid & 3;            // 0..3
    int q_tok = q_tile + q_local;
    bool q_valid = (q_tok < num_q_tokens);

    int hd = (head_dim <= MAX_HD) ? head_dim : MAX_HD;

    __shared__ float sK[BC][MAX_HD];
    __shared__ float sV[BC][MAX_HD];

    float q_reg[32];
    float acc[32];
    size_t q_base = ((size_t)(q_valid ? q_tok : 0) * n_heads + h) * head_dim;

    #pragma unroll
    for (int i = 0; i < 32; i++) {
        int d = lane4 + i * 4;
        q_reg[i] = (q_valid && d < hd) ? q[q_base + d] : 0.0f;
        acc[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    int hd_vec = (hd + 3) & ~3; // round up to multiple of 4 for loop bound
    for (int kv_tile = 0; kv_tile < num_kv_tokens; kv_tile += BC) {
        int tile_len = num_kv_tokens - kv_tile;
        if (tile_len > BC) tile_len = BC;

        // Cooperative load of BC x hd K/V tile into shared memory (128 threads)
        for (int idx = tid; idx < BC * hd; idx += 128) {
            int row = idx / hd;
            int col = idx - row * hd;
            if (row < tile_len) {
                size_t kv_off = ((size_t)(kv_tile + row) * n_heads + h) * head_dim + col;
                sK[row][col] = k[kv_off];
                sV[row][col] = v[kv_off];
            }
        }
        __syncthreads();

        for (int t = 0; t < tile_len; t++) {
            float dot = 0.0f;
            for (int d = lane4, i = 0; d < hd_vec && i < 32; d += 4, i++) {
                if (d < hd) dot = fmaf(q_reg[i], sK[t][d], dot);
            }
            dot += glacier_subwarp_shfl_xor(dot, 2, 4);
            dot += glacier_subwarp_shfl_xor(dot, 1, 4);
            float s_t = dot * attn_scale;

            float m_new = fmaxf(m, s_t);
            float alpha = expf(m - m_new);
            float w_t = expf(s_t - m_new);

            for (int d = lane4, i = 0; d < hd_vec && i < 32; d += 4, i++) {
                if (d < hd) acc[i] = fmaf(w_t, sV[t][d], acc[i] * alpha);
            }
            l = fmaf(l, alpha, w_t);
            m = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = lane4, i = 0; d < hd_vec && i < 32; d += 4, i++) {
            if (d < hd) attn_out[q_base + d] = acc[i] * inv_l;
        }
    }
}

__global__ void __launch_bounds__(128) attention_bidirectional_flash_batch(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int n_heads,
    int head_dim,
    int num_tokens,
    float attn_scale
) {
    attention_flash_core(q, k, v, attn_out, n_heads, head_dim, num_tokens, num_tokens, attn_scale);
}

__global__ void __launch_bounds__(128) attention_cross_flash_batch(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int n_heads,
    int head_dim,
    int num_q_tokens,
    int num_kv_tokens,
    float attn_scale
) {
    attention_flash_core(q, k, v, attn_out, n_heads, head_dim, num_q_tokens, num_kv_tokens, attn_scale);
}

} // extern "C"
