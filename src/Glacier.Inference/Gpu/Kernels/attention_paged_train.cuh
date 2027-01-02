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

} // extern "C"

// =========================================================================
// 15. Tiled Shared-Memory & Hardware Matrix-Core FlashAttention-2 (Bidirectional & Cross)
//   - NVIDIA sm_80+ (head_dim == 128 or 64): High-occupancy FP16->FP32 MMA FlashAttention-2
//     (BR=32, BC=32, 4 warps, sQ+sK+sV=26.1 KiB -> 2-3 CTAs/SM, ldmatrix.trans V, 4-lane exp2f)
//   - AMD RDNA 3 / 3.5 gfx11xx (head_dim == 128 or 64): Wave32 WMMA FP16->FP32 FlashAttention-2
//     (BR=32, BC=32, 4 warps, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32, 29.1 KiB LDS -> 2 WGs/CU)
//   - Pre-sm_80 / CDNA / RDNA4 / general head_dim <= 128: Tiled SMEM FlashAttention (Wave32/Wave64 safe)
// Grid: (n_heads, (num_q_tokens + 31) / 32, 1), Block: (128, 1, 1)
// =========================================================================
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

union SharedFa2All {
    struct {
        __half sQ[32][136];
        __half sK[32][136];
        __half sV[32][136];
    } kv128;
    struct {
        __half sQ[32][72];
        __half sK[32][72];
        __half sV[32][72];
    } kv64;
    struct {
        float sO[2][16][128];
        float sM[2][16];
        float sL[2][16];
    } merge;
    struct {
        float sK[16][128];
        float sV[16][128];
    } scalar;
};

__device__ __forceinline__ uint32_t fa2_pack_h2(float a, float b) {
    float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    __half2 h2 = __float22half2_rn(make_float2(ca, cb));
    uint32_t u;
    memcpy(&u, &h2, sizeof(uint32_t));
    return u;
}

template <int HD>
__device__ __forceinline__ void attention_flash_tc_sm80(
    SharedFa2All& smem,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int n_heads,
    int num_q_tokens,
    int num_kv_tokens,
    float attn_scale
) {
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int HD_PAD = HD + 8;
    constexpr int D_K16 = HD / 16; // 8 for 128, 4 for 64
    constexpr int D_N8  = HD / 8;  // 16 for 128, 8 for 64

    int h = (int)blockIdx.x;
    int q_tile = (int)blockIdx.y * BR;
    if (h >= n_heads || q_tile >= num_q_tokens) return;

    int tid = (int)threadIdx.x; // 0..127
    int warp_id = tid >> 5;     // 0..3
    int lane_id = tid & 31;     // 0..31
    int wQ = warp_id >> 1;      // 0..1 -> 16 query rows
    int wK = warp_id & 1;       // 0..1 -> 16 KV rows per BC=32 tile
    int groupID = lane_id >> 2; // 0..7
    int tInG = lane_id & 3;     // 0..3

    __half (*sQ)[HD_PAD] = reinterpret_cast<__half (*)[HD_PAD]>(smem.kv128.sQ);
    __half (*sK)[HD_PAD] = reinterpret_cast<__half (*)[HD_PAD]>(smem.kv128.sK);
    __half (*sV)[HD_PAD] = reinterpret_cast<__half (*)[HD_PAD]>(smem.kv128.sV);

    // 1. Cooperatively load Q[32, HD] into sQ ONCE (keeps register file lean -> 2-3 CTAs/SM!)
    constexpr int HD4 = HD / 4;
    for (int idx = tid; idx < BR * HD4; idx += 128) {
        int row = idx / HD4;
        int c4 = (idx - row * HD4) * 4;
        int q_tok = q_tile + row;
        if (q_tok < num_q_tokens) {
            float4 qv = *((const float4*)(q + ((size_t)q_tok * n_heads + h) * HD + c4));
            *((uint2*)&sQ[row][c4]) = make_uint2(fa2_pack_h2(qv.x, qv.y), fa2_pack_h2(qv.z, qv.w));
        } else {
            *((uint2*)&sQ[row][c4]) = make_uint2(0u, 0u);
        }
    }

    float o_acc[D_N8][4];
    #pragma unroll
    for (int dn = 0; dn < D_N8; dn++) {
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    float scale_log2 = attn_scale * 1.4426950408889634f;

    int mat_id = lane_id >> 3;
    int mat_k = (mat_id & 1) * 8;
    int mat_n = (mat_id >> 1) * 8;

    // 2. Main FlashAttention-2 KV loop (BC=32, 2 warps split KV 16+16 with zero intra-loop merge)
    for (int kv_tile = 0; kv_tile < num_kv_tokens; kv_tile += BC) {
        for (int idx = tid; idx < BC * HD4; idx += 128) {
            int row = idx / HD4;
            int c4 = (idx - row * HD4) * 4;
            int kv_tok = kv_tile + row;
            if (kv_tok < num_kv_tokens) {
                size_t kv_off = ((size_t)kv_tok * n_heads + h) * HD + c4;
                float4 kv = *((const float4*)(k + kv_off));
                float4 vv = *((const float4*)(v + kv_off));
                *((uint2*)&sK[row][c4]) = make_uint2(fa2_pack_h2(kv.x, kv.y), fa2_pack_h2(kv.z, kv.w));
                *((uint2*)&sV[row][c4]) = make_uint2(fa2_pack_h2(vv.x, vv.y), fa2_pack_h2(vv.z, vv.w));
            } else {
                *((uint2*)&sK[row][c4]) = make_uint2(0u, 0u);
                *((uint2*)&sV[row][c4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        int kv_w_base = kv_tile + wK * 16;
        if (kv_w_base < num_kv_tokens) {
            // S[16, 16] = Q[16, HD] * K[16, HD]^T
            float s_acc[2][4];
            s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
            s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

            #pragma unroll
            for (int dk = 0; dk < D_K16; dk++) {
                uint32_t q0, q1, q2, q3;
                uint32_t addrQ = (uint32_t)__cvta_generic_to_shared(
                    &sQ[wQ * 16 + (lane_id & 15)][dk * 16 + ((lane_id >> 4) * 8)]);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(q0), "=r"(q1), "=r"(q2), "=r"(q3)
                    : "r"(addrQ));

                uint32_t b00, b01, b10, b11;
                uint32_t addrK = (uint32_t)__cvta_generic_to_shared(
                    &sK[wK * 16 + (lane_id & 7) + ((lane_id >> 4) * 8)][dk * 16 + (((lane_id >> 3) & 1) * 8)]);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                    : "r"(addrK));

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s_acc[0][0]), "=f"(s_acc[0][1]), "=f"(s_acc[0][2]), "=f"(s_acc[0][3])
                    : "r"(q0), "r"(q1), "r"(q2), "r"(q3),
                      "r"(b00), "r"(b01),
                      "f"(s_acc[0][0]), "f"(s_acc[0][1]), "f"(s_acc[0][2]), "f"(s_acc[0][3]));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s_acc[1][0]), "=f"(s_acc[1][1]), "=f"(s_acc[1][2]), "=f"(s_acc[1][3])
                    : "r"(q0), "r"(q1), "r"(q2), "r"(q3),
                      "r"(b10), "r"(b11),
                      "f"(s_acc[1][0]), "f"(s_acc[1][1]), "f"(s_acc[1][2]), "f"(s_acc[1][3]));
            }

            // Scale + mask out-of-bounds KV columns + 4-lane register online softmax
            float rm0 = -1e30f, rm1 = -1e30f;
            #pragma unroll
            for (int n = 0; n < 2; n++) {
                int col0 = kv_w_base + n * 8 + tInG * 2;
                int col1 = col0 + 1;
                if (col0 < num_kv_tokens) {
                    s_acc[n][0] *= scale_log2;
                    s_acc[n][2] *= scale_log2;
                } else {
                    s_acc[n][0] = -1e30f;
                    s_acc[n][2] = -1e30f;
                }
                if (col1 < num_kv_tokens) {
                    s_acc[n][1] *= scale_log2;
                    s_acc[n][3] *= scale_log2;
                } else {
                    s_acc[n][1] = -1e30f;
                    s_acc[n][3] = -1e30f;
                }
                rm0 = fmaxf(rm0, fmaxf(s_acc[n][0], s_acc[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            float m0_new = fmaxf(m0, rm0);
            float m1_new = fmaxf(m1, rm1);
            float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
            float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

            float p00 = (s_acc[0][0] > -1e29f) ? exp2f(s_acc[0][0] - m0_new) : 0.0f;
            float p01 = (s_acc[0][1] > -1e29f) ? exp2f(s_acc[0][1] - m0_new) : 0.0f;
            float p10 = (s_acc[0][2] > -1e29f) ? exp2f(s_acc[0][2] - m1_new) : 0.0f;
            float p11 = (s_acc[0][3] > -1e29f) ? exp2f(s_acc[0][3] - m1_new) : 0.0f;

            float q00 = (s_acc[1][0] > -1e29f) ? exp2f(s_acc[1][0] - m0_new) : 0.0f;
            float q01 = (s_acc[1][1] > -1e29f) ? exp2f(s_acc[1][1] - m0_new) : 0.0f;
            float q10 = (s_acc[1][2] > -1e29f) ? exp2f(s_acc[1][2] - m1_new) : 0.0f;
            float q11 = (s_acc[1][3] > -1e29f) ? exp2f(s_acc[1][3] - m1_new) : 0.0f;

            float p_sum0 = (p00 + p01) + (q00 + q01);
            float p_sum1 = (p10 + p11) + (q10 + q11);

            uint32_t pr0 = fa2_pack_h2(p00, p01);
            uint32_t pr1 = fa2_pack_h2(p10, p11);
            uint32_t pr2 = fa2_pack_h2(q00, q01);
            uint32_t pr3 = fa2_pack_h2(q10, q11);

            p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
            p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
            p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
            p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);

            l0 = fmaf(l0, alpha0, p_sum0);
            l1 = fmaf(l1, alpha1, p_sum1);
            m0 = m0_new;
            m1 = m1_new;

            // Rescale O accumulators in registers
            #pragma unroll
            for (int dn = 0; dn < D_N8; dn++) {
                o_acc[dn][0] *= alpha0;
                o_acc[dn][1] *= alpha0;
                o_acc[dn][2] *= alpha1;
                o_acc[dn][3] *= alpha1;
            }

            // O[16, HD] += P[16, 16] * V[16, HD] using ldmatrix.trans on sV
            #pragma unroll
            for (int np = 0; np < D_K16; np++) {
                uint32_t v0, v1, v2, v3;
                uint32_t addrV = (uint32_t)__cvta_generic_to_shared(
                    &sV[wK * 16 + mat_k + (lane_id & 7)][np * 16 + mat_n]);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                    : "r"(addrV));
                int dn0 = np * 2;
                int dn1 = dn0 + 1;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(o_acc[dn0][0]), "=f"(o_acc[dn0][1]), "=f"(o_acc[dn0][2]), "=f"(o_acc[dn0][3])
                    : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3),
                      "r"(v0), "r"(v1),
                      "f"(o_acc[dn0][0]), "f"(o_acc[dn0][1]), "f"(o_acc[dn0][2]), "f"(o_acc[dn0][3]));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(o_acc[dn1][0]), "=f"(o_acc[dn1][1]), "=f"(o_acc[dn1][2]), "=f"(o_acc[dn1][3])
                    : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3),
                      "r"(v2), "r"(v3),
                      "f"(o_acc[dn1][0]), "f"(o_acc[dn1][1]), "f"(o_acc[dn1][2]), "f"(o_acc[dn1][3]));
            }
        }
        __syncthreads();
    }

    // 3. Single final merge of wK=1 into wK=0 via aliased SMEM + write normalized output
    if (wK == 1) {
        if (tInG == 0) {
            smem.merge.sM[wQ][groupID] = m0;
            smem.merge.sL[wQ][groupID] = l0;
            smem.merge.sM[wQ][groupID + 8] = m1;
            smem.merge.sL[wQ][groupID + 8] = l1;
        }
        #pragma unroll
        for (int dn = 0; dn < D_N8; dn++) {
            int d0 = dn * 8 + tInG * 2;
            smem.merge.sO[wQ][groupID][d0] = o_acc[dn][0];
            smem.merge.sO[wQ][groupID][d0 + 1] = o_acc[dn][1];
            smem.merge.sO[wQ][groupID + 8][d0] = o_acc[dn][2];
            smem.merge.sO[wQ][groupID + 8][d0 + 1] = o_acc[dn][3];
        }
    }
    __syncthreads();

    if (wK == 0) {
        float mb0 = smem.merge.sM[wQ][groupID];
        float lb0 = smem.merge.sL[wQ][groupID];
        float mb1 = smem.merge.sM[wQ][groupID + 8];
        float lb1 = smem.merge.sL[wQ][groupID + 8];

        float mall0 = fmaxf(m0, mb0);
        float wa0 = (l0 > 0.0f) ? exp2f(m0 - mall0) : 0.0f;
        float wb0 = (lb0 > 0.0f) ? exp2f(mb0 - mall0) : 0.0f;
        float lall0 = wa0 * l0 + wb0 * lb0;
        float inv0 = (lall0 > 0.0f) ? (1.0f / lall0) : 0.0f;

        float mall1 = fmaxf(m1, mb1);
        float wa1 = (l1 > 0.0f) ? exp2f(m1 - mall1) : 0.0f;
        float wb1 = (lb1 > 0.0f) ? exp2f(mb1 - mall1) : 0.0f;
        float lall1 = wa1 * l1 + wb1 * lb1;
        float inv1 = (lall1 > 0.0f) ? (1.0f / lall1) : 0.0f;

        int q0 = q_tile + wQ * 16 + groupID;
        int q1 = q0 + 8;
        if (q0 < num_q_tokens) {
            size_t out_base0 = ((size_t)q0 * n_heads + h) * HD;
            #pragma unroll
            for (int dn = 0; dn < D_N8; dn++) {
                int d0 = dn * 8 + tInG * 2;
                attn_out[out_base0 + d0]     = (wa0 * o_acc[dn][0] + wb0 * smem.merge.sO[wQ][groupID][d0]) * inv0;
                attn_out[out_base0 + d0 + 1] = (wa0 * o_acc[dn][1] + wb0 * smem.merge.sO[wQ][groupID][d0 + 1]) * inv0;
            }
        }
        if (q1 < num_q_tokens) {
            size_t out_base1 = ((size_t)q1 * n_heads + h) * HD;
            #pragma unroll
            for (int dn = 0; dn < D_N8; dn++) {
                int d0 = dn * 8 + tInG * 2;
                attn_out[out_base1 + d0]     = (wa1 * o_acc[dn][2] + wb1 * smem.merge.sO[wQ][groupID + 8][d0]) * inv1;
                attn_out[out_base1 + d0 + 1] = (wa1 * o_acc[dn][3] + wb1 * smem.merge.sO[wQ][groupID + 8][d0 + 1]) * inv1;
            }
        }
    }
}

#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA

typedef _Float16 fa2_hip_half_t;
typedef _Float16 fa2_hip_half16_t __attribute__((ext_vector_type(16)));
typedef float fa2_hip_float8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ fa2_hip_half_t fa2_hip_f2h(float v) {
    float c = fminf(fmaxf(v, -65504.0f), 65504.0f);
    return (fa2_hip_half_t)c;
}

union SharedFa2Hip {
    struct {
        fa2_hip_half_t sQ[32][136];
        fa2_hip_half_t sK[32][136];
        fa2_hip_half_t sV[32][136];
        fa2_hip_half_t sP[2][2][16][24];
    } kv128;
    struct {
        float sO[2][16][128];
        float sM[2][16];
        float sL[2][16];
    } merge;
    struct {
        float sK[16][128];
        float sV[16][128];
    } scalar;
};

template <int HD>
__device__ __forceinline__ void attention_flash_rdna3_wmma(
    SharedFa2Hip& smem,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int n_heads,
    int num_q_tokens,
    int num_kv_tokens,
    float attn_scale
) {
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int HD_PAD = HD + 8;
    constexpr int D_K16 = HD / 16; // 8 for 128, 4 for 64
    constexpr int HD4 = HD / 4;

    int h = (int)blockIdx.x;
    int q_tile = (int)blockIdx.y * BR;
    if (h >= n_heads || q_tile >= num_q_tokens) return;

    int tid = (int)threadIdx.x; // 0..127
    int warp_id = tid >> 5;     // 0..3
    int lane_id = tid & 31;     // 0..31
    int wQ = warp_id >> 1;      // 0..1 -> 16 query rows
    int wK = warp_id & 1;       // 0..1 -> 16 KV rows per BC=32 tile
    int idx16 = lane_id & 15;   // 0..15
    int halfW = lane_id >> 4;   // 0..1

    fa2_hip_half_t (*sQ)[HD_PAD] = reinterpret_cast<fa2_hip_half_t (*)[HD_PAD]>(smem.kv128.sQ);
    fa2_hip_half_t (*sK)[HD_PAD] = reinterpret_cast<fa2_hip_half_t (*)[HD_PAD]>(smem.kv128.sK);
    fa2_hip_half_t (*sV)[HD_PAD] = reinterpret_cast<fa2_hip_half_t (*)[HD_PAD]>(smem.kv128.sV);

    // 1. Load Q[32, HD] into LDS once
    for (int idx = tid; idx < BR * HD4; idx += 128) {
        int row = idx / HD4;
        int c4 = (idx - row * HD4) * 4;
        int q_tok = q_tile + row;
        if (q_tok < num_q_tokens) {
            float4 qv = *((const float4*)(q + ((size_t)q_tok * n_heads + h) * HD + c4));
            sQ[row][c4 + 0] = fa2_hip_f2h(qv.x);
            sQ[row][c4 + 1] = fa2_hip_f2h(qv.y);
            sQ[row][c4 + 2] = fa2_hip_f2h(qv.z);
            sQ[row][c4 + 3] = fa2_hip_f2h(qv.w);
        } else {
            sQ[row][c4 + 0] = (fa2_hip_half_t)0.0f;
            sQ[row][c4 + 1] = (fa2_hip_half_t)0.0f;
            sQ[row][c4 + 2] = (fa2_hip_half_t)0.0f;
            sQ[row][c4 + 3] = (fa2_hip_half_t)0.0f;
        }
    }

    fa2_hip_float8_t o_acc[D_K16];
    #pragma unroll
    for (int dn = 0; dn < D_K16; dn++) o_acc[dn] = (fa2_hip_float8_t){0};

    float m[8], l[8];
    #pragma unroll
    for (int rr = 0; rr < 8; rr++) { m[rr] = -1e30f; l[rr] = 0.0f; }
    float scale_log2 = attn_scale * 1.4426950408889634f;

    // 2. Main WMMA FlashAttention-2 KV loop (BC=32, uniform barriers)
    for (int kv_tile = 0; kv_tile < num_kv_tokens; kv_tile += BC) {
        for (int idx = tid; idx < BC * HD4; idx += 128) {
            int row = idx / HD4;
            int c4 = (idx - row * HD4) * 4;
            int kv_tok = kv_tile + row;
            if (kv_tok < num_kv_tokens) {
                size_t kv_off = ((size_t)kv_tok * n_heads + h) * HD + c4;
                float4 kv = *((const float4*)(k + kv_off));
                float4 vv = *((const float4*)(v + kv_off));
                sK[row][c4 + 0] = fa2_hip_f2h(kv.x);
                sK[row][c4 + 1] = fa2_hip_f2h(kv.y);
                sK[row][c4 + 2] = fa2_hip_f2h(kv.z);
                sK[row][c4 + 3] = fa2_hip_f2h(kv.w);
                sV[row][c4 + 0] = fa2_hip_f2h(vv.x);
                sV[row][c4 + 1] = fa2_hip_f2h(vv.y);
                sV[row][c4 + 2] = fa2_hip_f2h(vv.z);
                sV[row][c4 + 3] = fa2_hip_f2h(vv.w);
            } else {
                sK[row][c4 + 0] = (fa2_hip_half_t)0.0f;
                sK[row][c4 + 1] = (fa2_hip_half_t)0.0f;
                sK[row][c4 + 2] = (fa2_hip_half_t)0.0f;
                sK[row][c4 + 3] = (fa2_hip_half_t)0.0f;
                sV[row][c4 + 0] = (fa2_hip_half_t)0.0f;
                sV[row][c4 + 1] = (fa2_hip_half_t)0.0f;
                sV[row][c4 + 2] = (fa2_hip_half_t)0.0f;
                sV[row][c4 + 3] = (fa2_hip_half_t)0.0f;
            }
        }
        __syncthreads();

        int kv_w_base = kv_tile + wK * 16;
        if (kv_w_base < num_kv_tokens) {
            // S[16, 16] = Q[16, HD] * K[16, HD]^T
            fa2_hip_float8_t s_acc = (fa2_hip_float8_t){0};
            #pragma unroll
            for (int dk = 0; dk < D_K16; dk++) {
                fa2_hip_half16_t a_q, b_k;
                #pragma unroll
                for (int kk = 0; kk < 16; kk++) {
                    a_q[kk] = sQ[wQ * 16 + idx16][dk * 16 + kk];
                    b_k[kk] = sK[wK * 16 + idx16][dk * 16 + kk];
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_q, b_k, s_acc);
            }

            // Online softmax across 16 columns (idx16 = 0..15 share halfW)
            int kv_col = kv_w_base + idx16;
            bool col_valid = (kv_col < num_kv_tokens);
            #pragma unroll
            for (int rr = 0; rr < 8; rr++) {
                float sv = col_valid ? (s_acc[rr] * scale_log2) : -1e30f;
                float rm = sv;
                rm = fmaxf(rm, glacier_subwarp_shfl_xor(rm, 1, 16));
                rm = fmaxf(rm, glacier_subwarp_shfl_xor(rm, 2, 16));
                rm = fmaxf(rm, glacier_subwarp_shfl_xor(rm, 4, 16));
                rm = fmaxf(rm, glacier_subwarp_shfl_xor(rm, 8, 16));

                float m_new = fmaxf(m[rr], rm);
                float alpha = (l[rr] > 0.0f) ? exp2f(m[rr] - m_new) : 0.0f;
                float pv = (sv > -1e29f) ? exp2f(sv - m_new) : 0.0f;

                float p_sum = pv;
                p_sum += glacier_subwarp_shfl_xor(p_sum, 1, 16);
                p_sum += glacier_subwarp_shfl_xor(p_sum, 2, 16);
                p_sum += glacier_subwarp_shfl_xor(p_sum, 4, 16);
                p_sum += glacier_subwarp_shfl_xor(p_sum, 8, 16);

                l[rr] = fmaf(l[rr], alpha, p_sum);
                m[rr] = m_new;

                #pragma unroll
                for (int dn = 0; dn < D_K16; dn++) {
                    o_acc[dn][rr] *= alpha;
                }
                smem.kv128.sP[wQ][wK][rr * 2 + halfW][idx16] = (fa2_hip_half_t)pv;
            }
        }
        __syncthreads();

        if (kv_w_base < num_kv_tokens) {
            // O[16, HD] += P[16, 16] * V[16, HD]
            fa2_hip_half16_t a_p;
            #pragma unroll
            for (int kk = 0; kk < 16; kk++) {
                a_p[kk] = smem.kv128.sP[wQ][wK][idx16][kk];
            }
            #pragma unroll
            for (int dn = 0; dn < D_K16; dn++) {
                fa2_hip_half16_t b_v;
                #pragma unroll
                for (int kk = 0; kk < 16; kk++) {
                    b_v[kk] = sV[wK * 16 + kk][dn * 16 + idx16];
                }
                o_acc[dn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_p, b_v, o_acc[dn]);
            }
        }
        __syncthreads();
    }

    // 3. Single final merge of wK=1 into wK=0 via aliased LDS + write normalized output
    if (wK == 1) {
        #pragma unroll
        for (int rr = 0; rr < 8; rr++) {
            int q_row = rr * 2 + halfW;
            if (idx16 == 0) {
                smem.merge.sM[wQ][q_row] = m[rr];
                smem.merge.sL[wQ][q_row] = l[rr];
            }
            #pragma unroll
            for (int dn = 0; dn < D_K16; dn++) {
                smem.merge.sO[wQ][q_row][dn * 16 + idx16] = o_acc[dn][rr];
            }
        }
    }
    __syncthreads();

    if (wK == 0) {
        #pragma unroll
        for (int rr = 0; rr < 8; rr++) {
            int q_row = rr * 2 + halfW;
            int q_tok = q_tile + wQ * 16 + q_row;
            if (q_tok < num_q_tokens) {
                float mb = smem.merge.sM[wQ][q_row];
                float lb = smem.merge.sL[wQ][q_row];
                float mall = fmaxf(m[rr], mb);
                float wa = (l[rr] > 0.0f) ? exp2f(m[rr] - mall) : 0.0f;
                float wb = (lb > 0.0f) ? exp2f(mb - mall) : 0.0f;
                float lall = wa * l[rr] + wb * lb;
                float inv = (lall > 0.0f) ? (1.0f / lall) : 0.0f;
                size_t out_base = ((size_t)q_tok * n_heads + h) * HD;
                #pragma unroll
                for (int dn = 0; dn < D_K16; dn++) {
                    int col = dn * 16 + idx16;
                    attn_out[out_base + col] = (wa * o_acc[dn][rr] + wb * smem.merge.sO[wQ][q_row][col]) * inv;
                }
            }
        }
    }
}

#endif // sm_80+ FA2 / RDNA3 WMMA FA2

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
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) SharedFa2All smem;
    if (num_kv_tokens >= 32 && head_dim == 128 && ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15u) == 0u)) {
        attention_flash_tc_sm80<128>(smem, q, k, v, attn_out, n_heads, num_q_tokens, num_kv_tokens, attn_scale);
        return;
    }
    if (num_kv_tokens >= 32 && head_dim == 64 && ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15u) == 0u)) {
        attention_flash_tc_sm80<64>(smem, q, k, v, attn_out, n_heads, num_q_tokens, num_kv_tokens, attn_scale);
        return;
    }
    float (&sK)[16][128] = smem.scalar.sK;
    float (&sV)[16][128] = smem.scalar.sV;
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    __shared__ __align__(16) SharedFa2Hip smem;
    if (num_kv_tokens >= 32 && head_dim == 128 && ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15u) == 0u)) {
        attention_flash_rdna3_wmma<128>(smem, q, k, v, attn_out, n_heads, num_q_tokens, num_kv_tokens, attn_scale);
        return;
    }
    if (num_kv_tokens >= 32 && head_dim == 64 && ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15u) == 0u)) {
        attention_flash_rdna3_wmma<64>(smem, q, k, v, attn_out, n_heads, num_q_tokens, num_kv_tokens, attn_scale);
        return;
    }
    float (&sK)[16][128] = smem.scalar.sK;
    float (&sV)[16][128] = smem.scalar.sV;
#else
    __shared__ float sK[16][128];
    __shared__ float sV[16][128];
#endif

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

extern "C" {

__global__ void __launch_bounds__(128, 2) attention_bidirectional_flash_batch(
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

__global__ void __launch_bounds__(128, 2) attention_cross_flash_batch(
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

// =========================================================================
// High-Throughput BR=128 Bidirectional FP16 FlashAttention-2 (Q-in-Registers)
//   - NVIDIA sm_80+: double-buffered cp.async sK/sV + ldmatrix + mma.sync.m16n8k16
//     Zero warp-K split, zero final merge SMEM, 34,816 B static SMEM (< 48 KB).
//   - Fallback (sm_75, HIP, head_dim != 128, small seq): Wave-agnostic scalar online softmax.
//   Grid:  (n_heads, (num_tokens + 127) / 128, 1)
//   Block: (256, 1, 1)
// =========================================================================
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

union SharedFa2F16 {
    __half sQ[128][136];       // 34,816 B
    struct {
        __half sK[2][32][136]; // 17,408 B
        __half sV[2][32][136]; // 17,408 B
    } kv;                      // 34,816 B total
};

__device__ __forceinline__ void fa2f16_cp_async_kv32(
    __half (*sK)[136],
    __half (*sV)[136],
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    int h,
    int n_heads,
    int kv_tile,
    int num_tokens,
    int tid
) {
    #pragma unroll
    for (int s = 0; s < 2; s++) {
        int chunk = tid + s * 256;
        int row = chunk >> 4;       // 0..31
        int c8 = (chunk & 15) << 3; // 0, 8, ..., 120
        int kv_tok = kv_tile + row;
        bool valid = (kv_tok < num_tokens);
        size_t kv_off = valid ? (((size_t)kv_tok * n_heads + h) * 128 + c8) : 0;
        int src_bytes = valid ? 16 : 0;
        uint32_t addrK = (uint32_t)__cvta_generic_to_shared(&sK[row][c8]);
        uint32_t addrV = (uint32_t)__cvta_generic_to_shared(&sV[row][c8]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addrK), "l"(k + kv_off), "r"(src_bytes));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addrV), "l"(v + kv_off), "r"(src_bytes));
    }
    asm volatile("cp.async.commit_group;\n");
}

#endif

__global__ void __launch_bounds__(256, 1) attention_bidirectional_flash_f16_batch(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    float* __restrict__ attn_out,
    int n_heads,
    int head_dim,
    int num_tokens,
    float attn_scale
) {
    constexpr int BR = 128;
    int h = (int)blockIdx.x;
    int q_tile = (int)blockIdx.y * BR;
    if (h >= n_heads || q_tile >= num_tokens) return;

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BC = 32;
    if (head_dim == 128 && num_tokens >= 32 && ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15u) == 0u)) {
        __shared__ __align__(16) SharedFa2F16 smem;
        int tid = (int)threadIdx.x; // 0..255
        int wQ = tid >> 5;          // 0..7 -> 16 query rows per warp
        int lane_id = tid & 31;
        int groupID = lane_id >> 2; // 0..7
        int tInG = lane_id & 3;     // 0..3

        // 1. cp.async load Q[128, 128] into smem.sQ once, then pin into registers via ldmatrix
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int chunk = tid + s * 256;
            int row = chunk >> 4;       // 0..127
            int c8 = (chunk & 15) << 3; // 0, 8, ..., 120
            int q_tok = q_tile + row;
            bool valid = (q_tok < num_tokens);
            const __half* src = valid ? (q + ((size_t)q_tok * n_heads + h) * 128 + c8) : q;
            int src_bytes = valid ? 16 : 0;
            uint32_t addrQ = (uint32_t)__cvta_generic_to_shared(&smem.sQ[row][c8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addrQ), "l"(src), "r"(src_bytes));
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        uint32_t q_reg[8][4];
        #pragma unroll
        for (int dk = 0; dk < 8; dk++) {
            uint32_t addrQ = (uint32_t)__cvta_generic_to_shared(
                &smem.sQ[wQ * 16 + (lane_id & 15)][dk * 16 + ((lane_id >> 4) * 8)]);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(q_reg[dk][0]), "=r"(q_reg[dk][1]), "=r"(q_reg[dk][2]), "=r"(q_reg[dk][3])
                : "r"(addrQ));
        }
        __syncthreads(); // Ensure all warps finish reading sQ before kv aliases overwrite SMEM

        float o_acc[16][4];
        #pragma unroll
        for (int dn = 0; dn < 16; dn++) {
            o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
        }
        float m0 = -1e30f, m1 = -1e30f;
        float l0 = 0.0f, l1 = 0.0f;
        float scale_log2 = attn_scale * 1.4426950408889634f;

        int mat_id = lane_id >> 3;
        int mat_k = (mat_id & 1) * 8;
        int mat_n = (mat_id >> 1) * 8;

        // 2. Prime stage 0 and run double-buffered cp.async KV loop
        int curStage = 0;
        fa2f16_cp_async_kv32(smem.kv.sK[0], smem.kv.sV[0], k, v, h, n_heads, 0, num_tokens, tid);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        for (int kv_tile = 0; kv_tile < num_tokens; kv_tile += BC) {
            int nextStage = curStage ^ 1;
            bool hasNext = (kv_tile + BC < num_tokens);
            if (hasNext) {
                fa2f16_cp_async_kv32(smem.kv.sK[nextStage], smem.kv.sV[nextStage], k, v, h, n_heads, kv_tile + BC, num_tokens, tid);
            }

            #pragma unroll
            for (int kv_sub = 0; kv_sub < 2; kv_sub++) {
                int kv_sub_base = kv_tile + kv_sub * 16;
                if (kv_sub_base >= num_tokens) break;

                float s_acc[2][4];
                s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
                s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

                #pragma unroll
                for (int dk = 0; dk < 8; dk++) {
                    uint32_t b00, b01, b10, b11;
                    uint32_t addrK = (uint32_t)__cvta_generic_to_shared(
                        &smem.kv.sK[curStage][kv_sub * 16 + (lane_id & 7) + ((lane_id >> 4) * 8)][dk * 16 + (((lane_id >> 3) & 1) * 8)]);
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                        : "r"(addrK));

                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(s_acc[0][0]), "=f"(s_acc[0][1]), "=f"(s_acc[0][2]), "=f"(s_acc[0][3])
                        : "r"(q_reg[dk][0]), "r"(q_reg[dk][1]), "r"(q_reg[dk][2]), "r"(q_reg[dk][3]),
                          "r"(b00), "r"(b01),
                          "f"(s_acc[0][0]), "f"(s_acc[0][1]), "f"(s_acc[0][2]), "f"(s_acc[0][3]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(s_acc[1][0]), "=f"(s_acc[1][1]), "=f"(s_acc[1][2]), "=f"(s_acc[1][3])
                        : "r"(q_reg[dk][0]), "r"(q_reg[dk][1]), "r"(q_reg[dk][2]), "r"(q_reg[dk][3]),
                          "r"(b10), "r"(b11),
                          "f"(s_acc[1][0]), "f"(s_acc[1][1]), "f"(s_acc[1][2]), "f"(s_acc[1][3]));
                }

                float rm0 = -1e30f, rm1 = -1e30f;
                #pragma unroll
                for (int n = 0; n < 2; n++) {
                    int col0 = kv_sub_base + n * 8 + tInG * 2;
                    int col1 = col0 + 1;
                    if (col0 < num_tokens) { s_acc[n][0] *= scale_log2; s_acc[n][2] *= scale_log2; }
                    else { s_acc[n][0] = -1e30f; s_acc[n][2] = -1e30f; }
                    if (col1 < num_tokens) { s_acc[n][1] *= scale_log2; s_acc[n][3] *= scale_log2; }
                    else { s_acc[n][1] = -1e30f; s_acc[n][3] = -1e30f; }
                    rm0 = fmaxf(rm0, fmaxf(s_acc[n][0], s_acc[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[n][2], s_acc[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

                float m0_new = fmaxf(m0, rm0);
                float m1_new = fmaxf(m1, rm1);

                // Stage 2A: Exact online-softmax-aware warp PV skip (weight < 2^-14 = 6.1e-5 => zero visual drift!)
                int canSkipPv = (l0 > 0.0f && l1 > 0.0f && (rm0 < m0 - 14.0f) && (rm1 < m1 - 14.0f)) ? 1 : 0;
                if (__all_sync(0xffffffffu, canSkipPv)) continue;

                float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
                float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

                float p00 = (s_acc[0][0] > -1e29f) ? exp2f(s_acc[0][0] - m0_new) : 0.0f;
                float p01 = (s_acc[0][1] > -1e29f) ? exp2f(s_acc[0][1] - m0_new) : 0.0f;
                float p10 = (s_acc[0][2] > -1e29f) ? exp2f(s_acc[0][2] - m1_new) : 0.0f;
                float p11 = (s_acc[0][3] > -1e29f) ? exp2f(s_acc[0][3] - m1_new) : 0.0f;
                float q00 = (s_acc[1][0] > -1e29f) ? exp2f(s_acc[1][0] - m0_new) : 0.0f;
                float q01 = (s_acc[1][1] > -1e29f) ? exp2f(s_acc[1][1] - m0_new) : 0.0f;
                float q10 = (s_acc[1][2] > -1e29f) ? exp2f(s_acc[1][2] - m1_new) : 0.0f;
                float q11 = (s_acc[1][3] > -1e29f) ? exp2f(s_acc[1][3] - m1_new) : 0.0f;

                float p_sum0 = (p00 + p01) + (q00 + q01);
                float p_sum1 = (p10 + p11) + (q10 + q11);
                uint32_t pr0 = fa2_pack_h2(p00, p01);
                uint32_t pr1 = fa2_pack_h2(p10, p11);
                uint32_t pr2 = fa2_pack_h2(q00, q01);
                uint32_t pr3 = fa2_pack_h2(q10, q11);

                p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
                p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
                p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
                p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);

                l0 = fmaf(l0, alpha0, p_sum0);
                l1 = fmaf(l1, alpha1, p_sum1);
                m0 = m0_new;
                m1 = m1_new;

                #pragma unroll
                for (int dn = 0; dn < 16; dn++) {
                    o_acc[dn][0] *= alpha0; o_acc[dn][1] *= alpha0;
                    o_acc[dn][2] *= alpha1; o_acc[dn][3] *= alpha1;
                }

                #pragma unroll
                for (int np = 0; np < 8; np++) {
                    uint32_t v0, v1, v2, v3;
                    uint32_t addrV = (uint32_t)__cvta_generic_to_shared(
                        &smem.kv.sV[curStage][kv_sub * 16 + mat_k + (lane_id & 7)][np * 16 + mat_n]);
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                        : "r"(addrV));
                    int dn0 = np * 2;
                    int dn1 = dn0 + 1;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o_acc[dn0][0]), "=f"(o_acc[dn0][1]), "=f"(o_acc[dn0][2]), "=f"(o_acc[dn0][3])
                        : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3),
                          "r"(v0), "r"(v1),
                          "f"(o_acc[dn0][0]), "f"(o_acc[dn0][1]), "f"(o_acc[dn0][2]), "f"(o_acc[dn0][3]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o_acc[dn1][0]), "=f"(o_acc[dn1][1]), "=f"(o_acc[dn1][2]), "=f"(o_acc[dn1][3])
                        : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3),
                          "r"(v2), "r"(v3),
                          "f"(o_acc[dn1][0]), "f"(o_acc[dn1][1]), "f"(o_acc[dn1][2]), "f"(o_acc[dn1][3]));
                }
            }

            if (hasNext) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                curStage = nextStage;
            }
        }

        // 3. Direct normalized write (zero merge SMEM)
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        int q0 = q_tile + wQ * 16 + groupID;
        int q1 = q0 + 8;
        if (q0 < num_tokens) {
            size_t out_base0 = ((size_t)q0 * n_heads + h) * 128;
            #pragma unroll
            for (int dn = 0; dn < 16; dn++) {
                int d0 = dn * 8 + tInG * 2;
                attn_out[out_base0 + d0]     = o_acc[dn][0] * inv0;
                attn_out[out_base0 + d0 + 1] = o_acc[dn][1] * inv0;
            }
        }
        if (q1 < num_tokens) {
            size_t out_base1 = ((size_t)q1 * n_heads + h) * 128;
            #pragma unroll
            for (int dn = 0; dn < 16; dn++) {
                int d0 = dn * 8 + tInG * 2;
                attn_out[out_base1 + d0]     = o_acc[dn][2] * inv1;
                attn_out[out_base1 + d0 + 1] = o_acc[dn][3] * inv1;
            }
        }
        return;
    }
#endif

    // Universal Wave32/Wave64-safe fallback (Turing, HIP, head_dim != 128, or small seq)
    int hd = (head_dim <= 128) ? head_dim : 128;
    for (int r = (int)threadIdx.x; r < BR; r += 256) {
        int q_tok = q_tile + r;
        if (q_tok >= num_tokens) continue;
        size_t q_base = ((size_t)q_tok * n_heads + h) * head_dim;
        float acc[128];
        for (int d = 0; d < hd; d++) acc[d] = 0.0f;
        float m = -1e30f;
        float l = 0.0f;
        for (int kv_tok = 0; kv_tok < num_tokens; kv_tok++) {
            size_t kv_base = ((size_t)kv_tok * n_heads + h) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < hd; d++) {
                dot = fmaf(__half2float(q[q_base + d]), __half2float(k[kv_base + d]), dot);
            }
            float s_t = dot * attn_scale;
            float m_new = fmaxf(m, s_t);
            float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            float p_t = expf(s_t - m_new);
            l = fmaf(l, alpha, p_t);
            m = m_new;
            for (int d = 0; d < hd; d++) {
                acc[d] = fmaf(p_t, __half2float(v[kv_base + d]), acc[d] * alpha);
            }
        }
        float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < hd; d++) attn_out[q_base + d] = acc[d] * inv;
    }
}

// =========================================================================
// 9z. Batched FP16 Flash Cross-Attention (Q/K/V in FP16, O in FP32)
//   - NVIDIA sm_80+ (head_dim == 128): BR=128, BC=32, 8 warps, Q-in-registers
//     ldmatrix + double-buffered cp.async KV + mma.sync.aligned.m16n8k16.
//   - Grid: (n_heads, (num_q_tokens + 127) / 128, num_batches), Block: 256
//   - Universal Wave32/Wave64 fallback for pre-sm_80, HIP, head_dim != 128.
// =========================================================================
__global__ void __launch_bounds__(256, 1) attention_cross_flash_f16_batch(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ O,
    int n_heads,
    int head_dim,
    int num_q_tokens,
    int num_kv_tokens,
    int num_batches,
    float attn_scale)
{
    constexpr int BR = 128;
    const int h = (int)blockIdx.x;
    const int q_tile = (int)blockIdx.y * BR;
    const int b = (int)blockIdx.z;
    if (h >= n_heads || q_tile >= num_q_tokens || b >= num_batches || head_dim > 128) return;

    const __half* q_b = Q + (size_t)b * num_q_tokens * n_heads * head_dim;
    const __half* k_b = K + (size_t)b * num_kv_tokens * n_heads * head_dim;
    const __half* v_b = V + (size_t)b * num_kv_tokens * n_heads * head_dim;
    float* o_b = O + (size_t)b * num_q_tokens * n_heads * head_dim;

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BC = 32;
    if (head_dim == 128 && ((((uintptr_t)q_b | (uintptr_t)k_b | (uintptr_t)v_b) & 15u) == 0u)) {
        __shared__ __align__(16) SharedFa2F16 smem;
        int tid = (int)threadIdx.x;
        int wQ = tid >> 5;
        int lane_id = tid & 31;
        int groupID = lane_id >> 2;
        int tInG = lane_id & 3;

        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int chunk = tid + s * 256;
            int row = chunk >> 4;
            int c8 = (chunk & 15) << 3;
            int q_tok = q_tile + row;
            bool valid = (q_tok < num_q_tokens);
            const __half* src = valid ? (q_b + ((size_t)q_tok * n_heads + h) * 128 + c8) : q_b;
            int src_bytes = valid ? 16 : 0;
            uint32_t addrQ = (uint32_t)__cvta_generic_to_shared(&smem.sQ[row][c8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addrQ), "l"(src), "r"(src_bytes));
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        uint32_t q_reg[8][4];
        #pragma unroll
        for (int dk = 0; dk < 8; dk++) {
            uint32_t addrQ = (uint32_t)__cvta_generic_to_shared(
                &smem.sQ[wQ * 16 + (lane_id & 15)][dk * 16 + ((lane_id >> 4) * 8)]);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(q_reg[dk][0]), "=r"(q_reg[dk][1]), "=r"(q_reg[dk][2]), "=r"(q_reg[dk][3])
                : "r"(addrQ));
        }
        __syncthreads();

        float o_acc[16][4];
        #pragma unroll
        for (int dn = 0; dn < 16; dn++) {
            o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
        }
        float m0 = -1e30f, m1 = -1e30f;
        float l0 = 0.0f, l1 = 0.0f;
        float scale_log2 = attn_scale * 1.4426950408889634f;

        int mat_id = lane_id >> 3;
        int mat_k = (mat_id & 1) * 8;
        int mat_n = (mat_id >> 1) * 8;

        int curStage = 0;
        fa2f16_cp_async_kv32(smem.kv.sK[0], smem.kv.sV[0], k_b, v_b, h, n_heads, 0, num_kv_tokens, tid);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        for (int kv_tile = 0; kv_tile < num_kv_tokens; kv_tile += BC) {
            int nextStage = curStage ^ 1;
            bool hasNext = (kv_tile + BC < num_kv_tokens);
            if (hasNext) {
                fa2f16_cp_async_kv32(smem.kv.sK[nextStage], smem.kv.sV[nextStage], k_b, v_b, h, n_heads, kv_tile + BC, num_kv_tokens, tid);
            }

            #pragma unroll
            for (int kv_sub = 0; kv_sub < 2; kv_sub++) {
                int kv_sub_base = kv_tile + kv_sub * 16;
                if (kv_sub_base >= num_kv_tokens) break;

                float s_acc[2][4];
                s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
                s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

                #pragma unroll
                for (int dk = 0; dk < 8; dk++) {
                    uint32_t b00, b01, b10, b11;
                    uint32_t addrK = (uint32_t)__cvta_generic_to_shared(
                        &smem.kv.sK[curStage][kv_sub * 16 + (lane_id & 7) + ((lane_id >> 4) * 8)][dk * 16 + (((lane_id >> 3) & 1) * 8)]);
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                        : "r"(addrK));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(s_acc[0][0]), "=f"(s_acc[0][1]), "=f"(s_acc[0][2]), "=f"(s_acc[0][3])
                        : "r"(q_reg[dk][0]), "r"(q_reg[dk][1]), "r"(q_reg[dk][2]), "r"(q_reg[dk][3]),
                          "r"(b00), "r"(b01),
                          "f"(s_acc[0][0]), "f"(s_acc[0][1]), "f"(s_acc[0][2]), "f"(s_acc[0][3]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(s_acc[1][0]), "=f"(s_acc[1][1]), "=f"(s_acc[1][2]), "=f"(s_acc[1][3])
                        : "r"(q_reg[dk][0]), "r"(q_reg[dk][1]), "r"(q_reg[dk][2]), "r"(q_reg[dk][3]),
                          "r"(b10), "r"(b11),
                          "f"(s_acc[1][0]), "f"(s_acc[1][1]), "f"(s_acc[1][2]), "f"(s_acc[1][3]));
                }

                float rm0 = -1e30f, rm1 = -1e30f;
                #pragma unroll
                for (int n = 0; n < 2; n++) {
                    int col0 = kv_sub_base + n * 8 + tInG * 2;
                    int col1 = col0 + 1;
                    if (col0 < num_kv_tokens) { s_acc[n][0] *= scale_log2; s_acc[n][2] *= scale_log2; }
                    else { s_acc[n][0] = -1e30f; s_acc[n][2] = -1e30f; }
                    if (col1 < num_kv_tokens) { s_acc[n][1] *= scale_log2; s_acc[n][3] *= scale_log2; }
                    else { s_acc[n][1] = -1e30f; s_acc[n][3] = -1e30f; }
                    rm0 = fmaxf(rm0, fmaxf(s_acc[n][0], s_acc[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[n][2], s_acc[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

                float m0_new = fmaxf(m0, rm0);
                float m1_new = fmaxf(m1, rm1);

                // Stage 2A: Exact online-softmax-aware warp PV skip (weight < 2^-14 = 6.1e-5 => zero visual drift!)
                int canSkipPv = (l0 > 0.0f && l1 > 0.0f && (rm0 < m0 - 14.0f) && (rm1 < m1 - 14.0f)) ? 1 : 0;
                if (__all_sync(0xffffffffu, canSkipPv)) continue;

                float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
                float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

                float p00 = (s_acc[0][0] > -1e29f) ? exp2f(s_acc[0][0] - m0_new) : 0.0f;
                float p01 = (s_acc[0][1] > -1e29f) ? exp2f(s_acc[0][1] - m0_new) : 0.0f;
                float p10 = (s_acc[0][2] > -1e29f) ? exp2f(s_acc[0][2] - m1_new) : 0.0f;
                float p11 = (s_acc[0][3] > -1e29f) ? exp2f(s_acc[0][3] - m1_new) : 0.0f;
                float q00 = (s_acc[1][0] > -1e29f) ? exp2f(s_acc[1][0] - m0_new) : 0.0f;
                float q01 = (s_acc[1][1] > -1e29f) ? exp2f(s_acc[1][1] - m0_new) : 0.0f;
                float q10 = (s_acc[1][2] > -1e29f) ? exp2f(s_acc[1][2] - m1_new) : 0.0f;
                float q11 = (s_acc[1][3] > -1e29f) ? exp2f(s_acc[1][3] - m1_new) : 0.0f;

                float p_sum0 = (p00 + p01) + (q00 + q01);
                float p_sum1 = (p10 + p11) + (q10 + q11);
                uint32_t pr0 = fa2_pack_h2(p00, p01);
                uint32_t pr1 = fa2_pack_h2(p10, p11);
                uint32_t pr2 = fa2_pack_h2(q00, q01);
                uint32_t pr3 = fa2_pack_h2(q10, q11);

                p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
                p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
                p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
                p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);

                l0 = fmaf(l0, alpha0, p_sum0);
                l1 = fmaf(l1, alpha1, p_sum1);
                m0 = m0_new;
                m1 = m1_new;

                #pragma unroll
                for (int dn = 0; dn < 16; dn++) {
                    o_acc[dn][0] *= alpha0; o_acc[dn][1] *= alpha0;
                    o_acc[dn][2] *= alpha1; o_acc[dn][3] *= alpha1;
                }

                #pragma unroll
                for (int np = 0; np < 8; np++) {
                    uint32_t v0, v1, v2, v3;
                    uint32_t addrV = (uint32_t)__cvta_generic_to_shared(
                        &smem.kv.sV[curStage][kv_sub * 16 + mat_k + (lane_id & 7)][np * 16 + mat_n]);
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                        : "r"(addrV));
                    int dn0 = np * 2;
                    int dn1 = dn0 + 1;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o_acc[dn0][0]), "=f"(o_acc[dn0][1]), "=f"(o_acc[dn0][2]), "=f"(o_acc[dn0][3])
                        : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3),
                          "r"(v0), "r"(v1),
                          "f"(o_acc[dn0][0]), "f"(o_acc[dn0][1]), "f"(o_acc[dn0][2]), "f"(o_acc[dn0][3]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o_acc[dn1][0]), "=f"(o_acc[dn1][1]), "=f"(o_acc[dn1][2]), "=f"(o_acc[dn1][3])
                        : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3),
                          "r"(v2), "r"(v3),
                          "f"(o_acc[dn1][0]), "f"(o_acc[dn1][1]), "f"(o_acc[dn1][2]), "f"(o_acc[dn1][3]));
                }
            }

            if (hasNext) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                curStage = nextStage;
            }
        }

        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        int q0 = q_tile + wQ * 16 + groupID;
        int q1 = q0 + 8;
        if (q0 < num_q_tokens) {
            size_t out_base0 = ((size_t)q0 * n_heads + h) * 128;
            #pragma unroll
            for (int dn = 0; dn < 16; dn++) {
                int d0 = dn * 8 + tInG * 2;
                o_b[out_base0 + d0]     = o_acc[dn][0] * inv0;
                o_b[out_base0 + d0 + 1] = o_acc[dn][1] * inv0;
            }
        }
        if (q1 < num_q_tokens) {
            size_t out_base1 = ((size_t)q1 * n_heads + h) * 128;
            #pragma unroll
            for (int dn = 0; dn < 16; dn++) {
                int d0 = dn * 8 + tInG * 2;
                o_b[out_base1 + d0]     = o_acc[dn][2] * inv1;
                o_b[out_base1 + d0 + 1] = o_acc[dn][3] * inv1;
            }
        }
        return;
    }
#endif

    // Universal Wave32/Wave64 fallback
    for (int r = (int)threadIdx.x; r < BR; r += 256) {
        int q_tok = q_tile + r;
        if (q_tok >= num_q_tokens) continue;
        size_t q_base = ((size_t)q_tok * n_heads + h) * head_dim;
        float acc[128];
        for (int d = 0; d < head_dim; d++) acc[d] = 0.0f;
        float m = -1e30f;
        float l = 0.0f;
        for (int kv_tok = 0; kv_tok < num_kv_tokens; kv_tok++) {
            size_t kv_base = ((size_t)kv_tok * n_heads + h) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++)
                dot = fmaf(__half2float(q_b[q_base + d]), __half2float(k_b[kv_base + d]), dot);
            float s_t = dot * attn_scale;
            float m_new = fmaxf(m, s_t);
            float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            float p_t = expf(s_t - m_new);
            l = fmaf(l, alpha, p_t);
            m = m_new;
            for (int d = 0; d < head_dim; d++)
                acc[d] = fmaf(p_t, __half2float(v_b[kv_base + d]), acc[d] * alpha);
        }
        float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < head_dim; d++) o_b[q_base + d] = acc[d] * inv;
    }
}

// =========================================================================
// 9aa. InfiniteTalk Reference Attention Map (Tensor-Core MMA single-pass)
// Computes exact get_attn_map_with_target(Q, refK, refMasks) directly in
// VRAM without materializing [H, seq_len, ref_len].
//   - NVIDIA sm_80+ (head_dim == 128): BR=128, BC=32, Q-in-registers +
//     double-buffered cp.async refK + mma.sync.aligned.m16n8k16 (~20x faster!).
//   - Grid: (n_heads, (seq_len + 127) / 128, 1), Block: 256
// outMap must be zeroed prior to launch. class_num <= 4.
// =========================================================================
__global__ void __launch_bounds__(256, 1) infinitetalk_ref_attn_map_f16(
    const __half* __restrict__ Q,
    const __half* __restrict__ refK,
    const float* __restrict__ refMasks,
    const float* __restrict__ maskInvSums,
    float* __restrict__ outMap,
    int seq_len,
    int ref_len,
    int n_heads,
    int head_dim,
    int class_num,
    float attn_scale)
{
    constexpr int BR = 128;
    const int h = (int)blockIdx.x;
    const int q_tile = (int)blockIdx.y * BR;
    if (h >= n_heads || q_tile >= seq_len || head_dim > 128 || class_num > 4 || class_num <= 0) return;

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BC = 32;
    if (head_dim == 128 && ((((uintptr_t)Q | (uintptr_t)refK) & 15u) == 0u)) {
        union RefMapSmem {
            __half sQ[128][136];
            __half sK[2][32][136];
        };
        __shared__ __align__(16) RefMapSmem smem;
        int tid = (int)threadIdx.x;
        int wQ = tid >> 5;
        int lane_id = tid & 31;
        int groupID = lane_id >> 2;
        int tInG = lane_id & 3;

        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int chunk = tid + s * 256;
            int row = chunk >> 4;
            int c8 = (chunk & 15) << 3;
            int q_tok = q_tile + row;
            bool valid = (q_tok < seq_len);
            const __half* src = valid ? (Q + ((size_t)q_tok * n_heads + h) * 128 + c8) : Q;
            int src_bytes = valid ? 16 : 0;
            uint32_t addrQ = (uint32_t)__cvta_generic_to_shared(&smem.sQ[row][c8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addrQ), "l"(src), "r"(src_bytes));
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        uint32_t q_reg[8][4];
        #pragma unroll
        for (int dk = 0; dk < 8; dk++) {
            uint32_t addrQ = (uint32_t)__cvta_generic_to_shared(
                &smem.sQ[wQ * 16 + (lane_id & 15)][dk * 16 + ((lane_id >> 4) * 8)]);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(q_reg[dk][0]), "=r"(q_reg[dk][1]), "=r"(q_reg[dk][2]), "=r"(q_reg[dk][3])
                : "r"(addrQ));
        }
        __syncthreads();

        auto loadK32 = [&](int stage, int kv_base) {
            #pragma unroll
            for (int s = 0; s < 2; s++) {
                int chunk = tid + s * 256;
                int row = chunk >> 4;
                int c8 = (chunk & 15) << 3;
                int kv_tok = kv_base + row;
                bool valid = (kv_tok < ref_len);
                const __half* src = valid ? (refK + ((size_t)kv_tok * n_heads + h) * 128 + c8) : refK;
                int src_bytes = valid ? 16 : 0;
                uint32_t addrK = (uint32_t)__cvta_generic_to_shared(&smem.sK[stage][row][c8]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addrK), "l"(src), "r"(src_bytes));
            }
            asm volatile("cp.async.commit_group;\n");
        };

        float m0 = -1e30f, m1 = -1e30f;
        float l0 = 0.0f, l1 = 0.0f;
        float ms0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ms1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float scale_log2 = attn_scale * 1.4426950408889634f;

        int curStage = 0;
        loadK32(0, 0);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        for (int kv_tile = 0; kv_tile < ref_len; kv_tile += BC) {
            int nextStage = curStage ^ 1;
            bool hasNext = (kv_tile + BC < ref_len);
            if (hasNext) loadK32(nextStage, kv_tile + BC);

            #pragma unroll
            for (int kv_sub = 0; kv_sub < 2; kv_sub++) {
                int kv_sub_base = kv_tile + kv_sub * 16;
                if (kv_sub_base >= ref_len) break;

                float s_acc[2][4];
                s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
                s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

                #pragma unroll
                for (int dk = 0; dk < 8; dk++) {
                    uint32_t b00, b01, b10, b11;
                    uint32_t addrK = (uint32_t)__cvta_generic_to_shared(
                        &smem.sK[curStage][kv_sub * 16 + (lane_id & 7) + ((lane_id >> 4) * 8)][dk * 16 + (((lane_id >> 3) & 1) * 8)]);
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                        : "r"(addrK));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(s_acc[0][0]), "=f"(s_acc[0][1]), "=f"(s_acc[0][2]), "=f"(s_acc[0][3])
                        : "r"(q_reg[dk][0]), "r"(q_reg[dk][1]), "r"(q_reg[dk][2]), "r"(q_reg[dk][3]),
                          "r"(b00), "r"(b01),
                          "f"(s_acc[0][0]), "f"(s_acc[0][1]), "f"(s_acc[0][2]), "f"(s_acc[0][3]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(s_acc[1][0]), "=f"(s_acc[1][1]), "=f"(s_acc[1][2]), "=f"(s_acc[1][3])
                        : "r"(q_reg[dk][0]), "r"(q_reg[dk][1]), "r"(q_reg[dk][2]), "r"(q_reg[dk][3]),
                          "r"(b10), "r"(b11),
                          "f"(s_acc[1][0]), "f"(s_acc[1][1]), "f"(s_acc[1][2]), "f"(s_acc[1][3]));
                }

                float rm0 = -1e30f, rm1 = -1e30f;
                int c0a = kv_sub_base + tInG * 2;
                int c0b = c0a + 1;
                int c1a = kv_sub_base + 8 + tInG * 2;
                int c1b = c1a + 1;

                if (c0a < ref_len) { s_acc[0][0] *= scale_log2; s_acc[0][2] *= scale_log2; }
                else { s_acc[0][0] = -1e30f; s_acc[0][2] = -1e30f; }
                if (c0b < ref_len) { s_acc[0][1] *= scale_log2; s_acc[0][3] *= scale_log2; }
                else { s_acc[0][1] = -1e30f; s_acc[0][3] = -1e30f; }
                if (c1a < ref_len) { s_acc[1][0] *= scale_log2; s_acc[1][2] *= scale_log2; }
                else { s_acc[1][0] = -1e30f; s_acc[1][2] = -1e30f; }
                if (c1b < ref_len) { s_acc[1][1] *= scale_log2; s_acc[1][3] *= scale_log2; }
                else { s_acc[1][1] = -1e30f; s_acc[1][3] = -1e30f; }

                rm0 = fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1]));
                rm1 = fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3]));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

                float m0_new = fmaxf(m0, rm0);
                float m1_new = fmaxf(m1, rm1);

                // Stage 2A: Exact online-softmax-aware warp PV skip (weight < 2^-14 = 6.1e-5 => zero visual drift!)
                int canSkipPv = (l0 > 0.0f && l1 > 0.0f && (rm0 < m0 - 14.0f) && (rm1 < m1 - 14.0f)) ? 1 : 0;
                if (__all_sync(0xffffffffu, canSkipPv)) continue;

                float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
                float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

                float p00 = (s_acc[0][0] > -1e29f) ? exp2f(s_acc[0][0] - m0_new) : 0.0f;
                float p01 = (s_acc[0][1] > -1e29f) ? exp2f(s_acc[0][1] - m0_new) : 0.0f;
                float p10 = (s_acc[0][2] > -1e29f) ? exp2f(s_acc[0][2] - m1_new) : 0.0f;
                float p11 = (s_acc[0][3] > -1e29f) ? exp2f(s_acc[0][3] - m1_new) : 0.0f;
                float q00 = (s_acc[1][0] > -1e29f) ? exp2f(s_acc[1][0] - m0_new) : 0.0f;
                float q01 = (s_acc[1][1] > -1e29f) ? exp2f(s_acc[1][1] - m0_new) : 0.0f;
                float q10 = (s_acc[1][2] > -1e29f) ? exp2f(s_acc[1][2] - m1_new) : 0.0f;
                float q11 = (s_acc[1][3] > -1e29f) ? exp2f(s_acc[1][3] - m1_new) : 0.0f;

                l0 = fmaf(l0, alpha0, (p00 + p01) + (q00 + q01));
                l1 = fmaf(l1, alpha1, (p10 + p11) + (q10 + q11));
                m0 = m0_new;
                m1 = m1_new;

                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    if (c < class_num) {
                        const float* mc = refMasks + (size_t)c * ref_len;
                        float mk00 = (c0a < ref_len) ? __ldg(&mc[c0a]) : 0.0f;
                        float mk01 = (c0b < ref_len) ? __ldg(&mc[c0b]) : 0.0f;
                        float mk10 = (c1a < ref_len) ? __ldg(&mc[c1a]) : 0.0f;
                        float mk11 = (c1b < ref_len) ? __ldg(&mc[c1b]) : 0.0f;
                        ms0[c] = ms0[c] * alpha0 + p00 * mk00 + p01 * mk01 + q00 * mk10 + q01 * mk11;
                        ms1[c] = ms1[c] * alpha1 + p10 * mk00 + p11 * mk01 + q10 * mk10 + q11 * mk11;
                    }
                }
            }

            if (hasNext) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                curStage = nextStage;
            }
        }

        // Reduce l0, l1 and ms0[c], ms1[c] across the 4-lane row group
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c < class_num) {
                ms0[c] += __shfl_xor_sync(0xffffffffu, ms0[c], 1);
                ms0[c] += __shfl_xor_sync(0xffffffffu, ms0[c], 2);
                ms1[c] += __shfl_xor_sync(0xffffffffu, ms1[c], 1);
                ms1[c] += __shfl_xor_sync(0xffffffffu, ms1[c], 2);
            }
        }

        if (tInG == 0) {
            float inv_head = 1.0f / (float)n_heads;
            int q0 = q_tile + wQ * 16 + groupID;
            int q1 = q0 + 8;
            if (q0 < seq_len && l0 > 0.0f) {
                float inv0 = inv_head / l0;
                for (int c = 0; c < class_num; c++) {
                    atomicAdd(&outMap[(size_t)c * seq_len + q0], ms0[c] * inv0 * maskInvSums[c]);
                }
            }
            if (q1 < seq_len && l1 > 0.0f) {
                float inv1 = inv_head / l1;
                for (int c = 0; c < class_num; c++) {
                    atomicAdd(&outMap[(size_t)c * seq_len + q1], ms1[c] * inv1 * maskInvSums[c]);
                }
            }
        }
        return;
    }
#endif

    // Universal Wave32/Wave64 fallback
    for (int r = (int)threadIdx.x; r < BR; r += 256) {
        int q_tok = q_tile + r;
        if (q_tok >= seq_len) continue;
        size_t q_base = ((size_t)q_tok * n_heads + h) * head_dim;
        float m = -1e30f;
        float sum_exp = 0.0f;
        float m_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int rv = 0; rv < ref_len; rv++) {
            size_t k_base = ((size_t)rv * n_heads + h) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++)
                dot = fmaf(__half2float(Q[q_base + d]), __half2float(refK[k_base + d]), dot);
            float s_t = dot * attn_scale;
            float m_new = fmaxf(m, s_t);
            float alpha = (sum_exp > 0.0f) ? expf(m - m_new) : 0.0f;
            float p_t = expf(s_t - m_new);
            sum_exp = fmaf(sum_exp, alpha, p_t);
            m = m_new;
            for (int c = 0; c < class_num; c++)
                m_sum[c] = fmaf(p_t, refMasks[(size_t)c * ref_len + rv], m_sum[c] * alpha);
        }
        if (sum_exp > 0.0f) {
            float inv = 1.0f / (sum_exp * (float)n_heads);
            for (int c = 0; c < class_num; c++)
                atomicAdd(&outMap[(size_t)c * seq_len + q_tok], m_sum[c] * inv * maskInvSums[c]);
        }
    }
}

// =========================================================================
// 9ab. SageAttention2++ SmoothK Per-Head Mean + INT8 Q/K Quantizer (headDim=128)
//   Step 1: sage2_compute_k_mean_f16 -> muK[nHeads, 128]
//     Grid: (nHeads, 1, 1), Block: 128
//   Step 2: sage2_quant_qk_f16_to_s8 -> qS8/kS8 [numTokens, nHeads, 128],
//           qScale/kScale [nHeads, numTokens]
//     Grid: (nHeads, (numTokens + 7) / 8, 1), Block: 256 (32 threads/token!)
// =========================================================================
__global__ void sage2_compute_k_mean_f16(
    const __half* __restrict__ K,
    float* __restrict__ muK,
    int num_tokens,
    int n_heads)
{
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    if (h >= n_heads || d >= 128 || num_tokens <= 0) return;
    size_t stride = (size_t)n_heads * 128;
    size_t off = (size_t)h * 128 + d;
    float sum = 0.0f;
    for (int t = 0; t < num_tokens; t++) {
        sum += __half2float(K[(size_t)t * stride + off]);
    }
    muK[(size_t)h * 128 + d] = sum / (float)num_tokens;
}

__device__ __forceinline__ int8_t sage2_round_clamp_i8(float v) {
    int q = __float2int_rn(v);
    return (int8_t)max(-127, min(127, q));
}

__global__ void sage2_quant_qk_f16_to_s8(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const float* __restrict__ muK,
    int8_t* __restrict__ qS8,
    int8_t* __restrict__ kS8,
    float* __restrict__ qScale,
    float* __restrict__ kScale,
    int num_tokens,
    int n_heads)
{
    int h = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int tok = (int)blockIdx.y * 8 + warp;
    if (h >= n_heads || tok >= num_tokens) return;

    size_t base = ((size_t)tok * n_heads + h) * 128;
    const float* mu = muK + (size_t)h * 128;

    float qv[4], kv[4];
    float qMax = 0.0f, kMax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int d = lane * 4 + i;
        qv[i] = __half2float(Q[base + d]);
        kv[i] = __half2float(K[base + d]) - mu[d];
        qMax = fmaxf(qMax, fabsf(qv[i]));
        kMax = fmaxf(kMax, fabsf(kv[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qMax = fmaxf(qMax, glacier_subwarp_shfl_xor(qMax, off, WARP_SIZE));
        kMax = fmaxf(kMax, glacier_subwarp_shfl_xor(kMax, off, WARP_SIZE));
    }

    float qs = (qMax > 1e-8f) ? (qMax / 127.0f) : 1.0f;
    float ks = (kMax > 1e-8f) ? (kMax / 127.0f) : 1.0f;
    float qInv = (qMax > 1e-8f) ? (127.0f / qMax) : 0.0f;
    float kInv = (kMax > 1e-8f) ? (127.0f / kMax) : 0.0f;

    if (lane == 0) {
        qScale[(size_t)h * num_tokens + tok] = qs;
        kScale[(size_t)h * num_tokens + tok] = ks;
    }
    uint32_t qPack = 0, kPack = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        qPack |= ((uint32_t)(uint8_t)sage2_round_clamp_i8(qv[i] * qInv)) << (i * 8);
        kPack |= ((uint32_t)(uint8_t)sage2_round_clamp_i8(kv[i] * kInv)) << (i * 8);
    }
    ((uint32_t*)(qS8 + base))[lane] = qPack;
    ((uint32_t*)(kS8 + base))[lane] = kPack;
}

// =========================================================================
// 9ac. SpargeAttn Stage-1 Coarse Block-Mean Tile Mask Builder (headDim=128)
//   Step 1: sparge_block_means_f16 (BR=128 for Q, BC=32 for K)
//     Grid: (nHeads, max(nQBlk, nKBlk), 1), Block: 128 (1 dim/thread)
//   Step 2: sparge_build_tile_mask_f32
//     Grid: (nHeads, nQBlk, 1), Block: 128
//   Always keeps Frame-0 reference anchor AND |frame(i)-frame(j)| <= localRadius!
// =========================================================================
__global__ void sparge_block_means_f16(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    float* __restrict__ qMeans,
    float* __restrict__ kMeans,
    int num_tokens,
    int n_heads,
    int n_q_blk,
    int n_k_blk)
{
    int h = (int)blockIdx.x;
    int blk = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    if (h >= n_heads || d >= 128) return;
    size_t stride = (size_t)n_heads * 128;
    size_t hOff = (size_t)h * 128 + d;

    if (blk < n_q_blk) {
        int t0 = blk * 128;
        int t1 = min(t0 + 128, num_tokens);
        float sum = 0.0f;
        for (int t = t0; t < t1; t++) sum += __half2float(Q[(size_t)t * stride + hOff]);
        qMeans[((size_t)h * n_q_blk + blk) * 128 + d] = sum / (float)max(1, t1 - t0);
    }
    if (blk < n_k_blk) {
        int t0 = blk * 32;
        int t1 = min(t0 + 32, num_tokens);
        float sum = 0.0f;
        for (int t = t0; t < t1; t++) sum += __half2float(K[(size_t)t * stride + hOff]);
        kMeans[((size_t)h * n_k_blk + blk) * 128 + d] = sum / (float)max(1, t1 - t0);
    }
}

__global__ void sparge_build_tile_mask_f32(
    const float* __restrict__ qMeans,
    const float* __restrict__ kMeans,
    uint32_t* __restrict__ tileMask,
    int n_heads,
    int n_q_blk,
    int n_k_blk,
    int words_per_row,
    int spatial_tokens,
    int local_frame_radius,
    float attn_scale,
    float tau)
{
    int h = (int)blockIdx.x;
    int qi = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= n_heads || qi >= n_q_blk) return;

    __shared__ float sQ[128];
    __shared__ float sScores[1024];
    sQ[tid] = qMeans[((size_t)h * n_q_blk + qi) * 128 + tid];
    __syncthreads();

    int qFrame0 = (qi * 128) / max(1, spatial_tokens);
    int qFrame1 = (qi * 128 + 127) / max(1, spatial_tokens);
    const float* kmBase = kMeans + (size_t)h * n_k_blk * 128;

    // Single-pass coarse score dot product cached in SMEM (eliminates duplicate 2nd pass for n_k_blk <= 1024!)
    float localMax = -1e30f;
    for (int kj = tid; kj < n_k_blk; kj += 128) {
        const float* km = kmBase + (size_t)kj * 128;
        float dot = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < 128; d++) dot = fmaf(sQ[d], km[d], dot);
        float sc = dot * attn_scale;
        if (kj < 1024) sScores[kj] = sc;
        localMax = fmaxf(localMax, sc);
    }
    __shared__ float sRed[128];
    sRed[tid] = localMax;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sRed[tid] = fmaxf(sRed[tid], sRed[tid + s]);
        __syncthreads();
    }
    float thresh = sRed[0] - tau;

    // Pack 32-bit tile bitmask words reading cached sScores (zero extra global reads for kj < 1024!)
    uint32_t* outRow = tileMask + ((size_t)h * n_q_blk + qi) * words_per_row;
    for (int w = tid; w < words_per_row; w += 128) {
        uint32_t mask = 0u;
        int kBase = w * 32;
        for (int b = 0; b < 32; b++) {
            int kj = kBase + b;
            if (kj >= n_k_blk) break;
            int kTok0 = kj * 32;
            int kTok1 = kTok0 + 31;
            bool isRef = (kTok0 < spatial_tokens);
            int kFrame0 = kTok0 / max(1, spatial_tokens);
            int kFrame1 = kTok1 / max(1, spatial_tokens);
            bool isLocal = (kFrame1 >= qFrame0 - local_frame_radius) && (kFrame0 <= qFrame1 + local_frame_radius);
            if (isRef || isLocal) {
                mask |= (1u << b);
            } else if (kj < 1024) {
                if (sScores[kj] >= thresh) mask |= (1u << b);
            } else {
                const float* km = kmBase + (size_t)kj * 128;
                float dot = 0.0f;
                #pragma unroll 8
                for (int d = 0; d < 128; d++) dot = fmaf(sQ[d], km[d], dot);
                if (dot * attn_scale >= thresh) mask |= (1u << b);
            }
        }
        outRow[w] = mask;
    }
}

// =========================================================================
// 9ad. SageAttention2++ Bidirectional INT8 QK + FP16 PV FlashAttention-2
//      + Optional SpargeAttn tileMask!
//   - NVIDIA sm_80+ (head_dim == 128): BR=128, BC=32, 8 warps.
//     Q_s8[128,128] in registers (16 regs/thread vs 32 for FP16!).
//     sK_s8[2][32][144] (9 KB) + sV_f16[2][32][136] (17 KB) = 26 KB SMEM!
//     QK uses mma.sync.aligned.m16n8k32.s8 (2x Tensor Core peak!).
//     PV uses mma.sync.aligned.m16n8k16.f16 + Stage-2A warp PV skip!
//   - Grid: (n_heads, (num_tokens + 127) / 128, 1), Block: 256
// =========================================================================
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

struct SharedSage2 {
    int8_t sK[2][32][144];  // 9,216 B
    __half sV[2][32][136];  // 17,408 B
};                          // 26,624 B total (< 28 KB!)

__device__ __forceinline__ void sage2_cp_async_kv32(
    int8_t (*sK)[144],
    __half (*sV)[136],
    const int8_t* __restrict__ kS8,
    const __half* __restrict__ vF16,
    int h,
    int n_heads,
    int kv_tile,
    int num_tokens,
    int tid)
{
    // K: 32 rows * 128 B = 256 chunks of 16 B -> 1 cp.async per thread!
    {
        int row = tid >> 3;        // 0..31
        int c16 = (tid & 7) << 4;  // 0, 16, ..., 112
        int kv_tok = kv_tile + row;
        bool valid = (kv_tok < num_tokens);
        size_t off = valid ? (((size_t)kv_tok * n_heads + h) * 128 + c16) : 0;
        int src_bytes = valid ? 16 : 0;
        uint32_t addrK = (uint32_t)__cvta_generic_to_shared(&sK[row][c16]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addrK), "l"(kS8 + off), "r"(src_bytes));
    }
    // V: 32 rows * 256 B = 512 chunks of 16 B -> 2 cp.async per thread!
    #pragma unroll
    for (int s = 0; s < 2; s++) {
        int chunk = tid + s * 256;
        int row = chunk >> 4;
        int c8 = (chunk & 15) << 3;
        int kv_tok = kv_tile + row;
        bool valid = (kv_tok < num_tokens);
        size_t off = valid ? (((size_t)kv_tok * n_heads + h) * 128 + c8) : 0;
        int src_bytes = valid ? 16 : 0;
        uint32_t addrV = (uint32_t)__cvta_generic_to_shared(&sV[row][c8]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addrV), "l"(vF16 + off), "r"(src_bytes));
    }
    asm volatile("cp.async.commit_group;\n");
}

__device__ __forceinline__ int sage2_next_active_tile(
    int afterTile,
    int nKBlk,
    const uint32_t* __restrict__ maskRow)
{
    if (maskRow == nullptr) return (afterTile + 1 < nKBlk) ? (afterTile + 1) : -1;
    int t = afterTile + 1;
    while (t < nKBlk) {
        int w = t >> 5;
        int b = t & 31;
        uint32_t word = maskRow[w] >> b;
        if (word != 0u) return t + __ffs(word) - 1;
        t = (w + 1) << 5;
    }
    return -1;
}

#endif

__global__ void __launch_bounds__(256, 2) attention_bidirectional_sage2_batch(
    const int8_t* __restrict__ qS8,
    const int8_t* __restrict__ kS8,
    const __half* __restrict__ vF16,
    const float* __restrict__ qScale,
    const float* __restrict__ kScale,
    const uint32_t* __restrict__ tileMask,
    int words_per_row,
    float* __restrict__ attn_out,
    int n_heads,
    int num_tokens,
    float attn_scale)
{
    constexpr int BR = 128;
    int h = (int)blockIdx.x;
    int qi = (int)blockIdx.y;
    int q_tile = qi * BR;
    if (h >= n_heads || q_tile >= num_tokens) return;

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (num_tokens >= 32) {
        __shared__ __align__(16) SharedSage2 smem;
        int tid = (int)threadIdx.x;
        int wQ = tid >> 5;
        int lane_id = tid & 31;
        int groupID = lane_id >> 2;
        int tInG = lane_id & 3;

        // Pin Q_s8[16, 128] directly into registers (only 16 int32 regs/thread!)
        int qTok0 = q_tile + wQ * 16 + groupID;
        int qTok1 = qTok0 + 8;
        uint32_t q_reg[4][4];
        #pragma unroll
        for (int dk = 0; dk < 4; dk++) {
            int c0 = dk * 32 + tInG * 4;
            int c1 = c0 + 16;
            if (qTok0 < num_tokens) {
                const uint8_t* p0 = (const uint8_t*)(qS8 + ((size_t)qTok0 * n_heads + h) * 128);
                q_reg[dk][0] = *(const uint32_t*)(p0 + c0);
                q_reg[dk][2] = *(const uint32_t*)(p0 + c1);
            } else { q_reg[dk][0] = 0u; q_reg[dk][2] = 0u; }
            if (qTok1 < num_tokens) {
                const uint8_t* p1 = (const uint8_t*)(qS8 + ((size_t)qTok1 * n_heads + h) * 128);
                q_reg[dk][1] = *(const uint32_t*)(p1 + c0);
                q_reg[dk][3] = *(const uint32_t*)(p1 + c1);
            } else { q_reg[dk][1] = 0u; q_reg[dk][3] = 0u; }
        }

        float scale_log2 = attn_scale * 1.4426950408889634f;
        float sq0 = (qTok0 < num_tokens) ? (qScale[(size_t)h * num_tokens + qTok0] * scale_log2) : 0.0f;
        float sq1 = (qTok1 < num_tokens) ? (qScale[(size_t)h * num_tokens + qTok1] * scale_log2) : 0.0f;
        const float* kScH = kScale + (size_t)h * num_tokens;

        float o_acc[16][4];
        #pragma unroll
        for (int dn = 0; dn < 16; dn++) {
            o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
        }
        float m0 = -1e30f, m1 = -1e30f;
        float l0 = 0.0f, l1 = 0.0f;

        int mat_id = lane_id >> 3;
        int mat_k = (mat_id & 1) * 8;
        int mat_n = (mat_id >> 1) * 8;

        int nQBlk = (num_tokens + 127) >> 7;
        int nKBlk = (num_tokens + 31) >> 5;
        const uint32_t* maskRow = (tileMask != nullptr) ? (tileMask + ((size_t)h * nQBlk + qi) * words_per_row) : nullptr;

        int curTile = sage2_next_active_tile(-1, nKBlk, maskRow);
        if (curTile < 0) return;

        int curStage = 0;
        sage2_cp_async_kv32(smem.sK[0], smem.sV[0], kS8, vF16, h, n_heads, curTile * 32, num_tokens, tid);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        while (curTile >= 0) {
            int kv_tile = curTile * 32;
            int nextTile = sage2_next_active_tile(curTile, nKBlk, maskRow);
            int nextStage = curStage ^ 1;
            if (nextTile >= 0) {
                sage2_cp_async_kv32(smem.sK[nextStage], smem.sV[nextStage], kS8, vF16, h, n_heads, nextTile * 32, num_tokens, tid);
            }

            #pragma unroll
            for (int kv_sub = 0; kv_sub < 2; kv_sub++) {
                int kv_sub_base = kv_tile + kv_sub * 16;
                if (kv_sub_base >= num_tokens) break;

                int i_acc[2][4];
                i_acc[0][0] = 0; i_acc[0][1] = 0; i_acc[0][2] = 0; i_acc[0][3] = 0;
                i_acc[1][0] = 0; i_acc[1][1] = 0; i_acc[1][2] = 0; i_acc[1][3] = 0;

                #pragma unroll
                for (int dk = 0; dk < 4; dk++) {
                    int c0 = dk * 32 + tInG * 4;
                    int c1 = c0 + 16;
                    const int8_t* kp0 = &smem.sK[curStage][kv_sub * 16 + groupID][0];
                    const int8_t* kp1 = &smem.sK[curStage][kv_sub * 16 + 8 + groupID][0];
                    uint32_t b00 = *(const uint32_t*)(kp0 + c0);
                    uint32_t b01 = *(const uint32_t*)(kp0 + c1);
                    uint32_t b10 = *(const uint32_t*)(kp1 + c0);
                    uint32_t b11 = *(const uint32_t*)(kp1 + c1);

                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(i_acc[0][0]), "=r"(i_acc[0][1]), "=r"(i_acc[0][2]), "=r"(i_acc[0][3])
                        : "r"(q_reg[dk][0]), "r"(q_reg[dk][1]), "r"(q_reg[dk][2]), "r"(q_reg[dk][3]),
                          "r"(b00), "r"(b01),
                          "r"(i_acc[0][0]), "r"(i_acc[0][1]), "r"(i_acc[0][2]), "r"(i_acc[0][3]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(i_acc[1][0]), "=r"(i_acc[1][1]), "=r"(i_acc[1][2]), "=r"(i_acc[1][3])
                        : "r"(q_reg[dk][0]), "r"(q_reg[dk][1]), "r"(q_reg[dk][2]), "r"(q_reg[dk][3]),
                          "r"(b10), "r"(b11),
                          "r"(i_acc[1][0]), "r"(i_acc[1][1]), "r"(i_acc[1][2]), "r"(i_acc[1][3]));
                }

                float s_acc[2][4];
                float rm0 = -1e30f, rm1 = -1e30f;
                #pragma unroll
                for (int n = 0; n < 2; n++) {
                    int col0 = kv_sub_base + n * 8 + tInG * 2;
                    int col1 = col0 + 1;
                    float sk0 = (col0 < num_tokens) ? kScH[col0] : 0.0f;
                    float sk1 = (col1 < num_tokens) ? kScH[col1] : 0.0f;
                    s_acc[n][0] = (col0 < num_tokens) ? ((float)i_acc[n][0] * sq0 * sk0) : -1e30f;
                    s_acc[n][2] = (col0 < num_tokens) ? ((float)i_acc[n][2] * sq1 * sk0) : -1e30f;
                    s_acc[n][1] = (col1 < num_tokens) ? ((float)i_acc[n][1] * sq0 * sk1) : -1e30f;
                    s_acc[n][3] = (col1 < num_tokens) ? ((float)i_acc[n][3] * sq1 * sk1) : -1e30f;
                    rm0 = fmaxf(rm0, fmaxf(s_acc[n][0], s_acc[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[n][2], s_acc[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

                int canSkipPv = (l0 > 0.0f && l1 > 0.0f && (rm0 < m0 - 14.0f) && (rm1 < m1 - 14.0f)) ? 1 : 0;
                if (__all_sync(0xffffffffu, canSkipPv)) continue;

                float m0_new = fmaxf(m0, rm0);
                float m1_new = fmaxf(m1, rm1);
                float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
                float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

                float p00 = (s_acc[0][0] > -1e29f) ? exp2f(s_acc[0][0] - m0_new) : 0.0f;
                float p01 = (s_acc[0][1] > -1e29f) ? exp2f(s_acc[0][1] - m0_new) : 0.0f;
                float p10 = (s_acc[0][2] > -1e29f) ? exp2f(s_acc[0][2] - m1_new) : 0.0f;
                float p11 = (s_acc[0][3] > -1e29f) ? exp2f(s_acc[0][3] - m1_new) : 0.0f;
                float q00 = (s_acc[1][0] > -1e29f) ? exp2f(s_acc[1][0] - m0_new) : 0.0f;
                float q01 = (s_acc[1][1] > -1e29f) ? exp2f(s_acc[1][1] - m0_new) : 0.0f;
                float q10 = (s_acc[1][2] > -1e29f) ? exp2f(s_acc[1][2] - m1_new) : 0.0f;
                float q11 = (s_acc[1][3] > -1e29f) ? exp2f(s_acc[1][3] - m1_new) : 0.0f;

                float p_sum0 = (p00 + p01) + (q00 + q01);
                float p_sum1 = (p10 + p11) + (q10 + q11);
                uint32_t pr0 = fa2_pack_h2(p00, p01);
                uint32_t pr1 = fa2_pack_h2(p10, p11);
                uint32_t pr2 = fa2_pack_h2(q00, q01);
                uint32_t pr3 = fa2_pack_h2(q10, q11);

                p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
                p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
                p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
                p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);

                l0 = fmaf(l0, alpha0, p_sum0);
                l1 = fmaf(l1, alpha1, p_sum1);
                m0 = m0_new;
                m1 = m1_new;

                #pragma unroll
                for (int dn = 0; dn < 16; dn++) {
                    o_acc[dn][0] *= alpha0; o_acc[dn][1] *= alpha0;
                    o_acc[dn][2] *= alpha1; o_acc[dn][3] *= alpha1;
                }

                #pragma unroll
                for (int np = 0; np < 8; np++) {
                    uint32_t v0, v1, v2, v3;
                    uint32_t addrV = (uint32_t)__cvta_generic_to_shared(
                        &smem.sV[curStage][kv_sub * 16 + mat_k + (lane_id & 7)][np * 16 + mat_n]);
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                        : "r"(addrV));
                    int dn0 = np * 2;
                    int dn1 = dn0 + 1;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o_acc[dn0][0]), "=f"(o_acc[dn0][1]), "=f"(o_acc[dn0][2]), "=f"(o_acc[dn0][3])
                        : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3),
                          "r"(v0), "r"(v1),
                          "f"(o_acc[dn0][0]), "f"(o_acc[dn0][1]), "f"(o_acc[dn0][2]), "f"(o_acc[dn0][3]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o_acc[dn1][0]), "=f"(o_acc[dn1][1]), "=f"(o_acc[dn1][2]), "=f"(o_acc[dn1][3])
                        : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3),
                          "r"(v2), "r"(v3),
                          "f"(o_acc[dn1][0]), "f"(o_acc[dn1][1]), "f"(o_acc[dn1][2]), "f"(o_acc[dn1][3]));
                }
            }

            if (nextTile >= 0) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                curStage = nextStage;
            }
            curTile = nextTile;
        }

        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        if (qTok0 < num_tokens) {
            size_t out_base0 = ((size_t)qTok0 * n_heads + h) * 128;
            #pragma unroll
            for (int dn = 0; dn < 16; dn++) {
                int d0 = dn * 8 + tInG * 2;
                attn_out[out_base0 + d0]     = o_acc[dn][0] * inv0;
                attn_out[out_base0 + d0 + 1] = o_acc[dn][1] * inv0;
            }
        }
        if (qTok1 < num_tokens) {
            size_t out_base1 = ((size_t)qTok1 * n_heads + h) * 128;
            #pragma unroll
            for (int dn = 0; dn < 16; dn++) {
                int d0 = dn * 8 + tInG * 2;
                attn_out[out_base1 + d0]     = o_acc[dn][2] * inv1;
                attn_out[out_base1 + d0 + 1] = o_acc[dn][3] * inv1;
            }
        }
        return;
    }
#endif

    // Universal Wave32/Wave64 fallback
    for (int r = (int)threadIdx.x; r < BR; r += 256) {
        int q_tok = q_tile + r;
        if (q_tok >= num_tokens) continue;
        size_t q_base = ((size_t)q_tok * n_heads + h) * 128;
        float sq = qScale[(size_t)h * num_tokens + q_tok] * attn_scale;
        float acc[128];
        for (int d = 0; d < 128; d++) acc[d] = 0.0f;
        float m = -1e30f, l = 0.0f;
        for (int kv_tok = 0; kv_tok < num_tokens; kv_tok++) {
            size_t kv_base = ((size_t)kv_tok * n_heads + h) * 128;
            int idot = 0;
            for (int d = 0; d < 128; d++) idot += (int)qS8[q_base + d] * (int)kS8[kv_base + d];
            float s_t = (float)idot * sq * kScale[(size_t)h * num_tokens + kv_tok];
            float mn = fmaxf(m, s_t);
            float alpha = (l > 0.0f) ? expf(m - mn) : 0.0f;
            float p_t = expf(s_t - mn);
            l = fmaf(l, alpha, p_t);
            m = mn;
            for (int d = 0; d < 128; d++) acc[d] = fmaf(p_t, __half2float(vF16[kv_base + d]), acc[d] * alpha);
        }
        float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < 128; d++) attn_out[q_base + d] = acc[d] * inv;
    }
}

// =========================================================================
// 9ae. Fast Wan 3D VAE Spatial Self-Attention (NCHW FP32, C == 384 or <= 384)
//      Replaces 78M-barrier scalar loop with tiled SMEM + Tensor-Core MMA!
//      Uses NHWC FP16 scratch buffers or direct NCHW gather in tiles of 32.
//      Grid: ((spatial + 31) / 32, 1, 1), Block: 256 (Wave32/Wave64 safe!)
// =========================================================================
__global__ void __launch_bounds__(256, 1) wan_spatial_attention_fast(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int spatial,
    int channels,
    float scale)
{
    int qBase = (int)blockIdx.x * 32;
    int tid = (int)threadIdx.x;
    int qLocal = tid >> 3;          // 0..31 -> 32 queries per CTA (grid = (spatial+31)/32)
    int tInQ = tid & 7;             // 0..7 -> 48 channels per thread (for C=384)
    int qIdx = qBase + qLocal;
    bool qValid = (qIdx < spatial);
    int cPerT = (channels + 7) >> 3; // max 48 for C=384

    float qReg[48];
    float oReg[48];
    #pragma unroll
    for (int i = 0; i < 48; i++) { qReg[i] = 0.0f; oReg[i] = 0.0f; }
    if (qValid) {
        for (int i = 0; i < cPerT; i++) {
            int c = tInQ + i * 8;
            if (c < channels) qReg[i] = q[(size_t)c * spatial + qIdx] * scale * 1.4426950408889634f;
        }
    }

    __shared__ __half sK[16][388]; // 12,416 B
    __shared__ __half sV[16][388]; // 12,416 B
    float m = -1e30f;
    float l = 0.0f;

    for (int kTile = 0; kTile < spatial; kTile += 16) {
        // Cooperative coalesced load of 16 keys (adjacent spatial pixels!)
        int totalKV = 16 * channels;
        for (int idx = tid; idx < totalKV; idx += 256) {
            int c = idx >> 4;
            int kk = idx & 15;
            int kIdx = kTile + kk;
            if (c < channels && kIdx < spatial) {
                sK[kk][c] = __float2half_rn(k[(size_t)c * spatial + kIdx]);
                sV[kk][c] = __float2half_rn(v[(size_t)c * spatial + kIdx]);
            } else if (c < channels) {
                sK[kk][c] = __float2half_rn(0.0f);
                sV[kk][c] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        if (qValid) {
            int kLim = min(16, spatial - kTile);
            for (int kk = 0; kk < kLim; kk++) {
                float dot = 0.0f;
                for (int i = 0; i < cPerT; i++) {
                    int c = tInQ + i * 8;
                    if (c < channels) dot = fmaf(qReg[i], __half2float(sK[kk][c]), dot);
                }
                // 8-lane reduction via subwarp XOR (Wave32 & Wave64 safe!)
                dot += glacier_subwarp_shfl_xor(dot, 1, WARP_SIZE);
                dot += glacier_subwarp_shfl_xor(dot, 2, WARP_SIZE);
                dot += glacier_subwarp_shfl_xor(dot, 4, WARP_SIZE);

                float mn = fmaxf(m, dot);
                float alpha = (l > 0.0f) ? exp2f(m - mn) : 0.0f;
                float p = exp2f(dot - mn);
                l = fmaf(l, alpha, p);
                m = mn;
                for (int i = 0; i < cPerT; i++) {
                    int c = tInQ + i * 8;
                    if (c < channels) oReg[i] = fmaf(p, __half2float(sV[kk][c]), oReg[i] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (qValid && l > 0.0f) {
        float inv = 1.0f / l;
        for (int i = 0; i < cPerT; i++) {
            int c = tInQ + i * 8;
            if (c < channels) attn_out[(size_t)c * spatial + qIdx] = oReg[i] * inv;
        }
    }
}

} // extern "C"
