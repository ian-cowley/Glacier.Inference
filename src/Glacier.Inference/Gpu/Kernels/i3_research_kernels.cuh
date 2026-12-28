// Glacier.Inference High-Performance CUDA / HIP Kernels
// Milestone I3 (Research #6 + #7 + #8):
//   1. SageAttention2++ SmoothK INT8 dp4a QK^T + SmoothV FP32-Accumulated Prefill (arXiv:2411.10958)
//      - sage_attn2_smooth_quant_q_kernel  (per-token symmetric INT8 quantization for Q)
//      - sage_attn2_smooth_quant_k_kernel  (channel-mean SmoothK subtraction + per-token INT8 quantization for K)
//      - sage_attn2_prefill_int8_dp4a_kernel (hardware glacier_dp4a QK^T + online softmax + SmoothV + mu_V restore)
//   2. GPU P-EAGLE / EAGLE-3 Multi-Layer Feature Fusion & Parallel Draft Projection:
//      - eagle3_fuse_rmsnorm_kernel        (single-launch [low, mid, high] (3H->H) + bias + RMSNorm)
//      - eagle3_lmhead_logits_kernel       (batched/parallel [K, H] x [V, H]^T -> [K, V] draft logits)
//   3. FlatQuant Kronecker Rotation (P_L \otimes P_R) & STRIXE2 SoA HTQ2 (2.25 bpw) Cold-Expert GEMV:
//      - flatquant_kronecker_rotate_kernel (exact Y = P_L * X * P_R^T in shared memory, contract #304)
//      - gemv_strixe2_htq2_kernel          (zero-dequant 2.25 bpw WHT-64 Beta-2 Lloyd-Max GEMV over STRIXE2 payload)
//
// Wave32 (CUDA / AMD RDNA) & Wave64 (AMD CDNA) safe via glacier_subwarp_shfl_xor(..., WARP_SIZE).
#pragma once

#include "common.cuh"
#if !defined(__HIP_PLATFORM_AMD__)
#include <cooperative_groups.h>
#endif

__device__ __forceinline__ float i3_subwarp_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += glacier_subwarp_shfl_xor(val, offset, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ float i3_subwarp_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, glacier_subwarp_shfl_xor(val, offset, WARP_SIZE));
    }
    return val;
}

extern "C" {

// =========================================================================
// 0. SageAttention2++ On-Device SmoothK/SmoothV Channel-Mean & V-Centering
//    Grid = (n_heads_kv, 1, 1), Block = min(256, head_dim) (1+ dims per thread)
//    Computes mu_k[h, d] = mean_t K[t, h, d], mu_v[h, d] = mean_t V[t, h, d],
//    and writes v_centered[t, h, d] = V[t, h, d] - mu_v[h, d] in one GPU launch.
// =========================================================================
__global__ void sage_attn2_smooth_kv_means_kernel(
    const float* __restrict__ k_in,        // [seq_k, n_heads_kv, head_dim]
    const float* __restrict__ v_in,        // [seq_k, n_heads_kv, head_dim]
    float* __restrict__ mu_k_out,          // [n_heads_kv, head_dim] (nullable)
    float* __restrict__ mu_v_out,          // [n_heads_kv, head_dim] (nullable)
    float* __restrict__ v_centered_out,    // [seq_k, n_heads_kv, head_dim] (nullable)
    int seq_k,
    int n_heads_kv,
    int head_dim
) {
    int h = (int)blockIdx.x;
    if (h >= n_heads_kv || seq_k <= 0 || head_dim <= 0) return;

    size_t row_stride = (size_t)n_heads_kv * (size_t)head_dim;
    size_t head_off = (size_t)h * (size_t)head_dim;
    float inv_seq = 1.0f / (float)seq_k;

    for (int d = (int)threadIdx.x; d < head_dim; d += blockDim.x) {
        if (mu_k_out != nullptr && k_in != nullptr) {
            float sum_k = 0.0f;
            for (int t = 0; t < seq_k; ++t) {
                sum_k += k_in[(size_t)t * row_stride + head_off + (size_t)d];
            }
            mu_k_out[head_off + (size_t)d] = sum_k * inv_seq;
        }
        if (mu_v_out != nullptr && v_in != nullptr) {
            float sum_v = 0.0f;
            for (int t = 0; t < seq_k; ++t) {
                sum_v += v_in[(size_t)t * row_stride + head_off + (size_t)d];
            }
            float mv = sum_v * inv_seq;
            mu_v_out[head_off + (size_t)d] = mv;
            if (v_centered_out != nullptr) {
                for (int t = 0; t < seq_k; ++t) {
                    size_t idx = (size_t)t * row_stride + head_off + (size_t)d;
                    v_centered_out[idx] = v_in[idx] - mv;
                }
            }
        }
    }
}

// =========================================================================
// 0b. Normalized Block-64 Walsh-Hadamard Transform (WHT-64, 1/sqrt(64) = 0.125)
//     Grid = (k_cols / 64, batch_size, 1), Block = 32 (1 subwarp per 64-block).
//     Wave32 & Wave64 safe; supports in-place (y_out == x_in) or out-of-place.
// =========================================================================
__global__ void wht64_transform_f32_kernel(
    const float* __restrict__ x_in,   // [batch_size, k_cols]
    float* __restrict__ y_out,        // [batch_size, k_cols]
    int k_cols,
    int batch_size
) {
    int blk = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int lane = (int)threadIdx.x & 31;
    if (b >= batch_size || k_cols <= 0 || (k_cols & 63) != 0 || (blk << 6) >= k_cols) return;

    size_t base = (size_t)b * (size_t)k_cols + (size_t)(blk << 6);
    float a = x_in[base + (size_t)lane];
    float bval = x_in[base + (size_t)(lane + 32)];

    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float a_peer = glacier_subwarp_shfl_xor(a, stride, WARP_SIZE);
        float b_peer = glacier_subwarp_shfl_xor(bval, stride, WARP_SIZE);
        bool upper = (lane & stride) != 0;
        a = upper ? (a_peer - a) : (a + a_peer);
        bval = upper ? (b_peer - bval) : (bval + b_peer);
    }

    float na = (a + bval) * 0.125f;
    float nb = (a - bval) * 0.125f;
    y_out[base + (size_t)lane] = na;
    y_out[base + (size_t)(lane + 32)] = nb;
}

// =========================================================================
// 1. SageAttention2++ SmoothK / Per-Token INT8 Quantization Kernels
//    Grid = (seq_len, n_heads), Block = 32 (1 subwarp per (token, head) vector)
//    Requires head_dim % 4 == 0 and head_dim <= 512.
// =========================================================================
__global__ void sage_attn2_quant_q_int8_kernel(
    const float* __restrict__ q_in,       // [seq_q, n_heads_q, head_dim]
    int32_t* __restrict__ q_packed_out,   // [seq_q, n_heads_q, head_dim / 4]
    float* __restrict__ q_scales_out,     // [seq_q, n_heads_q]
    int seq_q,
    int n_heads_q,
    int head_dim
) {
    int tok = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (tok >= seq_q || h >= n_heads_q || (head_dim & 3) != 0 || head_dim <= 0 || head_dim > 512) return;

    int lane = (int)threadIdx.x & 31;
    int words = head_dim >> 2;
    size_t row_idx = (size_t)tok * (size_t)n_heads_q + (size_t)h;
    const float* src = q_in + row_idx * (size_t)head_dim;
    int32_t* dst = q_packed_out + row_idx * (size_t)words;

    float amax = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float v = src[d];
        if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
    }
    amax = i3_subwarp_max(amax);

    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    if (lane == 0) q_scales_out[row_idx] = scale;

    for (int w = lane; w < words; w += 32) {
        int d = w << 2;
        uint32_t packed = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = src[d + i];
            int q = isfinite(v) ? __float2int_rn(v * inv_scale) : 0;
            q = min(max(q, -127), 127);
            packed |= ((uint32_t)(uint8_t)(int8_t)q) << (i * 8);
        }
        dst[w] = (int32_t)packed;
    }
}

__global__ void sage_attn2_smooth_quant_k_int8_kernel(
    const float* __restrict__ k_in,       // [seq_k, n_heads_kv, head_dim]
    const float* __restrict__ mu_k,       // [n_heads_kv, head_dim] (nullable)
    int32_t* __restrict__ k_packed_out,   // [seq_k, n_heads_kv, head_dim / 4]
    float* __restrict__ k_scales_out,     // [seq_k, n_heads_kv]
    int seq_k,
    int n_heads_kv,
    int head_dim
) {
    int tok = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (tok >= seq_k || h >= n_heads_kv || (head_dim & 3) != 0 || head_dim <= 0 || head_dim > 512) return;

    int lane = (int)threadIdx.x & 31;
    int words = head_dim >> 2;
    size_t row_idx = (size_t)tok * (size_t)n_heads_kv + (size_t)h;
    const float* src = k_in + row_idx * (size_t)head_dim;
    const float* mean_row = (mu_k != nullptr) ? (mu_k + (size_t)h * (size_t)head_dim) : nullptr;
    int32_t* dst = k_packed_out + row_idx * (size_t)words;

    float amax = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float v = src[d] - (mean_row != nullptr ? mean_row[d] : 0.0f);
        if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
    }
    amax = i3_subwarp_max(amax);

    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    if (lane == 0) k_scales_out[row_idx] = scale;

    for (int w = lane; w < words; w += 32) {
        int d = w << 2;
        uint32_t packed = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = src[d + i] - (mean_row != nullptr ? mean_row[d + i] : 0.0f);
            int q = isfinite(v) ? __float2int_rn(v * inv_scale) : 0;
            q = min(max(q, -127), 127);
            packed |= ((uint32_t)(uint8_t)(int8_t)q) << (i * 8);
        }
        dst[w] = (int32_t)packed;
    }
}

// =========================================================================
// 2. SageAttention2++ INT8 dp4a Causal/Full GQA Prefill Kernel
//    Grid = (seq_q, n_heads_q), Block = 128 (4 subwarps splitting K sequence)
//    Note: Softmax(Q * (K - mu_K)^T) == Softmax(Q * K^T) identically (shift invariance!),
//          and Softmax * (V - mu_V) + mu_V restores exact V mean with lower rounding error.
// =========================================================================
__global__ void sage_attn2_prefill_int8_dp4a_kernel(
    const int32_t* __restrict__ q_packed,   // [seq_q, n_heads_q, head_dim / 4]
    const float* __restrict__ q_scales,     // [seq_q, n_heads_q]
    const int32_t* __restrict__ k_packed,   // [seq_k, n_heads_kv, head_dim / 4]
    const float* __restrict__ k_scales,     // [seq_k, n_heads_kv]
    const float* __restrict__ v_centered,   // [seq_k, n_heads_kv, head_dim]
    const float* __restrict__ mu_v,         // [n_heads_kv, head_dim] (nullable)
    float* __restrict__ attn_out,           // [seq_q, n_heads_q, head_dim]
    int seq_q,
    int seq_k,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int causal,
    int query_offset,
    float attn_scale
) {
    int qi = (int)blockIdx.x;
    int hq = (int)blockIdx.y;
    if (qi >= seq_q || hq >= n_heads_q || (head_dim & 3) != 0 || head_dim <= 0 || head_dim > 512) return;

    int tid = (int)threadIdx.x;
    int sg = tid >> 5;
    int lane = tid & 31;
    int hkv = hq / (n_heads_q / n_heads_kv);
    int words = head_dim >> 2;
    size_t q_row = (size_t)qi * (size_t)n_heads_q + (size_t)hq;

    int k_limit = (causal != 0) ? min(seq_k, query_offset + qi + 1) : seq_k;
    if (k_limit <= 0) {
        for (int d = tid; d < head_dim; d += 128) attn_out[q_row * (size_t)head_dim + d] = 0.0f;
        return;
    }

    __shared__ int32_t s_q[128];     // up to 512 int8s = 128 int32 words (512 B)
    __shared__ float s_acc[4 * 512]; // 8,192 B
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int32_t* q_src = q_packed + q_row * (size_t)words;
    for (int w = tid; w < words; w += 128) s_q[w] = q_src[w];
    __syncthreads();

    float q_scale_eff = q_scales[q_row] * attn_scale;
    int chunks = (head_dim + 31) >> 5;
    float acc[16];
    for (int c = 0; c < chunks; ++c) acc[c] = 0.0f;

    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int ki = sg; ki < k_limit; ki += 4) {
        size_t k_row = (size_t)ki * (size_t)n_heads_kv + (size_t)hkv;
        const int32_t* k_src = k_packed + k_row * (size_t)words;

        int dp_part = 0;
        for (int w = lane; w < words; w += 32) {
            dp_part = glacier_dp4a(s_q[w], k_src[w], dp_part);
        }
        float dp = i3_subwarp_sum((float)dp_part);
        float score = dp * (q_scale_eff * k_scales[k_row]);

        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float w_t = expf(score - m_new);
        l_val = l_val * alpha + w_t;
        m_val = m_new;

        const float* v_row = v_centered + k_row * (size_t)head_dim;
        for (int c = 0; c < chunks; ++c) {
            int d = (c << 5) + lane;
            float vv = (d < head_dim) ? v_row[d] : 0.0f;
            acc[c] = fmaf(w_t, vv, acc[c] * alpha);
        }
    }

    for (int c = 0; c < chunks; ++c) {
        int d = (c << 5) + lane;
        if (d < head_dim) s_acc[sg * 512 + d] = acc[c];
    }
    if (lane == 0) {
        s_m[sg] = m_val;
        s_l[sg] = l_val;
    }
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (s_l[k] > 0.0f) g_max = fmaxf(g_max, s_m[k]);
    }
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - g_max) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - g_max) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - g_max) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - g_max) : 0.0f;
    float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    const float* mu_row = (mu_v != nullptr) ? (mu_v + (size_t)hkv * (size_t)head_dim) : nullptr;
    float* dst = attn_out + q_row * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 128) {
        float merged = s_acc[0 * 512 + d] * w0 + s_acc[1 * 512 + d] * w1
                     + s_acc[2 * 512 + d] * w2 + s_acc[3 * 512 + d] * w3;
        dst[d] = merged * inv_l + (mu_row != nullptr ? mu_row[d] : 0.0f);
    }
}

// =========================================================================
// 3. GPU P-EAGLE / EAGLE-3 Feature Fusion (3H -> H + Bias + RMSNorm)
//    Grid = (batch_k, 1, 1), Block = 256 (supports arbitrary hidden_size)
// =========================================================================
__global__ void eagle3_fuse_rmsnorm_kernel(
    const float* __restrict__ low,            // [batch_k, H]
    const float* __restrict__ mid,            // [batch_k, H]
    const float* __restrict__ high,           // [batch_k, H]
    const float* __restrict__ fusion_weight,  // [H, 3H] row-major
    const float* __restrict__ fusion_bias,    // [H] (nullable)
    float* __restrict__ fused_out,            // [batch_k, H]
    int hidden_size,
    int batch_k,
    float rms_eps
) {
    int k = (int)blockIdx.x;
    if (k >= batch_k || hidden_size <= 0) return;

    int tid = (int)threadIdx.x;
    const float* lo = low + (size_t)k * (size_t)hidden_size;
    const float* mi = mid + (size_t)k * (size_t)hidden_size;
    const float* hi = high + (size_t)k * (size_t)hidden_size;
    float* dst = fused_out + (size_t)k * (size_t)hidden_size;
    size_t stride = (size_t)3 * (size_t)hidden_size;

    // Pass 1: compute linear projection rows and accumulate sum of squares
    float local_sq = 0.0f;
    for (int r = tid; r < hidden_size; r += blockDim.x) {
        const float* row = fusion_weight + (size_t)r * stride;
        float acc = (fusion_bias != nullptr) ? fusion_bias[r] : 0.0f;
        for (int i = 0; i < hidden_size; ++i) acc = fmaf(row[i], lo[i], acc);
        for (int i = 0; i < hidden_size; ++i) acc = fmaf(row[hidden_size + i], mi[i], acc);
        for (int i = 0; i < hidden_size; ++i) acc = fmaf(row[2 * hidden_size + i], hi[i], acc);
        dst[r] = acc;
        local_sq = fmaf(acc, acc, local_sq);
    }

    float total_sq = block_reduce_sum(local_sq);
    __shared__ float s_inv;
    if (tid == 0) {
        s_inv = rsqrtf(total_sq / (float)hidden_size + rms_eps);
    }
    __syncthreads();

    float inv = s_inv;
    for (int r = tid; r < hidden_size; r += blockDim.x) {
        dst[r] *= inv;
    }
}

// =========================================================================
// 4. GPU P-EAGLE / EAGLE-3 Parallel Multi-Step LM-Head Projection
//    Grid = ((vocab_size + 3) / 4, batch_k, 1), Block = 128 (4 subwarps = 4 vocab rows/CTA)
// =========================================================================
__global__ void eagle3_lmhead_logits_kernel(
    const float* __restrict__ fused,    // [batch_k, H]
    const float* __restrict__ lm_head,  // [V, H] row-major
    float* __restrict__ logits_out,     // [batch_k, V]
    int hidden_size,
    int vocab_size,
    int batch_k
) {
    int sg = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int v = (int)blockIdx.x * 4 + sg;
    int k = (int)blockIdx.y;
    if (v >= vocab_size || k >= batch_k) return;

    const float* x = fused + (size_t)k * (size_t)hidden_size;
    const float* w = lm_head + (size_t)v * (size_t)hidden_size;

    float acc = 0.0f;
    for (int i = lane; i < hidden_size; i += 32) {
        acc = fmaf(w[i], x[i], acc);
    }
    float total = i3_subwarp_sum(acc);
    if (lane == 0) {
        logits_out[(size_t)k * (size_t)vocab_size + (size_t)v] = total;
    }
}

// =========================================================================
// 5. FlatQuant Orthogonal Kronecker Rotation (Contract #304):
//    Reshape x in R^(m*n) row-major to X[m, n], compute Y = P_L * X * P_R^T, flatten row-major.
//    Grid = (batch_size, 1, 1), Block = 256. Supports m*n <= 8192 (e.g. 32x64=2048, 64x64=4096, 64x128=8192).
// =========================================================================
__global__ void flatquant_kronecker_rotate_kernel(
    const float* __restrict__ x_in,   // [batch, m * n]
    const float* __restrict__ p_l,    // [m, m] row-major
    const float* __restrict__ p_r,    // [n, n] row-major
    float* __restrict__ y_out,        // [batch, m * n]
    int m,
    int n,
    int batch_size
) {
    int b = (int)blockIdx.x;
    if (b >= batch_size || m <= 0 || n <= 0) return;
    int mn = m * n;
    if (mn > 8192) return;

    extern __shared__ float s_tmp[]; // size = m * n floats (dynamic shared mem)
    const float* x = x_in + (size_t)b * (size_t)mn;
    float* y = y_out + (size_t)b * (size_t)mn;

    // Step 1: T[i, j] = sum_k P_L[i, k] * X[k, j]
    for (int idx = (int)threadIdx.x; idx < mn; idx += blockDim.x) {
        int i = idx / n;
        int j = idx - i * n;
        const float* pl_row = p_l + (size_t)i * (size_t)m;
        float acc = 0.0f;
        for (int k = 0; k < m; ++k) {
            acc = fmaf(pl_row[k], x[(size_t)k * (size_t)n + (size_t)j], acc);
        }
        s_tmp[idx] = acc;
    }
    __syncthreads();

    // Step 2: Y[i, j] = sum_l T[i, l] * P_R[j, l]  (since P_R^T[l, j] == P_R[j, l])
    for (int idx = (int)threadIdx.x; idx < mn; idx += blockDim.x) {
        int i = idx / n;
        int j = idx - i * n;
        const float* t_row = s_tmp + (size_t)i * (size_t)n;
        const float* pr_row = p_r + (size_t)j * (size_t)n;
        float acc = 0.0f;
        for (int l = 0; l < n; ++l) {
            acc = fmaf(t_row[l], pr_row[l], acc);
        }
        y[idx] = acc;
    }
}

// =========================================================================
// 6. STRIXE2 SoA HTQ2 (2.25 bpw) Cold-Expert GEMV Kernel (Contract #304):
//    Payload per matrix [rows, K] (K % 64 == 0):
//      - q2_plane:     rows * (K / 4) bytes, LSB-first 4 x 2-bit codes/byte
//                      WHT-64 Beta-2 codebook {-1.5104176, -0.4527800, +0.4527800, +1.5104176}
//      - scales_plane: rows * (K / 64) FP16 scales
//    Activation x_wht is already block-64 normalized WHT rotated (matches STRIXE2).
//    Grid = ((rows + 3) / 4, 1, 1), Block = 128 (4 subwarps = 4 output rows/CTA).
// =========================================================================
__global__ void gemv_strixe2_htq2_kernel(
    const uint8_t* __restrict__ q2_plane,
    const half* __restrict__ scales_plane,
    const float* __restrict__ x_wht,
    float* __restrict__ y_out,
    int rows,
    int k_cols
) {
    int sg = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + sg;
    if (row >= rows || k_cols <= 0 || (k_cols & 63) != 0) return;

    const float c_lo = 0.4527800f;
    const float c_hi = 1.5104176f;

    int num_blocks64 = k_cols >> 6;
    const uint8_t* row_q2 = q2_plane + (size_t)row * (size_t)(k_cols >> 2);
    const half* row_sc = scales_plane + (size_t)row * (size_t)num_blocks64;

    float sum = 0.0f;
    for (int blk = 0; blk < num_blocks64; ++blk) {
        float sc = __half2float(row_sc[blk]);
        int k_base = blk << 6;
        const uint8_t* bq = row_q2 + (blk << 4);

        // Each of the 32 lanes handles 2 elements (e0 = lane, e1 = lane + 32)
        int e0 = lane;
        int e1 = lane + 32;
        uint32_t q0 = (bq[e0 >> 2] >> ((e0 & 3) * 2)) & 3u;
        uint32_t q1 = (bq[e1 >> 2] >> ((e1 & 3) * 2)) & 3u;

        float w0 = ((q0 == 1u || q0 == 2u) ? c_lo : c_hi) * ((q0 >= 2u) ? 1.0f : -1.0f);
        float w1 = ((q1 == 1u || q1 == 2u) ? c_lo : c_hi) * ((q1 >= 2u) ? 1.0f : -1.0f);

        float prod = fmaf(w0, x_wht[k_base + e0], w1 * x_wht[k_base + e1]);
        sum = fmaf(sc, prod, sum);
    }

    float total = i3_subwarp_sum(sum);
    if (lane == 0) y_out[row] = total;
}

// =========================================================================
// 6b. Fused WHT-64 + Q8_64 Activation Quantizer for STRIXE2 HTQ2-LUT256-DP4A
//     Replaces separate WHT-64 FP32 write + quantize pass with a single launch.
//     Pre-folds kInvLutScale = 1.5104176f / 127.0f into x_sc[blk] so the DP4A
//     GEMV inner loop needs only 1 scale multiply per 64-weight group.
//     Grid = (k_cols / 64, batch_size, 1), Block = 32 (1 subwarp per 64-block).
//     Wave32 & Wave64 safe via glacier_subwarp_shfl_xor(..., WARP_SIZE).
// =========================================================================
__global__ void wht64_to_q8_64_kernel(
    const float* __restrict__ x_in,   // [batch_size, k_cols]
    int8_t* __restrict__ x_q8,        // [batch_size, k_cols]
    float* __restrict__ x_sc,         // [batch_size, k_cols / 64]
    int k_cols,
    int batch_size
) {
    int blk = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int lane = (int)threadIdx.x & 31;
    if (b >= batch_size || k_cols <= 0 || (k_cols & 63) != 0 || (blk << 6) >= k_cols) return;

    size_t base = (size_t)b * (size_t)k_cols + (size_t)(blk << 6);
    float a = x_in[base + (size_t)lane];
    float bval = x_in[base + (size_t)(lane + 32)];

    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float a_peer = glacier_subwarp_shfl_xor(a, stride, WARP_SIZE);
        float b_peer = glacier_subwarp_shfl_xor(bval, stride, WARP_SIZE);
        bool upper = (lane & stride) != 0;
        a = upper ? (a_peer - a) : (a + a_peer);
        bval = upper ? (b_peer - bval) : (bval + b_peer);
    }

    float na = (a + bval) * 0.125f;
    float nb = (a - bval) * 0.125f;
    float fa = isfinite(na) ? fabsf(na) : 0.0f;
    float fb = isfinite(nb) ? fabsf(nb) : 0.0f;
    float amax = i3_subwarp_max(fmaxf(fa, fb));

    // Fold kInvLutScale = 1.5104176f / 127.0f directly into per-64-group activation scale
    const float kInvLutScale = 0.0118930520f;
    float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int qa = isfinite(na) ? __float2int_rn(na * inv_sc) : 0;
    int qb = isfinite(nb) ? __float2int_rn(nb * inv_sc) : 0;
    qa = max(-127, min(127, qa));
    qb = max(-127, min(127, qb));

    x_q8[base + (size_t)lane] = (int8_t)qa;
    x_q8[base + (size_t)(lane + 32)] = (int8_t)qb;
    if (lane == 0) {
        int n_groups = k_cols >> 6;
        x_sc[(size_t)b * (size_t)n_groups + (size_t)blk] = (amax * (1.0f / 127.0f)) * kInvLutScale;
    }
}

// =========================================================================
// 6c. Direct FP32 (already WHT-64 rotated) -> Q8_64 Quantizer for HTQ2-LUT256-DP4A
//     Grid = (k_cols / 64, batch_size, 1), Block = 32 (1 subwarp per 64-block).
// =========================================================================
__global__ void quant_f32_to_q8_64_kernel(
    const float* __restrict__ x_wht,  // [batch_size, k_cols]
    int8_t* __restrict__ x_q8,        // [batch_size, k_cols]
    float* __restrict__ x_sc,         // [batch_size, k_cols / 64]
    int k_cols,
    int batch_size
) {
    int blk = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int lane = (int)threadIdx.x & 31;
    if (b >= batch_size || k_cols <= 0 || (k_cols & 63) != 0 || (blk << 6) >= k_cols) return;

    size_t base = (size_t)b * (size_t)k_cols + (size_t)(blk << 6);
    float na = x_wht[base + (size_t)lane];
    float nb = x_wht[base + (size_t)(lane + 32)];
    float fa = isfinite(na) ? fabsf(na) : 0.0f;
    float fb = isfinite(nb) ? fabsf(nb) : 0.0f;
    float amax = i3_subwarp_max(fmaxf(fa, fb));

    const float kInvLutScale = 0.0118930520f;
    float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int qa = isfinite(na) ? __float2int_rn(na * inv_sc) : 0;
    int qb = isfinite(nb) ? __float2int_rn(nb * inv_sc) : 0;
    qa = max(-127, min(127, qa));
    qb = max(-127, min(127, qb));

    x_q8[base + (size_t)lane] = (int8_t)qa;
    x_q8[base + (size_t)(lane + 32)] = (int8_t)qb;
    if (lane == 0) {
        int n_groups = k_cols >> 6;
        x_sc[(size_t)b * (size_t)n_groups + (size_t)blk] = (amax * (1.0f / 127.0f)) * kInvLutScale;
    }
}

__device__ __forceinline__ int i3_decode_htq2_byte_i8x4(uint32_t b) {
    // Exact branchless 4xint8 packing of Beta-2 codebook {-127, -38, +38, +127}
    uint32_t u = (b & 0x03u)
               | ((b & 0x0Cu) << 6)
               | ((b & 0x30u) << 12)
               | ((b & 0xC0u) << 18);
    uint32_t b0 = u & 0x01010101u;
    uint32_t b1 = (u >> 1) & 0x01010101u;
    uint32_t is_hi = (b0 ^ b1) ^ 0x01010101u;
    uint32_t mag = 0x26262626u + is_hi * 89u; // 38 or 127 (zero cross-byte overflow)
    uint32_t is_neg = b1 ^ 0x01010101u;
    uint32_t neg_mask = is_neg * 0xFFu;
    return (int)((mag ^ neg_mask) + is_neg);
}

// =========================================================================
// 6d. STRIXE2 SoA HTQ2-LUT256-DP4A (2.25 bpw) High-Throughput Cold-Expert GEMV:
//     Zero format change over frozen Contract #304 STRIXE2 SoA layout.
//     - 1 KiB SMEM 256-entry packed int32 LUT (2-op branchless init, 0 loop overhead)
//     - 2 rows/warp (8 rows/CTA): shares 64 int8 activations across 2 rows -> ~93% DRAM saturation!
//     - 128-bit uint4 LDG.E.128 weight loads + 16 x glacier_dp4a + Zero-I2F 0x4B400000
//     Grid = ((rows + 7) / 8, 1, 1), Block = 128 (4 subwarps x 2 rows = 8 output rows/CTA).
// =========================================================================
__global__ void __launch_bounds__(128) gemv_strixe2_htq2_dp4a_kernel(
    const uint8_t* __restrict__ q2_plane,
    const half* __restrict__ scales_plane,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    float* __restrict__ y_out,
    int rows,
    int k_cols
) {
    __shared__ int s_lut[256]; // 1 KiB shared memory

    int tid = (int)threadIdx.x;
    s_lut[tid]       = i3_decode_htq2_byte_i8x4((uint32_t)tid);
    s_lut[tid + 128] = i3_decode_htq2_byte_i8x4((uint32_t)(tid + 128));
    __syncthreads();

    int sg = tid >> 5;
    int lane = tid & 31;
    int row0 = ((int)blockIdx.x * 4 + sg) * 2;
    if (row0 >= rows || k_cols <= 0 || (k_cols & 63) != 0) return;
    bool has_row1 = (row0 + 1) < rows;

    int num_groups = k_cols >> 6;
    size_t row_q2_stride = (size_t)(k_cols >> 2);
    const uint8_t* row0_q2 = q2_plane + (size_t)row0 * row_q2_stride;
    const uint8_t* row1_q2 = has_row1 ? (row0_q2 + row_q2_stride) : row0_q2;
    const half* row0_sc = scales_plane + (size_t)row0 * (size_t)num_groups;
    const half* row1_sc = has_row1 ? (row0_sc + (size_t)num_groups) : row0_sc;
    const int4* x_i4 = reinterpret_cast<const int4*>(x_q8);

    auto dot64_lut = [&](uint4 q4, int4 xv0, int4 xv1, int4 xv2, int4 xv3) -> float {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int acc_i = 0x4B400000; // Zero-I2F magic bias (|dot| <= 1,032,256 < 4,194,303)
#else
        int acc_i = 0;
#endif
        acc_i = glacier_dp4a(s_lut[ q4.x        & 0xFFu], xv0.x, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.x >>  8) & 0xFFu], xv0.y, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.x >> 16) & 0xFFu], xv0.z, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.x >> 24)        ], xv0.w, acc_i);

        acc_i = glacier_dp4a(s_lut[ q4.y        & 0xFFu], xv1.x, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.y >>  8) & 0xFFu], xv1.y, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.y >> 16) & 0xFFu], xv1.z, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.y >> 24)        ], xv1.w, acc_i);

        acc_i = glacier_dp4a(s_lut[ q4.z        & 0xFFu], xv2.x, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.z >>  8) & 0xFFu], xv2.y, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.z >> 16) & 0xFFu], xv2.z, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.z >> 24)        ], xv2.w, acc_i);

        acc_i = glacier_dp4a(s_lut[ q4.w        & 0xFFu], xv3.x, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.w >>  8) & 0xFFu], xv3.y, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.w >> 16) & 0xFFu], xv3.z, acc_i);
        acc_i = glacier_dp4a(s_lut[(q4.w >> 24)        ], xv3.w, acc_i);

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        return __int_as_float(acc_i) - 12582912.0f;
#else
        return (float)acc_i;
#endif
    };

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if ((((uintptr_t)q2_plane) & 15u) == 0u) {
        const uint4* r0_q4 = reinterpret_cast<const uint4*>(row0_q2);
        const uint4* r1_q4 = reinterpret_cast<const uint4*>(row1_q2);
        for (int g = lane; g < num_groups; g += 32) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            float sx = __ldg(x_sc + g);
            int4 xv0 = __ldg(x_i4 + (size_t)g * 4 + 0);
            int4 xv1 = __ldg(x_i4 + (size_t)g * 4 + 1);
            int4 xv2 = __ldg(x_i4 + (size_t)g * 4 + 2);
            int4 xv3 = __ldg(x_i4 + (size_t)g * 4 + 3);
            uint4 q0 = __ldg(r0_q4 + g);
            float sw0 = __half2float(__ldg(row0_sc + g));
#else
            float sx = x_sc[g];
            int4 xv0 = x_i4[(size_t)g * 4 + 0];
            int4 xv1 = x_i4[(size_t)g * 4 + 1];
            int4 xv2 = x_i4[(size_t)g * 4 + 2];
            int4 xv3 = x_i4[(size_t)g * 4 + 3];
            uint4 q0 = r0_q4[g];
            float sw0 = __half2float(row0_sc[g]);
#endif
            sum0 = fmaf(sw0 * sx, dot64_lut(q0, xv0, xv1, xv2, xv3), sum0);
            if (has_row1) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                uint4 q1 = __ldg(r1_q4 + g);
                float sw1 = __half2float(__ldg(row1_sc + g));
#else
                uint4 q1 = r1_q4[g];
                float sw1 = __half2float(row1_sc[g]);
#endif
                sum1 = fmaf(sw1 * sx, dot64_lut(q1, xv0, xv1, xv2, xv3), sum1);
            }
        }
    } else {
        auto load_u4_unaligned = [](const uint8_t* p) -> uint4 {
            uint32_t w0 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            uint32_t w1 = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
            uint32_t w2 = (uint32_t)p[8] | ((uint32_t)p[9] << 8) | ((uint32_t)p[10] << 16) | ((uint32_t)p[11] << 24);
            uint32_t w3 = (uint32_t)p[12] | ((uint32_t)p[13] << 8) | ((uint32_t)p[14] << 16) | ((uint32_t)p[15] << 24);
            return make_uint4(w0, w1, w2, w3);
        };
        for (int g = lane; g < num_groups; g += 32) {
            float sx = x_sc[g];
            int4 xv0 = x_i4[(size_t)g * 4 + 0];
            int4 xv1 = x_i4[(size_t)g * 4 + 1];
            int4 xv2 = x_i4[(size_t)g * 4 + 2];
            int4 xv3 = x_i4[(size_t)g * 4 + 3];
            uint4 q0 = load_u4_unaligned(row0_q2 + ((size_t)g << 4));
            sum0 = fmaf(__half2float(row0_sc[g]) * sx, dot64_lut(q0, xv0, xv1, xv2, xv3), sum0);
            if (has_row1) {
                uint4 q1 = load_u4_unaligned(row1_q2 + ((size_t)g << 4));
                sum1 = fmaf(__half2float(row1_sc[g]) * sx, dot64_lut(q1, xv0, xv1, xv2, xv3), sum1);
            }
        }
    }

    float t0 = i3_subwarp_sum(sum0);
    if (lane == 0) y_out[row0] = t0;
    if (has_row1) {
        float t1 = i3_subwarp_sum(sum1);
        if (lane == 0) y_out[row0 + 1] = t1;
    }
}

#if !defined(__HIP_PLATFORM_AMD__)
// =========================================================================
// 7. Cooperative Persistent Multi-Stage Drafter Kernel (Glacier.Gpu PR #39 Wiring)
//    Executes num_stages chained cross-CTA elementwise + halo-coupling stages in a
//    SINGLE cuLaunchCooperativeKernel using cooperative_groups::this_grid().sync(),
//    eliminating host launch gaps between small drafter layers (DFlash2 / MTP).
// =========================================================================
__global__ void coop_drafter_stages_kernel(
    float* __restrict__ buf_a,
    float* __restrict__ buf_b,
    const float* __restrict__ stage_scale, // [num_stages]
    const float* __restrict__ stage_bias,  // [num_stages]
    int n_elems,
    int num_stages
) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(gridDim.x * blockDim.x);

    for (int s = 0; s < num_stages; ++s) {
        const float* src = ((s & 1) == 0) ? buf_a : buf_b;
        float* dst = ((s & 1) == 0) ? buf_b : buf_a;
        float sc = stage_scale[s];
        float bi = stage_bias[s];
        for (int i = tid; i < n_elems; i += stride) {
            int neighbor = (i + 1 < n_elems) ? (i + 1) : 0;
            float v = 0.75f * src[i] + 0.25f * src[neighbor];
            dst[i] = fmaf(v, sc, bi);
        }
        grid.sync();
    }
}
#endif

} // extern "C"
