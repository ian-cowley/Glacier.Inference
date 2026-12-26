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

} // extern "C"
