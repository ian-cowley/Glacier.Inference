// Glacier.Inference High-Performance CUDA Kernels
// Elementwise, Normalization, RoPE, KV-Cache Store, and Reduction/Penalty Kernels
#pragma once

#include "common.cuh"

extern "C" {

// =========================================================================
// 3. RMSNorm Kernel (in-place or out-of-place in VRAM)
// =========================================================================
__global__ void rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ dst,
    int size,
    float eps
) {
    int tid = threadIdx.x;
    float local_sum = 0.0f;

    for (int i = tid; i < size; i += blockDim.x) {
        float val = x[i];
        local_sum += val * val;
    }

    float total_sum = block_reduce_sum(local_sum);
    float rms = rsqrtf((total_sum / (float)size) + eps);

    for (int i = tid; i < size; i += blockDim.x) {
        dst[i] = x[i] * rms * weight[i];
    }
}

// =========================================================================
// 4. SwiGLU Activation Kernel: dst[i] = SiLU(gate[i]) * up[i]
// =========================================================================
__global__ void swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dst,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float g = gate[idx];
        float silu = g / (1.0f + __expf(-g));
        dst[idx] = silu * up[idx];
    }
}

__global__ void swiglu_bwd_kernel(
    const float* __restrict__ d_hidden,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ d_gate,
    float* __restrict__ d_up,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float dh = d_hidden[idx];
        float g = gate[idx];
        float u = up[idx];
        float sig = 1.0f / (1.0f + __expf(-g));
        float siluG = g * sig;
        d_up[idx] = dh * siluG;
        float dSilu = sig * (1.0f + g * (1.0f - sig));
        d_gate[idx] = dh * u * dSilu;
    }
}

// =========================================================================
// 5. Add Bias Vector: y[i] += bias[i]
// =========================================================================
__global__ void add_bias_kernel(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        y[idx] += bias[idx];
    }
}

// =========================================================================
// 6. Vector Add: a[i] += b[i]
// =========================================================================
__global__ void vec_add_kernel(
    float* __restrict__ a,
    const float* __restrict__ b,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        a[idx] += b[idx];
    }
}

// =========================================================================
// 6b. Weighted Vector Add: a[i] += weight * b[i] (for MoE routing)
// =========================================================================
__global__ void vec_add_weighted_kernel(
    float* __restrict__ a,
    const float* __restrict__ b,
    float weight,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        a[idx] += weight * b[idx];
    }
}

__global__ void vec_scale_kernel(
    float* __restrict__ x,
    float scale,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        x[idx] *= scale;
    }
}

// =========================================================================
// 7. RoPE Kernel (Rotary Position Embedding, NeOX style)
// =========================================================================
__device__ __forceinline__ void rope_kernel_impl(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int pos,
    float freq_base,
    float freq_scale
) {
    int half_dim = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int q_half = n_heads_q * half_dim;
    int total_half = (n_heads_q + n_heads_kv) * half_dim;

    if (idx >= total_half) return;

    bool is_k = (idx >= q_half);
    int head_idx = is_k ? (idx - q_half) / half_dim : idx / half_dim;
    int i = is_k ? (idx - q_half) % half_dim : idx % half_dim;

    float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);
    float theta = (float)pos * freq * freq_scale;
    float cos_theta = cosf(theta);
    float sin_theta = sinf(theta);

    float* vec = is_k ? (k + head_idx * head_dim) : (q + head_idx * head_dim);
    float v0 = vec[i];
    float v1 = vec[i + half_dim];

    vec[i] = v0 * cos_theta - v1 * sin_theta;
    vec[i + half_dim] = v0 * sin_theta + v1 * cos_theta;
}

__global__ void rope_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int pos,
    float freq_base,
    float freq_scale
) {
    rope_kernel_impl(q, k, n_heads_q, n_heads_kv, head_dim, pos, freq_base, freq_scale);
}

__global__ void rope_kernel_dpos(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    const int* __restrict__ d_pos,
    float freq_base,
    float freq_scale
) {
    rope_kernel_impl(q, k, n_heads_q, n_heads_kv, head_dim, *d_pos, freq_base, freq_scale);
}

// Interleaved RoPE (adjacent pairs vec[2*i], vec[2*i+1], e.g. Llama / Granite)
__device__ __forceinline__ void rope_kernel_interleaved_impl(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int pos,
    float freq_base,
    float freq_scale
) {
    int half_dim = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int q_half = n_heads_q * half_dim;
    int total_half = (n_heads_q + n_heads_kv) * half_dim;

    if (idx >= total_half) return;

    bool is_k = (idx >= q_half);
    int head_idx = is_k ? (idx - q_half) / half_dim : idx / half_dim;
    int i = is_k ? (idx - q_half) % half_dim : idx % half_dim;

    float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);
    float theta = (float)pos * freq * freq_scale;
    float cos_theta = cosf(theta);
    float sin_theta = sinf(theta);

    float* vec = is_k ? (k + head_idx * head_dim) : (q + head_idx * head_dim);
    int j0 = 2 * i;
    float v0 = vec[j0];
    float v1 = vec[j0 + 1];

    vec[j0] = v0 * cos_theta - v1 * sin_theta;
    vec[j0 + 1] = v0 * sin_theta + v1 * cos_theta;
}

__global__ void rope_kernel_interleaved(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int pos,
    float freq_base,
    float freq_scale
) {
    rope_kernel_interleaved_impl(q, k, n_heads_q, n_heads_kv, head_dim, pos, freq_base, freq_scale);
}

__global__ void rope_kernel_dpos_interleaved(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    const int* __restrict__ d_pos,
    float freq_base,
    float freq_scale
) {
    rope_kernel_interleaved_impl(q, k, n_heads_q, n_heads_kv, head_dim, *d_pos, freq_base, freq_scale);
}

// =========================================================================
// 13. Batched RMSNorm Kernel
// =========================================================================
__global__ void rms_norm_batch(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ dst,
    int size,
    float eps
) {
    int b = blockIdx.x; // token index in batch
    const float* x_b = x + (size_t)b * size;
    float* dst_b = dst + (size_t)b * size;

    int tid = threadIdx.x;
    float local_sum = 0.0f;
    for (int i = tid; i < size; i += blockDim.x) {
        float val = x_b[i];
        local_sum += val * val;
    }

    float total_sum = block_reduce_sum(local_sum);
    float rms = rsqrtf((total_sum / (float)size) + eps);

    for (int i = tid; i < size; i += blockDim.x) {
        dst_b[i] = x_b[i] * rms * weight[i];
    }
}

// =========================================================================
// 14. Batched Add Bias Vector: y[t, i] += bias[i]
// =========================================================================
__global__ void add_bias_batch(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int size,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        y[idx] += bias[idx % size];
    }
}

// =========================================================================
// 15. Batched Vector Add: a[i] += b[i]
// =========================================================================
__global__ void vec_add_batch(
    float* __restrict__ a,
    const float* __restrict__ b,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        a[idx] += b[idx];
    }
}

// =========================================================================
// 16. Batched RoPE Kernel
// =========================================================================
__global__ void rope_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int start_pos,
    int batch_size,
    float freq_base,
    float freq_scale
) {
    int half_dim = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_half = (n_heads_q + n_heads_kv) * half_dim;
    int total_all = total_half * batch_size;

    if (idx >= total_all) return;

    int t = idx / total_half;
    int pos = start_pos + t;
    int sub_idx = idx % total_half;

    int q_half = n_heads_q * half_dim;
    bool is_k = (sub_idx >= q_half);
    int head_idx = is_k ? (sub_idx - q_half) / half_dim : sub_idx / half_dim;
    int i = is_k ? (sub_idx - q_half) % half_dim : sub_idx % half_dim;

    float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);
    float theta = (float)pos * freq * freq_scale;
    float cos_theta = cosf(theta);
    float sin_theta = sinf(theta);

    int q_token_dim = n_heads_q * head_dim;
    int k_token_dim = n_heads_kv * head_dim;
    float* vec = is_k ? (k + (size_t)t * k_token_dim + head_idx * head_dim) 
                      : (q + (size_t)t * q_token_dim + head_idx * head_dim);

    float v0 = vec[i];
    float v1 = vec[i + half_dim];

    vec[i] = v0 * cos_theta - v1 * sin_theta;
    vec[i + half_dim] = v0 * sin_theta + v1 * cos_theta;
}

__global__ void rope_batch_interleaved(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int start_pos,
    int batch_size,
    float freq_base,
    float freq_scale
) {
    int half_dim = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_half = (n_heads_q + n_heads_kv) * half_dim;
    int total_all = total_half * batch_size;

    if (idx >= total_all) return;

    int t = idx / total_half;
    int pos = start_pos + t;
    int sub_idx = idx % total_half;

    int q_half = n_heads_q * half_dim;
    bool is_k = (sub_idx >= q_half);
    int head_idx = is_k ? (sub_idx - q_half) / half_dim : sub_idx / half_dim;
    int i = is_k ? (sub_idx - q_half) % half_dim : sub_idx % half_dim;

    float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);
    float theta = (float)pos * freq * freq_scale;
    float cos_theta = cosf(theta);
    float sin_theta = sinf(theta);

    int q_token_dim = n_heads_q * head_dim;
    int k_token_dim = n_heads_kv * head_dim;
    float* vec = is_k ? (k + (size_t)t * k_token_dim + head_idx * head_dim)
                      : (q + (size_t)t * q_token_dim + head_idx * head_dim);

    int j0 = 2 * i;
    float v0 = vec[j0];
    float v1 = vec[j0 + 1];

    vec[j0] = v0 * cos_theta - v1 * sin_theta;
    vec[j0 + 1] = v0 * sin_theta + v1 * cos_theta;
}

// =========================================================================
// 18. GPU Argmax Reduction Kernel
// Finds the token ID with the maximum logit across the entire vocabulary.
// Runs in ~3 microseconds, completely eliminating 608 KB DtoH PCIe transfers!
// =========================================================================
__global__ void argmax_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    int* __restrict__ out_best_token,
    float* __restrict__ out_best_logit
) {
    int tid = threadIdx.x; // 0..511 (512 threads)
    float best_val = -1e30f;
    int best_idx = -1;

    // Vectorized float4 scan over logits
    int v4 = vocab_size >> 2;
    const float4* logits4 = (const float4*)logits;
    for (int i4 = tid; i4 < v4; i4 += blockDim.x) {
        float4 v = logits4[i4];
        int base = i4 << 2;
        if (v.x > best_val) { best_val = v.x; best_idx = base; }
        if (v.y > best_val) { best_val = v.y; best_idx = base + 1; }
        if (v.z > best_val) { best_val = v.z; best_idx = base + 2; }
        if (v.w > best_val) { best_val = v.w; best_idx = base + 3; }
    }
    int tailStart = v4 << 2;
    for (int i = tailStart + tid; i < vocab_size; i += blockDim.x) {
        float v = logits[i];
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }

    // Warp-level reduction (full hardware wavefront: Wave32 or Wave64)
    int wsize = glacier_wave_size();
    for (int offset = wsize >> 1; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffff, best_val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (other_val > best_val) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    __shared__ float s_max_val[16]; // 512 / 32 = 16 warps (or 512 / 64 = 8 waves)
    __shared__ int s_max_idx[16];

    int warp_id = tid / wsize;
    int lane_id = tid & (wsize - 1);
    int num_warps = (blockDim.x + wsize - 1) / wsize;

    if (lane_id == 0) {
        s_max_val[warp_id] = best_val;
        s_max_idx[warp_id] = best_idx;
    }
    __syncthreads();

    // First warp reduces the warp/wavefront winners
    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? s_max_val[lane_id] : -1e30f;
        int idx = (lane_id < num_warps) ? s_max_idx[lane_id] : -1;

        #pragma unroll
        for (int offset = 8; offset > 0; offset /= 2) {
            float other_val = __shfl_down_sync(0xffffffff, val, offset);
            int other_idx = __shfl_down_sync(0xffffffff, idx, offset);
            if (other_val > val) {
                val = other_val;
                idx = other_idx;
            }
        }

        if (lane_id == 0) {
            if (out_best_token != nullptr) *out_best_token = idx;
            if (out_best_logit != nullptr) *out_best_logit = val;
        }
    }
}

// =========================================================================
// 19. Apply Repetition Penalty Directly on GPU Logits
// =========================================================================
__global__ void apply_repetition_penalty_kernel(
    float* __restrict__ logits,
    const int* __restrict__ recent_tokens,
    int count,
    int vocab_size,
    float penalty
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int tid = recent_tokens[idx];
    if (tid >= 0 && tid < vocab_size) {
        float val = logits[tid];
        logits[tid] = (val > 0.0f) ? (val / penalty) : (val * penalty);
    }
}

__device__ __forceinline__ float sanitize_logit_f32(float v) {
    unsigned int u = __float_as_uint(v);
    unsigned int au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) return -1e9f;
    if (au == 0x7F800000u) return ((u & 0x80000000u) == 0u) ? 1e4f : -1e9f;
    return v;
}

__global__ void apply_grammar_bitmask_f32_kernel(
    float* __restrict__ logits,
    const unsigned int* __restrict__ mask_words,
    int vocab_size,
    int base_offset
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= vocab_size) return;
    if ((mask_words[id >> 5] & (1u << (id & 31))) == 0u) {
        logits[(size_t)base_offset + id] = -__int_as_float(0x7F800000);
    }
}

__global__ void apply_repetition_penalty_sanitized_kernel(
    float* __restrict__ logits,
    const int* __restrict__ recent_tokens,
    int count,
    int vocab_size,
    float penalty
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int tid = recent_tokens[idx];
    if (tid >= 0 && tid < vocab_size) {
        float val = sanitize_logit_f32(logits[tid]);
        logits[tid] = (val > 0.0f) ? (val / penalty) : (val * penalty);
    }
}

__global__ void argmax_offset_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    int base_offset,
    int* __restrict__ out_best_token,
    float* __restrict__ out_best_logit
) {
    int tid = threadIdx.x; // 0..511
    float best_val = -3.402823466e38f;
    int best_idx = -1;

    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float v = sanitize_logit_f32(logits[(size_t)base_offset + i]);
        if (best_idx < 0 || v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }

    int wsize = glacier_wave_size();
    for (int offset = wsize >> 1; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffff, best_val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (other_idx >= 0 && (best_idx < 0 || other_val > best_val || (other_val == best_val && other_idx < best_idx))) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    __shared__ float s_max_val[16];
    __shared__ int s_max_idx[16];

    int warp_id = tid / wsize;
    int lane_id = tid & (wsize - 1);
    int num_warps = (blockDim.x + wsize - 1) / wsize;
    if (lane_id == 0) {
        s_max_val[warp_id] = best_val;
        s_max_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? s_max_val[lane_id] : -3.402823466e38f;
        int idx = (lane_id < num_warps) ? s_max_idx[lane_id] : -1;

        #pragma unroll
        for (int offset = 8; offset > 0; offset /= 2) {
            float other_val = __shfl_down_sync(0xffffffff, val, offset);
            int other_idx = __shfl_down_sync(0xffffffff, idx, offset);
            if (other_idx >= 0 && (idx < 0 || other_val > val || (other_val == val && other_idx < idx))) {
                val = other_val;
                idx = other_idx;
            }
        }

        if (lane_id == 0) {
            if (out_best_token != nullptr) *out_best_token = idx;
            if (out_best_logit != nullptr) *out_best_logit = val;
        }
    }
}

__global__ void sample_shortlist_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    const float* __restrict__ d_max_logit,
    float margin,
    int max_cand,
    unsigned int* __restrict__ hdr,
    int* __restrict__ cand_ids,
    float* __restrict__ cand_vals
) {
    float cutoff = d_max_logit[0] - margin;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab_size; i += stride) {
        float raw = logits[i];
        if (__float_as_uint(raw) == 0xFF800000u) continue; // Preserve grammar-masked -INFINITY exclusion
        float v = sanitize_logit_f32(raw);
        if (v >= cutoff) {
            unsigned int slot = atomicAdd(&hdr[0], 1u);
            if (slot < (unsigned int)max_cand) {
                cand_ids[slot] = i;
                cand_vals[slot] = v;
            } else {
                atomicMax(&hdr[1], 1u);
            }
        }
    }
}

// =========================================================================
// 20. Per-Head RMSNorm Kernel (Qwen3 / Qwen3.8 QK-Norm)
// =========================================================================
__global__ void rms_norm_heads_kernel(
    float* __restrict__ x,               // [n_heads, head_dim] in-place
    const float* __restrict__ weight,   // [head_dim]
    int n_heads,
    int head_dim,
    float eps
) {
    int h = blockIdx.x;
    if (h >= n_heads) return;

    float* head_x = x + h * head_dim;
    int tid = threadIdx.x;

    float local_sum = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float val = head_x[i];
        local_sum += val * val;
    }

    float total_sum = block_reduce_sum(local_sum);
    float rms = rsqrtf((total_sum / (float)head_dim) + eps);
    for (int i = tid; i < head_dim; i += blockDim.x) {
        head_x[i] = head_x[i] * rms * weight[i];
    }
}

// =========================================================================
// 21. Batched Per-Head RMSNorm Kernel (Qwen3 / Qwen3.8 Prompt Prefill QK-Norm)
// =========================================================================
__global__ void rms_norm_batch_heads_kernel(
    float* __restrict__ x,               // [batch_size, n_heads, head_dim] in-place
    const float* __restrict__ weight,   // [head_dim]
    int n_heads,
    int head_dim,
    int batch_size,
    float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= batch_size) return;

    float* head_x = x + (size_t)t * ((size_t)n_heads * head_dim) + h * head_dim;
    int tid = threadIdx.x;

    float local_sum = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float val = head_x[i];
        local_sum += val * val;
    }

    float total_sum = block_reduce_sum(local_sum);
    float rms = rsqrtf((total_sum / (float)head_dim) + eps);
    for (int i = tid; i < head_dim; i += blockDim.x) {
        head_x[i] = head_x[i] * rms * weight[i];
    }
}

// =========================================================================
// 22. OpenAI gpt-oss Clamped SwiGLU Activation Kernel
// gate = min(gate, limit); up = clamp(up, -limit, limit);
// dst = (gate / (1 + exp(-gate * alpha))) * (1 + up)
// =========================================================================
__global__ void swiglu_oai_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dst,
    int size,
    float alpha,
    float limit
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float g = fminf(gate[idx], limit);
        float u = fmaxf(fminf(up[idx], limit), -limit);
        float glu = g / (1.0f + __expf(-g * alpha));
        dst[idx] = glu * (1.0f + u);
    }
}

// =========================================================================
// 23. YaRN / Custom Inv-Freq Table RoPE Kernels (Single, Dpos, Batch; NeOX & Interleaved)
// =========================================================================
__device__ __forceinline__ void rope_inv_freq_impl(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ inv_freq,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int pos,
    float mscale,
    bool is_neox
) {
    int half_dim = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int q_half = n_heads_q * half_dim;
    int total_half = (n_heads_q + n_heads_kv) * half_dim;
    if (idx >= total_half) return;

    bool is_k = (idx >= q_half);
    int head_idx = is_k ? (idx - q_half) / half_dim : idx / half_dim;
    int i = is_k ? (idx - q_half) % half_dim : idx % half_dim;

    float theta = (float)pos * inv_freq[i];
    float cos_theta = cosf(theta) * mscale;
    float sin_theta = sinf(theta) * mscale;

    float* vec = is_k ? (k + head_idx * head_dim) : (q + head_idx * head_dim);
    if (is_neox) {
        float v0 = vec[i];
        float v1 = vec[i + half_dim];
        vec[i] = v0 * cos_theta - v1 * sin_theta;
        vec[i + half_dim] = v0 * sin_theta + v1 * cos_theta;
    } else {
        int j0 = 2 * i;
        float v0 = vec[j0];
        float v1 = vec[j0 + 1];
        vec[j0] = v0 * cos_theta - v1 * sin_theta;
        vec[j0 + 1] = v0 * sin_theta + v1 * cos_theta;
    }
}

__global__ void rope_inv_freq_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ inv_freq,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int pos,
    float mscale,
    int is_neox
) {
    rope_inv_freq_impl(q, k, inv_freq, n_heads_q, n_heads_kv, head_dim, pos, mscale, is_neox != 0);
}

__global__ void rope_inv_freq_dpos(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ inv_freq,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    const int* __restrict__ d_pos,
    float mscale,
    int is_neox
) {
    rope_inv_freq_impl(q, k, inv_freq, n_heads_q, n_heads_kv, head_dim, *d_pos, mscale, is_neox != 0);
}

__global__ void rope_inv_freq_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ inv_freq,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    int start_pos,
    int batch_size,
    float mscale,
    int is_neox
) {
    int half_dim = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_half = (n_heads_q + n_heads_kv) * half_dim;
    int total_all = total_half * batch_size;
    if (idx >= total_all) return;

    int t = idx / total_half;
    int pos = start_pos + t;
    int sub_idx = idx % total_half;

    int q_half = n_heads_q * half_dim;
    bool is_k = (sub_idx >= q_half);
    int head_idx = is_k ? (sub_idx - q_half) / half_dim : sub_idx / half_dim;
    int i = is_k ? (sub_idx - q_half) % half_dim : sub_idx % half_dim;

    float theta = (float)pos * inv_freq[i];
    float cos_theta = cosf(theta) * mscale;
    float sin_theta = sinf(theta) * mscale;

    int q_token_dim = n_heads_q * head_dim;
    int k_token_dim = n_heads_kv * head_dim;
    float* vec = is_k ? (k + (size_t)t * k_token_dim + head_idx * head_dim)
                      : (q + (size_t)t * q_token_dim + head_idx * head_dim);

    if (is_neox != 0) {
        float v0 = vec[i];
        float v1 = vec[i + half_dim];
        vec[i] = v0 * cos_theta - v1 * sin_theta;
        vec[i + half_dim] = v0 * sin_theta + v1 * cos_theta;
    } else {
        int j0 = 2 * i;
        float v0 = vec[j0];
        float v1 = vec[j0 + 1];
        vec[j0] = v0 * cos_theta - v1 * sin_theta;
        vec[j0 + 1] = v0 * sin_theta + v1 * cos_theta;
    }
}

// =========================================================================
// 24. MoE Batched Row Gather & Weighted Scatter-Add Kernels
// =========================================================================
__global__ void moe_gather_rows_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int* __restrict__ row_indices,
    int dim,
    int count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = count * dim;
    if (idx >= total) return;
    int r = idx / dim;
    int c = idx % dim;
    int src_row = row_indices[r];
    dst[idx] = src[(size_t)src_row * dim + c];
}

__global__ void moe_scatter_add_rows_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int* __restrict__ row_indices,
    const float* __restrict__ row_weights,
    int dim,
    int count
) {
    // One thread per (r, c): called per-expert where each token appears at most once per expert,
    // so dst[dst_row * dim + c] has zero write races across r!
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = count * dim;
    if (idx >= total) return;
    int r = idx / dim;
    int c = idx % dim;
    int dst_row = row_indices[r];
    dst[(size_t)dst_row * dim + c] += row_weights[r] * src[idx];
}

// =========================================================================
// 25. Zero-Sync Device-Side MoE Router Softmax + Top-K Selection (1 Warp)
//     Matches QuantKernels.SoftmaxTopK (including NaN/Inf guard, left-to-right
//     tie-breaking, optional norm_top_k, and fused res_scale multiplication).
//     Launch: grid=(1,1,1), block=(32,1,1); supports expert_count <= 512.
// =========================================================================
__device__ __forceinline__ void moe_router_topk_softmax_impl(
    const float* __restrict__ logits,
    int expert_count,
    int top_k,
    int norm_top_k,
    float res_scale,
    float modes_top_p,
    int* __restrict__ out_indices,
    float* __restrict__ out_weights
) {
    __shared__ float s_probs[512];
    __shared__ float s_top_w[32];

    int lane = (int)threadIdx.x;
    if (lane >= WARP_SIZE) return;
    if (expert_count <= 0 || expert_count > 512 || top_k <= 0) return;
    if (top_k > expert_count) top_k = expert_count;

    // 1. Find max finite logit
    float local_max = -3.402823466e38f;
    int has_finite = 0;
    for (int e = lane; e < expert_count; e += WARP_SIZE) {
        float v = logits[e];
        if (isfinite(v)) {
            if (!has_finite || v > local_max) {
                local_max = v;
                has_finite = 1;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other_max = glacier_subwarp_shfl_xor(local_max, off, WARP_SIZE);
        int other_fin = glacier_subwarp_shfl_xor(has_finite, off, WARP_SIZE);
        if (other_fin && (!has_finite || other_max > local_max)) {
            local_max = other_max;
            has_finite = 1;
        }
    }

    // 2. Softmax over all experts (broadcast sum_exp to ALL lanes in sub-warp!)
    float local_sum = 0.0f;
    if (has_finite) {
        for (int e = lane; e < expert_count; e += WARP_SIZE) {
            float v = logits[e];
            float ep = isnan(v) ? 0.0f : expf(v - local_max);
            if (!isfinite(ep)) ep = 0.0f;
            s_probs[e] = ep;
            local_sum += ep;
        }
    }
    float sum_exp = local_sum;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_exp += glacier_subwarp_shfl_xor(sum_exp, off, WARP_SIZE);
    }

    if (sum_exp > 0.0f && isfinite(sum_exp)) {
        float inv_sum = 1.0f / sum_exp;
        for (int e = lane; e < expert_count; e += WARP_SIZE) {
            s_probs[e] *= inv_sum;
        }
    } else {
        float uniform = 1.0f / (float)expert_count;
        for (int e = lane; e < expert_count; e += WARP_SIZE) {
            s_probs[e] = uniform;
        }
    }
    __syncthreads();

    // 3. Select top-K experts (exact left-to-right tie-breaking)
    for (int k = 0; k < top_k; k++) {
        float best_val = -1.0f;
        int best_idx = -1;
        for (int e = lane; e < expert_count; e += WARP_SIZE) {
            float p = s_probs[e];
            if (p > best_val || (p == best_val && best_idx >= 0 && e < best_idx)) {
                best_val = p;
                best_idx = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float other_val = glacier_subwarp_shfl_xor(best_val, off, WARP_SIZE);
            int other_idx = glacier_subwarp_shfl_xor(best_idx, off, WARP_SIZE);
            if (other_idx >= 0 && (best_idx < 0 || other_val > best_val || (other_val == best_val && other_idx < best_idx))) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }
        if (lane == 0) {
            if (best_idx < 0) {
                best_idx = (k < expert_count) ? k : 0;
                best_val = 0.0f;
            }
            out_indices[k] = best_idx;
            if (k < 32) s_top_w[k] = best_val;
            s_probs[best_idx] = -2.0f;
        }
        __syncthreads();
    }

    // 4. Optional top-K renormalization + MoDES Top-P skipping + fused res_scale
    if (lane == 0) {
        float w_buf[32];
        float orig_mass = 0.0f;
        if (norm_top_k != 0) {
            float sum_w = 0.0f;
            for (int k = 0; k < top_k; k++) {
                sum_w += s_top_w[k];
            }
            if (sum_w > 0.0f && isfinite(sum_w)) {
                float inv_w = 1.0f / sum_w;
                for (int k = 0; k < top_k; k++) {
                    w_buf[k] = s_top_w[k] * inv_w;
                }
                orig_mass = 1.0f;
            } else {
                float uni = 1.0f / (float)top_k;
                for (int k = 0; k < top_k; k++) {
                    w_buf[k] = uni;
                }
                orig_mass = 1.0f;
            }
        } else {
            for (int k = 0; k < top_k; k++) {
                w_buf[k] = s_top_w[k];
                orig_mass += s_top_w[k];
            }
        }

        if (modes_top_p > 0.0f && modes_top_p < 1.0f && top_k > 1 && orig_mass > 0.0f && isfinite(orig_mass)) {
            float inv_orig = 1.0f / orig_mass;
            float kept_mass = w_buf[0];
            float cum_norm = w_buf[0] * inv_orig;
            int kept_count = 1;
            for (int k = 1; k < top_k; k++) {
                if (cum_norm >= modes_top_p) {
                    out_indices[k] = -1;
                    w_buf[k] = 0.0f;
                } else {
                    kept_mass += w_buf[k];
                    cum_norm += w_buf[k] * inv_orig;
                    kept_count++;
                }
            }
            float renorm = (kept_count < top_k && kept_mass > 0.0f && isfinite(kept_mass))
                ? (orig_mass / kept_mass)
                : 1.0f;
            for (int k = 0; k < top_k; k++) {
                out_weights[k] = (out_indices[k] >= 0) ? (w_buf[k] * renorm * res_scale) : 0.0f;
            }
        } else {
            for (int k = 0; k < top_k; k++) {
                out_weights[k] = w_buf[k] * res_scale;
            }
        }
    }
}

__global__ void __launch_bounds__(32) moe_router_topk_softmax_kernel(
    const float* __restrict__ logits,
    int expert_count,
    int top_k,
    int norm_top_k,
    float res_scale,
    int* __restrict__ out_indices,
    float* __restrict__ out_weights
) {
    moe_router_topk_softmax_impl(logits, expert_count, top_k, norm_top_k, res_scale, 0.0f, out_indices, out_weights);
}

__global__ void __launch_bounds__(32) moe_router_topk_modes_kernel(
    const float* __restrict__ logits,
    int expert_count,
    int top_k,
    int norm_top_k,
    float res_scale,
    float modes_top_p,
    int* __restrict__ out_indices,
    float* __restrict__ out_weights
) {
    moe_router_topk_softmax_impl(logits, expert_count, top_k, norm_top_k, res_scale, modes_top_p, out_indices, out_weights);
}

// =========================================================================
// 26. Multi-CTA Warp-Parallel VOTE+POPC MoE Top-K Router (llm.asm-style)
//     Grid = ((expert_count + 7) / 8, 1, 1), Block = (256, 1, 1) -> 32 CTAs for 256 experts.
//     1 warp per expert evaluates exact rank in O(expert_count / 32) VOTE.BALLOT + POPC ops
//     with exact NaN/Inf guard and deterministic lower-ID tie-breaking.
//     When apply_res_scale != 0 (no renorm/MoDES), writes final res_scale-scaled weights directly.
// =========================================================================
__global__ void __launch_bounds__(256) moe_router_topk_vote_kernel(
    const float* __restrict__ logits,
    int expert_count,
    int top_k,
    float res_scale,
    int apply_res_scale,
    int* __restrict__ out_indices,
    float* __restrict__ out_weights
) {
    int warp_in_cta = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int e = (int)blockIdx.x * 8 + warp_in_cta;
    if (e >= expert_count || expert_count <= 0 || expert_count > 512 || top_k <= 0) return;
    if (top_k > expert_count) top_k = expert_count;

    // 1. Warp-parallel finite max over all experts (logits fit in L1: <= 2 KiB)
    float local_max = -3.402823466e38f;
    int has_finite = 0;
    for (int j = lane; j < expert_count; j += WARP_SIZE) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        float v = __ldg(&logits[j]);
#else
        float v = logits[j];
#endif
        if (isfinite(v)) {
            if (!has_finite || v > local_max) {
                local_max = v;
                has_finite = 1;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other_max = glacier_subwarp_shfl_xor(local_max, off, WARP_SIZE);
        int other_fin = glacier_subwarp_shfl_xor(has_finite, off, WARP_SIZE);
        if (other_fin && (!has_finite || other_max > local_max)) {
            local_max = other_max;
            has_finite = 1;
        }
    }

    // 2. Own expert's unnormalized softmax probability
    float p_e = 0.0f;
    if (has_finite) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        float ve = __ldg(&logits[e]);
#else
        float ve = logits[e];
#endif
        if (!isnan(ve)) {
            float ep = expf(ve - local_max);
            if (isfinite(ep)) p_e = ep;
        }
    }

    // 3. Single warp-parallel scan: accumulate sum_exp AND compute exact rank via VOTE+POPC
    float local_sum = 0.0f;
    int rank = 0;
    for (int j_base = 0; j_base < expert_count; j_base += WARP_SIZE) {
        int j = j_base + lane;
        float p_j = 0.0f;
        bool valid = (j < expert_count);
        if (valid && has_finite) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            float vj = __ldg(&logits[j]);
#else
            float vj = logits[j];
#endif
            if (!isnan(vj)) {
                float ep = expf(vj - local_max);
                if (isfinite(ep)) p_j = ep;
            }
            local_sum += p_j;
        }
        bool better = valid && ((p_j > p_e) || (p_j == p_e && j < e));
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        unsigned mask = __ballot_sync(0xffffffffu, better);
        rank += __popc(mask);
#else
        int b = better ? 1 : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            b += glacier_subwarp_shfl_xor(b, off, WARP_SIZE);
        }
        rank += b;
#endif
    }

    float sum_exp = local_sum;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_exp += glacier_subwarp_shfl_xor(sum_exp, off, WARP_SIZE);
    }

    if (rank < top_k && lane == 0) {
        float prob = (sum_exp > 0.0f && isfinite(sum_exp))
            ? (p_e / sum_exp)
            : (1.0f / (float)expert_count);
        out_indices[rank] = e;
        out_weights[rank] = (apply_res_scale != 0) ? (prob * res_scale) : prob;
    }
}

// =========================================================================
// 26b. 1-Warp Finalizer for Multi-CTA VOTE+POPC Router (Top-K renorm + MoDES + res_scale)
//      Grid = (1, 1, 1), Block = (32, 1, 1). Only needed when norm_top_k != 0 or MoDES active.
// =========================================================================
__global__ void __launch_bounds__(32) moe_router_topk_finalize_kernel(
    int top_k,
    int norm_top_k,
    float res_scale,
    float modes_top_p,
    int* __restrict__ out_indices,
    float* __restrict__ out_weights
) {
    if (threadIdx.x != 0 || top_k <= 0 || top_k > 32) return;

    float w_buf[32];
    float orig_mass = 0.0f;
    if (norm_top_k != 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < top_k; k++) {
            sum_w += out_weights[k];
        }
        if (sum_w > 0.0f && isfinite(sum_w)) {
            float inv_w = 1.0f / sum_w;
            for (int k = 0; k < top_k; k++) {
                w_buf[k] = out_weights[k] * inv_w;
            }
            orig_mass = 1.0f;
        } else {
            float uni = 1.0f / (float)top_k;
            for (int k = 0; k < top_k; k++) {
                w_buf[k] = uni;
            }
            orig_mass = 1.0f;
        }
    } else {
        for (int k = 0; k < top_k; k++) {
            w_buf[k] = out_weights[k];
            orig_mass += w_buf[k];
        }
    }

    if (modes_top_p > 0.0f && modes_top_p < 1.0f && top_k > 1 && orig_mass > 0.0f && isfinite(orig_mass)) {
        float inv_orig = 1.0f / orig_mass;
        float kept_mass = w_buf[0];
        float cum_norm = w_buf[0] * inv_orig;
        int kept_count = 1;
        for (int k = 1; k < top_k; k++) {
            if (cum_norm >= modes_top_p) {
                out_indices[k] = -1;
                w_buf[k] = 0.0f;
            } else {
                kept_mass += w_buf[k];
                cum_norm += w_buf[k] * inv_orig;
                kept_count++;
            }
        }
        float renorm = (kept_count < top_k && kept_mass > 0.0f && isfinite(kept_mass))
            ? (orig_mass / kept_mass)
            : 1.0f;
        for (int k = 0; k < top_k; k++) {
            out_weights[k] = (out_indices[k] >= 0) ? (w_buf[k] * renorm * res_scale) : 0.0f;
        }
    } else {
        for (int k = 0; k < top_k; k++) {
            out_weights[k] = w_buf[k] * res_scale;
        }
    }
}

} // extern "C"


