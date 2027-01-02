// Glacier.Inference High-Performance CUDA Kernels
// Diffusion (FLUX.1 DiT), VAE & Video (Wan 2.1) Spatial/Norm Kernels
#pragma once

#include "common.cuh"

extern "C" {

// =========================================================================
// 17. Fused QK-Norm (RMSNorm) + 3D-RoPE for FLUX.1
// Grid: blockIdx.x = h (0..n_heads - 1), blockIdx.y = b (0..num_tokens - 1)
// Block: 128 threads (threadIdx.x = d in 0..127)
// =========================================================================
__global__ void flux_qk_norm_rope(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ query_scale,
    const float* __restrict__ key_scale,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int n_heads,
    int head_dim,
    int num_tokens
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads || b >= num_tokens) return;

    int tid = threadIdx.x; // 0..127
    size_t offset = (size_t)b * n_heads * head_dim + h * head_dim + tid;

    float q_val = q[offset];
    float k_val = k[offset];

    float q_sq = q_val * q_val;
    float k_sq = k_val * k_val;

    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);

    __shared__ float s_q_sum[4];
    __shared__ float s_k_sum[4];

    if (tid < 4) {
        s_q_sum[tid] = 0.0f;
        s_k_sum[tid] = 0.0f;
    }
    __syncthreads();

    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    if (lane_id == 0) {
        s_q_sum[warp_id] = q_sq;
        s_k_sum[warp_id] = k_sq;
    }
    __syncthreads();

    float total_q_sq = s_q_sum[0] + s_q_sum[1] + s_q_sum[2] + s_q_sum[3];
    float total_k_sq = s_k_sum[0] + s_k_sum[1] + s_k_sum[2] + s_k_sum[3];

    float inv_rms_q = rsqrtf((total_q_sq / 128.0f) + 1e-6f);
    float inv_rms_k = rsqrtf((total_k_sq / 128.0f) + 1e-6f);

    float q_norm = q_val * inv_rms_q * query_scale[tid];
    float k_norm = k_val * inv_rms_k * key_scale[tid];

    // 3D RoPE rotation: pairs (2*i, 2*i + 1)
    int pair_idx = tid / 2;
    float cos_val = rope_cos[b * 64 + pair_idx];
    float sin_val = rope_sin[b * 64 + pair_idx];

    // Neighbor exchange across pair
    float q_other = __shfl_xor_sync(0xFFFFFFFF, q_norm, 1);
    float k_other = __shfl_xor_sync(0xFFFFFFFF, k_norm, 1);

    float q_rot, k_rot;
    if ((tid & 1) == 0) {
        q_rot = q_norm * cos_val - q_other * sin_val;
        k_rot = k_norm * cos_val - k_other * sin_val;
    } else {
        q_rot = q_other * sin_val + q_norm * cos_val;
        k_rot = k_other * sin_val + k_norm * cos_val;
    }

    q[offset] = q_rot;
    k[offset] = k_rot;
}

// =========================================================================
// 18. Fused GELU + Concat for FLUX.1 SingleStreamBlocks:
// Concatenates attn_out [num_tokens, 3072] and GELU(qkv_mlp[:, 9216..21503])
// into dst [num_tokens, 15360]
// =========================================================================
__global__ void flux_fused_gelu_concat(
    const float* __restrict__ attn_out,
    const float* __restrict__ qkv_mlp,
    float* __restrict__ dst,
    int num_tokens
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = num_tokens * 15360;
    if (idx >= total_elements) return;

    int tok = idx / 15360;
    int col = idx % 15360;

    if (col < 3072) {
        dst[idx] = attn_out[tok * 3072 + col];
    } else {
        int mlp_col = col - 3072;
        float x = qkv_mlp[tok * 21504 + 9216 + mlp_col];
        // GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        float cdf = 0.5f * (1.0f + erff(x * 0.7071067811865475f));
        dst[idx] = x * cdf;
    }
}

// =========================================================================
// 18b. Pure In-Place GeLU Activation: x[i] = 0.5 * x * (1 + erf(x / sqrt(2)))
// =========================================================================
__global__ void flux_gelu_kernel(
    float* __restrict__ x,
    int count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        float val = x[idx];
        float cdf = 0.5f * (1.0f + erff(val * 0.7071067811865475f));
        x[idx] = val * cdf;
    }
}

// =========================================================================
// 19. AdaLN Modulation + LayerNorm: dst = ((x - mean) / std) * (1 + scale) + shift
// 1 block of 128 or 256 threads per token (Wave32/Wave64 safe, float4 vectorized)
// =========================================================================
__global__ void flux_adaln_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ shift,
    const float* __restrict__ scale,
    int num_tokens,
    int dim
) {
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    int tid = threadIdx.x;
    const float* s = src + (size_t)tok * dim;
    float* d = dst + (size_t)tok * dim;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        const float4* s4 = (const float4*)s;
        for (int i = tid; i < dim4; i += blockDim.x) {
            float4 v = s4[i];
            sum += v.x + v.y + v.z + v.w;
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float v = s[i];
            sum += v;
            sum_sq += v * v;
        }
    }

    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float s_sum[8];
    __shared__ float s_sum_sq[8];

    if (tid < 8) {
        s_sum[tid] = 0.0f;
        s_sum_sq[tid] = 0.0f;
    }
    __syncthreads();

    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    if (lane_id == 0 && warp_id < 8) {
        s_sum[warp_id] = sum;
        s_sum_sq[warp_id] = sum_sq;
    }
    __syncthreads();

    float total_sum = 0.0f;
    float total_sum_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        total_sum += s_sum[w];
        total_sum_sq += s_sum_sq[w];
    }

    float mean = total_sum / (float)dim;
    float var = fmaxf(0.0f, (total_sum_sq / (float)dim) - (mean * mean));
    float inv_std = rsqrtf(var + 1e-6f);

    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        const float4* s4 = (const float4*)s;
        float4* d4 = (float4*)d;
        const float4* sh4 = (const float4*)shift;
        const float4* sc4 = (const float4*)scale;
        for (int i = tid; i < dim4; i += blockDim.x) {
            float4 v = s4[i];
            float4 sh = sh4[i];
            float4 sc = sc4[i];
            float4 o;
            o.x = ((v.x - mean) * inv_std) * (1.0f + sc.x) + sh.x;
            o.y = ((v.y - mean) * inv_std) * (1.0f + sc.y) + sh.y;
            o.z = ((v.z - mean) * inv_std) * (1.0f + sc.z) + sh.z;
            o.w = ((v.w - mean) * inv_std) * (1.0f + sc.w) + sh.w;
            d4[i] = o;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            d[i] = ((s[i] - mean) * inv_std) * (1.0f + scale[i]) + shift[i];
        }
    }
}

// =========================================================================
// 19b. Affine LayerNorm: dst = ((x - mean) / std) * weight + bias
// 1 block of 128 threads per token
// =========================================================================
__global__ void layer_norm_affine_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int num_tokens,
    int dim
) {
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    int tid = threadIdx.x;
    const float* s = src + tok * dim;
    float* d = dst + tok * dim;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < dim; i += blockDim.x) {
        float v = s[i];
        sum += v;
        sum_sq += v * v;
    }

    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float s_sum[4];
    __shared__ float s_sum_sq[4];

    if (tid < 4) {
        s_sum[tid] = 0.0f;
        s_sum_sq[tid] = 0.0f;
    }
    __syncthreads();

    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    if (lane_id == 0) {
        s_sum[warp_id] = sum;
        s_sum_sq[warp_id] = sum_sq;
    }
    __syncthreads();

    float total_sum = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    float total_sum_sq = s_sum_sq[0] + s_sum_sq[1] + s_sum_sq[2] + s_sum_sq[3];

    float mean = total_sum / (float)dim;
    float var = fmaxf(0.0f, (total_sum_sq / (float)dim) - (mean * mean));
    float inv_std = rsqrtf(var + 1e-6f);

    for (int i = tid; i < dim; i += blockDim.x) {
        float w = weight ? weight[i] : 1.0f;
        float b = bias ? bias[i] : 0.0f;
        d[i] = ((s[i] - mean) * inv_std) * w + b;
    }
}

// =========================================================================
// 20. Residual Gated Add: target[i] += gate[i % dim] * update[i]
// Stride-safe float4 fast path when (dim & 3) == 0 && (total_elements & 3) == 0
// =========================================================================
__global__ void flux_residual_gated(
    float* __restrict__ target,
    const float* __restrict__ update,
    const float* __restrict__ gate,
    int total_elements,
    int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((dim & 3) == 0 && (total_elements & 3) == 0) {
        int total4 = total_elements >> 2;
        if (idx >= total4) return;
        int dim4 = dim >> 2;
        int stride4 = gridDim.x * blockDim.x;
        float4* t4 = (float4*)target;
        const float4* u4 = (const float4*)update;
        const float4* g4 = (const float4*)gate;
        for (int i = idx; i < total4; i += stride4) {
            int col4 = i % dim4;
            float4 t = t4[i];
            float4 u = u4[i];
            float4 g = g4[col4];
            t.x += g.x * u.x;
            t.y += g.y * u.y;
            t.z += g.z * u.z;
            t.w += g.w * u.w;
            t4[i] = t;
        }
        return;
    }

    if (idx >= total_elements) return;
    int col = idx % dim;
    target[idx] += gate[col] * update[idx];
}

// =========================================================================
// 21. Fused QKV Unpack + RMSNorm + 3D-RoPE for FLUX.1
// Unpacks Q, K, V from strided source (e.g. 21504 or 9216), normalizes Q & K,
// applies 3D-RoPE rotation, and stores contiguous [num_tokens, 3072] in q_dst, k_dst, v_dst
// =========================================================================
__global__ void flux_qkv_prep(
    const float* __restrict__ qkv_src,
    float* __restrict__ q_dst,
    float* __restrict__ k_dst,
    float* __restrict__ v_dst,
    const float* __restrict__ query_scale,
    const float* __restrict__ key_scale,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int src_stride,
    int n_heads,
    int head_dim,
    int num_tokens,
    int token_offset
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads || b >= num_tokens) return;

    int tid = threadIdx.x; // 0..127
    size_t src_offset = (size_t)b * src_stride + h * head_dim + tid;
    float q_val = qkv_src[src_offset];
    float k_val = qkv_src[src_offset + 3072];
    float v_val = qkv_src[src_offset + 6144];

    int global_t = token_offset + b;
    size_t dst_offset = (size_t)global_t * (n_heads * head_dim) + h * head_dim + tid;
    v_dst[dst_offset] = v_val;

    float q_sq = q_val * q_val;
    float k_sq = k_val * k_val;

    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);

    __shared__ float s_q_sum[4];
    __shared__ float s_k_sum[4];

    if (tid < 4) {
        s_q_sum[tid] = 0.0f;
        s_k_sum[tid] = 0.0f;
    }
    __syncthreads();

    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    if (lane_id == 0) {
        s_q_sum[warp_id] = q_sq;
        s_k_sum[warp_id] = k_sq;
    }
    __syncthreads();

    float total_q_sq = s_q_sum[0] + s_q_sum[1] + s_q_sum[2] + s_q_sum[3];
    float total_k_sq = s_k_sum[0] + s_k_sum[1] + s_k_sum[2] + s_k_sum[3];

    float inv_rms_q = rsqrtf((total_q_sq / 128.0f) + 1e-6f);
    float inv_rms_k = rsqrtf((total_k_sq / 128.0f) + 1e-6f);

    float q_norm = q_val * inv_rms_q * query_scale[tid];
    float k_norm = k_val * inv_rms_k * key_scale[tid];

    int pair_idx = tid / 2;
    float cos_val = rope_cos[global_t * 64 + pair_idx];
    float sin_val = rope_sin[global_t * 64 + pair_idx];

    float q_other = __shfl_xor_sync(0xFFFFFFFF, q_norm, 1);
    float k_other = __shfl_xor_sync(0xFFFFFFFF, k_norm, 1);

    float q_rot, k_rot;
    if ((tid & 1) == 0) {
        q_rot = q_norm * cos_val - q_other * sin_val;
        k_rot = k_norm * cos_val - k_other * sin_val;
    } else {
        q_rot = q_other * sin_val + q_norm * cos_val;
        k_rot = k_other * sin_val + k_norm * cos_val;
    }

    q_dst[dst_offset] = q_rot;
    k_dst[dst_offset] = k_rot;
}

// =========================================================================
// 15. Neural VAE Preprocess Latents: dst[i] = (src[i] / 0.3611f) + 0.1159f
// =========================================================================
__global__ void vae_scale_latents(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = (src[idx] / 0.3611f) + 0.1159f;
    }
}

// =========================================================================
// 16. Tiled High-Throughput VAE 2D Convolution 3x3 (stride=1, pad=1)
// Grid: blockIdx.x = (W + 15)/16, blockIdx.y = (H + 15)/16, blockIdx.z = oc
// Block: 16 x 16 (256 threads)
// =========================================================================
__global__ void conv2d_3x3(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int inC,
    int outC,
    int H,
    int W
) {
    int oc = blockIdx.z;
    if (oc >= outC) return;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int xBase = blockIdx.x * 16;
    int yBase = blockIdx.y * 16;
    int x = xBase + tx;
    int y = yBase + ty;

    int spatial = H * W;
    float sum = bias ? bias[oc] : 0.0f;
    const float* wOc = weight + (size_t)oc * inC * 9;

    __shared__ float s_tile[18][18];

    for (int ic = 0; ic < inC; ic++) {
        const float* pSrcIc = src + (size_t)ic * spatial;
        const float* wIc = wOc + ic * 9;

        #pragma unroll
        for (int idx = tid; idx < 324; idx += 256) {
            int sy = idx / 18;
            int sx = idx % 18;
            int gx = xBase - 1 + sx;
            int gy = yBase - 1 + sy;

            float val = 0.0f;
            if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
                val = pSrcIc[gy * W + gx];
            }
            s_tile[sy][sx] = val;
        }
        __syncthreads();

        if (x < W && y < H) {
            sum += s_tile[ty + 0][tx + 0] * wIc[0];
            sum += s_tile[ty + 0][tx + 1] * wIc[1];
            sum += s_tile[ty + 0][tx + 2] * wIc[2];

            sum += s_tile[ty + 1][tx + 0] * wIc[3];
            sum += s_tile[ty + 1][tx + 1] * wIc[4];
            sum += s_tile[ty + 1][tx + 2] * wIc[5];

            sum += s_tile[ty + 2][tx + 0] * wIc[6];
            sum += s_tile[ty + 2][tx + 1] * wIc[7];
            sum += s_tile[ty + 2][tx + 2] * wIc[8];
        }
        __syncthreads();
    }

    if (x < W && y < H) {
        dst[(size_t)oc * spatial + y * W + x] = sum;
    }
}

// =========================================================================
// 17. VAE 2D Convolution 1x1 (Pointwise Channel Projection)
// Grid: blockIdx.x = (spatial + 15)/16, blockIdx.y = (outC + 15)/16
// Block: 16 x 16 (256 threads)
// =========================================================================
__global__ void conv2d_1x1(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int inC,
    int outC,
    int spatial
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= spatial || oc >= outC) return;

    float sum = bias ? bias[oc] : 0.0f;
    const float* wRow = weight + (size_t)oc * inC;

    for (int ic = 0; ic < inC; ic++) {
        sum += wRow[ic] * src[(size_t)ic * spatial + i];
    }

    dst[(size_t)oc * spatial + i] = sum;
}

// =========================================================================
// 18. Fused GroupNorm (32 Groups) + Optional SiLU Activation
// Grid: blockIdx.x = g (0 .. groups - 1)
// Block: 256 threads
// =========================================================================
__global__ void group_norm_silu(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int channels,
    int spatial,
    int groups,
    int applySilu
) {
    int g = blockIdx.x;
    if (g >= groups) return;

    int channelsPerGroup = channels / groups;
    int groupSpatial = channelsPerGroup * spatial;

    float threadSum = 0.0f;
    float threadSumSq = 0.0f;

    for (int idx = threadIdx.x; idx < groupSpatial; idx += blockDim.x) {
        int cLocal = idx / spatial;
        int s = idx % spatial;
        int fullC = g * channelsPerGroup + cLocal;
        float val = src[(size_t)fullC * spatial + s];
        threadSum += val;
        threadSumSq += val * val;
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        threadSum += glacier_subwarp_shfl_down(threadSum, offset, WARP_SIZE);
        threadSumSq += glacier_subwarp_shfl_down(threadSumSq, offset, WARP_SIZE);
    }

    __shared__ float sSum[8];
    __shared__ float sSumSq[8];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    if (lane == 0) {
        sSum[wid] = threadSum;
        sSumSq[wid] = threadSumSq;
    }
    __syncthreads();

    if (wid == 0) {
        float valSum = (lane < blockDim.x / 32) ? sSum[lane] : 0.0f;
        float valSumSq = (lane < blockDim.x / 32) ? sSumSq[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset /= 2) {
            valSum += glacier_subwarp_shfl_down(valSum, offset, WARP_SIZE);
            valSumSq += glacier_subwarp_shfl_down(valSumSq, offset, WARP_SIZE);
        }
        if (lane == 0) {
            sSum[0] = valSum;
            sSumSq[0] = valSumSq;
        }
    }
    __syncthreads();

    float mean = sSum[0] / (float)groupSpatial;
    float var = fmaxf(0.0f, (sSumSq[0] / (float)groupSpatial) - (mean * mean));
    float invStd = rsqrtf(var + 1e-6f);

    for (int idx = threadIdx.x; idx < groupSpatial; idx += blockDim.x) {
        int cLocal = idx / spatial;
        int s = idx % spatial;
        int fullC = g * channelsPerGroup + cLocal;
        float gamma = weight[fullC];
        float beta = bias[fullC];
        float val = src[(size_t)fullC * spatial + s];
        float norm = ((val - mean) * invStd) * gamma + beta;
        if (applySilu) {
            norm = norm / (1.0f + __expf(-norm));
        }
        dst[(size_t)fullC * spatial + s] = norm;
    }
}

// =========================================================================
// 19. 2x Nearest-Neighbor Spatial Upsampling
// Grid: blockIdx.x = (outW + 15)/16, blockIdx.y = (outH + 15)/16, blockIdx.z = c
// Block: 16 x 16 (256 threads)
// =========================================================================
__global__ void upsample2x_nearest(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int channels,
    int inH,
    int inW
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;

    int outW = inW * 2;
    int outH = inH * 2;
    if (x >= outW || y >= outH || c >= channels) return;

    int inX = x / 2;
    int inY = y / 2;

    dst[(size_t)c * outH * outW + y * outW + x] = src[(size_t)c * inH * inW + inY * inW + inX];
}

// =========================================================================
// 20. Tensor Add: a[i] += b[i]
// =========================================================================
__global__ void tensor_add(
    float* __restrict__ a,
    const float* __restrict__ b,
    int count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        a[idx] += b[idx];
    }
}

// =========================================================================
// 21. VAE Spatial Self-Attention (FlashAttention with Online Softmax)
// Grid: blockIdx.x = i (0 .. spatial - 1)
// Block: 128 threads
// =========================================================================
__global__ void vae_spatial_attention(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int spatial,
    int channels,
    float scale
) {
    int i = blockIdx.x;
    if (i >= spatial) return;

    int tid = threadIdx.x;

    __shared__ float s_q[512];
    for (int c = tid; c < channels; c += blockDim.x) {
        s_q[c] = q[(size_t)c * spatial + i];
    }
    __syncthreads();

    float m = -1e30f;
    float l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    __shared__ float s_warp_sum[4];

    for (int j = 0; j < spatial; j++) {
        float dot = 0.0f;
        for (int c = tid; c < channels; c += blockDim.x) {
            dot += s_q[c] * k[(size_t)c * spatial + j];
        }
        dot = warp_reduce_sum(dot);
        int warp_id = tid / WARP_SIZE;
        int lane_id = tid % WARP_SIZE;
        if (lane_id == 0) s_warp_sum[warp_id] = dot;
        __syncthreads();

        float total_dot = s_warp_sum[0] + s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
        float s_j = total_dot * scale;

        float m_new = fmaxf(m, s_j);
        float alpha = expf(m - m_new);
        float w_j = expf(s_j - m_new);

        l = l * alpha + w_j;
        m = m_new;

        acc0 = acc0 * alpha + w_j * v[(size_t)(tid + 0) * spatial + j];
        acc1 = acc1 * alpha + w_j * v[(size_t)(tid + 128) * spatial + j];
        acc2 = acc2 * alpha + w_j * v[(size_t)(tid + 256) * spatial + j];
        acc3 = acc3 * alpha + w_j * v[(size_t)(tid + 384) * spatial + j];

        __syncthreads();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    attn_out[(size_t)(tid + 0) * spatial + i] = acc0 * inv_l;
    attn_out[(size_t)(tid + 128) * spatial + i] = acc1 * inv_l;
    attn_out[(size_t)(tid + 256) * spatial + i] = acc2 * inv_l;
    attn_out[(size_t)(tid + 384) * spatial + i] = acc3 * inv_l;
}

// =========================================================================
// 22. VAE RGB Planar Float -> Standard 24-bit Packed sRGB
// =========================================================================
__global__ void vae_clamp_rgb(
    const float* __restrict__ srcPlanar,
    unsigned char* __restrict__ dstRgb,
    int H,
    int W
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int spatial = H * W;
    int srcIdx = y * W + x;
    int dstIdx = (y * W + x) * 3;

    float r = srcPlanar[0 * spatial + srcIdx];
    float g = srcPlanar[1 * spatial + srcIdx];
    float b = srcPlanar[2 * spatial + srcIdx];

    int ir = (int)((r * 0.5f + 0.5f) * 255.0f);
    int ig = (int)((g * 0.5f + 0.5f) * 255.0f);
    int ib = (int)((b * 0.5f + 0.5f) * 255.0f);

    dstRgb[dstIdx]     = (unsigned char)(ir < 0 ? 0 : (ir > 255 ? 255 : ir));
    dstRgb[dstIdx + 1] = (unsigned char)(ig < 0 ? 0 : (ig > 255 ? 255 : ig));
    dstRgb[dstIdx + 2] = (unsigned char)(ib < 0 ? 0 : (ib > 255 ? 255 : ib));
}

// =========================================================================
// 23. Wan 3D VAE RMSNorm + Optional SiLU Activation across channels
// Grid: blockIdx.x = (spatial + 255) / 256
// Block: 256 threads (1 thread per spatial position s)
// =========================================================================
__global__ void wan_rmsnorm_silu(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ gamma,
    int channels,
    int spatial,
    int applySilu
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= spatial) return;

    float sumSq = 0.0f;
    for (int c = 0; c < channels; c++) {
        float val = src[(size_t)c * spatial + s];
        sumSq += val * val;
    }

    float invRms = rsqrtf((sumSq / (float)channels) + 1e-12f);

    for (int c = 0; c < channels; c++) {
        float norm = src[(size_t)c * spatial + s] * invRms * gamma[c];
        if (applySilu) {
            norm = norm / (1.0f + __expf(-norm));
        }
        dst[(size_t)c * spatial + s] = norm;
    }
}

// =========================================================================
// 24. Wan VAE Spatial Self-Attention (FlashAttention with Online Softmax, channels<=384)
// Grid: blockIdx.x = i (0 .. spatial - 1)
// Block: 128 threads
// =========================================================================
__global__ void wan_spatial_attention(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int spatial,
    int channels,
    float scale
) {
    int i = blockIdx.x;
    if (i >= spatial) return;

    int tid = threadIdx.x;

    __shared__ float s_q[512];
    for (int c = tid; c < channels; c += blockDim.x) {
        s_q[c] = q[(size_t)c * spatial + i];
    }
    __syncthreads();

    float m = -1e30f;
    float l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    __shared__ float s_warp_sum[4];

    for (int j = 0; j < spatial; j++) {
        float dot = 0.0f;
        for (int c = tid; c < channels; c += blockDim.x) {
            dot += s_q[c] * k[(size_t)c * spatial + j];
        }
        dot = warp_reduce_sum(dot);
        int warp_id = tid / WARP_SIZE;
        int lane_id = tid % WARP_SIZE;
        if (lane_id == 0) s_warp_sum[warp_id] = dot;
        __syncthreads();

        float total_dot = s_warp_sum[0] + s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
        float s_j = total_dot * scale;

        float m_new = fmaxf(m, s_j);
        float alpha = expf(m - m_new);
        float w_j = expf(s_j - m_new);

        l = l * alpha + w_j;
        m = m_new;

        if (tid + 0 < channels)   acc0 = acc0 * alpha + w_j * v[(size_t)(tid + 0) * spatial + j];
        if (tid + 128 < channels) acc1 = acc1 * alpha + w_j * v[(size_t)(tid + 128) * spatial + j];
        if (tid + 256 < channels) acc2 = acc2 * alpha + w_j * v[(size_t)(tid + 256) * spatial + j];

        __syncthreads();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (tid + 0 < channels)   attn_out[(size_t)(tid + 0) * spatial + i] = acc0 * inv_l;
    if (tid + 128 < channels) attn_out[(size_t)(tid + 128) * spatial + i] = acc1 * inv_l;
    if (tid + 256 < channels) attn_out[(size_t)(tid + 256) * spatial + i] = acc2 * inv_l;
}

// =========================================================================
// 25. Split-Half Rotary Position Embedding in VRAM (LTX-2 rope_type="split")
// Grid: blockIdx.x = tok (0..num_tokens-1), blockIdx.y = h (0..n_heads-1)
// Block: up to head_dim/2 threads (stride loop handles arbitrary even head_dim)
// =========================================================================
__global__ void rope_split_in_vram(
    float* __restrict__ qk,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int num_tokens,
    int n_heads,
    int head_dim
) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    if (tok >= num_tokens || h >= n_heads) return;

    int half = head_dim >> 1;
    size_t base = ((size_t)tok * n_heads + h) * head_dim;
    size_t c_base = (size_t)tok * half;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = qk[base + i];
        float x1 = qk[base + half + i];
        float c = rope_cos[c_base + i];
        float s = rope_sin[c_base + i];
        qk[base + i] = x0 * c - x1 * s;
        qk[base + half + i] = x1 * c + x0 * s;
    }
}

// =========================================================================
// 25b. Head-Banded Split-Half Rotary Position Embedding in VRAM
// Matches Lightricks LTX-2 split RoPE over inner_dim where each attention head
// receives its own frequency slice: cos/sin shape [num_tokens, n_heads, head_dim/2]
// Grid: blockIdx.x = tok (0..num_tokens-1), blockIdx.y = h (0..n_heads-1)
// =========================================================================
__global__ void rope_split_headband_in_vram(
    float* __restrict__ qk,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int num_tokens,
    int n_heads,
    int head_dim
) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    if (tok >= num_tokens || h >= n_heads) return;

    int half = head_dim >> 1;
    size_t base = ((size_t)tok * n_heads + h) * head_dim;
    size_t c_base = ((size_t)tok * n_heads + h) * half;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = qk[base + i];
        float x1 = qk[base + half + i];
        float c = rope_cos[c_base + i];
        float s = rope_sin[c_base + i];
        qk[base + i] = x0 * c - x1 * s;
        qk[base + half + i] = x1 * c + x0 * s;
    }
}

// =========================================================================
// 26. GPU 3D-Convolution im2col (kernel_size=3, stride=1) for Video VAE
// Input x:   [in_c, t, h, w]
// Output col:[tc * h * w, in_c * 27]
// Supports causal (it = max(0, ti + kt - 1)) vs replicate temporal padding,
// and reflect vs zero spatial padding. Wave32/Wave64 clean.
// =========================================================================
__device__ __forceinline__ int glacier_reflect_idx(int idx, int size) {
    if (size <= 1) return 0;
    if (idx < 0) return (-idx < size - 1) ? -idx : (size - 1);
    if (idx >= size) {
        int r = 2 * (size - 1) - idx;
        return (r > 0) ? r : 0;
    }
    return idx;
}

__global__ void conv3d_im2col_f32(
    const float* __restrict__ x,
    float* __restrict__ col,
    int in_c,
    int t,
    int h,
    int w,
    int t0,
    int tc,
    int causal,
    int reflect_pad
) {
    long long hw = (long long)h * w;
    long long total_n = (long long)t * hw;
    long long k_cols = (long long)in_c * 27;
    long long n_chunk = (long long)tc * hw;
    long long total = n_chunk * k_cols;

    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    long long pos = idx / k_cols;
    long long k = idx - pos * k_cols;

    int lt = (int)(pos / hw);
    long long rem = pos - (long long)lt * hw;
    int yi = (int)(rem / w);
    int xi = (int)(rem - (long long)yi * w);

    int ic = (int)(k / 27);
    int tap = (int)(k - (long long)ic * 27);
    int kt = (tap / 9) - 1;
    int rem_tap = tap % 9;
    int ky = (rem_tap / 3) - 1;
    int kx = (rem_tap % 3) - 1;

    int ti = t0 + lt;
    int it;
    if (causal != 0) {
        it = ti + kt - 1;
        if (it < 0) it = 0;
    } else {
        it = ti + kt;
        if (it < 0) it = 0;
        if (it >= t) it = t - 1;
    }

    int iy = yi + ky;
    int ix = xi + kx;
    if (reflect_pad != 0) {
        iy = glacier_reflect_idx(iy, h);
        ix = glacier_reflect_idx(ix, w);
        col[idx] = x[((long long)ic * total_n) + ((long long)it * hw) + ((long long)iy * w) + ix];
    } else {
        if (iy < 0 || iy >= h || ix < 0 || ix >= w) {
            col[idx] = 0.0f;
        } else {
            col[idx] = x[((long long)ic * total_n) + ((long long)it * hw) + ((long long)iy * w) + ix];
        }
    }
}

// =========================================================================
// 27. Scatter [n, out_c] GEMM output into channel-first [out_c, total_n]
// Grid: ((n * out_c + 255) / 256), Block: 256
// =========================================================================
__global__ void conv3d_scatter_ch_first_f32(
    const float* __restrict__ y_nt,
    float* __restrict__ y_ch,
    int out_c,
    int total_n,
    int out_off_t,
    int n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n * out_c;
    if (idx >= total) return;

    long long pos = idx / out_c;
    int oc = (int)(idx - pos * out_c);
    y_ch[(long long)oc * total_n + out_off_t + pos] = y_nt[idx];
}

// =========================================================================
// 28. Fused Per-Channel RMSNorm (+ optional SiLU) on [c, n]
// 1 thread per spatial-temporal position pos (coalesced across adjacent threads!)
// Grid: ((n + 255) / 256), Block: 256
// =========================================================================
__global__ void per_channel_rmsnorm_silu_f32(
    float* __restrict__ x,
    int c,
    int n,
    float eps,
    int apply_silu
) {
    int pos = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (pos >= n) return;

    float sum_sq = 0.0f;
    for (int ch = 0; ch < c; ch++) {
        float v = x[(long long)ch * n + pos];
        sum_sq += v * v;
    }
    float inv = rsqrtf((sum_sq / (float)c) + eps);
    if (apply_silu != 0) {
        for (int ch = 0; ch < c; ch++) {
            long long off = (long long)ch * n + pos;
            float v = x[off] * inv;
            x[off] = v / (1.0f + expf(-v));
        }
    } else {
        for (int ch = 0; ch < c; ch++) {
            x[(long long)ch * n + pos] *= inv;
        }
    }
}

// =========================================================================
// 29. LTX-2 Video VAE Upsampler3D 2x2x2 DepthToSpace + Residual + Frame-0 Drop
// Grid: ((out_c * (2*t - 1) * (2*h) * (2*w) + 255) / 256), Block: 256
// =========================================================================
__global__ void vae_upsample3d_residual_f32(
    const float* __restrict__ cy,
    const float* __restrict__ x,
    float* __restrict__ out,
    int out_c,
    int in_c,
    int t,
    int h,
    int w
) {
    int out_t = 2 * t - 1;
    int out_h = 2 * h;
    int out_w = 2 * w;
    long long total = (long long)out_c * out_t * out_h * out_w;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int ox = (int)(idx % out_w);
    long long tmp = idx / out_w;
    int oy = (int)(tmp % out_h);
    tmp /= out_h;
    int ot = (int)(tmp % out_t);
    int oc = (int)(tmp / out_t);

    int full_t = ot + 1;
    int ti = full_t >> 1;
    int dt = full_t & 1;
    int yi = oy >> 1;
    int dy = oy & 1;
    int xi = ox >> 1;
    int dx = ox & 1;

    int res_groups = in_c >> 3;
    int src_res_c = oc % res_groups;

    int conv_ch = (((oc * 2 + dt) * 2 + dy) * 2) + dx;
    int res_ch = (((src_res_c * 2 + dt) * 2 + dy) * 2) + dx;
    long long in_off = ((long long)ti * h + yi) * w + xi;
    long long in_stride = (long long)t * h * w;

    out[idx] = cy[(long long)conv_ch * in_stride + in_off] + x[(long long)res_ch * in_stride + in_off];
}

// =========================================================================
// 30. LTX-2 Video VAE Exact Unpatchify [C, T, H, W] -> RGB24 [T*pT, H*p, W*p, 3]
// Matches diffusers permute(0, 1, 5, 2, 6, 4, 7, 3)
// Grid: ((t * pt * h * p * w * p + 255) / 256), Block: 256
// =========================================================================
__global__ void vae_unpatchify_rgb24_f32(
    const float* __restrict__ feat,
    unsigned char* __restrict__ dst_rgb,
    int t,
    int h,
    int w,
    int p,
    int pt
) {
    int out_h = h * p;
    int out_w = w * p;
    int out_frames = t * pt;
    long long total_px = (long long)out_frames * out_h * out_w;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_px) return;

    int ox = (int)(idx % out_w);
    long long tmp = idx / out_w;
    int oy = (int)(tmp % out_h);
    int of = (int)(tmp / out_h);

    int xi = ox / p;
    int px = ox - xi * p;
    int yi = oy / p;
    int py = oy - yi * p;
    int ti = of / pt;
    int pti = of - ti * pt;

    long long spatial_stride = (long long)t * h * w;
    long long pos = ((long long)ti * h + yi) * w + xi;
    long long dst = idx * 3;

    #pragma unroll
    for (int oc = 0; oc < 3; oc++) {
        int src_ch = (((oc * pt) + pti) * p + px) * p + py;
        float v = feat[(long long)src_ch * spatial_stride + pos];
        float u = v * 0.5f + 0.5f;
        if (u < 0.0f) u = 0.0f;
        if (u > 1.0f) u = 1.0f;
        int b = (int)rintf(u * 255.0f);
        dst_rgb[dst + oc] = (unsigned char)(b < 0 ? 0 : (b > 255 ? 255 : b));
    }
}

// =========================================================================
// 31. LTX-2 Video VAE Frame-0 Replication for Causal Downsampler Conv
// Input x: [in_c, t, hw], Output xp: [in_c, t + pad_t, hw]
// =========================================================================
__global__ void vae_replicate_first_frame_f32(
    const float* __restrict__ x,
    float* __restrict__ xp,
    int in_c,
    int t,
    int hw,
    int pad_t
) {
    int pt = t + pad_t;
    long long total = (long long)in_c * pt * hw;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int s = (int)(idx % hw);
    long long tmp = idx / hw;
    int ti = (int)(tmp % pt);
    int ch = (int)(tmp / pt);

    int src_t = ti - pad_t;
    if (src_t < 0) src_t = 0;
    xp[idx] = x[((long long)ch * t + src_t) * hw + s];
}

// =========================================================================
// 32. LTX-2 Video VAE Downsampler3D SpaceToDepth + Group-Mean Residual
// Virtually replicates frame 0 when reading x (pad_t = st - 1).
// cx has shape [conv_c, t + st - 1, h, w].
// =========================================================================
__global__ void vae_downsample3d_residual_f32(
    const float* __restrict__ cx,
    const float* __restrict__ x,
    float* __restrict__ out,
    int conv_c,
    int in_c,
    int target_out_c,
    int t,
    int h,
    int w,
    int st,
    int sy,
    int sx
) {
    int pad_t = st - 1;
    int pt = t + pad_t;
    int out_t = pt / st;
    int out_h = h / sy;
    int out_w = w / sx;
    long long total = (long long)target_out_c * out_t * out_h * out_w;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int xi = (int)(idx % out_w);
    long long tmp = idx / out_w;
    int yi = (int)(tmp % out_h);
    tmp /= out_h;
    int ti = (int)(tmp % out_t);
    int oc = (int)(tmp / out_t);

    int stride_prod = st * sy * sx;
    int group_size = (in_c * stride_prod) / target_out_c;

    int conv_ic = oc / stride_prod;
    int rem = oc - conv_ic * stride_prod;
    int dt = rem / (sy * sx);
    int rem2 = rem - dt * (sy * sx);
    int dy = rem2 / sx;
    int dx = rem2 - dy * sx;

    long long pad_n = (long long)pt * h * w;
    long long src_n = (long long)t * h * w;
    int it = ti * st + dt;
    int iy = yi * sy + dy;
    int ix = xi * sx + dx;
    float cv = (conv_ic < conv_c) ? cx[(long long)conv_ic * pad_n + ((long long)it * h + iy) * w + ix] : 0.0f;

    float res_sum = 0.0f;
    int res_start = oc * group_size;
    for (int g = 0; g < group_size; g++) {
        int r_idx = res_start + g;
        int r_ic = r_idx / stride_prod;
        int r_rem = r_idx - r_ic * stride_prod;
        int r_dt = r_rem / (sy * sx);
        int r_rem2 = r_rem - r_dt * (sy * sx);
        int r_dy = r_rem2 / sx;
        int r_dx = r_rem2 - r_dy * sx;

        int src_t = (ti * st + r_dt) - pad_t;
        if (src_t < 0) src_t = 0;
        int src_y = yi * sy + r_dy;
        int src_x = xi * sx + r_dx;
        res_sum += x[(long long)r_ic * src_n + ((long long)src_t * h + src_y) * w + src_x];
    }
    out[idx] = cv + (res_sum / (float)group_size);
}

// =========================================================================
// 33. Fused Full-Token RMSNorm + Head-Banded Split-Half RoPE in VRAM (LTX-2)
// Replaces separate rms_norm_batch + rope_split_headband_in_vram kernel pair
// Grid: num_tokens, Block: 256 (Wave32/Wave64 safe)
// =========================================================================
__global__ void rmsnorm_rope_split_headband_f32(
    float* __restrict__ qk,
    const float* __restrict__ weight,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int num_tokens,
    int n_heads,
    int head_dim,
    float eps
) {
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    int tid = threadIdx.x;
    int dim = n_heads * head_dim;
    size_t tok_base = (size_t)tok * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = qk[tok_base + i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float s_sum[8];
    if (tid < 8) s_sum[tid] = 0.0f;
    __syncthreads();

    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    if (lane_id == 0 && warp_id < 8) s_sum[warp_id] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) total_sq += s_sum[w];
    float inv = rsqrtf((total_sq / (float)dim) + eps);

    int half_d = head_dim >> 1;
    int total_pairs = n_heads * half_d;
    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int h = p / half_d;
        int i = p - h * half_d;
        size_t base = tok_base + (size_t)h * head_dim;
        size_t w_base = (size_t)h * head_dim;
        size_t c_base = ((size_t)tok * n_heads + h) * half_d;

        float x0 = qk[base + i] * inv * weight[w_base + i];
        float x1 = qk[base + half_d + i] * inv * weight[w_base + half_d + i];
        float c = rope_cos[c_base + i];
        float s = rope_sin[c_base + i];

        qk[base + i] = x0 * c - x1 * s;
        qk[base + half_d + i] = x1 * c + x0 * s;
    }
}

// =========================================================================
// 34. Gemma 3 RMSNorm: dst = src * inv_rms * (1 + weight) (supports in-place)
// Grid: rows, Block: 256 (Wave32/Wave64 safe)
// =========================================================================
__global__ void gemma_rmsnorm_f32(
    const float* __restrict__ src,
    const float* __restrict__ weight,
    float* __restrict__ dst,
    int rows,
    int dim,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;

    int tid = threadIdx.x;
    size_t base = (size_t)r * dim;
    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = src[base + i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float s_sum[8];
    if (tid < 8) s_sum[tid] = 0.0f;
    __syncthreads();

    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    if (lane_id == 0 && warp_id < 8) s_sum[warp_id] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) total_sq += s_sum[w];
    float inv = rsqrtf((total_sq / (float)dim) + eps);

    for (int i = tid; i < dim; i += blockDim.x) {
        dst[base + i] = src[base + i] * inv * (1.0f + weight[i]);
    }
}

// =========================================================================
// 35. Gemma 3 Fused GeGLU (tanh GELU * up) in-place on gate
// =========================================================================
__global__ void gemma_gelu_mul_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float g = gate[idx];
    float gelu = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
    gate[idx] = gelu * up[idx];
}

// =========================================================================
// 36. Gemma 3 Causal Left-Padded Sliding-Window GQA Attention (online softmax)
// Grid: (n_heads_q, seq_len), Block: 128 (head_dim <= 256, Wave32/Wave64 safe)
// =========================================================================
__global__ void gemma_causal_gqa_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ mask,
    float* __restrict__ out,
    int seq_len,
    int n_heads_q,
    int n_heads_kv,
    int head_dim,
    float scale,
    int window
) {
    int h = blockIdx.x;
    int tq = blockIdx.y;
    if (h >= n_heads_q || tq >= seq_len) return;

    int tid = threadIdx.x;
    int ratio = n_heads_q / n_heads_kv;
    int kv_h = h / ratio;
    size_t q_base = ((size_t)tq * n_heads_q + h) * head_dim;

    float q0 = (tid < head_dim) ? q[q_base + tid] : 0.0f;
    float q1 = (tid + 128 < head_dim) ? q[q_base + tid + 128] : 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    int tk_start = tq - window + 1;
    if (tk_start < 0) tk_start = 0;

    __shared__ float s_dot[4];

    for (int tk = tk_start; tk <= tq; tk++) {
        if (mask[tk] == 0) continue;
        size_t kv_base = ((size_t)tk * n_heads_kv + kv_h) * head_dim;
        float dot = 0.0f;
        if (tid < head_dim) dot += q0 * k[kv_base + tid];
        if (tid + 128 < head_dim) dot += q1 * k[kv_base + tid + 128];

        dot = warp_reduce_sum(dot);
        if (tid < 4) s_dot[tid] = 0.0f;
        __syncthreads();

        int warp_id = tid / WARP_SIZE;
        int lane_id = tid % WARP_SIZE;
        if (lane_id == 0 && warp_id < 4) s_dot[warp_id] = dot;
        __syncthreads();

        float total_dot = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
        float s_j = total_dot * scale;
        float m_new = fmaxf(m, s_j);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float w_j = expf(s_j - m_new);
        l = l * alpha + w_j;
        m = m_new;

        if (tid < head_dim) a0 = a0 * alpha + w_j * v[kv_base + tid];
        if (tid + 128 < head_dim) a1 = a1 * alpha + w_j * v[kv_base + tid + 128];
        __syncthreads();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (tid < head_dim) out[q_base + tid] = a0 * inv_l;
    if (tid + 128 < head_dim) out[q_base + tid + 128] = a1 * inv_l;
}

// =========================================================================
// 37. Fused AdaLN + Q8_1 Quantizer (DiT: eliminates DVY FP32 write+read!)
//     Matches flux_adaln_kernel + quantize_q8_1_batch layout bit-for-bit.
//     Grid: (num_tokens, 1, 1), Block: 256 (Wave32 & Wave64 safe, dim % 32 == 0)
// =========================================================================
__global__ void flux_adaln_q8_1_f32(
    const float* __restrict__ src,
    int8_t* __restrict__ xQ,
    float2* __restrict__ xDS,
    const float* __restrict__ shift,
    const float* __restrict__ scale,
    int num_tokens,
    int dim
) {
    int tok = (int)blockIdx.x;
    if (tok >= num_tokens) return;

    int tid = (int)threadIdx.x;
    int nb32 = dim >> 5;
    int n4 = dim >> 2;
    int lane8 = tid & 7;

    const float4* s4 = (const float4*)(src + (size_t)tok * dim);
    const float4* sh4 = (const float4*)shift;
    const float4* sc4 = (const float4*)scale;
    int* qDst = (int*)(xQ + (size_t)tok * dim);
    float2* dsDst = xDS + (size_t)tok * nb32;

    if (dim <= 4096) {
        float4 xc[4];
        float sum = 0.0f;
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int i4 = tid + k * 256;
            if (i4 < n4) {
                float4 v = s4[i4];
                xc[k] = v;
                sum += (v.x + v.y) + (v.z + v.w);
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            }
        }

        float total_sum = block_reduce_sum(sum);
        float total_sum_sq = block_reduce_sum(sum_sq);
        float mean = total_sum / (float)dim;
        float var = fmaxf(0.0f, (total_sum_sq / (float)dim) - (mean * mean));
        float inv_std = rsqrtf(var + 1e-6f);

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int blk = (tid >> 3) + k * 32;
            if (blk < nb32) {
                int i4 = tid + k * 256;
                float4 v = xc[k];
                float4 sh = sh4[i4];
                float4 sc = sc4[i4];
                float4 o;
                o.x = fmaf((v.x - mean) * inv_std, 1.0f + sc.x, sh.x);
                o.y = fmaf((v.y - mean) * inv_std, 1.0f + sc.y, sh.y);
                o.z = fmaf((v.z - mean) * inv_std, 1.0f + sc.z, sh.z);
                o.w = fmaf((v.w - mean) * inv_std, 1.0f + sc.w, sh.w);

                float d, s;
                qDst[i4] = q8_quantize_lane8_pack(o, d, s);
                if (lane8 == 0) dsDst[blk] = make_float2(d, s);
            }
        }
        return;
    }

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        float4 v = s4[i4];
        sum += (v.x + v.y) + (v.z + v.w);
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sum = block_reduce_sum(sum);
    float total_sum_sq = block_reduce_sum(sum_sq);
    float mean = total_sum / (float)dim;
    float var = fmaxf(0.0f, (total_sum_sq / (float)dim) - (mean * mean));
    float inv_std = rsqrtf(var + 1e-6f);

    for (int blk = tid >> 3; blk < nb32; blk += 32) {
        int i4 = blk * 8 + lane8;
        float4 v = s4[i4];
        float4 sh = sh4[i4];
        float4 sc = sc4[i4];
        float4 o;
        o.x = fmaf((v.x - mean) * inv_std, 1.0f + sc.x, sh.x);
        o.y = fmaf((v.y - mean) * inv_std, 1.0f + sc.y, sh.y);
        o.z = fmaf((v.z - mean) * inv_std, 1.0f + sc.z, sh.z);
        o.w = fmaf((v.w - mean) * inv_std, 1.0f + sc.w, sh.w);

        float d, s;
        qDst[i4] = q8_quantize_lane8_pack(o, d, s);
        if (lane8 == 0) dsDst[blk] = make_float2(d, s);
    }
}

// =========================================================================
// 38. Fused Exact GELU + Q8_1 Quantizer (DiT FFN down-proj: saves 115 GB DRAM!)
//     Grid: (((dim >> 5) + 31) / 32, num_tokens, 1), Block: 256 (Wave32 & Wave64 safe)
// =========================================================================
__global__ void flux_gelu_q8_1_f32(
    const float* __restrict__ src,
    int8_t* __restrict__ xQ,
    float2* __restrict__ xDS,
    int num_tokens,
    int dim
) {
    int tid = (int)threadIdx.x;
    int tok = (int)blockIdx.y;
    int blk = (int)blockIdx.x * 32 + (tid >> 3);
    int lane8 = tid & 7;
    int nb32 = dim >> 5;
    if (tok >= num_tokens || blk >= nb32) return;

    size_t idx4 = (size_t)blk * 8 + lane8;
    float4 v = ((const float4*)(src + (size_t)tok * dim))[idx4];
    float4 o;
    o.x = v.x * (0.5f * (1.0f + erff(v.x * 0.7071067811865475f)));
    o.y = v.y * (0.5f * (1.0f + erff(v.y * 0.7071067811865475f)));
    o.z = v.z * (0.5f * (1.0f + erff(v.z * 0.7071067811865475f)));
    o.w = v.w * (0.5f * (1.0f + erff(v.w * 0.7071067811865475f)));

    float d, s;
    ((int*)(xQ + (size_t)tok * dim))[idx4] = q8_quantize_lane8_pack(o, d, s);
    if (lane8 == 0) {
        xDS[(size_t)tok * nb32 + blk] = make_float2(d, s);
    }
}

// =========================================================================
// 39. Fused Batched RMSNorm + Q8_1 Quantizer (weight == nullptr => unit scale)
//     Grid: (num_tokens, 1, 1), Block: 256 (Wave32 & Wave64 safe, dim % 32 == 0)
// =========================================================================
__global__ void rms_norm_q8_1_batch(
    const float* __restrict__ src,
    const float* __restrict__ weight,
    int8_t* __restrict__ xQ,
    float2* __restrict__ xDS,
    int num_tokens,
    int dim,
    float eps
) {
    int tok = (int)blockIdx.x;
    if (tok >= num_tokens) return;

    int tid = (int)threadIdx.x;
    int nb32 = dim >> 5;
    int n4 = dim >> 2;
    int lane8 = tid & 7;

    const float4* s4 = (const float4*)(src + (size_t)tok * dim);
    const float4* w4 = (const float4*)weight;
    int* qDst = (int*)(xQ + (size_t)tok * dim);
    float2* dsDst = xDS + (size_t)tok * nb32;

    if (dim <= 4096) {
        float4 xc[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int i4 = tid + k * 256;
            if (i4 < n4) {
                float4 v = s4[i4];
                xc[k] = v;
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            }
        }
        float total_sq = block_reduce_sum(sum_sq);
        float inv = rsqrtf((total_sq / (float)dim) + eps);

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int blk = (tid >> 3) + k * 32;
            if (blk < nb32) {
                int i4 = tid + k * 256;
                float4 v = xc[k];
                float4 o;
                if (w4 != nullptr) {
                    float4 w = w4[i4];
                    o.x = v.x * inv * w.x;
                    o.y = v.y * inv * w.y;
                    o.z = v.z * inv * w.z;
                    o.w = v.w * inv * w.w;
                } else {
                    o.x = v.x * inv;
                    o.y = v.y * inv;
                    o.z = v.z * inv;
                    o.w = v.w * inv;
                }
                float d, s;
                qDst[i4] = q8_quantize_lane8_pack(o, d, s);
                if (lane8 == 0) dsDst[blk] = make_float2(d, s);
            }
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        float4 v = s4[i4];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sq = block_reduce_sum(sum_sq);
    float inv = rsqrtf((total_sq / (float)dim) + eps);

    for (int blk = tid >> 3; blk < nb32; blk += 32) {
        int i4 = blk * 8 + lane8;
        float4 v = s4[i4];
        float4 o;
        if (w4 != nullptr) {
            float4 w = w4[i4];
            o.x = v.x * inv * w.x;
            o.y = v.y * inv * w.y;
            o.z = v.z * inv * w.z;
            o.w = v.w * inv * w.w;
        } else {
            o.x = v.x * inv;
            o.y = v.y * inv;
            o.z = v.z * inv;
            o.w = v.w * inv;
        }
        float d, s;
        qDst[i4] = q8_quantize_lane8_pack(o, d, s);
        if (lane8 == 0) dsDst[blk] = make_float2(d, s);
    }
}

// =========================================================================
// InfiniteTalk L-RoPE 1D Position Map from Ref Attention Map [3, seq_len]
// Single-block kernel (grid=(1,1,1), block=(256,1,1)) - zero D2H sync!
// Matches MeiGen-AI/InfiniteTalk SingleStreamMutiAttention.forward.
// =========================================================================
__global__ void infinitetalk_lrope_pos_from_map(
    const float* __restrict__ attnMap,
    float* __restrict__ outPos,
    int seqLen,
    float h1Min,
    float h1Max,
    float h2Min,
    float h2Max,
    float bakPos)
{
    int tid = (int)threadIdx.x;
    float min0 = 1e30f, max0 = -1e30f;
    float min1 = 1e30f, max1 = -1e30f;

    for (int i = tid; i < seqLen; i += 256) {
        float v0 = attnMap[i];
        float v1 = attnMap[seqLen + i];
        min0 = fminf(min0, v0);
        max0 = fmaxf(max0, v0);
        min1 = fminf(min1, v1);
        max1 = fmaxf(max1, v1);
    }

    __shared__ float sMin0[256], sMax0[256], sMin1[256], sMax1[256];
    sMin0[tid] = min0;
    sMax0[tid] = max0;
    sMin1[tid] = min1;
    sMax1[tid] = max1;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sMin0[tid] = fminf(sMin0[tid], sMin0[tid + stride]);
            sMax0[tid] = fmaxf(sMax0[tid], sMax0[tid + stride]);
            sMin1[tid] = fminf(sMin1[tid], sMin1[tid + stride]);
            sMax1[tid] = fmaxf(sMax1[tid], sMax1[tid + stride]);
        }
        __syncthreads();
    }

    float gMin0 = sMin0[0], gMax0 = sMax0[0];
    float gMin1 = sMin1[0], gMax1 = sMax1[0];
    float invRange0 = (h1Max - h1Min) / (gMax0 - gMin0 + 1e-8f);
    float invRange1 = (h2Max - h2Min) / (gMax1 - gMin1 + 1e-8f);

    for (int i = tid; i < seqLen; i += 256) {
        float m0 = attnMap[i];
        float m1 = attnMap[seqLen + i];
        float m2 = attnMap[2 * seqLen + i];

        // PyTorch argmax tie-break: smallest index wins (strict >)
        int best = 0;
        float bestVal = m0;
        if (m1 > bestVal) { best = 1; bestVal = m1; }
        if (m2 > bestVal) { best = 2; }

        if (best == 0) {
            outPos[i] = (m0 - gMin0) * invRange0 + h1Min;
        } else if (best == 1) {
            outPos[i] = (m1 - gMin1) * invRange1 + h2Min;
        } else {
            outPos[i] = bakPos;
        }
    }
}

// =========================================================================
// InfiniteTalk 1D Rotary Positional Embedding (adjacent-pair rotate_half)
// data: [totalTokens, nHeads, headDim] in-place FP32
// pos:  [posLen] indexed as pos[t % posLen]
// grid=(totalTokens, nHeads, 1), block=(headDim/2, 1, 1)
// =========================================================================
__global__ void rope_1d_positions_f32(
    float* __restrict__ data,
    const float* __restrict__ pos,
    int totalTokens,
    int nHeads,
    int headDim,
    int posLen,
    float baseTheta)
{
    int j = (int)threadIdx.x;
    int t = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int halfDim = headDim >> 1;
    if (t >= totalTokens || h >= nHeads || j >= halfDim || posLen <= 0) return;

    float p = pos[t % posLen];
    float invFreq = powf(baseTheta, -(float)(2 * j) / (float)headDim);
    float angle = p * invFreq;
    float c, s;
    sincosf(angle, &s, &c);

    size_t idx = ((size_t)t * nHeads + h) * headDim + (size_t)(2 * j);
    float x0 = data[idx];
    float x1 = data[idx + 1];
    data[idx]     = fmaf(x0, c, -x1 * s);
    data[idx + 1] = fmaf(x1, c,  x0 * s);
}

// =========================================================================
// Fused Wan RMSNorm + 3D RoPE (headDim=128) + FP32->FP16 write
// Eliminates 3 global passes (_dTmp RMW x2 + F32->F16 cast) per Q and K!
// Grid: (numTokens, 1, 1), Block: 256 (Wave32 & Wave64 safe)
// =========================================================================
__global__ void wan_rmsnorm_rope3d_f16(
    const float* __restrict__ src,
    const float* __restrict__ normW,
    const float* __restrict__ ropeCos,
    const float* __restrict__ ropeSin,
    __half* __restrict__ dstF16,
    int numTokens,
    int nHeads,
    int dim,
    float eps)
{
    int tok = (int)blockIdx.x;
    if (tok >= numTokens) return;
    int tid = (int)threadIdx.x;
    int n4 = dim >> 2;
    const float4* s4 = (const float4*)(src + (size_t)tok * dim);

    float sum_sq = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        float4 v = s4[i4];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sq = block_reduce_sum(sum_sq);
    float inv = rsqrtf((total_sq / (float)dim) + eps);

    // Adjacent-pair RoPE (headDim == 128 => 64 pairs per head)
    const float* cPtr = ropeCos + (size_t)tok * 64;
    const float* sPtr = ropeSin + (size_t)tok * 64;
    __half2* d2 = (__half2*)(dstF16 + (size_t)tok * dim);
    int nPairs = dim >> 1;
    const float2* src2 = (const float2*)(src + (size_t)tok * dim);
    const float2* w2 = (const float2*)normW;

    for (int pi = tid; pi < nPairs; pi += 256) {
        int p = pi & 63;
        float2 v = src2[pi];
        float2 w = w2[pi];
        float x = v.x * inv * w.x;
        float y = v.y * inv * w.y;
        float c = cPtr[p];
        float s = sPtr[p];
        float rx = fmaf(x, c, -y * s);
        float ry = fmaf(x, s,  y * c);
        d2[pi] = __floats2half2_rn(
            fminf(fmaxf(rx, -65504.0f), 65504.0f),
            fminf(fmaxf(ry, -65504.0f), 65504.0f));
    }
}

// =========================================================================
// Fused Wan AdaLN -> Q8_1 + optional FP16 (eliminates separate Cast + Quantize!)
// Grid: (numTokens, 1, 1), Block: 256 (Wave32 & Wave64 safe, dim % 32 == 0)
// =========================================================================
__global__ void wan_adaln_q8_1_f16(
    const float* __restrict__ src,
    int8_t* __restrict__ xQ,
    float2* __restrict__ xDS,
    __half* __restrict__ dstF16,
    const float* __restrict__ shift,
    const float* __restrict__ scale,
    int numTokens,
    int dim)
{
    int tok = (int)blockIdx.x;
    if (tok >= numTokens) return;
    int tid = (int)threadIdx.x;
    int nb32 = dim >> 5;
    int n4 = dim >> 2;
    int lane8 = tid & 7;

    const float4* s4 = (const float4*)(src + (size_t)tok * dim);
    const float4* sh4 = (const float4*)shift;
    const float4* sc4 = (const float4*)scale;
    int* qDst = (int*)(xQ + (size_t)tok * dim);
    float2* dsDst = xDS + (size_t)tok * nb32;
    __half2* h2Dst = (dstF16 != nullptr) ? (__half2*)(dstF16 + (size_t)tok * dim) : nullptr;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        float4 v = s4[i4];
        sum += (v.x + v.y) + (v.z + v.w);
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sum = block_reduce_sum(sum);
    float total_sq = block_reduce_sum(sum_sq);
    float mean = total_sum / (float)dim;
    float inv_std = rsqrtf(fmaxf(0.0f, (total_sq / (float)dim) - (mean * mean)) + 1e-6f);

    for (int blk = tid >> 3; blk < nb32; blk += 32) {
        int i4 = blk * 8 + lane8;
        float4 v = s4[i4];
        float4 sh = sh4[i4];
        float4 sc = sc4[i4];
        float4 o;
        o.x = fmaf((v.x - mean) * inv_std, 1.0f + sc.x, sh.x);
        o.y = fmaf((v.y - mean) * inv_std, 1.0f + sc.y, sh.y);
        o.z = fmaf((v.z - mean) * inv_std, 1.0f + sc.z, sh.z);
        o.w = fmaf((v.w - mean) * inv_std, 1.0f + sc.w, sh.w);
        if (h2Dst != nullptr) {
            h2Dst[i4 * 2]     = __floats2half2_rn(fminf(fmaxf(o.x, -65504.0f), 65504.0f), fminf(fmaxf(o.y, -65504.0f), 65504.0f));
            h2Dst[i4 * 2 + 1] = __floats2half2_rn(fminf(fmaxf(o.z, -65504.0f), 65504.0f), fminf(fmaxf(o.w, -65504.0f), 65504.0f));
        }
        float d, s;
        qDst[i4] = q8_quantize_lane8_pack(o, d, s);
        if (lane8 == 0) dsDst[blk] = make_float2(d, s);
    }
}

// =========================================================================
// Fused Wan GELU -> Q8_1 + optional FP16 (eliminates 3 kernels -> 1!)
// Grid: (((dim >> 5) + 31) / 32, numTokens, 1), Block: 256 (Wave32 & Wave64 safe)
// =========================================================================
__global__ void wan_gelu_q8_1_f16(
    const float* __restrict__ src,
    int8_t* __restrict__ xQ,
    float2* __restrict__ xDS,
    __half* __restrict__ dstF16,
    int numTokens,
    int dim)
{
    int tid = (int)threadIdx.x;
    int tok = (int)blockIdx.y;
    int blk = (int)blockIdx.x * 32 + (tid >> 3);
    int lane8 = tid & 7;
    int nb32 = dim >> 5;
    if (tok >= numTokens || blk >= nb32) return;

    size_t idx4 = (size_t)blk * 8 + lane8;
    float4 v = ((const float4*)(src + (size_t)tok * dim))[idx4];
    float4 o;
    o.x = v.x * (0.5f * (1.0f + erff(v.x * 0.7071067811865475f)));
    o.y = v.y * (0.5f * (1.0f + erff(v.y * 0.7071067811865475f)));
    o.z = v.z * (0.5f * (1.0f + erff(v.z * 0.7071067811865475f)));
    o.w = v.w * (0.5f * (1.0f + erff(v.w * 0.7071067811865475f)));
    if (dstF16 != nullptr) {
        __half2* h2Dst = (__half2*)(dstF16 + (size_t)tok * dim);
        h2Dst[idx4 * 2]     = __floats2half2_rn(fminf(fmaxf(o.x, -65504.0f), 65504.0f), fminf(fmaxf(o.y, -65504.0f), 65504.0f));
        h2Dst[idx4 * 2 + 1] = __floats2half2_rn(fminf(fmaxf(o.z, -65504.0f), 65504.0f), fminf(fmaxf(o.w, -65504.0f), 65504.0f));
    }
    float d, s;
    ((int*)(xQ + (size_t)tok * dim))[idx4] = q8_quantize_lane8_pack(o, d, s);
    if (lane8 == 0) {
        xDS[(size_t)tok * nb32 + blk] = make_float2(d, s);
    }
}

// =========================================================================
// Fast async stream-ordered FP32 zero fill (replaces sync cuMemsetD8)
// =========================================================================
__global__ void zero_f32_buf(float* __restrict__ dst, int count)
{
    int idx4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int base = idx4 * 4;
    if (base + 3 < count && (((uintptr_t)dst) & 15u) == 0u) {
        ((float4*)dst)[idx4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    for (int i = 0; i < 4; i++) {
        int pos = base + i;
        if (pos < count) dst[pos] = 0.0f;
    }
}

} // extern "C"

#include "conv3d_implicit_gemm.cuh"
