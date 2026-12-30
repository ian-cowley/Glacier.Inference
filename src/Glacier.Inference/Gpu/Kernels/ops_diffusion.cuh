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
// 1 block of 128 threads per token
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
        d[i] = ((s[i] - mean) * inv_std) * (1.0f + scale[i]) + shift[i];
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
// =========================================================================
__global__ void flux_residual_gated(
    float* __restrict__ target,
    const float* __restrict__ update,
    const float* __restrict__ gate,
    int total_elements,
    int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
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

} // extern "C"
