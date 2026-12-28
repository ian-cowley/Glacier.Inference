// Glacier.Inference Qwen 3.5 / 3.6 / 3.8 Hybrid Gated DeltaNet + Full-Attention CUDA Kernels
// Bit-exact CUDA port of Qwen35VulkanModel compute shaders for native full-GPU execution on NVIDIA.
#pragma once

#include "common.cuh"

extern "C" {

__device__ __forceinline__ float q35_warp_sum(float v) {
    v += glacier_subwarp_shfl_xor(v, 16, WARP_SIZE);
    v += glacier_subwarp_shfl_xor(v, 8, WARP_SIZE);
    v += glacier_subwarp_shfl_xor(v, 4, WARP_SIZE);
    v += glacier_subwarp_shfl_xor(v, 2, WARP_SIZE);
    v += glacier_subwarp_shfl_xor(v, 1, WARP_SIZE);
    return v;
}

__device__ __forceinline__ float q35_warp_max(float v) {
    v = fmaxf(v, glacier_subwarp_shfl_xor(v, 16, WARP_SIZE));
    v = fmaxf(v, glacier_subwarp_shfl_xor(v, 8, WARP_SIZE));
    v = fmaxf(v, glacier_subwarp_shfl_xor(v, 4, WARP_SIZE));
    v = fmaxf(v, glacier_subwarp_shfl_xor(v, 2, WARP_SIZE));
    v = fmaxf(v, glacier_subwarp_shfl_xor(v, 1, WARP_SIZE));
    return v;
}

// 1. RMSNorm: Grid = (rows), Block = 256
__global__ void q35_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int size,
    int rows,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)r * size;
    float* yr = y + (size_t)r * size;

    float sum = 0.0f;
    for (int i = tid; i < size; i += blockDim.x) {
        float v = xr[i];
        sum = fmaf(v, v, sum);
    }
    sum = q35_warp_sum(sum);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = sum;
    __syncthreads();

    float total = (tid < 8) ? s_w[tid] : 0.0f;
    if (tid < 32) total = q35_warp_sum(total);
    __shared__ float s_scale;
    if (tid == 0) s_scale = rsqrtf(total / (float)size + eps);
    __syncthreads();

    float sc = s_scale;
    for (int i = tid; i < size; i += blockDim.x) {
        yr[i] = xr[i] * sc * w[i];
    }
}

// 1b. Fused Residual Add + RMSNorm: x[r,i] += residual[r,i]; y[r,i] = rmsnorm(x[r])[i] * w[i]
//     Eliminates 128 kernel launches + 128 global read/writes of _dX per token!
//     Grid = (rows), Block = 256
__global__ void q35_add_rmsnorm(
    float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ w,
    float* __restrict__ y,
    int size,
    float eps
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    float* xr = x + (size_t)r * size;
    const float* rr = residual + (size_t)r * size;
    float* yr = y + (size_t)r * size;

    float sum = 0.0f;
    for (int i = tid; i < size; i += blockDim.x) {
        float v = xr[i] + rr[i];
        xr[i] = v;
        sum = fmaf(v, v, sum);
    }
    sum = q35_warp_sum(sum);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = sum;
    __syncthreads();

    float total = (tid < 8) ? s_w[tid] : 0.0f;
    if (tid < 32) total = q35_warp_sum(total);
    __shared__ float s_scale;
    if (tid == 0) s_scale = rsqrtf(total / (float)size + eps);
    __syncthreads();

    float sc = s_scale;
    for (int i = tid; i < size; i += blockDim.x) {
        yr[i] = xr[i] * sc * w[i];
    }
}

// 2. SwiGLU: out[i] = silu(gate[i]) * up[i]
__global__ void q35_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// 3. In-place Add: a[i] += b[i]
__global__ void q35_add_inplace(
    float* __restrict__ a,
    const float* __restrict__ b,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] += b[i];
    }
}

// 4. Small F32 MatVec (ssm_alpha / ssm_beta): Grid = ((N + 3) / 4), Block = 128 (4 warps = 4 rows)
__global__ void q35_f32_matvec(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float* wr = W + (size_t)row * K;
    float sum = 0.0f;
    if ((K & 3) == 0) {
        int k4 = K >> 2;
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < k4; i += 32) {
            float4 wv = __ldg(&wr4[i]);
            float4 xv = __ldg(&x4[i]);
            sum = fmaf(wv.x, xv.x, sum);
            sum = fmaf(wv.y, xv.y, sum);
            sum = fmaf(wv.z, xv.z, sum);
            sum = fmaf(wv.w, xv.w, sum);
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            sum = fmaf(__ldg(&wr[i]), __ldg(&x[i]), sum);
        }
    }
    sum = q35_warp_sum(sum);
    if (lane == 0) y[row] = sum;
}

// 5. GDN Depthwise Causal Conv1D (kernel=4) + SiLU + rolling history state [channels][3]
__global__ void q35_gdn_conv(
    const float* __restrict__ qkv,
    const float* __restrict__ cw,
    float* __restrict__ cs,
    float* __restrict__ out,
    int channels
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int s3 = c * 3;
    int w4 = c * 4;
    float h0 = cs[s3], h1 = cs[s3 + 1], h2 = cs[s3 + 2];
    float x = qkv[c];
    float acc = h0 * cw[w4] + h1 * cw[w4 + 1] + h2 * cw[w4 + 2] + x * cw[w4 + 3];
    cs[s3] = h1; cs[s3 + 1] = h2; cs[s3 + 2] = x;
    out[c] = acc / (1.0f + expf(-acc));
}

// 6. GDN Per-Group L2 Normalization of Q and K (stateDim = 128): Grid = (nGroups), Block = 128
__global__ void q35_gdn_l2(
    float* __restrict__ buf,
    int nGroups
) {
    int g = blockIdx.x;
    if (g >= nGroups) return;
    int t = threadIdx.x; // 0..127
    int qi = g * 128 + t;
    int ki = nGroups * 128 + g * 128 + t;
    float q = buf[qi];
    float k = buf[ki];

    float sq = q35_warp_sum(q * q);
    float sk = q35_warp_sum(k * k);
    __shared__ float rq[4], rk[4];
    if ((t & 31) == 0) {
        rq[t >> 5] = sq;
        rk[t >> 5] = sk;
    }
    __syncthreads();

    float sumQ = rq[0] + rq[1] + rq[2] + rq[3];
    float sumK = rk[0] + rk[1] + rk[2] + rk[3];
    float invQ = (sumQ > 1e-12f) ? (rsqrtf(sumQ + 1e-6f) * 0.08838834764831845f) : 0.0f; // 1/sqrt(128)
    float invK = (sumK > 1e-12f) ? rsqrtf(sumK + 1e-6f) : 0.0f;
    buf[qi] = q * invQ;
    buf[ki] = k * invK;
}

// 7. GDN Recurrent State Update: Grid = (nV), Block = 128 (stateDim = 128, transposed state St[h][j*128 + i])
__global__ void q35_gdn_rec(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ betaIn,
    const float* __restrict__ dtBias,
    const float* __restrict__ aW,
    float* __restrict__ st,
    float* __restrict__ y,
    int nK,
    int nV
) {
    int h = blockIdx.x;
    if (h >= nV) return;
    int i = threadIdx.x; // 0..127
    int g = h % nK;

    __shared__ float sq[128];
    __shared__ float sk[128];
    sq[i] = qkv[g * 128 + i];
    sk[i] = qkv[nK * 128 + g * 128 + i];
    __syncthreads();

    float a = alpha[h] + dtBias[h];
    float dt = (a > 20.0f) ? a : log1pf(expf(a));
    float decay = expf(aW[h] * dt);
    float beta = 1.0f / (1.0f + expf(-betaIn[h]));

    size_t base = (size_t)h * (128 * 128);
    float kv = 0.0f;
    #pragma unroll 4
    for (int j = 0; j < 128; j++) {
        kv = fmaf(st[base + j * 128 + i], sk[j], kv);
    }
    kv *= decay;

    float v = qkv[2 * nK * 128 + h * 128 + i];
    float delta = (v - kv) * beta;
    float dot = 0.0f;
    #pragma unroll 4
    for (int j = 0; j < 128; j++) {
        float s = fmaf(delta, sk[j], st[base + j * 128 + i] * decay);
        st[base + j * 128 + i] = s;
        dot = fmaf(s, sq[j], dot);
    }
    y[h * 128 + i] = dot;
}

// 10. Batched Bias Add: y[r, i] += bias[i], Grid = ((dim + 255) / 256, rows), Block = 256
__global__ void q35_bias_add_batch(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int dim,
    int rows
) {
    int r = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && i < dim) {
        y[(size_t)r * dim + i] += bias[i];
    }
}

// 11. Batched Small F32 MatMul: Grid = ((N + 3) / 4, rows), Block = 128
__global__ void q35_f32_matmat(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int rows
) {
    int r = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (r >= rows || row >= N) return;

    const float* wr = W + (size_t)row * K;
    const float* xr = x + (size_t)r * K;
    float sum = 0.0f;
    if ((K & 3) == 0) {
        int k4 = K >> 2;
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = lane; i < k4; i += 32) {
            float4 wv = __ldg(&wr4[i]);
            float4 xv = __ldg(&x4[i]);
            sum = fmaf(wv.x, xv.x, sum);
            sum = fmaf(wv.y, xv.y, sum);
            sum = fmaf(wv.z, xv.z, sum);
            sum = fmaf(wv.w, xv.w, sum);
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            sum = fmaf(__ldg(&wr[i]), __ldg(&xr[i]), sum);
        }
    }
    sum = q35_warp_sum(sum);
    if (lane == 0) y[(size_t)r * N + row] = sum;
}

// 12. Batched GDN Conv1D (sequential across rows in registers): Grid = ((channels + 255) / 256), Block = 256
__global__ void q35_gdn_conv_batch(
    const float* __restrict__ qkv,
    const float* __restrict__ cw,
    float* __restrict__ cs,
    float* __restrict__ out,
    int channels,
    int rows
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int s3 = c * 3;
    int w4 = c * 4;
    float h0 = cs[s3], h1 = cs[s3 + 1], h2 = cs[s3 + 2];
    float cw0 = cw[w4], cw1 = cw[w4 + 1], cw2 = cw[w4 + 2], cw3 = cw[w4 + 3];
    for (int t = 0; t < rows; t++) {
        size_t off = (size_t)t * channels + c;
        float x = qkv[off];
        float acc = h0 * cw0 + h1 * cw1 + h2 * cw2 + x * cw3;
        h0 = h1; h1 = h2; h2 = x;
        out[off] = acc / (1.0f + expf(-acc));
    }
    cs[s3] = h0; cs[s3 + 1] = h1; cs[s3 + 2] = h2;
}

// 12b. Batched GDN Conv1D with Per-Step Snapshot Capture: Grid = ((channels + 255) / 256), Block = 256
__global__ void q35_gdn_conv_batch_snap(
    const float* __restrict__ qkv,
    const float* __restrict__ cw,
    float* __restrict__ cs,
    float* __restrict__ out,
    int channels,
    int rows,
    float* __restrict__ s0,
    float* __restrict__ s1,
    float* __restrict__ s2,
    float* __restrict__ s3Ptr,
    float* __restrict__ s4,
    float* __restrict__ s5,
    float* __restrict__ s6
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int s3 = c * 3;
    int w4 = c * 4;
    float h0 = cs[s3], h1 = cs[s3 + 1], h2 = cs[s3 + 2];
    float cw0 = cw[w4], cw1 = cw[w4 + 1], cw2 = cw[w4 + 2], cw3 = cw[w4 + 3];
    for (int t = 0; t < rows; t++) {
        size_t off = (size_t)t * channels + c;
        float x = qkv[off];
        float acc = h0 * cw0 + h1 * cw1 + h2 * cw2 + x * cw3;
        h0 = h1; h1 = h2; h2 = x;
        out[off] = acc / (1.0f + expf(-acc));
        float* dst = (t == 0) ? s0 : (t == 1) ? s1 : (t == 2) ? s2 : (t == 3) ? s3Ptr : (t == 4) ? s4 : (t == 5) ? s5 : (t == 6) ? s6 : nullptr;
        if (dst != nullptr) {
            dst[s3] = h0; dst[s3 + 1] = h1; dst[s3 + 2] = h2;
        }
    }
    cs[s3] = h0; cs[s3 + 1] = h1; cs[s3 + 2] = h2;
}

// 13. Batched GDN L2 Norm: Grid = (nGroups, rows), Block = 128
__global__ void q35_gdn_l2_batch(
    float* __restrict__ buf,
    int nGroups,
    int stride,
    int rows
) {
    int g = blockIdx.x;
    int b = blockIdx.y;
    if (g >= nGroups || b >= rows) return;
    int t = threadIdx.x;
    float* rb = buf + (size_t)b * stride;
    int qi = g * 128 + t;
    int ki = nGroups * 128 + g * 128 + t;
    float q = rb[qi];
    float k = rb[ki];

    float sq = q35_warp_sum(q * q);
    float sk = q35_warp_sum(k * k);
    __shared__ float rq[4], rk[4];
    if ((t & 31) == 0) {
        rq[t >> 5] = sq;
        rk[t >> 5] = sk;
    }
    __syncthreads();

    float sumQ = rq[0] + rq[1] + rq[2] + rq[3];
    float sumK = rk[0] + rk[1] + rk[2] + rk[3];
    float invQ = (sumQ > 1e-12f) ? (rsqrtf(sumQ + 1e-6f) * 0.08838834764831845f) : 0.0f;
    float invK = (sumK > 1e-12f) ? rsqrtf(sumK + 1e-6f) : 0.0f;
    rb[qi] = q * invQ;
    rb[ki] = k * invK;
}

// 14. Batched GDN Recurrent Update (Register-Resident, zero-spill): Grid = (nV, 4, 1), Block = 128
__global__ void q35_gdn_rec_batch(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ betaIn,
    const float* __restrict__ dtBias,
    const float* __restrict__ aW,
    float* __restrict__ st,
    float* __restrict__ y,
    int nK,
    int nV,
    int qkvStride,
    int yStride,
    int rows
) {
    int h = blockIdx.x;
    int qtr = blockIdx.y; // 0..3 -> 32 V columns per block (128 total)
    if (h >= nV || qtr >= 4) return;
    int tid = threadIdx.x;
    int vLocal = tid & 31; // 0..31 (coalesced within warp)
    int kChunk = tid >> 5; // 0..3 (32 K rows per thread)
    int vGlobal = qtr * 32 + vLocal;
    int g = h % nK;
    float dtb = dtBias[h];
    float awh = aW[h];
    size_t base = (size_t)h * (128 * 128);
    int kBase = kChunk * 32;
    size_t hOff = base + (size_t)kBase * 128 + vGlobal;

    __shared__ float sq[128], sk[128], sRed[4][32], sDelta[32], sDecay, sBeta;

    float rs[32];
    #pragma unroll
    for (int j = 0; j < 32; j++) {
        rs[j] = st[hOff + (size_t)j * 128];
    }

    for (int t = 0; t < rows; t++) {
        const float* qt = qkv + (size_t)t * qkvStride;
        sq[tid] = qt[g * 128 + tid];
        sk[tid] = qt[nK * 128 + g * 128 + tid];
        if (tid == 0) {
            float a = alpha[(size_t)t * nV + h] + dtb;
            float dt = (a > 20.0f) ? a : log1pf(expf(a));
            sDecay = expf(awh * dt);
            sBeta = 1.0f / (1.0f + expf(-betaIn[(size_t)t * nV + h]));
        }
        __syncthreads();

        float decay = sDecay;
        float beta = sBeta;

        float kvPart = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            kvPart = fmaf(rs[j], sk[kBase + j], kvPart);
        }
        sRed[kChunk][vLocal] = kvPart;
        __syncthreads();

        if (kChunk == 0) {
            float kv = (sRed[0][vLocal] + sRed[1][vLocal] + sRed[2][vLocal] + sRed[3][vLocal]) * decay;
            float v = qt[2 * nK * 128 + h * 128 + vGlobal];
            sDelta[vLocal] = (v - kv) * beta;
        }
        __syncthreads();

        float delta = sDelta[vLocal];
        float dotPart = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            float s = fmaf(delta, sk[kBase + j], rs[j] * decay);
            rs[j] = s;
            dotPart = fmaf(s, sq[kBase + j], dotPart);
        }
        sRed[kChunk][vLocal] = dotPart;
        __syncthreads();

        if (kChunk == 0) {
            y[(size_t)t * yStride + h * 128 + vGlobal] =
                sRed[0][vLocal] + sRed[1][vLocal] + sRed[2][vLocal] + sRed[3][vLocal];
        }
    }

    #pragma unroll
    for (int j = 0; j < 32; j++) {
        st[hOff + (size_t)j * 128] = rs[j];
    }
}

// 14b. Batched GDN Recurrent Update with Per-Step Snapshot Capture: Grid = (nV, 4, 1), Block = 128
__global__ void q35_gdn_rec_batch_snap(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ betaIn,
    const float* __restrict__ dtBias,
    const float* __restrict__ aW,
    float* __restrict__ st,
    float* __restrict__ y,
    int nK,
    int nV,
    int qkvStride,
    int yStride,
    int rows,
    float* __restrict__ s0,
    float* __restrict__ s1,
    float* __restrict__ s2,
    float* __restrict__ s3,
    float* __restrict__ s4,
    float* __restrict__ s5,
    float* __restrict__ s6
) {
    int h = blockIdx.x;
    int qtr = blockIdx.y; // 0..3 -> 32 V columns per block
    if (h >= nV || qtr >= 4) return;
    int tid = threadIdx.x;
    int vLocal = tid & 31;
    int kChunk = tid >> 5;
    int vGlobal = qtr * 32 + vLocal;
    int g = h % nK;
    float dtb = dtBias[h];
    float awh = aW[h];
    size_t base = (size_t)h * (128 * 128);
    int kBase = kChunk * 32;
    size_t hOff = base + (size_t)kBase * 128 + vGlobal;

    __shared__ float sq[128], sk[128], sRed[4][32], sDelta[32], sDecay, sBeta;

    float rs[32];
    #pragma unroll
    for (int j = 0; j < 32; j++) {
        rs[j] = st[hOff + (size_t)j * 128];
    }

    for (int t = 0; t < rows; t++) {
        const float* qt = qkv + (size_t)t * qkvStride;
        sq[tid] = qt[g * 128 + tid];
        sk[tid] = qt[nK * 128 + g * 128 + tid];
        if (tid == 0) {
            float a = alpha[(size_t)t * nV + h] + dtb;
            float dt = (a > 20.0f) ? a : log1pf(expf(a));
            sDecay = expf(awh * dt);
            sBeta = 1.0f / (1.0f + expf(-betaIn[(size_t)t * nV + h]));
        }
        __syncthreads();

        float decay = sDecay;
        float beta = sBeta;

        float kvPart = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            kvPart = fmaf(rs[j], sk[kBase + j], kvPart);
        }
        sRed[kChunk][vLocal] = kvPart;
        __syncthreads();

        if (kChunk == 0) {
            float kv = (sRed[0][vLocal] + sRed[1][vLocal] + sRed[2][vLocal] + sRed[3][vLocal]) * decay;
            float v = qt[2 * nK * 128 + h * 128 + vGlobal];
            sDelta[vLocal] = (v - kv) * beta;
        }
        __syncthreads();

        float delta = sDelta[vLocal];
        float dotPart = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            float s = fmaf(delta, sk[kBase + j], rs[j] * decay);
            rs[j] = s;
            dotPart = fmaf(s, sq[kBase + j], dotPart);
        }
        sRed[kChunk][vLocal] = dotPart;
        __syncthreads();

        if (kChunk == 0) {
            y[(size_t)t * yStride + h * 128 + vGlobal] =
                sRed[0][vLocal] + sRed[1][vLocal] + sRed[2][vLocal] + sRed[3][vLocal];
        }

        float* snapDst = (t == 0) ? s0 : (t == 1) ? s1 : (t == 2) ? s2 : (t == 3) ? s3 : (t == 4) ? s4 : (t == 5) ? s5 : (t == 6) ? s6 : nullptr;
        if (snapDst != nullptr) {
            #pragma unroll
            for (int j = 0; j < 32; j++) {
                snapDst[hOff + (size_t)j * 128] = rs[j];
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 32; j++) {
        st[hOff + (size_t)j * 128] = rs[j];
    }
}

// 14c. Single-Pass LDG.E.128/STG.E.128 V-Major GDN Recurrent Update (llm.asm-style, 0 SMEM, 0 BAR):
//      State layout: St[h][v * 128 + k] (float4-contiguous across k=0..127).
//      Grid = (nV * 32, 1, 1), Block = 128 (4 warps/block = 4 V-columns/block, 1 warp/V-column).
__global__ void __launch_bounds__(128) q35_gdn_rec_vmajor(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ betaIn,
    const float* __restrict__ dtBias,
    const float* __restrict__ aW,
    float* __restrict__ st,
    float* __restrict__ y,
    int nK,
    int nV
) {
    int h = (int)blockIdx.x >> 5;
    if (h >= nV) return;
    int warp = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int v = (((int)blockIdx.x & 31) << 2) + warp;
    int g = h % nK;

    const float4* q4 = reinterpret_cast<const float4*>(qkv + (size_t)g * 128);
    const float4* k4 = reinterpret_cast<const float4*>(qkv + (size_t)(nK + g) * 128);
    float4* st4 = reinterpret_cast<float4*>(st + ((size_t)h * 128 + (size_t)v) * 128);

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    float4 sv = st4[lane];
    float4 qv = __ldg(&q4[lane]);
    float4 kv = __ldg(&k4[lane]);
    float a = __ldg(&alpha[h]) + __ldg(&dtBias[h]);
    float dt = (a > 20.0f) ? a : log1pf(expf(a));
    float decay = expf(__ldg(&aW[h]) * dt);
    float beta = 1.0f / (1.0f + expf(-__ldg(&betaIn[h])));
    float vVal = __ldg(&qkv[(size_t)(2 * nK + h) * 128 + v]);
#else
    float4 sv = st4[lane];
    float4 qv = q4[lane];
    float4 kv = k4[lane];
    float a = alpha[h] + dtBias[h];
    float dt = (a > 20.0f) ? a : log1pf(expf(a));
    float decay = expf(aW[h] * dt);
    float beta = 1.0f / (1.0f + expf(-betaIn[h]));
    float vVal = qkv[(size_t)(2 * nK + h) * 128 + v];
#endif

    float kvDot = fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, sv.w * kv.w)));
    kvDot = q35_warp_sum(kvDot) * decay;

    float delta = (vVal - kvDot) * beta;
    sv.x = fmaf(delta, kv.x, sv.x * decay);
    sv.y = fmaf(delta, kv.y, sv.y * decay);
    sv.z = fmaf(delta, kv.z, sv.z * decay);
    sv.w = fmaf(delta, kv.w, sv.w * decay);
    st4[lane] = sv;

    float outDot = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, sv.w * qv.w)));
    outDot = q35_warp_sum(outDot);
    if (lane == 0) {
        y[(size_t)h * 128 + v] = outDot;
    }
}

// 14d. Batched V-Major GDN Recurrent Update (Register-Resident float4, 0 SMEM, 0 BAR):
//      State layout: St[h][v * 128 + k]. Grid = (nV, 32, 1), Block = 128 (4 V-columns/block).
__global__ void __launch_bounds__(128) q35_gdn_rec_batch_vmajor(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ betaIn,
    const float* __restrict__ dtBias,
    const float* __restrict__ aW,
    float* __restrict__ st,
    float* __restrict__ y,
    int nK,
    int nV,
    int qkvStride,
    int yStride,
    int rows
) {
    int h = (int)blockIdx.x;
    int blkV = (int)blockIdx.y;
    if (h >= nV || blkV >= 32) return;
    int warp = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int v = (blkV << 2) + warp;
    int g = h % nK;

    float dtb = dtBias[h];
    float awh = aW[h];
    float4* st4 = reinterpret_cast<float4*>(st + ((size_t)h * 128 + (size_t)v) * 128);
    float4 sv = st4[lane];

    for (int t = 0; t < rows; t++) {
        const float* qt = qkv + (size_t)t * qkvStride;
        const float4* q4 = reinterpret_cast<const float4*>(qt + (size_t)g * 128);
        const float4* k4 = reinterpret_cast<const float4*>(qt + (size_t)(nK + g) * 128);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        float4 qv = __ldg(&q4[lane]);
        float4 kv = __ldg(&k4[lane]);
        float a = __ldg(&alpha[(size_t)t * nV + h]) + dtb;
        float dt = (a > 20.0f) ? a : log1pf(expf(a));
        float decay = expf(awh * dt);
        float beta = 1.0f / (1.0f + expf(-__ldg(&betaIn[(size_t)t * nV + h])));
        float vVal = __ldg(&qt[(size_t)(2 * nK + h) * 128 + v]);
#else
        float4 qv = q4[lane];
        float4 kv = k4[lane];
        float a = alpha[(size_t)t * nV + h] + dtb;
        float dt = (a > 20.0f) ? a : log1pf(expf(a));
        float decay = expf(awh * dt);
        float beta = 1.0f / (1.0f + expf(-betaIn[(size_t)t * nV + h]));
        float vVal = qt[(size_t)(2 * nK + h) * 128 + v];
#endif

        float kvDot = fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, sv.w * kv.w)));
        kvDot = q35_warp_sum(kvDot) * decay;

        float delta = (vVal - kvDot) * beta;
        sv.x = fmaf(delta, kv.x, sv.x * decay);
        sv.y = fmaf(delta, kv.y, sv.y * decay);
        sv.z = fmaf(delta, kv.z, sv.z * decay);
        sv.w = fmaf(delta, kv.w, sv.w * decay);

        float outDot = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, sv.w * qv.w)));
        outDot = q35_warp_sum(outDot);
        if (lane == 0) {
            y[(size_t)t * yStride + (size_t)h * 128 + v] = outDot;
        }
    }

    st4[lane] = sv;
}

// 14e. Batched V-Major GDN Recurrent Update with Per-Step Snapshot Capture (0 SMEM, 0 BAR):
//      State layout: St[h][v * 128 + k]. Grid = (nV, 32, 1), Block = 128.
__global__ void __launch_bounds__(128) q35_gdn_rec_batch_snap_vmajor(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ betaIn,
    const float* __restrict__ dtBias,
    const float* __restrict__ aW,
    float* __restrict__ st,
    float* __restrict__ y,
    int nK,
    int nV,
    int qkvStride,
    int yStride,
    int rows,
    float* __restrict__ s0,
    float* __restrict__ s1,
    float* __restrict__ s2,
    float* __restrict__ s3,
    float* __restrict__ s4,
    float* __restrict__ s5,
    float* __restrict__ s6
) {
    int h = (int)blockIdx.x;
    int blkV = (int)blockIdx.y;
    if (h >= nV || blkV >= 32) return;
    int warp = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int v = (blkV << 2) + warp;
    int g = h % nK;

    float dtb = dtBias[h];
    float awh = aW[h];
    size_t stOff = ((size_t)h * 128 + (size_t)v) * 128;
    float4* st4 = reinterpret_cast<float4*>(st + stOff);
    float4 sv = st4[lane];

    for (int t = 0; t < rows; t++) {
        const float* qt = qkv + (size_t)t * qkvStride;
        const float4* q4 = reinterpret_cast<const float4*>(qt + (size_t)g * 128);
        const float4* k4 = reinterpret_cast<const float4*>(qt + (size_t)(nK + g) * 128);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        float4 qv = __ldg(&q4[lane]);
        float4 kv = __ldg(&k4[lane]);
        float a = __ldg(&alpha[(size_t)t * nV + h]) + dtb;
        float dt = (a > 20.0f) ? a : log1pf(expf(a));
        float decay = expf(awh * dt);
        float beta = 1.0f / (1.0f + expf(-__ldg(&betaIn[(size_t)t * nV + h])));
        float vVal = __ldg(&qt[(size_t)(2 * nK + h) * 128 + v]);
#else
        float4 qv = q4[lane];
        float4 kv = k4[lane];
        float a = alpha[(size_t)t * nV + h] + dtb;
        float dt = (a > 20.0f) ? a : log1pf(expf(a));
        float decay = expf(awh * dt);
        float beta = 1.0f / (1.0f + expf(-betaIn[(size_t)t * nV + h]));
        float vVal = qt[(size_t)(2 * nK + h) * 128 + v];
#endif

        float kvDot = fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, sv.w * kv.w)));
        kvDot = q35_warp_sum(kvDot) * decay;

        float delta = (vVal - kvDot) * beta;
        sv.x = fmaf(delta, kv.x, sv.x * decay);
        sv.y = fmaf(delta, kv.y, sv.y * decay);
        sv.z = fmaf(delta, kv.z, sv.z * decay);
        sv.w = fmaf(delta, kv.w, sv.w * decay);

        float outDot = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, sv.w * qv.w)));
        outDot = q35_warp_sum(outDot);
        if (lane == 0) {
            y[(size_t)t * yStride + (size_t)h * 128 + v] = outDot;
        }

        float* snapDst = (t == 0) ? s0 : (t == 1) ? s1 : (t == 2) ? s2 : (t == 3) ? s3 : (t == 4) ? s4 : (t == 5) ? s5 : (t == 6) ? s6 : nullptr;
        if (snapDst != nullptr) {
            reinterpret_cast<float4*>(snapDst + stOff)[lane] = sv;
        }
    }

    st4[lane] = sv;
}

// 21. Copy slice: dst[i] = src[i]
__global__ void q35_copy_slice(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[i];
}

// Shared helper for Prism Hadamard forward activation rotation (with optional inline SwiGLU, GDN perm, and +/-1 signs)
// Grid = (k_cols / block_size, rows, 1), Block = 512, supports block_size <= 2048.
__device__ __forceinline__ void q35_prism_hadamard_exec(
    const float* __restrict__ x,
    const float* __restrict__ up,
    const float* __restrict__ signs,
    float* __restrict__ y,
    int8_t* __restrict__ xQ,
    float* __restrict__ xD,
    int k_cols,
    int block_size,
    int perm_hd,
    int perm_nk,
    int perm_rep
) {
    int blkBase = (int)blockIdx.x * block_size;
    int row = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    __shared__ float smem[2048];

    const float* xRow = x + (size_t)row * k_cols;
    const float* uRow = (up != nullptr) ? (up + (size_t)row * k_cols) : nullptr;
    for (int i = tid; i < block_size; i += (int)blockDim.x) {
        int outCol = blkBase + i;
        int srcCol = outCol;
        if (perm_rep > 1) {
            int ho = outCol / perm_hd;
            int d = outCol - ho * perm_hd;
            int k = ho / perm_rep;
            int r = ho - k * perm_rep;
            int hi = r * perm_nk + k;
            srcCol = hi * perm_hd + d;
        }
        float val = xRow[srcCol];
        if (uRow != nullptr) {
            val = (val / (1.0f + expf(-val))) * uRow[srcCol];
        }
        if (signs != nullptr) val *= signs[outCol];

        if (block_size >= 32) {
            #pragma unroll
            for (int len = 1; len < 32; len <<= 1) {
                float partner = glacier_subwarp_shfl_xor(val, len, WARP_SIZE);
                val = (lane & len) ? (partner - val) : (val + partner);
            }
        }
        smem[i] = val;
    }
    __syncthreads();

    int numPairs = block_size >> 1;
    int startLen = (block_size >= 32) ? 32 : 1;
    for (int len = startLen; len < block_size; len <<= 1) {
        int mask = len - 1;
        for (int p = tid; p < numPairs; p += (int)blockDim.x) {
            int i0 = ((p & ~mask) << 1) + (p & mask);
            int i1 = i0 + len;
            float u = smem[i0];
            float v = smem[i1];
            smem[i0] = u + v;
            smem[i1] = u - v;
        }
        __syncthreads();
    }

    float scale = rsqrtf((float)block_size);
    float* yRow = (y != nullptr) ? (y + (size_t)row * k_cols + blkBase) : nullptr;
    int8_t* qRow = (xQ != nullptr) ? (xQ + (size_t)row * k_cols + blkBase) : nullptr;
    float* dRow = (xD != nullptr) ? (xD + (size_t)row * (k_cols >> 6) + (blkBase >> 6)) : nullptr;
    int wid = tid >> 5;
    if (qRow != nullptr && dRow != nullptr) {
        for (int base = wid * 64; base < block_size; base += ((int)blockDim.x) * 2) {
            int i0 = base + lane;
            int i1 = base + 32 + lane;
            float v0 = smem[i0] * scale;
            float v1 = smem[i1] * scale;
            if (yRow != nullptr) { yRow[i0] = v0; yRow[i1] = v1; }
            float av = fmaxf(fabsf(v0), fabsf(v1));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                av = fmaxf(av, glacier_subwarp_shfl_xor(av, off, WARP_SIZE));
            }
            float d = av * (1.0f / 127.0f);
            float inv_d = (av > 0.0f) ? (127.0f / av) : 0.0f;
            int q0 = (int)rintf(v0 * inv_d);
            if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
            int q1 = (int)rintf(v1 * inv_d);
            if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
            qRow[i0] = (int8_t)q0;
            qRow[i1] = (int8_t)q1;
            if (lane == 0) dRow[base >> 6] = d;
        }
    } else if (yRow != nullptr) {
        for (int i = tid; i < block_size; i += (int)blockDim.x) {
            yRow[i] = smem[i] * scale;
        }
    }
}

__global__ void q35_concat2_batch(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ dst,
    int dim,
    int rows
) {
    int row = (int)blockIdx.y;
    int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (row >= rows || col >= dim) return;
    size_t dstBase = (size_t)row * (2 * dim);
    size_t srcIdx = (size_t)row * dim + col;
    dst[dstBase + col] = a[srcIdx];
    dst[dstBase + dim + col] = b[srcIdx];
}

__global__ void q35_quantize_q8_soa(
    const float* __restrict__ x,
    int8_t* __restrict__ xQ,
    float* __restrict__ xD,
    int k_cols,
    int rows
) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int blk = (int)blockIdx.x * 4 + (tid >> 5);
    int row = (int)blockIdx.y;
    int nb = k_cols >> 6;
    if (blk >= nb || row >= rows) return;

    int col0 = blk * 64 + lane;
    int col1 = col0 + 32;
    size_t rowOff = (size_t)row * k_cols;
    float v0 = x[rowOff + col0];
    float v1 = x[rowOff + col1];
    float av = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, glacier_subwarp_shfl_xor(av, off, WARP_SIZE));
    }
    float d = av * (1.0f / 127.0f);
    float inv_d = (av > 0.0f) ? (127.0f / av) : 0.0f;
    int q0 = (int)rintf(v0 * inv_d);
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    int q1 = (int)rintf(v1 * inv_d);
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    xQ[rowOff + col0] = (int8_t)q0;
    xQ[rowOff + col1] = (int8_t)q1;
    if (lane == 0) xD[(size_t)row * nb + blk] = d;
}

__global__ void q35_prism_hadamard_fwd(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    float* __restrict__ y,
    int k_cols,
    int block_size,
    int perm_hd,
    int perm_nk,
    int perm_rep
) {
    q35_prism_hadamard_exec(x, nullptr, signs, y, nullptr, nullptr, k_cols, block_size, perm_hd, perm_nk, perm_rep);
}

__global__ void q35_swiglu_prism_hadamard_fwd(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs,
    float* __restrict__ y,
    int k_cols,
    int block_size,
    int perm_hd,
    int perm_nk,
    int perm_rep
) {
    q35_prism_hadamard_exec(gate, up, signs, y, nullptr, nullptr, k_cols, block_size, perm_hd, perm_nk, perm_rep);
}

__global__ void q35_prism_hadamard_fwd_q8(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    float* __restrict__ yOpt,
    int8_t* __restrict__ xQ,
    float* __restrict__ xD,
    int k_cols,
    int block_size,
    int perm_hd,
    int perm_nk,
    int perm_rep
) {
    q35_prism_hadamard_exec(x, nullptr, signs, yOpt, xQ, xD, k_cols, block_size, perm_hd, perm_nk, perm_rep);
}

__global__ void q35_swiglu_prism_hadamard_fwd_q8(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs,
    float* __restrict__ yOpt,
    int8_t* __restrict__ xQ,
    float* __restrict__ xD,
    int k_cols,
    int block_size,
    int perm_hd,
    int perm_nk,
    int perm_rep
) {
    q35_prism_hadamard_exec(gate, up, signs, yOpt, xQ, xD, k_cols, block_size, perm_hd, perm_nk, perm_rep);
}

__global__ void q35_copy_row_dpos(
    const float* __restrict__ history,
    const int* __restrict__ dPos,
    float* __restrict__ dst,
    int dim
) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < dim) {
        int p = *dPos;
        dst[i] = history[(size_t)p * dim + i];
    }
}

__global__ void q35_copy_rows_dpos(
    const float* __restrict__ src,
    float* __restrict__ history,
    const int* __restrict__ dStartPos,
    int dim,
    int rows
) {
    int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int r = (int)blockIdx.y;
    if (r < rows && col < dim) {
        int p = (*dStartPos) + r;
        history[(size_t)p * dim + col] = src[(size_t)r * dim + col];
    }
}

} // extern "C"
