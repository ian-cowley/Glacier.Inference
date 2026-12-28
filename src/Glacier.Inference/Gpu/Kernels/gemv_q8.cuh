// Glacier.Inference High-Performance CUDA Kernels
// Fused RMSNorm+Q8_1 Quantizer + 2-Row/Warp INT8 dp4a GEMV Kernels (Q4_K, Q4_K SwiGLU, Q5_K, Q6_K, Q8_0)
#pragma once

#include "common.cuh"

extern "C" {

__device__ __forceinline__ uint32_t load_u32_unaligned_2b(const uint8_t* p) {
    const uint16_t* h = (const uint16_t*)p;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    return (uint32_t)__ldg(&h[0]) | ((uint32_t)__ldg(&h[1]) << 16);
#else
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
#endif
}

__device__ __forceinline__ float q8_0_block_dp4a_8w(
    const BlockQ8_0* blk,
    int l8,
    int2 x8,
    float dx
) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    float dw = __half2float(__ldg(&blk->d));
#else
    float dw = __half2float(blk->d);
#endif
    uint32_t q0 = load_u32_unaligned_2b((const uint8_t*)(blk->qs + l8));
    uint32_t q1 = load_u32_unaligned_2b((const uint8_t*)(blk->qs + l8 + 4));
    return (dw * dx) * (float)glacier_dp4a((int)q0, x8.x, glacier_dp4a((int)q1, x8.y, 0));
}

__device__ __forceinline__ int q8_quantize_lane8_pack(float4 v, float& out_d, float& out_s) {
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float s = (v.x + v.y) + (v.z + v.w);

    unsigned mask = 0xFFu << (threadIdx.x & 24);
    m = fmaxf(m, __shfl_xor_sync(mask, m, 1));
    m = fmaxf(m, __shfl_xor_sync(mask, m, 2));
    m = fmaxf(m, __shfl_xor_sync(mask, m, 4));
    s += __shfl_xor_sync(mask, s, 1);
    s += __shfl_xor_sync(mask, s, 2);
    s += __shfl_xor_sync(mask, s, 4);

    out_d = m * (1.0f / 127.0f);
    out_s = s;
    float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;

    int q0 = (int)rintf(v.x * inv_d); if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    int q1 = (int)rintf(v.y * inv_d); if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    int q2 = (int)rintf(v.z * inv_d); if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
    int q3 = (int)rintf(v.w * inv_d); if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

    uint32_t packed = ((uint32_t)q0 & 0xFFu)
                    | (((uint32_t)q1 & 0xFFu) << 8)
                    | (((uint32_t)q2 & 0xFFu) << 16)
                    | (((uint32_t)q3 & 0xFFu) << 24);
    return (int)packed;
}

// =========================================================================
// 1. Q8_1 Activation Quantizer (32-element blocks -> int8_t[K] + float2(d, sum_x)[K/32])
// =========================================================================
__global__ void quantize_q8_1_vec(
    const float* __restrict__ x,
    int8_t* __restrict__ xQ,
    float2* __restrict__ xDS,
    int k_cols
) {
    int tid = (int)threadIdx.x;
    int blk = (int)blockIdx.x * 32 + (tid >> 3);
    int lane8 = tid & 7;
    int nb32 = k_cols >> 5;
    if (blk >= nb32) return;

    float4 v = ((const float4*)x)[(size_t)blk * 8 + lane8];
    float d, s;
    ((int*)xQ)[(size_t)blk * 8 + lane8] = q8_quantize_lane8_pack(v, d, s);
    if (lane8 == 0) {
        xDS[blk] = make_float2(d, s);
    }
}

// =========================================================================
// 1b. Fused RMSNorm + Q8_1 Activation Quantizer (1 launch for Norm + Q8_1!)
//     Block = 256, Grid = 1, requires (size & 31) == 0
// =========================================================================
__global__ void rms_norm_q8_1_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ dst,
    int8_t* __restrict__ xQ,
    float2* __restrict__ xDS,
    int size,
    float eps
) {
    int tid = (int)threadIdx.x;
    int nb32 = size >> 5;
    int lane8 = tid & 7;
    int n4 = size >> 2;

    if (size <= 4096 && (size & 31) == 0) {
        float4 xc[4];
        float local_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int i4 = tid + k * 256;
            if (i4 < n4) {
                float4 xv = ((const float4*)x)[i4];
                xc[k] = xv;
                local_sum = fmaf(xv.x, xv.x, local_sum);
                local_sum = fmaf(xv.y, xv.y, local_sum);
                local_sum = fmaf(xv.z, xv.z, local_sum);
                local_sum = fmaf(xv.w, xv.w, local_sum);
            }
        }

        float total_sum = block_reduce_sum(local_sum);
        float rms = rsqrtf((total_sum / (float)size) + eps);

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int blk = (tid >> 3) + k * 32;
            if (blk < nb32) {
                int i4 = tid + k * 256;
                float4 xv = xc[k];
                float4 wv = ((const float4*)weight)[i4];
                float4 v;
                v.x = xv.x * rms * wv.x;
                v.y = xv.y * rms * wv.y;
                v.z = xv.z * rms * wv.z;
                v.w = xv.w * rms * wv.w;
                ((float4*)dst)[i4] = v;

                float d, s;
                ((int*)xQ)[i4] = q8_quantize_lane8_pack(v, d, s);
                if (lane8 == 0) {
                    xDS[blk] = make_float2(d, s);
                }
            }
        }
        return;
    }

    float local_sum = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        float4 xv = ((const float4*)x)[i4];
        local_sum = fmaf(xv.x, xv.x, local_sum);
        local_sum = fmaf(xv.y, xv.y, local_sum);
        local_sum = fmaf(xv.z, xv.z, local_sum);
        local_sum = fmaf(xv.w, xv.w, local_sum);
    }

    float total_sum = block_reduce_sum(local_sum);
    float rms = rsqrtf((total_sum / (float)size) + eps);

    for (int blk = tid >> 3; blk < nb32; blk += 32) {
        size_t idx4 = (size_t)blk * 8 + lane8;
        float4 xv = ((const float4*)x)[idx4];
        float4 wv = ((const float4*)weight)[idx4];
        float4 v;
        v.x = xv.x * rms * wv.x;
        v.y = xv.y * rms * wv.y;
        v.z = xv.z * rms * wv.z;
        v.w = xv.w * rms * wv.w;
        ((float4*)dst)[idx4] = v;

        float d, s;
        ((int*)xQ)[idx4] = q8_quantize_lane8_pack(v, d, s);
        if (lane8 == 0) {
            xDS[blk] = make_float2(d, s);
        }
    }
}

__device__ __forceinline__ void q4_5_k_scales(
    int chunk,
    uint32_t s0,
    uint32_t s1,
    uint32_t s2,
    uint8_t& sc0,
    uint8_t& m0,
    uint8_t& sc1,
    uint8_t& m1
) {
    // glacier_q4k_ldg_branchless
    uint32_t hi = (uint32_t)(chunk >> 1);
    uint32_t sh = (uint32_t)((chunk & 1) * 16);
    uint32_t a0 = (s0 >> sh) & 0xFFu;
    uint32_t a1 = (s0 >> (sh + 8u)) & 0xFFu;
    uint32_t b0 = (s1 >> sh) & 0xFFu;
    uint32_t b1 = (s1 >> (sh + 8u)) & 0xFFu;
    uint32_t c0 = (s2 >> sh) & 0xFFu;
    uint32_t c1 = (s2 >> (sh + 8u)) & 0xFFu;
    uint32_t lo_sc0 = a0 & 63u, lo_sc1 = a1 & 63u, lo_m0 = b0 & 63u, lo_m1 = b1 & 63u;
    uint32_t hi_sc0 = (c0 & 0x0Fu) | ((a0 >> 6) << 4);
    uint32_t hi_m0  = (c0 >> 4)    | ((b0 >> 6) << 4);
    uint32_t hi_sc1 = (c1 & 0x0Fu) | ((a1 >> 6) << 4);
    uint32_t hi_m1  = (c1 >> 4)    | ((b1 >> 6) << 4);
    sc0 = (uint8_t)(hi ? hi_sc0 : lo_sc0);
    m0  = (uint8_t)(hi ? hi_m0  : lo_m0);
    sc1 = (uint8_t)(hi ? hi_sc1 : lo_sc1);
    m1  = (uint8_t)(hi ? hi_m1  : lo_m1);
}

// Zero-I2F Magic-Float conversions (llm.asm SM86/SM89 optimization):
// Avoids quarter-rate XU/I2F stall pipe by encoding exact integers in FP32 exponent 2^23:
//   - signed idot * sc in [-480060..+480060]: IMAD(idot, sc, 0x4b400000) -> FADD -12582912.0f
//   - unsigned 6-bit m in [0..63]:           (m | 0x4b000000u)          -> FADD -8388608.0f
__device__ __forceinline__ float glacier_u2f_magic_u6(uint32_t v) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    return __uint_as_float(v | 0x4b000000u) - 8388608.0f;
#else
    return (float)v;
#endif
}

__device__ __forceinline__ float glacier_i2f_magic_s21(int v) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint32_t bits = (uint32_t)(v + 0x4b400000);
    return __uint_as_float(bits) - 12582912.0f;
#else
    return (float)v;
#endif
}

__device__ __forceinline__ float4 load_xds_pair(const float2* __restrict__ xDS, size_t b, int chunk) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    return __ldg(reinterpret_cast<const float4*>(&xDS[b * 8 + 2 * chunk]));
#else
    float2 a = xDS[b * 8 + 2 * chunk];
    float2 c = xDS[b * 8 + 2 * chunk + 1];
    return make_float4(a.x, a.y, c.x, c.y);
#endif
}

__device__ __forceinline__ void prefetch_q4k_block(
    const BlockQ4_K* __restrict__ blk,
    int lane_id,
    uint4& out_hdr,
    uint32_t& out_q
) {
    const uint32_t* w32 = (const uint32_t*)blk;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    out_hdr = __ldg((const uint4*)w32);
    out_q = __ldg(&w32[4 + lane_id]);
#else
    out_hdr = make_uint4(w32[0], w32[1], w32[2], w32[3]);
    out_q = w32[4 + lane_id];
#endif
}

__device__ __forceinline__ float q4k_block_dp4a_preloaded(
    uint4 hdr,
    uint32_t q,
    int chunk,
    int x1,
    int x2,
    float4 ds12
) {
    __half2 dm_h;
    memcpy(&dm_h, &hdr.x, sizeof(uint32_t));
    float2 dm_f = __half22float2(dm_h);

    uint8_t sc0, m0, sc1, m1;
    q4_5_k_scales(chunk, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);

    int idot1 = glacier_dp4a((int)(q & 0x0F0F0F0Fu), x1, 0);
    int idot2 = glacier_dp4a((int)((q >> 4) & 0x0F0F0F0Fu), x2, 0);

    // Fuse (idot * sc + 0x4b400000) into single IMAD on SM86/SM89: 0 I2F, 6 fewer ops/block!
    float fdot1 = glacier_i2f_magic_s21(idot1 * (int)sc0);
    float fdot2 = glacier_i2f_magic_s21(idot2 * (int)sc1);
    float fm0   = glacier_u2f_magic_u6(m0);
    float fm1   = glacier_u2f_magic_u6(m1);

    // Branchless s_x8 min subtraction (8 lanes/chunk * 0.125f == 1.0f exact in IEEE-754)
    float pos_term = fmaf(fdot2, ds12.z, fdot1 * ds12.x);
    float neg_term = fmaf(fm1, ds12.w, fm0 * ds12.y);
    return fmaf(dm_f.x, pos_term, (-0.125f * dm_f.y) * neg_term);
}

__device__ __forceinline__ float q4k_block_dp4a(
    const BlockQ4_K* blk,
    int chunk,
    int chunk_lane,
    int lane_id,
    int x1,
    int x2,
    float2 ds1,
    float2 ds2
) {
    (void)chunk_lane;
    uint4 hdr;
    uint32_t q;
    prefetch_q4k_block(blk, lane_id, hdr, q);
    return q4k_block_dp4a_preloaded(hdr, q, chunk, x1, x2, make_float4(ds1.x, ds1.y, ds2.x, ds2.y));
}

// =========================================================================
// 2. GEMV Q4_K (Q8_1 dp4a, Zero-I2F + 2-Stage Ping-Pong, 1 row/warp, 4 rows/block)
// =========================================================================
__global__ void __launch_bounds__(128, 4) gemv_q4_k_q8(
    float* __restrict__ y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ4_K* __restrict__ W,
    int k_cols,
    int m_rows,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols / QK_K;
    const BlockQ4_K* row_w = W + (size_t)row * nb;
    float sum = 0.0f;

    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int x_offset1 = chunk * 64 + chunk_lane * 4;
    int x_offset2 = x_offset1 + 32;

    if (nb > 0) {
        uint4 hdr_cur;
        uint32_t q_cur;
        prefetch_q4k_block(&row_w[0], lane_id, hdr_cur, q_cur);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int x1_cur = __ldg((const int*)(xQ + x_offset1));
        int x2_cur = __ldg((const int*)(xQ + x_offset2));
#else
        int x1_cur = *(const int*)(xQ + x_offset1);
        int x2_cur = *(const int*)(xQ + x_offset2);
#endif
        float4 ds_cur = load_xds_pair(xDS, 0, chunk);

        for (int b = 0; b < nb - 1; b++) {
            uint4 hdr_nxt;
            uint32_t q_nxt;
            prefetch_q4k_block(&row_w[b + 1], lane_id, hdr_nxt, q_nxt);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int x1_nxt = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1));
            int x2_nxt = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2));
#else
            int x1_nxt = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1);
            int x2_nxt = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2);
#endif
            float4 ds_nxt = load_xds_pair(xDS, (size_t)(b + 1), chunk);

            sum += q4k_block_dp4a_preloaded(hdr_cur, q_cur, chunk, x1_cur, x2_cur, ds_cur);
            hdr_cur = hdr_nxt; q_cur = q_nxt;
            x1_cur = x1_nxt; x2_cur = x2_nxt; ds_cur = ds_nxt;
        }
        sum += q4k_block_dp4a_preloaded(hdr_cur, q_cur, chunk, x1_cur, x2_cur, ds_cur);
    }

    sum = warp_reduce_sum(sum);

    if (lane_id == 0) {
        if (bias != nullptr) sum += bias[row];
        if (residual != nullptr) residual[row] += sum;
        if (y != nullptr) y[row] = sum;
    }
}

// =========================================================================
// 3. GEMV Q4_K Fused SwiGLU (Q8_1 dp4a, Zero-I2F + 2-Stage Ping-Pong, 1 row/warp)
// =========================================================================
__global__ void __launch_bounds__(128, 4) gemv_q4_k_q8_swiglu(
    float* __restrict__ dst,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ4_K* __restrict__ W_gate,
    const BlockQ4_K* __restrict__ W_up,
    int k_cols,
    int m_rows
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols / QK_K;
    const BlockQ4_K* g = W_gate + (size_t)row * nb;
    const BlockQ4_K* u = W_up + (size_t)row * nb;
    float sg = 0.0f, su = 0.0f;

    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int x_offset1 = chunk * 64 + chunk_lane * 4;
    int x_offset2 = x_offset1 + 32;

    if (nb > 0) {
        uint4 gh0, uh0;
        uint32_t gq0, uq0;
        prefetch_q4k_block(&g[0], lane_id, gh0, gq0);
        prefetch_q4k_block(&u[0], lane_id, uh0, uq0);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int x1_0 = __ldg((const int*)(xQ + x_offset1));
        int x2_0 = __ldg((const int*)(xQ + x_offset2));
#else
        int x1_0 = *(const int*)(xQ + x_offset1);
        int x2_0 = *(const int*)(xQ + x_offset2);
#endif
        float4 ds0 = load_xds_pair(xDS, 0, chunk);

        for (int b = 0; b < nb - 1; b++) {
            sg += q4k_block_dp4a_preloaded(gh0, gq0, chunk, x1_0, x2_0, ds0);
            uint4 gh1; uint32_t gq1;
            prefetch_q4k_block(&g[b + 1], lane_id, gh1, gq1);

            su += q4k_block_dp4a_preloaded(uh0, uq0, chunk, x1_0, x2_0, ds0);
            uint4 uh1; uint32_t uq1;
            prefetch_q4k_block(&u[b + 1], lane_id, uh1, uq1);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int x1_1 = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1));
            int x2_1 = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2));
#else
            int x1_1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1);
            int x2_1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2);
#endif
            float4 ds1 = load_xds_pair(xDS, (size_t)(b + 1), chunk);

            gh0 = gh1; gq0 = gq1; uh0 = uh1; uq0 = uq1;
            x1_0 = x1_1; x2_0 = x2_1; ds0 = ds1;
        }
        sg += q4k_block_dp4a_preloaded(gh0, gq0, chunk, x1_0, x2_0, ds0);
        su += q4k_block_dp4a_preloaded(uh0, uq0, chunk, x1_0, x2_0, ds0);
    }

    sg = warp_reduce_sum(sg);
    su = warp_reduce_sum(su);

    if (lane_id == 0) {
        dst[row] = (sg / (1.0f + __expf(-sg))) * su;
    }
}

__device__ __forceinline__ float q5k_block_dp4a(
    const BlockQ5_K* blk,
    int chunk,
    int chunk_lane,
    int l4,
    int x1,
    int x2,
    float2 ds1,
    float2 ds2
) {
    const uint32_t* w32 = (const uint32_t*)blk;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint4 hdr = __ldg((const uint4*)w32);
    uint32_t dm_u = hdr.x;
    uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    uint32_t q = __ldg((const uint32_t*)(blk->qs + chunk * 32 + l4));
    uint32_t qh = __ldg((const uint32_t*)(blk->qh + l4));
#else
    uint32_t dm_u = w32[0];
    uint32_t s0 = w32[1], s1 = w32[2], s2 = w32[3];
    uint32_t q = *(const uint32_t*)(blk->qs + chunk * 32 + l4);
    uint32_t qh = *(const uint32_t*)(blk->qh + l4);
#endif
    __half2 dm_h;
    memcpy(&dm_h, &dm_u, sizeof(uint32_t));
    float2 dm_f = __half22float2(dm_h);

    uint8_t sc0, m0, sc1, m1;
    q4_5_k_scales(chunk, s0, s1, s2, sc0, m0, sc1, m1);

    float d1 = dm_f.x * (float)sc0;
    float min1 = dm_f.y * (float)m0;
    float d2 = dm_f.x * (float)sc1;
    float min2 = dm_f.y * (float)m1;

    int q_lo = (int)((q & 0x0F0F0F0Fu) | (((qh >> (chunk * 2)) & 0x01010101u) << 4));
    int q_hi = (int)(((q >> 4) & 0x0F0F0F0Fu) | (((qh >> (chunk * 2 + 1)) & 0x01010101u) << 4));

    int idot1 = glacier_dp4a(q_lo, x1, 0);
    int idot2 = glacier_dp4a(q_hi, x2, 0);

    float s = fmaf(d1 * ds1.x, (float)idot1, d2 * ds2.x * (float)idot2);
    if (chunk_lane == 0) {
        s -= (min1 * ds1.y + min2 * ds2.y);
    }
    return s;
}

// =========================================================================
// 4. GEMV Q5_K (Q8_1 dp4a, 1 row/warp, 4 rows/block)
// =========================================================================
__global__ void __launch_bounds__(128) gemv_q5_k_q8(
    float* __restrict__ y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ5_K* __restrict__ W,
    int k_cols,
    int m_rows,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols / QK_K;
    const BlockQ5_K* row_w = W + (size_t)row * nb;
    float sum = 0.0f;

    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int l4 = chunk_lane * 4;
    int x_offset1 = chunk * 64 + l4;
    int x_offset2 = x_offset1 + 32;

    #pragma unroll 4
    for (int b = 0; b < nb; b++) {
        int x1 = *(const int*)(xQ + (size_t)b * QK_K + x_offset1);
        int x2 = *(const int*)(xQ + (size_t)b * QK_K + x_offset2);
        float2 ds1 = xDS[(size_t)b * 8 + 2 * chunk];
        float2 ds2 = xDS[(size_t)b * 8 + 2 * chunk + 1];

        sum += q5k_block_dp4a(&row_w[b], chunk, chunk_lane, l4, x1, x2, ds1, ds2);
    }

    sum = warp_reduce_sum(sum);

    if (lane_id == 0) {
        if (bias != nullptr) sum += bias[row];
        if (residual != nullptr) residual[row] += sum;
        if (y != nullptr) y[row] = sum;
    }
}

__device__ __forceinline__ float q6k_block_dp4a_aligned(
    bool aligned4,
    const BlockQ6_K* blk,
    int step,
    int sub,
    int l4,
    int is_16,
    int x_lo,
    int x_hi,
    float dx_lo,
    float dx_hi
) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    float d = __half2float(__ldg(&blk->d));
    const int8_t* sc = blk->scales + step * 8;
    float s_lo = (float)__ldg(&sc[sub * 2 + is_16]);
    float s_hi = (float)__ldg(&sc[(sub + 2) * 2 + is_16]);
    uint32_t ql4 = aligned4
        ? __ldg((const uint32_t*)(blk->ql + step * 64 + sub * 32 + l4))
        : load_u32_unaligned_2b(blk->ql + step * 64 + sub * 32 + l4);
    uint32_t qh4 = aligned4
        ? __ldg((const uint32_t*)(blk->qh + step * 32 + l4))
        : load_u32_unaligned_2b(blk->qh + step * 32 + l4);
#else
    float d = __half2float(blk->d);
    const int8_t* sc = blk->scales + step * 8;
    float s_lo = (float)sc[sub * 2 + is_16];
    float s_hi = (float)sc[(sub + 2) * 2 + is_16];
    uint32_t ql4 = aligned4
        ? *(const uint32_t*)(blk->ql + step * 64 + sub * 32 + l4)
        : load_u32_unaligned_2b(blk->ql + step * 64 + sub * 32 + l4);
    uint32_t qh4 = aligned4
        ? *(const uint32_t*)(blk->qh + step * 32 + l4)
        : load_u32_unaligned_2b(blk->qh + step * 32 + l4);
#endif

    uint32_t q_lo_u = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> (sub * 2)) & 0x03030303u) << 4);
    int q_lo_s = (int)(((q_lo_u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    int idot_lo = glacier_dp4a(q_lo_s, x_lo, 0);

    uint32_t q_hi_u = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> (4 + sub * 2)) & 0x03030303u) << 4);
    int q_hi_s = (int)(((q_hi_u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    int idot_hi = glacier_dp4a(q_hi_s, x_hi, 0);

    return d * fmaf(s_lo * dx_lo, (float)idot_lo, s_hi * dx_hi * (float)idot_hi);
}

// =========================================================================
// 5. GEMV Q6_K (Q8_1 dp4a, 1 row/warp, 4 rows/block, 2-block aligned unroll)
// =========================================================================
__global__ void __launch_bounds__(128) gemv_q6_k_q8(
    float* __restrict__ y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ6_K* __restrict__ W,
    int k_cols,
    int m_rows,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols / QK_K;
    const BlockQ6_K* row_w = W + (size_t)row * nb;
    float sum = 0.0f;

    int q_group = lane_id >> 3; // 0..3
    int step = q_group >> 1;    // 0..1
    int sub = q_group & 1;      // 0..1
    int l4 = (lane_id & 7) * 4; // 0,4..28
    int is_16 = (l4 >= 16) ? 1 : 0;
    int el_lo = step * 128 + sub * 32 + l4;
    int el_hi = step * 128 + (sub + 2) * 32 + l4;

    bool even_align = (((uintptr_t)row_w & 2u) == 0u);
    int b = 0;
    if (even_align) {
        #pragma unroll 2
        for (; b + 1 < nb; b += 2) {
            int x_lo0 = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
            int x_hi0 = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
            float dx_lo0 = xDS[(size_t)b * 8 + step * 4 + sub].x;
            float dx_hi0 = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(true, &row_w[b], step, sub, l4, is_16, x_lo0, x_hi0, dx_lo0, dx_hi0);

            int x_lo1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_lo);
            int x_hi1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_hi);
            float dx_lo1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub].x;
            float dx_hi1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(false, &row_w[b + 1], step, sub, l4, is_16, x_lo1, x_hi1, dx_lo1, dx_hi1);
        }
        if (b < nb) {
            int x_lo = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
            int x_hi = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
            float dx_lo = xDS[(size_t)b * 8 + step * 4 + sub].x;
            float dx_hi = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(true, &row_w[b], step, sub, l4, is_16, x_lo, x_hi, dx_lo, dx_hi);
        }
    } else {
        #pragma unroll 2
        for (; b + 1 < nb; b += 2) {
            int x_lo0 = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
            int x_hi0 = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
            float dx_lo0 = xDS[(size_t)b * 8 + step * 4 + sub].x;
            float dx_hi0 = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(false, &row_w[b], step, sub, l4, is_16, x_lo0, x_hi0, dx_lo0, dx_hi0);

            int x_lo1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_lo);
            int x_hi1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_hi);
            float dx_lo1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub].x;
            float dx_hi1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(true, &row_w[b + 1], step, sub, l4, is_16, x_lo1, x_hi1, dx_lo1, dx_hi1);
        }
        if (b < nb) {
            int x_lo = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
            int x_hi = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
            float dx_lo = xDS[(size_t)b * 8 + step * 4 + sub].x;
            float dx_hi = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(false, &row_w[b], step, sub, l4, is_16, x_lo, x_hi, dx_lo, dx_hi);
        }
    }

    sum = warp_reduce_sum(sum);

    if (lane_id == 0) {
        if (bias != nullptr) sum += bias[row];
        if (residual != nullptr) residual[row] += sum;
        if (y != nullptr) y[row] = sum;
    }
}

// =========================================================================
// 6. GEMV Q8_0 (Q8_1 dp4a, 1 row/warp, 4 lanes/block = 8 blocks/iter, 8 weights/lane)
// =========================================================================
__global__ void __launch_bounds__(128) gemv_q8_0_q8(
    float* __restrict__ y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ8_0* __restrict__ W,
    int k_cols,
    int m_rows,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols / QK8_0;
    const BlockQ8_0* row_w = W + (size_t)row * nb;
    float sum = 0.0f;
    int blk_in_warp = lane_id >> 2;
    int l8 = (lane_id & 3) << 3;

    #pragma unroll 4
    for (int b = blk_in_warp; b < nb; b += 8) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int2 x8 = __ldg((const int2*)(xQ + (size_t)b * 32 + l8));
        float dx = __ldg(&xDS[b].x);
#else
        int2 x8 = *(const int2*)(xQ + (size_t)b * 32 + l8);
        float dx = xDS[b].x;
#endif
        sum += q8_0_block_dp4a_8w(&row_w[b], l8, x8, dx);
    }

    sum = warp_reduce_sum(sum);

    if (lane_id == 0) {
        if (bias != nullptr) sum += bias[row];
        if (residual != nullptr) residual[row] += sum;
        if (y != nullptr) y[row] = sum;
    }
}

// =========================================================================
// 7. Batched Q8_1 Activation Quantizer (Grid = ((nb32 + 31) / 32, batch_size, 1), Block = 256)
// =========================================================================
__global__ void quantize_q8_1_batch(
    const float* __restrict__ X,
    int8_t* __restrict__ xQ,
    float2* __restrict__ xDS,
    int k_cols,
    int batch_size
) {
    int tid = (int)threadIdx.x;
    int tok = (int)blockIdx.y;
    int blk = (int)blockIdx.x * 32 + (tid >> 3);
    int lane8 = tid & 7;
    int nb32 = k_cols >> 5;
    if (tok >= batch_size || blk >= nb32) return;

    float4 v = ((const float4*)(X + (size_t)tok * k_cols))[(size_t)blk * 8 + lane8];
    float d, s;
    ((int*)(xQ + (size_t)tok * k_cols))[(size_t)blk * 8 + lane8] = q8_quantize_lane8_pack(v, d, s);
    if (lane8 == 0) {
        xDS[(size_t)tok * nb32 + blk] = make_float2(d, s);
    }
}

// =========================================================================
// 8. Fused Q/K/V GEMV Q4_K (Q8_1 dp4a, 1 row/warp, 4 rows/block)
//    Eliminates 2 kernel launches + multi-stream event overhead per layer.
// =========================================================================
__global__ void __launch_bounds__(128) gemv_qkv_q4_k_q8(
    float* __restrict__ y_q,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ4_K* __restrict__ W_q,
    const BlockQ4_K* __restrict__ W_k,
    const BlockQ4_K* __restrict__ W_v,
    const float* __restrict__ bias_q,
    const float* __restrict__ bias_k,
    const float* __restrict__ bias_v,
    int k_cols,
    int q_rows,
    int kv_rows
) {
    int global_row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int total_rows = q_rows + 2 * kv_rows;
    if (global_row >= total_rows) return;

    const BlockQ4_K* W;
    float* y;
    const float* bias;
    int local_row;
    if (global_row < q_rows) {
        local_row = global_row;
        W = W_q;
        y = y_q;
        bias = bias_q;
    } else if (global_row < q_rows + kv_rows) {
        local_row = global_row - q_rows;
        W = W_k;
        y = y_k;
        bias = bias_k;
    } else {
        local_row = global_row - q_rows - kv_rows;
        W = W_v;
        y = y_v;
        bias = bias_v;
    }

    int nb = k_cols / QK_K;
    const BlockQ4_K* row_w = W + (size_t)local_row * nb;
    float sum = 0.0f;

    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int x_offset1 = chunk * 64 + chunk_lane * 4;
    int x_offset2 = x_offset1 + 32;

    #pragma unroll 4
    for (int b = 0; b < nb; b++) {
        int x1 = *(const int*)(xQ + (size_t)b * QK_K + x_offset1);
        int x2 = *(const int*)(xQ + (size_t)b * QK_K + x_offset2);
        float2 ds1 = xDS[(size_t)b * 8 + 2 * chunk];
        float2 ds2 = xDS[(size_t)b * 8 + 2 * chunk + 1];

        sum += q4k_block_dp4a(&row_w[b], chunk, chunk_lane, lane_id, x1, x2, ds1, ds2);
    }

    sum = warp_reduce_sum(sum);

    if (lane_id == 0) {
        if (bias != nullptr) sum += bias[local_row];
        y[local_row] = sum;
    }
}

// =========================================================================
// 8b. Fused Mixed Q/K (Q4_K) + V (Q6_K) GEMV (Q8_1 dp4a, 1 row/warp, 4 rows/block)
// =========================================================================
__global__ void __launch_bounds__(128) gemv_qkv_q4k_q6k_q8(
    float* __restrict__ y_q,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ4_K* __restrict__ W_q,
    const BlockQ4_K* __restrict__ W_k,
    const BlockQ6_K* __restrict__ W_v,
    const float* __restrict__ bias_q,
    const float* __restrict__ bias_k,
    const float* __restrict__ bias_v,
    int k_cols,
    int q_rows,
    int kv_rows
) {
    int global_row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int total_rows = q_rows + 2 * kv_rows;
    if (global_row >= total_rows) return;

    int nb = k_cols / QK_K;

    if (global_row < q_rows + kv_rows) {
        bool is_q = (global_row < q_rows);
        int local_row = is_q ? global_row : (global_row - q_rows);
        const BlockQ4_K* W = is_q ? W_q : W_k;
        float* y = is_q ? y_q : y_k;
        const float* bias = is_q ? bias_q : bias_k;
        const BlockQ4_K* row_w = W + (size_t)local_row * nb;
        float sum = 0.0f;

        int chunk = lane_id >> 3;
        int chunk_lane = lane_id & 7;
        int x_offset1 = chunk * 64 + chunk_lane * 4;
        int x_offset2 = x_offset1 + 32;

        #pragma unroll 4
        for (int b = 0; b < nb; b++) {
            int x1 = *(const int*)(xQ + (size_t)b * QK_K + x_offset1);
            int x2 = *(const int*)(xQ + (size_t)b * QK_K + x_offset2);
            float2 ds1 = xDS[(size_t)b * 8 + 2 * chunk];
            float2 ds2 = xDS[(size_t)b * 8 + 2 * chunk + 1];
            sum += q4k_block_dp4a(&row_w[b], chunk, chunk_lane, lane_id, x1, x2, ds1, ds2);
        }

        sum = warp_reduce_sum(sum);
        if (lane_id == 0) {
            if (bias != nullptr) sum += bias[local_row];
            y[local_row] = sum;
        }
        return;
    }

    int local_row = global_row - q_rows - kv_rows;
    const BlockQ6_K* row_w = W_v + (size_t)local_row * nb;
    float sum = 0.0f;

    int q_group = lane_id >> 3;
    int step = q_group >> 1;
    int sub = q_group & 1;
    int l4 = (lane_id & 7) * 4;
    int is_16 = (l4 >= 16) ? 1 : 0;
    int el_lo = step * 128 + sub * 32 + l4;
    int el_hi = step * 128 + (sub + 2) * 32 + l4;

    bool even_align = (((uintptr_t)row_w & 2u) == 0u);
    int b = 0;
    if (even_align) {
        #pragma unroll 2
        for (; b + 1 < nb; b += 2) {
            int x_lo0 = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
            int x_hi0 = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
            float dx_lo0 = xDS[(size_t)b * 8 + step * 4 + sub].x;
            float dx_hi0 = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(true, &row_w[b], step, sub, l4, is_16, x_lo0, x_hi0, dx_lo0, dx_hi0);

            int x_lo1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_lo);
            int x_hi1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_hi);
            float dx_lo1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub].x;
            float dx_hi1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(false, &row_w[b + 1], step, sub, l4, is_16, x_lo1, x_hi1, dx_lo1, dx_hi1);
        }
        if (b < nb) {
            int x_lo = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
            int x_hi = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
            float dx_lo = xDS[(size_t)b * 8 + step * 4 + sub].x;
            float dx_hi = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(true, &row_w[b], step, sub, l4, is_16, x_lo, x_hi, dx_lo, dx_hi);
        }
    } else {
        #pragma unroll 2
        for (; b + 1 < nb; b += 2) {
            int x_lo0 = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
            int x_hi0 = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
            float dx_lo0 = xDS[(size_t)b * 8 + step * 4 + sub].x;
            float dx_hi0 = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(false, &row_w[b], step, sub, l4, is_16, x_lo0, x_hi0, dx_lo0, dx_hi0);

            int x_lo1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_lo);
            int x_hi1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_hi);
            float dx_lo1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub].x;
            float dx_hi1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(true, &row_w[b + 1], step, sub, l4, is_16, x_lo1, x_hi1, dx_lo1, dx_hi1);
        }
        if (b < nb) {
            int x_lo = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
            int x_hi = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
            float dx_lo = xDS[(size_t)b * 8 + step * 4 + sub].x;
            float dx_hi = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
            sum += q6k_block_dp4a_aligned(false, &row_w[b], step, sub, l4, is_16, x_lo, x_hi, dx_lo, dx_hi);
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane_id == 0) {
        if (bias_v != nullptr) sum += bias_v[local_row];
        y_v[local_row] = sum;
    }
}

// =========================================================================
// 9. 2-Row/Warp GEMV Q4_K (Q8_1 dp4a, 2 rows/warp, 8 rows/block)
// =========================================================================
__global__ void __launch_bounds__(128, 4) gemv_q4_k_q8_2r(
    float* __restrict__ y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ4_K* __restrict__ W,
    int k_cols,
    int m_rows,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    // glacier_q4k_2r_ldg
    int row0 = ((int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE) * 2;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row0 >= m_rows) return;
    int row1 = row0 + 1;
    bool has_row1 = (row1 < m_rows);

    int nb = k_cols / QK_K;
    const BlockQ4_K* w0 = W + (size_t)row0 * nb;
    const BlockQ4_K* w1 = has_row1 ? (w0 + nb) : w0;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int x_offset1 = chunk * 64 + chunk_lane * 4;
    int x_offset2 = x_offset1 + 32;

    if (has_row1) {
        if (nb > 0) {
            uint4 h0, h1;
            uint32_t q0, q1;
            prefetch_q4k_block(&w0[0], lane_id, h0, q0);
            prefetch_q4k_block(&w1[0], lane_id, h1, q1);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int x1_0 = __ldg((const int*)(xQ + x_offset1));
            int x2_0 = __ldg((const int*)(xQ + x_offset2));
#else
            int x1_0 = *(const int*)(xQ + x_offset1);
            int x2_0 = *(const int*)(xQ + x_offset2);
#endif
            float4 ds0 = load_xds_pair(xDS, 0, chunk);

            for (int b = 0; b < nb - 1; b++) {
                sum0 += q4k_block_dp4a_preloaded(h0, q0, chunk, x1_0, x2_0, ds0);
                uint4 h0_n; uint32_t q0_n;
                prefetch_q4k_block(&w0[b + 1], lane_id, h0_n, q0_n);

                sum1 += q4k_block_dp4a_preloaded(h1, q1, chunk, x1_0, x2_0, ds0);
                uint4 h1_n; uint32_t q1_n;
                prefetch_q4k_block(&w1[b + 1], lane_id, h1_n, q1_n);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                int x1_1 = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1));
                int x2_1 = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2));
#else
                int x1_1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1);
                int x2_1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2);
#endif
                float4 ds1 = load_xds_pair(xDS, (size_t)(b + 1), chunk);

                h0 = h0_n; q0 = q0_n; h1 = h1_n; q1 = q1_n;
                x1_0 = x1_1; x2_0 = x2_1; ds0 = ds1;
            }
            sum0 += q4k_block_dp4a_preloaded(h0, q0, chunk, x1_0, x2_0, ds0);
            sum1 += q4k_block_dp4a_preloaded(h1, q1, chunk, x1_0, x2_0, ds0);
        }
    } else if (nb > 0) {
        uint4 h0_cur;
        uint32_t q0_cur;
        prefetch_q4k_block(&w0[0], lane_id, h0_cur, q0_cur);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int x1_cur = __ldg((const int*)(xQ + x_offset1));
        int x2_cur = __ldg((const int*)(xQ + x_offset2));
#else
        int x1_cur = *(const int*)(xQ + x_offset1);
        int x2_cur = *(const int*)(xQ + x_offset2);
#endif
        float4 ds_cur = load_xds_pair(xDS, 0, chunk);

        for (int b = 0; b < nb - 1; b++) {
            uint4 h0_nxt; uint32_t q0_nxt;
            prefetch_q4k_block(&w0[b + 1], lane_id, h0_nxt, q0_nxt);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int x1_nxt = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1));
            int x2_nxt = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2));
#else
            int x1_nxt = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1);
            int x2_nxt = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2);
#endif
            float4 ds_nxt = load_xds_pair(xDS, (size_t)(b + 1), chunk);

            sum0 += q4k_block_dp4a_preloaded(h0_cur, q0_cur, chunk, x1_cur, x2_cur, ds_cur);
            h0_cur = h0_nxt; q0_cur = q0_nxt;
            x1_cur = x1_nxt; x2_cur = x2_nxt; ds_cur = ds_nxt;
        }
        sum0 += q4k_block_dp4a_preloaded(h0_cur, q0_cur, chunk, x1_cur, x2_cur, ds_cur);
    }

    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);

    if (lane_id == 0) {
        if (bias != nullptr) sum0 += bias[row0];
        if (residual != nullptr) residual[row0] += sum0;
        if (y != nullptr) y[row0] = sum0;
        if (has_row1) {
            if (bias != nullptr) sum1 += bias[row1];
            if (residual != nullptr) residual[row1] += sum1;
            if (y != nullptr) y[row1] = sum1;
        }
    }
}

// =========================================================================
// 10. 2-Row/Warp GEMV Q6_K (Q8_1 dp4a, zero-shfl qh read, 2 rows/warp, 8 rows/block)
// =========================================================================
__global__ void __launch_bounds__(128) gemv_q6_k_q8_2r(
    float* __restrict__ y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ6_K* __restrict__ W,
    int k_cols,
    int m_rows,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row0 = ((int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE) * 2;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row0 >= m_rows) return;
    int row1 = row0 + 1;
    bool has_row1 = (row1 < m_rows);

    int nb = k_cols / QK_K;
    const BlockQ6_K* w0 = W + (size_t)row0 * nb;
    const BlockQ6_K* w1 = has_row1 ? (w0 + nb) : w0;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    int q_group = lane_id >> 3;
    int step = q_group >> 1;
    int sub = q_group & 1;
    int l4 = (lane_id & 7) * 4;
    int is_16 = (l4 >= 16) ? 1 : 0;
    int el_lo = step * 128 + sub * 32 + l4;
    int el_hi = step * 128 + (sub + 2) * 32 + l4;

    if (has_row1) {
        bool a0 = (((uintptr_t)w0 & 2u) == 0u);
        bool same_parity = ((nb & 1) == 0);
        if (same_parity) {
            int b = 0;
            if (a0) {
                #pragma unroll 1
                for (; b + 1 < nb; b += 2) {
                    int x_lo0 = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
                    int x_hi0 = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
                    float dx_lo0 = xDS[(size_t)b * 8 + step * 4 + sub].x;
                    float dx_hi0 = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
                    sum0 += q6k_block_dp4a_aligned(true, &w0[b], step, sub, l4, is_16, x_lo0, x_hi0, dx_lo0, dx_hi0);
                    sum1 += q6k_block_dp4a_aligned(true, &w1[b], step, sub, l4, is_16, x_lo0, x_hi0, dx_lo0, dx_hi0);

                    int x_lo1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_lo);
                    int x_hi1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_hi);
                    float dx_lo1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub].x;
                    float dx_hi1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub + 2].x;
                    sum0 += q6k_block_dp4a_aligned(false, &w0[b + 1], step, sub, l4, is_16, x_lo1, x_hi1, dx_lo1, dx_hi1);
                    sum1 += q6k_block_dp4a_aligned(false, &w1[b + 1], step, sub, l4, is_16, x_lo1, x_hi1, dx_lo1, dx_hi1);
                }
            } else {
                #pragma unroll 1
                for (; b + 1 < nb; b += 2) {
                    int x_lo0 = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
                    int x_hi0 = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
                    float dx_lo0 = xDS[(size_t)b * 8 + step * 4 + sub].x;
                    float dx_hi0 = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
                    sum0 += q6k_block_dp4a_aligned(false, &w0[b], step, sub, l4, is_16, x_lo0, x_hi0, dx_lo0, dx_hi0);
                    sum1 += q6k_block_dp4a_aligned(false, &w1[b], step, sub, l4, is_16, x_lo0, x_hi0, dx_lo0, dx_hi0);

                    int x_lo1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_lo);
                    int x_hi1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + el_hi);
                    float dx_lo1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub].x;
                    float dx_hi1 = xDS[(size_t)(b + 1) * 8 + step * 4 + sub + 2].x;
                    sum0 += q6k_block_dp4a_aligned(true, &w0[b + 1], step, sub, l4, is_16, x_lo1, x_hi1, dx_lo1, dx_hi1);
                    sum1 += q6k_block_dp4a_aligned(true, &w1[b + 1], step, sub, l4, is_16, x_lo1, x_hi1, dx_lo1, dx_hi1);
                }
            }
            if (b < nb) {
                int x_lo = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
                int x_hi = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
                float dx_lo = xDS[(size_t)b * 8 + step * 4 + sub].x;
                float dx_hi = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
                sum0 += q6k_block_dp4a_aligned(false, &w0[b], step, sub, l4, is_16, x_lo, x_hi, dx_lo, dx_hi);
                sum1 += q6k_block_dp4a_aligned(false, &w1[b], step, sub, l4, is_16, x_lo, x_hi, dx_lo, dx_hi);
            }
        } else {
            #pragma unroll 4
            for (int b = 0; b < nb; b++) {
                int x_lo = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
                int x_hi = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
                float dx_lo = xDS[(size_t)b * 8 + step * 4 + sub].x;
                float dx_hi = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;
                sum0 += q6k_block_dp4a_aligned(false, &w0[b], step, sub, l4, is_16, x_lo, x_hi, dx_lo, dx_hi);
                sum1 += q6k_block_dp4a_aligned(false, &w1[b], step, sub, l4, is_16, x_lo, x_hi, dx_lo, dx_hi);
            }
        }
    } else {
        #pragma unroll 4
        for (int b = 0; b < nb; b++) {
            int x_lo = *(const int*)(xQ + (size_t)b * QK_K + el_lo);
            int x_hi = *(const int*)(xQ + (size_t)b * QK_K + el_hi);
            float dx_lo = xDS[(size_t)b * 8 + step * 4 + sub].x;
            float dx_hi = xDS[(size_t)b * 8 + step * 4 + sub + 2].x;

            sum0 += q6k_block_dp4a_aligned(false, &w0[b], step, sub, l4, is_16, x_lo, x_hi, dx_lo, dx_hi);
        }
    }

    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);

    if (lane_id == 0) {
        if (bias != nullptr) sum0 += bias[row0];
        if (residual != nullptr) residual[row0] += sum0;
        if (y != nullptr) y[row0] = sum0;
        if (has_row1) {
            if (bias != nullptr) sum1 += bias[row1];
            if (residual != nullptr) residual[row1] += sum1;
            if (y != nullptr) y[row1] = sum1;
        }
    }
}

// =========================================================================
// 11. 2-Row/Warp GEMV Q8_0 (Q8_1 dp4a, 2 rows/warp, 8 rows/block)
//     Halves xQ/xDS L1/L2 traffic & block count on large Q8_0 projections (e.g. LMHead, Q/O)
// =========================================================================
__global__ void __launch_bounds__(128) gemv_q8_0_q8_2r(
    float* __restrict__ y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ8_0* __restrict__ W,
    int k_cols,
    int m_rows,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row0 = ((int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE) * 2;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row0 >= m_rows) return;
    int row1 = row0 + 1;
    bool has_row1 = (row1 < m_rows);

    int nb = k_cols / QK8_0;
    const BlockQ8_0* w0 = W + (size_t)row0 * nb;
    const BlockQ8_0* w1 = has_row1 ? (w0 + nb) : w0;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    int blk_in_warp = lane_id >> 2;
    int l8 = (lane_id & 3) << 3;

    if (has_row1) {
        #pragma unroll 4
        for (int b = blk_in_warp; b < nb; b += 8) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int2 x8 = __ldg((const int2*)(xQ + (size_t)b * 32 + l8));
            float dx = __ldg(&xDS[b].x);
#else
            int2 x8 = *(const int2*)(xQ + (size_t)b * 32 + l8);
            float dx = xDS[b].x;
#endif
            sum0 += q8_0_block_dp4a_8w(&w0[b], l8, x8, dx);
            sum1 += q8_0_block_dp4a_8w(&w1[b], l8, x8, dx);
        }
    } else {
        #pragma unroll 4
        for (int b = blk_in_warp; b < nb; b += 8) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int2 x8 = __ldg((const int2*)(xQ + (size_t)b * 32 + l8));
            float dx = __ldg(&xDS[b].x);
#else
            int2 x8 = *(const int2*)(xQ + (size_t)b * 32 + l8);
            float dx = xDS[b].x;
#endif
            sum0 += q8_0_block_dp4a_8w(&w0[b], l8, x8, dx);
        }
    }

    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);

    if (lane_id == 0) {
        if (bias != nullptr) sum0 += bias[row0];
        if (residual != nullptr) residual[row0] += sum0;
        if (y != nullptr) y[row0] = sum0;
        if (has_row1) {
            if (bias != nullptr) sum1 += bias[row1];
            if (residual != nullptr) residual[row1] += sum1;
            if (y != nullptr) y[row1] = sum1;
        }
    }
}

// =========================================================================
// 12. Fused Q/K/V GEMV Q8_0 (Q8_1 dp4a, 1 row/warp, 4 rows/block)
//     Eliminates 2 launches + 7 multi-stream event driver calls per layer
// =========================================================================
__global__ void __launch_bounds__(128) gemv_qkv_q8_0_q8(
    float* __restrict__ y_q,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ8_0* __restrict__ W_q,
    const BlockQ8_0* __restrict__ W_k,
    const BlockQ8_0* __restrict__ W_v,
    const float* __restrict__ bias_q,
    const float* __restrict__ bias_k,
    const float* __restrict__ bias_v,
    int k_cols,
    int q_rows,
    int kv_rows
) {
    int global_row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    int total_rows = q_rows + 2 * kv_rows;
    if (global_row >= total_rows) return;

    const BlockQ8_0* W;
    float* y;
    const float* bias;
    int local_row;
    if (global_row < q_rows) {
        local_row = global_row;
        W = W_q;
        y = y_q;
        bias = bias_q;
    } else if (global_row < q_rows + kv_rows) {
        local_row = global_row - q_rows;
        W = W_k;
        y = y_k;
        bias = bias_k;
    } else {
        local_row = global_row - q_rows - kv_rows;
        W = W_v;
        y = y_v;
        bias = bias_v;
    }

    int nb = k_cols / QK8_0;
    const BlockQ8_0* row_w = W + (size_t)local_row * nb;
    float sum = 0.0f;
    int blk_in_warp = lane_id >> 2;
    int l8 = (lane_id & 3) << 3;

    #pragma unroll 4
    for (int b = blk_in_warp; b < nb; b += 8) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int2 x8 = __ldg((const int2*)(xQ + (size_t)b * 32 + l8));
        float dx = __ldg(&xDS[b].x);
#else
        int2 x8 = *(const int2*)(xQ + (size_t)b * 32 + l8);
        float dx = xDS[b].x;
#endif
        sum += q8_0_block_dp4a_8w(&row_w[b], l8, x8, dx);
    }

    sum = warp_reduce_sum(sum);

    if (lane_id == 0) {
        if (bias != nullptr) sum += bias[local_row];
        y[local_row] = sum;
    }
}

// =========================================================================
// 13. Fused Q4_K Down-Projection + Weighted Residual Accumulate (Q8_1 dp4a)
//     residual[row] += weight * (W[row] * x + bias[row])
//     Eliminates vec_add_weighted + intermediate write per MoE expert!
// =========================================================================
__global__ void __launch_bounds__(128, 4) gemv_q4_k_q8_weighted_add(
    float* __restrict__ residual,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const BlockQ4_K* __restrict__ W,
    const float* __restrict__ bias,
    int k_cols,
    int m_rows,
    float weight
) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols / QK_K;
    const BlockQ4_K* row_w = W + (size_t)row * nb;
    float sum = 0.0f;

    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int x_offset1 = chunk * 64 + chunk_lane * 4;
    int x_offset2 = x_offset1 + 32;

    if (nb > 0) {
        uint4 hdr_cur;
        uint32_t q_cur;
        prefetch_q4k_block(&row_w[0], lane_id, hdr_cur, q_cur);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int x1_cur = __ldg((const int*)(xQ + x_offset1));
        int x2_cur = __ldg((const int*)(xQ + x_offset2));
#else
        int x1_cur = *(const int*)(xQ + x_offset1);
        int x2_cur = *(const int*)(xQ + x_offset2);
#endif
        float4 ds_cur = load_xds_pair(xDS, 0, chunk);

        for (int b = 0; b < nb - 1; b++) {
            uint4 hdr_nxt;
            uint32_t q_nxt;
            prefetch_q4k_block(&row_w[b + 1], lane_id, hdr_nxt, q_nxt);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int x1_nxt = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1));
            int x2_nxt = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2));
#else
            int x1_nxt = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1);
            int x2_nxt = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2);
#endif
            float4 ds_nxt = load_xds_pair(xDS, (size_t)(b + 1), chunk);

            sum += q4k_block_dp4a_preloaded(hdr_cur, q_cur, chunk, x1_cur, x2_cur, ds_cur);
            hdr_cur = hdr_nxt; q_cur = q_nxt;
            x1_cur = x1_nxt; x2_cur = x2_nxt; ds_cur = ds_nxt;
        }
        sum += q4k_block_dp4a_preloaded(hdr_cur, q_cur, chunk, x1_cur, x2_cur, ds_cur);
    }

    sum = warp_reduce_sum(sum);

    if (lane_id == 0) {
        if (bias != nullptr) sum += bias[row];
        residual[row] += weight * sum;
    }
}

// =========================================================================
// 14. Multi-Expert Q4_K Fused Gate+Up+SwiGLU (Q8_1 dp4a, Zero-I2F + Ping-Pong)
//     Unified addressing: works for BOTH full-GPU zero-sync MoE (stride = slice_bytes)
//     AND CudaExpertSlabCache slab pool (base = dPool + offGate/offUp, stride = slab_bytes)!
// =========================================================================
__global__ void __launch_bounds__(128, 4) gemv_q4_k_q8_moe_swiglu(
    float* __restrict__ dst_acts,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W_gate_base,
    const uint8_t* __restrict__ W_up_base,
    const int* __restrict__ d_indices,
    size_t gate_stride_bytes,
    size_t up_stride_bytes,
    int k_cols,
    int m_rows
) {
    int k_slot = (int)blockIdx.y;
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int idx = d_indices[k_slot];
    if (idx < 0) return;
    int nb = k_cols / QK_K;
    const BlockQ4_K* g = (const BlockQ4_K*)(W_gate_base + (size_t)idx * gate_stride_bytes) + (size_t)row * nb;
    const BlockQ4_K* u = (const BlockQ4_K*)(W_up_base + (size_t)idx * up_stride_bytes) + (size_t)row * nb;
    float sg = 0.0f, su = 0.0f;

    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int x_offset1 = chunk * 64 + chunk_lane * 4;
    int x_offset2 = x_offset1 + 32;

    if (nb > 0) {
        uint4 gh0, uh0;
        uint32_t gq0, uq0;
        prefetch_q4k_block(&g[0], lane_id, gh0, gq0);
        prefetch_q4k_block(&u[0], lane_id, uh0, uq0);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int x1_0 = __ldg((const int*)(xQ + x_offset1));
        int x2_0 = __ldg((const int*)(xQ + x_offset2));
#else
        int x1_0 = *(const int*)(xQ + x_offset1);
        int x2_0 = *(const int*)(xQ + x_offset2);
#endif
        float4 ds0 = load_xds_pair(xDS, 0, chunk);

        for (int b = 0; b < nb - 1; b++) {
            sg += q4k_block_dp4a_preloaded(gh0, gq0, chunk, x1_0, x2_0, ds0);
            uint4 gh1; uint32_t gq1;
            prefetch_q4k_block(&g[b + 1], lane_id, gh1, gq1);

            su += q4k_block_dp4a_preloaded(uh0, uq0, chunk, x1_0, x2_0, ds0);
            uint4 uh1; uint32_t uq1;
            prefetch_q4k_block(&u[b + 1], lane_id, uh1, uq1);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int x1_1 = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1));
            int x2_1 = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2));
#else
            int x1_1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1);
            int x2_1 = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2);
#endif
            float4 ds1 = load_xds_pair(xDS, (size_t)(b + 1), chunk);

            gh0 = gh1; gq0 = gq1; uh0 = uh1; uq0 = uq1;
            x1_0 = x1_1; x2_0 = x2_1; ds0 = ds1;
        }
        sg += q4k_block_dp4a_preloaded(gh0, gq0, chunk, x1_0, x2_0, ds0);
        su += q4k_block_dp4a_preloaded(uh0, uq0, chunk, x1_0, x2_0, ds0);
    }

    sg = warp_reduce_sum(sg);
    su = warp_reduce_sum(su);

    if (lane_id == 0) {
        dst_acts[(size_t)k_slot * m_rows + row] = (sg / (1.0f + __expf(-sg))) * su;
    }
}

// =========================================================================
// 15. Multi-Expert Q4_K Down-Projection + Weighted Residual Reduce (Zero-I2F + Ping-Pong)
//     Single launch across all active GPU experts (zero atomics, zero intermediate write).
//     Unified addressing: works for BOTH full-GPU zero-sync MoE AND CudaExpertSlabCache!
// =========================================================================
__global__ void __launch_bounds__(128, 4) gemv_q4_k_q8_moe_down_reduce(
    float* __restrict__ residual,
    const int8_t* __restrict__ xQ_batch,
    const float2* __restrict__ xDS_batch,
    const uint8_t* __restrict__ W_down_base,
    const uint8_t* __restrict__ bias_down_base,
    const int* __restrict__ d_indices,
    const float* __restrict__ d_weights,
    size_t down_stride_bytes,
    size_t bias_stride_bytes,
    int k_cols,
    int m_rows,
    int num_experts
) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols / QK_K;
    int nb32 = k_cols >> 5;
    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int x_offset1 = chunk * 64 + chunk_lane * 4;
    int x_offset2 = x_offset1 + 32;

    float total = 0.0f;
    for (int k = 0; k < num_experts; k++) {
        int idx = d_indices[k];
        float w = d_weights[k];
        if (idx < 0 || w == 0.0f) continue;
        const BlockQ4_K* row_w = (const BlockQ4_K*)(W_down_base + (size_t)idx * down_stride_bytes) + (size_t)row * nb;
        const int8_t* xQ = xQ_batch + (size_t)k * k_cols;
        const float2* xDS = xDS_batch + (size_t)k * nb32;

        float ksum = 0.0f;
        if (nb > 0) {
            uint4 hdr_cur;
            uint32_t q_cur;
            prefetch_q4k_block(&row_w[0], lane_id, hdr_cur, q_cur);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int x1_cur = __ldg((const int*)(xQ + x_offset1));
            int x2_cur = __ldg((const int*)(xQ + x_offset2));
#else
            int x1_cur = *(const int*)(xQ + x_offset1);
            int x2_cur = *(const int*)(xQ + x_offset2);
#endif
            float4 ds_cur = load_xds_pair(xDS, 0, chunk);

            for (int b = 0; b < nb - 1; b++) {
                uint4 hdr_nxt; uint32_t q_nxt;
                prefetch_q4k_block(&row_w[b + 1], lane_id, hdr_nxt, q_nxt);
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                int x1_nxt = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1));
                int x2_nxt = __ldg((const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2));
#else
                int x1_nxt = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset1);
                int x2_nxt = *(const int*)(xQ + (size_t)(b + 1) * QK_K + x_offset2);
#endif
                float4 ds_nxt = load_xds_pair(xDS, (size_t)(b + 1), chunk);

                ksum += q4k_block_dp4a_preloaded(hdr_cur, q_cur, chunk, x1_cur, x2_cur, ds_cur);
                hdr_cur = hdr_nxt; q_cur = q_nxt;
                x1_cur = x1_nxt; x2_cur = x2_nxt; ds_cur = ds_nxt;
            }
            ksum += q4k_block_dp4a_preloaded(hdr_cur, q_cur, chunk, x1_cur, x2_cur, ds_cur);
        }

        ksum = warp_reduce_sum(ksum);
        if (lane_id == 0) {
            if (bias_down_base != nullptr) {
                const float* b_row = (const float*)(bias_down_base + (size_t)idx * bias_stride_bytes);
                ksum += b_row[row];
            }
            total = fmaf(w, ksum, total);
        }
    }

    if (lane_id == 0) {
        residual[row] += total;
    }
}

// =========================================================================
// 16. Multi-Expert Q8_0 Fused Gate+Up+SwiGLU (Q8_1 dp4a, grid.y = num_experts)
//     Unified addressing: works for BOTH full-GPU zero-sync MoE AND CudaExpertSlabCache!
// =========================================================================
__global__ void __launch_bounds__(128) gemv_q8_0_q8_moe_swiglu(
    float* __restrict__ dst_acts,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W_gate_base,
    const uint8_t* __restrict__ W_up_base,
    const uint8_t* __restrict__ bias_gate_base,
    const uint8_t* __restrict__ bias_up_base,
    const int* __restrict__ d_indices,
    size_t gate_stride_bytes,
    size_t up_stride_bytes,
    size_t bias_stride_bytes,
    int k_cols,
    int m_rows
) {
    int k_slot = (int)blockIdx.y;
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int idx = d_indices[k_slot];
    if (idx < 0) return;
    int nb = k_cols / QK8_0;
    const BlockQ8_0* g = (const BlockQ8_0*)(W_gate_base + (size_t)idx * gate_stride_bytes) + (size_t)row * nb;
    const BlockQ8_0* u = (const BlockQ8_0*)(W_up_base + (size_t)idx * up_stride_bytes) + (size_t)row * nb;
    float sg = 0.0f, su = 0.0f;
    int blk_in_warp = lane_id >> 2;
    int l8 = (lane_id & 3) << 3;

    #pragma unroll 4
    for (int b = blk_in_warp; b < nb; b += 8) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int2 x8 = __ldg((const int2*)(xQ + (size_t)b * 32 + l8));
        float dx = __ldg(&xDS[b].x);
#else
        int2 x8 = *(const int2*)(xQ + (size_t)b * 32 + l8);
        float dx = xDS[b].x;
#endif
        sg += q8_0_block_dp4a_8w(&g[b], l8, x8, dx);
        su += q8_0_block_dp4a_8w(&u[b], l8, x8, dx);
    }

    sg = warp_reduce_sum(sg);
    su = warp_reduce_sum(su);

    if (lane_id == 0) {
        if (bias_gate_base != nullptr) sg += ((const float*)(bias_gate_base + (size_t)idx * bias_stride_bytes))[row];
        if (bias_up_base != nullptr) su += ((const float*)(bias_up_base + (size_t)idx * bias_stride_bytes))[row];
        dst_acts[(size_t)k_slot * m_rows + row] = (sg / (1.0f + __expf(-sg))) * su;
    }
}

// =========================================================================
// 17. Multi-Expert Q8_0 Down-Projection + Weighted Residual Reduce (Q8_1 dp4a)
//     Unified addressing: works for BOTH full-GPU zero-sync MoE AND CudaExpertSlabCache!
// =========================================================================
__global__ void __launch_bounds__(128) gemv_q8_0_q8_moe_down_reduce(
    float* __restrict__ residual,
    const int8_t* __restrict__ xQ_batch,
    const float2* __restrict__ xDS_batch,
    const uint8_t* __restrict__ W_down_base,
    const uint8_t* __restrict__ bias_down_base,
    const int* __restrict__ d_indices,
    const float* __restrict__ d_weights,
    size_t down_stride_bytes,
    size_t bias_stride_bytes,
    int k_cols,
    int m_rows,
    int num_experts
) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols / QK8_0;
    int blk_in_warp = lane_id >> 2;
    int l8 = (lane_id & 3) << 3;

    float total = 0.0f;
    for (int k = 0; k < num_experts; k++) {
        int idx = d_indices[k];
        float w = d_weights[k];
        if (idx < 0 || w == 0.0f) continue;
        const BlockQ8_0* row_w = (const BlockQ8_0*)(W_down_base + (size_t)idx * down_stride_bytes) + (size_t)row * nb;
        const int8_t* xQ = xQ_batch + (size_t)k * k_cols;
        const float2* xDS = xDS_batch + (size_t)k * nb;

        float ksum = 0.0f;
        #pragma unroll 4
        for (int b = blk_in_warp; b < nb; b += 8) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int2 x8 = __ldg((const int2*)(xQ + (size_t)b * 32 + l8));
            float dx = __ldg(&xDS[b].x);
#else
            int2 x8 = *(const int2*)(xQ + (size_t)b * 32 + l8);
            float dx = xDS[b].x;
#endif
            ksum += q8_0_block_dp4a_8w(&row_w[b], l8, x8, dx);
        }

        ksum = warp_reduce_sum(ksum);
        if (lane_id == 0) {
            if (bias_down_base != nullptr) {
                ksum += ((const float*)(bias_down_base + (size_t)idx * bias_stride_bytes))[row];
            }
            total = fmaf(w, ksum, total);
        }
    }

    if (lane_id == 0) {
        residual[row] += total;
    }
}

// =========================================================================
// 18. Exact-Integer MXFP4 x Q8_1 dp4a Primitives & Multi-Expert Kernels
//     512B shared-memory byte LUT maps each MXFP4 byte directly to packed (int8 lo, int8 hi)
//     in 1 LDS.U16 + 2 PRMT + 2 dp4a (3.4x fewer ALU ops!), 4 lanes/block = 8 blocks/iter.
// =========================================================================
__device__ __forceinline__ void init_mxfp4_lut256(uint16_t* s_lut256) {
    static constexpr int8_t k_mxfp4_x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    int i0 = (int)threadIdx.x;
    int i1 = i0 + 128;
    s_lut256[i0] = (uint16_t)((uint8_t)k_mxfp4_x2[i0 & 15] | ((uint16_t)(uint8_t)k_mxfp4_x2[i0 >> 4] << 8));
    s_lut256[i1] = (uint16_t)((uint8_t)k_mxfp4_x2[i1 & 15] | ((uint16_t)(uint8_t)k_mxfp4_x2[i1 >> 4] << 8));
    __syncthreads();
}

__device__ __forceinline__ float mxfp4_block_dp4a_lut256(
    const uint8_t* __restrict__ bo,
    int l4,
    int xlo,
    int xhi,
    float dx,
    const uint16_t* __restrict__ s_lut256
) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    float dw = decode_e8m0_scale(__ldg(&bo[0]));
    uint32_t q0 = __ldg(&bo[1 + l4 + 0]);
    uint32_t q1 = __ldg(&bo[1 + l4 + 1]);
    uint32_t q2 = __ldg(&bo[1 + l4 + 2]);
    uint32_t q3 = __ldg(&bo[1 + l4 + 3]);
    uint32_t p01 = (uint32_t)s_lut256[q0] | ((uint32_t)s_lut256[q1] << 16);
    uint32_t p23 = (uint32_t)s_lut256[q2] | ((uint32_t)s_lut256[q3] << 16);
    int w_lo = (int)__byte_perm(p01, p23, 0x6420u);
    int w_hi = (int)__byte_perm(p01, p23, 0x7531u);
#else
    float dw = decode_e8m0_scale(bo[0]);
    uint32_t p0 = s_lut256[bo[1 + l4 + 0]];
    uint32_t p1 = s_lut256[bo[1 + l4 + 1]];
    uint32_t p2 = s_lut256[bo[1 + l4 + 2]];
    uint32_t p3 = s_lut256[bo[1 + l4 + 3]];
    int w_lo = (int)((p0 & 0xFFu) | ((p1 & 0xFFu) << 8) | ((p2 & 0xFFu) << 16) | ((p3 & 0xFFu) << 24));
    int w_hi = (int)((p0 >> 8) | ((p1 >> 8) << 8) | ((p2 >> 8) << 16) | ((p3 >> 8) << 24));
#endif
    int idot = glacier_dp4a(w_lo, xlo, glacier_dp4a(w_hi, xhi, 0));
    return (dw * dx) * (float)idot;
}

__global__ void __launch_bounds__(128) gemv_mxfp4_q8(
    float* __restrict__ y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    __shared__ uint16_t s_lut256[256];
    init_mxfp4_lut256(s_lut256);

    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols >> 5;
    const uint8_t* row_w = W + (size_t)row * nb * 17;
    float sum = 0.0f;

    int blk_in_warp = lane_id >> 2;
    int l4 = (lane_id & 3) << 2;
    #pragma unroll 4
    for (int blk = blk_in_warp; blk < nb; blk += 8) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int xlo = __ldg((const int*)(xQ + (size_t)blk * 32 + l4));
        int xhi = __ldg((const int*)(xQ + (size_t)blk * 32 + 16 + l4));
        float dx = __ldg(&xDS[blk].x);
#else
        int xlo = *(const int*)(xQ + (size_t)blk * 32 + l4);
        int xhi = *(const int*)(xQ + (size_t)blk * 32 + 16 + l4);
        float dx = xDS[blk].x;
#endif
        sum += mxfp4_block_dp4a_lut256(row_w + (size_t)blk * 17, l4, xlo, xhi, dx, s_lut256);
    }

    sum = warp_reduce_sum(sum) * 0.5f;
    if (lane_id == 0) {
        if (bias != nullptr) sum += bias[row];
        if (residual != nullptr) residual[row] += sum;
        if (y != nullptr) y[row] = sum;
    }
}

__global__ void __launch_bounds__(128) gemv_mxfp4_q8_moe_gate_up_swiglu_oai(
    float* __restrict__ dst_acts,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W_gate_base,
    const uint8_t* __restrict__ W_up_base,
    const uint8_t* __restrict__ bias_gate_base,
    const uint8_t* __restrict__ bias_up_base,
    const int* __restrict__ d_indices,
    size_t gate_stride_bytes,
    size_t up_stride_bytes,
    size_t bias_stride_bytes,
    int k_cols,
    int m_rows,
    float alpha,
    float limit
) {
    int k_slot = (int)blockIdx.y;
    int idx = d_indices[k_slot];
    if (idx < 0) return;

    __shared__ uint16_t s_lut256[256];
    init_mxfp4_lut256(s_lut256);

    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols >> 5;
    size_t row_bytes = (size_t)nb * 17;

    const uint8_t* rg = W_gate_base + (size_t)idx * gate_stride_bytes + (size_t)row * row_bytes;
    const uint8_t* ru = W_up_base + (size_t)idx * up_stride_bytes + (size_t)row * row_bytes;

    float sg = 0.0f, su = 0.0f;
    int blk_in_warp = lane_id >> 2;
    int l4 = (lane_id & 3) << 2;

    #pragma unroll 4
    for (int blk = blk_in_warp; blk < nb; blk += 8) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        int xlo = __ldg((const int*)(xQ + (size_t)blk * 32 + l4));
        int xhi = __ldg((const int*)(xQ + (size_t)blk * 32 + 16 + l4));
        float dx = __ldg(&xDS[blk].x);
#else
        int xlo = *(const int*)(xQ + (size_t)blk * 32 + l4);
        int xhi = *(const int*)(xQ + (size_t)blk * 32 + 16 + l4);
        float dx = xDS[blk].x;
#endif
        size_t boff = (size_t)blk * 17;
        sg += mxfp4_block_dp4a_lut256(rg + boff, l4, xlo, xhi, dx, s_lut256);
        su += mxfp4_block_dp4a_lut256(ru + boff, l4, xlo, xhi, dx, s_lut256);
    }

    sg = warp_reduce_sum(sg) * 0.5f;
    su = warp_reduce_sum(su) * 0.5f;

    if (lane_id == 0) {
        if (bias_gate_base != nullptr) sg += ((const float*)(bias_gate_base + (size_t)idx * bias_stride_bytes))[row];
        if (bias_up_base != nullptr) su += ((const float*)(bias_up_base + (size_t)idx * bias_stride_bytes))[row];
        float g = fminf(sg, limit);
        float u = fmaxf(-limit, fminf(su, limit));
        dst_acts[(size_t)k_slot * m_rows + row] = (g / (1.0f + __expf(-alpha * g))) * (u + 1.0f);
    }
}

__global__ void __launch_bounds__(128) gemv_mxfp4_q8_moe_down_reduce(
    float* __restrict__ residual,
    const int8_t* __restrict__ xQ_batch,
    const float2* __restrict__ xDS_batch,
    const uint8_t* __restrict__ W_down_base,
    const uint8_t* __restrict__ bias_down_base,
    const int* __restrict__ d_indices,
    const float* __restrict__ d_weights,
    size_t down_stride_bytes,
    size_t bias_stride_bytes,
    int k_cols,
    int m_rows,
    int num_experts
) {
    __shared__ uint16_t s_lut256[256];
    init_mxfp4_lut256(s_lut256);

    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = (int)threadIdx.x % WARP_SIZE;
    if (row >= m_rows) return;

    int nb = k_cols >> 5;
    size_t row_bytes = (size_t)nb * 17;
    int blk_in_warp = lane_id >> 2;
    int l4 = (lane_id & 3) << 2;

    float total = 0.0f;
    for (int k = 0; k < num_experts; k++) {
        int idx = d_indices[k];
        float w = d_weights[k];
        if (idx < 0 || w == 0.0f) continue;
        const uint8_t* row_w = W_down_base + (size_t)idx * down_stride_bytes + (size_t)row * row_bytes;
        const int8_t* xQ = xQ_batch + (size_t)k * k_cols;
        const float2* xDS = xDS_batch + (size_t)k * nb;

        float ksum = 0.0f;
        #pragma unroll 4
        for (int blk = blk_in_warp; blk < nb; blk += 8) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            int xlo = __ldg((const int*)(xQ + (size_t)blk * 32 + l4));
            int xhi = __ldg((const int*)(xQ + (size_t)blk * 32 + 16 + l4));
            float dx = __ldg(&xDS[blk].x);
#else
            int xlo = *(const int*)(xQ + (size_t)blk * 32 + l4);
            int xhi = *(const int*)(xQ + (size_t)blk * 32 + 16 + l4);
            float dx = xDS[blk].x;
#endif
            ksum += mxfp4_block_dp4a_lut256(row_w + (size_t)blk * 17, l4, xlo, xhi, dx, s_lut256);
        }

        ksum = warp_reduce_sum(ksum) * 0.5f;
        if (lane_id == 0) {
            if (bias_down_base != nullptr) {
                ksum += ((const float*)(bias_down_base + (size_t)idx * bias_stride_bytes))[row];
            }
            total = fmaf(w, ksum, total);
        }
    }

    if (lane_id == 0) {
        residual[row] += total;
    }
}

} // extern "C"
