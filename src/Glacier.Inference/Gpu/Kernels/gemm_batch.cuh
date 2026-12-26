// Glacier.Inference High-Performance CUDA Kernels
// Batched GEMM Kernels (Q4_K, Q6_K, SwiGLU) for Prompt Prefill Acceleration
// Register-tiled architecture with pre-dequantized weights: STACK: 0, zero DRAM spills
#pragma once

#include "common.cuh"

extern "C" {

// =========================================================================
// 10. Batched GEMV/GEMM Q4_K for Prompt Prefill Acceleration
// Model weights W are read from VRAM ONCE!
// Warp-cooperative shared-memory accumulation: STACK: 0, 100% occupancy
// =========================================================================
__global__ void __launch_bounds__(128) gemm_q4_k_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const BlockQ4_K* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    // glacier_gemm_q4k_remspec
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int tile = blockIdx.y;
    if (row >= m_rows) return;
    int t_base = tile * 16;
    int rem = batch_size - t_base;
    if (rem <= 0) return;
    if (rem > 16) rem = 16;

    int nb = k_cols / QK_K;
    const BlockQ4_K* row_w = W + (size_t)row * nb;
    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int x_offset1 = chunk * 64 + chunk_lane * 4;
    int x_offset2 = x_offset1 + 32;
    const float* x_base = X + (size_t)t_base * k_cols;

    if (rem == 3) {
        float acc[3] = { 0.0f, 0.0f, 0.0f };
        for (int b = 0; b < nb; b++) {
            const uint32_t* w32 = (const uint32_t*)&row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            uint4 hdr = __ldg((const uint4*)w32);
            uint32_t dm_u = hdr.x, s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
            uint32_t q = __ldg(&w32[4 + lane_id]);
#else
            uint32_t dm_u = w32[0], s0 = w32[1], s1 = w32[2], s2 = w32[3];
            uint32_t q = w32[4 + lane_id];
#endif
            __half2 dm_h; memcpy(&dm_h, &dm_u, sizeof(uint32_t));
            float2 dm_f = __half22float2(dm_h);
            uint32_t hi = (uint32_t)(chunk >> 1);
            uint32_t sh = (uint32_t)((chunk & 1) * 16);
            uint32_t a0 = (s0 >> sh) & 0xFFu, a1 = (s0 >> (sh + 8u)) & 0xFFu;
            uint32_t b0 = (s1 >> sh) & 0xFFu, b1 = (s1 >> (sh + 8u)) & 0xFFu;
            uint32_t c0 = (s2 >> sh) & 0xFFu, c1 = (s2 >> (sh + 8u)) & 0xFFu;
            uint32_t sc0 = hi ? ((c0 & 0x0Fu) | ((a0 >> 6) << 4)) : (a0 & 63u);
            uint32_t m0  = hi ? ((c0 >> 4)    | ((b0 >> 6) << 4)) : (b0 & 63u);
            uint32_t sc1 = hi ? ((c1 & 0x0Fu) | ((a1 >> 6) << 4)) : (a1 & 63u);
            uint32_t m1  = hi ? ((c1 >> 4)    | ((b1 >> 6) << 4)) : (b1 & 63u);
            float d1 = dm_f.x * (float)sc0, min1 = dm_f.y * (float)m0;
            float d2 = dm_f.x * (float)sc1, min2 = dm_f.y * (float)m1;
                float w0 = d1 * (float)(q & 0x0Fu) - min1;
    float w1 = d1 * (float)((q >> 8) & 0x0Fu) - min1;
    float w2 = d1 * (float)((q >> 16) & 0x0Fu) - min1;
    float w3 = d1 * (float)((q >> 24) & 0x0Fu) - min1;
    float w4 = d2 * (float)((q >> 4) & 0x0Fu) - min2;
    float w5 = d2 * (float)((q >> 12) & 0x0Fu) - min2;
    float w6 = d2 * (float)((q >> 20) & 0x0Fu) - min2;
    float w7 = d2 * (float)((q >> 28) & 0x0Fu) - min2;
            #pragma unroll
            for (int i = 0; i < 3; i++) {
                const float* x_t = x_base + (size_t)i * k_cols + b * QK_K;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                float4 x1 = __ldg((const float4*)(x_t + x_offset1));
                float4 x2 = __ldg((const float4*)(x_t + x_offset2));
#else
                float4 x1 = *((const float4*)(x_t + x_offset1));
                float4 x2 = *((const float4*)(x_t + x_offset2));
#endif
                    acc[i] = fmaf(w0, x1.x, fmaf(w1, x1.y, fmaf(w2, x1.z, fmaf(w3, x1.w,
             fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x2.z, fmaf(w7, x2.w, acc[i]))))))));
            }
        }
        #pragma unroll
        for (int i = 0; i < 3; i++) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                int t = t_base + i;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[(size_t)t * m_rows + row] += sum;
                if (Y != nullptr) Y[(size_t)t * m_rows + row] = sum;
            }
        }
        return;
    }

    if (rem <= 8) {
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (int b = 0; b < nb; b++) {
            const uint32_t* w32 = (const uint32_t*)&row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            uint4 hdr = __ldg((const uint4*)w32);
            uint32_t dm_u = hdr.x, s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
            uint32_t q = __ldg(&w32[4 + lane_id]);
#else
            uint32_t dm_u = w32[0], s0 = w32[1], s1 = w32[2], s2 = w32[3];
            uint32_t q = w32[4 + lane_id];
#endif
            __half2 dm_h; memcpy(&dm_h, &dm_u, sizeof(uint32_t));
            float2 dm_f = __half22float2(dm_h);
            uint32_t hi = (uint32_t)(chunk >> 1);
            uint32_t sh = (uint32_t)((chunk & 1) * 16);
            uint32_t a0 = (s0 >> sh) & 0xFFu, a1 = (s0 >> (sh + 8u)) & 0xFFu;
            uint32_t b0 = (s1 >> sh) & 0xFFu, b1 = (s1 >> (sh + 8u)) & 0xFFu;
            uint32_t c0 = (s2 >> sh) & 0xFFu, c1 = (s2 >> (sh + 8u)) & 0xFFu;
            uint32_t sc0 = hi ? ((c0 & 0x0Fu) | ((a0 >> 6) << 4)) : (a0 & 63u);
            uint32_t m0  = hi ? ((c0 >> 4)    | ((b0 >> 6) << 4)) : (b0 & 63u);
            uint32_t sc1 = hi ? ((c1 & 0x0Fu) | ((a1 >> 6) << 4)) : (a1 & 63u);
            uint32_t m1  = hi ? ((c1 >> 4)    | ((b1 >> 6) << 4)) : (b1 & 63u);
            float d1 = dm_f.x * (float)sc0, min1 = dm_f.y * (float)m0;
            float d2 = dm_f.x * (float)sc1, min2 = dm_f.y * (float)m1;
                float w0 = d1 * (float)(q & 0x0Fu) - min1;
    float w1 = d1 * (float)((q >> 8) & 0x0Fu) - min1;
    float w2 = d1 * (float)((q >> 16) & 0x0Fu) - min1;
    float w3 = d1 * (float)((q >> 24) & 0x0Fu) - min1;
    float w4 = d2 * (float)((q >> 4) & 0x0Fu) - min2;
    float w5 = d2 * (float)((q >> 12) & 0x0Fu) - min2;
    float w6 = d2 * (float)((q >> 20) & 0x0Fu) - min2;
    float w7 = d2 * (float)((q >> 28) & 0x0Fu) - min2;
            if (rem == 8) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float* x_t = x_base + (size_t)i * k_cols + b * QK_K;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                    float4 x1 = __ldg((const float4*)(x_t + x_offset1));
                    float4 x2 = __ldg((const float4*)(x_t + x_offset2));
#else
                    float4 x1 = *((const float4*)(x_t + x_offset1));
                    float4 x2 = *((const float4*)(x_t + x_offset2));
#endif
                        acc[i] = fmaf(w0, x1.x, fmaf(w1, x1.y, fmaf(w2, x1.z, fmaf(w3, x1.w,
             fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x2.z, fmaf(w7, x2.w, acc[i]))))))));
                }
            } else {
                for (int i = 0; i < rem; i++) {
                    const float* x_t = x_base + (size_t)i * k_cols + b * QK_K;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                    float4 x1 = __ldg((const float4*)(x_t + x_offset1));
                    float4 x2 = __ldg((const float4*)(x_t + x_offset2));
#else
                    float4 x1 = *((const float4*)(x_t + x_offset1));
                    float4 x2 = *((const float4*)(x_t + x_offset2));
#endif
                        acc[i] = fmaf(w0, x1.x, fmaf(w1, x1.y, fmaf(w2, x1.z, fmaf(w3, x1.w,
             fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x2.z, fmaf(w7, x2.w, acc[i]))))))));
                }
            }
        }
        for (int i = 0; i < rem; i++) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                int t = t_base + i;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[(size_t)t * m_rows + row] += sum;
                if (Y != nullptr) Y[(size_t)t * m_rows + row] = sum;
            }
        }
        return;
    }

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint32_t* w32 = (const uint32_t*)&row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        uint4 hdr = __ldg((const uint4*)w32);
        uint32_t dm_u = hdr.x, s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
        uint32_t q = __ldg(&w32[4 + lane_id]);
#else
        uint32_t dm_u = w32[0], s0 = w32[1], s1 = w32[2], s2 = w32[3];
        uint32_t q = w32[4 + lane_id];
#endif
        __half2 dm_h; memcpy(&dm_h, &dm_u, sizeof(uint32_t));
        float2 dm_f = __half22float2(dm_h);
        uint32_t hi = (uint32_t)(chunk >> 1);
        uint32_t sh = (uint32_t)((chunk & 1) * 16);
        uint32_t a0 = (s0 >> sh) & 0xFFu, a1 = (s0 >> (sh + 8u)) & 0xFFu;
        uint32_t b0 = (s1 >> sh) & 0xFFu, b1 = (s1 >> (sh + 8u)) & 0xFFu;
        uint32_t c0 = (s2 >> sh) & 0xFFu, c1 = (s2 >> (sh + 8u)) & 0xFFu;
        uint32_t sc0 = hi ? ((c0 & 0x0Fu) | ((a0 >> 6) << 4)) : (a0 & 63u);
        uint32_t m0  = hi ? ((c0 >> 4)    | ((b0 >> 6) << 4)) : (b0 & 63u);
        uint32_t sc1 = hi ? ((c1 & 0x0Fu) | ((a1 >> 6) << 4)) : (a1 & 63u);
        uint32_t m1  = hi ? ((c1 >> 4)    | ((b1 >> 6) << 4)) : (b1 & 63u);
        float d1 = dm_f.x * (float)sc0, min1 = dm_f.y * (float)m0;
        float d2 = dm_f.x * (float)sc1, min2 = dm_f.y * (float)m1;
            float w0 = d1 * (float)(q & 0x0Fu) - min1;
    float w1 = d1 * (float)((q >> 8) & 0x0Fu) - min1;
    float w2 = d1 * (float)((q >> 16) & 0x0Fu) - min1;
    float w3 = d1 * (float)((q >> 24) & 0x0Fu) - min1;
    float w4 = d2 * (float)((q >> 4) & 0x0Fu) - min2;
    float w5 = d2 * (float)((q >> 12) & 0x0Fu) - min2;
    float w6 = d2 * (float)((q >> 20) & 0x0Fu) - min2;
    float w7 = d2 * (float)((q >> 28) & 0x0Fu) - min2;
        for (int i = 0; i < rem; i++) {
            const float* x_t = x_base + (size_t)i * k_cols + b * QK_K;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            float4 x1 = __ldg((const float4*)(x_t + x_offset1));
            float4 x2 = __ldg((const float4*)(x_t + x_offset2));
#else
            float4 x1 = *((const float4*)(x_t + x_offset1));
            float4 x2 = *((const float4*)(x_t + x_offset2));
#endif
                acc[i] = fmaf(w0, x1.x, fmaf(w1, x1.y, fmaf(w2, x1.z, fmaf(w3, x1.w,
             fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x2.z, fmaf(w7, x2.w, acc[i]))))))));
        }
    }
    for (int i = 0; i < rem; i++) {
        float sum = warp_reduce_sum(acc[i]);
        if (lane_id == 0) {
            int t = t_base + i;
            if (bias != nullptr) sum += bias[row];
            if (residual != nullptr) residual[(size_t)t * m_rows + row] += sum;
            if (Y != nullptr) Y[(size_t)t * m_rows + row] = sum;
        }
    }
}

// =========================================================================
// 11. Batched GEMV/GEMM Q6_K for Prompt Prefill Acceleration
// Model weights W are read from VRAM ONCE!
// Fast register-accumulated architecture: STACK: 0, 100% occupancy
// =========================================================================
__global__ void __launch_bounds__(128) gemm_q6_k_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const BlockQ6_K* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    // glacier_gemm_q6k_remspec
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int tile = blockIdx.y;
    if (row >= m_rows) return;
    int t_base = tile * 8;
    int rem = batch_size - t_base;
    if (rem <= 0) return;
    if (rem > 8) rem = 8;

    int nb = k_cols / QK_K;
    const BlockQ6_K* row_w = W + (size_t)row * nb;
    int is_idx = lane_id >> 4;
    const float* x_base = X + (size_t)t_base * k_cols;

        if (rem == 3) {
        float acc[3] = { 0.0f, 0.0f, 0.0f };
        for (int b = 0; b < nb; b++) {
            const BlockQ6_K* blk = &row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            float d = __half2float(__ldg(&blk->d));
#else
            float d = __half2float(blk->d);
#endif
            #pragma unroll
            for (int step = 0; step < 2; step++) {
                int n = step * 128;
                const uint8_t* ql = blk->ql + step * 64;
                const uint8_t* qh = blk->qh + step * 32;
                const int8_t* sc = blk->scales + step * 8;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                uint8_t qh_val = __ldg(&qh[lane_id]);
                uint8_t ql_low = __ldg(&ql[lane_id]);
                uint8_t ql_high = __ldg(&ql[lane_id + 32]);
                float w1 = d * (float)__ldg(&sc[is_idx + 0]) * (float)((int8_t)((ql_low & 0x0F) | (((qh_val >> 0) & 3) << 4)) - 32);
                float w2 = d * (float)__ldg(&sc[is_idx + 2]) * (float)((int8_t)((ql_high & 0x0F) | (((qh_val >> 2) & 3) << 4)) - 32);
                float w3 = d * (float)__ldg(&sc[is_idx + 4]) * (float)((int8_t)((ql_low >> 4) | (((qh_val >> 4) & 3) << 4)) - 32);
                float w4 = d * (float)__ldg(&sc[is_idx + 6]) * (float)((int8_t)((ql_high >> 4) | (((qh_val >> 6) & 3) << 4)) - 32);
#else
                uint8_t qh_val = qh[lane_id];
                uint8_t ql_low = ql[lane_id];
                uint8_t ql_high = ql[lane_id + 32];
                float w1 = d * (float)sc[is_idx + 0] * (float)((int8_t)((ql_low & 0x0F) | (((qh_val >> 0) & 3) << 4)) - 32);
                float w2 = d * (float)sc[is_idx + 2] * (float)((int8_t)((ql_high & 0x0F) | (((qh_val >> 2) & 3) << 4)) - 32);
                float w3 = d * (float)sc[is_idx + 4] * (float)((int8_t)((ql_low >> 4) | (((qh_val >> 4) & 3) << 4)) - 32);
                float w4 = d * (float)sc[is_idx + 6] * (float)((int8_t)((ql_high >> 4) | (((qh_val >> 6) & 3) << 4)) - 32);
#endif
                #pragma unroll
                for (int i = 0; i < 3; i++) {
                    const float* xb = x_base + (size_t)i * k_cols + b * QK_K + n + lane_id;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                    acc[i] = fmaf(w1, __ldg(&xb[0]), fmaf(w2, __ldg(&xb[32]), fmaf(w3, __ldg(&xb[64]), fmaf(w4, __ldg(&xb[96]), acc[i]))));
#else
                    acc[i] = fmaf(w1, xb[0], fmaf(w2, xb[32], fmaf(w3, xb[64], fmaf(w4, xb[96], acc[i]))));
#endif
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 3; i++) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)(t_base + i) * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
        return;
    }
    if (rem == 8) {
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int b = 0; b < nb; b++) {
            const BlockQ6_K* blk = &row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            float d = __half2float(__ldg(&blk->d));
#else
            float d = __half2float(blk->d);
#endif
            #pragma unroll
            for (int step = 0; step < 2; step++) {
                int n = step * 128;
                const uint8_t* ql = blk->ql + step * 64;
                const uint8_t* qh = blk->qh + step * 32;
                const int8_t* sc = blk->scales + step * 8;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                uint8_t qh_val = __ldg(&qh[lane_id]);
                uint8_t ql_low = __ldg(&ql[lane_id]);
                uint8_t ql_high = __ldg(&ql[lane_id + 32]);
                float w1 = d * (float)__ldg(&sc[is_idx + 0]) * (float)((int8_t)((ql_low & 0x0F) | (((qh_val >> 0) & 3) << 4)) - 32);
                float w2 = d * (float)__ldg(&sc[is_idx + 2]) * (float)((int8_t)((ql_high & 0x0F) | (((qh_val >> 2) & 3) << 4)) - 32);
                float w3 = d * (float)__ldg(&sc[is_idx + 4]) * (float)((int8_t)((ql_low >> 4) | (((qh_val >> 4) & 3) << 4)) - 32);
                float w4 = d * (float)__ldg(&sc[is_idx + 6]) * (float)((int8_t)((ql_high >> 4) | (((qh_val >> 6) & 3) << 4)) - 32);
#else
                uint8_t qh_val = qh[lane_id];
                uint8_t ql_low = ql[lane_id];
                uint8_t ql_high = ql[lane_id + 32];
                float w1 = d * (float)sc[is_idx + 0] * (float)((int8_t)((ql_low & 0x0F) | (((qh_val >> 0) & 3) << 4)) - 32);
                float w2 = d * (float)sc[is_idx + 2] * (float)((int8_t)((ql_high & 0x0F) | (((qh_val >> 2) & 3) << 4)) - 32);
                float w3 = d * (float)sc[is_idx + 4] * (float)((int8_t)((ql_low >> 4) | (((qh_val >> 4) & 3) << 4)) - 32);
                float w4 = d * (float)sc[is_idx + 6] * (float)((int8_t)((ql_high >> 4) | (((qh_val >> 6) & 3) << 4)) - 32);
#endif
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float* xb = x_base + (size_t)i * k_cols + b * QK_K + n + lane_id;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                    acc[i] = fmaf(w1, __ldg(&xb[0]), fmaf(w2, __ldg(&xb[32]), fmaf(w3, __ldg(&xb[64]), fmaf(w4, __ldg(&xb[96]), acc[i]))));
#else
                    acc[i] = fmaf(w1, xb[0], fmaf(w2, xb[32], fmaf(w3, xb[64], fmaf(w4, xb[96], acc[i]))));
#endif
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)(t_base + i) * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
        return;
    }
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int b = 0; b < nb; b++) {
        const BlockQ6_K* blk = &row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        float d = __half2float(__ldg(&blk->d));
#else
        float d = __half2float(blk->d);
#endif
        #pragma unroll
        for (int step = 0; step < 2; step++) {
            int n = step * 128;
            const uint8_t* ql = blk->ql + step * 64;
            const uint8_t* qh = blk->qh + step * 32;
            const int8_t* sc = blk->scales + step * 8;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            uint8_t qh_val = __ldg(&qh[lane_id]);
            uint8_t ql_low = __ldg(&ql[lane_id]);
            uint8_t ql_high = __ldg(&ql[lane_id + 32]);
            float w1 = d * (float)__ldg(&sc[is_idx + 0]) * (float)((int8_t)((ql_low & 0x0F) | (((qh_val >> 0) & 3) << 4)) - 32);
            float w2 = d * (float)__ldg(&sc[is_idx + 2]) * (float)((int8_t)((ql_high & 0x0F) | (((qh_val >> 2) & 3) << 4)) - 32);
            float w3 = d * (float)__ldg(&sc[is_idx + 4]) * (float)((int8_t)((ql_low >> 4) | (((qh_val >> 4) & 3) << 4)) - 32);
            float w4 = d * (float)__ldg(&sc[is_idx + 6]) * (float)((int8_t)((ql_high >> 4) | (((qh_val >> 6) & 3) << 4)) - 32);
#else
            uint8_t qh_val = qh[lane_id];
            uint8_t ql_low = ql[lane_id];
            uint8_t ql_high = ql[lane_id + 32];
            float w1 = d * (float)sc[is_idx + 0] * (float)((int8_t)((ql_low & 0x0F) | (((qh_val >> 0) & 3) << 4)) - 32);
            float w2 = d * (float)sc[is_idx + 2] * (float)((int8_t)((ql_high & 0x0F) | (((qh_val >> 2) & 3) << 4)) - 32);
            float w3 = d * (float)sc[is_idx + 4] * (float)((int8_t)((ql_low >> 4) | (((qh_val >> 4) & 3) << 4)) - 32);
            float w4 = d * (float)sc[is_idx + 6] * (float)((int8_t)((ql_high >> 4) | (((qh_val >> 6) & 3) << 4)) - 32);
#endif
            for (int i = 0; i < rem; i++) {
                const float* xb = x_base + (size_t)i * k_cols + b * QK_K + n + lane_id;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                acc[i] = fmaf(w1, __ldg(&xb[0]), fmaf(w2, __ldg(&xb[32]), fmaf(w3, __ldg(&xb[64]), fmaf(w4, __ldg(&xb[96]), acc[i]))));
#else
                acc[i] = fmaf(w1, xb[0], fmaf(w2, xb[32], fmaf(w3, xb[64], fmaf(w4, xb[96], acc[i]))));
#endif
            }
        }
    }
    for (int i = 0; i < rem; i++) {
        float sum = warp_reduce_sum(acc[i]);
        if (lane_id == 0) {
            size_t out_idx = (size_t)(t_base + i) * m_rows + row;
            if (bias != nullptr) sum += bias[row];
            if (residual != nullptr) residual[out_idx] += sum;
            if (Y != nullptr) Y[out_idx] = sum;
        }
    }
}

// =========================================================================
// 12. Batched Fused SwiGLU: SiLU(Gate[:, t]) * Up[:, t] in registers
// Model weights W_gate and W_up are read from VRAM ONCE!
// Fast 2-tile register-accumulated architecture: STACK: 0, 100% occupancy
// =========================================================================
__global__ void __launch_bounds__(128) gemm_q4_k_swiglu_batch(
    float* __restrict__ dst,
    const float* __restrict__ X,
    const BlockQ4_K* __restrict__ W_gate,
    const BlockQ4_K* __restrict__ W_up,
    int k_cols,
    int m_rows,
    int batch_size
) {
    // glacier_gemm_swiglu_remspec
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= m_rows) return;
    int tile = blockIdx.y;
    int t_base = tile * 16;
    int rem = batch_size - t_base;
    if (rem <= 0) return;
    if (rem > 16) rem = 16;

    int nb = k_cols / QK_K;
    const BlockQ4_K* row_gate = W_gate + (size_t)row * nb;
    const BlockQ4_K* row_up = W_up + (size_t)row * nb;
    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int x_offset1 = chunk * 64 + chunk_lane * 4;
    int x_offset2 = x_offset1 + 32;
    uint32_t hi = (uint32_t)(chunk >> 1);
    uint32_t sh = (uint32_t)((chunk & 1) * 16);
    const float* x_base = X + (size_t)t_base * k_cols;

    #define GLACIER_LOAD_Q4K_PAIR(bidx) \
        const uint32_t* wg32 = (const uint32_t*)&row_gate[(bidx)]; \
        const uint32_t* wu32 = (const uint32_t*)&row_up[(bidx)]; \
        uint4 hg, hu; uint32_t q_g, q_u; \
        GLACIER_LDG_HDR_Q(wg32, hg, q_g); \
        GLACIER_LDG_HDR_Q(wu32, hu, q_u); \
        __half2 dmg_h, dmu_h; memcpy(&dmg_h, &hg.x, 4); memcpy(&dmu_h, &hu.x, 4); \
        float2 dmg = __half22float2(dmg_h); float2 dmu = __half22float2(dmu_h); \
        uint32_t ga0 = (hg.y >> sh) & 0xFFu, ga1 = (hg.y >> (sh + 8u)) & 0xFFu; \
        uint32_t gb0 = (hg.z >> sh) & 0xFFu, gb1 = (hg.z >> (sh + 8u)) & 0xFFu; \
        uint32_t gc0 = (hg.w >> sh) & 0xFFu, gc1 = (hg.w >> (sh + 8u)) & 0xFFu; \
        float dg1 = dmg.x * (float)(hi ? ((gc0 & 0x0Fu) | ((ga0 >> 6) << 4)) : (ga0 & 63u)); \
        float mg1 = dmg.y * (float)(hi ? ((gc0 >> 4)    | ((gb0 >> 6) << 4)) : (gb0 & 63u)); \
        float dg2 = dmg.x * (float)(hi ? ((gc1 & 0x0Fu) | ((ga1 >> 6) << 4)) : (ga1 & 63u)); \
        float mg2 = dmg.y * (float)(hi ? ((gc1 >> 4)    | ((gb1 >> 6) << 4)) : (gb1 & 63u)); \
        uint32_t ua0 = (hu.y >> sh) & 0xFFu, ua1 = (hu.y >> (sh + 8u)) & 0xFFu; \
        uint32_t ub0 = (hu.z >> sh) & 0xFFu, ub1 = (hu.z >> (sh + 8u)) & 0xFFu; \
        uint32_t uc0 = (hu.w >> sh) & 0xFFu, uc1 = (hu.w >> (sh + 8u)) & 0xFFu; \
        float du1 = dmu.x * (float)(hi ? ((uc0 & 0x0Fu) | ((ua0 >> 6) << 4)) : (ua0 & 63u)); \
        float mu1 = dmu.y * (float)(hi ? ((uc0 >> 4)    | ((ub0 >> 6) << 4)) : (ub0 & 63u)); \
        float du2 = dmu.x * (float)(hi ? ((uc1 & 0x0Fu) | ((ua1 >> 6) << 4)) : (ua1 & 63u)); \
        float mu2 = dmu.y * (float)(hi ? ((uc1 >> 4)    | ((ub1 >> 6) << 4)) : (ub1 & 63u)); \
        float wg0 = dg1 * (float)(q_g & 0x0Fu) - mg1, wg1 = dg1 * (float)((q_g >> 8) & 0x0Fu) - mg1; \
        float wg2 = dg1 * (float)((q_g >> 16) & 0x0Fu) - mg1, wg3 = dg1 * (float)((q_g >> 24) & 0x0Fu) - mg1; \
        float wg4 = dg2 * (float)((q_g >> 4) & 0x0Fu) - mg2, wg5 = dg2 * (float)((q_g >> 12) & 0x0Fu) - mg2; \
        float wg6 = dg2 * (float)((q_g >> 20) & 0x0Fu) - mg2, wg7 = dg2 * (float)((q_g >> 28) & 0x0Fu) - mg2; \
        float wu0 = du1 * (float)(q_u & 0x0Fu) - mu1, wu1 = du1 * (float)((q_u >> 8) & 0x0Fu) - mu1; \
        float wu2 = du1 * (float)((q_u >> 16) & 0x0Fu) - mu1, wu3 = du1 * (float)((q_u >> 24) & 0x0Fu) - mu1; \
        float wu4 = du2 * (float)((q_u >> 4) & 0x0Fu) - mu2, wu5 = du2 * (float)((q_u >> 12) & 0x0Fu) - mu2; \
        float wu6 = du2 * (float)((q_u >> 20) & 0x0Fu) - mu2, wu7 = du2 * (float)((q_u >> 28) & 0x0Fu) - mu2

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    #define GLACIER_LDG_HDR_Q(p, h, qv) do { (h) = __ldg((const uint4*)(p)); (qv) = __ldg(&(p)[4 + lane_id]); } while (0)
    #define GLACIER_LDG_F4(ptr) __ldg((const float4*)(ptr))
#else
    #define GLACIER_LDG_HDR_Q(p, h, qv) do { (h) = make_uint4((p)[0], (p)[1], (p)[2], (p)[3]); (qv) = (p)[4 + lane_id]; } while (0)
    #define GLACIER_LDG_F4(ptr) (*((const float4*)(ptr)))
#endif

    if (rem == 3) {
        float acc_g[3] = { 0.0f, 0.0f, 0.0f };
        float acc_u[3] = { 0.0f, 0.0f, 0.0f };
        for (int b = 0; b < nb; b++) {
            GLACIER_LOAD_Q4K_PAIR(b);
            #pragma unroll
            for (int i = 0; i < 3; i++) {
                const float* x_t = x_base + (size_t)i * k_cols + b * QK_K;
                float4 x1 = GLACIER_LDG_F4(x_t + x_offset1);
                float4 x2 = GLACIER_LDG_F4(x_t + x_offset2);
                acc_g[i] = fmaf(wg0, x1.x, fmaf(wg1, x1.y, fmaf(wg2, x1.z, fmaf(wg3, x1.w,
                           fmaf(wg4, x2.x, fmaf(wg5, x2.y, fmaf(wg6, x2.z, fmaf(wg7, x2.w, acc_g[i]))))))));
                acc_u[i] = fmaf(wu0, x1.x, fmaf(wu1, x1.y, fmaf(wu2, x1.z, fmaf(wu3, x1.w,
                           fmaf(wu4, x2.x, fmaf(wu5, x2.y, fmaf(wu6, x2.z, fmaf(wu7, x2.w, acc_u[i]))))))));
            }
        }
        #pragma unroll
        for (int i = 0; i < 3; i++) {
            float g = warp_reduce_sum(acc_g[i]);
            float u = warp_reduce_sum(acc_u[i]);
            if (lane_id == 0) dst[(size_t)(t_base + i) * m_rows + row] = (g / (1.0f + __expf(-g))) * u;
        }
        #undef GLACIER_LOAD_Q4K_PAIR
        #undef GLACIER_LDG_HDR_Q
        #undef GLACIER_LDG_F4
        return;
    }

    if (rem <= 8) {
        float acc_g[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float acc_u[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (int b = 0; b < nb; b++) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            const uint32_t* wg32 = (const uint32_t*)&row_gate[b];
            const uint32_t* wu32 = (const uint32_t*)&row_up[b];
            uint4 hg = __ldg((const uint4*)wg32); uint32_t q_g = __ldg(&wg32[4 + lane_id]);
            uint4 hu = __ldg((const uint4*)wu32); uint32_t q_u = __ldg(&wu32[4 + lane_id]);
#else
            const uint32_t* wg32 = (const uint32_t*)&row_gate[b];
            const uint32_t* wu32 = (const uint32_t*)&row_up[b];
            uint4 hg = make_uint4(wg32[0], wg32[1], wg32[2], wg32[3]); uint32_t q_g = wg32[4 + lane_id];
            uint4 hu = make_uint4(wu32[0], wu32[1], wu32[2], wu32[3]); uint32_t q_u = wu32[4 + lane_id];
#endif
            __half2 dmg_h, dmu_h; memcpy(&dmg_h, &hg.x, 4); memcpy(&dmu_h, &hu.x, 4);
            float2 dmg = __half22float2(dmg_h); float2 dmu = __half22float2(dmu_h);
            uint32_t ga0 = (hg.y >> sh) & 0xFFu, ga1 = (hg.y >> (sh + 8u)) & 0xFFu;
            uint32_t gb0 = (hg.z >> sh) & 0xFFu, gb1 = (hg.z >> (sh + 8u)) & 0xFFu;
            uint32_t gc0 = (hg.w >> sh) & 0xFFu, gc1 = (hg.w >> (sh + 8u)) & 0xFFu;
            float dg1 = dmg.x * (float)(hi ? ((gc0 & 0x0Fu) | ((ga0 >> 6) << 4)) : (ga0 & 63u));
            float mg1 = dmg.y * (float)(hi ? ((gc0 >> 4)    | ((gb0 >> 6) << 4)) : (gb0 & 63u));
            float dg2 = dmg.x * (float)(hi ? ((gc1 & 0x0Fu) | ((ga1 >> 6) << 4)) : (ga1 & 63u));
            float mg2 = dmg.y * (float)(hi ? ((gc1 >> 4)    | ((gb1 >> 6) << 4)) : (gb1 & 63u));
            uint32_t ua0 = (hu.y >> sh) & 0xFFu, ua1 = (hu.y >> (sh + 8u)) & 0xFFu;
            uint32_t ub0 = (hu.z >> sh) & 0xFFu, ub1 = (hu.z >> (sh + 8u)) & 0xFFu;
            uint32_t uc0 = (hu.w >> sh) & 0xFFu, uc1 = (hu.w >> (sh + 8u)) & 0xFFu;
            float du1 = dmu.x * (float)(hi ? ((uc0 & 0x0Fu) | ((ua0 >> 6) << 4)) : (ua0 & 63u));
            float mu1 = dmu.y * (float)(hi ? ((uc0 >> 4)    | ((ub0 >> 6) << 4)) : (ub0 & 63u));
            float du2 = dmu.x * (float)(hi ? ((uc1 & 0x0Fu) | ((ua1 >> 6) << 4)) : (ua1 & 63u));
            float mu2 = dmu.y * (float)(hi ? ((uc1 >> 4)    | ((ub1 >> 6) << 4)) : (ub1 & 63u));
            float wg0 = dg1 * (float)(q_g & 0x0Fu) - mg1, wg1 = dg1 * (float)((q_g >> 8) & 0x0Fu) - mg1;
            float wg2 = dg1 * (float)((q_g >> 16) & 0x0Fu) - mg1, wg3 = dg1 * (float)((q_g >> 24) & 0x0Fu) - mg1;
            float wg4 = dg2 * (float)((q_g >> 4) & 0x0Fu) - mg2, wg5 = dg2 * (float)((q_g >> 12) & 0x0Fu) - mg2;
            float wg6 = dg2 * (float)((q_g >> 20) & 0x0Fu) - mg2, wg7 = dg2 * (float)((q_g >> 28) & 0x0Fu) - mg2;
            float wu0 = du1 * (float)(q_u & 0x0Fu) - mu1, wu1 = du1 * (float)((q_u >> 8) & 0x0Fu) - mu1;
            float wu2 = du1 * (float)((q_u >> 16) & 0x0Fu) - mu1, wu3 = du1 * (float)((q_u >> 24) & 0x0Fu) - mu1;
            float wu4 = du2 * (float)((q_u >> 4) & 0x0Fu) - mu2, wu5 = du2 * (float)((q_u >> 12) & 0x0Fu) - mu2;
            float wu6 = du2 * (float)((q_u >> 20) & 0x0Fu) - mu2, wu7 = du2 * (float)((q_u >> 28) & 0x0Fu) - mu2;
            if (rem == 8) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float* x_t = x_base + (size_t)i * k_cols + b * QK_K;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                    float4 x1 = __ldg((const float4*)(x_t + x_offset1));
                    float4 x2 = __ldg((const float4*)(x_t + x_offset2));
#else
                    float4 x1 = *((const float4*)(x_t + x_offset1));
                    float4 x2 = *((const float4*)(x_t + x_offset2));
#endif
                    acc_g[i] = fmaf(wg0, x1.x, fmaf(wg1, x1.y, fmaf(wg2, x1.z, fmaf(wg3, x1.w,
                               fmaf(wg4, x2.x, fmaf(wg5, x2.y, fmaf(wg6, x2.z, fmaf(wg7, x2.w, acc_g[i]))))))));
                    acc_u[i] = fmaf(wu0, x1.x, fmaf(wu1, x1.y, fmaf(wu2, x1.z, fmaf(wu3, x1.w,
                               fmaf(wu4, x2.x, fmaf(wu5, x2.y, fmaf(wu6, x2.z, fmaf(wu7, x2.w, acc_u[i]))))))));
                }
            } else {
                for (int i = 0; i < rem; i++) {
                    const float* x_t = x_base + (size_t)i * k_cols + b * QK_K;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                    float4 x1 = __ldg((const float4*)(x_t + x_offset1));
                    float4 x2 = __ldg((const float4*)(x_t + x_offset2));
#else
                    float4 x1 = *((const float4*)(x_t + x_offset1));
                    float4 x2 = *((const float4*)(x_t + x_offset2));
#endif
                    acc_g[i] = fmaf(wg0, x1.x, fmaf(wg1, x1.y, fmaf(wg2, x1.z, fmaf(wg3, x1.w,
                               fmaf(wg4, x2.x, fmaf(wg5, x2.y, fmaf(wg6, x2.z, fmaf(wg7, x2.w, acc_g[i]))))))));
                    acc_u[i] = fmaf(wu0, x1.x, fmaf(wu1, x1.y, fmaf(wu2, x1.z, fmaf(wu3, x1.w,
                               fmaf(wu4, x2.x, fmaf(wu5, x2.y, fmaf(wu6, x2.z, fmaf(wu7, x2.w, acc_u[i]))))))));
                }
            }
        }
        for (int i = 0; i < rem; i++) {
            float g = warp_reduce_sum(acc_g[i]);
            float u = warp_reduce_sum(acc_u[i]);
            if (lane_id == 0) dst[(size_t)(t_base + i) * m_rows + row] = (g / (1.0f + __expf(-g))) * u;
        }
        return;
    }

    float acc_g[16];
    float acc_u[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    for (int b = 0; b < nb; b++) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        const uint32_t* wg32 = (const uint32_t*)&row_gate[b];
        const uint32_t* wu32 = (const uint32_t*)&row_up[b];
        uint4 hg = __ldg((const uint4*)wg32); uint32_t q_g = __ldg(&wg32[4 + lane_id]);
        uint4 hu = __ldg((const uint4*)wu32); uint32_t q_u = __ldg(&wu32[4 + lane_id]);
#else
        const uint32_t* wg32 = (const uint32_t*)&row_gate[b];
        const uint32_t* wu32 = (const uint32_t*)&row_up[b];
        uint4 hg = make_uint4(wg32[0], wg32[1], wg32[2], wg32[3]); uint32_t q_g = wg32[4 + lane_id];
        uint4 hu = make_uint4(wu32[0], wu32[1], wu32[2], wu32[3]); uint32_t q_u = wu32[4 + lane_id];
#endif
        __half2 dmg_h, dmu_h; memcpy(&dmg_h, &hg.x, 4); memcpy(&dmu_h, &hu.x, 4);
        float2 dmg = __half22float2(dmg_h); float2 dmu = __half22float2(dmu_h);
        uint32_t ga0 = (hg.y >> sh) & 0xFFu, ga1 = (hg.y >> (sh + 8u)) & 0xFFu;
        uint32_t gb0 = (hg.z >> sh) & 0xFFu, gb1 = (hg.z >> (sh + 8u)) & 0xFFu;
        uint32_t gc0 = (hg.w >> sh) & 0xFFu, gc1 = (hg.w >> (sh + 8u)) & 0xFFu;
        float dg1 = dmg.x * (float)(hi ? ((gc0 & 0x0Fu) | ((ga0 >> 6) << 4)) : (ga0 & 63u));
        float mg1 = dmg.y * (float)(hi ? ((gc0 >> 4)    | ((gb0 >> 6) << 4)) : (gb0 & 63u));
        float dg2 = dmg.x * (float)(hi ? ((gc1 & 0x0Fu) | ((ga1 >> 6) << 4)) : (ga1 & 63u));
        float mg2 = dmg.y * (float)(hi ? ((gc1 >> 4)    | ((gb1 >> 6) << 4)) : (gb1 & 63u));
        uint32_t ua0 = (hu.y >> sh) & 0xFFu, ua1 = (hu.y >> (sh + 8u)) & 0xFFu;
        uint32_t ub0 = (hu.z >> sh) & 0xFFu, ub1 = (hu.z >> (sh + 8u)) & 0xFFu;
        uint32_t uc0 = (hu.w >> sh) & 0xFFu, uc1 = (hu.w >> (sh + 8u)) & 0xFFu;
        float du1 = dmu.x * (float)(hi ? ((uc0 & 0x0Fu) | ((ua0 >> 6) << 4)) : (ua0 & 63u));
        float mu1 = dmu.y * (float)(hi ? ((uc0 >> 4)    | ((ub0 >> 6) << 4)) : (ub0 & 63u));
        float du2 = dmu.x * (float)(hi ? ((uc1 & 0x0Fu) | ((ua1 >> 6) << 4)) : (ua1 & 63u));
        float mu2 = dmu.y * (float)(hi ? ((uc1 >> 4)    | ((ub1 >> 6) << 4)) : (ub1 & 63u));
        float wg0 = dg1 * (float)(q_g & 0x0Fu) - mg1, wg1 = dg1 * (float)((q_g >> 8) & 0x0Fu) - mg1;
        float wg2 = dg1 * (float)((q_g >> 16) & 0x0Fu) - mg1, wg3 = dg1 * (float)((q_g >> 24) & 0x0Fu) - mg1;
        float wg4 = dg2 * (float)((q_g >> 4) & 0x0Fu) - mg2, wg5 = dg2 * (float)((q_g >> 12) & 0x0Fu) - mg2;
        float wg6 = dg2 * (float)((q_g >> 20) & 0x0Fu) - mg2, wg7 = dg2 * (float)((q_g >> 28) & 0x0Fu) - mg2;
        float wu0 = du1 * (float)(q_u & 0x0Fu) - mu1, wu1 = du1 * (float)((q_u >> 8) & 0x0Fu) - mu1;
        float wu2 = du1 * (float)((q_u >> 16) & 0x0Fu) - mu1, wu3 = du1 * (float)((q_u >> 24) & 0x0Fu) - mu1;
        float wu4 = du2 * (float)((q_u >> 4) & 0x0Fu) - mu2, wu5 = du2 * (float)((q_u >> 12) & 0x0Fu) - mu2;
        float wu6 = du2 * (float)((q_u >> 20) & 0x0Fu) - mu2, wu7 = du2 * (float)((q_u >> 28) & 0x0Fu) - mu2;
        for (int i = 0; i < rem; i++) {
            const float* x_t = x_base + (size_t)i * k_cols + b * QK_K;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            float4 x1 = __ldg((const float4*)(x_t + x_offset1));
            float4 x2 = __ldg((const float4*)(x_t + x_offset2));
#else
            float4 x1 = *((const float4*)(x_t + x_offset1));
            float4 x2 = *((const float4*)(x_t + x_offset2));
#endif
            acc_g[i] = fmaf(wg0, x1.x, fmaf(wg1, x1.y, fmaf(wg2, x1.z, fmaf(wg3, x1.w,
                       fmaf(wg4, x2.x, fmaf(wg5, x2.y, fmaf(wg6, x2.z, fmaf(wg7, x2.w, acc_g[i]))))))));
            acc_u[i] = fmaf(wu0, x1.x, fmaf(wu1, x1.y, fmaf(wu2, x1.z, fmaf(wu3, x1.w,
                       fmaf(wu4, x2.x, fmaf(wu5, x2.y, fmaf(wu6, x2.z, fmaf(wu7, x2.w, acc_u[i]))))))));
        }
    }
    for (int i = 0; i < rem; i++) {
        float g = warp_reduce_sum(acc_g[i]);
        float u = warp_reduce_sum(acc_u[i]);
        if (lane_id == 0) dst[(size_t)(t_base + i) * m_rows + row] = (g / (1.0f + __expf(-g))) * u;
    }
}

// =========================================================================
// 12. Batched GEMV/GEMM Q8_0 for Prompt Prefill Acceleration
// Model weights W are read from VRAM ONCE!
// Warp-cooperative register-tiled accumulation: STACK: 0, 100% occupancy
// =========================================================================
__global__ void __launch_bounds__(128) gemm_q8_0_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const BlockQ8_0* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    // glacier_gemm_q8_0_ldgremspec
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int tile = blockIdx.y;
    if (row >= m_rows) return;
    int t_base = tile * 8;
    int rem = batch_size - t_base;
    if (rem <= 0) return;
    if (rem > 8) rem = 8;

    int nb = k_cols / QK8_0;
    const BlockQ8_0* row_w = W + (size_t)row * nb;
    const float* x_base = X + (size_t)t_base * k_cols;

    if (rem == 3) {
        float acc[3] = { 0.0f, 0.0f, 0.0f };
        for (int b = 0; b < nb; b++) {
            const BlockQ8_0* blk = &row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            float w_val = __half2float(__ldg(&blk->d)) * (float)__ldg(&blk->qs[lane_id]);
            float x0 = __ldg(&x_base[(size_t)0 * k_cols + b * QK8_0 + lane_id]);
            float x1 = __ldg(&x_base[(size_t)1 * k_cols + b * QK8_0 + lane_id]);
            float x2 = __ldg(&x_base[(size_t)2 * k_cols + b * QK8_0 + lane_id]);
#else
            float w_val = __half2float(blk->d) * (float)blk->qs[lane_id];
            float x0 = x_base[(size_t)0 * k_cols + b * QK8_0 + lane_id];
            float x1 = x_base[(size_t)1 * k_cols + b * QK8_0 + lane_id];
            float x2 = x_base[(size_t)2 * k_cols + b * QK8_0 + lane_id];
#endif
            acc[0] = fmaf(w_val, x0, acc[0]);
            acc[1] = fmaf(w_val, x1, acc[1]);
            acc[2] = fmaf(w_val, x2, acc[2]);
        }
        #pragma unroll
        for (int i = 0; i < 3; i++) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)(t_base + i) * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
        return;
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b = 0; b < nb; b++) {
        const BlockQ8_0* blk = &row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        float w_val = __half2float(__ldg(&blk->d)) * (float)__ldg(&blk->qs[lane_id]);
#else
        float w_val = __half2float(blk->d) * (float)blk->qs[lane_id];
#endif
        if (rem == 8) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                float x_val = __ldg(&x_base[(size_t)i * k_cols + b * QK8_0 + lane_id]);
#else
                float x_val = x_base[(size_t)i * k_cols + b * QK8_0 + lane_id];
#endif
                acc[i] = fmaf(w_val, x_val, acc[i]);
            }
        } else {
            for (int i = 0; i < rem; i++) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                float x_val = __ldg(&x_base[(size_t)i * k_cols + b * QK8_0 + lane_id]);
#else
                float x_val = x_base[(size_t)i * k_cols + b * QK8_0 + lane_id];
#endif
                acc[i] = fmaf(w_val, x_val, acc[i]);
            }
        }
    }
    for (int i = 0; i < rem; i++) {
        float sum = warp_reduce_sum(acc[i]);
        if (lane_id == 0) {
            size_t out_idx = (size_t)(t_base + i) * m_rows + row;
            if (bias != nullptr) sum += bias[row];
            if (residual != nullptr) residual[out_idx] += sum;
            if (Y != nullptr) Y[out_idx] = sum;
        }
    }
}

// =========================================================================
// GEMM FP32 Batch: Unquantized Batched Matrix Multiplication (Y = W * X)
// =========================================================================
__global__ void gemm_fp32_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const float* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    int tiles_per_row = (batch_size + 7) / 8;
    int row = warp_id / tiles_per_row;
    int tile_idx = warp_id % tiles_per_row;
    int t_base = tile_idx * 8;

    if (row >= m_rows) return;

    const float* row_w = W + (size_t)row * k_cols;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;

    for (int col = lane_id; col < k_cols; col += WARP_SIZE) {
        float w_val = row_w[col];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int t = t_base + i;
            if (t < batch_size) {
                acc[i] += w_val * X[(size_t)t * k_cols + col];
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int t = t_base + i;
        if (t < batch_size) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)t * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_ggml_q2_0_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int t_base = blockIdx.y * 8;
    if (t_base >= batch_size) return;

    int bCnt = batch_size - t_base;
    if (bCnt > 8) bCnt = 8;

    __shared__ float sX[8][512];
    int nb = k_cols >> 6;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 18) : nullptr;
    int bOff = lane_id >> 2;
    int j4 = lane_id & 3;

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;

    for (int blkBase = 0; blkBase < nb; blkBase += 8) {
        int cStart = blkBase * 64;
        int cAvail = k_cols - cStart;
        if (cAvail > 512) cAvail = 512;

        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int v = tid + s * 128; // 0..1023 -> 8 x 128 float4s = 8 x 512 floats
            int t = v >> 7;
            int c4 = (v & 127) << 2;
            float4 xf = (t < bCnt && c4 < cAvail)
                ? *((const float4*)(X + (size_t)(t_base + t) * k_cols + cStart + c4))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *((float4*)(&sX[t][c4])) = xf;
        }
        __syncthreads();

        int blk = blkBase + bOff;
        if (row < m_rows && blk < nb) {
            const uint8_t* bo = row_w + (size_t)blk * 18;
            float d = __half2float(*(const __half*)bo);
            const uint16_t* qp = (const uint16_t*)(bo + 2 + j4 * 4);
            uint32_t qw = (uint32_t)qp[0] | ((uint32_t)qp[1] << 16);

            float4 wv[4];
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                uint8_t qb = (uint8_t)((qw >> (s * 8)) & 0xFFu);
                wv[s] = make_float4(
                    d * (float)((int)(qb & 3u) - 1),
                    d * (float)((int)((qb >> 2) & 3u) - 1),
                    d * (float)((int)((qb >> 4) & 3u) - 1),
                    d * (float)((int)((qb >> 6) & 3u) - 1));
            }

            int xCol4 = (bOff * 64 + j4 * 16) >> 2;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                if (i < bCnt) {
                    const float4* xp = ((const float4*)(&sX[i][0])) + xCol4;
                    #pragma unroll
                    for (int s = 0; s < 4; s++) {
                        float4 xv = xp[s];
                        acc[i] = fmaf(wv[s].x, xv.x, fmaf(wv[s].y, xv.y, fmaf(wv[s].z, xv.z, fmaf(wv[s].w, xv.w, acc[i]))));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row >= m_rows) return;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        if (i < bCnt) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)(t_base + i) * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_ggml_q2_0_q8_batch(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float* __restrict__ xD,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int t_base = blockIdx.y * 8;
    if (row >= m_rows || t_base >= batch_size) return;

    int bCnt = batch_size - t_base;
    if (bCnt > 8) bCnt = 8;

    int nb = k_cols >> 6;
    const uint8_t* row_w = W + (size_t)row * nb * 18;
    int half = lane_id & 1;

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;

    #pragma unroll 4
    for (int blk = lane_id >> 1; blk < nb; blk += 16) {
        const uint8_t* bo = row_w + (size_t)blk * 18;
        float dw = __half2float(*(const __half*)bo);
        const uint16_t* qp = (const uint16_t*)(bo + 2 + half * 8);
        uint32_t qw0 = (uint32_t)qp[0] | ((uint32_t)qp[1] << 16);
        uint32_t qw1 = (uint32_t)qp[2] | ((uint32_t)qp[3] << 16);

        int w4[8];
        w4[0] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw0 & 0xFFu));
        w4[1] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw0 >> 8) & 0xFFu));
        w4[2] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw0 >> 16) & 0xFFu));
        w4[3] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw0 >> 24));
        w4[4] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw1 & 0xFFu));
        w4[5] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw1 >> 8) & 0xFFu));
        w4[6] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw1 >> 16) & 0xFFu));
        w4[7] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw1 >> 24));

        int xOffBytes = blk * 64 + half * 32;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (i < bCnt) {
                const int4* xp = (const int4*)(xQ + (size_t)(t_base + i) * k_cols + xOffBytes);
                int4 x0 = xp[0];
                int4 x1 = xp[1];
                int isum = 0;
                isum = glacier_dp4a(w4[0], x0.x, isum);
                isum = glacier_dp4a(w4[1], x0.y, isum);
                isum = glacier_dp4a(w4[2], x0.z, isum);
                isum = glacier_dp4a(w4[3], x0.w, isum);
                isum = glacier_dp4a(w4[4], x1.x, isum);
                isum = glacier_dp4a(w4[5], x1.y, isum);
                isum = glacier_dp4a(w4[6], x1.z, isum);
                isum = glacier_dp4a(w4[7], x1.w, isum);
                acc[i] = fmaf(dw * xD[(size_t)(t_base + i) * nb + blk], (float)isum, acc[i]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        if (i < bCnt) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)(t_base + i) * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_q4_0_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int t_base = blockIdx.y * 16;
    if (t_base >= batch_size) return;

    int nb = k_cols >> 5;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 18) : nullptr;

    if (batch_size <= 8) {
        if (row >= m_rows) return;
        float acc8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int half = lane_id & 1;
        int shift = half * 4;
        for (int blk = lane_id >> 1; blk < nb; blk += 16) {
            const uint8_t* bo = row_w + (size_t)blk * 18;
            float d = __half2float(*(const __half*)bo);
            const uint16_t* qp = (const uint16_t*)(bo + 2);
            uint32_t q0 = (uint32_t)qp[0] | ((uint32_t)qp[1] << 16);
            uint32_t q1 = (uint32_t)qp[2] | ((uint32_t)qp[3] << 16);
            uint32_t q2 = (uint32_t)qp[4] | ((uint32_t)qp[5] << 16);
            uint32_t q3 = (uint32_t)qp[6] | ((uint32_t)qp[7] << 16);

            int xOff = blk * 32 + half * 16;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                if (i < batch_size) {
                    const float4* xp = (const float4*)(X + (size_t)i * k_cols + xOff);
                    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                    float dot = 0.0f;
                    dot = fmaf((float)((int)((q0 >> (0 + shift)) & 0x0Fu) - 8), x0.x, dot);
                    dot = fmaf((float)((int)((q0 >> (8 + shift)) & 0x0Fu) - 8), x0.y, dot);
                    dot = fmaf((float)((int)((q0 >> (16 + shift)) & 0x0Fu) - 8), x0.z, dot);
                    dot = fmaf((float)((int)((q0 >> (24 + shift)) & 0x0Fu) - 8), x0.w, dot);
                    dot = fmaf((float)((int)((q1 >> (0 + shift)) & 0x0Fu) - 8), x1.x, dot);
                    dot = fmaf((float)((int)((q1 >> (8 + shift)) & 0x0Fu) - 8), x1.y, dot);
                    dot = fmaf((float)((int)((q1 >> (16 + shift)) & 0x0Fu) - 8), x1.z, dot);
                    dot = fmaf((float)((int)((q1 >> (24 + shift)) & 0x0Fu) - 8), x1.w, dot);
                    dot = fmaf((float)((int)((q2 >> (0 + shift)) & 0x0Fu) - 8), x2.x, dot);
                    dot = fmaf((float)((int)((q2 >> (8 + shift)) & 0x0Fu) - 8), x2.y, dot);
                    dot = fmaf((float)((int)((q2 >> (16 + shift)) & 0x0Fu) - 8), x2.z, dot);
                    dot = fmaf((float)((int)((q2 >> (24 + shift)) & 0x0Fu) - 8), x2.w, dot);
                    dot = fmaf((float)((int)((q3 >> (0 + shift)) & 0x0Fu) - 8), x3.x, dot);
                    dot = fmaf((float)((int)((q3 >> (8 + shift)) & 0x0Fu) - 8), x3.y, dot);
                    dot = fmaf((float)((int)((q3 >> (16 + shift)) & 0x0Fu) - 8), x3.z, dot);
                    dot = fmaf((float)((int)((q3 >> (24 + shift)) & 0x0Fu) - 8), x3.w, dot);
                    acc8[i] = fmaf(d, dot, acc8[i]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (i < batch_size) {
                float sum = warp_reduce_sum(acc8[i]);
                if (lane_id == 0) {
                    size_t out_idx = (size_t)i * m_rows + row;
                    if (bias != nullptr) sum += bias[row];
                    if (residual != nullptr) residual[out_idx] += sum;
                    if (Y != nullptr) Y[out_idx] = sum;
                }
            }
        }
        return;
    }

    __shared__ float sX[16][32];
    int l = lane_id & 15;
    int is_high = lane_id >> 4;
    int t_load = tid >> 3;
    int c4_load = (tid & 7) << 2;

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;

    for (int blk = 0; blk < nb; blk++) {
        // Cooperatively load 16 x 32 floats (128 float4s -> 1 per thread) into shared memory
        float4 xf = (t_base + t_load < batch_size)
            ? *((const float4*)(X + (size_t)(t_base + t_load) * k_cols + blk * 32 + c4_load))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *((float4*)(&sX[t_load][c4_load])) = xf;
        __syncthreads();

        if (row < m_rows) {
            const uint8_t* bo = row_w + (size_t)blk * 18;
            float d = load_f16_bytes(bo);
            uint8_t q = bo[2 + l];
            float w = d * (float)((is_high ? (q >> 4) : (q & 0x0F)) - 8);
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                acc[i] = fmaf(w, sX[i][lane_id], acc[i]);
            }
        }
        __syncthreads();
    }

    if (row >= m_rows) return;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int t = t_base + i;
        if (t < batch_size) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)t * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
    }
}

__global__ void __launch_bounds__(128) gemm_q5_k_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const BlockQ5_K* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    // glacier_gemm_q5k_remspec
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int t_base = blockIdx.y * 8;
    int rem = batch_size - t_base;
    if (row >= m_rows || rem <= 0) return;
    if (rem > 8) rem = 8;

    int nb = k_cols / QK_K;
    const BlockQ5_K* row_w = W + (size_t)row * nb;
    const float* x_base = X + (size_t)t_base * k_cols;

        if (rem == 3) {
        float acc[3] = { 0, 0, 0 };
        for (int b = 0; b < nb; b++) {
                    const uint32_t* w32 = (const uint32_t*)&row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        uint4 hdr = __ldg((const uint4*)w32);
        uint8_t qh_val = __ldg(&row_w[b].qh[lane_id]);
#else
        uint4 hdr = make_uint4(w32[0], w32[1], w32[2], w32[3]);
        uint8_t qh_val = row_w[b].qh[lane_id];
#endif
        __half2 dm_h; memcpy(&dm_h, &hdr.x, 4);
        float2 dm_f = __half22float2(dm_h);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            uint32_t hi = (uint32_t)(c >> 1);
            uint32_t sh = (uint32_t)((c & 1) * 16);
            uint32_t a0 = (hdr.y >> sh) & 0xFFu, a1 = (hdr.y >> (sh + 8u)) & 0xFFu;
            uint32_t b0 = (hdr.z >> sh) & 0xFFu, b1 = (hdr.z >> (sh + 8u)) & 0xFFu;
            uint32_t c0 = (hdr.w >> sh) & 0xFFu, c1 = (hdr.w >> (sh + 8u)) & 0xFFu;
            float d1 = dm_f.x * (float)(hi ? ((c0 & 0x0Fu) | ((a0 >> 6) << 4)) : (a0 & 63u));
            float min1 = dm_f.y * (float)(hi ? ((c0 >> 4) | ((b0 >> 6) << 4)) : (b0 & 63u));
            float d2 = dm_f.x * (float)(hi ? ((c1 & 0x0Fu) | ((a1 >> 6) << 4)) : (a1 & 63u));
            float min2 = dm_f.y * (float)(hi ? ((c1 >> 4) | ((b1 >> 6) << 4)) : (b1 & 63u));
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            uint8_t q_byte = __ldg(&row_w[b].qs[c * 32 + lane_id]);
#else
            uint8_t q_byte = row_w[b].qs[c * 32 + lane_id];
#endif
            float w0 = d1 * (float)((q_byte & 0x0F) | (((qh_val >> (c * 2 + 0)) & 1) << 4)) - min1;
            float w1 = d2 * (float)((q_byte >> 4)   | (((qh_val >> (c * 2 + 1)) & 1) << 4)) - min2;
            int col0 = b * QK_K + c * 64 + lane_id;
            #pragma unroll
            for (int i = 0; i < 3; i++) {
                const float* xt = x_base + (size_t)i * k_cols + col0;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                acc[i] = fmaf(w0, __ldg(&xt[0]), fmaf(w1, __ldg(&xt[32]), acc[i]));
#else
                acc[i] = fmaf(w0, xt[0], fmaf(w1, xt[32], acc[i]));
#endif
            }
        }
        }
        #pragma unroll
        for (int i = 0; i < 3; i++) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)(t_base + i) * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
        return;
    }
    if (rem == 8) {
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int b = 0; b < nb; b++) {
            const uint32_t* w32 = (const uint32_t*)&row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            uint4 hdr = __ldg((const uint4*)w32);
            uint8_t qh_val = __ldg(&row_w[b].qh[lane_id]);
#else
            uint4 hdr = make_uint4(w32[0], w32[1], w32[2], w32[3]);
            uint8_t qh_val = row_w[b].qh[lane_id];
#endif
            __half2 dm_h; memcpy(&dm_h, &hdr.x, 4);
            float2 dm_f = __half22float2(dm_h);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                uint32_t hi = (uint32_t)(c >> 1);
                uint32_t sh = (uint32_t)((c & 1) * 16);
                uint32_t a0 = (hdr.y >> sh) & 0xFFu, a1 = (hdr.y >> (sh + 8u)) & 0xFFu;
                uint32_t b0 = (hdr.z >> sh) & 0xFFu, b1 = (hdr.z >> (sh + 8u)) & 0xFFu;
                uint32_t c0 = (hdr.w >> sh) & 0xFFu, c1 = (hdr.w >> (sh + 8u)) & 0xFFu;
                float d1 = dm_f.x * (float)(hi ? ((c0 & 0x0Fu) | ((a0 >> 6) << 4)) : (a0 & 63u));
                float min1 = dm_f.y * (float)(hi ? ((c0 >> 4) | ((b0 >> 6) << 4)) : (b0 & 63u));
                float d2 = dm_f.x * (float)(hi ? ((c1 & 0x0Fu) | ((a1 >> 6) << 4)) : (a1 & 63u));
                float min2 = dm_f.y * (float)(hi ? ((c1 >> 4) | ((b1 >> 6) << 4)) : (b1 & 63u));
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                uint8_t q_byte = __ldg(&row_w[b].qs[c * 32 + lane_id]);
#else
                uint8_t q_byte = row_w[b].qs[c * 32 + lane_id];
#endif
                float w0 = d1 * (float)((q_byte & 0x0F) | (((qh_val >> (c * 2 + 0)) & 1) << 4)) - min1;
                float w1 = d2 * (float)((q_byte >> 4)   | (((qh_val >> (c * 2 + 1)) & 1) << 4)) - min2;
                int col0 = b * QK_K + c * 64 + lane_id;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float* xt = x_base + (size_t)i * k_cols + col0;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                    acc[i] = fmaf(w0, __ldg(&xt[0]), fmaf(w1, __ldg(&xt[32]), acc[i]));
#else
                    acc[i] = fmaf(w0, xt[0], fmaf(w1, xt[32], acc[i]));
#endif
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)(t_base + i) * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
        return;
    }
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int b = 0; b < nb; b++) {
        const uint32_t* w32 = (const uint32_t*)&row_w[b];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        uint4 hdr = __ldg((const uint4*)w32);
        uint8_t qh_val = __ldg(&row_w[b].qh[lane_id]);
#else
        uint4 hdr = make_uint4(w32[0], w32[1], w32[2], w32[3]);
        uint8_t qh_val = row_w[b].qh[lane_id];
#endif
        __half2 dm_h; memcpy(&dm_h, &hdr.x, 4);
        float2 dm_f = __half22float2(dm_h);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            uint32_t hi = (uint32_t)(c >> 1);
            uint32_t sh = (uint32_t)((c & 1) * 16);
            uint32_t a0 = (hdr.y >> sh) & 0xFFu, a1 = (hdr.y >> (sh + 8u)) & 0xFFu;
            uint32_t b0 = (hdr.z >> sh) & 0xFFu, b1 = (hdr.z >> (sh + 8u)) & 0xFFu;
            uint32_t c0 = (hdr.w >> sh) & 0xFFu, c1 = (hdr.w >> (sh + 8u)) & 0xFFu;
            float d1 = dm_f.x * (float)(hi ? ((c0 & 0x0Fu) | ((a0 >> 6) << 4)) : (a0 & 63u));
            float min1 = dm_f.y * (float)(hi ? ((c0 >> 4) | ((b0 >> 6) << 4)) : (b0 & 63u));
            float d2 = dm_f.x * (float)(hi ? ((c1 & 0x0Fu) | ((a1 >> 6) << 4)) : (a1 & 63u));
            float min2 = dm_f.y * (float)(hi ? ((c1 >> 4) | ((b1 >> 6) << 4)) : (b1 & 63u));
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            uint8_t q_byte = __ldg(&row_w[b].qs[c * 32 + lane_id]);
#else
            uint8_t q_byte = row_w[b].qs[c * 32 + lane_id];
#endif
            float w0 = d1 * (float)((q_byte & 0x0F) | (((qh_val >> (c * 2 + 0)) & 1) << 4)) - min1;
            float w1 = d2 * (float)((q_byte >> 4)   | (((qh_val >> (c * 2 + 1)) & 1) << 4)) - min2;
            int col0 = b * QK_K + c * 64 + lane_id;
            for (int i = 0; i < rem; i++) {
                const float* xt = x_base + (size_t)i * k_cols + col0;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                acc[i] = fmaf(w0, __ldg(&xt[0]), fmaf(w1, __ldg(&xt[32]), acc[i]));
#else
                acc[i] = fmaf(w0, xt[0], fmaf(w1, xt[32], acc[i]));
#endif
            }
        }
    }
    for (int i = 0; i < rem; i++) {
        float sum = warp_reduce_sum(acc[i]);
        if (lane_id == 0) {
            size_t out_idx = (size_t)(t_base + i) * m_rows + row;
            if (bias != nullptr) sum += bias[row];
            if (residual != nullptr) residual[out_idx] += sum;
            if (Y != nullptr) Y[out_idx] = sum;
        }
    }
}

__global__ void gemm_q3_k_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const BlockQ3_K* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int t_base = blockIdx.y * 8;
    if (row >= m_rows || t_base >= batch_size) return;

    int nb = k_cols / QK_K;
    const BlockQ3_K* row_w = W + (size_t)row * nb;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = 0; b < nb; b++) {
        const BlockQ3_K* blk = &row_w[b];
        float d_all = __half2float(blk->d);
        uint8_t hm_byte = blk->hmask[lane_id];
        #pragma unroll
        for (int step = 0; step < 2; step++) {
            int n = step * 128;
            uint8_t q_byte = blk->qs[step * 32 + lane_id];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int shift = j * 2;
                uint8_t m = 1 << (step * 4 + j);
                int is_idx = step * 8 + j * 2 + ((lane_id < 16) ? 0 : 1);
                float dl = d_all * (float)get_scale_k3(is_idx, blk->scales);
                int q = (int)((q_byte >> shift) & 3) - (((hm_byte & m) != 0) ? 0 : 4);
                float w = dl * (float)q;
                int col = b * QK_K + n + j * 32 + lane_id;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int t = t_base + i;
                    if (t < batch_size) {
                        acc[i] += w * X[(size_t)t * k_cols + col];
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int t = t_base + i;
        if (t < batch_size) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)t * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_q2_k_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int t_base = blockIdx.y * 8;
    if (row >= m_rows || t_base >= batch_size) return;

    int nb = k_cols >> 8;
    const uint8_t* row_w = W + (size_t)row * nb * 84;
    int n_half = lane_id >> 4;
    int l = lane_id & 15;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int blk = 0; blk < nb; blk++) {
        const uint8_t* bo = row_w + (size_t)blk * 84;
        float d = load_f16_bytes(bo + 80);
        float dmin = load_f16_bytes(bo + 82);
        const uint8_t* qs = bo + 16 + n_half * 32;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int shift = j * 2;
            int is_idx = n_half * 8 + j * 2;
            uint8_t sb0 = bo[is_idx];
            uint8_t sb1 = bo[is_idx + 1];
            float dl0 = d * (float)(sb0 & 0x0F), ml0 = dmin * (float)(sb0 >> 4);
            float dl1 = d * (float)(sb1 & 0x0F), ml1 = dmin * (float)(sb1 >> 4);
            float w0 = dl0 * (float)((qs[l] >> shift) & 3) - ml0;
            float w1 = dl1 * (float)((qs[16 + l] >> shift) & 3) - ml1;
            int col0 = blk * 256 + n_half * 128 + j * 32 + l;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int t = t_base + i;
                if (t < batch_size) {
                    const float* xt = X + (size_t)t * k_cols + col0;
                    acc[i] += w0 * xt[0] + w1 * xt[16];
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int t = t_base + i;
        if (t < batch_size) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)t * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_f16_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int t_base = blockIdx.y * 8;
    if (row >= m_rows || t_base >= batch_size) return;

    const __half* row_w = (const __half*)W + (size_t)row * k_cols;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int col = lane_id; col < k_cols; col += WARP_SIZE) {
        float w_val = __half2float(row_w[col]);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int t = t_base + i;
            if (t < batch_size) {
                acc[i] += w_val * X[(size_t)t * k_cols + col];
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int t = t_base + i;
        if (t < batch_size) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)t * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_bf16_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int t_base = blockIdx.y * 8;
    if (row >= m_rows || t_base >= batch_size) return;

    const uint16_t* row_w = (const uint16_t*)W + (size_t)row * k_cols;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int col = lane_id; col < k_cols; col += WARP_SIZE) {
        uint32_t bits = ((uint32_t)row_w[col]) << 16;
        float w_val = __uint_as_float(bits);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int t = t_base + i;
            if (t < batch_size) {
                acc[i] += w_val * X[(size_t)t * k_cols + col];
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int t = t_base + i;
        if (t < batch_size) {
            float sum = warp_reduce_sum(acc[i]);
            if (lane_id == 0) {
                size_t out_idx = (size_t)t * m_rows + row;
                if (bias != nullptr) sum += bias[row];
                if (residual != nullptr) residual[out_idx] += sum;
                if (Y != nullptr) Y[out_idx] = sum;
            }
        }
    }
}

} // extern "C"

// Coalesced shared-xQ small-batch GgmlQ2_0 x Q8_64 SoA dp4a kernel
// Grid = ((n + 7) / 8, (rows + B_MAX - 1) / B_MAX, 1), Block = 256 (8 warps = 8 rows)
template<int B_MAX, bool EXACT_B>
__device__ __forceinline__ void gemm_ggml_q2_0_q8_small_impl(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float* __restrict__ xD,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE; // 0..7
    int lane_id = tid % WARP_SIZE; // 0..31
    int row = blockIdx.x * 8 + warp_id;
    int t_base = blockIdx.y * B_MAX;
    if (t_base >= batch_size) return;

    int bCnt = EXACT_B ? B_MAX : min(B_MAX, batch_size - t_base);
    __shared__ int4 sXQ[B_MAX][64];
    __shared__ float sXD[B_MAX][16];

    int nb = k_cols >> 6;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 18) : nullptr;

    float acc[B_MAX];
    #pragma unroll
    for (int i = 0; i < B_MAX; i++) acc[i] = 0.0f;

    int bOffLane = lane_id >> 1;
    int half = lane_id & 1;
    int sBase = (bOffLane << 2) + (half << 1);

    for (int blkBase = 0; blkBase < nb; blkBase += 16) {
        int blkCnt = min(16, nb - blkBase);
        for (int idx = tid; idx < B_MAX * 64; idx += 256) {
            int tok = idx >> 6;
            int v = idx & 63;
            int bOff = v >> 2;
            if ((EXACT_B || tok < bCnt) && bOff < blkCnt) {
                const int4* gx = (const int4*)(xQ + (size_t)(t_base + tok) * k_cols + (blkBase << 6));
                sXQ[tok][v] = gx[v];
            }
        }
        if (tid < B_MAX * 16) {
            int tok = tid >> 4;
            int bOff = tid & 15;
            if ((EXACT_B || tok < bCnt) && bOff < blkCnt) {
                sXD[tok][bOff] = xD[(size_t)(t_base + tok) * nb + blkBase + bOff];
            }
        }
        __syncthreads();

        if (row < m_rows && bOffLane < blkCnt) {
            const uint8_t* bo = row_w + (size_t)(blkBase + bOffLane) * 18;
            float dw = __half2float(*(const __half*)bo);
            const uint16_t* qp = (const uint16_t*)(bo + 2 + half * 8);
            uint32_t qw0 = (uint32_t)qp[0] | ((uint32_t)qp[1] << 16);
            uint32_t qw1 = (uint32_t)qp[2] | ((uint32_t)qp[3] << 16);

            int w4[8];
            w4[0] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw0 & 0xFFu));
            w4[1] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw0 >> 8) & 0xFFu));
            w4[2] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw0 >> 16) & 0xFFu));
            w4[3] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw0 >> 24));
            w4[4] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw1 & 0xFFu));
            w4[5] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw1 >> 8) & 0xFFu));
            w4[6] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw1 >> 16) & 0xFFu));
            w4[7] = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw1 >> 24));

            #pragma unroll
            for (int i = 0; i < B_MAX; i++) {
                if (EXACT_B || i < bCnt) {
                    int4 x0 = sXQ[i][sBase];
                    int4 x1 = sXQ[i][sBase + 1];
                    int isum = 0;
                    isum = glacier_dp4a(w4[0], x0.x, isum);
                    isum = glacier_dp4a(w4[1], x0.y, isum);
                    isum = glacier_dp4a(w4[2], x0.z, isum);
                    isum = glacier_dp4a(w4[3], x0.w, isum);
                    isum = glacier_dp4a(w4[4], x1.x, isum);
                    isum = glacier_dp4a(w4[5], x1.y, isum);
                    isum = glacier_dp4a(w4[6], x1.z, isum);
                    isum = glacier_dp4a(w4[7], x1.w, isum);
                    acc[i] = fmaf(dw * sXD[i][bOffLane], (float)isum, acc[i]);
                }
            }
        }
        __syncthreads();
    }

    if (row < m_rows) {
        #pragma unroll
        for (int i = 0; i < B_MAX; i++) {
            if (EXACT_B || i < bCnt) {
                float sum = warp_reduce_sum(acc[i]);
                if (lane_id == 0) {
                    size_t out_idx = (size_t)(t_base + i) * m_rows + row;
                    if (bias != nullptr) sum += bias[row];
                    if (residual != nullptr) residual[out_idx] += sum;
                    if (Y != nullptr) Y[out_idx] = sum;
                }
            }
        }
    }
}

extern "C" {

__global__ void gemm_ggml_q2_0_q8_b5(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float* __restrict__ xD,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
#if defined(__HIP_PLATFORM_AMD__)
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (warp_id >= m_rows || batch_size < 5) return;

    int nb = k_cols >> 6;
    const uint8_t* row_w = W + (size_t)warp_id * nb * 18;
    int half = lane_id & 1;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    size_t kStride = (size_t)k_cols;
    size_t nbStride = (size_t)nb;

    for (int blk = lane_id >> 1; blk < nb; blk += 16) {
        const uint8_t* bo = row_w + (size_t)blk * 18;
        float dw = __half2float(*(const __half*)bo);
        const uint16_t* qp = (const uint16_t*)(bo + 2 + half * 8);
        uint32_t qw0 = (uint32_t)qp[0] | ((uint32_t)qp[1] << 16);
        uint32_t qw1 = (uint32_t)qp[2] | ((uint32_t)qp[3] << 16);

        int w0 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw0 & 0xFFu));
        int w1 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw0 >> 8) & 0xFFu));
        int w2 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw0 >> 16) & 0xFFu));
        int w3 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw0 >> 24));
        int w4 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw1 & 0xFFu));
        int w5 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw1 >> 8) & 0xFFu));
        int w6 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw1 >> 16) & 0xFFu));
        int w7 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw1 >> 24));

        size_t xOff = (size_t)blk * 64 + half * 32;
        auto dot_tok = [&](int tok) -> int {
            const int4* xp = (const int4*)(xQ + (size_t)tok * kStride + xOff);
            int4 v0 = xp[0];
            int4 v1 = xp[1];
            int s = 0;
            s = glacier_dp4a(w0, v0.x, s);
            s = glacier_dp4a(w1, v0.y, s);
            s = glacier_dp4a(w2, v0.z, s);
            s = glacier_dp4a(w3, v0.w, s);
            s = glacier_dp4a(w4, v1.x, s);
            s = glacier_dp4a(w5, v1.y, s);
            s = glacier_dp4a(w6, v1.z, s);
            s = glacier_dp4a(w7, v1.w, s);
            return s;
        };

        a0 = fmaf(dw * xD[0 * nbStride + blk], (float)dot_tok(0), a0);
        a1 = fmaf(dw * xD[1 * nbStride + blk], (float)dot_tok(1), a1);
        a2 = fmaf(dw * xD[2 * nbStride + blk], (float)dot_tok(2), a2);
        a3 = fmaf(dw * xD[3 * nbStride + blk], (float)dot_tok(3), a3);
        a4 = fmaf(dw * xD[4 * nbStride + blk], (float)dot_tok(4), a4);
    }

    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    a3 = warp_reduce_sum(a3);
    a4 = warp_reduce_sum(a4);
    if (lane_id == 0) {
        float bVal = (bias != nullptr) ? bias[warp_id] : 0.0f;
        float vals[5] = { a0 + bVal, a1 + bVal, a2 + bVal, a3 + bVal, a4 + bVal };
        #pragma unroll
        for (int i = 0; i < 5; i++) {
            size_t oi = (size_t)i * m_rows + warp_id;
            if (residual != nullptr) residual[oi] += vals[i];
            if (Y != nullptr) Y[oi] = vals[i];
        }
    }
#else
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row0 = warp_id * 2;
    if (row0 >= m_rows || batch_size < 5) return;
    int row1 = row0 + 1;
    bool hasRow1 = (row1 < m_rows);

    int nb = k_cols >> 6;
    size_t rowBytes = (size_t)nb * 18;
    const uint8_t* row_w0 = W + (size_t)row0 * rowBytes;
    const uint8_t* row_w1 = hasRow1 ? (row_w0 + rowBytes) : nullptr;
    int half = lane_id & 1;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f, a04 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f;
    size_t kStride = (size_t)k_cols;
    size_t nbStride = (size_t)nb;

    for (int blk = lane_id >> 1; blk < nb; blk += 16) {
        const uint8_t* bo0 = row_w0 + (size_t)blk * 18;
        float dw0 = __half2float(*(const __half*)bo0);
        const uint16_t* qp0 = (const uint16_t*)(bo0 + 2 + half * 8);
        uint32_t qw00 = (uint32_t)qp0[0] | ((uint32_t)qp0[1] << 16);
        uint32_t qw01 = (uint32_t)qp0[2] | ((uint32_t)qp0[3] << 16);

        int w0 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw00 & 0xFFu));
        int w1 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw00 >> 8) & 0xFFu));
        int w2 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw00 >> 16) & 0xFFu));
        int w3 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw00 >> 24));
        int w4 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw01 & 0xFFu));
        int w5 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw01 >> 8) & 0xFFu));
        int w6 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw01 >> 16) & 0xFFu));
        int w7 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw01 >> 24));

        float dw1 = 0.0f;
        int u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0, u6 = 0, u7 = 0;
        if (hasRow1) {
            const uint8_t* bo1 = row_w1 + (size_t)blk * 18;
            dw1 = __half2float(*(const __half*)bo1);
            const uint16_t* qp1 = (const uint16_t*)(bo1 + 2 + half * 8);
            uint32_t qw10 = (uint32_t)qp1[0] | ((uint32_t)qp1[1] << 16);
            uint32_t qw11 = (uint32_t)qp1[2] | ((uint32_t)qp1[3] << 16);
            u0 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw10 & 0xFFu));
            u1 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw10 >> 8) & 0xFFu));
            u2 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw10 >> 16) & 0xFFu));
            u3 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw10 >> 24));
            u4 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw11 & 0xFFu));
            u5 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw11 >> 8) & 0xFFu));
            u6 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)((qw11 >> 16) & 0xFFu));
            u7 = (int)unpack_ggml_q2_0_byte_s8x4((uint8_t)(qw11 >> 24));
        }

        size_t xOff = (size_t)blk * 64 + half * 32;
        auto dot_vec = [&](int q0, int q1, int q2, int q3, int q4, int q5, int q6, int q7, int4 v0, int4 v1) -> int {
            int s = 0;
            s = glacier_dp4a(q0, v0.x, s);
            s = glacier_dp4a(q1, v0.y, s);
            s = glacier_dp4a(q2, v0.z, s);
            s = glacier_dp4a(q3, v0.w, s);
            s = glacier_dp4a(q4, v1.x, s);
            s = glacier_dp4a(q5, v1.y, s);
            s = glacier_dp4a(q6, v1.z, s);
            s = glacier_dp4a(q7, v1.w, s);
            return s;
        };

        auto step_tok = [&](int tok, float& acc0, float& acc1) {
            const int4* xp = (const int4*)(xQ + (size_t)tok * kStride + xOff);
            int4 v0 = xp[0];
            int4 v1 = xp[1];
            float xd = xD[(size_t)tok * nbStride + blk];
            int s0 = dot_vec(w0, w1, w2, w3, w4, w5, w6, w7, v0, v1);
            acc0 = fmaf(dw0 * xd, (float)s0, acc0);
            if (hasRow1) {
                int s1 = dot_vec(u0, u1, u2, u3, u4, u5, u6, u7, v0, v1);
                acc1 = fmaf(dw1 * xd, (float)s1, acc1);
            }
        };

        step_tok(0, a00, a10);
        step_tok(1, a01, a11);
        step_tok(2, a02, a12);
        step_tok(3, a03, a13);
        step_tok(4, a04, a14);
    }

    a00 = warp_reduce_sum(a00);
    a01 = warp_reduce_sum(a01);
    a02 = warp_reduce_sum(a02);
    a03 = warp_reduce_sum(a03);
    a04 = warp_reduce_sum(a04);
    if (lane_id == 0) {
        float bVal0 = (bias != nullptr) ? bias[row0] : 0.0f;
        float vals0[5] = { a00 + bVal0, a01 + bVal0, a02 + bVal0, a03 + bVal0, a04 + bVal0 };
        #pragma unroll
        for (int i = 0; i < 5; i++) {
            size_t oi = (size_t)i * m_rows + row0;
            if (residual != nullptr) residual[oi] += vals0[i];
            if (Y != nullptr) Y[oi] = vals0[i];
        }
    }

    if (hasRow1) {
        a10 = warp_reduce_sum(a10);
        a11 = warp_reduce_sum(a11);
        a12 = warp_reduce_sum(a12);
        a13 = warp_reduce_sum(a13);
        a14 = warp_reduce_sum(a14);
        if (lane_id == 0) {
            float bVal1 = (bias != nullptr) ? bias[row1] : 0.0f;
            float vals1[5] = { a10 + bVal1, a11 + bVal1, a12 + bVal1, a13 + bVal1, a14 + bVal1 };
            #pragma unroll
            for (int i = 0; i < 5; i++) {
                size_t oi = (size_t)i * m_rows + row1;
                if (residual != nullptr) residual[oi] += vals1[i];
                if (Y != nullptr) Y[oi] = vals1[i];
            }
        }
    }
#endif
}

__global__ void gemm_ggml_q2_0_q8_small(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float* __restrict__ xD,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    gemm_ggml_q2_0_q8_small_impl<8, false>(Y, xQ, xD, W, k_cols, m_rows, batch_size, bias, residual);
}

// Small-batch (1 <= batch_size <= 8) INT8 dp4a GEMM for Q4_0 weights against SOA Q8_64 activations (xQ, xD).
// Grid = ((m_rows + 7) / 8, 1, 1), Block = 256 (1 warp = 1 row).
__global__ void gemm_q4_0_q8_small(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float* __restrict__ xD,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (warp_id >= m_rows || batch_size <= 0 || batch_size > 8) return;

    int nb = k_cols >> 5;
    int nb64 = k_cols >> 6;
    const uint8_t* row_w = W + (size_t)warp_id * nb * 18;
    int half = lane_id & 1;
    int shift = half * 4;

    auto u4_to_s8x4 = [](uint32_t q, int s) -> int {
        uint32_t nib = (q >> s) & 0x0F0F0F0Fu;
        return (int)(((nib | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
    };

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;

    size_t kStride = (size_t)k_cols;
    size_t nb64Stride = (size_t)nb64;
    for (int blk = lane_id >> 1; blk < nb; blk += 16) {
        const uint8_t* bo = row_w + (size_t)blk * 18;
        float dw = __half2float(*(const __half*)bo);
        const uint16_t* qp = (const uint16_t*)(bo + 2);
        uint32_t q0 = (uint32_t)qp[0] | ((uint32_t)qp[1] << 16);
        uint32_t q1 = (uint32_t)qp[2] | ((uint32_t)qp[3] << 16);
        uint32_t q2 = (uint32_t)qp[4] | ((uint32_t)qp[5] << 16);
        uint32_t q3 = (uint32_t)qp[6] | ((uint32_t)qp[7] << 16);
        int w0 = u4_to_s8x4(q0, shift);
        int w1 = u4_to_s8x4(q1, shift);
        int w2 = u4_to_s8x4(q2, shift);
        int w3 = u4_to_s8x4(q3, shift);

        size_t xOff = (size_t)blk * 32 + half * 16;
        int blk64 = blk >> 1;
        for (int tok = 0; tok < batch_size; tok++) {
            int4 xv = *(const int4*)(xQ + (size_t)tok * kStride + xOff);
            int isum = 0;
            isum = glacier_dp4a(w0, xv.x, isum);
            isum = glacier_dp4a(w1, xv.y, isum);
            isum = glacier_dp4a(w2, xv.z, isum);
            isum = glacier_dp4a(w3, xv.w, isum);
            acc[tok] = fmaf(dw * xD[(size_t)tok * nb64Stride + blk64], (float)isum, acc[tok]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        if (i < batch_size) acc[i] = warp_reduce_sum(acc[i]);
    }
    if (lane_id == 0) {
        float bVal = (bias != nullptr) ? bias[warp_id] : 0.0f;
        for (int i = 0; i < batch_size; i++) {
            float val = acc[i] + bVal;
            size_t oi = (size_t)i * m_rows + warp_id;
            if (residual != nullptr) residual[oi] += val;
            if (Y != nullptr) Y[oi] = val;
        }
    }
}

// =========================================================================
// Batched GEMM MXFP4 (4 warps/block x up to 8 tokens/tile, OpenAI gpt-oss)
// Grid = ((m_rows + 3) / 4, (batch_size + 7) / 8, 1), Block = 128
// =========================================================================
__global__ void __launch_bounds__(128) gemm_mxfp4_batch(
    float* __restrict__ Y,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    static constexpr float kvalues_mxfp4[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int row = blockIdx.x * 4 + warp_id;
    int tile = blockIdx.y;
    if (row >= m_rows) return;
    int t_base = tile * 8;
    int rem = batch_size - t_base;
    if (rem <= 0) return;
    if (rem > 8) rem = 8;

    int nb = k_cols >> 5;
    const uint8_t* row_w = W + (size_t)row * nb * 17;
    const float* x_base = X + (size_t)t_base * k_cols;
    int blk_lane = lane_id & 3;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int blk = lane_id >> 2; blk < nb; blk += 8) {
        const uint8_t* bo = row_w + (size_t)blk * 17;
        uint32_t e = bo[0];
        uint32_t fbits = (e == 0u) ? 0x00400000u : (e << 23);
        float d = __uint_as_float(fbits);
        const uint8_t* qs = bo + 1 + blk_lane * 4;
        uint8_t q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
        float wlo0 = d * kvalues_mxfp4[q0 & 0xF], whi0 = d * kvalues_mxfp4[q0 >> 4];
        float wlo1 = d * kvalues_mxfp4[q1 & 0xF], whi1 = d * kvalues_mxfp4[q1 >> 4];
        float wlo2 = d * kvalues_mxfp4[q2 & 0xF], whi2 = d * kvalues_mxfp4[q2 >> 4];
        float wlo3 = d * kvalues_mxfp4[q3 & 0xF], whi3 = d * kvalues_mxfp4[q3 >> 4];

        size_t x_off = (size_t)blk * 32 + blk_lane * 4;
        if (rem == 8) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const float* xb = x_base + (size_t)i * k_cols + x_off;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                float4 xlo = __ldg((const float4*)xb);
                float4 xhi = __ldg((const float4*)(xb + 16));
#else
                float4 xlo = *((const float4*)xb);
                float4 xhi = *((const float4*)(xb + 16));
#endif
                acc[i] = fmaf(wlo0, xlo.x, fmaf(whi0, xhi.x, fmaf(wlo1, xlo.y, fmaf(whi1, xhi.y,
                         fmaf(wlo2, xlo.z, fmaf(whi2, xhi.z, fmaf(wlo3, xlo.w, fmaf(whi3, xhi.w, acc[i]))))))));
            }
        } else {
            for (int i = 0; i < rem; i++) {
                const float* xb = x_base + (size_t)i * k_cols + x_off;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
                float4 xlo = __ldg((const float4*)xb);
                float4 xhi = __ldg((const float4*)(xb + 16));
#else
                float4 xlo = *((const float4*)xb);
                float4 xhi = *((const float4*)(xb + 16));
#endif
                acc[i] = fmaf(wlo0, xlo.x, fmaf(whi0, xhi.x, fmaf(wlo1, xlo.y, fmaf(whi1, xhi.y,
                         fmaf(wlo2, xlo.z, fmaf(whi2, xhi.z, fmaf(wlo3, xlo.w, fmaf(whi3, xhi.w, acc[i]))))))));
            }
        }
    }

    for (int i = 0; i < rem; i++) {
        float sum = warp_reduce_sum(acc[i]);
        if (lane_id == 0) {
            size_t oi = (size_t)(t_base + i) * m_rows + row;
            if (bias != nullptr) sum += bias[row];
            if (residual != nullptr) residual[oi] += sum;
            if (Y != nullptr) Y[oi] = sum;
        }
    }
}

} // extern "C"
