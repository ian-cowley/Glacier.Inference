// Glacier.Inference High-Performance FP16 Dequant + Pipelined Async Tensor Core GEMM
// Eliminates per-32-elem K-loop integer scale/I2F dequant overhead on large prefill batches (>= 64 tokens).
//   - NVIDIA sm_80+: cp.async double-buffered 128x128x32 SMEM + ldmatrix + mma.sync.m16n8k16.f32.f16.f16.f32
//   - Also provides vectorized F32->F16 activation and Q4_K/Q5_K/Q6_K/Q8_0->F16 weight scratch kernels.
#pragma once

#include "common.cuh"
#include "gemv_q8.cuh"
#include "gemm_mma.cuh"

extern "C" {

__device__ __forceinline__ uint32_t f16a_pack2(float a, float b) {
    float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    __half2 h2 = __float22half2_rn(make_float2(ca, cb));
    uint32_t packed;
    memcpy(&packed, &h2, sizeof(uint32_t));
    return packed;
}

// =========================================================================
// 1. Batched FP32 -> FP16 Activation Converter
//    Grid = ((total_elems / 4 + 255) / 256, 1, 1), Block = 256 (or scalar tail)
// =========================================================================
__global__ void f32_to_f16_batch(
    const float* __restrict__ X,
    __half* __restrict__ dst,
    int total_elems
) {
    int idx4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int base = idx4 * 4;
    if (base + 3 < total_elems && (((uintptr_t)X | (uintptr_t)dst) & 7u) == 0u) {
        float4 v = ((const float4*)X)[idx4];
        uint2 out = make_uint2(f16a_pack2(v.x, v.y), f16a_pack2(v.z, v.w));
        ((uint2*)dst)[idx4] = out;
        return;
    }
    for (int i = 0; i < 4; i++) {
        int pos = base + i;
        if (pos < total_elems) {
            float c = fminf(fmaxf(X[pos], -65504.0f), 65504.0f);
            dst[pos] = __float2half(c);
        }
    }
}

// =========================================================================
// 2. Quantized Weight -> FP16 Scratch Dequantizers
//    k_cols must be a multiple of 256 for K-quants, 32 for Q8_0.
// =========================================================================

// Grid = ((m_rows * (k_cols / 256) + 3) / 4, 1, 1), Block = 128 (4 warps, 1 warp/block)
__global__ void __launch_bounds__(128) dequant_q4_k_to_f16(
    const BlockQ4_K* __restrict__ W,
    __half* __restrict__ dst,
    int k_cols,
    int m_rows
) {
    int blk_global = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int nb = k_cols / QK_K;
    int total_blocks = m_rows * nb;
    if (blk_global >= total_blocks) return;

    int lane_id = (int)threadIdx.x & 31;
    int row = blk_global / nb;
    int b = blk_global - row * nb;
    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;

    const BlockQ4_K* blk = &W[blk_global];
    const uint32_t* w32 = (const uint32_t*)blk;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint4 hdr = __ldg((const uint4*)w32);
    uint32_t dm_u = hdr.x;
    uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    uint32_t q = __ldg(&w32[4 + lane_id]);
#else
    uint32_t dm_u = w32[0];
    uint32_t s0 = w32[1], s1 = w32[2], s2 = w32[3];
    uint32_t q = w32[4 + lane_id];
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

    float v0 = fmaf(d1, (float)(q & 0x0Fu), -min1);
    float v1 = fmaf(d1, (float)((q >> 8) & 0x0Fu), -min1);
    float v2 = fmaf(d1, (float)((q >> 16) & 0x0Fu), -min1);
    float v3 = fmaf(d1, (float)((q >> 24) & 0x0Fu), -min1);

    float u0 = fmaf(d2, (float)((q >> 4) & 0x0Fu), -min2);
    float u1 = fmaf(d2, (float)((q >> 12) & 0x0Fu), -min2);
    float u2 = fmaf(d2, (float)((q >> 20) & 0x0Fu), -min2);
    float u3 = fmaf(d2, (float)((q >> 28) & 0x0Fu), -min2);

    size_t row_base = (size_t)row * k_cols + (size_t)b * QK_K + (size_t)chunk * 64 + (size_t)chunk_lane * 4;
    *((uint2*)(dst + row_base)) = make_uint2(f16a_pack2(v0, v1), f16a_pack2(v2, v3));
    *((uint2*)(dst + row_base + 32)) = make_uint2(f16a_pack2(u0, u1), f16a_pack2(u2, u3));
}

// Grid = ((m_rows * (k_cols / 256) + 3) / 4, 1, 1), Block = 128 (4 warps, 1 warp/block)
__global__ void __launch_bounds__(128) dequant_q5_k_to_f16(
    const BlockQ5_K* __restrict__ W,
    __half* __restrict__ dst,
    int k_cols,
    int m_rows
) {
    int blk_global = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int nb = k_cols / QK_K;
    int total_blocks = m_rows * nb;
    if (blk_global >= total_blocks) return;

    int lane_id = (int)threadIdx.x & 31;
    int row = blk_global / nb;
    int b = blk_global - row * nb;
    int chunk = lane_id >> 3;
    int chunk_lane = lane_id & 7;
    int l4 = chunk_lane * 4;

    const BlockQ5_K* blk = &W[blk_global];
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

    uint32_t q_lo = (q & 0x0F0F0F0Fu) | (((qh >> (chunk * 2)) & 0x01010101u) << 4);
    uint32_t q_hi = ((q >> 4) & 0x0F0F0F0Fu) | (((qh >> (chunk * 2 + 1)) & 0x01010101u) << 4);

    float v0 = fmaf(d1, (float)(q_lo & 0xFFu), -min1);
    float v1 = fmaf(d1, (float)((q_lo >> 8) & 0xFFu), -min1);
    float v2 = fmaf(d1, (float)((q_lo >> 16) & 0xFFu), -min1);
    float v3 = fmaf(d1, (float)((q_lo >> 24) & 0xFFu), -min1);

    float u0 = fmaf(d2, (float)(q_hi & 0xFFu), -min2);
    float u1 = fmaf(d2, (float)((q_hi >> 8) & 0xFFu), -min2);
    float u2 = fmaf(d2, (float)((q_hi >> 16) & 0xFFu), -min2);
    float u3 = fmaf(d2, (float)((q_hi >> 24) & 0xFFu), -min2);

    size_t row_base = (size_t)row * k_cols + (size_t)b * QK_K + (size_t)chunk * 64 + l4;
    *((uint2*)(dst + row_base)) = make_uint2(f16a_pack2(v0, v1), f16a_pack2(v2, v3));
    *((uint2*)(dst + row_base + 32)) = make_uint2(f16a_pack2(u0, u1), f16a_pack2(u2, u3));
}

// Grid = ((m_rows * (k_cols / 256) + 3) / 4, 1, 1), Block = 128 (4 warps, 1 warp/block)
__global__ void __launch_bounds__(128) dequant_q6_k_to_f16(
    const BlockQ6_K* __restrict__ W,
    __half* __restrict__ dst,
    int k_cols,
    int m_rows
) {
    int blk_global = (int)(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int nb = k_cols / QK_K;
    int total_blocks = m_rows * nb;
    if (blk_global >= total_blocks) return;

    int lane_id = (int)threadIdx.x & 31;
    int row = blk_global / nb;
    int b = blk_global - row * nb;

    int q_group = lane_id >> 3; // 0..3
    int step = q_group >> 1;    // 0..1
    int sub = q_group & 1;      // 0..1
    int l4 = (lane_id & 7) * 4; // 0,4..28
    int is_16 = (l4 >= 16) ? 1 : 0;

    const BlockQ6_K* blk = &W[blk_global];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    float d = __half2float(__ldg(&blk->d));
    const int8_t* sc = blk->scales + step * 8;
    float d_lo = d * (float)__ldg(&sc[sub * 2 + is_16]);
    float d_hi = d * (float)__ldg(&sc[(sub + 2) * 2 + is_16]);
#else
    float d = __half2float(blk->d);
    const int8_t* sc = blk->scales + step * 8;
    float d_lo = d * (float)sc[sub * 2 + is_16];
    float d_hi = d * (float)sc[(sub + 2) * 2 + is_16];
#endif

    uint32_t ql4 = load_u32_unaligned_2b(blk->ql + step * 64 + sub * 32 + l4);
    uint32_t qh4 = load_u32_unaligned_2b(blk->qh + step * 32 + l4);

    uint32_t q_lo_u = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> (sub * 2)) & 0x03030303u) << 4);
    uint32_t q_hi_u = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> (4 + sub * 2)) & 0x03030303u) << 4);

    float v0 = d_lo * (float)((int)(q_lo_u & 0xFFu) - 32);
    float v1 = d_lo * (float)((int)((q_lo_u >> 8) & 0xFFu) - 32);
    float v2 = d_lo * (float)((int)((q_lo_u >> 16) & 0xFFu) - 32);
    float v3 = d_lo * (float)((int)((q_lo_u >> 24) & 0xFFu) - 32);

    float u0 = d_hi * (float)((int)(q_hi_u & 0xFFu) - 32);
    float u1 = d_hi * (float)((int)((q_hi_u >> 8) & 0xFFu) - 32);
    float u2 = d_hi * (float)((int)((q_hi_u >> 16) & 0xFFu) - 32);
    float u3 = d_hi * (float)((int)((q_hi_u >> 24) & 0xFFu) - 32);

    size_t blk_base = (size_t)row * k_cols + (size_t)b * QK_K + (size_t)step * 128;
    size_t el_lo = blk_base + (size_t)sub * 32 + l4;
    size_t el_hi = blk_base + (size_t)(sub + 2) * 32 + l4;
    *((uint2*)(dst + el_lo)) = make_uint2(f16a_pack2(v0, v1), f16a_pack2(v2, v3));
    *((uint2*)(dst + el_hi)) = make_uint2(f16a_pack2(u0, u1), f16a_pack2(u2, u3));
}

// Grid = ((m_rows * (k_cols / 32) + 15) / 16, 1, 1), Block = 128 (8 threads/block -> 16 blocks/CTA)
__global__ void __launch_bounds__(128) dequant_q8_0_to_f16(
    const BlockQ8_0* __restrict__ W,
    __half* __restrict__ dst,
    int k_cols,
    int m_rows
) {
    int blk_global = (int)(blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    int nb = k_cols / QK8_0;
    int total_blocks = m_rows * nb;
    if (blk_global >= total_blocks) return;

    int lane8 = (int)threadIdx.x & 7;
    int row = blk_global / nb;
    int b = blk_global - row * nb;

    const BlockQ8_0* blk = &W[blk_global];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    float d = __half2float(__ldg(&blk->d));
#else
    float d = __half2float(blk->d);
#endif
    uint32_t q4 = load_u32_unaligned_2b((const uint8_t*)(blk->qs + lane8 * 4));
    float v0 = d * (float)(int8_t)(q4 & 0xFFu);
    float v1 = d * (float)(int8_t)((q4 >> 8) & 0xFFu);
    float v2 = d * (float)(int8_t)((q4 >> 16) & 0xFFu);
    float v3 = d * (float)(int8_t)((q4 >> 24) & 0xFFu);

    size_t out_off = (size_t)row * k_cols + (size_t)b * QK8_0 + (size_t)lane8 * 4;
    *((uint2*)(dst + out_off)) = make_uint2(f16a_pack2(v0, v1), f16a_pack2(v2, v3));
}

// =========================================================================
// 3. Pipelined Async Tensor Core FP16 -> FP32 GEMM (128x128x32 tile, 8 warps)
//    Grid = ((m_rows + 127) / 128, (batch_size + 127) / 128, 1), Block = 256
//    Computes Y[tok, row] = sum_k X[tok, k] * W[row, k] (+ bias / residual)
// =========================================================================
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void f16a_cp_async_tile_128x32(
    __half (*smem)[40],
    const __half* __restrict__ gmem,
    int base_idx,
    int max_idx,
    int k_offset,
    int k_cols,
    int tid
) {
    // 256 threads x 2 iterations = 512 x 16B chunks = 128 rows x 32 halves (8 halves per chunk)
    #pragma unroll
    for (int s = 0; s < 2; s++) {
        int chunk = tid + s * 256;
        int r = chunk >> 2;         // 0..127
        int c8 = (chunk & 3) << 3;  // 0, 8, 16, 24
        int g_r = base_idx + r;
        bool valid = (g_r < max_idx);
        const __half* src = valid ? (gmem + (size_t)g_r * k_cols + k_offset + c8) : gmem;
        int src_bytes = valid ? 16 : 0;
        uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(&smem[r][c8]);
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
            :
            : "r"(smem_addr), "l"(src), "r"(src_bytes)
        );
    }
}

__global__ void __launch_bounds__(256, 2) gemm_f16_mma_async(
    float* __restrict__ Y,
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    // L2-friendly CTA swizzling (group width 8 along blockIdx.x)
    const int GROUP_M = 8;
    int pid_m = (int)blockIdx.x;
    int pid_n = (int)blockIdx.y;
    int num_pid_m = (int)gridDim.x;
    int num_pid_n = (int)gridDim.y;
    int linear_id = pid_n * num_pid_m + pid_m;
    int num_pid_in_group = GROUP_M * num_pid_n;
    int group_id = linear_id / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    int swz_m = first_pid_m + (linear_id % group_size_m);
    int swz_n = (linear_id % num_pid_in_group) / group_size_m;

    int row_base = swz_m * 128;
    int t_base = swz_n * 128;
    if (row_base >= m_rows || t_base >= batch_size) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wM = warp_id & 1;   // 0..1 -> 64 tokens (4 x m16)
    int wN = warp_id >> 1;  // 0..3 -> 32 rows   (4 x n8)

    __shared__ __align__(16) __half sX[2][128][40];
    __shared__ __align__(16) __half sW[2][128][40];

    float acc[4][4][4];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        for (int n = 0; n < 4; n++)
            for (int r = 0; r < 4; r++)
                acc[m][n][r] = 0.0f;

    int curStage = 0;
    f16a_cp_async_tile_128x32(sX[0], X, t_base, batch_size, 0, k_cols, tid);
    f16a_cp_async_tile_128x32(sW[0], W, row_base, m_rows, 0, k_cols, tid);
    asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int k = 0; k < k_cols; k += 32) {
        int nextStage = curStage ^ 1;
        bool hasNext = (k + 32 < k_cols);
        if (hasNext) {
            f16a_cp_async_tile_128x32(sX[nextStage], X, t_base, batch_size, k + 32, k_cols, tid);
            f16a_cp_async_tile_128x32(sW[nextStage], W, row_base, m_rows, k + 32, k_cols, tid);
            asm volatile("cp.async.commit_group;\n");
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; k_sub++) {
            uint32_t a[4][4];
            uint32_t b[4][2];

            #pragma unroll
            for (int m = 0; m < 4; m++) {
                uint32_t addrA = (uint32_t)__cvta_generic_to_shared(
                    &sX[curStage][wM * 64 + m * 16 + (lane_id & 15)][k_sub * 16 + ((lane_id >> 4) * 8)]);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a[m][0]), "=r"(a[m][1]), "=r"(a[m][2]), "=r"(a[m][3])
                    : "r"(addrA)
                );
            }

            #pragma unroll
            for (int np = 0; np < 2; np++) {
                uint32_t addrB = (uint32_t)__cvta_generic_to_shared(
                    &sW[curStage][wN * 32 + np * 16 + (lane_id & 7) + ((lane_id >> 4) * 8)][k_sub * 16 + (((lane_id >> 3) & 1) * 8)]);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b[np * 2][0]), "=r"(b[np * 2][1]), "=r"(b[np * 2 + 1][0]), "=r"(b[np * 2 + 1][1])
                    : "r"(addrB)
                );
            }

            #pragma unroll
            for (int m = 0; m < 4; m++) {
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(acc[m][n][0]), "=f"(acc[m][n][1]), "=f"(acc[m][n][2]), "=f"(acc[m][n][3])
                        : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                          "r"(b[n][0]), "r"(b[n][1]),
                          "f"(acc[m][n][0]), "f"(acc[m][n][1]), "f"(acc[m][n][2]), "f"(acc[m][n][3])
                    );
                }
            }
        }

        if (hasNext) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            curStage = nextStage;
        }
    }

    int groupID = lane_id >> 2;
    int tInG = lane_id & 3;
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        int tok0 = t_base + wM * 64 + m * 16 + groupID;
        int tok1 = tok0 + 8;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            int r0 = row_base + wN * 32 + n * 8 + tInG * 2;
            int r1 = r0 + 1;
            float b0 = (bias != nullptr && r0 < m_rows) ? bias[r0] : 0.0f;
            float b1 = (bias != nullptr && r1 < m_rows) ? bias[r1] : 0.0f;

            if (tok0 < batch_size && r0 < m_rows) {
                float v = acc[m][n][0] + b0;
                size_t idx = (size_t)tok0 * m_rows + r0;
                if (residual != nullptr) residual[idx] += v;
                if (Y != nullptr) Y[idx] = v;
            }
            if (tok0 < batch_size && r1 < m_rows) {
                float v = acc[m][n][1] + b1;
                size_t idx = (size_t)tok0 * m_rows + r1;
                if (residual != nullptr) residual[idx] += v;
                if (Y != nullptr) Y[idx] = v;
            }
            if (tok1 < batch_size && r0 < m_rows) {
                float v = acc[m][n][2] + b0;
                size_t idx = (size_t)tok1 * m_rows + r0;
                if (residual != nullptr) residual[idx] += v;
                if (Y != nullptr) Y[idx] = v;
            }
            if (tok1 < batch_size && r1 < m_rows) {
                float v = acc[m][n][3] + b1;
                size_t idx = (size_t)tok1 * m_rows + r1;
                if (residual != nullptr) residual[idx] += v;
                if (Y != nullptr) Y[idx] = v;
            }
        }
    }
}

#else

// Pre-sm_80 / PTX-JIT / AMD HIP fallback matching identical (128x128 tile, Block=256) geometry.
__global__ void gemm_f16_mma_async(
    float* __restrict__ Y,
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base = (int)blockIdx.x * 128;
    int t_base = (int)blockIdx.y * 128;
    int tid = (int)threadIdx.x;
    int wM = (tid >> 5) & 1;
    int wN = (tid >> 5) >> 1;
    int lane = tid & 31;
    int lM = lane >> 2;
    int lN = lane & 3;

    for (int dm = 0; dm < 8; dm++) {
        int tok = t_base + wM * 64 + dm * 8 + lM;
        if (tok >= batch_size) continue;
        for (int dn = 0; dn < 8; dn++) {
            int row = row_base + wN * 32 + dn * 4 + lN;
            if (row >= m_rows) continue;
            float sum = 0.0f;
            const __half* xp = X + (size_t)tok * k_cols;
            const __half* wp = W + (size_t)row * k_cols;
            for (int k = 0; k < k_cols; k++) {
                sum = fmaf(__half2float(xp[k]), __half2float(wp[k]), sum);
            }
            if (bias != nullptr) sum += bias[row];
            size_t idx = (size_t)tok * m_rows + row;
            if (residual != nullptr) residual[idx] += sum;
            if (Y != nullptr) Y[idx] = sum;
        }
    }
}

#endif

// =========================================================================
// 4. Fused In-SMEM Dequant + Pure FP16 Tensor Core GEMMs (128x64x32 tile, 8 warps)
//    Zero FP16 weight VRAM traffic + zero per-K32 FP32 scaling inside MMA loop!
//    Grid = ((m_rows + 127) / 128, (batch_size + 63) / 64, 1), Block = 256
// =========================================================================
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t f16f_load_u32_2b(const uint8_t* p) {
    const uint16_t* h = (const uint16_t*)p;
    return (uint32_t)__ldg(&h[0]) | ((uint32_t)__ldg(&h[1]) << 16);
}

__device__ __forceinline__ void f16f_swizzle_tile(int& row_base, int& t_base) {
    const int GROUP_M = 8;
    int pid_m = (int)blockIdx.x;
    int pid_n = (int)blockIdx.y;
    int num_pid_m = (int)gridDim.x;
    int num_pid_n = (int)gridDim.y;
    int linear_id = pid_n * num_pid_m + pid_m;
    int num_pid_in_group = GROUP_M * num_pid_n;
    int group_id = linear_id / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    int swz_m = first_pid_m + (linear_id % group_size_m);
    int swz_n = (linear_id % num_pid_in_group) / group_size_m;
    row_base = swz_m * 128;
    t_base = swz_n * 64;
}

__device__ __forceinline__ void f16f_load_x_64x32(
    __half (*sX)[40],
    const __half* __restrict__ X,
    int t_base,
    int kOff,
    int k_cols,
    int batch_size,
    int tid
) {
    int tokLoad = tid >> 2;     // 0..63
    int c8 = (tid & 3) << 3;    // 0, 8, 16, 24
    uint4 xv = (t_base + tokLoad < batch_size)
        ? __ldg((const uint4*)(X + (size_t)(t_base + tokLoad) * k_cols + kOff + c8))
        : make_uint4(0u, 0u, 0u, 0u);
    *((uint4*)&sX[tokLoad][c8]) = xv;
}

#define F16F_DECLARE_ACCUMS() \
    float acc[2][4][4]; \
    _Pragma("unroll") \
    for (int m = 0; m < 2; m++) \
        for (int n = 0; n < 4; n++) \
            for (int r = 0; r < 4; r++) \
                acc[m][n][r] = 0.0f

#define F16F_STEP_128x64x32(BUF) \
    do { \
        _Pragma("unroll") \
        for (int k_sub = 0; k_sub < 2; k_sub++) { \
            uint32_t a[2][4]; \
            uint32_t b[4][2]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                uint32_t addrA = (uint32_t)__cvta_generic_to_shared( \
                    &sX[(BUF)][wM * 32 + m * 16 + (lane_id & 15)][k_sub * 16 + ((lane_id >> 4) * 8)]); \
                asm volatile( \
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" \
                    : "=r"(a[m][0]), "=r"(a[m][1]), "=r"(a[m][2]), "=r"(a[m][3]) \
                    : "r"(addrA)); \
            } \
            _Pragma("unroll") \
            for (int np = 0; np < 2; np++) { \
                uint32_t addrB = (uint32_t)__cvta_generic_to_shared( \
                    &sW[(BUF)][wN * 32 + np * 16 + (lane_id & 7) + ((lane_id >> 4) * 8)][k_sub * 16 + (((lane_id >> 3) & 1) * 8)]); \
                asm volatile( \
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" \
                    : "=r"(b[np * 2][0]), "=r"(b[np * 2][1]), "=r"(b[np * 2 + 1][0]), "=r"(b[np * 2 + 1][1]) \
                    : "r"(addrB)); \
            } \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                _Pragma("unroll") \
                for (int n = 0; n < 4; n++) { \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " \
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" \
                        : "=f"(acc[m][n][0]), "=f"(acc[m][n][1]), "=f"(acc[m][n][2]), "=f"(acc[m][n][3]) \
                        : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), \
                          "r"(b[n][0]), "r"(b[n][1]), \
                          "f"(acc[m][n][0]), "f"(acc[m][n][1]), "f"(acc[m][n][2]), "f"(acc[m][n][3])); \
                } \
            } \
        } \
    } while (0)

#define F16F_EPILOGUE() \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        _Pragma("unroll") \
        for (int m = 0; m < 2; m++) { \
            int tok0 = t_base + wM * 32 + m * 16 + groupID; \
            int tok1 = tok0 + 8; \
            _Pragma("unroll") \
            for (int n = 0; n < 4; n++) { \
                int r0 = row_base + wN * 32 + n * 8 + tInG * 2; \
                int r1 = r0 + 1; \
                float b0 = (bias != nullptr && r0 < m_rows) ? bias[r0] : 0.0f; \
                float b1 = (bias != nullptr && r1 < m_rows) ? bias[r1] : 0.0f; \
                if (tok0 < batch_size) { \
                    if (r0 < m_rows) { \
                        float val = acc[m][n][0] + b0; \
                        size_t oi = (size_t)tok0 * m_rows + r0; \
                        if (residual != nullptr) residual[oi] += val; \
                        if (Y != nullptr) Y[oi] = val; \
                    } \
                    if (r1 < m_rows) { \
                        float val = acc[m][n][1] + b1; \
                        size_t oi = (size_t)tok0 * m_rows + r1; \
                        if (residual != nullptr) residual[oi] += val; \
                        if (Y != nullptr) Y[oi] = val; \
                    } \
                } \
                if (tok1 < batch_size) { \
                    if (r0 < m_rows) { \
                        float val = acc[m][n][2] + b0; \
                        size_t oi = (size_t)tok1 * m_rows + r0; \
                        if (residual != nullptr) residual[oi] += val; \
                        if (Y != nullptr) Y[oi] = val; \
                    } \
                    if (r1 < m_rows) { \
                        float val = acc[m][n][3] + b1; \
                        size_t oi = (size_t)tok1 * m_rows + r1; \
                        if (residual != nullptr) residual[oi] += val; \
                        if (Y != nullptr) Y[oi] = val; \
                    } \
                } \
            } \
        } \
    } while (0)

__global__ void __launch_bounds__(256, 2) gemm_q4_k_f16_mma_fast(
    float* __restrict__ Y,
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    f16f_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wM = warp_id & 1;   // 0..1 -> 32 tokens
    int wN = warp_id >> 1;  // 0..3 -> 32 rows

    __shared__ __align__(16) __half sX[2][64][40];
    __shared__ __align__(16) __half sW[2][128][40];

    int grp = tid >> 3;     // 0..31
    int lane8 = tid & 7;    // 0..7
    int nb = k_cols >> 8;

    F16F_DECLARE_ACCUMS();

    auto loadSub4 = [&](int buf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int gIdx = rem >> 1;
        int hiIdx = rem & 1;
        f16f_load_x_64x32(sX[buf], X, t_base, subGlobal * 32, k_cols, batch_size, tid);

        int shift = hiIdx * 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            int rLoc = grp + rPass * 32;
            int row = row_base + rLoc;
            if (row < m_rows) {
                const uint32_t* w32 = (const uint32_t*)(W + ((size_t)row * nb + blkIdx) * 144);
                uint4 hdr = __ldg((const uint4*)w32);
                __half2 dm_h;
                memcpy(&dm_h, &hdr.x, sizeof(uint32_t));
                float2 dm_f = __half22float2(dm_h);
                float sc, mn;
                mma_scale_min_k4(rem, hdr.y, hdr.z, hdr.w, sc, mn);
                float d1 = dm_f.x * sc;
                float min1 = dm_f.y * mn;

                uint32_t qv = __ldg(&w32[4 + gIdx * 8 + lane8]);
                float v0 = fmaf(d1, (float)((qv >> (shift + 0)) & 0x0Fu), -min1);
                float v1 = fmaf(d1, (float)((qv >> (shift + 8)) & 0x0Fu), -min1);
                float v2 = fmaf(d1, (float)((qv >> (shift + 16)) & 0x0Fu), -min1);
                float v3 = fmaf(d1, (float)((qv >> (shift + 24)) & 0x0Fu), -min1);
                *((uint2*)&sW[buf][rLoc][lane8 * 4]) = make_uint2(f16a_pack2(v0, v1), f16a_pack2(v2, v3));
            } else {
                *((uint2*)&sW[buf][rLoc][lane8 * 4]) = make_uint2(0u, 0u);
            }
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        loadSub4(0, 0);
        __syncthreads();
        int cur = 0;
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) loadSub4(cur ^ 1, s + 1);
            F16F_STEP_128x64x32(cur);
            if (s + 1 < totalSub) {
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    F16F_EPILOGUE();
}

__global__ void __launch_bounds__(256, 2) gemm_q5_k_f16_mma_fast(
    float* __restrict__ Y,
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    f16f_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wM = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ __align__(16) __half sX[2][64][40];
    __shared__ __align__(16) __half sW[2][128][40];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 8;

    F16F_DECLARE_ACCUMS();

    auto loadSub5 = [&](int buf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int gIdx = rem >> 1;
        int hiIdx = rem & 1;
        f16f_load_x_64x32(sX[buf], X, t_base, subGlobal * 32, k_cols, batch_size, tid);

        int shift = hiIdx * 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            int rLoc = grp + rPass * 32;
            int row = row_base + rLoc;
            if (row < m_rows) {
                const uint32_t* w32 = (const uint32_t*)(W + ((size_t)row * nb + blkIdx) * 176);
                uint4 hdr = __ldg((const uint4*)w32);
                __half2 dm_h;
                memcpy(&dm_h, &hdr.x, sizeof(uint32_t));
                float2 dm_f = __half22float2(dm_h);
                float sc, mn;
                mma_scale_min_k4(rem, hdr.y, hdr.z, hdr.w, sc, mn);
                float d1 = dm_f.x * sc;
                float min1 = dm_f.y * mn;

                uint32_t qv = __ldg(&w32[12 + gIdx * 8 + lane8]);
                uint32_t qhv = __ldg(&w32[4 + lane8]);
                uint32_t q_u = ((qv >> shift) & 0x0F0F0F0Fu) | (((qhv >> rem) & 0x01010101u) << 4);
                float v0 = fmaf(d1, (float)(q_u & 0xFFu), -min1);
                float v1 = fmaf(d1, (float)((q_u >> 8) & 0xFFu), -min1);
                float v2 = fmaf(d1, (float)((q_u >> 16) & 0xFFu), -min1);
                float v3 = fmaf(d1, (float)((q_u >> 24) & 0xFFu), -min1);
                *((uint2*)&sW[buf][rLoc][lane8 * 4]) = make_uint2(f16a_pack2(v0, v1), f16a_pack2(v2, v3));
            } else {
                *((uint2*)&sW[buf][rLoc][lane8 * 4]) = make_uint2(0u, 0u);
            }
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        loadSub5(0, 0);
        __syncthreads();
        int cur = 0;
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) loadSub5(cur ^ 1, s + 1);
            F16F_STEP_128x64x32(cur);
            if (s + 1 < totalSub) {
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    F16F_EPILOGUE();
}

__global__ void __launch_bounds__(256, 2) gemm_q6_k_f16_mma_fast(
    float* __restrict__ Y,
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    f16f_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wM = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ __align__(16) __half sX[2][64][40];
    __shared__ __align__(16) __half sW[2][128][40];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int is16 = (lane8 >= 4) ? 1 : 0;
    int nb = k_cols >> 8;

    F16F_DECLARE_ACCUMS();

    auto loadSub6 = [&](int buf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int stepIdx = rem >> 2;
        int subIdx = rem & 3;
        f16f_load_x_64x32(sX[buf], X, t_base, subGlobal * 32, k_cols, batch_size, tid);

        int q_shift = (subIdx >= 2) ? 4 : 0;
        int h_shift = subIdx * 2;
        int ql_off = stepIdx * 64 + (subIdx & 1) * 32 + lane8 * 4;
        int qh_off = 128 + stepIdx * 32 + lane8 * 4;
        int sc_off = 192 + stepIdx * 8 + subIdx * 2 + is16;

        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            int rLoc = grp + rPass * 32;
            int row = row_base + rLoc;
            if (row < m_rows) {
                const uint8_t* bo = W + ((size_t)row * nb + blkIdx) * 210;
                uint16_t dRaw = __ldg((const uint16_t*)(bo + 208));
                __half dh;
                memcpy(&dh, &dRaw, sizeof(uint16_t));
                float dl = __half2float(dh) * (float)__ldg((const int8_t*)(bo + sc_off));

                uint32_t ql4 = f16f_load_u32_2b(bo + ql_off);
                uint32_t qh4 = f16f_load_u32_2b(bo + qh_off);
                uint32_t qu = ((ql4 >> q_shift) & 0x0F0F0F0Fu) | (((qh4 >> h_shift) & 0x03030303u) << 4);

                float v0 = dl * (float)((int)(qu & 0xFFu) - 32);
                float v1 = dl * (float)((int)((qu >> 8) & 0xFFu) - 32);
                float v2 = dl * (float)((int)((qu >> 16) & 0xFFu) - 32);
                float v3 = dl * (float)((int)((qu >> 24) & 0xFFu) - 32);
                *((uint2*)&sW[buf][rLoc][lane8 * 4]) = make_uint2(f16a_pack2(v0, v1), f16a_pack2(v2, v3));
            } else {
                *((uint2*)&sW[buf][rLoc][lane8 * 4]) = make_uint2(0u, 0u);
            }
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        loadSub6(0, 0);
        __syncthreads();
        int cur = 0;
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) loadSub6(cur ^ 1, s + 1);
            F16F_STEP_128x64x32(cur);
            if (s + 1 < totalSub) {
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    F16F_EPILOGUE();
}

__global__ void __launch_bounds__(256, 2) gemm_q8_0_f16_mma_fast(
    float* __restrict__ Y,
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    f16f_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wM = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ __align__(16) __half sX[2][64][40];
    __shared__ __align__(16) __half sW[2][128][40];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 5;

    F16F_DECLARE_ACCUMS();

    auto loadBlk8 = [&](int buf, int blkIdx) {
        f16f_load_x_64x32(sX[buf], X, t_base, blkIdx * 32, k_cols, batch_size, tid);
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            int rLoc = grp + rPass * 32;
            int row = row_base + rLoc;
            if (row < m_rows) {
                const uint8_t* bo = W + ((size_t)row * nb + blkIdx) * 34;
                uint16_t dRaw = __ldg((const uint16_t*)bo);
                __half dh;
                memcpy(&dh, &dRaw, sizeof(uint16_t));
                float dVal = __half2float(dh);
                uint32_t q4 = f16f_load_u32_2b(bo + 2 + lane8 * 4);
                float v0 = dVal * (float)(int8_t)(q4 & 0xFFu);
                float v1 = dVal * (float)(int8_t)((q4 >> 8) & 0xFFu);
                float v2 = dVal * (float)(int8_t)((q4 >> 16) & 0xFFu);
                float v3 = dVal * (float)(int8_t)((q4 >> 24) & 0xFFu);
                *((uint2*)&sW[buf][rLoc][lane8 * 4]) = make_uint2(f16a_pack2(v0, v1), f16a_pack2(v2, v3));
            } else {
                *((uint2*)&sW[buf][rLoc][lane8 * 4]) = make_uint2(0u, 0u);
            }
        }
    };

    if (nb > 0) {
        loadBlk8(0, 0);
        __syncthreads();
        int cur = 0;
        for (int blk = 0; blk < nb; blk++) {
            if (blk + 1 < nb) loadBlk8(cur ^ 1, blk + 1);
            F16F_STEP_128x64x32(cur);
            if (blk + 1 < nb) {
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    F16F_EPILOGUE();
}

#undef F16F_DECLARE_ACCUMS
#undef F16F_STEP_128x64x32
#undef F16F_EPILOGUE

#else

__global__ void gemm_q4_k_f16_mma_fast(
    float* __restrict__ Y, const __half* __restrict__ X, const uint8_t* __restrict__ W,
    int k_cols, int m_rows, int batch_size, const float* __restrict__ bias, float* __restrict__ residual
) { (void)Y; (void)X; (void)W; (void)k_cols; (void)m_rows; (void)batch_size; (void)bias; (void)residual; }

__global__ void gemm_q5_k_f16_mma_fast(
    float* __restrict__ Y, const __half* __restrict__ X, const uint8_t* __restrict__ W,
    int k_cols, int m_rows, int batch_size, const float* __restrict__ bias, float* __restrict__ residual
) { (void)Y; (void)X; (void)W; (void)k_cols; (void)m_rows; (void)batch_size; (void)bias; (void)residual; }

__global__ void gemm_q6_k_f16_mma_fast(
    float* __restrict__ Y, const __half* __restrict__ X, const uint8_t* __restrict__ W,
    int k_cols, int m_rows, int batch_size, const float* __restrict__ bias, float* __restrict__ residual
) { (void)Y; (void)X; (void)W; (void)k_cols; (void)m_rows; (void)batch_size; (void)bias; (void)residual; }

__global__ void gemm_q8_0_f16_mma_fast(
    float* __restrict__ Y, const __half* __restrict__ X, const uint8_t* __restrict__ W,
    int k_cols, int m_rows, int batch_size, const float* __restrict__ bias, float* __restrict__ residual
) { (void)Y; (void)X; (void)W; (void)k_cols; (void)m_rows; (void)batch_size; (void)bias; (void)residual; }

#endif

} // extern "C"
