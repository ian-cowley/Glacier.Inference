// Glacier.Inference High-Performance Fused Implicit-GEMM Conv3D (k=3x3x3, stride=1) & NHWC VAE Kernels
// Zero im2col buffer, zero scatter pass, fused bias + optional residual add (supports residual == Y).
//   - NVIDIA sm_80+ (Ampere / Ada / Hopper): cp.async double-buffered 128x128x32 + ldmatrix + mma.sync.m16n8k16.f32.f16
//   - NVIDIA sm_75 (Turing): nvcuda::wmma 16x16x16 FP16 -> FP32 Tensor Core tile
//   - AMD RDNA 3 / 3.5 (gfx1100, gfx1150) Wave32: __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
//   - Universal fallback (gfx1200, CDNA Wave64 gfx90a/gfx942, PTX compute_75): Wave-size-independent 8x8 register-tiled SMEM GEMM
#pragma once

#include "common.cuh"

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
#include <mma.h>
#endif

#ifdef __HIP_PLATFORM_AMD__
typedef _Float16 c3d_half_t;
typedef _Float16 c3d_half16_t __attribute__((ext_vector_type(16)));
typedef float c3d_float8_t __attribute__((ext_vector_type(8)));
#endif

__device__ __forceinline__ int c3d_reflect_idx(int idx, int size) {
    if (size <= 1) return 0;
    if (idx < 0) return (-idx < size - 1) ? -idx : (size - 1);
    if (idx >= size) {
        int r = 2 * (size - 1) - idx;
        return (r > 0) ? r : 0;
    }
    return idx;
}

__device__ __forceinline__ long long c3d_tap_src_pos(
    bool pos_valid,
    int ti,
    int yi,
    int xi,
    int kt,
    int ky,
    int kx,
    int T,
    int H,
    int W_dim,
    int hw,
    int causal,
    int reflect_pad
) {
    if (!pos_valid) return -1;
    int it;
    if (causal != 0) {
        it = ti + kt - 1;
        if (it < 0) it = 0;
        if (it >= T) it = T - 1;
    } else {
        it = ti + kt;
        if (it < 0) it = 0;
        if (it >= T) it = T - 1;
    }
    int iy = yi + ky;
    int ix = xi + kx;
    if (reflect_pad != 0) {
        iy = c3d_reflect_idx(iy, H);
        ix = c3d_reflect_idx(ix, W_dim);
    } else {
        if (iy < 0 || iy >= H || ix < 0 || ix >= W_dim) return -1;
    }
    return ((long long)it * hw) + ((long long)iy * W_dim) + ix;
}

__device__ __forceinline__ void c3d_swizzle_tile_128(int& oc_base, int& m_base) {
    const int GROUP_M = 8;
    int pid_m = (int)blockIdx.x;
    int pid_n = (int)blockIdx.y;
    int num_pid_m = (int)gridDim.x;
    int num_pid_n = (int)gridDim.y;
    int linear_id = pid_n * num_pid_m + pid_m;
    int num_pid_in_group = GROUP_M * num_pid_n;
    int group_id = linear_id / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = (num_pid_m - first_pid_m < GROUP_M) ? (num_pid_m - first_pid_m) : GROUP_M;
    int swz_m = first_pid_m + (linear_id % group_size_m);
    int swz_n = (linear_id % num_pid_in_group) / group_size_m;
    oc_base = swz_m * 128;
    m_base = swz_n * 128;
}

__device__ __forceinline__ __half c3d_f32_to_f16_clamped(float v) {
    float c = fminf(fmaxf(v, -65504.0f), 65504.0f);
    return __float2half(c);
}

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void c3d_cp_async_x_128x32(
    __half (*smem)[40],
    const __half* __restrict__ X,
    long long src_pos0,
    long long src_pos1,
    int k_base,
    int inC,
    int r0,
    int c8
) {
    bool k_valid = (k_base + c8 < inC);
    {
        bool valid = (src_pos0 >= 0) && k_valid;
        const __half* src = valid ? (X + (size_t)src_pos0 * inC + k_base + c8) : X;
        int src_bytes = valid ? 16 : 0;
        uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(&smem[r0][c8]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(src), "r"(src_bytes));
    }
    {
        bool valid = (src_pos1 >= 0) && k_valid;
        const __half* src = valid ? (X + (size_t)src_pos1 * inC + k_base + c8) : X;
        int src_bytes = valid ? 16 : 0;
        uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(&smem[r0 + 64][c8]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(src), "r"(src_bytes));
    }
}

__device__ __forceinline__ void c3d_cp_async_w_128x32(
    __half (*smem)[40],
    const __half* __restrict__ W_tap,
    const __half* __restrict__ W_base,
    int oc_base,
    int outC,
    int k_base,
    int inC,
    int r0,
    int c8
) {
    bool k_valid = (k_base + c8 < inC);
    {
        int oc = oc_base + r0;
        bool valid = (oc < outC) && k_valid;
        const __half* src = valid ? (W_tap + (size_t)oc * inC + k_base + c8) : W_base;
        int src_bytes = valid ? 16 : 0;
        uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(&smem[r0][c8]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(src), "r"(src_bytes));
    }
    {
        int oc = oc_base + r0 + 64;
        bool valid = (oc < outC) && k_valid;
        const __half* src = valid ? (W_tap + (size_t)oc * inC + k_base + c8) : W_base;
        int src_bytes = valid ? 16 : 0;
        uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(&smem[r0 + 64][c8]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(src), "r"(src_bytes));
    }
}

__device__ __forceinline__ void c3d_load_sync_128x32(
    __half (*sX)[40],
    __half (*sW)[40],
    const __half* __restrict__ X,
    const __half* __restrict__ W_tap,
    long long src_pos0,
    long long src_pos1,
    int oc_base,
    int outC,
    int k_base,
    int inC,
    int r0,
    int c8
) {
    __half z = __float2half(0.0f);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int k = k_base + c8 + i;
        bool kv = (k < inC);
        sX[r0][c8 + i]      = (src_pos0 >= 0 && kv) ? X[(size_t)src_pos0 * inC + k] : z;
        sX[r0 + 64][c8 + i] = (src_pos1 >= 0 && kv) ? X[(size_t)src_pos1 * inC + k] : z;
        int oc0 = oc_base + r0;
        int oc1 = oc_base + r0 + 64;
        sW[r0][c8 + i]      = (oc0 < outC && kv) ? W_tap[(size_t)oc0 * inC + k] : z;
        sW[r0 + 64][c8 + i] = (oc1 < outC && kv) ? W_tap[(size_t)oc1 * inC + k] : z;
    }
}

#endif // sm_80+

extern "C" {

// =========================================================================
// 1. Fused Implicit-GEMM Conv3D (k=3x3x3, stride=1, NHWC FP16 -> FP32)
//    X:        [T, H, W, inC] FP16
//    W:        [27, outC, inC] FP16  (tap = (kt+1)*9 + (ky+1)*3 + (kx+1))
//    Y:        [T, H, W, outC] FP32
//    bias:     [outC] FP32 (optional, may be nullptr)
//    residual: [T, H, W, outC] FP32 (optional, may be nullptr or alias Y)
//    flags:    bit 0 = causal temporal pad, bit 1 = spatial reflect pad
//    Grid:     ((outC + 127) / 128, (T * H * W_dim + 127) / 128, 1)
//    Block:    (256, 1, 1)
// =========================================================================
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(256, 2) conv3d_k3_implicit_f16_mma(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    int inC,
    int outC,
    int T,
    int H,
    int W_dim,
    int flags
) {
    int oc_base, m_base;
    c3d_swizzle_tile_128(oc_base, m_base);
    int hw = H * W_dim;
    int totalN = T * hw;
    if (oc_base >= outC || m_base >= totalN) return;

    int causal = flags & 1;
    int reflect_pad = (flags >> 1) & 1;
    int spatial_2d = (flags >> 2) & 1;
    int num_taps = spatial_2d ? 9 : 27;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wM = warp_id & 1;   // 0..1 -> 64 pixels (4 x m16)
    int wN = warp_id >> 1;  // 0..3 -> 32 outC   (4 x n8)

    int r0 = tid >> 2;          // 0..63
    int c8 = (tid & 3) << 3;    // 0, 8, 16, 24

    int pos0 = m_base + r0;
    int pos1 = m_base + r0 + 64;
    bool pos0_valid = (pos0 < totalN);
    bool pos1_valid = (pos1 < totalN);

    int ti0 = 0, yi0 = 0, xi0 = 0;
    if (pos0_valid) {
        ti0 = pos0 / hw;
        int rem = pos0 - ti0 * hw;
        yi0 = rem / W_dim;
        xi0 = rem - yi0 * W_dim;
    }
    int ti1 = 0, yi1 = 0, xi1 = 0;
    if (pos1_valid) {
        ti1 = pos1 / hw;
        int rem = pos1 - ti1 * hw;
        yi1 = rem / W_dim;
        xi1 = rem - yi1 * W_dim;
    }

    __shared__ __align__(16) __half sX[2][128][40];
    __shared__ __align__(16) __half sW[2][128][40];

    float acc[4][4][4];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        for (int n = 0; n < 4; n++)
            for (int r = 0; r < 4; r++)
                acc[m][n][r] = 0.0f;

    int k_tiles = (inC + 31) >> 5;
    int total_steps = num_taps * k_tiles;
    size_t tap_w_stride = (size_t)outC * inC;
    bool aligned16 = ((inC & 7) == 0) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);

    if (total_steps > 0) {
        int tap = 0, kt_i = 0;
        int kt_d = spatial_2d ? 0 : -1, ky_d = -1, kx_d = -1;
        long long src_pos0 = c3d_tap_src_pos(pos0_valid, ti0, yi0, xi0, kt_d, -1, -1, T, H, W_dim, hw, causal, reflect_pad);
        long long src_pos1 = c3d_tap_src_pos(pos1_valid, ti1, yi1, xi1, kt_d, -1, -1, T, H, W_dim, hw, causal, reflect_pad);
        int curStage = 0;

        if (aligned16) {
            c3d_cp_async_x_128x32(sX[0], X, src_pos0, src_pos1, 0, inC, r0, c8);
            c3d_cp_async_w_128x32(sW[0], W, W, oc_base, outC, 0, inC, r0, c8);
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            for (int step = 0; step < total_steps; step++) {
                int nextStage = curStage ^ 1;
                bool hasNext = (step + 1 < total_steps);
                if (hasNext) {
                    kt_i++;
                    if (kt_i == k_tiles) {
                        kt_i = 0;
                        tap++;
                        kx_d++;
                        if (kx_d > 1) {
                            kx_d = -1;
                            ky_d++;
                            if (ky_d > 1) {
                                ky_d = -1;
                                kt_d++;
                            }
                        }
                        src_pos0 = c3d_tap_src_pos(pos0_valid, ti0, yi0, xi0, kt_d, ky_d, kx_d, T, H, W_dim, hw, causal, reflect_pad);
                        src_pos1 = c3d_tap_src_pos(pos1_valid, ti1, yi1, xi1, kt_d, ky_d, kx_d, T, H, W_dim, hw, causal, reflect_pad);
                    }
                    c3d_cp_async_x_128x32(sX[nextStage], X, src_pos0, src_pos1, kt_i * 32, inC, r0, c8);
                    c3d_cp_async_w_128x32(sW[nextStage], W + (size_t)tap * tap_w_stride, W, oc_base, outC, kt_i * 32, inC, r0, c8);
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
        } else {
            // Unaligned inC (% 8 != 0) fallback using synchronous SMEM load + Tensor Core MMA
            for (int step = 0; step < total_steps; step++) {
                c3d_load_sync_128x32(sX[0], sW[0], X, W + (size_t)tap * tap_w_stride, src_pos0, src_pos1, oc_base, outC, kt_i * 32, inC, r0, c8);
                __syncthreads();

                #pragma unroll
                for (int k_sub = 0; k_sub < 2; k_sub++) {
                    uint32_t a[4][4];
                    uint32_t b[4][2];
                    #pragma unroll
                    for (int m = 0; m < 4; m++) {
                        uint32_t addrA = (uint32_t)__cvta_generic_to_shared(
                            &sX[0][wM * 64 + m * 16 + (lane_id & 15)][k_sub * 16 + ((lane_id >> 4) * 8)]);
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a[m][0]), "=r"(a[m][1]), "=r"(a[m][2]), "=r"(a[m][3])
                            : "r"(addrA)
                        );
                    }
                    #pragma unroll
                    for (int np = 0; np < 2; np++) {
                        uint32_t addrB = (uint32_t)__cvta_generic_to_shared(
                            &sW[0][wN * 32 + np * 16 + (lane_id & 7) + ((lane_id >> 4) * 8)][k_sub * 16 + (((lane_id >> 3) & 1) * 8)]);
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
                __syncthreads();

                kt_i++;
                if (kt_i == k_tiles) {
                    kt_i = 0;
                    tap++;
                    kx_d++;
                    if (kx_d > 1) {
                        kx_d = -1;
                        ky_d++;
                        if (ky_d > 1) {
                            ky_d = -1;
                            kt_d++;
                        }
                    }
                    if (tap < num_taps) {
                        src_pos0 = c3d_tap_src_pos(pos0_valid, ti0, yi0, xi0, kt_d, ky_d, kx_d, T, H, W_dim, hw, causal, reflect_pad);
                        src_pos1 = c3d_tap_src_pos(pos1_valid, ti1, yi1, xi1, kt_d, ky_d, kx_d, T, H, W_dim, hw, causal, reflect_pad);
                    }
                }
            }
        }
    }

    int groupID = lane_id >> 2;
    int tInG = lane_id & 3;
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        int p0 = m_base + wM * 64 + m * 16 + groupID;
        int p1 = p0 + 8;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            int o0 = oc_base + wN * 32 + n * 8 + tInG * 2;
            int o1 = o0 + 1;
            float b0 = (bias != nullptr && o0 < outC) ? bias[o0] : 0.0f;
            float b1 = (bias != nullptr && o1 < outC) ? bias[o1] : 0.0f;

            if (p0 < totalN) {
                if (o0 < outC) {
                    size_t idx = (size_t)p0 * outC + o0;
                    float v = acc[m][n][0] + b0;
                    if (residual != nullptr) v += residual[idx];
                    Y[idx] = v;
                }
                if (o1 < outC) {
                    size_t idx = (size_t)p0 * outC + o1;
                    float v = acc[m][n][1] + b1;
                    if (residual != nullptr) v += residual[idx];
                    Y[idx] = v;
                }
            }
            if (p1 < totalN) {
                if (o0 < outC) {
                    size_t idx = (size_t)p1 * outC + o0;
                    float v = acc[m][n][2] + b0;
                    if (residual != nullptr) v += residual[idx];
                    Y[idx] = v;
                }
                if (o1 < outC) {
                    size_t idx = (size_t)p1 * outC + o1;
                    float v = acc[m][n][3] + b1;
                    if (residual != nullptr) v += residual[idx];
                    Y[idx] = v;
                }
            }
        }
    }
}

#elif !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

// Turing sm_75 WMMA 16x16x16 Tensor Core path (same 128x128 tile, Block=256)
__global__ void __launch_bounds__(256) conv3d_k3_implicit_f16_mma(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    int inC,
    int outC,
    int T,
    int H,
    int W_dim,
    int flags
) {
    using namespace nvcuda;
    int oc_base, m_base;
    c3d_swizzle_tile_128(oc_base, m_base);
    int hw = H * W_dim;
    int totalN = T * hw;
    if (oc_base >= outC || m_base >= totalN) return;

    int causal = flags & 1;
    int reflect_pad = (flags >> 1) & 1;
    int spatial_2d = (flags >> 2) & 1;
    int num_taps = spatial_2d ? 9 : 27;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wM = warp_id & 1;   // 0..1 -> 64 pixels (4 x 16)
    int wN = warp_id >> 1;  // 0..3 -> 32 outC   (2 x 16)

    int r0 = tid >> 2;
    int c8 = (tid & 3) << 3;
    int pos0 = m_base + r0;
    int pos1 = m_base + r0 + 64;
    bool pos0_valid = (pos0 < totalN);
    bool pos1_valid = (pos1 < totalN);

    int ti0 = 0, yi0 = 0, xi0 = 0;
    if (pos0_valid) { ti0 = pos0 / hw; int rem = pos0 - ti0 * hw; yi0 = rem / W_dim; xi0 = rem - yi0 * W_dim; }
    int ti1 = 0, yi1 = 0, xi1 = 0;
    if (pos1_valid) { ti1 = pos1 / hw; int rem = pos1 - ti1 * hw; yi1 = rem / W_dim; xi1 = rem - yi1 * W_dim; }

    __shared__ __align__(16) __half sX[128][40];
    __shared__ __align__(16) __half sW[128][40];
    __shared__ float sOut[8][256];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        for (int n = 0; n < 2; n++)
            wmma::fill_fragment(acc[m][n], 0.0f);

    bool aligned16 = ((inC & 7) == 0) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    size_t tap_w_stride = (size_t)outC * inC;
    __half z = __float2half(0.0f);

    for (int tap = 0; tap < num_taps; tap++) {
        int kt = spatial_2d ? 0 : ((tap / 9) - 1);
        int rem_t = tap % 9;
        int ky = (rem_t / 3) - 1;
        int kx = (rem_t % 3) - 1;

        long long sp0 = c3d_tap_src_pos(pos0_valid, ti0, yi0, xi0, kt, ky, kx, T, H, W_dim, hw, causal, reflect_pad);
        long long sp1 = c3d_tap_src_pos(pos1_valid, ti1, yi1, xi1, kt, ky, kx, T, H, W_dim, hw, causal, reflect_pad);
        const __half* W_tap = W + (size_t)tap * tap_w_stride;

        for (int k_base = 0; k_base < inC; k_base += 32) {
            if (aligned16) {
                bool kv = (k_base + c8 < inC);
                uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                *((uint4*)&sX[r0][c8])      = (sp0 >= 0 && kv) ? *((const uint4*)(X + (size_t)sp0 * inC + k_base + c8)) : zero4;
                *((uint4*)&sX[r0 + 64][c8]) = (sp1 >= 0 && kv) ? *((const uint4*)(X + (size_t)sp1 * inC + k_base + c8)) : zero4;
                int o0 = oc_base + r0, o1 = oc_base + r0 + 64;
                *((uint4*)&sW[r0][c8])      = (o0 < outC && kv) ? *((const uint4*)(W_tap + (size_t)o0 * inC + k_base + c8)) : zero4;
                *((uint4*)&sW[r0 + 64][c8]) = (o1 < outC && kv) ? *((const uint4*)(W_tap + (size_t)o1 * inC + k_base + c8)) : zero4;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int k = k_base + c8 + i;
                    bool kv = (k < inC);
                    sX[r0][c8 + i]      = (sp0 >= 0 && kv) ? X[(size_t)sp0 * inC + k] : z;
                    sX[r0 + 64][c8 + i] = (sp1 >= 0 && kv) ? X[(size_t)sp1 * inC + k] : z;
                    int o0 = oc_base + r0, o1 = oc_base + r0 + 64;
                    sW[r0][c8 + i]      = (o0 < outC && kv) ? W_tap[(size_t)o0 * inC + k] : z;
                    sW[r0 + 64][c8 + i] = (o1 < outC && kv) ? W_tap[(size_t)o1 * inC + k] : z;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int k_sub = 0; k_sub < 2; k_sub++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[4];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
                #pragma unroll
                for (int m = 0; m < 4; m++)
                    wmma::load_matrix_sync(a[m], &sX[wM * 64 + m * 16][k_sub * 16], 40);
                #pragma unroll
                for (int n = 0; n < 2; n++)
                    wmma::load_matrix_sync(b[n], &sW[wN * 32 + n * 16][k_sub * 16], 40);
                #pragma unroll
                for (int m = 0; m < 4; m++)
                    #pragma unroll
                    for (int n = 0; n < 2; n++)
                        wmma::mma_sync(acc[m][n], a[m], b[n], acc[m][n]);
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; m++) {
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            wmma::store_matrix_sync(sOut[warp_id], acc[m][n], 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane_id; idx < 256; idx += 32) {
                int p = m_base + wM * 64 + m * 16 + (idx >> 4);
                int o = oc_base + wN * 32 + n * 16 + (idx & 15);
                if (p < totalN && o < outC) {
                    size_t oi = (size_t)p * outC + o;
                    float v = sOut[warp_id][idx];
                    if (bias != nullptr) v += bias[o];
                    if (residual != nullptr) v += residual[oi];
                    Y[oi] = v;
                }
            }
            __syncwarp();
        }
    }
}

#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA

// AMD RDNA 3 / 3.5 (gfx1100, gfx1150) Wave32 Hardware WMMA 16x16x16 FP16 -> FP32
__global__ void __launch_bounds__(256) conv3d_k3_implicit_f16_mma(
    const __half* __restrict__ X_raw,
    const __half* __restrict__ W_raw,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    int inC,
    int outC,
    int T,
    int H,
    int W_dim,
    int flags
) {
    const c3d_half_t* X = reinterpret_cast<const c3d_half_t*>(X_raw);
    const c3d_half_t* W = reinterpret_cast<const c3d_half_t*>(W_raw);

    int oc_base, m_base;
    c3d_swizzle_tile_128(oc_base, m_base);
    int hw = H * W_dim;
    int totalN = T * hw;
    if (oc_base >= outC || m_base >= totalN) return;

    int causal = flags & 1;
    int reflect_pad = (flags >> 1) & 1;
    int spatial_2d = (flags >> 2) & 1;
    int num_taps = spatial_2d ? 9 : 27;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wM = warp_id & 1;   // 0..1 -> 64 pixels (4 x 16)
    int wN = warp_id >> 1;  // 0..3 -> 32 outC   (2 x 16)

    int r0 = tid >> 2;
    int c8 = (tid & 3) << 3;
    int pos0 = m_base + r0;
    int pos1 = m_base + r0 + 64;
    bool pos0_valid = (pos0 < totalN);
    bool pos1_valid = (pos1 < totalN);

    int ti0 = 0, yi0 = 0, xi0 = 0;
    if (pos0_valid) { ti0 = pos0 / hw; int rem = pos0 - ti0 * hw; yi0 = rem / W_dim; xi0 = rem - yi0 * W_dim; }
    int ti1 = 0, yi1 = 0, xi1 = 0;
    if (pos1_valid) { ti1 = pos1 / hw; int rem = pos1 - ti1 * hw; yi1 = rem / W_dim; xi1 = rem - yi1 * W_dim; }

    __shared__ __align__(16) c3d_half_t sX[128][36];
    __shared__ __align__(16) c3d_half_t sW[128][36];

    c3d_float8_t acc[4][2];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        for (int n = 0; n < 2; n++)
            acc[m][n] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    bool aligned16 = ((inC & 7) == 0) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    size_t tap_w_stride = (size_t)outC * inC;
    int idx16 = lane_id & 15;

    for (int tap = 0; tap < num_taps; tap++) {
        int kt = spatial_2d ? 0 : ((tap / 9) - 1);
        int rem_t = tap % 9;
        int ky = (rem_t / 3) - 1;
        int kx = (rem_t % 3) - 1;

        long long sp0 = c3d_tap_src_pos(pos0_valid, ti0, yi0, xi0, kt, ky, kx, T, H, W_dim, hw, causal, reflect_pad);
        long long sp1 = c3d_tap_src_pos(pos1_valid, ti1, yi1, xi1, kt, ky, kx, T, H, W_dim, hw, causal, reflect_pad);
        const c3d_half_t* W_tap = W + (size_t)tap * tap_w_stride;

        for (int k_base = 0; k_base < inC; k_base += 32) {
            if (aligned16) {
                bool kv = (k_base + c8 < inC);
                uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                *((uint4*)&sX[r0][c8])      = (sp0 >= 0 && kv) ? *((const uint4*)(X + (size_t)sp0 * inC + k_base + c8)) : zero4;
                *((uint4*)&sX[r0 + 64][c8]) = (sp1 >= 0 && kv) ? *((const uint4*)(X + (size_t)sp1 * inC + k_base + c8)) : zero4;
                int o0 = oc_base + r0, o1 = oc_base + r0 + 64;
                *((uint4*)&sW[r0][c8])      = (o0 < outC && kv) ? *((const uint4*)(W_tap + (size_t)o0 * inC + k_base + c8)) : zero4;
                *((uint4*)&sW[r0 + 64][c8]) = (o1 < outC && kv) ? *((const uint4*)(W_tap + (size_t)o1 * inC + k_base + c8)) : zero4;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int k = k_base + c8 + i;
                    bool kv = (k < inC);
                    sX[r0][c8 + i]      = (sp0 >= 0 && kv) ? X[(size_t)sp0 * inC + k] : (c3d_half_t)0.0f;
                    sX[r0 + 64][c8 + i] = (sp1 >= 0 && kv) ? X[(size_t)sp1 * inC + k] : (c3d_half_t)0.0f;
                    int o0 = oc_base + r0, o1 = oc_base + r0 + 64;
                    sW[r0][c8 + i]      = (o0 < outC && kv) ? W_tap[(size_t)o0 * inC + k] : (c3d_half_t)0.0f;
                    sW[r0 + 64][c8 + i] = (o1 < outC && kv) ? W_tap[(size_t)o1 * inC + k] : (c3d_half_t)0.0f;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int k_sub = 0; k_sub < 2; k_sub++) {
                int kOff = k_sub * 16;
                c3d_half16_t a[4];
                c3d_half16_t b[2];
                #pragma unroll
                for (int k = 0; k < 16; k++) {
                    a[0][k] = sX[wM * 64 + 0  + idx16][kOff + k];
                    a[1][k] = sX[wM * 64 + 16 + idx16][kOff + k];
                    a[2][k] = sX[wM * 64 + 32 + idx16][kOff + k];
                    a[3][k] = sX[wM * 64 + 48 + idx16][kOff + k];
                    b[0][k] = sW[wN * 32 + 0  + idx16][kOff + k];
                    b[1][k] = sW[wN * 32 + 16 + idx16][kOff + k];
                }
                #pragma unroll
                for (int m = 0; m < 4; m++) {
                    acc[m][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[m], b[0], acc[m][0]);
                    acc[m][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[m], b[1], acc[m][1]);
                }
            }
            __syncthreads();
        }
    }

    int halfW = lane_id >> 4;
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        int o = oc_base + wN * 32 + n * 16 + idx16;
        if (o < outC) {
            float bVal = (bias != nullptr) ? bias[o] : 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                #pragma unroll
                for (int rr = 0; rr < 8; rr++) {
                    int p = m_base + wM * 64 + m * 16 + rr * 2 + halfW;
                    if (p < totalN) {
                        size_t oi = (size_t)p * outC + o;
                        float v = acc[m][n][rr] + bVal;
                        if (residual != nullptr) v += residual[oi];
                        Y[oi] = v;
                    }
                }
            }
        }
    }
}

#else

// Universal Wave32/Wave64-independent SMEM-tiled 8x8 register-blocked FP32-accum fallback
// Cleanly supports gfx1200 (RDNA4), gfx90a/gfx942 (CDNA Wave64), and compute_75 PTX JIT.
__global__ void __launch_bounds__(256) conv3d_k3_implicit_f16_mma(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    int inC,
    int outC,
    int T,
    int H,
    int W_dim,
    int flags
) {
    int oc_base, m_base;
    c3d_swizzle_tile_128(oc_base, m_base);
    int hw = H * W_dim;
    int totalN = T * hw;
    if (oc_base >= outC || m_base >= totalN) return;

    int causal = flags & 1;
    int reflect_pad = (flags >> 1) & 1;
    int spatial_2d = (flags >> 2) & 1;
    int num_taps = spatial_2d ? 9 : 27;

    int tid = (int)threadIdx.x;
    int tm = tid >> 4;   // 0..15 -> 8 pixels each
    int tn = tid & 15;   // 0..15 -> 8 outC each

    int r0 = tid >> 2;
    int c8 = (tid & 3) << 3;
    int pos0 = m_base + r0;
    int pos1 = m_base + r0 + 64;
    bool pos0_valid = (pos0 < totalN);
    bool pos1_valid = (pos1 < totalN);

    int ti0 = 0, yi0 = 0, xi0 = 0;
    if (pos0_valid) { ti0 = pos0 / hw; int rem = pos0 - ti0 * hw; yi0 = rem / W_dim; xi0 = rem - yi0 * W_dim; }
    int ti1 = 0, yi1 = 0, xi1 = 0;
    if (pos1_valid) { ti1 = pos1 / hw; int rem = pos1 - ti1 * hw; yi1 = rem / W_dim; xi1 = rem - yi1 * W_dim; }

    __shared__ __align__(16) __half sX[128][36];
    __shared__ __align__(16) __half sW[128][36];

    float acc[8][8];
    #pragma unroll
    for (int dm = 0; dm < 8; dm++)
        for (int dn = 0; dn < 8; dn++)
            acc[dm][dn] = 0.0f;

    bool aligned16 = ((inC & 7) == 0) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    size_t tap_w_stride = (size_t)outC * inC;
    __half z = __float2half(0.0f);

    for (int tap = 0; tap < num_taps; tap++) {
        int kt = spatial_2d ? 0 : ((tap / 9) - 1);
        int rem_t = tap % 9;
        int ky = (rem_t / 3) - 1;
        int kx = (rem_t % 3) - 1;

        long long sp0 = c3d_tap_src_pos(pos0_valid, ti0, yi0, xi0, kt, ky, kx, T, H, W_dim, hw, causal, reflect_pad);
        long long sp1 = c3d_tap_src_pos(pos1_valid, ti1, yi1, xi1, kt, ky, kx, T, H, W_dim, hw, causal, reflect_pad);
        const __half* W_tap = W + (size_t)tap * tap_w_stride;

        for (int k_base = 0; k_base < inC; k_base += 32) {
            if (aligned16) {
                bool kv = (k_base + c8 < inC);
                uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                *((uint4*)&sX[r0][c8])      = (sp0 >= 0 && kv) ? *((const uint4*)(X + (size_t)sp0 * inC + k_base + c8)) : zero4;
                *((uint4*)&sX[r0 + 64][c8]) = (sp1 >= 0 && kv) ? *((const uint4*)(X + (size_t)sp1 * inC + k_base + c8)) : zero4;
                int o0 = oc_base + r0, o1 = oc_base + r0 + 64;
                *((uint4*)&sW[r0][c8])      = (o0 < outC && kv) ? *((const uint4*)(W_tap + (size_t)o0 * inC + k_base + c8)) : zero4;
                *((uint4*)&sW[r0 + 64][c8]) = (o1 < outC && kv) ? *((const uint4*)(W_tap + (size_t)o1 * inC + k_base + c8)) : zero4;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int k = k_base + c8 + i;
                    bool kv = (k < inC);
                    sX[r0][c8 + i]      = (sp0 >= 0 && kv) ? X[(size_t)sp0 * inC + k] : z;
                    sX[r0 + 64][c8 + i] = (sp1 >= 0 && kv) ? X[(size_t)sp1 * inC + k] : z;
                    int o0 = oc_base + r0, o1 = oc_base + r0 + 64;
                    sW[r0][c8 + i]      = (o0 < outC && kv) ? W_tap[(size_t)o0 * inC + k] : z;
                    sW[r0 + 64][c8 + i] = (o1 < outC && kv) ? W_tap[(size_t)o1 * inC + k] : z;
                }
            }
            __syncthreads();

            int k_lim = (inC - k_base < 32) ? (inC - k_base) : 32;
            for (int k = 0; k < k_lim; k++) {
                float xv[8], wv[8];
                #pragma unroll
                for (int dm = 0; dm < 8; dm++) xv[dm] = __half2float(sX[tm * 8 + dm][k]);
                #pragma unroll
                for (int dn = 0; dn < 8; dn++) wv[dn] = __half2float(sW[tn * 8 + dn][k]);
                #pragma unroll
                for (int dm = 0; dm < 8; dm++) {
                    #pragma unroll
                    for (int dn = 0; dn < 8; dn++) {
                        acc[dm][dn] = fmaf(xv[dm], wv[dn], acc[dm][dn]);
                    }
                }
            }
            __syncthreads();
        }
    }

    float bv[8];
    #pragma unroll
    for (int dn = 0; dn < 8; dn++) {
        int o = oc_base + tn * 8 + dn;
        bv[dn] = (bias != nullptr && o < outC) ? bias[o] : 0.0f;
    }
    #pragma unroll
    for (int dm = 0; dm < 8; dm++) {
        int p = m_base + tm * 8 + dm;
        if (p < totalN) {
            #pragma unroll
            for (int dn = 0; dn < 8; dn++) {
                int o = oc_base + tn * 8 + dn;
                if (o < outC) {
                    size_t oi = (size_t)p * outC + o;
                    float v = acc[dm][dn] + bv[dn];
                    if (residual != nullptr) v += residual[oi];
                    Y[oi] = v;
                }
            }
        }
    }
}

#endif

// =========================================================================
// 2. Fused Per-Channel RMSNorm + Optional SiLU + FP32 -> FP16 on NHWC [N, C]
//    Grid:  (n, 1, 1), Block: (128, 1, 1) (Wave32 & Wave64 safe)
//    Eliminates DtoD clone + strided channel reads in Video VAE ResBlocks!
// =========================================================================
__global__ void per_channel_rmsnorm_silu_nhwc_f32_to_f16(
    const float* __restrict__ X,
    __half* __restrict__ Y_f16,
    int c,
    int n,
    float eps,
    int apply_silu
) {
    int pos = (int)blockIdx.x;
    if (pos >= n) return;

    int tid = (int)threadIdx.x;
    const float* src = X + (size_t)pos * c;
    __half* dst = Y_f16 + (size_t)pos * c;

    float sum_sq = 0.0f;
    if ((c & 3) == 0 && (((uintptr_t)src & 15u) == 0u)) {
        int c4 = c >> 2;
        const float4* s4 = (const float4*)src;
        for (int i = tid; i < c4; i += 128) {
            float4 v = s4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < c; i += 128) {
            float v = src[i];
            sum_sq += v * v;
        }
    }

    __shared__ float s_warp[8];
    float total_sq = block_reduce_sum_128(sum_sq, s_warp);
    float inv = rsqrtf((total_sq / (float)c) + eps);

    if ((c & 3) == 0 && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u)) {
        int c4 = c >> 2;
        const float4* s4 = (const float4*)src;
        uint2* d4 = (uint2*)dst;
        if (apply_silu != 0) {
            for (int i = tid; i < c4; i += 128) {
                float4 v = s4[i];
                float x0 = v.x * inv; x0 = x0 / (1.0f + expf(-x0));
                float x1 = v.y * inv; x1 = x1 / (1.0f + expf(-x1));
                float x2 = v.z * inv; x2 = x2 / (1.0f + expf(-x2));
                float x3 = v.w * inv; x3 = x3 / (1.0f + expf(-x3));
                __half2 h0 = __float22half2_rn(make_float2(fminf(fmaxf(x0, -65504.0f), 65504.0f), fminf(fmaxf(x1, -65504.0f), 65504.0f)));
                __half2 h1 = __float22half2_rn(make_float2(fminf(fmaxf(x2, -65504.0f), 65504.0f), fminf(fmaxf(x3, -65504.0f), 65504.0f)));
                uint32_t p0, p1;
                memcpy(&p0, &h0, sizeof(uint32_t));
                memcpy(&p1, &h1, sizeof(uint32_t));
                d4[i] = make_uint2(p0, p1);
            }
        } else {
            for (int i = tid; i < c4; i += 128) {
                float4 v = s4[i];
                float x0 = v.x * inv, x1 = v.y * inv, x2 = v.z * inv, x3 = v.w * inv;
                __half2 h0 = __float22half2_rn(make_float2(fminf(fmaxf(x0, -65504.0f), 65504.0f), fminf(fmaxf(x1, -65504.0f), 65504.0f)));
                __half2 h1 = __float22half2_rn(make_float2(fminf(fmaxf(x2, -65504.0f), 65504.0f), fminf(fmaxf(x3, -65504.0f), 65504.0f)));
                uint32_t p0, p1;
                memcpy(&p0, &h0, sizeof(uint32_t));
                memcpy(&p1, &h1, sizeof(uint32_t));
                d4[i] = make_uint2(p0, p1);
            }
        }
    } else {
        if (apply_silu != 0) {
            for (int i = tid; i < c; i += 128) {
                float v = src[i] * inv;
                dst[i] = c3d_f32_to_f16_clamped(v / (1.0f + expf(-v)));
            }
        } else {
            for (int i = tid; i < c; i += 128) {
                dst[i] = c3d_f32_to_f16_clamped(src[i] * inv);
            }
        }
    }
}

// =========================================================================
// 3. LTX-2 Video VAE Upsampler3D 2x2x2 DepthToSpace + Residual + Frame-0 Drop (NHWC)
//    cy:  [t, h, w, out_c * 8], x: [t, h, w, in_c], out: [2*t - 1, 2*h, 2*w, out_c]
//    Grid: (((long long)out_c * (2*t - 1) * (2*h) * (2*w) + 255) / 256, 1, 1), Block: 256
// =========================================================================
__global__ void vae_upsample3d_residual_nhwc_f32(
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

    int oc = (int)(idx % out_c);
    long long tmp = idx / out_c;
    int ox = (int)(tmp % out_w);
    tmp /= out_w;
    int oy = (int)(tmp % out_h);
    int ot = (int)(tmp / out_h);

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
    int res_ch  = (((src_res_c * 2 + dt) * 2 + dy) * 2) + dx;
    long long in_pos = ((long long)ti * h + yi) * w + xi;

    out[idx] = cy[in_pos * (long long)(out_c * 8) + conv_ch] + x[in_pos * (long long)in_c + res_ch];
}

// =========================================================================
// 4. LTX-2 Video VAE Exact Unpatchify NHWC [T, H, W, C] -> RGB24 [T*pT, H*p, W*p, 3]
//    Matches diffusers permute(0, 1, 5, 2, 6, 4, 7, 3)
//    Grid: (((long long)t * pt * h * p * w * p + 255) / 256, 1, 1), Block: 256
// =========================================================================
__global__ void vae_unpatchify_rgb24_nhwc_f32(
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

    int in_c = 3 * pt * p * p;
    long long pos = ((long long)ti * h + yi) * w + xi;
    const float* src = feat + pos * (long long)in_c;
    long long dst = idx * 3;

    #pragma unroll
    for (int oc = 0; oc < 3; oc++) {
        int src_ch = (((oc * pt) + pti) * p + px) * p + py;
        float v = src[src_ch];
        float u = v * 0.5f + 0.5f;
        if (u < 0.0f) u = 0.0f;
        if (u > 1.0f) u = 1.0f;
        int b = (int)rintf(u * 255.0f);
        dst_rgb[dst + oc] = (unsigned char)(b < 0 ? 0 : (b > 255 ? 255 : b));
    }
}

// =========================================================================
// 5. LTX-2 Video VAE Frame-0 Replication for Causal Downsampler Conv (NHWC)
//    x: [t, hw, in_c], xp: [t + pad_t, hw, in_c]
// =========================================================================
__global__ void vae_replicate_first_frame_nhwc_f32(
    const float* __restrict__ x,
    float* __restrict__ xp,
    int in_c,
    int t,
    int hw,
    int pad_t
) {
    int pt = t + pad_t;
    long long frame_elems = (long long)hw * in_c;
    long long total = (long long)pt * frame_elems;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int ti = (int)(idx / frame_elems);
    long long rem = idx - (long long)ti * frame_elems;
    int src_t = ti - pad_t;
    if (src_t < 0) src_t = 0;
    xp[idx] = x[(long long)src_t * frame_elems + rem];
}

// =========================================================================
// 6. LTX-2 Video VAE Downsampler3D SpaceToDepth + Group-Mean Residual (NHWC)
//    cx: [t + st - 1, h, w, conv_c], x: [t, h, w, in_c], out: [out_t, out_h, out_w, target_out_c]
//    strides_packed = st | (sy << 8) | (sx << 16) (10 args total -> HIP 5.7+ safe!)
// =========================================================================
__global__ void vae_downsample3d_residual_nhwc_f32(
    const float* __restrict__ cx,
    const float* __restrict__ x,
    float* __restrict__ out,
    int conv_c,
    int in_c,
    int target_out_c,
    int t,
    int h,
    int w,
    int strides_packed
) {
    int st = strides_packed & 0xFF;
    int sy = (strides_packed >> 8) & 0xFF;
    int sx = (strides_packed >> 16) & 0xFF;

    int pad_t = st - 1;
    int pt = t + pad_t;
    int out_t = pt / st;
    int out_h = h / sy;
    int out_w = w / sx;
    long long total = (long long)target_out_c * out_t * out_h * out_w;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int oc = (int)(idx % target_out_c);
    long long tmp = idx / target_out_c;
    int xi = (int)(tmp % out_w);
    tmp /= out_w;
    int yi = (int)(tmp % out_h);
    int ti = (int)(tmp / out_h);

    int stride_prod = st * sy * sx;
    int group_size = (in_c * stride_prod) / target_out_c;

    int conv_ic = oc / stride_prod;
    int rem = oc - conv_ic * stride_prod;
    int dt = rem / (sy * sx);
    int rem2 = rem - dt * (sy * sx);
    int dy = rem2 / sx;
    int dx = rem2 - dy * sx;

    int it = ti * st + dt;
    int iy = yi * sy + dy;
    int ix = xi * sx + dx;
    long long cx_pos = ((long long)it * h + iy) * w + ix;
    float cv = (conv_ic < conv_c) ? cx[cx_pos * (long long)conv_c + conv_ic] : 0.0f;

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
        long long x_pos = ((long long)src_t * h + src_y) * w + src_x;
        res_sum += x[x_pos * (long long)in_c + r_ic];
    }
    out[idx] = cv + (res_sum / (float)group_size);
}

// =========================================================================
// 7. Fused GroupNorm (+ optional residual add + optional SiLU) in NHWC [N, C]
//    Grid: (num_groups, 1, 1), Block: 256 (Wave32 & Wave64 safe)
//    Used by GPU-resident Ltx2SpatialLatentUpscaler (eliminates 18 D2H/H2D round-trips!)
// =========================================================================
__global__ void group_norm_silu_nhwc_f32(
    float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ residual,
    int n,
    int channels,
    int num_groups,
    float eps,
    int apply_silu
) {
    int g = (int)blockIdx.x;
    if (g >= num_groups) return;

    int tid = (int)threadIdx.x;
    int group_ch = channels / num_groups;
    int c0 = g * group_ch;
    long long total = (long long)n * group_ch;

    float local_sum = 0.0f;
    for (long long idx = tid; idx < total; idx += 256) {
        long long pos = idx / group_ch;
        int lc = (int)(idx - pos * group_ch);
        local_sum += x[pos * (long long)channels + c0 + lc];
    }

    float total_sum = block_reduce_sum(local_sum);
    float mean = total_sum / (float)total;

    // Numerically stable 2-pass variance (avoids float32 E[x^2] - E[x]^2 cancellation on HD tensors!)
    float local_var = 0.0f;
    for (long long idx = tid; idx < total; idx += 256) {
        long long pos = idx / group_ch;
        int lc = (int)(idx - pos * group_ch);
        float d = x[pos * (long long)channels + c0 + lc] - mean;
        local_var = fmaf(d, d, local_var);
    }

    float total_var = block_reduce_sum(local_var);
    float inv_std = rsqrtf((total_var / (float)total) + eps);

    for (long long idx = tid; idx < total; idx += 256) {
        long long pos = idx / group_ch;
        int lc = (int)(idx - pos * group_ch);
        int ch = c0 + lc;
        long long off = pos * (long long)channels + ch;
        float v = fmaf((x[off] - mean) * inv_std, gamma[ch], beta[ch]);
        if (residual != nullptr) v += residual[off];
        if (apply_silu != 0) v = v / (1.0f + expf(-v));
        x[off] = v;
    }
}

// =========================================================================
// 8. 2x Spatial PixelShuffle in NHWC: [T, H, W, 4*outC] -> [T, 2H, 2W, outC]
//    Grid: (((long long)T * 2*H * 2*W * outC + 255) / 256, 1, 1), Block: 256
// =========================================================================
__global__ void pixel_shuffle_2x_nhwc_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int t,
    int h,
    int w,
    int out_c
) {
    int out_h = h * 2;
    int out_w = w * 2;
    long long total = (long long)t * out_h * out_w * out_c;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = (int)(idx % out_c);
    long long tmp = idx / out_c;
    int ox = (int)(tmp % out_w);
    tmp /= out_w;
    int oy = (int)(tmp % out_h);
    int ti = (int)(tmp / out_h);

    int xi = ox >> 1;
    int dx = ox & 1;
    int yi = oy >> 1;
    int dy = oy & 1;
    int sub = (dy << 1) | dx;
    long long src_pos = ((long long)ti * h + yi) * w + xi;
    dst[idx] = src[src_pos * (long long)(out_c * 4) + c * 4 + sub];
}

// =========================================================================
// 9. Coalesced 32x32 Shared-Memory NCHW FP32 -> NHWC FP16 (zero bank conflicts, no HW <= 65535 limit!)
//    Grid: ((hw + 31) / 32, (c + 31) / 32, 1), Block: (32, 8, 1)
// =========================================================================
__global__ void nchw_f32_to_nhwc_f16(
    const float* __restrict__ src_nchw,
    __half* __restrict__ dst_nhwc,
    int c,
    int hw
) {
    __shared__ __half tile[32][33];
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int s0 = (int)blockIdx.x * 32;
    int c0 = (int)blockIdx.y * 32;

    int s_in = s0 + tx;
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        int ch_in = c0 + ty + i;
        if (s_in < hw && ch_in < c) {
            tile[ty + i][tx] = c3d_f32_to_f16_clamped(src_nchw[(size_t)ch_in * hw + s_in]);
        }
    }
    __syncthreads();

    int ch_out = c0 + tx;
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        int s_out = s0 + ty + i;
        if (s_out < hw && ch_out < c) {
            dst_nhwc[(size_t)s_out * c + ch_out] = tile[tx][ty + i];
        }
    }
}

// =========================================================================
// 10. Coalesced 32x32 Shared-Memory NHWC FP32 -> NCHW FP32 (zero bank conflicts, no HW <= 65535 limit!)
//     Grid: ((hw + 31) / 32, (c + 31) / 32, 1), Block: (32, 8, 1)
// =========================================================================
__global__ void nhwc_f32_to_nchw_f32(
    const float* __restrict__ src_nhwc,
    float* __restrict__ dst_nchw,
    int c,
    int hw
) {
    __shared__ float tile[32][33];
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int s0 = (int)blockIdx.x * 32;
    int c0 = (int)blockIdx.y * 32;

    int ch_in = c0 + tx;
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        int s_in = s0 + ty + i;
        if (s_in < hw && ch_in < c) {
            tile[ty + i][tx] = src_nhwc[(size_t)s_in * c + ch_in];
        }
    }
    __syncthreads();

    int s_out = s0 + tx;
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        int ch_out = c0 + ty + i;
        if (s_out < hw && ch_out < c) {
            dst_nchw[(size_t)ch_out * hw + s_out] = tile[tx][ty + i];
        }
    }
}

} // extern "C"
