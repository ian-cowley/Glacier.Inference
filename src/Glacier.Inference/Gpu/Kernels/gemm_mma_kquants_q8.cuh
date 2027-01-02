// Glacier.Inference Hardware INT8 Matrix-Core Prefill GEMM for K-Quants & Q8_0 (128x64x32 tile, 8 warps)
//   - NVIDIA CUDA sm_80+: ptx mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (and m16n8k16 for Q6_K)
//   - AMD RDNA 3.5 gfx1150 HIP Wave32: __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32
//   - Pre-sm_80 (sm_75 / PTX JIT): glacier_dp4a register-tiled fallback
// Dispatch: Grid = ((m_rows + 127) / 128, (batch_size + 63) / 64, 1), Block = 256
#pragma once

#include "common.cuh"
#include "gemm_mma.cuh"

#ifdef __HIP_PLATFORM_AMD__
#define KQ8_BUFS 1
#else
#define KQ8_BUFS 2
#endif

__device__ __forceinline__ void kq8_load_x_sub32(
    uint32_t (*sXQ)[64][9],
    float (*sXD)[64],
    float (*sXS)[64],
    int buf,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    int t_base,
    int k_cols,
    int batch_size,
    int blk32,
    int tid
) {
    int nb32 = k_cols >> 5;
    int tokLoad = tid >> 2; // 0..63
    int k4Load = tid & 3;   // 0..3 -> 8 bytes each (32 bytes per token)
    uint2 xv = (t_base + tokLoad < batch_size)
        ? *((const uint2*)(xQ + (size_t)(t_base + tokLoad) * k_cols + (size_t)blk32 * 32 + k4Load * 8))
        : make_uint2(0u, 0u);
    sXQ[buf][tokLoad][k4Load * 2 + 0] = xv.x;
    sXQ[buf][tokLoad][k4Load * 2 + 1] = xv.y;
    if (tid < 64) {
        float2 ds = (t_base + tid < batch_size)
            ? xDS[(size_t)(t_base + tid) * nb32 + blk32]
            : make_float2(0.0f, 0.0f);
        sXD[buf][tid] = ds.x;
        sXS[buf][tid] = ds.y;
    }
}

__device__ __forceinline__ uint32_t kq8_load_u32_2b(const uint8_t* p) {
    const uint16_t* h = (const uint16_t*)p;
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    return (uint32_t)__ldg(&h[0]) | ((uint32_t)__ldg(&h[1]) << 16);
#else
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
#endif
}

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void kq8_64_swizzle_tile(int& row_base, int& t_base) {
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

__device__ __forceinline__ void kq8_64_load_x_sub32(
    uint32_t (*sXQ)[64][9],
    float (*sXD)[64],
    float (*sXS)[64],
    int buf,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    int t_base,
    int k_cols,
    int batch_size,
    int blk32,
    int tid
) {
    int tokLoad = tid >> 2; // 0..63
    int k4Load = tid & 3;   // 0..3 -> 8 bytes each (32 bytes per token)
    uint2 xv = (t_base + tokLoad < batch_size)
        ? __ldg((const uint2*)(xQ + (size_t)(t_base + tokLoad) * k_cols + (size_t)blk32 * 32 + k4Load * 8))
        : make_uint2(0u, 0u);
    sXQ[buf][tokLoad][k4Load * 2 + 0] = xv.x;
    sXQ[buf][tokLoad][k4Load * 2 + 1] = xv.y;
    if (tid < 64) {
        int nb32 = k_cols >> 5;
        float2 ds = (t_base + tid < batch_size)
            ? __ldg(&xDS[(size_t)(t_base + tid) * nb32 + blk32])
            : make_float2(0.0f, 0.0f);
        sXD[buf][tid] = ds.x;
        sXS[buf][tid] = ds.y;
    }
}

#define KQ8_64_DECLARE_ACCUMS() \
    float acc[2][4][4]; \
    _Pragma("unroll") \
    for (int m = 0; m < 2; m++) \
        for (int n = 0; n < 4; n++) \
            for (int r = 0; r < 4; r++) \
                acc[m][n][r] = 0.0f

#define KQ8_64_COMPUTE_SUB32_WITH_MIN(BUF) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        int a[2][4]; \
        float xD0[2], xD1[2], xS0[2], xS1[2]; \
        _Pragma("unroll") \
        for (int m = 0; m < 2; m++) { \
            int tokBase = wB * 32 + m * 16; \
            a[m][0] = (int)sXQ[(BUF)][tokBase + groupID][tInG]; \
            a[m][1] = (int)sXQ[(BUF)][tokBase + 8 + groupID][tInG]; \
            a[m][2] = (int)sXQ[(BUF)][tokBase + groupID][4 + tInG]; \
            a[m][3] = (int)sXQ[(BUF)][tokBase + 8 + groupID][4 + tInG]; \
            xD0[m] = sXD[(BUF)][tokBase + groupID]; \
            xD1[m] = sXD[(BUF)][tokBase + 8 + groupID]; \
            xS0[m] = sXS[(BUF)][tokBase + groupID]; \
            xS1[m] = sXS[(BUF)][tokBase + 8 + groupID]; \
        } \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int rBase = wN * 32 + n * 8; \
            int b0 = (int)sWQ[(BUF)][rBase + groupID][tInG]; \
            int b1 = (int)sWQ[(BUF)][rBase + groupID][4 + tInG]; \
            float wD0 = sWD[(BUF)][rBase + tInG * 2]; \
            float wD1 = sWD[(BUF)][rBase + tInG * 2 + 1]; \
            float wM0 = sWM[(BUF)][rBase + tInG * 2]; \
            float wM1 = sWM[(BUF)][rBase + tInG * 2 + 1]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                int d0, d1, d2, d3; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), \
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)); \
                acc[m][n][0] = fmaf((float)d0, xD0[m] * wD0, fmaf(-xS0[m], wM0, acc[m][n][0])); \
                acc[m][n][1] = fmaf((float)d1, xD0[m] * wD1, fmaf(-xS0[m], wM1, acc[m][n][1])); \
                acc[m][n][2] = fmaf((float)d2, xD1[m] * wD0, fmaf(-xS1[m], wM0, acc[m][n][2])); \
                acc[m][n][3] = fmaf((float)d3, xD1[m] * wD1, fmaf(-xS1[m], wM1, acc[m][n][3])); \
            } \
        } \
    } while (0)

#define KQ8_64_COMPUTE_SUB32_NOMIN(BUF) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        int a[2][4]; \
        float xD0[2], xD1[2]; \
        _Pragma("unroll") \
        for (int m = 0; m < 2; m++) { \
            int tokBase = wB * 32 + m * 16; \
            a[m][0] = (int)sXQ[(BUF)][tokBase + groupID][tInG]; \
            a[m][1] = (int)sXQ[(BUF)][tokBase + 8 + groupID][tInG]; \
            a[m][2] = (int)sXQ[(BUF)][tokBase + groupID][4 + tInG]; \
            a[m][3] = (int)sXQ[(BUF)][tokBase + 8 + groupID][4 + tInG]; \
            xD0[m] = sXD[(BUF)][tokBase + groupID]; \
            xD1[m] = sXD[(BUF)][tokBase + 8 + groupID]; \
        } \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int rBase = wN * 32 + n * 8; \
            int b0 = (int)sWQ[(BUF)][rBase + groupID][tInG]; \
            int b1 = (int)sWQ[(BUF)][rBase + groupID][4 + tInG]; \
            float wD0 = sWD[(BUF)][rBase + tInG * 2]; \
            float wD1 = sWD[(BUF)][rBase + tInG * 2 + 1]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                int d0, d1, d2, d3; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), \
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)); \
                acc[m][n][0] = fmaf((float)d0, xD0[m] * wD0, acc[m][n][0]); \
                acc[m][n][1] = fmaf((float)d1, xD0[m] * wD1, acc[m][n][1]); \
                acc[m][n][2] = fmaf((float)d2, xD1[m] * wD0, acc[m][n][2]); \
                acc[m][n][3] = fmaf((float)d3, xD1[m] * wD1, acc[m][n][3]); \
            } \
        } \
    } while (0)

#define KQ8_64_COMPUTE_SUB32_SPLIT16(BUF) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        int a[2][4]; \
        float xD0[2], xD1[2]; \
        _Pragma("unroll") \
        for (int m = 0; m < 2; m++) { \
            int tokBase = wB * 32 + m * 16; \
            a[m][0] = (int)sXQ[(BUF)][tokBase + groupID][tInG]; \
            a[m][1] = (int)sXQ[(BUF)][tokBase + 8 + groupID][tInG]; \
            a[m][2] = (int)sXQ[(BUF)][tokBase + groupID][4 + tInG]; \
            a[m][3] = (int)sXQ[(BUF)][tokBase + 8 + groupID][4 + tInG]; \
            xD0[m] = sXD[(BUF)][tokBase + groupID]; \
            xD1[m] = sXD[(BUF)][tokBase + 8 + groupID]; \
        } \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int rBase = wN * 32 + n * 8; \
            int b0 = (int)sWQ[(BUF)][rBase + groupID][tInG]; \
            int b1 = (int)sWQ[(BUF)][rBase + groupID][4 + tInG]; \
            float wD0 = sWD[(BUF)][rBase + tInG * 2]; \
            float wD1 = sWD[(BUF)][rBase + tInG * 2 + 1]; \
            int sc0_0 = (int)sWSc0[(BUF)][rBase + tInG * 2]; \
            int sc0_1 = (int)sWSc0[(BUF)][rBase + tInG * 2 + 1]; \
            int sc1_0 = (int)sWSc1[(BUF)][rBase + tInG * 2]; \
            int sc1_1 = (int)sWSc1[(BUF)][rBase + tInG * 2 + 1]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                int d0, d1, d2, d3, e0, e1, e2, e3; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 " \
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(b0), \
                      "r"(0), "r"(0), "r"(0), "r"(0)); \
                asm volatile( \
                    "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 " \
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n" \
                    : "=r"(e0), "=r"(e1), "=r"(e2), "=r"(e3) \
                    : "r"(a[m][2]), "r"(a[m][3]), "r"(b1), \
                      "r"(0), "r"(0), "r"(0), "r"(0)); \
                int c0 = d0 * sc0_0 + e0 * sc1_0; \
                int c1 = d1 * sc0_1 + e1 * sc1_1; \
                int c2 = d2 * sc0_0 + e2 * sc1_0; \
                int c3 = d3 * sc0_1 + e3 * sc1_1; \
                acc[m][n][0] = fmaf((float)c0, xD0[m] * wD0, acc[m][n][0]); \
                acc[m][n][1] = fmaf((float)c1, xD0[m] * wD1, acc[m][n][1]); \
                acc[m][n][2] = fmaf((float)c2, xD1[m] * wD0, acc[m][n][2]); \
                acc[m][n][3] = fmaf((float)c3, xD1[m] * wD1, acc[m][n][3]); \
            } \
        } \
    } while (0)

#define KQ8_64_EPILOGUE() \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int r0 = row_base + wN * 32 + n * 8 + tInG * 2; \
            int r1 = r0 + 1; \
            float b0 = (bias != nullptr && r0 < m_rows) ? bias[r0] : 0.0f; \
            float b1 = (bias != nullptr && r1 < m_rows) ? bias[r1] : 0.0f; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                int tok0 = t_base + wB * 32 + m * 16 + groupID; \
                int tok1 = tok0 + 8; \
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

#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA

#define KQ8_DECLARE_ACCUMS() mma_float8_t c00 = {0}, c01 = {0}, c10 = {0}, c11 = {0}

#define KQ8_HIP_WMMA_HALF16(BUF, KWBASE, c00_i, c01_i, c10_i, c11_i) \
    do { \
        int idx16 = lane_id & 15; \
        mma_i32x4_t a0, a1, b0, b1; \
        _Pragma("unroll") \
        for (int kw = 0; kw < 4; kw++) { \
            a0[kw] = (int)sXQ[(BUF)][wB * 32 + idx16][(KWBASE) + kw]; \
            a1[kw] = (int)sXQ[(BUF)][wB * 32 + 16 + idx16][(KWBASE) + kw]; \
            b0[kw] = (int)sWQ[(BUF)][wN * 32 + idx16][(KWBASE) + kw]; \
            b1[kw] = (int)sWQ[(BUF)][wN * 32 + 16 + idx16][(KWBASE) + kw]; \
        } \
        c00_i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, c00_i, false); \
        c01_i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, c01_i, false); \
        c10_i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, c10_i, false); \
        c11_i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, c11_i, false); \
    } while (0)

#define KQ8_COMPUTE_SUB32_WITH_MIN(BUF) \
    do { \
        int idx16 = lane_id & 15; \
        int halfW = lane_id >> 4; \
        mma_i32x8_t ci00 = {0}, ci01 = {0}, ci10 = {0}, ci11 = {0}; \
        KQ8_HIP_WMMA_HALF16(BUF, 0, ci00, ci01, ci10, ci11); \
        KQ8_HIP_WMMA_HALF16(BUF, 4, ci00, ci01, ci10, ci11); \
        float wd0 = sWD[(BUF)][wN * 32 + 0 + idx16]; \
        float wd1 = sWD[(BUF)][wN * 32 + 16 + idx16]; \
        float wm0 = sWM[(BUF)][wN * 32 + 0 + idx16]; \
        float wm1 = sWM[(BUF)][wN * 32 + 16 + idx16]; \
        _Pragma("unroll") \
        for (int rr = 0; rr < 8; rr++) { \
            float xd0 = sXD[(BUF)][wB * 32 + 0 + rr * 2 + halfW]; \
            float xd1 = sXD[(BUF)][wB * 32 + 16 + rr * 2 + halfW]; \
            float xs0 = sXS[(BUF)][wB * 32 + 0 + rr * 2 + halfW]; \
            float xs1 = sXS[(BUF)][wB * 32 + 16 + rr * 2 + halfW]; \
            c00[rr] = fmaf((float)ci00[rr], xd0 * wd0, fmaf(-xs0, wm0, c00[rr])); \
            c01[rr] = fmaf((float)ci01[rr], xd0 * wd1, fmaf(-xs0, wm1, c01[rr])); \
            c10[rr] = fmaf((float)ci10[rr], xd1 * wd0, fmaf(-xs1, wm0, c10[rr])); \
            c11[rr] = fmaf((float)ci11[rr], xd1 * wd1, fmaf(-xs1, wm1, c11[rr])); \
        } \
    } while (0)

#define KQ8_COMPUTE_SUB32_NOMIN(BUF) \
    do { \
        int idx16 = lane_id & 15; \
        int halfW = lane_id >> 4; \
        mma_i32x8_t ci00 = {0}, ci01 = {0}, ci10 = {0}, ci11 = {0}; \
        KQ8_HIP_WMMA_HALF16(BUF, 0, ci00, ci01, ci10, ci11); \
        KQ8_HIP_WMMA_HALF16(BUF, 4, ci00, ci01, ci10, ci11); \
        float wd0 = sWD[(BUF)][wN * 32 + 0 + idx16]; \
        float wd1 = sWD[(BUF)][wN * 32 + 16 + idx16]; \
        _Pragma("unroll") \
        for (int rr = 0; rr < 8; rr++) { \
            float xd0 = sXD[(BUF)][wB * 32 + 0 + rr * 2 + halfW]; \
            float xd1 = sXD[(BUF)][wB * 32 + 16 + rr * 2 + halfW]; \
            c00[rr] = fmaf((float)ci00[rr], xd0 * wd0, c00[rr]); \
            c01[rr] = fmaf((float)ci01[rr], xd0 * wd1, c01[rr]); \
            c10[rr] = fmaf((float)ci10[rr], xd1 * wd0, c10[rr]); \
            c11[rr] = fmaf((float)ci11[rr], xd1 * wd1, c11[rr]); \
        } \
    } while (0)

#define KQ8_COMPUTE_SUB32_SPLIT16(BUF) \
    do { \
        int idx16 = lane_id & 15; \
        int halfW = lane_id >> 4; \
        mma_i32x8_t ci00 = {0}, ci01 = {0}, ci10 = {0}, ci11 = {0}; \
        KQ8_HIP_WMMA_HALF16(BUF, 0, ci00, ci01, ci10, ci11); \
        float wd0 = sWD0[(BUF)][wN * 32 + 0 + idx16]; \
        float wd1 = sWD0[(BUF)][wN * 32 + 16 + idx16]; \
        _Pragma("unroll") \
        for (int rr = 0; rr < 8; rr++) { \
            float xd0 = sXD[(BUF)][wB * 32 + 0 + rr * 2 + halfW]; \
            float xd1 = sXD[(BUF)][wB * 32 + 16 + rr * 2 + halfW]; \
            c00[rr] = fmaf((float)ci00[rr], xd0 * wd0, c00[rr]); \
            c01[rr] = fmaf((float)ci01[rr], xd0 * wd1, c01[rr]); \
            c10[rr] = fmaf((float)ci10[rr], xd1 * wd0, c10[rr]); \
            c11[rr] = fmaf((float)ci11[rr], xd1 * wd1, c11[rr]); \
        } \
        ci00 = (mma_i32x8_t){0}; ci01 = (mma_i32x8_t){0}; ci10 = (mma_i32x8_t){0}; ci11 = (mma_i32x8_t){0}; \
        KQ8_HIP_WMMA_HALF16(BUF, 4, ci00, ci01, ci10, ci11); \
        wd0 = sWD1[(BUF)][wN * 32 + 0 + idx16]; \
        wd1 = sWD1[(BUF)][wN * 32 + 16 + idx16]; \
        _Pragma("unroll") \
        for (int rr = 0; rr < 8; rr++) { \
            float xd0 = sXD[(BUF)][wB * 32 + 0 + rr * 2 + halfW]; \
            float xd1 = sXD[(BUF)][wB * 32 + 16 + rr * 2 + halfW]; \
            c00[rr] = fmaf((float)ci00[rr], xd0 * wd0, c00[rr]); \
            c01[rr] = fmaf((float)ci01[rr], xd0 * wd1, c01[rr]); \
            c10[rr] = fmaf((float)ci10[rr], xd1 * wd0, c10[rr]); \
            c11[rr] = fmaf((float)ci11[rr], xd1 * wd1, c11[rr]); \
        } \
    } while (0)

#define KQ8_EPILOGUE() \
    do { \
        mma_hip_store_tile(c00, 0, 0, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
        mma_hip_store_tile(c01, 0, 16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
        mma_hip_store_tile(c10, 16, 0, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
        mma_hip_store_tile(c11, 16, 16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
    } while (0)

#else

#define KQ8_DECLARE_ACCUMS() \
    float acc[32]; \
    _Pragma("unroll") \
    for (int i = 0; i < 32; i++) acc[i] = 0.0f

#define KQ8_COMPUTE_SUB32_WITH_MIN(BUF) \
    do { \
        int rLocal = wN * 32 + lane_id; \
        float wd = sWD[(BUF)][rLocal]; \
        float wm = sWM[(BUF)][rLocal]; \
        int wv[8]; \
        _Pragma("unroll") \
        for (int kw = 0; kw < 8; kw++) wv[kw] = (int)sWQ[(BUF)][rLocal][kw]; \
        for (int tt = 0; tt < 32; tt++) { \
            int tLocal = wB * 32 + tt; \
            int isum = 0; \
            _Pragma("unroll") \
            for (int kw = 0; kw < 8; kw++) isum = glacier_dp4a(wv[kw], (int)sXQ[(BUF)][tLocal][kw], isum); \
            acc[tt] = fmaf((float)isum, sXD[(BUF)][tLocal] * wd, fmaf(-sXS[(BUF)][tLocal], wm, acc[tt])); \
        } \
    } while (0)

#define KQ8_COMPUTE_SUB32_NOMIN(BUF) \
    do { \
        int rLocal = wN * 32 + lane_id; \
        float wd = sWD[(BUF)][rLocal]; \
        int wv[8]; \
        _Pragma("unroll") \
        for (int kw = 0; kw < 8; kw++) wv[kw] = (int)sWQ[(BUF)][rLocal][kw]; \
        for (int tt = 0; tt < 32; tt++) { \
            int tLocal = wB * 32 + tt; \
            int isum = 0; \
            _Pragma("unroll") \
            for (int kw = 0; kw < 8; kw++) isum = glacier_dp4a(wv[kw], (int)sXQ[(BUF)][tLocal][kw], isum); \
            acc[tt] = fmaf((float)isum, sXD[(BUF)][tLocal] * wd, acc[tt]); \
        } \
    } while (0)

#define KQ8_COMPUTE_SUB32_SPLIT16(BUF) \
    do { \
        int rLocal = wN * 32 + lane_id; \
        float wd0 = sWD0[(BUF)][rLocal]; \
        float wd1 = sWD1[(BUF)][rLocal]; \
        int wv[8]; \
        _Pragma("unroll") \
        for (int kw = 0; kw < 8; kw++) wv[kw] = (int)sWQ[(BUF)][rLocal][kw]; \
        for (int tt = 0; tt < 32; tt++) { \
            int tLocal = wB * 32 + tt; \
            float xd = sXD[(BUF)][tLocal]; \
            int is0 = 0, is1 = 0; \
            _Pragma("unroll") \
            for (int kw = 0; kw < 4; kw++) is0 = glacier_dp4a(wv[kw], (int)sXQ[(BUF)][tLocal][kw], is0); \
            _Pragma("unroll") \
            for (int kw = 4; kw < 8; kw++) is1 = glacier_dp4a(wv[kw], (int)sXQ[(BUF)][tLocal][kw], is1); \
            acc[tt] = fmaf((float)is0, xd * wd0, fmaf((float)is1, xd * wd1, acc[tt])); \
        } \
    } while (0)

#define KQ8_EPILOGUE() \
    do { \
        int rOut = row_base + wN * 32 + lane_id; \
        if (rOut < m_rows) { \
            float bVal = (bias != nullptr) ? bias[rOut] : 0.0f; \
            for (int tt = 0; tt < 32; tt++) { \
                int tok = t_base + wB * 32 + tt; \
                if (tok < batch_size) { \
                    float val = acc[tt] + bVal; \
                    size_t oi = (size_t)tok * m_rows + rOut; \
                    if (residual != nullptr) residual[oi] += val; \
                    if (Y != nullptr) Y[oi] = val; \
                } \
            } \
        } \
    } while (0)

#endif

extern "C" {

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// =========================================================================
// 1. Hardware INT8 Matrix-Core GEMM Q4_K (sm_80+ 128x64 hoisted coalesced [9] + DB)
// =========================================================================
__global__ void gemm_q4_k_mma_q8(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    kq8_64_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;   // 0..1 -> 32 tokens (2 x m16)
    int wN = warp_id >> 1;  // 0..3 -> 32 rows   (4 x n8)

    __shared__ uint32_t sXQ[2][64][9];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ float sXD[2][64];
    __shared__ float sXS[2][64];
    __shared__ float sWD[2][128];
    __shared__ float sWM[2][128];

    int grp = tid >> 3;     // 0..31 (4 rows per group)
    int lane8 = tid & 7;    // 0..7 (32 contiguous bytes/row -> 1 L2 sector)
    int nb = k_cols >> 8;

    int rowH = row_base + tid;
    bool ownHdr = (tid < 128) && (rowH < m_rows);
    float h_d = 0.0f, h_dmin = 0.0f;
    uint32_t h_s0 = 0u, h_s1 = 0u, h_s2 = 0u;
    uint32_t qv[4] = {0u, 0u, 0u, 0u};

    KQ8_64_DECLARE_ACCUMS();

    auto loadSub4 = [&](int buf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int gIdx = rem >> 1;
        int hiIdx = rem & 1;
        kq8_64_load_x_sub32(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, subGlobal, tid);

        if (rem == 0 && ownHdr) {
            uint4 hdr = __ldg((const uint4*)(W + ((size_t)rowH * nb + blkIdx) * 144));
            __half2 dm_h;
            memcpy(&dm_h, &hdr.x, sizeof(uint32_t));
            float2 dm_f = __half22float2(dm_h);
            h_d = dm_f.x;
            h_dmin = dm_f.y;
            h_s0 = hdr.y;
            h_s1 = hdr.z;
            h_s2 = hdr.w;
        }
        if (tid < 128) {
            if (rowH < m_rows) {
                float sc, mn;
                mma_scale_min_k4(rem, h_s0, h_s1, h_s2, sc, mn);
                sWD[buf][tid] = h_d * sc;
                sWM[buf][tid] = h_dmin * mn;
            } else {
                sWD[buf][tid] = 0.0f;
                sWM[buf][tid] = 0.0f;
            }
        }
        if (hiIdx == 0) {
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                int row = row_base + grp + rPass * 32;
                if (row < m_rows) {
                    const uint32_t* w32 = (const uint32_t*)(W + ((size_t)row * nb + blkIdx) * 144);
                    qv[rPass] = __ldg(&w32[4 + gIdx * 8 + lane8]);
                } else {
                    qv[rPass] = 0u;
                }
            }
        }
        int shift = hiIdx * 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            sWQ[buf][grp + rPass * 32][lane8] = (qv[rPass] >> shift) & 0x0F0F0F0Fu;
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        loadSub4(0, 0);
        __syncthreads();
        int cur = 0;
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) {
                loadSub4(cur ^ 1, s + 1);
            }
            KQ8_64_COMPUTE_SUB32_WITH_MIN(cur);
            if (s + 1 < totalSub) {
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    KQ8_64_EPILOGUE();
}

// =========================================================================
// 2. Hardware INT8 Matrix-Core GEMM Q5_K (sm_80+ 128x64 hoisted coalesced [9] + DB)
// =========================================================================
__global__ void gemm_q5_k_mma_q8(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    kq8_64_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ uint32_t sXQ[2][64][9];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ float sXD[2][64];
    __shared__ float sXS[2][64];
    __shared__ float sWD[2][128];
    __shared__ float sWM[2][128];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 8;

    int rowH = row_base + tid;
    bool ownHdr = (tid < 128) && (rowH < m_rows);
    float h_d = 0.0f, h_dmin = 0.0f;
    uint32_t h_s0 = 0u, h_s1 = 0u, h_s2 = 0u;
    uint32_t qhv[4] = {0u, 0u, 0u, 0u};
    uint32_t qv[4] = {0u, 0u, 0u, 0u};

    KQ8_64_DECLARE_ACCUMS();

    auto loadSub5 = [&](int buf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int gIdx = rem >> 1;
        int hiIdx = rem & 1;
        kq8_64_load_x_sub32(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, subGlobal, tid);

        if (rem == 0) {
            if (ownHdr) {
                uint4 hdr = __ldg((const uint4*)(W + ((size_t)rowH * nb + blkIdx) * 176));
                __half2 dm_h;
                memcpy(&dm_h, &hdr.x, sizeof(uint32_t));
                float2 dm_f = __half22float2(dm_h);
                h_d = dm_f.x;
                h_dmin = dm_f.y;
                h_s0 = hdr.y;
                h_s1 = hdr.z;
                h_s2 = hdr.w;
            }
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                int row = row_base + grp + rPass * 32;
                if (row < m_rows) {
                    const uint32_t* w32 = (const uint32_t*)(W + ((size_t)row * nb + blkIdx) * 176);
                    qhv[rPass] = __ldg(&w32[4 + lane8]);
                } else {
                    qhv[rPass] = 0u;
                }
            }
        }
        if (tid < 128) {
            if (rowH < m_rows) {
                float sc, mn;
                mma_scale_min_k4(rem, h_s0, h_s1, h_s2, sc, mn);
                sWD[buf][tid] = h_d * sc;
                sWM[buf][tid] = h_dmin * mn;
            } else {
                sWD[buf][tid] = 0.0f;
                sWM[buf][tid] = 0.0f;
            }
        }
        if (hiIdx == 0) {
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                int row = row_base + grp + rPass * 32;
                if (row < m_rows) {
                    const uint32_t* w32 = (const uint32_t*)(W + ((size_t)row * nb + blkIdx) * 176);
                    qv[rPass] = __ldg(&w32[12 + gIdx * 8 + lane8]);
                } else {
                    qv[rPass] = 0u;
                }
            }
        }
        int shift = hiIdx * 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            uint32_t lo = (qv[rPass] >> shift) & 0x0F0F0F0Fu;
            uint32_t hi = ((qhv[rPass] >> rem) & 0x01010101u) << 4;
            sWQ[buf][grp + rPass * 32][lane8] = lo | hi;
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        loadSub5(0, 0);
        __syncthreads();
        int cur = 0;
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) {
                loadSub5(cur ^ 1, s + 1);
            }
            KQ8_64_COMPUTE_SUB32_WITH_MIN(cur);
            if (s + 1 < totalSub) {
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    KQ8_64_EPILOGUE();
}

// =========================================================================
// 3. Hardware INT8 Matrix-Core GEMM Q6_K (sm_80+ 128x64 hoisted coalesced [9] + integer IMAD)
// =========================================================================
__global__ void gemm_q6_k_mma_q8(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    kq8_64_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ uint32_t sXQ[2][64][9];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ float sXD[2][64];
    __shared__ float sXS[2][64];
    __shared__ float sWD[2][128];
    __shared__ int8_t sWSc0[2][128];
    __shared__ int8_t sWSc1[2][128];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 8;

    int rowH = row_base + tid;
    bool ownHdr = (tid < 128) && (rowH < m_rows);
    float h_d = 0.0f;
    uint32_t sc32[4] = {0u, 0u, 0u, 0u};
    uint32_t qh4[4] = {0u, 0u, 0u, 0u};

    KQ8_64_DECLARE_ACCUMS();

    auto loadSub6 = [&](int buf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int stepIdx = rem >> 2;
        int subIdx = rem & 3;
        kq8_64_load_x_sub32(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, subGlobal, tid);

        if (rem == 0 && ownHdr) {
            const uint8_t* boH = W + ((size_t)rowH * nb + blkIdx) * 210;
            uint16_t raw = __ldg((const uint16_t*)(boH + 208));
            __half dh;
            memcpy(&dh, &raw, sizeof(uint16_t));
            h_d = __half2float(dh);
            sc32[0] = kq8_load_u32_2b(boH + 192);
            sc32[1] = kq8_load_u32_2b(boH + 196);
            sc32[2] = kq8_load_u32_2b(boH + 200);
            sc32[3] = kq8_load_u32_2b(boH + 204);
        }
        if (tid < 128) {
            if (rowH < m_rows) {
                sWD[buf][tid] = h_d;
                uint32_t wPair = (rem < 4) ? ((rem < 2) ? sc32[0] : sc32[1]) : ((rem < 6) ? sc32[2] : sc32[3]);
                uint32_t pair16 = wPair >> ((rem & 1) * 16);
                sWSc0[buf][tid] = (int8_t)(pair16 & 0xFFu);
                sWSc1[buf][tid] = (int8_t)((pair16 >> 8) & 0xFFu);
            } else {
                sWD[buf][tid] = 0.0f;
                sWSc0[buf][tid] = 0;
                sWSc1[buf][tid] = 0;
            }
        }
        if (subIdx == 0) {
            int qh_off = 128 + stepIdx * 32 + lane8 * 4;
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                int row = row_base + grp + rPass * 32;
                if (row < m_rows) {
                    const uint8_t* bo = W + ((size_t)row * nb + blkIdx) * 210;
                    qh4[rPass] = kq8_load_u32_2b(bo + qh_off);
                } else {
                    qh4[rPass] = 0u;
                }
            }
        }

        int q_shift = (subIdx >= 2) ? 4 : 0;
        int h_shift = subIdx * 2;
        int ql_off = stepIdx * 64 + (subIdx & 1) * 32 + lane8 * 4;

        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            int rLoc = grp + rPass * 32;
            int row = row_base + rLoc;
            if (row < m_rows) {
                const uint8_t* bo = W + ((size_t)row * nb + blkIdx) * 210;
                uint32_t ql4 = kq8_load_u32_2b(bo + ql_off);
                uint32_t qu = ((ql4 >> q_shift) & 0x0F0F0F0Fu) | (((qh4[rPass] >> h_shift) & 0x03030303u) << 4);
                sWQ[buf][rLoc][lane8] = ((qu | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            } else {
                sWQ[buf][rLoc][lane8] = 0u;
            }
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        loadSub6(0, 0);
        __syncthreads();
        int cur = 0;
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) {
                loadSub6(cur ^ 1, s + 1);
            }
            KQ8_64_COMPUTE_SUB32_SPLIT16(cur);
            if (s + 1 < totalSub) {
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    KQ8_64_EPILOGUE();
}

// =========================================================================
// 4. Hardware INT8 Matrix-Core GEMM Q8_0 (sm_80+ 128x64 hoisted coalesced [9] + DB)
// =========================================================================
__global__ void gemm_q8_0_mma_q8(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    kq8_64_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ uint32_t sXQ[2][64][9];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ float sXD[2][64];
    __shared__ float sXS[2][64];
    __shared__ float sWD[2][128];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 5;
    int rowH = row_base + tid;

    KQ8_64_DECLARE_ACCUMS();

    auto loadBlk8 = [&](int buf, int blkIdx) {
        kq8_64_load_x_sub32(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, blkIdx, tid);
        if (tid < 128) {
            if (rowH < m_rows) {
                const uint16_t* dp = (const uint16_t*)(W + ((size_t)rowH * nb + blkIdx) * 34);
                __half dh;
                uint16_t raw = __ldg(dp);
                memcpy(&dh, &raw, sizeof(uint16_t));
                sWD[buf][tid] = __half2float(dh);
            } else {
                sWD[buf][tid] = 0.0f;
            }
        }
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            int rLoc = grp + rPass * 32;
            int row = row_base + rLoc;
            if (row < m_rows) {
                const uint8_t* bo = W + ((size_t)row * nb + blkIdx) * 34;
                sWQ[buf][rLoc][lane8] = kq8_load_u32_2b(bo + 2 + lane8 * 4);
            } else {
                sWQ[buf][rLoc][lane8] = 0u;
            }
        }
    };

    if (nb > 0) {
        loadBlk8(0, 0);
        __syncthreads();
        int cur = 0;
        for (int blk = 0; blk < nb; blk++) {
            if (blk + 1 < nb) {
                loadBlk8(cur ^ 1, blk + 1);
            }
            KQ8_64_COMPUTE_SUB32_NOMIN(cur);
            if (blk + 1 < nb) {
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    KQ8_64_EPILOGUE();
}

// =========================================================================
// 5. High-Arithmetic-Intensity 128x128x32 INT8 Matrix-Core GEMMs (sm_80+)
//    2x weight reuse vs 128x64, cp.async sXQ into 16B-aligned [12] conflict-free SMEM!
//    Dispatch: Grid = ((m_rows + 127) / 128, (batch_size + 127) / 128, 1), Block = 256
// =========================================================================
__device__ __forceinline__ void kq8_128_swizzle_tile(int& row_base, int& t_base) {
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
    t_base = swz_n * 128;
}

__device__ __forceinline__ void kq8_128_cp_async_x(
    uint32_t (*sXQ)[128][12],
    float (*sXD)[128],
    float (*sXS)[128],
    int buf,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    int t_base,
    int k_cols,
    int batch_size,
    int blk32,
    int tid
) {
    // 128 tokens * 32 B = 256 threads * 16 B -> 1 cp.async per thread!
    // Stride [12] uint32 (48 B) is BOTH 16B-aligned AND 32-bank conflict-free across groupID 0..7!
    int tokLoad = tid >> 1;      // 0..127
    int c16 = (tid & 1) << 4;    // 0 or 16 bytes
    int gTok = t_base + tokLoad;
    bool valid = (gTok < batch_size);
    const int8_t* src = valid ? (xQ + (size_t)gTok * k_cols + (size_t)blk32 * 32 + c16) : xQ;
    int srcBytes = valid ? 16 : 0;
    uint32_t smemAddr = (uint32_t)__cvta_generic_to_shared(&sXQ[buf][tokLoad][c16 >> 2]);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smemAddr), "l"(src), "r"(srcBytes));
    asm volatile("cp.async.commit_group;\n");

    if (tid < 128) {
        int nb32 = k_cols >> 5;
        float2 ds = (t_base + tid < batch_size)
            ? __ldg(&xDS[(size_t)(t_base + tid) * nb32 + blk32])
            : make_float2(0.0f, 0.0f);
        sXD[buf][tid] = ds.x;
        sXS[buf][tid] = ds.y;
    }
}

#define KQ8_128_COMPUTE_WITH_MIN(BUF) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int rBase = wN * 32 + n * 8; \
            int b0 = (int)sWQ[(BUF)][rBase + groupID][tInG]; \
            int b1 = (int)sWQ[(BUF)][rBase + groupID][4 + tInG]; \
            float wD0 = sWD[(BUF)][rBase + tInG * 2]; \
            float wD1 = sWD[(BUF)][rBase + tInG * 2 + 1]; \
            float wM0 = sWM[(BUF)][rBase + tInG * 2]; \
            float wM1 = sWM[(BUF)][rBase + tInG * 2 + 1]; \
            _Pragma("unroll") \
            for (int m = 0; m < 4; m++) { \
                int tokBase = wB * 64 + m * 16; \
                int a0 = (int)sXQ[(BUF)][tokBase + groupID][tInG]; \
                int a1 = (int)sXQ[(BUF)][tokBase + 8 + groupID][tInG]; \
                int a2 = (int)sXQ[(BUF)][tokBase + groupID][4 + tInG]; \
                int a3 = (int)sXQ[(BUF)][tokBase + 8 + groupID][4 + tInG]; \
                int d0, d1, d2, d3; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), \
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)); \
                float xD0 = sXD[(BUF)][tokBase + groupID]; \
                float xD1 = sXD[(BUF)][tokBase + 8 + groupID]; \
                float xS0 = sXS[(BUF)][tokBase + groupID]; \
                float xS1 = sXS[(BUF)][tokBase + 8 + groupID]; \
                acc[m][n][0] = fmaf((float)d0, xD0 * wD0, fmaf(-xS0, wM0, acc[m][n][0])); \
                acc[m][n][1] = fmaf((float)d1, xD0 * wD1, fmaf(-xS0, wM1, acc[m][n][1])); \
                acc[m][n][2] = fmaf((float)d2, xD1 * wD0, fmaf(-xS1, wM0, acc[m][n][2])); \
                acc[m][n][3] = fmaf((float)d3, xD1 * wD1, fmaf(-xS1, wM1, acc[m][n][3])); \
            } \
        } \
    } while (0)

#define KQ8_128_COMPUTE_NOMIN(BUF) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int rBase = wN * 32 + n * 8; \
            int b0 = (int)sWQ[(BUF)][rBase + groupID][tInG]; \
            int b1 = (int)sWQ[(BUF)][rBase + groupID][4 + tInG]; \
            float wD0 = sWD[(BUF)][rBase + tInG * 2]; \
            float wD1 = sWD[(BUF)][rBase + tInG * 2 + 1]; \
            _Pragma("unroll") \
            for (int m = 0; m < 4; m++) { \
                int tokBase = wB * 64 + m * 16; \
                int a0 = (int)sXQ[(BUF)][tokBase + groupID][tInG]; \
                int a1 = (int)sXQ[(BUF)][tokBase + 8 + groupID][tInG]; \
                int a2 = (int)sXQ[(BUF)][tokBase + groupID][4 + tInG]; \
                int a3 = (int)sXQ[(BUF)][tokBase + 8 + groupID][4 + tInG]; \
                int d0, d1, d2, d3; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), \
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)); \
                float xD0 = sXD[(BUF)][tokBase + groupID]; \
                float xD1 = sXD[(BUF)][tokBase + 8 + groupID]; \
                acc[m][n][0] = fmaf((float)d0, xD0 * wD0, acc[m][n][0]); \
                acc[m][n][1] = fmaf((float)d1, xD0 * wD1, acc[m][n][1]); \
                acc[m][n][2] = fmaf((float)d2, xD1 * wD0, acc[m][n][2]); \
                acc[m][n][3] = fmaf((float)d3, xD1 * wD1, acc[m][n][3]); \
            } \
        } \
    } while (0)

#define KQ8_128_EPILOGUE() \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int r0 = row_base + wN * 32 + n * 8 + tInG * 2; \
            int r1 = r0 + 1; \
            float b0 = (bias != nullptr && r0 < m_rows) ? bias[r0] : 0.0f; \
            float b1 = (bias != nullptr && r1 < m_rows) ? bias[r1] : 0.0f; \
            _Pragma("unroll") \
            for (int m = 0; m < 4; m++) { \
                int tok0 = t_base + wB * 64 + m * 16 + groupID; \
                int tok1 = tok0 + 8; \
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

__global__ void __launch_bounds__(256, 2) gemm_q4_k_mma_q8_128x128(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    kq8_128_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;   // 0..1 -> 64 tokens (4 x m16)
    int wN = warp_id >> 1;  // 0..3 -> 32 rows   (4 x n8)

    __shared__ __align__(16) uint32_t sXQ[2][128][12];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ float sXD[2][128];
    __shared__ float sXS[2][128];
    __shared__ float sWD[2][128];
    __shared__ float sWM[2][128];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 8;
    int rowH = row_base + tid;
    bool ownHdr = (tid < 128) && (rowH < m_rows);
    float h_d = 0.0f, h_dmin = 0.0f;
    uint32_t h_s0 = 0u, h_s1 = 0u, h_s2 = 0u;
    uint32_t qv[4] = {0u, 0u, 0u, 0u};

    float acc[4][4][4];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        for (int n = 0; n < 4; n++)
            for (int r = 0; r < 4; r++)
                acc[m][n][r] = 0.0f;

    auto loadSub4 = [&](int buf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int gIdx = rem >> 1;
        int hiIdx = rem & 1;
        kq8_128_cp_async_x(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, subGlobal, tid);

        if (rem == 0 && ownHdr) {
            uint4 hdr = __ldg((const uint4*)(W + ((size_t)rowH * nb + blkIdx) * 144));
            __half2 dm_h;
            memcpy(&dm_h, &hdr.x, sizeof(uint32_t));
            float2 dm_f = __half22float2(dm_h);
            h_d = dm_f.x; h_dmin = dm_f.y;
            h_s0 = hdr.y; h_s1 = hdr.z; h_s2 = hdr.w;
        }
        if (tid < 128) {
            if (rowH < m_rows) {
                float sc, mn;
                mma_scale_min_k4(rem, h_s0, h_s1, h_s2, sc, mn);
                sWD[buf][tid] = h_d * sc;
                sWM[buf][tid] = h_dmin * mn;
            } else {
                sWD[buf][tid] = 0.0f;
                sWM[buf][tid] = 0.0f;
            }
        }
        if (hiIdx == 0) {
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                int row = row_base + grp + rPass * 32;
                if (row < m_rows) {
                    const uint32_t* w32 = (const uint32_t*)(W + ((size_t)row * nb + blkIdx) * 144);
                    qv[rPass] = __ldg(&w32[4 + gIdx * 8 + lane8]);
                } else qv[rPass] = 0u;
            }
        }
        int shift = hiIdx * 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++)
            sWQ[buf][grp + rPass * 32][lane8] = (qv[rPass] >> shift) & 0x0F0F0F0Fu;
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        loadSub4(0, 0);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        int cur = 0;
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) loadSub4(cur ^ 1, s + 1);
            KQ8_128_COMPUTE_WITH_MIN(cur);
            if (s + 1 < totalSub) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                cur ^= 1;
            }
        }
    }
    KQ8_128_EPILOGUE();
}

__global__ void __launch_bounds__(256, 2) gemm_q5_k_mma_q8_128x128(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    kq8_128_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ __align__(16) uint32_t sXQ[2][128][12];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ uint32_t sQH[128][9];
    __shared__ float sXD[2][128];
    __shared__ float sXS[2][128];
    __shared__ float sWD[2][128];
    __shared__ float sWM[2][128];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 8;
    int rowH = row_base + tid;
    bool ownHdr = (tid < 128) && (rowH < m_rows);
    float h_d = 0.0f, h_dmin = 0.0f;
    uint32_t h_s0 = 0u, h_s1 = 0u, h_s2 = 0u;
    uint32_t qv[4] = {0u, 0u, 0u, 0u};

    float acc[4][4][4];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        for (int n = 0; n < 4; n++)
            for (int r = 0; r < 4; r++)
                acc[m][n][r] = 0.0f;

    auto loadSub5 = [&](int buf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int gIdx = rem >> 1;
        int hiIdx = rem & 1;
        kq8_128_cp_async_x(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, subGlobal, tid);

        if (rem == 0) {
            if (ownHdr) {
                uint4 hdr = __ldg((const uint4*)(W + ((size_t)rowH * nb + blkIdx) * 176));
                __half2 dm_h;
                memcpy(&dm_h, &hdr.x, sizeof(uint32_t));
                float2 dm_f = __half22float2(dm_h);
                h_d = dm_f.x; h_dmin = dm_f.y;
                h_s0 = hdr.y; h_s1 = hdr.z; h_s2 = hdr.w;
            }
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                int rLoc = grp + rPass * 32;
                int row = row_base + rLoc;
                if (row < m_rows) {
                    const uint32_t* w32 = (const uint32_t*)(W + ((size_t)row * nb + blkIdx) * 176);
                    sQH[rLoc][lane8] = __ldg(&w32[4 + lane8]);
                } else sQH[rLoc][lane8] = 0u;
            }
        }
        if (tid < 128) {
            if (rowH < m_rows) {
                float sc, mn;
                mma_scale_min_k4(rem, h_s0, h_s1, h_s2, sc, mn);
                sWD[buf][tid] = h_d * sc;
                sWM[buf][tid] = h_dmin * mn;
            } else { sWD[buf][tid] = 0.0f; sWM[buf][tid] = 0.0f; }
        }
        if (hiIdx == 0) {
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                int row = row_base + grp + rPass * 32;
                if (row < m_rows) {
                    const uint32_t* w32 = (const uint32_t*)(W + ((size_t)row * nb + blkIdx) * 176);
                    qv[rPass] = __ldg(&w32[12 + gIdx * 8 + lane8]);
                } else qv[rPass] = 0u;
            }
        }
        int shift = hiIdx * 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            int rLoc = grp + rPass * 32;
            uint32_t lo = (qv[rPass] >> shift) & 0x0F0F0F0Fu;
            uint32_t hi = ((sQH[rLoc][lane8] >> rem) & 0x01010101u) << 4;
            sWQ[buf][rLoc][lane8] = lo | hi;
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        loadSub5(0, 0);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        int cur = 0;
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) loadSub5(cur ^ 1, s + 1);
            KQ8_128_COMPUTE_WITH_MIN(cur);
            if (s + 1 < totalSub) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                cur ^= 1;
            }
        }
    }
    KQ8_128_EPILOGUE();
}

__global__ void __launch_bounds__(256, 2) gemm_q8_0_mma_q8_128x128(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    kq8_128_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ __align__(16) uint32_t sXQ[2][128][12];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ float sXD[2][128];
    __shared__ float sXS[2][128];
    __shared__ float sWD[2][128];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 5;
    int rowH = row_base + tid;

    float acc[4][4][4];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        for (int n = 0; n < 4; n++)
            for (int r = 0; r < 4; r++)
                acc[m][n][r] = 0.0f;

    auto loadBlk8 = [&](int buf, int blkIdx) {
        kq8_128_cp_async_x(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, blkIdx, tid);
        if (tid < 128) {
            if (rowH < m_rows) {
                const uint16_t* dp = (const uint16_t*)(W + ((size_t)rowH * nb + blkIdx) * 34);
                __half dh;
                uint16_t raw = __ldg(dp);
                memcpy(&dh, &raw, sizeof(uint16_t));
                sWD[buf][tid] = __half2float(dh);
            } else sWD[buf][tid] = 0.0f;
        }
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            int rLoc = grp + rPass * 32;
            int row = row_base + rLoc;
            if (row < m_rows) {
                const uint8_t* bo = W + ((size_t)row * nb + blkIdx) * 34;
                sWQ[buf][rLoc][lane8] = kq8_load_u32_2b(bo + 2 + lane8 * 4);
            } else sWQ[buf][rLoc][lane8] = 0u;
        }
    };

    if (nb > 0) {
        loadBlk8(0, 0);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        int cur = 0;
        for (int blk = 0; blk < nb; blk++) {
            if (blk + 1 < nb) loadBlk8(cur ^ 1, blk + 1);
            KQ8_128_COMPUTE_NOMIN(cur);
            if (blk + 1 < nb) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                cur ^= 1;
            }
        }
    }
    KQ8_128_EPILOGUE();
}

#undef KQ8_128_COMPUTE_WITH_MIN
#undef KQ8_128_COMPUTE_NOMIN
#undef KQ8_128_EPILOGUE

#else

// =========================================================================
// 1. Hardware INT8 Matrix-Core GEMM Q4_K: Y[B, M] = Q8(X[B, K]) * W[M, K]^T (HIP / sm_75)
//    Coalesced 8-threads/row weight loads (32B/L2-line) + L2 CTA swizzling + hoisted headers!
// =========================================================================
__global__ void __launch_bounds__(256, 2) gemm_q4_k_mma_q8(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
    const uint8_t* __restrict__ W,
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
    int t_base = swz_n * 64;
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    __shared__ uint32_t sXQ[KQ8_BUFS][64][9];
    __shared__ uint32_t sWQ[KQ8_BUFS][128][9];
    __shared__ float sXD[KQ8_BUFS][64];
    __shared__ float sXS[KQ8_BUFS][64];
    __shared__ float sWD[KQ8_BUFS][128];
    __shared__ float sWM[KQ8_BUFS][128];

    int wB = warp_id & 1;
    int wN = warp_id >> 1;
    int grp = tid >> 3;     // 0..31 (4 rows per group)
    int lane8 = tid & 7;    // 0..7 (32 contiguous bytes/row -> coalesced L2 cache line!)
    int nb = k_cols >> 8;

    int rowH = row_base + tid;
    bool ownHdr = (tid < 128) && (rowH < m_rows);
    float h_d = 0.0f, h_dmin = 0.0f;
    uint32_t h_s0 = 0u, h_s1 = 0u, h_s2 = 0u;
    uint32_t qv[4] = {0u, 0u, 0u, 0u};

    KQ8_DECLARE_ACCUMS();

    auto loadSub = [&](int buf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int gIdx = rem >> 1;
        int hiIdx = rem & 1;
        kq8_load_x_sub32(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, subGlobal, tid);

        if (rem == 0 && ownHdr) {
            const uint32_t* hdr32 = (const uint32_t*)(W + ((size_t)rowH * nb + blkIdx) * 144);
            uint32_t dm_u = hdr32[0];
            __half2 dm_h;
            memcpy(&dm_h, &dm_u, sizeof(uint32_t));
            float2 dm_f = __half22float2(dm_h);
            h_d = dm_f.x;
            h_dmin = dm_f.y;
            h_s0 = hdr32[1];
            h_s1 = hdr32[2];
            h_s2 = hdr32[3];
        }
        if (tid < 128) {
            if (rowH < m_rows) {
                float sc, mn;
                mma_scale_min_k4(rem, h_s0, h_s1, h_s2, sc, mn);
                sWD[buf][tid] = h_d * sc;
                sWM[buf][tid] = h_dmin * mn;
            } else {
                sWD[buf][tid] = 0.0f;
                sWM[buf][tid] = 0.0f;
            }
        }
        if (hiIdx == 0) {
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                int row = row_base + grp + rPass * 32;
                if (row < m_rows) {
                    const uint32_t* w32 = (const uint32_t*)(W + ((size_t)row * nb + blkIdx) * 144);
                    qv[rPass] = w32[4 + gIdx * 8 + lane8];
                } else {
                    qv[rPass] = 0u;
                }
            }
        }
        int shift = hiIdx * 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            sWQ[buf][grp + rPass * 32][lane8] = (qv[rPass] >> shift) & 0x0F0F0F0Fu;
        }
    };

    int totalSub = nb * 8;
    for (int s = 0; s < totalSub; s++) {
#ifdef __HIP_PLATFORM_AMD__
        loadSub(0, s);
        __syncthreads();
        KQ8_COMPUTE_SUB32_WITH_MIN(0);
        __syncthreads();
#else
        if (s == 0) {
            loadSub(0, 0);
            __syncthreads();
        }
        int cur = s & 1;
        if (s + 1 < totalSub) {
            loadSub(cur ^ 1, s + 1);
        }
        KQ8_COMPUTE_SUB32_WITH_MIN(cur);
        if (s + 1 < totalSub) {
            __syncthreads();
        }
#endif
    }

    KQ8_EPILOGUE();
}

// =========================================================================
// 2. Hardware INT8 Matrix-Core GEMM Q5_K: Y[B, M] = Q8(X[B, K]) * W[M, K]^T
// =========================================================================
__global__ void gemm_q5_k_mma_q8(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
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
    int row_base = blockIdx.x * 128;
    int t_base = blockIdx.y * 64;
    if (t_base >= batch_size || row_base >= m_rows) return;

    __shared__ uint32_t sXQ[KQ8_BUFS][64][9];
    __shared__ uint32_t sWQ[KQ8_BUFS][128][9];
    __shared__ float sXD[KQ8_BUFS][64];
    __shared__ float sXS[KQ8_BUFS][64];
    __shared__ float sWD[KQ8_BUFS][128];
    __shared__ float sWM[KQ8_BUFS][128];

    int wB = warp_id & 1;
    int wN = warp_id >> 1;
    int rLoc = tid >> 1;
    int halfK = tid & 1;
    int row = row_base + rLoc;
    int nb = k_cols >> 8;
    const uint32_t* row_w32 = (row < m_rows) ? (const uint32_t*)(W + (size_t)row * nb * 176) : nullptr;

    KQ8_DECLARE_ACCUMS();

    auto loadSub5 = [&](int buf, int blkIdx, int gIdx, int hiIdx,
                        float dVal, float dminVal, uint32_t s0, uint32_t s1, uint32_t s2,
                        uint32_t qh0, uint32_t qh1, uint32_t qh2, uint32_t qh3,
                        uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
        int blk32 = blkIdx * 8 + gIdx * 2 + hiIdx;
        kq8_load_x_sub32(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, blk32, tid);
        if (row < m_rows) {
            if (halfK == 0) {
                float sc, mn;
                mma_scale_min_k4(2 * gIdx + hiIdx, s0, s1, s2, sc, mn);
                sWD[buf][rLoc] = dVal * sc;
                sWM[buf][rLoc] = dminVal * mn;
            }
            int shift = hiIdx * 4;
            int hbit = 2 * gIdx + hiIdx;
            int k4 = halfK * 4;
            uint32_t qs[4] = { q0, q1, q2, q3 };
            uint32_t qhs[4] = { qh0, qh1, qh2, qh3 };
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                uint32_t lo = (qs[wi] >> shift) & 0x0F0F0F0Fu;
                uint32_t hi = ((qhs[wi] >> hbit) & 0x01010101u) << 4;
                sWQ[buf][rLoc][k4 + wi] = lo | hi;
            }
        } else {
            if (halfK == 0) { sWD[buf][rLoc] = 0.0f; sWM[buf][rLoc] = 0.0f; }
            int k4 = halfK * 4;
            sWQ[buf][rLoc][k4 + 0] = 0u; sWQ[buf][rLoc][k4 + 1] = 0u;
            sWQ[buf][rLoc][k4 + 2] = 0u; sWQ[buf][rLoc][k4 + 3] = 0u;
        }
    };

    for (int blk = 0; blk < nb; blk++) {
        const uint32_t* w32 = row_w32 + (size_t)blk * 44;
        float d = 0.0f, dmin = 0.0f;
        uint32_t s0 = 0, s1 = 0, s2 = 0;
        uint32_t qh0 = 0, qh1 = 0, qh2 = 0, qh3 = 0;
        if (row < m_rows) {
            uint32_t dm_u = w32[0];
            __half2 dm_h;
            memcpy(&dm_h, &dm_u, sizeof(uint32_t));
            float2 dm_f = __half22float2(dm_h);
            d = dm_f.x; dmin = dm_f.y;
            s0 = w32[1]; s1 = w32[2]; s2 = w32[3];
            const uint32_t* qhp = w32 + 4 + halfK * 4;
            qh0 = qhp[0]; qh1 = qhp[1]; qh2 = qhp[2]; qh3 = qhp[3];
        }

        for (int g = 0; g < 4; g++) {
            uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            if (row < m_rows) {
                const uint32_t* qp = w32 + 12 + g * 8 + halfK * 4;
                q0 = qp[0]; q1 = qp[1]; q2 = qp[2]; q3 = qp[3];
            }

#ifdef __HIP_PLATFORM_AMD__
            loadSub5(0, blk, g, 0, d, dmin, s0, s1, s2, qh0, qh1, qh2, qh3, q0, q1, q2, q3);
            __syncthreads();
            KQ8_COMPUTE_SUB32_WITH_MIN(0);
            __syncthreads();
            loadSub5(0, blk, g, 1, d, dmin, s0, s1, s2, qh0, qh1, qh2, qh3, q0, q1, q2, q3);
            __syncthreads();
            KQ8_COMPUTE_SUB32_WITH_MIN(0);
            __syncthreads();
#else
            loadSub5(0, blk, g, 0, d, dmin, s0, s1, s2, qh0, qh1, qh2, qh3, q0, q1, q2, q3);
            __syncthreads();
            loadSub5(1, blk, g, 1, d, dmin, s0, s1, s2, qh0, qh1, qh2, qh3, q0, q1, q2, q3);
            KQ8_COMPUTE_SUB32_WITH_MIN(0);
            __syncthreads();
            KQ8_COMPUTE_SUB32_WITH_MIN(1);
            __syncthreads();
#endif
        }
    }

    KQ8_EPILOGUE();
}

// =========================================================================
// 3. Hardware INT8 Matrix-Core GEMM Q6_K: Y[B, M] = Q8(X[B, K]) * W[M, K]^T
// =========================================================================
__global__ void gemm_q6_k_mma_q8(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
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
    int row_base = blockIdx.x * 128;
    int t_base = blockIdx.y * 64;
    if (t_base >= batch_size || row_base >= m_rows) return;

    __shared__ uint32_t sXQ[KQ8_BUFS][64][9];
    __shared__ uint32_t sWQ[KQ8_BUFS][128][9];
    __shared__ float sXD[KQ8_BUFS][64];
    __shared__ float sXS[KQ8_BUFS][64];
    __shared__ float sWD0[KQ8_BUFS][128];
    __shared__ float sWD1[KQ8_BUFS][128];

    int wB = warp_id & 1;
    int wN = warp_id >> 1;
    int rLoc = tid >> 1;
    int halfK = tid & 1;
    int row = row_base + rLoc;
    int nb = k_cols >> 8;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 210) : nullptr;

    KQ8_DECLARE_ACCUMS();

    auto loadSub6 = [&](int buf, int blkIdx, int stepIdx, int subIdx,
                        const uint8_t* ql, const uint8_t* qh, const int8_t* sc, float dVal) {
        int blk32 = blkIdx * 8 + stepIdx * 4 + subIdx;
        kq8_load_x_sub32(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, blk32, tid);
        if (row < m_rows) {
            if (halfK == 0) {
                sWD0[buf][rLoc] = dVal * (float)sc[subIdx * 2 + 0];
                sWD1[buf][rLoc] = dVal * (float)sc[subIdx * 2 + 1];
            }
            const uint8_t* ql_ptr = ql + ((subIdx & 1) * 32) + halfK * 16;
            const uint8_t* qh_ptr = qh + halfK * 16;
            int q_shift = (subIdx >= 2) ? 4 : 0;
            int h_shift = subIdx * 2;
            int k4 = halfK * 4;
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                uint32_t ql4 = kq8_load_u32_2b(ql_ptr + wi * 4);
                uint32_t qh4 = kq8_load_u32_2b(qh_ptr + wi * 4);
                uint32_t qu = ((ql4 >> q_shift) & 0x0F0F0F0Fu) | (((qh4 >> h_shift) & 0x03030303u) << 4);
                sWQ[buf][rLoc][k4 + wi] = ((qu | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            }
        } else {
            if (halfK == 0) { sWD0[buf][rLoc] = 0.0f; sWD1[buf][rLoc] = 0.0f; }
            int k4 = halfK * 4;
            sWQ[buf][rLoc][k4 + 0] = 0u; sWQ[buf][rLoc][k4 + 1] = 0u;
            sWQ[buf][rLoc][k4 + 2] = 0u; sWQ[buf][rLoc][k4 + 3] = 0u;
        }
    };

    for (int blk = 0; blk < nb; blk++) {
        const uint8_t* bo = row_w + (size_t)blk * 210;
        float d = (row < m_rows) ? load_f16_bytes(bo + 208) : 0.0f;

        #pragma unroll
        for (int step = 0; step < 2; step++) {
            const uint8_t* ql = bo + step * 64;
            const uint8_t* qh = bo + 128 + step * 32;
            const int8_t* sc = (const int8_t*)(bo + 192 + step * 8);

#ifdef __HIP_PLATFORM_AMD__
            #pragma unroll
            for (int sub = 0; sub < 4; sub++) {
                loadSub6(0, blk, step, sub, ql, qh, sc, d);
                __syncthreads();
                KQ8_COMPUTE_SUB32_SPLIT16(0);
                __syncthreads();
            }
#else
            loadSub6(0, blk, step, 0, ql, qh, sc, d);
            __syncthreads();
            loadSub6(1, blk, step, 1, ql, qh, sc, d);
            KQ8_COMPUTE_SUB32_SPLIT16(0);
            __syncthreads();
            loadSub6(0, blk, step, 2, ql, qh, sc, d);
            KQ8_COMPUTE_SUB32_SPLIT16(1);
            __syncthreads();
            loadSub6(1, blk, step, 3, ql, qh, sc, d);
            KQ8_COMPUTE_SUB32_SPLIT16(0);
            __syncthreads();
            KQ8_COMPUTE_SUB32_SPLIT16(1);
            __syncthreads();
#endif
        }
    }

    KQ8_EPILOGUE();
}

// =========================================================================
// 4. Hardware INT8 Matrix-Core GEMM Q8_0: Y[B, M] = Q8(X[B, K]) * W[M, K]^T
// =========================================================================
__global__ void gemm_q8_0_mma_q8(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float2* __restrict__ xDS,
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
    int row_base = blockIdx.x * 128;
    int t_base = blockIdx.y * 64;
    if (t_base >= batch_size || row_base >= m_rows) return;

    __shared__ uint32_t sXQ[KQ8_BUFS][64][9];
    __shared__ uint32_t sWQ[KQ8_BUFS][128][9];
    __shared__ float sXD[KQ8_BUFS][64];
    __shared__ float sXS[KQ8_BUFS][64];
    __shared__ float sWD[KQ8_BUFS][128];

    int wB = warp_id & 1;
    int wN = warp_id >> 1;
    int rLoc = tid >> 1;
    int halfK = tid & 1;
    int row = row_base + rLoc;
    int nb = k_cols >> 5;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 34) : nullptr;

    KQ8_DECLARE_ACCUMS();

    auto loadBlk8 = [&](int buf, int blkIdx) {
        kq8_load_x_sub32(sXQ, sXD, sXS, buf, xQ, xDS, t_base, k_cols, batch_size, blkIdx, tid);
        if (row < m_rows) {
            const uint8_t* bo = row_w + (size_t)blkIdx * 34;
            if (halfK == 0) {
                sWD[buf][rLoc] = load_f16_bytes(bo);
            }
            const uint8_t* qp = bo + 2 + halfK * 16;
            int k4 = halfK * 4;
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                sWQ[buf][rLoc][k4 + wi] = kq8_load_u32_2b(qp + wi * 4);
            }
        } else {
            if (halfK == 0) sWD[buf][rLoc] = 0.0f;
            int k4 = halfK * 4;
            sWQ[buf][rLoc][k4 + 0] = 0u; sWQ[buf][rLoc][k4 + 1] = 0u;
            sWQ[buf][rLoc][k4 + 2] = 0u; sWQ[buf][rLoc][k4 + 3] = 0u;
        }
    };

#ifdef __HIP_PLATFORM_AMD__
    for (int blk = 0; blk < nb; blk++) {
        loadBlk8(0, blk);
        __syncthreads();
        KQ8_COMPUTE_SUB32_NOMIN(0);
        __syncthreads();
    }
#else
    if (nb > 0) {
        loadBlk8(0, 0);
        __syncthreads();
        int buf = 0;
        for (int blk = 0; blk < nb; blk++) {
            if (blk + 1 < nb) {
                loadBlk8(buf ^ 1, blk + 1);
            }
            KQ8_COMPUTE_SUB32_NOMIN(buf);
            __syncthreads();
            buf ^= 1;
        }
    }
#endif

    KQ8_EPILOGUE();
}

#endif

} // extern "C"

#undef KQ8_64_DECLARE_ACCUMS
#undef KQ8_64_LDMATRIX_B
#undef KQ8_64_COMPUTE_SUB32_WITH_MIN
#undef KQ8_64_COMPUTE_SUB32_NOMIN
#undef KQ8_64_COMPUTE_SUB32_SPLIT16
#undef KQ8_64_EPILOGUE
#undef KQ8_DECLARE_ACCUMS
#undef KQ8_COMPUTE_SUB32_WITH_MIN
#undef KQ8_COMPUTE_SUB32_NOMIN
#undef KQ8_COMPUTE_SUB32_SPLIT16
#undef KQ8_EPILOGUE
#ifdef __HIP_PLATFORM_AMD__
#undef KQ8_HIP_WMMA_HALF16
#endif
#undef KQ8_BUFS
