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
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
}

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

#define KQ8_DECLARE_ACCUMS() \
    float acc[2][4][4]; \
    _Pragma("unroll") \
    for (int m = 0; m < 2; m++) \
        for (int n = 0; n < 4; n++) \
            for (int r = 0; r < 4; r++) \
                acc[m][n][r] = 0.0f

#define KQ8_COMPUTE_SUB32_WITH_MIN(BUF) \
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

#define KQ8_COMPUTE_SUB32_NOMIN(BUF) \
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

#define KQ8_COMPUTE_SUB32_SPLIT16(BUF) \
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
            float wD0_lo = sWD0[(BUF)][rBase + tInG * 2]; \
            float wD1_lo = sWD0[(BUF)][rBase + tInG * 2 + 1]; \
            float wD0_hi = sWD1[(BUF)][rBase + tInG * 2]; \
            float wD1_hi = sWD1[(BUF)][rBase + tInG * 2 + 1]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                int d0, d1, d2, d3; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 " \
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(b0), \
                      "r"(0), "r"(0), "r"(0), "r"(0)); \
                acc[m][n][0] = fmaf((float)d0, xD0[m] * wD0_lo, acc[m][n][0]); \
                acc[m][n][1] = fmaf((float)d1, xD0[m] * wD1_lo, acc[m][n][1]); \
                acc[m][n][2] = fmaf((float)d2, xD1[m] * wD0_lo, acc[m][n][2]); \
                acc[m][n][3] = fmaf((float)d3, xD1[m] * wD1_lo, acc[m][n][3]); \
                asm volatile( \
                    "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 " \
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a[m][2]), "r"(a[m][3]), "r"(b1), \
                      "r"(0), "r"(0), "r"(0), "r"(0)); \
                acc[m][n][0] = fmaf((float)d0, xD0[m] * wD0_hi, acc[m][n][0]); \
                acc[m][n][1] = fmaf((float)d1, xD0[m] * wD1_hi, acc[m][n][1]); \
                acc[m][n][2] = fmaf((float)d2, xD1[m] * wD0_hi, acc[m][n][2]); \
                acc[m][n][3] = fmaf((float)d3, xD1[m] * wD1_hi, acc[m][n][3]); \
            } \
        } \
    } while (0)

#define KQ8_EPILOGUE() \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        _Pragma("unroll") \
        for (int m = 0; m < 2; m++) { \
            int tok0 = t_base + wB * 32 + m * 16 + groupID; \
            int tok1 = tok0 + 8; \
            _Pragma("unroll") \
            for (int n = 0; n < 4; n++) { \
                int r0 = row_base + wN * 32 + n * 8 + tInG * 2; \
                int r1 = r0 + 1; \
                if (tok0 < batch_size) { \
                    if (r0 < m_rows) { \
                        float val = acc[m][n][0] + (bias != nullptr ? bias[r0] : 0.0f); \
                        size_t oi = (size_t)tok0 * m_rows + r0; \
                        if (residual != nullptr) residual[oi] += val; \
                        if (Y != nullptr) Y[oi] = val; \
                    } \
                    if (r1 < m_rows) { \
                        float val = acc[m][n][1] + (bias != nullptr ? bias[r1] : 0.0f); \
                        size_t oi = (size_t)tok0 * m_rows + r1; \
                        if (residual != nullptr) residual[oi] += val; \
                        if (Y != nullptr) Y[oi] = val; \
                    } \
                } \
                if (tok1 < batch_size) { \
                    if (r0 < m_rows) { \
                        float val = acc[m][n][2] + (bias != nullptr ? bias[r0] : 0.0f); \
                        size_t oi = (size_t)tok1 * m_rows + r0; \
                        if (residual != nullptr) residual[oi] += val; \
                        if (Y != nullptr) Y[oi] = val; \
                    } \
                    if (r1 < m_rows) { \
                        float val = acc[m][n][3] + (bias != nullptr ? bias[r1] : 0.0f); \
                        size_t oi = (size_t)tok1 * m_rows + r1; \
                        if (residual != nullptr) residual[oi] += val; \
                        if (Y != nullptr) Y[oi] = val; \
                    } \
                } \
            } \
        } \
    } while (0)

#elif defined(__HIP_PLATFORM_AMD__)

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

// =========================================================================
// 1. Hardware INT8 Matrix-Core GEMM Q4_K: Y[B, M] = Q8(X[B, K]) * W[M, K]^T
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
    const uint32_t* row_w32 = (row < m_rows) ? (const uint32_t*)(W + (size_t)row * nb * 144) : nullptr;

    KQ8_DECLARE_ACCUMS();

    auto loadSub = [&](int buf, int blkIdx, int gIdx, int hiIdx,
                       float dVal, float dminVal, uint32_t s0, uint32_t s1, uint32_t s2,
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
            int k4 = halfK * 4;
            sWQ[buf][rLoc][k4 + 0] = (q0 >> shift) & 0x0F0F0F0Fu;
            sWQ[buf][rLoc][k4 + 1] = (q1 >> shift) & 0x0F0F0F0Fu;
            sWQ[buf][rLoc][k4 + 2] = (q2 >> shift) & 0x0F0F0F0Fu;
            sWQ[buf][rLoc][k4 + 3] = (q3 >> shift) & 0x0F0F0F0Fu;
        } else {
            if (halfK == 0) { sWD[buf][rLoc] = 0.0f; sWM[buf][rLoc] = 0.0f; }
            int k4 = halfK * 4;
            sWQ[buf][rLoc][k4 + 0] = 0u; sWQ[buf][rLoc][k4 + 1] = 0u;
            sWQ[buf][rLoc][k4 + 2] = 0u; sWQ[buf][rLoc][k4 + 3] = 0u;
        }
    };

    for (int blk = 0; blk < nb; blk++) {
        const uint32_t* w32 = row_w32 + (size_t)blk * 36;
        float d = 0.0f, dmin = 0.0f;
        uint32_t s0 = 0, s1 = 0, s2 = 0;
        if (row < m_rows) {
            uint32_t dm_u = w32[0];
            __half2 dm_h;
            memcpy(&dm_h, &dm_u, sizeof(uint32_t));
            float2 dm_f = __half22float2(dm_h);
            d = dm_f.x; dmin = dm_f.y;
            s0 = w32[1]; s1 = w32[2]; s2 = w32[3];
        }

        for (int g = 0; g < 4; g++) {
            uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            if (row < m_rows) {
                const uint32_t* qp = w32 + 4 + g * 8 + halfK * 4;
                q0 = qp[0]; q1 = qp[1]; q2 = qp[2]; q3 = qp[3];
            }

#ifdef __HIP_PLATFORM_AMD__
            loadSub(0, blk, g, 0, d, dmin, s0, s1, s2, q0, q1, q2, q3);
            __syncthreads();
            KQ8_COMPUTE_SUB32_WITH_MIN(0);
            __syncthreads();
            loadSub(0, blk, g, 1, d, dmin, s0, s1, s2, q0, q1, q2, q3);
            __syncthreads();
            KQ8_COMPUTE_SUB32_WITH_MIN(0);
            __syncthreads();
#else
            loadSub(0, blk, g, 0, d, dmin, s0, s1, s2, q0, q1, q2, q3);
            __syncthreads();
            loadSub(1, blk, g, 1, d, dmin, s0, s1, s2, q0, q1, q2, q3);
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

} // extern "C"

#undef KQ8_DECLARE_ACCUMS
#undef KQ8_COMPUTE_SUB32_WITH_MIN
#undef KQ8_COMPUTE_SUB32_NOMIN
#undef KQ8_COMPUTE_SUB32_SPLIT16
#undef KQ8_EPILOGUE
#ifdef __HIP_PLATFORM_AMD__
#undef KQ8_HIP_WMMA_HALF16
#endif
#undef KQ8_BUFS
