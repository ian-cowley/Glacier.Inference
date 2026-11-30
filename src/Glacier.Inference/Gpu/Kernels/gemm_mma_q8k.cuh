// Glacier.Inference Hardware INT8 Matrix-Core Prefill GEMM with Q8_K Superblock Accumulation (128x64x32 tile, 8 warps)
// Accumulates K=256 superblocks in pure INT32 registers via IMMA + IMAD before a single FP32 dequant FMA per 256 elements,
// cutting quarter-rate I2FP and per-K32 FFMA/FMUL traffic by 4x-8x on NVIDIA sm_80+ GPUs.
// Dispatch: Grid = ((m_rows + 127) / 128, (batch_size + 63) / 64, 1), Block = 256
#pragma once

#include "common.cuh"
#include "gemm_mma.cuh"

extern "C" {

// =========================================================================
// 0. Deterministic Batched Q8_K Activation Quantizer (256 elements/superblock)
//    Grid = (k_cols >> 8, batch_size, 1), Block = 256
// =========================================================================
__global__ void quantize_q8_k_batch(
    const float* __restrict__ X,
    int8_t* __restrict__ dstQ,
    float* __restrict__ dstD,
    int16_t* __restrict__ dstBsum,
    int k_cols,
    int batch_size
) {
    int blk = (int)blockIdx.x;
    int tok = (int)blockIdx.y;
    if (tok >= batch_size) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int nb256 = k_cols >> 8;

    float x = X[(size_t)tok * k_cols + (size_t)blk * 256 + tid];
    float ax = fabsf(x);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ax = fmaxf(ax, __shfl_xor_sync(0xFFFFFFFFu, ax, off));
    }

    __shared__ float sWarpMax[8];
    if (lane_id == 0) sWarpMax[warp_id] = ax;
    __syncthreads();

    if (warp_id == 0) {
        float wv = (lane_id < 8) ? sWarpMax[lane_id] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wv = fmaxf(wv, __shfl_xor_sync(0xFFFFFFFFu, wv, off));
        }
        if (lane_id == 0) sWarpMax[0] = wv;
    }
    __syncthreads();

    float amax = sWarpMax[0];
    float d = amax / 127.0f;
    float invD = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = (amax > 0.0f) ? (int)rintf(x * invD) : 0;
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    dstQ[(size_t)tok * k_cols + (size_t)blk * 256 + tid] = (int8_t)q;

    int sum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }

    if (lane_id == 0) {
        dstBsum[((size_t)tok * nb256 + blk) * 8 + warp_id] = (int16_t)sum;
        if (warp_id == 0) {
            dstD[(size_t)tok * nb256 + blk] = d;
        }
    }
}

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void kq8k_swizzle_tile(int& row_base, int& t_base) {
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

__device__ __forceinline__ void kq8k_load_x_sub32(
    uint32_t (*sXQ)[64][9],
    int buf,
    const int8_t* __restrict__ xQ,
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
}

__device__ __forceinline__ uint32_t kq8k_load_u32_2b(const uint8_t* p) {
    const uint16_t* h = (const uint16_t*)p;
    return (uint32_t)__ldg(&h[0]) | ((uint32_t)__ldg(&h[1]) << 16);
}

__device__ __forceinline__ int kq8k_dot_bsum_mn(uint4 bs, uint2 mn) {
    int m = (int)(int16_t)(bs.x & 0xFFFFu) * (int)(mn.x & 0xFFu);
    m += (int)(int16_t)(bs.x >> 16)        * (int)((mn.x >> 8) & 0xFFu);
    m += (int)(int16_t)(bs.y & 0xFFFFu)    * (int)((mn.x >> 16) & 0xFFu);
    m += (int)(int16_t)(bs.y >> 16)        * (int)((mn.x >> 24) & 0xFFu);
    m += (int)(int16_t)(bs.z & 0xFFFFu)    * (int)(mn.y & 0xFFu);
    m += (int)(int16_t)(bs.z >> 16)        * (int)((mn.y >> 8) & 0xFFu);
    m += (int)(int16_t)(bs.w & 0xFFFFu)    * (int)((mn.y >> 16) & 0xFFu);
    m += (int)(int16_t)(bs.w >> 16)        * (int)((mn.y >> 24) & 0xFFu);
    return m;
}

#define KQ8K_DECLARE_ACCUMS() \
    float acc[2][4][4]; \
    int32_t iAcc[2][4][4]; \
    _Pragma("unroll") \
    for (int m = 0; m < 2; m++) \
        for (int n = 0; n < 4; n++) \
            for (int r = 0; r < 4; r++) { \
                acc[m][n][r] = 0.0f; \
                iAcc[m][n][r] = 0; \
            }

#define KQ8K_COMPUTE_INT_WITH_MIN(SBUF, BBUF, REM) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        int a[2][4]; \
        _Pragma("unroll") \
        for (int m = 0; m < 2; m++) { \
            int tokBase = wB * 32 + m * 16; \
            a[m][0] = (int)sXQ[(SBUF)][tokBase + groupID][tInG]; \
            a[m][1] = (int)sXQ[(SBUF)][tokBase + 8 + groupID][tInG]; \
            a[m][2] = (int)sXQ[(SBUF)][tokBase + groupID][4 + tInG]; \
            a[m][3] = (int)sXQ[(SBUF)][tokBase + 8 + groupID][4 + tInG]; \
        } \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int rBase = wN * 32 + n * 8; \
            int b0 = (int)sWQ[(SBUF)][rBase + groupID][tInG]; \
            int b1 = (int)sWQ[(SBUF)][rBase + groupID][4 + tInG]; \
            int sc0 = (int)sWSc[(BBUF)][(REM)][rBase + tInG * 2]; \
            int sc1 = (int)sWSc[(BBUF)][(REM)][rBase + tInG * 2 + 1]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                int d0, d1, d2, d3; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), \
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)); \
                iAcc[m][n][0] += d0 * sc0; \
                iAcc[m][n][1] += d1 * sc1; \
                iAcc[m][n][2] += d2 * sc0; \
                iAcc[m][n][3] += d3 * sc1; \
            } \
        } \
    } while (0)

#define KQ8K_FOLD_BLK_WITH_MIN(BBUF) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        uint4 bs0[2], bs1[2]; \
        float xD0[2], xD1[2]; \
        _Pragma("unroll") \
        for (int m = 0; m < 2; m++) { \
            int tok0 = wB * 32 + m * 16 + groupID; \
            int tok1 = tok0 + 8; \
            bs0[m] = *(const uint4*)&sXBsum[(BBUF)][tok0][0]; \
            bs1[m] = *(const uint4*)&sXBsum[(BBUF)][tok1][0]; \
            xD0[m] = sXD[(BBUF)][tok0]; \
            xD1[m] = sXD[(BBUF)][tok1]; \
        } \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int r0 = wN * 32 + n * 8 + tInG * 2; \
            int r1 = r0 + 1; \
            float wD0 = sWD[(BBUF)][r0]; \
            float wD1 = sWD[(BBUF)][r1]; \
            float wM0 = sWM[(BBUF)][r0]; \
            float wM1 = sWM[(BBUF)][r1]; \
            uint2 mn0 = *(const uint2*)&sWMn[(BBUF)][r0][0]; \
            uint2 mn1 = *(const uint2*)&sWMn[(BBUF)][r1][0]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                int m00 = kq8k_dot_bsum_mn(bs0[m], mn0); \
                int m01 = kq8k_dot_bsum_mn(bs0[m], mn1); \
                int m10 = kq8k_dot_bsum_mn(bs1[m], mn0); \
                int m11 = kq8k_dot_bsum_mn(bs1[m], mn1); \
                acc[m][n][0] = fmaf((float)iAcc[m][n][0], xD0[m] * wD0, fmaf(-(float)m00, xD0[m] * wM0, acc[m][n][0])); \
                acc[m][n][1] = fmaf((float)iAcc[m][n][1], xD0[m] * wD1, fmaf(-(float)m01, xD0[m] * wM1, acc[m][n][1])); \
                acc[m][n][2] = fmaf((float)iAcc[m][n][2], xD1[m] * wD0, fmaf(-(float)m10, xD1[m] * wM0, acc[m][n][2])); \
                acc[m][n][3] = fmaf((float)iAcc[m][n][3], xD1[m] * wD1, fmaf(-(float)m11, xD1[m] * wM1, acc[m][n][3])); \
                iAcc[m][n][0] = 0; \
                iAcc[m][n][1] = 0; \
                iAcc[m][n][2] = 0; \
                iAcc[m][n][3] = 0; \
            } \
        } \
    } while (0)

#define KQ8K_COMPUTE_INT_SPLIT16(SBUF, BBUF, SUB2) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        int a[2][4]; \
        _Pragma("unroll") \
        for (int m = 0; m < 2; m++) { \
            int tokBase = wB * 32 + m * 16; \
            a[m][0] = (int)sXQ[(SBUF)][tokBase + groupID][tInG]; \
            a[m][1] = (int)sXQ[(SBUF)][tokBase + 8 + groupID][tInG]; \
            a[m][2] = (int)sXQ[(SBUF)][tokBase + groupID][4 + tInG]; \
            a[m][3] = (int)sXQ[(SBUF)][tokBase + 8 + groupID][4 + tInG]; \
        } \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int rBase = wN * 32 + n * 8; \
            int b0 = (int)sWQ[(SBUF)][rBase + groupID][tInG]; \
            int b1 = (int)sWQ[(SBUF)][rBase + groupID][4 + tInG]; \
            int sc0_0 = (int)sWSc[(BBUF)][(SUB2) * 2 + 0][rBase + tInG * 2]; \
            int sc0_1 = (int)sWSc[(BBUF)][(SUB2) * 2 + 0][rBase + tInG * 2 + 1]; \
            int sc1_0 = (int)sWSc[(BBUF)][(SUB2) * 2 + 1][rBase + tInG * 2]; \
            int sc1_1 = (int)sWSc[(BBUF)][(SUB2) * 2 + 1][rBase + tInG * 2 + 1]; \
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
                iAcc[m][n][0] += d0 * sc0_0 + e0 * sc1_0; \
                iAcc[m][n][1] += d1 * sc0_1 + e1 * sc1_1; \
                iAcc[m][n][2] += d2 * sc0_0 + e2 * sc1_0; \
                iAcc[m][n][3] += d3 * sc0_1 + e3 * sc1_1; \
            } \
        } \
    } while (0)

#define KQ8K_FOLD_BLK_NOMIN(BBUF) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        float xD0[2], xD1[2]; \
        _Pragma("unroll") \
        for (int m = 0; m < 2; m++) { \
            int tok0 = wB * 32 + m * 16 + groupID; \
            xD0[m] = sXD[(BBUF)][tok0]; \
            xD1[m] = sXD[(BBUF)][tok0 + 8]; \
        } \
        _Pragma("unroll") \
        for (int n = 0; n < 4; n++) { \
            int r0 = wN * 32 + n * 8 + tInG * 2; \
            float wD0 = sWD[(BBUF)][r0]; \
            float wD1 = sWD[(BBUF)][r0 + 1]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                acc[m][n][0] = fmaf((float)iAcc[m][n][0], xD0[m] * wD0, acc[m][n][0]); \
                acc[m][n][1] = fmaf((float)iAcc[m][n][1], xD0[m] * wD1, acc[m][n][1]); \
                acc[m][n][2] = fmaf((float)iAcc[m][n][2], xD1[m] * wD0, acc[m][n][2]); \
                acc[m][n][3] = fmaf((float)iAcc[m][n][3], xD1[m] * wD1, acc[m][n][3]); \
                iAcc[m][n][0] = 0; \
                iAcc[m][n][1] = 0; \
                iAcc[m][n][2] = 0; \
                iAcc[m][n][3] = 0; \
            } \
        } \
    } while (0)

#define KQ8K_EPILOGUE() \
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

// =========================================================================
// 1. Hardware INT8 Matrix-Core GEMM Q4_K with Q8_K Accumulation (sm_80+)
// =========================================================================
__global__ void __launch_bounds__(256, 2) gemm_q4_k_mma_q8k(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float* __restrict__ xD,
    const int16_t* __restrict__ xBsum,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    kq8k_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;   // 0..1 -> 32 tokens (2 x m16)
    int wN = warp_id >> 1;  // 0..3 -> 32 rows   (4 x n8)

    __shared__ uint32_t sXQ[2][64][9];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ uint8_t sWSc[2][8][128];
    __shared__ __align__(8) uint8_t sWMn[2][128][8];
    __shared__ __align__(16) int16_t sXBsum[2][64][8];
    __shared__ float sXD[2][64];
    __shared__ float sWD[2][128];
    __shared__ float sWM[2][128];

    int grp = tid >> 3;     // 0..31 (4 rows per group)
    int lane8 = tid & 7;    // 0..7 (32 contiguous bytes/row)
    int nb = k_cols >> 8;

    int rowH = row_base + tid;
    const size_t wRowStride32 = (size_t)nb * 36;
    const uint32_t* wHdrBase = (tid < 128 && rowH < m_rows)
        ? (const uint32_t*)(W + (size_t)rowH * wRowStride32 * 4)
        : nullptr;
    const uint32_t* wGrpBase = (const uint32_t*)(W + (size_t)(row_base + grp) * wRowStride32 * 4) + lane8;
    const size_t wStep32 = 32 * wRowStride32;

    uint32_t qv[4] = {0u, 0u, 0u, 0u};

    KQ8K_DECLARE_ACCUMS();

    auto prepSub4 = [&](int sBuf, int bBuf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int gIdx = rem >> 1;
        int hiIdx = rem & 1;

        kq8k_load_x_sub32(sXQ, sBuf, xQ, t_base, k_cols, batch_size, subGlobal, tid);

        if (rem == 0) {
            if (tid < 64) {
                if (t_base + tid < batch_size) {
                    size_t blkOff = (size_t)(t_base + tid) * nb + blkIdx;
                    sXD[bBuf][tid] = __ldg(&xD[blkOff]);
                    *(uint4*)&sXBsum[bBuf][tid][0] = __ldg((const uint4*)&xBsum[blkOff * 8]);
                } else {
                    sXD[bBuf][tid] = 0.0f;
                    *(uint4*)&sXBsum[bBuf][tid][0] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 128) {
                if (wHdrBase != nullptr) {
                    uint4 hdr = __ldg((const uint4*)(wHdrBase + (size_t)blkIdx * 36));
                    __half2 dm_h;
                    memcpy(&dm_h, &hdr.x, sizeof(uint32_t));
                    float2 dm_f = __half22float2(dm_h);
                    sWD[bBuf][tid] = dm_f.x;
                    sWM[bBuf][tid] = dm_f.y;
                    uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
                    sWSc[bBuf][0][tid] = (uint8_t)(s0 & 63u);
                    sWSc[bBuf][1][tid] = (uint8_t)((s0 >> 8) & 63u);
                    sWSc[bBuf][2][tid] = (uint8_t)((s0 >> 16) & 63u);
                    sWSc[bBuf][3][tid] = (uint8_t)((s0 >> 24) & 63u);
                    sWMn[bBuf][tid][0] = (uint8_t)(s1 & 63u);
                    sWMn[bBuf][tid][1] = (uint8_t)((s1 >> 8) & 63u);
                    sWMn[bBuf][tid][2] = (uint8_t)((s1 >> 16) & 63u);
                    sWMn[bBuf][tid][3] = (uint8_t)((s1 >> 24) & 63u);
                    #pragma unroll
                    for (int j4 = 0; j4 < 4; j4++) {
                        uint32_t b_s2 = (s2 >> (j4 * 8)) & 0xFFu;
                        uint32_t b_s0 = (s0 >> (j4 * 8)) & 0xFFu;
                        uint32_t b_s1 = (s1 >> (j4 * 8)) & 0xFFu;
                        sWSc[bBuf][4 + j4][tid] = (uint8_t)((b_s2 & 0x0Fu) | ((b_s0 >> 6) << 4));
                        sWMn[bBuf][tid][4 + j4] = (uint8_t)((b_s2 >> 4) | ((b_s1 >> 6) << 4));
                    }
                } else {
                    sWD[bBuf][tid] = 0.0f;
                    sWM[bBuf][tid] = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) sWSc[bBuf][j][tid] = 0u;
                    *(uint2*)&sWMn[bBuf][tid][0] = make_uint2(0u, 0u);
                }
            }
        }

        if (hiIdx == 0) {
            const uint32_t* p = wGrpBase + (size_t)blkIdx * 36 + 4 + gIdx * 8;
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                qv[rPass] = (row_base + grp + rPass * 32 < m_rows) ? __ldg(p + rPass * wStep32) : 0u;
            }
        }
        int shift = hiIdx * 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            sWQ[sBuf][grp + rPass * 32][lane8] = (qv[rPass] >> shift) & 0x0F0F0F0Fu;
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        prepSub4(0, 0, 0);
        __syncthreads();
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) {
                int ns = s + 1;
                prepSub4(ns & 1, (ns >> 3) & 1, ns);
            }
            int sBuf = s & 1;
            int bBuf = (s >> 3) & 1;
            int rem = s & 7;
            KQ8K_COMPUTE_INT_WITH_MIN(sBuf, bBuf, rem);
            if (rem == 7) {
                KQ8K_FOLD_BLK_WITH_MIN(bBuf);
            }
            if (s + 1 < totalSub) {
                __syncthreads();
            }
        }
    }

    KQ8K_EPILOGUE();
}

// =========================================================================
// 2. Hardware INT8 Matrix-Core GEMM Q5_K with Q8_K Accumulation (sm_80+)
// =========================================================================
__global__ void __launch_bounds__(256, 2) gemm_q5_k_mma_q8k(
    float* __restrict__ Y,
    const int8_t* __restrict__ xQ,
    const float* __restrict__ xD,
    const int16_t* __restrict__ xBsum,
    const uint8_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base, t_base;
    kq8k_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ uint32_t sXQ[2][64][9];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ uint8_t sWSc[2][8][128];
    __shared__ __align__(8) uint8_t sWMn[2][128][8];
    __shared__ __align__(16) int16_t sXBsum[2][64][8];
    __shared__ float sXD[2][64];
    __shared__ float sWD[2][128];
    __shared__ float sWM[2][128];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 8;

    int rowH = row_base + tid;
    const size_t wRowStride32 = (size_t)nb * 44;
    const uint32_t* wHdrBase = (tid < 128 && rowH < m_rows)
        ? (const uint32_t*)(W + (size_t)rowH * wRowStride32 * 4)
        : nullptr;
    const uint32_t* wGrpBase = (const uint32_t*)(W + (size_t)(row_base + grp) * wRowStride32 * 4) + lane8;
    const size_t wStep32 = 32 * wRowStride32;

    uint32_t qv[4]  = {0u, 0u, 0u, 0u};

    KQ8K_DECLARE_ACCUMS();

    auto prepSub5 = [&](int sBuf, int bBuf, int subGlobal) {
        int blkIdx = subGlobal >> 3;
        int rem = subGlobal & 7;
        int gIdx = rem >> 1;
        int hiIdx = rem & 1;

        kq8k_load_x_sub32(sXQ, sBuf, xQ, t_base, k_cols, batch_size, subGlobal, tid);

        if (rem == 0) {
            if (tid < 64) {
                if (t_base + tid < batch_size) {
                    size_t blkOff = (size_t)(t_base + tid) * nb + blkIdx;
                    sXD[bBuf][tid] = __ldg(&xD[blkOff]);
                    *(uint4*)&sXBsum[bBuf][tid][0] = __ldg((const uint4*)&xBsum[blkOff * 8]);
                } else {
                    sXD[bBuf][tid] = 0.0f;
                    *(uint4*)&sXBsum[bBuf][tid][0] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 128) {
                if (wHdrBase != nullptr) {
                    uint4 hdr = __ldg((const uint4*)(wHdrBase + (size_t)blkIdx * 44));
                    __half2 dm_h;
                    memcpy(&dm_h, &hdr.x, sizeof(uint32_t));
                    float2 dm_f = __half22float2(dm_h);
                    sWD[bBuf][tid] = dm_f.x;
                    sWM[bBuf][tid] = dm_f.y;
                    uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
                    sWSc[bBuf][0][tid] = (uint8_t)(s0 & 63u);
                    sWSc[bBuf][1][tid] = (uint8_t)((s0 >> 8) & 63u);
                    sWSc[bBuf][2][tid] = (uint8_t)((s0 >> 16) & 63u);
                    sWSc[bBuf][3][tid] = (uint8_t)((s0 >> 24) & 63u);
                    sWMn[bBuf][tid][0] = (uint8_t)(s1 & 63u);
                    sWMn[bBuf][tid][1] = (uint8_t)((s1 >> 8) & 63u);
                    sWMn[bBuf][tid][2] = (uint8_t)((s1 >> 16) & 63u);
                    sWMn[bBuf][tid][3] = (uint8_t)((s1 >> 24) & 63u);
                    #pragma unroll
                    for (int j4 = 0; j4 < 4; j4++) {
                        uint32_t b_s2 = (s2 >> (j4 * 8)) & 0xFFu;
                        uint32_t b_s0 = (s0 >> (j4 * 8)) & 0xFFu;
                        uint32_t b_s1 = (s1 >> (j4 * 8)) & 0xFFu;
                        sWSc[bBuf][4 + j4][tid] = (uint8_t)((b_s2 & 0x0Fu) | ((b_s0 >> 6) << 4));
                        sWMn[bBuf][tid][4 + j4] = (uint8_t)((b_s2 >> 4) | ((b_s1 >> 6) << 4));
                    }
                } else {
                    sWD[bBuf][tid] = 0.0f;
                    sWM[bBuf][tid] = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) sWSc[bBuf][j][tid] = 0u;
                    *(uint2*)&sWMn[bBuf][tid][0] = make_uint2(0u, 0u);
                }
            }
        }

        if (hiIdx == 0) {
            const uint32_t* pQ = wGrpBase + (size_t)blkIdx * 44 + 12 + gIdx * 8;
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                qv[rPass] = (row_base + grp + rPass * 32 < m_rows) ? __ldg(pQ + rPass * wStep32) : 0u;
            }
        }
        int shift = hiIdx * 4;
        const uint32_t* pQh = wGrpBase + (size_t)blkIdx * 44 + 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            uint32_t qh = (row_base + grp + rPass * 32 < m_rows) ? __ldg(pQh + rPass * wStep32) : 0u;
            uint32_t lo = (qv[rPass] >> shift) & 0x0F0F0F0Fu;
            uint32_t hi = ((qh >> rem) & 0x01010101u) << 4;
            sWQ[sBuf][grp + rPass * 32][lane8] = lo | hi;
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        prepSub5(0, 0, 0);
        __syncthreads();
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) {
                int ns = s + 1;
                prepSub5(ns & 1, (ns >> 3) & 1, ns);
            }
            int sBuf = s & 1;
            int bBuf = (s >> 3) & 1;
            int rem = s & 7;
            KQ8K_COMPUTE_INT_WITH_MIN(sBuf, bBuf, rem);
            if (rem == 7) {
                KQ8K_FOLD_BLK_WITH_MIN(bBuf);
            }
            if (s + 1 < totalSub) {
                __syncthreads();
            }
        }
    }

    KQ8K_EPILOGUE();
}

// =========================================================================
// 3. Hardware INT8 Matrix-Core GEMM Q6_K with Q8_K Accumulation (sm_80+)
//    Reorders subIdx within each 128-elem half as 0 -> 2 -> 1 -> 3 to reuse ql loads 2x
// =========================================================================
__global__ void __launch_bounds__(256, 2) gemm_q6_k_mma_q8k(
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
    int row_base, t_base;
    kq8k_swizzle_tile(row_base, t_base);
    if (t_base >= batch_size || row_base >= m_rows) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ uint32_t sXQ[2][64][9];
    __shared__ uint32_t sWQ[2][128][9];
    __shared__ int8_t sWSc[2][16][128];
    __shared__ float sXD[2][64];
    __shared__ float sWD[2][128];

    int grp = tid >> 3;
    int lane8 = tid & 7;
    int nb = k_cols >> 8;

    int rowH = row_base + tid;
    const size_t wRowBytes = (size_t)nb * 210;
    const uint8_t* wHdrBase = (tid < 128 && rowH < m_rows)
        ? (W + (size_t)rowH * wRowBytes)
        : nullptr;
    const uint8_t* wGrpBase = W + (size_t)(row_base + grp) * wRowBytes + lane8 * 4;
    const size_t wStepB = 32 * wRowBytes;

    uint32_t qh4[4] = {0u, 0u, 0u, 0u};
    uint32_t ql4[4] = {0u, 0u, 0u, 0u};

    KQ8K_DECLARE_ACCUMS();

    auto prepSub6 = [&](int sBuf, int bBuf, int seqIdx) {
        int blkIdx = seqIdx >> 3;
        int remOrd = seqIdx & 7;
        int stepIdx = remOrd >> 2;
        int subOrd = remOrd & 3;
        int subIdx = ((subOrd & 1) << 1) | ((subOrd & 2) >> 1); // 0 -> 2 -> 1 -> 3
        int xSubGlobal = (blkIdx << 3) | (stepIdx << 2) | subIdx;

        kq8k_load_x_sub32(sXQ, sBuf, xQ, t_base, k_cols, batch_size, xSubGlobal, tid);

        if (remOrd == 0) {
            if (tid < 64) {
                sXD[bBuf][tid] = (t_base + tid < batch_size)
                    ? __ldg(&xD[(size_t)(t_base + tid) * nb + blkIdx])
                    : 0.0f;
            }
            if (tid < 128) {
                if (wHdrBase != nullptr) {
                    const uint8_t* boH = wHdrBase + (size_t)blkIdx * 210;
                    uint16_t raw = __ldg((const uint16_t*)(boH + 208));
                    __half dh;
                    memcpy(&dh, &raw, sizeof(uint16_t));
                    sWD[bBuf][tid] = __half2float(dh);
                    const int8_t* scP = (const int8_t*)(boH + 192);
                    #pragma unroll
                    for (int k = 0; k < 16; k++) {
                        sWSc[bBuf][k][tid] = __ldg(&scP[k]);
                    }
                } else {
                    sWD[bBuf][tid] = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 16; k++) sWSc[bBuf][k][tid] = 0;
                }
            }
        }

        if (subOrd == 0) {
            const uint8_t* pQh = wGrpBase + (size_t)blkIdx * 210 + 128 + stepIdx * 32;
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                qh4[rPass] = (row_base + grp + rPass * 32 < m_rows) ? kq8k_load_u32_2b(pQh + rPass * wStepB) : 0u;
            }
        }

        if ((subOrd & 1) == 0) {
            const uint8_t* pQl = wGrpBase + (size_t)blkIdx * 210 + stepIdx * 64 + (subIdx & 1) * 32;
            #pragma unroll
            for (int rPass = 0; rPass < 4; rPass++) {
                ql4[rPass] = (row_base + grp + rPass * 32 < m_rows) ? kq8k_load_u32_2b(pQl + rPass * wStepB) : 0u;
            }
        }

        int q_shift = (subIdx >= 2) ? 4 : 0;
        int h_shift = subIdx * 2;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            uint32_t qu = ((ql4[rPass] >> q_shift) & 0x0F0F0F0Fu) | (((qh4[rPass] >> h_shift) & 0x03030303u) << 4);
            sWQ[sBuf][grp + rPass * 32][lane8] = ((qu | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
    };

    int totalSub = nb * 8;
    if (totalSub > 0) {
        prepSub6(0, 0, 0);
        __syncthreads();
        for (int s = 0; s < totalSub; s++) {
            if (s + 1 < totalSub) {
                int ns = s + 1;
                prepSub6(ns & 1, (ns >> 3) & 1, ns);
            }
            int sBuf = s & 1;
            int bBuf = (s >> 3) & 1;
            int remOrd = s & 7;
            int stepIdx = remOrd >> 2;
            int subOrd = remOrd & 3;
            int subIdx = ((subOrd & 1) << 1) | ((subOrd & 2) >> 1);
            int sub2 = (stepIdx << 2) | subIdx;
            KQ8K_COMPUTE_INT_SPLIT16(sBuf, bBuf, sub2);
            if (remOrd == 7) {
                KQ8K_FOLD_BLK_NOMIN(bBuf);
            }
            if (s + 1 < totalSub) {
                __syncthreads();
            }
        }
    }

    KQ8K_EPILOGUE();
}

#else

__global__ void gemm_q4_k_mma_q8k(
    float* __restrict__ Y, const int8_t* __restrict__ xQ, const float* __restrict__ xD, const int16_t* __restrict__ xBsum,
    const uint8_t* __restrict__ W, int k_cols, int m_rows, int batch_size, const float* __restrict__ bias, float* __restrict__ residual
) { (void)Y; (void)xQ; (void)xD; (void)xBsum; (void)W; (void)k_cols; (void)m_rows; (void)batch_size; (void)bias; (void)residual; }

__global__ void gemm_q5_k_mma_q8k(
    float* __restrict__ Y, const int8_t* __restrict__ xQ, const float* __restrict__ xD, const int16_t* __restrict__ xBsum,
    const uint8_t* __restrict__ W, int k_cols, int m_rows, int batch_size, const float* __restrict__ bias, float* __restrict__ residual
) { (void)Y; (void)xQ; (void)xD; (void)xBsum; (void)W; (void)k_cols; (void)m_rows; (void)batch_size; (void)bias; (void)residual; }

__global__ void gemm_q6_k_mma_q8k(
    float* __restrict__ Y, const int8_t* __restrict__ xQ, const float* __restrict__ xD,
    const uint8_t* __restrict__ W, int k_cols, int m_rows, int batch_size, const float* __restrict__ bias, float* __restrict__ residual
) { (void)Y; (void)xQ; (void)xD; (void)W; (void)k_cols; (void)m_rows; (void)batch_size; (void)bias; (void)residual; }

#endif

} // extern "C"

#undef KQ8K_DECLARE_ACCUMS
#undef KQ8K_COMPUTE_INT_WITH_MIN
#undef KQ8K_FOLD_BLK_WITH_MIN
#undef KQ8K_COMPUTE_INT_SPLIT16
#undef KQ8K_FOLD_BLK_NOMIN
#undef KQ8K_EPILOGUE
