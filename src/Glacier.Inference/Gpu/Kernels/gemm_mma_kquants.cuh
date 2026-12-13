// Glacier.Inference Hardware Matrix-Core Prefill GEMM for Q6_K and Q5_K (64x64x32 tile)
// Reuses MMA_DECLARE_ACCUMS / MMA_STEP_32x32x32 / MMA_EPILOGUE from gemm_mma.cuh
#pragma once

#include "common.cuh"
#include "gemm_mma.cuh"

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#define KQMMA_DECLARE_ACCUMS() \
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11; \
    wmma::fill_fragment(c00, 0.0f); \
    wmma::fill_fragment(c01, 0.0f); \
    wmma::fill_fragment(c10, 0.0f); \
    wmma::fill_fragment(c11, 0.0f)

#define KQMMA_STEP_32x32x32() \
    do { \
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1; \
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1; \
        wmma::load_matrix_sync(a0, &sX[wB * 32 + 0][0], 40); \
        wmma::load_matrix_sync(a1, &sX[wB * 32 + 16][0], 40); \
        wmma::load_matrix_sync(b0, &sW[wN * 32 + 0][0], 40); \
        wmma::load_matrix_sync(b1, &sW[wN * 32 + 16][0], 40); \
        wmma::mma_sync(c00, a0, b0, c00); \
        wmma::mma_sync(c01, a0, b1, c01); \
        wmma::mma_sync(c10, a1, b0, c10); \
        wmma::mma_sync(c11, a1, b1, c11); \
        wmma::load_matrix_sync(a0, &sX[wB * 32 + 0][16], 40); \
        wmma::load_matrix_sync(a1, &sX[wB * 32 + 16][16], 40); \
        wmma::load_matrix_sync(b0, &sW[wN * 32 + 0][16], 40); \
        wmma::load_matrix_sync(b1, &sW[wN * 32 + 16][16], 40); \
        wmma::mma_sync(c00, a0, b0, c00); \
        wmma::mma_sync(c01, a0, b1, c01); \
        wmma::mma_sync(c10, a1, b0, c10); \
        wmma::mma_sync(c11, a1, b1, c11); \
    } while (0)

#define KQMMA_STORE_TILE(frag, bOff, nOff) \
    do { \
        wmma::store_matrix_sync(sOut[warp_id], (frag), 16, wmma::mem_row_major); \
        __syncwarp(); \
        for (int idx = lane_id; idx < 256; idx += 32) { \
            int tok = t_base + wB * 32 + (bOff) + (idx >> 4); \
            int r = row_base + wN * 32 + (nOff) + (idx & 15); \
            if (tok < batch_size && r < m_rows) { \
                float val = sOut[warp_id][idx]; \
                size_t out_idx = (size_t)tok * m_rows + r; \
                if (bias != nullptr) val += bias[r]; \
                if (residual != nullptr) residual[out_idx] += val; \
                if (Y != nullptr) Y[out_idx] = val; \
            } \
        } \
        __syncwarp(); \
    } while (0)

#define KQMMA_EPILOGUE() \
    do { \
        KQMMA_STORE_TILE(c00, 0, 0); \
        KQMMA_STORE_TILE(c01, 0, 16); \
        KQMMA_STORE_TILE(c10, 16, 0); \
        KQMMA_STORE_TILE(c11, 16, 16); \
    } while (0)
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
#define KQMMA_DECLARE_ACCUMS() mma_float8_t c00 = {0}, c01 = {0}, c10 = {0}, c11 = {0}
#define KQMMA_STEP_32x32x32() mma_hip_step_32x32x32(sX, sW, wB, wN, lane_id, c00, c01, c10, c11)
#define KQMMA_EPILOGUE() \
    do { \
        mma_hip_store_tile(c00, 0, 0, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
        mma_hip_store_tile(c01, 0, 16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
        mma_hip_store_tile(c10, 16, 0, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
        mma_hip_store_tile(c11, 16, 16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
    } while (0)
#else
#define KQMMA_DECLARE_ACCUMS() float s_acc[32] = {0}
#define KQMMA_STEP_32x32x32() \
    do { \
        int rLocal = wN * 32 + lane_id; \
        for (int k = 0; k < 32; k++) { \
            float wv = mma_h2f(sW[rLocal][k]); \
            for (int tt = 0; tt < 32; tt++) { \
                s_acc[tt] = fmaf(mma_h2f(sX[wB * 32 + tt][k]), wv, s_acc[tt]); \
            } \
        } \
    } while (0)
#define KQMMA_EPILOGUE() \
    do { \
        int rOut = row_base + wN * 32 + lane_id; \
        if (rOut < m_rows) { \
            float bVal = (bias != nullptr) ? bias[rOut] : 0.0f; \
            for (int tt = 0; tt < 32; tt++) { \
                int tok = t_base + wB * 32 + tt; \
                if (tok < batch_size) { \
                    float val = s_acc[tt] + bVal; \
                    size_t out_idx = (size_t)tok * m_rows + rOut; \
                    if (residual != nullptr) residual[out_idx] += val; \
                    if (Y != nullptr) Y[out_idx] = val; \
                } \
            } \
        } \
    } while (0)
#endif

extern "C" {

__device__ __forceinline__ uint32_t mma_load_u32_2b(const uint8_t* p) {
    const uint16_t* h = (const uint16_t*)p;
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
}

// =========================================================================
// 1. Tensor Core GEMM Q6_K: Y[B, M] = X[B, K] * W[M, K]^T (+ bias / residual)
//    Dispatch: Grid = ((m_rows + 63) / 64, (batch_size + 63) / 64, 1), Block = 128
// =========================================================================
__global__ void gemm_q6_k_mma(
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
    int row_base = blockIdx.x * 64;
    int t_base = blockIdx.y * 64;
    if (t_base >= batch_size || row_base >= m_rows) return;

    __shared__ mma_half_t sX[64][40];
    __shared__ mma_half_t sW[64][40];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ float sOut[4][256];
#endif

    int wB = warp_id & 1;
    int wN = warp_id >> 1;
    int rLoc = tid >> 1;
    int halfK = tid & 1;
    int row = row_base + rLoc;
    int nb = k_cols >> 8;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 210) : nullptr;

    KQMMA_DECLARE_ACCUMS();

    for (int blk = 0; blk < nb; blk++) {
        const uint8_t* bo = row_w + (size_t)blk * 210;
        float d = (row < m_rows) ? load_f16_bytes(bo + 208) : 0.0f;

        #pragma unroll
        for (int step = 0; step < 2; step++) {
            const uint8_t* ql = bo + step * 64;
            const uint8_t* qh = bo + 128 + step * 32;
            const int8_t* sc = (const int8_t*)(bo + 192 + step * 8);

            #pragma unroll
            for (int sub = 0; sub < 4; sub++) {
                mma_load_x_tile_64x32(sX, X, t_base, k_cols, batch_size, blk * 256 + step * 128 + sub * 32, tid);
                if (row < m_rows) {
                    float dl = d * (float)sc[sub * 2 + halfK];
                    const uint8_t* ql_ptr = ql + ((sub & 1) * 32) + halfK * 16;
                    const uint8_t* qh_ptr = qh + halfK * 16;
                    int q_shift = (sub >= 2) ? 4 : 0;
                    int h_shift = sub * 2;
                    #pragma unroll
                    for (int wi = 0; wi < 4; wi++) {
                        uint32_t ql4 = mma_load_u32_2b(ql_ptr + wi * 4);
                        uint32_t qh4 = mma_load_u32_2b(qh_ptr + wi * 4);
                        int kOff = halfK * 16 + wi * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; k++) {
                            int bsh = k * 8;
                            int q_val = (int)(((ql4 >> (bsh + q_shift)) & 0x0Fu) | (((qh4 >> (bsh + h_shift)) & 0x03u) << 4)) - 32;
                            sW[rLoc][kOff + k] = mma_f2h(dl * (float)q_val);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 16; k++) sW[rLoc][halfK * 16 + k] = mma_f2h(0.0f);
                }
                __syncthreads();
                KQMMA_STEP_32x32x32();
                __syncthreads();
            }
        }
    }

    KQMMA_EPILOGUE();
}

// =========================================================================
// 2. Tensor Core GEMM Q5_K: Y[B, M] = X[B, K] * W[M, K]^T (+ bias / residual)
//    Dispatch: Grid = ((m_rows + 63) / 64, (batch_size + 63) / 64, 1), Block = 128
// =========================================================================
__global__ void gemm_q5_k_mma(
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
    int row_base = blockIdx.x * 64;
    int t_base = blockIdx.y * 64;
    if (t_base >= batch_size || row_base >= m_rows) return;

    __shared__ mma_half_t sX[64][40];
    __shared__ mma_half_t sW[64][40];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ float sOut[4][256];
#endif

    int wB = warp_id & 1;
    int wN = warp_id >> 1;
    int rLoc = tid >> 1;
    int halfK = tid & 1;
    int row = row_base + rLoc;
    int nb = k_cols >> 8;
    const uint32_t* row_w32 = (row < m_rows) ? (const uint32_t*)(W + (size_t)row * nb * 176) : nullptr;

    KQMMA_DECLARE_ACCUMS();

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
            d = dm_f.x;
            dmin = dm_f.y;
            s0 = w32[1];
            s1 = w32[2];
            s2 = w32[3];
            const uint32_t* qhp = w32 + 4 + halfK * 4;
            qh0 = qhp[0]; qh1 = qhp[1]; qh2 = qhp[2]; qh3 = qhp[3];
        }

        for (int g = 0; g < 4; g++) {
            uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            if (row < m_rows) {
                const uint32_t* qp = w32 + 12 + g * 8 + halfK * 4;
                q0 = qp[0]; q1 = qp[1]; q2 = qp[2]; q3 = qp[3];
            }

            // Step hi = 0
            mma_load_x_tile_64x32(sX, X, t_base, k_cols, batch_size, blk * 256 + g * 64, tid);
            if (row < m_rows) {
                float sc, mn;
                mma_scale_min_k4(2 * g, s0, s1, s2, sc, mn);
                float dl = d * sc, ml = dmin * mn;
                uint32_t qs[4] = { q0, q1, q2, q3 };
                uint32_t qhs[4] = { qh0, qh1, qh2, qh3 };
                int hbit = 2 * g;
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint32_t q = qs[wi];
                    uint32_t qh = qhs[wi];
                    int kOff = halfK * 16 + wi * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int bsh = k * 8;
                        int qv = (int)(((q >> bsh) & 15u) | (((qh >> (bsh + hbit)) & 1u) << 4));
                        sW[rLoc][kOff + k] = mma_f2h(dl * (float)qv - ml);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 16; k++) sW[rLoc][halfK * 16 + k] = mma_f2h(0.0f);
            }
            __syncthreads();
            KQMMA_STEP_32x32x32();
            __syncthreads();

            // Step hi = 1
            mma_load_x_tile_64x32(sX, X, t_base, k_cols, batch_size, blk * 256 + g * 64 + 32, tid);
            if (row < m_rows) {
                float sc, mn;
                mma_scale_min_k4(2 * g + 1, s0, s1, s2, sc, mn);
                float dl = d * sc, ml = dmin * mn;
                uint32_t qs[4] = { q0, q1, q2, q3 };
                uint32_t qhs[4] = { qh0, qh1, qh2, qh3 };
                int hbit = 2 * g + 1;
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint32_t q = qs[wi];
                    uint32_t qh = qhs[wi];
                    int kOff = halfK * 16 + wi * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int bsh = k * 8;
                        int qv = (int)(((q >> (bsh + 4)) & 15u) | (((qh >> (bsh + hbit)) & 1u) << 4));
                        sW[rLoc][kOff + k] = mma_f2h(dl * (float)qv - ml);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 16; k++) sW[rLoc][halfK * 16 + k] = mma_f2h(0.0f);
            }
            __syncthreads();
            KQMMA_STEP_32x32x32();
            __syncthreads();
        }
    }

    KQMMA_EPILOGUE();
}

} // extern "C"

#undef KQMMA_DECLARE_ACCUMS
#undef KQMMA_STEP_32x32x32
#undef KQMMA_STORE_TILE
#undef KQMMA_EPILOGUE
