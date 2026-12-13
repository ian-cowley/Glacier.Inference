// Glacier.Inference Hardware Matrix-Core Prefill GEMM (64x64x32):
//   - NVIDIA CUDA sm_75+: nvcuda::wmma 16x16x16 FP16 -> FP32
//   - AMD RDNA 3.5 gfx1150 HIP Wave32: __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
//   - Pre-sm_75 / Host fallback: scalar warp loop
// Signature matches gemm_batch.cuh: (Y, X, W, k_cols, m_rows, batch_size, bias, residual)
#pragma once

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#include <mma.h>
using namespace nvcuda;
#endif

#ifdef __HIP_PLATFORM_AMD__
typedef _Float16 mma_half_t;
typedef _Float16 mma_half16_t __attribute__((ext_vector_type(16)));
typedef float mma_float8_t __attribute__((ext_vector_type(8)));
typedef int mma_i32x4_t __attribute__((ext_vector_type(4)));
typedef int mma_i32x8_t __attribute__((ext_vector_type(8)));
__device__ __forceinline__ mma_half_t mma_f2h(float v) {
    float c = fminf(fmaxf(v, -65504.0f), 65504.0f);
    return (mma_half_t)c;
}
__device__ __forceinline__ float mma_h2f(mma_half_t v) {
    return (float)v;
}
#else
typedef __half mma_half_t;
__device__ __forceinline__ __half mma_f2h(float v) {
    float c = fminf(fmaxf(v, -65504.0f), 65504.0f);
    return __float2half(c);
}
__device__ __forceinline__ float mma_h2f(__half v) {
    return __half2float(v);
}
#endif

__device__ __forceinline__ void mma_load_x_tile_64x32(
    mma_half_t (&sX)[64][40],
    const float* __restrict__ X,
    int t_base,
    int k_cols,
    int batch_size,
    int kBase,
    int tid
) {
    int tok0 = tid >> 3;          // 0..15
    int c4 = (tid & 7) << 2;      // 0,4,..,28
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        int tok = tok0 + s * 16;
        float4 xf = (t_base + tok < batch_size)
            ? *((const float4*)(X + (size_t)(t_base + tok) * k_cols + kBase + c4))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sX[tok][c4 + 0] = mma_f2h(xf.x);
        sX[tok][c4 + 1] = mma_f2h(xf.y);
        sX[tok][c4 + 2] = mma_f2h(xf.z);
        sX[tok][c4 + 3] = mma_f2h(xf.w);
    }
}

__device__ __forceinline__ void mma_scale_min_k4(int j, uint32_t s0, uint32_t s1, uint32_t s2, float& sc, float& mn) {
    auto sb = [&](int idx) -> uint32_t {
        uint32_t w = (idx < 4) ? s0 : ((idx < 8) ? s1 : s2);
        return (w >> ((idx & 3) * 8)) & 0xFFu;
    };
    if (j < 4) {
        sc = (float)(sb(j) & 63u);
        mn = (float)(sb(j + 4) & 63u);
    } else {
        sc = (float)((sb(j + 4) & 0x0Fu) | ((sb(j - 4) >> 6) << 4));
        mn = (float)((sb(j + 4) >> 4) | ((sb(j) >> 6) << 4));
    }
}

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

#define MMA_DECLARE_ACCUMS() \
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11; \
    wmma::fill_fragment(c00, 0.0f); \
    wmma::fill_fragment(c01, 0.0f); \
    wmma::fill_fragment(c10, 0.0f); \
    wmma::fill_fragment(c11, 0.0f)

#define MMA_STEP_32x32x32() \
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

#define MMA_STORE_TILE(frag, bOff, nOff) \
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

#define MMA_EPILOGUE() \
    do { \
        MMA_STORE_TILE(c00, 0, 0); \
        MMA_STORE_TILE(c01, 0, 16); \
        MMA_STORE_TILE(c10, 16, 0); \
        MMA_STORE_TILE(c11, 16, 16); \
    } while (0)

#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA

__device__ __forceinline__ void mma_hip_step_32x32x32(
    const mma_half_t (&sX)[64][40],
    const mma_half_t (&sW)[64][40],
    int wB,
    int wN,
    int lane_id,
    mma_float8_t& c00,
    mma_float8_t& c01,
    mma_float8_t& c10,
    mma_float8_t& c11
) {
    int idx16 = lane_id & 15;
    mma_half16_t a0, a1, b0, b1;
    #pragma unroll
    for (int k = 0; k < 16; k++) {
        a0[k] = sX[wB * 32 + idx16][k];
        a1[k] = sX[wB * 32 + 16 + idx16][k];
        b0[k] = sW[wN * 32 + idx16][k];
        b1[k] = sW[wN * 32 + 16 + idx16][k];
    }
    c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
    c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
    c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
    #pragma unroll
    for (int k = 0; k < 16; k++) {
        a0[k] = sX[wB * 32 + idx16][16 + k];
        a1[k] = sX[wB * 32 + 16 + idx16][16 + k];
        b0[k] = sW[wN * 32 + idx16][16 + k];
        b1[k] = sW[wN * 32 + 16 + idx16][16 + k];
    }
    c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
    c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
    c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
}

__device__ __forceinline__ void mma_hip_store_tile(
    const mma_float8_t& frag,
    int bOff,
    int nOff,
    int t_base,
    int row_base,
    int wB,
    int wN,
    int lane_id,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual,
    float* __restrict__ Y
) {
    int idx16 = lane_id & 15;
    int halfW = lane_id >> 4;
    int r = row_base + wN * 32 + nOff + idx16;
    if (r < m_rows) {
        float bVal = (bias != nullptr) ? bias[r] : 0.0f;
        #pragma unroll
        for (int rr = 0; rr < 8; rr++) {
            int tok = t_base + wB * 32 + bOff + rr * 2 + halfW;
            if (tok < batch_size) {
                float val = frag[rr] + bVal;
                size_t out_idx = (size_t)tok * m_rows + r;
                if (residual != nullptr) residual[out_idx] += val;
                if (Y != nullptr) Y[out_idx] = val;
            }
        }
    }
}

#define MMA_DECLARE_ACCUMS() \
    mma_float8_t c00 = {0}, c01 = {0}, c10 = {0}, c11 = {0}

#define MMA_STEP_32x32x32() \
    mma_hip_step_32x32x32(sX, sW, wB, wN, lane_id, c00, c01, c10, c11)

#define MMA_EPILOGUE() \
    do { \
        mma_hip_store_tile(c00, 0, 0, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
        mma_hip_store_tile(c01, 0, 16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
        mma_hip_store_tile(c10, 16, 0, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
        mma_hip_store_tile(c11, 16, 16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y); \
    } while (0)

#else

#define MMA_DECLARE_ACCUMS() \
    float s_acc[32] = {0}

#define MMA_STEP_32x32x32() \
    do { \
        int rLocal = wN * 32 + lane_id; \
        for (int k = 0; k < 32; k++) { \
            float wv = mma_h2f(sW[rLocal][k]); \
            for (int tt = 0; tt < 32; tt++) { \
                s_acc[tt] = fmaf(mma_h2f(sX[wB * 32 + tt][k]), wv, s_acc[tt]); \
            } \
        } \
    } while (0)

#define MMA_EPILOGUE() \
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

__global__ void gemm_ggml_q2_0_mma(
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
    int nb = k_cols >> 6;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 18) : nullptr;

    MMA_DECLARE_ACCUMS();

    for (int blk = 0; blk < nb; blk++) {
        const uint8_t* bo = row_w + (size_t)blk * 18;
        float d = (row < m_rows) ? __half2float(*(const __half*)bo) : 0.0f;

        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            mma_load_x_tile_64x32(sX, X, t_base, k_cols, batch_size, blk * 64 + sub * 32, tid);
            if (row < m_rows) {
                const uint8_t* qp = bo + 2 + sub * 8 + halfK * 4;
                #pragma unroll
                for (int bi = 0; bi < 4; bi++) {
                    uint8_t qb = qp[bi];
                    int kOff = halfK * 16 + bi * 4;
                    sW[rLoc][kOff + 0] = mma_f2h(d * (float)((int)(qb & 3u) - 1));
                    sW[rLoc][kOff + 1] = mma_f2h(d * (float)((int)((qb >> 2) & 3u) - 1));
                    sW[rLoc][kOff + 2] = mma_f2h(d * (float)((int)((qb >> 4) & 3u) - 1));
                    sW[rLoc][kOff + 3] = mma_f2h(d * (float)((int)((qb >> 6) & 3u) - 1));
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 16; k++) sW[rLoc][halfK * 16 + k] = mma_f2h(0.0f);
            }
            __syncthreads();
            MMA_STEP_32x32x32();
            __syncthreads();
        }
    }

    MMA_EPILOGUE();
}

__global__ void gemm_q4_k_mma(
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
    const uint32_t* row_w32 = (row < m_rows) ? (const uint32_t*)(W + (size_t)row * nb * 144) : nullptr;

    MMA_DECLARE_ACCUMS();

    for (int blk = 0; blk < nb; blk++) {
        const uint32_t* w32 = row_w32 + (size_t)blk * 36;
        float d = 0.0f, dmin = 0.0f;
        uint32_t s0 = 0, s1 = 0, s2 = 0;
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
        }

        for (int g = 0; g < 4; g++) {
            uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            if (row < m_rows) {
                const uint32_t* qp = w32 + 4 + g * 8 + halfK * 4;
                q0 = qp[0]; q1 = qp[1]; q2 = qp[2]; q3 = qp[3];
            }

            // Step hi = 0: low nibbles
            mma_load_x_tile_64x32(sX, X, t_base, k_cols, batch_size, blk * 256 + g * 64, tid);
            if (row < m_rows) {
                float sc, mn;
                mma_scale_min_k4(2 * g, s0, s1, s2, sc, mn);
                float dl = d * sc, ml = dmin * mn;
                uint32_t qs[4] = { q0, q1, q2, q3 };
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint32_t q = qs[wi];
                    int kOff = halfK * 16 + wi * 4;
                    sW[rLoc][kOff + 0] = mma_f2h(dl * (float)(q & 15u) - ml);
                    sW[rLoc][kOff + 1] = mma_f2h(dl * (float)((q >> 8) & 15u) - ml);
                    sW[rLoc][kOff + 2] = mma_f2h(dl * (float)((q >> 16) & 15u) - ml);
                    sW[rLoc][kOff + 3] = mma_f2h(dl * (float)((q >> 24) & 15u) - ml);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 16; k++) sW[rLoc][halfK * 16 + k] = mma_f2h(0.0f);
            }
            __syncthreads();
            MMA_STEP_32x32x32();
            __syncthreads();

            // Step hi = 1: high nibbles (reuses q0..q3 in registers)
            mma_load_x_tile_64x32(sX, X, t_base, k_cols, batch_size, blk * 256 + g * 64 + 32, tid);
            if (row < m_rows) {
                float sc, mn;
                mma_scale_min_k4(2 * g + 1, s0, s1, s2, sc, mn);
                float dl = d * sc, ml = dmin * mn;
                uint32_t qs[4] = { q0, q1, q2, q3 };
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint32_t q = qs[wi];
                    int kOff = halfK * 16 + wi * 4;
                    sW[rLoc][kOff + 0] = mma_f2h(dl * (float)((q >> 4) & 15u) - ml);
                    sW[rLoc][kOff + 1] = mma_f2h(dl * (float)((q >> 12) & 15u) - ml);
                    sW[rLoc][kOff + 2] = mma_f2h(dl * (float)((q >> 20) & 15u) - ml);
                    sW[rLoc][kOff + 3] = mma_f2h(dl * (float)((q >> 28) & 15u) - ml);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 16; k++) sW[rLoc][halfK * 16 + k] = mma_f2h(0.0f);
            }
            __syncthreads();
            MMA_STEP_32x32x32();
            __syncthreads();
        }
    }

    MMA_EPILOGUE();
}

// Hardware INT8 Matrix-Core 128x64x64 (8-warp) GEMM for GgmlQ2_0 + SoA Q8_64 activations (xQ, xD):
//   - CUDA sm_80+: ptx mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
//   - HIP gfx1150: __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32
//   - Pre-sm_80 (sm_75 / PTX JIT): glacier_dp4a register-tiled fallback
// Dispatch: Grid = ((m_rows + 127) / 128, (batch_size + 63) / 64, 1), Block = 256
__device__ __forceinline__ uint32_t q2_ldg_u32(const uint32_t* p) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint16_t q2_ldg_u16(const uint16_t* p) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

__global__ void
#ifdef __HIP_PLATFORM_AMD__
__launch_bounds__(256, 3)
#else
__launch_bounds__(256, 2)
#endif
gemm_ggml_q2_0_mma_q8(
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

    // L2-friendly CTA tile swizzle across M (rows) & N (tokens)
    int row_base, t_base;
    {
        int pid_m = (int)blockIdx.x;
        int pid_n = (int)blockIdx.y;
        int num_pid_m = (int)gridDim.x;
        int num_pid_n = (int)gridDim.y;
        int GROUP_M = (num_pid_n >= 4) ? 2 : 4;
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
    if (t_base >= batch_size || row_base >= m_rows) return;

#ifdef __HIP_PLATFORM_AMD__
    __shared__ uint32_t sXQ[1][64][17];               // 4,352 B
    __shared__ uint32_t sWQ[1][128][17];              // 8,704 B
    __shared__ float sXD[1][64];                      // 256 B
    __shared__ float sWD[1][128];                     // 512 B
    __shared__ __align__(4) uint16_t sRawW[128][36];  // 9,216 B (23,040 B total LDS -> 8 waves/SIMD)
#else
    // Dynamic SMEM: 2-stage double buffer (29,184 B -> 2 CTAs/SM guaranteed on sm_86 with carveout=100)
    // sXQ uses [2][64][20] (80B/row) so every token row is 16B-aligned for cp.async.cg with 0 bank conflicts.
    extern __shared__ __align__(16) uint8_t q2_smem[];
    uint32_t (*sXQ)[64][20]  = reinterpret_cast<uint32_t (*)[64][20]>(q2_smem);           // 10,240 B
    uint32_t (*sWQ)[128][17] = reinterpret_cast<uint32_t (*)[128][17]>(q2_smem + 10240);  // 17,408 B
    float    (*sXD)[64]      = reinterpret_cast<float (*)[64]>(q2_smem + 27648);          // 512 B
    float    (*sWD)[128]     = reinterpret_cast<float (*)[128]>(q2_smem + 28160);         // 1,024 B
#endif

    int wB = warp_id & 1;   // 0..1 (32 tokens/warp -> 64 tokens total)
    int wN = warp_id >> 1;  // 0..3 (32 rows/warp -> 128 rows total)
    int rLoc = tid >> 1;    // 0..127
    int halfK = tid & 1;    // 0..1
    int row = row_base + rLoc;
    int nb = k_cols >> 6;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 18) : nullptr;

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float acc[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        for (int n = 0; n < 4; n++)
            for (int r = 0; r < 4; r++)
                acc[m][n][r] = 0.0f;
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    mma_float8_t c00 = {0}, c01 = {0}, c10 = {0}, c11 = {0};
#else
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;
#endif

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define GEMM_MMA_Q8_BODY(BUF)                                                                   \
    do {                                                                                        \
        int groupID = lane_id >> 2;                                                             \
        int tInG = lane_id & 3;                                                                 \
        int a[2][8];                                                                            \
        float xD0[2], xD1[2];                                                                   \
        _Pragma("unroll")                                                                       \
        for (int m = 0; m < 2; m++) {                                                           \
            int tokBase = wB * 32 + m * 16;                                                     \
            a[m][0] = (int)sXQ[(BUF)][tokBase + groupID][tInG];                                 \
            a[m][1] = (int)sXQ[(BUF)][tokBase + 8 + groupID][tInG];                             \
            a[m][2] = (int)sXQ[(BUF)][tokBase + groupID][4 + tInG];                             \
            a[m][3] = (int)sXQ[(BUF)][tokBase + 8 + groupID][4 + tInG];                         \
            a[m][4] = (int)sXQ[(BUF)][tokBase + groupID][8 + tInG];                             \
            a[m][5] = (int)sXQ[(BUF)][tokBase + 8 + groupID][8 + tInG];                         \
            a[m][6] = (int)sXQ[(BUF)][tokBase + groupID][12 + tInG];                            \
            a[m][7] = (int)sXQ[(BUF)][tokBase + 8 + groupID][12 + tInG];                        \
            xD0[m] = sXD[(BUF)][tokBase + groupID];                                             \
            xD1[m] = sXD[(BUF)][tokBase + 8 + groupID];                                         \
        }                                                                                       \
        _Pragma("unroll")                                                                       \
        for (int n = 0; n < 4; n++) {                                                           \
            int rBase = wN * 32 + n * 8;                                                        \
            int b0 = (int)sWQ[(BUF)][rBase + groupID][tInG];                                    \
            int b1 = (int)sWQ[(BUF)][rBase + groupID][4 + tInG];                                \
            int b2 = (int)sWQ[(BUF)][rBase + groupID][8 + tInG];                                \
            int b3 = (int)sWQ[(BUF)][rBase + groupID][12 + tInG];                               \
            float wD0 = sWD[(BUF)][rBase + tInG * 2];                                           \
            float wD1 = sWD[(BUF)][rBase + tInG * 2 + 1];                                       \
            _Pragma("unroll")                                                                   \
            for (int m = 0; m < 2; m++) {                                                       \
                int d0, d1, d2, d3;                                                             \
                asm volatile(                                                                   \
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "                          \
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"     \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)                                    \
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),                   \
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));                        \
                asm volatile(                                                                   \
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "                          \
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"     \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)                                    \
                    : "r"(a[m][4]), "r"(a[m][5]), "r"(a[m][6]), "r"(a[m][7]),                   \
                      "r"(b2), "r"(b3), "r"(d0), "r"(d1), "r"(d2), "r"(d3));                    \
                acc[m][n][0] = fmaf((float)d0, xD0[m] * wD0, acc[m][n][0]);                     \
                acc[m][n][1] = fmaf((float)d1, xD0[m] * wD1, acc[m][n][1]);                     \
                acc[m][n][2] = fmaf((float)d2, xD1[m] * wD0, acc[m][n][2]);                     \
                acc[m][n][3] = fmaf((float)d3, xD1[m] * wD1, acc[m][n][3]);                     \
            }                                                                                   \
        }                                                                                       \
    } while (0)
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
#define GEMM_MMA_Q8_BODY(BUF)                                                                   \
    do {                                                                                        \
        int idx16 = lane_id & 15;                                                               \
        int halfW = lane_id >> 4;                                                               \
        mma_i32x8_t ci00 = {0}, ci01 = {0}, ci10 = {0}, ci11 = {0};                             \
        _Pragma("nounroll")                                                                     \
        for (int kp = 0; kp < 4; kp++) {                                                        \
            int kwBase = kp * 4;                                                                \
            mma_i32x4_t a0, a1, b0, b1;                                                         \
            _Pragma("unroll")                                                                   \
            for (int kw = 0; kw < 4; kw++) {                                                    \
                a0[kw] = (int)sXQ[(BUF)][wB * 32 + 0  + idx16][kwBase + kw];                    \
                a1[kw] = (int)sXQ[(BUF)][wB * 32 + 16 + idx16][kwBase + kw];                    \
                b0[kw] = (int)sWQ[(BUF)][wN * 32 + 0  + idx16][kwBase + kw];                    \
                b1[kw] = (int)sWQ[(BUF)][wN * 32 + 16 + idx16][kwBase + kw];                    \
            }                                                                                   \
            ci00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci00, false); \
            ci01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, ci01, false); \
            ci10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, ci10, false); \
            ci11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci11, false); \
        }                                                                                       \
        float wd0 = sWD[(BUF)][wN * 32 + 0  + idx16];                                           \
        float wd1 = sWD[(BUF)][wN * 32 + 16 + idx16];                                           \
        _Pragma("unroll")                                                                       \
        for (int rr = 0; rr < 8; rr++) {                                                        \
            float xd0 = sXD[(BUF)][wB * 32 + 0  + rr * 2 + halfW];                              \
            float xd1 = sXD[(BUF)][wB * 32 + 16 + rr * 2 + halfW];                              \
            c00[rr] = fmaf((float)ci00[rr], xd0 * wd0, c00[rr]);                                \
            c01[rr] = fmaf((float)ci01[rr], xd0 * wd1, c01[rr]);                                \
            c10[rr] = fmaf((float)ci10[rr], xd1 * wd0, c10[rr]);                                \
            c11[rr] = fmaf((float)ci11[rr], xd1 * wd1, c11[rr]);                                \
        }                                                                                       \
    } while (0)
#else
#define GEMM_MMA_Q8_BODY(BUF)                                                                   \
    do {                                                                                        \
        int rLocal = wN * 32 + lane_id;                                                         \
        float wd = sWD[(BUF)][rLocal];                                                          \
        int wv[16];                                                                             \
        _Pragma("unroll")                                                                       \
        for (int kw = 0; kw < 16; kw++) wv[kw] = (int)sWQ[(BUF)][rLocal][kw];                   \
        for (int tt = 0; tt < 32; tt++) {                                                       \
            int tLocal = wB * 32 + tt;                                                          \
            int isum = 0;                                                                       \
            _Pragma("unroll")                                                                   \
            for (int kw = 0; kw < 16; kw++) {                                                   \
                isum = glacier_dp4a(wv[kw], (int)sXQ[(BUF)][tLocal][kw], isum);                 \
            }                                                                                   \
            acc[tt] = fmaf((float)isum, sXD[(BUF)][tLocal] * wd, acc[tt]);                      \
        }                                                                                       \
    } while (0)
#endif

    int tokLoad = tid >> 2; // 0..63
    int w4Load = (tid & 3) << 2;
    bool aligned4 = ((nb & 1) == 0) && (((uintptr_t)W & 3u) == 0);

#ifndef __HIP_PLATFORM_AMD__
    uint32_t w_lo = 0u, w_hi = 0u;
    uint16_t w_d = 0u;

    auto fetch_w = [&](int blk) {
        if (row < m_rows) {
            const uint8_t* bo = row_w + (size_t)blk * 18;
            if (aligned4) {
                if ((blk & 1) == 0) {
                    if (halfK == 0) {
                        uint32_t a0 = q2_ldg_u32((const uint32_t*)(bo + 0));
                        uint32_t a1 = q2_ldg_u32((const uint32_t*)(bo + 4));
                        uint16_t a2 = q2_ldg_u16((const uint16_t*)(bo + 8));
                        w_d  = (uint16_t)(a0 & 0xFFFFu);
                        w_lo = (a0 >> 16) | (a1 << 16);
                        w_hi = (a1 >> 16) | ((uint32_t)a2 << 16);
                    } else {
                        uint16_t b0 = q2_ldg_u16((const uint16_t*)(bo + 10));
                        uint32_t b1 = q2_ldg_u32((const uint32_t*)(bo + 12));
                        uint16_t b2 = q2_ldg_u16((const uint16_t*)(bo + 16));
                        w_lo = (uint32_t)b0 | (b1 << 16);
                        w_hi = (b1 >> 16) | ((uint32_t)b2 << 16);
                    }
                } else {
                    if (halfK == 0) {
                        w_d  = q2_ldg_u16((const uint16_t*)(bo + 0));
                        w_lo = q2_ldg_u32((const uint32_t*)(bo + 2));
                        w_hi = q2_ldg_u32((const uint32_t*)(bo + 6));
                    } else {
                        w_lo = q2_ldg_u32((const uint32_t*)(bo + 10));
                        w_hi = q2_ldg_u32((const uint32_t*)(bo + 14));
                    }
                }
            } else {
                w_d = (halfK == 0) ? q2_ldg_u16((const uint16_t*)bo) : 0u;
                const uint16_t* qp = (const uint16_t*)(bo + 2 + halfK * 8);
                w_lo = (uint32_t)q2_ldg_u16(&qp[0]) | ((uint32_t)q2_ldg_u16(&qp[1]) << 16);
                w_hi = (uint32_t)q2_ldg_u16(&qp[2]) | ((uint32_t)q2_ldg_u16(&qp[3]) << 16);
            }
        } else {
            w_d = 0u;
            w_lo = 0u;
            w_hi = 0u;
        }
    };

    auto store_w = [&](int buf, int blk) {
        if (tid < 64) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
            sXD[buf][tid] = (t_base + tid < batch_size)
                ? __ldg(&xD[(size_t)(t_base + tid) * nb + blk])
                : 0.0f;
#else
            sXD[buf][tid] = (t_base + tid < batch_size)
                ? xD[(size_t)(t_base + tid) * nb + blk]
                : 0.0f;
#endif
        }
        if (row < m_rows) {
            if (halfK == 0) {
                union { uint16_t u; __half h; } dh;
                dh.u = w_d;
                sWD[buf][rLoc] = __half2float(dh.h);
            }
            sWQ[buf][rLoc][halfK * 8 + 0] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(w_lo & 0xFFu));
            sWQ[buf][rLoc][halfK * 8 + 1] = unpack_ggml_q2_0_byte_s8x4((uint8_t)((w_lo >> 8) & 0xFFu));
            sWQ[buf][rLoc][halfK * 8 + 2] = unpack_ggml_q2_0_byte_s8x4((uint8_t)((w_lo >> 16) & 0xFFu));
            sWQ[buf][rLoc][halfK * 8 + 3] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(w_lo >> 24));
            sWQ[buf][rLoc][halfK * 8 + 4] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(w_hi & 0xFFu));
            sWQ[buf][rLoc][halfK * 8 + 5] = unpack_ggml_q2_0_byte_s8x4((uint8_t)((w_hi >> 8) & 0xFFu));
            sWQ[buf][rLoc][halfK * 8 + 6] = unpack_ggml_q2_0_byte_s8x4((uint8_t)((w_hi >> 16) & 0xFFu));
            sWQ[buf][rLoc][halfK * 8 + 7] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(w_hi >> 24));
        } else {
            if (halfK == 0) sWD[buf][rLoc] = 0.0f;
            #pragma unroll
            for (int bi = 0; bi < 8; bi++) sWQ[buf][rLoc][halfK * 8 + bi] = 0u;
        }
    };
#endif

#ifdef __HIP_PLATFORM_AMD__
    int r0Load = tid >> 3;  // 0..31 (4 rows per iter, 8 threads/row -> 128 rows total)
    int tInR = tid & 7;     // 0..7
    int blkBase = 0;
    for (; blkBase + 4 <= nb; blkBase += 4) {
        #pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            int r = rr * 32 + r0Load;
            int gRow = row_base + r;
            if (gRow < m_rows) {
                const uint8_t* srcB = W + (size_t)gRow * nb * 18 + (size_t)blkBase * 18;
                if (aligned4) {
                    const uint32_t* src32 = (const uint32_t*)srcB;
                    uint32_t* dst32 = (uint32_t*)sRawW[r];
                    dst32[tInR * 2 + 0] = src32[tInR * 2 + 0];
                    dst32[tInR * 2 + 1] = src32[tInR * 2 + 1];
                    if (tInR < 2) dst32[16 + tInR] = src32[16 + tInR];
                } else {
                    const uint16_t* src = (const uint16_t*)srcB;
                    #pragma unroll
                    for (int wi = 0; wi < 4; wi++) sRawW[r][tInR * 4 + wi] = src[tInR * 4 + wi];
                    if (tInR < 4) sRawW[r][32 + tInR] = src[32 + tInR];
                }
            } else {
                uint32_t* dst32 = (uint32_t*)sRawW[r];
                dst32[tInR * 2 + 0] = 0u;
                dst32[tInR * 2 + 1] = 0u;
                if (tInR < 2) dst32[16 + tInR] = 0u;
            }
        }
        __syncthreads();

        _Pragma("nounroll")
        for (int sub = 0; sub < 4; sub++) {
            int blk = blkBase + sub;
            uint4 xv = (t_base + tokLoad < batch_size)
                ? *((const uint4*)(xQ + (size_t)(t_base + tokLoad) * k_cols + (size_t)blk * 64 + (w4Load << 2)))
                : make_uint4(0u, 0u, 0u, 0u);
            sXQ[0][tokLoad][w4Load + 0] = xv.x;
            sXQ[0][tokLoad][w4Load + 1] = xv.y;
            sXQ[0][tokLoad][w4Load + 2] = xv.z;
            sXQ[0][tokLoad][w4Load + 3] = xv.w;
            if (tid < 64) {
                sXD[0][tid] = (t_base + tid < batch_size) ? xD[(size_t)(t_base + tid) * nb + blk] : 0.0f;
            }
            if (row < m_rows) {
                if (halfK == 0) {
                    union { uint16_t u; __half h; } dh;
                    dh.u = sRawW[rLoc][sub * 9];
                    sWD[0][rLoc] = __half2float(dh.h);
                }
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint16_t uw = sRawW[rLoc][sub * 9 + 1 + halfK * 4 + wi];
                    sWQ[0][rLoc][halfK * 8 + wi * 2 + 0] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw & 0xFFu));
                    sWQ[0][rLoc][halfK * 8 + wi * 2 + 1] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw >> 8));
                }
            } else {
                if (halfK == 0) sWD[0][rLoc] = 0.0f;
                #pragma unroll
                for (int bi = 0; bi < 8; bi++) sWQ[0][rLoc][halfK * 8 + bi] = 0u;
            }
            __syncthreads();

            GEMM_MMA_Q8_BODY(0);
            __syncthreads();
        }
    }

    for (int blk = blkBase; blk < nb; blk++) {
        uint4 xv = (t_base + tokLoad < batch_size)
            ? *((const uint4*)(xQ + (size_t)(t_base + tokLoad) * k_cols + (size_t)blk * 64 + (w4Load << 2)))
            : make_uint4(0u, 0u, 0u, 0u);
        sXQ[0][tokLoad][w4Load + 0] = xv.x;
        sXQ[0][tokLoad][w4Load + 1] = xv.y;
        sXQ[0][tokLoad][w4Load + 2] = xv.z;
        sXQ[0][tokLoad][w4Load + 3] = xv.w;
        if (tid < 64) {
            sXD[0][tid] = (t_base + tid < batch_size) ? xD[(size_t)(t_base + tid) * nb + blk] : 0.0f;
        }
        if (row < m_rows) {
            const uint8_t* bo = row_w + (size_t)blk * 18;
            if (halfK == 0) {
                sWD[0][rLoc] = __half2float(*(const __half*)bo);
            }
            const uint16_t* qp = (const uint16_t*)(bo + 2 + halfK * 8);
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                uint16_t uw = qp[wi];
                sWQ[0][rLoc][halfK * 8 + wi * 2 + 0] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw & 0xFFu));
                sWQ[0][rLoc][halfK * 8 + wi * 2 + 1] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw >> 8));
            }
        } else {
            if (halfK == 0) sWD[0][rLoc] = 0.0f;
            #pragma unroll
            for (int bi = 0; bi < 8; bi++) sWQ[0][rLoc][halfK * 8 + bi] = 0u;
        }
        __syncthreads();
        GEMM_MMA_Q8_BODY(0);
        __syncthreads();
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto async_x = [&](int buf, int blk) {
        bool inRange = (t_base + tokLoad < batch_size);
        int safeTok = inRange ? (t_base + tokLoad) : 0;
        const void* gPtr = (const void*)(xQ + (size_t)safeTok * k_cols + (size_t)blk * 64 + (w4Load << 2));
        uint32_t sAddr = (uint32_t)__cvta_generic_to_shared(&sXQ[buf][tokLoad][w4Load]);
        int srcBytes = inRange ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
            :: "r"(sAddr), "l"(gPtr), "r"(srcBytes) : "memory");
    };

    if (nb > 0) {
        async_x(0, 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        fetch_w(0);
        store_w(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        for (int blk = 0; blk < nb; blk++) {
            int nblk = blk + 1;
            int nbuf = nblk & 1;
            if (nblk < nb) {
                async_x(nbuf, nblk);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                fetch_w(nblk);
            }
            GEMM_MMA_Q8_BODY(blk & 1);
            if (nblk < nb) {
                store_w(nbuf, nblk);
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }
    }
#else
    if (nb > 0) {
        for (int blk = 0; blk < nb; blk++) {
            int buf = blk & 1;
            uint4 xv = (t_base + tokLoad < batch_size)
                ? __ldg((const uint4*)(xQ + (size_t)(t_base + tokLoad) * k_cols + (size_t)blk * 64 + (w4Load << 2)))
                : make_uint4(0u, 0u, 0u, 0u);
            sXQ[buf][tokLoad][w4Load + 0] = xv.x;
            sXQ[buf][tokLoad][w4Load + 1] = xv.y;
            sXQ[buf][tokLoad][w4Load + 2] = xv.z;
            sXQ[buf][tokLoad][w4Load + 3] = xv.w;
            fetch_w(blk);
            store_w(buf, blk);
            __syncthreads();
            GEMM_MMA_Q8_BODY(buf);
            if (blk + 1 < nb) {
                __syncthreads();
            }
        }
    }
#endif
#undef GEMM_MMA_Q8_BODY

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int groupID = lane_id >> 2;
    int tInG = lane_id & 3;
    #pragma unroll
    for (int m = 0; m < 2; m++) {
        int tok0 = t_base + wB * 32 + m * 16 + groupID;
        int tok1 = tok0 + 8;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            int r0 = row_base + wN * 32 + n * 8 + tInG * 2;
            int r1 = r0 + 1;
            if (tok0 < batch_size) {
                if (r0 < m_rows) {
                    float val = acc[m][n][0] + (bias != nullptr ? bias[r0] : 0.0f);
                    size_t oi = (size_t)tok0 * m_rows + r0;
                    if (residual != nullptr) residual[oi] += val;
                    if (Y != nullptr) Y[oi] = val;
                }
                if (r1 < m_rows) {
                    float val = acc[m][n][1] + (bias != nullptr ? bias[r1] : 0.0f);
                    size_t oi = (size_t)tok0 * m_rows + r1;
                    if (residual != nullptr) residual[oi] += val;
                    if (Y != nullptr) Y[oi] = val;
                }
            }
            if (tok1 < batch_size) {
                if (r0 < m_rows) {
                    float val = acc[m][n][2] + (bias != nullptr ? bias[r0] : 0.0f);
                    size_t oi = (size_t)tok1 * m_rows + r0;
                    if (residual != nullptr) residual[oi] += val;
                    if (Y != nullptr) Y[oi] = val;
                }
                if (r1 < m_rows) {
                    float val = acc[m][n][3] + (bias != nullptr ? bias[r1] : 0.0f);
                    size_t oi = (size_t)tok1 * m_rows + r1;
                    if (residual != nullptr) residual[oi] += val;
                    if (Y != nullptr) Y[oi] = val;
                }
            }
        }
    }
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    mma_hip_store_tile(c00, 0,  0,  t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y);
    mma_hip_store_tile(c01, 0,  16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y);
    mma_hip_store_tile(c10, 16, 0,  t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y);
    mma_hip_store_tile(c11, 16, 16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y);
#else
    int rOut = row_base + wN * 32 + lane_id;
    if (rOut < m_rows) {
        float bVal = (bias != nullptr) ? bias[rOut] : 0.0f;
        for (int tt = 0; tt < 32; tt++) {
            int tok = t_base + wB * 32 + tt;
            if (tok < batch_size) {
                float val = acc[tt] + bVal;
                size_t oi = (size_t)tok * m_rows + rOut;
                if (residual != nullptr) residual[oi] += val;
                if (Y != nullptr) Y[oi] = val;
            }
        }
    }
#endif
}

#ifdef __HIP_PLATFORM_AMD__
// Large-batch HIP 128x128x64 INT8 WMMA GEMM matching llama.cpp mmq 16 rows/warp x 128 tokens (reuses w0..w3).
// Grid = ((m_rows + 127) / 128, (batch_size + 127) / 128, 1), Block = 256, Smem = 0.
__global__ void
__launch_bounds__(256, 2)
gemm_ggml_q2_0_mma_q8_128(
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
    int warp_id = tid / WARP_SIZE; // 0..7 (16 rows/warp -> 128 rows total)
    int lane_id = tid % WARP_SIZE; // 0..31

    int row_base, t_base;
    {
        int pid_m = (int)blockIdx.x;
        int pid_n = (int)blockIdx.y;
        int num_pid_m = (int)gridDim.x;
        int num_pid_n = (int)gridDim.y;
        int GROUP_M = (num_pid_n >= 4) ? 2 : 4;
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
    if (t_base >= batch_size || row_base >= m_rows) return;

    __shared__ uint32_t sXQ[128][17];               // 8,704 B
    __shared__ uint32_t sWQ[128][17];               // 8,704 B
    __shared__ __align__(4) uint16_t sRawW[128][36]; // 9,216 B
    __shared__ float sXD[128];                      // 512 B
    __shared__ float sWD[128];                      // 512 B  (27,648 B total LDS -> 8 waves/SIMD)

    int rLoc = tid >> 1;    // 0..127
    int halfK = tid & 1;    // 0..1
    int row = row_base + rLoc;
    int nb = k_cols >> 6;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 18) : nullptr;

#if GLACIER_HIP_HAS_RDNA3_WMMA
    mma_float8_t c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
    mma_float8_t c4 = {0}, c5 = {0}, c6 = {0}, c7 = {0};

#define Q2_128_TOK(TM, C)                                                                       \
    if (t_base + (TM) * 16 < batch_size) {                                                      \
        mma_i32x8_t ci = {0};                                                                   \
        mma_i32x4_t x;                                                                          \
        _Pragma("unroll") for (int kw = 0; kw < 4; kw++) x[kw] = (int)sXQ[(TM) * 16 + idx16][0  + kw]; \
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x, true, w0, ci, false);          \
        _Pragma("unroll") for (int kw = 0; kw < 4; kw++) x[kw] = (int)sXQ[(TM) * 16 + idx16][4  + kw]; \
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x, true, w1, ci, false);          \
        _Pragma("unroll") for (int kw = 0; kw < 4; kw++) x[kw] = (int)sXQ[(TM) * 16 + idx16][8  + kw]; \
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x, true, w2, ci, false);          \
        _Pragma("unroll") for (int kw = 0; kw < 4; kw++) x[kw] = (int)sXQ[(TM) * 16 + idx16][12 + kw]; \
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x, true, w3, ci, false);          \
        _Pragma("unroll")                                                                       \
        for (int rr = 0; rr < 8; rr++) {                                                        \
            (C)[rr] = fmaf((float)ci[rr], sXD[(TM) * 16 + rr * 2 + halfW] * wd, (C)[rr]);       \
        }                                                                                       \
        __builtin_amdgcn_sched_barrier(0);                                                      \
    }

#define GEMM_MMA_Q8_128_BODY()                                                                  \
    do {                                                                                        \
        int idx16 = lane_id & 15;                                                               \
        int halfW = lane_id >> 4;                                                               \
        int warpRowBase = warp_id * 16 + idx16;                                                 \
        float wd = sWD[warpRowBase];                                                            \
        mma_i32x4_t w0, w1, w2, w3;                                                             \
        _Pragma("unroll")                                                                       \
        for (int kw = 0; kw < 4; kw++) {                                                        \
            w0[kw] = (int)sWQ[warpRowBase][0  + kw];                                            \
            w1[kw] = (int)sWQ[warpRowBase][4  + kw];                                            \
            w2[kw] = (int)sWQ[warpRowBase][8  + kw];                                            \
            w3[kw] = (int)sWQ[warpRowBase][12 + kw];                                            \
        }                                                                                       \
        Q2_128_TOK(0, c0);                                                                      \
        Q2_128_TOK(1, c1);                                                                      \
        Q2_128_TOK(2, c2);                                                                      \
        Q2_128_TOK(3, c3);                                                                      \
        Q2_128_TOK(4, c4);                                                                      \
        Q2_128_TOK(5, c5);                                                                      \
        Q2_128_TOK(6, c6);                                                                      \
        Q2_128_TOK(7, c7);                                                                      \
    } while (0)
#else
    float acc[64];
    #pragma unroll
    for (int i = 0; i < 64; i++) acc[i] = 0.0f;

#define GEMM_MMA_Q8_128_BODY()                                                                  \
    do {                                                                                        \
        int idx16 = lane_id & 15;                                                               \
        int halfW = lane_id >> 4;                                                               \
        int warpRowBase = warp_id * 16 + idx16;                                                 \
        float wd = sWD[warpRowBase];                                                            \
        int wv[16];                                                                             \
        _Pragma("unroll")                                                                       \
        for (int kw = 0; kw < 16; kw++) wv[kw] = (int)sWQ[warpRowBase][kw];                     \
        for (int tt = 0; tt < 64; tt++) {                                                       \
            int tok = halfW * 64 + tt;                                                          \
            if (t_base + tok < batch_size) {                                                    \
                int isum = 0;                                                                   \
                _Pragma("unroll")                                                               \
                for (int kw = 0; kw < 16; kw++) {                                               \
                    isum = glacier_dp4a(wv[kw], (int)sXQ[tok][kw], isum);                       \
                }                                                                               \
                acc[tt] = fmaf((float)isum, sXD[tok] * wd, acc[tt]);                            \
            }                                                                                   \
        }                                                                                       \
    } while (0)
#endif

    int r0Load = tid >> 3;  // 0..31 (4 rows per iter, 8 threads/row -> 128 rows total)
    int tInR = tid & 7;     // 0..7
    int tok0 = tid >> 2;    // 0..63
    int tok1 = tok0 + 64;   // 64..127
    int w4Load = (tid & 3) << 2;
    bool aligned4 = ((nb & 1) == 0) && (((uintptr_t)W & 3u) == 0);
    bool hasSecondHalf = (t_base + 64 < batch_size);

    int blkBase = 0;
    for (; blkBase + 4 <= nb; blkBase += 4) {
        #pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            int r = rr * 32 + r0Load;
            int gRow = row_base + r;
            if (gRow < m_rows) {
                const uint8_t* srcB = W + (size_t)gRow * nb * 18 + (size_t)blkBase * 18;
                if (aligned4) {
                    const uint32_t* src32 = (const uint32_t*)srcB;
                    uint32_t* dst32 = (uint32_t*)sRawW[r];
                    dst32[tInR * 2 + 0] = src32[tInR * 2 + 0];
                    dst32[tInR * 2 + 1] = src32[tInR * 2 + 1];
                    if (tInR < 2) dst32[16 + tInR] = src32[16 + tInR];
                } else {
                    const uint16_t* src = (const uint16_t*)srcB;
                    #pragma unroll
                    for (int wi = 0; wi < 4; wi++) sRawW[r][tInR * 4 + wi] = src[tInR * 4 + wi];
                    if (tInR < 4) sRawW[r][32 + tInR] = src[32 + tInR];
                }
            } else {
                uint32_t* dst32 = (uint32_t*)sRawW[r];
                dst32[tInR * 2 + 0] = 0u;
                dst32[tInR * 2 + 1] = 0u;
                if (tInR < 2) dst32[16 + tInR] = 0u;
            }
        }
        __syncthreads();

        _Pragma("nounroll")
        for (int sub = 0; sub < 4; sub++) {
            int blk = blkBase + sub;
            uint4 xv0 = (t_base + tok0 < batch_size)
                ? *((const uint4*)(xQ + (size_t)(t_base + tok0) * k_cols + (size_t)blk * 64 + (w4Load << 2)))
                : make_uint4(0u, 0u, 0u, 0u);
            sXQ[tok0][w4Load + 0] = xv0.x;
            sXQ[tok0][w4Load + 1] = xv0.y;
            sXQ[tok0][w4Load + 2] = xv0.z;
            sXQ[tok0][w4Load + 3] = xv0.w;
            if (hasSecondHalf) {
                uint4 xv1 = (t_base + tok1 < batch_size)
                    ? *((const uint4*)(xQ + (size_t)(t_base + tok1) * k_cols + (size_t)blk * 64 + (w4Load << 2)))
                    : make_uint4(0u, 0u, 0u, 0u);
                sXQ[tok1][w4Load + 0] = xv1.x;
                sXQ[tok1][w4Load + 1] = xv1.y;
                sXQ[tok1][w4Load + 2] = xv1.z;
                sXQ[tok1][w4Load + 3] = xv1.w;
            }
            if (tid < 128) {
                sXD[tid] = (t_base + tid < batch_size) ? xD[(size_t)(t_base + tid) * nb + blk] : 0.0f;
            }
            if (row < m_rows) {
                if (halfK == 0) {
                    union { uint16_t u; __half h; } dh;
                    dh.u = sRawW[rLoc][sub * 9];
                    sWD[rLoc] = __half2float(dh.h);
                }
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint16_t uw = sRawW[rLoc][sub * 9 + 1 + halfK * 4 + wi];
                    sWQ[rLoc][halfK * 8 + wi * 2 + 0] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw & 0xFFu));
                    sWQ[rLoc][halfK * 8 + wi * 2 + 1] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw >> 8));
                }
            } else {
                if (halfK == 0) sWD[rLoc] = 0.0f;
                #pragma unroll
                for (int bi = 0; bi < 8; bi++) sWQ[rLoc][halfK * 8 + bi] = 0u;
            }
            __syncthreads();

            GEMM_MMA_Q8_128_BODY();
            __syncthreads();
        }
    }

    for (int blk = blkBase; blk < nb; blk++) {
        uint4 xv0 = (t_base + tok0 < batch_size)
            ? *((const uint4*)(xQ + (size_t)(t_base + tok0) * k_cols + (size_t)blk * 64 + (w4Load << 2)))
            : make_uint4(0u, 0u, 0u, 0u);
        sXQ[tok0][w4Load + 0] = xv0.x;
        sXQ[tok0][w4Load + 1] = xv0.y;
        sXQ[tok0][w4Load + 2] = xv0.z;
        sXQ[tok0][w4Load + 3] = xv0.w;
        if (hasSecondHalf) {
            uint4 xv1 = (t_base + tok1 < batch_size)
                ? *((const uint4*)(xQ + (size_t)(t_base + tok1) * k_cols + (size_t)blk * 64 + (w4Load << 2)))
                : make_uint4(0u, 0u, 0u, 0u);
            sXQ[tok1][w4Load + 0] = xv1.x;
            sXQ[tok1][w4Load + 1] = xv1.y;
            sXQ[tok1][w4Load + 2] = xv1.z;
            sXQ[tok1][w4Load + 3] = xv1.w;
        }
        if (tid < 128) {
            sXD[tid] = (t_base + tid < batch_size) ? xD[(size_t)(t_base + tid) * nb + blk] : 0.0f;
        }
        if (row < m_rows) {
            const uint8_t* bo = row_w + (size_t)blk * 18;
            if (halfK == 0) {
                sWD[rLoc] = __half2float(*(const __half*)bo);
            }
            const uint16_t* qp = (const uint16_t*)(bo + 2 + halfK * 8);
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                uint16_t uw = qp[wi];
                sWQ[rLoc][halfK * 8 + wi * 2 + 0] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw & 0xFFu));
                sWQ[rLoc][halfK * 8 + wi * 2 + 1] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw >> 8));
            }
        } else {
            if (halfK == 0) sWD[rLoc] = 0.0f;
            #pragma unroll
            for (int bi = 0; bi < 8; bi++) sWQ[rLoc][halfK * 8 + bi] = 0u;
        }
        __syncthreads();
        GEMM_MMA_Q8_128_BODY();
        __syncthreads();
    }
#undef GEMM_MMA_Q8_128_BODY
#ifdef Q2_128_TOK
#undef Q2_128_TOK
#endif

#if GLACIER_HIP_HAS_RDNA3_WMMA
#define Q2_128_STORE(TM, C)                                                                     \
    if (t_base + (TM) * 16 < batch_size) {                                                      \
        mma_hip_store_tile((C), 0, 0, t_base + (TM) * 16, row_base + warp_id * 16, 0, 0, lane_id, m_rows, batch_size, bias, residual, Y); \
    }
    Q2_128_STORE(0, c0);
    Q2_128_STORE(1, c1);
    Q2_128_STORE(2, c2);
    Q2_128_STORE(3, c3);
    Q2_128_STORE(4, c4);
    Q2_128_STORE(5, c5);
    Q2_128_STORE(6, c6);
    Q2_128_STORE(7, c7);
#undef Q2_128_STORE
#else
    {
        int rOut = row_base + warp_id * 16 + (lane_id & 15);
        int halfW = lane_id >> 4;
        if (rOut < m_rows) {
            float bVal = (bias != nullptr) ? bias[rOut] : 0.0f;
            for (int tt = 0; tt < 64; tt++) {
                int tok = t_base + halfW * 64 + tt;
                if (tok < batch_size) {
                    float val = acc[tt] + bVal;
                    size_t out_idx = (size_t)tok * m_rows + rOut;
                    if (residual != nullptr) residual[out_idx] += val;
                    if (Y != nullptr) Y[out_idx] = val;
                }
            }
        }
    }
#endif
}
#endif

// Small-batch (2 <= rows < 16) INT8 Tensor Core GEMM for GgmlQ2_0 x Q8_64 SoA:
// Compact 64x16x64 tile, 4 warps (128 threads): 16 output rows/warp, coalesced 4-block weight staging.
// Grid = ((n + 63) / 64, (rows + 15) / 16, 1), Block = 128
__global__ void gemm_ggml_q2_0_mma_q8_b16(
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
    int warp_id = tid / WARP_SIZE; // 0..3
    int lane_id = tid % WARP_SIZE; // 0..31
    int row_base = blockIdx.x * 64;
    int t_base = blockIdx.y * 16;
    if (t_base >= batch_size || row_base >= m_rows) return;

    __shared__ uint32_t sXQ[16][17];   // 16 tokens x 64 int8s (+1 pad) = 1,088 B
    __shared__ uint32_t sWQ[64][17];   // 64 rows   x 64 int8s (+1 pad) = 4,352 B
    __shared__ __align__(4) uint16_t sRawW[64][36]; // 4-block weight staging = 4,608 B
    __shared__ float sXD[16];
    __shared__ float sWD[64];

    int rLoc = tid >> 1;    // 0..63
    int halfK = tid & 1;    // 0..1
    int row = row_base + rLoc;
    int nb = k_cols >> 6;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 18) : nullptr;

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float acc[2][4];
    #pragma unroll
    for (int n = 0; n < 2; n++)
        for (int r = 0; r < 4; r++)
            acc[n][r] = 0.0f;
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    mma_float8_t c00 = {0};
#else
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;
#endif

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define GEMM_MMA_B16_BODY()                                                                     \
    do {                                                                                        \
        int groupID = lane_id >> 2;                                                             \
        int tInG = lane_id & 3;                                                                 \
        int a0 = (int)sXQ[groupID][tInG];                                                       \
        int a1 = (int)sXQ[8 + groupID][tInG];                                                   \
        int a2 = (int)sXQ[groupID][4 + tInG];                                                   \
        int a3 = (int)sXQ[8 + groupID][4 + tInG];                                               \
        int a4 = (int)sXQ[groupID][8 + tInG];                                                   \
        int a5 = (int)sXQ[8 + groupID][8 + tInG];                                               \
        int a6 = (int)sXQ[groupID][12 + tInG];                                                  \
        int a7 = (int)sXQ[8 + groupID][12 + tInG];                                              \
        float xD0 = sXD[groupID];                                                               \
        float xD1 = sXD[8 + groupID];                                                           \
        _Pragma("unroll")                                                                       \
        for (int n = 0; n < 2; n++) {                                                           \
            int rBase = warp_id * 16 + n * 8;                                                   \
            int b0 = (int)sWQ[rBase + groupID][tInG];                                           \
            int b1 = (int)sWQ[rBase + groupID][4 + tInG];                                       \
            int b2 = (int)sWQ[rBase + groupID][8 + tInG];                                       \
            int b3 = (int)sWQ[rBase + groupID][12 + tInG];                                      \
            float wD0 = sWD[rBase + tInG * 2];                                                  \
            float wD1 = sWD[rBase + tInG * 2 + 1];                                              \
            int d0, d1, d2, d3;                                                                 \
            asm volatile(                                                                       \
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "                              \
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"         \
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)                                        \
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),                                           \
                  "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));                            \
            asm volatile(                                                                       \
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "                              \
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"         \
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)                                        \
                : "r"(a4), "r"(a5), "r"(a6), "r"(a7),                                           \
                  "r"(b2), "r"(b3), "r"(d0), "r"(d1), "r"(d2), "r"(d3));                        \
            acc[n][0] = fmaf((float)d0, xD0 * wD0, acc[n][0]);                                  \
            acc[n][1] = fmaf((float)d1, xD0 * wD1, acc[n][1]);                                  \
            acc[n][2] = fmaf((float)d2, xD1 * wD0, acc[n][2]);                                  \
            acc[n][3] = fmaf((float)d3, xD1 * wD1, acc[n][3]);                                  \
        }                                                                                       \
    } while (0)
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
#define GEMM_MMA_B16_BODY()                                                                     \
    do {                                                                                        \
        int idx16 = lane_id & 15;                                                               \
        int halfW = lane_id >> 4;                                                               \
        mma_i32x8_t ci00 = {0};                                                                 \
        _Pragma("unroll")                                                                       \
        for (int kp = 0; kp < 4; kp++) {                                                        \
            int kwBase = kp * 4;                                                                \
            mma_i32x4_t a0, b0;                                                                 \
            _Pragma("unroll")                                                                   \
            for (int kw = 0; kw < 4; kw++) {                                                    \
                a0[kw] = (int)sXQ[idx16][kwBase + kw];                                          \
                b0[kw] = (int)sWQ[warp_id * 16 + idx16][kwBase + kw];                           \
            }                                                                                   \
            ci00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci00, false); \
        }                                                                                       \
        float wd0 = sWD[warp_id * 16 + idx16];                                                  \
        _Pragma("unroll")                                                                       \
        for (int rr = 0; rr < 8; rr++) {                                                        \
            float xd0 = sXD[rr * 2 + halfW];                                                    \
            c00[rr] = fmaf((float)ci00[rr], xd0 * wd0, c00[rr]);                                \
        }                                                                                       \
    } while (0)
#else
#define GEMM_MMA_B16_BODY()                                                                     \
    do {                                                                                        \
        int rFb = warp_id * 16 + (lane_id & 15);                                                \
        int halfFb = lane_id >> 4;                                                              \
        float wd = sWD[rFb];                                                                    \
        int wv[8];                                                                              \
        _Pragma("unroll")                                                                       \
        for (int kw = 0; kw < 8; kw++) wv[kw] = (int)sWQ[rFb][halfFb * 8 + kw];                \
        for (int tt = 0; tt < 16; tt++) {                                                       \
            int isum = 0;                                                                       \
            _Pragma("unroll")                                                                   \
            for (int kw = 0; kw < 8; kw++) {                                                    \
                isum = glacier_dp4a(wv[kw], (int)sXQ[tt][halfFb * 8 + kw], isum);               \
            }                                                                                   \
            acc[tt] = fmaf((float)isum, sXD[tt] * wd, acc[tt]);                                 \
        }                                                                                       \
    } while (0)
#endif

    int r0Load = tid >> 3;  // 0..15
    int tInR = tid & 7;     // 0..7
    int tokLoad = tid >> 2; // 0..15 (when tid < 64)
    int w4Load = (tid & 3) << 2;
    bool aligned4 = ((nb & 1) == 0);

    int blkBase = 0;
    for (; blkBase + 4 <= nb; blkBase += 4) {
        // Coalesced 4-block weight load (8 threads/row -> 4 rows/warp)
        #pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            int r = rr * 16 + r0Load;
            int gRow = row_base + r;
            if (gRow < m_rows) {
                const uint8_t* srcB = W + (size_t)gRow * nb * 18 + (size_t)blkBase * 18;
                if (aligned4) {
                    const uint32_t* src32 = (const uint32_t*)srcB;
                    uint32_t* dst32 = (uint32_t*)sRawW[r];
                    dst32[tInR * 2 + 0] = src32[tInR * 2 + 0];
                    dst32[tInR * 2 + 1] = src32[tInR * 2 + 1];
                    if (tInR < 2) dst32[16 + tInR] = src32[16 + tInR];
                } else {
                    const uint16_t* src = (const uint16_t*)srcB;
                    #pragma unroll
                    for (int wi = 0; wi < 4; wi++) sRawW[r][tInR * 4 + wi] = src[tInR * 4 + wi];
                    if (tInR < 4) sRawW[r][32 + tInR] = src[32 + tInR];
                }
            } else {
                uint32_t* dst32 = (uint32_t*)sRawW[r];
                dst32[tInR * 2 + 0] = 0u;
                dst32[tInR * 2 + 1] = 0u;
                if (tInR < 2) dst32[16 + tInR] = 0u;
            }
        }
        __syncthreads();

        _Pragma("nounroll")
        for (int sub = 0; sub < 4; sub++) {
            int blk = blkBase + sub;
            if (tid < 64) {
                uint4 xv = (t_base + tokLoad < batch_size)
                    ? *((const uint4*)(xQ + (size_t)(t_base + tokLoad) * k_cols + blk * 64 + (w4Load << 2)))
                    : make_uint4(0u, 0u, 0u, 0u);
                sXQ[tokLoad][w4Load + 0] = xv.x;
                sXQ[tokLoad][w4Load + 1] = xv.y;
                sXQ[tokLoad][w4Load + 2] = xv.z;
                sXQ[tokLoad][w4Load + 3] = xv.w;
                if (tid < 16) {
                    sXD[tid] = (t_base + tid < batch_size)
                        ? xD[(size_t)(t_base + tid) * nb + blk]
                        : 0.0f;
                }
            }

            if (row < m_rows) {
                if (halfK == 0) {
                    union { uint16_t u; __half h; } dh;
                    dh.u = sRawW[rLoc][sub * 9];
                    sWD[rLoc] = __half2float(dh.h);
                }
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint16_t uw = sRawW[rLoc][sub * 9 + 1 + halfK * 4 + wi];
                    sWQ[rLoc][halfK * 8 + wi * 2 + 0] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw & 0xFFu));
                    sWQ[rLoc][halfK * 8 + wi * 2 + 1] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw >> 8));
                }
            } else {
                if (halfK == 0) sWD[rLoc] = 0.0f;
                #pragma unroll
                for (int bi = 0; bi < 8; bi++) sWQ[rLoc][halfK * 8 + bi] = 0u;
            }
            __syncthreads();

            GEMM_MMA_B16_BODY();
            __syncthreads();
        }
    }

    for (int blk = blkBase; blk < nb; blk++) {
        if (tid < 64) {
            uint4 xv = (t_base + tokLoad < batch_size)
                ? *((const uint4*)(xQ + (size_t)(t_base + tokLoad) * k_cols + blk * 64 + (w4Load << 2)))
                : make_uint4(0u, 0u, 0u, 0u);
            sXQ[tokLoad][w4Load + 0] = xv.x;
            sXQ[tokLoad][w4Load + 1] = xv.y;
            sXQ[tokLoad][w4Load + 2] = xv.z;
            sXQ[tokLoad][w4Load + 3] = xv.w;
            if (tid < 16) {
                sXD[tid] = (t_base + tid < batch_size)
                    ? xD[(size_t)(t_base + tid) * nb + blk]
                    : 0.0f;
            }
        }

        if (row < m_rows) {
            const uint8_t* bo = row_w + (size_t)blk * 18;
            if (halfK == 0) {
                sWD[rLoc] = __half2float(*(const __half*)bo);
            }
            const uint16_t* qp = (const uint16_t*)(bo + 2 + halfK * 8);
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                uint16_t uw = qp[wi];
                sWQ[rLoc][halfK * 8 + wi * 2 + 0] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw & 0xFFu));
                sWQ[rLoc][halfK * 8 + wi * 2 + 1] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw >> 8));
            }
        } else {
            if (halfK == 0) sWD[rLoc] = 0.0f;
            #pragma unroll
            for (int bi = 0; bi < 8; bi++) sWQ[rLoc][halfK * 8 + bi] = 0u;
        }
        __syncthreads();

        GEMM_MMA_B16_BODY();
        __syncthreads();
    }
#undef GEMM_MMA_B16_BODY

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int groupID = lane_id >> 2;
    int tInG = lane_id & 3;
    int tok0 = t_base + groupID;
    int tok1 = tok0 + 8;
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        int r0 = row_base + warp_id * 16 + n * 8 + tInG * 2;
        int r1 = r0 + 1;
        if (tok0 < batch_size) {
            if (r0 < m_rows) {
                float val = acc[n][0] + (bias != nullptr ? bias[r0] : 0.0f);
                size_t oi = (size_t)tok0 * m_rows + r0;
                if (residual != nullptr) residual[oi] += val;
                if (Y != nullptr) Y[oi] = val;
            }
            if (r1 < m_rows) {
                float val = acc[n][1] + (bias != nullptr ? bias[r1] : 0.0f);
                size_t oi = (size_t)tok0 * m_rows + r1;
                if (residual != nullptr) residual[oi] += val;
                if (Y != nullptr) Y[oi] = val;
            }
        }
        if (tok1 < batch_size) {
            if (r0 < m_rows) {
                float val = acc[n][2] + (bias != nullptr ? bias[r0] : 0.0f);
                size_t oi = (size_t)tok1 * m_rows + r0;
                if (residual != nullptr) residual[oi] += val;
                if (Y != nullptr) Y[oi] = val;
            }
            if (r1 < m_rows) {
                float val = acc[n][3] + (bias != nullptr ? bias[r1] : 0.0f);
                size_t oi = (size_t)tok1 * m_rows + r1;
                if (residual != nullptr) residual[oi] += val;
                if (Y != nullptr) Y[oi] = val;
            }
        }
    }
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    int idx16 = lane_id & 15;
    int halfW = lane_id >> 4;
    int r = row_base + warp_id * 16 + idx16;
    if (r < m_rows) {
        float bVal = (bias != nullptr) ? bias[r] : 0.0f;
        #pragma unroll
        for (int rr = 0; rr < 8; rr++) {
            int tok = t_base + rr * 2 + halfW;
            if (tok < batch_size) {
                float val = c00[rr] + bVal;
                size_t out_idx = (size_t)tok * m_rows + r;
                if (residual != nullptr) residual[out_idx] += val;
                if (Y != nullptr) Y[out_idx] = val;
            }
        }
    }
#else
    int rOut = row_base + warp_id * 16 + (lane_id & 15);
    int halfFb = lane_id >> 4;
    if (rOut < m_rows) {
        float bVal = (bias != nullptr) ? bias[rOut] : 0.0f;
        for (int tt = 0; tt < 16; tt++) {
            float v = acc[tt];
            v += glacier_subwarp_shfl_xor(v, 16, WARP_SIZE);
            int tok = t_base + tt;
            if (halfFb == 0 && tok < batch_size) {
                float val = v + bVal;
                size_t oi = (size_t)tok * m_rows + rOut;
                if (residual != nullptr) residual[oi] += val;
                if (Y != nullptr) Y[oi] = val;
            }
        }
    }
#endif
}

// High-occupancy INT8 Matrix-Core verify kernel (2 <= rows <= 8 on CUDA, 2 <= rows <= 16 on HIP)
// for GgmlQ2_0 x Q8_64 SoA activations:
//   - CUDA sm_80+: 128 rows x 8 tokens via transposed m16n8k32 (A = W, B = X^T), 16 rows/warp, 8 warps.
//   - HIP gfx1150: 128 rows x 16 tokens via 16x16x16 Wave32 WMMA, 16 rows/warp, 8 warps.
//   - Pre-sm_80 fallback: glacier_dp4a 16 rows/warp x 8 tokens.
// Dispatch: Block = 256, Grid = ((m_rows + 127) / 128, (batch_size + 7) / 8, 1) on CUDA,
//           Grid = ((m_rows + 127) / 128, (batch_size + 15) / 16, 1) on HIP.
__global__ void gemm_ggml_q2_0_mma_q8_b8(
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
    int row_base = blockIdx.x * 128;
#if defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    const int TOK_CAP = 16;
    int t_base = blockIdx.y * 16;
    __shared__ uint32_t sXQ[16][17];
    __shared__ float sXD[16];
#else
    const int TOK_CAP = 8;
    int t_base = blockIdx.y * 8;
    __shared__ uint32_t sXQ[8][17];
    __shared__ float sXD[8];
#endif
    if (t_base >= batch_size || row_base >= m_rows) return;

    __shared__ uint32_t sWQ[128][17];
    __shared__ float sWD[128];
    __shared__ __align__(4) uint16_t sRawW[128][36];

    int rLoc = tid >> 1;    // 0..127
    int halfK = tid & 1;    // 0..1
    int row = row_base + rLoc;
    int nb = k_cols >> 6;
    const uint8_t* row_w = (row < m_rows) ? (W + (size_t)row * nb * 18) : nullptr;

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    mma_float8_t c00 = {0};
#else
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;
#endif

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define GEMM_MMA_B8_BODY()                                                                      \
    do {                                                                                        \
        int groupID = lane_id >> 2;                                                             \
        int tInG = lane_id & 3;                                                                 \
        int wRowBase = warp_id * 16;                                                            \
        int a0 = (int)sWQ[wRowBase + groupID][tInG];                                            \
        int a1 = (int)sWQ[wRowBase + 8 + groupID][tInG];                                        \
        int a2 = (int)sWQ[wRowBase + groupID][4 + tInG];                                        \
        int a3 = (int)sWQ[wRowBase + 8 + groupID][4 + tInG];                                    \
        int a4 = (int)sWQ[wRowBase + groupID][8 + tInG];                                        \
        int a5 = (int)sWQ[wRowBase + 8 + groupID][8 + tInG];                                    \
        int a6 = (int)sWQ[wRowBase + groupID][12 + tInG];                                       \
        int a7 = (int)sWQ[wRowBase + 8 + groupID][12 + tInG];                                   \
        int b0 = (int)sXQ[groupID][tInG];                                                       \
        int b1 = (int)sXQ[groupID][4 + tInG];                                                   \
        int b2 = (int)sXQ[groupID][8 + tInG];                                                   \
        int b3 = (int)sXQ[groupID][12 + tInG];                                                  \
        int d0, d1, d2, d3;                                                                     \
        asm volatile(                                                                           \
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "                                  \
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"             \
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)                                            \
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),                                               \
              "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));                                \
        asm volatile(                                                                           \
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "                                  \
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"             \
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)                                            \
            : "r"(a4), "r"(a5), "r"(a6), "r"(a7),                                               \
              "r"(b2), "r"(b3), "r"(d0), "r"(d1), "r"(d2), "r"(d3));                            \
        float wD0 = sWD[wRowBase + groupID];                                                    \
        float wD1 = sWD[wRowBase + 8 + groupID];                                                \
        float xD0 = sXD[tInG * 2];                                                              \
        float xD1 = sXD[tInG * 2 + 1];                                                          \
        acc0 = fmaf((float)d0, wD0 * xD0, acc0);                                                \
        acc1 = fmaf((float)d1, wD0 * xD1, acc1);                                                \
        acc2 = fmaf((float)d2, wD1 * xD0, acc2);                                                \
        acc3 = fmaf((float)d3, wD1 * xD1, acc3);                                                \
    } while (0)
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
#define GEMM_MMA_B8_BODY()                                                                      \
    do {                                                                                        \
        int idx16 = lane_id & 15;                                                               \
        int halfW = lane_id >> 4;                                                               \
        mma_i32x8_t ci00 = {0};                                                                 \
        _Pragma("unroll")                                                                       \
        for (int kp = 0; kp < 4; kp++) {                                                        \
            int kwBase = kp * 4;                                                                \
            mma_i32x4_t a0, b0;                                                                 \
            _Pragma("unroll")                                                                   \
            for (int kw = 0; kw < 4; kw++) {                                                    \
                a0[kw] = (int)sXQ[idx16][kwBase + kw];                                          \
                b0[kw] = (int)sWQ[warp_id * 16 + idx16][kwBase + kw];                           \
            }                                                                                   \
            ci00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci00, false); \
        }                                                                                       \
        float wd0 = sWD[warp_id * 16 + idx16];                                                  \
        _Pragma("unroll")                                                                       \
        for (int rr = 0; rr < 8; rr++) {                                                        \
            float xd0 = sXD[rr * 2 + halfW];                                                    \
            c00[rr] = fmaf((float)ci00[rr], xd0 * wd0, c00[rr]);                                \
        }                                                                                       \
    } while (0)
#else
#define GEMM_MMA_B8_BODY()                                                                      \
    do {                                                                                        \
        int rFb = warp_id * 16 + (lane_id & 15);                                                \
        int halfFb = lane_id >> 4;                                                              \
        float wd = sWD[rFb];                                                                    \
        int wv[8];                                                                              \
        _Pragma("unroll")                                                                       \
        for (int kw = 0; kw < 8; kw++) wv[kw] = (int)sWQ[rFb][halfFb * 8 + kw];                \
        for (int tt = 0; tt < 8; tt++) {                                                        \
            int isum = 0;                                                                       \
            _Pragma("unroll")                                                                   \
            for (int kw = 0; kw < 8; kw++) {                                                    \
                isum = glacier_dp4a(wv[kw], (int)sXQ[tt][halfFb * 8 + kw], isum);               \
            }                                                                                   \
            acc[tt] = fmaf((float)isum, sXD[tt] * wd, acc[tt]);                                 \
        }                                                                                       \
    } while (0)
#endif

    int r0Load = tid >> 3;  // 0..31
    int tInR = tid & 7;     // 0..7
    int tokLoad = tid >> 2; // 0..63 (active when tokLoad < TOK_CAP)
    int w4Load = (tid & 3) << 2;
    bool aligned4 = ((nb & 1) == 0);

    int blkBase = 0;
    for (; blkBase + 4 <= nb; blkBase += 4) {
        #pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            int r = rr * 32 + r0Load;
            int gRow = row_base + r;
            if (gRow < m_rows) {
                const uint8_t* srcB = W + (size_t)gRow * nb * 18 + (size_t)blkBase * 18;
                if (aligned4) {
                    const uint32_t* src32 = (const uint32_t*)srcB;
                    uint32_t* dst32 = (uint32_t*)sRawW[r];
                    dst32[tInR * 2 + 0] = src32[tInR * 2 + 0];
                    dst32[tInR * 2 + 1] = src32[tInR * 2 + 1];
                    if (tInR < 2) dst32[16 + tInR] = src32[16 + tInR];
                } else {
                    const uint16_t* src = (const uint16_t*)srcB;
                    #pragma unroll
                    for (int wi = 0; wi < 4; wi++) sRawW[r][tInR * 4 + wi] = src[tInR * 4 + wi];
                    if (tInR < 4) sRawW[r][32 + tInR] = src[32 + tInR];
                }
            } else {
                uint32_t* dst32 = (uint32_t*)sRawW[r];
                dst32[tInR * 2 + 0] = 0u;
                dst32[tInR * 2 + 1] = 0u;
                if (tInR < 2) dst32[16 + tInR] = 0u;
            }
        }
        __syncthreads();

        _Pragma("nounroll")
        for (int sub = 0; sub < 4; sub++) {
            int blk = blkBase + sub;
            if (tokLoad < TOK_CAP) {
                uint4 xv = (t_base + tokLoad < batch_size)
                    ? *((const uint4*)(xQ + (size_t)(t_base + tokLoad) * k_cols + blk * 64 + (w4Load << 2)))
                    : make_uint4(0u, 0u, 0u, 0u);
                sXQ[tokLoad][w4Load + 0] = xv.x;
                sXQ[tokLoad][w4Load + 1] = xv.y;
                sXQ[tokLoad][w4Load + 2] = xv.z;
                sXQ[tokLoad][w4Load + 3] = xv.w;
                if (tid < TOK_CAP) {
                    sXD[tid] = (t_base + tid < batch_size)
                        ? xD[(size_t)(t_base + tid) * nb + blk]
                        : 0.0f;
                }
            }

            if (row < m_rows) {
                if (halfK == 0) {
                    union { uint16_t u; __half h; } dh;
                    dh.u = sRawW[rLoc][sub * 9];
                    sWD[rLoc] = __half2float(dh.h);
                }
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint16_t uw = sRawW[rLoc][sub * 9 + 1 + halfK * 4 + wi];
                    sWQ[rLoc][halfK * 8 + wi * 2 + 0] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw & 0xFFu));
                    sWQ[rLoc][halfK * 8 + wi * 2 + 1] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw >> 8));
                }
            } else {
                if (halfK == 0) sWD[rLoc] = 0.0f;
                #pragma unroll
                for (int bi = 0; bi < 8; bi++) sWQ[rLoc][halfK * 8 + bi] = 0u;
            }
            __syncthreads();

            GEMM_MMA_B8_BODY();
            __syncthreads();
        }
    }

    for (int blk = blkBase; blk < nb; blk++) {
        if (tokLoad < TOK_CAP) {
            uint4 xv = (t_base + tokLoad < batch_size)
                ? *((const uint4*)(xQ + (size_t)(t_base + tokLoad) * k_cols + blk * 64 + (w4Load << 2)))
                : make_uint4(0u, 0u, 0u, 0u);
            sXQ[tokLoad][w4Load + 0] = xv.x;
            sXQ[tokLoad][w4Load + 1] = xv.y;
            sXQ[tokLoad][w4Load + 2] = xv.z;
            sXQ[tokLoad][w4Load + 3] = xv.w;
            if (tid < TOK_CAP) {
                sXD[tid] = (t_base + tid < batch_size)
                    ? xD[(size_t)(t_base + tid) * nb + blk]
                    : 0.0f;
            }
        }

        if (row < m_rows) {
            const uint8_t* bo = row_w + (size_t)blk * 18;
            if (halfK == 0) {
                sWD[rLoc] = __half2float(*(const __half*)bo);
            }
            const uint16_t* qp = (const uint16_t*)(bo + 2 + halfK * 8);
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                uint16_t uw = qp[wi];
                sWQ[rLoc][halfK * 8 + wi * 2 + 0] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw & 0xFFu));
                sWQ[rLoc][halfK * 8 + wi * 2 + 1] = unpack_ggml_q2_0_byte_s8x4((uint8_t)(uw >> 8));
            }
        } else {
            if (halfK == 0) sWD[rLoc] = 0.0f;
            #pragma unroll
            for (int bi = 0; bi < 8; bi++) sWQ[rLoc][halfK * 8 + bi] = 0u;
        }
        __syncthreads();

        GEMM_MMA_B8_BODY();
        __syncthreads();
    }
#undef GEMM_MMA_B8_BODY

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int groupID = lane_id >> 2;
    int tInG = lane_id & 3;
    int r0 = row_base + warp_id * 16 + groupID;
    int r1 = r0 + 8;
    int tok0 = t_base + tInG * 2;
    int tok1 = tok0 + 1;
    if (r0 < m_rows) {
        float bVal0 = (bias != nullptr) ? bias[r0] : 0.0f;
        if (tok0 < batch_size) {
            float val = acc0 + bVal0;
            size_t oi = (size_t)tok0 * m_rows + r0;
            if (residual != nullptr) residual[oi] += val;
            if (Y != nullptr) Y[oi] = val;
        }
        if (tok1 < batch_size) {
            float val = acc1 + bVal0;
            size_t oi = (size_t)tok1 * m_rows + r0;
            if (residual != nullptr) residual[oi] += val;
            if (Y != nullptr) Y[oi] = val;
        }
    }
    if (r1 < m_rows) {
        float bVal1 = (bias != nullptr) ? bias[r1] : 0.0f;
        if (tok0 < batch_size) {
            float val = acc2 + bVal1;
            size_t oi = (size_t)tok0 * m_rows + r1;
            if (residual != nullptr) residual[oi] += val;
            if (Y != nullptr) Y[oi] = val;
        }
        if (tok1 < batch_size) {
            float val = acc3 + bVal1;
            size_t oi = (size_t)tok1 * m_rows + r1;
            if (residual != nullptr) residual[oi] += val;
            if (Y != nullptr) Y[oi] = val;
        }
    }
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    int idx16 = lane_id & 15;
    int halfW = lane_id >> 4;
    int r = row_base + warp_id * 16 + idx16;
    if (r < m_rows) {
        float bVal = (bias != nullptr) ? bias[r] : 0.0f;
        #pragma unroll
        for (int rr = 0; rr < 8; rr++) {
            int tok = t_base + rr * 2 + halfW;
            if (tok < batch_size) {
                float val = c00[rr] + bVal;
                size_t out_idx = (size_t)tok * m_rows + r;
                if (residual != nullptr) residual[out_idx] += val;
                if (Y != nullptr) Y[out_idx] = val;
            }
        }
    }
#else
    int rOut = row_base + warp_id * 16 + (lane_id & 15);
    int halfFb = lane_id >> 4;
    if (rOut < m_rows) {
        float bVal = (bias != nullptr) ? bias[rOut] : 0.0f;
        for (int tt = 0; tt < 8; tt++) {
            float v = acc[tt];
            v += glacier_subwarp_shfl_xor(v, 16, WARP_SIZE);
            int tok = t_base + tt;
            if (halfFb == 0 && tok < batch_size) {
                float val = v + bVal;
                size_t oi = (size_t)tok * m_rows + rOut;
                if (residual != nullptr) residual[oi] += val;
                if (Y != nullptr) Y[oi] = val;
            }
        }
    }
#endif
}

} // extern "C"

#undef MMA_DECLARE_ACCUMS
#undef MMA_STEP_32x32x32
#undef MMA_STORE_TILE
#undef MMA_EPILOGUE
