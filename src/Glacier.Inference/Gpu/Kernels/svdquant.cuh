// Glacier.Inference Production SVDQuant (Nunchaku) Fused W4A4 + FP16 Rank-32 CUDA Kernels
// Zero external DLL dependencies (no cuBLAS required at runtime — pure kernels.cubin!).
// Fast path: sm_80+ (Ampere / Ada / Hopper: IMMA.16864.S4 + HMMA.16816.F16 register fusion,
//            2-stage cp.async, 8-wide L2 CTA swizzle, zero-shuffle epilogue, optional bias fusion).
// Fallback:  sm_75 / Turing portable scalar/FMA path (exact same math, zero compile errors).
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define GLACIER_SVDQ_SM80 1
#else
#define GLACIER_SVDQ_SM80 0
#endif

__device__ __forceinline__ float svdq_i32_to_f32_magic(int v) {
    return __int_as_float(0x4B400000 + v) - 12582912.0f;
}

#if GLACIER_SVDQ_SM80
__device__ __forceinline__ void svdq_mma_m16n8k64_s4(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

__device__ __forceinline__ void svdq_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void svdq_cp_async_16b_zero(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void svdq_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void svdq_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

// =========================================================================
// 1. Online FP16 / FP32 -> Symmetric INT4 Quantizer (GROUP = 64 or 128)
//    Grid: (K / GROUP, B), Block: 32 (1 warp handles 1 group)
// =========================================================================
template <int GROUP, bool FROM_F32, bool WRITE_F16>
__device__ __forceinline__ void svdq_quant_to_s4_impl(
    const void* __restrict__ X,
    half* __restrict__ X_f16,
    uint32_t* __restrict__ X_s4,
    half* __restrict__ X_sc,
    int K
) {
    int g = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int n_groups = K / GROUP;
    constexpr int SUBS = GROUP / 64;

    float f0[SUBS], f1[SUBS];
    float m = 0.0f;
    #pragma unroll
    for (int s = 0; s < SUBS; ++s) {
        size_t off = (size_t)b * K + g * GROUP + s * 64 + lane * 2;
        if constexpr (FROM_F32) {
            float2 fv = *reinterpret_cast<const float2*>(static_cast<const float*>(X) + off);
            f0[s] = fv.x;
            f1[s] = fv.y;
            if constexpr (WRITE_F16) {
                if (X_f16 != nullptr) {
                    *reinterpret_cast<half2*>(X_f16 + off) = __floats2half2_rn(fv.x, fv.y);
                }
            }
        } else {
            half2 hv = *reinterpret_cast<const half2*>(static_cast<const half*>(X) + off);
            f0[s] = __half2float(hv.x);
            f1[s] = __half2float(hv.y);
        }
        m = fmaxf(m, fmaxf(fabsf(f0[s]), fabsf(f1[s])));
    }
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, offset));
    }
    float sc = m * (1.0f / 7.0f);
    float inv_sc = (m > 1e-8f) ? (7.0f / m) : 0.0f;

    #pragma unroll
    for (int s = 0; s < SUBS; ++s) {
        int q0 = max(-7, min(7, __float2int_rn(f0[s] * inv_sc)));
        int q1 = max(-7, min(7, __float2int_rn(f1[s] * inv_sc)));
        uint32_t bp = ((uint32_t)(q0 & 0xF)) | (((uint32_t)(q1 & 0xF)) << 4);
        uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, bp, 1);
        uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, bp, 2);
        uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
        if ((lane & 3) == 0) {
            uint32_t packed = bp | (b1 << 8) | (b2 << 16) | (b3 << 24);
            int u32_idx = g * (GROUP >> 3) + s * 8 + (lane >> 2);
            X_s4[(size_t)b * (K >> 3) + u32_idx] = packed;
        }
    }
    if (lane == 0) {
        X_sc[(size_t)b * n_groups + g] = __float2half(sc);
    }
}

// =========================================================================
// 2. Pure-CUDA FP16 Rank-32 LoRA-Down: H[B, 32] = X_f16[B, K] @ L2[32, K]^T
//    Zero cuBLAS dependency! Works for any B >= 1, K % 16 == 0.
//    Grid: ((B + 31) / 32, 1), Block: 128 (4 warps: each warp owns 8 B rows x 8 r cols? No, 16x32!)
// =========================================================================
__device__ __forceinline__ void svdq_lora_down_f16_impl(
    const half* __restrict__ X_f16,   // [B, K]
    const half* __restrict__ L2_f16,  // [32, K]
    half* __restrict__ H_out,         // [B, 32]
    int B, int K
) {
#if GLACIER_SVDQ_SM80
    // Tile: BM = 64 rows of X, BN = 32 cols of L2 (full rank 32!), BK = 32
    // 4 warps (128 threads): each warp computes 16 x 32 (4 x m16n8k16_f16)
    __shared__ half sX[64][40];
    __shared__ half sL2[32][40];

    int tile_b = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int warp_b = warp_id * 16;

    float acc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            acc[n][i] = 0.0f;

    for (int kb = 0; kb < K; kb += 32) {
        // Load 64 x 32 halfs (2048 halfs = 4096 B = 256 x 16B) -> 2 passes of 128 threads
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = p * 128 + tid;
            int r = idx >> 2;       // 0..63
            int c8 = (idx & 3) * 8; // 0,8,16,24
            int gb = tile_b + r;
            svdq_cp_async_16b_zero(&sX[r][c8], X_f16 + (size_t)gb * K + kb + c8, (gb < B) && (kb + c8 < K));
        }
        // Load 32 x 32 halfs (1024 halfs = 2048 B = 128 x 16B) -> 1 pass of 128 threads
        {
            int r = tid >> 2;       // 0..31
            int c8 = (tid & 3) * 8; // 0,8,16,24
            svdq_cp_async_16b_zero(&sL2[r][c8], L2_f16 + (size_t)r * K + kb + c8, (kb + c8 < K));
        }
        svdq_cp_async_commit();
        svdq_cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            int r0 = warp_b + group_id;
            int r1 = r0 + 8;
            int c0 = ks + tid_in_grp * 2;
            int c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[r0][c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[r1][c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[r0][c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[r1][c1]);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int rn = n * 8 + group_id;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sL2[rn][c0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sL2[rn][c1]);
                svdq_mma_m16n8k16_f16(
                    acc[n][0], acc[n][1], acc[n][2], acc[n][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
            }
        }
        __syncthreads();
    }

    int r0 = tile_b + warp_b + group_id;
    int r1 = r0 + 8;
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        int c0 = n * 8 + tid_in_grp * 2;
        if (r0 < B) *reinterpret_cast<half2*>(&H_out[(size_t)r0 * 32 + c0]) = __floats2half2_rn(acc[n][0], acc[n][1]);
        if (r1 < B) *reinterpret_cast<half2*>(&H_out[(size_t)r1 * 32 + c0]) = __floats2half2_rn(acc[n][2], acc[n][3]);
    }
#else
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = blockIdx.x * 64 + warp_id;
    for (int row = b; row < blockIdx.x * 64 + 64 && row < B; row += 4) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            s += __half2float(X_f16[(size_t)row * K + k]) * __half2float(L2_f16[(size_t)lane * K + k]);
        }
        H_out[(size_t)row * 32 + lane] = __float2half(s);
    }
#endif
}

// =========================================================================
// 3. Pipelined cp.async W4A4 INT4 TC GEMM (+ Optional Fused FP16 Rank-32 + Bias)
//    Grid: ((M + 63) / 64, (B + 63) / 64), Block: 128
// =========================================================================
template <bool FUSE_LORA, int GROUP>
__device__ __forceinline__ void svdq_w4a4_mma_impl(
    const uint32_t* __restrict__ X_s4,
    const half* __restrict__ X_sc,
    const uint32_t* __restrict__ W_s4,
    const half* __restrict__ W_sc,
    const half* __restrict__ H_lora,
    const half* __restrict__ L1_lora,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int B, int M, int K
) {
#if GLACIER_SVDQ_SM80
    __shared__ union {
        struct {
            uint32_t sA[2][64][12];
            uint32_t sB[2][64][12];
            float sAsc[2][64];
            float sBsc[2][64];
        } main;
        struct {
            half sH[64][40];
            half sL1[64][40];
        } epi;
    } smem;

    int num_tiles_n = gridDim.x;
    int num_tiles_m = gridDim.y;
    int linear_cta = blockIdx.y * num_tiles_n + blockIdx.x;
    constexpr int SWIZZLE = 8;
    int group_ctas = SWIZZLE * num_tiles_m;
    int grp_id = linear_cta / group_ctas;
    int in_grp = linear_cta % group_ctas;
    int first_n = grp_id * SWIZZLE;
    int width_n = min(SWIZZLE, num_tiles_n - first_n);
    int tn_idx = first_n + (in_grp % width_n);
    int tm_idx = in_grp / width_n;

    int tile_n = tn_idx * 64;
    int tile_m = tm_idx * 64;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = (warp_id >> 1) * 32;
    int warp_n = (warp_id & 1) * 32;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[im][in][r] = 0.0f;

    int k_u32 = K >> 3;
    int n_k64 = K >> 6;
    int n_groups = K / GROUP;
    int ld_row = tid >> 1;
    int ld_half = (tid & 1) * 4;
    int gm_ld = tile_m + ld_row;
    int gn_ld = tile_n + ld_row;

    auto issue_stage = [&](int step64, int stg) {
        svdq_cp_async_16b_zero(&smem.main.sA[stg][ld_row][ld_half],
                               X_s4 + (size_t)gm_ld * k_u32 + step64 * 8 + ld_half,
                               gm_ld < B);
        svdq_cp_async_16b_zero(&smem.main.sB[stg][ld_row][ld_half],
                               W_s4 + (size_t)gn_ld * k_u32 + step64 * 8 + ld_half,
                               gn_ld < M);
        svdq_cp_async_commit();
        if constexpr (GROUP == 64) {
            if (tid < 64) {
                int r_m = tile_m + tid;
                smem.main.sAsc[stg][tid] = (r_m < B) ? __half2float(__ldg(X_sc + (size_t)r_m * n_groups + step64)) : 0.0f;
            } else {
                int r_n = tile_n + (tid - 64);
                smem.main.sBsc[stg][tid - 64] = (r_n < M) ? __half2float(__ldg(W_sc + (size_t)r_n * n_groups + step64)) : 0.0f;
            }
        } else {
            if ((step64 & 1) == 0) {
                int g128 = step64 >> 1;
                if (tid < 64) {
                    int r_m = tile_m + tid;
                    smem.main.sAsc[0][tid] = (r_m < B) ? __half2float(__ldg(X_sc + (size_t)r_m * n_groups + g128)) : 0.0f;
                } else {
                    int r_n = tile_n + (tid - 64);
                    smem.main.sBsc[0][tid - 64] = (r_n < M) ? __half2float(__ldg(W_sc + (size_t)r_n * n_groups + g128)) : 0.0f;
                }
            }
        }
    };

    if (n_k64 > 0) issue_stage(0, 0);

    if constexpr (GROUP == 64) {
        for (int step = 0; step < n_k64; ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (step + 1 < n_k64) {
                issue_stage(step + 1, nxt);
                svdq_cp_async_wait<1>();
            } else {
                svdq_cp_async_wait<0>();
            }
            __syncthreads();

            uint32_t a_frag[2][4];
            float sx0[2], sx1[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = warp_m + im * 16 + group_id;
                int r1 = r0 + 8;
                a_frag[im][0] = smem.main.sA[cur][r0][tid_in_grp];
                a_frag[im][1] = smem.main.sA[cur][r1][tid_in_grp];
                a_frag[im][2] = smem.main.sA[cur][r0][tid_in_grp + 4];
                a_frag[im][3] = smem.main.sA[cur][r1][tid_in_grp + 4];
                sx0[im] = smem.main.sAsc[cur][r0];
                sx1[im] = smem.main.sAsc[cur][r1];
            }

            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int cn = warp_n + in * 8;
                uint32_t b0 = smem.main.sB[cur][cn + group_id][tid_in_grp];
                uint32_t b1 = smem.main.sB[cur][cn + group_id][tid_in_grp + 4];
                float sw0 = smem.main.sBsc[cur][cn + tid_in_grp * 2 + 0];
                float sw1 = smem.main.sBsc[cur][cn + tid_in_grp * 2 + 1];

                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    int d0, d1, d2, d3;
                    svdq_mma_m16n8k64_s4(
                        d0, d1, d2, d3,
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b0, b1, 0, 0, 0, 0);
                    acc[im][in][0] = fmaf(sx0[im] * sw0, svdq_i32_to_f32_magic(d0), acc[im][in][0]);
                    acc[im][in][1] = fmaf(sx0[im] * sw1, svdq_i32_to_f32_magic(d1), acc[im][in][1]);
                    acc[im][in][2] = fmaf(sx1[im] * sw0, svdq_i32_to_f32_magic(d2), acc[im][in][2]);
                    acc[im][in][3] = fmaf(sx1[im] * sw1, svdq_i32_to_f32_magic(d3), acc[im][in][3]);
                }
            }
            if (step + 1 < n_k64) __syncthreads();
        }
    } else {
        for (int g = 0; g < n_groups; ++g) {
            int step0 = g * 2;
            int step1 = step0 + 1;
            issue_stage(step1, 1);
            svdq_cp_async_wait<1>();
            __syncthreads();

            int iacc[2][4][4];
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = warp_m + im * 16 + group_id;
                int r1 = r0 + 8;
                a_frag[im][0] = smem.main.sA[0][r0][tid_in_grp];
                a_frag[im][1] = smem.main.sA[0][r1][tid_in_grp];
                a_frag[im][2] = smem.main.sA[0][r0][tid_in_grp + 4];
                a_frag[im][3] = smem.main.sA[0][r1][tid_in_grp + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int cn = warp_n + in * 8;
                uint32_t b0 = smem.main.sB[0][cn + group_id][tid_in_grp];
                uint32_t b1 = smem.main.sB[0][cn + group_id][tid_in_grp + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    svdq_mma_m16n8k64_s4(
                        iacc[im][in][0], iacc[im][in][1], iacc[im][in][2], iacc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b0, b1, 0, 0, 0, 0);
                }
            }

            float sx0[2], sx1[2], sw0[4], sw1[4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = warp_m + im * 16 + group_id;
                sx0[im] = smem.main.sAsc[0][r0];
                sx1[im] = smem.main.sAsc[0][r0 + 8];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int cn = warp_n + in * 8;
                sw0[in] = smem.main.sBsc[0][cn + tid_in_grp * 2 + 0];
                sw1[in] = smem.main.sBsc[0][cn + tid_in_grp * 2 + 1];
            }
            __syncthreads();

            if (g + 1 < n_groups) {
                issue_stage(step0 + 2, 0);
                svdq_cp_async_wait<1>();
            } else {
                svdq_cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = warp_m + im * 16 + group_id;
                int r1 = r0 + 8;
                a_frag[im][0] = smem.main.sA[1][r0][tid_in_grp];
                a_frag[im][1] = smem.main.sA[1][r1][tid_in_grp];
                a_frag[im][2] = smem.main.sA[1][r0][tid_in_grp + 4];
                a_frag[im][3] = smem.main.sA[1][r1][tid_in_grp + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int cn = warp_n + in * 8;
                uint32_t b0 = smem.main.sB[1][cn + group_id][tid_in_grp];
                uint32_t b1 = smem.main.sB[1][cn + group_id][tid_in_grp + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    int d0, d1, d2, d3;
                    svdq_mma_m16n8k64_s4(
                        d0, d1, d2, d3,
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b0, b1,
                        iacc[im][in][0], iacc[im][in][1], iacc[im][in][2], iacc[im][in][3]);
                    acc[im][in][0] = fmaf(sx0[im] * sw0[in], svdq_i32_to_f32_magic(d0), acc[im][in][0]);
                    acc[im][in][1] = fmaf(sx0[im] * sw1[in], svdq_i32_to_f32_magic(d1), acc[im][in][1]);
                    acc[im][in][2] = fmaf(sx1[im] * sw0[in], svdq_i32_to_f32_magic(d2), acc[im][in][2]);
                    acc[im][in][3] = fmaf(sx1[im] * sw1[in], svdq_i32_to_f32_magic(d3), acc[im][in][3]);
                }
            }
            if (g + 1 < n_groups) __syncthreads();
        }
    }

    if constexpr (FUSE_LORA) {
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 128 + tid;
            int row = idx >> 2;
            int col8 = (idx & 3) * 8;
            int gm = tile_m + row;
            int gn = tile_n + row;
            svdq_cp_async_16b_zero(&smem.epi.sH[row][col8],  H_lora + (size_t)gm * 32 + col8,  gm < B);
            svdq_cp_async_16b_zero(&smem.epi.sL1[row][col8], L1_lora + (size_t)gn * 32 + col8, gn < M);
        }
        svdq_cp_async_commit();
        svdq_cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int rk = 0; rk < 32; rk += 16) {
            uint32_t ha[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = warp_m + im * 16 + group_id;
                int r1 = r0 + 8;
                int c0 = rk + tid_in_grp * 2;
                int c1 = c0 + 8;
                ha[im][0] = *reinterpret_cast<const uint32_t*>(&smem.epi.sH[r0][c0]);
                ha[im][1] = *reinterpret_cast<const uint32_t*>(&smem.epi.sH[r1][c0]);
                ha[im][2] = *reinterpret_cast<const uint32_t*>(&smem.epi.sH[r0][c1]);
                ha[im][3] = *reinterpret_cast<const uint32_t*>(&smem.epi.sH[r1][c1]);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int rn = warp_n + in * 8 + group_id;
                int c0 = rk + tid_in_grp * 2;
                int c1 = c0 + 8;
                uint32_t lb0 = *reinterpret_cast<const uint32_t*>(&smem.epi.sL1[rn][c0]);
                uint32_t lb1 = *reinterpret_cast<const uint32_t*>(&smem.epi.sL1[rn][c1]);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    svdq_mma_m16n8k16_f16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        ha[im][0], ha[im][1], ha[im][2], ha[im][3],
                        lb0, lb1,
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                }
            }
        }
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = tile_m + warp_m + im * 16 + group_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = tile_n + warp_n + in * 8 + tid_in_grp * 2;
            float b0 = (bias != nullptr && c0 < M) ? __ldg(bias + c0) : 0.0f;
            float b1 = (bias != nullptr && c0 + 1 < M) ? __ldg(bias + c0 + 1) : 0.0f;
            if (r0 < B) {
                if (((M & 1) == 0) && c0 + 1 < M) {
                    *reinterpret_cast<float2*>(&Y[(size_t)r0 * M + c0]) = make_float2(acc[im][in][0] + b0, acc[im][in][1] + b1);
                } else {
                    if (c0 < M) Y[(size_t)r0 * M + c0] = acc[im][in][0] + b0;
                    if (c0 + 1 < M) Y[(size_t)r0 * M + c0 + 1] = acc[im][in][1] + b1;
                }
            }
            if (r1 < B) {
                if (((M & 1) == 0) && c0 + 1 < M) {
                    *reinterpret_cast<float2*>(&Y[(size_t)r1 * M + c0]) = make_float2(acc[im][in][2] + b0, acc[im][in][3] + b1);
                } else {
                    if (c0 < M) Y[(size_t)r1 * M + c0] = acc[im][in][2] + b0;
                    if (c0 + 1 < M) Y[(size_t)r1 * M + c0 + 1] = acc[im][in][3] + b1;
                }
            }
        }
    }
#else
    // Turing (sm_75) portable fallback: 128 threads cover 64 x 64 output elements
    int tile_n = blockIdx.x * 64;
    int tile_m = blockIdx.y * 64;
    int k_u32 = K >> 3;
    int n_groups = K / GROUP;
    int u_per_g = GROUP >> 3;
    for (int idx = threadIdx.x; idx < 64 * 64; idx += blockDim.x) {
        int lm = idx >> 6;
        int ln = idx & 63;
        int gm = tile_m + lm;
        int gn = tile_n + ln;
        if (gm >= B || gn >= M) continue;
        float sum = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            float sx = __half2float(X_sc[(size_t)gm * n_groups + g]);
            float sw = __half2float(W_sc[(size_t)gn * n_groups + g]);
            int dot = 0;
            for (int u = 0; u < u_per_g; ++u) {
                uint32_t px = X_s4[(size_t)gm * k_u32 + g * u_per_g + u];
                uint32_t pw = W_s4[(size_t)gn * k_u32 + g * u_per_g + u];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int qx = (int)(px << (28 - j * 4)) >> 28;
                    int qw = (int)(pw << (28 - j * 4)) >> 28;
                    dot += qx * qw;
                }
            }
            sum = fmaf(sx * sw, (float)dot, sum);
        }
        if constexpr (FUSE_LORA) {
            float sl = 0.0f;
            for (int r = 0; r < 32; ++r) {
                sl = fmaf(__half2float(H_lora[(size_t)gm * 32 + r]),
                          __half2float(L1_lora[(size_t)gn * 32 + r]), sl);
            }
            sum += sl;
        }
        if (bias != nullptr) sum += bias[gn];
        Y[(size_t)gm * M + gn] = sum;
    }
#endif
}

extern "C" {

__global__ void svdquant_quant_fp16_to_s4_g64_kernel(
    const half* __restrict__ X, uint32_t* __restrict__ X_s4, half* __restrict__ X_sc, int K
) { svdq_quant_to_s4_impl<64, false, false>(X, nullptr, X_s4, X_sc, K); }

__global__ void svdquant_quant_fp16_to_s4_g128_kernel(
    const half* __restrict__ X, uint32_t* __restrict__ X_s4, half* __restrict__ X_sc, int K
) { svdq_quant_to_s4_impl<128, false, false>(X, nullptr, X_s4, X_sc, K); }

__global__ void svdquant_quant_fp32_to_s4_f16_g64_kernel(
    const float* __restrict__ X, half* __restrict__ X_f16, uint32_t* __restrict__ X_s4, half* __restrict__ X_sc, int K
) { svdq_quant_to_s4_impl<64, true, true>(X, X_f16, X_s4, X_sc, K); }

__global__ void svdquant_quant_fp32_to_s4_f16_g128_kernel(
    const float* __restrict__ X, half* __restrict__ X_f16, uint32_t* __restrict__ X_s4, half* __restrict__ X_sc, int K
) { svdq_quant_to_s4_impl<128, true, true>(X, X_f16, X_s4, X_sc, K); }

__global__ void __launch_bounds__(128, 2) svdquant_lora_down_f16_kernel(
    const half* __restrict__ X_f16, const half* __restrict__ L2_f16, half* __restrict__ H_out, int B, int K
) { svdq_lora_down_f16_impl(X_f16, L2_f16, H_out, B, K); }

__global__ void __launch_bounds__(128, 2) svdquant_w4a4_mma_s4_g64_fused_kernel(
    const uint32_t* __restrict__ X_s4, const half* __restrict__ X_sc,
    const uint32_t* __restrict__ W_s4, const half* __restrict__ W_sc,
    const half* __restrict__ H_lora, const half* __restrict__ L1_lora,
    const float* __restrict__ bias, float* __restrict__ Y, int B, int M, int K
) { svdq_w4a4_mma_impl<true, 64>(X_s4, X_sc, W_s4, W_sc, H_lora, L1_lora, bias, Y, B, M, K); }

__global__ void __launch_bounds__(128, 2) svdquant_w4a4_mma_s4_g128_fused_kernel(
    const uint32_t* __restrict__ X_s4, const half* __restrict__ X_sc,
    const uint32_t* __restrict__ W_s4, const half* __restrict__ W_sc,
    const half* __restrict__ H_lora, const half* __restrict__ L1_lora,
    const float* __restrict__ bias, float* __restrict__ Y, int B, int M, int K
) { svdq_w4a4_mma_impl<true, 128>(X_s4, X_sc, W_s4, W_sc, H_lora, L1_lora, bias, Y, B, M, K); }

__global__ void __launch_bounds__(128, 2) svdquant_w4a4_mma_s4_g64_sep_kernel(
    const uint32_t* __restrict__ X_s4, const half* __restrict__ X_sc,
    const uint32_t* __restrict__ W_s4, const half* __restrict__ W_sc,
    const float* __restrict__ bias, float* __restrict__ Y, int B, int M, int K
) { svdq_w4a4_mma_impl<false, 64>(X_s4, X_sc, W_s4, W_sc, nullptr, nullptr, bias, Y, B, M, K); }

__global__ void __launch_bounds__(128, 2) svdquant_w4a4_mma_s4_g128_sep_kernel(
    const uint32_t* __restrict__ X_s4, const half* __restrict__ X_sc,
    const uint32_t* __restrict__ W_s4, const half* __restrict__ W_sc,
    const float* __restrict__ bias, float* __restrict__ Y, int B, int M, int K
) { svdq_w4a4_mma_impl<false, 128>(X_s4, X_sc, W_s4, W_sc, nullptr, nullptr, bias, Y, B, M, K); }

} // extern "C"
