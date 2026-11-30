// Glacier.Inference NariQ Trellis-Coded Quantization CUDA Kernels (GGML_TYPE_TRL1..TRL6)
// High-throughput bit-exact FP32 16x16 tile decode (0x83DCD12Du unsigned IDP4A.U8 with zero >>2 shift,
// PRMT/shift-sharing bit extraction for TRL2/TRL4, zero-u2 TRL3, dynamic-SMEM warp-shuffle FWHT,
// fused SwiGLU+Pre-RHT, and 4-warp/8-warp contiguous Split-K!)
#pragma once

#include "common.cuh"

extern "C" {

// =========================================================================
// Shared Warp-Shuffle FWHT helper for dynamic SMEM (zero static 16 KB bloat!)
// Runs stages h = 1..16 in registers via __shfl_xor_sync, h = 32..block_len/4 in smem,
// and fuses the final h = block_len/2 butterfly with scale + s16 multiply!
// =========================================================================
__device__ __forceinline__ void trellis_pre_rht_finish(
    float* __restrict__ smem,
    const uint16_t* __restrict__ s16_fp16,
    float* __restrict__ x_rot,
    int b0,
    int block_len
) {
    int tid = threadIdx.x;
    if (block_len == 128) {
        __syncthreads();
        if (tid < 64) {
            int idx0 = ((tid & ~31) << 1) | (tid & 31);
            int idx1 = idx0 | 32;
            float a = smem[idx0], b = smem[idx1];
            smem[idx0] = a + b; smem[idx1] = a - b;
        }
        __syncthreads();
        if (tid < 64) {
            int idx0 = tid;
            int idx1 = tid + 64;
            float a = smem[idx0], b = smem[idx1];
            float c = 0.08838834764831845f; // 1 / sqrt(128)
            float s0 = __half2float(*reinterpret_cast<const __half*>(&s16_fp16[(b0 + idx0) >> 4]));
            float s1 = __half2float(*reinterpret_cast<const __half*>(&s16_fp16[(b0 + idx1) >> 4]));
            x_rot[b0 + idx0] = ((a + b) * c) * s0;
            x_rot[b0 + idx1] = ((a - b) * c) * s1;
        }
        return;
    }

    __syncthreads();
    int half = block_len >> 1;
    int start_h = (block_len >= 32) ? 32 : 1;
    for (int h = start_h; h < half; h <<= 1) {
        int mask = h - 1;
        for (int p = tid; p < half; p += blockDim.x) {
            int idx0 = ((p & ~mask) << 1) | (p & mask);
            int idx1 = idx0 | h;
            float a = smem[idx0];
            float b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
        }
        __syncthreads();
    }

    float c = rsqrtf((float)block_len);
    if (block_len >= 64 || block_len < 32) {
        // Fuse final butterfly h = half with scale + s16 store (saves 1 __syncthreads() + smem write/read)
        for (int p = tid; p < half; p += blockDim.x) {
            float a = smem[p];
            float b = smem[p + half];
            int g0 = b0 + p;
            int g1 = b0 + p + half;
            float s0 = __half2float(*reinterpret_cast<const __half*>(&s16_fp16[g0 >> 4]));
            float s1 = __half2float(*reinterpret_cast<const __half*>(&s16_fp16[g1 >> 4]));
            x_rot[g0] = ((a + b) * c) * s0;
            x_rot[g1] = ((a - b) * c) * s1;
        }
    } else {
        // block_len == 32: all 5 stages already done in warp shuffle
        for (int i = tid; i < block_len; i += blockDim.x) {
            int gi = b0 + i;
            float s = __half2float(*reinterpret_cast<const __half*>(&s16_fp16[gi >> 4]));
            x_rot[gi] = (smem[i] * c) * s;
        }
    }
}

// =========================================================================
// 1. Pre-transform with FUSED s16 scaling (dynamic SMEM = block_len * 4 B):
//    x_rot[r, gi] = T_cols(pre * gather_pin(x[r, :]))[gi] * s16[gi >> 4]
//    Supports batched rows via blockIdx.y (0 for decode).
// =========================================================================
__global__ void trellis_pre_rht(
    const float* __restrict__ x,
    const float* __restrict__ pre,
    const int* __restrict__ pin,
    const uint16_t* __restrict__ s16_fp16,
    float* __restrict__ x_rot,
    int K,
    int kind,
    int block_len,
    int has_pin
) {
    int row = blockIdx.y;
    const float* xr = x + (size_t)row * K;
    float* xro = x_rot + (size_t)row * K;

    if (kind == 0) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < K) {
            int src = has_pin ? pin[idx] : idx;
            float s = __half2float(*reinterpret_cast<const __half*>(&s16_fp16[idx >> 4]));
            xro[idx] = (xr[src] * pre[idx]) * s;
        }
        return;
    }

    extern __shared__ float smem[];
    int b0 = blockIdx.x * block_len;

    if (block_len >= 32) {
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int nwarps = blockDim.x >> 5;
        for (int base = warp * 32; base < block_len; base += nwarps * 32) {
            int i = base + lane;
            int gi = b0 + i;
            int src = has_pin ? pin[gi] : gi;
            float v = xr[src] * pre[gi];
            #pragma unroll
            for (int h = 1; h < 32; h <<= 1) {
                float other = __shfl_xor_sync(0xFFFFFFFFu, v, h);
                v = ((lane & h) == 0) ? (v + other) : (other - v);
            }
            smem[i] = v;
        }
    } else {
        for (int i = threadIdx.x; i < block_len; i += blockDim.x) {
            int gi = b0 + i;
            int src = has_pin ? pin[gi] : gi;
            smem[i] = xr[src] * pre[gi];
        }
    }

    trellis_pre_rht_finish(smem, s16_fp16, xro, b0, block_len);
}

// =========================================================================
// 1b. Fused SwiGLU + Pre-RHT + s16 scaling (eliminates 112 q35_swiglu kernels/token!):
//     x_rot[r, gi] = T_cols(pre * gather_pin(silu(gate[r,:]) * up[r,:]))[gi] * s16[gi >> 4]
// =========================================================================
__global__ void trellis_pre_rht_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ pre,
    const int* __restrict__ pin,
    const uint16_t* __restrict__ s16_fp16,
    float* __restrict__ x_rot,
    int K,
    int kind,
    int block_len,
    int has_pin
) {
    int row = blockIdx.y;
    const float* gr = gate + (size_t)row * K;
    const float* ur = up + (size_t)row * K;
    float* xro = x_rot + (size_t)row * K;

    if (kind == 0) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < K) {
            int src = has_pin ? pin[idx] : idx;
            float g = gr[src];
            float act = (g / (1.0f + __expf(-g))) * ur[src];
            float s = __half2float(*reinterpret_cast<const __half*>(&s16_fp16[idx >> 4]));
            xro[idx] = (act * pre[idx]) * s;
        }
        return;
    }

    extern __shared__ float smem[];
    int b0 = blockIdx.x * block_len;

    if (block_len >= 32) {
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int nwarps = blockDim.x >> 5;
        for (int base = warp * 32; base < block_len; base += nwarps * 32) {
            int i = base + lane;
            int gi = b0 + i;
            int src = has_pin ? pin[gi] : gi;
            float g = gr[src];
            float v = ((g / (1.0f + __expf(-g))) * ur[src]) * pre[gi];
            #pragma unroll
            for (int h = 1; h < 32; h <<= 1) {
                float other = __shfl_xor_sync(0xFFFFFFFFu, v, h);
                v = ((lane & h) == 0) ? (v + other) : (other - v);
            }
            smem[i] = v;
        }
    } else {
        for (int i = threadIdx.x; i < block_len; i += blockDim.x) {
            int gi = b0 + i;
            int src = has_pin ? pin[gi] : gi;
            float g = gr[src];
            smem[i] = ((g / (1.0f + __expf(-g))) * ur[src]) * pre[gi];
        }
    }

    trellis_pre_rht_finish(smem, s16_fp16, xro, b0, block_len);
}

// Bit-exact 4x scaled decode via unsigned IDP.4A.U8.U8:
// Masking & 0xFCFCFCFCu yields 4 * (byte >> 2) in every byte (0..252), eliminating >> 2 (SHF.R)
// on every single weight across the entire model! Final acc is multiplied by 0.25f once after K-loop.
__device__ __forceinline__ float trl_decode_4x_f32(uint32_t state) {
    uint32_t xv = state * 0x83DCD12Du;
    uint32_t u4 = __dp4a(xv & 0xFCFCFCFCu, 0x01010101u, 0x4B000000u);
    return __uint_as_float(u4) - 8389112.0f; // 4.0f * (u - 126.0f), 100% bit-exact!
}

// Contiguous K-slice [i_begin, i_end) accumulator in full FP32 (returns 4x-scaled acc0, acc1)
__device__ __forceinline__ void trl_gemv_warp_range(
    const uint32_t* __restrict__ code_words,
    const float* __restrict__ x_rot,
    int J,
    int kt,
    int bits,
    int lane,
    int i_begin,
    int i_end,
    float& acc0,
    float& acc1
) {
    int cb = (lane & 3) << 1;
    size_t tile_row_base = (size_t)J * kt;

    if (bits == 2) {
        int start0 = (16 * lane + 498) & 511;
        int w0 = start0 >> 5;
        int w1 = (w0 + 1) & 15;
        bool odd_lane = (lane & 1) != 0;

        #pragma unroll 4
        for (int i = i_begin; i < i_end; i++) {
            const uint32_t* t = code_words + ((tile_row_base + i) << 4);
            uint32_t u0 = __ldg(&t[w0]);
            uint32_t h0 = odd_lane ? u0 : __byte_perm(__ldg(&t[w1]), u0, 0x5432);

            int xb = (i << 4) + cb;
            float2 x01 = __ldg(reinterpret_cast<const float2*>(&x_rot[xb]));
            float2 x89 = __ldg(reinterpret_cast<const float2*>(&x_rot[xb + 8]));

            // Share 3 left shifts (h2, h4, h6) across pairs (s0,s4), (s1,s5), (s2,s6) via PRMT/SHR;
            // (s3, s7) come directly from h0 with zero shifts! (11 ops instead of 16 ops per tile!)
            uint32_t h2 = h0 << 2;
            acc0 = fmaf(trl_decode_4x_f32(h2 >> 16),                     x01.x, acc0);
            acc1 = fmaf(trl_decode_4x_f32(__byte_perm(h2, 0u, 0x4421)),  x01.x, acc1);

            uint32_t h4 = h0 << 4;
            acc0 = fmaf(trl_decode_4x_f32(h4 >> 16),                     x01.y, acc0);
            acc1 = fmaf(trl_decode_4x_f32(__byte_perm(h4, 0u, 0x4421)),  x01.y, acc1);

            uint32_t h6 = h0 << 6;
            acc0 = fmaf(trl_decode_4x_f32(h6 >> 16),                     x89.x, acc0);
            acc1 = fmaf(trl_decode_4x_f32(__byte_perm(h6, 0u, 0x4421)),  x89.x, acc1);

            acc0 = fmaf(trl_decode_4x_f32(__byte_perm(h0, 0u, 0x4421)),  x89.y, acc0);
            acc1 = fmaf(trl_decode_4x_f32(h0 & 0xFFFFu),                 x89.y, acc1);
        }
    } else if (bits == 3) {
        // For bits == 3, o0 = ((24*lane + 755) & 31) is always in {3, 11, 19, 27} <= 27,
        // so o0 + 21 + 16 <= 64: all 8 states always fit in u0 and u1 (ZERO u2 load!).
        int start0 = (24 * lane + 755) % 768;
        int w0 = start0 >> 5;
        int w1 = (w0 + 1 == 24) ? 0 : (w0 + 1);
        int o0 = start0 & 31;

        #pragma unroll 4
        for (int i = i_begin; i < i_end; i++) {
            const uint32_t* t = code_words + (tile_row_base + i) * 24;
            uint32_t u0 = __ldg(&t[w0]);
            uint32_t u1 = __ldg(&t[w1]);
            uint32_t hi  = __funnelshift_l(u1, u0, o0);
            uint32_t mid = u1 << o0;

            int xb = (i << 4) + cb;
            float2 x01 = __ldg(reinterpret_cast<const float2*>(&x_rot[xb]));
            float2 x89 = __ldg(reinterpret_cast<const float2*>(&x_rot[xb + 8]));

            acc0 = fmaf(trl_decode_4x_f32(hi >> 16),                              x01.x, acc0);
            acc0 = fmaf(trl_decode_4x_f32((hi >> 13) & 0xFFFFu),                  x01.y, acc0);
            acc0 = fmaf(trl_decode_4x_f32((hi >> 10) & 0xFFFFu),                  x89.x, acc0);
            acc0 = fmaf(trl_decode_4x_f32((hi >> 7)  & 0xFFFFu),                  x89.y, acc0);
            acc1 = fmaf(trl_decode_4x_f32((hi >> 4)  & 0xFFFFu),                  x01.x, acc1);
            acc1 = fmaf(trl_decode_4x_f32((hi >> 1)  & 0xFFFFu),                  x01.y, acc1);
            acc1 = fmaf(trl_decode_4x_f32(__funnelshift_l(mid, hi, 18) >> 16),    x89.x, acc1);
            acc1 = fmaf(trl_decode_4x_f32(__funnelshift_l(mid, hi, 21) >> 16),    x89.y, acc1);
        }
    } else if (bits == 4) {
        // For bits == 4, start0 = (32*lane + 1012) & 1023 => o0 == 20 ALWAYS!
        // o0 + 28 + 16 == 64 => zero u2, zero 64-bit shifts, s3/s5/s7 byte-aligned in u1!
        int w0 = (lane + 31) & 31;
        int w1 = lane;

        #pragma unroll 4
        for (int i = i_begin; i < i_end; i++) {
            const uint32_t* t = code_words + ((tile_row_base + i) << 5);
            uint32_t u0 = __ldg(&t[w0]);
            uint32_t u1 = __ldg(&t[w1]);
            uint32_t hi = __funnelshift_l(u1, u0, 20);
            uint32_t u1_4 = u1 << 4;

            int xb = (i << 4) + cb;
            float2 x01 = __ldg(reinterpret_cast<const float2*>(&x_rot[xb]));
            float2 x89 = __ldg(reinterpret_cast<const float2*>(&x_rot[xb + 8]));

            acc0 = fmaf(trl_decode_4x_f32(hi >> 16),                        x01.x, acc0);
            acc1 = fmaf(trl_decode_4x_f32(u1_4 >> 16),                      x01.x, acc1);

            acc0 = fmaf(trl_decode_4x_f32((hi >> 12) & 0xFFFFu),            x01.y, acc0);
            acc1 = fmaf(trl_decode_4x_f32(__byte_perm(u1, 0u, 0x4421)),     x01.y, acc1);

            acc0 = fmaf(trl_decode_4x_f32(__byte_perm(hi, 0u, 0x4421)),     x89.x, acc0);
            acc1 = fmaf(trl_decode_4x_f32(__byte_perm(u1_4, 0u, 0x4421)),   x89.x, acc1);

            acc0 = fmaf(trl_decode_4x_f32(u1 >> 16),                        x89.y, acc0);
            acc1 = fmaf(trl_decode_4x_f32(u1 & 0xFFFFu),                    x89.y, acc1);
        }
    } else {
        int nw = 8 * bits;
        int total = 256 * bits;
        int start0 = ((8 * lane + 1) * bits - 16 + total) % total;
        int w0 = start0 >> 5;
        int w1 = (w0 + 1) % nw;
        int w2 = (w0 + 2) % nw;
        int o0 = start0 & 31;
        bool need_u2 = (o0 + 7 * bits + 16) > 64;

        for (int i = i_begin; i < i_end; i++) {
            const uint32_t* t = code_words + (tile_row_base + i) * nw;
            uint32_t u0 = __ldg(&t[w0]);
            uint32_t u1 = __ldg(&t[w1]);
            uint32_t u2 = need_u2 ? __ldg(&t[w2]) : 0u;
            uint32_t hi  = __funnelshift_l(u1, u0, o0);
            uint32_t mid = __funnelshift_l(u2, u1, o0);
            uint64_t win = ((uint64_t)hi << 32) | (uint64_t)mid;

            int xb = (i << 4) + cb;
            float2 x01 = __ldg(reinterpret_cast<const float2*>(&x_rot[xb]));
            float2 x89 = __ldg(reinterpret_cast<const float2*>(&x_rot[xb + 8]));

            acc0 = fmaf(trl_decode_4x_f32((uint32_t)(win >> 48)), x01.x, acc0); win <<= bits;
            acc0 = fmaf(trl_decode_4x_f32((uint32_t)(win >> 48)), x01.y, acc0); win <<= bits;
            acc0 = fmaf(trl_decode_4x_f32((uint32_t)(win >> 48)), x89.x, acc0); win <<= bits;
            acc0 = fmaf(trl_decode_4x_f32((uint32_t)(win >> 48)), x89.y, acc0); win <<= bits;

            acc1 = fmaf(trl_decode_4x_f32((uint32_t)(win >> 48)), x01.x, acc1); win <<= bits;
            acc1 = fmaf(trl_decode_4x_f32((uint32_t)(win >> 48)), x01.y, acc1); win <<= bits;
            acc1 = fmaf(trl_decode_4x_f32((uint32_t)(win >> 48)), x89.x, acc1); win <<= bits;
            acc1 = fmaf(trl_decode_4x_f32((uint32_t)(win >> 48)), x89.y, acc1);
        }
    }
}

__global__ void trellis_gemv(
    const uint32_t* __restrict__ code_words,
    const float* __restrict__ x_rot,
    float* __restrict__ y_rot,
    int K,
    int N,
    int bits
) {
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int J = blockIdx.x * 4 + warp_id;
    if (J * 16 >= N) return;

    float acc0 = 0.0f, acc1 = 0.0f;
    trl_gemv_warp_range(code_words, x_rot, J, K >> 4, bits, lane, 0, K >> 4, acc0, acc1);

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    if ((lane & 3) == 0) {
        int r = lane >> 2;
        y_rot[(J << 4) + r]     = acc0 * 0.25f;
        y_rot[(J << 4) + r + 8] = acc1 * 0.25f;
    }
}

__global__ void trellis_gemv_splitk(
    const uint32_t* __restrict__ code_words,
    const float* __restrict__ x_rot,
    float* __restrict__ y_rot,
    int K,
    int N,
    int bits
) {
    int J = blockIdx.x;
    if (J * 16 >= N) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kt = K >> 4;
    int chunk = (kt + 3) >> 2;
    int i_begin = warp_id * chunk;
    int i_end = min(kt, i_begin + chunk);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (i_begin < i_end) {
        trl_gemv_warp_range(code_words, x_rot, J, kt, bits, lane, i_begin, i_end, acc0, acc1);
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    __shared__ float s_part[4][16];
    if ((lane & 3) == 0) {
        int r = lane >> 2;
        s_part[warp_id][r] = acc0;
        s_part[warp_id][r + 8] = acc1;
    }
    __syncthreads();

    if (tid < 16) {
        y_rot[(J << 4) + tid] = (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid]) * 0.25f;
    }
}

// 8-warp Split-K (256 threads per 16-row tile): doubles SM saturation for small-N matrices (N <= 2048, e.g. KW/VW)!
__global__ void trellis_gemv_splitk8(
    const uint32_t* __restrict__ code_words,
    const float* __restrict__ x_rot,
    float* __restrict__ y_rot,
    int K,
    int N,
    int bits
) {
    int J = blockIdx.x;
    if (J * 16 >= N) return;

    int tid = threadIdx.x; // 0..255
    int warp_id = tid >> 5; // 0..7
    int lane = tid & 31;
    int kt = K >> 4;
    int chunk = (kt + 7) >> 3;
    int i_begin = warp_id * chunk;
    int i_end = min(kt, i_begin + chunk);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (i_begin < i_end) {
        trl_gemv_warp_range(code_words, x_rot, J, kt, bits, lane, i_begin, i_end, acc0, acc1);
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    __shared__ float s_part[8][16];
    if ((lane & 3) == 0) {
        int r = lane >> 2;
        s_part[warp_id][r] = acc0;
        s_part[warp_id][r + 8] = acc1;
    }
    __syncthreads();

    if (tid < 16) {
        float s = (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid])
                + (s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid]);
        y_rot[(J << 4) + tid] = s * 0.25f;
    }
}

// =========================================================================
// 3. Post-RHT with Warp-Shuffle FWHT (h = 1..16) + Fused Final Butterfly + Dynamic SMEM!
//    Eliminates 6 __syncthreads() per call AND drops static 16 KB SMEM to block_len * 4 B!
// =========================================================================
__global__ void trellis_post_rht(
    const float* __restrict__ y_rot,
    const float* __restrict__ post,
    float* __restrict__ y_scaled,
    int N,
    int kind,
    int block_len,
    int out_offset
) {
    int row = blockIdx.y;
    const float* yri = y_rot + (size_t)row * N;
    float* yso = y_scaled + (size_t)row * N + out_offset;

    if (kind == 0) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < N) {
            yso[idx] = yri[idx] * post[idx];
        }
        return;
    }

    extern __shared__ float smem[];
    int b0 = blockIdx.x * block_len;
    int tid = threadIdx.x;

    if (block_len >= 32) {
        int warp = tid >> 5;
        int lane = tid & 31;
        int nwarps = blockDim.x >> 5;
        for (int base = warp * 32; base < block_len; base += nwarps * 32) {
            int i = base + lane;
            float v = yri[b0 + i];
            #pragma unroll
            for (int h = 1; h < 32; h <<= 1) {
                float other = __shfl_xor_sync(0xFFFFFFFFu, v, h);
                v = ((lane & h) == 0) ? (v + other) : (other - v);
            }
            smem[i] = v;
        }
    } else {
        for (int i = tid; i < block_len; i += blockDim.x) {
            smem[i] = yri[b0 + i];
        }
    }

    if (block_len == 128) {
        __syncthreads();
        if (tid < 64) {
            int idx0 = ((tid & ~31) << 1) | (tid & 31);
            int idx1 = idx0 | 32;
            float a = smem[idx0], b = smem[idx1];
            smem[idx0] = a + b; smem[idx1] = a - b;
        }
        __syncthreads();
        if (tid < 64) {
            float a = smem[tid], b = smem[tid + 64];
            float c = 0.08838834764831845f; // 1 / sqrt(128)
            int g0 = b0 + tid;
            int g1 = b0 + tid + 64;
            yso[g0] = ((a + b) * c) * post[g0];
            yso[g1] = ((a - b) * c) * post[g1];
        }
        return;
    }

    __syncthreads();
    int half = block_len >> 1;
    int start_h = (block_len >= 32) ? 32 : 1;
    for (int h = start_h; h < half; h <<= 1) {
        int mask = h - 1;
        for (int p = tid; p < half; p += blockDim.x) {
            int idx0 = ((p & ~mask) << 1) | (p & mask);
            int idx1 = idx0 | h;
            float a = smem[idx0];
            float b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
        }
        __syncthreads();
    }

    float c = rsqrtf((float)block_len);
    if (block_len >= 64 || block_len < 32) {
        for (int p = tid; p < half; p += blockDim.x) {
            float a = smem[p];
            float b = smem[p + half];
            int g0 = b0 + p;
            int g1 = b0 + p + half;
            yso[g0] = ((a + b) * c) * post[g0];
            yso[g1] = ((a - b) * c) * post[g1];
        }
    } else {
        for (int i = tid; i < block_len; i += blockDim.x) {
            int gi = b0 + i;
            yso[gi] = (smem[i] * c) * post[gi];
        }
    }
}

__global__ void trellis_gather_f32(
    const float* __restrict__ src,
    const int* __restrict__ gather_idx,
    float* __restrict__ dst,
    int N
) {
    int row = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        dst[(size_t)row * N + idx] = src[(size_t)row * N + gather_idx[idx]];
    }
}

} // extern "C"

// =========================================================================
// 4. NariQ Tensor Core MMA (sm_80+: m16n8k16, cp.async pipelined, h_grid+pack_fma,
//    per-128-block power-of-two FP16 B-fragment prepare, deterministic Split-K + fused epilogue!)
// =========================================================================
static __constant__ uint32_t k_trl_pack = 0x10000u;

template <int BITS>
struct TrlPlan {
    static constexpr int NW = 8 * BITS;
    static constexpr int TOTAL = 256 * BITS;
    static constexpr int SPAN = 16 / BITS + 1;
    static constexpr int ANCH = (8 + SPAN - 1) / SPAN;
    int hi[ANCH], lo[ANCH], sh[ANCH];
    __device__ __forceinline__ explicit TrlPlan(int lane) {
        #pragma unroll
        for (int a = 0; a < ANCH; ++a) {
            const int e = ((8 * lane + 7 - a * SPAN + 1) * BITS) % TOTAL;
            const int w0 = ((e - 32 + TOTAL) >> 5) % NW;
            hi[a] = w0;
            lo[a] = (w0 + 1) % NW;
            sh[a] = 32 - (e & 31);
        }
    }
};

template <int C>
__device__ __forceinline__ uint32_t trl_low16(uint32_t r) {
    if constexpr (C == 0) return r & 0xFFFFu;
    else if constexpr (C == 16) return r >> 16;
    else if constexpr (C % 8 == 0) return __byte_perm(r, 0u, 0x4400u | ((C / 8 + 1) << 4) | (C / 8));
    else return (r >> C) & 0xFFFFu;
}

template <int BITS, int I>
__device__ __forceinline__ uint32_t trl_state(const uint32_t (&r)[TrlPlan<BITS>::ANCH]) {
    constexpr int A = (7 - I) / TrlPlan<BITS>::SPAN;
    constexpr int ANCHOR = 7 - A * TrlPlan<BITS>::SPAN;
    return trl_low16<(ANCHOR - I) * BITS>(r[A]);
}

template <int BITS>
__device__ __forceinline__ void trl_anchors(const uint32_t (&w)[2 * TrlPlan<BITS>::ANCH], const TrlPlan<BITS>& plan, uint32_t (&r)[TrlPlan<BITS>::ANCH]) {
    #pragma unroll
    for (int x = 0; x < TrlPlan<BITS>::ANCH; ++x)
        r[x] = __funnelshift_rc(w[2 * x], w[2 * x + 1], plan.sh[x]);
}

__device__ __forceinline__ uint32_t trl_h_grid(uint32_t st) {
    return __dp4a((st * 0x83DCD12Du) & 0xFCFCFCFCu, 0x01010101u, 0x6400u);
}

template <int BITS, int I>
__device__ __forceinline__ uint32_t trl_masked(const uint32_t (&r)[TrlPlan<BITS>::ANCH]) {
    return (trl_state<BITS, I>(r) * 0x83DCD12Du) & 0xFCFCFCFCu;
}

__device__ __forceinline__ uint32_t trl_pack_fma(uint32_t lo, uint32_t hi) {
    return __dp4a(lo, 0x01010101u, __dp4a(hi, 0x01010101u, 0u) * k_trl_pack + 0x64006400u);
}

template <int BITS>
__device__ __forceinline__ void trl_decode_raw(const uint32_t (&w)[2 * TrlPlan<BITS>::ANCH], const TrlPlan<BITS>& plan, uint32_t (&a)[4]) {
    uint32_t r[TrlPlan<BITS>::ANCH];
    trl_anchors<BITS>(w, plan, r);
    const uint32_t f0 = trl_h_grid(trl_state<BITS, 0>(r)), f1 = trl_h_grid(trl_state<BITS, 1>(r));
    const uint32_t f2 = trl_h_grid(trl_state<BITS, 2>(r)), f3 = trl_h_grid(trl_state<BITS, 3>(r));
    const uint32_t f4 = trl_h_grid(trl_state<BITS, 4>(r)), f5 = trl_h_grid(trl_state<BITS, 5>(r));
    const uint32_t f6 = trl_h_grid(trl_state<BITS, 6>(r)), f7 = trl_h_grid(trl_state<BITS, 7>(r));
    a[0] = __byte_perm(f0, f1, 0x5410);
    a[1] = __byte_perm(f4, f5, 0x5410);
    a[2] = __byte_perm(f2, f3, 0x5410);
    a[3] = __byte_perm(f6, f7, 0x5410);
}

__device__ __forceinline__ void trl_decode2_raw(const uint32_t (&w)[2], const TrlPlan<2>& plan, uint32_t (&a)[4]) {
    const uint32_t r = __funnelshift_rc(w[0], w[1], plan.sh[0]);
    const uint32_t r2 = r << 2, r4 = r << 4, r6 = r << 6;
    uint32_t s[8];
    s[0] = r2 >> 16; s[1] = r4 >> 16; s[2] = r6 >> 16;
    s[3] = __byte_perm(r, 0u, 0x4421); s[4] = __byte_perm(r2, 0u, 0x4421);
    s[5] = __byte_perm(r4, 0u, 0x4421); s[6] = __byte_perm(r6, 0u, 0x4421);
    s[7] = r & 0xFFFFu;
    uint32_t f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = trl_h_grid(s[i]);
    a[0] = __byte_perm(f[0], f[1], 0x5410);
    a[1] = __byte_perm(f[4], f[5], 0x5410);
    a[2] = __byte_perm(f[2], f[3], 0x5410);
    a[3] = __byte_perm(f[6], f[7], 0x5410);
}

template <int BITS>
__device__ __forceinline__ void trl_decode_raw_fma(const uint32_t (&w)[2 * TrlPlan<BITS>::ANCH], const TrlPlan<BITS>& plan, uint32_t (&a)[4]) {
    uint32_t r[TrlPlan<BITS>::ANCH];
    trl_anchors<BITS>(w, plan, r);
    a[0] = trl_pack_fma(trl_masked<BITS, 0>(r), trl_masked<BITS, 1>(r));
    a[1] = trl_pack_fma(trl_masked<BITS, 4>(r), trl_masked<BITS, 5>(r));
    a[2] = trl_pack_fma(trl_masked<BITS, 2>(r), trl_masked<BITS, 3>(r));
    a[3] = trl_pack_fma(trl_masked<BITS, 6>(r), trl_masked<BITS, 7>(r));
}

template <int BITS, int D>
__device__ __forceinline__ void trl_decode_frag(const uint32_t (&w)[2 * TrlPlan<BITS>::ANCH], const TrlPlan<BITS>& plan, uint32_t (&a)[4]) {
    if constexpr (D == 0) trl_decode_raw<BITS>(w, plan, a);
    else if constexpr (BITS == 2) trl_decode2_raw(w, plan, a);
    else trl_decode_raw_fma<BITS>(w, plan, a);
}

__device__ __forceinline__ int trl_frag_pos(int k) {
    return 4 * ((k & 7) >> 1) + 2 * (k >> 3) + (k & 1);
}

__device__ __forceinline__ float trl_warp_max(float m) {
    #pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    return m;
}

__device__ __forceinline__ void trl_hadamard128(float (&v)[4], int lane) {
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const bool hi = (lane & h) != 0;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[m], h);
            v[m] = hi ? (o - v[m]) : (v[m] + o);
        }
    }
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
}

__device__ __forceinline__ void trl_prep_block(
    float (&v)[4],
    int t,
    int c,
    int groups,
    int had128,
    const uint16_t* __restrict__ s16_fp16,
    __half* __restrict__ xf,
    float* __restrict__ xs
) {
    const int lane = threadIdx.x & 31;
    const int k0 = c * 128;
    if (had128) {
        trl_hadamard128(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
    }
    if (s16_fp16 != nullptr) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] *= __half2float(*reinterpret_cast<const __half*>(&s16_fp16[(k0 + lane + 32 * i) >> 4]));
        }
    }
    const float m = trl_warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    int x2 = 0;
    frexpf((m > 0.0f && m <= 3.0e38f) ? m : 1.0f, &x2);
    const int e = 14 - x2;
    __half* out = xf + ((size_t)(c * groups + (t >> 3)) * 64 + (t & 7)) * 16;
    float sum0 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = lane + 32 * i;
        const __half h = __float2half_rn(ldexpf(v[i], e));
        out[(k >> 4) * 128 + trl_frag_pos(k & 15)] = h;
        sum0 += __half2float(h);
    }
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, o);
    if (lane == 0) {
        xs[(size_t)c * 16 * groups + t] = ldexpf(1.0f, -e);
        xs[(size_t)c * 16 * groups + 8 * groups + t] = sum0;
    }
}

__device__ __forceinline__ void trl_clear_counters(int* counters, int count) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)count; i += (size_t)gridDim.x * blockDim.x)
        counters[i] = 0;
}

extern "C" {

__global__ void __launch_bounds__(256) trellis_mma_prepare_f32(
    const float* __restrict__ x,
    const int* __restrict__ pin,
    const float* __restrict__ pre,
    const uint16_t* __restrict__ s16_fp16,
    __half* __restrict__ xf,
    float* __restrict__ xs,
    int* __restrict__ counters,
    int counter_count,
    int rows,
    int K,
    int had128,
    int has_pin
) {
    trl_clear_counters(counters, counter_count);
    const int lane = threadIdx.x & 31;
    const int nb = K >> 7;
    const int item = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (item >= rows * nb) return;
    const int t = item / nb;
    const int c = item % nb;
    const int k0 = c * 128;
    const float* xr = x + (size_t)t * K;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gi = k0 + lane + 32 * i;
        const int src = has_pin ? pin[gi] : gi;
        float val = xr[src];
        if (pre != nullptr) val *= pre[gi];
        v[i] = val;
    }
    trl_prep_block(v, t, c, (rows + 7) >> 3, had128, s16_fp16, xf, xs);
}

__global__ void __launch_bounds__(256) trellis_mma_prepare_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const int* __restrict__ pin,
    const float* __restrict__ pre,
    const uint16_t* __restrict__ s16_fp16,
    __half* __restrict__ xf,
    float* __restrict__ xs,
    int* __restrict__ counters,
    int counter_count,
    int rows,
    int K,
    int had128,
    int has_pin
) {
    trl_clear_counters(counters, counter_count);
    const int lane = threadIdx.x & 31;
    const int nb = K >> 7;
    const int item = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (item >= rows * nb) return;
    const int t = item / nb;
    const int c = item % nb;
    const int k0 = c * 128;
    const float* gr = gate + (size_t)t * K;
    const float* ur = up + (size_t)t * K;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gi = k0 + lane + 32 * i;
        const int src = has_pin ? pin[gi] : gi;
        float g = gr[src];
        float val = (g / (1.0f + __expf(-g))) * ur[src];
        if (pre != nullptr) val *= pre[gi];
        v[i] = val;
    }
    trl_prep_block(v, t, c, (rows + 7) >> 3, had128, s16_fp16, xf, xs);
}

__global__ void __launch_bounds__(256) trellis_mma_quantize_xrot_f32(
    const float* __restrict__ x_rot,
    __half* __restrict__ xf,
    float* __restrict__ xs,
    int* __restrict__ counters,
    int counter_count,
    int rows,
    int K
) {
    trl_clear_counters(counters, counter_count);
    const int lane = threadIdx.x & 31;
    const int nb = K >> 7;
    const int item = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (item >= rows * nb) return;
    const int t = item / nb;
    const int c = item % nb;
    const float* xr = x_rot + (size_t)t * K + c * 128;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = xr[lane + 32 * i];
    trl_prep_block(v, t, c, (rows + 7) >> 3, 0, nullptr, xf, xs);
}

__global__ void __launch_bounds__(256) trellis_mma_prepare_dual_f32(
    const float* __restrict__ x,
    const int* __restrict__ pinA,
    const float* __restrict__ preA,
    const uint16_t* __restrict__ s16A,
    __half* __restrict__ xfA,
    float* __restrict__ xsA,
    int* __restrict__ cntA,
    int cntCountA,
    int had128A,
    int hasPinA,
    const int* __restrict__ pinB,
    const float* __restrict__ preB,
    const uint16_t* __restrict__ s16B,
    __half* __restrict__ xfB,
    float* __restrict__ xsB,
    int* __restrict__ cntB,
    int cntCountB,
    int had128B,
    int hasPinB,
    int rows,
    int K
) {
    trl_clear_counters(cntA, cntCountA);
    trl_clear_counters(cntB, cntCountB);
    const int lane = threadIdx.x & 31;
    const int nb = K >> 7;
    const int item = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (item >= rows * nb) return;
    const int t = item / nb;
    const int c = item % nb;
    const int k0 = c * 128;
    const float* xr = x + (size_t)t * K;
    const int groups = (rows + 7) >> 3;

    float vA[4], vB[4];
    if (!hasPinA && !hasPinB) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gi = k0 + lane + 32 * i;
            const float xv = xr[gi];
            vA[i] = (preA != nullptr) ? (xv * preA[gi]) : xv;
            vB[i] = (preB != nullptr) ? (xv * preB[gi]) : xv;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gi = k0 + lane + 32 * i;
            const float xvA = xr[hasPinA ? pinA[gi] : gi];
            vA[i] = (preA != nullptr) ? (xvA * preA[gi]) : xvA;
            const float xvB = xr[hasPinB ? pinB[gi] : gi];
            vB[i] = (preB != nullptr) ? (xvB * preB[gi]) : xvB;
        }
    }
    trl_prep_block(vA, t, c, groups, had128A, s16A, xfA, xsA);
    trl_prep_block(vB, t, c, groups, had128B, s16B, xfB, xsB);
}

} // extern "C"

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void trl_cp16s(uint32_t s_addr, const void* g_addr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(s_addr), "l"(g_addr));
}
__device__ __forceinline__ void trl_cp16s_l2_256(uint32_t s_addr, const void* g_addr) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" : : "r"(s_addr), "l"(g_addr));
}
__device__ __forceinline__ void trl_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void trl_cp_wait() { asm volatile("cp.async.wait_group %0;\n" : : "n"(N)); }

__device__ __forceinline__ void trl_mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int trl_arrive(int* counter) {
    int prev;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(prev) : "l"(counter) : "memory");
    return prev;
}
#else
__device__ __forceinline__ void trl_cp16s(uint32_t, const void*) {}
__device__ __forceinline__ void trl_cp16s_l2_256(uint32_t, const void*) {}
__device__ __forceinline__ void trl_cp_commit() {}
template <int N>
__device__ __forceinline__ void trl_cp_wait() {}
__device__ __forceinline__ void trl_mma16816(float (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) {}
__device__ __forceinline__ int trl_arrive(int*) { return 0; }
#endif

constexpr int TRL_W4 = 8;
constexpr int TRL_C4 = 8;

template <int BITS, int RM, bool SINGLE>
__host__ __device__ constexpr int trl_stage_words() {
    return TRL_W4 * TRL_C4 * (8 * BITS) + RM * (TRL_C4 * (SINGLE ? 8 : 64) + 16);
}

template <int BITS, int RM, bool SINGLE>
struct TrlOcc {
    static constexpr int STAGE_BYTES = trl_stage_words<BITS, RM, SINGLE>() * 4;
    static constexpr int bytes(int s) { return (s * STAGE_BYTES + 16 + 255) / 256 * 256 + 1024; }
    static constexpr int fit(int ctas) {
        for (int s = 4; s >= 2; --s)
            if (ctas * bytes(s) <= 102400) return s;
        return 0;
    }
    static constexpr int CTAS = RM >= 4 ? 2 : (fit(4) ? 4 : (fit(3) ? 3 : 2));
    static constexpr int S = SINGLE ? 2 : (fit(CTAS) ? fit(CTAS) : 2);
    static constexpr int SMEM = S * STAGE_BYTES;
};

template <int BITS, int RM, int D, bool SINGLE>
__device__ __forceinline__ void trl_mma_gemv_body(
    const uint32_t* __restrict__ codes,
    const uint32_t* __restrict__ xf,
    const float* __restrict__ xs,
    float* __restrict__ ws,
    int* __restrict__ counters,
    const float* __restrict__ post,
    float* __restrict__ out,
    int K,
    int N,
    int rows,
    int kb,
    int splits,
    int had_out,
    int out_stride,
    int out_offset
) {
    constexpr int WORDS = 8 * BITS;
    constexpr int CODE_W = TRL_W4 * TRL_C4 * WORDS;
    constexpr int STAGE = trl_stage_words<BITS, RM, SINGLE>();
    constexpr int S = TrlOcc<BITS, RM, SINGLE>::S;
    constexpr int ACT_W = TRL_C4 * (SINGLE ? 8 : 64);

    extern __shared__ __align__(16) uint32_t sm[];
    __shared__ int last;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3;
    const int cb = blockIdx.x, split = blockIdx.y;
    const int kt = K >> 4, nt = N >> 4;
    const int R = (rows + 7) >> 3;
    const int i0 = split * kb, nk = min(kt - i0, kb), nch = nk / TRL_C4;
    const int j0 = cb * TRL_W4, j = j0 + warp;
    const bool active = j < nt;

    constexpr int UC = TRL_W4 * 2 * WORDS;
    constexpr int NC = (UC + 32 * TRL_W4 - 1) / (32 * TRL_W4);
    constexpr int NA = (RM * 128 + 32 * TRL_W4 - 1) / (32 * TRL_W4);
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(sm));

    const uint32_t* cnext[NC];
    uint32_t cs[NC];
    bool cok[NC];
    #pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int u = threadIdx.x + 32 * TRL_W4 * i;
        const int w = u / (2 * WORDS);
        const int uu = u % (2 * WORDS);
        const int d = (4 * uu) / WORDS;
        const int word = (4 * uu) % WORDS;
        cok[i] = u < UC && (j0 + w) < nt;
        cnext[i] = codes + ((size_t)(j0 + w) * kt + (i0 + d)) * WORDS + word;
        cs[i] = base + 4 * (w * TRL_C4 * WORDS + 4 * uu);
    }

    const size_t chunk_codes = (size_t)TRL_C4 * WORDS;
    const uint32_t* anext = xf + (size_t)(i0 / TRL_C4) * R * (TRL_C4 * 64) + 4 * threadIdx.x;
    const float* snext = xs + (size_t)(i0 / TRL_C4) * 16 * R + 4 * threadIdx.x;
    const uint32_t as0 = base + 4 * (CODE_W + 4 * threadIdx.x);
    const uint32_t ss  = base + 4 * (CODE_W + RM * ACT_W + 4 * threadIdx.x);

    auto issue = [&](uint32_t off) {
        #pragma unroll
        for (int i = 0; i < NC; ++i) {
            if (cok[i]) {
                if constexpr (SINGLE) trl_cp16s_l2_256(cs[i] + off, cnext[i]);
                else trl_cp16s(cs[i] + off, cnext[i]);
            }
            cnext[i] += chunk_codes;
        }
        #pragma unroll
        for (int i = 0; i < NA; ++i) {
            if constexpr (SINGLE) {
                if (threadIdx.x < 2 * TRL_C4)
                    trl_cp16s(as0 + off, anext + 56 * (threadIdx.x >> 1));
            } else if ((int)threadIdx.x + 32 * TRL_W4 * i < R * 128) {
                trl_cp16s(as0 + off + 4 * 128 * TRL_W4 * i, anext + 128 * TRL_W4 * i);
            }
        }
        if ((int)threadIdx.x < 4 * R) trl_cp16s(ss + off, snext);
        anext += R * (TRL_C4 * 64);
        snext += 16 * R;
    };

    #pragma unroll 1
    for (int s = 0; s < S - 1; ++s) {
        if (s < nch) issue(4 * STAGE * s);
        trl_cp_commit();
    }

    const TrlPlan<BITS> plan(lane);
    float acc[RM][4];
    #pragma unroll
    for (int r = 0; r < RM; ++r)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[r][e] = 0.0f;

    #pragma unroll 1
    for (int c = 0, cur = 0, next = S - 1; c < nch; ++c) {
        trl_cp_wait<S - 2>();
        __syncthreads();
        if (c + S - 1 < nch) issue(4 * STAGE * next);
        trl_cp_commit();
        const uint32_t* st = sm + cur * STAGE;
        cur = (cur + 1 == S) ? 0 : (cur + 1);
        next = (next + 1 == S) ? 0 : (next + 1);
        if (active) {
            float g[RM][4];
            #pragma unroll
            for (int r = 0; r < RM; ++r)
                #pragma unroll
                for (int e = 0; e < 4; ++e) g[r][e] = 0.0f;
            const uint32_t* tw = st + warp * TRL_C4 * WORDS;
            const uint2* xb = reinterpret_cast<const uint2*>(st + CODE_W) + (SINGLE ? q : lane);
            #pragma unroll
            for (int d = 0; d < TRL_C4; ++d) {
                uint32_t w[2 * TrlPlan<BITS>::ANCH], af[4];
                #pragma unroll
                for (int x = 0; x < TrlPlan<BITS>::ANCH; ++x) {
                    w[2 * x]     = tw[d * WORDS + plan.lo[x]];
                    w[2 * x + 1] = tw[d * WORDS + plan.hi[x]];
                }
                trl_decode_frag<BITS, D>(w, plan, af);
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (r == 0 || r < R) {
                        const uint2 bb = xb[(r * TRL_C4 + d) * (ACT_W / (2 * TRL_C4))];
                        trl_mma16816(g[r], af, bb.x, bb.y);
                    }
                }
            }
            const float* sc = reinterpret_cast<const float*>(st + CODE_W + RM * ACT_W);
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                if (r == 0 || r < R) {
                    const float2 s2 = *reinterpret_cast<const float2*>(sc + 8 * r + 2 * q);
                    const float2 x2 = *reinterpret_cast<const float2*>(sc + 8 * R + 8 * r + 2 * q);
                    acc[r][0] = fmaf(fmaf(-1528.0f, x2.x, g[r][0]), s2.x, acc[r][0]);
                    acc[r][1] = fmaf(fmaf(-1528.0f, x2.y, g[r][1]), s2.y, acc[r][1]);
                    acc[r][2] = fmaf(fmaf(-1528.0f, x2.x, g[r][2]), s2.x, acc[r][2]);
                    acc[r][3] = fmaf(fmaf(-1528.0f, x2.y, g[r][3]), s2.y, acc[r][3]);
                }
            }
        }
    }
    trl_cp_wait<0>();

    const int out_dim = nt * 16, o0 = cb * 128, nv = min(128, out_dim - o0);
    float* red = reinterpret_cast<float*>(sm);
    const bool one = (splits == 1);
    if (one) __syncthreads();
    if (active) {
        float* part = one ? (red - o0) : (ws + (size_t)split * rows * out_dim);
        const int stride = one ? 128 : out_dim;
        const int o = 16 * j + (lane >> 2);
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (r < R) {
                const int t0 = 8 * r + 2 * q;
                if (t0 < rows) {
                    part[(size_t)t0 * stride + o] = acc[r][0];
                    part[(size_t)t0 * stride + o + 8] = acc[r][2];
                }
                if (t0 + 1 < rows) {
                    part[(size_t)(t0 + 1) * stride + o] = acc[r][1];
                    part[(size_t)(t0 + 1) * stride + o + 8] = acc[r][3];
                }
            }
        }
    }
    if (!one) {
        __syncthreads();
        if (threadIdx.x == 0) last = (trl_arrive(counters + cb) == splits - 1) ? 1 : 0;
        __syncthreads();
        if (!last) return;
        const size_t step = (size_t)rows * out_dim;
        const float* src = ws + o0;
        for (int i = threadIdx.x; i < rows * 128; i += 32 * TRL_W4) {
            const int t = i / 128, o = i % 128;
            float sum = 0.0f;
            if (o < nv) {
                const float* p = src + (size_t)t * out_dim + o;
                int s = 0;
                for (; s + 4 <= splits; s += 4) {
                    sum += __ldcg(p + s * step) + __ldcg(p + (s + 1) * step)
                         + __ldcg(p + (s + 2) * step) + __ldcg(p + (s + 3) * step);
                }
                for (; s < splits; ++s) sum += __ldcg(p + s * step);
            }
            red[i] = sum;
        }
    }
    __syncthreads();

    constexpr float H128 = 0.08838834764831845f;
    float scale[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int o = lane + 32 * m;
        scale[m] = (had_out ? (0.25f * H128) : 0.25f) * (post != nullptr && o < nv ? __ldg(post + o0 + o) : 1.0f);
    }
    for (int t = warp; t < rows; t += TRL_W4) {
        float v[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) v[m] = (lane + 32 * m < nv) ? red[t * 128 + lane + 32 * m] : 0.0f;
        if (had_out) trl_hadamard128(v, lane);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (lane + 32 * m < nv) {
                out[(size_t)t * out_stride + out_offset + o0 + lane + 32 * m] = v[m] * scale[m];
            }
        }
    }
}

#define DEFINE_TRL_MMA_KERNEL(NAME, BITS, RM, D, SINGLE)                                                                 \
extern "C" __global__ void __launch_bounds__(32 * TRL_W4, (TrlOcc<BITS, RM, SINGLE>::CTAS)) NAME(                       \
    const uint32_t* __restrict__ codes,                                                                                  \
    const uint32_t* __restrict__ xf,                                                                                     \
    const float* __restrict__ xs,                                                                                        \
    float* __restrict__ ws,                                                                                              \
    int* __restrict__ counters,                                                                                          \
    const float* __restrict__ post,                                                                                      \
    float* __restrict__ out,                                                                                             \
    int K, int N, int rows, int kb, int splits, int had_out, int out_stride, int out_offset                              \
) {                                                                                                                      \
    int eff_rows = SINGLE ? 1 : rows;                                                                                    \
    trl_mma_gemv_body<BITS, RM, D, SINGLE>(codes, xf, xs, ws, counters, post, out, K, N, eff_rows, kb, splits,           \
                                           had_out, out_stride, out_offset);                                             \
}

DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b2_r1, 2, 1, 1, true)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b3_r1, 3, 1, 1, true)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b4_r1, 4, 1, 1, true)

DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b2_g1, 2, 1, 1, false)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b3_g1, 3, 1, 1, false)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b4_g1, 4, 1, 1, false)

DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b2_g2, 2, 2, 1, false)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b3_g2, 3, 2, 1, false)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b4_g2, 4, 2, 1, false)

DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b2_g4, 2, 4, 1, false)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b3_g4, 3, 4, 1, false)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b4_g4, 4, 4, 1, false)

DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b2_g8, 2, 8, 0, false)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b3_g8, 3, 8, 1, false)
DEFINE_TRL_MMA_KERNEL(trellis_mma_gemv_b4_g8, 4, 8, 1, false)

#undef DEFINE_TRL_MMA_KERNEL
