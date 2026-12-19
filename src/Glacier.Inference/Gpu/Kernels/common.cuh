// Glacier.Inference High-Performance CUDA Kernels
// Common block definitions, data structures, and warp reduction primitives
#pragma once

#ifdef __HIP_PLATFORM_AMD__
#include "hip_compat.cuh"
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ int glacier_wave_size() {
    return 32;
}

template <typename T>
__device__ __forceinline__ T glacier_subwarp_shfl_down(T val, unsigned int delta, int width) {
    (void)width;
    return __shfl_down_sync(0xffffffffu, val, delta);
}

template <typename T>
__device__ __forceinline__ T glacier_subwarp_shfl_xor(T val, int lane_mask, int width) {
    (void)width;
    return __shfl_xor_sync(0xffffffffu, val, lane_mask);
}

template <typename T>
__device__ __forceinline__ T glacier_subwarp_shfl(T val, int src_lane, int width) {
    (void)width;
    return __shfl_sync(0xffffffffu, val, src_lane);
}
#endif

#define QK_K 256
#define WARP_SIZE 32

// Block layouts matching C# structs
struct __align__(4) BlockQ4_K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct __align__(2) BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

struct __align__(4) BlockQ5_K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct __align__(2) BlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};

#define QK8_0 32

struct __align__(2) BlockQ8_0 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

#define QK4_0 32

struct __align__(2) BlockQ4_0 {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

#define QK_GGML_Q2_0 64

struct __align__(2) BlockGgmlQ2_0 {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockGgmlQ2_0) == 18, "BlockGgmlQ2_0 must be 18 bytes");

__device__ __forceinline__ int glacier_dp4a(int a, int b, int c) {
#if defined(__HIP_PLATFORM_AMD__)
    #if GLACIER_HIP_HAS_SUDOT4
        return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
    #elif GLACIER_HIP_HAS_SDOT4
        return __builtin_amdgcn_sdot4(a, b, c, false);
    #else
        int s = c;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int8_t av = (int8_t)((uint32_t)a >> (i * 8));
            int8_t bv = (int8_t)((uint32_t)b >> (i * 8));
            s += (int)av * (int)bv;
        }
        return s;
    #endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int s = c;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int8_t av = (int8_t)((uint32_t)a >> (i * 8));
        int8_t bv = (int8_t)((uint32_t)b >> (i * 8));
        s += (int)av * (int)bv;
    }
    return s;
#endif
}

// Borrow-free byte-parallel unpack of 4 unsigned 2-bit quants in qb to signed int8 (q - 1) in {-1, 0, +1, +2}.
__device__ __forceinline__ uint32_t unpack_ggml_q2_0_byte_s8x4(uint8_t qb) {
    uint32_t q4 = ((uint32_t)(qb & 0x03u))
                | ((uint32_t)(qb & 0x0Cu) << 6)
                | ((uint32_t)(qb & 0x30u) << 12)
                | ((uint32_t)(qb & 0xC0u) << 18);
    return ((q4 | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

__device__ __forceinline__ float load_f16_bytes(const uint8_t* p) {
    uint16_t raw = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    __half h;
    memcpy(&h, &raw, sizeof(uint16_t));
    return __half2float(h);
}

// Unpack scales & mins for Q4_K and Q5_K
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Unpack scale for Q3_K (safe unaligned loads; BlockQ3_K is 110 bytes / 2-byte aligned)
__device__ __forceinline__ int get_scale_k3(int idx, const uint8_t* scales) {
    uint32_t raw_aux0, raw_aux1, raw_aux2;
    memcpy(&raw_aux0, scales, sizeof(uint32_t));
    memcpy(&raw_aux1, scales + 4, sizeof(uint32_t));
    memcpy(&raw_aux2, scales + 8, sizeof(uint32_t));
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0F0F0F0F;
    uint32_t sc0 = (raw_aux0 & kmask2) | (((raw_aux2 >> 0) & kmask1) << 4);
    uint32_t sc1 = (raw_aux1 & kmask2) | (((raw_aux2 >> 2) & kmask1) << 4);
    uint32_t sc2 = ((raw_aux0 >> 4) & kmask2) | (((raw_aux2 >> 4) & kmask1) << 4);
    uint32_t sc3 = ((raw_aux1 >> 4) & kmask2) | (((raw_aux2 >> 6) & kmask1) << 4);
    uint32_t b;
    if (idx < 4) b = (sc0 >> (idx * 8)) & 0xFF;
    else if (idx < 8) b = (sc1 >> ((idx - 4) * 8)) & 0xFF;
    else if (idx < 12) b = (sc2 >> ((idx - 8) * 8)) & 0xFF;
    else b = (sc3 >> ((idx - 12) * 8)) & 0xFF;
    return (int)b - 32;
}

// Full-wavefront reductions (Wave32 on CUDA/RDNA, Wave64 on CDNA)
__device__ __forceinline__ float wave_reduce_sum(float val) {
    for (int offset = glacier_wave_size() >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float wave_reduce_max(float val) {
    for (int offset = glacier_wave_size() >> 1; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

// 32-lane logical sub-warp reductions (isolated across halves of a Wave64 wavefront)
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += glacier_subwarp_shfl_down(val, offset, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fmaxf(val, glacier_subwarp_shfl_down(val, offset, WARP_SIZE));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max_128(float val, float* s_warp_mem) {
    val = wave_reduce_max(val);
    int wsize = glacier_wave_size();
    int warp_id = threadIdx.x / wsize;
    int lane_id = threadIdx.x & (wsize - 1);
    int num_warps = (blockDim.x + wsize - 1) / wsize;
    if (lane_id == 0) {
        s_warp_mem[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float block_max = (lane_id < num_warps) ? s_warp_mem[lane_id] : -1e30f;
        block_max = wave_reduce_max(block_max);
        if (lane_id == 0) {
            s_warp_mem[0] = block_max;
        }
    }
    __syncthreads();
    return s_warp_mem[0];
}

__device__ __forceinline__ float block_reduce_sum_128(float val, float* s_warp_mem) {
    val = wave_reduce_sum(val);
    int wsize = glacier_wave_size();
    int warp_id = threadIdx.x / wsize;
    int lane_id = threadIdx.x & (wsize - 1);
    int num_warps = (blockDim.x + wsize - 1) / wsize;
    if (lane_id == 0) {
        s_warp_mem[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float block_sum = (lane_id < num_warps) ? s_warp_mem[lane_id] : 0.0f;
        block_sum = wave_reduce_sum(block_sum);
        if (lane_id == 0) {
            s_warp_mem[0] = block_sum;
        }
    }
    __syncthreads();
    return s_warp_mem[0];
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float s_warp_sum[32];
    int wsize = glacier_wave_size();
    int lane = threadIdx.x & (wsize - 1);
    int wid = threadIdx.x / wsize;
    int num_warps = (blockDim.x + wsize - 1) / wsize;
    val = wave_reduce_sum(val);
    if (lane == 0) {
        s_warp_sum[wid] = val;
    }
    __syncthreads();
    if (wid == 0) {
        float block_sum = (lane < num_warps) ? s_warp_sum[lane] : 0.0f;
        block_sum = wave_reduce_sum(block_sum);
        if (lane == 0) {
            s_warp_sum[0] = block_sum;
        }
    }
    __syncthreads();
    float res = s_warp_sum[0];
    __syncthreads();
    return res;
}
