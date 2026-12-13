// Glacier.Inference Hardware INT8 Matrix-Core Prefill GEMM with Q8_K Superblock Accumulation (128x64x64 tile, K=64 2-stage)
// Accumulates K=256 superblocks in pure INT32 registers via IMMA + IMAD before a single FP32 dequant FMA per 256 elements,
// using L2-friendly CTA swizzle, dynamic SMEM double-buffering (K=64 per barrier), and fused Norm/SwiGLU Q8_K quantizers.
// Dispatch: Grid = ((m_rows + 127) / 128, (batch_size + 63) / 64, 1), Block = 256, dynamic SMEM = kq8k_smem_bytes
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
        ax = fmaxf(ax, glacier_subwarp_shfl_xor(ax, off, WARP_SIZE));
    }

    __shared__ float sWarpMax[8];
    if (lane_id == 0) sWarpMax[warp_id] = ax;
    __syncthreads();

    float amax = sWarpMax[lane_id & 7];
    amax = fmaxf(amax, glacier_subwarp_shfl_xor(amax, 1, WARP_SIZE));
    amax = fmaxf(amax, glacier_subwarp_shfl_xor(amax, 2, WARP_SIZE));
    amax = fmaxf(amax, glacier_subwarp_shfl_xor(amax, 4, WARP_SIZE));

    float d = amax / 127.0f;
    float invD = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = (amax > 0.0f) ? (int)rintf(x * invD) : 0;
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    dstQ[(size_t)tok * k_cols + (size_t)blk * 256 + tid] = (int8_t)q;

    int sum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += glacier_subwarp_shfl_xor(sum, off, WARP_SIZE);
    }

    if (lane_id == 0) {
        dstBsum[((size_t)tok * nb256 + blk) * 8 + warp_id] = (int16_t)sum;
        if (warp_id == 0) {
            dstD[(size_t)tok * nb256 + blk] = d;
        }
    }
}

// =========================================================================
// 0b. Fused Batched RMSNorm + Q8_K Quantizer (eliminates norm->quant DRAM roundtrip)
//     Grid = (batch_size, 1, 1), Block = 256, requires (size & 255) == 0
// =========================================================================
__global__ void rms_norm_q8_k_batch(
    const float* __restrict__ X,
    const float* __restrict__ weight,
    float* __restrict__ dst,
    int8_t* __restrict__ dstQ,
    float* __restrict__ dstD,
    int16_t* __restrict__ dstBsum,
    int size,
    float eps,
    int batch_size
) {
    int tok = (int)blockIdx.x;
    if (tok >= batch_size) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int nb256 = size >> 8;

    const float* xRow = X + (size_t)tok * size;
    float* dRow = (dst != nullptr) ? (dst + (size_t)tok * size) : nullptr;
    int8_t* qRow = dstQ + (size_t)tok * size;
    float* dPtr = dstD + (size_t)tok * nb256;
    int16_t* bPtr = dstBsum + (size_t)tok * nb256 * 8;

    __shared__ float sWarpMax[2][8];

    if (size <= 4096) {
        float xc[16];
        float local_sum = 0.0f;
        #pragma unroll
        for (int blk = 0; blk < 16; blk++) {
            if (blk < nb256) {
                float v = xRow[(size_t)blk * 256 + tid];
                xc[blk] = v;
                local_sum = fmaf(v, v, local_sum);
            }
        }
        float total_sum = block_reduce_sum(local_sum);
        float rms = rsqrtf((total_sum / (float)size) + eps);

        #pragma unroll
        for (int blk = 0; blk < 16; blk++) {
            if (blk >= nb256) break;
            size_t idx = (size_t)blk * 256 + tid;
            float v = xc[blk] * rms * weight[idx];
            if (dRow != nullptr) dRow[idx] = v;

            float ax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ax = fmaxf(ax, glacier_subwarp_shfl_xor(ax, off, WARP_SIZE));
            }
            int slot = blk & 1;
            if (lane_id == 0) sWarpMax[slot][warp_id] = ax;
            __syncthreads();

            float amax = sWarpMax[slot][lane_id & 7];
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

            float d = amax / 127.0f;
            float invD = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = (amax > 0.0f) ? (int)rintf(v * invD) : 0;
            if (q > 127) q = 127;
            if (q < -127) q = -127;

            qRow[idx] = (int8_t)q;

            int sum = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += glacier_subwarp_shfl_xor(sum, off, WARP_SIZE);
            }
            if (lane_id == 0) {
                bPtr[(size_t)blk * 8 + warp_id] = (int16_t)sum;
                if (warp_id == 0) dPtr[blk] = d;
            }
        }
        return;
    }

    float local_sum = 0.0f;
    for (int i = tid; i < size; i += 256) {
        float v = xRow[i];
        local_sum = fmaf(v, v, local_sum);
    }
    float total_sum = block_reduce_sum(local_sum);
    float rms = rsqrtf((total_sum / (float)size) + eps);

    for (int blk = 0; blk < nb256; blk++) {
        size_t idx = (size_t)blk * 256 + tid;
        float v = xRow[idx] * rms * weight[idx];
        if (dRow != nullptr) dRow[idx] = v;

        float ax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ax = fmaxf(ax, glacier_subwarp_shfl_xor(ax, off, WARP_SIZE));
        }
        int slot = blk & 1;
        if (lane_id == 0) sWarpMax[slot][warp_id] = ax;
        __syncthreads();

        float amax = sWarpMax[slot][lane_id & 7];
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

        float d = amax / 127.0f;
        float invD = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = (amax > 0.0f) ? (int)rintf(v * invD) : 0;
        if (q > 127) q = 127;
        if (q < -127) q = -127;

        qRow[idx] = (int8_t)q;

        int sum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += glacier_subwarp_shfl_xor(sum, off, WARP_SIZE);
        }
        if (lane_id == 0) {
            bPtr[(size_t)blk * 8 + warp_id] = (int16_t)sum;
            if (warp_id == 0) dPtr[blk] = d;
        }
    }
}

// =========================================================================
// 0c. Fused Batched SwiGLU + Q8_K Quantizer (eliminates ~2 GB FP32 DRAM traffic!)
//     Grid = (k_cols >> 8, batch_size, 1), Block = 256
// =========================================================================
__global__ void swiglu_q8_k_batch(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dstF32,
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

    size_t idx = (size_t)tok * k_cols + (size_t)blk * 256 + tid;
    float g = gate[idx];
    float u = up[idx];
    float val = (g / (1.0f + __expf(-g))) * u;
    if (dstF32 != nullptr) dstF32[idx] = val;

    float ax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ax = fmaxf(ax, glacier_subwarp_shfl_xor(ax, off, WARP_SIZE));
    }

    __shared__ float sWarpMax[8];
    if (lane_id == 0) sWarpMax[warp_id] = ax;
    __syncthreads();

    float amax = sWarpMax[lane_id & 7];
    amax = fmaxf(amax, glacier_subwarp_shfl_xor(amax, 1, WARP_SIZE));
    amax = fmaxf(amax, glacier_subwarp_shfl_xor(amax, 2, WARP_SIZE));
    amax = fmaxf(amax, glacier_subwarp_shfl_xor(amax, 4, WARP_SIZE));

    float d = amax / 127.0f;
    float invD = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = (amax > 0.0f) ? (int)rintf(val * invD) : 0;
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    dstQ[idx] = (int8_t)q;

    int sum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += glacier_subwarp_shfl_xor(sum, off, WARP_SIZE);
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

__device__ __forceinline__ void kq8k_async_x_sub64(
    uint32_t (*sXQ)[64][20],
    int buf,
    const int8_t* __restrict__ xQ,
    int t_base,
    int k_cols,
    int batch_size,
    int blk64,
    int tid
) {
    int tokLoad = tid >> 2; // 0..63
    int k16Load = tid & 3;  // 0..3 -> 16 bytes each (64 bytes per token)
    bool inRange = (t_base + tokLoad < batch_size);
    int safeTok = inRange ? (t_base + tokLoad) : 0;
    const void* gPtr = (const void*)(xQ + (size_t)safeTok * k_cols + (size_t)blk64 * 64 + k16Load * 16);
    uint32_t sAddr = (uint32_t)__cvta_generic_to_shared(&sXQ[buf][tokLoad][k16Load * 4]);
    int srcBytes = inRange ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(sAddr), "l"(gPtr), "r"(srcBytes) : "memory");
}

__device__ __forceinline__ void kq8k_store_hdr_k45(
    uint8_t (*sWSc)[8][128],
    uint8_t (*sWMn)[128][8],
    float (*sWD)[128],
    float (*sWM)[128],
    int bBuf,
    int tid,
    bool hasHdr,
    uint4 hdr
) {
    if (tid >= 128) return;
    if (hasHdr) {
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

// Computes TWO 32-element subblocks (K=64) per call with ZERO barrier between them!
#define KQ8K_COMPUTE_INT64_WITH_MIN(SBUF, BBUF, GIDX) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        _Pragma("unroll") \
        for (int kh = 0; kh < 2; kh++) { \
            int rem = (GIDX) * 2 + kh; \
            int kOff = kh * 8; \
            int a[2][4]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                int tokBase = wB * 32 + m * 16; \
                a[m][0] = (int)sXQ[(SBUF)][tokBase + groupID][kOff + tInG]; \
                a[m][1] = (int)sXQ[(SBUF)][tokBase + 8 + groupID][kOff + tInG]; \
                a[m][2] = (int)sXQ[(SBUF)][tokBase + groupID][kOff + 4 + tInG]; \
                a[m][3] = (int)sXQ[(SBUF)][tokBase + 8 + groupID][kOff + 4 + tInG]; \
            } \
            _Pragma("unroll") \
            for (int n = 0; n < 4; n++) { \
                int rBase = wN * 32 + n * 8; \
                int b0 = (int)sWQ[(SBUF)][rBase + groupID][kOff + tInG]; \
                int b1 = (int)sWQ[(SBUF)][rBase + groupID][kOff + 4 + tInG]; \
                int sc0 = (int)sWSc[(BBUF)][rem][rBase + tInG * 2]; \
                int sc1 = (int)sWSc[(BBUF)][rem][rBase + tInG * 2 + 1]; \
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

#define KQ8K_COMPUTE_INT64_SPLIT16(SBUF, BBUF, GIDX) \
    do { \
        int groupID = lane_id >> 2; \
        int tInG = lane_id & 3; \
        _Pragma("unroll") \
        for (int kh = 0; kh < 2; kh++) { \
            int sub2 = (GIDX) * 2 + kh; \
            int kOff = kh * 8; \
            int a[2][4]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; m++) { \
                int tokBase = wB * 32 + m * 16; \
                a[m][0] = (int)sXQ[(SBUF)][tokBase + groupID][kOff + tInG]; \
                a[m][1] = (int)sXQ[(SBUF)][tokBase + 8 + groupID][kOff + tInG]; \
                a[m][2] = (int)sXQ[(SBUF)][tokBase + groupID][kOff + 4 + tInG]; \
                a[m][3] = (int)sXQ[(SBUF)][tokBase + 8 + groupID][kOff + 4 + tInG]; \
            } \
            _Pragma("unroll") \
            for (int n = 0; n < 4; n++) { \
                int rBase = wN * 32 + n * 8; \
                { \
                    int b0 = (int)sWQ[(SBUF)][rBase + groupID][kOff + tInG]; \
                    int sc0 = (int)sWSc[(BBUF)][sub2 * 2 + 0][rBase + tInG * 2]; \
                    int sc1 = (int)sWSc[(BBUF)][sub2 * 2 + 0][rBase + tInG * 2 + 1]; \
                    _Pragma("unroll") \
                    for (int m = 0; m < 2; m++) { \
                        int d0, d1, d2, d3; \
                        asm volatile( \
                            "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 " \
                            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n" \
                            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                            : "r"(a[m][0]), "r"(a[m][1]), "r"(b0), \
                              "r"(0), "r"(0), "r"(0), "r"(0)); \
                        iAcc[m][n][0] += d0 * sc0; \
                        iAcc[m][n][1] += d1 * sc1; \
                        iAcc[m][n][2] += d2 * sc0; \
                        iAcc[m][n][3] += d3 * sc1; \
                    } \
                } \
                { \
                    int b1 = (int)sWQ[(SBUF)][rBase + groupID][kOff + 4 + tInG]; \
                    int sc0 = (int)sWSc[(BBUF)][sub2 * 2 + 1][rBase + tInG * 2]; \
                    int sc1 = (int)sWSc[(BBUF)][sub2 * 2 + 1][rBase + tInG * 2 + 1]; \
                    _Pragma("unroll") \
                    for (int m = 0; m < 2; m++) { \
                        int d0, d1, d2, d3; \
                        asm volatile( \
                            "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 " \
                            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n" \
                            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                            : "r"(a[m][2]), "r"(a[m][3]), "r"(b1), \
                              "r"(0), "r"(0), "r"(0), "r"(0)); \
                        iAcc[m][n][0] += d0 * sc0; \
                        iAcc[m][n][1] += d1 * sc1; \
                        iAcc[m][n][2] += d2 * sc0; \
                        iAcc[m][n][3] += d3 * sc1; \
                    } \
                } \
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
// 1. Hardware INT8 Matrix-Core GEMM Q4_K with Q8_K (K=64 2-stage dynamic SMEM, 34.0 KB)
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

    extern __shared__ __align__(16) uint8_t kq8k_smem[];
    uint32_t (*sXQ)[64][20]    = reinterpret_cast<uint32_t (*)[64][20]>(kq8k_smem);                    // 10,240 B
    uint32_t (*sWQ)[128][17]   = reinterpret_cast<uint32_t (*)[128][17]>(kq8k_smem + 10240);          // 17,408 B
    uint8_t  (*sWSc)[8][128]   = reinterpret_cast<uint8_t (*)[8][128]>(kq8k_smem + 27648);             // 2,048 B
    uint8_t  (*sWMn)[128][8]   = reinterpret_cast<uint8_t (*)[128][8]>(kq8k_smem + 29696);             // 2,048 B
    int16_t  (*sXBsum)[64][8]  = reinterpret_cast<int16_t (*)[64][8]>(kq8k_smem + 31744);              // 2,048 B
    float    (*sXD)[64]        = reinterpret_cast<float (*)[64]>(kq8k_smem + 33792);                   // 512 B
    float    (*sWD)[128]       = reinterpret_cast<float (*)[128]>(kq8k_smem + 34304);                  // 1,024 B
    float    (*sWM)[128]       = reinterpret_cast<float (*)[128]>(kq8k_smem + 35328);                  // 1,024 B

    int grp = tid >> 3;     // 0..31
    int lane8 = tid & 7;    // 0..7
    int nb = k_cols >> 8;

    int rowH = row_base + tid;
    const size_t wRowStride32 = (size_t)nb * 36;
    const uint32_t* wHdrBase = (tid < 128 && rowH < m_rows)
        ? (const uint32_t*)(W + (size_t)rowH * wRowStride32 * 4)
        : nullptr;
    const uint32_t* wGrpBase = (const uint32_t*)(W + (size_t)(row_base + grp) * wRowStride32 * 4) + lane8;
    const size_t wStep32 = 32 * wRowStride32;

    KQ8K_DECLARE_ACCUMS();

    uint32_t n_q[4];

    auto fetch_w4 = [&](int blk64) {
        int blkIdx = blk64 >> 2;
        int gIdx = blk64 & 3;
        const uint32_t* p = wGrpBase + (size_t)blkIdx * 36 + 4 + gIdx * 8;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            n_q[rPass] = (row_base + grp + rPass * 32 < m_rows) ? __ldg(p + rPass * wStep32) : 0u;
        }
    };

    auto store_hb4 = [&](int bBuf, int blkIdx) {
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
        uint4 hdr = (tid < 128 && wHdrBase != nullptr)
            ? __ldg((const uint4*)(wHdrBase + (size_t)blkIdx * 36))
            : make_uint4(0u, 0u, 0u, 0u);
        kq8k_store_hdr_k45(sWSc, sWMn, sWD, sWM, bBuf, tid, wHdrBase != nullptr, hdr);
    };

    auto store_w4 = [&](int sBuf) {
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            int rr = grp + rPass * 32;
            uint32_t q = n_q[rPass];
            sWQ[sBuf][rr][lane8]     = q & 0x0F0F0F0Fu;
            sWQ[sBuf][rr][8 + lane8] = (q >> 4) & 0x0F0F0F0Fu;
        }
    };

    int total64 = nb * 4;
    if (total64 > 0) {
        kq8k_async_x_sub64(sXQ, 0, xQ, t_base, k_cols, batch_size, 0, tid);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        fetch_w4(0);
        store_hb4(0, 0);
        store_w4(0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        for (int s = 0; s < total64; s++) {
            int ns = s + 1;
            if (ns < total64) {
                kq8k_async_x_sub64(sXQ, ns & 1, xQ, t_base, k_cols, batch_size, ns, tid);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                fetch_w4(ns);
            }
            int sBuf = s & 1;
            int bBuf = (s >> 2) & 1;
            int gIdx = s & 3;
            KQ8K_COMPUTE_INT64_WITH_MIN(sBuf, bBuf, gIdx);
            if (gIdx == 3) {
                KQ8K_FOLD_BLK_WITH_MIN(bBuf);
            }
            if (ns < total64) {
                if ((ns & 3) == 0) {
                    store_hb4((ns >> 2) & 1, ns >> 2);
                }
                store_w4(ns & 1);
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }
    }

    KQ8K_EPILOGUE();
}

// =========================================================================
// 2. Hardware INT8 Matrix-Core GEMM Q5_K with Q8_K (K=64 2-stage dynamic SMEM, 34.0 KB)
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

    extern __shared__ __align__(16) uint8_t kq8k_smem5[];
    uint32_t (*sXQ)[64][20]    = reinterpret_cast<uint32_t (*)[64][20]>(kq8k_smem5);
    uint32_t (*sWQ)[128][17]   = reinterpret_cast<uint32_t (*)[128][17]>(kq8k_smem5 + 10240);
    uint8_t  (*sWSc)[8][128]   = reinterpret_cast<uint8_t (*)[8][128]>(kq8k_smem5 + 27648);
    uint8_t  (*sWMn)[128][8]   = reinterpret_cast<uint8_t (*)[128][8]>(kq8k_smem5 + 29696);
    int16_t  (*sXBsum)[64][8]  = reinterpret_cast<int16_t (*)[64][8]>(kq8k_smem5 + 31744);
    float    (*sXD)[64]        = reinterpret_cast<float (*)[64]>(kq8k_smem5 + 33792);
    float    (*sWD)[128]       = reinterpret_cast<float (*)[128]>(kq8k_smem5 + 34304);
    float    (*sWM)[128]       = reinterpret_cast<float (*)[128]>(kq8k_smem5 + 35328);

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

    KQ8K_DECLARE_ACCUMS();

    uint32_t n_q[4], n_qh[4];

    auto fetch_w5 = [&](int blk64) {
        int blkIdx = blk64 >> 2;
        int gIdx = blk64 & 3;
        const uint32_t* pQ = wGrpBase + (size_t)blkIdx * 44 + 12 + gIdx * 8;
        const uint32_t* pQh = wGrpBase + (size_t)blkIdx * 44 + 4;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            bool ok = (row_base + grp + rPass * 32 < m_rows);
            n_q[rPass]  = ok ? __ldg(pQ  + rPass * wStep32) : 0u;
            n_qh[rPass] = ok ? __ldg(pQh + rPass * wStep32) : 0u;
        }
    };

    auto store_hb5 = [&](int bBuf, int blkIdx) {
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
        uint4 hdr = (tid < 128 && wHdrBase != nullptr)
            ? __ldg((const uint4*)(wHdrBase + (size_t)blkIdx * 44))
            : make_uint4(0u, 0u, 0u, 0u);
        kq8k_store_hdr_k45(sWSc, sWMn, sWD, sWM, bBuf, tid, wHdrBase != nullptr, hdr);
    };

    auto store_w5 = [&](int sBuf, int gIdx) {
        int sh0 = gIdx * 2;
        int sh1 = sh0 + 1;
        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            uint32_t q = n_q[rPass];
            uint32_t qh = n_qh[rPass];
            int rr = grp + rPass * 32;
            sWQ[sBuf][rr][lane8]     = (q & 0x0F0F0F0Fu) | (((qh >> sh0) & 0x01010101u) << 4);
            sWQ[sBuf][rr][8 + lane8] = ((q >> 4) & 0x0F0F0F0Fu) | (((qh >> sh1) & 0x01010101u) << 4);
        }
    };

    int total64 = nb * 4;
    if (total64 > 0) {
        kq8k_async_x_sub64(sXQ, 0, xQ, t_base, k_cols, batch_size, 0, tid);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        fetch_w5(0);
        store_hb5(0, 0);
        store_w5(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        for (int s = 0; s < total64; s++) {
            int ns = s + 1;
            if (ns < total64) {
                kq8k_async_x_sub64(sXQ, ns & 1, xQ, t_base, k_cols, batch_size, ns, tid);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                fetch_w5(ns);
            }
            int sBuf = s & 1;
            int bBuf = (s >> 2) & 1;
            int gIdx = s & 3;
            KQ8K_COMPUTE_INT64_WITH_MIN(sBuf, bBuf, gIdx);
            if (gIdx == 3) {
                KQ8K_FOLD_BLK_WITH_MIN(bBuf);
            }
            if (ns < total64) {
                if ((ns & 3) == 0) {
                    store_hb5((ns >> 2) & 1, ns >> 2);
                }
                store_w5(ns & 1, ns & 3);
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }
    }

    KQ8K_EPILOGUE();
}

// =========================================================================
// 3. Hardware INT8 Matrix-Core GEMM Q6_K with Q8_K (K=64 2-stage dynamic SMEM, 31.0 KB)
//    Natural K=64 order: (sub0+sub1) = low nibbles, (sub2+sub3) = high nibbles
//    Coalesced 32-bit / 128-bit weight loads on even-stride rows (nb even & W 4B-aligned).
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

    extern __shared__ __align__(16) uint8_t kq8k_smem6[];
    uint32_t (*sXQ)[64][20]   = reinterpret_cast<uint32_t (*)[64][20]>(kq8k_smem6);         // 10,240 B
    uint32_t (*sWQ)[128][17]  = reinterpret_cast<uint32_t (*)[128][17]>(kq8k_smem6 + 10240); // 17,408 B
    int8_t   (*sWSc)[16][128] = reinterpret_cast<int8_t (*)[16][128]>(kq8k_smem6 + 27648);  // 4,096 B
    float    (*sXD)[64]       = reinterpret_cast<float (*)[64]>(kq8k_smem6 + 31744);        // 512 B
    float    (*sWD)[128]      = reinterpret_cast<float (*)[128]>(kq8k_smem6 + 32256);       // 1,024 B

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
    const bool evenRowStride4 = ((nb & 1) == 0) && (((uintptr_t)W & 3u) == 0);

    KQ8K_DECLARE_ACCUMS();

    uint32_t n_qh[4], n_ql0[4], n_ql1[4];

    auto fetch_w6 = [&](int blk64) {
        int blkIdx = blk64 >> 2;
        int stepIdx = (blk64 >> 1) & 1;
        const uint8_t* blkBasePtr = wGrpBase + (size_t)blkIdx * 210;
        const uint8_t* pQh  = blkBasePtr + 128 + stepIdx * 32;
        const uint8_t* pQl0 = blkBasePtr + stepIdx * 64;
        const uint8_t* pQl1 = pQl0 + 32;
        bool blkEven = evenRowStride4 && ((blkIdx & 1) == 0);
        bool blkOdd  = evenRowStride4 && ((blkIdx & 1) == 1);

        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            bool ok = (row_base + grp + rPass * 32 < m_rows);
            size_t off = (size_t)rPass * wStepB;
            if (blkEven) {
                n_qh[rPass]  = ok ? __ldg((const uint32_t*)(pQh  + off)) : 0u;
                n_ql0[rPass] = ok ? __ldg((const uint32_t*)(pQl0 + off)) : 0u;
                n_ql1[rPass] = ok ? __ldg((const uint32_t*)(pQl1 + off)) : 0u;
            } else if (blkOdd) {
                n_qh[rPass]  = ok ? __ldg((const uint32_t*)(pQh  + off - 2)) : 0u;
                n_ql0[rPass] = ok ? __ldg((const uint32_t*)(pQl0 + off - 2)) : 0u;
                n_ql1[rPass] = ok ? __ldg((const uint32_t*)(pQl1 + off - 2)) : 0u;
            } else {
                n_qh[rPass]  = ok ? kq8k_load_u32_2b(pQh  + off) : 0u;
                n_ql0[rPass] = ok ? kq8k_load_u32_2b(pQl0 + off) : 0u;
                n_ql1[rPass] = ok ? kq8k_load_u32_2b(pQl1 + off) : 0u;
            }
        }
    };

    auto store_hb6 = [&](int bBuf, int blkIdx) {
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
                if (evenRowStride4 && ((blkIdx & 1) == 0)) {
                    const uint32_t* scP32 = (const uint32_t*)(boH + 192);
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        uint32_t v = __ldg(&scP32[k]);
                        sWSc[bBuf][k * 4 + 0][tid] = (int8_t)(v & 0xFFu);
                        sWSc[bBuf][k * 4 + 1][tid] = (int8_t)((v >> 8) & 0xFFu);
                        sWSc[bBuf][k * 4 + 2][tid] = (int8_t)((v >> 16) & 0xFFu);
                        sWSc[bBuf][k * 4 + 3][tid] = (int8_t)((v >> 24) & 0xFFu);
                    }
                } else {
                    const uint8_t* scP = boH + 192;
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        uint32_t v = kq8k_load_u32_2b(scP + k * 4);
                        sWSc[bBuf][k * 4 + 0][tid] = (int8_t)(v & 0xFFu);
                        sWSc[bBuf][k * 4 + 1][tid] = (int8_t)((v >> 8) & 0xFFu);
                        sWSc[bBuf][k * 4 + 2][tid] = (int8_t)((v >> 16) & 0xFFu);
                        sWSc[bBuf][k * 4 + 3][tid] = (int8_t)((v >> 24) & 0xFFu);
                    }
                }
            } else {
                sWD[bBuf][tid] = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; k++) sWSc[bBuf][k][tid] = 0;
            }
        }
    };

    auto store_w6 = [&](int sBuf, int blk64) {
        int blkIdx = blk64 >> 2;
        int stepIdx = (blk64 >> 1) & 1;
        int hi = blk64 & 1;
        int q_shift = hi * 4;
        int h_shift0 = hi * 4;
        int h_shift1 = hi * 4 + 2;
        bool blkOdd = evenRowStride4 && ((blkIdx & 1) == 1);
        const uint8_t* blkBasePtr = wGrpBase + (size_t)blkIdx * 210;
        const uint8_t* pQh  = blkBasePtr + 128 + stepIdx * 32;
        const uint8_t* pQl0 = blkBasePtr + stepIdx * 64;
        const uint8_t* pQl1 = pQl0 + 32;

        #pragma unroll
        for (int rPass = 0; rPass < 4; rPass++) {
            uint32_t qh = n_qh[rPass], ql0 = n_ql0[rPass], ql1 = n_ql1[rPass];
            if (blkOdd) {
                uint32_t qh_hi  = __shfl_down_sync(0xFFFFFFFFu, qh,  1);
                uint32_t ql0_hi = __shfl_down_sync(0xFFFFFFFFu, ql0, 1);
                uint32_t ql1_hi = __shfl_down_sync(0xFFFFFFFFu, ql1, 1);
                if (lane8 == 7 && (row_base + grp + rPass * 32 < m_rows)) {
                    size_t off = (size_t)rPass * wStepB + 2;
                    qh_hi  = __ldg((const uint32_t*)(pQh  + off));
                    ql0_hi = __ldg((const uint32_t*)(pQl0 + off));
                    ql1_hi = __ldg((const uint32_t*)(pQl1 + off));
                }
                qh  = __funnelshift_r(qh,  qh_hi,  16);
                ql0 = __funnelshift_r(ql0, ql0_hi, 16);
                ql1 = __funnelshift_r(ql1, ql1_hi, 16);
            }
            uint32_t qu0 = ((ql0 >> q_shift) & 0x0F0F0F0Fu) | (((qh >> h_shift0) & 0x03030303u) << 4);
            uint32_t qu1 = ((ql1 >> q_shift) & 0x0F0F0F0Fu) | (((qh >> h_shift1) & 0x03030303u) << 4);
            int rr = grp + rPass * 32;
            sWQ[sBuf][rr][lane8]     = ((qu0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            sWQ[sBuf][rr][8 + lane8] = ((qu1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
    };

    int total64 = nb * 4;
    if (total64 > 0) {
        kq8k_async_x_sub64(sXQ, 0, xQ, t_base, k_cols, batch_size, 0, tid);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        fetch_w6(0);
        store_hb6(0, 0);
        store_w6(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        for (int s = 0; s < total64; s++) {
            int ns = s + 1;
            if (ns < total64) {
                kq8k_async_x_sub64(sXQ, ns & 1, xQ, t_base, k_cols, batch_size, ns, tid);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                fetch_w6(ns);
            }
            int sBuf = s & 1;
            int bBuf = (s >> 2) & 1;
            int gIdx = s & 3;
            KQ8K_COMPUTE_INT64_SPLIT16(sBuf, bBuf, gIdx);
            if (gIdx == 3) {
                KQ8K_FOLD_BLK_NOMIN(bBuf);
            }
            if (ns < total64) {
                if ((ns & 3) == 0) {
                    store_hb6((ns >> 2) & 1, ns >> 2);
                }
                store_w6(ns & 1, ns);
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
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
#undef KQ8K_COMPUTE_INT64_WITH_MIN
#undef KQ8K_FOLD_BLK_WITH_MIN
#undef KQ8K_COMPUTE_INT64_SPLIT16
#undef KQ8K_FOLD_BLK_NOMIN
#undef KQ8K_EPILOGUE
