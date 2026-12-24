// Glacier.Inference High-Performance Audio Decoder Kernels (Qwen3-TTS 12Hz Vocoder)
// Cross-vendor Wave32 + Wave64 safe (NVIDIA CUDA sm_75..sm_90 + AMD ROCm/HIP gfx1150/1100/1200/90a/942).
// Included after gemm_mma.cuh and gemm_f16_mma_async.cuh.
#pragma once

extern "C" {

// =========================================================================
// 1. SnakeBeta activation (in-place when dst == src, out-of-place when dst != src)
//    dst[c, t] = src[c, t] + invExpBeta[c] * sin(src[c, t] * expAlpha[c])^2
//    Grid = ((length + 255) / 256, channels, 1), Block = 256
// =========================================================================
__global__ void qwen3_snake_beta_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ expAlpha,
    const float* __restrict__ invExpBeta,
    int channels,
    int length
) {
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int c = (int)blockIdx.y;
    if (t >= length || c >= channels) return;
    size_t idx = (size_t)c * (size_t)length + (size_t)t;
    float x = src[idx];
    float s = sinf(x * expAlpha[c]);
    dst[idx] = fmaf(invExpBeta[c], s * s, x);
}

// =========================================================================
// 2. Causal Conv1D im2col -> FP16 [curT, inC * kernelSize]
//    Handles optional streaming history buffer histPlanar[inC, padLeft]
//    where padLeft = (kernelSize - 1) * dilation.
//    Grid = ((inC * kernelSize + 255) / 256, curT, 1), Block = 256
// =========================================================================
__global__ void qwen3_causal_im2col_f16(
    mma_half_t* __restrict__ dstCol,
    const float* __restrict__ srcPlanar,
    const float* __restrict__ histPlanar,
    int inC,
    int totalLen,
    int tStart,
    int curT,
    int kernelSize,
    int dilation
) {
    int kDim = inC * kernelSize;
    int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int ti = (int)blockIdx.y;
    if (col >= kDim || ti >= curT) return;

    int ic = col / kernelSize;
    int k = col - ic * kernelSize;
    int padLeft = (kernelSize - 1) * dilation;
    int srcPos = (tStart + ti) - padLeft + k * dilation;

    float val = 0.0f;
    if (srcPos >= 0) {
        if (srcPos < totalLen) {
            val = srcPlanar[(size_t)ic * (size_t)totalLen + (size_t)srcPos];
        }
    } else if (histPlanar != nullptr) {
        int hIdx = padLeft + srcPos;
        if (hIdx >= 0 && hIdx < padLeft) {
            val = histPlanar[(size_t)ic * (size_t)padLeft + (size_t)hIdx];
        }
    }

    dstCol[(size_t)ti * (size_t)kDim + (size_t)col] = mma_f2h(val);
}

// =========================================================================
// 3. Coalesced transpose [curT, outC] -> planar [outC, totalOutLen] at tStart
//    Optional residual accumulate and final [-1, 1] audio clamping.
//    Grid = ((curT + 255) / 256, outC, 1), Block = 256
// =========================================================================
__global__ void qwen3_transpose_tc_to_ct_f32(
    float* __restrict__ dstPlanar,
    const float* __restrict__ srcTc,
    int outC,
    int totalOutLen,
    int tStart,
    int curT,
    int accumulate,
    int clampAudio
) {
    int ti = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int oc = (int)blockIdx.y;
    if (ti >= curT || oc >= outC) return;

    float v = srcTc[(size_t)ti * (size_t)outC + (size_t)oc];
    size_t dstIdx = (size_t)oc * (size_t)totalOutLen + (size_t)(tStart + ti);
    if (accumulate != 0) {
        v += dstPlanar[dstIdx];
    }
    if (clampAudio != 0) {
        v = fminf(fmaxf(v, -1.0f), 1.0f);
    }
    dstPlanar[dstIdx] = v;
}

// =========================================================================
// 4. Atomic-free causal ConvTranspose1D col2im overlap-add (K <= 2 * stride)
//    Reads prevTail[outC, tailLen] for ti == 0 and writes nextTailOut[outC, tailLen]
//    from ti == curInT - 1 (where tailLen = kernelSize - stride).
//    prevTail and nextTailOut must be distinct buffers when both are non-null.
//    Grid = ((curInT * stride + 255) / 256, outC, 1), Block = 256
// =========================================================================
__global__ void qwen3_causal_col2im_transconv_f32(
    float* __restrict__ dstPlanar,
    const float* __restrict__ srcTile,
    const float* __restrict__ bias,
    const float* __restrict__ prevTail,
    float* __restrict__ nextTailOut,
    int outC,
    int curInT,
    int tileGlobalInStart,
    int outLenTotal,
    int kernelSize,
    int stride
) {
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int oc = (int)blockIdx.y;
    if (oc >= outC) return;

    int tileOutLen = curInT * stride;
    int tailLen = kernelSize - stride;
    int nCols = outC * kernelSize;
    int ocColBase = oc * kernelSize;

    if (p < tileOutLen) {
        int ti = p / stride;
        int r = p - ti * stride;
        float sum = (bias != nullptr) ? bias[oc] : 0.0f;
        sum += srcTile[(size_t)ti * (size_t)nCols + (size_t)(ocColBase + r)];

        if (r < tailLen) {
            if (ti > 0) {
                sum += srcTile[(size_t)(ti - 1) * (size_t)nCols + (size_t)(ocColBase + r + stride)];
            } else if (prevTail != nullptr) {
                sum += prevTail[(size_t)oc * (size_t)tailLen + (size_t)r];
            }
        }

        int dstT = tileGlobalInStart * stride + p;
        if (dstT < outLenTotal) {
            dstPlanar[(size_t)oc * (size_t)outLenTotal + (size_t)dstT] = sum;
        }
    }

    if (nextTailOut != nullptr && p < tailLen) {
        nextTailOut[(size_t)oc * (size_t)tailLen + (size_t)p] =
            srcTile[(size_t)(curInT - 1) * (size_t)nCols + (size_t)(ocColBase + stride + p)];
    }
}

// =========================================================================
// 5. Causal streaming history updater (histOut != histIn)
//    Copies the trailing padLeft samples of [histIn, srcPlanar] -> histOut.
//    Grid = ((padLeft + 255) / 256, channels, 1), Block = 256
// =========================================================================
__global__ void qwen3_update_causal_hist_f32(
    float* __restrict__ histOut,
    const float* __restrict__ histIn,
    const float* __restrict__ srcPlanar,
    int channels,
    int srcLen,
    int padLeft
) {
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int c = (int)blockIdx.y;
    if (p >= padLeft || c >= channels) return;

    int vIdx = srcLen + p;
    float val = 0.0f;
    if (vIdx < padLeft) {
        if (histIn != nullptr) {
            val = histIn[(size_t)c * (size_t)padLeft + (size_t)vIdx];
        }
    } else {
        int sIdx = vIdx - padLeft;
        val = srcPlanar[(size_t)c * (size_t)srcLen + (size_t)sIdx];
    }
    histOut[(size_t)c * (size_t)padLeft + (size_t)p] = val;
}

// =========================================================================
// 6. Universal FP16 -> FP32 64x64 WMMA GEMM (Y[batch, rows] = X[batch, K] * W[rows, K]^T)
//    - NVIDIA sm_75+: nvcuda::wmma 16x16x16
//    - AMD RDNA 3/3.5/4 (gfx1100/1150/1200): __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
//    - AMD CDNA Wave64 (gfx90a/gfx942) & pre-sm_75: Wave-agnostic scalar tile loop
//    Grid = ((m_rows + 63) / 64, (batch_size + 63) / 64, 1), Block = 128
// =========================================================================
__global__ void gemm_f16_wmma_64x64(
    float* __restrict__ Y,
    const mma_half_t* __restrict__ X,
    const mma_half_t* __restrict__ W,
    int k_cols,
    int m_rows,
    int batch_size,
    const float* __restrict__ bias,
    float* __restrict__ residual
) {
    int row_base = (int)blockIdx.x * 64;
    int t_base = (int)blockIdx.y * 64;
    if (row_base >= m_rows || t_base >= batch_size) return;

    int tid = (int)threadIdx.x;

#if (!defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750) || (defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA)
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wB = warp_id & 1;
    int wN = warp_id >> 1;

    __shared__ mma_half_t sX[64][40];
    __shared__ mma_half_t sW[64][40];
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ float sOut[4][256];
#endif

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
    wmma::fill_fragment(c00, 0.0f);
    wmma::fill_fragment(c01, 0.0f);
    wmma::fill_fragment(c10, 0.0f);
    wmma::fill_fragment(c11, 0.0f);
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    mma_float8_t c00 = {0}, c01 = {0}, c10 = {0}, c11 = {0};
#endif

    int rLoc = tid >> 1;   // 0..63
    int halfK = tid & 1;   // 0..1 (16 halves each)
    int tokIdx = t_base + rLoc;
    int rowIdx = row_base + rLoc;

    for (int kBase = 0; kBase < k_cols; kBase += 32) {
        int kStart = kBase + halfK * 16;
        if (tokIdx < batch_size) {
            const mma_half_t* xRow = X + (size_t)tokIdx * (size_t)k_cols + (size_t)kStart;
            #pragma unroll
            for (int kk = 0; kk < 16; kk++) {
                sX[rLoc][halfK * 16 + kk] = (kStart + kk < k_cols) ? xRow[kk] : mma_f2h(0.0f);
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; kk++) sX[rLoc][halfK * 16 + kk] = mma_f2h(0.0f);
        }

        if (rowIdx < m_rows) {
            const mma_half_t* wRow = W + (size_t)rowIdx * (size_t)k_cols + (size_t)kStart;
            #pragma unroll
            for (int kk = 0; kk < 16; kk++) {
                sW[rLoc][halfK * 16 + kk] = (kStart + kk < k_cols) ? wRow[kk] : mma_f2h(0.0f);
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; kk++) sW[rLoc][halfK * 16 + kk] = mma_f2h(0.0f);
        }

        __syncthreads();
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
        wmma::load_matrix_sync(a0, &sX[wB * 32 + 0][0], 40);
        wmma::load_matrix_sync(a1, &sX[wB * 32 + 16][0], 40);
        wmma::load_matrix_sync(b0, &sW[wN * 32 + 0][0], 40);
        wmma::load_matrix_sync(b1, &sW[wN * 32 + 16][0], 40);
        wmma::mma_sync(c00, a0, b0, c00);
        wmma::mma_sync(c01, a0, b1, c01);
        wmma::mma_sync(c10, a1, b0, c10);
        wmma::mma_sync(c11, a1, b1, c11);
        wmma::load_matrix_sync(a0, &sX[wB * 32 + 0][16], 40);
        wmma::load_matrix_sync(a1, &sX[wB * 32 + 16][16], 40);
        wmma::load_matrix_sync(b0, &sW[wN * 32 + 0][16], 40);
        wmma::load_matrix_sync(b1, &sW[wN * 32 + 16][16], 40);
        wmma::mma_sync(c00, a0, b0, c00);
        wmma::mma_sync(c01, a0, b1, c01);
        wmma::mma_sync(c10, a1, b0, c10);
        wmma::mma_sync(c11, a1, b1, c11);
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
        mma_hip_step_32x32x32(sX, sW, wB, wN, lane_id, c00, c01, c10, c11);
#endif
        __syncthreads();
    }

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    auto storeTile = [&](const wmma::fragment<wmma::accumulator, 16, 16, 16, float>& frag, int bOff, int nOff) {
        wmma::store_matrix_sync(sOut[warp_id], frag, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane_id; idx < 256; idx += 32) {
            int tok = t_base + wB * 32 + bOff + (idx >> 4);
            int r = row_base + wN * 32 + nOff + (idx & 15);
            if (tok < batch_size && r < m_rows) {
                float val = sOut[warp_id][idx];
                size_t out_idx = (size_t)tok * (size_t)m_rows + (size_t)r;
                if (bias != nullptr) val += bias[r];
                if (residual != nullptr) residual[out_idx] += val;
                if (Y != nullptr) Y[out_idx] = val;
            }
        }
        __syncwarp();
    };
    storeTile(c00, 0, 0);
    storeTile(c01, 0, 16);
    storeTile(c10, 16, 0);
    storeTile(c11, 16, 16);
#elif defined(__HIP_PLATFORM_AMD__) && GLACIER_HIP_HAS_RDNA3_WMMA
    mma_hip_store_tile(c00, 0, 0, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y);
    mma_hip_store_tile(c01, 0, 16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y);
    mma_hip_store_tile(c10, 16, 0, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y);
    mma_hip_store_tile(c11, 16, 16, t_base, row_base, wB, wN, lane_id, m_rows, batch_size, bias, residual, Y);
#endif
#else
    // Wave-agnostic fallback (safe on Wave64 gfx90a/gfx942 and pre-sm_75)
    int rLoc = tid & 63;
    int tHalf = tid >> 6; // 0..1
    int row = row_base + rLoc;
    if (row >= m_rows) return;

    float bVal = (bias != nullptr) ? bias[row] : 0.0f;
    const mma_half_t* wRow = W + (size_t)row * (size_t)k_cols;
    for (int dt = 0; dt < 32; dt++) {
        int tok = t_base + tHalf * 32 + dt;
        if (tok >= batch_size) break;
        const mma_half_t* xRow = X + (size_t)tok * (size_t)k_cols;
        float sum = 0.0f;
        for (int k = 0; k < k_cols; k++) {
            sum = fmaf(mma_h2f(xRow[k]), mma_h2f(wRow[k]), sum);
        }
        sum += bVal;
        size_t out_idx = (size_t)tok * (size_t)m_rows + (size_t)row;
        if (residual != nullptr) residual[out_idx] += sum;
        if (Y != nullptr) Y[out_idx] = sum;
    }
#endif
}

} // extern "C"
