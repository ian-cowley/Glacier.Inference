// Glacier.Inference High-Performance CUDA/HIP Kernels
// Qwen 3.5 / 3.6 / 3.8 Full-Attention Prep, Decode, and Flash Prefill Kernels (FP16 / Q8_0 KV, _dpos)
#pragma once

#include "common.cuh"

extern "C" {

// 8. Full-Attention Prep with FP16 KV cache (headDim = 256): Grid = (nQ + 2*nKv), Block = 256
//    Reads `pos` from device pointer `d_pos` so the entire 64-layer pass is 100% CUDA-Graph capturable!
__global__ void q35_attn_prep(
    const float* __restrict__ qFull,
    const float* __restrict__ kRaw,
    const float* __restrict__ vRaw,
    const float* __restrict__ qNormW,
    const float* __restrict__ kNormW,
    float* __restrict__ qOut,
    float* __restrict__ gateOut,
    __half* __restrict__ kCache,
    __half* __restrict__ vCache,
    const int* __restrict__ d_pos,
    int nQ,
    int nKv,
    int maxSeq,
    int ropeDim,
    float eps,
    float freqBase
) {
    int pos = *d_pos;
    int w = blockIdx.x;
    int d = threadIdx.x; // 0..255
    __shared__ float sh[256];
    __shared__ float s_w[8];

    auto rms_scale = [&](float v) -> float {
        float ws = q35_warp_sum(v * v);
        if ((d & 31) == 0) s_w[d >> 5] = ws;
        __syncthreads();
        float tot = (d < 8) ? s_w[d] : 0.0f;
        if (d < 32) tot = q35_warp_sum(tot);
        __shared__ float s_r;
        if (d == 0) s_r = rsqrtf(tot * (1.0f / 256.0f) + eps);
        __syncthreads();
        return s_r;
    };

    auto rope_apply = [&]() -> float {
        int half_d = ropeDim >> 1;
        if (d >= ropeDim) return sh[d];
        int i = (d < half_d) ? d : (d - half_d);
        float freq = 1.0f / powf(freqBase, (float)(2 * i) / (float)ropeDim);
        float theta = (float)pos * freq;
        float s, c;
        __sincosf(theta, &s, &c);
        float a = sh[i], b = sh[i + half_d];
        return (d < half_d) ? (a * c - b * s) : (a * s + b * c);
    };

    if (w < nQ) {
        int qRawOff = w * 512;
        int qOutOff = w * 256;
        float q = qFull[qRawOff + d];
        gateOut[qOutOff + d] = qFull[qRawOff + 256 + d];
        float r = rms_scale(q);
        sh[d] = q * r * qNormW[d];
        __syncthreads();
        qOut[qOutOff + d] = rope_apply();
    } else if (w < nQ + nKv) {
        int kh = w - nQ;
        float k = kRaw[kh * 256 + d];
        float r = rms_scale(k);
        sh[d] = k * r * kNormW[d];
        __syncthreads();
        kCache[((size_t)kh * maxSeq + pos) * 256 + d] = __float2half_rn(rope_apply());
    } else {
        int kh = w - nQ - nKv;
        vCache[((size_t)kh * maxSeq + pos) * 256 + d] = __float2half_rn(vRaw[kh * 256 + d]);
    }
}

// 9. Full-Attention Decode with FP16 KV cache (headDim = 256): Grid = (nHeads), Block = 256
//    Reads `kvLen = *d_pos + 1` from device pointer `d_pos` for 100% static CUDA Graph replay!
__global__ void q35_attn_decode(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kCache,
    const __half* __restrict__ vCache,
    float* __restrict__ scores,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int nHeads,
    int nKv,
    int maxSeq,
    float scale
) {
    int kvLen = (*d_pos) + 1;
    int h = blockIdx.x;
    if (h >= nHeads) return;
    int t = threadIdx.x; // 0..255
    int kvh = h / (nHeads / nKv);
    int qBase = h * 256;

    __shared__ float sq[256];
    __shared__ float s_w[8];
    sq[t] = q[qBase + t];
    __syncthreads();

    size_t sb = (size_t)h * maxSeq;
    size_t kb = (size_t)kvh * maxSeq * 256;

    float mx = -3.4e38f;
    for (int p = t; p < kvLen; p += 256) {
        const __half* kp = kCache + kb + (size_t)p * 256;
        float dot = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 256; d++) dot = fmaf(sq[d], __half2float(kp[d]), dot);
        dot *= scale;
        scores[sb + p] = dot;
        mx = fmaxf(mx, dot);
    }

    float wm = q35_warp_max(mx);
    if ((t & 31) == 0) s_w[t >> 5] = wm;
    __syncthreads();
    float m = (t < 8) ? s_w[t] : -3.4e38f;
    if (t < 32) m = q35_warp_max(m);
    __shared__ float s_m;
    if (t == 0) s_m = m;
    __syncthreads();
    m = s_m;

    float sum = 0.0f;
    for (int p = t; p < kvLen; p += 256) {
        float e = expf(scores[sb + p] - m);
        scores[sb + p] = e;
        sum += e;
    }

    float ws = q35_warp_sum(sum);
    if ((t & 31) == 0) s_w[t >> 5] = ws;
    __syncthreads();
    float tot = (t < 8) ? s_w[t] : 0.0f;
    if (t < 32) tot = q35_warp_sum(tot);
    __shared__ float s_inv;
    if (t == 0) s_inv = 1.0f / tot;
    __syncthreads();
    float inv = s_inv;

    float acc = 0.0f;
    for (int p = 0; p < kvLen; p++) {
        acc = fmaf(scores[sb + p], __half2float(vCache[kb + (size_t)p * 256 + t]), acc);
    }
    float g = gate[qBase + t];
    out[qBase + t] = acc * inv * (1.0f / (1.0f + expf(-g)));
}

// 15. Batched Full-Attention Prep with FP16 KV cache (headDim = 256): Grid = (nQ + 2 * nKv, rows), Block = 256
__global__ void q35_attn_prep_batch(
    const float* __restrict__ qFull,
    const float* __restrict__ kRaw,
    const float* __restrict__ vRaw,
    const float* __restrict__ qNormW,
    const float* __restrict__ kNormW,
    float* __restrict__ qOut,
    float* __restrict__ gateOut,
    __half* __restrict__ kCache,
    __half* __restrict__ vCache,
    int startPos,
    int nQ,
    int nKv,
    int maxSeq,
    int ropeDim,
    float eps,
    float freqBase
) {
    int w = blockIdx.x;
    int b = blockIdx.y;
    int pos = startPos + b;
    int d = threadIdx.x;
    __shared__ float sh[256];
    __shared__ float s_w[8];

    auto rms_scale = [&](float v) -> float {
        float ws = q35_warp_sum(v * v);
        if ((d & 31) == 0) s_w[d >> 5] = ws;
        __syncthreads();
        float tot = (d < 8) ? s_w[d] : 0.0f;
        if (d < 32) tot = q35_warp_sum(tot);
        __shared__ float s_r;
        if (d == 0) s_r = rsqrtf(tot * (1.0f / 256.0f) + eps);
        __syncthreads();
        return s_r;
    };

    auto rope_apply = [&]() -> float {
        int half_d = ropeDim >> 1;
        if (d >= ropeDim) return sh[d];
        int i = (d < half_d) ? d : (d - half_d);
        float freq = 1.0f / powf(freqBase, (float)(2 * i) / (float)ropeDim);
        float theta = (float)pos * freq;
        float s, c;
        __sincosf(theta, &s, &c);
        float a = sh[i], b_val = sh[i + half_d];
        return (d < half_d) ? (a * c - b_val * s) : (a * s + b_val * c);
    };

    if (w < nQ) {
        size_t qRawOff = (size_t)(b * nQ + w) * 512;
        size_t qOutOff = (size_t)(b * nQ + w) * 256;
        float q = qFull[qRawOff + d];
        gateOut[qOutOff + d] = qFull[qRawOff + 256 + d];
        float r = rms_scale(q);
        sh[d] = q * r * qNormW[d];
        __syncthreads();
        qOut[qOutOff + d] = rope_apply();
    } else if (w < nQ + nKv) {
        int kh = w - nQ;
        size_t kvRawOff = (size_t)(b * nKv + kh) * 256;
        float k = kRaw[kvRawOff + d];
        float r = rms_scale(k);
        sh[d] = k * r * kNormW[d];
        __syncthreads();
        kCache[((size_t)kh * maxSeq + pos) * 256 + d] = __float2half_rn(rope_apply());
    } else {
        int kh = w - nQ - nKv;
        size_t kvRawOff = (size_t)(b * nKv + kh) * 256;
        vCache[((size_t)kh * maxSeq + pos) * 256 + d] = __float2half_rn(vRaw[kvRawOff + d]);
    }
}

// 16. Batched Full-Attention Causal Decode with FP16 KV + zero-scores online softmax: Grid = (nHeads, rows), Block = 256
__global__ void q35_attn_decode_batch(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kCache,
    const __half* __restrict__ vCache,
    float* __restrict__ out,
    int startPos,
    int nHeads,
    int nKv,
    int maxSeq,
    float scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= nHeads) return;
    int t = threadIdx.x; // 0..255
    int warp = t >> 5;   // 0..7
    int lane = t & 31;   // 0..31
    int kvLen = startPos + b + 1;
    int kvh = h / (nHeads / nKv);
    size_t qBase = (size_t)(b * nHeads + h) * 256;

    __shared__ float sq[256];
    __shared__ float s_sc[8];
    sq[t] = q[qBase + t];
    __syncthreads();

    size_t kb = (size_t)kvh * maxSeq * 256;
    float m = -3.4e38f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int p0 = 0; p0 < kvLen; p0 += 8) {
        int cnt = min(8, kvLen - p0);
        if (warp < cnt) {
            const __half* kp = kCache + kb + (size_t)(p0 + warp) * 256;
            float part = 0.0f;
            #pragma unroll
            for (int d = lane; d < 256; d += 32) {
                part = fmaf(sq[d], __half2float(kp[d]), part);
            }
            part = q35_warp_sum(part);
            if (lane == 0) s_sc[warp] = part * scale;
        }
        __syncthreads();

        float m_blk = m;
        for (int u = 0; u < cnt; u++) m_blk = fmaxf(m_blk, s_sc[u]);
        float alpha = (l > 0.0f) ? expf(m - m_blk) : 0.0f;
        acc *= alpha;
        l *= alpha;
        for (int u = 0; u < cnt; u++) {
            float w_u = expf(s_sc[u] - m_blk);
            l += w_u;
            acc = fmaf(w_u, __half2float(vCache[kb + (size_t)(p0 + u) * 256 + t]), acc);
        }
        m = m_blk;
        __syncthreads();
    }

    float g = gate[qBase + t];
    out[qBase + t] = (l > 0.0f ? (acc / l) : 0.0f) * (1.0f / (1.0f + expf(-g)));
}

// 17. Q8_0 KV Cache Prep (256 int8 + 8 half scales per head-pos): Grid = (nQ + 2*nKv), Block = 256
__global__ void q35_attn_prep_q8(
    const float* __restrict__ qFull,
    const float* __restrict__ kRaw,
    const float* __restrict__ vRaw,
    const float* __restrict__ qNormW,
    const float* __restrict__ kNormW,
    float* __restrict__ qOut,
    float* __restrict__ gateOut,
    int8_t* __restrict__ kCache,
    __half* __restrict__ kScale,
    int8_t* __restrict__ vCache,
    __half* __restrict__ vScale,
    const int* __restrict__ d_pos,
    int nQ,
    int nKv,
    int maxSeq,
    int ropeDim,
    float eps,
    float freqBase
) {
    int pos = *d_pos;
    int w = blockIdx.x;
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;
    __shared__ float sh[256];
    __shared__ float s_w[8];

    auto rms_scale = [&](float v) -> float {
        float ws = q35_warp_sum(v * v);
        if (lane == 0) s_w[warp] = ws;
        __syncthreads();
        float tot = (d < 8) ? s_w[d] : 0.0f;
        if (d < 32) tot = q35_warp_sum(tot);
        __shared__ float s_r;
        if (d == 0) s_r = rsqrtf(tot * (1.0f / 256.0f) + eps);
        __syncthreads();
        return s_r;
    };

    auto rope_apply = [&]() -> float {
        int half_d = ropeDim >> 1;
        if (d >= ropeDim) return sh[d];
        int i = (d < half_d) ? d : (d - half_d);
        float freq = 1.0f / powf(freqBase, (float)(2 * i) / (float)ropeDim);
        float theta = (float)pos * freq;
        float s, c;
        __sincosf(theta, &s, &c);
        float a = sh[i], b = sh[i + half_d];
        return (d < half_d) ? (a * c - b * s) : (a * s + b * c);
    };

    if (w < nQ) {
        int qRawOff = w * 512;
        int qOutOff = w * 256;
        float q = qFull[qRawOff + d];
        gateOut[qOutOff + d] = qFull[qRawOff + 256 + d];
        float r = rms_scale(q);
        sh[d] = q * r * qNormW[d];
        __syncthreads();
        qOut[qOutOff + d] = rope_apply();
    } else if (w < nQ + nKv) {
        int kh = w - nQ;
        float k = kRaw[kh * 256 + d];
        float r = rms_scale(k);
        sh[d] = k * r * kNormW[d];
        __syncthreads();
        float val = rope_apply();
        float maxAbs = q35_warp_max(fabsf(val));
        float dSc = maxAbs / 127.0f;
        float invSc = (dSc > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        int qv = max(-127, min(127, __float2int_rn(val * invSc)));
        size_t headPos = (size_t)kh * maxSeq + pos;
        kCache[headPos * 256 + d] = (int8_t)qv;
        if (lane == 0) kScale[headPos * 8 + warp] = __float2half_rn(dSc);
    } else {
        int kh = w - nQ - nKv;
        float val = vRaw[kh * 256 + d];
        float maxAbs = q35_warp_max(fabsf(val));
        float dSc = maxAbs / 127.0f;
        float invSc = (dSc > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        int qv = max(-127, min(127, __float2int_rn(val * invSc)));
        size_t headPos = (size_t)kh * maxSeq + pos;
        vCache[headPos * 256 + d] = (int8_t)qv;
        if (lane == 0) vScale[headPos * 8 + warp] = __float2half_rn(dSc);
    }
}

// 18. Q8_0 KV Cache Decode: Grid = (nHeads), Block = 256
__global__ void q35_attn_decode_q8(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int8_t* __restrict__ kCache,
    const __half* __restrict__ kScale,
    const int8_t* __restrict__ vCache,
    const __half* __restrict__ vScale,
    float* __restrict__ scores,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int nHeads,
    int nKv,
    int maxSeq,
    float scale
) {
    int kvLen = (*d_pos) + 1;
    int h = blockIdx.x;
    if (h >= nHeads) return;
    int t = threadIdx.x;
    int kvh = h / (nHeads / nKv);
    int qBase = h * 256;

    __shared__ __align__(16) float sq[256];
    __shared__ float s_w[8];
    sq[t] = q[qBase + t];
    __syncthreads();

    size_t sb = (size_t)h * maxSeq;
    size_t kbHead = (size_t)kvh * maxSeq;

    const float4* sq4 = reinterpret_cast<const float4*>(sq);
    float mx = -3.4e38f;
    for (int p = t; p < kvLen; p += 256) {
        size_t hp = kbHead + p;
        const char4* kp4 = reinterpret_cast<const char4*>(kCache + hp * 256);
        const __half* ks = kScale + hp * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            float sc = __half2float(ks[g]);
            float sub = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                char4 kc4 = kp4[g * 8 + j];
                float4 qv4 = sq4[g * 8 + j];
                sub = fmaf(qv4.x, (float)kc4.x, sub);
                sub = fmaf(qv4.y, (float)kc4.y, sub);
                sub = fmaf(qv4.z, (float)kc4.z, sub);
                sub = fmaf(qv4.w, (float)kc4.w, sub);
            }
            dot = fmaf(sub, sc, dot);
        }
        dot *= scale;
        scores[sb + p] = dot;
        mx = fmaxf(mx, dot);
    }

    float wm = q35_warp_max(mx);
    if ((t & 31) == 0) s_w[t >> 5] = wm;
    __syncthreads();
    float m = (t < 8) ? s_w[t] : -3.4e38f;
    if (t < 32) m = q35_warp_max(m);
    __shared__ float s_m;
    if (t == 0) s_m = m;
    __syncthreads();
    m = s_m;

    float sum = 0.0f;
    for (int p = t; p < kvLen; p += 256) {
        float e = expf(scores[sb + p] - m);
        scores[sb + p] = e;
        sum += e;
    }

    float ws = q35_warp_sum(sum);
    if ((t & 31) == 0) s_w[t >> 5] = ws;
    __syncthreads();
    float tot = (t < 8) ? s_w[t] : 0.0f;
    if (t < 32) tot = q35_warp_sum(tot);
    __shared__ float s_inv;
    if (t == 0) s_inv = 1.0f / tot;
    __syncthreads();
    float inv = s_inv;

    int grp = t >> 5;
    float acc = 0.0f;
    for (int p = 0; p < kvLen; p++) {
        size_t hp = kbHead + p;
        float vv = (float)vCache[hp * 256 + t] * __half2float(vScale[hp * 8 + grp]);
        acc = fmaf(scores[sb + p], vv, acc);
    }
    float g = gate[qBase + t];
    out[qBase + t] = acc * inv * (1.0f / (1.0f + expf(-g)));
}

// 19. Batched Q8_0 KV Prep: Grid = (nQ + 2 * nKv, rows), Block = 256
__global__ void q35_attn_prep_batch_q8(
    const float* __restrict__ qFull,
    const float* __restrict__ kRaw,
    const float* __restrict__ vRaw,
    const float* __restrict__ qNormW,
    const float* __restrict__ kNormW,
    float* __restrict__ qOut,
    float* __restrict__ gateOut,
    int8_t* __restrict__ kCache,
    __half* __restrict__ kScale,
    int8_t* __restrict__ vCache,
    __half* __restrict__ vScale,
    int startPos,
    int nQ,
    int nKv,
    int maxSeq,
    int ropeDim,
    float eps,
    float freqBase
) {
    int w = blockIdx.x;
    int b = blockIdx.y;
    int pos = startPos + b;
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;
    __shared__ float sh[256];
    __shared__ float s_w[8];

    auto rms_scale = [&](float v) -> float {
        float ws = q35_warp_sum(v * v);
        if (lane == 0) s_w[warp] = ws;
        __syncthreads();
        float tot = (d < 8) ? s_w[d] : 0.0f;
        if (d < 32) tot = q35_warp_sum(tot);
        __shared__ float s_r;
        if (d == 0) s_r = rsqrtf(tot * (1.0f / 256.0f) + eps);
        __syncthreads();
        return s_r;
    };

    auto rope_apply = [&]() -> float {
        int half_d = ropeDim >> 1;
        if (d >= ropeDim) return sh[d];
        int i = (d < half_d) ? d : (d - half_d);
        float freq = 1.0f / powf(freqBase, (float)(2 * i) / (float)ropeDim);
        float theta = (float)pos * freq;
        float s, c;
        __sincosf(theta, &s, &c);
        float a = sh[i], b_val = sh[i + half_d];
        return (d < half_d) ? (a * c - b_val * s) : (a * s + b_val * c);
    };

    if (w < nQ) {
        size_t qRawOff = (size_t)(b * nQ + w) * 512;
        size_t qOutOff = (size_t)(b * nQ + w) * 256;
        float q = qFull[qRawOff + d];
        gateOut[qOutOff + d] = qFull[qRawOff + 256 + d];
        float r = rms_scale(q);
        sh[d] = q * r * qNormW[d];
        __syncthreads();
        qOut[qOutOff + d] = rope_apply();
    } else if (w < nQ + nKv) {
        int kh = w - nQ;
        size_t kvRawOff = (size_t)(b * nKv + kh) * 256;
        float k = kRaw[kvRawOff + d];
        float r = rms_scale(k);
        sh[d] = k * r * kNormW[d];
        __syncthreads();
        float val = rope_apply();
        float maxAbs = q35_warp_max(fabsf(val));
        float dSc = maxAbs / 127.0f;
        float invSc = (dSc > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        int qv = max(-127, min(127, __float2int_rn(val * invSc)));
        size_t headPos = (size_t)kh * maxSeq + pos;
        kCache[headPos * 256 + d] = (int8_t)qv;
        if (lane == 0) kScale[headPos * 8 + warp] = __float2half_rn(dSc);
    } else {
        int kh = w - nQ - nKv;
        size_t kvRawOff = (size_t)(b * nKv + kh) * 256;
        float val = vRaw[kvRawOff + d];
        float maxAbs = q35_warp_max(fabsf(val));
        float dSc = maxAbs / 127.0f;
        float invSc = (dSc > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        int qv = max(-127, min(127, __float2int_rn(val * invSc)));
        size_t headPos = (size_t)kh * maxSeq + pos;
        vCache[headPos * 256 + d] = (int8_t)qv;
        if (lane == 0) vScale[headPos * 8 + warp] = __float2half_rn(dSc);
    }
}

// 20. Batched Q8_0 KV Causal Decode with zero-scores online softmax: Grid = (nHeads, rows), Block = 256
__global__ void q35_attn_decode_batch_q8(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int8_t* __restrict__ kCache,
    const __half* __restrict__ kScale,
    const int8_t* __restrict__ vCache,
    const __half* __restrict__ vScale,
    float* __restrict__ out,
    int startPos,
    int nHeads,
    int nKv,
    int maxSeq,
    float scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= nHeads) return;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int kvLen = startPos + b + 1;
    int kvh = h / (nHeads / nKv);
    size_t qBase = (size_t)(b * nHeads + h) * 256;

    __shared__ float sq[256];
    __shared__ float s_sc[8];
    sq[t] = q[qBase + t];
    __syncthreads();

    size_t kbHead = (size_t)kvh * maxSeq;
    float m = -3.4e38f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int p0 = 0; p0 < kvLen; p0 += 8) {
        int cnt = min(8, kvLen - p0);
        if (warp < cnt) {
            size_t hp = kbHead + p0 + warp;
            const int8_t* kp = kCache + hp * 256;
            const __half* ks = kScale + hp * 8;
            float part = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                part = fmaf(sq[g * 32 + lane], (float)kp[g * 32 + lane] * __half2float(ks[g]), part);
            }
            part = q35_warp_sum(part);
            if (lane == 0) s_sc[warp] = part * scale;
        }
        __syncthreads();

        float m_blk = m;
        for (int u = 0; u < cnt; u++) m_blk = fmaxf(m_blk, s_sc[u]);
        float alpha = (l > 0.0f) ? expf(m - m_blk) : 0.0f;
        acc *= alpha;
        l *= alpha;
        int grp = t >> 5;
        for (int u = 0; u < cnt; u++) {
            float w_u = expf(s_sc[u] - m_blk);
            l += w_u;
            size_t hp = kbHead + p0 + u;
            float vv = (float)vCache[hp * 256 + t] * __half2float(vScale[hp * 8 + grp]);
            acc = fmaf(w_u, vv, acc);
        }
        m = m_blk;
        __syncthreads();
    }

    float g = gate[qBase + t];
    out[qBase + t] = (l > 0.0f ? (acc / l) : 0.0f) * (1.0f / (1.0f + expf(-g)));
}

// 22. FlashAttention-style Tiled Causal Prefill (FP16 KV): Grid = (nHeads, (rows + 7) / 8), Block = 256 (8 warps)
__global__ void q35_attn_prefill_flash(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kCache,
    const __half* __restrict__ vCache,
    float* __restrict__ out,
    int startPos,
    int rows,
    int nHeads,
    int nKv,
    int maxSeq,
    float scale
) {
    int h = blockIdx.x;
    if (h >= nHeads) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int q0 = (int)blockIdx.y * 8;
    int qIdx = q0 + warp;
    bool validQ = qIdx < rows;
    int kvh = h / (nHeads / nKv);

    float q_reg[8];
    float acc[8];
    size_t qBase = (size_t)(qIdx * nHeads + h) * 256;
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        q_reg[g] = validQ ? q[qBase + g * 32 + lane] : 0.0f;
        acc[g] = 0.0f;
    }

    __shared__ float sK[16][256];
    __shared__ float sV[16][256];

    size_t kvHeadBase = (size_t)kvh * maxSeq * 256;
    int myKvLen = validQ ? (startPos + qIdx + 1) : 0;
    int maxBlockKv = startPos + min(rows, q0 + 8);
    float m = -3.4e38f;
    float l = 0.0f;

    for (int p0 = 0; p0 < maxBlockKv; p0 += 16) {
        int cnt = min(16, maxBlockKv - p0);
        for (int u = warp; u < cnt; u += 8) {
            size_t kvOff = kvHeadBase + (size_t)(p0 + u) * 256;
            const __half* kp = kCache + kvOff;
            const __half* vp = vCache + kvOff;
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                int d = g * 32 + lane;
                sK[u][d] = __half2float(kp[d]);
                sV[u][d] = __half2float(vp[d]);
            }
        }
        __syncthreads();

        if (validQ) {
            int causCnt = min(cnt, max(0, myKvLen - p0));
            for (int u = 0; u < causCnt; u++) {
                float dot = 0.0f;
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    dot = fmaf(q_reg[g], sK[u][g * 32 + lane], dot);
                }
                dot = q35_warp_sum(dot) * scale;
                float alpha = 1.0f;
                float w_u = 0.0f;
                if (lane == 0) {
                    float m_new = fmaxf(m, dot);
                    alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    w_u = expf(dot - m_new);
                    l = l * alpha + w_u;
                    m = m_new;
                }
                alpha = glacier_subwarp_shfl(alpha, 0, WARP_SIZE);
                w_u = glacier_subwarp_shfl(w_u, 0, WARP_SIZE);
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    acc[g] = fmaf(w_u, sV[u][g * 32 + lane], acc[g] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (validQ) {
        float invL = glacier_subwarp_shfl((l > 0.0f) ? (1.0f / l) : 0.0f, 0, WARP_SIZE);
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int d = g * 32 + lane;
            float gv = gate[qBase + d];
            out[qBase + d] = acc[g] * invL * (1.0f / (1.0f + expf(-gv)));
        }
    }
}

// 23. FlashAttention-style Tiled Causal Prefill (Q8_0 KV): Grid = (nHeads, (rows + 7) / 8), Block = 256 (8 warps)
__global__ void q35_attn_prefill_flash_q8(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int8_t* __restrict__ kCache,
    const __half* __restrict__ kScale,
    const int8_t* __restrict__ vCache,
    const __half* __restrict__ vScale,
    float* __restrict__ out,
    int startPos,
    int rows,
    int nHeads,
    int nKv,
    int maxSeq,
    float scale
) {
    int h = blockIdx.x;
    if (h >= nHeads) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int q0 = (int)blockIdx.y * 8;
    int qIdx = q0 + warp;
    bool validQ = qIdx < rows;
    int kvh = h / (nHeads / nKv);

    float q_reg[8];
    float acc[8];
    size_t qBase = (size_t)(qIdx * nHeads + h) * 256;
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        q_reg[g] = validQ ? q[qBase + g * 32 + lane] : 0.0f;
        acc[g] = 0.0f;
    }

    __shared__ float sK[16][256];
    __shared__ float sV[16][256];

    size_t kbHead = (size_t)kvh * maxSeq;
    int myKvLen = validQ ? (startPos + qIdx + 1) : 0;
    int maxBlockKv = startPos + min(rows, q0 + 8);
    float m = -3.4e38f;
    float l = 0.0f;

    for (int p0 = 0; p0 < maxBlockKv; p0 += 16) {
        int cnt = min(16, maxBlockKv - p0);
        for (int u = warp; u < cnt; u += 8) {
            size_t hp = kbHead + p0 + u;
            const int8_t* kp = kCache + hp * 256;
            const __half* ks = kScale + hp * 8;
            const int8_t* vp = vCache + hp * 256;
            const __half* vs = vScale + hp * 8;
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                int d = g * 32 + lane;
                sK[u][d] = (float)kp[d] * __half2float(ks[g]);
                sV[u][d] = (float)vp[d] * __half2float(vs[g]);
            }
        }
        __syncthreads();

        if (validQ) {
            int causCnt = min(cnt, max(0, myKvLen - p0));
            for (int u = 0; u < causCnt; u++) {
                float dot = 0.0f;
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    dot = fmaf(q_reg[g], sK[u][g * 32 + lane], dot);
                }
                dot = q35_warp_sum(dot) * scale;
                float alpha = 1.0f;
                float w_u = 0.0f;
                if (lane == 0) {
                    float m_new = fmaxf(m, dot);
                    alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    w_u = expf(dot - m_new);
                    l = l * alpha + w_u;
                    m = m_new;
                }
                alpha = glacier_subwarp_shfl(alpha, 0, WARP_SIZE);
                w_u = glacier_subwarp_shfl(w_u, 0, WARP_SIZE);
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    acc[g] = fmaf(w_u, sV[u][g * 32 + lane], acc[g] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (validQ) {
        float invL = glacier_subwarp_shfl((l > 0.0f) ? (1.0f / l) : 0.0f, 0, WARP_SIZE);
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int d = g * 32 + lane;
            float gv = gate[qBase + d];
            out[qBase + d] = acc[g] * invL * (1.0f / (1.0f + expf(-gv)));
        }
    }
}

// _dpos wrappers for CUDA/HIP Graph capture of multi-token VerifyBatch (reads *dStartPos from device memory)
__global__ void q35_attn_prep_batch_dpos(
    const float* __restrict__ qFull,
    const float* __restrict__ kRaw,
    const float* __restrict__ vRaw,
    const float* __restrict__ qNormW,
    const float* __restrict__ kNormW,
    float* __restrict__ qOut,
    float* __restrict__ gateOut,
    __half* __restrict__ kCache,
    __half* __restrict__ vCache,
    const int* __restrict__ dStartPos,
    int nQ,
    int nKv,
    int maxSeq,
    int ropeDim,
    float eps,
    float freqBase
) {
    int w = blockIdx.x;
    int b = blockIdx.y;
    int pos = (*dStartPos) + b;
    int d = threadIdx.x;
    __shared__ float sh[256];
    __shared__ float s_w[8];

    auto rms_scale = [&](float v) -> float {
        float ws = q35_warp_sum(v * v);
        if ((d & 31) == 0) s_w[d >> 5] = ws;
        __syncthreads();
        float tot = (d < 8) ? s_w[d] : 0.0f;
        if (d < 32) tot = q35_warp_sum(tot);
        __shared__ float s_r;
        if (d == 0) s_r = rsqrtf(tot * (1.0f / 256.0f) + eps);
        __syncthreads();
        return s_r;
    };

    auto rope_apply = [&]() -> float {
        int half_d = ropeDim >> 1;
        if (d >= ropeDim) return sh[d];
        int i = (d < half_d) ? d : (d - half_d);
        float freq = 1.0f / powf(freqBase, (float)(2 * i) / (float)ropeDim);
        float theta = (float)pos * freq;
        float s, c;
        __sincosf(theta, &s, &c);
        float a = sh[i], b_val = sh[i + half_d];
        return (d < half_d) ? (a * c - b_val * s) : (a * s + b_val * c);
    };

    if (w < nQ) {
        size_t qRawOff = (size_t)(b * nQ + w) * 512;
        size_t qOutOff = (size_t)(b * nQ + w) * 256;
        float q = qFull[qRawOff + d];
        gateOut[qOutOff + d] = qFull[qRawOff + 256 + d];
        float r = rms_scale(q);
        sh[d] = q * r * qNormW[d];
        __syncthreads();
        qOut[qOutOff + d] = rope_apply();
    } else if (w < nQ + nKv) {
        int kh = w - nQ;
        size_t kvRawOff = (size_t)(b * nKv + kh) * 256;
        float k = kRaw[kvRawOff + d];
        float r = rms_scale(k);
        sh[d] = k * r * kNormW[d];
        __syncthreads();
        kCache[((size_t)kh * maxSeq + pos) * 256 + d] = __float2half_rn(rope_apply());
    } else {
        int kh = w - nQ - nKv;
        size_t kvRawOff = (size_t)(b * nKv + kh) * 256;
        vCache[((size_t)kh * maxSeq + pos) * 256 + d] = __float2half_rn(vRaw[kvRawOff + d]);
    }
}

__global__ void q35_attn_decode_batch_dpos(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kCache,
    const __half* __restrict__ vCache,
    float* __restrict__ out,
    const int* __restrict__ dStartPos,
    int nHeads,
    int nKv,
    int maxSeq,
    float scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= nHeads) return;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int kvLen = (*dStartPos) + b + 1;
    int kvh = h / (nHeads / nKv);
    size_t qBase = (size_t)(b * nHeads + h) * 256;

    __shared__ float sq[256];
    __shared__ float s_sc[8];
    sq[t] = q[qBase + t];
    __syncthreads();

    size_t kb = (size_t)kvh * maxSeq * 256;
    float m = -3.4e38f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int p0 = 0; p0 < kvLen; p0 += 8) {
        int cnt = min(8, kvLen - p0);
        if (warp < cnt) {
            const __half* kp = kCache + kb + (size_t)(p0 + warp) * 256;
            float part = 0.0f;
            #pragma unroll
            for (int d = lane; d < 256; d += 32) {
                part = fmaf(sq[d], __half2float(kp[d]), part);
            }
            part = q35_warp_sum(part);
            if (lane == 0) s_sc[warp] = part * scale;
        }
        __syncthreads();

        float m_blk = m;
        for (int u = 0; u < cnt; u++) m_blk = fmaxf(m_blk, s_sc[u]);
        float alpha = (l > 0.0f) ? expf(m - m_blk) : 0.0f;
        acc *= alpha;
        l *= alpha;
        for (int u = 0; u < cnt; u++) {
            float w_u = expf(s_sc[u] - m_blk);
            l += w_u;
            acc = fmaf(w_u, __half2float(vCache[kb + (size_t)(p0 + u) * 256 + t]), acc);
        }
        m = m_blk;
        __syncthreads();
    }

    float g = gate[qBase + t];
    out[qBase + t] = (l > 0.0f ? (acc / l) : 0.0f) * (1.0f / (1.0f + expf(-g)));
}

__global__ void q35_attn_prep_batch_q8_dpos(
    const float* __restrict__ qFull,
    const float* __restrict__ kRaw,
    const float* __restrict__ vRaw,
    const float* __restrict__ qNormW,
    const float* __restrict__ kNormW,
    float* __restrict__ qOut,
    float* __restrict__ gateOut,
    int8_t* __restrict__ kCache,
    __half* __restrict__ kScale,
    int8_t* __restrict__ vCache,
    __half* __restrict__ vScale,
    const int* __restrict__ dStartPos,
    int nQ,
    int nKv,
    int maxSeq,
    int ropeDim,
    float eps,
    float freqBase
) {
    int w = blockIdx.x;
    int b = blockIdx.y;
    int pos = (*dStartPos) + b;
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;
    __shared__ float sh[256];
    __shared__ float s_w[8];

    auto rms_scale = [&](float v) -> float {
        float ws = q35_warp_sum(v * v);
        if (lane == 0) s_w[warp] = ws;
        __syncthreads();
        float tot = (d < 8) ? s_w[d] : 0.0f;
        if (d < 32) tot = q35_warp_sum(tot);
        __shared__ float s_r;
        if (d == 0) s_r = rsqrtf(tot * (1.0f / 256.0f) + eps);
        __syncthreads();
        return s_r;
    };

    auto rope_apply = [&]() -> float {
        int half_d = ropeDim >> 1;
        if (d >= ropeDim) return sh[d];
        int i = (d < half_d) ? d : (d - half_d);
        float freq = 1.0f / powf(freqBase, (float)(2 * i) / (float)ropeDim);
        float theta = (float)pos * freq;
        float s, c;
        __sincosf(theta, &s, &c);
        float a = sh[i], b_val = sh[i + half_d];
        return (d < half_d) ? (a * c - b_val * s) : (a * s + b_val * c);
    };

    if (w < nQ) {
        size_t qRawOff = (size_t)(b * nQ + w) * 512;
        size_t qOutOff = (size_t)(b * nQ + w) * 256;
        float q = qFull[qRawOff + d];
        gateOut[qOutOff + d] = qFull[qRawOff + 256 + d];
        float r = rms_scale(q);
        sh[d] = q * r * qNormW[d];
        __syncthreads();
        qOut[qOutOff + d] = rope_apply();
    } else if (w < nQ + nKv) {
        int kh = w - nQ;
        size_t kvRawOff = (size_t)(b * nKv + kh) * 256;
        float k = kRaw[kvRawOff + d];
        float r = rms_scale(k);
        sh[d] = k * r * kNormW[d];
        __syncthreads();
        float val = rope_apply();
        float maxAbs = q35_warp_max(fabsf(val));
        float dSc = maxAbs / 127.0f;
        float invSc = (dSc > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        int qv = max(-127, min(127, __float2int_rn(val * invSc)));
        size_t headPos = (size_t)kh * maxSeq + pos;
        kCache[headPos * 256 + d] = (int8_t)qv;
        if (lane == 0) kScale[headPos * 8 + warp] = __float2half_rn(dSc);
    } else {
        int kh = w - nQ - nKv;
        size_t kvRawOff = (size_t)(b * nKv + kh) * 256;
        float val = vRaw[kvRawOff + d];
        float maxAbs = q35_warp_max(fabsf(val));
        float dSc = maxAbs / 127.0f;
        float invSc = (dSc > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        int qv = max(-127, min(127, __float2int_rn(val * invSc)));
        size_t headPos = (size_t)kh * maxSeq + pos;
        vCache[headPos * 256 + d] = (int8_t)qv;
        if (lane == 0) vScale[headPos * 8 + warp] = __float2half_rn(dSc);
    }
}

__global__ void q35_attn_decode_batch_q8_dpos(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int8_t* __restrict__ kCache,
    const __half* __restrict__ kScale,
    const int8_t* __restrict__ vCache,
    const __half* __restrict__ vScale,
    float* __restrict__ out,
    const int* __restrict__ dStartPos,
    int nHeads,
    int nKv,
    int maxSeq,
    float scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= nHeads) return;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int kvLen = (*dStartPos) + b + 1;
    int kvh = h / (nHeads / nKv);
    size_t qBase = (size_t)(b * nHeads + h) * 256;

    __shared__ float sq[256];
    __shared__ float s_sc[8];
    sq[t] = q[qBase + t];
    __syncthreads();

    size_t kbHead = (size_t)kvh * maxSeq;
    float m = -3.4e38f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int p0 = 0; p0 < kvLen; p0 += 8) {
        int cnt = min(8, kvLen - p0);
        if (warp < cnt) {
            size_t hp = kbHead + p0 + warp;
            const int8_t* kp = kCache + hp * 256;
            const __half* ks = kScale + hp * 8;
            float part = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                part = fmaf(sq[g * 32 + lane], (float)kp[g * 32 + lane] * __half2float(ks[g]), part);
            }
            part = q35_warp_sum(part);
            if (lane == 0) s_sc[warp] = part * scale;
        }
        __syncthreads();

        float m_blk = m;
        for (int u = 0; u < cnt; u++) m_blk = fmaxf(m_blk, s_sc[u]);
        float alpha = (l > 0.0f) ? expf(m - m_blk) : 0.0f;
        acc *= alpha;
        l *= alpha;
        int grp = t >> 5;
        for (int u = 0; u < cnt; u++) {
            float w_u = expf(s_sc[u] - m_blk);
            l += w_u;
            size_t hp = kbHead + p0 + u;
            float vv = (float)vCache[hp * 256 + t] * __half2float(vScale[hp * 8 + grp]);
            acc = fmaf(w_u, vv, acc);
        }
        m = m_blk;
        __syncthreads();
    }

    float g = gate[qBase + t];
    out[qBase + t] = (l > 0.0f ? (acc / l) : 0.0f) * (1.0f / (1.0f + expf(-g)));
}

} // extern "C"
