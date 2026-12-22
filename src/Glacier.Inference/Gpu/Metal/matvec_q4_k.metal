#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct MatvecParams { uint rows; uint cols; };
struct LinearMatvecParams { uint rows; uint cols; uint flags; float scale; };

inline void decode_scale_min_pair_k4(uint g, uint s0, uint s1, uint s2, thread uint& scA, thread uint& mA, thread uint& scB, thread uint& mB) {
    uint sh = (g & 1u) << 4;
    uint t0 = s0 >> sh;
    uint t1 = s1 >> sh;
    if (g < 2u) {
        scA = t0 & 63u;
        scB = (t0 >> 8) & 63u;
        mA  = t1 & 63u;
        mB  = (t1 >> 8) & 63u;
    } else {
        uint t2 = s2 >> sh;
        scA = (t2 & 0x0Fu) | ((t0 >> 2) & 0x30u);
        scB = ((t2 >> 8) & 0x0Fu) | ((t0 >> 10) & 0x30u);
        mA  = ((t2 >> 4) & 0x0Fu) | ((t1 >> 2) & 0x30u);
        mB  = ((t2 >> 12) & 0x0Fu) | ((t1 >> 10) & 0x30u);
    }
}

inline void write_linear_out(device float* y, device const float* bias, uint r, float sum, constant LinearMatvecParams& p) {
    float val = sum * p.scale;
    if ((p.flags & 1u) != 0u) val += bias[r];
    if ((p.flags & 2u) != 0u) y[r] += val;
    else y[r] = val;
}

inline float q4_k_block_dot(device const uchar* blk, uint g, uint lane, float4 xLo, float4 xHi, float sumXLo, float sumXHi) {
    uint4 hdr = *(device const uint4*)(blk);
    half2 dm = as_type<half2>(hdr.x);
    float d = float(dm.x);
    float dmin = float(dm.y);
    uint scA, mA, scB, mB;
    decode_scale_min_pair_k4(g, hdr.y, hdr.z, hdr.w, scA, mA, scB, mB);
    uint q = ((device const uint*)(blk + 16u))[lane];
    float4 qLo = float4(float(q & 0x0Fu), float((q >> 8) & 0x0Fu), float((q >> 16) & 0x0Fu), float((q >> 24) & 0x0Fu));
    float4 qHi = float4(float((q >> 4) & 0x0Fu), float((q >> 12) & 0x0Fu), float((q >> 20) & 0x0Fu), float((q >> 28) & 0x0Fu));
    float res = fma(d * float(scA), dot(qLo, xLo), -dmin * float(mA) * sumXLo);
    return fma(d * float(scB), dot(qHi, xHi), fma(-dmin * float(mB), sumXHi, res));
}

kernel void dequant_matvec_q4_k_f32(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simdId [[simdgroup_index_in_threadgroup]],
    uint numSimds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * numSimds + simdId) * 2u;
    if (row0 >= p.rows) return;
    uint row1 = row0 + 1u;
    bool hasRow1 = (row1 < p.rows);

    uint nb = p.cols / 256u;
    ulong rowBytes = ulong(nb) * 144ul;
    device const uchar* wRow0 = W + ulong(row0) * rowBytes;
    device const uchar* wRow1 = hasRow1 ? (wRow0 + rowBytes) : wRow0;

    uint g = lane >> 3;
    uint sub = (lane & 7u) << 2;
    uint xOff = (g << 6) + sub;

    float acc0a = 0.0f, acc0b = 0.0f;
    float acc1a = 0.0f, acc1b = 0.0f;
    uint b = 0u;
    for (; b + 1u < nb; b += 2u) {
        device const float* xBase0 = x + b * 256u + xOff;
        device const float* xBase1 = xBase0 + 256u;
        float4 xLo0 = *(device const float4*)(xBase0);
        float4 xHi0 = *(device const float4*)(xBase0 + 32u);
        float4 xLo1 = *(device const float4*)(xBase1);
        float4 xHi1 = *(device const float4*)(xBase1 + 32u);
        float sLo0 = (xLo0.x + xLo0.y) + (xLo0.z + xLo0.w);
        float sHi0 = (xHi0.x + xHi0.y) + (xHi0.z + xHi0.w);
        float sLo1 = (xLo1.x + xLo1.y) + (xLo1.z + xLo1.w);
        float sHi1 = (xHi1.x + xHi1.y) + (xHi1.z + xHi1.w);

        ulong off0 = ulong(b) * 144ul;
        ulong off1 = off0 + 144ul;
        acc0a += q4_k_block_dot(wRow0 + off0, g, lane, xLo0, xHi0, sLo0, sHi0);
        acc0b += q4_k_block_dot(wRow0 + off1, g, lane, xLo1, xHi1, sLo1, sHi1);
        if (hasRow1) {
            acc1a += q4_k_block_dot(wRow1 + off0, g, lane, xLo0, xHi0, sLo0, sHi0);
            acc1b += q4_k_block_dot(wRow1 + off1, g, lane, xLo1, xHi1, sLo1, sHi1);
        }
    }
    for (; b < nb; ++b) {
        device const float* xBase = x + b * 256u + xOff;
        float4 xLo = *(device const float4*)(xBase);
        float4 xHi = *(device const float4*)(xBase + 32u);
        float sumXLo = (xLo.x + xLo.y) + (xLo.z + xLo.w);
        float sumXHi = (xHi.x + xHi.y) + (xHi.z + xHi.w);
        ulong bOff = ulong(b) * 144ul;
        acc0a += q4_k_block_dot(wRow0 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
        if (hasRow1) acc1a += q4_k_block_dot(wRow1 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
    }

    float sum0 = simd_sum(acc0a + acc0b);
    float sum1 = simd_sum(acc1a + acc1b);
    if (lane == 0u) {
        y[row0] = sum0;
        if (hasRow1) y[row1] = sum1;
    }
}

kernel void linear_matvec_q4_k(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant LinearMatvecParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simdId [[simdgroup_index_in_threadgroup]],
    uint numSimds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * numSimds + simdId) * 4u;
    if (row0 >= p.rows) return;
    bool has1 = (row0 + 1u < p.rows);
    bool has2 = (row0 + 2u < p.rows);
    bool has3 = (row0 + 3u < p.rows);

    uint nb = p.cols / 256u;
    ulong rowBytes = ulong(nb) * 144ul;
    device const uchar* wRow0 = W + ulong(row0) * rowBytes;
    device const uchar* wRow1 = has1 ? (wRow0 + rowBytes) : wRow0;
    device const uchar* wRow2 = has2 ? (wRow0 + 2ul * rowBytes) : wRow0;
    device const uchar* wRow3 = has3 ? (wRow0 + 3ul * rowBytes) : wRow0;

    uint g = lane >> 3;
    uint sub = (lane & 7u) << 2;
    uint xOff = (g << 6) + sub;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const float* xBase = x + b * 256u + xOff;
        float4 xLo = *(device const float4*)(xBase);
        float4 xHi = *(device const float4*)(xBase + 32u);
        float sumXLo = (xLo.x + xLo.y) + (xLo.z + xLo.w);
        float sumXHi = (xHi.x + xHi.y) + (xHi.z + xHi.w);

        ulong bOff = ulong(b) * 144ul;
        acc0 += q4_k_block_dot(wRow0 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
        if (has1) acc1 += q4_k_block_dot(wRow1 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
        if (has2) acc2 += q4_k_block_dot(wRow2 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
        if (has3) acc3 += q4_k_block_dot(wRow3 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
    }

    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    float sum2 = simd_sum(acc2);
    float sum3 = simd_sum(acc3);
    if (lane == 0u) {
        write_linear_out(y, bias, row0, sum0, p);
        if (has1) write_linear_out(y, bias, row0 + 1u, sum1, p);
        if (has2) write_linear_out(y, bias, row0 + 2u, sum2, p);
        if (has3) write_linear_out(y, bias, row0 + 3u, sum3, p);
    }
}