#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct RmsNormParams { uint rows; uint dim; float eps; };

kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]],
    uint numSimds [[simdgroups_per_threadgroup]])
{
    if (row >= p.rows || p.dim == 0u) return;
    threadgroup float shared[32];
    ulong baseIdx = ulong(row) * p.dim;
    device const float* xRow = x + baseIdx;
    device float* yRow = y + baseIdx;

    bool fastVec4 = ((p.dim & 3u) == 0u) && (p.dim <= tgSize * 32u);
    float4 xReg[8];
    uint regCount = 0u;
    float ss = 0.0f;

    if (fastVec4) {
        uint d4 = p.dim >> 2;
        device const float4* x4 = (device const float4*)xRow;
        float4 ss4 = float4(0.0f);
        for (uint i = tid; i < d4; i += tgSize) {
            float4 v = x4[i];
            xReg[regCount++] = v;
            ss4 = fma(v, v, ss4);
        }
        ss = (ss4.x + ss4.y) + (ss4.z + ss4.w);
    } else {
        for (uint c = tid; c < p.dim; c += tgSize) {
            float v = xRow[c];
            ss = fma(v, v, ss);
        }
    }

    float sg = simd_sum(ss);
    if (lane == 0u) shared[simdId] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdId == 0u) {
        float b = (lane < numSimds) ? shared[lane] : 0.0f;
        float total = simd_sum(b);
        if (lane == 0u) shared[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = shared[0];

    if (fastVec4) {
        uint d4 = p.dim >> 2;
        device const float4* w4 = (device const float4*)weight;
        device float4* y4 = (device float4*)yRow;
        uint k = 0u;
        for (uint i = tid; i < d4; i += tgSize) {
            y4[i] = (xReg[k++] * invRms) * w4[i];
        }
    } else {
        for (uint c = tid; c < p.dim; c += tgSize) {
            yRow[c] = (xRow[c] * invRms) * weight[c];
        }
    }
}