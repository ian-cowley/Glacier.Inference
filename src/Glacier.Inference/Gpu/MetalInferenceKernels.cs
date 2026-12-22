// <copyright file="MetalInferenceKernels.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.InteropServices;

/// <summary>
/// Runtime-compiled Apple Silicon Metal 3/4 MSL LLM inference kernel suite running on zero-copy UMA buffers.
/// Covers RMSNorm, RoPE (split-half NeoX &amp; interleaved), SwiGLU, KV-cache update, GQA decode attention,
/// FP16/BF16/Q8_0/Q4_K dequant-matvec, and tiled <c>simdgroup_matrix&lt;half, 8, 8&gt;</c> prefill GEMM.
/// </summary>
public sealed unsafe class MetalInferenceKernels : IDisposable
{
    public const string MslSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        struct RmsNormParams { uint rows; uint dim; float eps; };
        struct RopeParams { uint nHeads; uint headDim; uint rotaryDim; uint pos; float theta; uint neox; };
        struct KvUpdateParams { uint nHeadsKv; uint headDim; uint maxSeq; uint pos; };
        struct GqaAttnParams { uint nHeadsQ; uint nHeadsKv; uint headDim; uint maxSeq; uint seqLen; float scale; };
        struct MatvecParams { uint rows; uint cols; };
        struct GemmParams { uint M; uint N; uint K; };

        inline float bf16_to_f32(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        inline void get_scale_min_k4(uint idx, device const uchar* sc, thread uchar& d, thread uchar& m) {
            if (idx < 4u) {
                d = sc[idx] & 63u;
                m = sc[idx + 4u] & 63u;
            } else {
                d = (sc[idx + 4u] & 0x0Fu) | ((sc[idx - 4u] >> 6) << 4);
                m = (sc[idx + 4u] >> 4)    | ((sc[idx]      >> 6) << 4);
            }
        }

        // 1. RMSNorm: 1 threadgroup per row, simd_sum reduction across 32-lane simdgroups.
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
            uint baseIdx = row * p.dim;

            float ss = 0.0f;
            for (uint c = tid; c < p.dim; c += tgSize) {
                float v = x[baseIdx + c];
                ss = fma(v, v, ss);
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

            for (uint c = tid; c < p.dim; c += tgSize) {
                y[baseIdx + c] = x[baseIdx + c] * invRms * weight[c];
            }
        }

        // 2. RoPE: in-place or out-of-place rotation for Q/K heads (neox=1 split-half, neox=0 interleaved).
        kernel void rope_f32(
            device const float* x [[buffer(0)]],
            device float* y [[buffer(1)]],
            constant RopeParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            uint halfRot = p.rotaryDim >> 1;
            uint totalPairs = p.nHeads * halfRot;
            uint total = p.nHeads * p.headDim;

            if (gid < totalPairs) {
                uint h = gid / halfRot;
                uint i = gid % halfRot;
                float freq = pow(p.theta, -float(2u * i) / float(p.rotaryDim));
                float angle = float(p.pos) * freq;
                float cs = cos(angle);
                float sn = sin(angle);
                uint baseIdx = h * p.headDim;
                if (p.neox != 0u) {
                    float v0 = x[baseIdx + i];
                    float v1 = x[baseIdx + i + halfRot];
                    y[baseIdx + i] = v0 * cs - v1 * sn;
                    y[baseIdx + i + halfRot] = v0 * sn + v1 * cs;
                } else {
                    uint idx0 = baseIdx + 2u * i;
                    float v0 = x[idx0];
                    float v1 = x[idx0 + 1u];
                    y[idx0] = v0 * cs - v1 * sn;
                    y[idx0 + 1u] = v0 * sn + v1 * cs;
                }
            } else if (gid >= p.nHeads * halfRot && gid < total) {
                // Copy pass-through non-rotary dimensions when rotaryDim < headDim
                uint nonRot = p.headDim - p.rotaryDim;
                if (nonRot > 0u) {
                    uint rem = gid - totalPairs;
                    if (rem < p.nHeads * nonRot) {
                        uint h = rem / nonRot;
                        uint d = p.rotaryDim + (rem % nonRot);
                        uint idx = h * p.headDim + d;
                        y[idx] = x[idx];
                    }
                }
            }
        }

        // 3. Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
        kernel void swiglu_f32(
            device const float* gate [[buffer(0)]],
            device const float* up [[buffer(1)]],
            device float* dst [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < count) {
                float g = gate[gid];
                dst[gid] = (g / (1.0f + exp(-g))) * up[gid];
            }
        }

        // 4. KV-cache single-token append (layout: [nHeadsKv, maxSeq, headDim])
        kernel void kv_cache_update_f32(
            device const float* kCur [[buffer(0)]],
            device const float* vCur [[buffer(1)]],
            device float* kCache [[buffer(2)]],
            device float* vCache [[buffer(3)]],
            constant KvUpdateParams& p [[buffer(4)]],
            uint gid [[thread_position_in_grid]])
        {
            uint total = p.nHeadsKv * p.headDim;
            if (gid >= total || p.pos >= p.maxSeq) return;
            uint hKv = gid / p.headDim;
            uint d = gid % p.headDim;
            ulong cacheIdx = (ulong(hKv) * p.maxSeq + p.pos) * p.headDim + d;
            kCache[cacheIdx] = kCur[gid];
            vCache[cacheIdx] = vCur[gid];
        }

        // 5. GQA decode attention (Flash-Decoding split-KV):
        //    8 simdgroups (256 threads) per Q head, online softmax with fast branch,
        //    threadgroup memory = (8 + 8 + 8 * 256) * 4 = 8,256 B (< 32 KiB).
        kernel void gqa_decode_attention_f32(
            device const float* q [[buffer(0)]],
            device const float* kCache [[buffer(1)]],
            device const float* vCache [[buffer(2)]],
            device float* out [[buffer(3)]],
            constant GqaAttnParams& p [[buffer(4)]],
            uint h [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float s_m[8];
            threadgroup float s_l[8];
            threadgroup float s_o[8u * 256u];

            if (h >= p.nHeadsQ || p.nHeadsKv == 0u || p.nHeadsQ < p.nHeadsKv || p.headDim == 0u || p.headDim > 256u) return;
            uint headsPerKv = p.nHeadsQ / p.nHeadsKv;
            uint hKv = h / headsPerKv;

            device const float* qPtr = q + ulong(h) * p.headDim;
            device const float* kBase = kCache + ulong(hKv) * p.maxSeq * p.headDim;
            device const float* vBase = vCache + ulong(hKv) * p.maxSeq * p.headDim;
            device float* oPtr = out + ulong(h) * p.headDim;

            if (p.seqLen == 0u) {
                for (uint d = tid; d < p.headDim; d += 256u) oPtr[d] = 0.0f;
                return;
            }

            float mPrev = -INFINITY;
            float lPrev = 0.0f;

            if ((p.headDim & 3u) == 0u) {
                uint d4 = p.headDim >> 2;
                device const float4* q4 = (device const float4*)qPtr;
                uint c0 = lane;
                uint c1 = lane + 32u;
                float4 qReg0 = (c0 < d4) ? q4[c0] : float4(0.0f);
                float4 qReg1 = (c1 < d4) ? q4[c1] : float4(0.0f);
                float4 oReg0 = float4(0.0f);
                float4 oReg1 = float4(0.0f);

                for (uint t = simdId; t < p.seqLen; t += 8u) {
                    ulong tokOff = ulong(t) * d4;
                    device const float4* k4 = (device const float4*)kBase + tokOff;
                    device const float4* v4 = (device const float4*)vBase + tokOff;
                    float4 partial4 = float4(0.0f);
                    if (c0 < d4) partial4 = fma(qReg0, k4[c0], partial4);
                    if (c1 < d4) partial4 = fma(qReg1, k4[c1], partial4);
                    float partial = (partial4.x + partial4.y) + (partial4.z + partial4.w);
                    float score = simd_sum(partial) * p.scale;

                    if (score > mPrev) {
                        bool prevNegInf = (!isfinite(mPrev) && mPrev < 0.0f);
                        bool newNegInf = (!isfinite(score) && score < 0.0f);
                        float alpha = (prevNegInf || newNegInf) ? 0.0f : exp(mPrev - score);
                        lPrev = lPrev * alpha + (newNegInf ? 0.0f : 1.0f);
                        mPrev = score;
                        if (c0 < d4) oReg0 = oReg0 * alpha + (newNegInf ? float4(0.0f) : v4[c0]);
                        if (c1 < d4) oReg1 = oReg1 * alpha + (newNegInf ? float4(0.0f) : v4[c1]);
                    } else if (isfinite(score) && isfinite(mPrev)) {
                        float w = exp(score - mPrev);
                        lPrev += w;
                        if (c0 < d4) oReg0 = fma(w, v4[c0], oReg0);
                        if (c1 < d4) oReg1 = fma(w, v4[c1], oReg1);
                    }
                }

                threadgroup float4* so4 = (threadgroup float4*)(&s_o[simdId * 256u]);
                if (c0 < d4) so4[c0] = oReg0;
                if (c1 < d4) so4[c1] = oReg1;
            } else {
                uint rEnd = (p.headDim + 31u) >> 5;
                float qReg[8];
                float oReg[8];
                for (uint r = 0; r < rEnd; ++r) {
                    uint d = lane + r * 32u;
                    qReg[r] = (d < p.headDim) ? qPtr[d] : 0.0f;
                    oReg[r] = 0.0f;
                }

                for (uint t = simdId; t < p.seqLen; t += 8u) {
                    device const float* kPtr = kBase + ulong(t) * p.headDim;
                    float partial = 0.0f;
                    for (uint r = 0; r < rEnd; ++r) {
                        uint d = lane + r * 32u;
                        if (d < p.headDim) partial = fma(qReg[r], kPtr[d], partial);
                    }
                    float score = simd_sum(partial) * p.scale;

                    device const float* vPtr = vBase + ulong(t) * p.headDim;
                    if (score > mPrev) {
                        bool prevNegInf = (!isfinite(mPrev) && mPrev < 0.0f);
                        bool newNegInf = (!isfinite(score) && score < 0.0f);
                        float alpha = (prevNegInf || newNegInf) ? 0.0f : exp(mPrev - score);
                        float w = newNegInf ? 0.0f : 1.0f;
                        lPrev = lPrev * alpha + w;
                        mPrev = score;
                        for (uint r = 0; r < rEnd; ++r) {
                            uint d = lane + r * 32u;
                            if (d < p.headDim) oReg[r] = fma(w, vPtr[d], oReg[r] * alpha);
                        }
                    } else if (isfinite(score) && isfinite(mPrev)) {
                        float w = exp(score - mPrev);
                        lPrev += w;
                        for (uint r = 0; r < rEnd; ++r) {
                            uint d = lane + r * 32u;
                            if (d < p.headDim) oReg[r] = fma(w, vPtr[d], oReg[r]);
                        }
                    }
                }

                threadgroup float* so = &s_o[simdId * 256u];
                for (uint r = 0; r < rEnd; ++r) {
                    uint d = lane + r * 32u;
                    if (d < p.headDim) so[d] = oReg[r];
                }
            }

            if (lane == 0u) {
                s_m[simdId] = mPrev;
                s_l[simdId] = lPrev;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float mGlobal = -INFINITY;
            for (uint s = 0; s < 8u; ++s) {
                if (s_l[s] > 0.0f) mGlobal = fmax(mGlobal, s_m[s]);
            }
            bool gValid = isfinite(mGlobal);
            float alphaS[8];
            float lGlobal = 0.0f;
            for (uint s = 0; s < 8u; ++s) {
                float a = (gValid && s_l[s] > 0.0f) ? exp(s_m[s] - mGlobal) : 0.0f;
                alphaS[s] = a;
                lGlobal += s_l[s] * a;
            }
            float invL = (lGlobal > 0.0f) ? (1.0f / lGlobal) : 0.0f;

            for (uint d = tid; d < p.headDim; d += 256u) {
                float acc = 0.0f;
                for (uint s = 0; s < 8u; ++s) {
                    acc = fma(alphaS[s], s_o[s * 256u + d], acc);
                }
                oPtr[d] = acc * invL;
            }
        }

        // 6. FP16 weight matvec: 2 output rows per simdgroup (32 lanes), float4/half4 loads reusing x.
        kernel void dequant_matvec_fp16_f32(
            device const half* W [[buffer(0)]],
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

            device const half* wRow0 = W + ulong(row0) * p.cols;
            device const half* wRow1 = hasRow1 ? (wRow0 + p.cols) : wRow0;

            float acc0 = 0.0f;
            float acc1 = 0.0f;

            if ((p.cols & 3u) == 0u) {
                uint c4Count = p.cols >> 2;
                device const float4* x4 = (device const float4*)x;
                device const half4* w4_0 = (device const half4*)wRow0;
                device const half4* w4_1 = (device const half4*)wRow1;
                float4 a0 = float4(0.0f);
                float4 a1 = float4(0.0f);
                for (uint c4 = lane; c4 < c4Count; c4 += 32u) {
                    float4 xv = x4[c4];
                    a0 = fma(float4(w4_0[c4]), xv, a0);
                    if (hasRow1) a1 = fma(float4(w4_1[c4]), xv, a1);
                }
                acc0 = (a0.x + a0.y) + (a0.z + a0.w);
                acc1 = (a1.x + a1.y) + (a1.z + a1.w);
            } else {
                for (uint c = lane; c < p.cols; c += 32u) {
                    float xv = x[c];
                    acc0 = fma(float(wRow0[c]), xv, acc0);
                    if (hasRow1) acc1 = fma(float(wRow1[c]), xv, acc1);
                }
            }

            float sum0 = simd_sum(acc0);
            float sum1 = simd_sum(acc1);
            if (lane == 0u) {
                y[row0] = sum0;
                if (hasRow1) y[row1] = sum1;
            }
        }

        // 7. BF16 weight matvec: 2 output rows per simdgroup, float4/ushort4 loads reusing x.
        kernel void dequant_matvec_bf16_f32(
            device const ushort* W [[buffer(0)]],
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

            device const ushort* wRow0 = W + ulong(row0) * p.cols;
            device const ushort* wRow1 = hasRow1 ? (wRow0 + p.cols) : wRow0;

            float acc0 = 0.0f;
            float acc1 = 0.0f;

            if ((p.cols & 3u) == 0u) {
                uint c4Count = p.cols >> 2;
                device const float4* x4 = (device const float4*)x;
                device const ushort4* w4_0 = (device const ushort4*)wRow0;
                device const ushort4* w4_1 = (device const ushort4*)wRow1;
                float4 a0 = float4(0.0f);
                float4 a1 = float4(0.0f);
                for (uint c4 = lane; c4 < c4Count; c4 += 32u) {
                    float4 xv = x4[c4];
                    ushort4 v0 = w4_0[c4];
                    a0 = fma(float4(bf16_to_f32(v0.x), bf16_to_f32(v0.y), bf16_to_f32(v0.z), bf16_to_f32(v0.w)), xv, a0);
                    if (hasRow1) {
                        ushort4 v1 = w4_1[c4];
                        a1 = fma(float4(bf16_to_f32(v1.x), bf16_to_f32(v1.y), bf16_to_f32(v1.z), bf16_to_f32(v1.w)), xv, a1);
                    }
                }
                acc0 = (a0.x + a0.y) + (a0.z + a0.w);
                acc1 = (a1.x + a1.y) + (a1.z + a1.w);
            } else {
                for (uint c = lane; c < p.cols; c += 32u) {
                    float xv = x[c];
                    acc0 = fma(bf16_to_f32(wRow0[c]), xv, acc0);
                    if (hasRow1) acc1 = fma(bf16_to_f32(wRow1[c]), xv, acc1);
                }
            }

            float sum0 = simd_sum(acc0);
            float sum1 = simd_sum(acc1);
            if (lane == 0u) {
                y[row0] = sum0;
                if (hasRow1) y[row1] = sum1;
            }
        }

        // 8. GGML Q8_0 matvec: 2 rows per simdgroup, 8 lanes/block => 4 blocks (128 elems) per step, float4 x reuse.
        kernel void dequant_matvec_q8_0_f32(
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

            uint nb = p.cols / 32u;
            ulong rowBytes = ulong(nb) * 34ul;
            device const uchar* wRow0 = W + ulong(row0) * rowBytes;
            device const uchar* wRow1 = hasRow1 ? (wRow0 + rowBytes) : wRow0;

            uint blkStep = lane >> 3;        // 0..3
            uint sub = (lane & 7u) * 4u;     // 0, 4, ..., 28

            float acc0 = 0.0f;
            float acc1 = 0.0f;

            for (uint b = blkStep; b < nb; b += 4u) {
                float4 xv = *(device const float4*)(x + b * 32u + sub);

                device const uchar* blk0 = wRow0 + ulong(b) * 34ul;
                ushort dBits0 = ushort(blk0[0]) | (ushort(blk0[1]) << 8);
                float d0 = float(as_type<half>(dBits0));
                device const uchar* q0 = blk0 + 2u + sub;
                float s0 = fma(float(as_type<char>(q0[0])), xv.x,
                           fma(float(as_type<char>(q0[1])), xv.y,
                           fma(float(as_type<char>(q0[2])), xv.z,
                               float(as_type<char>(q0[3])) * xv.w)));
                acc0 = fma(d0, s0, acc0);

                if (hasRow1) {
                    device const uchar* blk1 = wRow1 + ulong(b) * 34ul;
                    ushort dBits1 = ushort(blk1[0]) | (ushort(blk1[1]) << 8);
                    float d1 = float(as_type<half>(dBits1));
                    device const uchar* q1 = blk1 + 2u + sub;
                    float s1 = fma(float(as_type<char>(q1[0])), xv.x,
                               fma(float(as_type<char>(q1[1])), xv.y,
                               fma(float(as_type<char>(q1[2])), xv.z,
                                   float(as_type<char>(q1[3])) * xv.w)));
                    acc1 = fma(d1, s1, acc1);
                }
            }

            float sum0 = simd_sum(acc0);
            float sum1 = simd_sum(acc1);
            if (lane == 0u) {
                y[row0] = sum0;
                if (hasRow1) y[row1] = sum1;
            }
        }

        // 9. GGML Q4_K matvec: 2 output rows per simdgroup. Each lane reads one packed uint (4 bytes = 8 nibbles)
        //    covering 128 B of qs in a single coalesced transaction and reuses float4 x loads across both rows.
        //    Because 144 B/superblock is 16-byte aligned, d/dmin (ushort2 @ +0), scales (3x uint @ +4), and qs (uint[32] @ +16)
        //    are all naturally aligned when W is >= 16-byte aligned.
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

            uint g = lane >> 3;          // 0..3 (which 64-weight group)
            uint sub = (lane & 7u) << 2; // 0, 4, ..., 28
            uint xOff = (g << 6) + sub;

            float acc0 = 0.0f;
            float acc1 = 0.0f;

            for (uint b = 0; b < nb; ++b) {
                device const float* xBase = x + b * 256u + xOff;
                float4 xLo = *(device const float4*)(xBase);
                float4 xHi = *(device const float4*)(xBase + 32u);
                float sumXLo = (xLo.x + xLo.y) + (xLo.z + xLo.w);
                float sumXHi = (xHi.x + xHi.y) + (xHi.z + xHi.w);

                device const uchar* blk0 = wRow0 + ulong(b) * 144ul;
                ushort2 dm0 = *(device const ushort2*)(blk0);
                float d0 = float(as_type<half>(dm0.x));
                float dmin0 = float(as_type<half>(dm0.y));
                device const uint* sc0p = (device const uint*)(blk0 + 4u);
                uint sc0A, m0A, sc0B, m0B;
                decode_scale_min_pair_k4(g, sc0p[0], sc0p[1], sc0p[2], sc0A, m0A, sc0B, m0B);
                uint q0 = ((device const uint*)(blk0 + 16u))[lane];
                float4 q0Lo = float4(float(q0 & 0x0Fu), float((q0 >> 8) & 0x0Fu), float((q0 >> 16) & 0x0Fu), float((q0 >> 24) & 0x0Fu));
                float4 q0Hi = float4(float((q0 >> 4) & 0x0Fu), float((q0 >> 12) & 0x0Fu), float((q0 >> 20) & 0x0Fu), float((q0 >> 28) & 0x0Fu));
                float dot0Lo = dot(q0Lo, xLo);
                float dot0Hi = dot(q0Hi, xHi);
                acc0 = fma(d0 * float(sc0A), dot0Lo, fma(-dmin0 * float(m0A), sumXLo, acc0));
                acc0 = fma(d0 * float(sc0B), dot0Hi, fma(-dmin0 * float(m0B), sumXHi, acc0));

                if (hasRow1) {
                    device const uchar* blk1 = wRow1 + ulong(b) * 144ul;
                    ushort2 dm1 = *(device const ushort2*)(blk1);
                    float d1 = float(as_type<half>(dm1.x));
                    float dmin1 = float(as_type<half>(dm1.y));
                    device const uint* sc1p = (device const uint*)(blk1 + 4u);
                    uint sc1A, m1A, sc1B, m1B;
                    decode_scale_min_pair_k4(g, sc1p[0], sc1p[1], sc1p[2], sc1A, m1A, sc1B, m1B);
                    uint q1 = ((device const uint*)(blk1 + 16u))[lane];
                    float4 q1Lo = float4(float(q1 & 0x0Fu), float((q1 >> 8) & 0x0Fu), float((q1 >> 16) & 0x0Fu), float((q1 >> 24) & 0x0Fu));
                    float4 q1Hi = float4(float((q1 >> 4) & 0x0Fu), float((q1 >> 12) & 0x0Fu), float((q1 >> 20) & 0x0Fu), float((q1 >> 28) & 0x0Fu));
                    float dot1Lo = dot(q1Lo, xLo);
                    float dot1Hi = dot(q1Hi, xHi);
                    acc1 = fma(d1 * float(sc1A), dot1Lo, fma(-dmin1 * float(m1A), sumXLo, acc1));
                    acc1 = fma(d1 * float(sc1B), dot1Hi, fma(-dmin1 * float(m1B), sumXHi, acc1));
                }
            }

            float sum0 = simd_sum(acc0);
            float sum1 = simd_sum(acc1);
            if (lane == 0u) {
                y[row0] = sum0;
                if (hasRow1) y[row1] = sum1;
            }
        }

        // 10. Tiled 64x64 simdgroup_matrix<half, 8, 8> GEMM with FP32 accumulator (BK=32, 4 simdgroups = 128 threads).
        //     Threadgroup memory: (64*36 + 32*68)*2 + (4*64)*4 = 9,984 B (< 32 KiB).
        kernel void gemm_f16_simdgroup_f32(
            device const half* A [[buffer(0)]],
            device const half* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& p [[buffer(3)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            constexpr uint BM = 64u;
            constexpr uint BN = 64u;
            constexpr uint BK = 32u;
            constexpr uint SA_STRIDE = 36u;
            constexpr uint SB_STRIDE = 68u;
            threadgroup half As[BM * SA_STRIDE];
            threadgroup half Bs[BK * SB_STRIDE];
            threadgroup float Cs[4u * 64u];

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0; ti < 4u; ++ti)
                for (uint tj = 0; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;
            bool fullMN = (blockRow + BM <= p.M) && (blockCol + BN <= p.N);
            bool fastVec = fullMN && ((p.K & 3u) == 0u) && ((p.N & 3u) == 0u);

            for (uint kBase = 0; kBase < p.K; kBase += BK) {
                if (fastVec && kBase + BK <= p.K) {
                    for (uint i = 0; i < 4u; ++i) {
                        uint vIdx = tidLinear + i * 128u;
                        uint rA = vIdx >> 3;
                        uint cA = (vIdx & 7u) << 2;
                        half4 va = *(device const half4*)(A + ulong(blockRow + rA) * p.K + kBase + cA);
                        threadgroup half* da = As + rA * SA_STRIDE + cA;
                        da[0] = va.x; da[1] = va.y; da[2] = va.z; da[3] = va.w;

                        uint rB = vIdx >> 4;
                        uint cB = (vIdx & 15u) << 2;
                        half4 vb = *(device const half4*)(B + ulong(kBase + rB) * p.N + blockCol + cB);
                        threadgroup half* db = Bs + rB * SB_STRIDE + cB;
                        db[0] = vb.x; db[1] = vb.y; db[2] = vb.z; db[3] = vb.w;
                    }
                } else {
                    for (uint idx = tidLinear; idx < BM * BK; idx += 128u) {
                        uint r = idx >> 5;
                        uint c = idx & 31u;
                        uint gr = blockRow + r;
                        uint gc = kBase + c;
                        As[r * SA_STRIDE + c] = (gr < p.M && gc < p.K) ? A[ulong(gr) * p.K + gc] : half(0.0h);
                    }
                    for (uint idx = tidLinear; idx < BK * BN; idx += 128u) {
                        uint r = idx >> 6;
                        uint c = idx & 63u;
                        uint gr = kBase + r;
                        uint gc = blockCol + c;
                        Bs[r * SB_STRIDE + c] = (gr < p.K && gc < p.N) ? B[ulong(gr) * p.N + gc] : half(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> fragA[4];
                    simdgroup_matrix<half, 8, 8> fragB[4];
                    for (uint ti = 0; ti < 4u; ++ti)
                        simdgroup_load(fragA[ti], &As[(sgRow + ti * 8u) * SA_STRIDE + kk], SA_STRIDE);
                    for (uint tj = 0; tj < 4u; ++tj)
                        simdgroup_load(fragB[tj], &Bs[kk * SB_STRIDE + sgCol + tj * 8u], SB_STRIDE);
                    for (uint ti = 0; ti < 4u; ++ti)
                        for (uint tj = 0; tj < 4u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (fullMN) {
                for (uint ti = 0; ti < 4u; ++ti)
                    for (uint tj = 0; tj < 4u; ++tj)
                        simdgroup_store(acc[ti][tj], &C[ulong(blockRow + sgRow + ti * 8u) * p.N + blockCol + sgCol + tj * 8u], p.N);
            } else {
                threadgroup float* sgOut = &Cs[simdId * 64u];
                uint lane = tidLinear & 31u;
                for (uint ti = 0; ti < 4u; ++ti) {
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_store(acc[ti][tj], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        uint baseR = blockRow + sgRow + ti * 8u;
                        uint baseC = blockCol + sgCol + tj * 8u;
                        for (uint e = lane; e < 64u; e += 32u) {
                            uint gr = baseR + (e >> 3);
                            uint gc = baseC + (e & 7u);
                            if (gr < p.M && gc < p.N) {
                                C[ulong(gr) * p.N + gc] = sgOut[e];
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
        """;

    private readonly MetalContext _ctx;
    private readonly IntPtr _library;
    private readonly IntPtr _psoRmsNorm;
    private readonly IntPtr _psoRope;
    private readonly IntPtr _psoSwiglu;
    private readonly IntPtr _psoKvUpdate;
    private readonly IntPtr _psoGqaAttn;
    private readonly IntPtr _psoMatvecFp16;
    private readonly IntPtr _psoMatvecBf16;
    private readonly IntPtr _psoMatvecQ8_0;
    private readonly IntPtr _psoMatvecQ4K;
    private readonly IntPtr _psoGemmF16;
    private bool _disposed;

    public MetalInferenceKernels(MetalContext ctx)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _library = _ctx.CompileLibrary(MslSource);
        try
        {
            _psoRmsNorm = _ctx.CreatePipeline(_library, "rmsnorm_f32", out _, out _);
            _psoRope = _ctx.CreatePipeline(_library, "rope_f32", out _, out _);
            _psoSwiglu = _ctx.CreatePipeline(_library, "swiglu_f32", out _, out _);
            _psoKvUpdate = _ctx.CreatePipeline(_library, "kv_cache_update_f32", out _, out _);
            _psoGqaAttn = _ctx.CreatePipeline(_library, "gqa_decode_attention_f32", out _, out _);
            _psoMatvecFp16 = _ctx.CreatePipeline(_library, "dequant_matvec_fp16_f32", out _, out _);
            _psoMatvecBf16 = _ctx.CreatePipeline(_library, "dequant_matvec_bf16_f32", out _, out _);
            _psoMatvecQ8_0 = _ctx.CreatePipeline(_library, "dequant_matvec_q8_0_f32", out _, out _);
            _psoMatvecQ4K = _ctx.CreatePipeline(_library, "dequant_matvec_q4_k_f32", out _, out _);
            _psoGemmF16 = _ctx.CreatePipeline(_library, "gemm_f16_simdgroup_f32", out _, out _);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public void RmsNorm(IntPtr xPtr, IntPtr weightPtr, IntPtr yPtr, uint rows, uint dim, float eps = 1e-5f)
    {
        var p = new RmsNormParams(rows, dim, eps);
        Span<(IntPtr, nuint, nuint)> b = [Bind(xPtr, 0), Bind(weightPtr, 1), Bind(yPtr, 2)];
        _ctx.DispatchCompute(_psoRmsNorm, MetalSize.Create1D(rows), MetalSize.Create1D(128), b, AsBytes(ref p), 3);
    }

    public void Rope(IntPtr xPtr, IntPtr yPtr, uint nHeads, uint headDim, uint rotaryDim, uint pos, float theta = 10000f, bool neox = true)
    {
        if (rotaryDim > headDim)
            throw new ArgumentOutOfRangeException(nameof(rotaryDim), rotaryDim, $"rotaryDim ({rotaryDim}) must be <= headDim ({headDim}).");
        var p = new RopeParams(nHeads, headDim, rotaryDim, pos, theta, neox ? 1u : 0u);
        uint total = Math.Max(nHeads * (rotaryDim >> 1) + nHeads * (headDim - rotaryDim), nHeads * (rotaryDim >> 1));
        uint tg = 128;
        uint groups = (total + tg - 1) / tg;
        Span<(IntPtr, nuint, nuint)> b = [Bind(xPtr, 0), Bind(yPtr, 1)];
        _ctx.DispatchCompute(_psoRope, MetalSize.Create1D(Math.Max(1u, groups)), MetalSize.Create1D(tg), b, AsBytes(ref p), 2);
    }

    public void Swiglu(IntPtr gatePtr, IntPtr upPtr, IntPtr dstPtr, uint count)
    {
        uint tg = 128;
        uint groups = (count + tg - 1) / tg;
        Span<(IntPtr, nuint, nuint)> b = [Bind(gatePtr, 0), Bind(upPtr, 1), Bind(dstPtr, 2)];
        _ctx.DispatchCompute(_psoSwiglu, MetalSize.Create1D(Math.Max(1u, groups)), MetalSize.Create1D(tg), b, AsBytes(ref count), 3);
    }

    public void KvCacheUpdate(IntPtr kCurPtr, IntPtr vCurPtr, IntPtr kCachePtr, IntPtr vCachePtr, uint nHeadsKv, uint headDim, uint maxSeq, uint pos)
    {
        var p = new KvUpdateParams(nHeadsKv, headDim, maxSeq, pos);
        uint total = nHeadsKv * headDim;
        uint tg = 128;
        uint groups = (total + tg - 1) / tg;
        Span<(IntPtr, nuint, nuint)> b = [Bind(kCurPtr, 0), Bind(vCurPtr, 1), Bind(kCachePtr, 2), Bind(vCachePtr, 3)];
        _ctx.DispatchCompute(_psoKvUpdate, MetalSize.Create1D(Math.Max(1u, groups)), MetalSize.Create1D(tg), b, AsBytes(ref p), 4);
    }

    public void GqaDecodeAttention(IntPtr qPtr, IntPtr kCachePtr, IntPtr vCachePtr, IntPtr outPtr, uint nHeadsQ, uint nHeadsKv, uint headDim, uint maxSeq, uint seqLen, float scale)
    {
        var p = new GqaAttnParams(nHeadsQ, nHeadsKv, headDim, maxSeq, seqLen, scale);
        Span<(IntPtr, nuint, nuint)> b = [Bind(qPtr, 0), Bind(kCachePtr, 1), Bind(vCachePtr, 2), Bind(outPtr, 3)];
        _ctx.DispatchCompute(_psoGqaAttn, MetalSize.Create1D(nHeadsQ), MetalSize.Create1D(256), b, AsBytes(ref p), 4);
    }

    public void MatvecFp16(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => DispatchMatvec(_psoMatvecFp16, wPtr, xPtr, yPtr, rows, cols);

    public void MatvecBf16(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => DispatchMatvec(_psoMatvecBf16, wPtr, xPtr, yPtr, rows, cols);

    public void MatvecQ8_0(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => DispatchMatvec(_psoMatvecQ8_0, wPtr, xPtr, yPtr, rows, cols);

    public void MatvecQ4K(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => DispatchMatvec(_psoMatvecQ4K, wPtr, xPtr, yPtr, rows, cols);

    public void GemmFp16Simdgroup(IntPtr aPtr, IntPtr bPtr, IntPtr cPtr, uint m, uint n, uint k)
    {
        var p = new GemmParams(m, n, k);
        Span<(IntPtr, nuint, nuint)> b = [Bind(aPtr, 0), Bind(bPtr, 1), Bind(cPtr, 2)];
        _ctx.DispatchCompute(
            _psoGemmF16,
            MetalSize.Create2D((n + 63u) / 64u, (m + 63u) / 64u),
            MetalSize.Create1D(128),
            b,
            AsBytes(ref p),
            3);
    }

    private void DispatchMatvec(IntPtr pso, IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
    {
        var p = new MatvecParams(rows, cols);
        const uint simdsPerGroup = 4;
        const uint rowsPerSimd = 2;
        const uint rowsPerGroup = simdsPerGroup * rowsPerSimd;
        uint groups = (rows + rowsPerGroup - 1u) / rowsPerGroup;
        Span<(IntPtr, nuint, nuint)> b = [Bind(wPtr, 0), Bind(xPtr, 1), Bind(yPtr, 2)];
        _ctx.DispatchCompute(pso, MetalSize.Create1D(Math.Max(1u, groups)), MetalSize.Create1D(simdsPerGroup * 32u), b, AsBytes(ref p), 3);
    }

    private (IntPtr, nuint, nuint) Bind(IntPtr umaPtr, nuint index)
    {
        if (!_ctx.TryResolveBuffer(umaPtr, out IntPtr mtlBuf, out nuint off))
            throw new InvalidOperationException($"Pointer 0x{umaPtr:X} is not backed by a Metal shared buffer in this context.");
        return (mtlBuf, off, index);
    }

    private static ReadOnlySpan<byte> AsBytes<T>(ref T value) where T : unmanaged
        => MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref value, 1));

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        MetalDriver.ReleaseObject(_psoRmsNorm);
        MetalDriver.ReleaseObject(_psoRope);
        MetalDriver.ReleaseObject(_psoSwiglu);
        MetalDriver.ReleaseObject(_psoKvUpdate);
        MetalDriver.ReleaseObject(_psoGqaAttn);
        MetalDriver.ReleaseObject(_psoMatvecFp16);
        MetalDriver.ReleaseObject(_psoMatvecBf16);
        MetalDriver.ReleaseObject(_psoMatvecQ8_0);
        MetalDriver.ReleaseObject(_psoMatvecQ4K);
        MetalDriver.ReleaseObject(_psoGemmF16);
        MetalDriver.ReleaseObject(_library);
    }

    [StructLayout(LayoutKind.Sequential)] private readonly record struct RmsNormParams(uint Rows, uint Dim, float Eps);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct RopeParams(uint NHeads, uint HeadDim, uint RotaryDim, uint Pos, float Theta, uint Neox);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct KvUpdateParams(uint NHeadsKv, uint HeadDim, uint MaxSeq, uint Pos);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct GqaAttnParams(uint NHeadsQ, uint NHeadsKv, uint HeadDim, uint MaxSeq, uint SeqLen, float Scale);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct MatvecParams(uint Rows, uint Cols);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct GemmParams(uint M, uint N, uint K);
}
