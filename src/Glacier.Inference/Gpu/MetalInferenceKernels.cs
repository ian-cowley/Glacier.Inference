// <copyright file="MetalInferenceKernels.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;

/// <summary>
/// Runtime-compiled Apple Silicon Metal 3/4 MSL LLM inference kernel suite running on zero-copy UMA buffers.
/// Covers RMSNorm, RoPE (split-half NeoX &amp; interleaved), fused QK-Norm+RoPE+KV-store (FP16 &amp; FP32),
/// SwiGLU, fused Gate+Up+SwiGLU, causal GQA Flash-Decoding attention (single &amp; batched, FP16 &amp; FP32 KV),
/// F32/FP16/BF16/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K dequant-matvec &amp; <c>simdgroup_matrix&lt;float, 8, 8&gt;</c> prefill GEMM,
/// vector add/scale, and deterministic device argmax.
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

        // Extended dense LLM pipeline parameter blocks
        // flags: bit 0 = hasBias, bit 1 = accumulateResidual
        struct LinearMatvecParams { uint rows; uint cols; uint flags; float scale; };
        struct LinearGemmParams { uint M; uint rows; uint cols; uint flags; float scale; };
        // flags: bit 0 = hasQNorm, bit 1 = hasKNorm, bit 2 = neox
        struct GqaPrepParams {
            uint nHeadsQ;
            uint nHeadsKv;
            uint headDim;
            uint rotaryDim;
            uint maxSeq;
            uint startPos;
            uint batchSize;
            uint flags;
            float eps;
            float theta;
        };
        struct GqaBatchAttnParams {
            uint nHeadsQ;
            uint nHeadsKv;
            uint headDim;
            uint maxSeq;
            uint startPos;
            uint batchSize;
            uint window;
            float scale;
        };
        struct VecScaleParams { uint count; float scale; };
        struct GrammarBitmaskParams { uint vocabSize; uint baseOffset; };
        struct Tq3StoreParams { uint nHeadsKv; uint pos; uint maxSeq; uint seed; };
        struct Tq3StreamKParams { uint nHeadsQ; uint nHeadsKv; uint seqLen; uint maxSeq; uint numSplits; uint seed; float scale; };
        struct LeanMergeParams { uint nHeadsQ; uint nHeadsKv; uint numSplits; uint seed; uint applyInverseFwht; };

        inline float bf16_to_f32(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        inline float read_f16_le(device const uchar* p) {
            ushort bits = ushort(uint(p[0]) | (uint(p[1]) << 8));
            return float(as_type<half>(bits));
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

        // 1. RMSNorm is embedded as standalone Gpu/Metal/rmsnorm_f32.metal (metal.rmsnorm_f32.metal) for Pillar 17 hill-climbing.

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

            uint blkStep = lane >> 3;
            uint sub = (lane & 7u) * 4u;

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

        // 9. GGML Q4_K matvec (dequant_matvec_q4_k_f32) is embedded as standalone Gpu/Metal/matvec_q4_k.metal (metal.matvec_q4_k.metal).

        // 10. Tiled 64x64 simdgroup_matrix<half, 8, 8> GEMM with FP32 accumulator (BK=32, 4 simdgroups = 128 threads).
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

        // =====================================================================
        // 11. Extended Linear Matvec Suite (F32, FP16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K)
        //     with optional fused +bias and +scaled residual epilogue.
        // =====================================================================

        kernel void linear_matvec_f32(
            device const float* W [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant LinearMatvecParams& p [[buffer(4)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint numSimds [[simdgroups_per_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint row0 = (tgid * numSimds + simdId) * 2u;
            if (row0 >= p.rows) return;
            uint row1 = row0 + 1u;
            bool hasRow1 = (row1 < p.rows);

            device const float* wRow0 = W + ulong(row0) * p.cols;
            device const float* wRow1 = hasRow1 ? (wRow0 + p.cols) : wRow0;

            float acc0 = 0.0f, acc1 = 0.0f;
            if ((p.cols & 3u) == 0u) {
                uint c4Count = p.cols >> 2;
                device const float4* x4 = (device const float4*)x;
                device const float4* w4_0 = (device const float4*)wRow0;
                device const float4* w4_1 = (device const float4*)wRow1;
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
                for (uint c4 = lane; c4 < c4Count; c4 += 32u) {
                    float4 xv = x4[c4];
                    a0 = fma(w4_0[c4], xv, a0);
                    if (hasRow1) a1 = fma(w4_1[c4], xv, a1);
                }
                acc0 = (a0.x + a0.y) + (a0.z + a0.w);
                acc1 = (a1.x + a1.y) + (a1.z + a1.w);
            } else {
                for (uint c = lane; c < p.cols; c += 32u) {
                    float xv = x[c];
                    acc0 = fma(wRow0[c], xv, acc0);
                    if (hasRow1) acc1 = fma(wRow1[c], xv, acc1);
                }
            }
            float sum0 = simd_sum(acc0);
            float sum1 = simd_sum(acc1);
            if (lane == 0u) {
                write_linear_out(y, bias, row0, sum0, p);
                if (hasRow1) write_linear_out(y, bias, row1, sum1, p);
            }
        }

        kernel void linear_matvec_fp16(
            device const half* W [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant LinearMatvecParams& p [[buffer(4)]],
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

            float acc0 = 0.0f, acc1 = 0.0f;
            if ((p.cols & 3u) == 0u) {
                uint c4Count = p.cols >> 2;
                device const float4* x4 = (device const float4*)x;
                device const half4* w4_0 = (device const half4*)wRow0;
                device const half4* w4_1 = (device const half4*)wRow1;
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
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
                write_linear_out(y, bias, row0, sum0, p);
                if (hasRow1) write_linear_out(y, bias, row1, sum1, p);
            }
        }

        kernel void linear_matvec_bf16(
            device const ushort* W [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant LinearMatvecParams& p [[buffer(4)]],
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

            float acc0 = 0.0f, acc1 = 0.0f;
            if ((p.cols & 3u) == 0u) {
                uint c4Count = p.cols >> 2;
                device const float4* x4 = (device const float4*)x;
                device const ushort4* w4_0 = (device const ushort4*)wRow0;
                device const ushort4* w4_1 = (device const ushort4*)wRow1;
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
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
                write_linear_out(y, bias, row0, sum0, p);
                if (hasRow1) write_linear_out(y, bias, row1, sum1, p);
            }
        }

        kernel void linear_matvec_q8_0(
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
            uint row0 = (tgid * numSimds + simdId) * 2u;
            if (row0 >= p.rows) return;
            uint row1 = row0 + 1u;
            bool hasRow1 = (row1 < p.rows);

            uint nb = p.cols / 32u;
            ulong rowBytes = ulong(nb) * 34ul;
            device const uchar* wRow0 = W + ulong(row0) * rowBytes;
            device const uchar* wRow1 = hasRow1 ? (wRow0 + rowBytes) : wRow0;

            uint blkStep = lane >> 3;
            uint sub = (lane & 7u) * 4u;
            float acc0 = 0.0f, acc1 = 0.0f;

            for (uint b = blkStep; b < nb; b += 4u) {
                float4 xv = *(device const float4*)(x + b * 32u + sub);

                device const uchar* blk0 = wRow0 + ulong(b) * 34ul;
                float d0 = read_f16_le(blk0);
                device const uchar* q0 = blk0 + 2u + sub;
                float s0 = fma(float(as_type<char>(q0[0])), xv.x,
                           fma(float(as_type<char>(q0[1])), xv.y,
                           fma(float(as_type<char>(q0[2])), xv.z,
                               float(as_type<char>(q0[3])) * xv.w)));
                acc0 = fma(d0, s0, acc0);

                if (hasRow1) {
                    device const uchar* blk1 = wRow1 + ulong(b) * 34ul;
                    float d1 = read_f16_le(blk1);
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
                write_linear_out(y, bias, row0, sum0, p);
                if (hasRow1) write_linear_out(y, bias, row1, sum1, p);
            }
        }

        // Q4_0 matvec: 2 rows per simdgroup, 4 lanes/block => 8 blocks (256 elems) per step.
        kernel void linear_matvec_q4_0(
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
            uint row0 = (tgid * numSimds + simdId) * 2u;
            if (row0 >= p.rows) return;
            uint row1 = row0 + 1u;
            bool hasRow1 = (row1 < p.rows);

            uint nb = p.cols / 32u;
            ulong rowBytes = ulong(nb) * 18ul;
            device const uchar* wRow0 = W + ulong(row0) * rowBytes;
            device const uchar* wRow1 = hasRow1 ? (wRow0 + rowBytes) : wRow0;

            uint blkStep = lane >> 2;       // 0..7
            uint sub = (lane & 3u) << 2;    // 0, 4, 8, 12
            float acc0 = 0.0f, acc1 = 0.0f;

            for (uint b = blkStep; b < nb; b += 8u) {
                float4 xLo = *(device const float4*)(x + b * 32u + sub);
                float4 xHi = *(device const float4*)(x + b * 32u + 16u + sub);

                device const uchar* blk0 = wRow0 + ulong(b) * 18ul;
                float d0 = read_f16_le(blk0);
                device const uchar* q0 = blk0 + 2u + sub;
                float4 q0Lo = float4(float(int(q0[0] & 0x0Fu) - 8), float(int(q0[1] & 0x0Fu) - 8), float(int(q0[2] & 0x0Fu) - 8), float(int(q0[3] & 0x0Fu) - 8));
                float4 q0Hi = float4(float(int(q0[0] >> 4) - 8),    float(int(q0[1] >> 4) - 8),    float(int(q0[2] >> 4) - 8),    float(int(q0[3] >> 4) - 8));
                acc0 = fma(d0, dot(q0Lo, xLo) + dot(q0Hi, xHi), acc0);

                if (hasRow1) {
                    device const uchar* blk1 = wRow1 + ulong(b) * 18ul;
                    float d1 = read_f16_le(blk1);
                    device const uchar* q1 = blk1 + 2u + sub;
                    float4 q1Lo = float4(float(int(q1[0] & 0x0Fu) - 8), float(int(q1[1] & 0x0Fu) - 8), float(int(q1[2] & 0x0Fu) - 8), float(int(q1[3] & 0x0Fu) - 8));
                    float4 q1Hi = float4(float(int(q1[0] >> 4) - 8),    float(int(q1[1] >> 4) - 8),    float(int(q1[2] >> 4) - 8),    float(int(q1[3] >> 4) - 8));
                    acc1 = fma(d1, dot(q1Lo, xLo) + dot(q1Hi, xHi), acc1);
                }
            }

            float sum0 = simd_sum(acc0);
            float sum1 = simd_sum(acc1);
            if (lane == 0u) {
                write_linear_out(y, bias, row0, sum0, p);
                if (hasRow1) write_linear_out(y, bias, row1, sum1, p);
            }
        }

        // Q4_K matvec: 4 output rows per simdgroup reusing xLo/xHi loads across 4 rows.
        inline float q4_k_block_dot(device const uchar* blk, uint g, uint lane, float4 xLo, float4 xHi, float sumXLo, float sumXHi) {
            ushort2 dm = *(device const ushort2*)(blk);
            float d = float(as_type<half>(dm.x));
            float dmin = float(as_type<half>(dm.y));
            device const uint* scp = (device const uint*)(blk + 4u);
            uint scA, mA, scB, mB;
            decode_scale_min_pair_k4(g, scp[0], scp[1], scp[2], scA, mA, scB, mB);
            uint q = ((device const uint*)(blk + 16u))[lane];
            float4 qLo = float4(float(q & 0x0Fu), float((q >> 8) & 0x0Fu), float((q >> 16) & 0x0Fu), float((q >> 24) & 0x0Fu));
            float4 qHi = float4(float((q >> 4) & 0x0Fu), float((q >> 12) & 0x0Fu), float((q >> 20) & 0x0Fu), float((q >> 28) & 0x0Fu));
            float res = fma(d * float(scA), dot(qLo, xLo), -dmin * float(mA) * sumXLo);
            return fma(d * float(scB), dot(qHi, xHi), fma(-dmin * float(mB), sumXHi, res));
        }

        // linear_matvec_q4_k is embedded as standalone Gpu/Metal/matvec_q4_k.metal (metal.matvec_q4_k.metal).

        // Fused Q4_K Gate + Up + SwiGLU decode kernel (2 output rows per simdgroup, zero intermediate gate/up traffic).
        kernel void fused_gate_up_swiglu_q4_k(
            device const uchar* WGate [[buffer(0)]],
            device const uchar* WUp [[buffer(1)]],
            device const float* x [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant MatvecParams& p [[buffer(4)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint numSimds [[simdgroups_per_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint row0 = (tgid * numSimds + simdId) * 2u;
            if (row0 >= p.rows) return;
            bool has1 = (row0 + 1u < p.rows);

            uint nb = p.cols / 256u;
            ulong rowBytes = ulong(nb) * 144ul;
            device const uchar* gRow0 = WGate + ulong(row0) * rowBytes;
            device const uchar* gRow1 = has1 ? (gRow0 + rowBytes) : gRow0;
            device const uchar* uRow0 = WUp + ulong(row0) * rowBytes;
            device const uchar* uRow1 = has1 ? (uRow0 + rowBytes) : uRow0;

            uint g = lane >> 3;
            uint sub = (lane & 7u) << 2;
            uint xOff = (g << 6) + sub;

            float gAcc0 = 0.0f, gAcc1 = 0.0f, uAcc0 = 0.0f, uAcc1 = 0.0f;
            for (uint b = 0; b < nb; ++b) {
                device const float* xBase = x + b * 256u + xOff;
                float4 xLo = *(device const float4*)(xBase);
                float4 xHi = *(device const float4*)(xBase + 32u);
                float sumXLo = (xLo.x + xLo.y) + (xLo.z + xLo.w);
                float sumXHi = (xHi.x + xHi.y) + (xHi.z + xHi.w);

                ulong bOff = ulong(b) * 144ul;
                gAcc0 += q4_k_block_dot(gRow0 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
                uAcc0 += q4_k_block_dot(uRow0 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
                if (has1) {
                    gAcc1 += q4_k_block_dot(gRow1 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
                    uAcc1 += q4_k_block_dot(uRow1 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
                }
            }

            float g0 = simd_sum(gAcc0);
            float u0 = simd_sum(uAcc0);
            float g1 = simd_sum(gAcc1);
            float u1 = simd_sum(uAcc1);
            if (lane == 0u) {
                y[row0] = (g0 / (1.0f + exp(-g0))) * u0;
                if (has1) y[row0 + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
            }
        }

        // Q5_K matvec: 2 output rows per simdgroup (176 B / 256 weights, 16B aligned).
        inline float q5_k_block_dot(device const uchar* blk, uint g, uint lane, float4 xLo, float4 xHi, float sumXLo, float sumXHi) {
            ushort2 dm = *(device const ushort2*)(blk);
            float d = float(as_type<half>(dm.x));
            float dmin = float(as_type<half>(dm.y));
            device const uint* scp = (device const uint*)(blk + 4u);
            uint scA, mA, scB, mB;
            decode_scale_min_pair_k4(g, scp[0], scp[1], scp[2], scA, mA, scB, mB);
            uint h = ((device const uint*)(blk + 16u))[lane & 7u];
            uint q = ((device const uint*)(blk + 48u))[lane];
            uint hLo = h >> (2u * g);
            uint hHi = h >> (2u * g + 1u);
            float4 qLo = float4(
                float((q & 0x0Fu)         | (((hLo >> 0)  & 1u) << 4)),
                float(((q >> 8) & 0x0Fu)  | (((hLo >> 8)  & 1u) << 4)),
                float(((q >> 16) & 0x0Fu) | (((hLo >> 16) & 1u) << 4)),
                float(((q >> 24) & 0x0Fu) | (((hLo >> 24) & 1u) << 4)));
            float4 qHi = float4(
                float(((q >> 4) & 0x0Fu)  | (((hHi >> 0)  & 1u) << 4)),
                float(((q >> 12) & 0x0Fu) | (((hHi >> 8)  & 1u) << 4)),
                float(((q >> 20) & 0x0Fu) | (((hHi >> 16) & 1u) << 4)),
                float(((q >> 28) & 0x0Fu) | (((hHi >> 24) & 1u) << 4)));
            float res = fma(d * float(scA), dot(qLo, xLo), -dmin * float(mA) * sumXLo);
            return fma(d * float(scB), dot(qHi, xHi), fma(-dmin * float(mB), sumXHi, res));
        }

        kernel void linear_matvec_q5_k(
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
            uint row0 = (tgid * numSimds + simdId) * 2u;
            if (row0 >= p.rows) return;
            bool has1 = (row0 + 1u < p.rows);

            uint nb = p.cols / 256u;
            ulong rowBytes = ulong(nb) * 176ul;
            device const uchar* wRow0 = W + ulong(row0) * rowBytes;
            device const uchar* wRow1 = has1 ? (wRow0 + rowBytes) : wRow0;

            uint g = lane >> 3;
            uint sub = (lane & 7u) << 2;
            uint xOff = (g << 6) + sub;

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint b = 0; b < nb; ++b) {
                device const float* xBase = x + b * 256u + xOff;
                float4 xLo = *(device const float4*)(xBase);
                float4 xHi = *(device const float4*)(xBase + 32u);
                float sumXLo = (xLo.x + xLo.y) + (xLo.z + xLo.w);
                float sumXHi = (xHi.x + xHi.y) + (xHi.z + xHi.w);

                ulong bOff = ulong(b) * 176ul;
                acc0 += q5_k_block_dot(wRow0 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
                if (has1) acc1 += q5_k_block_dot(wRow1 + bOff, g, lane, xLo, xHi, sumXLo, sumXHi);
            }

            float sum0 = simd_sum(acc0);
            float sum1 = simd_sum(acc1);
            if (lane == 0u) {
                write_linear_out(y, bias, row0, sum0, p);
                if (has1) write_linear_out(y, bias, row0 + 1u, sum1, p);
            }
        }

        // Q6_K matvec: 4 output rows per simdgroup (210 B / 256 weights, 1-byte safe loads, 32-lane coalesced).
        inline float q6_k_half_dot(device const uchar* blk, uint halfIdx, uint lane, uint isIdx, float x0, float x1, float x2, float x3) {
            device const uchar* ql = blk + halfIdx * 64u;
            device const uchar* qh = blk + 128u + halfIdx * 32u;
            device const char* sc = (device const char*)(blk + 192u + halfIdx * 8u);
            uchar ql0 = ql[lane];
            uchar ql1 = ql[lane + 32u];
            uchar qh0 = qh[lane];
            float q1 = float(int((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32);
            float q2 = float(int((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32);
            float q3 = float(int((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32);
            float q4 = float(int((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32);
            float s0 = float(sc[isIdx + 0u]);
            float s1 = float(sc[isIdx + 2u]);
            float s2 = float(sc[isIdx + 4u]);
            float s3 = float(sc[isIdx + 6u]);
            return fma(s0 * q1, x0, fma(s1 * q2, x1, fma(s2 * q3, x2, (s3 * q4) * x3)));
        }

        kernel void linear_matvec_q6_k(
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
            ulong rowBytes = ulong(nb) * 210ul;
            device const uchar* wRow0 = W + ulong(row0) * rowBytes;
            device const uchar* wRow1 = has1 ? (wRow0 + rowBytes) : wRow0;
            device const uchar* wRow2 = has2 ? (wRow0 + 2ul * rowBytes) : wRow0;
            device const uchar* wRow3 = has3 ? (wRow0 + 3ul * rowBytes) : wRow0;

            uint isIdx = lane >> 4;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (uint b = 0; b < nb; ++b) {
                ulong bOff = ulong(b) * 210ul;
                device const uchar* b0 = wRow0 + bOff;
                device const uchar* b1 = wRow1 + bOff;
                device const uchar* b2 = wRow2 + bOff;
                device const uchar* b3 = wRow3 + bOff;
                float d0 = read_f16_le(b0 + 208u);
                float d1 = has1 ? read_f16_le(b1 + 208u) : 0.0f;
                float d2 = has2 ? read_f16_le(b2 + 208u) : 0.0f;
                float d3 = has3 ? read_f16_le(b3 + 208u) : 0.0f;

                for (uint h = 0; h < 2u; ++h) {
                    device const float* xh = x + b * 256u + h * 128u;
                    float x0 = xh[lane];
                    float x1 = xh[lane + 32u];
                    float x2 = xh[lane + 64u];
                    float x3 = xh[lane + 96u];

                    acc0 = fma(d0, q6_k_half_dot(b0, h, lane, isIdx, x0, x1, x2, x3), acc0);
                    if (has1) acc1 = fma(d1, q6_k_half_dot(b1, h, lane, isIdx, x0, x1, x2, x3), acc1);
                    if (has2) acc2 = fma(d2, q6_k_half_dot(b2, h, lane, isIdx, x0, x1, x2, x3), acc2);
                    if (has3) acc3 = fma(d3, q6_k_half_dot(b3, h, lane, isIdx, x0, x1, x2, x3), acc3);
                }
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

        // =====================================================================
        // 12. Batched Prefill simdgroup_matrix<float, 8, 8> GEMM Suite
        //     Computes Y[M, rows] = X[M, cols] * W[rows, cols]^T * scale + bias (+ residual)
        //     Tile: BM=32, BN=32, BK=32, STRIDE=36 (16B aligned, bank-conflict-free, 13.5 KiB < 32 KiB).
        // =====================================================================

        struct LoaderF32 {
            device const float* W;
            inline void load8(uint gn, uint cols, uint kBase, uint cB, threadgroup float* Bs, uint nB, uint stride) const {
                device const float* row = W + ulong(gn) * cols + kBase;
                for (uint j = 0; j < 8u; ++j) {
                    uint c = cB + j;
                    Bs[c * stride + nB] = (kBase + c < cols) ? row[c] : 0.0f;
                }
            }
        };

        struct LoaderFp16 {
            device const half* W;
            inline void load8(uint gn, uint cols, uint kBase, uint cB, threadgroup float* Bs, uint nB, uint stride) const {
                device const half* row = W + ulong(gn) * cols + kBase;
                for (uint j = 0; j < 8u; ++j) {
                    uint c = cB + j;
                    Bs[c * stride + nB] = (kBase + c < cols) ? float(row[c]) : 0.0f;
                }
            }
        };

        struct LoaderBf16 {
            device const ushort* W;
            inline void load8(uint gn, uint cols, uint kBase, uint cB, threadgroup float* Bs, uint nB, uint stride) const {
                device const ushort* row = W + ulong(gn) * cols + kBase;
                for (uint j = 0; j < 8u; ++j) {
                    uint c = cB + j;
                    Bs[c * stride + nB] = (kBase + c < cols) ? bf16_to_f32(row[c]) : 0.0f;
                }
            }
        };

        struct LoaderQ8_0 {
            device const uchar* W;
            inline void load8(uint gn, uint cols, uint kBase, uint cB, threadgroup float* Bs, uint nB, uint stride) const {
                uint nb = cols >> 5;
                uint b = kBase >> 5;
                device const uchar* blk = W + (ulong(gn) * nb + b) * 34ul;
                float d = read_f16_le(blk);
                for (uint j = 0; j < 8u; ++j) {
                    uint c = cB + j;
                    Bs[c * stride + nB] = d * float(as_type<char>(blk[2u + c]));
                }
            }
        };

        struct LoaderQ4_0 {
            device const uchar* W;
            inline void load8(uint gn, uint cols, uint kBase, uint cB, threadgroup float* Bs, uint nB, uint stride) const {
                uint nb = cols >> 5;
                uint b = kBase >> 5;
                device const uchar* blk = W + (ulong(gn) * nb + b) * 18ul;
                float d = read_f16_le(blk);
                if (cB < 16u) {
                    for (uint j = 0; j < 8u; ++j) {
                        uint c = cB + j;
                        Bs[c * stride + nB] = d * float(int(blk[2u + c] & 0x0Fu) - 8);
                    }
                } else {
                    for (uint j = 0; j < 8u; ++j) {
                        uint c = cB + j;
                        Bs[c * stride + nB] = d * float(int(blk[2u + (c - 16u)] >> 4) - 8);
                    }
                }
            }
        };

        struct LoaderQ4K {
            device const uchar* W;
            inline void load8(uint gn, uint cols, uint kBase, uint cB, threadgroup float* Bs, uint nB, uint stride) const {
                uint nb = cols >> 8;
                uint b = kBase >> 8;
                uint subBlk = (kBase >> 5) & 7u;
                device const uchar* blk = W + (ulong(gn) * nb + b) * 144ul;
                ushort2 dm = *(device const ushort2*)(blk);
                float d = float(as_type<half>(dm.x));
                float dmin = float(as_type<half>(dm.y));
                uchar sc, mn;
                get_scale_min_k4(subBlk, blk + 4u, sc, mn);
                float dSc = d * float(sc);
                float mSc = dmin * float(mn);
                device const uchar* qPtr = blk + 16u + ((subBlk >> 1) << 5) + cB;
                uint shift = (subBlk & 1u) << 2;
                for (uint j = 0; j < 8u; ++j) {
                    float qv = float((qPtr[j] >> shift) & 0x0Fu);
                    Bs[(cB + j) * stride + nB] = fma(dSc, qv, -mSc);
                }
            }
        };

        struct LoaderQ5K {
            device const uchar* W;
            inline void load8(uint gn, uint cols, uint kBase, uint cB, threadgroup float* Bs, uint nB, uint stride) const {
                uint nb = cols >> 8;
                uint b = kBase >> 8;
                uint subBlk = (kBase >> 5) & 7u;
                device const uchar* blk = W + (ulong(gn) * nb + b) * 176ul;
                ushort2 dm = *(device const ushort2*)(blk);
                float d = float(as_type<half>(dm.x));
                float dmin = float(as_type<half>(dm.y));
                uchar sc, mn;
                get_scale_min_k4(subBlk, blk + 4u, sc, mn);
                float dSc = d * float(sc);
                float mSc = dmin * float(mn);
                device const uchar* qhPtr = blk + 16u + cB;
                device const uchar* qlPtr = blk + 48u + ((subBlk >> 1) << 5) + cB;
                uint shift = (subBlk & 1u) << 2;
                for (uint j = 0; j < 8u; ++j) {
                    uint lo4 = (qlPtr[j] >> shift) & 0x0Fu;
                    uint hi1 = ((qhPtr[j] >> subBlk) & 1u) << 4;
                    Bs[(cB + j) * stride + nB] = fma(dSc, float(lo4 | hi1), -mSc);
                }
            }
        };

        struct LoaderQ6K {
            device const uchar* W;
            inline void load8(uint gn, uint cols, uint kBase, uint cB, threadgroup float* Bs, uint nB, uint stride) const {
                uint nb = cols >> 8;
                uint b = kBase >> 8;
                uint subBlk = (kBase >> 5) & 7u;
                device const uchar* blk = W + (ulong(gn) * nb + b) * 210ul;
                float d = read_f16_le(blk + 208u);
                uint half128 = subBlk >> 2;
                uint quad = subBlk & 3u;
                device const uchar* qlPtr = blk + half128 * 64u + ((quad & 1u) << 5) + cB;
                device const uchar* qhPtr = blk + 128u + half128 * 32u + cB;
                device const char* scHalf = (device const char*)(blk + 192u + half128 * 8u);
                float dSc = d * float(scHalf[(cB >> 4) + (quad << 1)]);
                uint nibShift = (quad & 2u) << 1;
                uint qhShift = quad << 1;
                for (uint j = 0; j < 8u; ++j) {
                    uint lo4 = (qlPtr[j] >> nibShift) & 0x0Fu;
                    uint hi2 = ((qhPtr[j] >> qhShift) & 3u) << 4;
                    Bs[(cB + j) * stride + nB] = dSc * float(int(lo4 | hi2) - 32);
                }
            }
        };

        template <typename Loader>
        inline void run_linear_gemm_nt(
            Loader loader,
            device const float* X,
            device const float* bias,
            device float* Y,
            constant LinearGemmParams& p,
            uint2 tgid,
            uint tidLinear,
            uint simdId,
            threadgroup float* As,
            threadgroup float* Bs,
            threadgroup float* Cs)
        {
            constexpr uint BM = 32u;
            constexpr uint BN = 32u;
            constexpr uint BK = 32u;
            constexpr uint STRIDE = 36u;

            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            if (blockRow >= p.M || blockCol >= p.rows) return;

            uint sgRow = (simdId >> 1) * 16u;
            uint sgCol = (simdId & 1u) * 16u;

            simdgroup_matrix<float, 8, 8> acc[2][2];
            acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint mA = tidLinear >> 2;
            uint cA = (tidLinear & 3u) << 3;
            uint gm = blockRow + mA;
            uint nB = mA;
            uint cB = cA;
            uint gn = blockCol + nB;
            bool colVec4 = ((p.cols & 3u) == 0u);

            for (uint kBase = 0; kBase < p.cols; kBase += BK) {
                threadgroup float* dstA = As + mA * STRIDE + cA;
                if (gm < p.M && colVec4 && (kBase + cA + 8u <= p.cols)) {
                    device const float* xPtr = X + ulong(gm) * p.cols + kBase + cA;
                    float4 v0 = *(device const float4*)(xPtr);
                    float4 v1 = *(device const float4*)(xPtr + 4u);
                    dstA[0] = v0.x; dstA[1] = v0.y; dstA[2] = v0.z; dstA[3] = v0.w;
                    dstA[4] = v1.x; dstA[5] = v1.y; dstA[6] = v1.z; dstA[7] = v1.w;
                } else {
                    for (uint j = 0; j < 8u; ++j) {
                        uint gc = kBase + cA + j;
                        dstA[j] = (gm < p.M && gc < p.cols) ? X[ulong(gm) * p.cols + gc] : 0.0f;
                    }
                }

                if (gn < p.rows && (kBase + BK <= p.cols)) {
                    loader.load8(gn, p.cols, kBase, cB, Bs, nB, STRIDE);
                } else if (gn < p.rows) {
                    loader.load8(gn, p.cols, kBase, cB, Bs, nB, STRIDE);
                    for (uint j = 0; j < 8u; ++j) {
                        if (kBase + cB + j >= p.cols) Bs[(cB + j) * STRIDE + nB] = 0.0f;
                    }
                } else {
                    for (uint j = 0; j < 8u; ++j) {
                        Bs[(cB + j) * STRIDE + nB] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> fragA0, fragA1, fragB0, fragB1;
                    simdgroup_load(fragA0, &As[(sgRow + 0u) * STRIDE + kk], STRIDE);
                    simdgroup_load(fragA1, &As[(sgRow + 8u) * STRIDE + kk], STRIDE);
                    simdgroup_load(fragB0, &Bs[kk * STRIDE + sgCol + 0u], STRIDE);
                    simdgroup_load(fragB1, &Bs[kk * STRIDE + sgCol + 8u], STRIDE);
                    simdgroup_multiply_accumulate(acc[0][0], fragA0, fragB0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], fragA0, fragB1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][0], fragA1, fragB0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], fragA1, fragB1, acc[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(acc[0][0], &Cs[(sgRow + 0u) * STRIDE + sgCol + 0u], STRIDE);
            simdgroup_store(acc[0][1], &Cs[(sgRow + 0u) * STRIDE + sgCol + 8u], STRIDE);
            simdgroup_store(acc[1][0], &Cs[(sgRow + 8u) * STRIDE + sgCol + 0u], STRIDE);
            simdgroup_store(acc[1][1], &Cs[(sgRow + 8u) * STRIDE + sgCol + 8u], STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool hasBias = (p.flags & 1u) != 0u;
            bool accum = (p.flags & 2u) != 0u;
            for (uint idx = tidLinear; idx < BM * BN; idx += 128u) {
                uint r = idx >> 5;
                uint c = idx & 31u;
                uint gr = blockRow + r;
                uint gc = blockCol + c;
                if (gr < p.M && gc < p.rows) {
                    float val = Cs[r * STRIDE + c] * p.scale;
                    if (hasBias) val += bias[gc];
                    ulong outIdx = ulong(gr) * p.rows + gc;
                    if (accum) Y[outIdx] += val;
                    else Y[outIdx] = val;
                }
            }
        }

        kernel void linear_gemm_f32(
            device const float* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float As[32u * 36u]; threadgroup float Bs[32u * 36u]; threadgroup float Cs[32u * 36u];
            run_linear_gemm_nt(LoaderF32{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_fp16(
            device const half* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float As[32u * 36u]; threadgroup float Bs[32u * 36u]; threadgroup float Cs[32u * 36u];
            run_linear_gemm_nt(LoaderFp16{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_bf16(
            device const ushort* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float As[32u * 36u]; threadgroup float Bs[32u * 36u]; threadgroup float Cs[32u * 36u];
            run_linear_gemm_nt(LoaderBf16{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_q8_0(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float As[32u * 36u]; threadgroup float Bs[32u * 36u]; threadgroup float Cs[32u * 36u];
            run_linear_gemm_nt(LoaderQ8_0{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_q4_0(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float As[32u * 36u]; threadgroup float Bs[32u * 36u]; threadgroup float Cs[32u * 36u];
            run_linear_gemm_nt(LoaderQ4_0{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_q4_k(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float As[32u * 36u]; threadgroup float Bs[32u * 36u]; threadgroup float Cs[32u * 36u];
            run_linear_gemm_nt(LoaderQ4K{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_q5_k(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float As[32u * 36u]; threadgroup float Bs[32u * 36u]; threadgroup float Cs[32u * 36u];
            run_linear_gemm_nt(LoaderQ5K{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_q6_k(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float As[32u * 36u]; threadgroup float Bs[32u * 36u]; threadgroup float Cs[32u * 36u];
            run_linear_gemm_nt(LoaderQ6K{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        // =====================================================================
        // 12b. High-Throughput 64x64x32 FP16 simdgroup_matrix -> FP32 Accum GEMM
        //      Uses 10.5 KiB TG memory (As 5120B + Bs 4608B + Cs 1024B << 32 KiB).
        //      2x FP16 matrix ALU throughput & 4x arithmetic intensity vs 32x32 FP32.
        // =====================================================================

        struct LoaderF32Half {
            device const float* W;
            inline void load16(uint gn, uint cols, uint kBase, uint cB, threadgroup half* Bs, uint nB, uint stride) const {
                device const float* row = W + ulong(gn) * cols + kBase + cB;
                for (uint j = 0; j < 16u; ++j)
                    Bs[(cB + j) * stride + nB] = half(row[j]);
            }
        };

        struct LoaderFp16Half {
            device const half* W;
            inline void load16(uint gn, uint cols, uint kBase, uint cB, threadgroup half* Bs, uint nB, uint stride) const {
                device const half* row = W + ulong(gn) * cols + kBase + cB;
                for (uint j = 0; j < 16u; ++j)
                    Bs[(cB + j) * stride + nB] = row[j];
            }
        };

        struct LoaderBf16Half {
            device const ushort* W;
            inline void load16(uint gn, uint cols, uint kBase, uint cB, threadgroup half* Bs, uint nB, uint stride) const {
                device const ushort* row = W + ulong(gn) * cols + kBase + cB;
                for (uint j = 0; j < 16u; ++j)
                    Bs[(cB + j) * stride + nB] = half(bf16_to_f32(row[j]));
            }
        };

        struct LoaderQ8_0Half {
            device const uchar* W;
            inline void load16(uint gn, uint cols, uint kBase, uint cB, threadgroup half* Bs, uint nB, uint stride) const {
                uint nb = cols >> 5;
                uint b = kBase >> 5;
                device const uchar* blk = W + (ulong(gn) * nb + b) * 34ul;
                float d = read_f16_le(blk);
                device const uchar* q = blk + 2u + cB;
                for (uint j = 0; j < 16u; ++j)
                    Bs[(cB + j) * stride + nB] = half(d * float(as_type<char>(q[j])));
            }
        };

        struct LoaderQ4_0Half {
            device const uchar* W;
            inline void load16(uint gn, uint cols, uint kBase, uint cB, threadgroup half* Bs, uint nB, uint stride) const {
                uint nb = cols >> 5;
                uint b = kBase >> 5;
                device const uchar* blk = W + (ulong(gn) * nb + b) * 18ul;
                float d = read_f16_le(blk);
                if (cB < 16u) {
                    device const uchar* q = blk + 2u;
                    for (uint j = 0; j < 16u; ++j)
                        Bs[j * stride + nB] = half(d * float(int(q[j] & 0x0Fu) - 8));
                } else {
                    device const uchar* q = blk + 2u;
                    for (uint j = 0; j < 16u; ++j)
                        Bs[(16u + j) * stride + nB] = half(d * float(int(q[j] >> 4) - 8));
                }
            }
        };

        struct LoaderQ4KHalf {
            device const uchar* W;
            inline void load16(uint gn, uint cols, uint kBase, uint cB, threadgroup half* Bs, uint nB, uint stride) const {
                uint nb = cols >> 8;
                uint b = kBase >> 8;
                uint subBlk = (kBase >> 5) & 7u;
                device const uchar* blk = W + (ulong(gn) * nb + b) * 144ul;
                uint4 hdr = *(device const uint4*)(blk);
                half2 dm = as_type<half2>(hdr.x);
                float d = float(dm.x);
                float dmin = float(dm.y);
                uint scA, mA, scB, mB;
                decode_scale_min_pair_k4(subBlk >> 1, hdr.y, hdr.z, hdr.w, scA, mA, scB, mB);
                bool hi = (subBlk & 1u) != 0u;
                float dSc = d * float(hi ? scB : scA);
                float mSc = -dmin * float(hi ? mB : mA);
                uint shift = hi ? 4u : 0u;
                uint4 qVec = *(device const uint4*)(blk + 16u + ((subBlk >> 1) << 5) + cB);
                uint words[4] = { qVec.x, qVec.y, qVec.z, qVec.w };
                uint baseOff = cB * stride + nB;
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint w = words[wi] >> shift;
                    Bs[baseOff + (wi * 4u + 0u) * stride] = half(fma(dSc, float(w & 0x0Fu), mSc));
                    Bs[baseOff + (wi * 4u + 1u) * stride] = half(fma(dSc, float((w >> 8) & 0x0Fu), mSc));
                    Bs[baseOff + (wi * 4u + 2u) * stride] = half(fma(dSc, float((w >> 16) & 0x0Fu), mSc));
                    Bs[baseOff + (wi * 4u + 3u) * stride] = half(fma(dSc, float((w >> 24) & 0x0Fu), mSc));
                }
            }
        };

        template <typename Loader>
        inline void run_linear_gemm_nt_f16tc(
            Loader loader,
            device const float* X,
            device const float* bias,
            device float* Y,
            constant LinearGemmParams& p,
            uint2 tgid,
            uint tidLinear,
            uint simdId,
            threadgroup half* As,
            threadgroup half* Bs,
            threadgroup float* Cs)
        {
            constexpr uint BM = 64u;
            constexpr uint BN = 64u;
            constexpr uint BK = 32u;
            constexpr uint SA_STRIDE = 40u;
            constexpr uint SB_STRIDE = 72u;

            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            if (blockRow >= p.M || blockCol >= p.rows) return;

            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0; ti < 4u; ++ti)
                for (uint tj = 0; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint rA = tidLinear >> 1;
            uint cA = (tidLinear & 1u) << 4;
            uint gm = blockRow + rA;
            uint nB = rA;
            uint cB = cA;
            uint gn = blockCol + nB;

            for (uint kBase = 0; kBase < p.cols; kBase += BK) {
                threadgroup half* dstA = As + rA * SA_STRIDE + cA;
                if (gm < p.M) {
                    device const float* xPtr = X + ulong(gm) * p.cols + kBase + cA;
                    float4 v0 = *(device const float4*)(xPtr + 0u);
                    float4 v1 = *(device const float4*)(xPtr + 4u);
                    float4 v2 = *(device const float4*)(xPtr + 8u);
                    float4 v3 = *(device const float4*)(xPtr + 12u);
                    dstA[0] = half(v0.x); dstA[1] = half(v0.y); dstA[2] = half(v0.z); dstA[3] = half(v0.w);
                    dstA[4] = half(v1.x); dstA[5] = half(v1.y); dstA[6] = half(v1.z); dstA[7] = half(v1.w);
                    dstA[8] = half(v2.x); dstA[9] = half(v2.y); dstA[10] = half(v2.z); dstA[11] = half(v2.w);
                    dstA[12] = half(v3.x); dstA[13] = half(v3.y); dstA[14] = half(v3.z); dstA[15] = half(v3.w);
                } else {
                    for (uint j = 0; j < 16u; ++j) dstA[j] = half(0.0h);
                }

                if (gn < p.rows) {
                    loader.load16(gn, p.cols, kBase, cB, Bs, nB, SB_STRIDE);
                } else {
                    for (uint j = 0; j < 16u; ++j) Bs[(cB + j) * SB_STRIDE + nB] = half(0.0h);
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

            bool hasBias = (p.flags & 1u) != 0u;
            bool accum = (p.flags & 2u) != 0u;
            // 16x16 per-simdgroup tile in Cs (4 * 256 * 4 = 4 KiB; total TG = 13.5 KiB << 32 KiB)
            // reduces epilogue barriers from 32 -> 8 and enables coalesced global writes.
            threadgroup float* sgOut = &Cs[simdId * 256u];
            uint lane = tidLinear & 31u;

            for (uint qi = 0u; qi < 2u; ++qi) {
                for (uint qj = 0u; qj < 2u; ++qj) {
                    uint ti0 = qi * 2u;
                    uint tj0 = qj * 2u;
                    simdgroup_store(acc[ti0 + 0u][tj0 + 0u], sgOut + 0u * 16u + 0u, 16u);
                    simdgroup_store(acc[ti0 + 0u][tj0 + 1u], sgOut + 0u * 16u + 8u, 16u);
                    simdgroup_store(acc[ti0 + 1u][tj0 + 0u], sgOut + 8u * 16u + 0u, 16u);
                    simdgroup_store(acc[ti0 + 1u][tj0 + 1u], sgOut + 8u * 16u + 8u, 16u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    uint baseR = blockRow + sgRow + qi * 16u;
                    uint baseC = blockCol + sgCol + qj * 16u;
                    for (uint e = lane; e < 256u; e += 32u) {
                        uint gr = baseR + (e >> 4);
                        uint gc = baseC + (e & 15u);
                        if (gr < p.M && gc < p.rows) {
                            float val = sgOut[e] * p.scale;
                            if (hasBias) val += bias[gc];
                            ulong outIdx = ulong(gr) * p.rows + gc;
                            if (accum) Y[outIdx] += val;
                            else Y[outIdx] = val;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        kernel void linear_gemm_f16tc_f32(
            device const float* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half As[64u * 40u]; threadgroup half Bs[32u * 72u]; threadgroup float Cs[4u * 256u];
            run_linear_gemm_nt_f16tc(LoaderF32Half{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_f16tc_fp16(
            device const half* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half As[64u * 40u]; threadgroup half Bs[32u * 72u]; threadgroup float Cs[4u * 256u];
            run_linear_gemm_nt_f16tc(LoaderFp16Half{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_f16tc_bf16(
            device const ushort* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half As[64u * 40u]; threadgroup half Bs[32u * 72u]; threadgroup float Cs[4u * 256u];
            run_linear_gemm_nt_f16tc(LoaderBf16Half{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_f16tc_q8_0(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half As[64u * 40u]; threadgroup half Bs[32u * 72u]; threadgroup float Cs[4u * 256u];
            run_linear_gemm_nt_f16tc(LoaderQ8_0Half{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_f16tc_q4_0(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half As[64u * 40u]; threadgroup half Bs[32u * 72u]; threadgroup float Cs[4u * 256u];
            run_linear_gemm_nt_f16tc(LoaderQ4_0Half{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void linear_gemm_f16tc_q4_k(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tidLinear [[thread_index_in_threadgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half As[64u * 40u]; threadgroup half Bs[32u * 72u]; threadgroup float Cs[4u * 256u];
            run_linear_gemm_nt_f16tc(LoaderQ4KHalf{W}, X, bias, Y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        // =====================================================================
        // 13. Fused GQA Prep (Per-Head QK-RMSNorm + NeoX/Interleaved RoPE + FP32/FP16 KV Store)
        //     Grid: (nHeadsQ + nHeadsKv, batchSize), ThreadsPerGroup: 32 (1 simdgroup).
        // =====================================================================

        template <typename KvT>
        inline void run_gqa_prep(
            device float* q,
            device const float* k,
            device const float* v,
            device const float* qNorm,
            device const float* kNorm,
            device KvT* kCache,
            device KvT* vCache,
            constant GqaPrepParams& p,
            uint2 tgid,
            uint lane,
            threadgroup float* buf)
        {
            uint headIdx = tgid.x;
            uint tok = tgid.y;
            if (tok >= p.batchSize || p.headDim == 0u || p.headDim > 256u) return;
            uint pos = p.startPos + tok;
            if (pos >= p.maxSeq) return;

            uint halfRot = p.rotaryDim >> 1;
            bool neox = (p.flags & 4u) != 0u;

            if (headIdx < p.nHeadsQ) {
                bool hasQNorm = (p.flags & 1u) != 0u;
                device float* qHead = q + (ulong(tok) * p.nHeadsQ + headIdx) * p.headDim;
                float ss = 0.0f;
                if (hasQNorm) {
                    for (uint d = lane; d < p.headDim; d += 32u) {
                        float val = qHead[d];
                        ss = fma(val, val, ss);
                    }
                    float invRms = rsqrt(simd_sum(ss) / float(p.headDim) + p.eps);
                    for (uint d = lane; d < p.headDim; d += 32u) {
                        buf[d] = qHead[d] * invRms * qNorm[d];
                    }
                } else {
                    for (uint d = lane; d < p.headDim; d += 32u) {
                        buf[d] = qHead[d];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint i = lane; i < halfRot; i += 32u) {
                    float freq = pow(p.theta, -float(2u * i) / float(p.rotaryDim));
                    float angle = float(pos) * freq;
                    float cs = cos(angle);
                    float sn = sin(angle);
                    if (neox) {
                        float v0 = buf[i];
                        float v1 = buf[i + halfRot];
                        qHead[i] = v0 * cs - v1 * sn;
                        qHead[i + halfRot] = v0 * sn + v1 * cs;
                    } else {
                        uint idx0 = 2u * i;
                        float v0 = buf[idx0];
                        float v1 = buf[idx0 + 1u];
                        qHead[idx0] = v0 * cs - v1 * sn;
                        qHead[idx0 + 1u] = v0 * sn + v1 * cs;
                    }
                }
                for (uint d = p.rotaryDim + lane; d < p.headDim; d += 32u) {
                    qHead[d] = buf[d];
                }
            } else if (headIdx < p.nHeadsQ + p.nHeadsKv) {
                uint hKv = headIdx - p.nHeadsQ;
                bool hasKNorm = (p.flags & 2u) != 0u;
                device const float* kHead = k + (ulong(tok) * p.nHeadsKv + hKv) * p.headDim;
                device const float* vHead = v + (ulong(tok) * p.nHeadsKv + hKv) * p.headDim;

                float ss = 0.0f;
                if (hasKNorm) {
                    for (uint d = lane; d < p.headDim; d += 32u) {
                        float val = kHead[d];
                        ss = fma(val, val, ss);
                    }
                    float invRms = rsqrt(simd_sum(ss) / float(p.headDim) + p.eps);
                    for (uint d = lane; d < p.headDim; d += 32u) {
                        buf[d] = kHead[d] * invRms * kNorm[d];
                    }
                } else {
                    for (uint d = lane; d < p.headDim; d += 32u) {
                        buf[d] = kHead[d];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                ulong cacheBase = (ulong(hKv) * p.maxSeq + pos) * p.headDim;
                for (uint i = lane; i < halfRot; i += 32u) {
                    float freq = pow(p.theta, -float(2u * i) / float(p.rotaryDim));
                    float angle = float(pos) * freq;
                    float cs = cos(angle);
                    float sn = sin(angle);
                    if (neox) {
                        float v0 = buf[i];
                        float v1 = buf[i + halfRot];
                        kCache[cacheBase + i] = KvT(v0 * cs - v1 * sn);
                        kCache[cacheBase + i + halfRot] = KvT(v0 * sn + v1 * cs);
                    } else {
                        uint idx0 = 2u * i;
                        float v0 = buf[idx0];
                        float v1 = buf[idx0 + 1u];
                        kCache[cacheBase + idx0] = KvT(v0 * cs - v1 * sn);
                        kCache[cacheBase + idx0 + 1u] = KvT(v0 * sn + v1 * cs);
                    }
                }
                for (uint d = p.rotaryDim + lane; d < p.headDim; d += 32u) {
                    kCache[cacheBase + d] = KvT(buf[d]);
                }
                for (uint d = lane; d < p.headDim; d += 32u) {
                    vCache[cacheBase + d] = KvT(vHead[d]);
                }
            }
        }

        kernel void gqa_prep_f32(
            device float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
            device const float* qNorm [[buffer(3)]], device const float* kNorm [[buffer(4)]],
            device float* kCache [[buffer(5)]], device float* vCache [[buffer(6)]],
            constant GqaPrepParams& p [[buffer(7)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
        {
            threadgroup float buf[256];
            run_gqa_prep<float>(q, k, v, qNorm, kNorm, kCache, vCache, p, tgid, lane, buf);
        }

        kernel void gqa_prep_f16(
            device float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
            device const float* qNorm [[buffer(3)]], device const float* kNorm [[buffer(4)]],
            device half* kCache [[buffer(5)]], device half* vCache [[buffer(6)]],
            constant GqaPrepParams& p [[buffer(7)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
        {
            threadgroup float buf[256];
            run_gqa_prep<half>(q, k, v, qNorm, kNorm, kCache, vCache, p, tgid, lane, buf);
        }

        // =====================================================================
        // 14. Causal Split-KV Flash-Decoding GQA Attention (Single & Batched, FP32 & FP16 KV)
        //     Grid: (nHeadsQ, batchSize), ThreadsPerGroup: 256 (8 simdgroups).
        // =====================================================================

        template <typename KvT, typename KvVec4>
        inline void run_gqa_batch_attention(
            device const float* q,
            device const KvT* kCache,
            device const KvT* vCache,
            device float* out,
            constant GqaBatchAttnParams& p,
            uint2 tgid,
            uint tid,
            uint lane,
            uint simdId,
            threadgroup float* s_m,
            threadgroup float* s_l,
            threadgroup float* s_o)
        {
            uint h = tgid.x;
            uint tok = tgid.y;
            if (h >= p.nHeadsQ || tok >= p.batchSize || p.nHeadsKv == 0u || p.nHeadsQ < p.nHeadsKv || p.headDim == 0u || p.headDim > 256u) return;

            uint pos = p.startPos + tok;
            uint seqLen = min(pos + 1u, p.maxSeq);
            uint startT = (p.window > 0u && seqLen > p.window) ? (seqLen - p.window) : 0u;
            uint headsPerKv = p.nHeadsQ / p.nHeadsKv;
            uint hKv = h / headsPerKv;

            device const float* qPtr = q + (ulong(tok) * p.nHeadsQ + h) * p.headDim;
            device const KvT* kBase = kCache + ulong(hKv) * p.maxSeq * p.headDim;
            device const KvT* vBase = vCache + ulong(hKv) * p.maxSeq * p.headDim;
            device float* oPtr = out + (ulong(tok) * p.nHeadsQ + h) * p.headDim;

            if (seqLen <= startT) {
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

                for (uint t = startT + simdId; t < seqLen; t += 8u) {
                    ulong tokOff = ulong(t) * d4;
                    device const KvVec4* k4 = (device const KvVec4*)kBase + tokOff;
                    device const KvVec4* v4 = (device const KvVec4*)vBase + tokOff;
                    float4 partial4 = float4(0.0f);
                    if (c0 < d4) partial4 = fma(qReg0, float4(k4[c0]), partial4);
                    if (c1 < d4) partial4 = fma(qReg1, float4(k4[c1]), partial4);
                    float partial = (partial4.x + partial4.y) + (partial4.z + partial4.w);
                    float score = simd_sum(partial) * p.scale;

                    if (score > mPrev) {
                        bool prevNegInf = (!isfinite(mPrev) && mPrev < 0.0f);
                        bool newNegInf = (!isfinite(score) && score < 0.0f);
                        float alpha = (prevNegInf || newNegInf) ? 0.0f : exp(mPrev - score);
                        lPrev = lPrev * alpha + (newNegInf ? 0.0f : 1.0f);
                        mPrev = score;
                        if (c0 < d4) oReg0 = oReg0 * alpha + (newNegInf ? float4(0.0f) : float4(v4[c0]));
                        if (c1 < d4) oReg1 = oReg1 * alpha + (newNegInf ? float4(0.0f) : float4(v4[c1]));
                    } else if (isfinite(score) && isfinite(mPrev)) {
                        float w = exp(score - mPrev);
                        lPrev += w;
                        if (c0 < d4) oReg0 = fma(w, float4(v4[c0]), oReg0);
                        if (c1 < d4) oReg1 = fma(w, float4(v4[c1]), oReg1);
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

                for (uint t = startT + simdId; t < seqLen; t += 8u) {
                    device const KvT* kPtr = kBase + ulong(t) * p.headDim;
                    float partial = 0.0f;
                    for (uint r = 0; r < rEnd; ++r) {
                        uint d = lane + r * 32u;
                        if (d < p.headDim) partial = fma(qReg[r], float(kPtr[d]), partial);
                    }
                    float score = simd_sum(partial) * p.scale;

                    device const KvT* vPtr = vBase + ulong(t) * p.headDim;
                    if (score > mPrev) {
                        bool prevNegInf = (!isfinite(mPrev) && mPrev < 0.0f);
                        bool newNegInf = (!isfinite(score) && score < 0.0f);
                        float alpha = (prevNegInf || newNegInf) ? 0.0f : exp(mPrev - score);
                        float w = newNegInf ? 0.0f : 1.0f;
                        lPrev = lPrev * alpha + w;
                        mPrev = score;
                        for (uint r = 0; r < rEnd; ++r) {
                            uint d = lane + r * 32u;
                            if (d < p.headDim) oReg[r] = fma(w, float(vPtr[d]), oReg[r] * alpha);
                        }
                    } else if (isfinite(score) && isfinite(mPrev)) {
                        float w = exp(score - mPrev);
                        lPrev += w;
                        for (uint r = 0; r < rEnd; ++r) {
                            uint d = lane + r * 32u;
                            if (d < p.headDim) oReg[r] = fma(w, float(vPtr[d]), oReg[r]);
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

        kernel void gqa_batch_attention_f32(
            device const float* q [[buffer(0)]], device const float* kCache [[buffer(1)]],
            device const float* vCache [[buffer(2)]], device float* out [[buffer(3)]],
            constant GqaBatchAttnParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float s_m[8]; threadgroup float s_l[8]; threadgroup float s_o[8u * 256u];
            run_gqa_batch_attention<float, float4>(q, kCache, vCache, out, p, tgid, tid, lane, simdId, s_m, s_l, s_o);
        }

        kernel void gqa_batch_attention_f16(
            device const float* q [[buffer(0)]], device const half* kCache [[buffer(1)]],
            device const half* vCache [[buffer(2)]], device float* out [[buffer(3)]],
            constant GqaBatchAttnParams& p [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]], uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float s_m[8]; threadgroup float s_l[8]; threadgroup float s_o[8u * 256u];
            run_gqa_batch_attention<half, half4>(q, kCache, vCache, out, p, tgid, tid, lane, simdId, s_m, s_l, s_o);
        }

        // =====================================================================
        // 15. Vector Scale, Copy-Slice & Deterministic Device Argmax
        // =====================================================================

        kernel void vec_scale_f32(
            device float* dst [[buffer(0)]],
            constant VecScaleParams& p [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.count) dst[gid] *= p.scale;
        }

        kernel void argmax_f32(
            device const float* logits [[buffer(0)]],
            device int* outIdx [[buffer(1)]],
            constant uint& count [[buffer(2)]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float sVal[8];
            threadgroup int sIdx[8];

            if (count == 0u) {
                if (tid == 0u) outIdx[0] = 0;
                return;
            }

            float bestV = -INFINITY;
            int bestI = 0;
            for (uint i = tid; i < count; i += 256u) {
                float raw = logits[i];
                float v = isfinite(raw) ? raw : ((raw > 0.0f) ? 1e4f : -1e9f);
                if (v > bestV) {
                    bestV = v;
                    bestI = int(i);
                }
            }

            for (ushort delta = 16; delta >= 1; delta >>= 1) {
                float ov = simd_shuffle_down(bestV, delta);
                int oi = simd_shuffle_down(bestI, delta);
                if (ov > bestV || (ov == bestV && oi < bestI)) {
                    bestV = ov;
                    bestI = oi;
                }
            }

            if (lane == 0u) {
                sVal[simdId] = bestV;
                sIdx[simdId] = bestI;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float gV = sVal[0];
                int gI = sIdx[0];
                for (uint s = 1u; s < 8u; ++s) {
                    float sv = sVal[s];
                    int si = sIdx[s];
                    if (sv > gV || (sv == gV && si < gI)) {
                        gV = sv;
                        gI = si;
                    }
                }
                outIdx[0] = gI;
            }
        }

        // =====================================================================
        // 16. Phase B2-CrossBackend: True 3-bit TurboQuant (TQ3) + LeanAttention Stream-K
        //     HeadDim = 64, Threadgroup Memory <= 1.5 KiB (well under 32 KiB Apple Silicon limit),
        //     zero double precision, 32-lane simdgroup reductions.
        // =====================================================================

        inline float tq3_rademacher_sign(uint h, uint d, uint s) {
            uint x = (s ^ (h * 1315423911u) ^ (d * 2654435761u));
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            return ((x & 1u) == 0u) ? 1.0f : -1.0f;
        }

        kernel void kv_cache_store_tq3_f32(
            device const float* kIn [[buffer(0)]],
            device const float* vIn [[buffer(1)]],
            device uint* kOut [[buffer(2)]],
            device uint* vOut [[buffer(3)]],
            constant Tq3StoreParams& p [[buffer(4)]],
            uint hkv [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup float s_k[64];
            threadgroup float s_v[64];
            threadgroup float s_red[64];
            threadgroup uint s_q2[64];
            threadgroup uint s_qjl[64];
            threadgroup uint s_v3[64];

            if (hkv >= p.nHeadsKv || p.pos >= p.maxSeq) return;
            float sgn = tq3_rademacher_sign(hkv, tid, p.seed);
            s_k[tid] = kIn[hkv * 64u + tid] * sgn;
            s_v[tid] = vIn[hkv * 64u + tid] * sgn;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint h = 1u; h < 64u; h <<= 1u) {
                uint pair = tid ^ h;
                float ks = s_k[tid]; float ko = s_k[pair];
                float vs = s_v[tid]; float vo = s_v[pair];
                float kn = ((tid & h) == 0u) ? (ks + ko) : (ko - ks);
                float vn = ((tid & h) == 0u) ? (vs + vo) : (vo - vs);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                s_k[tid] = kn;
                s_v[tid] = vn;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float kr = s_k[tid] * 0.125f;
            float vr = s_v[tid] * 0.125f;

            s_red[tid] = kr * kr;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint st = 32u; st > 0u; st >>= 1u) { if (tid < st) s_red[tid] += s_red[tid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            float k_rms = sqrt(s_red[0] / 64.0f);
            float k_inv = (k_rms > 1e-12f) ? (1.0f / k_rms) : 0.0f;
            float knorm = kr * k_inv;
            uint q2 = (knorm < 0.0f) ? ((knorm < -0.9815988f) ? 0u : 1u) : ((knorm >= 0.9815988f) ? 3u : 2u);
            float c2 = ((q2 == 1u || q2 == 2u) ? 0.4527800f : 1.5104176f) * ((q2 >= 2u) ? 1.0f : -1.0f);
            float resid = kr - c2 * k_rms;
            uint qjl = (resid >= 0.0f) ? 1u : 0u;

            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_red[tid] = resid * resid;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint st = 32u; st > 0u; st >>= 1u) { if (tid < st) s_red[tid] += s_red[tid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            float r_norm = sqrt(s_red[0] / 64.0f);

            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_red[tid] = vr * vr;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint st = 32u; st > 0u; st >>= 1u) { if (tid < st) s_red[tid] += s_red[tid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            float v_rms = sqrt(s_red[0] / 64.0f);
            float v_inv = (v_rms > 1e-12f) ? (1.0f / v_rms) : 0.0f;
            float vnorm = clamp(vr * v_inv, -2.15f, 2.15f);
            uint q3 = uint(clamp(int(floor((vnorm + 2.15f) * (7.0f / 4.30f) + 0.5f)), 0, 7));

            s_q2[tid] = q2; s_qjl[tid] = qjl; s_v3[tid] = q3;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong slot = (ulong(hkv) * p.maxSeq + p.pos) * 7ul;
            if (tid < 4u) {
                uint w2 = 0u;
                for (uint i = 0u; i < 16u; ++i) w2 |= (s_q2[tid * 16u + i] & 3u) << (i * 2u);
                kOut[slot + tid] = w2;
            }
            if (tid < 2u) {
                uint wq = 0u;
                for (uint i = 0u; i < 32u; ++i) wq |= (s_qjl[tid * 32u + i] & 1u) << i;
                kOut[slot + 4u + tid] = wq;
            }
            if (tid == 0u) {
                ushort kh = as_type<ushort>(half(k_rms));
                ushort rh = as_type<ushort>(half(r_norm));
                kOut[slot + 6u] = uint(kh) | (uint(rh) << 16u);
                vOut[slot + 6u] = as_type<uint>(v_rms);
            }
            if (tid < 6u) {
                uint plane = tid >> 1u;
                uint halfIdx = tid & 1u;
                uint wp = 0u;
                for (uint i = 0u; i < 32u; ++i) wp |= ((s_v3[halfIdx * 32u + i] >> plane) & 1u) << i;
                vOut[slot + tid] = wp;
            }
        }

        kernel void gqa_decode_tq3_lean_streamk(
            device const float* qIn [[buffer(0)]],
            device const uint* kPool [[buffer(1)]],
            device const uint* vPool [[buffer(2)]],
            device float* partialM [[buffer(3)]],
            device float* partialL [[buffer(4)]],
            device float* partialO [[buffer(5)]],
            constant Tq3StreamKParams& p [[buffer(6)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup float s_q[64];
            threadgroup float s_red[64];
            threadgroup float s_acc[64];

            uint hq = tgid.x;
            uint splitId = tgid.y;
            if (hq >= p.nHeadsQ || splitId >= p.numSplits || p.nHeadsKv == 0u) return;

            uint hkv = hq / max(1u, p.nHeadsQ / p.nHeadsKv);
            uint tileSz = (p.seqLen + p.numSplits - 1u) / p.numSplits;
            uint tStart = splitId * tileSz;
            uint tEnd = min(p.seqLen, tStart + tileSz);
            uint outSlot = hq * p.numSplits + splitId;

            if (tStart >= tEnd) {
                if (tid == 0u) { partialM[outSlot] = -INFINITY; partialL[outSlot] = 0.0f; }
                partialO[ulong(outSlot) * 64ul + tid] = 0.0f;
                return;
            }

            s_q[tid] = qIn[ulong(hq) * 64ul + tid] * tq3_rademacher_sign(hkv, tid, p.seed);
            s_acc[tid] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint h = 1u; h < 64u; h <<= 1u) {
                uint pair = tid ^ h;
                float sv = s_q[tid]; float ov = s_q[pair];
                float nv = ((tid & h) == 0u) ? (sv + ov) : (ov - sv);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                s_q[tid] = nv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float qReg = s_q[tid] * 0.125f;

            float m = -INFINITY;
            float l = 0.0f;
            uint wIdx = tid >> 4u;
            uint wShift = (tid & 15u) * 2u;
            uint halfIdx = tid >> 5u;
            uint bitIdx = tid & 31u;

            for (uint t = tStart; t < tEnd; ++t) {
                ulong slot = (ulong(hkv) * p.maxSeq + t) * 7ul;
                uint q2 = (kPool[slot + wIdx] >> wShift) & 3u;
                float c2 = ((q2 == 1u || q2 == 2u) ? 0.4527800f : 1.5104176f) * ((q2 >= 2u) ? 1.0f : -1.0f);
                float qjlS = (((kPool[slot + 4u + halfIdx] >> bitIdx) & 1u) != 0u) ? 1.0f : -1.0f;
                uint scPack = kPool[slot + 6u];
                float kRms = float(as_type<half>(ushort(scPack & 0xFFFFu)));
                float rNorm = float(as_type<half>(ushort(scPack >> 16u)));
                float kHat = c2 * kRms + qjlS * (rNorm * 0.79788456f);

                s_red[tid] = qReg * kHat;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint st = 32u; st > 0u; st >>= 1u) { if (tid < st) s_red[tid] += s_red[tid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }

                float score = s_red[0] * p.scale;
                float mNew = fmax(m, score);
                float alpha = (l == 0.0f) ? 0.0f : exp(m - mNew);
                float w = exp(score - mNew);

                uint b0 = (vPool[slot + halfIdx] >> bitIdx) & 1u;
                uint b1 = (vPool[slot + 2u + halfIdx] >> bitIdx) & 1u;
                uint b2 = (vPool[slot + 4u + halfIdx] >> bitIdx) & 1u;
                uint q3 = b0 | (b1 << 1u) | (b2 << 2u);
                float vRms = as_type<float>(vPool[slot + 6u]);
                float vVal = (float(q3) * (4.30f / 7.0f) - 2.15f) * vRms;

                s_acc[tid] = fma(w, vVal, s_acc[tid] * alpha);
                l = l * alpha + w;
                m = mNew;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tid == 0u) { partialM[outSlot] = m; partialL[outSlot] = l; }
            partialO[ulong(outSlot) * 64ul + tid] = s_acc[tid];
        }

        kernel void lean_attn_streamk_merge_f32(
            device const float* partialM [[buffer(0)]],
            device const float* partialL [[buffer(1)]],
            device const float* partialO [[buffer(2)]],
            device float* outBuf [[buffer(3)]],
            constant LeanMergeParams& p [[buffer(4)]],
            uint hq [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup float s_out[64];
            if (hq >= p.nHeadsQ || p.nHeadsKv == 0u) return;

            float gM = -INFINITY;
            for (uint s = 0u; s < p.numSplits; ++s) {
                uint slot = hq * p.numSplits + s;
                if (partialL[slot] > 0.0f) gM = fmax(gM, partialM[slot]);
            }

            float gL = 0.0f;
            float acc = 0.0f;
            for (uint s = 0u; s < p.numSplits; ++s) {
                uint slot = hq * p.numSplits + s;
                float lS = partialL[slot];
                if (lS > 0.0f) {
                    float w = exp(partialM[slot] - gM);
                    gL += lS * w;
                    acc = fma(partialO[ulong(slot) * 64ul + tid], w, acc);
                }
            }

            s_out[tid] = (gL > 0.0f) ? (acc / gL) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (p.applyInverseFwht != 0u) {
                for (uint h = 1u; h < 64u; h <<= 1u) {
                    uint pair = tid ^ h;
                    float sv = s_out[tid]; float ov = s_out[pair];
                    float nv = ((tid & h) == 0u) ? (sv + ov) : (ov - sv);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    s_out[tid] = nv;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                uint hkv = hq / max(1u, p.nHeadsQ / p.nHeadsKv);
                s_out[tid] = (s_out[tid] * 0.125f) * tq3_rademacher_sign(hkv, tid, p.seed);
            }

            outBuf[ulong(hq) * 64ul + tid] = s_out[tid];
        }

        // Pillar 25: Fused GPU grammar bitmask application before top-k / top-p / argmax.
        kernel void apply_grammar_bitmask_f32(
            device float* logits [[buffer(0)]],
            device const uint* maskWords [[buffer(1)]],
            constant GrammarBitmaskParams& p [[buffer(2)]],
            uint id [[thread_position_in_grid]])
        {
            if (id >= p.vocabSize) return;
            if ((maskWords[id >> 5u] & (1u << (id & 31u))) == 0u) {
                logits[p.baseOffset + id] = -INFINITY;
            }
        }
        """;

    private static readonly Lazy<string> s_rmsNormMsl = new(() => LoadEmbeddedMsl("metal.rmsnorm_f32.metal"));
    private static readonly Lazy<string> s_matvecQ4KMsl = new(() => LoadEmbeddedMsl("metal.matvec_q4_k.metal"));

    // Optional Metal 4 (MSL 4.0) MPP Neural Accelerator kernels (Apple11 / M5–M6+).
    // Compiled only when ctx.SupportsMetal4 is true; falls back transparently to simdgroup_matrix on older GPUs.
    private const string MppMslSource = """
        #include <metal_stdlib>
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        struct LinearGemmParams {
            uint M;
            uint rows;
            uint cols;
            uint flags;
            float scale;
        };

        struct CastParams { uint count; };
        struct BiasParams { uint M; uint N; };

        kernel void mpp_add_bias_f32_v4(
            device float4* Y [[buffer(0)]],
            device const float4* bias [[buffer(1)]],
            constant BiasParams& p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint n4 = p.N >> 2u;
            if (gid.x < n4 && gid.y < p.M)
                Y[ulong(gid.y) * n4 + gid.x] += bias[gid.x];
        }

        inline void mpp_decode_scale_min_pair_k4(uint g, uint s0, uint s1, uint s2,
                                                 thread uint& scA, thread uint& mA,
                                                 thread uint& scB, thread uint& mB) {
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

        // Fast float32 -> float16 conversion for pre-converting shared activations (e.g. Q/K/V reuse).
        kernel void mpp_f32_to_f16(
            device const float* src [[buffer(0)]],
            device half* dst [[buffer(1)]],
            constant CastParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            uint i4 = gid << 2u;
            if (i4 + 3u < p.count) {
                *(device half4*)(dst + i4) = half4(*(device const float4*)(src + i4));
            } else {
                for (uint i = i4; i < p.count; ++i)
                    dst[i] = half(src[i]);
            }
        }

        template <bool FROM_F32_X, bool WITH_EPILOGUE>
        inline void run_mpp_gemm_q4_k(
            device const uchar* W,
            device const void* X,
            device const float* bias,
            device float* Y,
            constant LinearGemmParams& p,
            uint2 tg,
            uint tid,
            threadgroup half* sA,
            threadgroup half* sB)
        {
            // Winning Apple M6 (Apple11) Neural Accelerator geometry: BM=64, BN=128, BK=32, 4 simdgroups (128t).
            // 128 threads = 1 thread per weight row x 32-element Q4_K sub-block (ZERO divergence, 12 KiB TG mem!).
            // Verified live on M6: VAttn 8.75 -> 3.31 ms (2.64x), VFf0 34.26 -> 9.23 ms (3.71x, 16.29 TF!).
            constexpr int BM = 64;
            constexpr int BN = 128;
            constexpr int BK = 32;
            constexpr uint THREADS = 128u;

            uint rb = tg.y * uint(BM);
            uint cb = tg.x * uint(BN);
            if (rb >= p.M || cb >= p.rows) return;

            constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> op;

            auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sA, dextents<int32_t, 2>(BK, BM));
            auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(BK, BN));
            auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(int(p.rows), int(p.M)));

            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;

            uint nb = p.cols >> 8;
            uint gn = cb + tid;
            bool validN = gn < p.rows;
            device const uchar* wRow = W + ulong(gn) * nb * 144ul;

            for (uint k0 = 0u; k0 < p.cols; k0 += uint(BK)) {
                if constexpr (FROM_F32_X) {
                    device const float* xf = (device const float*)X;
                    for (uint idx = tid * 4u; idx < uint(BM * BK); idx += THREADS * 4u) {
                        uint r = idx >> 5u;
                        uint c = idx & 31u;
                        uint gm = rb + r;
                        *(threadgroup half4*)(sA + idx) = (gm < p.M)
                            ? half4(*(device const float4*)(xf + ulong(gm) * p.cols + k0 + c))
                            : half4(0.0h);
                    }
                } else {
                    device const half* xh = (device const half*)X;
                    for (uint idx = tid * 8u; idx < uint(BM * BK); idx += THREADS * 8u) {
                        uint r = idx >> 5u;
                        uint c = idx & 31u;
                        uint gm = rb + r;
                        *(threadgroup uint4*)(sA + idx) = (gm < p.M)
                            ? *(device const uint4*)(xh + ulong(gm) * p.cols + k0 + c)
                            : uint4(0u);
                    }
                }

                // Exact 1 thread = 1 weight row x 32-element Q4_K sub-block
                threadgroup half* dst = sB + tid * uint(BK);
                if (validN) {
                    uint b = k0 >> 8;
                    uint subBlk = (k0 >> 5) & 7u;
                    uint pairIdx = subBlk >> 1;
                    bool hi = (subBlk & 1u) != 0u;
                    uint shift = hi ? 4u : 0u;
                    device const uchar* blk = wRow + ulong(b) * 144ul;
                    uint4 hdr = *(device const uint4*)(blk);
                    half2 dm = as_type<half2>(hdr.x);
                    uint scA, mA, scB, mB;
                    mpp_decode_scale_min_pair_k4(pairIdx, hdr.y, hdr.z, hdr.w, scA, mA, scB, mB);
                    half dSc = half(float(dm.x) * float(hi ? scB : scA));
                    half mSc = half(-float(dm.y) * float(hi ? mB : mA));
                    uint4 q0 = *(device const uint4*)(blk + 16u + (pairIdx << 5) + 0u);
                    uint4 q1 = *(device const uint4*)(blk + 16u + (pairIdx << 5) + 16u);
                    uint ws[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
                    #pragma unroll
                    for (uint u = 0; u < 8; ++u) {
                        uint w = ws[u] >> shift;
                        half4 v = half4(half(w & 0xFu), half((w >> 8) & 0xFu), half((w >> 16) & 0xFu), half((w >> 24) & 0xFu));
                        *(threadgroup half4*)(dst + u * 4u) = fma(v, dSc, mSc);
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0; u < 8; ++u)
                        *(threadgroup half4*)(dst + u * 4u) = half4(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if constexpr (!WITH_EPILOGUE) {
                auto sC = tC.slice(int(cb), int(rb));
                cT.store(sC);
            } else {
                bool hasBias = (p.flags & 1u) != 0u;
                bool accum = (p.flags & 2u) != 0u;
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto coord = cT.get_multidimensional_index(i);
                        uint gc = cb + uint(coord[0]);
                        uint gr = rb + uint(coord[1]);
                        if (gr < p.M && gc < p.rows) {
                            float val = cT[i] * p.scale;
                            if (hasBias) val += bias[gc];
                            ulong outIdx = ulong(gr) * p.rows + gc;
                            if (accum) Y[outIdx] += val;
                            else Y[outIdx] = val;
                        }
                    }
                }
            }
        }

        template <bool FROM_F32_X, bool WITH_EPILOGUE>
        inline void run_mpp_gemm_q8_0(
            device const uchar* W,
            device const void* X,
            device const float* bias,
            device float* Y,
            constant LinearGemmParams& p,
            uint2 tg,
            uint tid,
            threadgroup half* sA,
            threadgroup half* sB)
        {
            constexpr int BM = 64;
            constexpr int BN = 128;
            constexpr int BK = 32;
            constexpr uint THREADS = 128u;

            uint rb = tg.y * uint(BM);
            uint cb = tg.x * uint(BN);
            if (rb >= p.M || cb >= p.rows) return;

            constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> op;

            auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sA, dextents<int32_t, 2>(BK, BM));
            auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(BK, BN));
            auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(int(p.rows), int(p.M)));

            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;

            uint nb = p.cols >> 5;
            uint gn = cb + tid;
            bool validN = gn < p.rows;
            device const uchar* wRow = W + ulong(gn) * nb * 34ul;

            for (uint k0 = 0u; k0 < p.cols; k0 += uint(BK)) {
                if constexpr (FROM_F32_X) {
                    device const float* xf = (device const float*)X;
                    for (uint idx = tid * 4u; idx < uint(BM * BK); idx += THREADS * 4u) {
                        uint r = idx >> 5u;
                        uint c = idx & 31u;
                        uint gm = rb + r;
                        *(threadgroup half4*)(sA + idx) = (gm < p.M)
                            ? half4(*(device const float4*)(xf + ulong(gm) * p.cols + k0 + c))
                            : half4(0.0h);
                    }
                } else {
                    device const half* xh = (device const half*)X;
                    for (uint idx = tid * 8u; idx < uint(BM * BK); idx += THREADS * 8u) {
                        uint r = idx >> 5u;
                        uint c = idx & 31u;
                        uint gm = rb + r;
                        *(threadgroup uint4*)(sA + idx) = (gm < p.M)
                            ? *(device const uint4*)(xh + ulong(gm) * p.cols + k0 + c)
                            : uint4(0u);
                    }
                }

                threadgroup half* dst = sB + tid * uint(BK);
                if (validN) {
                    device const uchar* blk = wRow + ulong(k0 >> 5) * 34ul;
                    half d = as_type<half>(ushort(ushort(blk[0]) | (ushort(blk[1]) << 8)));
                    device const char* qs = (device const char*)(blk + 2u);
                    #pragma unroll
                    for (uint u = 0; u < 8; ++u) {
                        half4 v = half4(half(qs[u*4+0]), half(qs[u*4+1]), half(qs[u*4+2]), half(qs[u*4+3]));
                        *(threadgroup half4*)(dst + u * 4u) = v * d;
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0; u < 8; ++u)
                        *(threadgroup half4*)(dst + u * 4u) = half4(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if constexpr (!WITH_EPILOGUE) {
                auto sC = tC.slice(int(cb), int(rb));
                cT.store(sC);
            } else {
                bool hasBias = (p.flags & 1u) != 0u;
                bool accum = (p.flags & 2u) != 0u;
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto coord = cT.get_multidimensional_index(i);
                        uint gc = cb + uint(coord[0]);
                        uint gr = rb + uint(coord[1]);
                        if (gr < p.M && gc < p.rows) {
                            float val = cT[i] * p.scale;
                            if (hasBias) val += bias[gc];
                            ulong outIdx = ulong(gr) * p.rows + gc;
                            if (accum) Y[outIdx] += val;
                            else Y[outIdx] = val;
                        }
                    }
                }
            }
        }

        kernel void mpp_gemm_q4_k_f32x(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q4_k<true, false>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q4_k_f16x(
            device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q4_k<false, false>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q4_k_f32x_epi(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q4_k<true, true>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q4_k_f16x_epi(
            device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q4_k<false, true>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        template <bool FROM_F32_X, bool WITH_EPILOGUE>
        inline void run_mpp_gemm_q5_k(
            device const uchar* W,
            device const void* X,
            device const float* bias,
            device float* Y,
            constant LinearGemmParams& p,
            uint2 tg,
            uint tid,
            threadgroup half* sA,
            threadgroup half* sB)
        {
            constexpr int BM = 64;
            constexpr int BN = 128;
            constexpr int BK = 32;
            constexpr uint THREADS = 128u;

            uint rb = tg.y * uint(BM);
            uint cb = tg.x * uint(BN);
            if (rb >= p.M || cb >= p.rows) return;

            constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> op;

            auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sA, dextents<int32_t, 2>(BK, BM));
            auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(BK, BN));
            auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(int(p.rows), int(p.M)));

            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;

            uint nb = p.cols >> 8;
            uint gn = cb + tid;
            bool validN = gn < p.rows;
            device const uchar* wRow = W + ulong(gn) * nb * 176ul;

            for (uint k0 = 0u; k0 < p.cols; k0 += uint(BK)) {
                if constexpr (FROM_F32_X) {
                    device const float* xf = (device const float*)X;
                    for (uint idx = tid * 4u; idx < uint(BM * BK); idx += THREADS * 4u) {
                        uint r = idx >> 5u;
                        uint c = idx & 31u;
                        uint gm = rb + r;
                        *(threadgroup half4*)(sA + idx) = (gm < p.M)
                            ? half4(*(device const float4*)(xf + ulong(gm) * p.cols + k0 + c))
                            : half4(0.0h);
                    }
                } else {
                    device const half* xh = (device const half*)X;
                    for (uint idx = tid * 8u; idx < uint(BM * BK); idx += THREADS * 8u) {
                        uint r = idx >> 5u;
                        uint c = idx & 31u;
                        uint gm = rb + r;
                        *(threadgroup uint4*)(sA + idx) = (gm < p.M)
                            ? *(device const uint4*)(xh + ulong(gm) * p.cols + k0 + c)
                            : uint4(0u);
                    }
                }

                threadgroup half* dst = sB + tid * uint(BK);
                if (validN) {
                    uint b = k0 >> 8;
                    uint subBlk = (k0 >> 5) & 7u;
                    uint pairIdx = subBlk >> 1;
                    bool hi = (subBlk & 1u) != 0u;
                    uint shift = hi ? 4u : 0u;
                    device const uchar* blk = wRow + ulong(b) * 176ul;
                    uint4 hdr = *(device const uint4*)(blk);
                    half2 dm = as_type<half2>(hdr.x);
                    uint scA, mA, scB, mB;
                    mpp_decode_scale_min_pair_k4(pairIdx, hdr.y, hdr.z, hdr.w, scA, mA, scB, mB);
                    half dSc = half(float(dm.x) * float(hi ? scB : scA));
                    half mSc = half(-float(dm.y) * float(hi ? mB : mA));
                    device const uchar* qhPtr = blk + 16u;
                    device const uchar* qlPtr = blk + 48u + (pairIdx << 5);
                    #pragma unroll
                    for (uint u = 0; u < 8; ++u) {
                        uint j = u * 4u;
                        uint q0 = (uint(qlPtr[j + 0u]) >> shift) & 0x0Fu | (((uint(qhPtr[j + 0u]) >> subBlk) & 1u) << 4u);
                        uint q1 = (uint(qlPtr[j + 1u]) >> shift) & 0x0Fu | (((uint(qhPtr[j + 1u]) >> subBlk) & 1u) << 4u);
                        uint q2 = (uint(qlPtr[j + 2u]) >> shift) & 0x0Fu | (((uint(qhPtr[j + 2u]) >> subBlk) & 1u) << 4u);
                        uint q3 = (uint(qlPtr[j + 3u]) >> shift) & 0x0Fu | (((uint(qhPtr[j + 3u]) >> subBlk) & 1u) << 4u);
                        half4 v = half4(half(q0), half(q1), half(q2), half(q3));
                        *(threadgroup half4*)(dst + j) = fma(v, dSc, mSc);
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0; u < 8; ++u)
                        *(threadgroup half4*)(dst + u * 4u) = half4(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if constexpr (!WITH_EPILOGUE) {
                auto sC = tC.slice(int(cb), int(rb));
                cT.store(sC);
            } else {
                bool hasBias = (p.flags & 1u) != 0u;
                bool accum = (p.flags & 2u) != 0u;
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto coord = cT.get_multidimensional_index(i);
                        uint gc = cb + uint(coord[0]);
                        uint gr = rb + uint(coord[1]);
                        if (gr < p.M && gc < p.rows) {
                            float val = cT[i] * p.scale;
                            if (hasBias) val += bias[gc];
                            ulong outIdx = ulong(gr) * p.rows + gc;
                            if (accum) Y[outIdx] += val;
                            else Y[outIdx] = val;
                        }
                    }
                }
            }
        }

        kernel void mpp_gemm_q5_k_f32x(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q5_k<true, false>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q5_k_f16x(
            device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q5_k<false, false>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q5_k_f32x_epi(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q5_k<true, true>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q5_k_f16x_epi(
            device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q5_k<false, true>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q8_0_f32x(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q8_0<true, false>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q8_0_f16x(
            device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q8_0<false, false>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q8_0_f32x_epi(
            device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q8_0<true, true>(W, X, bias, Y, p, tg, tid, sA, sB);
        }

        kernel void mpp_gemm_q8_0_f16x_epi(
            device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
            device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
            constant LinearGemmParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_mpp_gemm_q8_0<false, true>(W, X, bias, Y, p, tg, tid, sA, sB);
        }
        """;

    public static string RmsNormMslSource => s_rmsNormMsl.Value;
    public static string MatvecQ4KMslSource => s_matvecQ4KMsl.Value;

    private static string LoadEmbeddedMsl(string logicalName)
    {
        using var stream = typeof(MetalInferenceKernels).Assembly.GetManifestResourceStream(logicalName)
            ?? throw new InvalidOperationException($"Embedded Metal shader resource '{logicalName}' was not found.");
        using var reader = new System.IO.StreamReader(stream, System.Text.Encoding.UTF8);
        return reader.ReadToEnd();
    }

    private readonly MetalContext _ctx;
    private readonly IntPtr _library;
    private readonly IntPtr _libraryRmsNorm;
    private readonly IntPtr _libraryMatvecQ4K;
    private readonly IntPtr _libraryMpp;
    private readonly IntPtr _psoMppF32ToF16;
    private readonly IntPtr _psoMppAddBiasV4;
    private readonly IntPtr _psoMppGemmQ4KF32X;
    private readonly IntPtr _psoMppGemmQ4KF16X;
    private readonly IntPtr _psoMppGemmQ4KF32XEpi;
    private readonly IntPtr _psoMppGemmQ4KF16XEpi;
    private readonly IntPtr _psoMppGemmQ5KF32X;
    private readonly IntPtr _psoMppGemmQ5KF16X;
    private readonly IntPtr _psoMppGemmQ5KF32XEpi;
    private readonly IntPtr _psoMppGemmQ5KF16XEpi;
    private readonly IntPtr _psoMppGemmQ8_0F32X;
    private readonly IntPtr _psoMppGemmQ8_0F16X;
    private readonly IntPtr _psoMppGemmQ8_0F32XEpi;
    private readonly IntPtr _psoMppGemmQ8_0F16XEpi;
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

    // Extended dense LLM pipeline PSOs
    private readonly IntPtr _psoLinearMatvecF32;
    private readonly IntPtr _psoLinearMatvecFp16;
    private readonly IntPtr _psoLinearMatvecBf16;
    private readonly IntPtr _psoLinearMatvecQ8_0;
    private readonly IntPtr _psoLinearMatvecQ4_0;
    private readonly IntPtr _psoLinearMatvecQ4K;
    private readonly IntPtr _psoLinearMatvecQ5K;
    private readonly IntPtr _psoLinearMatvecQ6K;
    private readonly IntPtr _psoFusedGateUpSwigluQ4K;

    private readonly IntPtr _psoLinearGemmF32;
    private readonly IntPtr _psoLinearGemmFp16;
    private readonly IntPtr _psoLinearGemmBf16;
    private readonly IntPtr _psoLinearGemmQ8_0;
    private readonly IntPtr _psoLinearGemmQ4_0;
    private readonly IntPtr _psoLinearGemmQ4K;
    private readonly IntPtr _psoLinearGemmQ5K;
    private readonly IntPtr _psoLinearGemmQ6K;

    private readonly IntPtr _psoLinearGemmF16TcF32;
    private readonly IntPtr _psoLinearGemmF16TcFp16;
    private readonly IntPtr _psoLinearGemmF16TcBf16;
    private readonly IntPtr _psoLinearGemmF16TcQ8_0;
    private readonly IntPtr _psoLinearGemmF16TcQ4_0;
    private readonly IntPtr _psoLinearGemmF16TcQ4K;

    private static readonly bool s_forceFp32Gemm =
        string.Equals(Environment.GetEnvironmentVariable("GLACIER_METAL_FP32_GEMM"), "1", StringComparison.Ordinal);

    private static readonly bool s_disableMpp =
        string.Equals(Environment.GetEnvironmentVariable("GLACIER_METAL_NO_MPP"), "1", StringComparison.Ordinal);

    public bool HasMppMatMul => _psoMppGemmQ4KF16X != IntPtr.Zero;

    private readonly IntPtr _psoGqaPrepF32;
    private readonly IntPtr _psoGqaPrepF16;
    private readonly IntPtr _psoGqaBatchAttnF32;
    private readonly IntPtr _psoGqaBatchAttnF16;
    private readonly IntPtr _psoVecScale;
    private readonly IntPtr _psoArgmax;
    private readonly IntPtr _psoApplyGrammarBitmask;
    private readonly IntPtr _psoKvStoreTq3;
    private readonly IntPtr _psoGqaDecodeTq3StreamK;
    private readonly IntPtr _psoLeanAttnMerge;

    private bool _disposed;

    public MetalInferenceKernels(MetalContext ctx)
        : this(ctx, rmsNormMslOverride: null, matvecQ4KMslOverride: null)
    {
    }

    public MetalInferenceKernels(MetalContext ctx, string? rmsNormMslOverride, string? matvecQ4KMslOverride)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _library = _ctx.CompileLibrary(MslSource);
        try
        {
            _libraryRmsNorm = _ctx.CompileLibrary(rmsNormMslOverride ?? RmsNormMslSource);
            _libraryMatvecQ4K = _ctx.CompileLibrary(matvecQ4KMslOverride ?? MatvecQ4KMslSource);

            _psoRmsNorm = _ctx.CreatePipeline(_libraryRmsNorm, "rmsnorm_f32", out _, out _);
            _psoRope = _ctx.CreatePipeline(_library, "rope_f32", out _, out _);
            _psoSwiglu = _ctx.CreatePipeline(_library, "swiglu_f32", out _, out _);
            _psoKvUpdate = _ctx.CreatePipeline(_library, "kv_cache_update_f32", out _, out _);
            _psoGqaAttn = _ctx.CreatePipeline(_library, "gqa_decode_attention_f32", out _, out _);
            _psoMatvecFp16 = _ctx.CreatePipeline(_library, "dequant_matvec_fp16_f32", out _, out _);
            _psoMatvecBf16 = _ctx.CreatePipeline(_library, "dequant_matvec_bf16_f32", out _, out _);
            _psoMatvecQ8_0 = _ctx.CreatePipeline(_library, "dequant_matvec_q8_0_f32", out _, out _);
            _psoMatvecQ4K = _ctx.CreatePipeline(_libraryMatvecQ4K, "dequant_matvec_q4_k_f32", out _, out _);
            _psoGemmF16 = _ctx.CreatePipeline(_library, "gemm_f16_simdgroup_f32", out _, out _);

            _psoLinearMatvecF32 = _ctx.CreatePipeline(_library, "linear_matvec_f32", out _, out _);
            _psoLinearMatvecFp16 = _ctx.CreatePipeline(_library, "linear_matvec_fp16", out _, out _);
            _psoLinearMatvecBf16 = _ctx.CreatePipeline(_library, "linear_matvec_bf16", out _, out _);
            _psoLinearMatvecQ8_0 = _ctx.CreatePipeline(_library, "linear_matvec_q8_0", out _, out _);
            _psoLinearMatvecQ4_0 = _ctx.CreatePipeline(_library, "linear_matvec_q4_0", out _, out _);
            _psoLinearMatvecQ4K = _ctx.CreatePipeline(_libraryMatvecQ4K, "linear_matvec_q4_k", out _, out _);
            _psoLinearMatvecQ5K = _ctx.CreatePipeline(_library, "linear_matvec_q5_k", out _, out _);
            _psoLinearMatvecQ6K = _ctx.CreatePipeline(_library, "linear_matvec_q6_k", out _, out _);
            _psoFusedGateUpSwigluQ4K = _ctx.CreatePipeline(_library, "fused_gate_up_swiglu_q4_k", out _, out _);

            _psoLinearGemmF32 = _ctx.CreatePipeline(_library, "linear_gemm_f32", out _, out _);
            _psoLinearGemmFp16 = _ctx.CreatePipeline(_library, "linear_gemm_fp16", out _, out _);
            _psoLinearGemmBf16 = _ctx.CreatePipeline(_library, "linear_gemm_bf16", out _, out _);
            _psoLinearGemmQ8_0 = _ctx.CreatePipeline(_library, "linear_gemm_q8_0", out _, out _);
            _psoLinearGemmQ4_0 = _ctx.CreatePipeline(_library, "linear_gemm_q4_0", out _, out _);
            _psoLinearGemmQ4K = _ctx.CreatePipeline(_library, "linear_gemm_q4_k", out _, out _);
            _psoLinearGemmQ5K = _ctx.CreatePipeline(_library, "linear_gemm_q5_k", out _, out _);
            _psoLinearGemmQ6K = _ctx.CreatePipeline(_library, "linear_gemm_q6_k", out _, out _);

            _psoLinearGemmF16TcF32 = _ctx.CreatePipeline(_library, "linear_gemm_f16tc_f32", out _, out _);
            _psoLinearGemmF16TcFp16 = _ctx.CreatePipeline(_library, "linear_gemm_f16tc_fp16", out _, out _);
            _psoLinearGemmF16TcBf16 = _ctx.CreatePipeline(_library, "linear_gemm_f16tc_bf16", out _, out _);
            _psoLinearGemmF16TcQ8_0 = _ctx.CreatePipeline(_library, "linear_gemm_f16tc_q8_0", out _, out _);
            _psoLinearGemmF16TcQ4_0 = _ctx.CreatePipeline(_library, "linear_gemm_f16tc_q4_0", out _, out _);
            _psoLinearGemmF16TcQ4K = _ctx.CreatePipeline(_library, "linear_gemm_f16tc_q4_k", out _, out _);

            _psoGqaPrepF32 = _ctx.CreatePipeline(_library, "gqa_prep_f32", out _, out _);
            _psoGqaPrepF16 = _ctx.CreatePipeline(_library, "gqa_prep_f16", out _, out _);
            _psoGqaBatchAttnF32 = _ctx.CreatePipeline(_library, "gqa_batch_attention_f32", out _, out _);
            _psoGqaBatchAttnF16 = _ctx.CreatePipeline(_library, "gqa_batch_attention_f16", out _, out _);
            _psoVecScale = _ctx.CreatePipeline(_library, "vec_scale_f32", out _, out _);
            _psoArgmax = _ctx.CreatePipeline(_library, "argmax_f32", out _, out _);
            _psoApplyGrammarBitmask = _ctx.CreatePipeline(_library, "apply_grammar_bitmask_f32", out _, out _);
            _psoKvStoreTq3 = _ctx.CreatePipeline(_library, "kv_cache_store_tq3_f32", out _, out _);
            _psoGqaDecodeTq3StreamK = _ctx.CreatePipeline(_library, "gqa_decode_tq3_lean_streamk", out _, out _);
            _psoLeanAttnMerge = _ctx.CreatePipeline(_library, "lean_attn_streamk_merge_f32", out _, out _);

            if (_ctx.SupportsMetal4 && !s_disableMpp)
            {
                try
                {
                    _libraryMpp = _ctx.CompileLibrary(MppMslSource, MetalDriver.LanguageVersion4_0);
                    _psoMppF32ToF16 = _ctx.CreatePipeline(_libraryMpp, "mpp_f32_to_f16", out _, out _);
                    _psoMppAddBiasV4 = _ctx.CreatePipeline(_libraryMpp, "mpp_add_bias_f32_v4", out _, out _);
                    _psoMppGemmQ4KF32X = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q4_k_f32x", out _, out _);
                    _psoMppGemmQ4KF16X = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q4_k_f16x", out _, out _);
                    _psoMppGemmQ4KF32XEpi = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q4_k_f32x_epi", out _, out _);
                    _psoMppGemmQ4KF16XEpi = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q4_k_f16x_epi", out _, out _);
                    _psoMppGemmQ5KF32X = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q5_k_f32x", out _, out _);
                    _psoMppGemmQ5KF16X = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q5_k_f16x", out _, out _);
                    _psoMppGemmQ5KF32XEpi = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q5_k_f32x_epi", out _, out _);
                    _psoMppGemmQ5KF16XEpi = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q5_k_f16x_epi", out _, out _);
                    _psoMppGemmQ8_0F32X = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q8_0_f32x", out _, out _);
                    _psoMppGemmQ8_0F16X = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q8_0_f16x", out _, out _);
                    _psoMppGemmQ8_0F32XEpi = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q8_0_f32x_epi", out _, out _);
                    _psoMppGemmQ8_0F16XEpi = _ctx.CreatePipeline(_libraryMpp, "mpp_gemm_q8_0_f16x_epi", out _, out _);
                }
                catch
                {
                    if (_psoMppGemmQ8_0F16XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ8_0F16XEpi);
                    if (_psoMppGemmQ8_0F32XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ8_0F32XEpi);
                    if (_psoMppGemmQ8_0F16X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ8_0F16X);
                    if (_psoMppGemmQ8_0F32X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ8_0F32X);
                    if (_psoMppGemmQ5KF16XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ5KF16XEpi);
                    if (_psoMppGemmQ5KF32XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ5KF32XEpi);
                    if (_psoMppGemmQ5KF16X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ5KF16X);
                    if (_psoMppGemmQ5KF32X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ5KF32X);
                    if (_psoMppGemmQ4KF16XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ4KF16XEpi);
                    if (_psoMppGemmQ4KF32XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ4KF32XEpi);
                    if (_psoMppGemmQ4KF16X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ4KF16X);
                    if (_psoMppGemmQ4KF32X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ4KF32X);
                    if (_psoMppAddBiasV4 != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppAddBiasV4);
                    if (_psoMppF32ToF16 != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppF32ToF16);
                    if (_libraryMpp != IntPtr.Zero) MetalDriver.ReleaseObject(_libraryMpp);
                    _psoMppF32ToF16 = _psoMppAddBiasV4 = _psoMppGemmQ4KF32X = _psoMppGemmQ4KF16X = _psoMppGemmQ4KF32XEpi = _psoMppGemmQ4KF16XEpi = _psoMppGemmQ5KF32X = _psoMppGemmQ5KF16X = _psoMppGemmQ5KF32XEpi = _psoMppGemmQ5KF16XEpi = _psoMppGemmQ8_0F32X = _psoMppGemmQ8_0F16X = _psoMppGemmQ8_0F32XEpi = _psoMppGemmQ8_0F16XEpi = _libraryMpp = IntPtr.Zero;
                }
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public static bool IsSupportedLinearType(GgufType type, int cols) => type switch
    {
        GgufType.F32 or GgufType.F16 or GgufType.BF16 => cols > 0,
        GgufType.Q8_0 or GgufType.Q4_0 => cols > 0 && (cols & 31) == 0,
        GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K => cols > 0 && (cols & 255) == 0,
        _ => false
    };

    // =========================================================================
    // Original Pointer-Resolved Public Kernel APIs (Batch & Standalone Safe)
    // =========================================================================

    public void RmsNorm(IntPtr xPtr, IntPtr weightPtr, IntPtr yPtr, uint rows, uint dim, float eps = 1e-5f)
    {
        var p = new RmsNormParams(rows, dim, eps);
        Span<(IntPtr, nuint, nuint)> b = [Bind(xPtr, 0), Bind(weightPtr, 1), Bind(yPtr, 2)];
        _ctx.DispatchCompute(_psoRmsNorm, MetalSize.Create1D(Math.Max(1u, rows)), MetalSize.Create1D(128), b, AsBytes(ref p), 3);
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
        _ctx.DispatchCompute(_psoGqaAttn, MetalSize.Create1D(Math.Max(1u, nHeadsQ)), MetalSize.Create1D(256), b, AsBytes(ref p), 4);
    }

    public void MatvecFp16(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => DispatchMatvec(_psoMatvecFp16, wPtr, xPtr, yPtr, rows, cols);

    public void MatvecBf16(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => DispatchMatvec(_psoMatvecBf16, wPtr, xPtr, yPtr, rows, cols);

    public void MatvecQ8_0(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => DispatchMatvec(_psoMatvecQ8_0, wPtr, xPtr, yPtr, rows, cols);

    public void MatvecQ4K(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => DispatchMatvec(_psoMatvecQ4K, wPtr, xPtr, yPtr, rows, cols);

    public void MatvecF32(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => LinearMatvec(GgufType.F32, BindSlice(wPtr), BindSlice(xPtr), _ctx.DummySlice, BindSlice(yPtr), rows, cols);

    public void MatvecQ4_0(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => LinearMatvec(GgufType.Q4_0, BindSlice(wPtr), BindSlice(xPtr), _ctx.DummySlice, BindSlice(yPtr), rows, cols);

    public void MatvecQ5K(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => LinearMatvec(GgufType.Q5_K, BindSlice(wPtr), BindSlice(xPtr), _ctx.DummySlice, BindSlice(yPtr), rows, cols);

    public void MatvecQ6K(IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
        => LinearMatvec(GgufType.Q6_K, BindSlice(wPtr), BindSlice(xPtr), _ctx.DummySlice, BindSlice(yPtr), rows, cols);

    public void Argmax(IntPtr logitsPtr, IntPtr outIdxPtr, uint count)
        => Argmax(BindSlice(logitsPtr), BindSlice(outIdxPtr), count);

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

    // =========================================================================
    // Zero-Lookup Pre-Resolved MetalBufferSlice Pipeline APIs (Qwen2MetalModel)
    // =========================================================================

    public void RmsNorm(MetalBufferSlice x, MetalBufferSlice weight, MetalBufferSlice y, uint rows, uint dim, float eps)
    {
        var p = new RmsNormParams(rows, dim, eps);
        Span<(IntPtr, nuint, nuint)> b = [x.Bind(0), weight.Bind(1), y.Bind(2)];
        _ctx.DispatchCompute(_psoRmsNorm, MetalSize.Create1D(Math.Max(1u, rows)), MetalSize.Create1D(128), b, AsBytes(ref p), 3);
    }

    public void Swiglu(MetalBufferSlice gate, MetalBufferSlice up, MetalBufferSlice dst, uint count)
    {
        uint tg = 128;
        uint groups = (count + tg - 1u) / tg;
        Span<(IntPtr, nuint, nuint)> b = [gate.Bind(0), up.Bind(1), dst.Bind(2)];
        _ctx.DispatchCompute(_psoSwiglu, MetalSize.Create1D(Math.Max(1u, groups)), MetalSize.Create1D(tg), b, AsBytes(ref count), 3);
    }

    public void FusedGateUpSwigluQ4K(MetalBufferSlice wGate, MetalBufferSlice wUp, MetalBufferSlice x, MetalBufferSlice y, uint rows, uint cols)
    {
        var p = new MatvecParams(rows, cols);
        const uint simdsPerGroup = 4u;
        const uint rowsPerGroup = simdsPerGroup * 2u;
        uint groups = (rows + rowsPerGroup - 1u) / rowsPerGroup;
        Span<(IntPtr, nuint, nuint)> b = [wGate.Bind(0), wUp.Bind(1), x.Bind(2), y.Bind(3)];
        _ctx.DispatchCompute(_psoFusedGateUpSwigluQ4K, MetalSize.Create1D(Math.Max(1u, groups)), MetalSize.Create1D(simdsPerGroup * 32u), b, AsBytes(ref p), 4);
    }

    public void LinearMatvec(
        GgufType type,
        MetalBufferSlice w,
        MetalBufferSlice x,
        MetalBufferSlice biasOrDummy,
        MetalBufferSlice y,
        uint rows,
        uint cols,
        bool hasBias = false,
        bool accumulate = false,
        float scale = 1.0f)
    {
        IntPtr pso = GetLinearMatvecPso(type, out uint rowsPerSimd);
        uint flags = (hasBias ? 1u : 0u) | (accumulate ? 2u : 0u);
        var p = new LinearMatvecParams(rows, cols, flags, scale);
        const uint simdsPerGroup = 4u;
        uint rowsPerGroup = simdsPerGroup * rowsPerSimd;
        uint groups = (rows + rowsPerGroup - 1u) / rowsPerGroup;
        MetalBufferSlice biasBind = hasBias && !biasOrDummy.IsEmpty ? biasOrDummy : _ctx.DummySlice;
        Span<(IntPtr, nuint, nuint)> b = [w.Bind(0), x.Bind(1), biasBind.Bind(2), y.Bind(3)];
        _ctx.DispatchCompute(pso, MetalSize.Create1D(Math.Max(1u, groups)), MetalSize.Create1D(simdsPerGroup * 32u), b, AsBytes(ref p), 4);
    }

    public void LinearGemm(
        GgufType type,
        MetalBufferSlice w,
        MetalBufferSlice xBatch,
        MetalBufferSlice biasOrDummy,
        MetalBufferSlice yBatch,
        uint m,
        uint rows,
        uint cols,
        bool hasBias = false,
        bool accumulate = false,
        float scale = 1.0f,
        bool useFp16TensorCore = false)
    {
        if (m == 1u)
        {
            LinearMatvec(type, w, xBatch, biasOrDummy, yBatch, rows, cols, hasBias, accumulate, scale);
            return;
        }

        uint flags = (hasBias ? 1u : 0u) | (accumulate ? 2u : 0u);
        var p = new LinearGemmParams(m, rows, cols, flags, scale);
        MetalBufferSlice biasBind = hasBias && !biasOrDummy.IsEmpty ? biasOrDummy : _ctx.DummySlice;
        Span<(IntPtr, nuint, nuint)> b = [w.Bind(0), xBatch.Bind(1), biasBind.Bind(2), yBatch.Bind(3)];

        if (useFp16TensorCore && !s_forceFp32Gemm && m >= 16u && (cols & 31u) == 0u)
        {
            bool fastNoEpi = !accumulate && scale == 1.0f && (!hasBias || (rows & 3u) == 0u);
            IntPtr psoMpp = type switch
            {
                GgufType.Q4_K when (cols & 255u) == 0u => fastNoEpi ? _psoMppGemmQ4KF32X : _psoMppGemmQ4KF32XEpi,
                GgufType.Q5_K when (cols & 255u) == 0u => fastNoEpi ? _psoMppGemmQ5KF32X : _psoMppGemmQ5KF32XEpi,
                GgufType.Q8_0 => fastNoEpi ? _psoMppGemmQ8_0F32X : _psoMppGemmQ8_0F32XEpi,
                _ => IntPtr.Zero
            };
            if (psoMpp != IntPtr.Zero)
            {
                _ctx.DispatchCompute(
                    psoMpp,
                    MetalSize.Create2D(Math.Max(1u, (rows + 127u) / 128u), Math.Max(1u, (m + 63u) / 64u)),
                    MetalSize.Create1D(128),
                    b,
                    AsBytes(ref p),
                    4);
                if (fastNoEpi && hasBias && !biasOrDummy.IsEmpty)
                {
                    var bp = new BiasParams(m, rows);
                    Span<(IntPtr, nuint, nuint)> bb = [yBatch.Bind(0), biasOrDummy.Bind(1)];
                    _ctx.DispatchCompute(_psoMppAddBiasV4, MetalSize.Create2D(Math.Max(1u, ((rows >> 2) + 31u) / 32u), m), MetalSize.Create1D(32), bb, AsBytes(ref bp), 2);
                }
                return;
            }

            IntPtr psoTc = GetLinearGemmF16TcPso(type);
            if (psoTc != IntPtr.Zero)
            {
                _ctx.DispatchCompute(
                    psoTc,
                    MetalSize.Create2D(Math.Max(1u, (rows + 63u) / 64u), Math.Max(1u, (m + 63u) / 64u)),
                    MetalSize.Create1D(128),
                    b,
                    AsBytes(ref p),
                    4);
                return;
            }
        }

        IntPtr pso = GetLinearGemmPso(type);
        _ctx.DispatchCompute(
            pso,
            MetalSize.Create2D(Math.Max(1u, (rows + 31u) / 32u), Math.Max(1u, (m + 31u) / 32u)),
            MetalSize.Create1D(128),
            b,
            AsBytes(ref p),
            4);
    }

    /// <summary>
    /// Converts FP32 activations to FP16 for high-throughput Metal 4 MPP matmul2d reuse (Q/K/V sharing).
    /// </summary>
    public void FloatToHalf(MetalBufferSlice src, MetalBufferSlice dst, uint count)
    {
        if (count == 0u || _psoMppF32ToF16 == IntPtr.Zero) return;
        var p = new CastParams(count);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1)];
        uint groups = Math.Max(1u, (((count + 3u) >> 2) + 255u) / 256u);
        _ctx.DispatchCompute(_psoMppF32ToF16, MetalSize.Create1D(groups), MetalSize.Create1D(256), b, AsBytes(ref p), 2);
    }

    /// <summary>
    /// Dispatches a Metal 4 MPP Neural Accelerator <c>matmul2d</c> GEMM reading pre-converted FP16 activations
    /// (<c>Q4_K</c> 15.2–16.3 TFLOPS sustained on Apple M6). Returns <c>false</c> if unavailable for the shape/type.
    /// </summary>
    public bool TryLinearGemmHalfX(
        GgufType type,
        MetalBufferSlice w,
        MetalBufferSlice xHalf,
        MetalBufferSlice biasOrDummy,
        MetalBufferSlice yBatch,
        uint m,
        uint rows,
        uint cols,
        bool hasBias = false,
        bool accumulate = false,
        float scale = 1.0f)
    {
        if (s_forceFp32Gemm || m < 16u || (cols & 31u) != 0u) return false;
        bool fastNoEpi = !accumulate && scale == 1.0f && (!hasBias || (rows & 3u) == 0u);
        IntPtr psoMpp = type switch
        {
            GgufType.Q4_K when (cols & 255u) == 0u => fastNoEpi ? _psoMppGemmQ4KF16X : _psoMppGemmQ4KF16XEpi,
            GgufType.Q5_K when (cols & 255u) == 0u => fastNoEpi ? _psoMppGemmQ5KF16X : _psoMppGemmQ5KF16XEpi,
            GgufType.Q8_0 => fastNoEpi ? _psoMppGemmQ8_0F16X : _psoMppGemmQ8_0F16XEpi,
            _ => IntPtr.Zero
        };
        if (psoMpp == IntPtr.Zero) return false;

        uint flags = (hasBias ? 1u : 0u) | (accumulate ? 2u : 0u);
        var p = new LinearGemmParams(m, rows, cols, flags, scale);
        MetalBufferSlice biasBind = hasBias && !biasOrDummy.IsEmpty ? biasOrDummy : _ctx.DummySlice;
        Span<(IntPtr, nuint, nuint)> b = [w.Bind(0), xHalf.Bind(1), biasBind.Bind(2), yBatch.Bind(3)];
        _ctx.DispatchCompute(
            psoMpp,
            MetalSize.Create2D(Math.Max(1u, (rows + 127u) / 128u), Math.Max(1u, (m + 63u) / 64u)),
            MetalSize.Create1D(128),
            b,
            AsBytes(ref p),
            4);
        if (fastNoEpi && hasBias && !biasOrDummy.IsEmpty)
        {
            var bp = new BiasParams(m, rows);
            Span<(IntPtr, nuint, nuint)> bb = [yBatch.Bind(0), biasOrDummy.Bind(1)];
            _ctx.DispatchCompute(_psoMppAddBiasV4, MetalSize.Create2D(Math.Max(1u, ((rows >> 2) + 31u) / 32u), m), MetalSize.Create1D(32), bb, AsBytes(ref bp), 2);
        }
        return true;
    }

    public void GqaPrep(
        bool fp16Kv,
        MetalBufferSlice q,
        MetalBufferSlice k,
        MetalBufferSlice v,
        MetalBufferSlice qNormOrDummy,
        MetalBufferSlice kNormOrDummy,
        MetalBufferSlice kCache,
        MetalBufferSlice vCache,
        uint nHeadsQ,
        uint nHeadsKv,
        uint headDim,
        uint rotaryDim,
        uint maxSeq,
        uint startPos,
        uint batchSize,
        bool hasQNorm,
        bool hasKNorm,
        bool neox,
        float eps,
        float theta)
    {
        uint flags = (hasQNorm ? 1u : 0u) | (hasKNorm ? 2u : 0u) | (neox ? 4u : 0u);
        var p = new GqaPrepParams(nHeadsQ, nHeadsKv, headDim, rotaryDim, maxSeq, startPos, batchSize, flags, eps, theta);
        MetalBufferSlice qn = hasQNorm && !qNormOrDummy.IsEmpty ? qNormOrDummy : _ctx.DummySlice;
        MetalBufferSlice kn = hasKNorm && !kNormOrDummy.IsEmpty ? kNormOrDummy : _ctx.DummySlice;
        Span<(IntPtr, nuint, nuint)> b = [q.Bind(0), k.Bind(1), v.Bind(2), qn.Bind(3), kn.Bind(4), kCache.Bind(5), vCache.Bind(6)];
        _ctx.DispatchCompute(
            fp16Kv ? _psoGqaPrepF16 : _psoGqaPrepF32,
            MetalSize.Create2D(Math.Max(1u, nHeadsQ + nHeadsKv), Math.Max(1u, batchSize)),
            MetalSize.Create1D(32),
            b,
            AsBytes(ref p),
            7);
    }

    public void GqaAttention(
        bool fp16Kv,
        MetalBufferSlice q,
        MetalBufferSlice kCache,
        MetalBufferSlice vCache,
        MetalBufferSlice dst,
        uint nHeadsQ,
        uint nHeadsKv,
        uint headDim,
        uint maxSeq,
        uint startPos,
        uint batchSize,
        uint slidingWindow,
        float scale)
    {
        var p = new GqaBatchAttnParams(nHeadsQ, nHeadsKv, headDim, maxSeq, startPos, batchSize, slidingWindow, scale);
        Span<(IntPtr, nuint, nuint)> b = [q.Bind(0), kCache.Bind(1), vCache.Bind(2), dst.Bind(3)];
        _ctx.DispatchCompute(
            fp16Kv ? _psoGqaBatchAttnF16 : _psoGqaBatchAttnF32,
            MetalSize.Create2D(Math.Max(1u, nHeadsQ), Math.Max(1u, batchSize)),
            MetalSize.Create1D(256),
            b,
            AsBytes(ref p),
            4);
    }

    public void VecScale(MetalBufferSlice dst, uint count, float scale)
    {
        var p = new VecScaleParams(count, scale);
        uint tg = 128;
        uint groups = (count + tg - 1u) / tg;
        Span<(IntPtr, nuint, nuint)> b = [dst.Bind(0)];
        _ctx.DispatchCompute(_psoVecScale, MetalSize.Create1D(Math.Max(1u, groups)), MetalSize.Create1D(tg), b, AsBytes(ref p), 1);
    }

    public void Argmax(MetalBufferSlice logits, MetalBufferSlice outIdx, uint count)
    {
        Span<(IntPtr, nuint, nuint)> b = [logits.Bind(0), outIdx.Bind(1)];
        _ctx.DispatchCompute(_psoArgmax, MetalSize.Create1D(1), MetalSize.Create1D(256), b, AsBytes(ref count), 2);
    }

    public void ApplyGrammarBitmask(MetalBufferSlice logits, MetalBufferSlice maskWords, uint vocabSize, uint baseOffset = 0u)
    {
        if (vocabSize == 0u) return;
        var p = new GrammarBitmaskParams(vocabSize, baseOffset);
        uint tg = 256u;
        uint groups = (vocabSize + tg - 1u) / tg;
        Span<(IntPtr, nuint, nuint)> b = [logits.Bind(0), maskWords.Bind(1)];
        _ctx.DispatchCompute(_psoApplyGrammarBitmask, MetalSize.Create1D(Math.Max(1u, groups)), MetalSize.Create1D(tg), b, AsBytes(ref p), 2);
    }

    private IntPtr GetLinearMatvecPso(GgufType type, out uint rowsPerSimd)
    {
        switch (type)
        {
            case GgufType.F32: rowsPerSimd = 2u; return _psoLinearMatvecF32;
            case GgufType.F16: rowsPerSimd = 2u; return _psoLinearMatvecFp16;
            case GgufType.BF16: rowsPerSimd = 2u; return _psoLinearMatvecBf16;
            case GgufType.Q8_0: rowsPerSimd = 2u; return _psoLinearMatvecQ8_0;
            case GgufType.Q4_0: rowsPerSimd = 2u; return _psoLinearMatvecQ4_0;
            case GgufType.Q4_K: rowsPerSimd = 4u; return _psoLinearMatvecQ4K;
            case GgufType.Q5_K: rowsPerSimd = 2u; return _psoLinearMatvecQ5K;
            case GgufType.Q6_K: rowsPerSimd = 4u; return _psoLinearMatvecQ6K;
            default: throw new NotSupportedException($"Unsupported Metal matvec quantization type: {type}.");
        }
    }

    private IntPtr GetLinearGemmPso(GgufType type) => type switch
    {
        GgufType.F32 => _psoLinearGemmF32,
        GgufType.F16 => _psoLinearGemmFp16,
        GgufType.BF16 => _psoLinearGemmBf16,
        GgufType.Q8_0 => _psoLinearGemmQ8_0,
        GgufType.Q4_0 => _psoLinearGemmQ4_0,
        GgufType.Q4_K => _psoLinearGemmQ4K,
        GgufType.Q5_K => _psoLinearGemmQ5K,
        GgufType.Q6_K => _psoLinearGemmQ6K,
        _ => throw new NotSupportedException($"Unsupported Metal batched GEMM quantization type: {type}.")
    };

    private IntPtr GetLinearGemmF16TcPso(GgufType type) => type switch
    {
        GgufType.F32 => _psoLinearGemmF16TcF32,
        GgufType.F16 => _psoLinearGemmF16TcFp16,
        GgufType.BF16 => _psoLinearGemmF16TcBf16,
        GgufType.Q8_0 => _psoLinearGemmF16TcQ8_0,
        GgufType.Q4_0 => _psoLinearGemmF16TcQ4_0,
        GgufType.Q4_K => _psoLinearGemmF16TcQ4K,
        _ => IntPtr.Zero
    };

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

    private MetalBufferSlice BindSlice(IntPtr umaPtr)
    {
        if (!_ctx.TryResolveBuffer(umaPtr, out IntPtr mtlBuf, out nuint off))
            throw new InvalidOperationException($"Pointer 0x{umaPtr:X} is not backed by a Metal shared buffer in this context.");
        return new MetalBufferSlice(mtlBuf, off, umaPtr, 16);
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

        MetalDriver.ReleaseObject(_psoLinearMatvecF32);
        MetalDriver.ReleaseObject(_psoLinearMatvecFp16);
        MetalDriver.ReleaseObject(_psoLinearMatvecBf16);
        MetalDriver.ReleaseObject(_psoLinearMatvecQ8_0);
        MetalDriver.ReleaseObject(_psoLinearMatvecQ4_0);
        MetalDriver.ReleaseObject(_psoLinearMatvecQ4K);
        MetalDriver.ReleaseObject(_psoLinearMatvecQ5K);
        MetalDriver.ReleaseObject(_psoLinearMatvecQ6K);
        MetalDriver.ReleaseObject(_psoFusedGateUpSwigluQ4K);

        MetalDriver.ReleaseObject(_psoLinearGemmF32);
        MetalDriver.ReleaseObject(_psoLinearGemmFp16);
        MetalDriver.ReleaseObject(_psoLinearGemmBf16);
        MetalDriver.ReleaseObject(_psoLinearGemmQ8_0);
        MetalDriver.ReleaseObject(_psoLinearGemmQ4_0);
        MetalDriver.ReleaseObject(_psoLinearGemmQ4K);
        MetalDriver.ReleaseObject(_psoLinearGemmQ5K);
        MetalDriver.ReleaseObject(_psoLinearGemmQ6K);

        MetalDriver.ReleaseObject(_psoLinearGemmF16TcF32);
        MetalDriver.ReleaseObject(_psoLinearGemmF16TcFp16);
        MetalDriver.ReleaseObject(_psoLinearGemmF16TcBf16);
        MetalDriver.ReleaseObject(_psoLinearGemmF16TcQ8_0);
        MetalDriver.ReleaseObject(_psoLinearGemmF16TcQ4_0);
        MetalDriver.ReleaseObject(_psoLinearGemmF16TcQ4K);

        MetalDriver.ReleaseObject(_psoGqaPrepF32);
        MetalDriver.ReleaseObject(_psoGqaPrepF16);
        MetalDriver.ReleaseObject(_psoGqaBatchAttnF32);
        MetalDriver.ReleaseObject(_psoGqaBatchAttnF16);
        MetalDriver.ReleaseObject(_psoVecScale);
        MetalDriver.ReleaseObject(_psoArgmax);
        MetalDriver.ReleaseObject(_psoApplyGrammarBitmask);
        MetalDriver.ReleaseObject(_psoKvStoreTq3);
        MetalDriver.ReleaseObject(_psoGqaDecodeTq3StreamK);
        MetalDriver.ReleaseObject(_psoLeanAttnMerge);

        if (_psoMppGemmQ8_0F16XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ8_0F16XEpi);
        if (_psoMppGemmQ8_0F32XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ8_0F32XEpi);
        if (_psoMppGemmQ8_0F16X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ8_0F16X);
        if (_psoMppGemmQ8_0F32X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ8_0F32X);
        if (_psoMppGemmQ5KF16XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ5KF16XEpi);
        if (_psoMppGemmQ5KF32XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ5KF32XEpi);
        if (_psoMppGemmQ5KF16X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ5KF16X);
        if (_psoMppGemmQ5KF32X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ5KF32X);
        if (_psoMppGemmQ4KF16XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ4KF16XEpi);
        if (_psoMppGemmQ4KF32XEpi != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ4KF32XEpi);
        if (_psoMppGemmQ4KF16X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ4KF16X);
        if (_psoMppGemmQ4KF32X != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppGemmQ4KF32X);
        if (_psoMppAddBiasV4 != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppAddBiasV4);
        if (_psoMppF32ToF16 != IntPtr.Zero) MetalDriver.ReleaseObject(_psoMppF32ToF16);
        if (_libraryMpp != IntPtr.Zero) MetalDriver.ReleaseObject(_libraryMpp);

        MetalDriver.ReleaseObject(_libraryMatvecQ4K);
        MetalDriver.ReleaseObject(_libraryRmsNorm);
        MetalDriver.ReleaseObject(_library);
    }

    [StructLayout(LayoutKind.Sequential)] private readonly record struct CastParams(uint Count);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct BiasParams(uint M, uint N);

    [StructLayout(LayoutKind.Sequential)] private readonly record struct RmsNormParams(uint Rows, uint Dim, float Eps);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct RopeParams(uint NHeads, uint HeadDim, uint RotaryDim, uint Pos, float Theta, uint Neox);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct KvUpdateParams(uint NHeadsKv, uint HeadDim, uint MaxSeq, uint Pos);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct GqaAttnParams(uint NHeadsQ, uint NHeadsKv, uint HeadDim, uint MaxSeq, uint SeqLen, float Scale);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct MatvecParams(uint Rows, uint Cols);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct GemmParams(uint M, uint N, uint K);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct LinearMatvecParams(uint Rows, uint Cols, uint Flags, float Scale);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct LinearGemmParams(uint M, uint Rows, uint Cols, uint Flags, float Scale);
    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct GqaPrepParams(
        uint NHeadsQ, uint NHeadsKv, uint HeadDim, uint RotaryDim, uint MaxSeq, uint StartPos, uint BatchSize, uint Flags, float Eps, float Theta);
    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct GqaBatchAttnParams(
        uint NHeadsQ, uint NHeadsKv, uint HeadDim, uint MaxSeq, uint StartPos, uint BatchSize, uint Window, float Scale);
    public void KvCacheStoreTq3(IntPtr kInPtr, IntPtr vInPtr, IntPtr kOutPtr, IntPtr vOutPtr, uint nHeadsKv, uint pos, uint maxSeq, uint seed = 0x51A7C0DEu)
    {
        var p = new Tq3StoreParams(nHeadsKv, pos, maxSeq, seed);
        Span<(IntPtr, nuint, nuint)> b = [Bind(kInPtr, 0), Bind(vInPtr, 1), Bind(kOutPtr, 2), Bind(vOutPtr, 3)];
        _ctx.DispatchCompute(_psoKvStoreTq3, MetalSize.Create1D(Math.Max(1u, nHeadsKv)), MetalSize.Create1D(64), b, AsBytes(ref p), 4);
    }

    public void GqaDecodeTq3LeanStreamK(IntPtr qPtr, IntPtr kPoolPtr, IntPtr vPoolPtr, IntPtr partialMPtr, IntPtr partialLPtr, IntPtr partialOPtr, uint nHeadsQ, uint nHeadsKv, uint seqLen, uint maxSeq, uint numSplits, float scale, uint seed = 0x51A7C0DEu)
    {
        var p = new Tq3StreamKParams(nHeadsQ, nHeadsKv, seqLen, maxSeq, numSplits, seed, scale);
        Span<(IntPtr, nuint, nuint)> b = [Bind(qPtr, 0), Bind(kPoolPtr, 1), Bind(vPoolPtr, 2), Bind(partialMPtr, 3), Bind(partialLPtr, 4), Bind(partialOPtr, 5)];
        _ctx.DispatchCompute(_psoGqaDecodeTq3StreamK, new MetalSize(Math.Max(1u, nHeadsQ), Math.Max(1u, numSplits), 1), MetalSize.Create1D(64), b, AsBytes(ref p), 6);
    }

    public void LeanAttnStreamKMerge(IntPtr partialMPtr, IntPtr partialLPtr, IntPtr partialOPtr, IntPtr outPtr, uint nHeadsQ, uint nHeadsKv, uint numSplits, bool applyInverseFwht = true, uint seed = 0x51A7C0DEu)
    {
        var p = new LeanMergeParams(nHeadsQ, nHeadsKv, numSplits, seed, applyInverseFwht ? 1u : 0u);
        Span<(IntPtr, nuint, nuint)> b = [Bind(partialMPtr, 0), Bind(partialLPtr, 1), Bind(partialOPtr, 2), Bind(outPtr, 3)];
        _ctx.DispatchCompute(_psoLeanAttnMerge, MetalSize.Create1D(Math.Max(1u, nHeadsQ)), MetalSize.Create1D(64), b, AsBytes(ref p), 4);
    }

    [StructLayout(LayoutKind.Sequential)] private readonly record struct VecScaleParams(uint Count, float Scale);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct GrammarBitmaskParams(uint VocabSize, uint BaseOffset);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct Tq3StoreParams(uint NHeadsKv, uint Pos, uint MaxSeq, uint Seed);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct Tq3StreamKParams(uint NHeadsQ, uint NHeadsKv, uint SeqLen, uint MaxSeq, uint NumSplits, uint Seed, float Scale);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct LeanMergeParams(uint NHeadsQ, uint NHeadsKv, uint NumSplits, uint Seed, uint ApplyInverseFwht);
}
