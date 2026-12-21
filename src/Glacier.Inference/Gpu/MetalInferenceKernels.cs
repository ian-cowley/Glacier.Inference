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

        // 5. GQA decode attention: 1 threadgroup (1 simdgroup = 32 lanes) per Q head, online softmax.
        kernel void gqa_decode_attention_f32(
            device const float* q [[buffer(0)]],
            device const float* kCache [[buffer(1)]],
            device const float* vCache [[buffer(2)]],
            device float* out [[buffer(3)]],
            constant GqaAttnParams& p [[buffer(4)]],
            uint h [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            if (h >= p.nHeadsQ || p.nHeadsKv == 0u || p.nHeadsQ < p.nHeadsKv || p.headDim > 256u) return;
            uint headsPerKv = p.nHeadsQ / p.nHeadsKv;
            uint hKv = h / headsPerKv;

            device const float* qPtr = q + ulong(h) * p.headDim;
            device const float* kBase = kCache + ulong(hKv) * p.maxSeq * p.headDim;
            device const float* vBase = vCache + ulong(hKv) * p.maxSeq * p.headDim;
            device float* oPtr = out + ulong(h) * p.headDim;

            float qReg[8];
            float oReg[8];
            for (uint r = 0; r < 8u; ++r) {
                uint d = lane + r * 32u;
                qReg[r] = (d < p.headDim) ? qPtr[d] : 0.0f;
                oReg[r] = 0.0f;
            }

            float mPrev = -INFINITY;
            float lPrev = 0.0f;
            for (uint t = 0; t < p.seqLen; ++t) {
                device const float* kPtr = kBase + ulong(t) * p.headDim;
                float partial = 0.0f;
                for (uint r = 0; r < 8u; ++r) {
                    uint d = lane + r * 32u;
                    if (d < p.headDim) partial = fma(qReg[r], kPtr[d], partial);
                }
                float score = simd_sum(partial) * p.scale;

                float mNew = fmax(mPrev, score);
                bool prevNegInf = (!isfinite(mPrev) && mPrev < 0.0f);
                bool newNegInf = (!isfinite(mNew) && mNew < 0.0f);
                bool scoreNegInf = (!isfinite(score) && score < 0.0f);
                float alpha = (prevNegInf || newNegInf) ? 0.0f : exp(mPrev - mNew);
                float w = (scoreNegInf || newNegInf) ? 0.0f : exp(score - mNew);
                lPrev = lPrev * alpha + w;
                mPrev = mNew;

                device const float* vPtr = vBase + ulong(t) * p.headDim;
                for (uint r = 0; r < 8u; ++r) {
                    uint d = lane + r * 32u;
                    if (d < p.headDim) oReg[r] = fma(w, vPtr[d], oReg[r] * alpha);
                }
            }

            float invL = (lPrev > 0.0f) ? (1.0f / lPrev) : 0.0f;
            for (uint r = 0; r < 8u; ++r) {
                uint d = lane + r * 32u;
                if (d < p.headDim) oPtr[d] = oReg[r] * invL;
            }
        }

        // 6. FP16 weight matvec: 1 simdgroup (32 lanes) per output row.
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
            uint row = tgid * numSimds + simdId;
            if (row >= p.rows) return;
            device const half* wRow = W + ulong(row) * p.cols;
            float acc = 0.0f;
            for (uint c = lane; c < p.cols; c += 32u) {
                acc = fma(float(wRow[c]), x[c], acc);
            }
            float sum = simd_sum(acc);
            if (lane == 0u) y[row] = sum;
        }

        // 7. BF16 weight matvec (portable ushort IEEE decode).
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
            uint row = tgid * numSimds + simdId;
            if (row >= p.rows) return;
            device const ushort* wRow = W + ulong(row) * p.cols;
            float acc = 0.0f;
            for (uint c = lane; c < p.cols; c += 32u) {
                acc = fma(bf16_to_f32(wRow[c]), x[c], acc);
            }
            float sum = simd_sum(acc);
            if (lane == 0u) y[row] = sum;
        }

        // 8. GGML Q8_0 matvec (34 bytes per 32-element block — byte-safe for Metal alignment).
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
            uint row = tgid * numSimds + simdId;
            if (row >= p.rows) return;
            uint nb = p.cols / 32u;
            ulong rowBytes = ulong(nb) * 34ul;
            device const uchar* wRow = W + ulong(row) * rowBytes;

            float acc = 0.0f;
            for (uint b = 0; b < nb; ++b) {
                device const uchar* blk = wRow + ulong(b) * 34ul;
                ushort dBits = ushort(blk[0]) | (ushort(blk[1]) << 8);
                float d = float(as_type<half>(dBits));
                float q = float(as_type<char>(blk[2u + lane]));
                acc = fma(d * q, x[b * 32u + lane], acc);
            }
            float sum = simd_sum(acc);
            if (lane == 0u) y[row] = sum;
        }

        // 9. GGML Q4_K matvec (144 bytes per 256-element super-block).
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
            uint row = tgid * numSimds + simdId;
            if (row >= p.rows) return;
            uint nb = p.cols / 256u;
            ulong rowBytes = ulong(nb) * 144ul;
            device const uchar* wRow = W + ulong(row) * rowBytes;

            float acc = 0.0f;
            for (uint b = 0; b < nb; ++b) {
                device const uchar* blk = wRow + ulong(b) * 144ul;
                ushort dBits = ushort(blk[0]) | (ushort(blk[1]) << 8);
                ushort mBits = ushort(blk[2]) | (ushort(blk[3]) << 8);
                float d = float(as_type<half>(dBits));
                float dmin = float(as_type<half>(mBits));
                device const uchar* scales = blk + 4u;
                device const uchar* qs = blk + 16u;
                device const float* xBlk = x + b * 256u;

                uint isIdx = 0u;
                for (uint j = 0u; j < 256u; j += 64u) {
                    uchar sc0, m0, sc1, m1;
                    get_scale_min_k4(isIdx, scales, sc0, m0);
                    get_scale_min_k4(isIdx + 1u, scales, sc1, m1);

                    float d1 = d * float(sc0);
                    float min1 = dmin * float(m0);
                    float d2 = d * float(sc1);
                    float min2 = dmin * float(m1);

                    uchar qb = qs[(j >> 1) + lane];
                    float w1 = d1 * float(qb & 0x0Fu) - min1;
                    float w2 = d2 * float(qb >> 4) - min2;
                    acc = fma(w1, xBlk[j + lane], acc);
                    acc = fma(w2, xBlk[j + 32u + lane], acc);
                    isIdx += 2u;
                }
            }
            float sum = simd_sum(acc);
            if (lane == 0u) y[row] = sum;
        }

        // 10. Tiled simdgroup_matrix<half, 8, 8> GEMM with FP32 accumulator (32x32 tile, 4 simdgroups = 128 threads).
        kernel void gemm_f16_simdgroup_f32(
            device const half* A [[buffer(0)]],
            device const half* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& p [[buffer(3)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            constexpr uint BM = 32u;
            constexpr uint BN = 32u;
            constexpr uint BK = 16u;
            threadgroup half As[32u * 16u];
            threadgroup half Bs[16u * 32u];
            threadgroup float Cs[32u * 32u];

            simdgroup_matrix<float, 8, 8> acc[2][2];
            for (uint ti = 0; ti < 2u; ++ti)
                for (uint tj = 0; tj < 2u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            uint sgRow = (simdId >> 1) * 16u;
            uint sgCol = (simdId & 1u) * 16u;

            for (uint kBase = 0; kBase < p.K; kBase += BK) {
                for (uint idx = tidLinear; idx < BM * BK; idx += 128u) {
                    uint r = idx / BK;
                    uint c = idx % BK;
                    uint gr = blockRow + r;
                    uint gc = kBase + c;
                    As[idx] = (gr < p.M && gc < p.K) ? A[ulong(gr) * p.K + gc] : half(0.0h);
                }
                for (uint idx = tidLinear; idx < BK * BN; idx += 128u) {
                    uint r = idx / BN;
                    uint c = idx % BN;
                    uint gr = kBase + r;
                    uint gc = blockCol + c;
                    Bs[idx] = (gr < p.K && gc < p.N) ? B[ulong(gr) * p.N + gc] : half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> fragA[2];
                    simdgroup_matrix<half, 8, 8> fragB[2];
                    for (uint ti = 0; ti < 2u; ++ti)
                        simdgroup_load(fragA[ti], &As[(sgRow + ti * 8u) * BK + kk], BK);
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_load(fragB[tj], &Bs[kk * BN + sgCol + tj * 8u], BN);
                    for (uint ti = 0; ti < 2u; ++ti)
                        for (uint tj = 0; tj < 2u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint ti = 0; ti < 2u; ++ti)
                for (uint tj = 0; tj < 2u; ++tj)
                    simdgroup_store(acc[ti][tj], &Cs[(sgRow + ti * 8u) * BN + sgCol + tj * 8u], BN);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tidLinear; idx < BM * BN; idx += 128u) {
                uint r = idx / BN;
                uint c = idx % BN;
                uint gr = blockRow + r;
                uint gc = blockCol + c;
                if (gr < p.M && gc < p.N) {
                    C[ulong(gr) * p.N + gc] = Cs[idx];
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
        _ctx.DispatchCompute(_psoGqaAttn, MetalSize.Create1D(nHeadsQ), MetalSize.Create1D(32), b, AsBytes(ref p), 4);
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
            MetalSize.Create2D((n + 31u) / 32u, (m + 31u) / 32u),
            MetalSize.Create1D(128),
            b,
            AsBytes(ref p),
            3);
    }

    private void DispatchMatvec(IntPtr pso, IntPtr wPtr, IntPtr xPtr, IntPtr yPtr, uint rows, uint cols)
    {
        var p = new MatvecParams(rows, cols);
        const uint simdsPerGroup = 4;
        uint groups = (rows + simdsPerGroup - 1u) / simdsPerGroup;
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
