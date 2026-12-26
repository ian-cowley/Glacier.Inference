namespace Glacier.Inference.Gpu;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using Glacier.Inference.Quant;

/// <summary>
/// Milestone I3 (Research #7): Bare-metal CUDA <c>SageAttention2++</c> SmoothK INT8 <c>dp4a</c> + SmoothV
/// quantized GQA prefill attention runner (<c>arXiv:2411.10958</c>).
/// <para>
/// Applies per-head channel-mean centering (<c>SmoothK</c> and <c>SmoothV</c>), quantizes <c>Q</c> and centered <c>K</c>
/// to symmetric per-token INT8 on GPU, computes <c>QK^T</c> using hardware <c>__dp4a</c> (4x INT8 ops/instruction),
/// accumulates centered <c>V</c> via online softmax in FP32, and restores <c>mu_V</c> once per output row.
/// </para>
/// </summary>
public sealed unsafe class CudaSageAttention2 : IDisposable
{
    private readonly GpuContext _gpu;
    private IntPtr _module;
    private IntPtr _fnQuantQ;
    private IntPtr _fnSmoothQuantK;
    private IntPtr _fnPrefillDp4a;
    private bool _disposed;

    public CudaSageAttention2(GpuContext gpu)
    {
        ArgumentNullException.ThrowIfNull(gpu);
        _gpu = gpu;
        _gpu.MakeCurrent();

        byte[] cubin = KernelCompiler.GetOrCompileKernels(_gpu.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out _module, cubin), "ModuleLoadData(CudaSageAttention2)");
        try
        {
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnQuantQ, _module, "sage_attn2_quant_q_int8_kernel"), "ModuleGetFunction(sage_attn2_quant_q_int8_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSmoothQuantK, _module, "sage_attn2_smooth_quant_k_int8_kernel"), "ModuleGetFunction(sage_attn2_smooth_quant_k_int8_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPrefillDp4a, _module, "sage_attn2_prefill_int8_dp4a_kernel"), "ModuleGetFunction(sage_attn2_prefill_int8_dp4a_kernel)");
        }
        catch
        {
            if (_module != IntPtr.Zero) { CuDriver.ModuleUnload(_module); _module = IntPtr.Zero; }
            throw;
        }
    }

    /// <summary>
    /// Executes GPU SageAttention2++ SmoothK INT8 <c>dp4a</c> + SmoothV prefill attention over
    /// <c>Q [seqQ, nHeadsQ, headDim]</c>, <c>K [seqK, nHeadsKv, headDim]</c>, <c>V [seqK, nHeadsKv, headDim]</c>.
    /// </summary>
    public void ForwardPrefill(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        Span<float> output,
        int seqQ,
        int seqK,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        bool causal = true,
        int queryOffset = 0,
        float attnScale = float.NaN,
        bool smoothK = true,
        bool smoothV = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seqQ);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seqK);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nHeadsQ);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nHeadsKv);
        if (nHeadsQ % nHeadsKv != 0)
            throw new ArgumentException($"nHeadsQ ({nHeadsQ}) must be divisible by nHeadsKv ({nHeadsKv}).");
        if (headDim <= 0 || headDim > 512 || (headDim & 3) != 0)
            throw new ArgumentException($"headDim ({headDim}) must be a multiple of 4 in [4, 512].", nameof(headDim));

        int qCount = checked(seqQ * nHeadsQ * headDim);
        int kvCount = checked(seqK * nHeadsKv * headDim);
        if (q.Length < qCount) throw new ArgumentException("Q span too small.", nameof(q));
        if (k.Length < kvCount) throw new ArgumentException("K span too small.", nameof(k));
        if (v.Length < kvCount) throw new ArgumentException("V span too small.", nameof(v));
        if (output.Length < qCount) throw new ArgumentException("Output span too small.", nameof(output));

        float scale = float.IsNaN(attnScale) ? (1.0f / MathF.Sqrt(headDim)) : attnScale;
        int kvHeadStride = nHeadsKv * headDim;
        int words = headDim >> 2;

        // Compute SmoothK channel means mu_K[hkv, d] and SmoothV centered V + mu_V[hkv, d]
        float[]? muKArr = smoothK ? ArrayPool<float>.Shared.Rent(kvHeadStride) : null;
        float[]? muVArr = smoothV ? ArrayPool<float>.Shared.Rent(kvHeadStride) : null;
        float[]? vCenteredArr = smoothV ? ArrayPool<float>.Shared.Rent(kvCount) : null;

        IntPtr dQ = IntPtr.Zero, dK = IntPtr.Zero, dV = IntPtr.Zero, dOut = IntPtr.Zero;
        IntPtr dQPacked = IntPtr.Zero, dQScales = IntPtr.Zero;
        IntPtr dKPacked = IntPtr.Zero, dKScales = IntPtr.Zero;
        IntPtr dMuK = IntPtr.Zero, dMuV = IntPtr.Zero;

        try
        {
            if (smoothK)
            {
                Array.Clear(muKArr!, 0, kvHeadStride);
                float invSeqK = 1.0f / seqK;
                for (int t = 0; t < seqK; t++)
                {
                    int rowOff = t * kvHeadStride;
                    for (int i = 0; i < kvHeadStride; i++) muKArr![i] += k[rowOff + i];
                }
                for (int i = 0; i < kvHeadStride; i++) muKArr![i] *= invSeqK;
            }

            if (smoothV)
            {
                Array.Clear(muVArr!, 0, kvHeadStride);
                float invSeqK = 1.0f / seqK;
                for (int t = 0; t < seqK; t++)
                {
                    int rowOff = t * kvHeadStride;
                    for (int i = 0; i < kvHeadStride; i++) muVArr![i] += v[rowOff + i];
                }
                for (int i = 0; i < kvHeadStride; i++) muVArr![i] *= invSeqK;

                for (int t = 0; t < seqK; t++)
                {
                    int rowOff = t * kvHeadStride;
                    for (int i = 0; i < kvHeadStride; i++)
                        vCenteredArr![rowOff + i] = v[rowOff + i] - muVArr![i];
                }
            }

            _gpu.MakeCurrent();

            dQ = _gpu.AllocateDevice((nuint)((long)qCount * sizeof(float)));
            dK = _gpu.AllocateDevice((nuint)((long)kvCount * sizeof(float)));
            dV = _gpu.AllocateDevice((nuint)((long)kvCount * sizeof(float)));
            dOut = _gpu.AllocateDevice((nuint)((long)qCount * sizeof(float)));
            dQPacked = _gpu.AllocateDevice((nuint)((long)seqQ * nHeadsQ * words * sizeof(int)));
            dQScales = _gpu.AllocateDevice((nuint)((long)seqQ * nHeadsQ * sizeof(float)));
            dKPacked = _gpu.AllocateDevice((nuint)((long)seqK * nHeadsKv * words * sizeof(int)));
            dKScales = _gpu.AllocateDevice((nuint)((long)seqK * nHeadsKv * sizeof(float)));

            fixed (float* pQ = q) _gpu.CopyToDevice(dQ, (IntPtr)pQ, (nuint)((long)qCount * sizeof(float)));
            fixed (float* pK = k) _gpu.CopyToDevice(dK, (IntPtr)pK, (nuint)((long)kvCount * sizeof(float)));
            if (smoothV)
            {
                fixed (float* pV = vCenteredArr) _gpu.CopyToDevice(dV, (IntPtr)pV, (nuint)((long)kvCount * sizeof(float)));
                dMuV = _gpu.AllocateDevice((nuint)((long)kvHeadStride * sizeof(float)));
                fixed (float* pMuV = muVArr) _gpu.CopyToDevice(dMuV, (IntPtr)pMuV, (nuint)((long)kvHeadStride * sizeof(float)));
            }
            else
            {
                fixed (float* pV = v) _gpu.CopyToDevice(dV, (IntPtr)pV, (nuint)((long)kvCount * sizeof(float)));
            }

            if (smoothK)
            {
                dMuK = _gpu.AllocateDevice((nuint)((long)kvHeadStride * sizeof(float)));
                fixed (float* pMuK = muKArr) _gpu.CopyToDevice(dMuK, (IntPtr)pMuK, (nuint)((long)kvHeadStride * sizeof(float)));
            }

            // 1. Quantize Q to packed INT8
            void** pQArgs = stackalloc void*[6];
            pQArgs[0] = &dQ;
            pQArgs[1] = &dQPacked;
            pQArgs[2] = &dQScales;
            pQArgs[3] = &seqQ;
            pQArgs[4] = &nHeadsQ;
            pQArgs[5] = &headDim;
            CuDriver.Check(CuDriver.LaunchKernel(
                _fnQuantQ, (uint)seqQ, (uint)nHeadsQ, 1, 32u, 1, 1, 0, IntPtr.Zero, (IntPtr)pQArgs, IntPtr.Zero),
                "LaunchKernel(sage_attn2_quant_q_int8_kernel)");

            // 2. SmoothK subtract + quantize K to packed INT8
            void** pKArgs = stackalloc void*[7];
            pKArgs[0] = &dK;
            pKArgs[1] = &dMuK;
            pKArgs[2] = &dKPacked;
            pKArgs[3] = &dKScales;
            pKArgs[4] = &seqK;
            pKArgs[5] = &nHeadsKv;
            pKArgs[6] = &headDim;
            CuDriver.Check(CuDriver.LaunchKernel(
                _fnSmoothQuantK, (uint)seqK, (uint)nHeadsKv, 1, 32u, 1, 1, 0, IntPtr.Zero, (IntPtr)pKArgs, IntPtr.Zero),
                "LaunchKernel(sage_attn2_smooth_quant_k_int8_kernel)");

            // 3. Hardware dp4a INT8 QK^T + online softmax + SmoothV accumulation + mu_V restore
            int causalInt = causal ? 1 : 0;
            void** pAttnArgs = stackalloc void*[15];
            pAttnArgs[0] = &dQPacked;
            pAttnArgs[1] = &dQScales;
            pAttnArgs[2] = &dKPacked;
            pAttnArgs[3] = &dKScales;
            pAttnArgs[4] = &dV;
            pAttnArgs[5] = &dMuV;
            pAttnArgs[6] = &dOut;
            pAttnArgs[7] = &seqQ;
            pAttnArgs[8] = &seqK;
            pAttnArgs[9] = &nHeadsQ;
            pAttnArgs[10] = &nHeadsKv;
            pAttnArgs[11] = &headDim;
            pAttnArgs[12] = &causalInt;
            pAttnArgs[13] = &queryOffset;
            pAttnArgs[14] = &scale;
            CuDriver.Check(CuDriver.LaunchKernel(
                _fnPrefillDp4a, (uint)seqQ, (uint)nHeadsQ, 1, 128u, 1, 1, 0, IntPtr.Zero, (IntPtr)pAttnArgs, IntPtr.Zero),
                "LaunchKernel(sage_attn2_prefill_int8_dp4a_kernel)");

            _gpu.Synchronize();
            fixed (float* pOut = output)
            {
                _gpu.CopyToHost((IntPtr)pOut, dOut, (nuint)((long)qCount * sizeof(float)));
            }
        }
        finally
        {
            if (dQ != IntPtr.Zero) _gpu.FreeDevice(dQ);
            if (dK != IntPtr.Zero) _gpu.FreeDevice(dK);
            if (dV != IntPtr.Zero) _gpu.FreeDevice(dV);
            if (dOut != IntPtr.Zero) _gpu.FreeDevice(dOut);
            if (dQPacked != IntPtr.Zero) _gpu.FreeDevice(dQPacked);
            if (dQScales != IntPtr.Zero) _gpu.FreeDevice(dQScales);
            if (dKPacked != IntPtr.Zero) _gpu.FreeDevice(dKPacked);
            if (dKScales != IntPtr.Zero) _gpu.FreeDevice(dKScales);
            if (dMuK != IntPtr.Zero) _gpu.FreeDevice(dMuK);
            if (dMuV != IntPtr.Zero) _gpu.FreeDevice(dMuV);
            if (muKArr != null) ArrayPool<float>.Shared.Return(muKArr);
            if (muVArr != null) ArrayPool<float>.Shared.Return(muVArr);
            if (vCenteredArr != null) ArrayPool<float>.Shared.Return(vCenteredArr);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_module != IntPtr.Zero)
        {
            _gpu.MakeCurrent();
            CuDriver.ModuleUnload(_module);
            _module = IntPtr.Zero;
        }
    }
}
