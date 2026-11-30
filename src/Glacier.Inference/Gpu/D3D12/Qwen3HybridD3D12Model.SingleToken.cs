#if !ANDROID
namespace Glacier.Inference.Gpu.D3D12;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Vortice.Direct3D12;

public sealed unsafe partial class Qwen3HybridD3D12Model
{
    private void DispatchGemv(
        ID3D12GraphicsCommandList cmdList,
        GgufType type,
        ID3D12Resource y,
        ID3D12Resource x,
        ulong wGpuVirtualAddress,
        int k_cols,
        int m_rows)
        => DispatchGemvBias(cmdList, type, y, x, wGpuVirtualAddress, k_cols, m_rows, null);

    private void DispatchGemvBias(
        ID3D12GraphicsCommandList cmdList,
        GgufType type,
        ID3D12Resource y,
        ID3D12Resource x,
        ulong wGpuVirtualAddress,
        int k_cols,
        int m_rows,
        ID3D12Resource? bias = null)
    {
        cmdList.SetComputeRootSignature(_sigGemv);
        var pso = type switch
        {
            GgufType.Q4_K => _psoGemvQ4K,
            GgufType.Q5_K => _psoGemvQ5K,
            GgufType.Q6_K => _psoGemvQ6K,
            GgufType.Q3_K => _psoGemvQ3K,
            GgufType.Q4_0 => _psoGemvQ4_0,
            GgufType.Q5_0 => _psoGemvQ5_0,
            GgufType.Q8_0 => _psoGemvQ8_0,
            GgufType.Q2_K => _psoGemvQ2_K,
            GgufType.Q2_0 => _psoGemvQ2_0,
            GgufType.GgmlQ2_0 => _psoGemvGgmlQ2_0,
            GgufType.IQ2_XXS => _psoGemvIQ2_XXS,
            GgufType.IQ2_XS => _psoGemvIQ2_XS,
            GgufType.IQ2_S => _psoGemvIQ2_S,
            GgufType.IQ3_XXS => _psoGemvIQ3_XXS,
            GgufType.IQ4_NL => _psoGemvIQ4_NL,
            GgufType.IQ4_XS => _psoGemvIQ4_XS,
            GgufType.MXFP4 => _psoGemvMXFP4,
            GgufType.IQ3_S => _psoGemvIQ3_S,
            GgufType.Ternary_1_58 or GgufType.PQ2_0 => _psoGemvTernary,
            GgufType.BF16 => _psoGemvBf16,
            GgufType.F32 => _psoGemvFp32,
            _ => throw new NotSupportedException($"Direct3D 12 hybrid GEMV does not support tensor quantization type {type}.")
        };
        cmdList.SetPipelineState(pso);

        cmdList.SetComputeRootShaderResourceView(1, wGpuVirtualAddress);
        cmdList.SetComputeRootShaderResourceView(2, bias?.GPUVirtualAddress ?? _ctx.DummyBuffer.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(3, x.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(4, _ctx.DummyBuffer.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(5, y.GPUVirtualAddress);

        const int chunkSize = D3D12TensorAlign.GemvChunkRows;
        uint* pConsts = stackalloc uint[6];
        pConsts[0] = (uint)k_cols;
        pConsts[1] = (uint)m_rows;
        pConsts[2] = bias != null ? 1u : 0u; // has_bias
        pConsts[3] = 0u; // has_residual
        pConsts[4] = 1u; // has_y

        for (int r = 0; r < m_rows; r += chunkSize)
        {
            int currentChunk = Math.Min(m_rows - r, chunkSize);
            pConsts[5] = (uint)r;
            cmdList.SetComputeRoot32BitConstants(0, 6, (IntPtr)pConsts, 0);

            cmdList.Dispatch(((uint)currentChunk + 3) / 4, 1, 1);
        }
    }

    private void DispatchRmsNorm(
        ID3D12GraphicsCommandList cmdList,
        ID3D12Resource x,
        ID3D12Resource? gamma,
        ID3D12Resource y,
        int size,
        float eps)
    {
        cmdList.SetComputeRootSignature(_sigRmsNorm);
        cmdList.SetPipelineState(_psoRmsNorm);

        uint* pConsts = stackalloc uint[2];
        pConsts[0] = (uint)size;
        *(float*)(&pConsts[1]) = eps;

        cmdList.SetComputeRoot32BitConstants(0, 2, (IntPtr)pConsts, 0);
        cmdList.SetComputeRootShaderResourceView(1, gamma?.GPUVirtualAddress ?? _ctx.DummyBuffer.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(2, x.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(3, y.GPUVirtualAddress);

        cmdList.Dispatch(1, 1, 1);
    }

    private void DispatchRmsNormHeads(
        ID3D12GraphicsCommandList cmdList,
        ID3D12Resource x,
        ID3D12Resource weight,
        int nHeads,
        int headDim,
        float eps)
    {
        cmdList.SetComputeRootSignature(_sigRmsNormHeads);
        cmdList.SetPipelineState(_psoRmsNormHeads);

        uint* pConsts = stackalloc uint[3];
        pConsts[0] = (uint)headDim;
        pConsts[1] = (uint)nHeads;
        *(float*)(&pConsts[2]) = eps;
        cmdList.SetComputeRoot32BitConstants(0, 3, (IntPtr)pConsts, 0);

        cmdList.SetComputeRootShaderResourceView(1, weight.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(2, x.GPUVirtualAddress);

        cmdList.Dispatch((uint)nHeads, 1, 1);
    }

    private void DispatchVecAdd(
        ID3D12GraphicsCommandList cmdList,
        ID3D12Resource a,
        ID3D12Resource b_accum,
        int size)
    {
        cmdList.SetComputeRootSignature(_sigVecAdd);
        cmdList.SetPipelineState(_psoVecAdd);

        uint* pConsts = stackalloc uint[1];
        pConsts[0] = (uint)size;

        cmdList.SetComputeRoot32BitConstants(0, 1, (IntPtr)pConsts, 0);
        cmdList.SetComputeRootUnorderedAccessView(1, a.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(2, b_accum.GPUVirtualAddress);

        cmdList.Dispatch(((uint)size + 255) / 256, 1, 1);
    }

    private void DispatchVecAddWeighted(
        ID3D12GraphicsCommandList cmdList,
        ID3D12Resource a,
        ID3D12Resource b_accum,
        float weight,
        int size,
        uint accumulate)
    {
        cmdList.SetComputeRootSignature(_sigVecAddWeighted);
        cmdList.SetPipelineState(_psoVecAddWeighted);

        uint* pConsts = stackalloc uint[3];
        pConsts[0] = (uint)size;
        *(float*)(&pConsts[1]) = weight;
        pConsts[2] = accumulate;

        cmdList.SetComputeRoot32BitConstants(0, 3, (IntPtr)pConsts, 0);
        cmdList.SetComputeRootUnorderedAccessView(1, a.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(2, b_accum.GPUVirtualAddress);

        cmdList.Dispatch(((uint)size + 255) / 256, 1, 1);
    }

    private void DispatchSwiGLU(
        ID3D12GraphicsCommandList cmdList,
        ID3D12Resource gate,
        ID3D12Resource up,
        ID3D12Resource output,
        int size)
    {
        cmdList.SetComputeRootSignature(_sigSwiglu);
        cmdList.SetPipelineState(_psoSwiglu);

        uint* pConsts = stackalloc uint[1];
        pConsts[0] = (uint)size;

        cmdList.SetComputeRoot32BitConstants(0, 1, (IntPtr)pConsts, 0);
        cmdList.SetComputeRootUnorderedAccessView(1, gate.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(2, up.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(3, output.GPUVirtualAddress);

        cmdList.Dispatch(((uint)size + 255) / 256, 1, 1);
    }

    public void Forward(int token, int pos, Span<float> logits, bool computeLogits)
        => ForwardStage(token, pos, default, default, logits, computeLogits, -1);

    public void Forward(int token, int pos, Span<float> logits, bool computeLogits = true, int maxLayers = -1)
        => ForwardStage(token, pos, default, default, logits, computeLogits, maxLayers);

    public void ForwardStage(
        int token,
        int pos,
        ReadOnlySpan<float> inputX,
        Span<float> outputX,
        Span<float> logits,
        bool computeLogits)
        => ForwardStage(token, pos, inputX, outputX, logits, computeLogits, -1);

    private void ForwardStage(
        int token,
        int pos,
        ReadOnlySpan<float> inputX,
        Span<float> outputX,
        Span<float> logits,
        bool computeLogits,
        int maxLayers)
    {
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Token position {pos} exceeds maximum sequence length {_maxSeqLen}.");

        PleLookupTicket pleTicket = BeginPleTokenOverlap(token);
        try
        {
            if (StartLayer == 0)
            {
                QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, token, _pUploadEmbedding, _dim);
            }
            else
            {
                fixed (float* pInput = inputX)
                {
                    Buffer.MemoryCopy(pInput, _pUploadEmbedding, (ulong)(_dim * sizeof(float)), (ulong)(_dim * sizeof(float)));
                }
            }

            uint* ropeConsts = stackalloc uint[7];
            uint* kvConsts = stackalloc uint[4];
            uint* convConsts = stackalloc uint[1];
            uint* l2Consts = stackalloc uint[2];
            uint* dnConsts = stackalloc uint[4];
            uint* gsConsts = stackalloc uint[4];
            uint* qgConsts = stackalloc uint[2];

            int layersToRun = maxLayers >= 0 ? Math.Min(maxLayers, LayerCount) : LayerCount;
            bool layer0PleHandled = false;
            bool xWrittenInCmd = false;
            bool rWrittenInCmd = false;
            bool qsaIdsInSrv = false;

            if (StartLayer == 0 && layersToRun > 0 && _weights.Layers[0].HasPle && _pleProcessor != null && _pUploadHcR != null)
            {
                ulong vecBytes = (ulong)_dim * sizeof(float);
                if (_hasHc)
                {
                    for (int c = 0; c < _hcCount; c++)
                    {
                        Buffer.MemoryCopy(_pUploadEmbedding, _pUploadHcR + (long)c * _dim, vecBytes, vecBytes);
                    }
                    ExecutePleLayerOnHostBuffer(0, ref pleTicket, _pUploadHcR, _pleEmbBuf);
                }
                else
                {
                    Buffer.MemoryCopy(_pUploadEmbedding, _pUploadHcR, vecBytes, vecBytes);
                    ExecutePleLayerOnHostBuffer(0, ref pleTicket, _pUploadHcR, _pleEmbBuf);
                }
                layer0PleHandled = true;
            }

            _ctx.BeginCommands();
            var cmd = _ctx.CommandList;

            if (layer0PleHandled)
            {
                if (_hasHc)
                {
                    cmd.ResourceBarrierTransition(_dHcR!, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(_dHcR!, 0, _uploadHcR!, 0, (ulong)(_hcDim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dHcR!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                    rWrittenInCmd = true;
                }
                else
                {
                    cmd.ResourceBarrierTransition(_dX, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(_dX, 0, _uploadHcR!, 0, (ulong)(_dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dX, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                    xWrittenInCmd = true;
                }
            }
            else
            {
                cmd.ResourceBarrierTransition(_dX, ResourceStates.Common, ResourceStates.CopyDest);
                cmd.CopyBufferRegion(_dX, 0, _uploadEmbedding, 0, (ulong)(_dim * sizeof(float)));
                cmd.ResourceBarrierTransition(_dX, ResourceStates.CopyDest, ResourceStates.Common);
                cmd.ResourceBarrierUnorderedAccessView(null!);

                if (_hasHc)
                {
                    DispatchHcBroadcastInit(cmd, 1, _dX, _dHcR!);
                    rWrittenInCmd = true;
                }
            }

            int qDim = _nHeads * _headDim;
            int kvDim = _headsKv * _headDim;

            for (int l = 0; l < layersToRun; l++)
            {
                int modelLayer = StartLayer + l;
                var lw = _layerWeights[l];
                var lwHost = _weights.Layers[modelLayer];

                // Host PLE step for deeper layers (l > 0 or non-stage-0)
                if (!(l == 0 && layer0PleHandled) && lwHost.HasPle && _pleProcessor != null && _readbackHcR != null && _uploadHcR != null)
                {
                    ID3D12Resource targetRes = _hasHc ? _dHcR! : _dX;
                    bool targetIsUav = _hasHc ? rWrittenInCmd : xWrittenInCmd;
                    ulong hcBytes = (ulong)((_hasHc ? _hcDim : _dim) * sizeof(float));

                    cmd.ResourceBarrierTransition(targetRes, targetIsUav ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_readbackHcR, 0, targetRes, 0, hcBytes);
                    cmd.ResourceBarrierTransition(targetRes, ResourceStates.CopySource, ResourceStates.Common);
                    _ctx.EndCommandsAndExecute();
                    _ctx.Synchronize();

                    ExecutePleLayerOnHostBuffer(modelLayer, ref pleTicket, _pReadbackHcR, _pleEmbBuf);
                    Buffer.MemoryCopy(_pReadbackHcR, _pUploadHcR, hcBytes, hcBytes);

                    _ctx.BeginCommands();
                    cmd = _ctx.CommandList;
                    qsaIdsInSrv = false;
                    cmd.ResourceBarrierTransition(targetRes, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(targetRes, 0, _uploadHcR, 0, hcBytes);
                    cmd.ResourceBarrierTransition(targetRes, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                    if (_hasHc) { rWrittenInCmd = true; xWrittenInCmd = false; } else { xWrittenInCmd = true; rWrittenInCmd = false; }
                }

                // 1. Attention / GDN Pre-Norm (HC multi-stream read or standard RMSNorm)
                if (_hasHc && lw.HasHyperConnections)
                {
                    DispatchHcRead(
                        cmd,
                        1,
                        _dHcR!,
                        _dHcXn!,
                        _dHcLo!,
                        _dHcUp!,
                        _dHcInject!,
                        lw.HcAttnNormWeight,
                        lw.HcAttnDownType,
                        lw.HcAttnDownWeight!,
                        lw.HcAttnUpType,
                        lw.HcAttnUpWeight!,
                        lw.HcAttnInjectType,
                        lw.HcAttnInjectWeight,
                        _dNormX);
                }
                else if (lw.AttnNormWeight != null)
                {
                    DispatchRmsNorm(cmd, _dX, lw.AttnNormWeight, _dNormX, _dim, _weights.RmsNormEps);
                    cmd.ResourceBarrierUnorderedAccessView(_dNormX);
                }
                else
                {
                    cmd.ResourceBarrierTransition(_dX, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.ResourceBarrierTransition(_dNormX, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(_dNormX, 0, _dX, 0, (ulong)(_dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dNormX, ResourceStates.CopyDest, ResourceStates.Common);
                    cmd.ResourceBarrierTransition(_dX, ResourceStates.CopySource, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common);
                }

                if (lw.IsGdn)
                {
                    DispatchGemv(cmd, lw.QkvType, _dGdnQkv, _dNormX, lw.QkvWeight!.GPUVirtualAddress, _dim, _gdnConvChannels);
                    DispatchGemv(cmd, lw.AttnGateType, _dGdnZ, _dNormX, lw.AttnGateWeight!.GPUVirtualAddress, _dim, _ssmInnerSize);
                    DispatchGemv(cmd, lw.SsmAlphaType, _dGdnA, _dNormX, lw.SsmAlphaWeight!.GPUVirtualAddress, _dim, _ssmHeads);
                    DispatchGemv(cmd, lw.SsmBetaType, _dGdnB, _dNormX, lw.SsmBetaWeight!.GPUVirtualAddress, _dim, _ssmHeads);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    cmd.SetComputeRootSignature(_sigSsmConv1d);
                    cmd.SetPipelineState(_psoSsmConv1d);
                    convConsts[0] = (uint)_gdnConvChannels;
                    cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)convConsts, 0);
                    cmd.SetComputeRootUnorderedAccessView(1, _dGdnQkv.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(2, _dConvState[l].GPUVirtualAddress);
                    cmd.SetComputeRootShaderResourceView(3, lw.SsmConv1dWeight!.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(4, _dGdnConvOut.GPUVirtualAddress);
                    cmd.Dispatch(((uint)_gdnConvChannels + 255) / 256, 1, 1);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    cmd.SetComputeRootSignature(_sigL2NormQK);
                    cmd.SetPipelineState(_psoL2NormQK);
                    l2Consts[0] = (uint)_ssmGroupCount;
                    l2Consts[1] = (uint)_ssmStateDim;
                    cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)l2Consts, 0);
                    cmd.SetComputeRootUnorderedAccessView(1, _dGdnConvOut.GPUVirtualAddress);
                    ulong kByteOffset = (ulong)(_ssmGroupCount * _ssmStateDim * sizeof(float));
                    cmd.SetComputeRootUnorderedAccessView(2, _dGdnConvOut.GPUVirtualAddress + kByteOffset);
                    cmd.Dispatch((uint)_ssmGroupCount, 1, 1);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    cmd.SetComputeRootSignature(_sigDeltaNet);
                    cmd.SetPipelineState(_psoDeltaNet);
                    dnConsts[0] = (uint)_ssmHeads;
                    dnConsts[1] = (uint)_ssmStateDim;
                    dnConsts[2] = (uint)_ssmGroupCount;
                    dnConsts[3] = lw.SsmDtBias != null ? 1u : 0u;
                    cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)dnConsts, 0);
                    cmd.SetComputeRootUnorderedAccessView(1, _dGdnConvOut.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(2, _dGdnConvOut.GPUVirtualAddress + kByteOffset);
                    ulong vByteOffset = (ulong)(2 * _ssmGroupCount * _ssmStateDim * sizeof(float));
                    cmd.SetComputeRootUnorderedAccessView(3, _dGdnConvOut.GPUVirtualAddress + vByteOffset);
                    cmd.SetComputeRootUnorderedAccessView(4, _dGdnA.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(5, _dGdnB.GPUVirtualAddress);
                    cmd.SetComputeRootShaderResourceView(6, lw.SsmDtBias?.GPUVirtualAddress ?? _ctx.DummyBuffer.GPUVirtualAddress);
                    cmd.SetComputeRootShaderResourceView(7, lw.SsmAWeight?.GPUVirtualAddress ?? _ctx.DummyBuffer.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(8, _dSsmState[l].GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(9, _dGdnY.GPUVirtualAddress);
                    cmd.Dispatch((uint)_ssmHeads, 1, 1);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    cmd.SetComputeRootSignature(_sigSsmGateSilu);
                    cmd.SetPipelineState(_psoSsmGateSilu);
                    gsConsts[0] = (uint)_ssmHeads;
                    gsConsts[1] = (uint)_ssmStateDim;
                    *(float*)(&gsConsts[2]) = _weights.RmsNormEps;
                    gsConsts[3] = (lw.SsmNormWeight != null ? 1u : 0u) | (_useSigmoidGdnGate ? 2u : 0u);
                    cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)gsConsts, 0);
                    cmd.SetComputeRootUnorderedAccessView(1, _dGdnY.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(2, _dGdnZ.GPUVirtualAddress);
                    cmd.SetComputeRootShaderResourceView(3, lw.SsmNormWeight?.GPUVirtualAddress ?? _ctx.DummyBuffer.GPUVirtualAddress);
                    cmd.Dispatch((uint)_ssmHeads, 1, 1);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    DispatchGemv(cmd, lw.SsmOutType, _dAttnProjOut, _dGdnY, lw.SsmOutWeight!.GPUVirtualAddress, _ssmInnerSize, _dim);
                    cmd.ResourceBarrierUnorderedAccessView(null!);
                }
                else
                {
                    if (lw.HasQGate)
                    {
                        DispatchGemv(cmd, lw.QType, _dQFull, _dNormX, lw.QWeight.GPUVirtualAddress, _dim, 2 * qDim);
                        cmd.ResourceBarrierUnorderedAccessView(null!);

                        cmd.SetComputeRootSignature(_sigQGateSplit);
                        cmd.SetPipelineState(_psoQGateSplit);
                        qgConsts[0] = (uint)_nHeads;
                        qgConsts[1] = (uint)_headDim;
                        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)qgConsts, 0);
                        cmd.SetComputeRootUnorderedAccessView(1, _dQFull.GPUVirtualAddress);
                        cmd.SetComputeRootUnorderedAccessView(2, _dQ.GPUVirtualAddress);
                        cmd.SetComputeRootUnorderedAccessView(3, _dQGate.GPUVirtualAddress);
                        cmd.Dispatch(((uint)qDim + 255) / 256, 1, 1);
                        cmd.ResourceBarrierUnorderedAccessView(null!);
                    }
                    else
                    {
                        DispatchGemv(cmd, lw.QType, _dQ, _dNormX, lw.QWeight.GPUVirtualAddress, _dim, qDim);
                    }

                    DispatchGemv(cmd, lw.KType, _dK, _dNormX, lw.KWeight.GPUVirtualAddress, _dim, kvDim);
                    DispatchGemv(cmd, lw.VType, _dV, _dNormX, lw.VWeight.GPUVirtualAddress, _dim, kvDim);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    if (lw.AttnQNormWeight != null)
                    {
                        DispatchRmsNormHeads(cmd, _dQ, lw.AttnQNormWeight, _nHeads, _headDim, _weights.RmsNormEps);
                        cmd.ResourceBarrierUnorderedAccessView(null!);
                    }
                    if (lw.AttnKNormWeight != null)
                    {
                        DispatchRmsNormHeads(cmd, _dK, lw.AttnKNormWeight, _headsKv, _headDim, _weights.RmsNormEps);
                        cmd.ResourceBarrierUnorderedAccessView(null!);
                    }

                    cmd.SetComputeRootSignature(_sigRope);
                    cmd.SetPipelineState(_psoRope);
                    ropeConsts[0] = (uint)_nHeads;
                    ropeConsts[1] = (uint)_headsKv;
                    ropeConsts[2] = (uint)_headDim;
                    ropeConsts[3] = (uint)_ropeDim;
                    ropeConsts[4] = (uint)pos;
                    *(float*)(&ropeConsts[5]) = _weights.RopeFreqBase;
                    *(float*)(&ropeConsts[6]) = 1.0f;
                    cmd.SetComputeRoot32BitConstants(0, 7, (IntPtr)ropeConsts, 0);
                    cmd.SetComputeRootUnorderedAccessView(1, _dQ.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(2, _dK.GPUVirtualAddress);
                    uint totalPairs = (uint)((_nHeads + _headsKv) * (_ropeDim / 2));
                    cmd.Dispatch((totalPairs + 255) / 256, 1, 1);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    cmd.SetComputeRootSignature(_sigKvStore);
                    cmd.SetPipelineState(_psoKvStore);
                    kvConsts[0] = (uint)_headsKv;
                    kvConsts[1] = (uint)_headDim;
                    kvConsts[2] = (uint)_maxSeqLen;
                    kvConsts[3] = (uint)pos;
                    cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)kvConsts, 0);
                    cmd.SetComputeRootUnorderedAccessView(1, _dK.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(2, _dV.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(3, _dKeyCache[l].GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(4, _dValCache[l].GPUVirtualAddress);
                    if (KvPrecision == KvCachePrecision.Q4_0)
                    {
                        uint nb = (uint)((_headDim + 31) / 32);
                        uint numPairs = (nb + 1) / 2;
                        cmd.Dispatch((uint)_headsKv * numPairs, 1, 1);
                    }
                    else if (KvPrecision == KvCachePrecision.Fp16)
                    {
                        uint totalHalf = (uint)(_headsKv * ((_headDim + 1) / 2));
                        cmd.Dispatch((totalHalf + 127) / 128, 1, 1);
                    }
                    else
                    {
                        cmd.Dispatch(((uint)kvDim + 255) / 256, 1, 1);
                    }
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    var qsa = lwHost.IsQsa && _qsaIndexers != null ? _qsaIndexers[modelLayer] : null;
                    if (qsa != null && _readbackNormX != null)
                    {
                        cmd.ResourceBarrierTransition(_dNormX, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                        cmd.CopyBufferRegion(_readbackNormX, 0, _dNormX, 0, (ulong)(_dim * sizeof(float)));
                        cmd.ResourceBarrierTransition(_dNormX, ResourceStates.CopySource, ResourceStates.Common);
                        _ctx.EndCommandsAndExecute();
                        _ctx.Synchronize();
                        xWrittenInCmd = false;
                        rWrittenInCmd = false;
                        qsaIdsInSrv = false;

                        _ctx.BeginCommands();
                        cmd = _ctx.CommandList;

                        var qsaWeights = new QsaIndexerWeights
                        {
                            QProjType = lwHost.IndexerQProjType,
                            QProjWeight = lwHost.IndexerQProjWeight,
                            KProjType = lwHost.IndexerKProjType,
                            KProjWeight = lwHost.IndexerKProjWeight,
                            QNormWeight = lwHost.IndexerQNormWeight,
                            KNormWeight = lwHost.IndexerKNormWeight
                        };
                        DispatchSparseOrFlashAttention(cmd, l, pos, _dQ.GPUVirtualAddress, _dAttnOut.GPUVirtualAddress, qsa, _pReadbackNormX, in qsaWeights, syncSelectedIds: qsaIdsInSrv);
                        qsaIdsInSrv = true;
                    }
                    else
                    {
                        DispatchFlashAttentionKernel(cmd, l, pos, _dQ.GPUVirtualAddress, _dAttnOut.GPUVirtualAddress);
                    }
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    if (lw.HasQGate)
                    {
                        cmd.SetComputeRootSignature(_sigAttnOutGate);
                        cmd.SetPipelineState(_psoAttnOutGate);
                        uint totalQ = (uint)qDim;
                        cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&totalQ), 0);
                        cmd.SetComputeRootUnorderedAccessView(1, _dAttnOut.GPUVirtualAddress);
                        cmd.SetComputeRootUnorderedAccessView(2, _dQGate.GPUVirtualAddress);
                        cmd.Dispatch(((uint)qDim + 255) / 256, 1, 1);
                        cmd.ResourceBarrierUnorderedAccessView(null!);
                    }

                    DispatchGemv(cmd, lw.AttnOutType, _dAttnProjOut, _dAttnOut, lw.AttnOutWeight.GPUVirtualAddress, qDim, _dim);
                    cmd.ResourceBarrierUnorderedAccessView(null!);
                }

                // Residual fold after Attention / GDN
                if (_hasHc && lw.HasHyperConnections)
                {
                    DispatchHcWrite(cmd, 1, _dHcR!, _dAttnProjOut, _dHcInject!);
                    rWrittenInCmd = true;
                }
                else
                {
                    DispatchVecAdd(cmd, _dAttnProjOut, _dX, _dim);
                    cmd.ResourceBarrierUnorderedAccessView(_dX);
                    xWrittenInCmd = true;
                }

                // 2. FFN / MoE Pre-Norm
                if (_hasHc && lw.HasHyperConnections)
                {
                    DispatchHcRead(
                        cmd,
                        1,
                        _dHcR!,
                        _dHcXn!,
                        _dHcLo!,
                        _dHcUp!,
                        _dHcInject!,
                        lw.HcFfnNormWeight,
                        lw.HcFfnDownType,
                        lw.HcFfnDownWeight!,
                        lw.HcFfnUpType,
                        lw.HcFfnUpWeight!,
                        lw.HcFfnInjectType,
                        lw.HcFfnInjectWeight,
                        _dMlpNorm);
                }
                else if (lw.FfnNormWeight != null)
                {
                    DispatchRmsNorm(cmd, _dX, lw.FfnNormWeight, _dMlpNorm, _dim, _weights.RmsNormEps);
                    cmd.ResourceBarrierUnorderedAccessView(_dMlpNorm);
                }
                else
                {
                    cmd.ResourceBarrierTransition(_dX, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(_dMlpNorm, 0, _dX, 0, (ulong)(_dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.CopyDest, ResourceStates.Common);
                    cmd.ResourceBarrierTransition(_dX, ResourceStates.CopySource, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common);
                }

                if (lw.IsMoe)
                {
                    int expertFfnDim = _weights.ExpertFeedForwardLength;
                    int numExperts = _weights.ExpertCount;
                    int topK = _weights.ExpertUsedCount;
                    bool hasShexp = lw.FfnGateShexpWeight != null;
                    bool hasShexpGate = hasShexp && lwHost.FfnGateInpShexpWeight != null;

                    if (_tieredMoe)
                    {
                        ExecuteHostedMoeSingleToken(lw, modelLayer, expertFfnDim, numExperts, topK, hasShexp, hasShexpGate);
                        cmd = _ctx.CommandList;
                        xWrittenInCmd = false;
                        rWrittenInCmd = false;
                        qsaIdsInSrv = false;
                    }
                    else
                    {
                        DispatchGemvBias(cmd, GgufType.F32, _dRouterLogits!, _dMlpNorm, lw.FfnGateInpWeight!.GPUVirtualAddress, _dim, numExperts, lw.FfnGateInpBias);
                        cmd.ResourceBarrierUnorderedAccessView(_dRouterLogits!);

                        _dTopKIndices ??= _ctx.CreateDeviceBuffer((ulong)(topK * sizeof(uint)));
                        _dTopKWeights ??= _ctx.CreateDeviceBuffer((ulong)(topK * sizeof(float)));
                        _ctx.DispatchMoeRouterSoftmaxTopK(cmd, _dRouterLogits!, _dTopKIndices, _dTopKWeights, numExperts, topK, _weights.NormTopK);
                        cmd.ResourceBarrierUnorderedAccessView(_dTopKIndices);
                        cmd.ResourceBarrierUnorderedAccessView(_dTopKWeights);

                        ulong gateSliceBytes = GetHybridAlignedBytes(lw.FfnGateExpsType, expertFfnDim, _dim);
                        ulong upSliceBytes = GetHybridAlignedBytes(lw.FfnUpExpsType, expertFfnDim, _dim);
                        ulong downSliceBytes = GetHybridAlignedBytes(lw.FfnDownExpsType, _dim, expertFfnDim);

                        for (int k = 0; k < topK; k++)
                        {
                            _ctx.DispatchExpertGemv(cmd, lw.FfnGateExpsType, _dExpertGate!, _dMlpNorm, lw.FfnGateExpsWeight!, _dTopKIndices, k, gateSliceBytes, _dim, expertFfnDim);
                            _ctx.DispatchExpertGemv(cmd, lw.FfnUpExpsType, _dExpertUp!, _dMlpNorm, lw.FfnUpExpsWeight!, _dTopKIndices, k, upSliceBytes, _dim, expertFfnDim);
                            cmd.ResourceBarrierUnorderedAccessView(null!);

                            DispatchSwiGLU(cmd, _dExpertGate!, _dExpertUp!, _dExpertAct!, expertFfnDim);
                            cmd.ResourceBarrierUnorderedAccessView(null!);

                            _ctx.DispatchExpertGemv(cmd, lw.FfnDownExpsType, _dExpertDownOut!, _dExpertAct!, lw.FfnDownExpsWeight!, _dTopKIndices, k, downSliceBytes, expertFfnDim, _dim);
                            cmd.ResourceBarrierUnorderedAccessView(null!);

                            _ctx.DispatchVecAddWeightedFromBuffer(cmd, _dFfnOut!, _dExpertDownOut!, _dTopKWeights, k, _dim, accumulate: (uint)(k == 0 ? 0 : 1));
                            cmd.ResourceBarrierUnorderedAccessView(null!);
                        }

                        if (hasShexp)
                        {
                            int shexpFfnDim = ResolveSharedExpertFfnDim(modelLayer, expertFfnDim);
                            DispatchGemv(cmd, lw.FfnGateShexpType, _dShexpGate!, _dMlpNorm, lw.FfnGateShexpWeight!.GPUVirtualAddress, _dim, shexpFfnDim);
                            DispatchGemv(cmd, lw.FfnUpShexpType, _dShexpUp!, _dMlpNorm, lw.FfnUpShexpWeight!.GPUVirtualAddress, _dim, shexpFfnDim);
                            cmd.ResourceBarrierUnorderedAccessView(null!);

                            DispatchSwiGLU(cmd, _dShexpGate!, _dShexpUp!, _dShexpAct!, shexpFfnDim);
                            cmd.ResourceBarrierUnorderedAccessView(null!);

                            DispatchGemv(cmd, lw.FfnDownShexpType, _dExpertDownOut!, _dShexpAct!, lw.FfnDownShexpWeight!.GPUVirtualAddress, shexpFfnDim, _dim);
                            cmd.ResourceBarrierUnorderedAccessView(null!);

                            if (hasShexpGate)
                            {
                                if (_dShexpGateScalar == null) _dShexpGateScalar = _ctx.CreateDeviceBuffer(sizeof(float));
                                var dShexpGateW = GetOrCreateShexpGateWeight(modelLayer, lwHost.FfnGateInpShexpWeight);
                                _ctx.DispatchMoeSharedExpertGate(cmd, _dMlpNorm, dShexpGateW, _dShexpGateScalar, _dim);
                                cmd.ResourceBarrierUnorderedAccessView(_dShexpGateScalar);
                                _ctx.DispatchVecAddWeightedFromBuffer(cmd, _dFfnOut!, _dExpertDownOut!, _dShexpGateScalar, 0, _dim, accumulate: 1);
                            }
                            else
                            {
                                DispatchVecAdd(cmd, _dExpertDownOut!, _dFfnOut!, _dim);
                            }
                            cmd.ResourceBarrierUnorderedAccessView(null!);
                        }
                    }

                    if (_hasHc && lw.HasHyperConnections)
                    {
                        DispatchHcWrite(cmd, 1, _dHcR!, _dFfnOut!, _dHcInject!);
                        rWrittenInCmd = true;
                    }
                    else
                    {
                        DispatchVecAdd(cmd, _dFfnOut!, _dX, _dim);
                        cmd.ResourceBarrierUnorderedAccessView(_dX);
                        xWrittenInCmd = true;
                    }
                }
                else
                {
                    DispatchGemv(cmd, lw.FfnGateType, _dMlpGate, _dMlpNorm, lw.FfnGateWeight!.GPUVirtualAddress, _dim, _ffnDim);
                    DispatchGemv(cmd, lw.FfnUpType, _dMlpUp, _dMlpNorm, lw.FfnUpWeight!.GPUVirtualAddress, _dim, _ffnDim);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    DispatchSwiGLU(cmd, _dMlpGate, _dMlpUp, _dMlpAct, _ffnDim);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    DispatchGemv(cmd, lw.FfnDownType, _dMlpOut, _dMlpAct, lw.FfnDownWeight!.GPUVirtualAddress, _ffnDim, _dim);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    if (_hasHc && lw.HasHyperConnections)
                    {
                        DispatchHcWrite(cmd, 1, _dHcR!, _dMlpOut, _dHcInject!);
                        rWrittenInCmd = true;
                    }
                    else
                    {
                        DispatchVecAdd(cmd, _dMlpOut, _dX, _dim);
                        cmd.ResourceBarrierUnorderedAccessView(_dX);
                        xWrittenInCmd = true;
                    }
                }
            }

            if (StartLayer == 0 && _pleProcessor != null)
            {
                _pleProcessor.PushToken(token);
            }

            if (IsLastStage)
            {
                if (_hasHc && _readbackHcR != null)
                {
                    cmd.ResourceBarrierTransition(_dHcR!, rWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_readbackHcR, 0, _dHcR!, 0, (ulong)(_hcDim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dHcR!, ResourceStates.CopySource, rWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common);
                }

                if (_hasHc)
                {
                    ApplyOutputHcAndExtractHidden(cmd, 1, _dX);
                    xWrittenInCmd = true;
                }

                if (_readbackHidden != null)
                {
                    cmd.ResourceBarrierTransition(_dX, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_readbackHidden, 0, _dX, 0, (ulong)(_dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dX, ResourceStates.CopySource, ResourceStates.Common);
                    xWrittenInCmd = false;
                }

                if (computeLogits && logits.Length > 0)
                {
                    ID3D12Resource lmHeadInput = _dX;
                    if (_dOutNormWeight != null)
                    {
                        DispatchRmsNorm(cmd, _dX, _dOutNormWeight, _dOutNorm, _dim, _weights.RmsNormEps);
                        cmd.ResourceBarrierUnorderedAccessView(_dOutNorm);
                        lmHeadInput = _dOutNorm;
                    }

                    DispatchGemv(cmd, NormalizeHybridGpuType(_weights.OutType, _dim), _dLogits, lmHeadInput, _dOutWeight!.GPUVirtualAddress, _dim, _vocabSize);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    cmd.ResourceBarrierTransition(_dLogits, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_readbackLogits, 0, _dLogits, 0, (ulong)(_vocabSize * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dLogits, ResourceStates.CopySource, ResourceStates.Common);
                    _ctx.EndCommandsAndExecute();
                    _ctx.Synchronize();

                    RecordHiddenStatesAfterSingleStep(pos);
                    fixed (float* pLogits = logits)
                    {
                        Buffer.MemoryCopy(_pReadbackLogits, pLogits, (ulong)(_vocabSize * sizeof(float)), (ulong)(_vocabSize * sizeof(float)));
                    }
                }
                else
                {
                    _ctx.EndCommandsAndExecute();
                    _ctx.Synchronize();
                    RecordHiddenStatesAfterSingleStep(pos);
                }
            }
            else
            {
                if (!outputX.IsEmpty && _readbackActivation != null)
                {
                    cmd.ResourceBarrierTransition(_dX, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_readbackActivation, 0, _dX, 0, (ulong)(_dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dX, ResourceStates.CopySource, ResourceStates.Common);
                }
                _ctx.EndCommandsAndExecute();
                _ctx.Synchronize();

                if (!outputX.IsEmpty && _pReadbackActivation != null)
                {
                    fixed (float* pOut = outputX)
                    {
                        Buffer.MemoryCopy(_pReadbackActivation, pOut, (ulong)(_dim * sizeof(float)), (ulong)(_dim * sizeof(float)));
                    }
                }
            }
        }
        finally
        {
            if (pleTicket.IsValid && _pleTable != null)
            {
                _pleTable.Collect(pleTicket, new Span<float>(_pleEmbBuf, _pleEmbDim));
            }
        }
    }

    private ID3D12Resource GetOrCreateShexpGateWeight(int layerIdx, float* pWeight)
    {
        if (!_dShexpGateWeights.TryGetValue(layerIdx, out var dBuf))
        {
            dBuf = _ctx.CreateDeviceBuffer((ulong)(_dim * sizeof(float)));
            _ctx.CopyToDevice(dBuf, (IntPtr)pWeight, (ulong)(_dim * sizeof(float)));
            _dShexpGateWeights[layerIdx] = dBuf;
        }
        return dBuf;
    }

}
#endif
