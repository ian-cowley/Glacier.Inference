namespace Glacier.Inference.Gpu;

using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;

public sealed unsafe partial class Qwen2GpuModel
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ValidateTokenId(int token, string paramName = "token")
    {
        if ((uint)token >= (uint)_weights.VocabSize)
        {
            throw new ArgumentOutOfRangeException(
                paramName,
                token,
                $"Token ID {token} is outside vocabulary range [0, {_weights.VocabSize}).");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ValidateTokenIds(ReadOnlySpan<int> tokens, string paramName = "tokens")
    {
        uint vocab = (uint)_weights.VocabSize;
        for (int i = 0; i < tokens.Length; i++)
        {
            if ((uint)tokens[i] >= vocab)
            {
                throw new ArgumentOutOfRangeException(
                    paramName,
                    tokens[i],
                    $"Token ID {tokens[i]} at batch index {i} is outside vocabulary range [0, {_weights.VocabSize}).");
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ExtractScaledEmbedding(int token, float* dst)
    {
        QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, token, dst, _dim);
        if (_useEmbeddingScale)
        {
            float scale = _weights.EmbeddingScale;
            for (int i = 0; i < _dim; i++)
            {
                dst[i] *= scale;
            }
        }
    }

    private void ExtractScaledEmbeddingsBatch(ReadOnlySpan<int> tokens, float* dstBatch, int batchSize)
    {
        for (int t = 0; t < batchSize; t++)
        {
            ExtractScaledEmbedding(tokens[t], dstBatch + t * _dim);
        }
    }

    private void LaunchAttnOrFfnNorm(IntPtr dNormWeight, bool needQ8, IntPtr stream = default)
    {
        if (needQ8)
        {
            LaunchRmsNormQ8_1(_dX, dNormWeight, _dNormX, _dim, _weights.RmsNormEps, stream);
        }
        else
        {
            LaunchRmsNorm(_dX, dNormWeight, _dNormX, _dim, _weights.RmsNormEps, hStream: stream);
        }
    }

    private void LaunchQkvSingle(GpuLayerWeights lw, int qDim, int kvDim, IntPtr stream = default)
    {
        bool qQ8 = CanUseQ8Gemv(lw.QType, _dim);
        bool kQ8 = CanUseQ8Gemv(lw.KType, _dim);
        bool vQ8 = CanUseQ8Gemv(lw.VType, _dim);
        LaunchAttnOrFfnNorm(lw.AttnNormWeight, qQ8 || kQ8 || vQ8, stream);

        if (_useFusedQkvQ8_0 && qQ8 && lw.QType == GgufType.Q8_0 && lw.KType == GgufType.Q8_0 && lw.VType == GgufType.Q8_0)
        {
            LaunchQkvFusedQ8_0(lw, qDim, kvDim, stream);
            return;
        }

        if (_useFusedQkvQ8 && qQ8 && lw.QType == GgufType.Q4_K && lw.KType == GgufType.Q4_K)
        {
            if (lw.VType == GgufType.Q4_K)
            {
                LaunchQkvFusedQ8(lw, qDim, kvDim, stream, mixedV6K: false);
                return;
            }
            if (lw.VType == GgufType.Q6_K)
            {
                LaunchQkvFusedQ8(lw, qDim, kvDim, stream, mixedV6K: true);
                return;
            }
        }

        CuDriver.Check(CuDriver.EventRecord(_eventNormDone, stream), "EventRecord(normDone)");
        CuDriver.Check(CuDriver.StreamWaitEvent(_streamK, _eventNormDone, 0), "StreamWaitEvent(streamK)");
        CuDriver.Check(CuDriver.StreamWaitEvent(_streamV, _eventNormDone, 0), "StreamWaitEvent(streamV)");

        if (qQ8) LaunchGemvQ8(lw.QType, _dQ, lw.QWeight, _dim, qDim, lw.QBias, hStream: stream);
        else LaunchGemv(lw.QType, _dQ, _dNormX, lw.QWeight, _dim, qDim, lw.QBias, hStream: stream);

        if (kQ8) LaunchGemvQ8(lw.KType, _dK, lw.KWeight, _dim, kvDim, lw.KBias, hStream: _streamK);
        else LaunchGemv(lw.KType, _dK, _dNormX, lw.KWeight, _dim, kvDim, lw.KBias, hStream: _streamK);

        if (vQ8) LaunchGemvQ8(lw.VType, _dV, lw.VWeight, _dim, kvDim, lw.VBias, hStream: _streamV);
        else LaunchGemv(lw.VType, _dV, _dNormX, lw.VWeight, _dim, kvDim, lw.VBias, hStream: _streamV);

        CuDriver.Check(CuDriver.EventRecord(_eventKDone, _streamK), "EventRecord(kDone)");
        CuDriver.Check(CuDriver.EventRecord(_eventVDone, _streamV), "EventRecord(vDone)");
        CuDriver.Check(CuDriver.StreamWaitEvent(stream, _eventKDone, 0), "StreamWaitEvent(kDone)");
        CuDriver.Check(CuDriver.StreamWaitEvent(stream, _eventVDone, 0), "StreamWaitEvent(vDone)");
    }

    private bool ShouldUseFusedQ8KBatch(GpuLayerWeights lw, int batchSize) =>
        !_useDequantF16Mma && !_useF16MmaFast
        && CanUseMmaQ8K(lw.QType, _dim, batchSize)
        && CanUseMmaQ8K(lw.KType, _dim, batchSize)
        && CanUseMmaQ8K(lw.VType, _dim, batchSize);

    private bool ShouldUseFusedQ8KFfn(GpuLayerWeights lw, int batchSize) =>
        !_useDequantF16Mma && !_useF16MmaFast
        && CanUseMmaQ8K(lw.FfnGateType, _dim, batchSize)
        && CanUseMmaQ8K(lw.FfnUpType, _dim, batchSize);

    private void LaunchQkvBatch(GpuLayerWeights lw, int qDim, int kvDim, int batchSize, bool alreadyQuantizedQ8K = false)
    {
        if (CanUseDequantF16Mma(lw.QType, _dim, qDim, batchSize)
            && CanUseDequantF16Mma(lw.KType, _dim, kvDim, batchSize)
            && CanUseDequantF16Mma(lw.VType, _dim, kvDim, batchSize))
        {
            LaunchF32ToF16Batch(_dNormXBatch, batchSize * _dim);

            LaunchDequantToF16(lw.QType, lw.QWeight, _dim, qDim);
            LaunchGemmF16MmaAsync(_dQBatch, _dTmpXF16, _dTmpWF16, _dim, qDim, batchSize, lw.QBias);

            LaunchDequantToF16(lw.KType, lw.KWeight, _dim, kvDim);
            LaunchGemmF16MmaAsync(_dKBatch, _dTmpXF16, _dTmpWF16, _dim, kvDim, batchSize, lw.KBias);

            LaunchDequantToF16(lw.VType, lw.VWeight, _dim, kvDim);
            LaunchGemmF16MmaAsync(_dVBatch, _dTmpXF16, _dTmpWF16, _dim, kvDim, batchSize, lw.VBias);
            return;
        }

        if (CanUseF16MmaFast(lw.QType, _dim, batchSize)
            && CanUseF16MmaFast(lw.KType, _dim, batchSize)
            && CanUseF16MmaFast(lw.VType, _dim, batchSize))
        {
            LaunchF32ToF16Batch(_dNormXBatch, batchSize * _dim);
            CuDriver.EventRecord(_eventNormDone, IntPtr.Zero);
            CuDriver.StreamWaitEvent(_streamK, _eventNormDone, 0);
            CuDriver.StreamWaitEvent(_streamV, _eventNormDone, 0);

            LaunchGemmF16MmaFast(lw.QType, _dQBatch, _dTmpXF16, lw.QWeight, _dim, qDim, batchSize, lw.QBias);
            LaunchGemmF16MmaFast(lw.KType, _dKBatch, _dTmpXF16, lw.KWeight, _dim, kvDim, batchSize, lw.KBias, hStream: _streamK);
            LaunchGemmF16MmaFast(lw.VType, _dVBatch, _dTmpXF16, lw.VWeight, _dim, kvDim, batchSize, lw.VBias, hStream: _streamV);
            CuDriver.EventRecord(_eventKDone, _streamK);
            CuDriver.EventRecord(_eventVDone, _streamV);
            CuDriver.StreamWaitEvent(IntPtr.Zero, _eventKDone, 0);
            CuDriver.StreamWaitEvent(IntPtr.Zero, _eventVDone, 0);
            return;
        }

        if (CanUseMmaQ8K(lw.QType, _dim, batchSize) && CanUseMmaQ8K(lw.KType, _dim, batchSize) && CanUseMmaQ8K(lw.VType, _dim, batchSize))
        {
            if (!alreadyQuantizedQ8K)
            {
                LaunchQuantQ8_KBatch(_dNormXBatch, _dim, batchSize);
            }
            if (batchSize >= 64)
            {
                // Sequential on default stream eliminates event record/wait overhead and maximizes L2 reuse of xQ.
                LaunchGemmMmaQ8K(lw.QType, _dQBatch, lw.QWeight, _dim, qDim, batchSize, lw.QBias);
                LaunchGemmMmaQ8K(lw.KType, _dKBatch, lw.KWeight, _dim, kvDim, batchSize, lw.KBias);
                LaunchGemmMmaQ8K(lw.VType, _dVBatch, lw.VWeight, _dim, kvDim, batchSize, lw.VBias);
                return;
            }
            CuDriver.EventRecord(_eventNormDone, IntPtr.Zero);
            CuDriver.StreamWaitEvent(_streamK, _eventNormDone, 0);
            CuDriver.StreamWaitEvent(_streamV, _eventNormDone, 0);

            LaunchGemmMmaQ8K(lw.QType, _dQBatch, lw.QWeight, _dim, qDim, batchSize, lw.QBias);
            LaunchGemmMmaQ8K(lw.KType, _dKBatch, lw.KWeight, _dim, kvDim, batchSize, lw.KBias, hStream: _streamK);
            LaunchGemmMmaQ8K(lw.VType, _dVBatch, lw.VWeight, _dim, kvDim, batchSize, lw.VBias, hStream: _streamV);
            CuDriver.EventRecord(_eventKDone, _streamK);
            CuDriver.EventRecord(_eventVDone, _streamV);
            CuDriver.StreamWaitEvent(IntPtr.Zero, _eventKDone, 0);
            CuDriver.StreamWaitEvent(IntPtr.Zero, _eventVDone, 0);
            return;
        }

        if (CanUseMmaQ8(lw.QType, _dim, batchSize) && CanUseMmaQ8(lw.KType, _dim, batchSize) && CanUseMmaQ8(lw.VType, _dim, batchSize))
        {
            LaunchQuantQ8_1Batch(_dNormXBatch, _dim, batchSize);
            CuDriver.EventRecord(_eventNormDone, IntPtr.Zero);
            CuDriver.StreamWaitEvent(_streamK, _eventNormDone, 0);
            CuDriver.StreamWaitEvent(_streamV, _eventNormDone, 0);

            LaunchGemmMmaQ8(lw.QType, _dQBatch, lw.QWeight, _dim, qDim, batchSize, lw.QBias);
            LaunchGemmMmaQ8(lw.KType, _dKBatch, lw.KWeight, _dim, kvDim, batchSize, lw.KBias, hStream: _streamK);
            LaunchGemmMmaQ8(lw.VType, _dVBatch, lw.VWeight, _dim, kvDim, batchSize, lw.VBias, hStream: _streamV);
            CuDriver.EventRecord(_eventKDone, _streamK);
            CuDriver.EventRecord(_eventVDone, _streamV);
            CuDriver.StreamWaitEvent(IntPtr.Zero, _eventKDone, 0);
            CuDriver.StreamWaitEvent(IntPtr.Zero, _eventVDone, 0);
            return;
        }

        CuDriver.EventRecord(_eventNormDone, IntPtr.Zero);
        CuDriver.StreamWaitEvent(_streamK, _eventNormDone, 0);
        CuDriver.StreamWaitEvent(_streamV, _eventNormDone, 0);

        LaunchGemmBatch(lw.QType, _dQBatch, _dNormXBatch, lw.QWeight, _dim, qDim, batchSize, lw.QBias);
        LaunchGemmBatch(lw.KType, _dKBatch, _dNormXBatch, lw.KWeight, _dim, kvDim, batchSize, lw.KBias, hStream: _streamK);
        LaunchGemmBatch(lw.VType, _dVBatch, _dNormXBatch, lw.VWeight, _dim, kvDim, batchSize, lw.VBias, hStream: _streamV);
        CuDriver.EventRecord(_eventKDone, _streamK);
        CuDriver.EventRecord(_eventVDone, _streamV);
        CuDriver.StreamWaitEvent(IntPtr.Zero, _eventKDone, 0);
        CuDriver.StreamWaitEvent(IntPtr.Zero, _eventVDone, 0);
    }

    private void LaunchFfnSingle(GpuLayerWeights lw, IntPtr stream = default)
    {
        if (lw.FfnGateType == GgufType.Q4_K && lw.FfnUpType == GgufType.Q4_K)
        {
            bool fusedQ8 = CanUseQ8Gemv(GgufType.Q4_K, _dim);
            LaunchAttnOrFfnNorm(lw.FfnNormWeight, fusedQ8, stream);
            if (fusedQ8)
            {
                LaunchSwigluFusedQ8(_dFfnAct, lw.FfnGateWeight, lw.FfnUpWeight, _dim, _ffnDim, stream);
            }
            else
            {
                LaunchSwigluFused(_dFfnAct, _dNormX, lw.FfnGateWeight, lw.FfnUpWeight, _dim, _ffnDim, stream);
            }
            return;
        }

        bool gateQ8 = CanUseQ8Gemv(lw.FfnGateType, _dim);
        bool upQ8 = CanUseQ8Gemv(lw.FfnUpType, _dim);
        LaunchAttnOrFfnNorm(lw.FfnNormWeight, gateQ8 || upQ8, stream);

        CuDriver.Check(CuDriver.EventRecord(_eventNormDone, stream), "EventRecord(ffnNormDone)");
        CuDriver.Check(CuDriver.StreamWaitEvent(_streamK, _eventNormDone, 0), "StreamWaitEvent(streamK, ffn)");

        if (gateQ8) LaunchGemvQ8(lw.FfnGateType, _dGate, lw.FfnGateWeight, _dim, _ffnDim, hStream: stream);
        else LaunchGemv(lw.FfnGateType, _dGate, _dNormX, lw.FfnGateWeight, _dim, _ffnDim, hStream: stream);

        if (upQ8) LaunchGemvQ8(lw.FfnUpType, _dUp, lw.FfnUpWeight, _dim, _ffnDim, hStream: _streamK);
        else LaunchGemv(lw.FfnUpType, _dUp, _dNormX, lw.FfnUpWeight, _dim, _ffnDim, hStream: _streamK);

        CuDriver.Check(CuDriver.EventRecord(_eventKDone, _streamK), "EventRecord(ffnUpDone)");
        CuDriver.Check(CuDriver.StreamWaitEvent(stream, _eventKDone, 0), "StreamWaitEvent(ffnUpDone)");
        LaunchSwiglu(_dGate, _dUp, _dFfnAct, _ffnDim, hStream: stream);
    }

    private void LaunchResidualProjSingle(GgufType type, IntPtr dIn, IntPtr dW, IntPtr dScratch, int kCols, IntPtr stream = default, IntPtr dBias = default)
    {
        if (_useResidualScale)
        {
            LaunchLinearSingle(type, dScratch, dIn, dW, kCols, _dim, dBias, IntPtr.Zero, stream);
            LaunchVecAddWeighted(_dX, dScratch, _weights.ResidualScale, _dim, stream);
        }
        else
        {
            LaunchLinearSingle(type, IntPtr.Zero, dIn, dW, kCols, _dim, dBias, _dX, stream);
        }
    }

    private void LaunchFfnBatch(GpuLayerWeights lw, int batchSize, bool alreadyQuantizedQ8K = false, bool quantizeOutQ8K = false)
    {
        if (batchSize < 16 && lw.FfnGateType == GgufType.Q4_K && lw.FfnUpType == GgufType.Q4_K)
        {
            LaunchSwigluBatch(_dFfnActBatch, _dNormXBatch, lw.FfnGateWeight, lw.FfnUpWeight, _dim, _ffnDim, batchSize);
        }
        else if (CanUseDequantF16Mma(lw.FfnGateType, _dim, _ffnDim, batchSize)
            && CanUseDequantF16Mma(lw.FfnUpType, _dim, _ffnDim, batchSize))
        {
            LaunchF32ToF16Batch(_dNormXBatch, batchSize * _dim);

            LaunchDequantToF16(lw.FfnGateType, lw.FfnGateWeight, _dim, _ffnDim);
            LaunchGemmF16MmaAsync(_dGateBatch, _dTmpXF16, _dTmpWF16, _dim, _ffnDim, batchSize);

            LaunchDequantToF16(lw.FfnUpType, lw.FfnUpWeight, _dim, _ffnDim);
            LaunchGemmF16MmaAsync(_dUpBatch, _dTmpXF16, _dTmpWF16, _dim, _ffnDim, batchSize);

            LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, batchSize * _ffnDim);
        }
        else if (CanUseF16MmaFast(lw.FfnGateType, _dim, batchSize)
            && CanUseF16MmaFast(lw.FfnUpType, _dim, batchSize))
        {
            LaunchF32ToF16Batch(_dNormXBatch, batchSize * _dim);
            LaunchGemmF16MmaFast(lw.FfnGateType, _dGateBatch, _dTmpXF16, lw.FfnGateWeight, _dim, _ffnDim, batchSize);
            LaunchGemmF16MmaFast(lw.FfnUpType, _dUpBatch, _dTmpXF16, lw.FfnUpWeight, _dim, _ffnDim, batchSize);
            LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, batchSize * _ffnDim);
        }
        else if (CanUseMmaQ8K(lw.FfnGateType, _dim, batchSize) && CanUseMmaQ8K(lw.FfnUpType, _dim, batchSize))
        {
            if (!alreadyQuantizedQ8K)
            {
                LaunchQuantQ8_KBatch(_dNormXBatch, _dim, batchSize);
            }
            LaunchGemmMmaQ8K(lw.FfnGateType, _dGateBatch, lw.FfnGateWeight, _dim, _ffnDim, batchSize);
            LaunchGemmMmaQ8K(lw.FfnUpType, _dUpBatch, lw.FfnUpWeight, _dim, _ffnDim, batchSize);
            if (quantizeOutQ8K)
            {
                LaunchSwigluQ8_KBatch(_dGateBatch, _dUpBatch, IntPtr.Zero, _ffnDim, batchSize);
            }
            else
            {
                LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, batchSize * _ffnDim);
            }
        }
        else if (CanUseMmaQ8(lw.FfnGateType, _dim, batchSize) && CanUseMmaQ8(lw.FfnUpType, _dim, batchSize))
        {
            LaunchQuantQ8_1Batch(_dNormXBatch, _dim, batchSize);
            LaunchGemmMmaQ8(lw.FfnGateType, _dGateBatch, lw.FfnGateWeight, _dim, _ffnDim, batchSize);
            LaunchGemmMmaQ8(lw.FfnUpType, _dUpBatch, lw.FfnUpWeight, _dim, _ffnDim, batchSize);
            LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, batchSize * _ffnDim);
        }
        else
        {
            LaunchGemmBatch(lw.FfnGateType, _dGateBatch, _dNormXBatch, lw.FfnGateWeight, _dim, _ffnDim, batchSize);
            LaunchGemmBatch(lw.FfnUpType, _dUpBatch, _dNormXBatch, lw.FfnUpWeight, _dim, _ffnDim, batchSize);
            LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, batchSize * _ffnDim);
        }
    }

    private void LaunchResidualProjBatch(GgufType type, IntPtr dInBatch, IntPtr dW, IntPtr dScratchBatch, int kCols, int batchSize, bool alreadyQuantizedQ8K = false, IntPtr dBias = default)
    {
        if (_useResidualScale)
        {
            if (alreadyQuantizedQ8K)
                LaunchGemmMmaQ8K(type, dScratchBatch, dW, kCols, _dim, batchSize, dBias);
            else
                LaunchGemmBatch(type, dScratchBatch, dInBatch, dW, kCols, _dim, batchSize, dBias);
            LaunchVecAddWeighted(_dXBatch, dScratchBatch, _weights.ResidualScale, batchSize * _dim);
        }
        else
        {
            if (alreadyQuantizedQ8K)
                LaunchGemmMmaQ8K(type, IntPtr.Zero, dW, kCols, _dim, batchSize, dBias, _dXBatch);
            else
                LaunchGemmBatch(type, IntPtr.Zero, dInBatch, dW, kCols, _dim, batchSize, dBias, _dXBatch);
        }
    }

    private void LaunchLmHeadAndScale(IntPtr dXSrc, IntPtr stream = default)
    {
        _fusedArgmaxReady = false;
        if (CanUseQ8Gemv(_weights.OutType, _dim))
        {
            LaunchRmsNormQ8_1(dXSrc, _dOutNormWeight, _dNormX, _dim, _weights.RmsNormEps, stream);
            LaunchGemvQ8(_weights.OutType, _dLogits, _dOutWeight, _dim, _weights.VocabSize, hStream: stream);
        }
        else
        {
            LaunchRmsNorm(dXSrc, _dOutNormWeight, _dNormX, _dim, _weights.RmsNormEps, hStream: stream);
            LaunchGemv(_weights.OutType, _dLogits, _dNormX, _dOutWeight, _dim, _weights.VocabSize, hStream: stream);
        }
        if (_useLogitScale)
        {
            LaunchVecScale(_dLogits, 1.0f / _weights.LogitScale, _weights.VocabSize, stream);
        }
    }

    /// <summary>
    /// Executes transformer forward pass directly on NVIDIA GPU with zero intermediate PCIe round-trips.
    /// RoPE, GQA Attention, RMSNorm, GEMV, SwiGLU, and residual additions all execute in-VRAM.
    /// </summary>
    public void Forward(int token, int pos, KVCache? kvCache = null, Span<float> logits = default, bool computeLogits = true)
    {
        ForwardStage(token, pos, default, default, logits, computeLogits);
    }

    /// <summary>
    /// Executes layers assigned to this stage for a single token forward step.
    /// </summary>
    public void ForwardStage(
        int token,
        int pos,
        ReadOnlySpan<float> inputX,
        Span<float> outputX,
        Span<float> logits,
        bool computeLogits)
    {
        if (!_allocateContiguousKvCache)
            throw new InvalidOperationException("Contiguous KV cache was disabled on this Qwen2GpuModel instance; use ForwardPagedToken or ForwardPagedBatch.");
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Token position {pos} exceeds maximum sequence length {_maxSeqLen}.");
        if (StartLayer == 0)
            ValidateTokenId(token, nameof(token));

        _gpu.MakeCurrent();
        _fusedArgmaxReady = false;

        // 1. Input activation: either extract embedding or copy incoming hidden vector onto _streamMain
        if (StartLayer == 0)
        {
            if (_dEmbdCache != IntPtr.Zero && _embdTokenToSlot != null && _embdTokenToSlot.TryGetValue(token, out int cachedSlot))
            {
                // In-VRAM token embedding lookup: 0 B PCIe copy!
                IntPtr srcCache = _dEmbdCache + (nint)((long)cachedSlot * _dim * sizeof(float));
                CuDriver.Check(CuDriver.MemcpyDtoDAsync(_dX, srcCache, (nuint)(_dim * sizeof(float)), _streamMain), "MemcpyDtoDAsync");
            }
            else
            {
                if (_hXPinned != IntPtr.Zero)
                {
                    float* pX = (float*)_hXPinned;
                    ExtractScaledEmbedding(token, pX);
                    CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dX, _hXPinned, (nuint)(_dim * sizeof(float)), _streamMain), "MemcpyHtoDAsync(emb)");
                }
                else
                {
                    fixed (float* pX = _hX)
                    {
                        ExtractScaledEmbedding(token, pX);
                        CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dX, (IntPtr)pX, (nuint)(_dim * sizeof(float)), _streamMain), "MemcpyHtoDAsync(emb)");
                    }
                }

                if (_dEmbdCache != IntPtr.Zero && _embdTokenToSlot != null && _embdCacheTokens != null)
                {
                    int slot = _embdCacheHead;
                    _embdCacheHead = (_embdCacheHead + 1) % _embdCacheCapacity;

                    int evictedToken = _embdCacheTokens[slot];
                    if (evictedToken >= 0)
                    {
                        _embdTokenToSlot.Remove(evictedToken);
                    }

                    _embdCacheTokens[slot] = token;
                    _embdTokenToSlot[token] = slot;

                    IntPtr dstCache = _dEmbdCache + (nint)((long)slot * _dim * sizeof(float));
                    CuDriver.Check(CuDriver.MemcpyDtoDAsync(dstCache, _dX, (nuint)(_dim * sizeof(float)), _streamMain), "MemcpyDtoDAsync");
                }
            }
        }
        else
        {
            fixed (float* pX = inputX)
            {
                CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dX, (IntPtr)pX, (nuint)(_dim * sizeof(float)), _streamMain), "MemcpyHtoDAsync(inputX)");
            }
        }

        // Upload 4-byte decode position into device _dPos so the captured CUDA Graph replays identically for every pos!
        if (_hPosPinned != IntPtr.Zero)
        {
            *(int*)_hPosPinned = pos;
            CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dPos, _hPosPinned, sizeof(int), _streamMain), "MemcpyHtoDAsync(pos)");
        }
        else
        {
            int posLocal = pos;
            CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dPos, (IntPtr)(&posLocal), sizeof(int), _streamMain), "MemcpyHtoDAsync(pos)");
        }

        // 2. Execute all transformer layers (+ optional LM head + fused greedy argmax) via single CUDA Graph replay
        bool wantHead = IsLastStage && computeLogits;
        IntPtr graphExec = EnsureDecodeGraph(wantHead);
        if (graphExec != IntPtr.Zero)
        {
            CuDriver.Check(CuDriver.GraphLaunch(graphExec, _streamMain), "cuGraphLaunch(qwen2)");
            if (wantHead)
            {
                _fusedArgmaxReady = true;
                if (logits.IsEmpty && _hBestTokenPinned != IntPtr.Zero && !_graphCapturesArgmaxDtoH)
                {
                    CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hBestTokenPinned, _dBestToken, (nuint)sizeof(int), _streamMain), "MemcpyDtoHAsync(bestToken)");
                }
            }
        }
        else
        {
            EnqueueDecodeForward(wantHead, _streamMain);
        }

        // 3. Copy requested host outputs (skipped when logits is empty for pure GPU sampling via SampleGreedy)
        if (IsLastStage)
        {
            if (computeLogits && !logits.IsEmpty)
            {
                CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(logits)");
                fixed (float* pLogits = logits)
                {
                    _gpu.CopyToHost((IntPtr)pLogits, _dLogits, (nuint)(_weights.VocabSize * sizeof(float)));
                }
            }
        }
        else
        {
            if (!outputX.IsEmpty)
            {
                CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(outputX)");
                fixed (float* pOut = outputX)
                {
                    _gpu.CopyToHost((IntPtr)pOut, _dX, (nuint)(_dim * sizeof(float)));
                }
            }
        }
    }

    private void EnqueueDecodeForward(bool wantHead, IntPtr stream)
    {
        int qDim = _nHeads * _headDim;
        int kvDim = _nHeadsKv * _headDim;

        for (int l = 0; l < LayerCount; l++)
        {
            var lw = _layerWeights[l];

            // Fused Attention pre-norm (+ Q8_1 when eligible) + Concurrent Q || K || V projections
            LaunchQkvSingle(lw, qDim, kvDim, stream);

            // Optional QK-Norm (Qwen 3 / Qwen 3.8)
            if (lw.AttnQNormWeight != IntPtr.Zero)
            {
                LaunchRmsNormHeads(_dQ, lw.AttnQNormWeight, _nHeads, _headDim, _weights.RmsNormEps, hStream: stream);
            }
            if (lw.AttnKNormWeight != IntPtr.Zero)
            {
                LaunchRmsNormHeads(_dK, lw.AttnKNormWeight, _nHeadsKv, _headDim, _weights.RmsNormEps, hStream: stream);
            }

            // Device-side _dPos RoPE + KV cache store + GQA attention (100% static CUDA Graph replay!)
            LaunchRopeDpos(_dQ, _dK, _dPos, hStream: stream);
            LaunchKvStoreDpos(l, _dPos, hStream: stream);
            LaunchAttentionDpos(l, _dPos, hStream: stream);

            // Attention out projection + residual
            LaunchResidualProjSingle(lw.AttnOutType, _dAttnOut, lw.AttnOutWeight, _dAttnProj, qDim, stream, lw.AttnOutBias);

            if (lw.IsMoe)
            {
                LaunchMoeFfnSingle(StartLayer + l, lw, stream);
            }
            else
            {
                // Fused FFN pre-norm (+ Q8_1 when eligible) + SwiGLU FFN projections on GPU
                LaunchFfnSingle(lw, stream);

                // FFN down projection + residual
                LaunchResidualProjSingle(lw.FfnDownType, _dFfnAct, lw.FfnDownWeight, _dFfnOut, _ffnDim, stream);
            }
        }

        if (wantHead)
        {
            // Final RMSNorm + Output projection (LM Head) + optional LogitScale
            LaunchLmHeadAndScale(_dX, stream);
        }
    }

    /// <summary>
    /// CLaSp (arXiv:2505.24178) CUDA trajectory capture: executes all layers on GPU while copying
    /// all <c>LayerCount + 1</c> residual states <c>[h_0 .. h_L]</c> into <paramref name="flatTrajectoryOut"/>.
    /// </summary>
    public void ForwardCaptureLayerTrajectory(
        int token,
        int pos,
        Span<float> flatTrajectoryOut,
        Span<float> logits)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_allocateContiguousKvCache)
            throw new InvalidOperationException("CLaSp self-speculation requires a contiguous GPU KV cache.");
        ValidateTokenId(token);
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position must be in [0, {_maxSeqLen}).");
        if (flatTrajectoryOut.Length < (LayerCount + 1) * _dim)
            throw new ArgumentException($"Trajectory buffer too small ({flatTrajectoryOut.Length} < {(LayerCount + 1) * _dim}).", nameof(flatTrajectoryOut));
        if (IsLastStage && !logits.IsEmpty && logits.Length < _weights.VocabSize)
            throw new ArgumentException($"Logits buffer too small ({logits.Length} < {_weights.VocabSize}).", nameof(logits));

        _gpu.MakeCurrent();
        _fusedArgmaxReady = false;

        UploadSingleTokenEmbedding(token, _streamMain);
        UploadDecodePos(pos, _streamMain);

        nuint stateBytes = (nuint)(_dim * sizeof(float));
        fixed (float* pTraj = flatTrajectoryOut)
        {
            CuDriver.Check(CuDriver.MemcpyDtoHAsync((IntPtr)pTraj, _dX, stateBytes, _streamMain), "MemcpyDtoHAsync(clasp_h0)");
            int qDim = _nHeads * _headDim;
            int kvDim = _nHeadsKv * _headDim;

            for (int l = 0; l < LayerCount; l++)
            {
                EnqueueSingleLayerDecode(l, qDim, kvDim, _streamMain);
                CuDriver.Check(CuDriver.MemcpyDtoHAsync((IntPtr)(pTraj + (l + 1) * _dim), _dX, stateBytes, _streamMain), "MemcpyDtoHAsync(clasp_hl)");
            }

            if (IsLastStage && !logits.IsEmpty)
            {
                LaunchLmHeadAndScale(_dX, _streamMain);
            }

            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(clasp_traj)");
        }

        if (IsLastStage && !logits.IsEmpty)
        {
            fixed (float* pLogits = logits)
            {
                _gpu.CopyToHost((IntPtr)pLogits, _dLogits, (nuint)(_weights.VocabSize * sizeof(float)));
            }
        }
    }

    /// <summary>
    /// CLaSp (arXiv:2505.24178) CUDA fast layer-skip draft pass: executes strictly the layers where
    /// <paramref name="activeLayerMask"/>[l] is <c>true</c> directly on GPU (zero extra VRAM weights or KV).
    /// </summary>
    public void ForwardLayerSkip(
        int token,
        int pos,
        ReadOnlySpan<bool> activeLayerMask,
        Span<float> logits)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_allocateContiguousKvCache)
            throw new InvalidOperationException("CLaSp self-speculation requires a contiguous GPU KV cache.");
        ValidateTokenId(token);
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position must be in [0, {_maxSeqLen}).");
        if (activeLayerMask.Length < LayerCount)
            throw new ArgumentException($"Active layer mask length {activeLayerMask.Length} < LayerCount {LayerCount}.", nameof(activeLayerMask));
        if (IsLastStage && !logits.IsEmpty && logits.Length < _weights.VocabSize)
            throw new ArgumentException($"Logits buffer too small ({logits.Length} < {_weights.VocabSize}).", nameof(logits));

        _gpu.MakeCurrent();
        _fusedArgmaxReady = false;
        if (_expertSlabCache != null && (_firstMoeLocalLayer < 0 || !activeLayerMask[_firstMoeLocalLayer]))
        {
            _expertSlabCache.BeginTokenEpoch(_streamMain);
        }

        UploadSingleTokenEmbedding(token, _streamMain);
        UploadDecodePos(pos, _streamMain);

        int qDim = _nHeads * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        for (int l = 0; l < LayerCount; l++)
        {
            if (!activeLayerMask[l]) continue;
            EnqueueSingleLayerDecode(l, qDim, kvDim, _streamMain);
        }

        if (IsLastStage && !logits.IsEmpty)
        {
            LaunchLmHeadAndScale(_dX, _streamMain);
            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(clasp_draft)");
            fixed (float* pLogits = logits)
            {
                _gpu.CopyToHost((IntPtr)pLogits, _dLogits, (nuint)(_weights.VocabSize * sizeof(float)));
            }
        }
        else
        {
            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(clasp_draft_nologits)");
        }
    }

    private void UploadSingleTokenEmbedding(int token, IntPtr stream)
    {
        if (StartLayer != 0) return;
        if (_embdTokenToSlot != null && _embdTokenToSlot.TryGetValue(token, out int cachedSlot))
        {
            IntPtr dSrc = _dEmbdCache + (nint)cachedSlot * _dim * sizeof(float);
            CuDriver.Check(CuDriver.MemcpyDtoDAsync(_dX, dSrc, (nuint)(_dim * sizeof(float)), stream), "MemcpyDtoDAsync(claspEmbdHit)");
        }
        else if (_hXPinned != IntPtr.Zero)
        {
            ExtractScaledEmbedding(token, (float*)_hXPinned);
            CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dX, _hXPinned, (nuint)(_dim * sizeof(float)), stream), "MemcpyHtoDAsync(claspEmbdPinned)");
        }
        else
        {
            fixed (float* pX = _hX)
            {
                ExtractScaledEmbedding(token, pX);
                _gpu.CopyToDevice(_dX, (IntPtr)pX, (nuint)(_dim * sizeof(float)));
            }
        }
    }

    private void UploadDecodePos(int pos, IntPtr stream)
    {
        if (_hPosPinned != IntPtr.Zero)
        {
            *(int*)_hPosPinned = pos;
            CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dPos, _hPosPinned, sizeof(int), stream), "MemcpyHtoDAsync(claspPos)");
        }
        else
        {
            int posLocal = pos;
            _gpu.CopyToDevice(_dPos, (IntPtr)(&posLocal), sizeof(int));
        }
    }

    private void EnqueueSingleLayerDecode(int l, int qDim, int kvDim, IntPtr stream)
    {
        var lw = _layerWeights[l];
        LaunchQkvSingle(lw, qDim, kvDim, stream);
        if (lw.AttnQNormWeight != IntPtr.Zero)
            LaunchRmsNormHeads(_dQ, lw.AttnQNormWeight, _nHeads, _headDim, _weights.RmsNormEps, hStream: stream);
        if (lw.AttnKNormWeight != IntPtr.Zero)
            LaunchRmsNormHeads(_dK, lw.AttnKNormWeight, _nHeadsKv, _headDim, _weights.RmsNormEps, hStream: stream);

        LaunchRopeDpos(_dQ, _dK, _dPos, hStream: stream);
        LaunchKvStoreDpos(l, _dPos, hStream: stream);
        LaunchAttentionDpos(l, _dPos, hStream: stream);
        LaunchResidualProjSingle(lw.AttnOutType, _dAttnOut, lw.AttnOutWeight, _dAttnProj, qDim, stream, lw.AttnOutBias);

        if (lw.IsMoe)
        {
            LaunchMoeFfnSingle(StartLayer + l, lw, stream);
        }
        else
        {
            LaunchFfnSingle(lw, stream);
            LaunchResidualProjSingle(lw.FfnDownType, _dFfnAct, lw.FfnDownWeight, _dFfnOut, _ffnDim, stream);
        }
    }

    private bool _graphCapturesArgmaxDtoH;
    private bool _pagedStagingInFlight;

    private bool CanCaptureDecodeGraph()
    {
        if (_graphDisabled) return false;
        if (_weights.IsMoe)
        {
            if (_expertSlabCache != null || CpuMoeLayerCount > 0) return false;
            for (int l = 0; l < LayerCount; l++)
            {
                if (!CanCaptureZeroSyncMoeLayer(_layerWeights[l]))
                    return false;
            }
        }
        return true;
    }

    private void DisposePagedDecodeGraphs()
    {
        if (_pagedDecodeGraphs.Count == 0) return;
        foreach (IntPtr exec in _pagedDecodeGraphs.Values)
        {
            if (exec != IntPtr.Zero)
                CuDriver.GraphExecDestroy(exec);
        }
        _pagedDecodeGraphs.Clear();
    }

    private IntPtr EnsureDecodeGraph(bool wantHead)
    {
        // Note: contiguous decode graph caches ModesTopP=0 only; when ModesTopP is active on contiguous decode, use direct stream
        if (!CanCaptureDecodeGraph() || (_weights.IsMoe && _modesTopP > 0f && _modesTopP < 1f)) return IntPtr.Zero;
        ref IntPtr exec = ref (wantHead ? ref _graphExecLogits : ref _graphExecNoLogits);
        if (exec != IntPtr.Zero) return exec;

        bool capturing = false;
        try
        {
            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "pre-capture sync(main)");
            CuDriver.Check(CuDriver.StreamSynchronize(_streamK), "pre-capture sync(K)");
            CuDriver.Check(CuDriver.StreamSynchronize(_streamV), "pre-capture sync(V)");
            CuDriver.Check(CuDriver.StreamBeginCapture(_streamMain, 0), "cuStreamBeginCapture(qwen2)");
            capturing = true;
            EnqueueDecodeForward(wantHead, _streamMain);
            if (wantHead)
            {
                IntPtr dLogits = _dLogits, dBestToken = _dBestToken, dBestLogit = _dBestLogit;
                int vocabSize = _weights.VocabSize;
                void** pArgs = stackalloc void*[4];
                pArgs[0] = &dLogits;
                pArgs[1] = &vocabSize;
                pArgs[2] = &dBestToken;
                pArgs[3] = &dBestLogit;
                CuDriver.Check(CuDriver.LaunchKernel(
                    _fnArgmax,
                    1, 1, 1,
                    512, 1, 1,
                    0, _streamMain,
                    (IntPtr)pArgs,
                    IntPtr.Zero), "LaunchKernel(argmax_graph)");
                if (_hBestTokenPinned != IntPtr.Zero)
                {
                    CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hBestTokenPinned, _dBestToken, (nuint)sizeof(int), _streamMain), "MemcpyDtoHAsync(bestToken_graph)");
                    _graphCapturesArgmaxDtoH = true;
                }
            }
            CuDriver.Check(CuDriver.StreamEndCapture(_streamMain, out IntPtr graph), "cuStreamEndCapture(qwen2)");
            capturing = false;
            try
            {
                CuDriver.Check(CuDriver.GraphInstantiateWithFlags(out exec, graph, 0), "cuGraphInstantiate(qwen2)");
            }
            finally
            {
                CuDriver.GraphDestroy(graph);
            }
            return exec;
        }
        catch (Exception ex)
        {
            if (capturing)
            {
                if (CuDriver.StreamEndCapture(_streamMain, out IntPtr aborted) == 0 && aborted != IntPtr.Zero)
                    CuDriver.GraphDestroy(aborted);
            }
            GlacierDiagnostics.LogWarning($"[CUDA GPU] Qwen2 CUDA Graph capture unavailable ({ex.Message}); falling back to direct stream launch.");
            _graphDisabled = true;
            return IntPtr.Zero;
        }
    }

    /// <summary>
    /// Executes batched transformer prompt prefill directly on NVIDIA GPU.
    /// Weights are loaded once from VRAM and multiplied across up to MaxBatchSize tokens simultaneously.
    /// </summary>
    public void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
    {
        ForwardBatchStage(tokens, startPos, default, default, logits, computeLogits);
    }

    /// <summary>
    /// Alias for <see cref="ForwardBatch"/> executing batched prompt prefill on NVIDIA GPU.
    /// </summary>
    public void ForwardPrefillBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
    {
        _gpu.MakeCurrent();
        ForwardBatchStage(tokens, startPos, default, default, logits, computeLogits);
    }

    /// <summary>
    /// Executes batched prefill for the layers assigned to this stage.
    /// </summary>
    public void ForwardBatchStage(
        ReadOnlySpan<int> tokens,
        int startPos,
        ReadOnlySpan<float> inputXBatch,
        Span<float> outputXBatch,
        Span<float> logits,
        bool computeLogits)
    {
        if (!_allocateContiguousKvCache)
            throw new InvalidOperationException("Contiguous KV cache was disabled on this Qwen2GpuModel instance; use ForwardPagedToken or ForwardPagedBatch.");
        int totalTokens = !tokens.IsEmpty ? tokens.Length : (inputXBatch.Length / _dim);
        if (totalTokens > 0 && (startPos < 0 || startPos + totalTokens > _maxSeqLen))
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Batch range [{startPos}, {startPos + totalTokens}) exceeds maximum sequence length {_maxSeqLen}.");
        if (StartLayer == 0 && !tokens.IsEmpty)
            ValidateTokenIds(tokens, nameof(tokens));

        _gpu.MakeCurrent();

        int offset = 0;
        while (offset < totalTokens)
        {
            int batchSize = Math.Min(totalTokens - offset, _effectiveBatchSize);
            bool isLastChunk = (offset + batchSize == totalTokens);
            var inSlice = !inputXBatch.IsEmpty ? inputXBatch.Slice(offset * _dim, batchSize * _dim) : default;
            var outSlice = !outputXBatch.IsEmpty ? outputXBatch.Slice(offset * _dim, batchSize * _dim) : default;
            var tokSlice = !tokens.IsEmpty ? tokens.Slice(offset, batchSize) : default;

            ForwardBatchChunk(
                tokSlice,
                startPos + offset,
                inSlice,
                outSlice,
                isLastChunk && computeLogits ? logits : Span<float>.Empty,
                isLastChunk && computeLogits);
            offset += batchSize;
        }
    }

    /// <summary>
    /// Executes batched speculative verification directly on GPU.
    /// Evaluates all candidate tokens in a single batched transformer pass,
    /// computes LM Head and fast GPU argmax for each position,
    /// and writes the predicted next token for each candidate position.
    /// </summary>
    public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens)
    {
        int batchSize = tokens.Length;
        if (batchSize == 0) return;
        if (!_allocateContiguousKvCache)
            throw new InvalidOperationException("Contiguous KV cache was disabled on this Qwen2GpuModel instance.");
        if (batchSize > _effectiveBatchSize)
            throw new ArgumentException($"Batch size {batchSize} exceeds EffectiveBatchSize {_effectiveBatchSize}");
        if (startPos < 0 || startPos + batchSize > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Batch range [{startPos}, {startPos + batchSize}) exceeds maximum sequence length {_maxSeqLen}.");
        if (StartLayer == 0)
            ValidateTokenIds(tokens, nameof(tokens));

        _gpu.MakeCurrent();

        // Forward through all transformer layers in batch
        ForwardBatchChunk(tokens, startPos, default, default, Span<float>.Empty, computeLogits: false);

        // For each token position in the batch, compute RMSNorm + LM Head + GPU argmax
        for (int t = 0; t < batchSize; t++)
        {
            IntPtr dXt = _dXBatch + t * _dim * sizeof(float);
            LaunchLmHeadAndScale(dXt);
            predictedTokens[t] = SampleGreedy();
        }
    }

    public void CopyLogitsToHost(Span<float> destination)
    {
        if (destination.Length < _weights.VocabSize)
            throw new ArgumentException($"Destination length {destination.Length} is smaller than vocabulary size {_weights.VocabSize}.", nameof(destination));

        _gpu.MakeCurrent();
        fixed (float* pDst = destination)
        {
            _gpu.CopyToHost((IntPtr)pDst, _dLogits, (nuint)(_weights.VocabSize * sizeof(float)));
        }
    }

    public void VerifyBatchLogits(ReadOnlySpan<int> tokens, int startPos, Span<float> batchLogitsOut)
    {
        int totalTokens = tokens.Length;
        if (totalTokens == 0) return;
        if (!_allocateContiguousKvCache)
            throw new InvalidOperationException("Contiguous KV cache was disabled on this Qwen2GpuModel instance.");
        if (startPos < 0 || startPos + totalTokens > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Batch range [{startPos}, {startPos + totalTokens}) exceeds maximum sequence length {_maxSeqLen}.");
        if (batchLogitsOut.Length < totalTokens * _weights.VocabSize)
            throw new ArgumentException("batchLogitsOut buffer is too small.", nameof(batchLogitsOut));
        if (StartLayer == 0)
            ValidateTokenIds(tokens, nameof(tokens));

        _gpu.MakeCurrent();

        int offset = 0;
        while (offset < totalTokens)
        {
            int chunkSize = Math.Min(totalTokens - offset, MaxBatchSize);
            ForwardBatchChunk(tokens.Slice(offset, chunkSize), startPos + offset, default, default, Span<float>.Empty, computeLogits: false);
            for (int t = 0; t < chunkSize; t++)
            {
                IntPtr dXt = _dXBatch + t * _dim * sizeof(float);
                LaunchLmHeadAndScale(dXt);
                fixed (float* pDst = batchLogitsOut.Slice((offset + t) * _weights.VocabSize, _weights.VocabSize))
                {
                    _gpu.CopyToHost((IntPtr)pDst, _dLogits, (nuint)(_weights.VocabSize * sizeof(float)));
                }
            }
            offset += chunkSize;
        }
    }

    /// <summary>
    /// Executes fast GPU argmax reduction directly across the 152K vocab logits in ~3 microseconds.
    /// Transfers only 4 bytes (the sampled token ID) across PCIe, bypassing 608 KB host copies.
    /// </summary>
    public int SampleGreedy(ReadOnlySpan<int> recentTokens = default, float repetitionPenalty = 1.0f)
    {
        _gpu.MakeCurrent();

        if ((repetitionPenalty == 1.0f || recentTokens.IsEmpty) && _fusedArgmaxReady && _hBestTokenPinned != IntPtr.Zero)
        {
            if (!_graphCapturesArgmaxDtoH)
            {
                CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hBestTokenPinned, _dBestToken, (nuint)sizeof(int), _streamMain), "MemcpyDtoHAsync(bestToken)");
            }
            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(SampleGreedyFused)");
            return *(int*)_hBestTokenPinned;
        }

        IntPtr dLogits = _dLogits;
        IntPtr dBestToken = _dBestToken;
        IntPtr dBestLogit = _dBestLogit;
        IntPtr dRecentTokens = _dRecentTokens;
        int vocabSize = _weights.VocabSize;

        if (repetitionPenalty != 1.0f && !recentTokens.IsEmpty)
        {
            int sliceStart = Math.Max(0, recentTokens.Length - 1024);
            ReadOnlySpan<int> window = recentTokens.Slice(sliceStart);
            int* uniqueBuf = stackalloc int[1024];
            int count = 0;
            for (int i = 0; i < window.Length && count < 1024; i++)
            {
                int tok = window[i];
                if ((uint)tok >= (uint)vocabSize) continue;
                bool seen = false;
                for (int j = 0; j < count; j++)
                {
                    if (uniqueBuf[j] == tok)
                    {
                        seen = true;
                        break;
                    }
                }
                if (!seen)
                {
                    uniqueBuf[count++] = tok;
                }
            }

            if (count > 0)
            {
                CuDriver.Check(CuDriver.MemcpyHtoDAsync(dRecentTokens, (IntPtr)uniqueBuf, (nuint)(count * sizeof(int)), _streamMain), "MemcpyHtoDAsync(recentTokens)");

                void** pPenArgs = stackalloc void*[5];
                pPenArgs[0] = &dLogits;
                pPenArgs[1] = &dRecentTokens;
                pPenArgs[2] = &count;
                pPenArgs[3] = &vocabSize;
                pPenArgs[4] = &repetitionPenalty;

                uint blockSize = 64;
                uint gridSize = (uint)((count + (int)blockSize - 1) / (int)blockSize);

                CuDriver.Check(CuDriver.LaunchKernel(
                    _fnRepetitionPenalty,
                    gridSize, 1, 1,
                    blockSize, 1, 1,
                    0, _streamMain,
                    (IntPtr)pPenArgs,
                    IntPtr.Zero), "LaunchKernel(apply_repetition_penalty)");
            }
        }

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dLogits;
        pArgs[1] = &vocabSize;
        pArgs[2] = &dBestToken;
        pArgs[3] = &dBestLogit;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnArgmax,
            1, 1, 1,
            512, 1, 1,
            0, _streamMain,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(argmax)");

        if (_hBestTokenPinned != IntPtr.Zero)
        {
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hBestTokenPinned, dBestToken, (nuint)sizeof(int), _streamMain), "MemcpyDtoHAsync(bestToken)");
            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(SampleGreedy)");
            return *(int*)_hBestTokenPinned;
        }
        int bestToken = 0;
        CuDriver.Check(CuDriver.MemcpyDtoHAsync((IntPtr)(&bestToken), dBestToken, (nuint)sizeof(int), _streamMain), "MemcpyDtoHAsync(bestToken)");
        CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(SampleGreedy)");
        return bestToken;
    }

    /// <summary>
    /// Samples next token with support for greedy GPU reduction and GPU shortlist / CPU sampling.
    /// </summary>
    public int SampleToken(Sampling.SamplingOptions options, ReadOnlySpan<int> recentTokens = default)
    {
        _gpu.MakeCurrent();

        if (options.Temperature <= 0.001f || options.TopK == 1)
        {
            return SampleGreedy(recentTokens, options.RepetitionPenalty);
        }

        if (Environment.GetEnvironmentVariable("GLACIER_NO_DEVICE_SAMPLING") != "1")
        {
            _deviceSampler ??= new CudaDeviceSampler(_gpu, _module, _streamMain);
            return _deviceSampler.SampleToken(_dLogits, _weights.VocabSize, options, recentTokens, _sampler);
        }

        _hostLogits ??= new float[_weights.VocabSize];
        fixed (float* pLogits = _hostLogits)
        {
            _gpu.CopyToHost((IntPtr)pLogits, _dLogits, (nuint)(_weights.VocabSize * sizeof(float)));
        }

        return _sampler.Sample(_hostLogits.AsSpan(), options, recentTokens);
    }

    private void ForwardBatchChunk(
        ReadOnlySpan<int> chunkTokens,
        int chunkStartPos,
        ReadOnlySpan<float> inputXBatch,
        Span<float> outputXBatch,
        Span<float> logits,
        bool computeLogits)
    {
        _fusedArgmaxReady = false;
        int batchSize = !chunkTokens.IsEmpty ? chunkTokens.Length : (inputXBatch.Length / _dim);
        int qDim = _nHeads * _headDim;
        int kvDim = _nHeadsKv * _headDim;

        // 1. Extract embeddings into host batch buffer or copy from input activations
        if (StartLayer == 0)
        {
            ValidateTokenIds(chunkTokens, nameof(chunkTokens));
            fixed (float* pXBatch = _hXBatch)
            {
                ExtractScaledEmbeddingsBatch(chunkTokens, pXBatch, batchSize);
                _gpu.CopyToDevice(_dXBatch, (IntPtr)pXBatch, (nuint)(batchSize * _dim * sizeof(float)));
            }
        }
        else
        {
            fixed (float* pInput = inputXBatch)
            {
                _gpu.CopyToDevice(_dXBatch, (IntPtr)pInput, (nuint)(batchSize * _dim * sizeof(float)));
            }
        }

        // 2. Transformer layers in batch
        for (int l = 0; l < LayerCount; l++)
        {
            var lw = _layerWeights[l];

            bool qkvQ8K = ShouldUseFusedQ8KBatch(lw, batchSize);
            if (qkvQ8K)
            {
                LaunchRmsNormQ8_KBatch(_dXBatch, lw.AttnNormWeight, IntPtr.Zero, _dim, _weights.RmsNormEps, batchSize);
            }
            else
            {
                LaunchRmsNormBatch(_dXBatch, lw.AttnNormWeight, _dNormXBatch, _dim, _weights.RmsNormEps, batchSize);
            }
            LaunchQkvBatch(lw, qDim, kvDim, batchSize, alreadyQuantizedQ8K: qkvQ8K);

            // Optional QK-Norm (Qwen 3 / Qwen 3.8)
            if (lw.AttnQNormWeight != IntPtr.Zero)
            {
                LaunchRmsNormBatchHeads(_dQBatch, lw.AttnQNormWeight, _nHeads, _headDim, batchSize, _weights.RmsNormEps);
            }
            if (lw.AttnKNormWeight != IntPtr.Zero)
            {
                LaunchRmsNormBatchHeads(_dKBatch, lw.AttnKNormWeight, _nHeadsKv, _headDim, batchSize, _weights.RmsNormEps);
            }

            LaunchRopeBatch(_dQBatch, _dKBatch, chunkStartPos, batchSize);
            LaunchKvCacheStoreBatch(l, chunkStartPos, batchSize);

            LaunchAttentionBatch(l, chunkStartPos, batchSize);

            LaunchResidualProjBatch(lw.AttnOutType, _dAttnOutBatch, lw.AttnOutWeight, _dAttnProjBatch, qDim, batchSize, dBias: lw.AttnOutBias);

            if (lw.IsMoe)
            {
                LaunchMoeFfnBatch(StartLayer + l, lw, batchSize);
            }
            else
            {
                bool ffnQ8K = ShouldUseFusedQ8KFfn(lw, batchSize);
                bool ffnDownQ8K = !_useDequantF16Mma && !_useF16MmaFast && CanUseMmaQ8K(lw.FfnDownType, _ffnDim, batchSize);
                if (ffnQ8K)
                {
                    LaunchRmsNormQ8_KBatch(_dXBatch, lw.FfnNormWeight, IntPtr.Zero, _dim, _weights.RmsNormEps, batchSize);
                }
                else
                {
                    LaunchRmsNormBatch(_dXBatch, lw.FfnNormWeight, _dNormXBatch, _dim, _weights.RmsNormEps, batchSize);
                }

                LaunchFfnBatch(lw, batchSize, alreadyQuantizedQ8K: ffnQ8K, quantizeOutQ8K: ffnQ8K && ffnDownQ8K);

                LaunchResidualProjBatch(lw.FfnDownType, _dFfnActBatch, lw.FfnDownWeight, _dFfnOutBatch, _ffnDim, batchSize, alreadyQuantizedQ8K: ffnQ8K && ffnDownQ8K);
            }
        }

        if (IsLastStage)
        {
            if (computeLogits)
            {
                // We only need logits for the last token in the batch
                int lastTokenIdx = batchSize - 1;
                IntPtr dXLast = _dXBatch + lastTokenIdx * _dim * sizeof(float);

                // Final RMSNorm + LM Head + optional LogitScale
                LaunchLmHeadAndScale(dXLast);

                // Copy logits from GPU to CPU
                if (!logits.IsEmpty)
                {
                    fixed (float* pLogits = logits)
                    {
                        _gpu.CopyToHost((IntPtr)pLogits, _dLogits, (nuint)(_weights.VocabSize * sizeof(float)));
                    }
                }
            }
        }
        else
        {
            if (!outputXBatch.IsEmpty)
            {
                fixed (float* pOut = outputXBatch)
                {
                    _gpu.CopyToHost((IntPtr)pOut, _dXBatch, (nuint)(batchSize * _dim * sizeof(float)));
                }
            }
        }
    }

    /// <summary>
    /// Extracts a normalized embedding vector on the GPU using the specified pooling strategy.
    /// </summary>
    public void ExtractEmbedding(
        ReadOnlySpan<int> tokens,
        Span<float> destination,
        PoolingStrategy strategy = PoolingStrategy.LastToken)
    {
        if (destination.Length < _dim)
            throw new ArgumentException($"Destination span too small. Expected {_dim}, got {destination.Length}", nameof(destination));

        destination.Slice(0, _dim).Clear();
        if (tokens.IsEmpty) return;

        _gpu.MakeCurrent();

        // Forward batch without logits
        ForwardBatch(tokens, 0, Span<float>.Empty, computeLogits: false);

        int totalTokens = tokens.Length;
        int lastBatchSize = totalTokens % _effectiveBatchSize;
        if (lastBatchSize == 0 && totalTokens > 0) lastBatchSize = _effectiveBatchSize;

        // Last token hidden state on GPU
        int lastTokenIdx = lastBatchSize - 1;
        IntPtr dXLast = _dXBatch + lastTokenIdx * _dim * sizeof(float);

        // Final RMSNorm in VRAM
        LaunchRmsNorm(dXLast, _dOutNormWeight, _dNormX, _dim, _weights.RmsNormEps);

        // Copy normalized embedding from GPU VRAM to CPU destination
        fixed (float* pDst = destination)
        {
            _gpu.CopyToHost((IntPtr)pDst, _dNormX, (nuint)(_dim * sizeof(float)));
        }

        // L2 Normalize
        NormalizeL2Vector(destination.Slice(0, _dim));
    }

    /// <summary>
    /// Executes a single-token decode step against an external PagedAttention KV block pool using <see cref="KvPrecision"/>.
    /// </summary>
    public void ForwardPagedToken(
        int token,
        int pos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        Span<float> logits = default,
        bool computeLogits = true)
    {
        ForwardPagedToken(token, pos, dKPool, dVPool, dBlockTable, blockSize, KvPrecision, logits, computeLogits);
    }

    /// <summary>
    /// Executes a single-token decode step against an external PagedAttention KV block pool using <paramref name="kvPrecision"/>.
    /// </summary>
    public void ForwardPagedToken(
        int token,
        int pos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        KvCachePrecision kvPrecision,
        Span<float> logits = default,
        bool computeLogits = true)
    {
        ForwardPagedToken(token, pos, dKPool, dVPool, dBlockTable, blockSize, kvPrecision, logits, computeLogits, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero);
    }

    /// <summary>
    /// Executes a single-token decode step against an external PagedAttention KV block pool,
    /// optionally routing sliding-window attention layers to a compact SWA ring-buffer pool.
    /// </summary>
    public void ForwardPagedToken(
        int token,
        int pos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        KvCachePrecision kvPrecision,
        Span<float> logits,
        bool computeLogits,
        IntPtr dSwaKPool,
        IntPtr dSwaVPool,
        IntPtr dSwaBlockTable)
    {
        if (pos < 0)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, "Token position must be non-negative.");
        if (blockSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(blockSize), blockSize, "Block size must be positive.");
        if (dKPool == IntPtr.Zero || dVPool == IntPtr.Zero || dBlockTable == IntPtr.Zero)
            throw new ArgumentException("PagedAttention device pointers must be non-zero.");
        KvCachePrecision resolvedPrecision = ResolvePagedKvPrecision(kvPrecision);
        ValidateTokenId(token, nameof(token));

        _gpu.MakeCurrent();

        bool wantHead = IsLastStage && computeLogits;
        bool useCompactSwa = dSwaKPool != IntPtr.Zero && dSwaVPool != IntPtr.Zero && dSwaBlockTable != IntPtr.Zero && SwaLayerCount > 0;

        if (CanCaptureDecodeGraph())
        {
            if (_pagedStagingInFlight)
            {
                CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(pagedStaging)");
                _pagedStagingInFlight = false;
            }
            UploadSingleTokenEmbeddingWithCache(token, _streamMain);
            UploadDecodePos(pos, _streamMain);
            _pagedStagingInFlight = true;

            int streamKThreshold = resolvedPrecision == KvCachePrecision.TurboQuant3 ? Math.Min(_leanAttnMinSeq, 256) : _leanAttnMinSeq;
            bool useStreamKFull = _useLeanAttnStreamK
                && resolvedPrecision is KvCachePrecision.TurboQuant3 or KvCachePrecision.Fp16 or KvCachePrecision.Q8_0
                && _headDim <= 512
                && (pos + 1) >= streamKThreshold;

            int streamKTile = 0;
            int streamKCtas = 0;
            int streamKLayers = 0;
            if (useStreamKFull)
            {
                int span = pos + 1;
                streamKTile = span >= 2048 ? 256 : (span >= 512 ? 128 : 64);
                int tilesPerHead = (span + streamKTile - 1) / streamKTile;
                int splitsPerHead = Math.Min(LeanMaxSplits, Math.Min(Math.Max(2, tilesPerHead), Math.Max(2, (128 + _nHeads - 1) / _nHeads)));
                streamKCtas = (int)Math.Min(256L, (long)_nHeads * splitsPerHead);
                for (int l = 0; l < LayerCount; l++)
                {
                    int sw = _layerWeights[l].SlidingWindow;
                    if (sw <= 0 || sw > streamKThreshold) streamKLayers++;
                }
            }

            var graphKey = new PagedGraphKey(
                dKPool,
                dVPool,
                dBlockTable,
                useCompactSwa ? dSwaKPool : IntPtr.Zero,
                useCompactSwa ? dSwaVPool : IntPtr.Zero,
                useCompactSwa ? dSwaBlockTable : IntPtr.Zero,
                blockSize,
                resolvedPrecision,
                wantHead,
                useStreamKFull,
                streamKTile,
                streamKCtas,
                BitConverter.SingleToInt32Bits(_modesTopP));

            IntPtr pagedGraph = EnsurePagedDecodeGraph(graphKey);
            if (pagedGraph != IntPtr.Zero)
            {
                _fusedArgmaxReady = false;
                CuDriver.Check(CuDriver.GraphLaunch(pagedGraph, _streamMain), "cuGraphLaunch(paged_decode)");
                System.Threading.Interlocked.Increment(ref _pagedDecodeGraphLaunches);
                if (streamKLayers > 0)
                {
                    System.Threading.Interlocked.Add(ref _leanAttnStreamKDispatches, streamKLayers);
                }
                if (wantHead && !logits.IsEmpty)
                {
                    CopyLogitsToHost(logits);
                    _pagedStagingInFlight = false;
                }
                return;
            }
            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "StreamSynchronize(pagedFallback)");
            _pagedStagingInFlight = false;
        }

        if (_dEmbdCache != IntPtr.Zero && _embdTokenToSlot != null && _embdTokenToSlot.TryGetValue(token, out int cachedSlot))
        {
            IntPtr srcCache = _dEmbdCache + (nint)((long)cachedSlot * _dim * sizeof(float));
            CuDriver.Check(CuDriver.MemcpyDtoDAsync(_dX, srcCache, (nuint)(_dim * sizeof(float)), IntPtr.Zero), "MemcpyDtoDAsync");
        }
        else
        {
            if (_hXPinned != IntPtr.Zero)
            {
                if (_pagedStagingInFlight)
                {
                    CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "StreamSynchronize(pagedNonGraphStaging)");
                    _pagedStagingInFlight = false;
                }
                ExtractScaledEmbedding(token, (float*)_hXPinned);
                CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dX, _hXPinned, (nuint)(_dim * sizeof(float)), IntPtr.Zero), "MemcpyHtoDAsync(embd)");
                _pagedStagingInFlight = true;
            }
            else
            {
                fixed (float* pX = _hX)
                {
                    ExtractScaledEmbedding(token, pX);
                    _gpu.CopyToDevice(_dX, (IntPtr)pX, (nuint)(_dim * sizeof(float)));
                }
            }

            if (_dEmbdCache != IntPtr.Zero && _embdTokenToSlot != null && _embdCacheTokens != null)
            {
                int slot = _embdCacheHead;
                _embdCacheHead = (_embdCacheHead + 1) % _embdCacheCapacity;
                int evictedToken = _embdCacheTokens[slot];
                if (evictedToken >= 0) _embdTokenToSlot.Remove(evictedToken);
                _embdCacheTokens[slot] = token;
                _embdTokenToSlot[token] = slot;
                IntPtr dstCache = _dEmbdCache + (nint)((long)slot * _dim * sizeof(float));
                CuDriver.Check(CuDriver.MemcpyDtoDAsync(dstCache, _dX, (nuint)(_dim * sizeof(float)), IntPtr.Zero), "MemcpyDtoDAsync");
            }
        }

        int qDim = _nHeads * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        int numLayers = _weights.BlockCount;

        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            var lw = _layerWeights[l];

            LaunchQkvSingle(lw, qDim, kvDim);

            if (lw.AttnQNormWeight != IntPtr.Zero)
                LaunchRmsNormHeads(_dQ, lw.AttnQNormWeight, _nHeads, _headDim, _weights.RmsNormEps);
            if (lw.AttnKNormWeight != IntPtr.Zero)
                LaunchRmsNormHeads(_dK, lw.AttnKNormWeight, _nHeadsKv, _headDim, _weights.RmsNormEps);

            LaunchRope(_dQ, _dK, pos);
            if (useCompactSwa)
            {
                if (lw.SlidingWindow > 0)
                {
                    int swaLayerIdx = _pagedSwaLayerIndex[l];
                    LaunchPagedKvStore(dSwaKPool, dSwaVPool, dSwaBlockTable, pos, swaLayerIdx, SwaLayerCount, blockSize, resolvedPrecision);
                    LaunchPagedAttention(dSwaKPool, dSwaVPool, dSwaBlockTable, pos, swaLayerIdx, SwaLayerCount, blockSize, resolvedPrecision, lw.AttnSinksWeight, lw.SlidingWindow);
                }
                else
                {
                    int fullLayerIdx = _pagedFullLayerIndex[l];
                    LaunchPagedKvStore(dKPool, dVPool, dBlockTable, pos, fullLayerIdx, FullAttentionLayerCount, blockSize, resolvedPrecision);
                    LaunchPagedAttention(dKPool, dVPool, dBlockTable, pos, fullLayerIdx, FullAttentionLayerCount, blockSize, resolvedPrecision, lw.AttnSinksWeight, 0);
                }
            }
            else
            {
                LaunchPagedKvStore(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, blockSize, resolvedPrecision);
                LaunchPagedAttention(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, blockSize, resolvedPrecision, lw.AttnSinksWeight, lw.SlidingWindow);
            }

            LaunchResidualProjSingle(lw.AttnOutType, _dAttnOut, lw.AttnOutWeight, _dAttnProj, qDim, dBias: lw.AttnOutBias);

            if (lw.IsMoe)
            {
                LaunchMoeFfnSingle(modelLayer, lw);
            }
            else
            {
                LaunchFfnSingle(lw);
                LaunchResidualProjSingle(lw.FfnDownType, _dFfnAct, lw.FfnDownWeight, _dFfnOut, _ffnDim);
            }
        }

        if (IsLastStage && computeLogits)
        {
            LaunchLmHeadAndScale(_dX);
            if (!logits.IsEmpty)
            {
                CopyLogitsToHost(logits);
                _pagedStagingInFlight = false;
            }
        }
    }

    private void UploadSingleTokenEmbeddingWithCache(int token, IntPtr stream)
    {
        if (_dEmbdCache != IntPtr.Zero && _embdTokenToSlot != null && _embdTokenToSlot.TryGetValue(token, out int cachedSlot))
        {
            IntPtr srcCache = _dEmbdCache + (nint)((long)cachedSlot * _dim * sizeof(float));
            CuDriver.Check(CuDriver.MemcpyDtoDAsync(_dX, srcCache, (nuint)(_dim * sizeof(float)), stream), "MemcpyDtoDAsync(pagedEmbdHit)");
            return;
        }

        if (_hXPinned != IntPtr.Zero)
        {
            ExtractScaledEmbedding(token, (float*)_hXPinned);
            CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dX, _hXPinned, (nuint)(_dim * sizeof(float)), stream), "MemcpyHtoDAsync(pagedEmbd)");
        }
        else
        {
            fixed (float* pX = _hX)
            {
                ExtractScaledEmbedding(token, pX);
                _gpu.CopyToDevice(_dX, (IntPtr)pX, (nuint)(_dim * sizeof(float)));
            }
        }

        if (_dEmbdCache != IntPtr.Zero && _embdTokenToSlot != null && _embdCacheTokens != null)
        {
            int slot = _embdCacheHead;
            _embdCacheHead = (_embdCacheHead + 1) % _embdCacheCapacity;
            int evictedToken = _embdCacheTokens[slot];
            if (evictedToken >= 0) _embdTokenToSlot.Remove(evictedToken);
            _embdCacheTokens[slot] = token;
            _embdTokenToSlot[token] = slot;
            IntPtr dstCache = _dEmbdCache + (nint)((long)slot * _dim * sizeof(float));
            CuDriver.Check(CuDriver.MemcpyDtoDAsync(dstCache, _dX, (nuint)(_dim * sizeof(float)), stream), "MemcpyDtoDAsync(pagedEmbdFill)");
        }
    }

    private IntPtr EnsurePagedDecodeGraph(PagedGraphKey key)
    {
        if (_graphDisabled) return IntPtr.Zero;
        if (_pagedDecodeGraphs.TryGetValue(key, out IntPtr cached))
            return cached;

        if (_pagedDecodeGraphs.Count >= MaxCachedPagedGraphs)
        {
            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "pre-evict sync(paged_graph)");
            DisposePagedDecodeGraphs();
        }

        bool capturing = false;
        try
        {
            if (key.UseStreamKFull)
            {
                // Allocate LeanAttention scratch BEFORE entering stream capture (cuMemAlloc is forbidden inside capture)
                EnsureLeanAttnScratch();
            }

            CuDriver.Check(CuDriver.StreamSynchronize(_streamMain), "pre-capture sync(paged_main)");
            CuDriver.Check(CuDriver.StreamSynchronize(_streamK), "pre-capture sync(paged_K)");
            CuDriver.Check(CuDriver.StreamSynchronize(_streamV), "pre-capture sync(paged_V)");
            CuDriver.Check(CuDriver.StreamBeginCapture(_streamMain, 0), "cuStreamBeginCapture(paged_decode)");
            capturing = true;

            EnqueuePagedDecodeForward(key, _streamMain);

            CuDriver.Check(CuDriver.StreamEndCapture(_streamMain, out IntPtr graph), "cuStreamEndCapture(paged_decode)");
            capturing = false;

            IntPtr exec;
            try
            {
                CuDriver.Check(CuDriver.GraphInstantiateWithFlags(out exec, graph, 0), "cuGraphInstantiate(paged_decode)");
            }
            finally
            {
                CuDriver.GraphDestroy(graph);
            }

            _pagedDecodeGraphs[key] = exec;
            return exec;
        }
        catch (Exception ex)
        {
            if (capturing)
            {
                if (CuDriver.StreamEndCapture(_streamMain, out IntPtr aborted) == 0 && aborted != IntPtr.Zero)
                    CuDriver.GraphDestroy(aborted);
            }
            GlacierDiagnostics.LogWarning($"[CUDA GPU] Paged CUDA Graph capture unavailable ({ex.Message}); falling back to direct stream launch.");
            _graphDisabled = true;
            return IntPtr.Zero;
        }
    }

    private void EnqueuePagedDecodeForward(PagedGraphKey key, IntPtr stream)
    {
        int qDim = _nHeads * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        int numLayers = _weights.BlockCount;
        bool useCompactSwa = key.DSwaKPool != IntPtr.Zero && key.DSwaVPool != IntPtr.Zero && key.DSwaBlockTable != IntPtr.Zero && SwaLayerCount > 0;

        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            var lw = _layerWeights[l];

            LaunchQkvSingle(lw, qDim, kvDim, stream);

            if (lw.AttnQNormWeight != IntPtr.Zero)
                LaunchRmsNormHeads(_dQ, lw.AttnQNormWeight, _nHeads, _headDim, _weights.RmsNormEps, hStream: stream);
            if (lw.AttnKNormWeight != IntPtr.Zero)
                LaunchRmsNormHeads(_dK, lw.AttnKNormWeight, _nHeadsKv, _headDim, _weights.RmsNormEps, hStream: stream);

            LaunchRopeDpos(_dQ, _dK, _dPos, hStream: stream);

            if (useCompactSwa)
            {
                if (lw.SlidingWindow > 0)
                {
                    int swaLayerIdx = _pagedSwaLayerIndex[l];
                    LaunchPagedKvStoreDpos(key.DSwaKPool, key.DSwaVPool, key.DSwaBlockTable, _dPos, swaLayerIdx, SwaLayerCount, key.BlockSize, key.Precision, stream);
                    LaunchPagedAttentionDpos(key.DSwaKPool, key.DSwaVPool, key.DSwaBlockTable, _dPos, swaLayerIdx, SwaLayerCount, key.BlockSize, key.Precision, lw.AttnSinksWeight, lw.SlidingWindow, key.UseStreamKFull, key.StreamKTile, key.StreamKCtas, stream);
                }
                else
                {
                    int fullLayerIdx = _pagedFullLayerIndex[l];
                    LaunchPagedKvStoreDpos(key.DKPool, key.DVPool, key.DBlockTable, _dPos, fullLayerIdx, FullAttentionLayerCount, key.BlockSize, key.Precision, stream);
                    LaunchPagedAttentionDpos(key.DKPool, key.DVPool, key.DBlockTable, _dPos, fullLayerIdx, FullAttentionLayerCount, key.BlockSize, key.Precision, lw.AttnSinksWeight, 0, key.UseStreamKFull, key.StreamKTile, key.StreamKCtas, stream);
                }
            }
            else
            {
                LaunchPagedKvStoreDpos(key.DKPool, key.DVPool, key.DBlockTable, _dPos, modelLayer, numLayers, key.BlockSize, key.Precision, stream);
                LaunchPagedAttentionDpos(key.DKPool, key.DVPool, key.DBlockTable, _dPos, modelLayer, numLayers, key.BlockSize, key.Precision, lw.AttnSinksWeight, lw.SlidingWindow, key.UseStreamKFull, key.StreamKTile, key.StreamKCtas, stream);
            }

            LaunchResidualProjSingle(lw.AttnOutType, _dAttnOut, lw.AttnOutWeight, _dAttnProj, qDim, stream, lw.AttnOutBias);

            if (lw.IsMoe)
            {
                LaunchMoeFfnSingle(modelLayer, lw, stream);
            }
            else
            {
                LaunchFfnSingle(lw, stream);
                LaunchResidualProjSingle(lw.FfnDownType, _dFfnAct, lw.FfnDownWeight, _dFfnOut, _ffnDim, stream);
            }
        }

        if (key.ComputeLogits)
        {
            LaunchLmHeadAndScale(_dX, stream);
        }
    }

    /// <summary>
    /// CLaSp (arXiv:2505.24178) CUDA PagedAttention trajectory capture: executes all layers against external
    /// paged KV pools while copying <c>LayerCount + 1</c> residual states <c>[h_0 .. h_L]</c> into
    /// <paramref name="flatTrajectoryOut"/>.
    /// </summary>
    public void ForwardCaptureLayerTrajectoryPaged(
        int token,
        int pos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        KvCachePrecision kvPrecision,
        Span<float> flatTrajectoryOut,
        Span<float> logits,
        IntPtr dSwaKPool = default,
        IntPtr dSwaVPool = default,
        IntPtr dSwaBlockTable = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (dKPool == IntPtr.Zero || dVPool == IntPtr.Zero || dBlockTable == IntPtr.Zero)
            throw new ArgumentException("PagedAttention device pointers must be non-zero.");
        ValidateTokenId(token);
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position must be in [0, {_maxSeqLen}).");
        if (flatTrajectoryOut.Length < (LayerCount + 1) * _dim)
            throw new ArgumentException($"Trajectory buffer too small ({flatTrajectoryOut.Length} < {(LayerCount + 1) * _dim}).", nameof(flatTrajectoryOut));
        if (IsLastStage && !logits.IsEmpty && logits.Length < _weights.VocabSize)
            throw new ArgumentException($"Logits buffer too small ({logits.Length} < {_weights.VocabSize}).", nameof(logits));

        KvCachePrecision resolvedPrecision = ResolvePagedKvPrecision(kvPrecision);
        _gpu.MakeCurrent();
        _fusedArgmaxReady = false;
        UploadSingleTokenEmbedding(token, IntPtr.Zero);

        int qDim = _nHeads * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        int numLayers = _weights.BlockCount;
        bool useCompactSwa = dSwaKPool != IntPtr.Zero && dSwaVPool != IntPtr.Zero && dSwaBlockTable != IntPtr.Zero && SwaLayerCount > 0;
        nuint stateBytes = (nuint)(_dim * sizeof(float));

        fixed (float* pTraj = flatTrajectoryOut)
        {
            CuDriver.Check(CuDriver.MemcpyDtoHAsync((IntPtr)pTraj, _dX, stateBytes, IntPtr.Zero), "MemcpyDtoHAsync(claspPaged_h0)");
            for (int l = 0; l < LayerCount; l++)
            {
                EnqueueSinglePagedLayer(l, pos, qDim, kvDim, numLayers, blockSize, resolvedPrecision, useCompactSwa, dKPool, dVPool, dBlockTable, dSwaKPool, dSwaVPool, dSwaBlockTable);
                CuDriver.Check(CuDriver.MemcpyDtoHAsync((IntPtr)(pTraj + (l + 1) * _dim), _dX, stateBytes, IntPtr.Zero), "MemcpyDtoHAsync(claspPaged_hl)");
            }

            if (IsLastStage && !logits.IsEmpty)
                LaunchLmHeadAndScale(_dX);

            _gpu.Synchronize();
        }

        if (IsLastStage && !logits.IsEmpty)
            CopyLogitsToHost(logits);
    }

    /// <summary>
    /// CLaSp (arXiv:2505.24178) CUDA PagedAttention fast layer-skip draft pass: runs strictly the layers
    /// where <paramref name="activeLayerMask"/>[l] is <c>true</c> against external paged KV pools.
    /// </summary>
    public void ForwardLayerSkipPaged(
        int token,
        int pos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        KvCachePrecision kvPrecision,
        ReadOnlySpan<bool> activeLayerMask,
        Span<float> logits,
        IntPtr dSwaKPool = default,
        IntPtr dSwaVPool = default,
        IntPtr dSwaBlockTable = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (dKPool == IntPtr.Zero || dVPool == IntPtr.Zero || dBlockTable == IntPtr.Zero)
            throw new ArgumentException("PagedAttention device pointers must be non-zero.");
        ValidateTokenId(token);
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position must be in [0, {_maxSeqLen}).");
        if (activeLayerMask.Length < LayerCount)
            throw new ArgumentException($"Active layer mask length {activeLayerMask.Length} < LayerCount {LayerCount}.", nameof(activeLayerMask));
        if (IsLastStage && !logits.IsEmpty && logits.Length < _weights.VocabSize)
            throw new ArgumentException($"Logits buffer too small ({logits.Length} < {_weights.VocabSize}).", nameof(logits));

        KvCachePrecision resolvedPrecision = ResolvePagedKvPrecision(kvPrecision);
        _gpu.MakeCurrent();
        _fusedArgmaxReady = false;
        if (_expertSlabCache != null && (_firstMoeLocalLayer < 0 || !activeLayerMask[_firstMoeLocalLayer]))
        {
            _expertSlabCache.BeginTokenEpoch(IntPtr.Zero);
        }

        UploadSingleTokenEmbedding(token, IntPtr.Zero);

        int qDim = _nHeads * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        int numLayers = _weights.BlockCount;
        bool useCompactSwa = dSwaKPool != IntPtr.Zero && dSwaVPool != IntPtr.Zero && dSwaBlockTable != IntPtr.Zero && SwaLayerCount > 0;

        for (int l = 0; l < LayerCount; l++)
        {
            if (!activeLayerMask[l]) continue;
            EnqueueSinglePagedLayer(l, pos, qDim, kvDim, numLayers, blockSize, resolvedPrecision, useCompactSwa, dKPool, dVPool, dBlockTable, dSwaKPool, dSwaVPool, dSwaBlockTable);
        }

        if (IsLastStage && !logits.IsEmpty)
        {
            LaunchLmHeadAndScale(_dX);
            CopyLogitsToHost(logits);
        }
        else
        {
            _gpu.Synchronize();
        }
    }

    private void EnqueueSinglePagedLayer(
        int l,
        int pos,
        int qDim,
        int kvDim,
        int numLayers,
        int blockSize,
        KvCachePrecision resolvedPrecision,
        bool useCompactSwa,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        IntPtr dSwaKPool,
        IntPtr dSwaVPool,
        IntPtr dSwaBlockTable)
    {
        int modelLayer = StartLayer + l;
        var lw = _layerWeights[l];

        LaunchQkvSingle(lw, qDim, kvDim);

        if (lw.AttnQNormWeight != IntPtr.Zero)
            LaunchRmsNormHeads(_dQ, lw.AttnQNormWeight, _nHeads, _headDim, _weights.RmsNormEps);
        if (lw.AttnKNormWeight != IntPtr.Zero)
            LaunchRmsNormHeads(_dK, lw.AttnKNormWeight, _nHeadsKv, _headDim, _weights.RmsNormEps);

        LaunchRope(_dQ, _dK, pos);
        if (useCompactSwa)
        {
            if (lw.SlidingWindow > 0)
            {
                int swaLayerIdx = _pagedSwaLayerIndex[l];
                LaunchPagedKvStore(dSwaKPool, dSwaVPool, dSwaBlockTable, pos, swaLayerIdx, SwaLayerCount, blockSize, resolvedPrecision);
                LaunchPagedAttention(dSwaKPool, dSwaVPool, dSwaBlockTable, pos, swaLayerIdx, SwaLayerCount, blockSize, resolvedPrecision, lw.AttnSinksWeight, lw.SlidingWindow);
            }
            else
            {
                int fullLayerIdx = _pagedFullLayerIndex[l];
                LaunchPagedKvStore(dKPool, dVPool, dBlockTable, pos, fullLayerIdx, FullAttentionLayerCount, blockSize, resolvedPrecision);
                LaunchPagedAttention(dKPool, dVPool, dBlockTable, pos, fullLayerIdx, FullAttentionLayerCount, blockSize, resolvedPrecision, lw.AttnSinksWeight, 0);
            }
        }
        else
        {
            LaunchPagedKvStore(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, blockSize, resolvedPrecision);
            LaunchPagedAttention(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, blockSize, resolvedPrecision, lw.AttnSinksWeight, lw.SlidingWindow);
        }

        LaunchResidualProjSingle(lw.AttnOutType, _dAttnOut, lw.AttnOutWeight, _dAttnProj, qDim, dBias: lw.AttnOutBias);

        if (lw.IsMoe)
        {
            LaunchMoeFfnSingle(modelLayer, lw);
        }
        else
        {
            LaunchFfnSingle(lw);
            LaunchResidualProjSingle(lw.FfnDownType, _dFfnAct, lw.FfnDownWeight, _dFfnOut, _ffnDim);
        }
    }

    /// <summary>
    /// Copies the final post-layers hidden state (<c>_dX</c>, length <c>EmbeddingLength</c>) from the most recent
    /// single-token forward pass into <paramref name="destination"/> (for EAGLE-3 / P-EAGLE / MTP draft heads).
    /// </summary>
    public void CopyLastHiddenState(Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length < _dim)
            throw new ArgumentException($"Destination span too small ({destination.Length} < {_dim}).", nameof(destination));
        _gpu.MakeCurrent();
        fixed (float* pDst = destination)
        {
            _gpu.CopyToHost((IntPtr)pDst, _dX, (nuint)((long)_dim * sizeof(float)));
        }
    }

    /// <summary>
    /// Executes batched prefill (chunked internally by EffectiveBatchSize) against an external PagedAttention KV block pool using <see cref="KvPrecision"/>.
    /// </summary>
    public void ForwardPagedBatch(
        ReadOnlySpan<int> tokens,
        int startPos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        Span<float> logits = default,
        bool computeLogits = true)
    {
        ForwardPagedBatch(tokens, startPos, dKPool, dVPool, dBlockTable, blockSize, KvPrecision, logits, computeLogits);
    }

    /// <summary>
    /// Executes batched prefill (chunked internally by EffectiveBatchSize) against an external PagedAttention KV block pool using <paramref name="kvPrecision"/>.
    /// </summary>
    public void ForwardPagedBatch(
        ReadOnlySpan<int> tokens,
        int startPos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        KvCachePrecision kvPrecision,
        Span<float> logits = default,
        bool computeLogits = true)
    {
        ForwardPagedBatch(tokens, startPos, dKPool, dVPool, dBlockTable, blockSize, kvPrecision, logits, computeLogits, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero);
    }

    /// <summary>
    /// Executes batched prefill (chunked internally by EffectiveBatchSize) against an external PagedAttention KV block pool,
    /// optionally routing sliding-window attention layers to a compact SWA ring-buffer pool.
    /// </summary>
    public void ForwardPagedBatch(
        ReadOnlySpan<int> tokens,
        int startPos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        KvCachePrecision kvPrecision,
        Span<float> logits,
        bool computeLogits,
        IntPtr dSwaKPool,
        IntPtr dSwaVPool,
        IntPtr dSwaBlockTable) =>
        ForwardPagedBatch(
            tokens,
            startPos,
            dKPool,
            dVPool,
            dBlockTable,
            blockSize,
            kvPrecision,
            logits,
            computeLogits,
            dSwaKPool,
            dSwaVPool,
            dSwaBlockTable,
            hiddenStatesOut: Span<float>.Empty);

    public void ForwardPagedBatch(
        ReadOnlySpan<int> tokens,
        int startPos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        KvCachePrecision kvPrecision,
        Span<float> logits,
        bool computeLogits,
        IntPtr dSwaKPool,
        IntPtr dSwaVPool,
        IntPtr dSwaBlockTable,
        Span<float> hiddenStatesOut)
    {
        if (tokens.IsEmpty) return;
        if (startPos < 0)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, "Start position must be non-negative.");
        if (blockSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(blockSize), blockSize, "Block size must be positive.");
        if (dKPool == IntPtr.Zero || dVPool == IntPtr.Zero || dBlockTable == IntPtr.Zero)
            throw new ArgumentException("PagedAttention device pointers must be non-zero.");
        if (!hiddenStatesOut.IsEmpty && hiddenStatesOut.Length < checked(tokens.Length * _dim))
            throw new ArgumentException($"hiddenStatesOut too small ({hiddenStatesOut.Length} < {tokens.Length * _dim}).", nameof(hiddenStatesOut));
        KvCachePrecision resolvedPrecision = ResolvePagedKvPrecision(kvPrecision);
        ValidateTokenIds(tokens, nameof(tokens));

        _gpu.MakeCurrent();

        int totalTokens = tokens.Length;
        int offset = 0;
        while (offset < totalTokens)
        {
            int batchSize = Math.Min(totalTokens - offset, _effectiveBatchSize);
            bool isLastChunk = (offset + batchSize == totalTokens);
            Span<float> chunkHidden = hiddenStatesOut.IsEmpty
                ? Span<float>.Empty
                : hiddenStatesOut.Slice(offset * _dim, batchSize * _dim);
            ForwardPagedBatchChunk(
                tokens.Slice(offset, batchSize),
                startPos + offset,
                dKPool,
                dVPool,
                dBlockTable,
                blockSize,
                resolvedPrecision,
                isLastChunk && computeLogits ? logits : Span<float>.Empty,
                isLastChunk && computeLogits,
                dSwaKPool,
                dSwaVPool,
                dSwaBlockTable,
                chunkHidden);
            offset += batchSize;
        }
    }

    /// <summary>
    /// Executes batched speculative verification against an external PagedAttention KV pool, emitting full
    /// vocabulary logits for EVERY token in <paramref name="tokens"/> and honoring opt-in <see cref="MoeSpecBudget"/>.
    /// </summary>
    public void VerifyPagedBatch(
        ReadOnlySpan<int> tokens,
        int startPos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        KvCachePrecision kvPrecision,
        Span<float> batchLogitsOut,
        IntPtr dSwaKPool = default,
        IntPtr dSwaVPool = default,
        IntPtr dSwaBlockTable = default,
        Span<float> hiddenStatesOut = default)
    {
        if (tokens.IsEmpty) return;
        if (startPos < 0)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, "Start position must be non-negative.");
        if (blockSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(blockSize), blockSize, "Block size must be positive.");
        if (dKPool == IntPtr.Zero || dVPool == IntPtr.Zero || dBlockTable == IntPtr.Zero)
            throw new ArgumentException("PagedAttention device pointers must be non-zero.");
        int vocabSize = _weights.VocabSize;
        if (batchLogitsOut.Length < checked(tokens.Length * vocabSize))
            throw new ArgumentException($"batchLogitsOut too small ({batchLogitsOut.Length} < {tokens.Length * vocabSize}).", nameof(batchLogitsOut));
        if (!hiddenStatesOut.IsEmpty && hiddenStatesOut.Length < checked(tokens.Length * _dim))
            throw new ArgumentException($"hiddenStatesOut too small ({hiddenStatesOut.Length} < {tokens.Length * _dim}).", nameof(hiddenStatesOut));

        KvCachePrecision resolvedPrecision = ResolvePagedKvPrecision(kvPrecision);
        ValidateTokenIds(tokens, nameof(tokens));
        _gpu.MakeCurrent();

        int totalTokens = tokens.Length;
        int offset = 0;
        while (offset < totalTokens)
        {
            int batchSize = Math.Min(totalTokens - offset, _effectiveBatchSize);
            Span<float> chunkHidden = hiddenStatesOut.IsEmpty
                ? Span<float>.Empty
                : hiddenStatesOut.Slice(offset * _dim, batchSize * _dim);

            ForwardPagedBatchChunk(
                tokens.Slice(offset, batchSize),
                startPos + offset,
                dKPool,
                dVPool,
                dBlockTable,
                blockSize,
                resolvedPrecision,
                Span<float>.Empty,
                computeLogits: false,
                dSwaKPool,
                dSwaVPool,
                dSwaBlockTable,
                chunkHidden,
                isSpecVerify: true);

            if (IsLastStage)
            {
                for (int t = 0; t < batchSize; t++)
                {
                    IntPtr dXt = _dXBatch + (nint)((long)t * _dim * sizeof(float));
                    LaunchLmHeadAndScale(dXt);
                    CopyLogitsToHost(batchLogitsOut.Slice((offset + t) * vocabSize, vocabSize));
                }
            }
            offset += batchSize;
        }
    }

    private void ForwardPagedBatchChunk(
        ReadOnlySpan<int> chunkTokens,
        int chunkStartPos,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int blockSize,
        KvCachePrecision kvPrecision,
        Span<float> logits,
        bool computeLogits,
        IntPtr dSwaKPool,
        IntPtr dSwaVPool,
        IntPtr dSwaBlockTable,
        Span<float> chunkHiddenOut,
        bool isSpecVerify = false)
    {
        int batchSize = chunkTokens.Length;
        int qDim = _nHeads * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        int numLayers = _weights.BlockCount;
        bool useCompactSwa = dSwaKPool != IntPtr.Zero && dSwaVPool != IntPtr.Zero && dSwaBlockTable != IntPtr.Zero && SwaLayerCount > 0;

        ValidateTokenIds(chunkTokens, nameof(chunkTokens));
        fixed (float* pXBatch = _hXBatch)
        {
            ExtractScaledEmbeddingsBatch(chunkTokens, pXBatch, batchSize);
            _gpu.CopyToDevice(_dXBatch, (IntPtr)pXBatch, (nuint)(batchSize * _dim * sizeof(float)));
        }

        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            var lw = _layerWeights[l];

            bool qkvQ8K = ShouldUseFusedQ8KBatch(lw, batchSize);
            if (qkvQ8K)
                LaunchRmsNormQ8_KBatch(_dXBatch, lw.AttnNormWeight, IntPtr.Zero, _dim, _weights.RmsNormEps, batchSize);
            else
                LaunchRmsNormBatch(_dXBatch, lw.AttnNormWeight, _dNormXBatch, _dim, _weights.RmsNormEps, batchSize);
            LaunchQkvBatch(lw, qDim, kvDim, batchSize, alreadyQuantizedQ8K: qkvQ8K);

            if (lw.AttnQNormWeight != IntPtr.Zero)
                LaunchRmsNormBatchHeads(_dQBatch, lw.AttnQNormWeight, _nHeads, _headDim, batchSize, _weights.RmsNormEps);
            if (lw.AttnKNormWeight != IntPtr.Zero)
                LaunchRmsNormBatchHeads(_dKBatch, lw.AttnKNormWeight, _nHeadsKv, _headDim, batchSize, _weights.RmsNormEps);

            LaunchRopeBatch(_dQBatch, _dKBatch, chunkStartPos, batchSize);
            if (useCompactSwa)
            {
                if (lw.SlidingWindow > 0)
                {
                    int swaLayerIdx = _pagedSwaLayerIndex[l];
                    LaunchPagedKvStoreBatch(dSwaKPool, dSwaVPool, dSwaBlockTable, chunkStartPos, batchSize, swaLayerIdx, SwaLayerCount, blockSize, kvPrecision);
                    LaunchPagedAttentionBatch(dSwaKPool, dSwaVPool, dSwaBlockTable, chunkStartPos, batchSize, swaLayerIdx, SwaLayerCount, blockSize, kvPrecision, lw.AttnSinksWeight, lw.SlidingWindow);
                }
                else
                {
                    int fullLayerIdx = _pagedFullLayerIndex[l];
                    LaunchPagedKvStoreBatch(dKPool, dVPool, dBlockTable, chunkStartPos, batchSize, fullLayerIdx, FullAttentionLayerCount, blockSize, kvPrecision);
                    LaunchPagedAttentionBatch(dKPool, dVPool, dBlockTable, chunkStartPos, batchSize, fullLayerIdx, FullAttentionLayerCount, blockSize, kvPrecision, lw.AttnSinksWeight, 0);
                }
            }
            else
            {
                LaunchPagedKvStoreBatch(dKPool, dVPool, dBlockTable, chunkStartPos, batchSize, modelLayer, numLayers, blockSize, kvPrecision);
                LaunchPagedAttentionBatch(dKPool, dVPool, dBlockTable, chunkStartPos, batchSize, modelLayer, numLayers, blockSize, kvPrecision, lw.AttnSinksWeight, lw.SlidingWindow);
            }

            LaunchResidualProjBatch(lw.AttnOutType, _dAttnOutBatch, lw.AttnOutWeight, _dAttnProjBatch, qDim, batchSize, dBias: lw.AttnOutBias);

            if (lw.IsMoe)
            {
                LaunchMoeFfnBatch(modelLayer, lw, batchSize, isSpecVerify: isSpecVerify);
            }
            else
            {
                bool ffnQ8K = ShouldUseFusedQ8KFfn(lw, batchSize);
                bool ffnDownQ8K = !_useDequantF16Mma && !_useF16MmaFast && CanUseMmaQ8K(lw.FfnDownType, _ffnDim, batchSize);
                if (ffnQ8K)
                    LaunchRmsNormQ8_KBatch(_dXBatch, lw.FfnNormWeight, IntPtr.Zero, _dim, _weights.RmsNormEps, batchSize);
                else
                    LaunchRmsNormBatch(_dXBatch, lw.FfnNormWeight, _dNormXBatch, _dim, _weights.RmsNormEps, batchSize);

                LaunchFfnBatch(lw, batchSize, alreadyQuantizedQ8K: ffnQ8K, quantizeOutQ8K: ffnQ8K && ffnDownQ8K);

                LaunchResidualProjBatch(lw.FfnDownType, _dFfnActBatch, lw.FfnDownWeight, _dFfnOutBatch, _ffnDim, batchSize, alreadyQuantizedQ8K: ffnQ8K && ffnDownQ8K);
            }
        }

        if (!chunkHiddenOut.IsEmpty)
        {
            fixed (float* pHidden = chunkHiddenOut)
            {
                _gpu.CopyToHost((IntPtr)pHidden, _dXBatch, (nuint)((long)batchSize * _dim * sizeof(float)));
            }
        }

        if (IsLastStage && computeLogits)
        {
            int lastTokenIdx = batchSize - 1;
            IntPtr dXLast = _dXBatch + lastTokenIdx * _dim * sizeof(float);
            LaunchLmHeadAndScale(dXLast);
            if (!logits.IsEmpty)
            {
                CopyLogitsToHost(logits);
            }
        }
    }

    private void RunCudaProfileBreakdown()
    {
        if (LayerCount <= 0) return;
        _gpu.MakeCurrent();
        CuDriver.EventCreate(out IntPtr ev0, 0);
        CuDriver.EventCreate(out IntPtr ev1, 0);
        try
        {
            var l0 = _layerWeights[0];
            int qDim = _nHeads * _headDim;
            int kvDim = _nHeadsKv * _headDim;

            // Single-token graph & per-op timing
            float TimeMain(int iters, Action fn)
            {
                fn();
                CuDriver.StreamSynchronize(_streamMain);
                CuDriver.EventRecord(ev0, _streamMain);
                for (int i = 0; i < iters; i++) fn();
                CuDriver.EventRecord(ev1, _streamMain);
                CuDriver.EventSynchronize(ev1);
                CuDriver.EventElapsedTime(out float ms, ev0, ev1);
                return ms / iters;
            }

            float fullTokMs = TimeMain(10, () => Forward(1000, 1, null, Span<float>.Empty, computeLogits: true));
            float layersOnlyMs = TimeMain(10, () => Forward(1000, 1, null, Span<float>.Empty, computeLogits: false));
            float lmHeadMs = TimeMain(10, () => LaunchLmHeadAndScale(_dX, _streamMain));
            float qkv1Ms = TimeMain(20, () => LaunchQkvSingle(l0, qDim, kvDim, _streamMain));
            float attnOut1Ms = TimeMain(20, () => LaunchResidualProjSingle(l0.AttnOutType, _dAttnOut, l0.AttnOutWeight, _dAttnProj, qDim, _streamMain));
            float ffnGateUp1Ms = TimeMain(20, () => LaunchFfnSingle(l0, _streamMain));
            float ffnDown1Ms = TimeMain(20, () => LaunchResidualProjSingle(l0.FfnDownType, _dFfnAct, l0.FfnDownWeight, _dFfnOut, _ffnDim, _streamMain));

            // Batched prefill timing (496 tokens -> 8 Y-tiles)
            int pb = Math.Min(496, MaxBatchSize);
            int[] tok496 = new int[pb];
            Array.Fill(tok496, 1000);
            float TimeBatch(int iters, Action fn)
            {
                fn();
                CuDriver.CtxSynchronize();
                CuDriver.EventRecord(ev0, IntPtr.Zero);
                for (int i = 0; i < iters; i++) fn();
                CuDriver.EventRecord(ev1, IntPtr.Zero);
                CuDriver.EventSynchronize(ev1);
                CuDriver.EventElapsedTime(out float ms, ev0, ev1);
                return ms / iters;
            }

            float fullBatchMs = TimeBatch(3, () => ForwardBatchChunk(tok496, 0, default, default, Span<float>.Empty, computeLogits: true));
            float rmsDimMs = TimeBatch(10, () => LaunchRmsNormBatch(_dXBatch, l0.AttnNormWeight, _dNormXBatch, _dim, _weights.RmsNormEps, pb));
            float quantDimMs = TimeBatch(10, () => LaunchQuantQ8_KBatch(_dNormXBatch, _dim, pb));
            float qkvBMs = TimeBatch(10, () => LaunchQkvBatch(l0, qDim, kvDim, pb));
            float attnBMs = TimeBatch(10, () => LaunchAttentionBatch(0, 0, pb));
            float attnOutBMs = TimeBatch(10, () => LaunchResidualProjBatch(l0.AttnOutType, _dAttnOutBatch, l0.AttnOutWeight, _dAttnProjBatch, qDim, pb));
            float ffnUpGateBMs = TimeBatch(10, () => LaunchFfnBatch(l0, pb));
            float swigluOnlyMs = TimeBatch(10, () => LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, pb * _ffnDim));
            float quantFfnMs = TimeBatch(10, () => LaunchQuantQ8_KBatch(_dFfnActBatch, _ffnDim, pb));
            float ffnDownBMs = TimeBatch(10, () => LaunchResidualProjBatch(l0.FfnDownType, _dFfnActBatch, l0.FfnDownWeight, _dFfnOutBatch, _ffnDim, pb));

            GlacierDiagnostics.LogInformation(
                $"[CUDA PROFILE Qwen2] Graph={!_graphDisabled} | FullTok={fullTokMs:F2} ms ({1000f / fullTokMs:F1} tok/s) | LayersOnly={layersOnlyMs:F2} ms | LMHead={lmHeadMs:F2} ms\n" +
                $"  Single L0 ({LayerCount}x): QKV={qkv1Ms * 1000:F1} us | AttnOut={attnOut1Ms * 1000:F1} us | FfnGateUp={ffnGateUp1Ms * 1000:F1} us | FfnDown={ffnDown1Ms * 1000:F1} us\n" +
                $"  Batch(b={pb}, {LayerCount}x): Full={fullBatchMs:F2} ms ({pb * 1000f / fullBatchMs:F1} tok/s) | Rms={rmsDimMs:F3} ms | QuantDim={quantDimMs:F3} ms | QKV={qkvBMs:F3} ms | Attn={attnBMs:F3} ms | AttnOut={attnOutBMs:F3} ms | FfnGU={ffnUpGateBMs:F3} ms (SwiGLU={swigluOnlyMs:F3} ms) | QuantFfn={quantFfnMs:F3} ms | FfnDown={ffnDownBMs:F3} ms");

            ResetKvCache();
        }
        finally
        {
            CuDriver.EventDestroy(ev0);
            CuDriver.EventDestroy(ev1);
        }
    }

    private static void NormalizeL2Vector(Span<float> vec)
    {
        float sumSq = 0f;
        for (int i = 0; i < vec.Length; i++)
        {
            sumSq += vec[i] * vec[i];
        }

        if (sumSq > 0f)
        {
            float invNorm = 1.0f / MathF.Sqrt(sumSq);
            for (int i = 0; i < vec.Length; i++)
            {
                vec[i] *= invNorm;
            }
        }
    }
}
