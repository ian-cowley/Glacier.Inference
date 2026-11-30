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
    private void EnsureBatchBuffers(int chunkCapacity)
    {
        if (_allocatedBatchCapacity >= chunkCapacity)
            return;

        int newCap = Math.Max(chunkCapacity, Math.Max(_allocatedBatchCapacity * 2, 32));

        _dXBatch?.Dispose();
        _dNormXBatch?.Dispose();
        if (_uploadEmbeddingBatch != null)
        {
            _uploadEmbeddingBatch.Unmap(0);
            _uploadEmbeddingBatch.Dispose();
            _uploadEmbeddingBatch = null;
            _pUploadEmbeddingBatch = null;
        }
        _dQBatch?.Dispose();
        _dQGateBatch?.Dispose();
        _dQFullBatch?.Dispose();
        _dKBatch?.Dispose();
        _dVBatch?.Dispose();
        _dAttnOutBatch?.Dispose();
        _dGdnQkvBatch?.Dispose();
        _dGdnConvOutBatch?.Dispose();
        _dGdnZBatch?.Dispose();
        _dGdnABatch?.Dispose();
        _dGdnBBatch?.Dispose();
        _dGdnYBatch?.Dispose();
        _dAttnProjOutBatch?.Dispose();
        _dMlpNormBatch?.Dispose();
        _dMlpGateBatch?.Dispose();
        _dMlpUpBatch?.Dispose();
        _dMlpActBatch?.Dispose();
        _dMlpOutBatch?.Dispose();
        _dRouterLogitsBatch?.Dispose();
        _dTopKIndicesBatch?.Dispose();
        _dTopKWeightsBatch?.Dispose();

        int qDim = _nHeads * _headDim;
        int kvDim = _headsKv * _headDim;
        int mlpDim = Math.Max(1, _ffnDim);

        _dXBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _dim * sizeof(float)));
        _dNormXBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _dim * sizeof(float)));

        _uploadEmbeddingBatch = _ctx.CreateUploadBuffer((ulong)(newCap * _dim * sizeof(float)));
        void* pUpload = null;
        _uploadEmbeddingBatch.Map(0, null, &pUpload);
        _pUploadEmbeddingBatch = (float*)pUpload;

        _dQBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * qDim * sizeof(float)));
        _dQGateBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * qDim * sizeof(float)));
        _dQFullBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * 2 * qDim * sizeof(float)));
        _dKBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * kvDim * sizeof(float)));
        _dVBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * kvDim * sizeof(float)));
        _dAttnOutBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * qDim * sizeof(float)));

        _dGdnQkvBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _gdnConvChannels * sizeof(float)));
        _dGdnConvOutBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _gdnConvChannels * sizeof(float)));
        _dGdnZBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _ssmInnerSize * sizeof(float)));
        _dGdnABatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _ssmHeads * sizeof(float)));
        _dGdnBBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _ssmHeads * sizeof(float)));
        _dGdnYBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _ssmInnerSize * sizeof(float)));
        _dAttnProjOutBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _dim * sizeof(float)));

        _dMlpNormBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _dim * sizeof(float)));
        _dMlpGateBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * mlpDim * sizeof(float)));
        _dMlpUpBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * mlpDim * sizeof(float)));
        _dMlpActBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * mlpDim * sizeof(float)));
        _dMlpOutBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * _dim * sizeof(float)));

        if (_weights.IsMoe)
        {
            int numExperts = _weights.ExpertCount;
            int topK = _weights.ExpertUsedCount;
            _dRouterLogitsBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * numExperts * sizeof(float)));
            _dTopKIndicesBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * topK * sizeof(uint)));
            _dTopKWeightsBatch = _ctx.CreateDeviceBuffer((ulong)(newCap * topK * sizeof(float)));
        }

        EnsureQwen4ExpBatchBuffers(newCap);
        _allocatedBatchCapacity = newCap;
    }

    private void DispatchGemmBatch(
        ID3D12GraphicsCommandList cmdList,
        GgufType type,
        ID3D12Resource? y,
        ID3D12Resource x,
        ulong wGpuVirtualAddress,
        int kCols,
        int mRows,
        int batchSize,
        ID3D12Resource? bias = null,
        ID3D12Resource? residual = null)
    {
        cmdList.SetComputeRootSignature(_sigGemmBatch);
        if (type == GgufType.Q4_K)
            cmdList.SetPipelineState(_psoGemmQ4KBatch);
        else if (type == GgufType.Q6_K)
            cmdList.SetPipelineState(_psoGemmQ6KBatch);
        else if (type == GgufType.Q8_0)
            cmdList.SetPipelineState(_psoGemmQ8_0Batch);
        else if (type == GgufType.Q4_0)
            cmdList.SetPipelineState(_psoGemmQ4_0Batch);
        else if (type == GgufType.Q5_0)
            cmdList.SetPipelineState(_psoGemmQ5_0Batch);
        else if (type == GgufType.F32)
            cmdList.SetPipelineState(_psoGemmFp32Batch);
        else if (type == GgufType.Q3_K)
            cmdList.SetPipelineState(_psoGemmQ3KBatch);
        else if (type == GgufType.Q5_K)
            cmdList.SetPipelineState(_psoGemmQ5KBatch);
        else if (type == GgufType.Q2_K)
            cmdList.SetPipelineState(_psoGemmQ2_KBatch);
        else if (type == GgufType.Q2_0)
            cmdList.SetPipelineState(_psoGemmQ2_0Batch);
        else if (type == GgufType.GgmlQ2_0)
            cmdList.SetPipelineState(_psoGemmGgmlQ2_0Batch);
        else if (type == GgufType.IQ2_XXS)
            cmdList.SetPipelineState(_psoGemmIQ2_XXSBatch);
        else if (type == GgufType.IQ2_XS)
            cmdList.SetPipelineState(_psoGemmIQ2_XSBatch);
        else if (type == GgufType.IQ2_S)
            cmdList.SetPipelineState(_psoGemmIQ2_SBatch);
        else if (type == GgufType.IQ3_XXS)
            cmdList.SetPipelineState(_psoGemmIQ3_XXSBatch);
        else if (type == GgufType.IQ4_NL)
            cmdList.SetPipelineState(_psoGemmIQ4_NLBatch);
        else if (type == GgufType.IQ4_XS)
            cmdList.SetPipelineState(_psoGemmIQ4_XSBatch);
        else if (type == GgufType.IQ3_S)
            cmdList.SetPipelineState(_psoGemmIQ3_SBatch);
        else if (type is GgufType.Ternary_1_58 or GgufType.PQ2_0)
            cmdList.SetPipelineState(_psoGemmTernaryBatch);
        else if (type == GgufType.BF16)
            cmdList.SetPipelineState(_psoGemmBf16Batch);
        else
            throw new NotSupportedException($"Direct3D 12 batch GEMM does not support tensor quantization type {type}.");

        uint* pConsts = stackalloc uint[6];
        pConsts[0] = (uint)kCols;
        pConsts[1] = (uint)mRows;
        pConsts[2] = (uint)batchSize;
        pConsts[3] = (uint)(bias != null ? 1 : 0);
        pConsts[4] = (uint)(residual != null ? 1 : 0);
        pConsts[5] = (uint)(y != null ? 1 : 0);
        cmdList.SetComputeRoot32BitConstants(0, 6, (IntPtr)pConsts, 0);

        cmdList.SetComputeRootShaderResourceView(1, wGpuVirtualAddress);
        cmdList.SetComputeRootShaderResourceView(2, bias != null ? bias.GPUVirtualAddress : _ctx.DummyBuffer.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(3, x.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(4, residual != null ? residual.GPUVirtualAddress : _ctx.DummyBuffer.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(5, y != null ? y.GPUVirtualAddress : _ctx.DummyBuffer.GPUVirtualAddress);

        bool is8TokenTile = type is GgufType.Q4_K or GgufType.Q6_K or GgufType.Q8_0 or GgufType.F32 or GgufType.Q3_K or GgufType.Q5_K or GgufType.Ternary_1_58 or GgufType.PQ2_0;
        uint groupsY = is8TokenTile ? (uint)(batchSize + 7) / 8 : (uint)(batchSize + 31) / 32;
        cmdList.Dispatch((uint)(mRows + 3) / 4, groupsY, 1);
    }

    private void DispatchRmsNormBatch(
        ID3D12GraphicsCommandList cmdList,
        ID3D12Resource x,
        ID3D12Resource weight,
        ID3D12Resource dst,
        int size,
        int batchSize,
        float eps)
    {
        cmdList.SetComputeRootSignature(_sigRmsNormBatch);
        cmdList.SetPipelineState(_psoRmsNormBatch);

        uint* pConsts = stackalloc uint[3];
        pConsts[0] = (uint)size;
        *(float*)(&pConsts[1]) = eps;
        pConsts[2] = (uint)batchSize;
        cmdList.SetComputeRoot32BitConstants(0, 3, (IntPtr)pConsts, 0);

        cmdList.SetComputeRootShaderResourceView(1, weight.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(2, x.GPUVirtualAddress);
        cmdList.SetComputeRootUnorderedAccessView(3, dst.GPUVirtualAddress);

        cmdList.Dispatch((uint)batchSize, 1, 1);
    }

    public void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
    {
        ForwardBatchStage(tokens, startPos, default, default, logits, computeLogits);
    }

    public void ForwardBatchStage(
        ReadOnlySpan<int> tokens,
        int startPos,
        ReadOnlySpan<float> inputXBatch,
        Span<float> outputXBatch,
        Span<float> logits,
        bool computeLogits)
    {
        int totalTokens = !tokens.IsEmpty ? tokens.Length : (inputXBatch.Length / _dim);
        if (totalTokens == 0) return;
        if (startPos < 0 || startPos + totalTokens > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Batch range [{startPos}, {startPos + totalTokens}) exceeds maximum sequence length {_maxSeqLen}.");

        if (totalTokens == 1)
        {
            ForwardStage(
                !tokens.IsEmpty ? tokens[0] : 0,
                startPos,
                inputXBatch,
                outputXBatch,
                logits,
                computeLogits);
            return;
        }

        int maxChunk = 32;
        EnsureBatchBuffers(maxChunk);

        int offset = 0;
        while (offset < totalTokens)
        {
            int chunkSize = Math.Min(maxChunk, totalTokens - offset);
            if (chunkSize > 8 && (chunkSize % 8) == 1)
            {
                chunkSize -= 1;
            }
            bool isLastChunk = (offset + chunkSize == totalTokens);
            int chunkStartPos = startPos + offset;

            ForwardBatchChunkCore(
                !tokens.IsEmpty ? tokens.Slice(offset, chunkSize) : ReadOnlySpan<int>.Empty,
                chunkStartPos,
                !inputXBatch.IsEmpty ? inputXBatch.Slice(offset * _dim, chunkSize * _dim) : ReadOnlySpan<float>.Empty,
                !outputXBatch.IsEmpty ? outputXBatch.Slice(offset * _dim, chunkSize * _dim) : Span<float>.Empty,
                logits,
                _vocabSize,
                computeLastLogits: isLastChunk && computeLogits,
                computeAllLogits: false);

            offset += chunkSize;
        }
    }

    private void ForwardBatchChunkCore(
        ReadOnlySpan<int> tokens,
        int chunkStartPos,
        ReadOnlySpan<float> inputXBatch,
        Span<float> outputXBatch,
        Span<float> logitsOut,
        int logitsStride,
        bool computeLastLogits,
        bool computeAllLogits)
    {
        int chunkSize = !tokens.IsEmpty ? tokens.Length : (inputXBatch.Length / _dim);
        if (chunkSize <= 0) return;

        if (chunkSize == 1)
        {
            Span<float> singleLogits = (computeAllLogits || computeLastLogits) && logitsOut.Length >= _vocabSize
                ? logitsOut.Slice(0, _vocabSize)
                : Span<float>.Empty;

            ForwardStage(
                !tokens.IsEmpty ? tokens[0] : 0,
                chunkStartPos,
                inputXBatch,
                outputXBatch,
                singleLogits,
                !singleLogits.IsEmpty);

            if (_activePerStepSnapshots != null && (uint)_activeSnapshotOffset < (uint)_activeSnapshotLimit)
            {
                SaveRecurrentState(_activePerStepSnapshots[_activeSnapshotOffset]);
            }
            return;
        }

        int qDim = _nHeads * _headDim;
        int kvDim = _headsKv * _headDim;
        uint* convConsts = stackalloc uint[1];
        uint* l2Consts = stackalloc uint[2];
        uint* dnConsts = stackalloc uint[4];
        uint* gsConsts = stackalloc uint[4];
        uint* qgConsts = stackalloc uint[2];
        uint* ropeConsts = stackalloc uint[7];
        uint* kvConsts = stackalloc uint[4];

        // 1. Issue overlapped PLE N-gram lookups before embedding extraction
        PleLookupTicket[]? pleTickets = null;
        int prevCount = _pleProcessor?.NgramPrevCount ?? 0;
        int pleLayerHistBytes = _pleProcessor != null ? checked((int)_pleProcessor.LayerHistoryBytes) : 0;
        int pleHistBase = checked((int)_ssmSnapshotBytes) + prevCount * sizeof(int);

        if (StartLayer == 0 && _pleProcessor != null && !tokens.IsEmpty)
        {
            ReadOnlySpan<int> initialPrev = _pleProcessor.PreviousTokens;
            if (_activePerStepSnapshots != null)
            {
                int prevBytes = prevCount * sizeof(int);
                for (int t = 0; t < chunkSize; t++)
                {
                    int snapIdx = _activeSnapshotOffset + t;
                    if ((uint)snapIdx < (uint)_activeSnapshotLimit)
                    {
                        PleLayerProcessor.ComputePrevWindowAfterSteps(
                            initialPrev,
                            tokens,
                            t + 1,
                            MemoryMarshal.Cast<byte, int>(_activePerStepSnapshots[snapIdx].AsSpan(checked((int)_ssmSnapshotBytes), prevBytes)));
                    }
                }
            }

            if (_pleTable != null)
            {
                Span<int> prevWindow = prevCount <= 32 ? stackalloc int[prevCount] : new int[prevCount];
                pleTickets = new PleLookupTicket[chunkSize];
                for (int t = 0; t < chunkSize; t++)
                {
                    if (t == 0)
                    {
                        pleTickets[t] = _pleTable.IssueToken(tokens[t], initialPrev);
                    }
                    else
                    {
                        PleLayerProcessor.ComputePrevWindowAfterSteps(initialPrev, tokens, t, prevWindow);
                        pleTickets[t] = _pleTable.IssueToken(tokens[t], prevWindow);
                    }
                }
            }
        }

        // 2. Host embedding extraction or activation copy
        if (StartLayer == 0)
        {
            fixed (int* pTokens = tokens)
            {
                for (int t = 0; t < chunkSize; t++)
                {
                    QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, pTokens[t], _pUploadEmbeddingBatch + t * _dim, _dim);
                }
            }
        }
        else
        {
            fixed (float* pInput = inputXBatch)
            {
                Buffer.MemoryCopy(pInput, _pUploadEmbeddingBatch, (ulong)(chunkSize * _dim * sizeof(float)), (ulong)(chunkSize * _dim * sizeof(float)));
            }
        }

        bool pleCollected = false;
        void EnsurePleTicketsCollected()
        {
            if (pleCollected || _pleProcessor == null) return;
            for (int t = 0; t < chunkSize; t++)
            {
                float* pleDst = _pleEmbBatch + (long)t * _pleEmbDim;
                if (pleTickets != null && pleTickets[t].IsValid && _pleTable != null)
                {
                    _pleTable.Collect(pleTickets[t], new Span<float>(pleDst, _pleEmbDim));
                    pleTickets[t] = default;
                }
                else
                {
                    new Span<float>(pleDst, _pleEmbDim).Clear();
                }
            }
            pleCollected = true;
        }

        void RunHostPleBatchForLayer(int modelLayer, float* rHostBase)
        {
            EnsurePleTicketsCollected();
            int pleSlot = _pleSlotMap![modelLayer];
            var layerHost = _weights.Layers[modelLayer];
            var pleWeights = new PleLayerWeights
            {
                PleKeyType = layerHost.PleKeyType,
                PleKeyWeight = layerHost.PleKeyWeight,
                PleValueType = layerHost.PleValueType,
                PleValueWeight = layerHost.PleValueWeight,
                PleNormKey = layerHost.PleNormKeyWeight,
                PleNormQuery = layerHost.PleNormQueryWeight,
                PleNormConv = layerHost.PleNormConvWeight,
                PleConv1dWeight = layerHost.PleConv1dWeight
            };
            int stride = _hasHc ? _hcDim : _dim;
            for (int t = 0; t < chunkSize; t++)
            {
                _pleProcessor!.ExecuteToken(pleSlot, rHostBase + (long)t * stride, _pleEmbBatch + (long)t * _pleEmbDim, pleWeights);
                int snapIdx = _activeSnapshotOffset + t;
                if (_activePerStepSnapshots != null && (uint)snapIdx < (uint)_activeSnapshotLimit)
                {
                    _pleProcessor.SaveLayerHistory(
                        pleSlot,
                        _activePerStepSnapshots[snapIdx].AsSpan(checked(pleHistBase + pleSlot * pleLayerHistBytes), pleLayerHistBytes));
                }
            }
        }

        try
        {
            bool layer0PleHandled = false;
            bool xWrittenInCmd = false;
            bool rWrittenInCmd = false;
            bool qsaIdsInSrv = false;

            if (StartLayer == 0 && LayerCount > 0 && _weights.Layers[0].HasPle && _pleProcessor != null && _pUploadHcRBatch != null)
            {
                ulong vecBytes = (ulong)_dim * sizeof(float);
                if (_hasHc)
                {
                    for (int t = 0; t < chunkSize; t++)
                    {
                        float* srcT = _pUploadEmbeddingBatch + (long)t * _dim;
                        float* dstT = _pUploadHcRBatch + (long)t * _hcDim;
                        for (int c = 0; c < _hcCount; c++)
                        {
                            Buffer.MemoryCopy(srcT, dstT + (long)c * _dim, vecBytes, vecBytes);
                        }
                    }
                }
                else
                {
                    Buffer.MemoryCopy(_pUploadEmbeddingBatch, _pUploadHcRBatch, (ulong)(chunkSize * _dim * sizeof(float)), (ulong)(chunkSize * _dim * sizeof(float)));
                }
                RunHostPleBatchForLayer(0, _pUploadHcRBatch);
                layer0PleHandled = true;
            }

            _ctx.BeginCommands();
            var cmd = _ctx.CommandList;

            if (layer0PleHandled)
            {
                if (_hasHc)
                {
                    cmd.ResourceBarrierTransition(_dHcRBatch!, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(_dHcRBatch!, 0, _uploadHcRBatch!, 0, (ulong)(chunkSize * _hcDim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dHcRBatch!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                    rWrittenInCmd = true;
                }
                else
                {
                    cmd.ResourceBarrierTransition(_dXBatch!, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(_dXBatch!, 0, _uploadHcRBatch!, 0, (ulong)(chunkSize * _dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dXBatch!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                    xWrittenInCmd = true;
                }
            }
            else
            {
                cmd.ResourceBarrierTransition(_dXBatch!, ResourceStates.Common, ResourceStates.CopyDest);
                cmd.CopyBufferRegion(_dXBatch!, 0, _uploadEmbeddingBatch!, 0, (ulong)(chunkSize * _dim * sizeof(float)));
                cmd.ResourceBarrierTransition(_dXBatch!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                xWrittenInCmd = true;

                if (_hasHc)
                {
                    DispatchHcBroadcastInit(cmd, chunkSize, _dXBatch!, _dHcRBatch!);
                    rWrittenInCmd = true;
                }
            }

            for (int l = 0; l < LayerCount; l++)
            {
                int modelLayer = StartLayer + l;
                var lw = _layerWeights[l];
                var lwHost = _weights.Layers[modelLayer];

                if (!(l == 0 && layer0PleHandled) && lwHost.HasPle && _pleProcessor != null && _readbackHcRBatch != null && _uploadHcRBatch != null)
                {
                    ID3D12Resource targetRes = _hasHc ? _dHcRBatch! : _dXBatch!;
                    bool targetIsUav = _hasHc ? rWrittenInCmd : xWrittenInCmd;
                    ulong hcBytes = (ulong)(chunkSize * (_hasHc ? _hcDim : _dim) * sizeof(float));

                    cmd.ResourceBarrierTransition(targetRes, targetIsUav ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_readbackHcRBatch, 0, targetRes, 0, hcBytes);
                    cmd.ResourceBarrierTransition(targetRes, ResourceStates.CopySource, ResourceStates.Common);
                    _ctx.EndCommandsAndExecute();
                    _ctx.Synchronize();

                    RunHostPleBatchForLayer(modelLayer, _pReadbackHcRBatch);
                    Buffer.MemoryCopy(_pReadbackHcRBatch, _pUploadHcRBatch, hcBytes, hcBytes);

                    _ctx.BeginCommands();
                    cmd = _ctx.CommandList;
                    qsaIdsInSrv = false;
                    cmd.ResourceBarrierTransition(targetRes, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(targetRes, 0, _uploadHcRBatch, 0, hcBytes);
                    cmd.ResourceBarrierTransition(targetRes, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                    if (_hasHc) { rWrittenInCmd = true; xWrittenInCmd = false; } else { xWrittenInCmd = true; rWrittenInCmd = false; }
                }

                // Attention / GDN Pre-Norm
                if (_hasHc && lw.HasHyperConnections)
                {
                    DispatchHcRead(
                        cmd,
                        chunkSize,
                        _dHcRBatch!,
                        _dHcXnBatch!,
                        _dHcLoBatch!,
                        _dHcUpBatch!,
                        _dHcInjectBatch!,
                        lw.HcAttnNormWeight,
                        lw.HcAttnDownType,
                        lw.HcAttnDownWeight!,
                        lw.HcAttnUpType,
                        lw.HcAttnUpWeight!,
                        lw.HcAttnInjectType,
                        lw.HcAttnInjectWeight,
                        _dNormXBatch!);
                }
                else if (lw.AttnNormWeight != null)
                {
                    DispatchRmsNormBatch(cmd, _dXBatch!, lw.AttnNormWeight, _dNormXBatch!, _dim, chunkSize, _weights.RmsNormEps);
                    cmd.ResourceBarrierUnorderedAccessView(_dNormXBatch!);
                }
                else
                {
                    cmd.ResourceBarrierTransition(_dXBatch!, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.ResourceBarrierTransition(_dNormXBatch!, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(_dNormXBatch!, 0, _dXBatch!, 0, (ulong)(chunkSize * _dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dNormXBatch!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                    cmd.ResourceBarrierTransition(_dXBatch!, ResourceStates.CopySource, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common);
                }

                if (lw.IsGdn)
                {
                    DispatchGemmBatch(cmd, lw.QkvType, _dGdnQkvBatch!, _dNormXBatch!, lw.QkvWeight!.GPUVirtualAddress, _dim, _gdnConvChannels, chunkSize);
                    DispatchGemmBatch(cmd, lw.AttnGateType, _dGdnZBatch!, _dNormXBatch!, lw.AttnGateWeight!.GPUVirtualAddress, _dim, _ssmInnerSize, chunkSize);
                    DispatchGemmBatch(cmd, lw.SsmAlphaType, _dGdnABatch!, _dNormXBatch!, lw.SsmAlphaWeight!.GPUVirtualAddress, _dim, _ssmHeads, chunkSize);
                    DispatchGemmBatch(cmd, lw.SsmBetaType, _dGdnBBatch!, _dNormXBatch!, lw.SsmBetaWeight!.GPUVirtualAddress, _dim, _ssmHeads, chunkSize);
                    cmd.ResourceBarrierUnorderedAccessView(_dGdnQkvBatch!);
                    cmd.ResourceBarrierUnorderedAccessView(_dGdnZBatch!);
                    cmd.ResourceBarrierUnorderedAccessView(_dGdnABatch!);
                    cmd.ResourceBarrierUnorderedAccessView(_dGdnBBatch!);

                    ulong kByteOffset = (ulong)(_ssmGroupCount * _ssmStateDim * sizeof(float));
                    ulong vByteOffset = (ulong)(2 * _ssmGroupCount * _ssmStateDim * sizeof(float));
                    ulong convSnapBytes = (ulong)_gdnConvChannels * 3UL * sizeof(float);
                    ulong ssmSnapBytes = (ulong)_ssmHeads * (ulong)_ssmStateDim * (ulong)_ssmStateDim * sizeof(float);

                    for (int t = 0; t < chunkSize; t++)
                    {
                        ulong qkvOffset = (ulong)(t * _gdnConvChannels * sizeof(float));
                        ulong convOutOffset = (ulong)(t * _gdnConvChannels * sizeof(float));
                        ulong aOffset = (ulong)(t * _ssmHeads * sizeof(float));
                        ulong bOffset = (ulong)(t * _ssmHeads * sizeof(float));
                        ulong yOffset = (ulong)(t * _ssmInnerSize * sizeof(float));
                        ulong zOffset = (ulong)(t * _ssmInnerSize * sizeof(float));

                        cmd.SetComputeRootSignature(_sigSsmConv1d);
                        cmd.SetPipelineState(_psoSsmConv1d);
                        convConsts[0] = (uint)_gdnConvChannels;
                        cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)convConsts, 0);
                        cmd.SetComputeRootUnorderedAccessView(1, _dGdnQkvBatch!.GPUVirtualAddress + qkvOffset);
                        cmd.SetComputeRootUnorderedAccessView(2, _dConvState[l].GPUVirtualAddress);
                        cmd.SetComputeRootShaderResourceView(3, lw.SsmConv1dWeight!.GPUVirtualAddress);
                        cmd.SetComputeRootUnorderedAccessView(4, _dGdnConvOutBatch!.GPUVirtualAddress + convOutOffset);
                        cmd.Dispatch(((uint)_gdnConvChannels + 255) / 256, 1, 1);
                        cmd.ResourceBarrierUnorderedAccessView(_dGdnConvOutBatch!);

                        cmd.SetComputeRootSignature(_sigL2NormQK);
                        cmd.SetPipelineState(_psoL2NormQK);
                        l2Consts[0] = (uint)_ssmGroupCount;
                        l2Consts[1] = (uint)_ssmStateDim;
                        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)l2Consts, 0);
                        cmd.SetComputeRootUnorderedAccessView(1, _dGdnConvOutBatch!.GPUVirtualAddress + convOutOffset);
                        cmd.SetComputeRootUnorderedAccessView(2, _dGdnConvOutBatch!.GPUVirtualAddress + convOutOffset + kByteOffset);
                        cmd.Dispatch((uint)_ssmGroupCount, 1, 1);
                        cmd.ResourceBarrierUnorderedAccessView(_dGdnConvOutBatch!);

                        cmd.SetComputeRootSignature(_sigDeltaNet);
                        cmd.SetPipelineState(_psoDeltaNet);
                        dnConsts[0] = (uint)_ssmHeads;
                        dnConsts[1] = (uint)_ssmStateDim;
                        dnConsts[2] = (uint)_ssmGroupCount;
                        dnConsts[3] = lw.SsmDtBias != null ? 1u : 0u;
                        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)dnConsts, 0);
                        cmd.SetComputeRootUnorderedAccessView(1, _dGdnConvOutBatch!.GPUVirtualAddress + convOutOffset);
                        cmd.SetComputeRootUnorderedAccessView(2, _dGdnConvOutBatch!.GPUVirtualAddress + convOutOffset + kByteOffset);
                        cmd.SetComputeRootUnorderedAccessView(3, _dGdnConvOutBatch!.GPUVirtualAddress + convOutOffset + vByteOffset);
                        cmd.SetComputeRootUnorderedAccessView(4, _dGdnABatch!.GPUVirtualAddress + aOffset);
                        cmd.SetComputeRootUnorderedAccessView(5, _dGdnBBatch!.GPUVirtualAddress + bOffset);
                        cmd.SetComputeRootShaderResourceView(6, lw.SsmDtBias?.GPUVirtualAddress ?? _ctx.DummyBuffer.GPUVirtualAddress);
                        cmd.SetComputeRootShaderResourceView(7, lw.SsmAWeight?.GPUVirtualAddress ?? _ctx.DummyBuffer.GPUVirtualAddress);
                        cmd.SetComputeRootUnorderedAccessView(8, _dSsmState[l].GPUVirtualAddress);
                        cmd.SetComputeRootUnorderedAccessView(9, _dGdnYBatch!.GPUVirtualAddress + yOffset);
                        cmd.Dispatch((uint)_ssmHeads, 1, 1);
                        cmd.ResourceBarrierUnorderedAccessView(_dGdnYBatch!);

                        if (_activePerStepSnapshots != null && _readbackStepSsmSnapshot != null && _ssmSnapshotBytes > 0)
                        {
                            long layerSnapOff = _ssmLayerSnapshotOffsets![l];
                            if (layerSnapOff >= 0 && _activeSnapshotOffset + t < _activeSnapshotLimit)
                            {
                                ulong dstBase = (ulong)t * (ulong)_ssmSnapshotBytes + (ulong)layerSnapOff;
                                cmd.ResourceBarrierTransition(_dConvState[l], ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                                cmd.ResourceBarrierTransition(_dSsmState[l], ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                                cmd.CopyBufferRegion(_readbackStepSsmSnapshot, dstBase, _dConvState[l], 0, convSnapBytes);
                                cmd.CopyBufferRegion(_readbackStepSsmSnapshot, dstBase + convSnapBytes, _dSsmState[l], 0, ssmSnapBytes);
                                cmd.ResourceBarrierTransition(_dConvState[l], ResourceStates.CopySource, ResourceStates.UnorderedAccess);
                                cmd.ResourceBarrierTransition(_dSsmState[l], ResourceStates.CopySource, ResourceStates.UnorderedAccess);
                            }
                        }

                        cmd.SetComputeRootSignature(_sigSsmGateSilu);
                        cmd.SetPipelineState(_psoSsmGateSilu);
                        gsConsts[0] = (uint)_ssmHeads;
                        gsConsts[1] = (uint)_ssmStateDim;
                        *(float*)(&gsConsts[2]) = _weights.RmsNormEps;
                        gsConsts[3] = (lw.SsmNormWeight != null ? 1u : 0u) | (_useSigmoidGdnGate ? 2u : 0u);
                        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)gsConsts, 0);
                        cmd.SetComputeRootUnorderedAccessView(1, _dGdnYBatch!.GPUVirtualAddress + yOffset);
                        cmd.SetComputeRootUnorderedAccessView(2, _dGdnZBatch!.GPUVirtualAddress + zOffset);
                        cmd.SetComputeRootShaderResourceView(3, lw.SsmNormWeight?.GPUVirtualAddress ?? _ctx.DummyBuffer.GPUVirtualAddress);
                        cmd.Dispatch((uint)_ssmHeads, 1, 1);
                        cmd.ResourceBarrierUnorderedAccessView(_dGdnYBatch!);
                    }

                    if (_hasHc && lw.HasHyperConnections)
                    {
                        DispatchGemmBatch(cmd, lw.SsmOutType, _dAttnProjOutBatch!, _dGdnYBatch!, lw.SsmOutWeight!.GPUVirtualAddress, _ssmInnerSize, _dim, chunkSize);
                        cmd.ResourceBarrierUnorderedAccessView(_dAttnProjOutBatch!);
                        DispatchHcWrite(cmd, chunkSize, _dHcRBatch!, _dAttnProjOutBatch!, _dHcInjectBatch!);
                        rWrittenInCmd = true;
                    }
                    else
                    {
                        DispatchGemmBatch(cmd, lw.SsmOutType, null, _dGdnYBatch!, lw.SsmOutWeight!.GPUVirtualAddress, _ssmInnerSize, _dim, chunkSize, residual: _dXBatch!);
                        cmd.ResourceBarrierUnorderedAccessView(_dXBatch!);
                        xWrittenInCmd = true;
                    }
                }
                else
                {
                    if (lw.HasQGate)
                    {
                        DispatchGemmBatch(cmd, lw.QType, _dQFullBatch!, _dNormXBatch!, lw.QWeight.GPUVirtualAddress, _dim, 2 * qDim, chunkSize);
                        cmd.ResourceBarrierUnorderedAccessView(_dQFullBatch!);

                        cmd.SetComputeRootSignature(_sigQGateSplit);
                        cmd.SetPipelineState(_psoQGateSplit);
                        qgConsts[0] = (uint)_nHeads;
                        qgConsts[1] = (uint)_headDim;
                        for (int t = 0; t < chunkSize; t++)
                        {
                            cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)qgConsts, 0);
                            cmd.SetComputeRootUnorderedAccessView(1, _dQFullBatch!.GPUVirtualAddress + (ulong)(t * 2 * qDim * sizeof(float)));
                            cmd.SetComputeRootUnorderedAccessView(2, _dQBatch!.GPUVirtualAddress + (ulong)(t * qDim * sizeof(float)));
                            cmd.SetComputeRootUnorderedAccessView(3, _dQGateBatch!.GPUVirtualAddress + (ulong)(t * qDim * sizeof(float)));
                            cmd.Dispatch(((uint)qDim + 255) / 256, 1, 1);
                        }
                        cmd.ResourceBarrierUnorderedAccessView(_dQBatch!);
                        cmd.ResourceBarrierUnorderedAccessView(_dQGateBatch!);
                    }
                    else
                    {
                        DispatchGemmBatch(cmd, lw.QType, _dQBatch!, _dNormXBatch!, lw.QWeight.GPUVirtualAddress, _dim, qDim, chunkSize);
                        cmd.ResourceBarrierUnorderedAccessView(_dQBatch!);
                    }

                    DispatchGemmBatch(cmd, lw.KType, _dKBatch!, _dNormXBatch!, lw.KWeight.GPUVirtualAddress, _dim, kvDim, chunkSize);
                    DispatchGemmBatch(cmd, lw.VType, _dVBatch!, _dNormXBatch!, lw.VWeight.GPUVirtualAddress, _dim, kvDim, chunkSize);
                    cmd.ResourceBarrierUnorderedAccessView(_dKBatch!);
                    cmd.ResourceBarrierUnorderedAccessView(_dVBatch!);

                    if (lw.AttnQNormWeight != null)
                    {
                        DispatchRmsNormHeads(cmd, _dQBatch!, lw.AttnQNormWeight, chunkSize * _nHeads, _headDim, _weights.RmsNormEps);
                        cmd.ResourceBarrierUnorderedAccessView(_dQBatch!);
                    }
                    if (lw.AttnKNormWeight != null)
                    {
                        DispatchRmsNormHeads(cmd, _dKBatch!, lw.AttnKNormWeight, chunkSize * _headsKv, _headDim, _weights.RmsNormEps);
                        cmd.ResourceBarrierUnorderedAccessView(_dKBatch!);
                    }

                    var qsa = lwHost.IsQsa && _qsaIndexers != null ? _qsaIndexers[modelLayer] : null;
                    QsaIndexerWeights qsaWeights = default;
                    if (qsa != null && _readbackNormXBatch != null)
                    {
                        cmd.ResourceBarrierTransition(_dNormXBatch!, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                        cmd.CopyBufferRegion(_readbackNormXBatch, 0, _dNormXBatch!, 0, (ulong)(chunkSize * _dim * sizeof(float)));
                        cmd.ResourceBarrierTransition(_dNormXBatch!, ResourceStates.CopySource, ResourceStates.Common);
                        _ctx.EndCommandsAndExecute();
                        _ctx.Synchronize();
                        xWrittenInCmd = false;
                        rWrittenInCmd = false;
                        qsaIdsInSrv = false;

                        _ctx.BeginCommands();
                        cmd = _ctx.CommandList;

                        qsaWeights = new QsaIndexerWeights
                        {
                            QProjType = lwHost.IndexerQProjType,
                            QProjWeight = lwHost.IndexerQProjWeight,
                            KProjType = lwHost.IndexerKProjType,
                            KProjWeight = lwHost.IndexerKProjWeight,
                            QNormWeight = lwHost.IndexerQNormWeight,
                            KNormWeight = lwHost.IndexerKNormWeight
                        };
                    }

                    for (int t = 0; t < chunkSize; t++)
                    {
                        int pos = chunkStartPos + t;
                        ulong qOffset = (ulong)(t * qDim * sizeof(float));
                        ulong kvOffset = (ulong)(t * kvDim * sizeof(float));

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
                        cmd.SetComputeRootUnorderedAccessView(1, _dQBatch!.GPUVirtualAddress + qOffset);
                        cmd.SetComputeRootUnorderedAccessView(2, _dKBatch!.GPUVirtualAddress + kvOffset);
                        uint totalPairs = (uint)((_nHeads + _headsKv) * (_ropeDim / 2));
                        cmd.Dispatch((totalPairs + 255) / 256, 1, 1);
                        cmd.ResourceBarrierUnorderedAccessView(_dKBatch!);

                        cmd.SetComputeRootSignature(_sigKvStore);
                        cmd.SetPipelineState(_psoKvStore);
                        kvConsts[0] = (uint)_headsKv;
                        kvConsts[1] = (uint)_headDim;
                        kvConsts[2] = (uint)_maxSeqLen;
                        kvConsts[3] = (uint)pos;
                        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)kvConsts, 0);
                        cmd.SetComputeRootUnorderedAccessView(1, _dKBatch!.GPUVirtualAddress + kvOffset);
                        cmd.SetComputeRootUnorderedAccessView(2, _dVBatch!.GPUVirtualAddress + kvOffset);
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
                        cmd.ResourceBarrierUnorderedAccessView(_dKeyCache[l]);
                        cmd.ResourceBarrierUnorderedAccessView(_dValCache[l]);

                        if (qsa != null && _pReadbackNormXBatch != null)
                        {
                            DispatchSparseOrFlashAttention(
                                cmd,
                                l,
                                pos,
                                _dQBatch!.GPUVirtualAddress + qOffset,
                                _dAttnOutBatch!.GPUVirtualAddress + qOffset,
                                qsa,
                                _pReadbackNormXBatch + (long)t * _dim,
                                in qsaWeights,
                                syncSelectedIds: qsaIdsInSrv);
                            qsaIdsInSrv = true;

                            int snapIdx = _activeSnapshotOffset + t;
                            if (_activePerStepSnapshots != null && _qsaSnapshotOffsets != null && (uint)snapIdx < (uint)_activeSnapshotLimit)
                            {
                                qsa.SaveState(_activePerStepSnapshots[snapIdx].AsSpan(_qsaSnapshotOffsets[modelLayer], checked((int)qsa.StateSnapshotBytes)));
                            }
                        }
                        else
                        {
                            DispatchFlashAttentionKernel(cmd, l, pos, _dQBatch!.GPUVirtualAddress + qOffset, _dAttnOutBatch!.GPUVirtualAddress + qOffset);
                        }
                        cmd.ResourceBarrierUnorderedAccessView(_dAttnOutBatch!);

                        if (lw.HasQGate)
                        {
                            cmd.SetComputeRootSignature(_sigAttnOutGate);
                            cmd.SetPipelineState(_psoAttnOutGate);
                            uint totalQ = (uint)qDim;
                            cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&totalQ), 0);
                            cmd.SetComputeRootUnorderedAccessView(1, _dAttnOutBatch!.GPUVirtualAddress + qOffset);
                            cmd.SetComputeRootUnorderedAccessView(2, _dQGateBatch!.GPUVirtualAddress + qOffset);
                            cmd.Dispatch(((uint)qDim + 255) / 256, 1, 1);
                            cmd.ResourceBarrierUnorderedAccessView(_dAttnOutBatch!);
                        }
                    }

                    if (_hasHc && lw.HasHyperConnections)
                    {
                        DispatchGemmBatch(cmd, lw.AttnOutType, _dAttnProjOutBatch!, _dAttnOutBatch!, lw.AttnOutWeight.GPUVirtualAddress, qDim, _dim, chunkSize);
                        cmd.ResourceBarrierUnorderedAccessView(_dAttnProjOutBatch!);
                        DispatchHcWrite(cmd, chunkSize, _dHcRBatch!, _dAttnProjOutBatch!, _dHcInjectBatch!);
                        rWrittenInCmd = true;
                    }
                    else
                    {
                        DispatchGemmBatch(cmd, lw.AttnOutType, null, _dAttnOutBatch!, lw.AttnOutWeight.GPUVirtualAddress, qDim, _dim, chunkSize, residual: _dXBatch!);
                        cmd.ResourceBarrierUnorderedAccessView(_dXBatch!);
                        xWrittenInCmd = true;
                    }
                }

                // FFN / MoE Pre-Norm
                if (_hasHc && lw.HasHyperConnections)
                {
                    DispatchHcRead(
                        cmd,
                        chunkSize,
                        _dHcRBatch!,
                        _dHcXnBatch!,
                        _dHcLoBatch!,
                        _dHcUpBatch!,
                        _dHcInjectBatch!,
                        lw.HcFfnNormWeight,
                        lw.HcFfnDownType,
                        lw.HcFfnDownWeight!,
                        lw.HcFfnUpType,
                        lw.HcFfnUpWeight!,
                        lw.HcFfnInjectType,
                        lw.HcFfnInjectWeight,
                        _dMlpNormBatch!);
                }
                else if (lw.FfnNormWeight != null)
                {
                    DispatchRmsNormBatch(cmd, _dXBatch!, lw.FfnNormWeight, _dMlpNormBatch!, _dim, chunkSize, _weights.RmsNormEps);
                    cmd.ResourceBarrierUnorderedAccessView(_dMlpNormBatch!);
                }
                else
                {
                    cmd.ResourceBarrierTransition(_dXBatch!, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.ResourceBarrierTransition(_dMlpNormBatch!, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.CopyBufferRegion(_dMlpNormBatch!, 0, _dXBatch!, 0, (ulong)(chunkSize * _dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dMlpNormBatch!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                    cmd.ResourceBarrierTransition(_dXBatch!, ResourceStates.CopySource, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common);
                }

                if (!lw.IsMoe)
                {
                    DispatchGemmBatch(cmd, lw.FfnGateType, _dMlpGateBatch!, _dMlpNormBatch!, lw.FfnGateWeight!.GPUVirtualAddress, _dim, _ffnDim, chunkSize);
                    DispatchGemmBatch(cmd, lw.FfnUpType, _dMlpUpBatch!, _dMlpNormBatch!, lw.FfnUpWeight!.GPUVirtualAddress, _dim, _ffnDim, chunkSize);
                    cmd.ResourceBarrierUnorderedAccessView(_dMlpGateBatch!);
                    cmd.ResourceBarrierUnorderedAccessView(_dMlpUpBatch!);

                    DispatchSwiGLU(cmd, _dMlpGateBatch!, _dMlpUpBatch!, _dMlpActBatch!, chunkSize * _ffnDim);
                    cmd.ResourceBarrierUnorderedAccessView(_dMlpActBatch!);

                    if (_hasHc && lw.HasHyperConnections)
                    {
                        DispatchGemmBatch(cmd, lw.FfnDownType, _dMlpOutBatch!, _dMlpActBatch!, lw.FfnDownWeight!.GPUVirtualAddress, _ffnDim, _dim, chunkSize);
                        cmd.ResourceBarrierUnorderedAccessView(_dMlpOutBatch!);
                        DispatchHcWrite(cmd, chunkSize, _dHcRBatch!, _dMlpOutBatch!, _dHcInjectBatch!);
                        rWrittenInCmd = true;
                    }
                    else
                    {
                        DispatchGemmBatch(cmd, lw.FfnDownType, null, _dMlpActBatch!, lw.FfnDownWeight!.GPUVirtualAddress, _ffnDim, _dim, chunkSize, residual: _dXBatch!);
                        cmd.ResourceBarrierUnorderedAccessView(_dXBatch!);
                        xWrittenInCmd = true;
                    }
                }
                else
                {
                    int expertFfnDim = _weights.ExpertFeedForwardLength;
                    int numExperts = _weights.ExpertCount;
                    int topK = _weights.ExpertUsedCount;
                    bool hasShexp = lw.FfnGateShexpWeight != null;
                    bool hasShexpGate = hasShexp && lwHost.FfnGateInpShexpWeight != null;

                    if (_tieredMoe)
                    {
                        ExecuteHostedMoeBatchChunk(lw, modelLayer, expertFfnDim, numExperts, topK, chunkSize, hasShexp, hasShexpGate);
                        cmd = _ctx.CommandList;
                        xWrittenInCmd = false;
                        rWrittenInCmd = false;
                        qsaIdsInSrv = false;

                        if (_hasHc && lw.HasHyperConnections)
                        {
                            DispatchHcWrite(cmd, chunkSize, _dHcRBatch!, _dMlpOutBatch!, _dHcInjectBatch!);
                            rWrittenInCmd = true;
                        }
                        else
                        {
                            DispatchVecAdd(cmd, _dMlpOutBatch!, _dXBatch!, chunkSize * _dim);
                            cmd.ResourceBarrierUnorderedAccessView(_dXBatch!);
                            xWrittenInCmd = true;
                        }
                    }
                    else
                    {
                        DispatchGemmBatch(cmd, GgufType.F32, _dRouterLogitsBatch!, _dMlpNormBatch!, lw.FfnGateInpWeight!.GPUVirtualAddress, _dim, numExperts, chunkSize, lw.FfnGateInpBias);
                        cmd.ResourceBarrierUnorderedAccessView(_dRouterLogitsBatch!);

                        _ctx.DispatchMoeRouterSoftmaxTopK(cmd, _dRouterLogitsBatch!, _dTopKIndicesBatch!, _dTopKWeightsBatch!, numExperts, topK, _weights.NormTopK, chunkSize);
                        cmd.ResourceBarrierUnorderedAccessView(_dTopKIndicesBatch!);
                        cmd.ResourceBarrierUnorderedAccessView(_dTopKWeightsBatch!);

                        ulong gateSliceBytes = GetHybridAlignedBytes(lw.FfnGateExpsType, expertFfnDim, _dim);
                        ulong upSliceBytes = GetHybridAlignedBytes(lw.FfnUpExpsType, expertFfnDim, _dim);
                        ulong downSliceBytes = GetHybridAlignedBytes(lw.FfnDownExpsType, _dim, expertFfnDim);

                        if (hasShexpGate && _dShexpGateScalar == null)
                            _dShexpGateScalar = _ctx.CreateDeviceBuffer(sizeof(float));

                        ulong vecBytes = (ulong)_dim * sizeof(float);
                        cmd.ResourceBarrierTransition(_dMlpOutBatch!, ResourceStates.Common, ResourceStates.CopyDest);
                        for (int t = 0; t < chunkSize; t++)
                        {
                            ulong normOffset = (ulong)t * vecBytes;

                            cmd.ResourceBarrierTransition(_dMlpNorm, t == 0 ? ResourceStates.Common : ResourceStates.UnorderedAccess, ResourceStates.CopyDest);
                            cmd.CopyBufferRegion(_dMlpNorm, 0, _dMlpNormBatch!, normOffset, vecBytes);
                            cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);

                            for (int k = 0; k < topK; k++)
                            {
                                int tokenKIndex = t * topK + k;
                                _ctx.DispatchExpertGemv(cmd, lw.FfnGateExpsType, _dExpertGate!, _dMlpNorm, lw.FfnGateExpsWeight!, _dTopKIndicesBatch!, tokenKIndex, gateSliceBytes, _dim, expertFfnDim);
                                _ctx.DispatchExpertGemv(cmd, lw.FfnUpExpsType, _dExpertUp!, _dMlpNorm, lw.FfnUpExpsWeight!, _dTopKIndicesBatch!, tokenKIndex, upSliceBytes, _dim, expertFfnDim);
                                cmd.ResourceBarrierUnorderedAccessView(null!);

                                DispatchSwiGLU(cmd, _dExpertGate!, _dExpertUp!, _dExpertAct!, expertFfnDim);
                                cmd.ResourceBarrierUnorderedAccessView(null!);

                                _ctx.DispatchExpertGemv(cmd, lw.FfnDownExpsType, _dExpertDownOut!, _dExpertAct!, lw.FfnDownExpsWeight!, _dTopKIndicesBatch!, tokenKIndex, downSliceBytes, expertFfnDim, _dim);
                                cmd.ResourceBarrierUnorderedAccessView(null!);

                                _ctx.DispatchVecAddWeightedFromBuffer(cmd, _dFfnOut!, _dExpertDownOut!, _dTopKWeightsBatch!, tokenKIndex, _dim, accumulate: (uint)(k == 0 ? 0 : 1));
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
                                    var dShexpGateW = GetOrCreateShexpGateWeight(modelLayer, lwHost.FfnGateInpShexpWeight);
                                    _ctx.DispatchMoeSharedExpertGate(cmd, _dMlpNorm, dShexpGateW, _dShexpGateScalar!, _dim);
                                    cmd.ResourceBarrierUnorderedAccessView(_dShexpGateScalar!);
                                    _ctx.DispatchVecAddWeightedFromBuffer(cmd, _dFfnOut!, _dExpertDownOut!, _dShexpGateScalar!, 0, _dim, accumulate: 1);
                                }
                                else
                                {
                                    DispatchVecAdd(cmd, _dExpertDownOut!, _dFfnOut!, _dim);
                                }
                                cmd.ResourceBarrierUnorderedAccessView(null!);
                            }

                            cmd.ResourceBarrierTransition(_dFfnOut!, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                            cmd.CopyBufferRegion(_dMlpOutBatch!, normOffset, _dFfnOut!, 0, vecBytes);
                            cmd.ResourceBarrierTransition(_dFfnOut!, ResourceStates.CopySource, ResourceStates.UnorderedAccess);
                        }
                        cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.UnorderedAccess, ResourceStates.Common);
                        cmd.ResourceBarrierTransition(_dMlpOutBatch!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);

                        if (_hasHc && lw.HasHyperConnections)
                        {
                            DispatchHcWrite(cmd, chunkSize, _dHcRBatch!, _dMlpOutBatch!, _dHcInjectBatch!);
                            rWrittenInCmd = true;
                        }
                        else
                        {
                            DispatchVecAdd(cmd, _dMlpOutBatch!, _dXBatch!, chunkSize * _dim);
                            cmd.ResourceBarrierUnorderedAccessView(_dXBatch!);
                            xWrittenInCmd = true;
                        }
                    }
                }
            }

            if (StartLayer == 0 && _pleProcessor != null && !tokens.IsEmpty)
            {
                for (int t = 0; t < chunkSize; t++)
                {
                    _pleProcessor.PushToken(tokens[t]);
                }
            }

            if (IsLastStage)
            {
                if (_hasHc && _readbackHcRBatch != null)
                {
                    cmd.ResourceBarrierTransition(_dHcRBatch!, rWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_readbackHcRBatch, 0, _dHcRBatch!, 0, (ulong)(chunkSize * _hcDim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dHcRBatch!, ResourceStates.CopySource, rWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common);
                }

                if (_hasHc)
                {
                    ApplyOutputHcAndExtractHidden(cmd, chunkSize, _dXBatch!);
                    xWrittenInCmd = true;
                }

                if (_readbackHiddenBatch != null)
                {
                    cmd.ResourceBarrierTransition(_dXBatch!, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_readbackHiddenBatch, 0, _dXBatch!, 0, (ulong)(chunkSize * _dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dXBatch!, ResourceStates.CopySource, ResourceStates.UnorderedAccess);
                    xWrittenInCmd = true;
                }

                if (computeAllLogits && _dLogitsBatch != null && _readbackLogitsBatch != null)
                {
                    ID3D12Resource lmBatchIn = _dXBatch!;
                    if (_dOutNormWeight != null)
                    {
                        DispatchRmsNormBatch(cmd, _dXBatch!, _dOutNormWeight, _dNormXBatch!, _dim, chunkSize, _weights.RmsNormEps);
                        cmd.ResourceBarrierUnorderedAccessView(_dNormXBatch!);
                        lmBatchIn = _dNormXBatch!;
                    }
                    DispatchGemmBatch(cmd, NormalizeHybridGpuType(_weights.OutType, _dim), _dLogitsBatch, lmBatchIn, _dOutWeight!.GPUVirtualAddress, _dim, _vocabSize, chunkSize);
                    cmd.ResourceBarrierUnorderedAccessView(_dLogitsBatch);

                    ulong allLogitsBytes = (ulong)chunkSize * (ulong)_vocabSize * sizeof(float);
                    cmd.ResourceBarrierTransition(_dLogitsBatch, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_readbackLogitsBatch, 0, _dLogitsBatch, 0, allLogitsBytes);
                    cmd.ResourceBarrierTransition(_dLogitsBatch, ResourceStates.CopySource, ResourceStates.Common);
                }
                else if (computeLastLogits)
                {
                    ulong lastTokenOffset = (ulong)((chunkSize - 1) * _dim * sizeof(float));
                    cmd.ResourceBarrierTransition(_dX, ResourceStates.Common, ResourceStates.CopyDest);
                    cmd.ResourceBarrierTransition(_dXBatch!, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                    cmd.CopyBufferRegion(_dX, 0, _dXBatch!, lastTokenOffset, (ulong)(_dim * sizeof(float)));
                    cmd.ResourceBarrierTransition(_dXBatch!, ResourceStates.CopySource, ResourceStates.Common);
                    cmd.ResourceBarrierTransition(_dX, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);

                    ID3D12Resource lmHeadIn = _dX;
                    if (_dOutNormWeight != null)
                    {
                        DispatchRmsNorm(cmd, _dX, _dOutNormWeight, _dOutNorm, _dim, _weights.RmsNormEps);
                        cmd.ResourceBarrierUnorderedAccessView(_dOutNorm);
                        lmHeadIn = _dOutNorm;
                    }

                    DispatchGemv(cmd, NormalizeHybridGpuType(_weights.OutType, _dim), _dLogits, lmHeadIn, _dOutWeight!.GPUVirtualAddress, _dim, _vocabSize);
                    cmd.ResourceBarrierUnorderedAccessView(_dLogits);

                    if (!logitsOut.IsEmpty)
                    {
                        cmd.ResourceBarrierTransition(_dLogits, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                        cmd.CopyBufferRegion(_readbackLogits, 0, _dLogits, 0, (ulong)(_vocabSize * sizeof(float)));
                        cmd.ResourceBarrierTransition(_dLogits, ResourceStates.CopySource, ResourceStates.Common);
                    }
                    else
                    {
                        cmd.ResourceBarrierTransition(_dLogits, ResourceStates.UnorderedAccess, ResourceStates.Common);
                    }
                    cmd.ResourceBarrierTransition(_dX, ResourceStates.UnorderedAccess, ResourceStates.Common);
                }
            }
            else if (!outputXBatch.IsEmpty && _readbackActivation != null)
            {
                cmd.ResourceBarrierTransition(_dXBatch!, xWrittenInCmd ? ResourceStates.UnorderedAccess : ResourceStates.Common, ResourceStates.CopySource);
                cmd.CopyBufferRegion(_readbackActivation, 0, _dXBatch!, 0, (ulong)(chunkSize * _dim * sizeof(float)));
                cmd.ResourceBarrierTransition(_dXBatch!, ResourceStates.CopySource, ResourceStates.UnorderedAccess);
            }

            _ctx.EndCommandsAndExecute();
            _ctx.Synchronize();

            if (IsLastStage)
            {
                RecordHiddenStatesAfterBatchChunk(chunkStartPos, chunkSize);

                if (_activePerStepSnapshots != null && _pReadbackStepSsmSnapshot != null && _ssmSnapshotBytes > 0)
                {
                    int ssmLen = checked((int)_ssmSnapshotBytes);
                    for (int t = 0; t < chunkSize; t++)
                    {
                        int snapIdx = _activeSnapshotOffset + t;
                        if ((uint)snapIdx < (uint)_activeSnapshotLimit)
                        {
                            new ReadOnlySpan<byte>(_pReadbackStepSsmSnapshot + (long)t * ssmLen, ssmLen).CopyTo(_activePerStepSnapshots[snapIdx].AsSpan(0, ssmLen));
                        }
                    }
                }

                if (computeAllLogits && _pReadbackLogitsBatch != null)
                {
                    for (int t = 0; t < chunkSize; t++)
                    {
                        new ReadOnlySpan<float>(_pReadbackLogitsBatch + (long)t * _vocabSize, _vocabSize).CopyTo(logitsOut.Slice(t * logitsStride, _vocabSize));
                    }
                }
                else if (computeLastLogits && !logitsOut.IsEmpty)
                {
                    fixed (float* pDst = logitsOut)
                    {
                        Buffer.MemoryCopy(_pReadbackLogits, pDst, (ulong)(_vocabSize * sizeof(float)), (ulong)(_vocabSize * sizeof(float)));
                    }
                }
            }
            else if (!outputXBatch.IsEmpty && _pReadbackActivation != null)
            {
                fixed (float* pOutput = outputXBatch)
                {
                    Buffer.MemoryCopy(
                        _pReadbackActivation,
                        pOutput,
                        (ulong)(chunkSize * _dim * sizeof(float)),
                        (ulong)(chunkSize * _dim * sizeof(float)));
                }
            }
        }
        finally
        {
            if (pleTickets != null && _pleTable != null)
            {
                for (int t = 0; t < pleTickets.Length; t++)
                {
                    if (pleTickets[t].IsValid)
                    {
                        _pleTable.Collect(pleTickets[t], new Span<float>(_pleEmbBatch + (long)t * _pleEmbDim, _pleEmbDim));
                    }
                }
            }
        }
    }

}
#endif
