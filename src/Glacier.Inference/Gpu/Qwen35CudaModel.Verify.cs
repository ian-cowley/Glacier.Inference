namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

public sealed unsafe partial class Qwen35CudaModel
{
    public void SaveRecurrentState(Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        long required = StateSnapshotBytes;
        if (destination.Length < required)
            throw new ArgumentException($"Destination span length {destination.Length} < required {required} bytes.", nameof(destination));
        if (required == 0) return;

        _ctx.MakeCurrent();
        _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(save_state)");
        long offset = 0;
        fixed (byte* p = destination)
        {
            foreach (var L in _layers)
            {
                if (!L.IsGdn) continue;
                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)(p + offset), L.ConvState, L.ConvStateBytes), "DtoH(convState)");
                offset += (long)L.ConvStateBytes;
                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)(p + offset), L.RecState, L.RecStateBytes), "DtoH(recState)");
                offset += (long)L.RecStateBytes;
            }
        }
    }

    public void RestoreRecurrentState(ReadOnlySpan<byte> snapshot)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        long required = StateSnapshotBytes;
        if (snapshot.Length < required)
            throw new ArgumentException($"Snapshot span length {snapshot.Length} < required {required} bytes.", nameof(snapshot));
        if (required == 0) return;

        _ctx.MakeCurrent();
        _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(restore_state)");
        long offset = 0;
        fixed (byte* p = snapshot)
        {
            foreach (var L in _layers)
            {
                if (!L.IsGdn) continue;
                _ctx.Check(_ctx.MemcpyHtoD(L.ConvState, (IntPtr)(p + offset), L.ConvStateBytes), "HtoD(convState)");
                offset += (long)L.ConvStateBytes;
                _ctx.Check(_ctx.MemcpyHtoD(L.RecState, (IntPtr)(p + offset), L.RecStateBytes), "HtoD(recState)");
                offset += (long)L.RecStateBytes;
            }
        }
    }

    public void RestoreVerificationSnapshot(int stepIndex)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        long required = StateSnapshotBytes;
        if (required == 0) return;
        if ((uint)stepIndex >= (uint)_verifyCapturedSteps)
            throw new ArgumentOutOfRangeException(nameof(stepIndex), stepIndex, $"No captured verification snapshot for step {stepIndex} (captured={_verifyCapturedSteps}).");

        _ctx.MakeCurrent();
        if (_verifySnapshotsInVram)
        {
            for (int l = 0; l < _layers.Length; l++)
            {
                var L = _layers[l];
                if (!L.IsGdn) continue;
                _ctx.Check(_ctx.MemcpyDtoDAsync(L.ConvState, _verifyConvDeviceSlots![stepIndex][l], L.ConvStateBytes, _stream), "DtoD(restore_conv)");
                _ctx.Check(_ctx.MemcpyDtoDAsync(L.RecState, _verifyRecDeviceSlots![stepIndex][l], L.RecStateBytes, _stream), "DtoD(restore_rec)");
            }
        }
        else
        {
            IntPtr src = _verifyPinnedSlots![stepIndex];
            for (int l = 0; l < _layers.Length; l++)
            {
                var L = _layers[l];
                if (!L.IsGdn) continue;
                _ctx.Check(_ctx.MemcpyHtoDAsync(L.ConvState, src + (nint)_layerStateOffsets![l], L.ConvStateBytes, _stream), "HtoD(restore_conv)");
                _ctx.Check(_ctx.MemcpyHtoDAsync(L.RecState, src + (nint)(_layerStateOffsets![l] + (long)L.ConvStateBytes), L.RecStateBytes, _stream), "HtoD(restore_rec)");
            }
        }
    }

    public void VerifyBatch(
        ReadOnlySpan<int> tokens,
        int startPos,
        Span<int> predictedTokens,
        byte[][]? perStepSnapshots = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        if (startPos < 0 || startPos + tokens.Length > _maxSeq)
            throw new ArgumentOutOfRangeException(nameof(startPos), $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeq}).");
        if (predictedTokens.Length < tokens.Length)
            throw new ArgumentException($"predictedTokens length {predictedTokens.Length} < tokens length {tokens.Length}.", nameof(predictedTokens));

        if (tokens.Length == 1)
        {
            EnsureVerifyBuffers();
            if (SupportsDeviceSampling)
            {
                ForwardDeviceOnly(tokens[0], startPos, computeLogits: true);
                predictedTokens[0] = SampleDeviceToken(SamplingOptions.Greedy, default, s_greedyFallbackSampler);
            }
            else
            {
                Forward(tokens[0], startPos, _hostVerifyLogits.AsSpan(0, _vocab), computeLogits: true);
                predictedTokens[0] = ArgMax(_hostVerifyLogits.AsSpan(0, _vocab));
            }
            _verifyCapturedSteps = 1;
            if (perStepSnapshots != null && perStepSnapshots.Length > 0 && perStepSnapshots[0] != null && StateSnapshotBytes > 0)
            {
                SaveRecurrentState(perStepSnapshots[0]);
            }
            return;
        }

        if (tokens.Length <= MaxVerifySlots)
        {
            EnsureVerifyBuffers();
            int maxDevSlots = _verifySnapshotsInVram ? _verifyDeviceSlotCount : MaxVerifySlots;
            if (tokens.Length <= maxDevSlots)
            {
                if (SupportsDeviceSampling && perStepSnapshots == null && tokens.Length >= 2 && CanUseVerifyGraph(tokens.Length))
                {
                    _ctx.MakeCurrent();
                    int b = tokens.Length;
                    PrepareBatchEmbeddings(tokens);
                    fixed (float* pEmbAll = _hostEmbBatch)
                        _ctx.Check(_ctx.MemcpyHtoDAsync(_bX, (IntPtr)pEmbAll, (nuint)((long)b * _dim * 4), _stream), "HtoD(verify_emb)");
                    int posLocal = startPos;
                    _ctx.Check(_ctx.MemcpyHtoDAsync(_dPos, (IntPtr)(&posLocal), 4, _stream), "HtoD(verify_pos)");

                    IntPtr vGraph = EnsureVerifyGraph(b);
                    if (vGraph != IntPtr.Zero)
                    {
                        _ctx.Check(_ctx.GraphLaunch(vGraph, _stream), "cuGraphLaunch(verify)");
                        if (_mtpState != null)
                        {
                            if (_fnCopyRowsDpos == IntPtr.Zero)
                                RecordCudaHiddenHistoryBatch(startPos, b);
                            else
                                _mtpState.HistoryValid.AsSpan(startPos, b).Fill(true);
                        }
                        _verifyCapturedSteps = b;
                        _deviceSampler ??= new CudaDeviceSampler(_ctx, _module, _stream);
                        _deviceSampler.ReadArgMaxBatchResult(b, predictedTokens);
                        return;
                    }

                    EnqueueVerifyPass(b);
                    RecordCudaHiddenHistoryBatch(startPos, b);
                    _verifyCapturedSteps = b;
                    _deviceSampler ??= new CudaDeviceSampler(_ctx, _module, _stream);
                    _deviceSampler.ArgMaxBatch(_bVerifyLogits, b, _vocab, predictedTokens);
                    return;
                }
                if (SupportsDeviceSampling)
                {
                    ExecuteBatchCore(
                        tokens,
                        startPos,
                        Span<float>.Empty,
                        vocabStride: _vocab,
                        computeLastLogitOnly: false,
                        computeAllTokenLogits: false,
                        captureDeviceSnapshots: perStepSnapshots == null,
                        perStepSnapshots: perStepSnapshots,
                        downloadLogits: false,
                        verifyArgmaxOut: predictedTokens);
                    return;
                }

                Span<float> flat = _hostVerifyLogits.AsSpan(0, tokens.Length * _vocab);
                ExecuteBatchCore(
                    tokens,
                    startPos,
                    flat,
                    vocabStride: _vocab,
                    computeLastLogitOnly: false,
                    computeAllTokenLogits: true,
                    captureDeviceSnapshots: perStepSnapshots == null,
                    perStepSnapshots: perStepSnapshots);
                for (int t = 0; t < tokens.Length; t++)
                {
                    predictedTokens[t] = ArgMax(flat.Slice(t * _vocab, _vocab));
                }
                return;
            }
        }

        float[] row = new float[_vocab];
        long snapBytes = perStepSnapshots != null ? StateSnapshotBytes : 0L;
        for (int t = 0; t < tokens.Length; t++)
        {
            Forward(tokens[t], startPos + t, row, computeLogits: true);
            predictedTokens[t] = ArgMax(row);
            if (perStepSnapshots != null && t < perStepSnapshots.Length && perStepSnapshots[t] != null && snapBytes > 0)
            {
                SaveRecurrentState(perStepSnapshots[t]);
            }
        }
    }

    public void VerifyBatchLogits(
        ReadOnlySpan<int> tokens,
        int startPos,
        Span<float> flatLogits,
        int vocabStride,
        byte[][]? perStepSnapshots = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        if (startPos < 0 || startPos + tokens.Length > _maxSeq)
            throw new ArgumentOutOfRangeException(nameof(startPos), $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeq}).");
        if (vocabStride < _vocab)
            throw new ArgumentException($"vocabStride ({vocabStride}) must be >= VocabSize ({_vocab}).", nameof(vocabStride));
        if (flatLogits.Length < (tokens.Length - 1) * vocabStride + _vocab)
            throw new ArgumentException("flatLogits buffer is too small.", nameof(flatLogits));

        if (tokens.Length == 1)
        {
            Forward(tokens[0], startPos, flatLogits.Slice(0, _vocab), computeLogits: true);
            _verifyCapturedSteps = 1;
            if (perStepSnapshots != null && perStepSnapshots.Length > 0 && perStepSnapshots[0] != null && StateSnapshotBytes > 0)
            {
                SaveRecurrentState(perStepSnapshots[0]);
            }
            return;
        }

        if (tokens.Length <= MaxVerifySlots)
        {
            EnsureVerifyBuffers();
            int maxDevSlots = _verifySnapshotsInVram ? _verifyDeviceSlotCount : MaxVerifySlots;
            if (tokens.Length <= maxDevSlots)
            {
                if (perStepSnapshots == null && vocabStride == _vocab && CanUseVerifyGraph(tokens.Length))
                {
                    _ctx.MakeCurrent();
                    int b = tokens.Length;
                    PrepareBatchEmbeddings(tokens);
                    fixed (float* pEmbAll = _hostEmbBatch)
                        _ctx.Check(_ctx.MemcpyHtoDAsync(_bX, (IntPtr)pEmbAll, (nuint)((long)b * _dim * 4), _stream), "HtoD(verify_emb)");
                    int posLocal = startPos;
                    _ctx.Check(_ctx.MemcpyHtoDAsync(_dPos, (IntPtr)(&posLocal), 4, _stream), "HtoD(verify_pos)");

                    IntPtr vGraph = EnsureVerifyGraph(b);
                    if (vGraph != IntPtr.Zero)
                    {
                        _ctx.Check(_ctx.GraphLaunch(vGraph, _stream), "cuGraphLaunch(verify)");
                        if (_mtpState != null)
                        {
                            if (_fnCopyRowsDpos == IntPtr.Zero)
                                RecordCudaHiddenHistoryBatch(startPos, b);
                            else
                                _mtpState.HistoryValid.AsSpan(startPos, b).Fill(true);
                        }
                        _verifyCapturedSteps = b;
                        _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(verify_logits)");
                        fixed (float* pHost = _hostVerifyLogits)
                            _ctx.Check(_ctx.MemcpyDtoH((IntPtr)pHost, _bVerifyLogits, (nuint)((long)b * _vocab * 4)), "DtoH(verify_logits)");
                        _hostVerifyLogits.AsSpan(0, b * _vocab).CopyTo(flatLogits);
                        return;
                    }
                }

                ExecuteBatchCore(
                    tokens,
                    startPos,
                    flatLogits,
                    vocabStride: vocabStride,
                    computeLastLogitOnly: false,
                    computeAllTokenLogits: true,
                    captureDeviceSnapshots: perStepSnapshots == null,
                    perStepSnapshots: perStepSnapshots);
                return;
            }
        }

        long snapBytes = perStepSnapshots != null ? StateSnapshotBytes : 0L;
        for (int t = 0; t < tokens.Length; t++)
        {
            Forward(tokens[t], startPos + t, flatLogits.Slice(t * vocabStride, _vocab), computeLogits: true);
            if (perStepSnapshots != null && t < perStepSnapshots.Length && perStepSnapshots[t] != null && snapBytes > 0)
            {
                SaveRecurrentState(perStepSnapshots[t]);
            }
        }
    }

    private static int ArgMax(ReadOnlySpan<float> row)
    {
        int bestId = 0;
        float bestVal = row[0];
        for (int v = 1; v < row.Length; v++)
        {
            if (row[v] > bestVal)
            {
                bestVal = row[v];
                bestId = v;
            }
        }
        return bestId;
    }

}
