namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

public sealed unsafe partial class Qwen35VulkanModel
{
    private void CopyCapturedSlotToHost(int stepIndex, Span<byte> destination)
    {
        long offset = 0;
        if (_verifyConvSlots != null && _verifyRecSlots != null)
        {
            fixed (byte* p = destination)
            {
                for (int l = 0; l < _batchMeta.Count; l++)
                {
                    if (!_batchMeta[l].IsGdn) continue;
                    var conv = _verifyConvSlots[stepIndex][l]!;
                    var rec = _verifyRecSlots[stepIndex][l]!;
                    conv.DownloadTo(p + offset, (long)conv.Size);
                    offset += (long)conv.Size;
                    rec.DownloadTo(p + offset, (long)rec.Size);
                    offset += (long)rec.Size;
                }
            }
        }
        if (_pleProcessor != null)
        {
            int prevBytes = _pleProcessor.PreviousTokens.Length * sizeof(int);
            _verifyPlePrevTokenSlots![stepIndex].AsSpan(0, prevBytes).CopyTo(destination.Slice((int)offset, prevBytes));
            offset += prevBytes;
            if (_pleGpuLayers != null && _verifyPleHistSlots != null)
            {
                long histBytes = _pleProcessor.LayerHistoryBytes;
                fixed (byte* p = destination)
                {
                    for (int slot = 0; slot < _pleGpuLayers.Length; slot++)
                    {
                        _verifyPleHistSlots[stepIndex][slot].DownloadTo(p + offset + slot * histBytes, histBytes);
                    }
                }
                offset += _pleGpuLayers.Length * histBytes;
            }
        }
        if (_qsaIndexers != null && _verifyQsaSlots != null)
        {
            int qSlot = 0;
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                if (_qsaIndexers[i] is { } qsa)
                {
                    int qsaBytes = (int)qsa.StateSnapshotBytes;
                    _verifyQsaSlots[stepIndex][qSlot++].AsSpan(0, qsaBytes).CopyTo(destination.Slice((int)offset, qsaBytes));
                    offset += qsaBytes;
                }
            }
        }
    }

    private void EnsurePerStepVerifySlots()
    {
        if (_verifyConvSlots != null || _states.Count == 0) return;
        _verifyConvSlots = new VulkanCompute.GBuf?[MaxVerifySlots][];
        _verifyRecSlots = new VulkanCompute.GBuf?[MaxVerifySlots][];
        for (int s = 0; s < MaxVerifySlots; s++)
        {
            _verifyConvSlots[s] = new VulkanCompute.GBuf?[_batchMeta.Count];
            _verifyRecSlots[s] = new VulkanCompute.GBuf?[_batchMeta.Count];
            for (int l = 0; l < _batchMeta.Count; l++)
            {
                var m = _batchMeta[l];
                if (!m.IsGdn) continue;
                _verifyConvSlots[s][l] = _vk.AllocDeviceOnly((long)m.ConvState!.Size);
                _verifyRecSlots[s][l] = _vk.AllocDeviceOnly((long)m.RecState!.Size);
            }
        }
    }

    public void RestoreVerificationSnapshot(int stepIndex)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (StateSnapshotBytes == 0) return;
        if ((uint)stepIndex >= (uint)_verifyCapturedSteps)
            throw new ArgumentOutOfRangeException(nameof(stepIndex), stepIndex, $"No captured verification snapshot for step {stepIndex} (captured={_verifyCapturedSteps}).");

        bool hasDeviceCopies = _states.Count > 0 || _pleGpuLayers != null;
        if (hasDeviceCopies)
        {
            _vk.Begin();
            if (_lastVerifyUsedTreeWy && _verifyConvPacked != null && _kTreeWyCommit != null)
            {
                RecordTreeWyCommit(stepIndex + 1);
            }
            else
            {
                for (int l = 0; l < _batchMeta.Count; l++)
                {
                    var m = _batchMeta[l];
                    if (!m.IsGdn) continue;
                    if (_lastVerifyUsedPacked && _verifyConvPacked != null && _verifyRecPacked != null)
                    {
                        _vk.CopyBuffer(_verifyConvPacked[l]!, m.ConvState!, (ulong)stepIndex * m.ConvState!.Size, 0, m.ConvState!.Size);
                        if (_verifyRecSnapIsF16 && _kRecRestoreF16 != null && m.BRecRestoreF16Set != IntPtr.Zero)
                        {
                            uint nV = (uint)_w.SsmTimeStepRank;
                            _vk.Dispatch(_kRecRestoreF16, m.BRecRestoreF16Set, new uint[] { nV, (uint)stepIndex }, (nV * 64u * 128u + 255u) / 256u);
                        }
                        else
                        {
                            _vk.CopyBuffer(_verifyRecPacked[l]!, m.RecState!, (ulong)stepIndex * m.RecState!.Size, 0, m.RecState!.Size);
                        }
                    }
                    else
                    {
                        _vk.CopyBuffer(_verifyConvSlots![stepIndex][l]!, m.ConvState!);
                        _vk.CopyBuffer(_verifyRecSlots![stepIndex][l]!, m.RecState!);
                    }
                }
            }
            if (_pleGpuLayers != null && _verifyPleHistSlots != null)
            {
                for (int slot = 0; slot < _pleGpuLayers.Length; slot++)
                {
                    _vk.CopyBuffer(_verifyPleHistSlots[stepIndex][slot], _pleGpuLayers[slot].Hist);
                }
            }
            _vk.SubmitAndWait();
        }
        if (_pleProcessor != null && _verifyPlePrevTokenSlots != null)
        {
            _pleProcessor.RestorePreviousTokens(_verifyPlePrevTokenSlots[stepIndex]);
        }
        if (_qsaIndexers != null && _verifyQsaSlots != null)
        {
            int qSlot = 0;
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                if (_qsaIndexers[i] is { } qsa)
                {
                    qsa.RestoreState(_verifyQsaSlots[stepIndex][qSlot++]);
                }
            }
        }
        _activePleTicket = default;
        _pleEmbReadyForToken = false;
        _pendingQsaDecodeSlots.Clear();
        _pendingBatchQsaSlots.Clear();
        _pendingTreeWyCommitSteps = 0;
        _lastVerifyUsedTreeWy = false;
    }

    internal void RecordTreeWyCommit(int commitSteps)
    {
        if (commitSteps <= 0 || _verifyConvPacked == null || _kTreeWyCommit == null) return;
        uint nK = (uint)_w.SsmGroupCount;
        uint nV = (uint)_w.SsmTimeStepRank;
        int srcSlot = commitSteps - 1;
        for (int l = 0; l < _batchMeta.Count; l++)
        {
            var m = _batchMeta[l];
            if (!m.IsGdn || _verifyConvPacked[l] == null || m.BTreeWyCommitSet == IntPtr.Zero) continue;
            _vk.CopyBuffer(_verifyConvPacked[l]!, m.ConvState!, (ulong)srcSlot * m.ConvState!.Size, 0, m.ConvState!.Size);
            _vk.Dispatch(_kTreeWyCommit, m.BTreeWyCommitSet, new uint[] { nK, nV, (uint)commitSteps }, nV, 4u);
        }
    }

    internal void FlushPendingTreeWyCommit()
    {
        if (_pendingTreeWyCommitSteps <= 0) return;
        _vk.Begin();
        RecordTreeWyCommit(_pendingTreeWyCommitSteps);
        _vk.SubmitAndWait();
        _pendingTreeWyCommitSteps = 0;
        _lastVerifyUsedTreeWy = false;
    }

    public void SaveRecurrentState(Span<byte> destination)
    {
        FlushPendingTreeWyCommit();
        long required = StateSnapshotBytes;
        if (destination.Length < required)
            throw new ArgumentException($"Destination span length {destination.Length} < required {required} bytes.", nameof(destination));
        if (required == 0) return;

        long offset = 0;
        fixed (byte* p = destination)
        {
            foreach (var (conv, rec) in _states)
            {
                conv.DownloadTo(p + offset, (long)conv.Size);
                offset += (long)conv.Size;
                rec.DownloadTo(p + offset, (long)rec.Size);
                offset += (long)rec.Size;
            }
        }
        if (_pleProcessor != null)
        {
            int pleBytes = (int)_pleProcessor.StateSnapshotBytes;
            if (_pleGpuLayers != null)
            {
                int prevBytes = _pleProcessor.PreviousTokens.Length * sizeof(int);
                _pleProcessor.SavePreviousTokens(destination.Slice((int)offset, prevBytes));
                long histBytes = _pleProcessor.LayerHistoryBytes;
                fixed (byte* p = destination)
                {
                    for (int slot = 0; slot < _pleGpuLayers.Length; slot++)
                    {
                        _pleGpuLayers[slot].Hist.DownloadTo(p + offset + prevBytes + slot * histBytes, histBytes);
                    }
                }
            }
            else
            {
                _pleProcessor.SaveState(destination.Slice((int)offset, pleBytes));
            }
            offset += pleBytes;
        }
        if (_qsaIndexers != null)
        {
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                if (_qsaIndexers[i] is { } qsa)
                {
                    int qsaBytes = (int)qsa.StateSnapshotBytes;
                    qsa.SaveState(destination.Slice((int)offset, qsaBytes));
                    offset += qsaBytes;
                }
            }
        }
    }

    public void RestoreRecurrentState(ReadOnlySpan<byte> snapshot)
    {
        _pendingTreeWyCommitSteps = 0;
        _lastVerifyUsedTreeWy = false;
        long required = StateSnapshotBytes;
        if (snapshot.Length < required)
            throw new ArgumentException($"Snapshot span length {snapshot.Length} < required {required} bytes.", nameof(snapshot));
        if (required == 0) return;

        long offset = 0;
        fixed (byte* p = snapshot)
        {
            foreach (var (conv, rec) in _states)
            {
                conv.UploadFrom(p + offset, (long)conv.Size);
                offset += (long)conv.Size;
                rec.UploadFrom(p + offset, (long)rec.Size);
                offset += (long)rec.Size;
            }
        }
        if (_pleProcessor != null)
        {
            int pleBytes = (int)_pleProcessor.StateSnapshotBytes;
            if (_pleGpuLayers != null)
            {
                int prevBytes = _pleProcessor.PreviousTokens.Length * sizeof(int);
                _pleProcessor.RestorePreviousTokens(snapshot.Slice((int)offset, prevBytes));
                long histBytes = _pleProcessor.LayerHistoryBytes;
                fixed (byte* p = snapshot)
                {
                    for (int slot = 0; slot < _pleGpuLayers.Length; slot++)
                    {
                        _pleGpuLayers[slot].Hist.UploadFrom(p + offset + prevBytes + slot * histBytes, histBytes);
                    }
                }
            }
            else
            {
                _pleProcessor.RestoreState(snapshot.Slice((int)offset, pleBytes));
            }
            offset += pleBytes;
        }
        if (_qsaIndexers != null)
        {
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                if (_qsaIndexers[i] is { } qsa)
                {
                    int qsaBytes = (int)qsa.StateSnapshotBytes;
                    qsa.RestoreState(snapshot.Slice((int)offset, qsaBytes));
                    offset += qsaBytes;
                }
            }
        }
        _activePleTicket = default;
        _pleEmbReadyForToken = false;
        _pendingQsaDecodeSlots.Clear();
        _pendingBatchQsaSlots.Clear();
    }

    public void VerifyBatch(
        ReadOnlySpan<int> tokens,
        int startPos,
        Span<int> predictedTokens,
        byte[][]? perStepSnapshots = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        if ((uint)startPos >= (uint)_maxSeq || tokens.Length > _maxSeq - startPos)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeq}).");
        if (predictedTokens.Length < tokens.Length)
            throw new ArgumentException($"predictedTokens length {predictedTokens.Length} < tokens length {tokens.Length}.", nameof(predictedTokens));

        bool canBatchVerify =
            tokens.Length > 1 &&
            tokens.Length <= MaxVerifySlots &&
            SupportsDeviceVerificationSnapshots &&
            !_historyEnabled &&
            (GgufTypes.IsTrellis(_w.EmbdType) || _kEmbedB[QIdx(_w.EmbdType)] != null) &&
            (!_w.HasTrellisWeights || _kTrlGemm != null);

        if (canBatchVerify)
        {
            EnsureVerifyState();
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

        if (SupportsDeviceSampling)
        {
            long snapBytesDev = perStepSnapshots != null ? StateSnapshotBytes : 0L;
            for (int t = 0; t < tokens.Length; t++)
            {
                ForwardDeviceOnly(tokens[t], startPos + t, computeLogits: true);
                predictedTokens[t] = SampleDeviceToken(SamplingOptions.Greedy, default, s_greedyFallbackSampler);
                if (perStepSnapshots != null && t < perStepSnapshots.Length && perStepSnapshots[t] != null && snapBytesDev > 0)
                {
                    SaveRecurrentState(perStepSnapshots[t]);
                }
            }
            return;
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
        if ((uint)startPos >= (uint)_maxSeq || tokens.Length > _maxSeq - startPos)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeq}).");
        if (vocabStride < _vocab)
            throw new ArgumentException($"vocabStride ({vocabStride}) must be >= VocabSize ({_vocab}).", nameof(vocabStride));
        if (flatLogits.Length < (tokens.Length - 1) * vocabStride + _vocab)
            throw new ArgumentException("flatLogits buffer is too small.", nameof(flatLogits));

        bool canBatchVerify =
            tokens.Length > 1 &&
            tokens.Length <= MaxVerifySlots &&
            SupportsDeviceVerificationSnapshots &&
            !_historyEnabled &&
            (GgufTypes.IsTrellis(_w.EmbdType) || _kEmbedB[QIdx(_w.EmbdType)] != null) &&
            (!_w.HasTrellisWeights || _kTrlGemm != null);

        if (canBatchVerify)
        {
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
