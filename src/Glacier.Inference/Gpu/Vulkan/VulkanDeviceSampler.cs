namespace Glacier.Inference.Gpu;

using System;
using System.Buffers;
using System.Collections.Generic;
using Glacier.Inference.Sampling;

/// <summary>
/// GPU-side logits sampling and batch argmax reduction helper for Vulkan compute runners.
/// Keeps full vocabulary logits in device memory and transfers only 8 bytes (greedy) or a compact
/// thresholded shortlist (non-greedy Temp/TopK/TopP) to host memory.
/// </summary>
internal sealed unsafe class VulkanDeviceSampler : IDisposable
{
    private const int MaxParts = 256;
    private const int MaxSlots = 8;
    private const int MaxRecent = 4096;
    private const int MaxCand = 4096;

    private readonly VulkanCompute _vk;
    private readonly VulkanCompute.Kernel _kRep, _kP1, _kP2, _kShortlist;
    private readonly VulkanCompute.GBuf _partBuf, _resultBuf, _recentBuf, _hdrBuf, _candIdsBuf, _candValsBuf;
    private readonly IntPtr _p2Set;
    private readonly int[] _uniqueBuf = new int[MaxRecent];
    private readonly Dictionary<int, (IntPtr RepSet, IntPtr P1Set, IntPtr ShortlistSet)> _sets = new();
    private bool _disposed;

    public VulkanDeviceSampler(VulkanCompute vk)
    {
        _vk = vk ?? throw new ArgumentNullException(nameof(vk));
        _kRep = _vk.LoadEmbedded("sample_rep_penalty", 2, 12, writeBindingMask: 1u << 0);
        _kP1 = _vk.LoadEmbedded("sample_argmax_p1", 2, 8, writeBindingMask: 1u << 1);
        _kP2 = _vk.LoadEmbedded("sample_argmax_p2", 2, 8, writeBindingMask: 1u << 1);
        _kShortlist = _vk.LoadEmbedded("sample_shortlist", 5, 12, writeBindingMask: (1u << 2) | (1u << 3) | (1u << 4));

        _partBuf = _vk.AllocDeviceOnly(MaxParts * 8L);
        _resultBuf = _vk.Alloc(MaxSlots * 8L);
        _recentBuf = _vk.Alloc(MaxRecent * 4L);
        _hdrBuf = _vk.Alloc(16L);
        _candIdsBuf = _vk.Alloc(MaxCand * 4L);
        _candValsBuf = _vk.Alloc(MaxCand * 4L);

        _p2Set = _vk.MakeSet(_kP2, _partBuf, _resultBuf);
    }

    private (IntPtr RepSet, IntPtr P1Set, IntPtr ShortlistSet) GetSets(VulkanCompute.GBuf logitsBuf)
    {
        if (_sets.TryGetValue(logitsBuf.Id, out var existing))
            return existing;

        var created = (
            RepSet: _vk.MakeSet(_kRep, logitsBuf, _recentBuf),
            P1Set: _vk.MakeSet(_kP1, logitsBuf, _partBuf),
            ShortlistSet: _vk.MakeSet(_kShortlist, logitsBuf, _resultBuf, _hdrBuf, _candIdsBuf, _candValsBuf));
        _sets[logitsBuf.Id] = created;
        return created;
    }

    public int SampleToken(
        VulkanCompute.GBuf logitsBuf,
        int vocabSize,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Sampler fallbackSampler)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        PrepareSampleHostBuffers(vocabSize, options, recentTokens, out bool isGreedy);

        _vk.Begin();
        EnqueueSampleDispatches(logitsBuf, vocabSize, options, isGreedy);
        _vk.SubmitAndWait();

        return ReadSampleResult(logitsBuf, vocabSize, options, fallbackSampler, isGreedy);
    }

    public void PrepareSampleHostBuffers(
        int vocabSize,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        out bool isGreedy)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Sampler.ValidateOptions(options);
        if (vocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabSize));

        Sampler.PrepareRepetitionPenaltyWindow(
            options,
            recentTokens,
            vocabSize,
            out float effectivePenalty,
            _uniqueBuf,
            out int repCount);

        _pendingApplyRep = effectivePenalty != 1.0f && repCount > 0;
        _pendingRepCount = repCount;
        _pendingRepPenalty = effectivePenalty;
        if (_pendingApplyRep)
        {
            fixed (int* pUnique = _uniqueBuf)
            {
                _recentBuf.UploadFrom(pUnique, (long)repCount * sizeof(int));
            }
        }

        isGreedy = options.Temperature <= Sampler.GreedyTemperatureThreshold || options.TopK == 1;
        if (!isGreedy)
        {
            ulong zeroHdr = 0UL;
            _hdrBuf.UploadFrom(&zeroHdr, sizeof(ulong));
        }
    }

    private bool _pendingApplyRep;
    private int _pendingRepCount;
    private float _pendingRepPenalty;

    public void EnqueueSampleDispatches(
        VulkanCompute.GBuf logitsBuf,
        int vocabSize,
        SamplingOptions options,
        bool isGreedy)
    {
        var sets = GetSets(logitsBuf);
        uint groups = (uint)Math.Clamp((vocabSize + 255) / 256, 1, MaxParts);

        if (_pendingApplyRep)
        {
            _vk.Dispatch(
                _kRep,
                sets.RepSet,
                [(uint)_pendingRepCount, (uint)vocabSize, VulkanCompute.F(_pendingRepPenalty)],
                (uint)((_pendingRepCount + 63) / 64));
        }
        _vk.Dispatch(_kP1, sets.P1Set, [(uint)vocabSize, 0u], groups);
        _vk.Dispatch(_kP2, _p2Set, [groups, 0u], 1u);
        if (!isGreedy)
        {
            float margin = MathF.Max(options.Temperature, 1e-4f) * 23.0f;
            _vk.Dispatch(_kShortlist, sets.ShortlistSet, [(uint)vocabSize, (uint)MaxCand, VulkanCompute.F(margin)], groups);
        }
    }

    public int ReadSampleResult(
        VulkanCompute.GBuf logitsBuf,
        int vocabSize,
        SamplingOptions options,
        Sampler fallbackSampler,
        bool isGreedy)
    {
        if (isGreedy)
        {
            uint* res = stackalloc uint[2];
            _resultBuf.DownloadTo(res, 8L);
            return (int)res[0];
        }

        uint* hdr = stackalloc uint[2];
        _hdrBuf.DownloadTo(hdr, 8L);
        int candCount = (int)hdr[0];
        uint overflow = hdr[1];

        if (overflow == 0 && candCount > 0 && candCount <= MaxCand)
        {
            int[]? rentedIds = null;
            float[]? rentedVals = null;
            Span<int> candIds = candCount <= 256
                ? stackalloc int[candCount]
                : (rentedIds = ArrayPool<int>.Shared.Rent(candCount)).AsSpan(0, candCount);
            Span<float> candVals = candCount <= 256
                ? stackalloc float[candCount]
                : (rentedVals = ArrayPool<float>.Shared.Rent(candCount)).AsSpan(0, candCount);
            try
            {
                fixed (int* pIds = candIds) _candIdsBuf.DownloadTo(pIds, (long)candCount * sizeof(int));
                fixed (float* pVals = candVals) _candValsBuf.DownloadTo(pVals, (long)candCount * sizeof(float));
                return fallbackSampler.SampleFromShortlist(candIds, candVals, options);
            }
            finally
            {
                if (rentedIds != null) ArrayPool<int>.Shared.Return(rentedIds);
                if (rentedVals != null) ArrayPool<float>.Shared.Return(rentedVals);
            }
        }

        float[] fullLogits = ArrayPool<float>.Shared.Rent(vocabSize);
        try
        {
            fixed (float* pFull = fullLogits)
            {
                _vk.DownloadDeviceBuffer(logitsBuf, pFull, (long)vocabSize * sizeof(float));
            }
            return fallbackSampler.Sample(fullLogits.AsSpan(0, vocabSize), options, ReadOnlySpan<int>.Empty);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(fullLogits);
        }
    }

    public void ArgMaxBatch(VulkanCompute.GBuf batchLogits, int batchCount, int vocabSize, Span<int> predictedTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (batchCount <= 0) return;
        if (predictedTokens.Length < batchCount)
            throw new ArgumentException("predictedTokens span is smaller than batchCount.", nameof(predictedTokens));

        var sets = GetSets(batchLogits);
        uint groups = (uint)Math.Clamp((vocabSize + 255) / 256, 1, MaxParts);
        uint* res = stackalloc uint[MaxSlots * 2];

        for (int offset = 0; offset < batchCount; offset += MaxSlots)
        {
            int chunk = Math.Min(MaxSlots, batchCount - offset);
            _vk.Begin();
            for (int t = 0; t < chunk; t++)
            {
                _vk.Dispatch(_kP1, sets.P1Set, [(uint)vocabSize, (uint)((offset + t) * vocabSize)], groups);
                _vk.Dispatch(_kP2, _p2Set, [groups, (uint)t], 1u);
            }
            _vk.SubmitAndWait();
            _resultBuf.DownloadTo(res, (long)chunk * 8L);
            for (int t = 0; t < chunk; t++)
            {
                predictedTokens[offset + t] = (int)res[t * 2];
            }
        }
    }

    public void EnqueueGreedyArgMax(VulkanCompute.GBuf logitsBuf, int vocabSize)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (vocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabSize));
        var sets = GetSets(logitsBuf);
        uint groups = (uint)Math.Clamp((vocabSize + 255) / 256, 1, MaxParts);
        _vk.Dispatch(_kP1, sets.P1Set, [(uint)vocabSize, 0u], groups);
        _vk.Dispatch(_kP2, _p2Set, [groups, 0u], 1u);
    }

    public int ReadGreedyArgMaxResult()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        uint* res = stackalloc uint[2];
        _resultBuf.DownloadTo(res, 8L);
        return (int)res[0];
    }

    public void EnqueueArgMaxBatch(VulkanCompute.GBuf batchLogits, int batchCount, int vocabSize)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (batchCount <= 0) return;
        if (batchCount > MaxSlots)
            throw new ArgumentOutOfRangeException(nameof(batchCount), batchCount, $"Enqueued batch argmax supports at most {MaxSlots} tokens.");
        var sets = GetSets(batchLogits);
        uint groups = (uint)Math.Clamp((vocabSize + 255) / 256, 1, MaxParts);
        for (int t = 0; t < batchCount; t++)
        {
            _vk.Dispatch(_kP1, sets.P1Set, [(uint)vocabSize, (uint)(t * vocabSize)], groups);
            _vk.Dispatch(_kP2, _p2Set, [groups, (uint)t], 1u);
        }
    }

    public void ReadArgMaxBatchResult(int batchCount, Span<int> predictedTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (batchCount <= 0) return;
        if (batchCount > MaxSlots)
            throw new ArgumentOutOfRangeException(nameof(batchCount), batchCount, $"Enqueued batch argmax supports at most {MaxSlots} tokens.");
        if (predictedTokens.Length < batchCount)
            throw new ArgumentException("predictedTokens span is smaller than batchCount.", nameof(predictedTokens));
        uint* res = stackalloc uint[MaxSlots * 2];
        _resultBuf.DownloadTo(res, (long)batchCount * 8L);
        for (int t = 0; t < batchCount; t++)
        {
            predictedTokens[t] = (int)res[t * 2];
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _sets.Clear();
    }
}
