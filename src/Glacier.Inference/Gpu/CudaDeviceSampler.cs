namespace Glacier.Inference.Gpu;

using System;
using System.Buffers;
using System.Collections.Generic;
using Glacier.Inference.Sampling;

/// <summary>
/// GPU-side logits sampling and batch argmax reduction helper for CUDA runners (<see cref="Qwen35CudaModel"/>).
/// Transfers only 4 bytes (greedy) or a compact thresholded candidate shortlist (non-greedy) over PCIe.
/// </summary>
internal sealed unsafe class CudaDeviceSampler : IDisposable
{
    private const int MaxSlots = 8;
    private const int MaxRecent = 4096;
    private const int MaxCand = 4096;
    private const int MaxMaskWords = 16384; // Up to 524,288 vocab (64 KiB max; 4-8 KiB typical for 128K-256K)

    private readonly NativeGpuDriver _ctx;
    private readonly IntPtr _stream;
    private readonly IntPtr _fnRepPenalty, _fnArgmaxOffset, _fnShortlist, _fnGrammarBitmask;
    private readonly List<IntPtr> _allocs = new();
    private readonly int[] _uniqueBuf = new int[MaxRecent];
    private readonly IntPtr _dRecent, _dBestIds, _dBestVals, _dHdr, _dCandIds, _dCandVals, _dGrammarMask;
    private readonly IntPtr _hRecentPinned, _hBestIdsPinned, _hHdrPinned, _hGrammarMaskPinned;
    private bool _disposed;

    public CudaDeviceSampler(GpuContext ctx, IntPtr module, IntPtr stream)
        : this(NativeGpuDriver.WrapCuda(ctx), module, stream)
    {
    }

    public CudaDeviceSampler(NativeGpuDriver ctx, IntPtr module, IntPtr stream)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _stream = stream;

        _ctx.Check(_ctx.ModuleGetFunction(out _fnRepPenalty, module, "apply_repetition_penalty_sanitized_kernel"), "get(apply_repetition_penalty_sanitized_kernel)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnArgmaxOffset, module, "argmax_offset_kernel"), "get(argmax_offset_kernel)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnShortlist, module, "sample_shortlist_kernel"), "get(sample_shortlist_kernel)");
        if (_ctx.ModuleGetFunction(out _fnGrammarBitmask, module, "apply_grammar_bitmask_f32_kernel") != 0)
            _fnGrammarBitmask = IntPtr.Zero;

        _dRecent = Alloc(MaxRecent * sizeof(int));
        _dBestIds = Alloc(MaxSlots * sizeof(int));
        _dBestVals = Alloc(MaxSlots * sizeof(float));
        _dHdr = Alloc(2 * sizeof(uint));
        _dCandIds = Alloc(MaxCand * sizeof(int));
        _dCandVals = Alloc(MaxCand * sizeof(float));
        _dGrammarMask = Alloc(MaxMaskWords * sizeof(uint));

        if (_ctx.MemHostAlloc(out _hRecentPinned, (nuint)(MaxRecent * sizeof(int)), 0) != 0)
            _hRecentPinned = IntPtr.Zero;
        if (_ctx.MemHostAlloc(out _hBestIdsPinned, (nuint)(MaxSlots * sizeof(int)), 0) != 0)
            _hBestIdsPinned = IntPtr.Zero;
        if (_ctx.MemHostAlloc(out _hHdrPinned, (nuint)(2 * sizeof(uint)), 0) != 0)
            _hHdrPinned = IntPtr.Zero;
        if (_ctx.MemHostAlloc(out _hGrammarMaskPinned, (nuint)(MaxMaskWords * sizeof(uint)), 0) != 0)
            _hGrammarMaskPinned = IntPtr.Zero;
    }

    private IntPtr Alloc(long bytes)
    {
        IntPtr p = _ctx.AllocateDevice((nuint)bytes);
        _allocs.Add(p);
        return p;
    }

    public bool SupportsGrammarBitmask => _fnGrammarBitmask != IntPtr.Zero;

    public void ApplyGrammarBitmask(IntPtr dLogits, int vocabSize, ReadOnlySpan<uint> grammarBitmask, int baseOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (grammarBitmask.IsEmpty || vocabSize <= 0) return;
        if (_fnGrammarBitmask == IntPtr.Zero)
            throw new NotSupportedException("Loaded CUDA/HIP module does not export apply_grammar_bitmask_f32_kernel.");

        int wordsNeeded = (vocabSize + 31) >> 5;
        if (wordsNeeded > MaxMaskWords || grammarBitmask.Length < wordsNeeded)
            throw new ArgumentOutOfRangeException(nameof(grammarBitmask), $"Bitmask requires {wordsNeeded} uint32 words (max {MaxMaskWords}).");

        _ctx.MakeCurrent();
        nuint copyBytes = (nuint)(wordsNeeded * sizeof(uint));
        if (_hGrammarMaskPinned != IntPtr.Zero)
        {
            grammarBitmask.Slice(0, wordsNeeded).CopyTo(new Span<uint>((uint*)_hGrammarMaskPinned, wordsNeeded));
            _ctx.Check(_ctx.MemcpyHtoDAsync(_dGrammarMask, _hGrammarMaskPinned, copyBytes, _stream), "HtoD(grammar_mask)");
        }
        else
        {
            fixed (uint* pMask = grammarBitmask)
            {
                _ctx.Check(_ctx.MemcpyHtoDAsync(_dGrammarMask, (IntPtr)pMask, copyBytes, _stream), "HtoD(grammar_mask)");
            }
        }

        IntPtr* a = stackalloc IntPtr[4];
        IntPtr logitsP = dLogits, maskP = _dGrammarMask;
        int vs = vocabSize, baseOff = baseOffset;
        a[0] = (IntPtr)(&logitsP); a[1] = (IntPtr)(&maskP); a[2] = (IntPtr)(&vs); a[3] = (IntPtr)(&baseOff);
        uint grid = (uint)((vocabSize + 255) / 256);
        _ctx.Check(_ctx.LaunchKernel(_fnGrammarBitmask, grid, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "launch(grammar_bitmask)");
    }

    public int SampleToken(
        IntPtr dLogits,
        int vocabSize,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Sampler fallbackSampler)
        => SampleToken(dLogits, vocabSize, options, recentTokens, fallbackSampler, grammarBitmask: default);

    public int SampleToken(
        IntPtr dLogits,
        int vocabSize,
        SamplingOptions options,
        ReadOnlySpan<int> recentTokens,
        Sampler fallbackSampler,
        ReadOnlySpan<uint> grammarBitmask)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Sampler.ValidateOptions(options);
        if (vocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabSize));

        _ctx.MakeCurrent();

        Sampler.PrepareRepetitionPenaltyWindow(
            options,
            recentTokens,
            vocabSize,
            out float effectivePenalty,
            _uniqueBuf,
            out int repCount);

        IntPtr* a = stackalloc IntPtr[8];
        if (effectivePenalty != 1.0f && repCount > 0)
        {
            if (_hRecentPinned != IntPtr.Zero)
            {
                _uniqueBuf.AsSpan(0, repCount).CopyTo(new Span<int>((int*)_hRecentPinned, repCount));
                _ctx.Check(_ctx.MemcpyHtoDAsync(_dRecent, _hRecentPinned, (nuint)(repCount * sizeof(int)), _stream), "HtoD(rep_recent)");
            }
            else
            {
                fixed (int* pUnique = _uniqueBuf)
                {
                    _ctx.Check(_ctx.MemcpyHtoDAsync(_dRecent, (IntPtr)pUnique, (nuint)(repCount * sizeof(int)), _stream), "HtoD(rep_recent)");
                }
            }
            IntPtr logitsP = dLogits, recP = _dRecent;
            int cnt = repCount, vs = vocabSize;
            float pen = effectivePenalty;
            a[0] = (IntPtr)(&logitsP); a[1] = (IntPtr)(&recP); a[2] = (IntPtr)(&cnt); a[3] = (IntPtr)(&vs); a[4] = (IntPtr)(&pen);
            _ctx.Check(_ctx.LaunchKernel(_fnRepPenalty, (uint)((repCount + 63) / 64), 1, 1, 64, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "launch(rep_penalty)");
        }

        // Apply fused GPU grammar bitmask BEFORE argmax / top-k / top-p renormalization.
        // If the loaded cubin does not export apply_grammar_bitmask_f32_kernel, fall back to
        // host-masked sampling rather than silently sampling unmasked logits on GPU.
        if (!grammarBitmask.IsEmpty)
        {
            if (_fnGrammarBitmask != IntPtr.Zero)
            {
                ApplyGrammarBitmask(dLogits, vocabSize, grammarBitmask, baseOffset: 0);
            }
            else
            {
                float[] hostLogits = ArrayPool<float>.Shared.Rent(vocabSize);
                try
                {
                    _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(grammar_host_fallback)");
                    fixed (float* pHost = hostLogits)
                    {
                        _ctx.Check(_ctx.MemcpyDtoH((IntPtr)pHost, dLogits, (nuint)((long)vocabSize * sizeof(float))), "DtoH(grammar_host_fallback)");
                    }
                    return fallbackSampler.Sample(hostLogits.AsSpan(0, vocabSize), options, ReadOnlySpan<int>.Empty, grammarBitmask);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(hostLogits);
                }
            }
        }

        {
            IntPtr logitsP = dLogits, outId = _dBestIds, outVal = _dBestVals;
            int vs = vocabSize, baseOff = 0;
            a[0] = (IntPtr)(&logitsP); a[1] = (IntPtr)(&vs); a[2] = (IntPtr)(&baseOff); a[3] = (IntPtr)(&outId); a[4] = (IntPtr)(&outVal);
            _ctx.Check(_ctx.LaunchKernel(_fnArgmaxOffset, 1, 1, 1, 512, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "launch(argmax_offset)");
        }

        bool isGreedy = options.Temperature <= Sampler.GreedyTemperatureThreshold || options.TopK == 1;
        if (isGreedy)
        {
            if (_hBestIdsPinned != IntPtr.Zero)
            {
                _ctx.Check(_ctx.MemcpyDtoHAsync(_hBestIdsPinned, _dBestIds, sizeof(int), _stream), "DtoHAsync(best_tok)");
                _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(argmax)");
                return *(int*)_hBestIdsPinned;
            }
            int bestToken = 0;
            _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(argmax)");
            _ctx.Check(_ctx.MemcpyDtoH((IntPtr)(&bestToken), _dBestIds, sizeof(int)), "DtoH(best_tok)");
            return bestToken;
        }

        ulong zeroHdr = 0UL;
        if (_hHdrPinned != IntPtr.Zero)
        {
            *(ulong*)_hHdrPinned = 0UL;
            _ctx.Check(_ctx.MemcpyHtoDAsync(_dHdr, _hHdrPinned, 2 * sizeof(uint), _stream), "HtoD(shortlist_hdr_zero)");
        }
        else
        {
            _ctx.Check(_ctx.MemcpyHtoDAsync(_dHdr, (IntPtr)(&zeroHdr), 2 * sizeof(uint), _stream), "HtoD(shortlist_hdr_zero)");
        }
        {
            IntPtr logitsP = dLogits, maxP = _dBestVals, hdrP = _dHdr, idsP = _dCandIds, valsP = _dCandVals;
            int vs = vocabSize, maxC = MaxCand;
            float margin = MathF.Max(options.Temperature, 1e-4f) * 23.0f;
            a[0] = (IntPtr)(&logitsP); a[1] = (IntPtr)(&vs); a[2] = (IntPtr)(&maxP); a[3] = (IntPtr)(&margin);
            a[4] = (IntPtr)(&maxC); a[5] = (IntPtr)(&hdrP); a[6] = (IntPtr)(&idsP); a[7] = (IntPtr)(&valsP);
            uint grid = (uint)Math.Clamp((vocabSize + 255) / 256, 1, 256);
            _ctx.Check(_ctx.LaunchKernel(_fnShortlist, grid, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "launch(shortlist)");
        }

        int candCount;
        uint overflow;
        if (_hHdrPinned != IntPtr.Zero)
        {
            _ctx.Check(_ctx.MemcpyDtoHAsync(_hHdrPinned, _dHdr, 2 * sizeof(uint), _stream), "DtoHAsync(shortlist_hdr)");
            _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(shortlist)");
            uint* pHdr = (uint*)_hHdrPinned;
            candCount = (int)pHdr[0];
            overflow = pHdr[1];
        }
        else
        {
            uint* hdr = stackalloc uint[2];
            _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(shortlist)");
            _ctx.Check(_ctx.MemcpyDtoH((IntPtr)hdr, _dHdr, 2 * sizeof(uint)), "DtoH(shortlist_hdr)");
            candCount = (int)hdr[0];
            overflow = hdr[1];
        }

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
                fixed (int* pIds = candIds)
                    _ctx.Check(_ctx.MemcpyDtoH((IntPtr)pIds, _dCandIds, (nuint)(candCount * sizeof(int))), "DtoH(cand_ids)");
                fixed (float* pVals = candVals)
                    _ctx.Check(_ctx.MemcpyDtoH((IntPtr)pVals, _dCandVals, (nuint)(candCount * sizeof(float))), "DtoH(cand_vals)");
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
                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)pFull, dLogits, (nuint)((long)vocabSize * sizeof(float))), "DtoH(full_logits_fallback)");
            }
            return fallbackSampler.Sample(fullLogits.AsSpan(0, vocabSize), options, ReadOnlySpan<int>.Empty, grammarBitmask);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(fullLogits);
        }
    }

    public void EnqueueArgMax(IntPtr dLogits, int vocabSize)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (vocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabSize));
        IntPtr* a = stackalloc IntPtr[5];
        IntPtr logitsP = dLogits, outId = _dBestIds, outVal = _dBestVals;
        int vs = vocabSize, baseOff = 0;
        a[0] = (IntPtr)(&logitsP); a[1] = (IntPtr)(&vs); a[2] = (IntPtr)(&baseOff); a[3] = (IntPtr)(&outId); a[4] = (IntPtr)(&outVal);
        _ctx.Check(_ctx.LaunchKernel(_fnArgmaxOffset, 1, 1, 1, 512, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "launch(argmax_offset_fused)");
    }

    public int ReadArgMaxResult()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _ctx.MakeCurrent();
        if (_hBestIdsPinned != IntPtr.Zero)
        {
            _ctx.Check(_ctx.MemcpyDtoHAsync(_hBestIdsPinned, _dBestIds, sizeof(int), _stream), "DtoHAsync(best_tok_fused)");
            _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(argmax_fused)");
            return *(int*)_hBestIdsPinned;
        }
        int bestToken = 0;
        _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(argmax_fused)");
        _ctx.Check(_ctx.MemcpyDtoH((IntPtr)(&bestToken), _dBestIds, sizeof(int)), "DtoH(best_tok_fused)");
        return bestToken;
    }

    public void EnqueueArgMaxBatch(IntPtr dBatchLogits, int batchCount, int vocabSize)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (batchCount <= 0 || batchCount > MaxSlots)
            throw new ArgumentOutOfRangeException(nameof(batchCount), $"batchCount {batchCount} must be in [1, {MaxSlots}].");

        IntPtr* a = stackalloc IntPtr[5];
        for (int t = 0; t < batchCount; t++)
        {
            IntPtr logitsP = dBatchLogits;
            IntPtr outId = _dBestIds + t * sizeof(int);
            IntPtr outVal = _dBestVals + t * sizeof(float);
            int vs = vocabSize, baseOff = t * vocabSize;
            a[0] = (IntPtr)(&logitsP); a[1] = (IntPtr)(&vs); a[2] = (IntPtr)(&baseOff); a[3] = (IntPtr)(&outId); a[4] = (IntPtr)(&outVal);
            _ctx.Check(_ctx.LaunchKernel(_fnArgmaxOffset, 1, 1, 1, 512, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "launch(argmax_batch_fused)");
        }
    }

    public void ReadArgMaxBatchResult(int batchCount, Span<int> predictedTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (batchCount <= 0 || batchCount > MaxSlots)
            throw new ArgumentOutOfRangeException(nameof(batchCount), $"batchCount {batchCount} must be in [1, {MaxSlots}].");
        if (predictedTokens.Length < batchCount)
            throw new ArgumentException("predictedTokens span is smaller than batchCount.", nameof(predictedTokens));

        _ctx.MakeCurrent();
        if (_hBestIdsPinned != IntPtr.Zero)
        {
            _ctx.Check(_ctx.MemcpyDtoHAsync(_hBestIdsPinned, _dBestIds, (nuint)(batchCount * sizeof(int)), _stream), "DtoHAsync(argmax_batch_fused)");
            _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(argmax_batch_fused)");
            int* pinnedIds = (int*)_hBestIdsPinned;
            for (int t = 0; t < batchCount; t++)
                predictedTokens[t] = pinnedIds[t];
            return;
        }
        int* hostIds = stackalloc int[MaxSlots];
        _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(argmax_batch_fused)");
        _ctx.Check(_ctx.MemcpyDtoH((IntPtr)hostIds, _dBestIds, (nuint)(batchCount * sizeof(int))), "DtoH(argmax_batch_fused)");
        for (int t = 0; t < batchCount; t++)
        {
            predictedTokens[t] = hostIds[t];
        }
    }

    public void ArgMaxBatch(IntPtr dBatchLogits, int batchCount, int vocabSize, Span<int> predictedTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (batchCount <= 0) return;
        if (predictedTokens.Length < batchCount)
            throw new ArgumentException("predictedTokens span is smaller than batchCount.", nameof(predictedTokens));

        _ctx.MakeCurrent();
        IntPtr* a = stackalloc IntPtr[5];
        int* hostIds = stackalloc int[MaxSlots];

        for (int offset = 0; offset < batchCount; offset += MaxSlots)
        {
            int chunk = Math.Min(MaxSlots, batchCount - offset);
            for (int t = 0; t < chunk; t++)
            {
                IntPtr logitsP = dBatchLogits;
                IntPtr outId = _dBestIds + t * sizeof(int);
                IntPtr outVal = _dBestVals + t * sizeof(float);
                int vs = vocabSize, baseOff = (offset + t) * vocabSize;
                a[0] = (IntPtr)(&logitsP); a[1] = (IntPtr)(&vs); a[2] = (IntPtr)(&baseOff); a[3] = (IntPtr)(&outId); a[4] = (IntPtr)(&outVal);
                _ctx.Check(_ctx.LaunchKernel(_fnArgmaxOffset, 1, 1, 1, 512, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "launch(argmax_batch)");
            }
            _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(argmax_batch)");
            _ctx.Check(_ctx.MemcpyDtoH((IntPtr)hostIds, _dBestIds, (nuint)(chunk * sizeof(int))), "DtoH(argmax_batch)");
            for (int t = 0; t < chunk; t++)
            {
                predictedTokens[offset + t] = hostIds[t];
            }
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            _ctx.MakeCurrent();
            foreach (var p in _allocs)
            {
                if (p != IntPtr.Zero) _ctx.FreeDevice(p);
            }
            if (_hRecentPinned != IntPtr.Zero) _ctx.MemFreeHost(_hRecentPinned);
            if (_hBestIdsPinned != IntPtr.Zero) _ctx.MemFreeHost(_hBestIdsPinned);
            if (_hHdrPinned != IntPtr.Zero) _ctx.MemFreeHost(_hHdrPinned);
            if (_hGrammarMaskPinned != IntPtr.Zero) _ctx.MemFreeHost(_hGrammarMaskPinned);
        }
        catch
        {
            // Dispose best-effort
        }
        _allocs.Clear();
    }
}
