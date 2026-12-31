// <copyright file="MetalContext.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

/// <summary>
/// Pre-resolved zero-copy UMA buffer slice storing both the native <c>id&lt;MTLBuffer&gt;</c> handle,
/// byte offset, and shared CPU/GPU virtual address for zero-lookup command encoding.
/// </summary>
public readonly record struct MetalBufferSlice(IntPtr MtlBuffer, nuint Offset, IntPtr ContentsPtr, nuint ByteLength)
{
    public bool IsEmpty => MtlBuffer == IntPtr.Zero;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (IntPtr Buffer, nuint Offset, nuint Index) Bind(nuint index) => (MtlBuffer, Offset, index);

    public MetalBufferSlice SubSlice(nuint relativeOffset, nuint byteLength)
    {
        if (relativeOffset > ByteLength || byteLength > ByteLength - relativeOffset)
            throw new ArgumentOutOfRangeException(nameof(relativeOffset), $"SubSlice [{relativeOffset}, {relativeOffset + byteLength}) exceeds slice length {ByteLength}.");
        return new MetalBufferSlice(MtlBuffer, Offset + relativeOffset, (IntPtr)((nuint)ContentsPtr + relativeOffset), byteLength);
    }
}

/// <summary>
/// Standalone bare-metal Apple Silicon Metal 3/4 UMA compute context using zero-copy
/// <c>MTLResourceStorageModeShared</c> buffers and scoped single-command-buffer batch encoding.
/// </summary>
public sealed unsafe class MetalContext : IDisposable
{
    private static readonly IComparer<IntPtr> s_ptrComparer = Comparer<IntPtr>.Create(static (a, b) => ((ulong)a).CompareTo((ulong)b));

    private readonly object _sync = new();
    private readonly Dictionary<IntPtr, (IntPtr BufferHandle, nuint Length)> _allocations = [];
    private readonly List<IntPtr> _sortedBases = [];
    private readonly IntPtr _device;
    private readonly IntPtr _commandQueue;
    private readonly IntPtr _dummyBuffer;

    private IntPtr _activeCommandBuffer;
    private IntPtr _activeEncoder;
    private int _batchDispatchCount;
    private bool _disposed;

    public string DeviceName { get; }
    public string ArchString { get; }
    public ulong TotalVramBytes { get; }
    public ulong MaxBufferLength { get; }
    public int DeviceOrdinal { get; }
    public int MultiprocessorCount { get; }
    public int WarpSize => 32;
    public bool SupportsMetal4 { get; }
    public IntPtr Handle => _device;
    public IntPtr CommandQueueHandle => _commandQueue;
    public IntPtr DummyBufferHandle => _dummyBuffer;
    public MetalBufferSlice DummySlice => new(_dummyBuffer, 0, IntPtr.Zero, 16);

    /// <summary>
    /// True when <see cref="BeginBatch"/> is active and dispatches are being encoded into a single
    /// persistent <c>MTLCommandBuffer</c> and <c>MTLComputeCommandEncoder</c>.
    /// </summary>
    public bool IsBatchActive => _activeEncoder != IntPtr.Zero;

    /// <summary>
    /// Number of compute dispatches encoded into the currently active batch (or the most recently completed batch).
    /// </summary>
    public int ActiveBatchDispatchCount => _batchDispatchCount;

    public static bool IsSupported => MetalDriver.IsAvailable() && MetalDriver.GetDeviceCount() > 0;

    public MetalContext(int deviceOrdinal = 0)
    {
        if (!MetalDriver.IsAvailable())
            throw new PlatformNotSupportedException("Apple Metal runtime is not available on this host.");

        int count = MetalDriver.GetDeviceCount();
        if (count == 0)
            throw new PlatformNotSupportedException("No Apple Metal GPU device detected on this host.");

        DeviceOrdinal = Math.Clamp(deviceOrdinal, 0, count - 1);
        _device = MetalDriver.CreateDevice(DeviceOrdinal);
        try
        {
            _commandQueue = MetalDriver.CreateCommandQueue(_device);
            _dummyBuffer = MetalDriver.CreateSharedBuffer(_device, 16);
            DeviceName = MetalDriver.GetDeviceName(_device);
            (ArchString, MultiprocessorCount) = MetalDriver.ResolveFamilyInfo(DeviceName, _device);
            TotalVramBytes = MetalDriver.GetRecommendedMaxWorkingSetSize(_device);
            MaxBufferLength = MetalDriver.GetMaxBufferLength(_device);
            SupportsMetal4 = MetalDriver.SupportsFamily(_device, MetalGpuFamily.Metal4);
        }
        catch
        {
            if (_dummyBuffer != IntPtr.Zero) MetalDriver.ReleaseObject(_dummyBuffer);
            if (_commandQueue != IntPtr.Zero) MetalDriver.ReleaseObject(_commandQueue);
            MetalDriver.ReleaseObject(_device);
            throw;
        }
    }

    public (ulong FreeBytes, ulong TotalBytes) GetMemoryInfo()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ulong used = 0;
        lock (_sync)
        {
            foreach (var entry in _allocations.Values)
                used += entry.Length;
        }
        ulong free = TotalVramBytes > used ? TotalVramBytes - used : 0;
        return (free, TotalVramBytes);
    }

    /// <summary>
    /// Allocates a zero-copy <c>MTLResourceStorageModeShared</c> buffer and returns its pre-resolved <see cref="MetalBufferSlice"/>.
    /// </summary>
    public MetalBufferSlice AllocateSlice(nuint bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        nuint allocLen = bytes < 16 ? 16 : bytes;
        IntPtr mtlBuffer = MetalDriver.CreateSharedBuffer(_device, allocLen);
        IntPtr contents = MetalDriver.GetBufferContents(mtlBuffer);
        if (contents == IntPtr.Zero)
        {
            MetalDriver.ReleaseObject(mtlBuffer);
            throw new InvalidOperationException("Metal shared buffer returned null contents pointer.");
        }

        lock (_sync)
        {
            _allocations[contents] = (mtlBuffer, allocLen);
            int idx = _sortedBases.BinarySearch(contents, s_ptrComparer);
            if (idx < 0) idx = ~idx;
            _sortedBases.Insert(idx, contents);
        }
        return new MetalBufferSlice(mtlBuffer, 0, contents, allocLen);
    }

    /// <summary>
    /// Wraps an existing page-aligned host or mmap pointer directly as a zero-copy
    /// <c>MTLResourceStorageModeShared</c> <see cref="MetalBufferSlice"/> (<c>deallocator: nil</c>).
    /// The caller must guarantee the backing memory stays mapped/alive until <see cref="FreeDevice"/>
    /// or <see cref="Dispose"/> releases the Metal wrapper.
    /// </summary>
    public MetalBufferSlice CreateBufferNoCopy(IntPtr pageAlignedPtr, nuint byteLength)
    {
        if (TryCreateBufferNoCopy(pageAlignedPtr, byteLength, out MetalBufferSlice slice))
            return slice;
        nuint pageSize = MetalDriver.GetPageSize();
        throw new InvalidOperationException(
            $"Metal newBufferWithBytesNoCopy failed (ptr=0x{pageAlignedPtr:X}, length={byteLength}, pageSize={pageSize}). Ensure pointer and length are page-aligned and within MaxBufferLength ({MaxBufferLength}).");
    }

    /// <summary>
    /// Attempts to wrap an existing page-aligned host or mmap pointer as a zero-copy
    /// <c>MTLResourceStorageModeShared</c> <see cref="MetalBufferSlice"/> (<c>deallocator: nil</c>).
    /// Returns <c>false</c> cleanly if misaligned, oversized, or rejected by Metal.
    /// </summary>
    public bool TryCreateBufferNoCopy(IntPtr pageAlignedPtr, nuint byteLength, out MetalBufferSlice slice)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        slice = default;
        if (pageAlignedPtr == IntPtr.Zero || byteLength == 0 || byteLength > MaxBufferLength)
            return false;

        nuint pageSize = MetalDriver.GetPageSize();
        if (((nuint)pageAlignedPtr & (pageSize - 1)) != 0 || (byteLength & (pageSize - 1)) != 0)
            return false;

        IntPtr mtlBuffer = MetalDriver.CreateBufferNoCopy(_device, pageAlignedPtr, byteLength);
        if (mtlBuffer == IntPtr.Zero)
            return false;

        bool registered = false;
        try
        {
            lock (_sync)
            {
                if (_allocations.TryAdd(pageAlignedPtr, (mtlBuffer, byteLength)))
                {
                    int idx = _sortedBases.BinarySearch(pageAlignedPtr, s_ptrComparer);
                    if (idx < 0) idx = ~idx;
                    _sortedBases.Insert(idx, pageAlignedPtr);
                    registered = true;
                }
            }
        }
        finally
        {
            if (!registered)
                MetalDriver.ReleaseObject(mtlBuffer);
        }

        if (!registered)
            return false;

        slice = new MetalBufferSlice(mtlBuffer, 0, pageAlignedPtr, byteLength);
        return true;
    }

    /// <summary>
    /// Allocates a zero-copy <c>MTLResourceStorageModeShared</c> buffer and returns its CPU/GPU shared virtual address.
    /// </summary>
    public IntPtr AllocateDevice(nuint bytes) => AllocateSlice(bytes).ContentsPtr;

    public void FreeDevice(IntPtr ptr)
    {
        if (ptr == IntPtr.Zero || _disposed) return;
        if (_activeEncoder != IntPtr.Zero)
            EndBatchAndWait();

        IntPtr mtlBuffer = IntPtr.Zero;
        lock (_sync)
        {
            if (_allocations.Remove(ptr, out var entry))
            {
                mtlBuffer = entry.BufferHandle;
                int idx = _sortedBases.BinarySearch(ptr, s_ptrComparer);
                if (idx >= 0) _sortedBases.RemoveAt(idx);
                else _sortedBases.Remove(ptr);
            }
        }
        if (mtlBuffer != IntPtr.Zero)
            MetalDriver.ReleaseObject(mtlBuffer);
    }

    /// <summary>
    /// Resolves a shared UMA pointer (base or interior sub-offset) back to its owning <c>id&lt;MTLBuffer&gt;</c> and byte offset.
    /// </summary>
    public bool TryResolveBuffer(IntPtr ptr, out IntPtr mtlBuffer, out nuint byteOffset)
    {
        if (ptr == IntPtr.Zero)
        {
            mtlBuffer = _dummyBuffer;
            byteOffset = 0;
            return true;
        }

        lock (_sync)
        {
            if (_allocations.TryGetValue(ptr, out var exact))
            {
                mtlBuffer = exact.BufferHandle;
                byteOffset = 0;
                return true;
            }

            int idx = _sortedBases.BinarySearch(ptr, s_ptrComparer);
            int candidate = idx >= 0 ? idx : (~idx - 1);
            if (candidate >= 0 && candidate < _sortedBases.Count)
            {
                IntPtr b = _sortedBases[candidate];
                ulong addr = (ulong)ptr;
                ulong baseAddr = (ulong)b;
                var info = _allocations[b];
                if (addr >= baseAddr && addr < baseAddr + info.Length)
                {
                    mtlBuffer = info.BufferHandle;
                    byteOffset = (nuint)(addr - baseAddr);
                    return true;
                }
            }
        }

        mtlBuffer = IntPtr.Zero;
        byteOffset = 0;
        return false;
    }

    /// <summary>
    /// Opens a scoped Metal command batch backed by a single retained <c>MTLCommandBuffer</c>
    /// and serial <c>MTLComputeCommandEncoder</c>. Subsequent <see cref="DispatchCompute"/> calls
    /// encode into this buffer with zero per-kernel commit/wait round-trips until <see cref="EndBatchAndWait"/>.
    /// </summary>
    public void BeginBatch()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_activeEncoder != IntPtr.Zero)
            throw new InvalidOperationException("A Metal command batch is already active on this MetalContext.");

        IntPtr cb = MetalDriver.CreateCommandBuffer(_commandQueue);
        try
        {
            IntPtr enc = MetalDriver.CreateComputeCommandEncoder(cb);
            _activeCommandBuffer = cb;
            _activeEncoder = enc;
            _batchDispatchCount = 0;
        }
        catch
        {
            MetalDriver.ReleaseObject(cb);
            throw;
        }
    }

    /// <summary>
    /// Ends encoding on the active batch encoder, commits the single <c>MTLCommandBuffer</c>,
    /// waits for GPU completion, checks for execution faults, and releases the retained handles.
    /// </summary>
    public void EndBatchAndWait()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        IntPtr enc = _activeEncoder;
        IntPtr cb = _activeCommandBuffer;
        if (enc == IntPtr.Zero || cb == IntPtr.Zero)
            throw new InvalidOperationException("No active Metal command batch to finish.");

        _activeEncoder = IntPtr.Zero;
        _activeCommandBuffer = IntPtr.Zero;
        try
        {
            if (_batchDispatchCount > 0)
            {
                MetalDriver.FinishCommandBuffer(cb, enc);
            }
            else
            {
                MetalDriver.EndEncoding(enc);
            }
        }
        finally
        {
            MetalDriver.ReleaseObject(enc);
            MetalDriver.ReleaseObject(cb);
        }
    }

    /// <summary>
    /// Ends encoding on the active batch encoder and commits the <c>MTLCommandBuffer</c> asynchronously
    /// without waiting for GPU completion. Returns the retained command-buffer handle (or <see cref="IntPtr.Zero"/>
    /// if no dispatches were encoded) which must be passed to <see cref="WaitAndReleaseBatch"/>.
    /// </summary>
    public IntPtr EndBatchAsync()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        IntPtr enc = _activeEncoder;
        IntPtr cb = _activeCommandBuffer;
        if (enc == IntPtr.Zero || cb == IntPtr.Zero)
            throw new InvalidOperationException("No active Metal command batch to commit.");

        _activeEncoder = IntPtr.Zero;
        _activeCommandBuffer = IntPtr.Zero;
        try
        {
            if (_batchDispatchCount > 0)
            {
                MetalDriver.CommitCommandBufferAsync(cb, enc);
                MetalDriver.ReleaseObject(enc);
                return cb;
            }
            MetalDriver.EndEncoding(enc);
            MetalDriver.ReleaseObject(enc);
            MetalDriver.ReleaseObject(cb);
            return IntPtr.Zero;
        }
        catch
        {
            MetalDriver.ReleaseObject(enc);
            MetalDriver.ReleaseObject(cb);
            throw;
        }
    }

    /// <summary>
    /// Waits for a previously committed async batch handle returned by <see cref="EndBatchAsync"/>,
    /// checks for GPU execution faults, and releases the handle.
    /// </summary>
    public void WaitAndReleaseBatch(IntPtr commandBuffer)
    {
        if (commandBuffer == IntPtr.Zero) return;
        try
        {
            MetalDriver.WaitAndCheckCommandBuffer(commandBuffer);
        }
        finally
        {
            MetalDriver.ReleaseObject(commandBuffer);
        }
    }

    /// <summary>
    /// Cancels and releases an active Metal command batch without committing it to the GPU
    /// (used for exception unwind and context disposal).
    /// </summary>
    public void CancelBatch()
    {
        IntPtr enc = _activeEncoder;
        IntPtr cb = _activeCommandBuffer;
        _activeEncoder = IntPtr.Zero;
        _activeCommandBuffer = IntPtr.Zero;

        if (enc != IntPtr.Zero)
        {
            try { MetalDriver.EndEncoding(enc); }
            catch { /* Best-effort encoder closure on unwind */ }
            MetalDriver.ReleaseObject(enc);
        }
        if (cb != IntPtr.Zero)
        {
            MetalDriver.ReleaseObject(cb);
        }
    }

    public void CopyToDevice(IntPtr dstDevice, IntPtr srcHost, nuint bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes == 0) return;
        if (_activeEncoder != IntPtr.Zero)
            EndBatchAndWait();
        Buffer.MemoryCopy((void*)srcHost, (void*)dstDevice, bytes, bytes);
    }

    public void CopyToHost(IntPtr dstHost, IntPtr srcDevice, nuint bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes == 0) return;
        if (_activeEncoder != IntPtr.Zero)
            EndBatchAndWait();
        Buffer.MemoryCopy((void*)srcDevice, (void*)dstHost, bytes, bytes);
    }

    public void CopyDeviceToDevice(IntPtr dstDevice, IntPtr srcDevice, nuint bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes == 0 || dstDevice == srcDevice) return;
        if (_activeEncoder != IntPtr.Zero)
            EndBatchAndWait();
        Buffer.MemoryCopy((void*)srcDevice, (void*)dstDevice, bytes, bytes);
    }

    public void Memset(IntPtr dstDevice, byte value, nuint bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes == 0) return;
        if (_activeEncoder != IntPtr.Zero)
            EndBatchAndWait();
        NativeMemory.Fill((void*)dstDevice, bytes, value);
    }

    public IntPtr CompileLibrary(string mslSource, nuint languageVersion = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        IntPtr lib = MetalDriver.CompileLibrary(_device, mslSource, out string? err, languageVersion);
        if (lib == IntPtr.Zero)
            throw new InvalidOperationException($"Metal MSL compilation failed: {err ?? "unknown error"}");
        return lib;
    }

    public IntPtr CreatePipeline(IntPtr library, string functionName, out nuint maxThreads, out nuint simdWidth)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        IntPtr fn = MetalDriver.GetFunction(library, functionName);
        if (fn == IntPtr.Zero)
            throw new InvalidOperationException($"Metal kernel function '{functionName}' not found.");
        try
        {
            IntPtr pso = MetalDriver.CreateComputePipelineState(_device, fn, out string? err);
            if (pso == IntPtr.Zero)
                throw new InvalidOperationException($"Metal PSO creation failed for '{functionName}': {err ?? "unknown error"}");
            maxThreads = MetalDriver.GetMaxTotalThreadsPerThreadgroup(pso);
            simdWidth = MetalDriver.GetThreadExecutionWidth(pso);
            return pso;
        }
        finally
        {
            MetalDriver.ReleaseObject(fn);
        }
    }

    public void DispatchCompute(
        IntPtr pipelineState,
        MetalSize threadgroups,
        MetalSize threadsPerGroup,
        ReadOnlySpan<(IntPtr Buffer, nuint Offset, nuint Index)> bufferBindings,
        ReadOnlySpan<byte> inlineBytes = default,
        nuint inlineIndex = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_activeEncoder != IntPtr.Zero)
        {
            MetalDriver.EncodeCompute(_activeEncoder, pipelineState, threadgroups, threadsPerGroup, bufferBindings, inlineBytes, inlineIndex);
            _batchDispatchCount++;
            return;
        }
        MetalDriver.DispatchComputeSync(_commandQueue, pipelineState, threadgroups, threadsPerGroup, bufferBindings, inlineBytes, inlineIndex);
    }

    public void Synchronize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_activeEncoder != IntPtr.Zero)
            EndBatchAndWait();
    }

    public void Dispose()
    {
        if (_disposed) return;
        CancelBatch();
        _disposed = true;

        List<IntPtr> toFree;
        lock (_sync)
        {
            toFree = new List<IntPtr>(_allocations.Count);
            foreach (var entry in _allocations.Values)
                toFree.Add(entry.BufferHandle);
            _allocations.Clear();
            _sortedBases.Clear();
        }
        foreach (IntPtr buf in toFree)
            MetalDriver.ReleaseObject(buf);

        if (_dummyBuffer != IntPtr.Zero)
            MetalDriver.ReleaseObject(_dummyBuffer);
        if (_commandQueue != IntPtr.Zero)
            MetalDriver.ReleaseObject(_commandQueue);
        if (_device != IntPtr.Zero)
            MetalDriver.ReleaseObject(_device);
        GC.SuppressFinalize(this);
    }
}
