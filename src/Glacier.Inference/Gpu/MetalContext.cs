// <copyright file="MetalContext.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

/// <summary>
/// Standalone bare-metal Apple Silicon Metal 3/4 UMA compute context using zero-copy
/// <c>MTLResourceStorageModeShared</c> buffers.
/// </summary>
public sealed unsafe class MetalContext : IDisposable
{
    private readonly object _sync = new();
    private readonly Dictionary<IntPtr, (IntPtr BufferHandle, nuint Length)> _allocations = [];
    private readonly List<IntPtr> _sortedBases = [];
    private readonly IntPtr _device;
    private readonly IntPtr _commandQueue;
    private readonly IntPtr _dummyBuffer;
    private bool _disposed;

    public string DeviceName { get; }
    public string ArchString { get; }
    public ulong TotalVramBytes { get; }
    public int DeviceOrdinal { get; }
    public int MultiprocessorCount { get; }
    public int WarpSize => 32;
    public bool SupportsMetal4 { get; }
    public IntPtr Handle => _device;
    public IntPtr CommandQueueHandle => _commandQueue;
    public IntPtr DummyBufferHandle => _dummyBuffer;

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
    /// Allocates a zero-copy <c>MTLResourceStorageModeShared</c> buffer and returns its CPU/GPU shared virtual address.
    /// </summary>
    public IntPtr AllocateDevice(nuint bytes)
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
            _sortedBases.Add(contents);
        }
        return contents;
    }

    public void FreeDevice(IntPtr ptr)
    {
        if (ptr == IntPtr.Zero || _disposed) return;
        IntPtr mtlBuffer = IntPtr.Zero;
        lock (_sync)
        {
            if (_allocations.Remove(ptr, out var entry))
            {
                mtlBuffer = entry.BufferHandle;
                _sortedBases.Remove(ptr);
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

            ulong addr = (ulong)ptr;
            for (int i = 0; i < _sortedBases.Count; i++)
            {
                IntPtr b = _sortedBases[i];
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

    public void CopyToDevice(IntPtr dstDevice, IntPtr srcHost, nuint bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes == 0) return;
        Buffer.MemoryCopy((void*)srcHost, (void*)dstDevice, bytes, bytes);
    }

    public void CopyToHost(IntPtr dstHost, IntPtr srcDevice, nuint bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes == 0) return;
        Buffer.MemoryCopy((void*)srcDevice, (void*)dstHost, bytes, bytes);
    }

    public void CopyDeviceToDevice(IntPtr dstDevice, IntPtr srcDevice, nuint bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes == 0 || dstDevice == srcDevice) return;
        Buffer.MemoryCopy((void*)srcDevice, (void*)dstDevice, bytes, bytes);
    }

    public void Memset(IntPtr dstDevice, byte value, nuint bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes == 0) return;
        NativeMemory.Fill((void*)dstDevice, bytes, value);
    }

    public IntPtr CompileLibrary(string mslSource)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        IntPtr lib = MetalDriver.CompileLibrary(_device, mslSource, out string? err);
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
        IntPtr cb = MetalDriver.CreateCommandBuffer(_commandQueue);
        IntPtr enc = IntPtr.Zero;
        bool ended = false;
        try
        {
            enc = MetalDriver.CreateComputeCommandEncoder(cb);
            MetalDriver.SetComputePipelineState(enc, pipelineState);
            for (int i = 0; i < bufferBindings.Length; i++)
            {
                var (buf, off, idx) = bufferBindings[i];
                MetalDriver.SetBuffer(enc, buf, off, idx);
            }
            if (!inlineBytes.IsEmpty)
            {
                MetalDriver.SetBytes(enc, inlineBytes, inlineIndex);
            }
            MetalDriver.DispatchThreadgroups(enc, threadgroups, threadsPerGroup);
            MetalDriver.EndEncoding(enc);
            ended = true;
        }
        finally
        {
            if (enc != IntPtr.Zero)
            {
                if (!ended)
                {
                    try
                    {
                        MetalDriver.EndEncoding(enc);
                    }
                    catch
                    {
                        // Defensive cleanup before releasing the un-ended encoder.
                    }
                }
                MetalDriver.ReleaseObject(enc);
            }
        }

        MetalDriver.Commit(cb);
        try
        {
            MetalDriver.WaitUntilCompleted(cb);
        }
        finally
        {
            MetalDriver.ReleaseObject(cb);
        }
    }

    public void Synchronize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        // Current dispatch path commits and waits synchronously per command buffer.
    }

    public void Dispose()
    {
        if (_disposed) return;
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
