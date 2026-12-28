// <copyright file="CudaDrafterL2Pinning.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Gpu;

using System;

/// <summary>
/// Manages hardware-clamped L2 persisting cache pinning (<c>&lt;= MaxPersistingL2Bytes</c>, e.g.,
/// <c>22 MiB</c> inside RTX 4060's <c>32 MiB</c> L2) and cooperative megakernel execution for small
/// speculative drafters (<c>DFlash2</c> / <c>MTP</c> / <c>EAGLE-3</c>).
/// <para>
/// Gracefully no-ops on GPUs with <c>MaxPersistingL2Bytes == 0</c> (Ampere consumer / Turing)
/// without throwing or altering numerical output.
/// </para>
/// </summary>
public sealed unsafe class CudaDrafterL2Pinning : IDisposable
{
    private readonly GpuContext _gpu;
    private readonly IntPtr _stream;
    private readonly bool _ownsStream;
    private IntPtr _module;
    private IntPtr _fnCoopDrafterStages;
    private L2PersistingWindowSpec _activeWindow;
    private bool _disposed;

    public CudaL2CacheInfo CacheInfo { get; }
    public L2PersistingWindowSpec ActiveWindow => _activeWindow;
    public bool SupportsCooperativeStages => CacheInfo.SupportsCooperativeLaunch && _fnCoopDrafterStages != IntPtr.Zero;

    public CudaDrafterL2Pinning(GpuContext gpu, IntPtr stream = default)
    {
        ArgumentNullException.ThrowIfNull(gpu);
        _gpu = gpu;
        _gpu.MakeCurrent();
        CacheInfo = _gpu.GetL2CacheInfo();
        if (stream == IntPtr.Zero)
        {
            CuDriver.Check(CuDriver.StreamCreate(out _stream, 0), "StreamCreate(CudaDrafterL2Pinning)");
            _ownsStream = true;
        }
        else
        {
            _stream = stream;
            _ownsStream = false;
        }

        byte[] cubin = KernelCompiler.GetOrCompileKernels(_gpu.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out _module, cubin), "ModuleLoadData(CudaDrafterL2Pinning)");
        if (CuDriver.ModuleGetFunction(out _fnCoopDrafterStages, _module, "coop_drafter_stages_kernel") != 0)
            _fnCoopDrafterStages = IntPtr.Zero;
    }

    /// <summary>
    /// Pins a contiguous small-drafter weight arena (<c>DFlash2</c> / <c>MTP</c>) into L2 persisting
    /// cache with strict hardware clamping (<c>WindowBytes * HitRatio &lt;= MaxPersistingL2Bytes</c>).
    /// </summary>
    public L2PersistingWindowSpec PinWeightArena(
        IntPtr arenaBasePtr,
        long arenaBytes,
        float requestedHitRatio = 1.0f,
        L2ClampMode clampMode = L2ClampMode.TruncateWindow)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _activeWindow = _gpu.ConfigureL2PersistingWindow(
            _stream,
            arenaBasePtr,
            arenaBytes,
            requestedHitRatio,
            clampMode);
        return _activeWindow;
    }

    /// <summary>
    /// Releases any active L2 persisting window and optionally resets the context persisting L2 limit.
    /// </summary>
    public void Unpin(bool resetContextLimit = true)
    {
        if (_disposed) return;
        if (_activeWindow.Enabled)
        {
            _gpu.ResetL2PersistingWindow(_stream, resetContextLimit);
            _activeWindow = default;
        }
    }

    /// <summary>
    /// Runs <c>stageScales.Length</c> cross-CTA coupled drafter stages in a SINGLE
    /// <c>cuLaunchCooperativeKernel</c> launch using <c>cooperative_groups::this_grid().sync()</c>,
    /// returning the validated cooperative grid spec and final device output array.
    /// </summary>
    public CooperativeGridSpec RunCooperativeDrafterStages(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> stageScales,
        ReadOnlySpan<float> stageBiases,
        Span<float> output)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!SupportsCooperativeStages)
            throw new PlatformNotSupportedException("Cooperative launch is not supported on this CUDA device/cubin.");
        if (input.IsEmpty || output.Length < input.Length)
            throw new ArgumentException("input must be non-empty and output.Length >= input.Length.");
        int numStages = stageScales.Length;
        if (numStages <= 0 || stageBiases.Length != numStages)
            throw new ArgumentException("stageScales and stageBiases must have equal positive length.");

        int n = input.Length;
        _gpu.MakeCurrent();
        IntPtr dA = IntPtr.Zero, dB = IntPtr.Zero, dSc = IntPtr.Zero, dBi = IntPtr.Zero;
        try
        {
            nuint vecBytes = (nuint)((long)n * sizeof(float));
            nuint stBytes = (nuint)((long)numStages * sizeof(float));
            dA = _gpu.AllocateDevice(vecBytes);
            dB = _gpu.AllocateDevice(vecBytes);
            dSc = _gpu.AllocateDevice(stBytes);
            dBi = _gpu.AllocateDevice(stBytes);

            fixed (float* pIn = input) _gpu.CopyToDevice(dA, (IntPtr)pIn, vecBytes);
            fixed (float* pSc = stageScales) _gpu.CopyToDevice(dSc, (IntPtr)pSc, stBytes);
            fixed (float* pBi = stageBiases) _gpu.CopyToDevice(dBi, (IntPtr)pBi, stBytes);

            const uint blockDim = 256;
            CuDriver.Check(
                CuDriver.OccupancyMaxActiveBlocksPerMultiprocessor(out int maxBlocksPerSm, _fnCoopDrafterStages, (int)blockDim, 0),
                "cuOccupancyMaxActiveBlocksPerMultiprocessor(coop_drafter_stages)");
            uint maxGrid = (uint)Math.Max(1, _gpu.MultiprocessorCount * maxBlocksPerSm);
            uint neededGrid = (uint)((n + (int)blockDim - 1) / (int)blockDim);
            uint gridDim = Math.Min(maxGrid, neededGrid);

            void** pArgs = stackalloc void*[6];
            pArgs[0] = &dA;
            pArgs[1] = &dB;
            pArgs[2] = &dSc;
            pArgs[3] = &dBi;
            pArgs[4] = &n;
            pArgs[5] = &numStages;

            CooperativeGridSpec spec = _gpu.LaunchCooperativeKernel(
                _fnCoopDrafterStages,
                gridDim, 1, 1,
                blockDim, 1, 1,
                0, _stream, (IntPtr)pArgs);
            CuDriver.Check(CuDriver.StreamSynchronize(_stream), "StreamSynchronize(coop_drafter_stages)");

            IntPtr dFinal = (numStages & 1) == 1 ? dB : dA;
            fixed (float* pOut = output) _gpu.CopyToHost((IntPtr)pOut, dFinal, vecBytes);
            return spec;
        }
        finally
        {
            if (dA != IntPtr.Zero) _gpu.FreeDevice(dA);
            if (dB != IntPtr.Zero) _gpu.FreeDevice(dB);
            if (dSc != IntPtr.Zero) _gpu.FreeDevice(dSc);
            if (dBi != IntPtr.Zero) _gpu.FreeDevice(dBi);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            _gpu.MakeCurrent();
            if (_activeWindow.Enabled)
            {
                _gpu.ResetL2PersistingWindow(_stream, resetContextLimit: true);
                _activeWindow = default;
            }
            if (_ownsStream && _stream != IntPtr.Zero)
                CuDriver.StreamDestroy(_stream);
            if (_module != IntPtr.Zero)
            {
                CuDriver.ModuleUnload(_module);
                _module = IntPtr.Zero;
            }
        }
        catch { }
    }
}
