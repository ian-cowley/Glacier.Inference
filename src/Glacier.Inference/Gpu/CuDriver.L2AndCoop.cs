// <copyright file="CuDriver.L2AndCoop.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.InteropServices;

/// <summary>
/// Clamping strategy applied when a requested persisting L2 access-policy window exceeds the
/// device's hardware <c>CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE</c> budget
/// (e.g., <c>22 MiB</c> inside RTX 4060's <c>32 MiB</c> L2 cache).
/// Synchronized with canonical <c>Glacier.Gpu</c> PR #39 hardware-clamped L2 policy.
/// </summary>
public enum L2ClampMode
{
    /// <summary>
    /// Keeps the window span (capped to <c>MAX_ACCESS_POLICY_WINDOW_SIZE</c>) and scales
    /// <c>hitRatio</c> so <c>windowBytes * hitRatio &lt;= maxPersistingL2Bytes</c>.
    /// </summary>
    ScaleHitRatio = 0,

    /// <summary>
    /// Truncates <c>windowBytes</c> to <c>maxPersistingL2Bytes</c> (preserving <c>hitRatio</c>),
    /// avoiding persisting-partition thrashing while pinning the hottest prefix of the arena.
    /// </summary>
    TruncateWindow = 1
}

/// <summary>
/// Exact hardware layout matching CUDA Driver API <c>CUaccessPolicyWindow_v1</c> (32 bytes on 64-bit).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct CuAccessPolicyWindow
{
    /// <summary>Starting device address of the access policy window.</summary>
    public IntPtr BasePtr;

    /// <summary>Size in bytes of the window policy (bounded by <c>MAX_ACCESS_POLICY_WINDOW_SIZE</c>).</summary>
    public nuint NumBytes;

    /// <summary>Fraction of lines in <c>[0, 1]</c> assigned <see cref="HitProp"/>; remainder receive <see cref="MissProp"/>.</summary>
    public float HitRatio;

    /// <summary><c>CUaccessProperty</c> applied to hit segments.</summary>
    public int HitProp;

    /// <summary><c>CUaccessProperty</c> applied to miss segments (<c>NORMAL</c> or <c>STREAMING</c> only).</summary>
    public int MissProp;
}

/// <summary>
/// Exact 64-byte union matching CUDA Driver API <c>CUstreamAttrValue</c>.
/// </summary>
[StructLayout(LayoutKind.Explicit, Size = 64)]
public struct CuStreamAttrValue
{
    /// <summary>Access policy window attribute value (<c>CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW</c>).</summary>
    [FieldOffset(0)]
    public CuAccessPolicyWindow AccessPolicyWindow;
}

/// <summary>
/// Hardware-queried L2 cache persistence and cooperative-launch capabilities for a CUDA device.
/// </summary>
public readonly record struct CudaL2CacheInfo(
    long L2CacheBytes,
    long MaxPersistingL2Bytes,
    long MaxAccessPolicyWindowBytes,
    bool SupportsCooperativeLaunch)
{
    /// <summary>Gets a value indicating whether hardware L2 persisting cache lines are supported on this device.</summary>
    public bool SupportsPersistingL2 => MaxPersistingL2Bytes > 0 && MaxAccessPolicyWindowBytes > 0;
}

/// <summary>
/// Verified, hardware-clamped L2 persisting window parameters guaranteeing
/// <c>WindowBytes * HitRatio &lt;= MaxPersistingL2Bytes</c> to prevent persisting-partition thrashing.
/// </summary>
public readonly record struct L2PersistingWindowSpec(
    bool Enabled,
    long PersistReserveBytes,
    long WindowBytes,
    float HitRatio,
    int HitProp,
    int MissProp,
    bool WasClamped)
{
    /// <summary>Effective bytes targeted for persisting L2 residency (<c>WindowBytes * HitRatio</c>).</summary>
    public double EffectivePersistingBytes => (double)WindowBytes * HitRatio;
}

/// <summary>
/// Verified cooperative launch grid dimensions bounded by hardware residency limits.
/// </summary>
public readonly record struct CooperativeGridSpec(
    int SmCount,
    int MaxBlocksPerSm,
    int MaxResidentBlocks,
    int TotalBlocks);

public static unsafe partial class CuDriver
{
    public const int CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38;
    public const int CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 95;
    public const int CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108;
    public const int CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109;

    public const int CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06;
    public const int CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1;

    public const int CU_ACCESS_PROPERTY_NORMAL = 0;
    public const int CU_ACCESS_PROPERTY_STREAMING = 1;
    public const int CU_ACCESS_PROPERTY_PERSISTING = 2;

    // Intentionally NOT marked [SuppressGCTransition]: these APIs mutate driver cache/context state,
    // query device occupancy metadata, or flush command state on Windows WDDM / Linux.
    private static readonly object s_extInitLock = new();
    private static bool s_extInitialized;
    private static IntPtr s_extDriverHandle;
    private static delegate* unmanaged<int, nuint, int> s_cuCtxSetLimit;
    private static delegate* unmanaged<nuint*, int, int> s_cuCtxGetLimit;
    private static delegate* unmanaged<IntPtr, int, void*, int> s_cuStreamSetAttribute;
    private static delegate* unmanaged<IntPtr, int, void*, int> s_cuStreamGetAttribute;
    private static delegate* unmanaged<IntPtr, uint, uint, uint, uint, uint, uint, uint, IntPtr, void**, int> s_cuLaunchCooperativeKernel;
    private static delegate* unmanaged<int*, IntPtr, int, nuint, int> s_cuOccupancyMaxActiveBlocksPerMultiprocessor;

    private static void EnsureL2AndCoopExportsLoaded()
    {
        if (System.Threading.Volatile.Read(ref s_extInitialized))
            return;

        lock (s_extInitLock)
        {
            if (s_extInitialized)
                return;

            if (OperatingSystem.IsWindows())
            {
                NativeLibrary.TryLoad("nvcuda.dll", typeof(CuDriver).Assembly, DllImportSearchPath.System32, out s_extDriverHandle);
            }
            else if (OperatingSystem.IsLinux())
            {
                if (!NativeLibrary.TryLoad("libcuda.so.1", typeof(CuDriver).Assembly, null, out s_extDriverHandle))
                {
                    NativeLibrary.TryLoad("libcuda.so", typeof(CuDriver).Assembly, null, out s_extDriverHandle);
                }
            }

            if (s_extDriverHandle != IntPtr.Zero)
            {
                s_cuCtxSetLimit = (delegate* unmanaged<int, nuint, int>)GetExtExport("cuCtxSetLimit");
                s_cuCtxGetLimit = (delegate* unmanaged<nuint*, int, int>)GetExtExport("cuCtxGetLimit");
                s_cuStreamSetAttribute = (delegate* unmanaged<IntPtr, int, void*, int>)GetExtExport("cuStreamSetAttribute");
                s_cuStreamGetAttribute = (delegate* unmanaged<IntPtr, int, void*, int>)GetExtExport("cuStreamGetAttribute");
                s_cuLaunchCooperativeKernel = (delegate* unmanaged<IntPtr, uint, uint, uint, uint, uint, uint, uint, IntPtr, void**, int>)GetExtExport("cuLaunchCooperativeKernel");
                s_cuOccupancyMaxActiveBlocksPerMultiprocessor = (delegate* unmanaged<int*, IntPtr, int, nuint, int>)GetExtExport("cuOccupancyMaxActiveBlocksPerMultiprocessor");
            }

            System.Threading.Volatile.Write(ref s_extInitialized, true);
        }
    }

    private static IntPtr GetExtExport(string name)
    {
        return s_extDriverHandle != IntPtr.Zero && NativeLibrary.TryGetExport(s_extDriverHandle, name, out IntPtr addr)
            ? addr
            : IntPtr.Zero;
    }

    private static void EnsureExtExport(void* fnPtr, string entryPoint)
    {
        EnsureL2AndCoopExportsLoaded();
        if (s_extDriverHandle == IntPtr.Zero)
            throw new PlatformNotSupportedException("NVIDIA CUDA Driver (nvcuda.dll / libcuda.so.1) is not available on this system.");
        if (fnPtr == null)
            throw new EntryPointNotFoundException($"CUDA driver entry point '{entryPoint}' was not exported by the loaded driver library.");
    }

    public static int CtxSetLimit(int limit, nuint value)
    {
        EnsureL2AndCoopExportsLoaded();
        EnsureExtExport(s_cuCtxSetLimit, "cuCtxSetLimit");
        return s_cuCtxSetLimit(limit, value);
    }

    public static int CtxGetLimit(out nuint value, int limit)
    {
        EnsureL2AndCoopExportsLoaded();
        EnsureExtExport(s_cuCtxGetLimit, "cuCtxGetLimit");
        nuint v = 0;
        int res = s_cuCtxGetLimit(&v, limit);
        value = v;
        return res;
    }

    public static int StreamSetAttribute(IntPtr hStream, int attr, in CuStreamAttrValue value)
    {
        EnsureL2AndCoopExportsLoaded();
        EnsureExtExport(s_cuStreamSetAttribute, "cuStreamSetAttribute");
        CuStreamAttrValue copy = value;
        return s_cuStreamSetAttribute(hStream, attr, &copy);
    }

    public static int StreamGetAttribute(IntPtr hStream, int attr, out CuStreamAttrValue value)
    {
        EnsureL2AndCoopExportsLoaded();
        EnsureExtExport(s_cuStreamGetAttribute, "cuStreamGetAttribute");
        CuStreamAttrValue v = default;
        int res = s_cuStreamGetAttribute(hStream, attr, &v);
        value = v;
        return res;
    }

    public static int LaunchCooperativeKernel(
        IntPtr f,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes, IntPtr hStream,
        IntPtr kernelParams)
    {
        EnsureL2AndCoopExportsLoaded();
        EnsureExtExport(s_cuLaunchCooperativeKernel, "cuLaunchCooperativeKernel");
        return s_cuLaunchCooperativeKernel(
            f, gridDimX, gridDimY, gridDimZ,
            blockDimX, blockDimY, blockDimZ,
            sharedMemBytes, hStream, (void**)kernelParams);
    }

    public static int OccupancyMaxActiveBlocksPerMultiprocessor(
        out int numBlocks,
        IntPtr func,
        int blockSize,
        nuint dynamicSMemSize)
    {
        EnsureL2AndCoopExportsLoaded();
        EnsureExtExport(s_cuOccupancyMaxActiveBlocksPerMultiprocessor, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
        int nb = 0;
        int res = s_cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, func, blockSize, dynamicSMemSize);
        numBlocks = nb;
        return res;
    }

    /// <summary>
    /// Validates cooperative-launch grid dimensions against hardware residency (<c>smCount * maxBlocksPerSm</c>)
    /// so <c>cooperative_groups::this_grid().sync()</c> can never deadlock from oversubscription.
    /// </summary>
    public static CooperativeGridSpec ValidateCooperativeGrid(
        int smCount,
        int maxBlocksPerSm,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(smCount);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxBlocksPerSm);
        if (gridDimX == 0 || gridDimY == 0 || gridDimZ == 0)
            throw new ArgumentOutOfRangeException(nameof(gridDimX), "Cooperative grid dimensions must all be > 0.");
        if (blockDimX == 0 || blockDimY == 0 || blockDimZ == 0)
            throw new ArgumentOutOfRangeException(nameof(blockDimX), "Cooperative block dimensions must all be > 0.");

        long totalBlocks = checked((long)gridDimX * gridDimY * gridDimZ);
        long maxResident = checked((long)smCount * maxBlocksPerSm);
        if (totalBlocks > maxResident)
        {
            throw new ArgumentOutOfRangeException(
                nameof(gridDimX),
                totalBlocks,
                $"Cooperative grid ({totalBlocks} blocks) exceeds device residency ({smCount} SMs * {maxBlocksPerSm} blocks/SM = {maxResident}).");
        }

        return new CooperativeGridSpec(smCount, maxBlocksPerSm, (int)maxResident, (int)totalBlocks);
    }

    /// <summary>
    /// Queries L2 cache size, persisting L2 ceiling, max access-policy window size, and cooperative-launch support.
    /// </summary>
    public static CudaL2CacheInfo GetL2CacheInfo(int device = 0)
    {
        int l2Bytes = 0;
        int maxPersist = 0;
        int maxWindow = 0;
        int coop = 0;

        DeviceGetAttribute(out l2Bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device);
        DeviceGetAttribute(out maxPersist, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, device);
        DeviceGetAttribute(out maxWindow, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, device);
        DeviceGetAttribute(out coop, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device);

        return new CudaL2CacheInfo(
            L2CacheBytes: Math.Max(0, l2Bytes),
            MaxPersistingL2Bytes: Math.Max(0, maxPersist),
            MaxAccessPolicyWindowBytes: Math.Max(0, maxWindow),
            SupportsCooperativeLaunch: coop != 0);
    }

    /// <summary>
    /// Pure hardware-invariant clamp ensuring <c>WindowBytes * HitRatio &lt;= maxPersistingL2Bytes</c>,
    /// <c>WindowBytes &lt;= maxAccessPolicyWindowBytes</c>, and <c>MissProp</c> is never <c>PERSISTING</c>.
    /// Over-committing <c>num_bytes &gt; maxPersistingL2Bytes</c> with <c>hitRatio = 1.0</c> causes severe
    /// L2 persisting-partition thrashing on Ada Lovelace (-14% to -45%); clamping prevents it unconditionally.
    /// </summary>
    public static L2PersistingWindowSpec ClampL2PersistingWindow(
        long requestedBytes,
        long maxPersistingL2Bytes,
        long maxAccessPolicyWindowBytes,
        float requestedHitRatio = 1.0f,
        L2ClampMode clampMode = L2ClampMode.ScaleHitRatio,
        int missProp = CU_ACCESS_PROPERTY_STREAMING)
    {
        if (requestedBytes <= 0 || maxPersistingL2Bytes <= 0 || maxAccessPolicyWindowBytes <= 0)
        {
            return new L2PersistingWindowSpec(
                Enabled: false,
                PersistReserveBytes: 0,
                WindowBytes: 0,
                HitRatio: 0.0f,
                HitProp: CU_ACCESS_PROPERTY_NORMAL,
                MissProp: CU_ACCESS_PROPERTY_NORMAL,
                WasClamped: requestedBytes > 0);
        }

        int safeMissProp = missProp == CU_ACCESS_PROPERTY_NORMAL
            ? CU_ACCESS_PROPERTY_NORMAL
            : CU_ACCESS_PROPERTY_STREAMING;

        bool wasClamped = false;
        float hitRatio = float.IsFinite(requestedHitRatio) ? Math.Clamp(requestedHitRatio, 0.0f, 1.0f) : 1.0f;
        if (hitRatio != requestedHitRatio)
            wasClamped = true;

        if (hitRatio <= 0.0f)
        {
            return new L2PersistingWindowSpec(
                Enabled: false,
                PersistReserveBytes: 0,
                WindowBytes: 0,
                HitRatio: 0.0f,
                HitProp: CU_ACCESS_PROPERTY_NORMAL,
                MissProp: safeMissProp,
                WasClamped: wasClamped);
        }

        long windowBytes = requestedBytes;
        if (windowBytes > maxAccessPolicyWindowBytes)
        {
            windowBytes = maxAccessPolicyWindowBytes;
            wasClamped = true;
        }

        if (clampMode == L2ClampMode.TruncateWindow)
        {
            long maxAllowedWindow = Math.Min(maxAccessPolicyWindowBytes, maxPersistingL2Bytes);
            if (windowBytes > maxAllowedWindow)
            {
                windowBytes = maxAllowedWindow;
                wasClamped = true;
            }
        }

        double effectivePersist = (double)windowBytes * hitRatio;
        if (effectivePersist > maxPersistingL2Bytes)
        {
            double ratio = (double)maxPersistingL2Bytes / windowBytes;
            float clampedRatio = (float)Math.Clamp(ratio, 0.0, 1.0);
            while (clampedRatio > 0.0f && (double)windowBytes * clampedRatio > maxPersistingL2Bytes)
            {
                clampedRatio = MathF.BitDecrement(clampedRatio);
            }
            hitRatio = clampedRatio;
            effectivePersist = (double)windowBytes * hitRatio;
            wasClamped = true;
        }

        long persistReserve = Math.Clamp((long)Math.Ceiling(effectivePersist), 0L, maxPersistingL2Bytes);
        if (persistReserve <= 0 || windowBytes <= 0 || hitRatio <= 0.0f)
        {
            return new L2PersistingWindowSpec(
                Enabled: false,
                PersistReserveBytes: 0,
                WindowBytes: 0,
                HitRatio: 0.0f,
                HitProp: CU_ACCESS_PROPERTY_NORMAL,
                MissProp: safeMissProp,
                WasClamped: true);
        }

        return new L2PersistingWindowSpec(
            Enabled: true,
            PersistReserveBytes: persistReserve,
            WindowBytes: windowBytes,
            HitRatio: hitRatio,
            HitProp: CU_ACCESS_PROPERTY_PERSISTING,
            MissProp: safeMissProp,
            WasClamped: wasClamped);
    }

    /// <summary>
    /// Configures a hardware-clamped persisting L2 access-policy window on <paramref name="hStream"/>
    /// covering <paramref name="basePtr"/> + <paramref name="requestedBytes"/>.
    /// Gracefully returns <c>Enabled == false</c> without throwing when the device reports
    /// <c>MaxPersistingL2Bytes == 0</c> or lacks driver exports.
    /// </summary>
    public static L2PersistingWindowSpec ConfigureL2PersistingWindow(
        IntPtr hStream,
        IntPtr basePtr,
        long requestedBytes,
        int device = 0,
        float requestedHitRatio = 1.0f,
        L2ClampMode clampMode = L2ClampMode.ScaleHitRatio,
        int missProp = CU_ACCESS_PROPERTY_STREAMING)
    {
        EnsureL2AndCoopExportsLoaded();
        CudaL2CacheInfo info = GetL2CacheInfo(device);
        if (basePtr == IntPtr.Zero || !info.SupportsPersistingL2 || s_cuCtxSetLimit == null || s_cuStreamSetAttribute == null)
        {
            return ClampL2PersistingWindow(
                requestedBytes: 0,
                maxPersistingL2Bytes: info.MaxPersistingL2Bytes,
                maxAccessPolicyWindowBytes: info.MaxAccessPolicyWindowBytes,
                requestedHitRatio: requestedHitRatio,
                clampMode: clampMode,
                missProp: missProp);
        }

        L2PersistingWindowSpec spec = ClampL2PersistingWindow(
            requestedBytes: requestedBytes,
            maxPersistingL2Bytes: info.MaxPersistingL2Bytes,
            maxAccessPolicyWindowBytes: info.MaxAccessPolicyWindowBytes,
            requestedHitRatio: requestedHitRatio,
            clampMode: clampMode,
            missProp: missProp);

        if (!spec.Enabled)
        {
            ResetL2PersistingWindow(hStream, resetContextLimit: false);
            return spec;
        }

        Check(CtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, (nuint)spec.PersistReserveBytes), "cuCtxSetLimit(PERSISTING_L2)");
        var attr = new CuStreamAttrValue
        {
            AccessPolicyWindow = new CuAccessPolicyWindow
            {
                BasePtr = basePtr,
                NumBytes = (nuint)spec.WindowBytes,
                HitRatio = spec.HitRatio,
                HitProp = spec.HitProp,
                MissProp = spec.MissProp
            }
        };
        Check(StreamSetAttribute(hStream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, in attr), "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)");
        return spec;
    }

    /// <summary>
    /// Clears any persisting L2 access-policy window on <paramref name="hStream"/> and optionally
    /// resets <c>CU_LIMIT_PERSISTING_L2_CACHE_SIZE</c> back to <c>0</c>.
    /// Gracefully no-ops if L2 persistence exports are unavailable.
    /// </summary>
    public static void ResetL2PersistingWindow(IntPtr hStream, bool resetContextLimit = true)
    {
        EnsureL2AndCoopExportsLoaded();
        if (s_cuStreamSetAttribute == null) return;

        var empty = new CuStreamAttrValue
        {
            AccessPolicyWindow = new CuAccessPolicyWindow
            {
                BasePtr = IntPtr.Zero,
                NumBytes = 0,
                HitRatio = 0.0f,
                HitProp = CU_ACCESS_PROPERTY_NORMAL,
                MissProp = CU_ACCESS_PROPERTY_NORMAL
            }
        };
        Check(StreamSetAttribute(hStream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, in empty), "cuStreamSetAttribute(RESET)");
        if (resetContextLimit && s_cuCtxSetLimit != null)
        {
            Check(CtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0), "cuCtxSetLimit(PERSISTING_L2=0)");
        }
    }
}
