namespace Glacier.Inference.Gpu;

using System;
using System.IO;

/// <summary>
/// Manages the lifetime of a native CUDA driver context on the target NVIDIA GPU.
/// </summary>
public sealed class GpuContext : IDisposable
{
    private IntPtr _ctx;
    private bool _disposed;

    public string DeviceName { get; }
    public ulong TotalVramBytes { get; }
    public int DeviceOrdinal { get; }
    public (int Major, int Minor) ComputeCapability { get; }
    public int MultiprocessorCount { get; }
    public string ArchString { get; }
    public IntPtr Handle => _ctx;

    /// <summary>
    /// Binds this CUDA driver context to the current calling thread.
    /// Required across async/await continuations that hop thread-pool threads.
    /// </summary>
    public void MakeCurrent()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.Check(CuDriver.CtxSetCurrent(_ctx), "cuCtxSetCurrent");
    }

    public static bool IsSupported
    {
        get
        {
            try
            {
                if (!CuDriver.IsAvailable()) return false;
                int init = CuDriver.Init(0);
                if (init != 0) return false;
                int countRes = CuDriver.DeviceGetCount(out int count);
                return countRes == 0 && count > 0;
            }
            catch
            {
                return false;
            }
        }
    }

    public GpuContext(int deviceOrdinal = 0)
    {
        CuDriver.Check(CuDriver.Init(0), "cuInit");
        CuDriver.Check(CuDriver.DeviceGetCount(out int count), "cuDeviceGetCount");
        if (count == 0)
            throw new InvalidOperationException("No CUDA-capable GPU detected on this system.");

        DeviceOrdinal = Math.Clamp(deviceOrdinal, 0, count - 1);
        CuDriver.Check(CuDriver.DeviceGet(out int dev, DeviceOrdinal), "cuDeviceGet");
        DeviceName = CuDriver.GetDeviceName(dev);

        int major = 8, minor = 6;
        if (CuDriver.DeviceGetAttribute(out int maj, CuDriver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) == 0 &&
            CuDriver.DeviceGetAttribute(out int min, CuDriver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) == 0)
        {
            major = maj;
            minor = min;
        }
        ComputeCapability = (major, minor);
        ArchString = $"sm_{major}{minor}";
        MultiprocessorCount = CuDriver.DeviceGetAttribute(out int smCount, CuDriver.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == 0 && smCount > 0
            ? smCount
            : 28;

        CuDriver.Check(CuDriver.DeviceTotalMem(out nuint totalBytes, dev), "cuDeviceTotalMem");
        TotalVramBytes = (ulong)totalBytes;

        CuDriver.Check(CuDriver.CtxCreate(out _ctx, 0, dev), "cuCtxCreate");
        CuDriver.CtxSetCurrent(_ctx);
    }

    public (ulong FreeBytes, ulong TotalBytes) GetMemoryInfo()
    {
        CuDriver.CtxSetCurrent(_ctx);
        CuDriver.Check(CuDriver.MemGetInfo(out nuint free, out nuint total), "cuMemGetInfo");
        return ((ulong)free, (ulong)total);
    }

    public IntPtr AllocateDevice(nuint bytes)
    {
        CuDriver.CtxSetCurrent(_ctx);
        CuDriver.Check(CuDriver.MemAlloc(out IntPtr ptr, bytes), $"cuMemAlloc({bytes} bytes)");
        return ptr;
    }

    public void FreeDevice(IntPtr ptr)
    {
        if (ptr != IntPtr.Zero)
        {
            CuDriver.CtxSetCurrent(_ctx);
            CuDriver.MemFree(ptr);
        }
    }

    public void CopyToDevice(IntPtr dstDevice, IntPtr srcHost, nuint bytes)
    {
        CuDriver.CtxSetCurrent(_ctx);
        CuDriver.Check(CuDriver.MemcpyHtoD(dstDevice, srcHost, bytes), "cuMemcpyHtoD");
    }

    public void CopyToHost(IntPtr dstHost, IntPtr srcDevice, nuint bytes)
    {
        CuDriver.CtxSetCurrent(_ctx);
        CuDriver.Check(CuDriver.MemcpyDtoH(dstHost, srcDevice, bytes), "cuMemcpyDtoH");
    }

    public void Synchronize()
    {
        CuDriver.CtxSetCurrent(_ctx);
        CuDriver.Check(CuDriver.CtxSynchronize(), "cuCtxSynchronize");
    }

    /// <summary>
    /// Queries hardware L2 cache capacity, persisting L2 ceiling, access-policy window ceiling,
    /// and cooperative-launch support for this CUDA device.
    /// </summary>
    public CudaL2CacheInfo GetL2CacheInfo()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.Check(CuDriver.DeviceGet(out int dev, DeviceOrdinal), "cuDeviceGet(L2Info)");
        return CuDriver.GetL2CacheInfo(dev);
    }

    /// <summary>
    /// Configures a hardware-clamped persisting L2 access-policy window on <paramref name="hStream"/>
    /// covering <paramref name="basePtr"/> + <paramref name="requestedBytes"/>.
    /// Gracefully returns <c>Enabled == false</c> on GPUs with <c>MaxPersistingL2Bytes == 0</c>.
    /// </summary>
    public L2PersistingWindowSpec ConfigureL2PersistingWindow(
        IntPtr hStream,
        IntPtr basePtr,
        long requestedBytes,
        float requestedHitRatio = 1.0f,
        L2ClampMode clampMode = L2ClampMode.ScaleHitRatio,
        int missProp = CuDriver.CU_ACCESS_PROPERTY_STREAMING)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.CtxSetCurrent(_ctx);
        CuDriver.Check(CuDriver.DeviceGet(out int dev, DeviceOrdinal), "cuDeviceGet(L2Config)");
        return CuDriver.ConfigureL2PersistingWindow(hStream, basePtr, requestedBytes, dev, requestedHitRatio, clampMode, missProp);
    }

    /// <summary>
    /// Clears any persisting L2 access-policy window on <paramref name="hStream"/> and optionally
    /// resets <c>CU_LIMIT_PERSISTING_L2_CACHE_SIZE</c> back to <c>0</c>.
    /// </summary>
    public void ResetL2PersistingWindow(IntPtr hStream, bool resetContextLimit = true)
    {
        if (_disposed) return;
        CuDriver.CtxSetCurrent(_ctx);
        CuDriver.ResetL2PersistingWindow(hStream, resetContextLimit);
    }

    /// <summary>
    /// Queries cooperative occupancy and launches <paramref name="func"/> via <c>cuLaunchCooperativeKernel</c>
    /// after validating grid residency against <c>MultiprocessorCount * maxBlocksPerSm</c>.
    /// </summary>
    public CooperativeGridSpec LaunchCooperativeKernel(
        IntPtr func,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes,
        IntPtr hStream,
        IntPtr kernelParams)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.CtxSetCurrent(_ctx);
        int blockSize = checked((int)((long)blockDimX * blockDimY * blockDimZ));
        CuDriver.Check(
            CuDriver.OccupancyMaxActiveBlocksPerMultiprocessor(out int maxBlocksPerSm, func, blockSize, sharedMemBytes),
            "cuOccupancyMaxActiveBlocksPerMultiprocessor");
        CooperativeGridSpec spec = CuDriver.ValidateCooperativeGrid(
            MultiprocessorCount, maxBlocksPerSm,
            gridDimX, gridDimY, gridDimZ,
            blockDimX, blockDimY, blockDimZ);
        CuDriver.Check(
            CuDriver.LaunchCooperativeKernel(func, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams),
            "cuLaunchCooperativeKernel");
        return spec;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            if (_ctx != IntPtr.Zero)
            {
                CuDriver.CtxDestroy(_ctx);
                _ctx = IntPtr.Zero;
            }
            _disposed = true;
        }
        GC.SuppressFinalize(this);
    }

    ~GpuContext()
    {
        Dispose();
    }
}
