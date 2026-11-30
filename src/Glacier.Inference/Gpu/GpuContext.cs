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
