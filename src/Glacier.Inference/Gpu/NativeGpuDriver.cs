namespace Glacier.Inference.Gpu;

using System;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;

/// <summary>
/// Zero-overhead dispatch abstraction unifying NVIDIA CUDA (<see cref="GpuContext"/> / <see cref="CuDriver"/>)
/// and AMD ROCm HIP (<see cref="HipContext"/> / <see cref="HipDriver"/>) for <see cref="Qwen35CudaModel"/>
/// and <see cref="CudaDeviceSampler"/>. Separate sealed implementations prevent CoreCLR from eagerly resolving
/// <c>nvcuda.dll</c> <c>[SuppressGCTransition]</c> P/Invokes during AMD HIP JIT compilation (and vice versa).
/// </summary>
#pragma warning disable GLACIER_EXP001
public abstract class NativeGpuDriver : IDisposable
{
    public static bool IsCudaSupported => GpuContext.IsSupported;
    public static bool IsHipSupported => HipContext.IsSupported;
    public static bool IsMetalSupported => MetalContext.IsSupported;
    public static NativeGpuDriver CreateCuda(int deviceOrdinal = 0) => new CudaGpuDriver(new GpuContext(deviceOrdinal), ownsContext: true);
    public static NativeGpuDriver WrapCuda(GpuContext cuda) => new CudaGpuDriver(cuda, ownsContext: false);
    public static NativeGpuDriver CreateHip(int deviceOrdinal = 0) => new HipGpuDriver(new HipContext(deviceOrdinal), ownsContext: true);
    [Experimental("GLACIER_EXP001")]
    public static NativeGpuDriver WrapHip(HipContext hip) => new HipGpuDriver(hip, ownsContext: false);
    public static NativeGpuDriver CreateMetal(int deviceOrdinal = 0) => new MetalGpuDriver(new MetalContext(deviceOrdinal), ownsContext: true);
    public static NativeGpuDriver WrapMetal(MetalContext metal) => new MetalGpuDriver(metal, ownsContext: false);

    public abstract bool IsHip { get; }
    public virtual bool IsMetal => false;
    public abstract GpuContext? CudaContext { get; }
    public virtual MetalContext? MetalContext => null;
    public abstract IntPtr Handle { get; }
    public abstract string DeviceName { get; }
    public abstract string ArchString { get; }
    public abstract ulong TotalVramBytes { get; }
    public abstract int WarpSize { get; }
    public abstract int MultiprocessorCount { get; }

    public abstract void MakeCurrent();
    public abstract void Synchronize();
    public abstract IntPtr AllocateDevice(nuint bytes);
    public abstract void FreeDevice(IntPtr ptr);
    public abstract void CopyToDevice(IntPtr dstDevice, IntPtr srcHost, nuint bytes);
    public abstract void CopyToHost(IntPtr dstHost, IntPtr srcDevice, nuint bytes);
    public abstract (ulong FreeBytes, ulong TotalBytes) GetMemoryInfo();
    public abstract void Check(int res, string op);

    public abstract int ModuleLoadData(out IntPtr module, byte[] image);
    public abstract int ModuleUnload(IntPtr hmod);
    public abstract int ModuleGetFunction(out IntPtr hfunc, IntPtr hmod, string name);

    public abstract int LaunchKernel(
        IntPtr f,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes, IntPtr hStream,
        IntPtr kernelParams, IntPtr extra);

    public abstract int MemsetD8(IntPtr dstDevice, byte uc, nuint count);
    public abstract int MemHostAlloc(out IntPtr pp, nuint bytesize, uint flags);
    public abstract int MemFreeHost(IntPtr p);

    public abstract int MemcpyHtoD(IntPtr dstDevice, IntPtr srcHost, nuint byteCount);
    public abstract int MemcpyHtoDAsync(IntPtr dstDevice, IntPtr srcHost, nuint byteCount, IntPtr hStream);
    public abstract int MemcpyDtoH(IntPtr dstHost, IntPtr srcDevice, nuint byteCount);
    public abstract int MemcpyDtoHAsync(IntPtr dstHost, IntPtr srcDevice, nuint byteCount, IntPtr hStream);
    public abstract int MemcpyDtoD(IntPtr dstDevice, IntPtr srcDevice, nuint byteCount);
    public abstract int MemcpyDtoDAsync(IntPtr dstDevice, IntPtr srcDevice, nuint byteCount, IntPtr hStream);

    public abstract int StreamCreate(out IntPtr phStream, uint flags);
    public abstract int StreamSynchronize(IntPtr hStream);
    public abstract int StreamDestroy(IntPtr hStream);
    public abstract int StreamWaitEvent(IntPtr hStream, IntPtr hEvent, uint flags);

    public abstract int EventCreate(out IntPtr phEvent, uint flags);
    public abstract int EventRecord(IntPtr hEvent, IntPtr hStream);
    public abstract int EventSynchronize(IntPtr hEvent);
    public abstract int EventElapsedTime(out float pMilliseconds, IntPtr hStart, IntPtr hEnd);
    public abstract int EventDestroy(IntPtr hEvent);

    public abstract int StreamBeginCapture(IntPtr hStream, uint mode);
    public abstract int StreamEndCapture(IntPtr hStream, out IntPtr phGraph);
    public abstract int GraphInstantiateWithFlags(out IntPtr phGraphExec, IntPtr hGraph, ulong flags);
    public abstract int GraphLaunch(IntPtr hGraphExec, IntPtr hStream);
    public abstract int GraphExecDestroy(IntPtr hGraphExec);
    public abstract int GraphDestroy(IntPtr hGraph);

    public virtual CudaL2CacheInfo GetL2CacheInfo() => new(0, 0, 0, false);

    public virtual L2PersistingWindowSpec ConfigureL2PersistingWindow(
        IntPtr hStream,
        IntPtr basePtr,
        long requestedBytes,
        float requestedHitRatio = 1.0f,
        L2ClampMode clampMode = L2ClampMode.ScaleHitRatio,
        int missProp = CuDriver.CU_ACCESS_PROPERTY_STREAMING) =>
        new(false, 0, 0, 0.0f, CuDriver.CU_ACCESS_PROPERTY_NORMAL, CuDriver.CU_ACCESS_PROPERTY_NORMAL, requestedBytes > 0);

    public virtual void ResetL2PersistingWindow(IntPtr hStream, bool resetContextLimit = true) { }

    public abstract void Dispose();

    private sealed class CudaGpuDriver(GpuContext ctx, bool ownsContext) : NativeGpuDriver
    {
        private readonly GpuContext _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));

        public override bool IsHip => false;
        public override GpuContext? CudaContext => _ctx;
        public override IntPtr Handle => _ctx.Handle;
        public override string DeviceName => _ctx.DeviceName;
        public override string ArchString => _ctx.ArchString;
        public override ulong TotalVramBytes => _ctx.TotalVramBytes;
        public override int WarpSize => 32;
        public override int MultiprocessorCount => _ctx.MultiprocessorCount;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override void MakeCurrent() => _ctx.MakeCurrent();
        public override void Synchronize() => _ctx.Synchronize();
        public override IntPtr AllocateDevice(nuint bytes) => _ctx.AllocateDevice(bytes);
        public override void FreeDevice(IntPtr ptr) => _ctx.FreeDevice(ptr);
        public override void CopyToDevice(IntPtr dstDevice, IntPtr srcHost, nuint bytes) => _ctx.CopyToDevice(dstDevice, srcHost, bytes);
        public override void CopyToHost(IntPtr dstHost, IntPtr srcDevice, nuint bytes) => _ctx.CopyToHost(dstHost, srcDevice, bytes);
        public override (ulong FreeBytes, ulong TotalBytes) GetMemoryInfo() => _ctx.GetMemoryInfo();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override void Check(int res, string op) => CuDriver.Check(res, op);
        public override int ModuleLoadData(out IntPtr module, byte[] image) => CuDriver.ModuleLoadData(out module, image);
        public override int ModuleUnload(IntPtr hmod) => CuDriver.ModuleUnload(hmod);
        public override int ModuleGetFunction(out IntPtr hfunc, IntPtr hmod, string name) => CuDriver.ModuleGetFunction(out hfunc, hmod, name);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int LaunchKernel(IntPtr f, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint shmem, IntPtr stream, IntPtr kp, IntPtr extra) =>
            CuDriver.LaunchKernel(f, gx, gy, gz, bx, by, bz, shmem, stream, kp, extra);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemsetD8(IntPtr dst, byte uc, nuint count) => CuDriver.MemsetD8(dst, uc, count);
        public override int MemHostAlloc(out IntPtr pp, nuint bytesize, uint flags) => CuDriver.MemHostAlloc(out pp, bytesize, flags);
        public override int MemFreeHost(IntPtr p) => CuDriver.MemFreeHost(p);
        public override int MemcpyHtoD(IntPtr dst, IntPtr src, nuint bytes) => CuDriver.MemcpyHtoD(dst, src, bytes);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemcpyHtoDAsync(IntPtr dst, IntPtr src, nuint bytes, IntPtr stream) => CuDriver.MemcpyHtoDAsync(dst, src, bytes, stream);
        public override int MemcpyDtoH(IntPtr dst, IntPtr src, nuint bytes) => CuDriver.MemcpyDtoH(dst, src, bytes);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemcpyDtoHAsync(IntPtr dst, IntPtr src, nuint bytes, IntPtr stream) => CuDriver.MemcpyDtoHAsync(dst, src, bytes, stream);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemcpyDtoD(IntPtr dst, IntPtr src, nuint bytes) => CuDriver.MemcpyDtoD(dst, src, bytes);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemcpyDtoDAsync(IntPtr dst, IntPtr src, nuint bytes, IntPtr stream) => CuDriver.MemcpyDtoDAsync(dst, src, bytes, stream);

        public override int StreamCreate(out IntPtr phStream, uint flags) => CuDriver.StreamCreate(out phStream, flags);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int StreamSynchronize(IntPtr hStream) => CuDriver.StreamSynchronize(hStream);
        public override int StreamDestroy(IntPtr hStream) => CuDriver.StreamDestroy(hStream);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int StreamWaitEvent(IntPtr hStream, IntPtr hEvent, uint flags) => CuDriver.StreamWaitEvent(hStream, hEvent, flags);

        public override int EventCreate(out IntPtr phEvent, uint flags) => CuDriver.EventCreate(out phEvent, flags);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int EventRecord(IntPtr hEvent, IntPtr hStream) => CuDriver.EventRecord(hEvent, hStream);
        public override int EventSynchronize(IntPtr hEvent) => CuDriver.EventSynchronize(hEvent);
        public override int EventElapsedTime(out float pMilliseconds, IntPtr hStart, IntPtr hEnd) => CuDriver.EventElapsedTime(out pMilliseconds, hStart, hEnd);
        public override int EventDestroy(IntPtr hEvent) => CuDriver.EventDestroy(hEvent);

        public override int StreamBeginCapture(IntPtr hStream, uint mode) => CuDriver.StreamBeginCapture(hStream, mode);
        public override int StreamEndCapture(IntPtr hStream, out IntPtr phGraph) => CuDriver.StreamEndCapture(hStream, out phGraph);
        public override int GraphInstantiateWithFlags(out IntPtr phGraphExec, IntPtr hGraph, ulong flags) => CuDriver.GraphInstantiateWithFlags(out phGraphExec, hGraph, flags);
        public override int GraphLaunch(IntPtr hGraphExec, IntPtr hStream) => CuDriver.GraphLaunch(hGraphExec, hStream);
        public override int GraphExecDestroy(IntPtr hGraphExec) => CuDriver.GraphExecDestroy(hGraphExec);
        public override int GraphDestroy(IntPtr hGraph) => CuDriver.GraphDestroy(hGraph);

        public override CudaL2CacheInfo GetL2CacheInfo() => _ctx.GetL2CacheInfo();

        public override L2PersistingWindowSpec ConfigureL2PersistingWindow(
            IntPtr hStream,
            IntPtr basePtr,
            long requestedBytes,
            float requestedHitRatio = 1.0f,
            L2ClampMode clampMode = L2ClampMode.ScaleHitRatio,
            int missProp = CuDriver.CU_ACCESS_PROPERTY_STREAMING) =>
            _ctx.ConfigureL2PersistingWindow(hStream, basePtr, requestedBytes, requestedHitRatio, clampMode, missProp);

        public override void ResetL2PersistingWindow(IntPtr hStream, bool resetContextLimit = true) =>
            _ctx.ResetL2PersistingWindow(hStream, resetContextLimit);

        public override void Dispose()
        {
            if (ownsContext) _ctx.Dispose();
        }
    }

    private sealed class HipGpuDriver(HipContext ctx, bool ownsContext) : NativeGpuDriver
    {
        private readonly HipContext _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));

        public override bool IsHip => true;
        public override GpuContext? CudaContext => null;
        public override IntPtr Handle => _ctx.Handle;
        public override string DeviceName => _ctx.DeviceName;
        public override string ArchString => _ctx.ArchString;
        public override ulong TotalVramBytes => _ctx.TotalVramBytes;
        public override int WarpSize => _ctx.WarpSize;
        public override int MultiprocessorCount => _ctx.MultiprocessorCount;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override void MakeCurrent() => _ctx.MakeCurrent();
        public override void Synchronize() => _ctx.Synchronize();
        public override IntPtr AllocateDevice(nuint bytes) => _ctx.AllocateDevice(bytes);
        public override void FreeDevice(IntPtr ptr) => _ctx.FreeDevice(ptr);
        public override void CopyToDevice(IntPtr dstDevice, IntPtr srcHost, nuint bytes) => _ctx.CopyToDevice(dstDevice, srcHost, bytes);
        public override void CopyToHost(IntPtr dstHost, IntPtr srcDevice, nuint bytes) => _ctx.CopyToHost(dstHost, srcDevice, bytes);
        public override (ulong FreeBytes, ulong TotalBytes) GetMemoryInfo() => _ctx.GetMemoryInfo();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override void Check(int res, string op) => HipDriver.Check(res, op);
        public override int ModuleLoadData(out IntPtr module, byte[] image) => HipDriver.ModuleLoadData(out module, image);
        public override int ModuleUnload(IntPtr hmod) => HipDriver.ModuleUnload(hmod);
        public override int ModuleGetFunction(out IntPtr hfunc, IntPtr hmod, string name) => HipDriver.ModuleGetFunction(out hfunc, hmod, name);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int LaunchKernel(IntPtr f, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint shmem, IntPtr stream, IntPtr kp, IntPtr extra) =>
            HipDriver.LaunchKernel(f, gx, gy, gz, bx, by, bz, shmem, stream, kp, extra);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemsetD8(IntPtr dst, byte uc, nuint count) => HipDriver.MemsetD8(dst, uc, count);
        public override int MemHostAlloc(out IntPtr pp, nuint bytesize, uint flags) => HipDriver.MemHostAlloc(out pp, bytesize, flags);
        public override int MemFreeHost(IntPtr p) => HipDriver.MemFreeHost(p);
        public override int MemcpyHtoD(IntPtr dst, IntPtr src, nuint bytes) => HipDriver.MemcpyHtoD(dst, src, bytes);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemcpyHtoDAsync(IntPtr dst, IntPtr src, nuint bytes, IntPtr stream) => HipDriver.MemcpyHtoDAsync(dst, src, bytes, stream);
        public override int MemcpyDtoH(IntPtr dst, IntPtr src, nuint bytes) => HipDriver.MemcpyDtoH(dst, src, bytes);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemcpyDtoHAsync(IntPtr dst, IntPtr src, nuint bytes, IntPtr stream) => HipDriver.MemcpyDtoHAsync(dst, src, bytes, stream);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemcpyDtoD(IntPtr dst, IntPtr src, nuint bytes) => HipDriver.MemcpyDtoD(dst, src, bytes);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int MemcpyDtoDAsync(IntPtr dst, IntPtr src, nuint bytes, IntPtr stream) => HipDriver.MemcpyDtoDAsync(dst, src, bytes, stream);

        public override int StreamCreate(out IntPtr phStream, uint flags) => HipDriver.StreamCreate(out phStream);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int StreamSynchronize(IntPtr hStream) => HipDriver.StreamSynchronize(hStream);
        public override int StreamDestroy(IntPtr hStream) => HipDriver.StreamDestroy(hStream);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int StreamWaitEvent(IntPtr hStream, IntPtr hEvent, uint flags) => HipDriver.StreamWaitEvent(hStream, hEvent, flags);

        public override int EventCreate(out IntPtr phEvent, uint flags) => HipDriver.EventCreateWithFlags(out phEvent, flags);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int EventRecord(IntPtr hEvent, IntPtr hStream) => HipDriver.EventRecord(hEvent, hStream);
        public override int EventSynchronize(IntPtr hEvent) => HipDriver.EventSynchronize(hEvent);
        public override int EventElapsedTime(out float pMilliseconds, IntPtr hStart, IntPtr hEnd) => HipDriver.EventElapsedTime(out pMilliseconds, hStart, hEnd);
        public override int EventDestroy(IntPtr hEvent) => HipDriver.EventDestroy(hEvent);

        public override int StreamBeginCapture(IntPtr hStream, uint mode) => HipDriver.StreamBeginCapture(hStream, mode);
        public override int StreamEndCapture(IntPtr hStream, out IntPtr phGraph) => HipDriver.StreamEndCapture(hStream, out phGraph);
        public override int GraphInstantiateWithFlags(out IntPtr phGraphExec, IntPtr hGraph, ulong flags) => HipDriver.GraphInstantiateWithFlags(out phGraphExec, hGraph, flags);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override int GraphLaunch(IntPtr hGraphExec, IntPtr hStream) => HipDriver.GraphLaunch(hGraphExec, hStream);
        public override int GraphExecDestroy(IntPtr hGraphExec) => HipDriver.GraphExecDestroy(hGraphExec);
        public override int GraphDestroy(IntPtr hGraph) => HipDriver.GraphDestroy(hGraph);

        public override void Dispose()
        {
            if (ownsContext) _ctx.Dispose();
        }
    }

    private sealed class MetalGpuDriver(MetalContext ctx, bool ownsContext) : NativeGpuDriver
    {
        private readonly MetalContext _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));

        public override bool IsHip => false;
        public override bool IsMetal => true;
        public override GpuContext? CudaContext => null;
        public override MetalContext? MetalContext => _ctx;
        public override IntPtr Handle => _ctx.Handle;
        public override string DeviceName => _ctx.DeviceName;
        public override string ArchString => _ctx.ArchString;
        public override ulong TotalVramBytes => _ctx.TotalVramBytes;
        public override int WarpSize => _ctx.WarpSize;
        public override int MultiprocessorCount => _ctx.MultiprocessorCount;

        public override void MakeCurrent() { }
        public override void Synchronize() => _ctx.Synchronize();
        public override IntPtr AllocateDevice(nuint bytes) => _ctx.AllocateDevice(bytes);
        public override void FreeDevice(IntPtr ptr) => _ctx.FreeDevice(ptr);
        public override void CopyToDevice(IntPtr dstDevice, IntPtr srcHost, nuint bytes) => _ctx.CopyToDevice(dstDevice, srcHost, bytes);
        public override void CopyToHost(IntPtr dstHost, IntPtr srcDevice, nuint bytes) => _ctx.CopyToHost(dstHost, srcDevice, bytes);
        public override (ulong FreeBytes, ulong TotalBytes) GetMemoryInfo() => _ctx.GetMemoryInfo();
        public override void Check(int res, string op)
        {
            if (res != 0) throw new InvalidOperationException($"{op} failed on Metal backend with code {res}.");
        }

        public override int ModuleLoadData(out IntPtr module, byte[] image)
        {
            try
            {
                string msl = System.Text.Encoding.UTF8.GetString(image);
                module = _ctx.CompileLibrary(msl);
                return module != IntPtr.Zero ? 0 : -1;
            }
            catch
            {
                module = IntPtr.Zero;
                return -1;
            }
        }

        public override int ModuleUnload(IntPtr hmod)
        {
            MetalDriver.ReleaseObject(hmod);
            return 0;
        }

        public override int ModuleGetFunction(out IntPtr hfunc, IntPtr hmod, string name)
        {
            try
            {
                hfunc = _ctx.CreatePipeline(hmod, name, out _, out _);
                return hfunc != IntPtr.Zero ? 0 : -1;
            }
            catch
            {
                hfunc = IntPtr.Zero;
                return -1;
            }
        }

        public override int LaunchKernel(IntPtr f, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint shmem, IntPtr stream, IntPtr kp, IntPtr extra) => -1;
        public override int MemsetD8(IntPtr dst, byte uc, nuint count) { _ctx.Memset(dst, uc, count); return 0; }
        public override int MemHostAlloc(out IntPtr pp, nuint bytesize, uint flags) { pp = _ctx.AllocateDevice(bytesize); return 0; }
        public override int MemFreeHost(IntPtr p) { _ctx.FreeDevice(p); return 0; }
        public override int MemcpyHtoD(IntPtr dst, IntPtr src, nuint bytes) { _ctx.CopyToDevice(dst, src, bytes); return 0; }
        public override int MemcpyHtoDAsync(IntPtr dst, IntPtr src, nuint bytes, IntPtr stream) { _ctx.CopyToDevice(dst, src, bytes); return 0; }
        public override int MemcpyDtoH(IntPtr dst, IntPtr src, nuint bytes) { _ctx.CopyToHost(dst, src, bytes); return 0; }
        public override int MemcpyDtoHAsync(IntPtr dst, IntPtr src, nuint bytes, IntPtr stream) { _ctx.CopyToHost(dst, src, bytes); return 0; }
        public override int MemcpyDtoD(IntPtr dst, IntPtr src, nuint bytes) { _ctx.CopyDeviceToDevice(dst, src, bytes); return 0; }
        public override int MemcpyDtoDAsync(IntPtr dst, IntPtr src, nuint bytes, IntPtr stream) { _ctx.CopyDeviceToDevice(dst, src, bytes); return 0; }
        public override int StreamCreate(out IntPtr phStream, uint flags) { phStream = _ctx.CommandQueueHandle; return 0; }
        public override int StreamSynchronize(IntPtr hStream) { _ctx.Synchronize(); return 0; }
        public override int StreamDestroy(IntPtr hStream) => 0;
        public override int StreamWaitEvent(IntPtr hStream, IntPtr hEvent, uint flags) => 0;
        public override int EventCreate(out IntPtr phEvent, uint flags) { phEvent = IntPtr.Zero; return 0; }
        public override int EventRecord(IntPtr hEvent, IntPtr hStream) => 0;
        public override int EventSynchronize(IntPtr hEvent) => 0;
        public override int EventElapsedTime(out float pMilliseconds, IntPtr hStart, IntPtr hEnd) { pMilliseconds = 0f; return 0; }
        public override int EventDestroy(IntPtr hEvent) => 0;
        public override int StreamBeginCapture(IntPtr hStream, uint mode) => -1;
        public override int StreamEndCapture(IntPtr hStream, out IntPtr phGraph) { phGraph = IntPtr.Zero; return -1; }
        public override int GraphInstantiateWithFlags(out IntPtr phGraphExec, IntPtr hGraph, ulong flags) { phGraphExec = IntPtr.Zero; return -1; }
        public override int GraphLaunch(IntPtr hGraphExec, IntPtr hStream) => -1;
        public override int GraphExecDestroy(IntPtr hGraphExec) => 0;
        public override int GraphDestroy(IntPtr hGraph) => 0;

        public override void Dispose()
        {
            if (ownsContext) _ctx.Dispose();
        }
    }
}
#pragma warning restore GLACIER_EXP001
