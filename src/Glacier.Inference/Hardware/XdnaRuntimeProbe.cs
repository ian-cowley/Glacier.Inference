namespace Glacier.Inference.Hardware;

using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Gpu;

/// <summary>
/// Stable ERT command completion states shared by AMD XRT and FastFlowLM v1.0.17 HRX/XRT runtimes.
/// </summary>
public enum XdnaErtCmdState : int
{
    New = 1,
    Queued = 2,
    Running = 3,
    Completed = 4,
    Error = 5,
    Abort = 6,
    Submitted = 7,
    Timeout = 8,
    NoResponse = 9,
    SkError = 10,
    SkCrashed = 11,
    Max = 12
}

/// <summary>
/// Native AMD XDNA / XDNA 2 NPU runtime readiness telemetry gathered via <c>xrt_coreutil.dll</c> /
/// <c>libxrt_coreutil.so.2</c> and (on Linux) <c>/dev/accel/accelN</c> <c>DRM_IOCTL_AMDXDNA_GET_INFO</c>.
/// </summary>
public sealed record XdnaRuntimeStatus(
    bool IsXrtLibraryLoaded,
    bool IsDeviceAccessible,
    string? XrtVersion,
    string? LinuxAieVersion,
    int LinuxAieColumns,
    int LinuxAieRows,
    string? LinuxFirmwareVersion,
    uint LinuxMpNpuClockMHz,
    uint LinuxHClockMHz,
    string Summary);

/// <summary>
/// Zero-dependency, Native AOT-compatible native runtime probe for AMD XDNA / XDNA 2 NPUs
/// (Windows <c>xrt_coreutil.dll</c> in System32 and Linux <c>libxrt_coreutil.so.2</c> + <c>/dev/accel/accelN</c>).
/// Degrades gracefully without throwing when XRT or NPU hardware is absent.
/// </summary>
public static unsafe partial class XdnaRuntimeProbe
{
    private const string XrtLib = "xrt_coreutil.dll";
    private const string LibC = "libc";

    public const uint DrmIoctlAmdXdnaGetInfo = 0xC0106447u; // _IOWR('d', 0x40 + 7, 16)
    private const uint ParamQueryAieMetadata = 1;
    private const uint ParamQueryAieVersion = 2;
    private const uint ParamQueryClockMetadata = 3;
    private const uint ParamQueryFirmwareVersion = 8;

    private static readonly Lazy<IntPtr> s_xrtHandle = new(() =>
    {
        NativeDriverResolver.EnsureRegistered();
        return NativeDriverResolver.TryLoadXrtLibrary(out IntPtr handle) ? handle : IntPtr.Zero;
    });

    /// <summary>
    /// FastFlowLM v1.0.17 <c>xrt::run</c> lifetime invariant: never close/destroy an XRT run handle
    /// while the command may still be in progress (including <see cref="XdnaErtCmdState.Timeout"/>).
    /// </summary>
    public static bool IsSafeToCloseRunHandle(XdnaErtCmdState state) => state is
        XdnaErtCmdState.Completed or
        XdnaErtCmdState.Error or
        XdnaErtCmdState.Abort or
        XdnaErtCmdState.SkError or
        XdnaErtCmdState.SkCrashed;

    /// <summary>
    /// Returns true if <c>xrt_coreutil.dll</c> / <c>libxrt_coreutil.so.2</c> is present and loadable.
    /// </summary>
    public static bool IsXrtLibraryLoaded()
    {
#if ANDROID
        return false;
#else
        return s_xrtHandle.Value != IntPtr.Zero;
#endif
    }

    /// <summary>
    /// Probes native XRT and (on Linux) <c>/dev/accel/accelN</c> <c>amdxdna</c> kernel driver status.
    /// Never throws when hardware or drivers are unavailable.
    /// </summary>
    public static XdnaRuntimeStatus Probe(uint deviceIndex = 0)
    {
#if ANDROID
        return new XdnaRuntimeStatus(false, false, null, null, 0, 0, null, 0, 0, "XRT unsupported on Android");
#else
        bool xrtLoaded = IsXrtLibraryLoaded();
        string? xrtVer = TryReadXrtVersion();

        bool deviceOpened = false;
        if (xrtLoaded)
        {
            try
            {
                IntPtr handle = XrtDeviceOpen(deviceIndex);
                if (handle != IntPtr.Zero)
                {
                    deviceOpened = true;
                    _ = XrtDeviceClose(handle);
                }
            }
            catch
            {
                deviceOpened = false;
            }
        }

        string? aieVer = null;
        int cols = 0;
        int rows = 0;
        string? fwVer = null;
        uint mpNpuMHz = 0;
        uint hClkMHz = 0;
        bool linuxAccelOk = false;

        if (OperatingSystem.IsLinux())
        {
            linuxAccelOk = TryProbeLinuxAccel(
                $"/dev/accel/accel{deviceIndex}",
                out aieVer,
                out cols,
                out rows,
                out fwVer,
                out mpNpuMHz,
                out hClkMHz);
        }

        bool accessible = deviceOpened || linuxAccelOk;
        var sb = new StringBuilder();
        sb.Append(xrtLoaded ? (xrtVer != null ? $"xrt={xrtVer}" : "xrt=loaded") : "xrt=absent");
        if (deviceOpened)
            sb.Append($", xrt_dev{deviceIndex}=ok");
        if (linuxAccelOk && aieVer != null)
            sb.Append($", aie={aieVer} ({cols}x{rows})");
        if (linuxAccelOk && fwVer != null)
            sb.Append($", fw={fwVer}");
        if (mpNpuMHz > 0)
            sb.Append($", mpnpu={mpNpuMHz}MHz");

        return new XdnaRuntimeStatus(
            IsXrtLibraryLoaded: xrtLoaded,
            IsDeviceAccessible: accessible,
            XrtVersion: xrtVer,
            LinuxAieVersion: aieVer,
            LinuxAieColumns: cols,
            LinuxAieRows: rows,
            LinuxFirmwareVersion: fwVer,
            LinuxMpNpuClockMHz: mpNpuMHz,
            LinuxHClockMHz: hClkMHz,
            Summary: sb.ToString());
#endif
    }

#if !ANDROID
    private static string? TryReadXrtVersion()
    {
        IntPtr handle = s_xrtHandle.Value;
        if (handle == IntPtr.Zero)
            return null;

        if (!NativeLibrary.TryGetExport(handle, "xrtVersionMajor", out _) ||
            !NativeLibrary.TryGetExport(handle, "xrtVersionMinor", out _))
        {
            return null;
        }

        try
        {
            uint major = XrtVersionMajor();
            uint minor = XrtVersionMinor();
            uint patch = NativeLibrary.TryGetExport(handle, "xrtVersionPatch", out _) ? XrtVersionPatch() : 0u;
            uint build = NativeLibrary.TryGetExport(handle, "xrtVersionBuild", out _) ? XrtVersionBuild() : 0u;
            return $"{major}.{minor}.{patch}.{build}";
        }
        catch
        {
            return null;
        }
    }

    private static bool TryProbeLinuxAccel(
        string devPath,
        out string? aieVersion,
        out int cols,
        out int rows,
        out string? fwVersion,
        out uint mpNpuMHz,
        out uint hClkMHz)
    {
        aieVersion = null;
        cols = 0;
        rows = 0;
        fwVersion = null;
        mpNpuMHz = 0;
        hClkMHz = 0;

        if (!OperatingSystem.IsLinux() || !File.Exists(devPath))
            return false;

        const int O_RDWR = 2;
        const int O_CLOEXEC = 0x80000;
        byte[] pathBytes = Encoding.UTF8.GetBytes(devPath + "\0");
        int fd;
        fixed (byte* pPath = pathBytes)
        {
            fd = LinuxOpen(pPath, O_RDWR | O_CLOEXEC);
        }

        if (fd < 0)
            return false;

        try
        {
            AmdXdnaAieMetadata meta = default;
            bool hasMeta = TryLinuxGetInfo(fd, ParamQueryAieMetadata, &meta, (uint)sizeof(AmdXdnaAieMetadata));
            AmdXdnaAieVersion ver = meta.Version;
            if (!hasMeta)
                _ = TryLinuxGetInfo(fd, ParamQueryAieVersion, &ver, (uint)sizeof(AmdXdnaAieVersion));

            AmdXdnaFirmwareVersion fw = default;
            bool hasFw = TryLinuxGetInfo(fd, ParamQueryFirmwareVersion, &fw, (uint)sizeof(AmdXdnaFirmwareVersion));

            AmdXdnaClockMetadata clocks = default;
            _ = TryLinuxGetInfo(fd, ParamQueryClockMetadata, &clocks, (uint)sizeof(AmdXdnaClockMetadata));

            if (!hasMeta && !hasFw && ver.Major == 0 && ver.Minor == 0)
                return false;

            aieVersion = $"{ver.Major}.{ver.Minor}";
            cols = meta.Cols;
            rows = meta.Rows;
            if (hasFw)
                fwVersion = $"{fw.Major}.{fw.Minor}.{fw.Patch}.{fw.Build}";
            mpNpuMHz = clocks.MpNpuClock.FreqMHz;
            hClkMHz = clocks.HClock.FreqMHz;
            return true;
        }
        finally
        {
            _ = LinuxClose(fd);
        }
    }

    private static bool TryLinuxGetInfo(int fd, uint param, void* buffer, uint size)
    {
        var req = new AmdXdnaDrmGetInfo
        {
            Param = param,
            BufferSize = size,
            Buffer = (ulong)(nuint)buffer
        };
        return LinuxIoctl(fd, DrmIoctlAmdXdnaGetInfo, &req) == 0;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AmdXdnaDrmGetInfo
    {
        public uint Param;
        public uint BufferSize;
        public ulong Buffer;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AmdXdnaAieVersion
    {
        public uint Major;
        public uint Minor;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AmdXdnaAieTileMetadata
    {
        public ushort RowCount;
        public ushort RowStart;
        public ushort DmaChannelCount;
        public ushort LockCount;
        public ushort EventRegCount;
        public ushort Pad0;
        public ushort Pad1;
        public ushort Pad2;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AmdXdnaAieMetadata
    {
        public uint ColSize;
        public ushort Cols;
        public ushort Rows;
        public AmdXdnaAieVersion Version;
        public AmdXdnaAieTileMetadata Core;
        public AmdXdnaAieTileMetadata Mem;
        public AmdXdnaAieTileMetadata Shim;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AmdXdnaClock
    {
        public fixed byte Name[16];
        public uint FreqMHz;
        public uint Pad;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AmdXdnaClockMetadata
    {
        public AmdXdnaClock MpNpuClock;
        public AmdXdnaClock HClock;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AmdXdnaFirmwareVersion
    {
        public uint Major;
        public uint Minor;
        public uint Patch;
        public uint Build;
    }

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionMajor")]
    private static partial uint XrtVersionMajor();

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionMinor")]
    private static partial uint XrtVersionMinor();

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionPatch")]
    private static partial uint XrtVersionPatch();

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionBuild")]
    private static partial uint XrtVersionBuild();

    [LibraryImport(XrtLib, EntryPoint = "xrtDeviceOpen")]
    private static partial IntPtr XrtDeviceOpen(uint index);

    [LibraryImport(XrtLib, EntryPoint = "xrtDeviceClose")]
    private static partial int XrtDeviceClose(IntPtr deviceHandle);

    [LibraryImport(LibC, EntryPoint = "open", SetLastError = true)]
    private static partial int LinuxOpen(byte* pathname, int flags);

    [LibraryImport(LibC, EntryPoint = "close", SetLastError = true)]
    private static partial int LinuxClose(int fd);

    [LibraryImport(LibC, EntryPoint = "ioctl", SetLastError = true)]
    private static partial int LinuxIoctl(int fd, nuint request, void* argp);
#endif
}
