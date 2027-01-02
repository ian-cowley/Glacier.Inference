// <copyright file="MetalDriver.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Text;

/// <summary>
/// Metal 3D grid dimensions matching native <c>MTLSize</c> (<c>NSUInteger width, height, depth</c>).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct MetalSize(nuint Width, nuint Height, nuint Depth)
{
    public static MetalSize Create1D(nuint width) => new(width, 1, 1);
    public static MetalSize Create2D(nuint width, nuint height) => new(width, height, 1);
}

/// <summary>
/// Apple Metal GPU family enum values matching <c>MTLGPUFamily</c> (<c>NSInteger</c>) in macOS 27.3 <c>MTLDevice.h</c>.
/// </summary>
public enum MetalGpuFamily : long
{
    Unknown = 0,
    Apple7 = 1007,  // M1 / A14
    Apple8 = 1008,  // M2 / A15 / A16
    Apple9 = 1009,  // M3 / M4 / A17 Pro / A18
    Apple10 = 1010, // M5
    Apple11 = 1011, // M6 (macOS 27.3 SDK verified)
    Common3 = 3003,
    Metal3 = 5001,
    Metal4 = 5002
}

/// <summary>
/// Pure C# Native AOT <see cref="LibraryImportAttribute"/> bindings for the Apple Objective-C runtime
/// (<c>/usr/lib/libobjc.A.dylib</c>) and Metal framework (<c>/System/Library/Frameworks/Metal.framework/Metal</c>).
/// Strictly isolated behind <c>OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()</c> and
/// <see cref="MethodImplOptions.NoInlining"/> so non-Apple hosts never touch Apple dylibs.
/// </summary>
public static unsafe partial class MetalDriver
{
    private const string LibObjc = "/usr/lib/libobjc.A.dylib";
    private const string LibSystem = "/usr/lib/libSystem.B.dylib";
    private const string MetalFramework = "/System/Library/Frameworks/Metal.framework/Metal";
    private const nuint StorageModeShared = 0;
    private const int HostVmInfo64 = 4;
    private const uint HostVmInfo64CountMacOs27 = 104;
    private const uint HostVmInfo64CountLegacy = 38;

    // macOS Mach / Sysctl (memory pressure telemetry; never touched on non-macOS)
    [SupportedOSPlatform("macos")]
    [LibraryImport(LibSystem, EntryPoint = "mach_host_self")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial uint MachHostSelfNative();

    [SupportedOSPlatform("macos")]
    [LibraryImport(LibSystem, EntryPoint = "mach_task_self")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial uint MachTaskSelfNative();

    [SupportedOSPlatform("macos")]
    [LibraryImport(LibSystem, EntryPoint = "mach_port_deallocate")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial int MachPortDeallocateNative(uint task, uint name);

    [SupportedOSPlatform("macos")]
    [LibraryImport(LibSystem, EntryPoint = "host_statistics64")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial int HostStatistics64Native(uint host, int flavor, uint* info, ref uint count);

    [SupportedOSPlatform("macos")]
    [LibraryImport(LibSystem, EntryPoint = "sysctlbyname", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial int SysctlByNameNative(string name, out ulong oldp, ref nuint oldlenp, IntPtr newp, nuint newlen);

    // Objective-C Runtime
    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_getClass", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr ObjcGetClassNative(string className);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "sel_registerName", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr SelRegisterNameNative(string selectorName);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_retain")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr ObjcRetainNative(IntPtr obj);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_release")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void ObjcReleaseNative(IntPtr obj);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_autoreleasePoolPush")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr AutoreleasePoolPushNative();

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_autoreleasePoolPop")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void AutoreleasePoolPopNative(IntPtr pool);

    // Typed non-variadic objc_msgSend trampolines (AAPCS64 safe)
    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void_IntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void_NUInt(IntPtr receiver, IntPtr selector, nuint arg1);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void_IntPtr_NUInt_NUInt(IntPtr receiver, IntPtr selector, IntPtr arg1, nuint arg2, nuint arg3);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void_MetalSize_MetalSize(IntPtr receiver, IntPtr selector, MetalSize arg1, MetalSize arg2);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_IntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_NUInt(IntPtr receiver, IntPtr selector, nuint arg1);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_NUInt_NUInt(IntPtr receiver, IntPtr selector, nuint arg1, nuint arg2);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_IntPtr_NUInt_NUInt_IntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1, nuint arg2, nuint arg3, IntPtr arg4);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_IntPtr_RefIntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1, ref IntPtr arg2);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_IntPtr_IntPtr_RefIntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1, IntPtr arg2, ref IntPtr arg3);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial nuint MsgSend_NUInt(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial ulong MsgSend_UInt64(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial byte MsgSend_Byte(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial byte MsgSend_Byte_NInt(IntPtr receiver, IntPtr selector, nint arg1);

    // Metal Framework
    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(MetalFramework, EntryPoint = "MTLCreateSystemDefaultDevice")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MTLCreateSystemDefaultDeviceNative();

    [SupportedOSPlatform("macos")]
    [LibraryImport(MetalFramework, EntryPoint = "MTLCopyAllDevices")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MTLCopyAllDevicesNative();

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    private static class AppleSelectors
    {
        public static readonly IntPtr Count = SelRegisterNameNative("count");
        public static readonly IntPtr ObjectAtIndex = SelRegisterNameNative("objectAtIndex:");
        public static readonly IntPtr Name = SelRegisterNameNative("name");
        public static readonly IntPtr HasUnifiedMemory = SelRegisterNameNative("hasUnifiedMemory");
        public static readonly IntPtr RecommendedMaxWorkingSetSize = SelRegisterNameNative("recommendedMaxWorkingSetSize");
        public static readonly IntPtr CurrentAllocatedSize = SelRegisterNameNative("currentAllocatedSize");
        public static readonly IntPtr SupportsFamily = SelRegisterNameNative("supportsFamily:");
        public static readonly IntPtr NewCommandQueue = SelRegisterNameNative("newCommandQueue");
        public static readonly IntPtr NewBufferWithLengthOptions = SelRegisterNameNative("newBufferWithLength:options:");
        public static readonly IntPtr NewBufferWithBytesNoCopyLengthOptionsDeallocator = SelRegisterNameNative("newBufferWithBytesNoCopy:length:options:deallocator:");
        public static readonly IntPtr MaxBufferLength = SelRegisterNameNative("maxBufferLength");
        public static readonly IntPtr Contents = SelRegisterNameNative("contents");
        public static readonly IntPtr NewLibraryWithSourceOptionsError = SelRegisterNameNative("newLibraryWithSource:options:error:");
        public static readonly IntPtr LocalizedDescription = SelRegisterNameNative("localizedDescription");
        public static readonly IntPtr NewFunctionWithName = SelRegisterNameNative("newFunctionWithName:");
        public static readonly IntPtr NewComputePipelineStateWithFunctionError = SelRegisterNameNative("newComputePipelineStateWithFunction:error:");
        public static readonly IntPtr MaxTotalThreadsPerThreadgroup = SelRegisterNameNative("maxTotalThreadsPerThreadgroup");
        public static readonly IntPtr ThreadExecutionWidth = SelRegisterNameNative("threadExecutionWidth");
        public static readonly IntPtr CommandBuffer = SelRegisterNameNative("commandBuffer");
        public static readonly IntPtr ComputeCommandEncoder = SelRegisterNameNative("computeCommandEncoder");
        public static readonly IntPtr SetComputePipelineState = SelRegisterNameNative("setComputePipelineState:");
        public static readonly IntPtr SetBufferOffsetAtIndex = SelRegisterNameNative("setBuffer:offset:atIndex:");
        public static readonly IntPtr SetBytesLengthAtIndex = SelRegisterNameNative("setBytes:length:atIndex:");
        public static readonly IntPtr DispatchThreadgroupsThreadsPerThreadgroup = SelRegisterNameNative("dispatchThreadgroups:threadsPerThreadgroup:");
        public static readonly IntPtr EndEncoding = SelRegisterNameNative("endEncoding");
        public static readonly IntPtr Commit = SelRegisterNameNative("commit");
        public static readonly IntPtr WaitUntilCompleted = SelRegisterNameNative("waitUntilCompleted");
        public static readonly IntPtr Status = SelRegisterNameNative("status");
        public static readonly IntPtr Error = SelRegisterNameNative("error");
        public static readonly IntPtr StringWithUtf8String = SelRegisterNameNative("stringWithUTF8String:");
        public static readonly IntPtr Utf8String = SelRegisterNameNative("UTF8String");
        public static readonly IntPtr Alloc = SelRegisterNameNative("alloc");
        public static readonly IntPtr Init = SelRegisterNameNative("init");
        public static readonly IntPtr SetLanguageVersion = SelRegisterNameNative("setLanguageVersion:");
        public static readonly IntPtr NsStringClass = ObjcGetClassNative("NSString");
        public static readonly IntPtr MtlCompileOptionsClass = ObjcGetClassNative("MTLCompileOptions");
    }

    public const nuint LanguageVersion3_2 = (3u << 16) + 2u;
    public const nuint LanguageVersion4_0 = 4u << 16;
    public const nuint LanguageVersion4_1 = (4u << 16) + 1u;

    private static readonly Lazy<bool> s_isAvailable = new(ProbeAvailability);

    public static bool IsAvailable() => s_isAvailable.Value;

    private static bool ProbeAvailability()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
            return false;
        return ProbeAvailabilityApple();
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool ProbeAvailabilityApple()
    {
        try
        {
            if (!NativeLibrary.TryLoad(LibObjc, out IntPtr hObjc) || hObjc == IntPtr.Zero)
                return false;
            if (!NativeLibrary.TryLoad(MetalFramework, out IntPtr hMetal) || hMetal == IntPtr.Zero)
                return false;
            IntPtr dev = MTLCreateSystemDefaultDeviceNative();
            if (dev == IntPtr.Zero)
                return false;
            ObjcReleaseNative(dev);
            return true;
        }
        catch
        {
            return false;
        }
    }

    public static int GetDeviceCount()
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetDeviceCountApple();
        return 0;
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int GetDeviceCountApple()
    {
        if (!IsAvailable()) return 0;
        if (OperatingSystem.IsMacOS())
        {
            IntPtr pool = AutoreleasePoolPushNative();
            IntPtr devices = IntPtr.Zero;
            try
            {
                devices = MTLCopyAllDevicesNative();
                if (devices != IntPtr.Zero)
                    return (int)MsgSend_NUInt(devices, AppleSelectors.Count);
            }
            finally
            {
                if (devices != IntPtr.Zero) ObjcReleaseNative(devices);
                AutoreleasePoolPopNative(pool);
            }
        }
        IntPtr defDev = MTLCreateSystemDefaultDeviceNative();
        if (defDev == IntPtr.Zero) return 0;
        ObjcReleaseNative(defDev);
        return 1;
    }

    public static IntPtr CreateDevice(int deviceIndex = 0)
    {
        if (deviceIndex < 0) throw new ArgumentOutOfRangeException(nameof(deviceIndex));
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return CreateDeviceApple(deviceIndex);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreateDeviceApple(int deviceIndex)
    {
        if (OperatingSystem.IsMacOS())
        {
            IntPtr pool = AutoreleasePoolPushNative();
            IntPtr devices = IntPtr.Zero;
            try
            {
                devices = MTLCopyAllDevicesNative();
                if (devices != IntPtr.Zero)
                {
                    nuint count = MsgSend_NUInt(devices, AppleSelectors.Count);
                    if ((nuint)deviceIndex >= count)
                        throw new ArgumentOutOfRangeException(nameof(deviceIndex), $"Metal device index {deviceIndex} out of range (count={count}).");
                    IntPtr borrowed = MsgSend_IntPtr_NUInt(devices, AppleSelectors.ObjectAtIndex, (nuint)deviceIndex);
                    if (borrowed != IntPtr.Zero)
                        return ObjcRetainNative(borrowed);
                }
            }
            finally
            {
                if (devices != IntPtr.Zero) ObjcReleaseNative(devices);
                AutoreleasePoolPopNative(pool);
            }
        }

        if (deviceIndex != 0)
            throw new ArgumentOutOfRangeException(nameof(deviceIndex), "Only device index 0 is supported.");
        IntPtr dev = MTLCreateSystemDefaultDeviceNative();
        if (dev == IntPtr.Zero)
            throw new PlatformNotSupportedException("MTLCreateSystemDefaultDevice returned null.");
        return dev;
    }

    public static void ReleaseObject(IntPtr handle)
    {
        if (handle == IntPtr.Zero) return;
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            ReleaseApple(handle);
    }

    public static string GetDeviceName(IntPtr device)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetDeviceNameApple(device);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static bool HasUnifiedMemory(IntPtr device)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return HasUnifiedMemoryApple(device);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static ulong GetRecommendedMaxWorkingSetSize(IntPtr device)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetRecommendedMaxWorkingSetSizeApple(device);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static ulong GetCurrentAllocatedSize(IntPtr device)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetCurrentAllocatedSizeApple(device);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    /// <summary>
    /// Queries live macOS unified memory pressure via Mach <c>host_statistics64(HOST_VM_INFO64)</c>.
    /// Returns <c>false</c> cleanly on non-macOS hosts without touching Apple dylibs.
    /// </summary>
    public static bool TryGetMacOsMemoryPressure(out ulong availableBytes, out ulong wiredBytes, out ulong totalPhysicalBytes)
    {
        availableBytes = 0;
        wiredBytes = 0;
        totalPhysicalBytes = 0;
        if (!OperatingSystem.IsMacOS())
            return false;
        return TryGetMacOsMemoryPressureApple(out availableBytes, out wiredBytes, out totalPhysicalBytes);
    }

    public static bool SupportsFamily(IntPtr device, MetalGpuFamily family)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return SupportsFamilyApple(device, family);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static IntPtr CreateCommandQueue(IntPtr device)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return CreateCommandQueueApple(device);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static nuint GetPageSize()
    {
        int ps = Environment.SystemPageSize;
        return (nuint)(ps >= 4096 ? ps : 4096);
    }

    public static ulong GetMaxBufferLength(IntPtr device)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetMaxBufferLengthApple(device);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static IntPtr CreateSharedBuffer(IntPtr device, nuint byteLength)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return CreateSharedBufferApple(device, byteLength);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    /// <summary>
    /// Wraps an existing page-aligned host/mmap memory range as a zero-copy
    /// <c>MTLResourceStorageModeShared</c> <c>id&lt;MTLBuffer&gt;</c> with <c>deallocator: nil</c>.
    /// The caller must keep the backing memory alive until the returned buffer handle is released.
    /// Returns <see cref="IntPtr.Zero"/> if the pointer/length is not page-aligned or Metal rejects the mapping.
    /// </summary>
    public static IntPtr CreateBufferNoCopy(IntPtr device, IntPtr pageAlignedPtr, nuint byteLength)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return CreateBufferNoCopyApple(device, pageAlignedPtr, byteLength);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static IntPtr GetBufferContents(IntPtr buffer)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetBufferContentsApple(buffer);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static IntPtr CompileLibrary(IntPtr device, string mslSource, out string? errorMessage, nuint languageVersion = 0)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return CompileLibraryApple(device, mslSource, languageVersion, out errorMessage);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static IntPtr GetFunction(IntPtr library, string functionName)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetFunctionApple(library, functionName);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static IntPtr CreateComputePipelineState(IntPtr device, IntPtr function, out string? errorMessage)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return CreateComputePipelineStateApple(device, function, out errorMessage);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static nuint GetMaxTotalThreadsPerThreadgroup(IntPtr pso)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetMaxTotalThreadsApple(pso);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static nuint GetThreadExecutionWidth(IntPtr pso)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetThreadExecutionWidthApple(pso);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static IntPtr CreateCommandBuffer(IntPtr queue)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return CreateCommandBufferApple(queue);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static IntPtr CreateComputeCommandEncoder(IntPtr cmdBuf)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return CreateComputeEncoderApple(cmdBuf);
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static void SetComputePipelineState(IntPtr encoder, IntPtr pso)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            SetPipelineApple(encoder, pso);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static void SetBuffer(IntPtr encoder, IntPtr buffer, nuint offset, nuint index)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            SetBufferApple(encoder, buffer, offset, index);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static void SetBytes(IntPtr encoder, ReadOnlySpan<byte> data, nuint index)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            if (data.Length > 4096)
                throw new ArgumentOutOfRangeException(nameof(data), "Metal setBytes inline buffer cannot exceed 4096 bytes.");
            SetBytesApple(encoder, data, index);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static void DispatchThreadgroups(IntPtr encoder, MetalSize groups, MetalSize threadsPerGroup)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            DispatchThreadgroupsApple(encoder, groups, threadsPerGroup);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static void EndEncoding(IntPtr encoder)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            EndEncodingApple(encoder);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static void Commit(IntPtr cmdBuf)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            CommitApple(cmdBuf);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    public static void WaitUntilCompleted(IntPtr cmdBuf)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            WaitUntilCompletedApple(cmdBuf);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    internal static void EncodeCompute(
        IntPtr encoder,
        IntPtr pso,
        MetalSize groups,
        MetalSize threadsPerGroup,
        ReadOnlySpan<(IntPtr Buffer, nuint Offset, nuint Index)> bindings,
        ReadOnlySpan<byte> inlineBytes,
        nuint inlineIndex)
    {
        if (inlineBytes.Length > 4096)
            throw new ArgumentOutOfRangeException(nameof(inlineBytes), "Metal setBytes inline buffer cannot exceed 4096 bytes.");
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            EncodeComputeApple(encoder, pso, groups, threadsPerGroup, bindings, inlineBytes, inlineIndex);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    internal static void FinishCommandBuffer(IntPtr cmdBuf, IntPtr encoder)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            FinishCommandBufferApple(cmdBuf, encoder);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    internal static void CommitCommandBufferAsync(IntPtr cmdBuf, IntPtr encoder)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            CommitCommandBufferAsyncApple(cmdBuf, encoder);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    internal static void WaitAndCheckCommandBuffer(IntPtr cmdBuf)
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            WaitAndCheckCommandBufferApple(cmdBuf);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    internal static void DispatchComputeSync(
        IntPtr queue,
        IntPtr pso,
        MetalSize groups,
        MetalSize threadsPerGroup,
        ReadOnlySpan<(IntPtr Buffer, nuint Offset, nuint Index)> bindings,
        ReadOnlySpan<byte> inlineBytes,
        nuint inlineIndex)
    {
        if (inlineBytes.Length > 4096)
            throw new ArgumentOutOfRangeException(nameof(inlineBytes), "Metal setBytes inline buffer cannot exceed 4096 bytes.");
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            DispatchComputeSyncApple(queue, pso, groups, threadsPerGroup, bindings, inlineBytes, inlineIndex);
            return;
        }
        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void EncodeComputeApple(
        IntPtr enc,
        IntPtr pso,
        MetalSize groups,
        MetalSize threadsPerGroup,
        ReadOnlySpan<(IntPtr Buffer, nuint Offset, nuint Index)> bindings,
        ReadOnlySpan<byte> inlineBytes,
        nuint inlineIndex)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            MsgSend_Void_IntPtr(enc, AppleSelectors.SetComputePipelineState, pso);
            for (int i = 0; i < bindings.Length; i++)
            {
                var (buf, off, idx) = bindings[i];
                MsgSend_Void_IntPtr_NUInt_NUInt(enc, AppleSelectors.SetBufferOffsetAtIndex, buf, off, idx);
            }
            if (!inlineBytes.IsEmpty)
            {
                fixed (byte* p = inlineBytes)
                    MsgSend_Void_IntPtr_NUInt_NUInt(enc, AppleSelectors.SetBytesLengthAtIndex, (IntPtr)p, (nuint)inlineBytes.Length, inlineIndex);
            }
            MsgSend_Void_MetalSize_MetalSize(enc, AppleSelectors.DispatchThreadgroupsThreadsPerThreadgroup, groups, threadsPerGroup);
        }
        finally
        {
            AutoreleasePoolPopNative(pool);
        }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void FinishCommandBufferApple(IntPtr cb, IntPtr enc)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            MsgSend_Void(enc, AppleSelectors.EndEncoding);
            MsgSend_Void(cb, AppleSelectors.Commit);
            MsgSend_Void(cb, AppleSelectors.WaitUntilCompleted);
            ThrowIfCommandBufferFailed(cb);
        }
        finally
        {
            AutoreleasePoolPopNative(pool);
        }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void CommitCommandBufferAsyncApple(IntPtr cb, IntPtr enc)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            MsgSend_Void(enc, AppleSelectors.EndEncoding);
            MsgSend_Void(cb, AppleSelectors.Commit);
        }
        finally
        {
            AutoreleasePoolPopNative(pool);
        }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void WaitAndCheckCommandBufferApple(IntPtr cb)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            MsgSend_Void(cb, AppleSelectors.WaitUntilCompleted);
            ThrowIfCommandBufferFailed(cb);
        }
        finally
        {
            AutoreleasePoolPopNative(pool);
        }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowIfCommandBufferFailed(IntPtr cb)
    {
        // MTLCommandBufferStatusError == 5
        nuint status = MsgSend_NUInt(cb, AppleSelectors.Status);
        if (status == 5)
        {
            string? errDesc = null;
            IntPtr nsErr = MsgSend_IntPtr(cb, AppleSelectors.Error);
            if (nsErr != IntPtr.Zero)
            {
                IntPtr desc = MsgSend_IntPtr(nsErr, AppleSelectors.LocalizedDescription);
                errDesc = ReadNsString(desc);
            }
            throw new InvalidOperationException($"Metal command buffer execution failed (status=Error): {errDesc ?? "unknown GPU fault"}");
        }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchComputeSyncApple(
        IntPtr queue,
        IntPtr pso,
        MetalSize groups,
        MetalSize threadsPerGroup,
        ReadOnlySpan<(IntPtr Buffer, nuint Offset, nuint Index)> bindings,
        ReadOnlySpan<byte> inlineBytes,
        nuint inlineIndex)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        IntPtr enc = IntPtr.Zero;
        bool ended = false;
        try
        {
            IntPtr cb = MsgSend_IntPtr(queue, AppleSelectors.CommandBuffer);
            if (cb == IntPtr.Zero) throw new InvalidOperationException("Failed to create MTLCommandBuffer.");
            enc = MsgSend_IntPtr(cb, AppleSelectors.ComputeCommandEncoder);
            if (enc == IntPtr.Zero) throw new InvalidOperationException("Failed to create MTLComputeCommandEncoder.");

            MsgSend_Void_IntPtr(enc, AppleSelectors.SetComputePipelineState, pso);
            for (int i = 0; i < bindings.Length; i++)
            {
                var (buf, off, idx) = bindings[i];
                MsgSend_Void_IntPtr_NUInt_NUInt(enc, AppleSelectors.SetBufferOffsetAtIndex, buf, off, idx);
            }
            if (!inlineBytes.IsEmpty)
            {
                fixed (byte* p = inlineBytes)
                    MsgSend_Void_IntPtr_NUInt_NUInt(enc, AppleSelectors.SetBytesLengthAtIndex, (IntPtr)p, (nuint)inlineBytes.Length, inlineIndex);
            }
            MsgSend_Void_MetalSize_MetalSize(enc, AppleSelectors.DispatchThreadgroupsThreadsPerThreadgroup, groups, threadsPerGroup);
            MsgSend_Void(enc, AppleSelectors.EndEncoding);
            ended = true;

            MsgSend_Void(cb, AppleSelectors.Commit);
            MsgSend_Void(cb, AppleSelectors.WaitUntilCompleted);
            ThrowIfCommandBufferFailed(cb);
        }
        finally
        {
            if (enc != IntPtr.Zero && !ended)
            {
                try { MsgSend_Void(enc, AppleSelectors.EndEncoding); }
                catch { /* Best-effort cleanup before popping pool */ }
            }
            AutoreleasePoolPopNative(pool);
        }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void ReleaseApple(IntPtr h) => ObjcReleaseNative(h);

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static string GetDeviceNameApple(IntPtr device)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            IntPtr nsName = MsgSend_IntPtr(device, AppleSelectors.Name);
            return ReadNsString(nsName) ?? "Apple Metal GPU";
        }
        finally { AutoreleasePoolPopNative(pool); }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static bool HasUnifiedMemoryApple(IntPtr device) =>
        MsgSend_Byte(device, AppleSelectors.HasUnifiedMemory) != 0;

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static ulong GetRecommendedMaxWorkingSetSizeApple(IntPtr device) =>
        MsgSend_UInt64(device, AppleSelectors.RecommendedMaxWorkingSetSize);

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static ulong GetCurrentAllocatedSizeApple(IntPtr device) =>
        MsgSend_UInt64(device, AppleSelectors.CurrentAllocatedSize);

    [SupportedOSPlatform("macos"), MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryGetMacOsMemoryPressureApple(out ulong availableBytes, out ulong wiredBytes, out ulong totalPhysicalBytes)
    {
        availableBytes = 0;
        wiredBytes = 0;
        totalPhysicalBytes = 0;
        uint host = 0;
        try
        {
            host = MachHostSelfNative();
            if (host == 0) return false;

            // macOS 27.3+ ARM64: sizeof(vm_statistics64_data_t) == 416 (104 uint words);
            // older macOS: 152 (38 uint words). Leading field offsets are identical:
            // [0]=free, [1]=active, [2]=inactive, [3]=wire, [22]=purgeable, [23]=speculative.
            uint* buf = stackalloc uint[128];
            uint count = HostVmInfo64CountMacOs27;
            if (HostStatistics64Native(host, HostVmInfo64, buf, ref count) != 0)
            {
                count = HostVmInfo64CountLegacy;
                if (HostStatistics64Native(host, HostVmInfo64, buf, ref count) != 0)
                    return false;
            }
            if (count < 24)
                return false;

            ulong pageSize = (ulong)GetPageSize();
            ulong availPages = (ulong)buf[0] + buf[2] + buf[23] + buf[22];
            availableBytes = availPages * pageSize;
            wiredBytes = (ulong)buf[3] * pageSize;

            nuint len = (nuint)sizeof(ulong);
            if (SysctlByNameNative("hw.memsize", out ulong memSize, ref len, IntPtr.Zero, 0) == 0 && memSize > 0)
                totalPhysicalBytes = memSize;
            else
                totalPhysicalBytes = (ulong)GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;

            return true;
        }
        catch
        {
            return false;
        }
        finally
        {
            if (host != 0)
            {
                try { _ = MachPortDeallocateNative(MachTaskSelfNative(), host); }
                catch { /* Best-effort port release */ }
            }
        }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static bool SupportsFamilyApple(IntPtr device, MetalGpuFamily family) =>
        MsgSend_Byte_NInt(device, AppleSelectors.SupportsFamily, (nint)family) != 0;

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreateCommandQueueApple(IntPtr device)
    {
        IntPtr q = MsgSend_IntPtr(device, AppleSelectors.NewCommandQueue);
        if (q == IntPtr.Zero) throw new InvalidOperationException("Failed to create MTLCommandQueue.");
        return q;
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static ulong GetMaxBufferLengthApple(IntPtr device) =>
        MsgSend_UInt64(device, AppleSelectors.MaxBufferLength);

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreateSharedBufferApple(IntPtr device, nuint byteLength)
    {
        nuint len = byteLength < 16 ? 16 : byteLength;
        IntPtr buf = MsgSend_IntPtr_NUInt_NUInt(device, AppleSelectors.NewBufferWithLengthOptions, len, StorageModeShared);
        if (buf == IntPtr.Zero) throw new OutOfMemoryException($"Metal newBufferWithLength:{len} failed.");
        return buf;
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreateBufferNoCopyApple(IntPtr device, IntPtr pageAlignedPtr, nuint byteLength)
    {
        if (pageAlignedPtr == IntPtr.Zero || byteLength == 0)
            return IntPtr.Zero;
        nuint pageSize = GetPageSize();
        if (((nuint)pageAlignedPtr & (pageSize - 1)) != 0 || (byteLength & (pageSize - 1)) != 0)
            return IntPtr.Zero;

        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            return MsgSend_IntPtr_IntPtr_NUInt_NUInt_IntPtr(
                device,
                AppleSelectors.NewBufferWithBytesNoCopyLengthOptionsDeallocator,
                pageAlignedPtr,
                byteLength,
                StorageModeShared,
                IntPtr.Zero);
        }
        finally { AutoreleasePoolPopNative(pool); }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr GetBufferContentsApple(IntPtr buffer) =>
        MsgSend_IntPtr(buffer, AppleSelectors.Contents);

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CompileLibraryApple(IntPtr device, string mslSource, nuint languageVersion, out string? errorMessage)
    {
        errorMessage = null;
        IntPtr pool = AutoreleasePoolPushNative();
        IntPtr opts = IntPtr.Zero;
        try
        {
            IntPtr nsSrc = CreateNsString(mslSource);
            if (languageVersion != 0 && AppleSelectors.MtlCompileOptionsClass != IntPtr.Zero)
            {
                IntPtr raw = MsgSend_IntPtr(AppleSelectors.MtlCompileOptionsClass, AppleSelectors.Alloc);
                if (raw != IntPtr.Zero)
                {
                    opts = MsgSend_IntPtr(raw, AppleSelectors.Init);
                    if (opts != IntPtr.Zero)
                        MsgSend_Void_NUInt(opts, AppleSelectors.SetLanguageVersion, languageVersion);
                }
            }
            IntPtr nsErr = IntPtr.Zero;
            IntPtr lib = MsgSend_IntPtr_IntPtr_IntPtr_RefIntPtr(
                device,
                AppleSelectors.NewLibraryWithSourceOptionsError,
                nsSrc,
                opts,
                ref nsErr);
            if (nsErr != IntPtr.Zero)
            {
                IntPtr desc = MsgSend_IntPtr(nsErr, AppleSelectors.LocalizedDescription);
                errorMessage = ReadNsString(desc);
            }
            return lib;
        }
        finally
        {
            if (opts != IntPtr.Zero) ObjcReleaseNative(opts);
            AutoreleasePoolPopNative(pool);
        }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr GetFunctionApple(IntPtr library, string name)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            IntPtr nsName = CreateNsString(name);
            return MsgSend_IntPtr_IntPtr(library, AppleSelectors.NewFunctionWithName, nsName);
        }
        finally { AutoreleasePoolPopNative(pool); }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreateComputePipelineStateApple(IntPtr device, IntPtr function, out string? errorMessage)
    {
        errorMessage = null;
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            IntPtr nsErr = IntPtr.Zero;
            IntPtr pso = MsgSend_IntPtr_IntPtr_RefIntPtr(
                device,
                AppleSelectors.NewComputePipelineStateWithFunctionError,
                function,
                ref nsErr);
            if (nsErr != IntPtr.Zero)
            {
                IntPtr desc = MsgSend_IntPtr(nsErr, AppleSelectors.LocalizedDescription);
                errorMessage = ReadNsString(desc);
            }
            return pso;
        }
        finally { AutoreleasePoolPopNative(pool); }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static nuint GetMaxTotalThreadsApple(IntPtr pso) =>
        MsgSend_NUInt(pso, AppleSelectors.MaxTotalThreadsPerThreadgroup);

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static nuint GetThreadExecutionWidthApple(IntPtr pso) =>
        MsgSend_NUInt(pso, AppleSelectors.ThreadExecutionWidth);

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreateCommandBufferApple(IntPtr queue)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            IntPtr cb = MsgSend_IntPtr(queue, AppleSelectors.CommandBuffer);
            if (cb == IntPtr.Zero) throw new InvalidOperationException("Failed to create MTLCommandBuffer.");
            return ObjcRetainNative(cb);
        }
        finally { AutoreleasePoolPopNative(pool); }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreateComputeEncoderApple(IntPtr cmdBuf)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            IntPtr enc = MsgSend_IntPtr(cmdBuf, AppleSelectors.ComputeCommandEncoder);
            if (enc == IntPtr.Zero) throw new InvalidOperationException("Failed to create MTLComputeCommandEncoder.");
            return ObjcRetainNative(enc);
        }
        finally { AutoreleasePoolPopNative(pool); }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void SetPipelineApple(IntPtr enc, IntPtr pso) =>
        MsgSend_Void_IntPtr(enc, AppleSelectors.SetComputePipelineState, pso);

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void SetBufferApple(IntPtr enc, IntPtr buf, nuint offset, nuint index) =>
        MsgSend_Void_IntPtr_NUInt_NUInt(enc, AppleSelectors.SetBufferOffsetAtIndex, buf, offset, index);

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void SetBytesApple(IntPtr enc, ReadOnlySpan<byte> data, nuint index)
    {
        if (data.IsEmpty) return;
        fixed (byte* p = data)
            MsgSend_Void_IntPtr_NUInt_NUInt(enc, AppleSelectors.SetBytesLengthAtIndex, (IntPtr)p, (nuint)data.Length, index);
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchThreadgroupsApple(IntPtr enc, MetalSize groups, MetalSize threads) =>
        MsgSend_Void_MetalSize_MetalSize(enc, AppleSelectors.DispatchThreadgroupsThreadsPerThreadgroup, groups, threads);

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void EndEncodingApple(IntPtr enc)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try { MsgSend_Void(enc, AppleSelectors.EndEncoding); }
        finally { AutoreleasePoolPopNative(pool); }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void CommitApple(IntPtr cb)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try { MsgSend_Void(cb, AppleSelectors.Commit); }
        finally { AutoreleasePoolPopNative(pool); }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static void WaitUntilCompletedApple(IntPtr cb)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try { MsgSend_Void(cb, AppleSelectors.WaitUntilCompleted); }
        finally { AutoreleasePoolPopNative(pool); }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreateNsString(string text)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(text + "\0");
        fixed (byte* p = utf8)
        {
            return MsgSend_IntPtr_IntPtr(AppleSelectors.NsStringClass, AppleSelectors.StringWithUtf8String, (IntPtr)p);
        }
    }

    [SupportedOSPlatform("macos"), SupportedOSPlatform("ios"), MethodImpl(MethodImplOptions.NoInlining)]
    private static string? ReadNsString(IntPtr nsString)
    {
        if (nsString == IntPtr.Zero) return null;
        IntPtr utf8Ptr = MsgSend_IntPtr(nsString, AppleSelectors.Utf8String);
        return Marshal.PtrToStringUTF8(utf8Ptr);
    }

    internal static (string ArchString, int Cores) ResolveFamilyInfo(string name, IntPtr device)
    {
        string lower = name.ToLowerInvariant();
        MetalGpuFamily highest = MetalGpuFamily.Unknown;
        if (SupportsFamily(device, MetalGpuFamily.Apple11)) highest = MetalGpuFamily.Apple11;
        else if (SupportsFamily(device, MetalGpuFamily.Apple10)) highest = MetalGpuFamily.Apple10;
        else if (SupportsFamily(device, MetalGpuFamily.Apple9)) highest = MetalGpuFamily.Apple9;
        else if (SupportsFamily(device, MetalGpuFamily.Apple8)) highest = MetalGpuFamily.Apple8;
        else if (SupportsFamily(device, MetalGpuFamily.Apple7)) highest = MetalGpuFamily.Apple7;

        int cores = lower.Contains("ultra", StringComparison.Ordinal) ? 80
            : lower.Contains("max", StringComparison.Ordinal) ? 40
            : lower.Contains("pro", StringComparison.Ordinal) ? 20
            : lower.Contains("m6", StringComparison.Ordinal) ? 12
            : 10;

        string gen = lower.Contains("m6", StringComparison.Ordinal) ? "M6"
            : lower.Contains("m5", StringComparison.Ordinal) ? "M5"
            : lower.Contains("m4", StringComparison.Ordinal) ? "M4"
            : lower.Contains("m3", StringComparison.Ordinal) ? "M3"
            : lower.Contains("m2", StringComparison.Ordinal) ? "M2"
            : lower.Contains("m1", StringComparison.Ordinal) ? "M1"
            : "Silicon";

        return ($"Apple Silicon {gen} ({highest})", cores);
    }
}
