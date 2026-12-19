namespace Glacier.Inference.Memory;

using System;
using System.Buffers;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

/// <summary>
/// Contiguous memory-mapped expert weight bank adhering to strict 4KB/2MB OS page boundary alignments.
/// Enables zero-copy demand paging from NVMe storage directly into unmanaged memory space.
/// </summary>
public sealed unsafe partial class MmapWeightBank : IDisposable
{
    public const long PageSize4KB = 4096;
    public const long PageSize2MB = 2 * 1024 * 1024;
    public const uint GmoeMagic = 0x474D4F45; // "GMOE" Little-Endian
    public const uint CurrentVersion = 1;

    [StructLayout(LayoutKind.Explicit, Size = 64)]
    public struct GmoeHeader
    {
        [FieldOffset(0)] public uint Magic;
        [FieldOffset(4)] public uint Version;
        [FieldOffset(8)] public int NumLayers;
        [FieldOffset(12)] public int NumExperts;
        [FieldOffset(16)] public long ExpertRawBytes;
        [FieldOffset(24)] public long PageAlignment;
        [FieldOffset(32)] public long ExpertStrideBytes;
        [FieldOffset(40)] public int QuantType;
        [FieldOffset(44)] public int HeaderSize;
        [FieldOffset(48)] public long CreationTimestampUnixMs;
        [FieldOffset(56)] public ulong Checksum;
    }

    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _accessor;
    private byte* _basePointer;
    private readonly long _fileLength;
    private readonly int _numLayers;
    private readonly int _numExperts;
    private readonly long _expertRawBytes;
    private readonly long _expertStrideBytes;
    private readonly long _pageAlignment;
    private readonly long _dataOffset;
    private bool _disposed;

    public int NumLayers => _numLayers;
    public int NumExperts => _numExperts;
    public long ExpertRawBytes => _expertRawBytes;
    public long ExpertStrideBytes => _expertStrideBytes;
    public long PageAlignment => _pageAlignment;
    public long DataOffset => _dataOffset;
    public long FileLength => _fileLength;
    public byte* BasePointer => _basePointer;

    /// <summary>
    /// Computes the page-aligned stride for an expert block.
    /// </summary>
    public static long ComputeAlignedStride(long rawBytes, long pageAlignment = PageSize4KB)
    {
        if (rawBytes <= 0) throw new ArgumentOutOfRangeException(nameof(rawBytes));
        if (pageAlignment <= 0 || (pageAlignment & (pageAlignment - 1)) != 0)
            throw new ArgumentException("Page alignment must be a power of two.", nameof(pageAlignment));

        long rem = rawBytes % pageAlignment;
        return rem == 0 ? rawBytes : rawBytes + (pageAlignment - rem);
    }

    /// <summary>
    /// Opens an existing memory-mapped weight bank from disk.
    /// If file begins with GMOE header, metadata is parsed automatically; otherwise explicit parameters are applied.
    /// </summary>
    public MmapWeightBank(string filePath, int numLayers = 0, int numExperts = 0, long expertByteSize = 0, long pageAlignment = PageSize4KB)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        if (!File.Exists(filePath))
            throw new FileNotFoundException("Expert weight bank file not found.", filePath);

        const int MaxLayers = 10_000;
        const int MaxExperts = 100_000;
        const long MaxPageAlignment = 64L * 1024L * 1024L;

        using (var fsLen = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            _fileLength = fsLen.Length;
        }
        if (_fileLength < sizeof(GmoeHeader))
            throw new InvalidDataException("File is too small to contain a valid weight bank.");

        _mmf = MemoryMappedFile.CreateFromFile(filePath, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        try
        {
            _accessor = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            _accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref _basePointer);

            // Check if file has GMOE header
            GmoeHeader* header = (GmoeHeader*)_basePointer;
            if (header->Magic == GmoeMagic)
            {
                if (header->NumLayers <= 0 || header->NumLayers > MaxLayers)
                    throw new InvalidDataException($"Invalid GMOE NumLayers ({header->NumLayers}).");
                if (header->NumExperts <= 0 || header->NumExperts > MaxExperts)
                    throw new InvalidDataException($"Invalid GMOE NumExperts ({header->NumExperts}).");
                if (header->ExpertRawBytes <= 0)
                    throw new InvalidDataException($"Invalid GMOE ExpertRawBytes ({header->ExpertRawBytes}).");

                long align = header->PageAlignment == 0 ? PageSize4KB : header->PageAlignment;
                if (align <= 0 || align > MaxPageAlignment || (align & (align - 1)) != 0)
                    throw new InvalidDataException($"Invalid GMOE PageAlignment ({header->PageAlignment}): must be a power of two up to {MaxPageAlignment}.");

                if (header->ExpertStrideBytes < header->ExpertRawBytes)
                    throw new InvalidDataException($"Invalid GMOE ExpertStrideBytes ({header->ExpertStrideBytes} < ExpertRawBytes {header->ExpertRawBytes}).");

                long hdrSize = header->HeaderSize == 0 ? sizeof(GmoeHeader) : header->HeaderSize;
                if (hdrSize < sizeof(GmoeHeader))
                    throw new InvalidDataException($"Invalid GMOE HeaderSize ({header->HeaderSize}).");

                long rem = hdrSize % align;
                ulong dataOff = (ulong)hdrSize;
                if (rem != 0)
                    dataOff = checked(dataOff + (ulong)(align - rem));

                _numLayers = header->NumLayers;
                _numExperts = header->NumExperts;
                _expertRawBytes = header->ExpertRawBytes;
                _pageAlignment = align;
                _expertStrideBytes = header->ExpertStrideBytes;
                _dataOffset = checked((long)dataOff);
            }
            else
            {
                if (numLayers <= 0 || numExperts <= 0 || expertByteSize <= 0)
                    throw new ArgumentException("Non-GMOE file requires explicit numLayers, numExperts, and expertByteSize.");
                if (pageAlignment <= 0 || pageAlignment > MaxPageAlignment || (pageAlignment & (pageAlignment - 1)) != 0)
                    throw new ArgumentException("Page alignment must be a power of two.", nameof(pageAlignment));

                _numLayers = numLayers;
                _numExperts = numExperts;
                _expertRawBytes = expertByteSize;
                _pageAlignment = pageAlignment;
                _expertStrideBytes = ComputeAlignedStride(expertByteSize, pageAlignment);
                _dataOffset = 0;
            }

            // Validate full bank fits within file length using overflow-safe subtraction
            ulong totalExperts = checked((ulong)_numLayers * (ulong)_numExperts);
            ulong fileLen = (ulong)_fileLength;
            if ((ulong)_dataOffset > fileLen)
                throw new InvalidDataException($"Weight bank data offset ({_dataOffset}) exceeds file length ({_fileLength}).");
            ulong lastExpertOffset = checked((ulong)_dataOffset + checked((totalExperts - 1UL) * (ulong)_expertStrideBytes));
            if (lastExpertOffset > fileLen || (ulong)_expertRawBytes > fileLen - lastExpertOffset)
                throw new InvalidDataException("Weight bank dimensions exceed mapped file length.");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates and initializes a new contiguous .gmoe file on disk with page alignment.
    /// </summary>
    public static void CreateFile(
        string filePath,
        int numLayers,
        int numExperts,
        long expertRawBytes,
        int quantType = 0,
        long pageAlignment = PageSize4KB,
        Action<int, int, Span<byte>>? initializer = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));
        if (expertRawBytes <= 0) throw new ArgumentOutOfRangeException(nameof(expertRawBytes));

        long stride = ComputeAlignedStride(expertRawBytes, pageAlignment);

        // Aligned header offset
        long dataOffset = sizeof(GmoeHeader);
        long rem = dataOffset % pageAlignment;
        if (rem != 0) dataOffset += (pageAlignment - rem);

        long totalSize = checked(dataOffset + checked(checked((long)numLayers * numExperts) * stride));

        string? dir = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            Directory.CreateDirectory(dir);

        using (var fs = new FileStream(filePath, FileMode.Create, FileAccess.ReadWrite, FileShare.None))
        {
            fs.SetLength(totalSize);

            // Write header
            GmoeHeader header = new()
            {
                Magic = GmoeMagic,
                Version = CurrentVersion,
                NumLayers = numLayers,
                NumExperts = numExperts,
                ExpertRawBytes = expertRawBytes,
                PageAlignment = pageAlignment,
                ExpertStrideBytes = stride,
                QuantType = quantType,
                HeaderSize = (int)dataOffset,
                CreationTimestampUnixMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
                Checksum = 0
            };

            Span<byte> headerBytes = new byte[sizeof(GmoeHeader)];
            MemoryMarshal.Write(headerBytes, in header);
            fs.Write(headerBytes);
        }

        // Populate expert data if initializer provided
        if (initializer != null)
        {
            using var mmf = MemoryMappedFile.CreateFromFile(filePath, FileMode.Open, null, 0, MemoryMappedFileAccess.ReadWrite);
            using var accessor = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.ReadWrite);
            byte* basePtr = null;
            accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref basePtr);
            try
            {
                byte* dataBase = basePtr + dataOffset;
                for (int l = 0; l < numLayers; l++)
                {
                    for (int e = 0; e < numExperts; e++)
                    {
                        long offset = checked(checked((long)l * numExperts + e) * stride);
                        byte* expertPtr = dataBase + offset;
                        Span<byte> span = new(expertPtr, checked((int)expertRawBytes));
                        initializer(l, e, span);
                    }
                }
            }
            finally
            {
                if (basePtr != null)
                    accessor.SafeMemoryMappedViewHandle.ReleasePointer();
            }
        }
    }

    /// <summary>
    /// Gets raw unmanaged pointer to the requested expert's weights.
    /// Offset calculation is guaranteed to be aligned to OS page boundary.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public byte* GetExpertPointer(int layerIdx, int expertIdx)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)layerIdx >= (uint)_numLayers)
            throw new ArgumentOutOfRangeException(nameof(layerIdx), layerIdx, $"Layer index must be 0..{_numLayers - 1}.");
        if ((uint)expertIdx >= (uint)_numExperts)
            throw new ArgumentOutOfRangeException(nameof(expertIdx), expertIdx, $"Expert index must be 0..{_numExperts - 1}.");

        ulong offset = checked((ulong)_dataOffset + checked(checked((ulong)layerIdx * (ulong)_numExperts + (ulong)expertIdx) * (ulong)_expertStrideBytes));
        ulong fileLen = (ulong)_fileLength;
        if (offset > fileLen || (ulong)_expertRawBytes > fileLen - offset)
            throw new InvalidOperationException("Expert offset exceeds mapped file length.");

        return _basePointer + offset;
    }

    /// <summary>
    /// Gets a ReadOnlySpan over the expert's raw weight bytes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlySpan<byte> GetExpertSpan(int layerIdx, int expertIdx)
    {
        byte* ptr = GetExpertPointer(layerIdx, expertIdx);
        return new ReadOnlySpan<byte>(ptr, (int)_expertRawBytes);
    }

    private const int LinuxMadviseWillNeed = 3;

    [LibraryImport("libc", SetLastError = true)]
    private static partial int madvise(void* addr, nuint length, int advice);

    /// <summary>
    /// Issues a single batched OS virtual-memory prefetch syscall (<c>PrefetchVirtualMemory</c> on Windows,
    /// <c>madvise(MADV_WILLNEED)</c> on Linux/Android) across multiple page-aligned ranges.
    /// </summary>
    internal static void PrefetchBatch(ReadOnlySpan<VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY> entries)
    {
        if (entries.IsEmpty)
            return;

        if (OperatingSystem.IsWindows())
        {
            fixed (VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY* pEntries = entries)
            {
                VirtualMemoryInterop.PrefetchVirtualMemory(
                    VirtualMemoryInterop.GetCurrentProcess(),
                    (nuint)entries.Length,
                    pEntries,
                    0);
            }
            return;
        }

        if (OperatingSystem.IsLinux() || OperatingSystem.IsAndroid())
        {
            const ulong pageMask = (ulong)PageSize4KB - 1UL;
            for (int i = 0; i < entries.Length; i++)
            {
                ulong raw = (ulong)entries[i].VirtualAddress;
                ulong len = entries[i].NumberOfBytes;
                if (raw == 0 || len == 0) continue;

                ulong alignedStart = raw & ~pageMask;
                ulong alignedEnd = (raw + len + pageMask) & ~pageMask;
                if (alignedEnd > alignedStart)
                {
                    madvise((void*)alignedStart, (nuint)(alignedEnd - alignedStart), LinuxMadviseWillNeed);
                }
            }
            return;
        }

        for (int i = 0; i < entries.Length; i++)
        {
            VirtualMemoryInterop.PrefetchMemory(entries[i].VirtualAddress, entries[i].NumberOfBytes);
        }
    }

    /// <summary>
    /// Advises OS kernel to prefetch physical pages for speculative expert execution into RAM.
    /// </summary>
    public void PrefetchExpertPages(int layerIdx, int expertIdx)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        byte* ptr = GetExpertPointer(layerIdx, expertIdx);
        VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY entry = new()
        {
            VirtualAddress = ptr,
            NumberOfBytes = (nuint)_expertStrideBytes
        };
        PrefetchBatch(new ReadOnlySpan<VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY>(&entry, 1));
    }

    /// <summary>
    /// Proactively prefetches a batch of speculative experts in a single batched OS page-in syscall.
    /// </summary>
    public void PrefetchRange(int layerIdx, ReadOnlySpan<int> expertIndices)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (expertIndices.IsEmpty)
            return;

        if (expertIndices.Length <= 64)
        {
            Span<VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY> entries = stackalloc VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY[expertIndices.Length];
            for (int i = 0; i < expertIndices.Length; i++)
            {
                entries[i] = new VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY
                {
                    VirtualAddress = GetExpertPointer(layerIdx, expertIndices[i]),
                    NumberOfBytes = (nuint)_expertStrideBytes
                };
            }
            PrefetchBatch(entries);
            return;
        }

        var rented = ArrayPool<VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY>.Shared.Rent(expertIndices.Length);
        try
        {
            for (int i = 0; i < expertIndices.Length; i++)
            {
                rented[i] = new VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY
                {
                    VirtualAddress = GetExpertPointer(layerIdx, expertIndices[i]),
                    NumberOfBytes = (nuint)_expertStrideBytes
                };
            }
            PrefetchBatch(rented.AsSpan(0, expertIndices.Length));
        }
        finally
        {
            ArrayPool<VirtualMemoryInterop.WIN32_MEMORY_RANGE_ENTRY>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Lookahead prefetch helper for the next MoE layer (safely no-ops when layer/expert bounds are invalid).
    /// </summary>
    public void PrefetchLookaheadLayer(int nextLayerIdx, ReadOnlySpan<int> predictedExpertIndices)
    {
        if (_disposed || (uint)nextLayerIdx >= (uint)_numLayers || predictedExpertIndices.IsEmpty)
            return;
        PrefetchRange(nextLayerIdx, predictedExpertIndices);
    }

    /// <summary>
    /// Locks the physical memory pages backing the specified expert in host RAM.
    /// </summary>
    public bool LockExpertPages(int layerIdx, int expertIdx)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        byte* ptr = GetExpertPointer(layerIdx, expertIdx);
        return VirtualMemoryInterop.LockMemory(ptr, (nuint)_expertStrideBytes);
    }

    /// <summary>
    /// Unlocks the physical memory pages backing the specified expert.
    /// </summary>
    public bool UnlockExpertPages(int layerIdx, int expertIdx)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        byte* ptr = GetExpertPointer(layerIdx, expertIdx);
        return VirtualMemoryInterop.UnlockMemory(ptr, (nuint)_expertStrideBytes);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (_basePointer != null && _accessor != null)
            {
                _accessor.SafeMemoryMappedViewHandle.ReleasePointer();
                _basePointer = null;
            }
            _accessor?.Dispose();
            _mmf?.Dispose();
        }
    }
}
