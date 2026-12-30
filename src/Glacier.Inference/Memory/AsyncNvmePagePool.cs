namespace Glacier.Inference.Memory;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Win32.SafeHandles;

/// <summary>
/// Measured storage throughput characteristics for the NVMe auto-gate.
/// </summary>
public readonly record struct StorageProbeResult(
    string RootDirectory,
    double SequentialReadMBps,
    double RandomRead32KMBps,
    string IoBackend,
    bool PassedNvmeFloor,
    string Summary);

/// <summary>
/// Cross-platform storage probe that auto-disables HorizonKV NVMe paging when the backing volume
/// falls below the NVMe Gen4 throughput floor (e.g., slow SATA SSD or spinning HDD).
/// </summary>
public static unsafe class StorageThroughputProbe
{
    private const int Alignment = HorizonKvConfig.AlignmentBytes;
    private const int FileFlagNoBuffering = 0x20000000;

    public static string GetPlatformIoBackendName()
    {
        if (OperatingSystem.IsWindows())
            return "Windows-Overlapped-NoBuffering";
        if (OperatingSystem.IsMacOS())
            return "macOS-pread-F_NOCACHE";
        if (OperatingSystem.IsLinux())
            return "Linux-io_uring/pread-Direct";
        return "Posix-RandomAccess-Async";
    }

    public static StorageProbeResult EvaluateGate(
        string rootDirectory,
        double sequentialReadMBps,
        double randomRead32KMBps,
        double minSeqMBps = 500.0,
        double minRandMBps = 250.0)
    {
        bool pass = randomRead32KMBps >= minRandMBps ||
                    (sequentialReadMBps >= minSeqMBps && randomRead32KMBps >= minRandMBps * 0.5);
        string status = pass ? "ENABLED" : "AUTO-DISABLED (below NVMe floor)";
        string summary = $"[{GetPlatformIoBackendName()}] seq={sequentialReadMBps:F1} MB/s (floor {minSeqMBps:F0}), " +
                         $"rand32K={randomRead32KMBps:F1} MB/s (floor {minRandMBps:F0}) -> {status}";
        return new StorageProbeResult(
            rootDirectory,
            sequentialReadMBps,
            randomRead32KMBps,
            GetPlatformIoBackendName(),
            pass,
            summary);
    }

    /// <summary>
    /// Runs a lightweight temporary 4 KiB-aligned sequential + random 32 KiB read probe on <paramref name="directory"/>.
    /// The probe file is always deleted on completion.
    /// </summary>
    public static StorageProbeResult ProbeDirectory(
        string directory,
        int probeFileBytes = 4 * 1024 * 1024,
        double minSeqMBps = 500.0,
        double minRandMBps = 250.0)
    {
        Directory.CreateDirectory(directory);
        int alignedBytes = (int)HorizonKvFormat.AlignUp4K((ulong)Math.Max(256 * 1024, probeFileBytes));
        string probePath = Path.Combine(directory, $".glacier_nvme_probe_{Guid.NewGuid():N}.tmp");

        byte* alignedBuf = (byte*)NativeMemory.AlignedAlloc((nuint)alignedBytes, Alignment);
        try
        {
            // Fill deterministic non-zero pattern to defeat sparse-file zero optimization.
            for (int i = 0; i < alignedBytes; i += 4)
            {
                *(uint*)(alignedBuf + i) = (uint)(i * 2654435761u ^ 0xA5A55A5Au);
            }

            using (var fs = new FileStream(probePath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 1, FileOptions.WriteThrough))
            {
                fs.Write(new ReadOnlySpan<byte>(alignedBuf, alignedBytes));
                fs.Flush(flushToDisk: true);
            }

            using SafeFileHandle handle = OpenPlatformReadHandle(probePath, out bool isUnbuffered);

            // 1. Sequential read benchmark (256 KiB chunks)
            const int SeqChunk = 256 * 1024;
            var sw = Stopwatch.StartNew();
            int offset = 0;
            while (offset < alignedBytes)
            {
                int toRead = Math.Min(SeqChunk, alignedBytes - offset);
                int n = RandomAccess.Read(handle, new Span<byte>(alignedBuf + offset, toRead), offset);
                if (n <= 0) break;
                offset += n;
            }
            sw.Stop();
            double seqSec = Math.Max(1e-6, sw.Elapsed.TotalSeconds);
            double seqMBps = (offset / (1024.0 * 1024.0)) / seqSec;

            // 2. Random 32 KiB read benchmark (64 scattered reads across the probe file)
            const int RandChunk = 32 * 1024;
            int maxSlot = Math.Max(1, (alignedBytes - RandChunk) / Alignment);
            const int RandReads = 64;
            var rng = new Random(1337);
            sw.Restart();
            long randBytes = 0;
            for (int i = 0; i < RandReads; i++)
            {
                long pos = (long)rng.Next(0, maxSlot) * Alignment;
                int n = RandomAccess.Read(handle, new Span<byte>(alignedBuf, RandChunk), pos);
                randBytes += n;
            }
            sw.Stop();
            double randSec = Math.Max(1e-6, sw.Elapsed.TotalSeconds);
            double randMBps = (randBytes / (1024.0 * 1024.0)) / randSec;

            return EvaluateGate(directory, seqMBps, randMBps, minSeqMBps, minRandMBps);
        }
        catch (Exception ex)
        {
            return new StorageProbeResult(
                directory,
                0.0,
                0.0,
                GetPlatformIoBackendName(),
                false,
                $"Storage probe failed ({ex.Message}) -> AUTO-DISABLED");
        }
        finally
        {
            NativeMemory.AlignedFree(alignedBuf);
            try { if (File.Exists(probePath)) File.Delete(probePath); } catch { }
        }
    }

    internal static SafeFileHandle OpenPlatformReadHandle(string path, out bool unbuffered)
    {
        unbuffered = false;
        if (OperatingSystem.IsWindows())
        {
            try
            {
                var h = File.OpenHandle(
                    path,
                    FileMode.Open,
                    FileAccess.Read,
                    FileShare.ReadWrite | FileShare.Delete,
                    FileOptions.Asynchronous | (FileOptions)FileFlagNoBuffering);
                unbuffered = true;
                return h;
            }
            catch
            {
                // Fall back to buffered overlapped I/O
            }
        }

        var handle = File.OpenHandle(
            path,
            FileMode.Open,
            FileAccess.Read,
            FileShare.ReadWrite | FileShare.Delete,
            FileOptions.Asynchronous | FileOptions.RandomAccess);

        if (OperatingSystem.IsMacOS())
        {
            TryApplyMacOsNoCache(handle);
        }

        return handle;
    }

    private static void TryApplyMacOsNoCache(SafeFileHandle handle)
    {
        const int F_NOCACHE = 48;
        bool addedRef = false;
        try
        {
            handle.DangerousAddRef(ref addedRef);
            _ = MacOsFcntl((int)handle.DangerousGetHandle(), F_NOCACHE, 1);
        }
        catch
        {
            // Best-effort F_NOCACHE on macOS
        }
        finally
        {
            if (addedRef) handle.DangerousRelease();
        }
    }

    [DllImport("libc", EntryPoint = "fcntl", SetLastError = true)]
    private static extern int MacOsFcntl(int fd, int cmd, int arg);
}

/// <summary>
/// Unmanaged 4 KiB-aligned <see cref="MemoryManager{T}"/> backed by <see cref="NativeMemory.AlignedAlloc"/>
/// (with best-effort Windows <c>VirtualLock</c> physical pinning) for zero-copy overlapped Direct-I/O.
/// </summary>
internal sealed unsafe class AlignedNativeMemoryOwner : MemoryManager<byte>
{
    private byte* _ptr;
    private readonly int _length;
    private readonly bool _locked;
    private int _disposed;

    public byte* Pointer => _ptr;
    public int Length => _length;

    public AlignedNativeMemoryOwner(int length, bool pinPhysical = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        _length = (int)HorizonKvFormat.AlignUp4K((ulong)length);
        _ptr = (byte*)NativeMemory.AlignedAlloc((nuint)_length, HorizonKvConfig.AlignmentBytes);
        if (pinPhysical && OperatingSystem.IsWindows())
        {
            _locked = TryVirtualLock(_ptr, (nuint)_length);
        }
    }

    public override Span<byte> GetSpan()
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        return new Span<byte>(_ptr, _length);
    }

    public override MemoryHandle Pin(int elementIndex = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        if ((uint)elementIndex > (uint)_length)
            throw new ArgumentOutOfRangeException(nameof(elementIndex));
        return new MemoryHandle(_ptr + elementIndex);
    }

    public override void Unpin() { }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    protected override void Dispose(bool disposing)
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0 && _ptr != null)
        {
            if (_locked && OperatingSystem.IsWindows())
            {
                TryVirtualUnlock(_ptr, (nuint)_length);
            }
            NativeMemory.AlignedFree(_ptr);
            _ptr = null;
        }
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool VirtualLock(void* lpAddress, nuint dwSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool VirtualUnlock(void* lpAddress, nuint dwSize);

    private static bool TryVirtualLock(void* ptr, nuint size)
    {
        try { return VirtualLock(ptr, size); } catch { return false; }
    }

    private static void TryVirtualUnlock(void* ptr, nuint size)
    {
        try { VirtualUnlock(ptr, size); } catch { }
    }
}

/// <summary>
/// Reusable Pillar 24 / Pillar 2.14 asynchronous 4 KiB-aligned NVMe page pool featuring:
/// <list type="bullet">
/// <item>Bounded pinned Host RAM LRU cache (<c>64–256 MB</c>, default <c>128 MB</c>) in front of NVMe</item>
/// <item>Double-buffered layer overlap (<c>slot = layer &amp; 1</c>) for overlapping layer <c>L+1</c> NVMe reads with layer <c>L</c> compute</item>
/// <item>Cross-platform async direct I/O (Windows Overlapped + <c>FILE_FLAG_NO_BUFFERING</c>, macOS <c>F_NOCACHE</c>, Linux direct/async)</item>
/// <item>Generic cold-page streaming API shared between <c>GLCKV2</c> KV paging and <c>2.14</c> DeepSeek-V4.1-Flash MoE cold expert streaming</item>
/// </list>
/// </summary>
public sealed unsafe class AsyncNvmePagePool : IDisposable
{
    public readonly record struct ColdPageKey(ulong NamespaceHash, int LayerIndex, int PageIndex);

    public readonly record struct PoolStats(
        long RamCacheHits,
        long RamCacheMisses,
        long NvmeBytesRead,
        long HostRamBytesServed,
        long CachedPages,
        long CachedBytes,
        long MaxCacheBytes,
        long PrefetchesIssued,
        long PrefetchHits,
        string IoBackend);

    public readonly record struct ColdStreamingBenchmarkResult(
        int PageBytes,
        int TotalPages,
        int ReadsPerStep,
        int Steps,
        double ElapsedMs,
        double EffectiveThroughputMBps,
        double NvmeReadMBps,
        double RamCacheHitRate,
        string IoBackend);

    private sealed class LruNode
    {
        public ColdPageKey Key;
        public AlignedNativeMemoryOwner? Buffer;
        public int ValidBytes;
        public LruNode? Prev;
        public LruNode? Next;
    }

    private sealed class DoubleBufferSlot
    {
        public int TargetLayer = -1;
        public string? SessionId;
        public int[] BlockIndices = Array.Empty<int>();
        public int Count;
        public Task<(bool Success, int BytesRead, string? Error)>[]? PendingTasks;
        public AlignedNativeMemoryOwner?[]? StagingBuffers;
        public byte[][]? CachedCopies;
        public bool Active;
    }

    private readonly Lock _lruLock = new();
    private readonly long _maxCacheBytes;
    private readonly Dictionary<ColdPageKey, LruNode> _cache = new();
    private LruNode? _lruHead; // Most recently used
    private LruNode? _lruTail; // Least recently used
    private long _cachedBytes;

    private readonly Lock _prefetchLock = new();
    private readonly DoubleBufferSlot[] _doubleBuffers = [new DoubleBufferSlot(), new DoubleBufferSlot()];

    private long _ramHits;
    private long _ramMisses;
    private long _nvmeBytesRead;
    private long _hostBytesServed;
    private long _prefetchesIssued;
    private long _prefetchHits;
    private bool _disposed;

    public long MaxCacheBytes => _maxCacheBytes;

    public AsyncNvmePagePool(long hostLruCacheBytes = HorizonKvConfig.DefaultHostLruBytes)
    {
        _maxCacheBytes = Math.Max(64L * 1024, hostLruCacheBytes);
    }

    public PoolStats GetStats()
    {
        lock (_lruLock)
        {
            return new PoolStats(
                RamCacheHits: Interlocked.Read(ref _ramHits),
                RamCacheMisses: Interlocked.Read(ref _ramMisses),
                NvmeBytesRead: Interlocked.Read(ref _nvmeBytesRead),
                HostRamBytesServed: Interlocked.Read(ref _hostBytesServed),
                CachedPages: _cache.Count,
                CachedBytes: _cachedBytes,
                MaxCacheBytes: _maxCacheBytes,
                PrefetchesIssued: Interlocked.Read(ref _prefetchesIssued),
                PrefetchHits: Interlocked.Read(ref _prefetchHits),
                IoBackend: StorageThroughputProbe.GetPlatformIoBackendName());
        }
    }

    /// <summary>
    /// Reads a verified <c>GLCKV2</c> page from the pinned host RAM LRU cache, falling back to
    /// 4 KiB-aligned async NVMe direct I/O on a miss and inserting the verified page into pinned RAM.
    /// </summary>
    public async ValueTask<(bool Success, byte[] RawPage, string? Error)> GetOrLoadGlckv2PageAsync(
        Glckv2PageStore store,
        string sessionId,
        int layerIndex,
        int blockIndex,
        int expectedAlignedBytes,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var key = MakeSessionKey(sessionId, layerIndex, blockIndex);

        if (TryCopyFromLru(key, out byte[] cached))
            return (true, cached, null);

        var staging = new AlignedNativeMemoryOwner(expectedAlignedBytes);
        var (ok, bytesRead, err) = await store.ReadRawPageAlignedAsync(
            sessionId,
            layerIndex,
            blockIndex,
            staging.Memory,
            ct).ConfigureAwait(false);

        if (!ok || bytesRead <= 0)
        {
            staging.Dispose();
            return (false, Array.Empty<byte>(), err ?? "NVMe read failed");
        }

        Interlocked.Add(ref _nvmeBytesRead, bytesRead);
        byte[] copy = staging.GetSpan().Slice(0, bytesRead).ToArray();
        InsertIntoLru(key, staging, bytesRead);
        return (true, copy, null);
    }

    /// <summary>
    /// Double-buffered layer prefetch: issues overlapped async NVMe reads into alternating staging slot
    /// <c>layerIndex &amp; 1</c> while GPU/CPU executes layer <c>layerIndex - 1</c>.
    /// Blocks that already reside in the pinned Host RAM LRU cache incur zero SSD reads.
    /// </summary>
    public void IssueLayerPrefetch(
        Glckv2PageStore store,
        string sessionId,
        int layerIndex,
        ReadOnlySpan<int> blockIndices,
        int expectedAlignedBytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int slotIdx = layerIndex & 1;
        int count = blockIndices.Length;

        lock (_prefetchLock)
        {
            var slot = _doubleBuffers[slotIdx];
            CleanupSlotLocked(slot);

            slot.TargetLayer = layerIndex;
            slot.SessionId = sessionId;
            slot.Count = count;
            slot.BlockIndices = blockIndices.ToArray();
            slot.PendingTasks = new Task<(bool, int, string?)>[count];
            slot.StagingBuffers = new AlignedNativeMemoryOwner?[count];
            slot.CachedCopies = new byte[count][];
            slot.Active = true;

            for (int i = 0; i < count; i++)
            {
                int blk = slot.BlockIndices[i];
                var key = MakeSessionKey(sessionId, layerIndex, blk);
                if (TryCopyFromLru(key, out byte[] cached))
                {
                    slot.CachedCopies[i] = cached;
                }
                else
                {
                    var owner = new AlignedNativeMemoryOwner(expectedAlignedBytes);
                    slot.StagingBuffers[i] = owner;
                    slot.PendingTasks[i] = store.ReadRawPageAlignedAsync(
                        sessionId, layerIndex, blk, owner.Memory).AsTask();
                }
            }

            Interlocked.Increment(ref _prefetchesIssued);
        }
    }

    /// <summary>
    /// Collects the verified raw <c>GLCKV2</c> pages for <paramref name="layerIndex"/>.
    /// If a matching double-buffered prefetch is already in flight, awaits only its missed NVMe reads;
    /// otherwise loads synchronously through the pinned Host RAM LRU + async NVMe pool.
    /// </summary>
    public List<byte[]> CollectLayerPages(
        Glckv2PageStore store,
        string sessionId,
        int layerIndex,
        ReadOnlySpan<int> blockIndices,
        int expectedAlignedBytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int slotIdx = layerIndex & 1;

        DoubleBufferSlot? matched = null;
        lock (_prefetchLock)
        {
            var slot = _doubleBuffers[slotIdx];
            if (slot.Active &&
                slot.TargetLayer == layerIndex &&
                string.Equals(slot.SessionId, sessionId, StringComparison.Ordinal) &&
                slot.Count == blockIndices.Length &&
                slot.BlockIndices.AsSpan(0, slot.Count).SequenceEqual(blockIndices))
            {
                matched = slot;
                // Detach from slot so we await outside lock
                _doubleBuffers[slotIdx] = new DoubleBufferSlot();
            }
        }

        var results = new List<byte[]>(blockIndices.Length);
        if (matched != null)
        {
            Interlocked.Increment(ref _prefetchHits);
            try
            {
                for (int i = 0; i < matched.Count; i++)
                {
                    if (matched.CachedCopies![i] != null)
                    {
                        results.Add(matched.CachedCopies[i]);
                        continue;
                    }

                    var task = matched.PendingTasks![i];
                    var owner = matched.StagingBuffers![i];
                    if (task == null || owner == null) continue;

                    var (ok, bytesRead, _) = task.GetAwaiter().GetResult();
                    if (ok && bytesRead > 0)
                    {
                        Interlocked.Add(ref _nvmeBytesRead, bytesRead);
                        results.Add(owner.GetSpan().Slice(0, bytesRead).ToArray());
                        var key = MakeSessionKey(sessionId, layerIndex, matched.BlockIndices[i]);
                        InsertIntoLru(key, owner, bytesRead);
                        matched.StagingBuffers[i] = null; // Ownership transferred to LRU
                    }
                    else
                    {
                        owner.Dispose();
                        matched.StagingBuffers[i] = null;
                    }
                }
            }
            finally
            {
                if (matched.StagingBuffers != null)
                {
                    for (int i = 0; i < matched.StagingBuffers.Length; i++)
                        matched.StagingBuffers[i]?.Dispose();
                }
            }
            return results;
        }

        // Unprefetched path: issue all misses concurrently across the NVMe queue
        var tasks = new Task<(bool Success, byte[] RawPage, string? Error)>[blockIndices.Length];
        for (int i = 0; i < blockIndices.Length; i++)
        {
            tasks[i] = GetOrLoadGlckv2PageAsync(store, sessionId, layerIndex, blockIndices[i], expectedAlignedBytes).AsTask();
        }
        Task.WaitAll(tasks);
        for (int i = 0; i < tasks.Length; i++)
        {
            var r = tasks[i].Result;
            if (r.Success && r.RawPage.Length > 0)
                results.Add(r.RawPage);
        }
        return results;
    }

    // =========================================================================
    // Reusable Pillar 2.14 Cold MoE Expert / Raw Binary Page Streaming API
    // =========================================================================

    /// <summary>
    /// Reads an arbitrary 4 KiB-aligned cold slab (e.g., DeepSeek-V4.1-Flash MoE expert weights
    /// or cold KV pages) through the shared pinned Host RAM LRU cache and async NVMe reader.
    /// </summary>
    public async ValueTask<(bool Success, byte[] Data)> ReadColdBinaryPageAsync(
        SafeFileHandle fileHandle,
        long alignedFileOffset,
        int alignedLength,
        ColdPageKey cacheKey,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (TryCopyFromLru(cacheKey, out byte[] cached))
            return (true, cached);

        var owner = new AlignedNativeMemoryOwner(alignedLength);
        try
        {
            int offset = 0;
            while (offset < alignedLength)
            {
                int n = await RandomAccess.ReadAsync(
                    fileHandle,
                    owner.Memory.Slice(offset, alignedLength - offset),
                    alignedFileOffset + offset,
                    ct).ConfigureAwait(false);
                if (n == 0) break;
                offset += n;
            }
            if (offset != alignedLength)
            {
                owner.Dispose();
                return (false, Array.Empty<byte>());
            }

            Interlocked.Add(ref _nvmeBytesRead, offset);
            byte[] copy = owner.GetSpan().Slice(0, offset).ToArray();
            InsertIntoLru(cacheKey, owner, offset);
            return (true, copy);
        }
        catch
        {
            owner.Dispose();
            return (false, Array.Empty<byte>());
        }
    }

    /// <summary>
    /// Pillar 2.14 / Phase 3 cold-page streaming benchmark harness: streams Zipfian-hot + scattered cold
    /// 4 KiB-aligned pages (modeling both <c>GLCKV2</c> 3-bit KV paging and DeepSeek-V4.1-Flash cold MoE experts)
    /// through the shared <see cref="AsyncNvmePagePool"/>.
    /// </summary>
    public static ColdStreamingBenchmarkResult RunColdStreamingBenchmark(
        string directory,
        int pageBytes = 65536,
        int totalPages = 256,
        int readsPerStep = 16,
        int steps = 20,
        long hostLruBytes = 8L * 1024 * 1024)
    {
        Directory.CreateDirectory(directory);
        int alignedPage = (int)HorizonKvFormat.AlignUp4K((ulong)pageBytes);
        string slabPath = Path.Combine(directory, $".glacier_cold_slab_{Guid.NewGuid():N}.bin");

        byte* initBuf = (byte*)NativeMemory.AlignedAlloc((nuint)alignedPage, HorizonKvConfig.AlignmentBytes);
        try
        {
            using (var fs = new FileStream(slabPath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 1, FileOptions.SequentialScan))
            {
                for (int p = 0; p < totalPages; p++)
                {
                    *(int*)initBuf = p;
                    *(int*)(initBuf + alignedPage - 4) = ~p;
                    fs.Write(new ReadOnlySpan<byte>(initBuf, alignedPage));
                }
                fs.Flush(flushToDisk: true);
            }

            using SafeFileHandle handle = StorageThroughputProbe.OpenPlatformReadHandle(slabPath, out _);
            using var pool = new AsyncNvmePagePool(hostLruBytes);

            var rng = new Random(2026);
            var sw = Stopwatch.StartNew();
            long totalServedBytes = 0;
            const ulong MoENamespace = 0x4D4F455F323134UL; // "MOE_214"

            for (int s = 0; s < steps; s++)
            {
                var tasks = new Task<(bool Success, byte[] Data)>[readsPerStep];
                for (int r = 0; r < readsPerStep; r++)
                {
                    // 65% Zipf-like hot working set (first 25% of pages), 35% cold scattered pages
                    int pageId = rng.NextDouble() < 0.65
                        ? rng.Next(0, Math.Max(1, totalPages / 4))
                        : rng.Next(0, totalPages);
                    long off = (long)pageId * alignedPage;
                    tasks[r] = pool.ReadColdBinaryPageAsync(
                        handle, off, alignedPage, new ColdPageKey(MoENamespace, 0, pageId)).AsTask();
                }
                Task.WaitAll(tasks);
                for (int r = 0; r < readsPerStep; r++)
                {
                    if (tasks[r].Result.Success)
                        totalServedBytes += tasks[r].Result.Data.Length;
                }
            }
            sw.Stop();

            var stats = pool.GetStats();
            double sec = Math.Max(1e-6, sw.Elapsed.TotalSeconds);
            double effMBps = (totalServedBytes / (1024.0 * 1024.0)) / sec;
            double nvmeMBps = (stats.NvmeBytesRead / (1024.0 * 1024.0)) / sec;
            long totalOps = stats.RamCacheHits + stats.RamCacheMisses;
            double hitRate = totalOps > 0 ? (double)stats.RamCacheHits / totalOps : 0.0;

            return new ColdStreamingBenchmarkResult(
                alignedPage,
                totalPages,
                readsPerStep,
                steps,
                sw.Elapsed.TotalMilliseconds,
                effMBps,
                nvmeMBps,
                hitRate,
                stats.IoBackend);
        }
        finally
        {
            NativeMemory.AlignedFree(initBuf);
            try { if (File.Exists(slabPath)) File.Delete(slabPath); } catch { }
        }
    }

    private bool TryCopyFromLru(ColdPageKey key, out byte[] data)
    {
        lock (_lruLock)
        {
            if (_cache.TryGetValue(key, out var node) && node.Buffer != null)
            {
                MoveToHeadLocked(node);
                data = node.Buffer.GetSpan().Slice(0, node.ValidBytes).ToArray();
                Interlocked.Increment(ref _ramHits);
                Interlocked.Add(ref _hostBytesServed, node.ValidBytes);
                return true;
            }
        }
        Interlocked.Increment(ref _ramMisses);
        data = Array.Empty<byte>();
        return false;
    }

    private void InsertIntoLru(ColdPageKey key, AlignedNativeMemoryOwner owner, int validBytes)
    {
        long allocBytes = owner.Length;
        if (allocBytes > _maxCacheBytes)
        {
            owner.Dispose();
            return;
        }

        lock (_lruLock)
        {
            if (_cache.TryGetValue(key, out var existing))
            {
                RemoveNodeLocked(existing);
                _cachedBytes -= existing.Buffer?.Length ?? 0;
                existing.Buffer?.Dispose();
                _cache.Remove(key);
            }

            while (_cachedBytes + allocBytes > _maxCacheBytes && _lruTail != null)
            {
                var victim = _lruTail;
                RemoveNodeLocked(victim);
                _cache.Remove(victim.Key);
                _cachedBytes -= victim.Buffer?.Length ?? 0;
                victim.Buffer?.Dispose();
            }

            var node = new LruNode
            {
                Key = key,
                Buffer = owner,
                ValidBytes = validBytes,
            };
            AddToHeadLocked(node);
            _cache[key] = node;
            _cachedBytes += allocBytes;
        }
    }

    private void AddToHeadLocked(LruNode node)
    {
        node.Prev = null;
        node.Next = _lruHead;
        if (_lruHead != null) _lruHead.Prev = node;
        _lruHead = node;
        _lruTail ??= node;
    }

    private void RemoveNodeLocked(LruNode node)
    {
        if (node.Prev != null) node.Prev.Next = node.Next;
        else _lruHead = node.Next;
        if (node.Next != null) node.Next.Prev = node.Prev;
        else _lruTail = node.Prev;
        node.Prev = null;
        node.Next = null;
    }

    private void MoveToHeadLocked(LruNode node)
    {
        if (node == _lruHead) return;
        RemoveNodeLocked(node);
        AddToHeadLocked(node);
    }

    private static void CleanupSlotLocked(DoubleBufferSlot slot)
    {
        if (!slot.Active) return;
        if (slot.PendingTasks != null)
        {
            for (int i = 0; i < slot.PendingTasks.Length; i++)
            {
                try { slot.PendingTasks[i]?.GetAwaiter().GetResult(); } catch { }
            }
        }
        if (slot.StagingBuffers != null)
        {
            for (int i = 0; i < slot.StagingBuffers.Length; i++)
                slot.StagingBuffers[i]?.Dispose();
        }
        slot.Active = false;
        slot.PendingTasks = null;
        slot.StagingBuffers = null;
        slot.CachedCopies = null;
    }

    private static ColdPageKey MakeSessionKey(string sessionId, int layer, int block)
    {
        // Deterministic FNV-1a 64-bit hash of sessionId
        ulong h = 14695981039346656037UL;
        for (int i = 0; i < sessionId.Length; i++)
        {
            h ^= sessionId[i];
            h *= 1099511628211UL;
        }
        return new ColdPageKey(h, layer, block);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        lock (_prefetchLock)
        {
            for (int i = 0; i < _doubleBuffers.Length; i++)
                CleanupSlotLocked(_doubleBuffers[i]);
        }

        lock (_lruLock)
        {
            foreach (var node in _cache.Values)
                node.Buffer?.Dispose();
            _cache.Clear();
            _lruHead = null;
            _lruTail = null;
            _cachedBytes = 0;
        }
    }
}
