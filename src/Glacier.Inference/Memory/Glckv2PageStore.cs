namespace Glacier.Inference.Memory;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Microsoft.Win32.SafeHandles;

/// <summary>
/// Write-once, 4 KiB-aligned NVMe cold-page store using the <c>GLCKV2</c> packed 3-bit TurboQuant format
/// and <c>GLCKVS1</c> instant session resume manifests.
/// <para>
/// Extends <see cref="DiskPrefixCacheStore"/>'s SHA-256 compatibility hash and CRC-64-ECMA-182 integrity
/// rules so model/arch/quant/ctx mismatches and corrupted NVMe pages fail closed. Enforces a bounded LRU
/// disk quota (default <c>20 GB</c>) and write-once immutability.
/// </para>
/// </summary>
public sealed unsafe class Glckv2PageStore
{
    private const int FileFlagNoBuffering = 0x20000000;
    private const int AlignmentBytes = HorizonKvConfig.AlignmentBytes;

    public readonly record struct PageKey(string SessionId, int LayerIndex, int BlockIndex);

    private sealed class DiskPageEntry
    {
        public required PageKey Key { get; init; }
        public required string RelativePath { get; init; }
        public required ulong FileBytes { get; init; }
        public ulong LruTick { get; set; }
    }

    public sealed class ResumedSessionManifest
    {
        public required string SessionId { get; init; }
        public required int NumLayers { get; init; }
        public required int HeadsKv { get; init; }
        public required int HeadDim { get; init; }
        public required int SeqLen { get; init; }
        public required int SinkTokens { get; init; }
        public required int RecentStartPos { get; init; }
        public required int RecentTokenCount { get; init; }
        public required byte[] IndexBlob { get; init; }
        public required byte[] ResidentSinkBlob { get; init; }
        public required byte[] ResidentRecentBlob { get; init; }
        public required List<(int LayerIndex, int BlockIndex)> ColdPages { get; init; }
    }

    private readonly Lock _lock = new();
    private readonly string _rootDir;
    private readonly string _pagesDir;
    private readonly string _sessionsDir;
    private readonly string _tmpDir;
    private readonly long _maxDiskBytes;
    private readonly byte[] _compatHash;
    private readonly string _compatPrefix16;
    private readonly Dictionary<PageKey, DiskPageEntry> _entries = new();
    private ulong _usedBytes;
    private ulong _tick;
    private long _writeSeq;
    private long _evictions;
    private long _writeOnceSkips;
    private long _crcRejections;

    public string RootDirectory => _rootDir;
    public long MaxDiskBytes => _maxDiskBytes;
    public ReadOnlySpan<byte> CompatHash => _compatHash;
    public long UsedBytes { get { lock (_lock) return checked((long)_usedBytes); } }
    public int PageCount { get { lock (_lock) return _entries.Count; } }
    public long EvictionCount => Interlocked.Read(ref _evictions);
    public long WriteOnceSkipCount => Interlocked.Read(ref _writeOnceSkips);
    public long CrcRejectionCount => Interlocked.Read(ref _crcRejections);

    public Glckv2PageStore(
        string rootDirectory,
        ReadOnlySpan<byte> compatHash,
        long maxDiskBytes = HorizonKvConfig.DefaultMaxDiskBytes)
    {
        if (string.IsNullOrWhiteSpace(rootDirectory))
            throw new ArgumentException("Root directory must be non-empty.", nameof(rootDirectory));
        if (compatHash.Length != 32)
            throw new ArgumentException("CompatHash must be 32 bytes (SHA-256).", nameof(compatHash));

        _rootDir = Path.GetFullPath(rootDirectory);
        _pagesDir = Path.Combine(_rootDir, "v2_pages");
        _sessionsDir = Path.Combine(_rootDir, "v2_sessions");
        _tmpDir = Path.Combine(_rootDir, "tmp");
        _maxDiskBytes = Math.Max(0L, maxDiskBytes);
        _compatHash = compatHash.ToArray();
        _compatPrefix16 = Convert.ToHexStringLower(_compatHash.AsSpan(0, 8));

        Directory.CreateDirectory(_pagesDir);
        Directory.CreateDirectory(_sessionsDir);
        Directory.CreateDirectory(_tmpDir);

        PurgeOrphanTempFiles();
        ReloadPageDirectory();
    }

    public string GetPageFilePath(string sessionId, int layerIndex, int blockIndex)
    {
        string safeSession = SanitizeSessionId(sessionId);
        return Path.Combine(_pagesDir, $"{_compatPrefix16}_{safeSession}_L{layerIndex:D3}_B{blockIndex:D6}.glckv2");
    }

    public string GetSessionManifestPath(string sessionId)
    {
        string safeSession = SanitizeSessionId(sessionId);
        return Path.Combine(_sessionsDir, $"{_compatPrefix16}_{safeSession}.glckvs1");
    }

    public bool ContainsPage(string sessionId, int layerIndex, int blockIndex)
    {
        var key = new PageKey(SanitizeSessionId(sessionId), layerIndex, blockIndex);
        lock (_lock) return _entries.ContainsKey(key);
    }

    /// <summary>
    /// Writes a 64-token packed 3-bit TurboQuant cold page to NVMe in 4 KiB-aligned <c>GLCKV2</c> format.
    /// Write-once immutable: if the page already exists on disk, returns <c>true</c> without mutating it.
    /// </summary>
    public bool TryWritePageOnce(
        string sessionId,
        int layerIndex,
        int blockIndex,
        int tokenCount,
        int headsKv,
        int headDim,
        ReadOnlySpan<byte> packedK,
        ReadOnlySpan<byte> packedV,
        ReadOnlySpan<byte> preRopeBoundsFp16 = default,
        Glckv2PageFlags flags = Glckv2PageFlags.KeyBitPlane3Bit)
    {
        if (_maxDiskBytes <= 0)
            return false;

        string safeSession = SanitizeSessionId(sessionId);
        var key = new PageKey(safeSession, layerIndex, blockIndex);

        lock (_lock)
        {
            if (_entries.TryGetValue(key, out var existing))
            {
                existing.LruTick = ++_tick;
                Interlocked.Increment(ref _writeOnceSkips);
                return true;
            }
        }

        ulong alignedBytes = HorizonKvFormat.ComputeAlignedPageFileBytes(tokenCount, headsKv, headDim, !preRopeBoundsFp16.IsEmpty);
        if (alignedBytes > (ulong)_maxDiskBytes)
            return false;

        int totalLen = checked((int)alignedBytes);
        byte* alignedBuf = (byte*)NativeMemory.AlignedAlloc((nuint)totalLen, AlignmentBytes);
        try
        {
            var bufSpan = new Span<byte>(alignedBuf, totalLen);
            HorizonKvFormat.EncodePage(
                (uint)layerIndex,
                (uint)blockIndex,
                tokenCount,
                headsKv,
                headDim,
                _compatHash,
                packedK,
                packedV,
                preRopeBoundsFp16,
                flags,
                bufSpan);

            string finalPath = GetPageFilePath(safeSession, layerIndex, blockIndex);
            long seq = Interlocked.Increment(ref _writeSeq);
            string tmpPath = Path.Combine(_tmpDir, $"{_compatPrefix16}_{safeSession}_L{layerIndex}_B{blockIndex}_{seq}.tmp");

            if (!WriteAlignedAtomic(tmpPath, finalPath, alignedBuf, totalLen))
                return false;

            lock (_lock)
            {
                if (_entries.TryGetValue(key, out var raced))
                {
                    raced.LruTick = ++_tick;
                    Interlocked.Increment(ref _writeOnceSkips);
                    return true;
                }

                if (!EvictForBytesLocked(alignedBytes))
                {
                    TryDeleteFile(finalPath);
                    return false;
                }

                _entries[key] = new DiskPageEntry
                {
                    Key = key,
                    RelativePath = Path.GetFileName(finalPath),
                    FileBytes = alignedBytes,
                    LruTick = ++_tick,
                };
                _usedBytes += alignedBytes;
                return true;
            }
        }
        finally
        {
            NativeMemory.AlignedFree(alignedBuf);
        }
    }

    /// <summary>
    /// Reads and verifies a 4 KiB-aligned <c>GLCKV2</c> page from disk (SHA-256 compat hash + CRC-64-ECMA-182).
    /// Fails closed on any bit corruption or compatibility mismatch.
    /// </summary>
    public bool TryReadPageVerified(
        string sessionId,
        int layerIndex,
        int blockIndex,
        out Glckv2PageHeader header,
        out byte[] packedK,
        out byte[] packedV,
        out byte[] boundsFp16,
        out string? error)
    {
        header = default;
        packedK = Array.Empty<byte>();
        packedV = Array.Empty<byte>();
        boundsFp16 = Array.Empty<byte>();
        error = null;

        string safeSession = SanitizeSessionId(sessionId);
        var key = new PageKey(safeSession, layerIndex, blockIndex);
        string path = GetPageFilePath(safeSession, layerIndex, blockIndex);

        if (!TryReadRawAligned(path, out byte[] raw, out error))
        {
            RemoveEntryIfPresent(key, deleteFile: false);
            return false;
        }

        if (!HorizonKvFormat.TryVerifyPage(raw, _compatHash, out header, out error))
        {
            Interlocked.Increment(ref _crcRejections);
            RemoveEntryIfPresent(key, deleteFile: false);
            return false;
        }

        if (header.LayerIndex != (uint)layerIndex || header.BlockIndex != (uint)blockIndex)
        {
            error = "page layer/block coordinate mismatch";
            return false;
        }

        HorizonKvFormat.SliceVerifiedPayloads(raw, in header, out var kSpan, out var vSpan, out var bSpan);
        packedK = kSpan.ToArray();
        packedV = vSpan.ToArray();
        boundsFp16 = bSpan.IsEmpty ? Array.Empty<byte>() : bSpan.ToArray();

        lock (_lock)
        {
            if (_entries.TryGetValue(key, out var entry))
                entry.LruTick = ++_tick;
        }
        return true;
    }

    /// <summary>
    /// Asynchronously reads and verifies a raw 4 KiB-aligned <c>GLCKV2</c> page into caller-supplied aligned memory.
    /// </summary>
    public async ValueTask<(bool Success, int BytesRead, string? Error)> ReadRawPageAlignedAsync(
        string sessionId,
        int layerIndex,
        int blockIndex,
        Memory<byte> alignedDestination,
        CancellationToken ct = default)
    {
        string safeSession = SanitizeSessionId(sessionId);
        string path = GetPageFilePath(safeSession, layerIndex, blockIndex);
        if (!File.Exists(path))
            return (false, 0, "page file missing");

        try
        {
            SafeFileHandle? handle = null;
            bool unbuffered = false;
            try
            {
                if (OperatingSystem.IsWindows())
                {
                    try
                    {
                        handle = File.OpenHandle(
                            path,
                            FileMode.Open,
                            FileAccess.Read,
                            FileShare.ReadWrite | FileShare.Delete,
                            FileOptions.Asynchronous | (FileOptions)FileFlagNoBuffering);
                        unbuffered = true;
                    }
                    catch
                    {
                        handle = null;
                    }
                }

                handle ??= File.OpenHandle(
                    path,
                    FileMode.Open,
                    FileAccess.Read,
                    FileShare.ReadWrite | FileShare.Delete,
                    FileOptions.Asynchronous | FileOptions.RandomAccess);

                long fileLen = RandomAccess.GetLength(handle);
                if (fileLen < AlignmentBytes || (fileLen & (AlignmentBytes - 1)) != 0 || fileLen > alignedDestination.Length)
                    return (false, 0, "invalid aligned page file length");

                int total = (int)fileLen;
                int offset = 0;
                while (offset < total)
                {
                    int n = await RandomAccess.ReadAsync(handle, alignedDestination.Slice(offset, total - offset), offset, ct).ConfigureAwait(false);
                    if (n == 0) break;
                    offset += n;
                }
                if (offset != total)
                    return (false, offset, "short read");

                if (!HorizonKvFormat.TryVerifyPage(alignedDestination.Span.Slice(0, total), _compatHash, out _, out string? err))
                {
                    Interlocked.Increment(ref _crcRejections);
                    return (false, 0, err);
                }

                var key = new PageKey(safeSession, layerIndex, blockIndex);
                lock (_lock)
                {
                    if (_entries.TryGetValue(key, out var e)) e.LruTick = ++_tick;
                }
                return (true, total, null);
            }
            catch (IOException) when (unbuffered)
            {
                // Fallback to buffered async I/O if volume/buffer fails unbuffered alignment
                using var fb = File.OpenHandle(
                    path,
                    FileMode.Open,
                    FileAccess.Read,
                    FileShare.ReadWrite | FileShare.Delete,
                    FileOptions.Asynchronous | FileOptions.RandomAccess);
                long fileLen = RandomAccess.GetLength(fb);
                if (fileLen < AlignmentBytes || (fileLen & (AlignmentBytes - 1)) != 0 || fileLen > alignedDestination.Length)
                    return (false, 0, "invalid aligned page file length");

                int total = (int)fileLen;
                int offset = 0;
                while (offset < total)
                {
                    int n = await RandomAccess.ReadAsync(fb, alignedDestination.Slice(offset, total - offset), offset, ct).ConfigureAwait(false);
                    if (n == 0) break;
                    offset += n;
                }
                if (offset != total)
                    return (false, offset, "short read");
                if (!HorizonKvFormat.TryVerifyPage(alignedDestination.Span.Slice(0, total), _compatHash, out _, out string? err))
                {
                    Interlocked.Increment(ref _crcRejections);
                    return (false, 0, err);
                }
                return (true, total, null);
            }
            finally
            {
                handle?.Dispose();
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return (false, 0, ex.Message);
        }
    }

    // =========================================================================
    // Phase 3: Instant Session Resume (`GLCKVS1` Manifest + Page Directory + Index)
    // =========================================================================

    /// <summary>
    /// Atomically persists the session's cold-page directory, two-level FP16 bounding-box index,
    /// and compact resident sink + recent window blobs into a CRC-64-verified <c>GLCKVS1</c> manifest
    /// for <c>&lt; 2 s</c> instant resume without re-prefill.
    /// </summary>
    public bool TrySaveSessionManifest(
        string sessionId,
        int numLayers,
        int headsKv,
        int headDim,
        int seqLen,
        int sinkTokens,
        int recentStartPos,
        int recentTokenCount,
        HorizonBoundingBoxIndex index,
        ReadOnlySpan<byte> residentSinkBlob,
        ReadOnlySpan<byte> residentRecentBlob)
    {
        ArgumentNullException.ThrowIfNull(index);
        string safeSession = SanitizeSessionId(sessionId);

        List<(int Layer, int Block)> coldPages = new();
        lock (_lock)
        {
            foreach (var kv in _entries)
            {
                if (string.Equals(kv.Key.SessionId, safeSession, StringComparison.Ordinal))
                {
                    coldPages.Add((kv.Key.LayerIndex, kv.Key.BlockIndex));
                }
            }
        }
        coldPages.Sort();

        byte[] indexBlob = index.SerializeIndexBlob();

        const int HeaderLen = 96;
        int dirBytes = coldPages.Count * 8;
        long totalLen = HeaderLen + (long)dirBytes + indexBlob.Length + residentSinkBlob.Length + residentRecentBlob.Length + 8;
        byte[] buf = GC.AllocateUninitializedArray<byte>(checked((int)totalLen));
        Span<byte> span = buf;
        span.Slice(0, HeaderLen).Clear();

        HorizonKvFormat.SessionMagic.CopyTo(span.Slice(0, 8));
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(8, 4), HorizonKvFormat.SessionFormatVersion);
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(12, 4), (uint)HeaderLen);
        _compatHash.AsSpan(0, 32).CopyTo(span.Slice(16, 32));
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(48, 4), numLayers);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(52, 4), headsKv);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(56, 4), headDim);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(60, 4), seqLen);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(64, 4), sinkTokens);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(68, 4), recentStartPos);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(72, 4), recentTokenCount);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(76, 4), coldPages.Count);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(80, 4), indexBlob.Length);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(84, 4), residentSinkBlob.Length);
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice(88, 4), residentRecentBlob.Length);
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(92, 4), 0u);

        int off = HeaderLen;
        for (int i = 0; i < coldPages.Count; i++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(span.Slice(off, 4), coldPages[i].Layer);
            BinaryPrimitives.WriteInt32LittleEndian(span.Slice(off + 4, 4), coldPages[i].Block);
            off += 8;
        }
        indexBlob.CopyTo(span.Slice(off, indexBlob.Length));
        off += indexBlob.Length;
        if (!residentSinkBlob.IsEmpty)
        {
            residentSinkBlob.CopyTo(span.Slice(off, residentSinkBlob.Length));
            off += residentSinkBlob.Length;
        }
        if (!residentRecentBlob.IsEmpty)
        {
            residentRecentBlob.CopyTo(span.Slice(off, residentRecentBlob.Length));
            off += residentRecentBlob.Length;
        }

        ulong crc = DiskPrefixCacheStore.ComputeCrc64Ecma(0UL, span.Slice(0, off));
        BinaryPrimitives.WriteUInt64LittleEndian(span.Slice(off, 8), crc);

        string finalPath = GetSessionManifestPath(safeSession);
        long seq = Interlocked.Increment(ref _writeSeq);
        string tmpPath = Path.Combine(_tmpDir, $"{_compatPrefix16}_{safeSession}_{seq}.glckvs1.tmp");
        try
        {
            using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 1, FileOptions.SequentialScan))
            {
                fs.Write(buf, 0, buf.Length);
                fs.Flush(flushToDisk: true);
            }
            File.Move(tmpPath, finalPath, overwrite: true);
            return true;
        }
        catch
        {
            TryDeleteFile(tmpPath);
            return false;
        }
    }

    /// <summary>
    /// Loads and verifies a persisted <c>GLCKVS1</c> session manifest (compat hash + CRC-64-ECMA-182).
    /// Fails closed on any corruption, truncation, or model/quant compatibility mismatch.
    /// </summary>
    public bool TryLoadSessionManifest(string sessionId, out ResumedSessionManifest? manifest, out string? error)
    {
        manifest = null;
        error = null;
        string safeSession = SanitizeSessionId(sessionId);
        string path = GetSessionManifestPath(safeSession);
        if (!File.Exists(path))
        {
            error = "session manifest not found";
            return false;
        }

        byte[] raw;
        try
        {
            raw = File.ReadAllBytes(path);
        }
        catch (Exception ex)
        {
            error = ex.Message;
            return false;
        }

        const int HeaderLen = 96;
        if (raw.Length < HeaderLen + 8)
        {
            error = "manifest truncated";
            return false;
        }

        ReadOnlySpan<byte> span = raw;
        if (!span.Slice(0, 8).SequenceEqual(HorizonKvFormat.SessionMagic))
        {
            error = "bad session manifest magic";
            return false;
        }
        uint ver = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(8, 4));
        uint hdrLen = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(12, 4));
        if (ver != HorizonKvFormat.SessionFormatVersion || hdrLen != HeaderLen)
        {
            error = "unsupported session manifest version";
            return false;
        }
        if (!span.Slice(16, 32).SequenceEqual(_compatHash))
        {
            error = "compat_hash mismatch";
            return false;
        }

        int payloadLen = raw.Length - 8;
        ulong actualCrc = DiskPrefixCacheStore.ComputeCrc64Ecma(0UL, span.Slice(0, payloadLen));
        ulong expectedCrc = BinaryPrimitives.ReadUInt64LittleEndian(span.Slice(payloadLen, 8));
        if (actualCrc != expectedCrc)
        {
            Interlocked.Increment(ref _crcRejections);
            error = "CRC64 mismatch";
            return false;
        }

        int numLayers = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(48, 4));
        int headsKv = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(52, 4));
        int headDim = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(56, 4));
        int seqLen = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(60, 4));
        int sinkTokens = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(64, 4));
        int recentStartPos = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(68, 4));
        int recentTokenCount = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(72, 4));
        int pageCount = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(76, 4));
        int indexLen = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(80, 4));
        int sinkLen = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(84, 4));
        int recentLen = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(88, 4));

        if (pageCount < 0 || indexLen < 0 || sinkLen < 0 || recentLen < 0)
        {
            error = "negative manifest section length";
            return false;
        }
        long expectedTotal = HeaderLen + (long)pageCount * 8L + indexLen + sinkLen + recentLen + 8L;
        if (expectedTotal != raw.Length)
        {
            error = "manifest section size mismatch";
            return false;
        }

        int off = HeaderLen;
        var coldPages = new List<(int, int)>(pageCount);
        for (int i = 0; i < pageCount; i++)
        {
            int l = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(off, 4));
            int b = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(off + 4, 4));
            coldPages.Add((l, b));
            off += 8;
        }

        byte[] indexBlob = span.Slice(off, indexLen).ToArray();
        off += indexLen;
        byte[] sinkBlob = sinkLen > 0 ? span.Slice(off, sinkLen).ToArray() : Array.Empty<byte>();
        off += sinkLen;
        byte[] recentBlob = recentLen > 0 ? span.Slice(off, recentLen).ToArray() : Array.Empty<byte>();

        manifest = new ResumedSessionManifest
        {
            SessionId = safeSession,
            NumLayers = numLayers,
            HeadsKv = headsKv,
            HeadDim = headDim,
            SeqLen = seqLen,
            SinkTokens = sinkTokens,
            RecentStartPos = recentStartPos,
            RecentTokenCount = recentTokenCount,
            IndexBlob = indexBlob,
            ResidentSinkBlob = sinkBlob,
            ResidentRecentBlob = recentBlob,
            ColdPages = coldPages,
        };
        return true;
    }

    private static bool WriteAlignedAtomic(string tmpPath, string finalPath, byte* alignedBuf, int totalLen)
    {
        try
        {
            bool wrote = false;
            if (OperatingSystem.IsWindows())
            {
                try
                {
                    using var direct = File.OpenHandle(
                        tmpPath,
                        FileMode.Create,
                        FileAccess.Write,
                        FileShare.None,
                        (FileOptions)FileFlagNoBuffering | FileOptions.WriteThrough);
                    RandomAccess.Write(direct, new ReadOnlySpan<byte>(alignedBuf, totalLen), 0);
                    wrote = true;
                }
                catch
                {
                    wrote = false;
                }
            }

            if (!wrote)
            {
                using var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 1, FileOptions.SequentialScan);
                fs.Write(new ReadOnlySpan<byte>(alignedBuf, totalLen));
                fs.Flush(flushToDisk: true);
            }

            // Write-once semantics: if target already exists (concurrent writer), keep existing immutable page.
            if (File.Exists(finalPath))
            {
                TryDeleteFile(tmpPath);
                return true;
            }
            File.Move(tmpPath, finalPath, overwrite: false);
            return true;
        }
        catch (IOException) when (File.Exists(finalPath))
        {
            TryDeleteFile(tmpPath);
            return true;
        }
        catch
        {
            TryDeleteFile(tmpPath);
            return false;
        }
    }

    private static bool TryReadRawAligned(string path, out byte[] raw, out string? error)
    {
        raw = Array.Empty<byte>();
        error = null;
        if (!File.Exists(path))
        {
            error = "page file missing";
            return false;
        }

        try
        {
            long fileLen = new FileInfo(path).Length;
            if (fileLen < AlignmentBytes || (fileLen & (AlignmentBytes - 1)) != 0 || fileLen > Array.MaxLength)
            {
                error = "page file not 4K-aligned or truncated";
                return false;
            }

            int total = (int)fileLen;
            byte* alignedBuf = (byte*)NativeMemory.AlignedAlloc((nuint)total, AlignmentBytes);
            try
            {
                bool readOk = false;
                if (OperatingSystem.IsWindows())
                {
                    try
                    {
                        using var direct = File.OpenHandle(
                            path,
                            FileMode.Open,
                            FileAccess.Read,
                            FileShare.ReadWrite | FileShare.Delete,
                            (FileOptions)FileFlagNoBuffering);
                        int off = 0;
                        while (off < total)
                        {
                            int n = RandomAccess.Read(direct, new Span<byte>(alignedBuf + off, total - off), off);
                            if (n == 0) break;
                            off += n;
                        }
                        readOk = off == total;
                    }
                    catch
                    {
                        readOk = false;
                    }
                }

                if (!readOk)
                {
                    using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, bufferSize: 1, FileOptions.SequentialScan);
                    fs.ReadExactly(new Span<byte>(alignedBuf, total));
                }

                raw = GC.AllocateUninitializedArray<byte>(total);
                new ReadOnlySpan<byte>(alignedBuf, total).CopyTo(raw);
                return true;
            }
            finally
            {
                NativeMemory.AlignedFree(alignedBuf);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            error = ex.Message;
            return false;
        }
    }

    private void ReloadPageDirectory()
    {
        lock (_lock)
        {
            _entries.Clear();
            _usedBytes = 0;
            if (!Directory.Exists(_pagesDir))
                return;

            string prefix = _compatPrefix16 + "_";
            var loaded = new List<DiskPageEntry>();
            Span<byte> hdrBuf = stackalloc byte[(int)HorizonKvFormat.HeaderBytes];

            foreach (string file in Directory.EnumerateFiles(_pagesDir, "*.glckv2"))
            {
                string name = Path.GetFileName(file);
                if (!name.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                    continue;

                // Validate header quickly without loading full payload (compat hash + geometry check).
                try
                {
                    using var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                    if (fs.Length < AlignmentBytes || (fs.Length & (AlignmentBytes - 1)) != 0)
                        continue;

                    fs.ReadExactly(hdrBuf);
                    if (!HorizonKvFormat.TryDecodeHeader128(hdrBuf, out var hdr))
                        continue;
                    if (!hdr.CompatHash.AsSpan().SequenceEqual(_compatHash))
                        continue;
                    if (hdr.AlignedFileBytes != (ulong)fs.Length)
                        continue;

                    // Parse session id between compat prefix and _Lxxx_Bxxxxxx.glckv2
                    string stem = Path.GetFileNameWithoutExtension(name);
                    int layerTagIdx = stem.LastIndexOf("_L", StringComparison.Ordinal);
                    if (layerTagIdx <= prefix.Length)
                        continue;
                    string sessionId = stem.Substring(prefix.Length, layerTagIdx - prefix.Length);

                    var key = new PageKey(sessionId, (int)hdr.LayerIndex, (int)hdr.BlockIndex);
                    loaded.Add(new DiskPageEntry
                    {
                        Key = key,
                        RelativePath = name,
                        FileBytes = (ulong)fs.Length,
                        LruTick = hdr.CreatedUtcTicks,
                    });
                }
                catch
                {
                    // Skip unreadable files
                }
            }

            loaded.Sort((a, b) => a.LruTick.CompareTo(b.LruTick));
            foreach (var e in loaded)
            {
                e.LruTick = ++_tick;
                _entries[e.Key] = e;
                _usedBytes += e.FileBytes;
            }

            // Enforce budget cap immediately if reopened with a smaller quota.
            EvictForBytesLocked(0UL);
        }
    }

    private bool EvictForBytesLocked(ulong incomingBytes)
    {
        if (incomingBytes > (ulong)_maxDiskBytes)
            return false;

        while (_usedBytes + incomingBytes > (ulong)_maxDiskBytes)
        {
            DiskPageEntry? oldest = null;
            foreach (var e in _entries.Values)
            {
                if (oldest == null || e.LruTick < oldest.LruTick)
                    oldest = e;
            }

            if (oldest == null)
                return false;

            _entries.Remove(oldest.Key);
            _usedBytes = _usedBytes >= oldest.FileBytes ? _usedBytes - oldest.FileBytes : 0UL;
            TryDeleteFile(Path.Combine(_pagesDir, oldest.RelativePath));
            Interlocked.Increment(ref _evictions);
        }
        return true;
    }

    private void RemoveEntryIfPresent(PageKey key, bool deleteFile)
    {
        string? fileToDelete = null;
        lock (_lock)
        {
            if (_entries.Remove(key, out var e))
            {
                _usedBytes = _usedBytes >= e.FileBytes ? _usedBytes - e.FileBytes : 0UL;
                if (deleteFile) fileToDelete = Path.Combine(_pagesDir, e.RelativePath);
            }
        }
        if (fileToDelete != null)
            TryDeleteFile(fileToDelete);
    }

    private void PurgeOrphanTempFiles()
    {
        try
        {
            if (!Directory.Exists(_tmpDir)) return;
            foreach (string tmp in Directory.EnumerateFiles(_tmpDir, "*.tmp"))
                TryDeleteFile(tmp);
        }
        catch
        {
        }
    }

    private static void TryDeleteFile(string path)
    {
        try { if (File.Exists(path)) File.Delete(path); } catch { }
    }

    public static string SanitizeSessionId(string sessionId)
    {
        if (string.IsNullOrWhiteSpace(sessionId))
            return "default";
        var sb = new StringBuilder(sessionId.Length);
        foreach (char c in sessionId)
        {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_')
                sb.Append(c);
            else
                sb.Append('_');
        }
        return sb.Length > 0 ? sb.ToString() : "default";
    }
}
