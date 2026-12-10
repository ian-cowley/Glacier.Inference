namespace Glacier.Inference.Engine;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;

/// <summary>
/// Persistent disk-backed prefix cache tier using the <c>GLCKP1</c> binary checkpoint format
/// (128-byte header, SHA-256 model/arch/quant/kv_precision/ctx compatibility hash,
/// single coalesced atomic file I/O, CRC-64-ECMA-182 integrity verification, and bounded LRU byte eviction).
/// </summary>
internal sealed class DiskPrefixCacheStore
{
    public static ReadOnlySpan<byte> Magic => "GLCKP1\0\0"u8;
    public const uint FormatVersion = 1u;
    public const uint HeaderBytes = 128u;
    public const uint TrailerBytes = 8u;
    public const uint MaxAllowedTokens = 1u << 22;

    [Flags]
    internal enum DiskCheckpointFlags : uint
    {
        None = 0u,
        Boundary = 1u << 0,
        HasKvCache = 1u << 1,
        HasGdn = 1u << 2,
        HasPle = 1u << 3,
        HasQsa = 1u << 4,
        Fp16Kv = 1u << 5,
        HasRecurrent = 1u << 6,
    }

    internal struct DiskCkptParsedHeader
    {
        public uint Version;
        public uint HeaderSize;
        public DiskCheckpointFlags Flags;
        public uint Reserved0;
        public byte[] CompatHash;
        public uint TokenCount;
        public uint Reserved1;
        public ulong LruTick;
        public uint HitCount;
        public uint Reserved2;
        public ulong KvBlobBytes;
        public ulong GdnBlobBytes;
        public ulong PleBlobBytes;
        public ulong QsaBlobBytes;
        public ulong RecurrentBlobBytes;
        public ulong CreatedUtcTicks;
    }

    internal sealed class DiskIndexEntry
    {
        public required string FileName { get; init; }
        public required int[] Tokens { get; init; }
        public DiskCheckpointFlags Flags { get; set; }
        public ulong LruTick { get; set; }
        public uint HitCount { get; set; }
        public ulong FileBytes { get; init; }
        public ulong CreatedUtcTicks { get; init; }
    }

    internal readonly struct DiskCheckpointPayload
    {
        public required string FileName { get; init; }
        public required DiskCkptParsedHeader Header { get; init; }
        public required int[] Tokens { get; init; }
        public required byte[] KvBlob { get; init; }
        public required byte[] GdnBlob { get; init; }
        public required byte[] PleBlob { get; init; }
        public required byte[] QsaBlob { get; init; }
        public required byte[] RecurrentBlob { get; init; }
    }

    private static readonly ulong[] Crc64EcmaTable = BuildCrc64EcmaTable();

    private readonly Lock _lock = new();
    private readonly string _rootDir;
    private readonly string _v1Dir;
    private readonly string _tmpDir;
    private readonly long _maxBytes;
    private readonly int _maxSeqLen;
    private readonly byte[] _compatHash;
    private readonly string _compatPrefix16;
    private readonly List<DiskIndexEntry> _index = new();
    private ulong _usedBytes;
    private ulong _tick;
    private long _writeSeq;

    public DiskPrefixCacheStore(string rootDirectory, long maxBytes, ReadOnlySpan<byte> compatHash, int maxSeqLen = 0)
    {
        if (string.IsNullOrWhiteSpace(rootDirectory))
            throw new ArgumentException("Disk cache directory must be non-empty.", nameof(rootDirectory));
        if (compatHash.Length != 32)
            throw new ArgumentException("Compatibility hash must be 32 bytes (SHA-256).", nameof(compatHash));

        _rootDir = Path.GetFullPath(rootDirectory);
        _v1Dir = Path.Combine(_rootDir, "v1");
        _tmpDir = Path.Combine(_rootDir, "tmp");
        _maxBytes = Math.Max(0L, maxBytes);
        _maxSeqLen = Math.Max(0, maxSeqLen);
        _compatHash = compatHash.ToArray();
        _compatPrefix16 = Convert.ToHexStringLower(_compatHash.AsSpan(0, 8));

        Directory.CreateDirectory(_v1Dir);
        Directory.CreateDirectory(_tmpDir);

        PurgeOrphanTempFiles();
        ReloadIndex();
    }

    public string RootDirectory => _rootDir;
    public long MaxBytes => _maxBytes;
    public long UsedBytes
    {
        get { lock (_lock) return checked((long)_usedBytes); }
    }
    public int EntryCount
    {
        get { lock (_lock) return _index.Count; }
    }
    public ReadOnlySpan<byte> CompatHash => _compatHash;

    public static long ResolveBudgetBytes(string directory, double maxGigabytes)
    {
        if (maxGigabytes > 0.0)
        {
            double bytes = maxGigabytes * (1024.0 * 1024.0 * 1024.0);
            return bytes >= long.MaxValue ? long.MaxValue : (long)bytes;
        }

        const long MaxAutoBytes = 64L * 1024 * 1024 * 1024;
        const long FallbackAutoBytes = 16L * 1024 * 1024 * 1024;
        try
        {
            string full = Path.GetFullPath(directory);
            string? root = Path.GetPathRoot(full);
            if (!string.IsNullOrEmpty(root))
            {
                var drive = new DriveInfo(root);
                if (drive.IsReady && drive.AvailableFreeSpace > 0)
                    return Math.Min(drive.AvailableFreeSpace / 2L, MaxAutoBytes);
            }
        }
        catch
        {
            // Fall back to bounded default if DriveInfo is unavailable on virtual/network mounts.
        }
        return FallbackAutoBytes;
    }

    public static ulong ComputeCrc64Ecma(ulong crc, ReadOnlySpan<byte> data)
    {
        const ulong polyMask = ~0UL;
        crc ^= polyMask;
        for (int i = 0; i < data.Length; i++)
        {
            crc = Crc64EcmaTable[(byte)(crc ^ data[i])] ^ (crc >> 8);
        }
        return crc ^ polyMask;
    }

    public static byte[] ComputeCompatHash(
        ModelWeights weights,
        KvCachePrecision kvPrecision,
        int maxSeqLen,
        string? backendTag = null)
    {
        ArgumentNullException.ThrowIfNull(weights);
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        AppendUtf8WithLength(sha, "GLACIER_CKPT_COMPAT_V1");
        AppendUtf8WithLength(sha, weights.Gguf.Architecture);
        AppendInt32(sha, (int)weights.ArchitectureFamily);
        AppendUtf8WithLength(sha, weights.Gguf.GetMetadataString("general.name", ""));
        AppendUInt32(sha, weights.Gguf.GetMetadataUInt32("general.file_type", 0u));

        AppendInt32(sha, weights.BlockCount);
        AppendInt32(sha, weights.EmbeddingLength);
        AppendInt32(sha, weights.VocabSize);
        AppendInt32(sha, weights.HeadCount);
        AppendInt32(sha, weights.HeadCountKv);
        AppendInt32(sha, weights.HeadDim);
        AppendInt32(sha, weights.ValueDim);
        AppendInt32(sha, weights.RopeDimensionCount);
        AppendSingle(sha, weights.RopeFreqBase);

        AppendInt32(sha, weights.SsmConvKernel);
        AppendInt32(sha, weights.SsmStateSize);
        AppendInt32(sha, weights.SsmGroupCount);
        AppendInt32(sha, weights.SsmTimeStepRank);
        AppendInt32(sha, weights.SsmInnerSize);

        AppendInt32(sha, weights.HyperConnectionCount);
        AppendInt32(sha, weights.HyperConnectionLowRank);
        AppendInt32(sha, weights.ExpertCount);
        AppendInt32(sha, weights.ExpertUsedCount);
        AppendInt32(sha, weights.ExpertFeedForwardLength);
        AppendInt32(sha, weights.IndexerHeadCount);
        AppendInt32(sha, weights.IndexerKeyLength);
        AppendInt32(sha, weights.IndexerTopK);

        AppendInt32(sha, (int)weights.EmbdType);
        AppendInt32(sha, (int)weights.OutType);
        AppendBool(sha, weights.HasTrellisWeights);
        AppendBool(sha, weights.PrismHadamard != null);
        if (weights.PrismHadamard != null)
        {
            AppendInt32(sha, weights.PrismHadamard.BlockSize);
            AppendUtf8WithLength(sha, weights.PrismHadamard.Transform);
        }

        for (int i = 0; i < weights.Layers.Length; i++)
        {
            var l = weights.Layers[i];
            AppendBool(sha, l.IsGdn);
            AppendBool(sha, l.IsMoe);
            AppendBool(sha, l.HasPle);
            AppendBool(sha, l.IsQsa);
            AppendInt32(sha, l.IndexerCompressRatio);
            AppendBool(sha, l.HasHyperConnections);
            AppendInt32(sha, (int)l.QkvType);
            AppendInt32(sha, (int)l.AttnGateType);
            AppendInt32(sha, (int)l.SsmOutType);
            AppendInt32(sha, (int)l.QType);
            AppendInt32(sha, (int)l.KType);
            AppendInt32(sha, (int)l.VType);
            AppendInt32(sha, (int)l.AttnOutType);
            AppendInt32(sha, (int)l.FfnGateExpsType);
            AppendInt32(sha, (int)l.FfnDownExpsType);
        }

        AppendBool(sha, weights.PleHashConfig != null);
        if (weights.PleHashConfig is { } pcfg)
        {
            AppendInt32(sha, pcfg.NgramSize);
            AppendInt32(sha, pcfg.HeadsPerNgram);
            AppendInt32(sha, pcfg.HeadDim);
            AppendInt32(sha, pcfg.ConvKernel);
            AppendInt32(sha, pcfg.EosTokenId);
            AppendInt32(sha, pcfg.ImageTokenId);
            AppendInt32(sha, pcfg.Multipliers.Length);
            for (int i = 0; i < pcfg.Multipliers.Length; i++) AppendUInt64(sha, pcfg.Multipliers[i]);
            AppendInt32(sha, pcfg.HeadVocabSizes.Length);
            for (int i = 0; i < pcfg.HeadVocabSizes.Length; i++) AppendUInt64(sha, (ulong)pcfg.HeadVocabSizes[i]);
            AppendInt32(sha, pcfg.HeadOffsets.Length);
            for (int i = 0; i < pcfg.HeadOffsets.Length; i++) AppendUInt64(sha, (ulong)pcfg.HeadOffsets[i]);
            if (weights.Gguf.TryGetTensor("per_layer_token_embd.weight", out var pt) && pt != null)
            {
                AppendInt32(sha, (int)pt.Type);
                AppendUInt64(sha, pt.GetByteSize());
            }
        }

        AppendInt32(sha, (int)kvPrecision);
        AppendInt32(sha, maxSeqLen);
        AppendUtf8WithLength(sha, backendTag ?? string.Empty);

        return sha.GetHashAndReset();
    }

    public static byte[] ComputeCompatHashFromDescriptor(
        string modelId,
        string architecture,
        string quantProfile,
        KvCachePrecision kvPrecision,
        int maxSeqLen,
        string? backendTag = null)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendUtf8WithLength(sha, "GLACIER_CKPT_COMPAT_DESC_V1");
        AppendUtf8WithLength(sha, modelId);
        AppendUtf8WithLength(sha, architecture);
        AppendUtf8WithLength(sha, quantProfile);
        AppendInt32(sha, (int)kvPrecision);
        AppendInt32(sha, maxSeqLen);
        AppendUtf8WithLength(sha, backendTag ?? string.Empty);
        return sha.GetHashAndReset();
    }

    public static ulong ComputeTokenHash64(ReadOnlySpan<int> tokens)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendInt32(sha, tokens.Length);
        Span<byte> buf = stackalloc byte[4];
        for (int i = 0; i < tokens.Length; i++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(buf, tokens[i]);
            sha.AppendData(buf);
        }
        Span<byte> digest = stackalloc byte[32];
        sha.TryGetHashAndReset(digest, out _);
        return BinaryPrimitives.ReadUInt64LittleEndian(digest);
    }

    public static void EncodeHeader128(in DiskCkptParsedHeader header, Span<byte> destination)
    {
        if (destination.Length < (int)HeaderBytes)
            throw new ArgumentException($"Header buffer must be at least {HeaderBytes} bytes.", nameof(destination));
        if (header.CompatHash == null || header.CompatHash.Length != 32)
            throw new ArgumentException("CompatHash must be 32 bytes.", nameof(header));

        destination.Slice(0, (int)HeaderBytes).Clear();
        Magic.CopyTo(destination.Slice(0, 8));
        BinaryPrimitives.WriteUInt32LittleEndian(destination.Slice(8, 4), FormatVersion);
        BinaryPrimitives.WriteUInt32LittleEndian(destination.Slice(12, 4), HeaderBytes);
        BinaryPrimitives.WriteUInt32LittleEndian(destination.Slice(16, 4), (uint)header.Flags);
        BinaryPrimitives.WriteUInt32LittleEndian(destination.Slice(20, 4), header.Reserved0);
        header.CompatHash.AsSpan(0, 32).CopyTo(destination.Slice(24, 32));
        BinaryPrimitives.WriteUInt32LittleEndian(destination.Slice(56, 4), header.TokenCount);
        BinaryPrimitives.WriteUInt32LittleEndian(destination.Slice(60, 4), header.Reserved1);
        BinaryPrimitives.WriteUInt64LittleEndian(destination.Slice(64, 8), header.LruTick);
        BinaryPrimitives.WriteUInt32LittleEndian(destination.Slice(72, 4), header.HitCount);
        BinaryPrimitives.WriteUInt32LittleEndian(destination.Slice(76, 4), header.Reserved2);
        BinaryPrimitives.WriteUInt64LittleEndian(destination.Slice(80, 8), header.KvBlobBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(destination.Slice(88, 8), header.GdnBlobBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(destination.Slice(96, 8), header.PleBlobBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(destination.Slice(104, 8), header.QsaBlobBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(destination.Slice(112, 8), header.RecurrentBlobBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(destination.Slice(120, 8), header.CreatedUtcTicks);
    }

    public static bool TryDecodeHeader128(ReadOnlySpan<byte> source, out DiskCkptParsedHeader header)
    {
        header = default;
        if (source.Length < (int)HeaderBytes)
            return false;
        if (!source.Slice(0, 8).SequenceEqual(Magic))
            return false;

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(source.Slice(8, 4));
        uint hdrBytes = BinaryPrimitives.ReadUInt32LittleEndian(source.Slice(12, 4));
        if (version != FormatVersion || hdrBytes != HeaderBytes)
            return false;

        uint tokenCount = BinaryPrimitives.ReadUInt32LittleEndian(source.Slice(56, 4));
        if (tokenCount == 0 || tokenCount > MaxAllowedTokens)
            return false;

        header = new DiskCkptParsedHeader
        {
            Version = version,
            HeaderSize = hdrBytes,
            Flags = (DiskCheckpointFlags)BinaryPrimitives.ReadUInt32LittleEndian(source.Slice(16, 4)),
            Reserved0 = BinaryPrimitives.ReadUInt32LittleEndian(source.Slice(20, 4)),
            CompatHash = source.Slice(24, 32).ToArray(),
            TokenCount = tokenCount,
            Reserved1 = BinaryPrimitives.ReadUInt32LittleEndian(source.Slice(60, 4)),
            LruTick = BinaryPrimitives.ReadUInt64LittleEndian(source.Slice(64, 8)),
            HitCount = BinaryPrimitives.ReadUInt32LittleEndian(source.Slice(72, 4)),
            Reserved2 = BinaryPrimitives.ReadUInt32LittleEndian(source.Slice(76, 4)),
            KvBlobBytes = BinaryPrimitives.ReadUInt64LittleEndian(source.Slice(80, 8)),
            GdnBlobBytes = BinaryPrimitives.ReadUInt64LittleEndian(source.Slice(88, 8)),
            PleBlobBytes = BinaryPrimitives.ReadUInt64LittleEndian(source.Slice(96, 8)),
            QsaBlobBytes = BinaryPrimitives.ReadUInt64LittleEndian(source.Slice(104, 8)),
            RecurrentBlobBytes = BinaryPrimitives.ReadUInt64LittleEndian(source.Slice(112, 8)),
            CreatedUtcTicks = BinaryPrimitives.ReadUInt64LittleEndian(source.Slice(120, 8)),
        };
        return true;
    }

    public static bool TryComputeExpectedFileSize(in DiskCkptParsedHeader header, out ulong totalBytes)
    {
        totalBytes = 0;
        if (header.TokenCount == 0 || header.TokenCount > MaxAllowedTokens)
            return false;

        ulong total = HeaderBytes;
        if (!TryAddChecked(total, (ulong)header.TokenCount * 4UL, out total)) return false;
        if (!TryAddChecked(total, header.KvBlobBytes, out total)) return false;
        if (!TryAddChecked(total, header.GdnBlobBytes, out total)) return false;
        if (!TryAddChecked(total, header.PleBlobBytes, out total)) return false;
        if (!TryAddChecked(total, header.QsaBlobBytes, out total)) return false;
        if (!TryAddChecked(total, header.RecurrentBlobBytes, out total)) return false;
        if (!TryAddChecked(total, TrailerBytes, out total)) return false;
        totalBytes = total;
        return true;
    }

    public bool ContainsExact(ReadOnlySpan<int> tokens)
    {
        if (tokens.IsEmpty) return false;
        lock (_lock)
        {
            return FindExactIndexLocked(tokens) >= 0;
        }
    }

    public int FindLongestMatchLength(ReadOnlySpan<int> promptTokens, int maxReuseAllowed)
    {
        if (promptTokens.IsEmpty || maxReuseAllowed <= 0) return 0;
        lock (_lock)
        {
            int best = 0;
            for (int i = 0; i < _index.Count; i++)
            {
                var e = _index[i];
                int len = e.Tokens.Length;
                if (len <= best || len > maxReuseAllowed) continue;
                if (e.Tokens.AsSpan().SequenceEqual(promptTokens.Slice(0, len)))
                    best = len;
            }
            return best;
        }
    }

    public bool TrySave(
        ReadOnlySpan<int> tokens,
        DiskCheckpointFlags flags,
        ReadOnlySpan<byte> kvBlob,
        ReadOnlySpan<byte> gdnBlob,
        ReadOnlySpan<byte> pleBlob,
        ReadOnlySpan<byte> qsaBlob,
        ReadOnlySpan<byte> recurrentBlob,
        uint hitCount = 1u)
    {
        if (_maxBytes <= 0 || tokens.IsEmpty || (uint)tokens.Length > MaxAllowedTokens)
            return false;
        if (_maxSeqLen > 0 && tokens.Length > _maxSeqLen)
            return false;

        if (!kvBlob.IsEmpty) flags |= DiskCheckpointFlags.HasKvCache;
        if (!gdnBlob.IsEmpty) flags |= DiskCheckpointFlags.HasGdn;
        if (!pleBlob.IsEmpty) flags |= DiskCheckpointFlags.HasPle;
        if (!qsaBlob.IsEmpty) flags |= DiskCheckpointFlags.HasQsa;
        if (!recurrentBlob.IsEmpty) flags |= DiskCheckpointFlags.HasRecurrent;

        ulong lruTick;
        ulong createdUtc = (ulong)DateTime.UtcNow.Ticks;
        DiskCkptParsedHeader header;
        ulong totalBytes;
        string fname;
        string tmpPath;
        string finalPath;

        lock (_lock)
        {
            int existingIdx = FindExactIndexLocked(tokens);
            if (existingIdx >= 0)
            {
                var existing = _index[existingIdx];
                if ((existing.Flags & flags) == flags)
                {
                    existing.LruTick = ++_tick;
                    existing.HitCount = Math.Max(existing.HitCount, hitCount);
                    return true;
                }
                RemoveEntryAtLocked(existingIdx, deleteFile: true);
            }

            lruTick = ++_tick;
            header = new DiskCkptParsedHeader
            {
                Version = FormatVersion,
                HeaderSize = HeaderBytes,
                Flags = flags,
                CompatHash = _compatHash,
                TokenCount = (uint)tokens.Length,
                LruTick = lruTick,
                HitCount = hitCount,
                KvBlobBytes = (ulong)kvBlob.Length,
                GdnBlobBytes = (ulong)gdnBlob.Length,
                PleBlobBytes = (ulong)pleBlob.Length,
                QsaBlobBytes = (ulong)qsaBlob.Length,
                RecurrentBlobBytes = (ulong)recurrentBlob.Length,
                CreatedUtcTicks = createdUtc,
            };

            if (!TryComputeExpectedFileSize(in header, out totalBytes) || totalBytes > (ulong)_maxBytes)
                return false;

            if (!EvictForBytesLocked(totalBytes))
                return false;

            ulong tokHash = ComputeTokenHash64(tokens);
            Span<byte> tokHashBytes = stackalloc byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(tokHashBytes, tokHash);
            string id16 = Convert.ToHexStringLower(tokHashBytes);
            fname = $"{_compatPrefix16}_{id16}.ckpt";
            long seq = Interlocked.Increment(ref _writeSeq);
            tmpPath = Path.Combine(_tmpDir, $"{_compatPrefix16}_{id16}_{seq}.tmp");
            finalPath = Path.Combine(_v1Dir, fname);
        }

        // Perform single coalesced file write outside the metadata lock.
        if (!WriteCheckpointCoalescedAtomic(
                tmpPath,
                finalPath,
                in header,
                tokens,
                kvBlob,
                gdnBlob,
                pleBlob,
                qsaBlob,
                recurrentBlob,
                totalBytes))
        {
            return false;
        }

        lock (_lock)
        {
            // Re-check budget & duplicates in case concurrent writers raced.
            int dupIdx = FindExactIndexLocked(tokens);
            if (dupIdx >= 0)
            {
                var dup = _index[dupIdx];
                if (dup.FileName == fname)
                {
                    _usedBytes -= dup.FileBytes;
                    _index.RemoveAt(dupIdx);
                }
                else
                {
                    RemoveEntryAtLocked(dupIdx, deleteFile: true);
                }
            }

            if (!EvictForBytesLocked(totalBytes))
            {
                TryDeleteFile(finalPath);
                return false;
            }

            _index.Add(new DiskIndexEntry
            {
                FileName = fname,
                Tokens = tokens.ToArray(),
                Flags = flags,
                LruTick = lruTick,
                HitCount = hitCount,
                FileBytes = totalBytes,
                CreatedUtcTicks = createdUtc,
            });
            _usedBytes += totalBytes;
        }

        return true;
    }

    public bool TryLoadLongestMatch(
        ReadOnlySpan<int> promptTokens,
        int maxReuseAllowed,
        out DiskCheckpointPayload payload)
    {
        return TryLoadLongestMatch(promptTokens, maxReuseAllowed, minLengthExclusive: 0, out payload);
    }

    public bool TryLoadLongestMatch(
        ReadOnlySpan<int> promptTokens,
        int maxReuseAllowed,
        int minLengthExclusive,
        out DiskCheckpointPayload payload)
    {
        payload = default;
        if (promptTokens.IsEmpty || maxReuseAllowed <= minLengthExclusive)
            return false;

        while (true)
        {
            DiskIndexEntry? candidate = null;
            lock (_lock)
            {
                int bestLen = minLengthExclusive;
                for (int i = 0; i < _index.Count; i++)
                {
                    var e = _index[i];
                    int len = e.Tokens.Length;
                    if (len <= bestLen || len > maxReuseAllowed)
                        continue;
                    if (e.Tokens.AsSpan().SequenceEqual(promptTokens.Slice(0, len)))
                    {
                        bestLen = len;
                        candidate = e;
                    }
                }
            }

            if (candidate == null)
                return false;

            string filePath = Path.Combine(_v1Dir, candidate.FileName);
            if (TryReadFullVerified(filePath, _compatHash, out var hdr, out var loaded, out _) &&
                loaded.Tokens.Length == candidate.Tokens.Length &&
                loaded.Tokens.AsSpan().SequenceEqual(candidate.Tokens))
            {
                lock (_lock)
                {
                    candidate.LruTick = ++_tick;
                    candidate.HitCount++;
                }
                payload = loaded;
                return true;
            }

            // Corrupt, truncated, or tampered checkpoint: purge and try next longest match.
            InvalidateEntry(candidate.FileName, deleteFile: true);
        }
    }

    public void InvalidateEntry(string fileName, bool deleteFile = true)
    {
        if (string.IsNullOrEmpty(fileName)) return;
        lock (_lock)
        {
            for (int i = 0; i < _index.Count; i++)
            {
                if (string.Equals(_index[i].FileName, fileName, StringComparison.Ordinal))
                {
                    RemoveEntryAtLocked(i, deleteFile);
                    return;
                }
            }
        }
        if (deleteFile)
        {
            TryDeleteFile(Path.Combine(_v1Dir, fileName));
        }
    }

    public static bool TryReadFullVerified(
        string filePath,
        ReadOnlySpan<byte> expectedCompatHash,
        out DiskCkptParsedHeader header,
        out DiskCheckpointPayload payload,
        out string? error)
    {
        header = default;
        payload = default;
        error = null;

        if (expectedCompatHash.Length != 32)
        {
            error = "invalid expected compat_hash length";
            return false;
        }

        if (!File.Exists(filePath))
        {
            error = "file missing";
            return false;
        }

        byte[] raw;
        try
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1, FileOptions.SequentialScan);
            long fileLen = fs.Length;
            if (fileLen < (long)(HeaderBytes + TrailerBytes) || fileLen > Array.MaxLength)
            {
                error = "file missing or truncated";
                return false;
            }

            int totalLen = (int)fileLen;
            raw = GC.AllocateUninitializedArray<byte>(totalLen);
            fs.ReadExactly(raw, 0, totalLen);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            error = $"read failed: {ex.Message}";
            return false;
        }

        ReadOnlySpan<byte> span = raw;
        if (!TryDecodeHeader128(span.Slice(0, (int)HeaderBytes), out header))
        {
            error = "bad magic/version/header";
            return false;
        }

        if (!header.CompatHash.AsSpan().SequenceEqual(expectedCompatHash))
        {
            error = "compat_hash mismatch";
            return false;
        }

        if (!TryComputeExpectedFileSize(in header, out ulong expectedSize) || expectedSize != (ulong)raw.Length)
        {
            error = "file size mismatch";
            return false;
        }

        int payloadLen = raw.Length - (int)TrailerBytes;
        ulong actualCrc = ComputeCrc64Ecma(0UL, span.Slice(0, payloadLen));
        ulong expectedCrc = BinaryPrimitives.ReadUInt64LittleEndian(span.Slice(payloadLen, (int)TrailerBytes));
        if (actualCrc != expectedCrc)
        {
            error = "CRC64 mismatch";
            return false;
        }

        int offset = (int)HeaderBytes;
        int tokenCount = (int)header.TokenCount;
        var tokens = new int[tokenCount];
        for (int i = 0; i < tokenCount; i++)
        {
            tokens[i] = BinaryPrimitives.ReadInt32LittleEndian(span.Slice(offset + i * 4, 4));
        }
        offset += tokenCount * 4;

        byte[] kvBlob = SliceToArray(span, ref offset, (int)header.KvBlobBytes);
        byte[] gdnBlob = SliceToArray(span, ref offset, (int)header.GdnBlobBytes);
        byte[] pleBlob = SliceToArray(span, ref offset, (int)header.PleBlobBytes);
        byte[] qsaBlob = SliceToArray(span, ref offset, (int)header.QsaBlobBytes);
        byte[] recurrentBlob = SliceToArray(span, ref offset, (int)header.RecurrentBlobBytes);

        payload = new DiskCheckpointPayload
        {
            FileName = Path.GetFileName(filePath),
            Header = header,
            Tokens = tokens,
            KvBlob = kvBlob,
            GdnBlob = gdnBlob,
            PleBlob = pleBlob,
            QsaBlob = qsaBlob,
            RecurrentBlob = recurrentBlob,
        };
        return true;
    }

    private static byte[] SliceToArray(ReadOnlySpan<byte> source, ref int offset, int length)
    {
        if (length == 0) return Array.Empty<byte>();
        byte[] dst = source.Slice(offset, length).ToArray();
        offset += length;
        return dst;
    }

    private static bool WriteCheckpointCoalescedAtomic(
        string tmpPath,
        string finalPath,
        in DiskCkptParsedHeader header,
        ReadOnlySpan<int> tokens,
        ReadOnlySpan<byte> kvBlob,
        ReadOnlySpan<byte> gdnBlob,
        ReadOnlySpan<byte> pleBlob,
        ReadOnlySpan<byte> qsaBlob,
        ReadOnlySpan<byte> recurrentBlob,
        ulong totalBytes)
    {
        try
        {
            if (totalBytes <= (ulong)Array.MaxLength)
            {
                int totalLen = (int)totalBytes;
                byte[] buffer = GC.AllocateUninitializedArray<byte>(totalLen);
                Span<byte> span = buffer;
                EncodeHeader128(in header, span);

                int offset = (int)HeaderBytes;
                for (int i = 0; i < tokens.Length; i++)
                {
                    BinaryPrimitives.WriteInt32LittleEndian(span.Slice(offset + i * 4, 4), tokens[i]);
                }
                offset += tokens.Length * 4;

                CopyBlob(kvBlob, span, ref offset);
                CopyBlob(gdnBlob, span, ref offset);
                CopyBlob(pleBlob, span, ref offset);
                CopyBlob(qsaBlob, span, ref offset);
                CopyBlob(recurrentBlob, span, ref offset);

                ulong crc = ComputeCrc64Ecma(0UL, span.Slice(0, offset));
                BinaryPrimitives.WriteUInt64LittleEndian(span.Slice(offset, (int)TrailerBytes), crc);

                using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 1, FileOptions.SequentialScan))
                {
                    fs.Write(buffer, 0, totalLen);
                    fs.Flush(flushToDisk: true);
                }
            }
            else
            {
                Span<byte> hdrBuf = stackalloc byte[(int)HeaderBytes];
                EncodeHeader128(in header, hdrBuf);
                byte[] tokRaw = new byte[tokens.Length * 4];
                for (int i = 0; i < tokens.Length; i++)
                    BinaryPrimitives.WriteInt32LittleEndian(tokRaw.AsSpan(i * 4, 4), tokens[i]);

                ulong crc = 0UL;
                crc = ComputeCrc64Ecma(crc, hdrBuf);
                crc = ComputeCrc64Ecma(crc, tokRaw);
                crc = ComputeCrc64Ecma(crc, kvBlob);
                crc = ComputeCrc64Ecma(crc, gdnBlob);
                crc = ComputeCrc64Ecma(crc, pleBlob);
                crc = ComputeCrc64Ecma(crc, qsaBlob);
                crc = ComputeCrc64Ecma(crc, recurrentBlob);
                Span<byte> crcBuf = stackalloc byte[(int)TrailerBytes];
                BinaryPrimitives.WriteUInt64LittleEndian(crcBuf, crc);

                using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 1 << 20, FileOptions.SequentialScan))
                {
                    fs.Write(hdrBuf);
                    fs.Write(tokRaw);
                    if (!kvBlob.IsEmpty) fs.Write(kvBlob);
                    if (!gdnBlob.IsEmpty) fs.Write(gdnBlob);
                    if (!pleBlob.IsEmpty) fs.Write(pleBlob);
                    if (!qsaBlob.IsEmpty) fs.Write(qsaBlob);
                    if (!recurrentBlob.IsEmpty) fs.Write(recurrentBlob);
                    fs.Write(crcBuf);
                    fs.Flush(flushToDisk: true);
                }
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CopyBlob(ReadOnlySpan<byte> blob, Span<byte> dst, ref int offset)
    {
        if (blob.IsEmpty) return;
        blob.CopyTo(dst.Slice(offset, blob.Length));
        offset += blob.Length;
    }

    private void PurgeOrphanTempFiles()
    {
        try
        {
            foreach (string tmp in Directory.EnumerateFiles(_tmpDir))
            {
                TryDeleteFile(tmp);
            }
        }
        catch
        {
        }
    }

    private void ReloadIndex()
    {
        if (_maxBytes <= 0 || !Directory.Exists(_v1Dir))
            return;

        ulong maxLru = 0;
        byte[] hdrBuf = new byte[(int)HeaderBytes];

        foreach (string path in Directory.EnumerateFiles(_v1Dir, "*.ckpt"))
        {
            try
            {
                using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 4096, FileOptions.SequentialScan);
                long fileLen = fs.Length;
                if (fileLen < (long)(HeaderBytes + TrailerBytes))
                    continue;

                fs.ReadExactly(hdrBuf, 0, (int)HeaderBytes);
                if (!TryDecodeHeader128(hdrBuf, out var hdr))
                    continue;
                if (!hdr.CompatHash.AsSpan().SequenceEqual(_compatHash))
                    continue;
                if (_maxSeqLen > 0 && hdr.TokenCount > (uint)_maxSeqLen)
                    continue;
                if (!TryComputeExpectedFileSize(in hdr, out ulong expectedSz) || expectedSz != (ulong)fileLen)
                    continue;

                int tokByteLen = checked((int)hdr.TokenCount * 4);
                byte[] tokRaw = new byte[tokByteLen];
                fs.ReadExactly(tokRaw, 0, tokByteLen);
                var tokens = new int[hdr.TokenCount];
                for (int i = 0; i < tokens.Length; i++)
                {
                    tokens[i] = BinaryPrimitives.ReadInt32LittleEndian(tokRaw.AsSpan(i * 4, 4));
                }

                maxLru = Math.Max(maxLru, hdr.LruTick);
                _usedBytes += (ulong)fileLen;
                _index.Add(new DiskIndexEntry
                {
                    FileName = Path.GetFileName(path),
                    Tokens = tokens,
                    Flags = hdr.Flags,
                    LruTick = hdr.LruTick,
                    HitCount = hdr.HitCount,
                    FileBytes = (ulong)fileLen,
                    CreatedUtcTicks = hdr.CreatedUtcTicks,
                });
            }
            catch
            {
                // Ignore unreadable or partially written files during startup scan.
            }
        }

        _tick = Math.Max(_tick, maxLru);
        EvictForBytesLocked(0UL);
    }

    private int FindExactIndexLocked(ReadOnlySpan<int> tokens)
    {
        for (int i = 0; i < _index.Count; i++)
        {
            if (_index[i].Tokens.AsSpan().SequenceEqual(tokens))
                return i;
        }
        return -1;
    }

    private bool EvictForBytesLocked(ulong needBytes)
    {
        if (_maxBytes <= 0 || needBytes > (ulong)_maxBytes)
            return false;

        while (_usedBytes + needBytes > (ulong)_maxBytes)
        {
            if (_index.Count == 0)
                return false;

            int victimIdx = 0;
            ulong victimTick = _index[0].LruTick;
            ulong victimCreated = _index[0].CreatedUtcTicks;
            for (int i = 1; i < _index.Count; i++)
            {
                var cur = _index[i];
                if (cur.LruTick < victimTick || (cur.LruTick == victimTick && cur.CreatedUtcTicks < victimCreated))
                {
                    victimTick = cur.LruTick;
                    victimCreated = cur.CreatedUtcTicks;
                    victimIdx = i;
                }
            }

            RemoveEntryAtLocked(victimIdx, deleteFile: true);
        }

        return true;
    }

    private void RemoveEntryAtLocked(int idx, bool deleteFile)
    {
        var entry = _index[idx];
        if (deleteFile)
        {
            TryDeleteFile(Path.Combine(_v1Dir, entry.FileName));
        }
        _usedBytes = _usedBytes >= entry.FileBytes ? _usedBytes - entry.FileBytes : 0UL;
        int last = _index.Count - 1;
        if (idx < last)
            _index[idx] = _index[last];
        _index.RemoveAt(last);
    }

    private static void TryDeleteFile(string path)
    {
        try
        {
            if (File.Exists(path))
                File.Delete(path);
        }
        catch
        {
        }
    }

    private static bool TryAddChecked(ulong a, ulong b, out ulong result)
    {
        if (a > ulong.MaxValue - b)
        {
            result = 0;
            return false;
        }
        result = a + b;
        return true;
    }

    private static ulong[] BuildCrc64EcmaTable()
    {
        const ulong poly = 0xC96C5795D7870F42UL; // CRC-64-ECMA-182 reflected
        var table = new ulong[256];
        for (ulong i = 0; i < 256; i++)
        {
            ulong c = i;
            for (int b = 0; b < 8; b++)
            {
                c = (c & 1UL) != 0 ? (c >> 1) ^ poly : (c >> 1);
            }
            table[i] = c;
        }
        return table;
    }

    private static void AppendUtf8WithLength(IncrementalHash sha, string value)
    {
        int byteCount = Encoding.UTF8.GetByteCount(value);
        AppendInt32(sha, byteCount);
        if (byteCount == 0) return;
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        sha.AppendData(bytes);
    }

    private static void AppendInt32(IncrementalHash sha, int value)
    {
        Span<byte> buf = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(buf, value);
        sha.AppendData(buf);
    }

    private static void AppendUInt32(IncrementalHash sha, uint value)
    {
        Span<byte> buf = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(buf, value);
        sha.AppendData(buf);
    }

    private static void AppendUInt64(IncrementalHash sha, ulong value)
    {
        Span<byte> buf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(buf, value);
        sha.AppendData(buf);
    }

    private static void AppendSingle(IncrementalHash sha, float value)
    {
        Span<byte> buf = stackalloc byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(buf, value);
        sha.AppendData(buf);
    }

    private static void AppendBool(IncrementalHash sha, bool value)
    {
        Span<byte> buf = stackalloc byte[1];
        buf[0] = value ? (byte)1 : (byte)0;
        sha.AppendData(buf);
    }
}
