namespace Glacier.Inference.Memory;

using System;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Engine;

/// <summary>
/// Flags stored in the 128-byte <c>GLCKV2</c> paged 3-bit TurboQuant header.
/// </summary>
[Flags]
public enum Glckv2PageFlags : uint
{
    None = 0u,

    /// <summary>
    /// When set, Key words use 3-bit Beta Lloyd-Max bit-plane packing (CUDA/Vulkan TQ3 layout).
    /// When clear, Key words use 2-bit Beta Lloyd-Max + 1-bit QJL residual layout (Metal 4 layout).
    /// Both formats have the exact same packed byte stride per (pos, kvh).
    /// </summary>
    KeyBitPlane3Bit = 1u << 0,

    /// <summary>Page includes an embedded FP16 pre-RoPE K_min / K_max bounding-box envelope.</summary>
    HasPreRopeBounds = 1u << 1,

    /// <summary>Write-once immutable cold page (never mutated in place after creation).</summary>
    WriteOnceImmutable = 1u << 2,
}

/// <summary>
/// Parsed 128-byte header of a 4 KiB-aligned <c>GLCKV2</c> cold KV page file.
/// Binary layout matches <c>Glacier.Engine/include/strix/horizon_kv.h</c> byte-for-byte.
/// </summary>
public struct Glckv2PageHeader
{
    public uint Version;
    public uint HeaderSize;
    public Glckv2PageFlags Flags;
    public uint LayerIndex;
    public byte[] CompatHash;
    public uint BlockIndex;
    public uint TokenCount;
    public uint HeadCountKv;
    public uint HeadDim;
    public uint SlotBytes;
    public uint Reserved0;
    public ulong KPayloadBytes;
    public ulong VPayloadBytes;
    public ulong BoundsBytes;
    public ulong UnpaddedContentBytes;
    public ulong AlignedFileBytes;
    public ulong CreatedUtcTicks;
}

/// <summary>
/// Configuration for Pillar 24 HorizonKV sparse NVMe paging over 3-bit TurboQuant KV caches.
/// </summary>
public sealed class HorizonKvConfig
{
    public const int TokensPerBlock = 64;
    public const int BlocksPerSuperblock = 16;
    public const int TokensPerSuperblock = TokensPerBlock * BlocksPerSuperblock; // 1,024
    public const int AlignmentBytes = 4096;
    public const long DefaultMaxDiskBytes = 20L * 1024 * 1024 * 1024; // 20 GB bounded LRU quota
    public const long DefaultHostLruBytes = 128L * 1024 * 1024;       // 128 MB pinned host RAM LRU

    /// <summary>Number of initial attention sink tokens permanently pinned in VRAM (4..8).</summary>
    public int ResidentSinkTokens { get; init; } = 8;

    /// <summary>Number of most-recent tokens permanently pinned in VRAM (1,024..4,096).</summary>
    public int ResidentRecentTokens { get; init; } = 2048;

    /// <summary>Number of cold 64-token blocks fetched per decode token per global layer (16..64).</summary>
    public int TopKColdBlocks { get; init; } = 32;

    /// <summary>Maximum on-disk cold-page footprint in bytes before LRU eviction (default 20 GB).</summary>
    public long MaxDiskBytes { get; init; } = DefaultMaxDiskBytes;

    /// <summary>Pinned host RAM LRU cache budget in bytes in front of NVMe (default 128 MB, recommended 64..256 MB).</summary>
    public long HostLruCacheBytes { get; init; } = DefaultHostLruBytes;

    /// <summary>Minimum sequential read throughput (MB/s) required to keep NVMe paging auto-enabled.</summary>
    public double MinSequentialReadMBps { get; init; } = 500.0;

    /// <summary>Minimum random 32 KiB read throughput (MB/s) required to keep NVMe paging auto-enabled.</summary>
    public double MinRandomReadMBps { get; init; } = 250.0;

    /// <summary>RoPE base frequency used for pre-RoPE query inverse-rotation and frequency-envelope bounds.</summary>
    public float RopeFreqBase { get; init; } = 1_000_000.0f;

    /// <summary>Optional RoPE dimension count (0 = full head_dim).</summary>
    public int RopeDimensionCount { get; init; } = 0;

    /// <summary>True for NeoX split-half RoPE pairing, false for interleaved adjacent pairs.</summary>
    public bool IsNeoxRope { get; init; } = true;

    /// <summary>
    /// Per-layer sliding window size (<c>0</c> = global full-attention layer routed through <c>GLCKV2</c>;
    /// <c>&gt; 0</c> = local SWA ring layer skipped by NVMe paging). If null/empty, all layers are global.
    /// </summary>
    public int[]? SlidingWindowPerLayer { get; init; }

    public bool IsGlobalLayer(int layerIndex)
    {
        if (SlidingWindowPerLayer == null || SlidingWindowPerLayer.Length == 0)
            return true;
        if ((uint)layerIndex >= (uint)SlidingWindowPerLayer.Length)
            return false;
        return SlidingWindowPerLayer[layerIndex] <= 0;
    }

    public int EffectiveSinkTokens => Math.Clamp(ResidentSinkTokens, 4, 8);
    public int EffectiveRecentTokens => Math.Clamp(ResidentRecentTokens, 64, 4096);
    public int EffectiveTopK => Math.Clamp(TopKColdBlocks, 1, 64);

    /// <summary>
    /// Computes the exact active KV VRAM footprint (bytes) for the resident sink + recent window +
    /// retrieved sparse cold-block staging buffer across all global layers.
    /// Independent of total sequence length (constant from 32K through 1M+ tokens).
    /// </summary>
    public long ComputeActiveKvVramBytes(int numGlobalLayers, int headsKv, int headDim)
    {
        int slotBytes = HorizonKvFormat.GetTurboQuant3SlotBytes(headDim);
        long activeTokensPerLayer = EffectiveSinkTokens + EffectiveRecentTokens + (long)EffectiveTopK * TokensPerBlock;
        // K + V packed 3-bit TurboQuant slots per global layer
        return checked(activeTokensPerLayer * headsKv * slotBytes * 2L * numGlobalLayers);
    }
}

/// <summary>
/// Binary codec for <c>GLCKV2</c> 4 KiB-aligned 3-bit TurboQuant cold KV pages and
/// pure-C# reference 3-bit Beta Lloyd-Max + FWHT encoder/decoder matching <c>turboquant_lean_attn.cuh</c>.
/// </summary>
public static class HorizonKvFormat
{
    public static ReadOnlySpan<byte> PageMagic => "GLCKV2\0\0"u8;
    public static ReadOnlySpan<byte> SessionMagic => "GLCKVS1\0"u8;
    public const uint PageFormatVersion = 2u;
    public const uint SessionFormatVersion = 1u;
    public const uint HeaderBytes = 128u;
    public const uint TrailerBytes = 8u;
    public const uint AlignmentBytes = 4096u;
    public const uint SeedPi = 0x51A7F3C1u;

    private static readonly float[] Beta3_64  = [-2.113078f, -1.331041f, -0.751995f, -0.244316f, 0.244316f, 0.751995f, 1.331041f, 2.113078f];
    private static readonly float[] Beta3_128 = [-2.134700f, -1.340248f, -0.756223f, -0.245515f, 0.245515f, 0.756223f, 1.340248f, 2.134700f];
    private static readonly float[] Beta3_256 = [-2.145686f, -1.344144f, -0.757731f, -0.246021f, 0.246021f, 0.757731f, 1.344144f, 2.145686f];
    private static readonly float[] Beta3_512 = [-2.152806f, -1.347982f, -0.760219f, -0.247019f, 0.247019f, 0.760219f, 1.347982f, 2.152806f];

    /// <summary>
    /// Exact packed 3-bit TurboQuant slot size in bytes per <c>(pos, kvh)</c> vector:
    /// <c>28 B</c> (d=64), <c>52 B</c> (d=128), <c>100 B</c> (d=256), <c>196 B</c> (d=512).
    /// </summary>
    public static int GetTurboQuant3SlotBytes(int headDim) => headDim switch
    {
        64 => 28,
        128 => 52,
        256 => 100,
        512 => 196,
        _ => throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}}, got {headDim}.")
    };

    /// <summary>Returns packed uint32 word count per (pos, kvh) slot: <c>1 + 3 * (headDim / 32)</c>.</summary>
    public static int GetTurboQuant3SlotWords(int headDim) => GetTurboQuant3SlotBytes(headDim) / 4;

    /// <summary>Rounds <paramref name="bytes"/> up to the nearest 4,096-byte Direct-I/O alignment boundary.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ulong AlignUp4K(ulong bytes) => (bytes + AlignmentBytes - 1UL) & ~((ulong)AlignmentBytes - 1UL);

    public static ulong ComputeAlignedPageFileBytes(int tokenCount, int headsKv, int headDim, bool includeBounds)
    {
        int slotBytes = GetTurboQuant3SlotBytes(headDim);
        ulong kvHalf = (ulong)tokenCount * (ulong)headsKv * (ulong)slotBytes;
        ulong boundsBytes = includeBounds ? (ulong)headsKv * (ulong)headDim * 4UL : 0UL; // FP16 min + FP16 max
        ulong unpadded = HeaderBytes + kvHalf + kvHalf + boundsBytes;
        return AlignUp4K(unpadded + TrailerBytes);
    }

    public static void EncodeHeader128(in Glckv2PageHeader header, Span<byte> dst)
    {
        if (dst.Length < (int)HeaderBytes)
            throw new ArgumentException($"Header buffer must be at least {HeaderBytes} bytes.", nameof(dst));
        if (header.CompatHash == null || header.CompatHash.Length != 32)
            throw new ArgumentException("CompatHash must be 32 bytes (SHA-256).", nameof(header));

        dst.Slice(0, (int)HeaderBytes).Clear();
        PageMagic.CopyTo(dst.Slice(0, 8));
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(8, 4), PageFormatVersion);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(12, 4), HeaderBytes);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(16, 4), (uint)header.Flags);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(20, 4), header.LayerIndex);
        header.CompatHash.AsSpan(0, 32).CopyTo(dst.Slice(24, 32));
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(56, 4), header.BlockIndex);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(60, 4), header.TokenCount);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(64, 4), header.HeadCountKv);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(68, 4), header.HeadDim);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(72, 4), header.SlotBytes);
        BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(76, 4), header.Reserved0);
        BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(80, 8), header.KPayloadBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(88, 8), header.VPayloadBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(96, 8), header.BoundsBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(104, 8), header.UnpaddedContentBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(112, 8), header.AlignedFileBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(120, 8), header.CreatedUtcTicks);
    }

    public static bool TryDecodeHeader128(ReadOnlySpan<byte> src, out Glckv2PageHeader header)
    {
        header = default;
        if (src.Length < (int)HeaderBytes)
            return false;
        if (!src.Slice(0, 8).SequenceEqual(PageMagic))
            return false;

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(8, 4));
        uint hdrBytes = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(12, 4));
        if (version != PageFormatVersion || hdrBytes != HeaderBytes)
            return false;

        uint tokenCount = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(60, 4));
        uint headsKv = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(64, 4));
        uint headDim = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(68, 4));
        uint slotBytes = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(72, 4));

        if (tokenCount == 0 || tokenCount > HorizonKvConfig.TokensPerBlock)
            return false;
        if (headsKv == 0 || headsKv > 1024)
            return false;
        if (headDim is not (64u or 128u or 256u or 512u))
            return false;
        if (slotBytes != (uint)GetTurboQuant3SlotBytes((int)headDim))
            return false;

        ulong kBytes = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice(80, 8));
        ulong vBytes = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice(88, 8));
        ulong boundsBytes = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice(96, 8));
        ulong unpadded = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice(104, 8));
        ulong aligned = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice(112, 8));

        ulong expectedHalf = (ulong)tokenCount * headsKv * slotBytes;
        if (kBytes != expectedHalf || vBytes != expectedHalf)
            return false;
        ulong expectedBounds = (boundsBytes == 0UL) ? 0UL : ((ulong)headsKv * headDim * 4UL);
        if (boundsBytes != expectedBounds)
            return false;
        ulong expectedUnpadded = HeaderBytes + kBytes + vBytes + boundsBytes;
        if (unpadded != expectedUnpadded)
            return false;
        ulong expectedAligned = AlignUp4K(expectedUnpadded + TrailerBytes);
        if (aligned != expectedAligned || (aligned & (AlignmentBytes - 1UL)) != 0UL)
            return false;

        header = new Glckv2PageHeader
        {
            Version = version,
            HeaderSize = hdrBytes,
            Flags = (Glckv2PageFlags)BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(16, 4)),
            LayerIndex = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(20, 4)),
            CompatHash = src.Slice(24, 32).ToArray(),
            BlockIndex = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(56, 4)),
            TokenCount = tokenCount,
            HeadCountKv = headsKv,
            HeadDim = headDim,
            SlotBytes = slotBytes,
            Reserved0 = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(76, 4)),
            KPayloadBytes = kBytes,
            VPayloadBytes = vBytes,
            BoundsBytes = boundsBytes,
            UnpaddedContentBytes = unpadded,
            AlignedFileBytes = aligned,
            CreatedUtcTicks = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice(120, 8)),
        };
        return true;
    }

    /// <summary>
    /// Serializes a write-once 4 KiB-aligned <c>GLCKV2</c> page with 128-byte header, packed K/V bytes,
    /// optional FP16 pre-RoPE bounds, zero padding, and trailing CRC-64-ECMA-182 checksum.
    /// </summary>
    public static int EncodePage(
        uint layerIndex,
        uint blockIndex,
        int tokenCount,
        int headsKv,
        int headDim,
        ReadOnlySpan<byte> compatHash,
        ReadOnlySpan<byte> packedK,
        ReadOnlySpan<byte> packedV,
        ReadOnlySpan<byte> preRopeBoundsFp16,
        Glckv2PageFlags flags,
        Span<byte> destination)
    {
        if (compatHash.Length != 32)
            throw new ArgumentException("CompatHash must be 32 bytes.", nameof(compatHash));
        if (tokenCount <= 0 || tokenCount > HorizonKvConfig.TokensPerBlock)
            throw new ArgumentOutOfRangeException(nameof(tokenCount));

        int slotBytes = GetTurboQuant3SlotBytes(headDim);
        int expectedKvBytes = checked(tokenCount * headsKv * slotBytes);
        if (packedK.Length != expectedKvBytes)
            throw new ArgumentException($"packedK length {packedK.Length} != expected {expectedKvBytes}.", nameof(packedK));
        if (packedV.Length != expectedKvBytes)
            throw new ArgumentException($"packedV length {packedV.Length} != expected {expectedKvBytes}.", nameof(packedV));

        int expectedBoundsBytes = preRopeBoundsFp16.IsEmpty ? 0 : checked(headsKv * headDim * 4);
        if (preRopeBoundsFp16.Length != expectedBoundsBytes)
            throw new ArgumentException($"Bounds byte length {preRopeBoundsFp16.Length} != expected {expectedBoundsBytes}.", nameof(preRopeBoundsFp16));

        ulong unpadded = HeaderBytes + (ulong)expectedKvBytes * 2UL + (ulong)expectedBoundsBytes;
        ulong aligned = AlignUp4K(unpadded + TrailerBytes);
        int totalLen = checked((int)aligned);
        if (destination.Length < totalLen)
            throw new ArgumentException($"Destination buffer too small ({destination.Length} < {totalLen}).", nameof(destination));

        Glckv2PageFlags effFlags = flags | Glckv2PageFlags.WriteOnceImmutable;
        if (expectedBoundsBytes > 0) effFlags |= Glckv2PageFlags.HasPreRopeBounds;

        var header = new Glckv2PageHeader
        {
            Version = PageFormatVersion,
            HeaderSize = HeaderBytes,
            Flags = effFlags,
            LayerIndex = layerIndex,
            CompatHash = compatHash.ToArray(),
            BlockIndex = blockIndex,
            TokenCount = (uint)tokenCount,
            HeadCountKv = (uint)headsKv,
            HeadDim = (uint)headDim,
            SlotBytes = (uint)slotBytes,
            Reserved0 = 0u,
            KPayloadBytes = (ulong)expectedKvBytes,
            VPayloadBytes = (ulong)expectedKvBytes,
            BoundsBytes = (ulong)expectedBoundsBytes,
            UnpaddedContentBytes = unpadded,
            AlignedFileBytes = aligned,
            CreatedUtcTicks = (ulong)DateTime.UtcNow.Ticks,
        };

        EncodeHeader128(in header, destination);
        int off = (int)HeaderBytes;
        packedK.CopyTo(destination.Slice(off, expectedKvBytes));
        off += expectedKvBytes;
        packedV.CopyTo(destination.Slice(off, expectedKvBytes));
        off += expectedKvBytes;
        if (expectedBoundsBytes > 0)
        {
            preRopeBoundsFp16.CopyTo(destination.Slice(off, expectedBoundsBytes));
            off += expectedBoundsBytes;
        }

        int crcOffset = totalLen - (int)TrailerBytes;
        if (crcOffset > off)
        {
            destination.Slice(off, crcOffset - off).Clear();
        }

        ulong crc = DiskPrefixCacheStore.ComputeCrc64Ecma(0UL, destination.Slice(0, crcOffset));
        BinaryPrimitives.WriteUInt64LittleEndian(destination.Slice(crcOffset, (int)TrailerBytes), crc);
        return totalLen;
    }

    /// <summary>
    /// Validates magic, header geometry, SHA-256 compat hash, 4K alignment, and CRC-64-ECMA-182 trailer.
    /// Fails closed on any mismatch or single-bit corruption.
    /// </summary>
    public static bool TryVerifyPage(
        ReadOnlySpan<byte> rawPage,
        ReadOnlySpan<byte> expectedCompatHash,
        out Glckv2PageHeader header,
        out string? error)
    {
        header = default;
        error = null;

        if (expectedCompatHash.Length != 32)
        {
            error = "invalid expected compat_hash length";
            return false;
        }

        if (rawPage.Length < (int)AlignmentBytes || (rawPage.Length & ((int)AlignmentBytes - 1)) != 0)
        {
            error = "page not 4K-aligned or truncated";
            return false;
        }

        if (!TryDecodeHeader128(rawPage, out header))
        {
            error = "invalid GLCKV2 header";
            return false;
        }

        if (!header.CompatHash.AsSpan().SequenceEqual(expectedCompatHash))
        {
            error = "compat_hash mismatch";
            return false;
        }

        if (header.AlignedFileBytes != (ulong)rawPage.Length)
        {
            error = "aligned page length mismatch";
            return false;
        }

        int crcOffset = rawPage.Length - (int)TrailerBytes;
        ulong actualCrc = DiskPrefixCacheStore.ComputeCrc64Ecma(0UL, rawPage.Slice(0, crcOffset));
        ulong expectedCrc = BinaryPrimitives.ReadUInt64LittleEndian(rawPage.Slice(crcOffset, (int)TrailerBytes));
        if (actualCrc != expectedCrc)
        {
            error = "CRC64 mismatch";
            return false;
        }

        return true;
    }

    /// <summary>
    /// Extracts zero-copy payload slices from an already-verified <c>GLCKV2</c> page buffer.
    /// </summary>
    public static void SliceVerifiedPayloads(
        ReadOnlySpan<byte> verifiedPage,
        in Glckv2PageHeader header,
        out ReadOnlySpan<byte> packedK,
        out ReadOnlySpan<byte> packedV,
        out ReadOnlySpan<byte> boundsFp16)
    {
        int kLen = (int)header.KPayloadBytes;
        int vLen = (int)header.VPayloadBytes;
        int bLen = (int)header.BoundsBytes;
        int off = (int)HeaderBytes;
        packedK = verifiedPage.Slice(off, kLen);
        off += kLen;
        packedV = verifiedPage.Slice(off, vLen);
        off += vLen;
        boundsFp16 = bLen > 0 ? verifiedPage.Slice(off, bLen) : ReadOnlySpan<byte>.Empty;
    }

    // =========================================================================
    // Exact 3-Bit TurboQuant Reference Codec (matches turboquant_lean_attn.cuh)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Rademacher(uint idx, uint seed = SeedPi)
    {
        uint x = (idx + 1u) * 0x9E3779B9u ^ seed;
        x ^= x >> 16;
        x *= 0x85EBCA6Bu;
        x ^= x >> 13;
        x *= 0xC2B2AE35u;
        x ^= x >> 16;
        return (x & 1u) != 0u ? -1.0f : 1.0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Beta3Centroid(int headDim, uint idx, float invSqrtD)
    {
        float[] tbl = headDim <= 64 ? Beta3_64 : headDim <= 128 ? Beta3_128 : headDim <= 256 ? Beta3_256 : Beta3_512;
        return tbl[idx & 7u] * invSqrtD;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static uint Quant3(float yScaled, int headDim)
    {
        float b0 = headDim <= 64 ? 1.722060f : headDim <= 128 ? 1.737474f : headDim <= 256 ? 1.744915f : 1.750394f;
        float b1 = headDim <= 64 ? 1.041518f : headDim <= 128 ? 1.048236f : headDim <= 256 ? 1.050938f : 1.054101f;
        float b2 = headDim <= 64 ? 0.498156f : headDim <= 128 ? 0.500869f : headDim <= 256 ? 0.501876f : 0.503619f;
        float a = MathF.Abs(yScaled);
        uint mag = a < b2 ? 0u : (a < b1 ? 1u : (a < b0 ? 2u : 3u));
        return yScaled < 0.0f ? (3u - mag) : (4u + mag);
    }

    public static void FwhtNormalizedInPlace(Span<float> buf)
    {
        int n = buf.Length;
        for (int step = 1; step < n; step <<= 1)
        {
            int stride = step << 1;
            for (int blk = 0; blk < n; blk += stride)
            {
                for (int i = 0; i < step; i++)
                {
                    float a = buf[blk + i];
                    float b = buf[blk + i + step];
                    buf[blk + i] = a + b;
                    buf[blk + i + step] = a - b;
                }
            }
        }
        float invSqrt = 1.0f / MathF.Sqrt(n);
        for (int i = 0; i < n; i++) buf[i] *= invSqrt;
    }

    /// <summary>Applies forward orthonormal rotation <c>Pi(x) = (1/sqrt(d)) * H_d * D_sigma1 * x</c>.</summary>
    public static void RotateForwardPi(ReadOnlySpan<float> src, Span<float> dst, float scale = 1.0f)
    {
        int d = src.Length;
        for (int i = 0; i < d; i++)
        {
            dst[i] = src[i] * scale * Rademacher((uint)i, SeedPi);
        }
        FwhtNormalizedInPlace(dst.Slice(0, d));
    }

    /// <summary>Applies inverse orthonormal rotation <c>Pi^T(y) = D_sigma1 * (1/sqrt(d)) * H_d * y</c>.</summary>
    public static void RotateInversePiInPlace(Span<float> buf)
    {
        FwhtNormalizedInPlace(buf);
        for (int i = 0; i < buf.Length; i++)
        {
            buf[i] *= Rademacher((uint)i, SeedPi);
        }
    }

    /// <summary>
    /// Encodes a single float vector of length <c>headDim in {64,128,256,512}</c> into packed 3-bit
    /// TurboQuant words matching <c>tq3_pack_kv_block</c> in <c>turboquant_lean_attn.cuh</c>.
    /// </summary>
    public static void EncodeTurboQuant3Vector(ReadOnlySpan<float> vec, Span<byte> dstBytes, bool debiasKeyNorm)
    {
        int hd = vec.Length;
        int slotBytes = GetTurboQuant3SlotBytes(hd);
        if (dstBytes.Length < slotBytes)
            throw new ArgumentException($"Destination too small ({dstBytes.Length} < {slotBytes}).", nameof(dstBytes));

        Span<float> buf = stackalloc float[hd];
        float sumSq = 0f;
        for (int i = 0; i < hd; i++)
        {
            float v = float.IsFinite(vec[i]) ? vec[i] : 0f;
            buf[i] = v;
            sumSq += v * v;
        }

        float norm = MathF.Sqrt(sumSq);
        float invNorm = norm > 1e-12f ? (1.0f / norm) : 0f;
        for (int i = 0; i < hd; i++)
        {
            buf[i] = (buf[i] * invNorm) * Rademacher((uint)i, SeedPi);
        }
        FwhtNormalizedInPlace(buf);

        Span<uint> words = MemoryMarshal.Cast<byte, uint>(dstBytes.Slice(0, slotBytes));
        int blocks32 = hd >> 5;
        float sqrtD = MathF.Sqrt(hd);
        float invSqrtD = 1.0f / sqrtD;
        float proj = 0f;

        for (int b = 0; b < blocks32; b++)
        {
            uint b0 = 0u, b1 = 0u, b2 = 0u;
            int baseIdx = b * 32;
            for (int lane = 0; lane < 32; lane++)
            {
                float y = buf[baseIdx + lane];
                uint q = Quant3(y * sqrtD, hd);
                if (debiasKeyNorm)
                {
                    proj += y * Beta3Centroid(hd, q, invSqrtD);
                }
                b0 |= (q & 1u) << lane;
                b1 |= ((q >> 1) & 1u) << lane;
                b2 |= ((q >> 2) & 1u) << lane;
            }
            words[1 + b * 3 + 0] = b0;
            words[1 + b * 3 + 1] = b1;
            words[1 + b * 3 + 2] = b2;
        }

        float storedNorm = (debiasKeyNorm && proj > 0.5f) ? (norm / proj) : norm;
        storedNorm = float.IsFinite(storedNorm) ? Math.Clamp(storedNorm, -65504f, 65504f) : 0f;
        ushort hNorm = BitConverter.HalfToUInt16Bits((Half)storedNorm);
        words[0] = hNorm; // low 16 bits = norm, high 16 bits = 0.0h
    }

    /// <summary>
    /// Computes the exact dot product <c>&lt;qRot, k_packed&gt;</c> where <c>qRot = Pi(q * attnScale)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float DotTurboQuant3Key(ReadOnlySpan<float> qRot, ReadOnlySpan<byte> packedK, int headDim)
    {
        int slotBytes = GetTurboQuant3SlotBytes(headDim);
        ReadOnlySpan<uint> words = MemoryMarshal.Cast<byte, uint>(packedK.Slice(0, slotBytes));
        float kNorm = (float)BitConverter.UInt16BitsToHalf((ushort)(words[0] & 0xFFFFu));
        if (kNorm == 0f) return 0f;

        float invSqrtD = 1.0f / MathF.Sqrt(headDim);
        float[] tbl = headDim <= 64 ? Beta3_64 : headDim <= 128 ? Beta3_128 : headDim <= 256 ? Beta3_256 : Beta3_512;
        int blocks32 = headDim >> 5;
        float dp = 0f;

        for (int b = 0; b < blocks32; b++)
        {
            uint b0 = words[1 + b * 3 + 0];
            uint b1 = words[1 + b * 3 + 1];
            uint b2 = words[1 + b * 3 + 2];
            int baseIdx = b << 5;
            for (int lane = 0; lane < 32; lane++)
            {
                uint q = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1) | (((b2 >> lane) & 1u) << 2);
                dp += qRot[baseIdx + lane] * tbl[q];
            }
        }
        return kNorm * invSqrtD * dp;
    }

    /// <summary>
    /// Accumulates <c>accRot += weight * v_packed_rot</c> directly in the rotated domain.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void AccumulateTurboQuant3Value(ReadOnlySpan<byte> packedV, int headDim, float weight, Span<float> accRot)
    {
        int slotBytes = GetTurboQuant3SlotBytes(headDim);
        ReadOnlySpan<uint> words = MemoryMarshal.Cast<byte, uint>(packedV.Slice(0, slotBytes));
        float vNorm = (float)BitConverter.UInt16BitsToHalf((ushort)(words[0] & 0xFFFFu));
        if (vNorm == 0f || weight == 0f) return;

        float scale = weight * vNorm / MathF.Sqrt(headDim);
        float[] tbl = headDim <= 64 ? Beta3_64 : headDim <= 128 ? Beta3_128 : headDim <= 256 ? Beta3_256 : Beta3_512;
        int blocks32 = headDim >> 5;

        for (int b = 0; b < blocks32; b++)
        {
            uint b0 = words[1 + b * 3 + 0];
            uint b1 = words[1 + b * 3 + 1];
            uint b2 = words[1 + b * 3 + 2];
            int baseIdx = b << 5;
            for (int lane = 0; lane < 32; lane++)
            {
                uint q = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1) | (((b2 >> lane) & 1u) << 2);
                accRot[baseIdx + lane] += scale * tbl[q];
            }
        }
    }
}
