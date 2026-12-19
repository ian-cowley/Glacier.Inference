namespace Glacier.Inference.Cli;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using Glacier.Codec.Compression.Entropy;
using Glacier.Codec.Cryptography.Envelope;
using Glacier.Codec.Hashing.Blake3;
using Glacier.Inference.Compression;

/// <summary>
/// Result of a lossless NeuralZip compression operation.
/// </summary>
public sealed record NeuralZipCompressResult
{
    public required byte[] ArchiveBytes { get; init; }
    public required int RawBytes { get; init; }
    public required int UnsealedArchiveBytes { get; init; }
    public required int TokenCount { get; init; }
    public required int PrecisionBits { get; init; }
    public required double TheoreticalSurprisalBits { get; init; }
    public required bool IsSealed { get; init; }
    public required byte[] Blake3Hash { get; init; }
    public required TimeSpan Elapsed { get; init; }

    public double BitsPerByte => RawBytes > 0 ? ArchiveBytes.Length * 8.0 / RawBytes : 0.0;
    public double CompressionRatio => ArchiveBytes.Length > 0 ? (double)RawBytes / ArchiveBytes.Length : 0.0;
    public double TokensPerSecond => Elapsed.TotalSeconds > 0 ? TokenCount / Elapsed.TotalSeconds : 0.0;
}

/// <summary>
/// Result of a lossless NeuralZip decompression operation.
/// </summary>
public sealed record NeuralZipDecompressResult
{
    public required byte[] PayloadBytes { get; init; }
    public required int TokenCount { get; init; }
    public required int PrecisionBits { get; init; }
    public required bool WasSealed { get; init; }
    public required byte[] Blake3Hash { get; init; }
    public required TimeSpan Elapsed { get; init; }

    public double TokensPerSecond => Elapsed.TotalSeconds > 0 ? TokenCount / Elapsed.TotalSeconds : 0.0;
}

/// <summary>
/// Scored line entry for <c>glacier-ai surprisal</c> anomaly detection.
/// </summary>
public readonly record struct LineSurprisalEntry(
    int LineNumber,
    string LineText,
    int TokenCount,
    double SurprisalBits,
    double BitsPerChar);

/// <summary>
/// Aggregate surprisal analysis report for <c>glacier-ai surprisal</c>.
/// </summary>
public sealed record SurprisalReport
{
    public required int ByteCount { get; init; }
    public required int TokenCount { get; init; }
    public required double TotalBits { get; init; }
    public required TimeSpan Elapsed { get; init; }
    public required IReadOnlyList<LineSurprisalEntry> TopAnomalousLines { get; init; }

    public double BitsPerByte => ByteCount > 0 ? TotalBits / ByteCount : 0.0;
    public double ImpliedCompressionRatio => TotalBits > 0.0 ? (ByteCount * 8.0) / TotalBits : 0.0;
    public double TokensPerSecond => Elapsed.TotalSeconds > 0 ? TokenCount / Elapsed.TotalSeconds : 0.0;
}

/// <summary>
/// Pure C#, Native AOT lossless NeuralZip archive codec (<c>GNZ1</c>) combining
/// <see cref="NeuralProbabilityProvider"/>, <see cref="RangeEncoder"/>/<see cref="RangeDecoder"/>,
/// 32-byte <see cref="Blake3Hasher"/> integrity verification, and optional <see cref="GlacierEnvelope"/>
/// Argon2id + AES-256-GCM-SIV sealing.
/// </summary>
public static class NeuralZipArchive
{
    private static ReadOnlySpan<byte> Magic => "GNZ1"u8;
    private static ReadOnlySpan<byte> GpqcMagic => "GPQC"u8;
    private static ReadOnlySpan<byte> EnvelopeAad => "Glacier.NeuralZip:v1"u8;
    public const int HeaderBytes = 48; // 4 magic + 4 rawLen + 4 tokCount + 1 prec + 1 flags + 2 reserved + 32 blake3

    public static bool IsSealedEnvelope(ReadOnlySpan<byte> data)
        => data.Length >= 4 && data.Slice(0, 4).SequenceEqual(GpqcMagic);

    public static NeuralZipCompressResult Compress(
        ReadOnlySpan<byte> payload,
        ReadOnlySpan<int> tokens,
        NeuralProbabilityProvider provider,
        bool useBosToken,
        bool enableOnlineTemperature,
        ReadOnlySpan<char> sealPassphrase = default)
    {
        ArgumentNullException.ThrowIfNull(provider);
        var sw = Stopwatch.StartNew();

        byte[] blake3 = new byte[32];
        Blake3Hasher.Hash(payload, blake3);

        int precisionBits = provider.PrecisionBits;
        byte[] gnzBuf = new byte[HeaderBytes + Math.Max(64, tokens.Length * 4 + 64)];
        Magic.CopyTo(gnzBuf.AsSpan(0, 4));
        BinaryPrimitives.WriteInt32LittleEndian(gnzBuf.AsSpan(4, 4), payload.Length);
        BinaryPrimitives.WriteInt32LittleEndian(gnzBuf.AsSpan(8, 4), tokens.Length);
        gnzBuf[12] = (byte)precisionBits;
        gnzBuf[13] = (byte)((useBosToken ? 1 : 0) | (enableOnlineTemperature ? 2 : 0));
        gnzBuf[14] = 0;
        gnzBuf[15] = 0;
        blake3.CopyTo(gnzBuf.AsSpan(16, 32));

        uint[] cdf = new uint[provider.VocabSize + 1];
        var encoder = new RangeEncoder(gnzBuf.AsSpan(HeaderBytes));
        provider.Reset(useBosToken: useBosToken);

        double totalBits = 0.0;
        for (int t = 0; t < tokens.Length; t++)
        {
            int tok = tokens[t];
            totalBits += provider.ComputeExactSurprisalBits(tok);
            provider.ComputeNextCdf(cdf);
            encoder.Encode(tok, cdf, precisionBits);

            if (t + 1 < tokens.Length)
            {
                provider.Advance(tok);
            }
        }

        encoder.Flush();
        int gnzLen = HeaderBytes + encoder.BytesWritten;
        byte[] gnzBytes = gnzBuf.AsSpan(0, gnzLen).ToArray();

        bool isSealed = !sealPassphrase.IsEmpty;
        byte[] finalBytes = isSealed
            ? GlacierEnvelope.Encrypt(gnzBytes, sealPassphrase, associatedData: EnvelopeAad)
            : gnzBytes;

        sw.Stop();
        return new NeuralZipCompressResult
        {
            ArchiveBytes = finalBytes,
            RawBytes = payload.Length,
            UnsealedArchiveBytes = gnzLen,
            TokenCount = tokens.Length,
            PrecisionBits = precisionBits,
            TheoreticalSurprisalBits = totalBits,
            IsSealed = isSealed,
            Blake3Hash = blake3,
            Elapsed = sw.Elapsed
        };
    }

    public static NeuralZipDecompressResult Decompress(
        ReadOnlySpan<byte> archiveBytes,
        Func<int, bool, NeuralProbabilityProvider> providerFactory,
        Func<int, byte[]> tokenToBytes,
        ReadOnlySpan<char> sealPassphrase = default)
    {
        ArgumentNullException.ThrowIfNull(providerFactory);
        ArgumentNullException.ThrowIfNull(tokenToBytes);

        var sw = Stopwatch.StartNew();
        bool wasSealed = IsSealedEnvelope(archiveBytes);
        byte[]? unsealedBuf = null;
        ReadOnlySpan<byte> gnzSpan;

        if (wasSealed)
        {
            if (sealPassphrase.IsEmpty)
                throw new InvalidOperationException("Archive is sealed with GlacierEnvelope (.gpqc). Supply --seal <passphrase-env> to decrypt.");
            unsealedBuf = GlacierEnvelope.Decrypt(archiveBytes, sealPassphrase, associatedData: EnvelopeAad);
            gnzSpan = unsealedBuf;
        }
        else
        {
            gnzSpan = archiveBytes;
        }

        if (gnzSpan.Length < HeaderBytes || !gnzSpan.Slice(0, 4).SequenceEqual(Magic))
            throw new InvalidDataException("Invalid GNZ1 NeuralZip archive header.");

        int expectedRawLen = BinaryPrimitives.ReadInt32LittleEndian(gnzSpan.Slice(4, 4));
        int tokenCount = BinaryPrimitives.ReadInt32LittleEndian(gnzSpan.Slice(8, 4));
        int precisionBits = gnzSpan[12];
        byte flags = gnzSpan[13];
        bool useBos = (flags & 1) != 0;
        bool enableOnlineTemp = (flags & 2) != 0;
        ReadOnlySpan<byte> expectedHash = gnzSpan.Slice(16, 32);

        if (expectedRawLen < 0 || tokenCount < 0)
            throw new InvalidDataException("Corrupt GNZ1 header lengths.");
        if (precisionBits <= 0 || precisionBits > 24)
            throw new InvalidDataException($"Invalid GNZ1 precisionBits ({precisionBits}).");

        NeuralProbabilityProvider provider = providerFactory(precisionBits, enableOnlineTemp);
        uint[] cdf = new uint[provider.VocabSize + 1];
        var decoder = new RangeDecoder(gnzSpan.Slice(HeaderBytes));
        provider.Reset(useBosToken: useBos);

        const int MaxInitialStreamCapacity = 4 * 1024 * 1024;
        long estFromTokens = (long)tokenCount * 4L;
        long estFromArchive = Math.Max(256L, (long)gnzSpan.Length * 16L);
        int initialCapacity = (int)Math.Min(Math.Max((long)expectedRawLen, estFromTokens), Math.Min(estFromArchive, MaxInitialStreamCapacity));
        using var ms = new MemoryStream(Math.Max(0, initialCapacity));
        for (int t = 0; t < tokenCount; t++)
        {
            provider.ComputeNextCdf(cdf);
            int tok = decoder.Decode(cdf, precisionBits);
            byte[] piece = tokenToBytes(tok);
            if (piece.Length > 0)
            {
                ms.Write(piece, 0, piece.Length);
            }

            if (t + 1 < tokenCount)
            {
                provider.Advance(tok);
            }
        }

        byte[] payload = ms.ToArray();
        byte[] actualHash = new byte[32];
        Blake3Hasher.Hash(payload, actualHash);

        if (payload.Length != expectedRawLen || !actualHash.AsSpan().SequenceEqual(expectedHash))
        {
            throw new InvalidDataException(
                $"BLAKE3 integrity check failed on NeuralZip decompression (expected {expectedRawLen} B, got {payload.Length} B). " +
                "Ensure the exact same GGUF model and backend used for compression are supplied.");
        }

        sw.Stop();
        return new NeuralZipDecompressResult
        {
            PayloadBytes = payload,
            TokenCount = tokenCount,
            PrecisionBits = precisionBits,
            WasSealed = wasSealed,
            Blake3Hash = actualHash,
            Elapsed = sw.Elapsed
        };
    }

    public static SurprisalReport AnalyzeLineSurprisal(
        string text,
        Func<string, int[]> encodeFunc,
        NeuralProbabilityProvider provider,
        bool useBosToken,
        int newlineTokenId = -1,
        int topK = 10)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(encodeFunc);
        ArgumentNullException.ThrowIfNull(provider);

        var sw = Stopwatch.StartNew();
        int byteCount = Encoding.UTF8.GetByteCount(text);

        var lines = new List<(int LineNo, string Line)>();
        int pos = 0;
        int lineNo = 1;
        while (pos < text.Length)
        {
            int nl = text.IndexOf('\n', pos);
            int end = nl < 0 ? text.Length : nl;
            string rawLine = text.Substring(pos, end - pos).TrimEnd('\r');
            if (rawLine.Length > 0)
            {
                lines.Add((lineNo, rawLine));
            }
            pos = nl < 0 ? text.Length : nl + 1;
            lineNo++;
        }

        provider.Reset(useBosToken: useBosToken);
        var entries = new List<LineSurprisalEntry>(lines.Count);
        var minDensityByLine = new Dictionary<string, double>(StringComparer.Ordinal);
        int totalTokens = 0;
        double totalBits = 0.0;

        for (int i = 0; i < lines.Count; i++)
        {
            var (ln, lineText) = lines[i];
            int[] toks = encodeFunc(lineText);
            double bits = 0.0;
            for (int t = 0; t < toks.Length; t++)
            {
                int tok = toks[t];
                bits += provider.ComputeExactSurprisalBits(tok);
                provider.Advance(tok);
            }
            if (newlineTokenId >= 0 && i + 1 < lines.Count)
            {
                provider.Advance(newlineTokenId);
            }

            totalTokens += toks.Length;
            totalBits += bits;
            double bpc = lineText.Length > 0 ? bits / lineText.Length : 0.0;

            if (!minDensityByLine.TryGetValue(lineText, out double prevMin) || bpc < prevMin)
            {
                minDensityByLine[lineText] = bpc;
            }
            entries.Add(new LineSurprisalEntry(ln, lineText, toks.Length, bits, bpc));
        }

        // Apply repetition-aware minimum density to suppress cold-start spikes on duplicated boilerplate lines
        for (int i = 0; i < entries.Count; i++)
        {
            var e = entries[i];
            if (minDensityByLine.TryGetValue(e.LineText, out double minBpc) && minBpc < e.BitsPerChar)
            {
                entries[i] = e with { BitsPerChar = minBpc, SurprisalBits = minBpc * e.LineText.Length };
            }
        }

        entries.Sort((a, b) =>
        {
            int cmp = b.BitsPerChar.CompareTo(a.BitsPerChar);
            return cmp != 0 ? cmp : a.LineNumber.CompareTo(b.LineNumber);
        });

        int take = Math.Min(Math.Max(1, topK), entries.Count);
        sw.Stop();
        return new SurprisalReport
        {
            ByteCount = byteCount,
            TokenCount = totalTokens,
            TotalBits = totalBits,
            Elapsed = sw.Elapsed,
            TopAnomalousLines = entries.GetRange(0, take)
        };
    }
}
