namespace Glacier.Inference.Engine;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Represents a sorted subset of full-vocabulary token IDs used by a filtered draft output head
/// (e.g., ASCII/Latin/punctuation-only drafting for English code/chat prompts).
/// </summary>
public sealed class DraftVocabularySubset
{
    private static readonly byte[] Magic = "GDVB"u8.ToArray();
    private const int BinaryVersion = 1;
    private const int DirectLookupMaxVocab = 524_288;

    private readonly int[] _subsetTokenIds;
    private readonly ushort[]? _tokenToSubsetU16;
    private readonly int[]? _tokenToSubsetI32;

    public int FullVocabSize { get; }
    public int SubsetSize => _subsetTokenIds.Length;
    public ReadOnlyMemory<int> SubsetTokenIds => _subsetTokenIds;

    private DraftVocabularySubset(int fullVocabSize, int[] sortedUniqueTokenIds)
    {
        FullVocabSize = fullVocabSize;
        _subsetTokenIds = sortedUniqueTokenIds;

        // L2/L3-resident O(1) map eliminates 14+ random binary-search branches per probe.
        if (fullVocabSize <= DirectLookupMaxVocab)
        {
            if (sortedUniqueTokenIds.Length <= ushort.MaxValue - 1)
            {
                _tokenToSubsetU16 = new ushort[fullVocabSize];
                Array.Fill(_tokenToSubsetU16, ushort.MaxValue);
                for (int i = 0; i < sortedUniqueTokenIds.Length; i++)
                {
                    _tokenToSubsetU16[sortedUniqueTokenIds[i]] = (ushort)i;
                }
            }
            else
            {
                _tokenToSubsetI32 = new int[fullVocabSize];
                Array.Fill(_tokenToSubsetI32, -1);
                for (int i = 0; i < sortedUniqueTokenIds.Length; i++)
                {
                    _tokenToSubsetI32[sortedUniqueTokenIds[i]] = i;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int MapSubsetIndexToTokenId(int subsetIndex) => _subsetTokenIds[subsetIndex];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int FindSubsetIndex(int tokenId)
    {
        if ((uint)tokenId >= (uint)FullVocabSize)
            return -1;
        if (_tokenToSubsetU16 != null)
        {
            ushort slot = _tokenToSubsetU16[tokenId];
            return slot == ushort.MaxValue ? -1 : slot;
        }
        if (_tokenToSubsetI32 != null)
        {
            return _tokenToSubsetI32[tokenId];
        }
        return Array.BinarySearch(_subsetTokenIds, tokenId);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool ContainsTokenId(int tokenId) => FindSubsetIndex(tokenId) >= 0;

    /// <summary>
    /// Builds a normalized, deduplicated ascending <see cref="DraftVocabularySubset"/> from arbitrary token IDs.
    /// </summary>
    public static DraftVocabularySubset FromTokenIds(int fullVocabSize, ReadOnlySpan<int> tokenIds)
    {
        if (fullVocabSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(fullVocabSize), "Full vocabulary size must be positive.");

        var unique = new HashSet<int>(tokenIds.Length);
        for (int i = 0; i < tokenIds.Length; i++)
        {
            int id = tokenIds[i];
            if ((uint)id >= (uint)fullVocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), id, $"Token ID must be in [0, {fullVocabSize}).");
            unique.Add(id);
        }

        if (unique.Count == 0)
            throw new ArgumentException("Draft vocabulary subset must contain at least one token ID.", nameof(tokenIds));

        int[] sorted = new int[unique.Count];
        unique.CopyTo(sorted);
        Array.Sort(sorted);
        return new DraftVocabularySubset(fullVocabSize, sorted);
    }

    /// <summary>
    /// Filters a <see cref="BpeTokenizer"/> vocabulary for lightweight draft-head projection.
    /// Default filtering keeps ASCII, whitespace, Latin-1/Latin Extended, General Punctuation,
    /// special/control/stop tokens, and single-byte fallback tokens while excluding CJK/Kana/Hangul blocks
    /// unless listed in <paramref name="mandatoryTokenIds"/>.
    /// </summary>
    public static DraftVocabularySubset FromLanguageFilter(
        BpeTokenizer tokenizer,
        Func<string, int, bool>? includePredicate = null,
        ReadOnlySpan<int> mandatoryTokenIds = default)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        int vocabSize = tokenizer.VocabSize;
        if (vocabSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(tokenizer), "Tokenizer vocabulary must be non-empty.");

        var unique = new HashSet<int>(Math.Min(vocabSize, 65536));

        for (int i = 0; i < mandatoryTokenIds.Length; i++)
        {
            int id = mandatoryTokenIds[i];
            if ((uint)id < (uint)vocabSize)
            {
                unique.Add(id);
            }
        }

        if ((uint)tokenizer.BosTokenId < (uint)vocabSize) unique.Add(tokenizer.BosTokenId);
        if ((uint)tokenizer.EosTokenId < (uint)vocabSize) unique.Add(tokenizer.EosTokenId);
        if ((uint)tokenizer.PadTokenId < (uint)vocabSize) unique.Add(tokenizer.PadTokenId);

        for (int id = 0; id < vocabSize; id++)
        {
            if (unique.Contains(id)) continue;

            if (tokenizer.IsStopToken(id))
            {
                unique.Add(id);
                continue;
            }

            byte[] rawBytes = tokenizer.GetTokenBytes(id);
            string decoded = rawBytes.Length == 0 ? string.Empty : Encoding.UTF8.GetString(rawBytes);

            bool keep = includePredicate != null
                ? includePredicate(decoded, id)
                : IsDefaultLanguageToken(decoded, rawBytes);

            if (keep)
            {
                unique.Add(id);
            }
        }

        if (unique.Count == 0)
        {
            unique.Add(0);
        }

        int[] sorted = new int[unique.Count];
        unique.CopyTo(sorted);
        Array.Sort(sorted);
        return new DraftVocabularySubset(vocabSize, sorted);
    }

    private static bool IsDefaultLanguageToken(string decoded, byte[] rawBytes)
    {
        if (rawBytes.Length == 1)
        {
            // Keep ASCII and single-byte fallback pieces; multi-byte CJK codepoints take 3+ UTF-8 bytes
            return true;
        }

        if (decoded.Length == 0)
        {
            return false;
        }

        for (int i = 0; i < decoded.Length; i++)
        {
            char c = decoded[i];
            if (IsCjkOrHangulOrKana(c))
            {
                return false;
            }

            bool allowed = c <= '\u024F' || (c >= '\u2000' && c <= '\u206F');
            if (!allowed)
            {
                return false;
            }
        }

        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsCjkOrHangulOrKana(char c) =>
        (c >= '\u3040' && c <= '\u30FF') || // Hiragana & Katakana
        (c >= '\u3400' && c <= '\u4DBF') || // CJK Unified Ideographs Extension A
        (c >= '\u4E00' && c <= '\u9FFF') || // CJK Unified Ideographs
        (c >= '\uAC00' && c <= '\uD7AF') || // Hangul Syllables
        (c >= '\uF900' && c <= '\uFAFF');   // CJK Compatibility Ideographs

    public void SaveBinary(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);
        bw.Write(Magic);
        bw.Write(BinaryVersion);
        bw.Write(FullVocabSize);
        bw.Write(_subsetTokenIds.Length);
        for (int i = 0; i < _subsetTokenIds.Length; i++)
        {
            bw.Write(_subsetTokenIds[i]);
        }
    }

    public static DraftVocabularySubset LoadBinary(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var br = new BinaryReader(fs, Encoding.UTF8, leaveOpen: false);

        Span<byte> header = stackalloc byte[4];
        if (br.Read(header) != 4 || !header.SequenceEqual(Magic))
            throw new InvalidDataException("Invalid DraftVocabularySubset header magic.");

        int version = br.ReadInt32();
        if (version != BinaryVersion)
            throw new InvalidDataException($"Unsupported DraftVocabularySubset binary version {version}.");

        int fullVocabSize = br.ReadInt32();
        int subsetSize = br.ReadInt32();
        if (fullVocabSize <= 0 || subsetSize <= 0 || subsetSize > fullVocabSize)
            throw new InvalidDataException($"Corrupt DraftVocabularySubset header: full={fullVocabSize}, subset={subsetSize}.");

        int[] tokenIds = new int[subsetSize];
        for (int i = 0; i < subsetSize; i++)
        {
            tokenIds[i] = br.ReadInt32();
        }

        return FromTokenIds(fullVocabSize, tokenIds);
    }

    /// <summary>
    /// Loads a frequency-ranked FR-Spec (<c>arXiv:2502.14856</c>) draft vocabulary shortlist from either a raw
    /// packed little-endian <c>uint32[]</c> token-ID table (such as <c>gemma4_frspec_top32k.bin</c>) or a
    /// headered <c>GDVB</c> file, optionally truncating to the top <paramref name="shortlistRows"/> entries.
    /// </summary>
    public static DraftVocabularySubset LoadFrSpecBinary(string path, int fullVocabSize, int shortlistRows = 0)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(fullVocabSize);

        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        return LoadFrSpecStream(fs, fullVocabSize, shortlistRows);
    }

    /// <summary>
    /// Loads the embedded Gemma 4 FR-Spec frequency-ranked top-32K draft vocabulary shortlist
    /// (<c>frspec.gemma4_top32k.bin</c>, 32,768 little-endian <c>uint32</c> token IDs) truncated to
    /// <paramref name="shortlistRows"/> (default <c>16384</c>, 16x LM-head bandwidth reduction vs 262,144).
    /// </summary>
    public static DraftVocabularySubset LoadEmbeddedGemma4FrSpec(int fullVocabSize = 262_144, int shortlistRows = 16_384)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(fullVocabSize);
        using Stream? stream = typeof(DraftVocabularySubset).Assembly.GetManifestResourceStream("frspec.gemma4_top32k.bin")
            ?? throw new InvalidOperationException("Embedded FR-Spec resource 'frspec.gemma4_top32k.bin' was not found.");
        return LoadFrSpecStream(stream, fullVocabSize, shortlistRows);
    }

    /// <summary>
    /// Builds an FR-Spec / frequency-ranked draft vocabulary shortlist of at most <paramref name="shortlistRows"/>
    /// rows for MTP / EAGLE-3 speculative drafting. Automatically uses the embedded Gemma 4 FR-Spec table for
    /// 262,144-token Gemma vocabularies and falls back to leading/language-filtered frequency-ranked tokens otherwise.
    /// </summary>
    public static DraftVocabularySubset? CreateForShortlist(
        int fullVocabSize,
        int shortlistRows,
        BpeTokenizer? tokenizer = null)
    {
        if (shortlistRows <= 0 || fullVocabSize <= 0 || shortlistRows >= fullVocabSize)
            return null;

        if (fullVocabSize == 262_144)
        {
            return LoadEmbeddedGemma4FrSpec(fullVocabSize, Math.Min(shortlistRows, 32_768));
        }

        var ids = new List<int>(shortlistRows);
        var seen = new HashSet<int>(shortlistRows);

        void TryAdd(int id)
        {
            if (ids.Count < shortlistRows && (uint)id < (uint)fullVocabSize && seen.Add(id))
                ids.Add(id);
        }

        if (tokenizer != null)
        {
            TryAdd(tokenizer.BosTokenId);
            TryAdd(tokenizer.EosTokenId);
            TryAdd(tokenizer.PadTokenId);
            for (int id = 0; id < fullVocabSize && ids.Count < shortlistRows; id++)
            {
                if (tokenizer.IsStopToken(id))
                    TryAdd(id);
            }
        }

        // BPE merge order assigns lower token IDs to higher-frequency pieces
        for (int id = 0; id < fullVocabSize && ids.Count < shortlistRows; id++)
        {
            TryAdd(id);
        }

        return FromTokenIds(fullVocabSize, CollectionsMarshal.AsSpan(ids));
    }

    private static DraftVocabularySubset LoadFrSpecStream(Stream stream, int fullVocabSize, int shortlistRows)
    {
        Span<byte> peek = stackalloc byte[4];
        int read = stream.Read(peek);
        if (read < 4)
            throw new InvalidDataException("FR-Spec binary stream is truncated (< 4 bytes).");

        if (peek.SequenceEqual(Magic))
        {
            using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
            int version = br.ReadInt32();
            if (version != BinaryVersion)
                throw new InvalidDataException($"Unsupported DraftVocabularySubset binary version {version}.");
            int storedFullVocab = br.ReadInt32();
            int storedSubset = br.ReadInt32();
            int take = shortlistRows > 0 ? Math.Min(shortlistRows, storedSubset) : storedSubset;
            int[] ids = new int[take];
            for (int i = 0; i < take; i++)
                ids[i] = br.ReadInt32();
            return FromTokenIds(Math.Min(fullVocabSize, storedFullVocab), ids);
        }

        using var ms = new MemoryStream();
        ms.Write(peek);
        stream.CopyTo(ms);
        byte[] raw = ms.ToArray();
        if ((raw.Length & 3) != 0)
            throw new InvalidDataException($"Raw FR-Spec uint32 binary length ({raw.Length} bytes) is not a multiple of 4.");

        int totalEntries = raw.Length / 4;
        int limit = shortlistRows > 0 ? Math.Min(shortlistRows, totalEntries) : totalEntries;
        var validIds = new List<int>(limit);
        for (int i = 0; i < limit; i++)
        {
            uint tokenId = BinaryPrimitives.ReadUInt32LittleEndian(raw.AsSpan(i * 4, 4));
            if (tokenId < (uint)fullVocabSize)
            {
                validIds.Add((int)tokenId);
            }
        }

        if (validIds.Count == 0)
            throw new InvalidDataException($"FR-Spec binary contained no valid token IDs within [0, {fullVocabSize}).");

        return FromTokenIds(fullVocabSize, CollectionsMarshal.AsSpan(validIds));
    }
}

/// <summary>
/// Contiguous 64-byte aligned packed projection head covering only rows in a <see cref="DraftVocabularySubset"/>.
/// Cuts draft LM-head matrix-vector bandwidth dramatically without losing full-vocabulary ID mapping.
/// </summary>
public sealed unsafe class PackedDraftOutputHead : IDisposable
{
    private readonly GgufType _weightType;
    private readonly int _dim;
    private readonly int _fullVocabSize;
    private readonly DraftVocabularySubset _subset;
    private readonly int _subsetSize;
    private readonly long _rowBytes;

    private byte* _packedWeights;
    private float* _subsetLogits;
    private float* _xSums;
    private readonly float[] _subsetProbsScratch;
    private bool _disposed;

    public DraftVocabularySubset Subset => _subset;
    public int Dim => _dim;
    public int FullVocabSize => _fullVocabSize;
    public int SubsetSize => _subsetSize;

    public PackedDraftOutputHead(
        GgufType weightType,
        byte* fullOutWeight,
        int dim,
        int fullVocabSize,
        DraftVocabularySubset subset)
    {
        if (fullOutWeight == null) throw new ArgumentNullException(nameof(fullOutWeight));
        if (dim <= 0) throw new ArgumentOutOfRangeException(nameof(dim));
        if (fullVocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(fullVocabSize));
        ArgumentNullException.ThrowIfNull(subset);
        if (subset.FullVocabSize != fullVocabSize)
            throw new ArgumentException($"Subset FullVocabSize ({subset.FullVocabSize}) does not match head vocab size ({fullVocabSize}).", nameof(subset));

        _weightType = weightType;
        _dim = dim;
        _fullVocabSize = fullVocabSize;
        _subset = subset;
        _subsetSize = subset.SubsetSize;
        _rowBytes = GgufTypes.GetRowBytes(weightType, dim);

        long totalBytes = Math.Max(64L, (long)_subsetSize * _rowBytes);
        _packedWeights = (byte*)NativeMemory.AlignedAlloc((nuint)totalBytes, 64);

        ReadOnlySpan<int> ids = subset.SubsetTokenIds.Span;
        ulong rowU = (ulong)_rowBytes;
        for (int i = 0; i < _subsetSize; i++)
        {
            int tokenId = ids[i];
            byte* srcRow = fullOutWeight + (long)tokenId * _rowBytes;
            byte* dstRow = _packedWeights + (long)i * _rowBytes;
            Buffer.MemoryCopy(srcRow, dstRow, rowU, rowU);
        }

        _subsetLogits = (float*)NativeMemory.AlignedAlloc((nuint)((long)_subsetSize * sizeof(float)), 64);
        int chunks = Math.Max(1, (dim + 31) / 32);
        _xSums = (float*)NativeMemory.AlignedAlloc((nuint)((long)chunks * sizeof(float)), 64);
        _subsetProbsScratch = new float[_subsetSize];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ComputeSubsetLogits(float* normedHidden, Span<float> subsetLogitsOut)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (subsetLogitsOut.Length < _subsetSize)
            throw new ArgumentException($"Destination span too small ({subsetLogitsOut.Length} < {_subsetSize}).", nameof(subsetLogitsOut));

        ComputeSubsetLogitsInternal(normedHidden, _subsetSize);
        new ReadOnlySpan<float>(_subsetLogits, _subsetSize).CopyTo(subsetLogitsOut);
    }

    /// <summary>
    /// Loads a Strix <c>STXSL16K</c> v1 Q4_K shortlist sidecar directly into L3-resident 64-byte aligned memory.
    /// </summary>
    public static PackedDraftOutputHead LoadStxSl16k(string path, int fullVocabSize)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(fullVocabSize);

        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> header = stackalloc byte[64];
        fs.ReadExactly(header);

        if (!header.Slice(0, 8).SequenceEqual("STXSL16K"u8))
            throw new InvalidDataException($"Invalid shortlist sidecar magic in '{path}'.");
        uint version = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(8, 4));
        int staticCount = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(12, 4)));
        int totalSlots = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(16, 4)));
        int nCols = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(20, 4)));
        uint ggmlType = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(24, 4));
        int rowBytes = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(28, 4)));

        if (version != 1 || ggmlType != (uint)GgufType.Q4_K || staticCount <= 0 || totalSlots < staticCount)
            throw new InvalidDataException($"Unsupported STXSL16K header in '{path}'.");

        int[] rawIds = new int[totalSlots];
        fs.ReadExactly(MemoryMarshal.AsBytes(rawIds.AsSpan()));
        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < totalSlots; i++)
                rawIds[i] = BinaryPrimitives.ReadInt32LittleEndian(MemoryMarshal.AsBytes(rawIds.AsSpan(i, 1)));
        }

        long weightsBytes = (long)totalSlots * rowBytes;
        byte* alignedWeights = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(64L, weightsBytes), 64);
        try
        {
            const int Chunk = 1 << 20;
            byte[] buf = ArrayPool<byte>.Shared.Rent(Chunk);
            try
            {
                long rem = weightsBytes;
                long off = 0;
                while (rem > 0)
                {
                    int toRead = (int)Math.Min(rem, Chunk);
                    fs.ReadExactly(buf.AsSpan(0, toRead));
                    fixed (byte* pBuf = buf)
                    {
                        Buffer.MemoryCopy(pBuf, alignedWeights + off, (ulong)toRead, (ulong)toRead);
                    }
                    off += toRead;
                    rem -= toRead;
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(buf);
            }

            int validStatic = 0;
            for (int i = 0; i < staticCount; i++)
                if ((uint)rawIds[i] < (uint)fullVocabSize) validStatic++;

            int[] pairs = new int[validStatic];
            int[] idxMap = new int[validStatic];
            int p = 0;
            for (int i = 0; i < staticCount; i++)
            {
                if ((uint)rawIds[i] < (uint)fullVocabSize)
                {
                    pairs[p] = rawIds[i];
                    idxMap[p] = i;
                    p++;
                }
            }
            Array.Sort(pairs, idxMap);
            var subset = DraftVocabularySubset.FromTokenIds(fullVocabSize, pairs);
            byte* sortedWeights = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(64L, (long)subset.SubsetSize * rowBytes), 64);
            try
            {
                ReadOnlySpan<int> sortedIds = subset.SubsetTokenIds.Span;
                int srcPos = 0;
                for (int dstIdx = 0; dstIdx < sortedIds.Length; dstIdx++)
                {
                    while (pairs[srcPos] != sortedIds[dstIdx]) srcPos++;
                    Buffer.MemoryCopy(
                        alignedWeights + (long)idxMap[srcPos] * rowBytes,
                        sortedWeights + (long)dstIdx * rowBytes,
                        (ulong)rowBytes,
                        (ulong)rowBytes);
                }
                return new PackedDraftOutputHead(GgufType.Q4_K, nCols, fullVocabSize, subset, rowBytes, sortedWeights);
            }
            catch
            {
                NativeMemory.AlignedFree(sortedWeights);
                throw;
            }
        }
        finally
        {
            NativeMemory.AlignedFree(alignedWeights);
        }
    }

    private PackedDraftOutputHead(
        GgufType weightType,
        int dim,
        int fullVocabSize,
        DraftVocabularySubset subset,
        long rowBytes,
        byte* preOwnedPackedWeights)
    {
        _weightType = weightType;
        _dim = dim;
        _fullVocabSize = fullVocabSize;
        _subset = subset;
        _subsetSize = subset.SubsetSize;
        _rowBytes = rowBytes;
        _packedWeights = preOwnedPackedWeights;
        _subsetLogits = (float*)NativeMemory.AlignedAlloc((nuint)((long)_subsetSize * sizeof(float)), 64);
        int chunks = Math.Max(1, (dim + 31) / 32);
        _xSums = (float*)NativeMemory.AlignedAlloc((nuint)((long)chunks * sizeof(float)), 64);
        _subsetProbsScratch = new float[_subsetSize];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ComputeSubsetLogitsInternal(float* normedHidden, int rowCount)
    {
        float* xSums = null;
        if (_dim >= 32)
        {
            QuantKernels.ComputeBlockSums32(normedHidden, _xSums, _dim);
            xSums = _xSums;
        }

        QuantKernels.MatVecMul(_weightType, _packedWeights, normedHidden, _subsetLogits, _dim, rowCount, xSums);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int GetAllowedSubsetCount(int maxTokenIdExclusive)
    {
        if (maxTokenIdExclusive <= 0 || maxTokenIdExclusive >= _fullVocabSize)
            return _subsetSize;

        ReadOnlySpan<int> ids = _subset.SubsetTokenIds.Span;
        int lo = 0;
        int hi = _subsetSize;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (ids[mid] < maxTokenIdExclusive)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int SampleGreedy(float* normedHidden, int maxTokenIdExclusive = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int allowedCount = GetAllowedSubsetCount(maxTokenIdExclusive);
        if (allowedCount == 0)
            return 0;

        ComputeSubsetLogitsInternal(normedHidden, allowedCount);

        int bestIdx = ArgMaxF32(_subsetLogits, allowedCount);
        return _subset.MapSubsetIndexToTokenId(bestIdx);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int ArgMaxF32(float* values, int count)
    {
        float globalMax = float.NegativeInfinity;
        int i = 0;
        if (Avx512F.IsSupported && count >= 16)
        {
            Vector512<float> vmax = Vector512.Create(float.NegativeInfinity);
            for (; i + 16 <= count; i += 16)
            {
                vmax = Avx512F.Max(vmax, Avx512F.LoadVector512(values + i));
            }
            Vector256<float> m8 = Vector256.Max(vmax.GetLower(), vmax.GetUpper());
            Vector128<float> m4 = Vector128.Max(m8.GetLower(), m8.GetUpper());
            globalMax = MathF.Max(MathF.Max(m4[0], m4[1]), MathF.Max(m4[2], m4[3]));
        }
        else if (Avx.IsSupported && count >= 8)
        {
            Vector256<float> vmax = Vector256.Create(float.NegativeInfinity);
            for (; i + 8 <= count; i += 8)
            {
                vmax = Avx.Max(vmax, Avx.LoadVector256(values + i));
            }
            Vector128<float> m4 = Vector128.Max(vmax.GetLower(), vmax.GetUpper());
            globalMax = MathF.Max(MathF.Max(m4[0], m4[1]), MathF.Max(m4[2], m4[3]));
        }
        for (; i < count; i++)
        {
            if (values[i] > globalMax) globalMax = values[i];
        }

        if (Avx512F.IsSupported && count >= 16)
        {
            Vector512<float> target = Vector512.Create(globalMax);
            int k = 0;
            for (; k + 16 <= count; k += 16)
            {
                if (!Avx512F.CompareEqual(Avx512F.LoadVector512(values + k), target).Equals(Vector512<float>.Zero))
                {
                    for (int lane = 0; lane < 16; lane++)
                    {
                        if (values[k + lane] == globalMax) return k + lane;
                    }
                }
            }
            for (; k < count; k++)
            {
                if (values[k] == globalMax) return k;
            }
        }
        else
        {
            for (int k = 0; k < count; k++)
            {
                if (values[k] == globalMax) return k;
            }
        }
        return 0;
    }

    /// <summary>
    /// Computes normalized filtered draft probabilities over subset rows, scatters them into
    /// <paramref name="fullVocabProbsOut"/> (zeros outside subset), and samples a mapped full vocabulary token ID.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int SampleWithProbabilities(
        float* normedHidden,
        SamplingOptions sampling,
        Sampler sampler,
        ReadOnlySpan<int> recentTokens,
        Span<float> fullVocabProbsOut,
        int maxTokenIdExclusive = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(sampling);
        ArgumentNullException.ThrowIfNull(sampler);
        if (fullVocabProbsOut.Length < _fullVocabSize)
            throw new ArgumentException($"fullVocabProbsOut too small ({fullVocabProbsOut.Length} < {_fullVocabSize}).", nameof(fullVocabProbsOut));

        int allowedCount = GetAllowedSubsetCount(maxTokenIdExclusive);
        fullVocabProbsOut.Slice(0, _fullVocabSize).Clear();
        if (allowedCount == 0)
        {
            fullVocabProbsOut[0] = 1.0f;
            return 0;
        }

        ComputeSubsetLogitsInternal(normedHidden, allowedCount);

        Span<float> subLogits = new Span<float>(_subsetLogits, allowedCount);
        Sampler.SanitizeLogits(subLogits);

        float effectivePenalty = sampling.RepetitionPenalty;
        ReadOnlySpan<int> penaltyWindow = recentTokens;
        if (sampling.EnableReasoningLoopGuard && !recentTokens.IsEmpty)
        {
            int loopPeriod = Sampler.DetectPeriodicReasoningLoop(recentTokens, minPeriod: sampling.ReasoningLoopMinPeriod);
            if (loopPeriod > 0)
            {
                effectivePenalty = Math.Max(effectivePenalty, sampling.LoopRecoveryRepetitionPenalty);
                int windowLen = Math.Min(recentTokens.Length, loopPeriod * 3);
                penaltyWindow = recentTokens.Slice(recentTokens.Length - windowLen, windowLen);
            }
        }

        if (effectivePenalty != 1.0f && !penaltyWindow.IsEmpty)
        {
            int[]? rented = null;
            Span<int> mappedRecent = penaltyWindow.Length <= 256
                ? stackalloc int[penaltyWindow.Length]
                : (rented = ArrayPool<int>.Shared.Rent(penaltyWindow.Length)).AsSpan(0, penaltyWindow.Length);

            try
            {
                int mappedCount = 0;
                for (int i = 0; i < penaltyWindow.Length; i++)
                {
                    int subIdx = _subset.FindSubsetIndex(penaltyWindow[i]);
                    if ((uint)subIdx < (uint)allowedCount)
                    {
                        mappedRecent[mappedCount++] = subIdx;
                    }
                }

                if (mappedCount > 0)
                {
                    Sampler.ApplyRepetitionPenalty(subLogits, mappedRecent.Slice(0, mappedCount), effectivePenalty);
                }
            }
            finally
            {
                if (rented != null) ArrayPool<int>.Shared.Return(rented);
            }
        }

        var subsetSampling = new SamplingOptions
        {
            Temperature = sampling.Temperature,
            TopP = sampling.TopP,
            TopK = sampling.TopK,
            RepetitionPenalty = 1.0f,
            EnableReasoningLoopGuard = false,
            MaxTokens = sampling.MaxTokens
        };

        Span<float> allowedProbs = _subsetProbsScratch.AsSpan(0, allowedCount);
        Sampler.ComputeFilteredDistribution(subLogits, subsetSampling, ReadOnlySpan<int>.Empty, allowedProbs);

        ReadOnlySpan<int> subsetIds = _subset.SubsetTokenIds.Span;
        for (int i = 0; i < allowedCount; i++)
        {
            float p = allowedProbs[i];
            if (p > 0f)
            {
                fullVocabProbsOut[subsetIds[i]] = p;
            }
        }

        int chosenSub = Sampler.SampleFromDistribution(allowedProbs, sampler.Rng);
        return _subset.MapSubsetIndexToTokenId(chosenSub);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_packedWeights != null) { NativeMemory.AlignedFree(_packedWeights); _packedWeights = null; }
        if (_subsetLogits != null) { NativeMemory.AlignedFree(_subsetLogits); _subsetLogits = null; }
        if (_xSums != null) { NativeMemory.AlignedFree(_xSums); _xSums = null; }
    }
}
