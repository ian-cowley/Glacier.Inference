namespace Glacier.Inference.Memory;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.Inference.Gguf;

/// <summary>
/// Calibrated TriAttention (arXiv:2604.04921) sidecar containing pre-RoPE query centers
/// <c>q_center[L, H_kv, rope_dim]</c> and frequency-wise Mean Resultant Lengths
/// <c>r_freq[L, H_kv, rope_dim / 2]</c> for decode-time KV cache eviction.
/// Matches the <c>GLTRIA01</c> v1 binary schema, GGUF KV metadata, and JSON mirror.
/// </summary>
public sealed class TriAttentionSidecar
{
    public const string BinaryMagic = "GLTRIA01";
    public const uint BinaryVersion = 1;
    public const int HeaderSizeBytes = 64;

    private static readonly byte[] MagicBytes = Encoding.ASCII.GetBytes(BinaryMagic);

    private readonly float[] _qCenter;
    private readonly float[] _rFreq;
    private readonly float[] _meanMrlPerHead;

    public int NumLayers { get; }
    public int NumKvHeads { get; }
    public int NumQHeads { get; }
    public int HeadDim { get; }
    public int RopeDim { get; }
    public int FreqCount { get; }

    public ReadOnlyMemory<float> QCenter => _qCenter;
    public ReadOnlyMemory<float> RFreq => _rFreq;

    public TriAttentionSidecar(
        int numLayers,
        int numKvHeads,
        int numQHeads,
        int headDim,
        int ropeDim,
        float[] qCenter,
        float[] rFreq)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numLayers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numKvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numQHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        if (ropeDim < 0 || ropeDim > headDim || (ropeDim & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(ropeDim), ropeDim, $"RopeDim must be an even value in [0, {headDim}].");

        int freqCount = ropeDim / 2;
        long expectedQ = (long)numLayers * numKvHeads * ropeDim;
        long expectedR = (long)numLayers * numKvHeads * freqCount;
        ArgumentNullException.ThrowIfNull(qCenter);
        ArgumentNullException.ThrowIfNull(rFreq);
        if (qCenter.LongLength != expectedQ)
            throw new ArgumentException($"Expected qCenter length {expectedQ}, got {qCenter.Length}.", nameof(qCenter));
        if (rFreq.LongLength != expectedR)
            throw new ArgumentException($"Expected rFreq length {expectedR}, got {rFreq.Length}.", nameof(rFreq));

        NumLayers = numLayers;
        NumKvHeads = numKvHeads;
        NumQHeads = numQHeads;
        HeadDim = headDim;
        RopeDim = ropeDim;
        FreqCount = freqCount;

        _qCenter = (float[])qCenter.Clone();
        _rFreq = (float[])rFreq.Clone();
        _meanMrlPerHead = new float[numLayers * numKvHeads];

        if (freqCount > 0)
        {
            for (int l = 0; l < numLayers; l++)
            {
                for (int h = 0; h < numKvHeads; h++)
                {
                    int baseIdx = (l * numKvHeads + h) * freqCount;
                    double sum = 0.0;
                    for (int f = 0; f < freqCount; f++)
                    {
                        float clamped = Math.Clamp(_rFreq[baseIdx + f], 0.0f, 1.0f);
                        _rFreq[baseIdx + f] = clamped;
                        sum += clamped;
                    }
                    _meanMrlPerHead[l * numKvHeads + h] = (float)(sum / freqCount);
                }
            }
        }
    }

    public ReadOnlySpan<float> GetQCenter(int layer, int headKv)
    {
        ValidateIndices(layer, headKv);
        if (RopeDim == 0) return ReadOnlySpan<float>.Empty;
        int offset = (layer * NumKvHeads + headKv) * RopeDim;
        return _qCenter.AsSpan(offset, RopeDim);
    }

    public ReadOnlySpan<float> GetRFreq(int layer, int headKv)
    {
        ValidateIndices(layer, headKv);
        if (FreqCount == 0) return ReadOnlySpan<float>.Empty;
        int offset = (layer * NumKvHeads + headKv) * FreqCount;
        return _rFreq.AsSpan(offset, FreqCount);
    }

    public float GetMeanResultantLength(int layer, int headKv)
    {
        ValidateIndices(layer, headKv);
        return _meanMrlPerHead[layer * NumKvHeads + headKv];
    }

    private void ValidateIndices(int layer, int headKv)
    {
        if ((uint)layer >= (uint)NumLayers)
            throw new ArgumentOutOfRangeException(nameof(layer), layer, $"Layer must be in [0, {NumLayers}).");
        if ((uint)headKv >= (uint)NumKvHeads)
            throw new ArgumentOutOfRangeException(nameof(headKv), headKv, $"HeadKv must be in [0, {NumKvHeads}).");
    }

    public void SaveBinary(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        Span<byte> header = stackalloc byte[HeaderSizeBytes];
        header.Clear();
        MagicBytes.CopyTo(header);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(8, 4), BinaryVersion);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(12, 4), (uint)NumLayers);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(16, 4), (uint)NumKvHeads);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(20, 4), (uint)NumQHeads);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(24, 4), (uint)HeadDim);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(28, 4), (uint)RopeDim);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(32, 4), (uint)FreqCount);

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        fs.Write(header);
        WriteFloatArrayLittleEndian(fs, _qCenter);
        WriteFloatArrayLittleEndian(fs, _rFreq);
    }

    public static TriAttentionSidecar LoadBinary(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> header = stackalloc byte[HeaderSizeBytes];
        fs.ReadExactly(header);

        if (!header.Slice(0, 8).SequenceEqual(MagicBytes))
            throw new InvalidDataException($"Invalid TriAttention sidecar magic in '{path}'.");

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(8, 4));
        if (version != BinaryVersion)
            throw new InvalidDataException($"Unsupported TriAttention sidecar version {version}.");

        int numLayers = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(12, 4)));
        int numKvHeads = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(16, 4)));
        int numQHeads = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(20, 4)));
        int headDim = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(24, 4)));
        int ropeDim = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(28, 4)));
        int freqCount = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(32, 4)));
        if (freqCount != ropeDim / 2)
            throw new InvalidDataException($"Corrupt TriAttention header: freqCount={freqCount} != ropeDim/2 ({ropeDim / 2}).");

        int qLen = checked(numLayers * numKvHeads * ropeDim);
        int rLen = checked(numLayers * numKvHeads * freqCount);
        float[] qCenter = ReadFloatArrayLittleEndian(fs, qLen);
        float[] rFreq = ReadFloatArrayLittleEndian(fs, rLen);
        return new TriAttentionSidecar(numLayers, numKvHeads, numQHeads, headDim, ropeDim, qCenter, rFreq);
    }

    public void SaveJson(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var writer = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true });
        writer.WriteStartObject();
        writer.WriteNumber("version", BinaryVersion);
        writer.WriteNumber("num_layers", NumLayers);
        writer.WriteNumber("num_kv_heads", NumKvHeads);
        writer.WriteNumber("num_q_heads", NumQHeads);
        writer.WriteNumber("head_dim", HeadDim);
        writer.WriteNumber("rope_dim", RopeDim);
        writer.WriteNumber("freq_count", FreqCount);
        writer.WriteStartArray("q_center");
        for (int i = 0; i < _qCenter.Length; i++) writer.WriteNumberValue(_qCenter[i]);
        writer.WriteEndArray();
        writer.WriteStartArray("r_freq");
        for (int i = 0; i < _rFreq.Length; i++) writer.WriteNumberValue(_rFreq[i]);
        writer.WriteEndArray();
        writer.WriteEndObject();
    }

    public static TriAttentionSidecar LoadJson(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var doc = JsonDocument.Parse(fs);
        var root = doc.RootElement;
        uint version = root.GetProperty("version").GetUInt32();
        if (version != BinaryVersion)
            throw new InvalidDataException($"Unsupported TriAttention JSON version {version}.");

        int numLayers = root.GetProperty("num_layers").GetInt32();
        int numKvHeads = root.GetProperty("num_kv_heads").GetInt32();
        int numQHeads = root.GetProperty("num_q_heads").GetInt32();
        int headDim = root.GetProperty("head_dim").GetInt32();
        int ropeDim = root.GetProperty("rope_dim").GetInt32();

        var qProp = root.GetProperty("q_center");
        float[] qCenter = new float[qProp.GetArrayLength()];
        int qi = 0;
        foreach (var el in qProp.EnumerateArray()) qCenter[qi++] = el.GetSingle();

        var rProp = root.GetProperty("r_freq");
        float[] rFreq = new float[rProp.GetArrayLength()];
        int ri = 0;
        foreach (var el in rProp.EnumerateArray()) rFreq[ri++] = el.GetSingle();

        return new TriAttentionSidecar(numLayers, numKvHeads, numQHeads, headDim, ropeDim, qCenter, rFreq);
    }

    public static TriAttentionSidecar Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (path.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
            return LoadJson(path);
        return LoadBinary(path);
    }

    /// <summary>
    /// Attempts to load calibrated TriAttention metadata directly from GGUF KV keys
    /// (<c>triattention.version</c>, <c>triattention.rope_dim</c>, <c>triattention.q_center</c>, <c>triattention.r_freq</c>).
    /// </summary>
    public static TriAttentionSidecar? TryLoadFromGguf(GgufFile gguf)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        uint ver = gguf.GetMetadataUInt32("triattention.version", 0);
        if (ver != BinaryVersion)
            return null;

        int ropeDim = (int)gguf.GetMetadataUInt32("triattention.rope_dim", (uint)gguf.RopeDimensionCount);
        float[]? qCenter = ExtractFloatArray(gguf, "triattention.q_center");
        float[]? rFreq = ExtractFloatArray(gguf, "triattention.r_freq");
        if (qCenter == null || rFreq == null)
            return null;

        int layers = gguf.BlockCount;
        int kvHeads = gguf.HeadCountKv;
        int qHeads = gguf.HeadCount;
        int headDim = gguf.HeadDim;
        if (qCenter.LongLength != (long)layers * kvHeads * ropeDim ||
            rFreq.LongLength != (long)layers * kvHeads * (ropeDim / 2))
            return null;

        return new TriAttentionSidecar(layers, kvHeads, qHeads, headDim, ropeDim, qCenter, rFreq);
    }

    private static float[]? ExtractFloatArray(GgufFile gguf, string key)
    {
        if (!gguf.Metadata.TryGetValue(key, out object? obj) || obj is not List<object> list)
            return null;
        var arr = new float[list.Count];
        for (int i = 0; i < list.Count; i++)
        {
            arr[i] = Convert.ToSingle(list[i]);
        }
        return arr;
    }

    private static void WriteFloatArrayLittleEndian(Stream s, float[] data)
    {
        if (data.Length == 0) return;
        if (BitConverter.IsLittleEndian)
        {
            s.Write(MemoryMarshal.AsBytes(data.AsSpan()));
            return;
        }
        byte[] tmp = new byte[4];
        for (int i = 0; i < data.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(tmp, data[i]);
            s.Write(tmp);
        }
    }

    private static float[] ReadFloatArrayLittleEndian(Stream s, int count)
    {
        var arr = new float[count];
        if (count == 0) return arr;
        Span<byte> raw = MemoryMarshal.AsBytes(arr.AsSpan());
        s.ReadExactly(raw);
        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < count; i++)
            {
                arr[i] = BinaryPrimitives.ReadSingleLittleEndian(raw.Slice(i * 4, 4));
            }
        }
        return arr;
    }
}
