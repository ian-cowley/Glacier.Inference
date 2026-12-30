namespace Glacier.Inference.Model;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;

/// <summary>
/// Chunk pooling strategy used by a <c>Doc-to-LoRA</c> hypernetwork before projecting
/// document hidden states into low-rank <see cref="LoraAdapterWeights"/> matrices.
/// </summary>
public enum DocChunkPooling : byte
{
    Mean = 0,
    Max = 1,
    Last = 2
}

/// <summary>
/// Binary schema contract for Pillar 26 Track B <c>Doc-to-LoRA</c> SafeTensors and GGUF checkpoints.
/// Maps pooled chunked document hidden states <c>[numChunks, hiddenDim]</c> in a single linear forward pass
/// (zero backpropagation) directly into <see cref="LoraAdapterWeights"/> (<c>A</c>, <c>B</c>, <c>alpha</c>).
/// </summary>
public static class DocToLoraHypernetworkSchema
{
    public const string FormatId = "glacier-doc2lora-v1";
    public const int MaxRank = 256;
    public const int MaxLayerCount = 256;
    public const double ForwardPassLatencyGateMs = 500.0;

    public const string MetaFormat = "doc2lora.format";
    public const string MetaBaseModelSha256 = "doc2lora.base_model_sha256";
    public const string MetaHiddenDim = "doc2lora.hidden_dim";
    public const string MetaLayerCount = "doc2lora.num_layers";
    public const string MetaRank = "doc2lora.rank";
    public const string MetaAlpha = "doc2lora.alpha";
    public const string MetaChunkPool = "doc2lora.chunk_pool";
    public const string MetaProjections = "doc2lora.projections";

    public static string GetProjectionToken(LoraProjection proj) => proj switch
    {
        LoraProjection.Q => "attn_q",
        LoraProjection.K => "attn_k",
        LoraProjection.V => "attn_v",
        LoraProjection.AttnOut => "attn_output",
        LoraProjection.Gate => "ffn_gate",
        LoraProjection.Up => "ffn_up",
        LoraProjection.Down => "ffn_down",
        _ => throw new ArgumentOutOfRangeException(nameof(proj))
    };

    public static bool TryParseProjectionToken(string token, out LoraProjection proj)
    {
        switch (token.Trim().ToLowerInvariant())
        {
            case "q":
            case "attn_q":
                proj = LoraProjection.Q;
                return true;
            case "k":
            case "attn_k":
                proj = LoraProjection.K;
                return true;
            case "v":
            case "attn_v":
                proj = LoraProjection.V;
                return true;
            case "o":
            case "attn_out":
            case "attn_output":
                proj = LoraProjection.AttnOut;
                return true;
            case "gate":
            case "ffn_gate":
                proj = LoraProjection.Gate;
                return true;
            case "up":
            case "ffn_up":
                proj = LoraProjection.Up;
                return true;
            case "down":
            case "ffn_down":
                proj = LoraProjection.Down;
                return true;
            default:
                proj = default;
                return false;
        }
    }

    public static string TensorNameWa(int layer, LoraProjection proj) => $"hyper.blk.{layer}.{GetProjectionToken(proj)}.w_a";
    public static string TensorNameBa(int layer, LoraProjection proj) => $"hyper.blk.{layer}.{GetProjectionToken(proj)}.b_a";
    public static string TensorNameWb(int layer, LoraProjection proj) => $"hyper.blk.{layer}.{GetProjectionToken(proj)}.w_b";
    public static string TensorNameBb(int layer, LoraProjection proj) => $"hyper.blk.{layer}.{GetProjectionToken(proj)}.b_b";
}

/// <summary>
/// Per-projection hypernetwork linear head producing <c>A [inDim, rank]</c> and <c>B [rank, outDim]</c>.
/// </summary>
public sealed class DocToLoraProjectionHead
{
    public int Layer { get; }
    public LoraProjection Projection { get; }
    public int InDim { get; }
    public int OutDim { get; }
    public int Rank { get; }
    public int HiddenDim { get; }

    /// <summary>Row-major matrix <c>[InDim * Rank, HiddenDim]</c>.</summary>
    public float[] Wa { get; }
    /// <summary>Optional bias <c>[InDim * Rank]</c>.</summary>
    public float[]? Ba { get; }
    /// <summary>Row-major matrix <c>[Rank * OutDim, HiddenDim]</c>.</summary>
    public float[] Wb { get; }
    /// <summary>Optional bias <c>[Rank * OutDim]</c>.</summary>
    public float[]? Bb { get; }

    public DocToLoraProjectionHead(
        int layer,
        LoraProjection projection,
        int inDim,
        int outDim,
        int rank,
        int hiddenDim,
        float[] wa,
        float[]? ba,
        float[] wb,
        float[]? bb)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(layer);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outDim);
        if (rank <= 0 || rank > DocToLoraHypernetworkSchema.MaxRank)
            throw new ArgumentOutOfRangeException(nameof(rank), rank, $"Rank must be in 1..{DocToLoraHypernetworkSchema.MaxRank}.");
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenDim);

        long expectedRowsA = (long)inDim * rank;
        long expectedRowsB = (long)rank * outDim;
        long expectedWa = expectedRowsA * hiddenDim;
        long expectedWb = expectedRowsB * hiddenDim;

        if (wa is null || wa.LongLength != expectedWa)
            throw new InvalidDataException($"Head ({layer},{projection}) Wa length {wa?.LongLength ?? -1} != expected {expectedWa}.");
        if (wb is null || wb.LongLength != expectedWb)
            throw new InvalidDataException($"Head ({layer},{projection}) Wb length {wb?.LongLength ?? -1} != expected {expectedWb}.");
        if (ba is not null && ba.LongLength != expectedRowsA)
            throw new InvalidDataException($"Head ({layer},{projection}) Ba length {ba.LongLength} != expected {expectedRowsA}.");
        if (bb is not null && bb.LongLength != expectedRowsB)
            throw new InvalidDataException($"Head ({layer},{projection}) Bb length {bb.LongLength} != expected {expectedRowsB}.");

        DocToLoraLoader.ValidateFinite(wa, $"hyper.blk.{layer}.{projection}.w_a");
        DocToLoraLoader.ValidateFinite(wb, $"hyper.blk.{layer}.{projection}.w_b");
        if (ba is not null) DocToLoraLoader.ValidateFinite(ba, $"hyper.blk.{layer}.{projection}.b_a");
        if (bb is not null) DocToLoraLoader.ValidateFinite(bb, $"hyper.blk.{layer}.{projection}.b_b");

        Layer = layer;
        Projection = projection;
        InDim = inDim;
        OutDim = outDim;
        Rank = rank;
        HiddenDim = hiddenDim;
        Wa = wa;
        Ba = ba;
        Wb = wb;
        Bb = bb;
    }
}

/// <summary>
/// Result emitted by a single-pass <see cref="DocToLoraHypernetwork.GenerateAdapter"/> invocation.
/// </summary>
public sealed record DocToLoraGenerationResult(
    LoraAdapterWeights Adapter,
    double ElapsedMs,
    long EstimatedAdapterBytes,
    int NumChunks,
    string BaseModelSha256);

/// <summary>
/// Loaded <c>Doc-to-LoRA</c> hypernetwork that maps chunked document hidden states into
/// <see cref="LoraAdapterWeights"/> in a single forward pass with strict shape, rank, and finite-value guards.
/// </summary>
public sealed class DocToLoraHypernetwork
{
    public string BaseModelSha256 { get; }
    public int HiddenDim { get; }
    public int LayerCount { get; }
    public int Rank { get; }
    public float Alpha { get; }
    public DocChunkPooling Pooling { get; }
    public IReadOnlyList<DocToLoraProjectionHead> Heads { get; }

    public DocToLoraHypernetwork(
        string baseModelSha256,
        int hiddenDim,
        int layerCount,
        int rank,
        float alpha,
        DocChunkPooling pooling,
        IReadOnlyList<DocToLoraProjectionHead> heads)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenDim);
        if (layerCount <= 0 || layerCount > DocToLoraHypernetworkSchema.MaxLayerCount)
            throw new ArgumentOutOfRangeException(nameof(layerCount), layerCount, $"Layer count must be in 1..{DocToLoraHypernetworkSchema.MaxLayerCount}.");
        if (rank <= 0 || rank > DocToLoraHypernetworkSchema.MaxRank)
            throw new ArgumentOutOfRangeException(nameof(rank), rank, $"Rank must be in 1..{DocToLoraHypernetworkSchema.MaxRank}.");
        if (!float.IsFinite(alpha) || alpha <= 0f)
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "Alpha must be finite and positive.");
        ArgumentNullException.ThrowIfNull(heads);
        if (heads.Count == 0)
            throw new InvalidDataException("Doc-to-LoRA hypernetwork must contain at least one projection head.");

        foreach (var h in heads)
        {
            if (h.Layer >= layerCount)
                throw new InvalidDataException($"Head layer index {h.Layer} >= declared layerCount {layerCount}.");
            if (h.Rank != rank)
                throw new InvalidDataException($"Head ({h.Layer},{h.Projection}) rank {h.Rank} != hypernetwork rank {rank}.");
            if (h.HiddenDim != hiddenDim)
                throw new InvalidDataException($"Head ({h.Layer},{h.Projection}) hiddenDim {h.HiddenDim} != hypernetwork hiddenDim {hiddenDim}.");
        }

        BaseModelSha256 = (baseModelSha256 ?? string.Empty).Trim().ToLowerInvariant();
        HiddenDim = hiddenDim;
        LayerCount = layerCount;
        Rank = rank;
        Alpha = alpha;
        Pooling = pooling;
        Heads = heads;
    }

    /// <summary>
    /// Creates a deterministic synthetic hypernetwork for testing and latency benchmarking.
    /// </summary>
    public static DocToLoraHypernetwork CreateSynthetic(
        string baseModelSha256,
        int layerCount,
        int hiddenDim,
        int inDim,
        int outDim,
        int rank,
        float alpha,
        IReadOnlyList<LoraProjection>? projections = null,
        DocChunkPooling pooling = DocChunkPooling.Mean,
        int seed = 42)
    {
        var projs = projections ?? [LoraProjection.Q, LoraProjection.V];
        var rng = new Random(seed);
        var heads = new List<DocToLoraProjectionHead>(layerCount * projs.Count);
        float scale = 0.05f / MathF.Sqrt(Math.Max(1, hiddenDim));

        for (int l = 0; l < layerCount; l++)
        {
            foreach (var p in projs)
            {
                int rowsA = inDim * rank;
                int rowsB = rank * outDim;
                float[] wa = new float[rowsA * hiddenDim];
                float[] wb = new float[rowsB * hiddenDim];
                float[] ba = new float[rowsA];
                float[] bb = new float[rowsB];

                for (int i = 0; i < wa.Length; i++) wa[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
                for (int i = 0; i < wb.Length; i++) wb[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
                for (int i = 0; i < ba.Length; i++) ba[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.005f;
                for (int i = 0; i < bb.Length; i++) bb[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.005f;

                heads.Add(new DocToLoraProjectionHead(l, p, inDim, outDim, rank, hiddenDim, wa, ba, wb, bb));
            }
        }

        return new DocToLoraHypernetwork(baseModelSha256, hiddenDim, layerCount, rank, alpha, pooling, heads);
    }

    /// <summary>
    /// Executes a single forward pass over chunked document hidden states <c>[numChunks, HiddenDim]</c>
    /// and emits validated <see cref="LoraAdapterWeights"/> directly into memory (zero backprop).
    /// </summary>
    public DocToLoraGenerationResult GenerateAdapter(
        ReadOnlySpan<float> chunkedHiddenStates,
        int numChunks,
        string? expectedBaseModelSha256 = null)
    {
        if (numChunks <= 0)
            throw new ArgumentOutOfRangeException(nameof(numChunks), numChunks, "numChunks must be positive.");
        long expectedElems = (long)numChunks * HiddenDim;
        if (chunkedHiddenStates.Length != expectedElems)
            throw new InvalidDataException($"Hidden state element count {chunkedHiddenStates.Length} != numChunks({numChunks}) * hiddenDim({HiddenDim}) = {expectedElems}.");

        if (!string.IsNullOrWhiteSpace(expectedBaseModelSha256) && BaseModelSha256.Length > 0)
        {
            string normExpected = expectedBaseModelSha256.Trim().ToLowerInvariant();
            if (!string.Equals(normExpected, BaseModelSha256, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"Doc-to-LoRA hypernetwork base_model_sha256 '{BaseModelSha256}' does not match expected '{normExpected}'.");
            }
        }

        DocToLoraLoader.ValidateFinite(chunkedHiddenStates, "doc2lora.chunked_hidden_states");

        long t0 = Stopwatch.GetTimestamp();

        float[] pooled = new float[HiddenDim];
        PoolChunks(chunkedHiddenStates, numChunks, HiddenDim, Pooling, pooled);
        DocToLoraLoader.ValidateFinite(pooled, "doc2lora.pooled_hidden");

        var adapter = new LoraAdapterWeights(LayerCount, Rank, Alpha);
        ReadOnlySpan<float> hSpan = pooled;

        for (int i = 0; i < Heads.Count; i++)
        {
            var head = Heads[i];
            int rowsA = head.InDim * head.Rank;
            int rowsB = head.Rank * head.OutDim;

            float[] matA = new float[rowsA];
            float[] matB = new float[rowsB];

            MatVecSimd(head.Wa, head.Ba, hSpan, matA, rowsA, HiddenDim);
            MatVecSimd(head.Wb, head.Bb, hSpan, matB, rowsB, HiddenDim);

            DocToLoraLoader.ValidateFinite(matA, $"generated.blk.{head.Layer}.{head.Projection}.A");
            DocToLoraLoader.ValidateFinite(matB, $"generated.blk.{head.Layer}.{head.Projection}.B");

            ref var slot = ref adapter.GetProjections(head.Layer).Get(head.Projection);
            slot.A = matA;
            slot.B = matB;
            slot.inDim = head.InDim;
            slot.outDim = head.OutDim;
        }

        double elapsedMs = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
        long bytes = LoraAdapterBank.ComputeAdapterBytes(adapter);
        return new DocToLoraGenerationResult(adapter, elapsedMs, bytes, numChunks, BaseModelSha256);
    }

    /// <summary>
    /// Serializes this hypernetwork using the canonical <c>glacier-doc2lora-v1</c> SafeTensors schema.
    /// </summary>
    public void SaveSafeTensors(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var entries = new List<(string Name, long[] Shape, float[] Data)>(Heads.Count * 4);
        var projSet = new HashSet<string>(StringComparer.Ordinal);

        foreach (var h in Heads)
        {
            int rowsA = h.InDim * h.Rank;
            int rowsB = h.Rank * h.OutDim;
            projSet.Add(DocToLoraHypernetworkSchema.GetProjectionToken(h.Projection));
            entries.Add((DocToLoraHypernetworkSchema.TensorNameWa(h.Layer, h.Projection), [rowsA, h.HiddenDim], h.Wa));
            if (h.Ba is not null)
                entries.Add((DocToLoraHypernetworkSchema.TensorNameBa(h.Layer, h.Projection), [rowsA], h.Ba));
            entries.Add((DocToLoraHypernetworkSchema.TensorNameWb(h.Layer, h.Projection), [rowsB, h.HiddenDim], h.Wb));
            if (h.Bb is not null)
                entries.Add((DocToLoraHypernetworkSchema.TensorNameBb(h.Layer, h.Projection), [rowsB], h.Bb));
        }

        var sortedProjs = new List<string>(projSet);
        sortedProjs.Sort(StringComparer.Ordinal);

        using var headerMs = new MemoryStream();
        using (var w = new Utf8JsonWriter(headerMs))
        {
            w.WriteStartObject();
            w.WriteStartObject("__metadata__");
            w.WriteString(DocToLoraHypernetworkSchema.MetaFormat, DocToLoraHypernetworkSchema.FormatId);
            w.WriteString(DocToLoraHypernetworkSchema.MetaBaseModelSha256, BaseModelSha256);
            w.WriteString(DocToLoraHypernetworkSchema.MetaHiddenDim, HiddenDim.ToString(CultureInfo.InvariantCulture));
            w.WriteString(DocToLoraHypernetworkSchema.MetaLayerCount, LayerCount.ToString(CultureInfo.InvariantCulture));
            w.WriteString(DocToLoraHypernetworkSchema.MetaRank, Rank.ToString(CultureInfo.InvariantCulture));
            w.WriteString(DocToLoraHypernetworkSchema.MetaAlpha, Alpha.ToString("R", CultureInfo.InvariantCulture));
            w.WriteString(DocToLoraHypernetworkSchema.MetaChunkPool, Pooling.ToString().ToLowerInvariant());
            w.WriteString(DocToLoraHypernetworkSchema.MetaProjections, string.Join(',', sortedProjs));
            w.WriteEndObject();

            ulong offset = 0;
            foreach (var (name, shape, data) in entries)
            {
                ulong byteLen = (ulong)data.LongLength * sizeof(float);
                w.WriteStartObject(name);
                w.WriteString("dtype", "F32");
                w.WriteStartArray("shape");
                for (int d = 0; d < shape.Length; d++) w.WriteNumberValue(shape[d]);
                w.WriteEndArray();
                w.WriteStartArray("data_offsets");
                w.WriteNumberValue(offset);
                w.WriteNumberValue(offset + byteLen);
                w.WriteEndArray();
                w.WriteEndObject();
                offset += byteLen;
            }
            w.WriteEndObject();
        }

        byte[] headerBytes = headerMs.ToArray();
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        string tempPath = $"{path}.tmp.{Guid.NewGuid():N}";
        try
        {
            using (var fs = new FileStream(tempPath, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                Span<byte> lenBuf = stackalloc byte[8];
                BitConverter.TryWriteBytes(lenBuf, (ulong)headerBytes.Length);
                fs.Write(lenBuf);
                fs.Write(headerBytes);
                foreach (var (_, _, data) in entries)
                {
                    fs.Write(MemoryMarshal.AsBytes(data.AsSpan()));
                }
                fs.Flush(true);
            }
            File.Move(tempPath, path, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tempPath)) File.Delete(tempPath); } catch { }
            throw;
        }
    }

    private static void PoolChunks(
        ReadOnlySpan<float> chunks,
        int numChunks,
        int hiddenDim,
        DocChunkPooling pooling,
        Span<float> pooled)
    {
        switch (pooling)
        {
            case DocChunkPooling.Last:
                chunks.Slice((numChunks - 1) * hiddenDim, hiddenDim).CopyTo(pooled);
                break;

            case DocChunkPooling.Max:
                chunks.Slice(0, hiddenDim).CopyTo(pooled);
                for (int c = 1; c < numChunks; c++)
                {
                    var row = chunks.Slice(c * hiddenDim, hiddenDim);
                    for (int d = 0; d < hiddenDim; d++)
                    {
                        if (row[d] > pooled[d]) pooled[d] = row[d];
                    }
                }
                break;

            case DocChunkPooling.Mean:
            default:
                pooled.Clear();
                for (int c = 0; c < numChunks; c++)
                {
                    var row = chunks.Slice(c * hiddenDim, hiddenDim);
                    for (int d = 0; d < hiddenDim; d++)
                        pooled[d] += row[d];
                }
                float inv = 1.0f / numChunks;
                for (int d = 0; d < hiddenDim; d++)
                    pooled[d] *= inv;
                break;
        }
    }

    private static void MatVecSimd(
        float[] weight,
        float[]? bias,
        ReadOnlySpan<float> x,
        float[] y,
        int rows,
        int cols)
    {
        ReadOnlySpan<float> wSpan = weight;
        int vecLen = Vector<float>.Count;
        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<float> row = wSpan.Slice(r * cols, cols);
            float sum = 0f;
            int c = 0;
            if (Vector.IsHardwareAccelerated && cols >= vecLen)
            {
                Vector<float> acc = Vector<float>.Zero;
                for (; c <= cols - vecLen; c += vecLen)
                {
                    acc += new Vector<float>(row.Slice(c, vecLen)) * new Vector<float>(x.Slice(c, vecLen));
                }
                sum = Vector.Sum(acc);
            }
            for (; c < cols; c++) sum += row[c] * x[c];
            if (bias is not null) sum += bias[r];
            y[r] = sum;
        }
    }
}

/// <summary>
/// Loader for Pillar 26 Track B <c>Doc-to-LoRA</c> SafeTensors and GGUF hypernetwork checkpoints.
/// </summary>
public static unsafe class DocToLoraLoader
{
    public static DocToLoraHypernetwork LoadSafeTensors(string path, string? expectedBaseModelSha256 = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using var st = SafetensorsFile.Open(path);

        if (!st.Metadata.TryGetValue(DocToLoraHypernetworkSchema.MetaFormat, out string? fmt) ||
            !string.Equals(fmt, DocToLoraHypernetworkSchema.FormatId, StringComparison.Ordinal))
        {
            throw new InvalidDataException($"Invalid or missing '{DocToLoraHypernetworkSchema.MetaFormat}' metadata (got '{fmt}').");
        }

        string baseSha = st.Metadata.GetValueOrDefault(DocToLoraHypernetworkSchema.MetaBaseModelSha256, string.Empty).Trim().ToLowerInvariant();
        if (!string.IsNullOrWhiteSpace(expectedBaseModelSha256) &&
            !string.Equals(baseSha, expectedBaseModelSha256.Trim().ToLowerInvariant(), StringComparison.Ordinal))
        {
            throw new InvalidOperationException($"SafeTensors hypernetwork base_model_sha256 '{baseSha}' != expected '{expectedBaseModelSha256}'.");
        }

        int hiddenDim = ParsePositiveInt(st.Metadata, DocToLoraHypernetworkSchema.MetaHiddenDim);
        int layerCount = ParsePositiveInt(st.Metadata, DocToLoraHypernetworkSchema.MetaLayerCount);
        int rank = ParsePositiveInt(st.Metadata, DocToLoraHypernetworkSchema.MetaRank);
        float alpha = ParsePositiveFloat(st.Metadata, DocToLoraHypernetworkSchema.MetaAlpha);
        DocChunkPooling pooling = ParsePooling(st.Metadata.GetValueOrDefault(DocToLoraHypernetworkSchema.MetaChunkPool, "mean"));

        if (rank > DocToLoraHypernetworkSchema.MaxRank)
            throw new InvalidDataException($"Doc-to-LoRA rank {rank} exceeds MaxRank {DocToLoraHypernetworkSchema.MaxRank}.");
        if (layerCount > DocToLoraHypernetworkSchema.MaxLayerCount)
            throw new InvalidDataException($"Doc-to-LoRA layerCount {layerCount} exceeds MaxLayerCount {DocToLoraHypernetworkSchema.MaxLayerCount}.");

        var pairs = DiscoverProjectionKeys(st.Tensors.Keys);
        if (pairs.Count == 0)
            throw new InvalidDataException("No 'hyper.blk.<layer>.<proj>.w_a' tensors found in SafeTensors file.");

        var heads = new List<DocToLoraProjectionHead>(pairs.Count);
        foreach (var (layer, proj) in pairs)
        {
            string waName = DocToLoraHypernetworkSchema.TensorNameWa(layer, proj);
            string wbName = DocToLoraHypernetworkSchema.TensorNameWb(layer, proj);
            string baName = DocToLoraHypernetworkSchema.TensorNameBa(layer, proj);
            string bbName = DocToLoraHypernetworkSchema.TensorNameBb(layer, proj);

            if (!st.Tensors.TryGetValue(waName, out var waInfo))
                throw new InvalidDataException($"Missing required tensor '{waName}'.");
            if (!st.Tensors.TryGetValue(wbName, out var wbInfo))
                throw new InvalidDataException($"Missing paired tensor '{wbName}' for '{waName}'.");

            ValidateF32Matrix(waInfo, hiddenDim, rank, out int rowsA);
            ValidateF32Matrix(wbInfo, hiddenDim, rank, out int rowsB);
            int inDim = rowsA / rank;
            int outDim = rowsB / rank;

            float[] wa = ReadSafeTensorFloats(st, waInfo);
            float[] wb = ReadSafeTensorFloats(st, wbInfo);
            float[]? ba = st.Tensors.TryGetValue(baName, out var baInfo) ? ReadSafeTensorVector(st, baInfo, rowsA) : null;
            float[]? bb = st.Tensors.TryGetValue(bbName, out var bbInfo) ? ReadSafeTensorVector(st, bbInfo, rowsB) : null;

            heads.Add(new DocToLoraProjectionHead(layer, proj, inDim, outDim, rank, hiddenDim, wa, ba, wb, bb));
        }

        return new DocToLoraHypernetwork(baseSha, hiddenDim, layerCount, rank, alpha, pooling, heads);
    }

    public static DocToLoraHypernetwork LoadGguf(string path, string? expectedBaseModelSha256 = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using var gguf = GgufFile.Open(path);

        string fmt = gguf.GetMetadataString(DocToLoraHypernetworkSchema.MetaFormat, string.Empty);
        if (!string.Equals(fmt, DocToLoraHypernetworkSchema.FormatId, StringComparison.Ordinal))
            throw new InvalidDataException($"Invalid or missing '{DocToLoraHypernetworkSchema.MetaFormat}' GGUF metadata (got '{fmt}').");

        string baseSha = gguf.GetMetadataString(DocToLoraHypernetworkSchema.MetaBaseModelSha256, string.Empty).Trim().ToLowerInvariant();
        if (!string.IsNullOrWhiteSpace(expectedBaseModelSha256) &&
            !string.Equals(baseSha, expectedBaseModelSha256.Trim().ToLowerInvariant(), StringComparison.Ordinal))
        {
            throw new InvalidOperationException($"GGUF hypernetwork base_model_sha256 '{baseSha}' != expected '{expectedBaseModelSha256}'.");
        }

        int hiddenDim = checked((int)gguf.GetMetadataUInt32(DocToLoraHypernetworkSchema.MetaHiddenDim, 0));
        int layerCount = checked((int)gguf.GetMetadataUInt32(DocToLoraHypernetworkSchema.MetaLayerCount, 0));
        int rank = checked((int)gguf.GetMetadataUInt32(DocToLoraHypernetworkSchema.MetaRank, 0));
        float alpha = gguf.GetMetadataSingle(DocToLoraHypernetworkSchema.MetaAlpha, 0f);
        DocChunkPooling pooling = ParsePooling(gguf.GetMetadataString(DocToLoraHypernetworkSchema.MetaChunkPool, "mean"));

        if (hiddenDim <= 0 || layerCount <= 0 || layerCount > DocToLoraHypernetworkSchema.MaxLayerCount ||
            rank <= 0 || rank > DocToLoraHypernetworkSchema.MaxRank || !float.IsFinite(alpha) || alpha <= 0f)
        {
            throw new InvalidDataException("Invalid Doc-to-LoRA GGUF header metadata bounds.");
        }

        var tensorNames = new List<string>(gguf.Tensors.Count);
        foreach (var k in gguf.Tensors.Keys) tensorNames.Add(k);
        var pairs = DiscoverProjectionKeys(tensorNames);
        if (pairs.Count == 0)
            throw new InvalidDataException("No 'hyper.blk.<layer>.<proj>.w_a' tensors found in GGUF file.");

        var heads = new List<DocToLoraProjectionHead>(pairs.Count);
        foreach (var (layer, proj) in pairs)
        {
            string waName = DocToLoraHypernetworkSchema.TensorNameWa(layer, proj);
            string wbName = DocToLoraHypernetworkSchema.TensorNameWb(layer, proj);
            string baName = DocToLoraHypernetworkSchema.TensorNameBa(layer, proj);
            string bbName = DocToLoraHypernetworkSchema.TensorNameBb(layer, proj);

            if (!gguf.Tensors.TryGetValue(waName, out var waInfo))
                throw new InvalidDataException($"Missing required GGUF tensor '{waName}'.");
            if (!gguf.Tensors.TryGetValue(wbName, out var wbInfo))
                throw new InvalidDataException($"Missing paired GGUF tensor '{wbName}'.");

            // GGUF stores dims reversed: [cols, rows]
            if (waInfo.Type != GgufType.F32 || waInfo.Dimensions.Length != 2 || waInfo.Dimensions[0] != (ulong)hiddenDim)
                throw new InvalidDataException($"Invalid GGUF tensor '{waName}' type/shape.");
            if (wbInfo.Type != GgufType.F32 || wbInfo.Dimensions.Length != 2 || wbInfo.Dimensions[0] != (ulong)hiddenDim)
                throw new InvalidDataException($"Invalid GGUF tensor '{wbName}' type/shape.");

            long rowsA = (long)waInfo.Dimensions[1];
            long rowsB = (long)wbInfo.Dimensions[1];
            if (rowsA <= 0 || rowsA % rank != 0 || rowsB <= 0 || rowsB % rank != 0)
                throw new InvalidDataException($"GGUF hypernetwork rows ({rowsA}, {rowsB}) must be positive multiples of rank {rank}.");

            float[] wa = ReadGgufFloats(gguf, waInfo);
            float[] wb = ReadGgufFloats(gguf, wbInfo);
            float[]? ba = gguf.Tensors.TryGetValue(baName, out var baInfo) ? ReadGgufVector(gguf, baInfo, (int)rowsA) : null;
            float[]? bb = gguf.Tensors.TryGetValue(bbName, out var bbInfo) ? ReadGgufVector(gguf, bbInfo, (int)rowsB) : null;

            heads.Add(new DocToLoraProjectionHead(layer, proj, (int)(rowsA / rank), (int)(rowsB / rank), rank, hiddenDim, wa, ba, wb, bb));
        }

        return new DocToLoraHypernetwork(baseSha, hiddenDim, layerCount, rank, alpha, pooling, heads);
    }

    internal static void ValidateFinite(ReadOnlySpan<float> values, string context)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
                throw new InvalidDataException($"Non-finite float value ({values[i]}) in {context} at index {i}.");
        }
    }

    private static List<(int Layer, LoraProjection Proj)> DiscoverProjectionKeys(IEnumerable<string> names)
    {
        var list = new List<(int Layer, LoraProjection Proj)>();
        var seen = new HashSet<(int, LoraProjection)>();
        foreach (string name in names)
        {
            if (!name.StartsWith("hyper.blk.", StringComparison.Ordinal) || !name.EndsWith(".w_a", StringComparison.Ordinal))
                continue;
            var parts = name.Split('.');
            if (parts.Length != 5) continue;
            if (!int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out int layer) || layer < 0)
                continue;
            if (!DocToLoraHypernetworkSchema.TryParseProjectionToken(parts[3], out var proj))
                continue;
            if (seen.Add((layer, proj)))
                list.Add((layer, proj));
        }
        list.Sort((a, b) => a.Layer != b.Layer ? a.Layer.CompareTo(b.Layer) : a.Proj.CompareTo(b.Proj));
        return list;
    }

    private static void ValidateF32Matrix(SafetensorsTensorInfo info, int expectedCols, int rank, out int rows)
    {
        if (!string.Equals(info.Dtype, "F32", StringComparison.Ordinal))
            throw new InvalidDataException($"Tensor '{info.Name}' dtype '{info.Dtype}' is unsupported (expected F32).");
        if (info.Shape.Length != 2 || info.Shape[1] != expectedCols || info.Shape[0] <= 0)
            throw new InvalidDataException($"Tensor '{info.Name}' shape [{string.Join(',', info.Shape)}] incompatible with [*, {expectedCols}].");
        if (info.Shape[0] % rank != 0)
            throw new InvalidDataException($"Tensor '{info.Name}' rows {info.Shape[0]} is not divisible by rank {rank}.");
        rows = checked((int)info.Shape[0]);
    }

    private static float[] ReadSafeTensorFloats(SafetensorsFile st, SafetensorsTensorInfo info)
    {
        int elemCount = checked((int)info.ElementCount);
        float[] dst = new float[elemCount];
        byte* src = st.GetTensorPointer(info.Name);
        new ReadOnlySpan<byte>(src, checked(elemCount * sizeof(float))).CopyTo(MemoryMarshal.AsBytes(dst.AsSpan()));
        return dst;
    }

    private static float[] ReadSafeTensorVector(SafetensorsFile st, SafetensorsTensorInfo info, int expectedLen)
    {
        if (!string.Equals(info.Dtype, "F32", StringComparison.Ordinal) || info.Shape.Length != 1 || info.Shape[0] != expectedLen)
            throw new InvalidDataException($"Bias tensor '{info.Name}' must be F32[{expectedLen}].");
        return ReadSafeTensorFloats(st, info);
    }

    private static float[] ReadGgufFloats(GgufFile gguf, GgufTensorInfo info)
    {
        int elemCount = checked((int)info.ElementCount);
        float[] dst = new float[elemCount];
        byte* src = gguf.GetTensorPointer(info.Name);
        new ReadOnlySpan<byte>(src, checked(elemCount * sizeof(float))).CopyTo(MemoryMarshal.AsBytes(dst.AsSpan()));
        return dst;
    }

    private static float[] ReadGgufVector(GgufFile gguf, GgufTensorInfo info, int expectedLen)
    {
        if (info.Type != GgufType.F32 || info.Dimensions.Length != 1 || info.Dimensions[0] != (ulong)expectedLen)
            throw new InvalidDataException($"GGUF bias tensor '{info.Name}' must be F32[{expectedLen}].");
        return ReadGgufFloats(gguf, info);
    }

    private static int ParsePositiveInt(Dictionary<string, string> meta, string key)
    {
        if (!meta.TryGetValue(key, out string? raw) || !int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int val) || val <= 0)
            throw new InvalidDataException($"Invalid or missing positive integer metadata '{key}'.");
        return val;
    }

    private static float ParsePositiveFloat(Dictionary<string, string> meta, string key)
    {
        if (!meta.TryGetValue(key, out string? raw) || !float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out float val) || !float.IsFinite(val) || val <= 0f)
            throw new InvalidDataException($"Invalid or missing positive float metadata '{key}'.");
        return val;
    }

    private static DocChunkPooling ParsePooling(string raw) => raw.Trim().ToLowerInvariant() switch
    {
        "mean" => DocChunkPooling.Mean,
        "max" => DocChunkPooling.Max,
        "last" => DocChunkPooling.Last,
        _ => throw new InvalidDataException($"Unsupported doc2lora chunk pooling mode '{raw}'.")
    };
}
