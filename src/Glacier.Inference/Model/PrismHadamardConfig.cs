namespace Glacier.Inference.Model;

using System;
using System.Collections.Generic;
using Glacier.Inference.Gguf;

/// <summary>
/// Runtime configuration for Prism ML <c>prism.hadamard.*</c> online blockwise
/// Walsh-Hadamard rotation metadata (e.g., Ternary-Bonsai-2.5).
/// </summary>
public sealed class PrismHadamardConfig
{
    public required int Version { get; init; }
    public required bool TiedOutput { get; init; }
    public required int BlockSize { get; init; }
    public required string Transform { get; init; }
    public required string Axis { get; init; }
    public required string SignMode { get; init; }
    public required bool GdnVGrouped { get; init; }
    public required IReadOnlyDictionary<int, float[]> SignsByWidth { get; init; }
    public required IReadOnlySet<string> WeightNames { get; init; }
    public required IReadOnlySet<string> InverseWeightNames { get; init; }

    public bool IsForwardRotated(string tensorName) =>
        !string.IsNullOrEmpty(tensorName) && WeightNames.Contains(tensorName);

    public bool IsInverseRotated(string tensorName) =>
        !string.IsNullOrEmpty(tensorName) && InverseWeightNames.Contains(tensorName);

    public float[]? GetSigns(int width) =>
        SignsByWidth.TryGetValue(width, out float[]? signs) ? signs : null;

    /// <summary>
    /// Parses <c>prism.hadamard.*</c> metadata from <paramref name="gguf"/> if present;
    /// returns <c>null</c> for standard unrotated GGUF files.
    /// </summary>
    public static PrismHadamardConfig? TryLoad(GgufFile gguf)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        if (!gguf.Metadata.TryGetValue("prism.hadamard.version", out object? verObj))
            return null;

        int version = Convert.ToInt32(verObj);
        bool tiedOutput = gguf.GetMetadataBool("prism.hadamard.tied_output", false);
        if (version != 1 && version != 2)
            throw new NotSupportedException($"Unsupported prism.hadamard.version: {version}.");
        if ((version == 2) != tiedOutput)
            throw new InvalidOperationException("prism.hadamard v2 requires tied_output=true; v1 forbids it.");

        int blockSize = (int)gguf.GetMetadataUInt32("prism.hadamard.block_size", 0);
        if (blockSize <= 0 || (blockSize & (blockSize - 1)) != 0)
            throw new InvalidOperationException($"Invalid prism.hadamard.block_size: {blockSize}.");

        string transform = gguf.GetMetadataString("prism.hadamard.transform");
        string axis = gguf.GetMetadataString("prism.hadamard.axis");
        string signMode = gguf.GetMetadataString("prism.hadamard.sign_mode");
        if (transform != "normalized-sylvester-walsh-hadamard")
            throw new NotSupportedException($"Unsupported prism.hadamard.transform: '{transform}'.");
        if (axis != "input-last-dimension")
            throw new NotSupportedException($"Unsupported prism.hadamard.axis: '{axis}'.");
        if (signMode != "identity" && signMode != "explicit")
            throw new NotSupportedException($"Unsupported prism.hadamard.sign_mode: '{signMode}'.");

        var weightNames = new HashSet<string>(StringComparer.Ordinal);
        if (gguf.Metadata.TryGetValue("prism.hadamard.weight_names", out object? wnObj) && wnObj is List<object> wnList)
        {
            foreach (object item in wnList)
            {
                if (item is string s && s.Length > 0)
                    weightNames.Add(s);
            }
        }
        if (weightNames.Count == 0)
            throw new InvalidOperationException("prism.hadamard.weight_names is empty.");

        var inverseNames = new HashSet<string>(StringComparer.Ordinal);
        if (gguf.Metadata.TryGetValue("prism.hadamard.inverse_weight_names", out object? invObj) && invObj is List<object> invList)
        {
            foreach (object item in invList)
            {
                if (item is string s && s.Length > 0)
                    inverseNames.Add(s);
            }
        }

        var signsByWidth = new Dictionary<int, float[]>();
        if (signMode == "explicit")
        {
            if (!gguf.Metadata.TryGetValue("prism.hadamard.sign_widths", out object? swObj) || swObj is not List<object> swList || swList.Count == 0)
                throw new InvalidOperationException("prism.hadamard.sign_mode is explicit but sign_widths is missing or empty.");
            if (!gguf.Metadata.TryGetValue("prism.hadamard.sign_values", out object? svObj) || svObj is not List<object> svList)
                throw new InvalidOperationException("prism.hadamard.sign_mode is explicit but sign_values is missing.");

            int offset = 0;
            for (int wIdx = 0; wIdx < swList.Count; wIdx++)
            {
                int width = Convert.ToInt32(swList[wIdx]);
                if (width <= 0 || (width % blockSize) != 0 || offset + width > svList.Count)
                    throw new InvalidOperationException($"Invalid prism.hadamard sign width {width} at index {wIdx}.");
                if (signsByWidth.ContainsKey(width))
                    throw new InvalidOperationException($"Duplicate prism.hadamard sign width {width}.");

                var vec = new float[width];
                for (int i = 0; i < width; i++)
                {
                    int v = Convert.ToInt32(svList[offset + i]);
                    if (v != 1 && v != -1)
                        throw new InvalidOperationException($"prism.hadamard sign value {v} must be +1 or -1.");
                    vec[i] = v;
                }
                signsByWidth[width] = vec;
                offset += width;
            }
            if (offset != svList.Count)
                throw new InvalidOperationException($"prism.hadamard.sign_values length mismatch ({offset} != {svList.Count}).");
        }

        bool gdnVGrouped = gguf.GetMetadataBool("prism.hadamard.gdn_v_grouped", false);

        return new PrismHadamardConfig
        {
            Version = version,
            TiedOutput = tiedOutput,
            BlockSize = blockSize,
            Transform = transform,
            Axis = axis,
            SignMode = signMode,
            GdnVGrouped = gdnVGrouped,
            SignsByWidth = signsByWidth,
            WeightNames = weightNames,
            InverseWeightNames = inverseNames,
        };
    }

    /// <summary>
    /// Applies the normalized Sylvester Walsh-Hadamard transform <c>H_B / sqrt(B)</c>
    /// in place across each contiguous <paramref name="blockSize"/> slice of <paramref name="data"/>.
    /// </summary>
    public static void ApplySylvesterFwhtInPlace(Span<float> data, int blockSize)
    {
        if (blockSize <= 0 || (blockSize & (blockSize - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(blockSize), blockSize, "Block size must be a positive power of 2.");
        if ((data.Length % blockSize) != 0)
            throw new ArgumentException($"Data length ({data.Length}) must be divisible by block size ({blockSize}).", nameof(data));

        if (blockSize == 1)
            return;

        float scale = 1f / MathF.Sqrt(blockSize);
        for (int blkBase = 0; blkBase < data.Length; blkBase += blockSize)
        {
            Span<float> b = data.Slice(blkBase, blockSize);
            for (int len = 1; len < blockSize; len <<= 1)
            {
                int step = len << 1;
                for (int i = 0; i < blockSize; i += step)
                {
                    for (int j = 0; j < len; j++)
                    {
                        float u = b[i + j];
                        float v = b[i + j + len];
                        b[i + j] = u + v;
                        b[i + j + len] = u - v;
                    }
                }
            }
            for (int i = 0; i < blockSize; i++)
                b[i] *= scale;
        }
    }

    /// <summary>
    /// Restores the primal basis from a Hadamard-latent lookup embedding row:
    /// <c>h = signs * (H_B z)</c> (matching <c>llama.cpp</c> <c>build_tok</c>).
    /// </summary>
    public static void ApplyInverseEmbedding(Span<float> dst, PrismHadamardConfig cfg)
    {
        ApplySylvesterFwhtInPlace(dst, cfg.BlockSize);
        float[]? signs = cfg.GetSigns(dst.Length);
        if (signs == null)
            return;
        for (int i = 0; i < dst.Length; i++)
            dst[i] *= signs[i];
    }
}
