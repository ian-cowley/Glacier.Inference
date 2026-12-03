namespace Glacier.Inference.Kronos;

using System;
using System.IO;
using System.Text.Json;

/// <summary>
/// Weight storage precision for Kronos linear projections.
/// Embeddings, norms, and small projections remain in FP32.
/// </summary>
public enum KronosQuantMode
{
    Fp32 = 0,
    Q8_0 = 1,
}

/// <summary>
/// Parsed configuration for <c>Kronos-Tokenizer-base</c>.
/// </summary>
public sealed record KronosTokenizerConfig(
    int DIn,
    int DModel,
    int NHeads,
    int FfDim,
    int NEncLayers,
    int NDecLayers,
    int S1Bits,
    int S2Bits)
{
    public int CodebookDim => S1Bits + S2Bits;
    public int HeadDim => DModel / NHeads;
    public int EncoderBlockCount => NEncLayers - 1;
    public int DecoderBlockCount => NDecLayers - 1;

    public static KronosTokenizerConfig Load(string configPath)
    {
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"Kronos tokenizer config not found: {configPath}", configPath);

        using var doc = JsonDocument.Parse(File.ReadAllText(configPath));
        var root = doc.RootElement;
        return new KronosTokenizerConfig(
            DIn: GetInt(root, "d_in", 6),
            DModel: GetInt(root, "d_model", 256),
            NHeads: GetInt(root, "n_heads", 4),
            FfDim: GetInt(root, "ff_dim", 512),
            NEncLayers: GetInt(root, "n_enc_layers", 4),
            NDecLayers: GetInt(root, "n_dec_layers", 4),
            S1Bits: GetInt(root, "s1_bits", 10),
            S2Bits: GetInt(root, "s2_bits", 10));
    }

    internal static int GetInt(JsonElement root, string name, int fallback) =>
        root.TryGetProperty(name, out var el) && el.TryGetInt32(out int v) ? v : fallback;

    internal static bool GetBool(JsonElement root, string name, bool fallback) =>
        root.TryGetProperty(name, out var el) && (el.ValueKind == JsonValueKind.True || el.ValueKind == JsonValueKind.False)
            ? el.GetBoolean()
            : fallback;
}

/// <summary>
/// Parsed configuration for <c>Kronos-base</c>.
/// </summary>
public sealed record KronosModelConfig(
    int S1Bits,
    int S2Bits,
    int NLayers,
    int DModel,
    int NHeads,
    int FfDim,
    bool LearnTe)
{
    public int VocabS1 => 1 << S1Bits;
    public int VocabS2 => 1 << S2Bits;
    public int HeadDim => DModel / NHeads;
    public int CrossHeads => 4;
    public int CrossHeadDim => DModel / CrossHeads;

    public static KronosModelConfig Load(string configPath)
    {
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"Kronos model config not found: {configPath}", configPath);

        using var doc = JsonDocument.Parse(File.ReadAllText(configPath));
        var root = doc.RootElement;
        return new KronosModelConfig(
            S1Bits: KronosTokenizerConfig.GetInt(root, "s1_bits", 10),
            S2Bits: KronosTokenizerConfig.GetInt(root, "s2_bits", 10),
            NLayers: KronosTokenizerConfig.GetInt(root, "n_layers", 12),
            DModel: KronosTokenizerConfig.GetInt(root, "d_model", 832),
            NHeads: KronosTokenizerConfig.GetInt(root, "n_heads", 16),
            FfDim: KronosTokenizerConfig.GetInt(root, "ff_dim", 2048),
            LearnTe: KronosTokenizerConfig.GetBool(root, "learn_te", true));
    }
}
