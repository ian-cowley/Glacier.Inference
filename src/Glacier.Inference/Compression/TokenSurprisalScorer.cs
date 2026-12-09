namespace Glacier.Inference.Compression;

using System;
using System.Diagnostics;
using System.Text;
using System.Threading;
using Glacier.Inference.Engine;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Per-token and aggregate neural surprisal and quantized compression telemetry for a sequence.
/// </summary>
public sealed record TokenSurprisalResult
{
    public required int[] TokenIds { get; init; }
    public required double[] ExactSurprisalBits { get; init; }
    public required double[] QuantizedSurprisalBits { get; init; }
    public required int ByteCount { get; init; }
    public required int PrecisionBits { get; init; }
    public required double TotalExactBits { get; init; }
    public required double TotalQuantizedBits { get; init; }
    public required TimeSpan Elapsed { get; init; }

    /// <summary>Exact Shannon bits per UTF-8 byte (<c>TotalExactBits / ByteCount</c>).</summary>
    public double ExactBitsPerByte => ByteCount > 0 ? TotalExactBits / ByteCount : 0.0;

    /// <summary>Quantized CDF bits per UTF-8 byte (<c>TotalQuantizedBits / ByteCount</c>), closely matching actual range-coded output.</summary>
    public double QuantizedBitsPerByte => ByteCount > 0 ? TotalQuantizedBits / ByteCount : 0.0;

    /// <summary>Exact average surprisal per token in bits.</summary>
    public double ExactBitsPerToken => TokenIds.Length > 0 ? TotalExactBits / TokenIds.Length : 0.0;

    /// <summary>Quantized average code length per token in bits.</summary>
    public double QuantizedBitsPerToken => TokenIds.Length > 0 ? TotalQuantizedBits / TokenIds.Length : 0.0;

    /// <summary>Implied lossless compression ratio (<c>(ByteCount * 8) / TotalQuantizedBits</c>).</summary>
    public double CompressionRatio => TotalQuantizedBits > 0.0 ? (ByteCount * 8.0) / TotalQuantizedBits : 0.0;

    /// <summary>Quantization overhead in bits per token (<c>QuantizedBitsPerToken - ExactBitsPerToken</c>).</summary>
    public double QuantizationOverheadBitsPerToken => QuantizedBitsPerToken - ExactBitsPerToken;

    /// <summary>Evaluation throughput in tokens per second.</summary>
    public double TokensPerSecond => Elapsed.TotalSeconds > 0.0 ? TokenIds.Length / Elapsed.TotalSeconds : 0.0;
}

/// <summary>
/// High-level, Native AOT-compatible token surprisal and neural compression scorer.
/// Computes per-token exact surprisal (<c>-log2 P(token_t | token_&lt;t)</c>), quantized CDF code length,
/// total bits, and bits-per-byte (bpb) for token sequences or UTF-8 text using a strictly deterministic
/// <see cref="NeuralProbabilityProvider"/>.
/// </summary>
public sealed class TokenSurprisalScorer
{
    private readonly NeuralProbabilityProvider _provider;
    private readonly BpeTokenizer? _tokenizer;
    private readonly uint[] _cdfBuffer;

    public TokenSurprisalScorer(
        NeuralProbabilityProvider provider,
        BpeTokenizer? tokenizer = null)
    {
        _provider = provider ?? throw new ArgumentNullException(nameof(provider));
        _tokenizer = tokenizer;
        _cdfBuffer = new uint[_provider.VocabSize + 1];
    }

    /// <summary>
    /// Convenience constructor wrapping an <see cref="ISpeculativeTarget"/> (such as <see cref="InferenceSession"/>).
    /// </summary>
    public TokenSurprisalScorer(
        ISpeculativeTarget target,
        int? precisionBits = null,
        OnlineAdaptationOptions? adaptationOptions = null)
        : this(new NeuralProbabilityProvider(target, precisionBits, adaptationOptions), target.Tokenizer)
    {
    }

    public NeuralProbabilityProvider Provider => _provider;
    public BpeTokenizer? Tokenizer => _tokenizer;

    /// <summary>
    /// Scores a pre-tokenized sequence, returning per-token exact &amp; quantized surprisal in bits,
    /// total bits, and bits-per-byte (using <paramref name="utf8ByteCount"/>).
    /// </summary>
    public TokenSurprisalResult ScoreTokens(
        ReadOnlySpan<int> tokens,
        int utf8ByteCount = 0,
        bool useBosToken = true,
        CancellationToken ct = default)
    {
        if (utf8ByteCount < 0)
            throw new ArgumentOutOfRangeException(nameof(utf8ByteCount), utf8ByteCount, "Byte count must be non-negative.");

        var sw = Stopwatch.StartNew();
        int n = tokens.Length;
        int[] tokenCopy = n > 0 ? tokens.ToArray() : Array.Empty<int>();
        double[] exactBits = n > 0 ? new double[n] : Array.Empty<double>();
        double[] quantBits = n > 0 ? new double[n] : Array.Empty<double>();

        _provider.Reset(useBosToken: useBosToken);

        double totalExact = 0.0;
        double totalQuant = 0.0;
        int precisionBits = _provider.PrecisionBits;

        for (int i = 0; i < n; i++)
        {
            ct.ThrowIfCancellationRequested();
            int tok = tokens[i];

            double exact = _provider.ComputeExactSurprisalBits(tok);
            _provider.ComputeNextCdf(_cdfBuffer);
            double quant = DeterministicCdfQuantizer.ComputeQuantizedSurprisalBits(_cdfBuffer, tok, precisionBits);

            exactBits[i] = exact;
            quantBits[i] = quant;
            totalExact += exact;
            totalQuant += quant;

            if (i + 1 < n)
            {
                _provider.Advance(tok);
            }
        }

        sw.Stop();
        return new TokenSurprisalResult
        {
            TokenIds = tokenCopy,
            ExactSurprisalBits = exactBits,
            QuantizedSurprisalBits = quantBits,
            ByteCount = utf8ByteCount > 0 ? utf8ByteCount : n,
            PrecisionBits = precisionBits,
            TotalExactBits = totalExact,
            TotalQuantizedBits = totalQuant,
            Elapsed = sw.Elapsed
        };
    }

    /// <summary>
    /// Encodes <paramref name="text"/> using the configured <see cref="BpeTokenizer"/> and scores
    /// per-token surprisal and bits-per-byte against its exact UTF-8 byte length.
    /// </summary>
    public TokenSurprisalResult ScoreText(
        string text,
        bool useBosToken = true,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (_tokenizer == null)
            throw new InvalidOperationException("ScoreText requires a BpeTokenizer (supply it in the constructor or use ScoreTokens).");

        int byteCount = Encoding.UTF8.GetByteCount(text);
        int[] tokens = text.Length == 0 ? Array.Empty<int>() : _tokenizer.Encode(text);
        return ScoreTokens(tokens, byteCount, useBosToken, ct);
    }

    /// <summary>
    /// Decodes UTF-8 bytes to text, tokenizes via <see cref="BpeTokenizer"/>, and scores surprisal
    /// and bits-per-byte against <paramref name="utf8Bytes"/>.Length.
    /// </summary>
    public TokenSurprisalResult ScoreUtf8(
        ReadOnlySpan<byte> utf8Bytes,
        bool useBosToken = true,
        CancellationToken ct = default)
    {
        if (_tokenizer == null)
            throw new InvalidOperationException("ScoreUtf8 requires a BpeTokenizer (supply it in the constructor or use ScoreTokens).");

        if (utf8Bytes.IsEmpty)
            return ScoreTokens(ReadOnlySpan<int>.Empty, 0, useBosToken, ct);

        string text = Encoding.UTF8.GetString(utf8Bytes);
        int[] tokens = _tokenizer.Encode(text);
        return ScoreTokens(tokens, utf8Bytes.Length, useBosToken, ct);
    }
}
