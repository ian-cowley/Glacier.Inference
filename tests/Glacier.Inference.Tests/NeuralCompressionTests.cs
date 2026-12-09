namespace Glacier.Inference.Tests;

using System;
using System.IO;
using System.Linq;
using System.Text;
using Glacier.Inference.Compression;
using Glacier.Inference.Engine;
using Glacier.Inference.Hardware;
using Xunit;
using Xunit.Abstractions;

public sealed class NeuralCompressionTests
{
    private readonly ITestOutputHelper _output;

    public NeuralCompressionTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // -------------------------------------------------------------------------
    // Deterministic Synthetic Logit Provider for Fast, Repeatable Unit Tests
    // -------------------------------------------------------------------------
    private sealed class SyntheticMarkovLogitProvider : INextTokenLogitProvider
    {
        private readonly int _vocabSize;
        private readonly int _maxSeqLen;
        private readonly int _bosTokenId;
        private readonly float _dominantLogit;
        private readonly float _miscalibrationScale;
        private int _lastToken = -1;

        public SyntheticMarkovLogitProvider(
            int vocabSize = 256,
            int maxSeqLen = 512,
            int bosTokenId = 0,
            float dominantLogit = 6.0f,
            float miscalibrationScale = 1.0f)
        {
            _vocabSize = vocabSize;
            _maxSeqLen = maxSeqLen;
            _bosTokenId = bosTokenId;
            _dominantLogit = dominantLogit;
            _miscalibrationScale = miscalibrationScale;
        }

        public int VocabSize => _vocabSize;
        public int MaxSeqLen => _maxSeqLen;
        public int BosTokenId => _bosTokenId;

        public void Reset()
        {
            _lastToken = -1;
        }

        public void ForwardToken(int tokenId, int position, Span<float> logitsOut)
        {
            _lastToken = tokenId;
            logitsOut.Slice(0, _vocabSize).Clear();

            // Deterministic Markov transition: favors (tokenId + 1) % vocabSize strongly,
            // and (tokenId + 2) % vocabSize moderately.
            int next1 = (tokenId + 1) % _vocabSize;
            int next2 = (tokenId + 2) % _vocabSize;
            logitsOut[next1] = _dominantLogit * _miscalibrationScale;
            logitsOut[next2] = (_dominantLogit * 0.5f) * _miscalibrationScale;
        }
    }

    [Theory]
    [InlineData(16, 16)]
    [InlineData(256, 16)]
    [InlineData(32064, 20)]
    [InlineData(151936, 22)]
    [InlineData(248320, 24)]
    public void QuantizeLogitsToCdf_EnforcesStrictInvariantsAndDeterminism(int vocabSize, int precisionBits)
    {
        float[] logits = new float[vocabSize];
        var rng = new Random(42);
        for (int i = 0; i < vocabSize; i++)
        {
            logits[i] = (float)(rng.NextDouble() * 10.0 - 5.0);
        }
        // Inject sharp peaks and extreme tails
        logits[0] = 18.5f;
        logits[vocabSize - 1] = -40.0f;

        uint[] cdf1 = new uint[vocabSize + 1];
        uint[] cdf2 = new uint[vocabSize + 1];

        DeterministicCdfQuantizer.QuantizeLogitsToCdf(logits, cdf1, precisionBits);
        DeterministicCdfQuantizer.QuantizeLogitsToCdf(logits, cdf2, precisionBits);

        uint expectedTotal = 1u << precisionBits;
        Assert.Equal(0u, cdf1[0]);
        Assert.Equal(expectedTotal, cdf1[vocabSize]);

        for (int i = 0; i < vocabSize; i++)
        {
            Assert.Equal(cdf1[i], cdf2[i]);
            Assert.True(cdf1[i + 1] > cdf1[i], $"Non-monotonic CDF at symbol {i}: {cdf1[i]} -> {cdf1[i + 1]}");
            Assert.True(cdf1[i + 1] - cdf1[i] >= 1u, $"Zero frequency at symbol {i}");
        }
        Assert.Equal(cdf1[vocabSize], cdf2[vocabSize]);

        // Verify O(log V) symbol lookup at boundaries for sampled indices
        int[] probeIndices = [0, 1, vocabSize / 2, vocabSize - 1];
        foreach (int s in probeIndices)
        {
            Assert.Equal(s, DeterministicCdfQuantizer.LookupSymbol(cdf1, vocabSize, cdf1[s]));
            Assert.Equal(s, DeterministicCdfQuantizer.LookupSymbol(cdf1, vocabSize, cdf1[s + 1] - 1u));
        }
    }

    [Fact]
    public void QuantizeLogitsToCdf_HandlesNonFiniteAndExtremeLogitsSafely()
    {
        float[] logits = [float.NaN, float.PositiveInfinity, float.NegativeInfinity, 1e30f, -1e30f, 0.0f, -0.0f, 3.5f];
        uint[] cdf = new uint[logits.Length + 1];

        DeterministicCdfQuantizer.QuantizeLogitsToCdf(logits, cdf, precisionBits: 16);

        Assert.Equal(0u, cdf[0]);
        Assert.Equal(65536u, cdf[logits.Length]);
        for (int i = 0; i < logits.Length; i++)
        {
            Assert.True(cdf[i + 1] - cdf[i] >= 1u);
        }
    }

    [Fact]
    public void ComputeRecommendedPrecisionBits_ProvidesSafeHeadroomForLargeVocabs()
    {
        Assert.Equal(16, DeterministicCdfQuantizer.ComputeRecommendedPrecisionBits(256));
        Assert.Equal(23, DeterministicCdfQuantizer.ComputeRecommendedPrecisionBits(32_064));
        Assert.Equal(26, DeterministicCdfQuantizer.ComputeRecommendedPrecisionBits(151_936));
        Assert.Equal(26, DeterministicCdfQuantizer.ComputeRecommendedPrecisionBits(248_320));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            DeterministicCdfQuantizer.ComputeRecommendedPrecisionBits(248_320, minPrecisionBits: 16, maxPrecisionBits: 16));
    }

    [Fact]
    public void ExactAndQuantizedSurprisal_MatchAnalyticalMath()
    {
        // Logits [0, 0, 0, 0] => exact P = 0.25 => exact surprisal = 2.0 bits
        float[] uniformLogits = [0f, 0f, 0f, 0f];
        uint[] cdf = new uint[5];
        DeterministicCdfQuantizer.QuantizeLogitsToCdf(uniformLogits, cdf, precisionBits: 16);

        for (int i = 0; i < 4; i++)
        {
            double exact = DeterministicCdfQuantizer.ComputeExactSurprisalBits(uniformLogits, i);
            double quant = DeterministicCdfQuantizer.ComputeQuantizedSurprisalBits(cdf, i, 16);
            Assert.Equal(2.0, exact, precision: 9);
            Assert.Equal(2.0, quant, precision: 4);
        }
    }

    [Fact]
    public void TokenSurprisalScorer_PredictableSequenceHasMuchLowerBpbThanRandom()
    {
        const int vocab = 256;
        var provider = new SyntheticMarkovLogitProvider(vocabSize: vocab, maxSeqLen: 512, bosTokenId: 0, dominantLogit: 8.0f);
        var scorer = new TokenSurprisalScorer(new NeuralProbabilityProvider(provider, precisionBits: 16, OnlineAdaptationOptions.Disabled));

        // Predictable sequence follows the model's exact transition: 1, 2, 3, ..., 128
        int[] predictable = Enumerable.Range(1, 128).Select(i => i % vocab).ToArray();
        var predictableResult = scorer.ScoreTokens(predictable, utf8ByteCount: predictable.Length, useBosToken: true);

        // Random sequence ignores the transition
        var rng = new Random(12345);
        int[] random = Enumerable.Range(0, 128).Select(_ => rng.Next(vocab)).ToArray();
        var randomResult = scorer.ScoreTokens(random, utf8ByteCount: random.Length, useBosToken: true);

        Assert.True(predictableResult.QuantizedBitsPerByte < 1.5, $"Expected low bpb for predictable text, got {predictableResult.QuantizedBitsPerByte:F3}");
        Assert.True(randomResult.QuantizedBitsPerByte > 6.0, $"Expected high bpb for random text, got {randomResult.QuantizedBitsPerByte:F3}");
        Assert.True(predictableResult.QuantizedBitsPerByte * 4.0 < randomResult.QuantizedBitsPerByte);
        Assert.True(predictableResult.QuantizationOverheadBitsPerToken < 0.05);
    }

    [Fact]
    public void NeuralProbabilityProvider_EncodeDecodeStreamsProduceBitIdenticalCdfs_WithOnlineAdaptationAndWindowReset()
    {
        const int vocab = 128;
        const int maxSeq = 32; // Force multiple MaxSeqLen resets during the 80-token stream

        var encProvider = new NeuralProbabilityProvider(
            new SyntheticMarkovLogitProvider(vocab, maxSeq, bosTokenId: 0, dominantLogit: 5.0f),
            precisionBits: 16,
            adaptationOptions: OnlineAdaptationOptions.Default,
            autoResetOnMaxSeqLen: true);

        var decProvider = new NeuralProbabilityProvider(
            new SyntheticMarkovLogitProvider(vocab, maxSeq, bosTokenId: 0, dominantLogit: 5.0f),
            precisionBits: 16,
            adaptationOptions: OnlineAdaptationOptions.Default,
            autoResetOnMaxSeqLen: true);

        var rng = new Random(777);
        int[] tokens = new int[80];
        for (int i = 0; i < tokens.Length; i++)
        {
            // Mix of repeating motifs and random jumps to exercise unigram, bigram, and temperature adaptation
            tokens[i] = (i % 6) switch
            {
                0 => 10,
                1 => 20,
                2 => 30,
                _ => rng.Next(vocab)
            };
        }

        encProvider.Reset(useBosToken: true);
        decProvider.Reset(useBosToken: true);

        uint[] encCdf = new uint[vocab + 1];
        uint[] decCdf = new uint[vocab + 1];

        for (int t = 0; t < tokens.Length; t++)
        {
            encProvider.ComputeNextCdf(encCdf);
            decProvider.ComputeNextCdf(decCdf);

            Assert.True(encCdf.AsSpan().SequenceEqual(decCdf), $"CDF diverged between encoder and decoder at step {t}!");

            // Verify symbol lookup on decoder matches encoder's token
            uint midpoint = encCdf[tokens[t]] + ((encCdf[tokens[t] + 1] - encCdf[tokens[t]]) >> 1);
            int decoded = DeterministicCdfQuantizer.LookupSymbol(decCdf, vocab, midpoint);
            Assert.Equal(tokens[t], decoded);

            encProvider.Advance(tokens[t]);
            decProvider.Advance(decoded);
        }
    }

    [Fact]
    public void OnlineAdaptation_BeatsFrozenModelOnBurstyMiscalibratedStream()
    {
        const int vocab = 256;
        // Overconfident miscalibrated model (scale = 3.0) facing a bursty repeating motif not matching its prior
        int[] motif = [42, 99, 17, 203, 55, 88];
        int[] stream = new int[180];
        for (int i = 0; i < stream.Length; i++)
        {
            stream[i] = motif[i % motif.Length];
        }

        var frozenScorer = new TokenSurprisalScorer(
            new NeuralProbabilityProvider(
                new SyntheticMarkovLogitProvider(vocab, 512, 0, dominantLogit: 5.0f, miscalibrationScale: 3.0f),
                precisionBits: 16,
                adaptationOptions: OnlineAdaptationOptions.Disabled));

        var adaptedScorer = new TokenSurprisalScorer(
            new NeuralProbabilityProvider(
                new SyntheticMarkovLogitProvider(vocab, 512, 0, dominantLogit: 5.0f, miscalibrationScale: 3.0f),
                precisionBits: 16,
                adaptationOptions: OnlineAdaptationOptions.Default));

        var frozenRes = frozenScorer.ScoreTokens(stream, utf8ByteCount: stream.Length, useBosToken: true);
        var adaptedRes = adaptedScorer.ScoreTokens(stream, utf8ByteCount: stream.Length, useBosToken: true);

        _output.WriteLine($"Synthetic bursty stream: Frozen={frozenRes.QuantizedBitsPerByte:F3} bpb, Adapted={adaptedRes.QuantizedBitsPerByte:F3} bpb");
        Assert.True(
            adaptedRes.QuantizedBitsPerByte < frozenRes.QuantizedBitsPerByte * 0.65,
            $"Expected online adaptation to substantially beat frozen model: Frozen={frozenRes.QuantizedBitsPerByte:F3}, Adapted={adaptedRes.QuantizedBitsPerByte:F3}");
    }

    [Fact]
    public void TokenSurprisalScorer_HandlesEmptyAndSingleTokenSequences()
    {
        var scorer = new TokenSurprisalScorer(
            new NeuralProbabilityProvider(new SyntheticMarkovLogitProvider(64, 128, bosTokenId: -1), precisionBits: 16));

        var emptyRes = scorer.ScoreTokens(ReadOnlySpan<int>.Empty, utf8ByteCount: 0, useBosToken: false);
        Assert.Empty(emptyRes.TokenIds);
        Assert.Equal(0.0, emptyRes.TotalExactBits);
        Assert.Equal(0.0, emptyRes.ExactBitsPerByte);

        var singleRes = scorer.ScoreTokens([7], utf8ByteCount: 1, useBosToken: false);
        Assert.Single(singleRes.TokenIds);
        Assert.Equal(6.0, singleRes.TotalExactBits, precision: 9); // log2(64) = 6.0 bits uniform prior
    }

    [Fact]
    public void RealModel_Qwen35_4B_NeuralCompressionBenchmarkAndDeterminism()
    {
        // Locate local Qwen3.5-4B-Q4_K_M.gguf relative to repo root
        string? modelPath = FindLocalModelPath("Qwen3.5-4B-Q4_K_M.gguf");
        if (modelPath == null)
        {
            _output.WriteLine("SKIP: Local Qwen3.5-4B-Q4_K_M.gguf not found.");
            return;
        }

        using var session = new InferenceSession(modelPath, maxSeqLen: 1024, engine: InferenceEngineType.Auto);
        int vocabSize = session.VocabSize;
        int precisionBits = DeterministicCdfQuantizer.ComputeRecommendedPrecisionBits(vocabSize);
        _output.WriteLine($"Model: {Path.GetFileName(modelPath)} | Backend: {session.ActiveBackend} | Device: {session.ActiveDevice}");
        _output.WriteLine($"VocabSize: {vocabSize:N0} | PrecisionBits: {precisionBits} (TotalFreq={1u << precisionBits:N0}) | BosTokenId: {session.Tokenizer.BosTokenId}");

        // 1. Verify strict encode/decode CDF bit-determinism on real model logits
        string detSample = "public static class DeterministicCdfQuantizer { public const int MinPrecisionBits = 8; }";
        int[] detTokens = session.Tokenizer.Encode(detSample);
        var provider = new NeuralProbabilityProvider(session, precisionBits, OnlineAdaptationOptions.Default);

        uint[][] run1Cdfs = new uint[detTokens.Length][];
        uint[][] run2Cdfs = new uint[detTokens.Length][];

        for (int run = 0; run < 2; run++)
        {
            provider.Reset(useBosToken: true);
            uint[][] target = run == 0 ? run1Cdfs : run2Cdfs;
            for (int t = 0; t < detTokens.Length; t++)
            {
                target[t] = new uint[vocabSize + 1];
                provider.ComputeNextCdf(target[t]);
                if (t + 1 < detTokens.Length)
                    provider.Advance(detTokens[t]);
            }
        }

        int mismatches = 0;
        for (int t = 0; t < detTokens.Length; t++)
        {
            if (!run1Cdfs[t].AsSpan().SequenceEqual(run2Cdfs[t]))
                mismatches++;
        }
        _output.WriteLine($"Real-model determinism check ({detTokens.Length} tokens on {session.ActiveBackend}): {mismatches} CDF mismatches.");
        Assert.Equal(0, mismatches);

        // 2. Benchmark real C# code, JSON, and Markdown prose (Frozen vs Temp-only vs Cache-only vs Combined)
        string csharpSample = """
            namespace Glacier.Inference.Compression;
            using System;
            public sealed class RangeCoderState
            {
                public ulong Low;
                public uint Range = uint.MaxValue;
                public void Normalize(Span<byte> output, ref int pos)
                {
                    while (Range < (1u << 24))
                    {
                        output[pos++] = (byte)(Low >> 56);
                        Low <<= 8;
                        Range <<= 8;
                    }
                }
            }
            """;

        string jsonSample = """
            {
              "engine": "Glacier.Inference",
              "version": "1.12.0",
              "compression": {
                "codec": "NeuralRangeCoder",
                "precisionBits": 22,
                "onlineAdaptation": { "temperature": true, "cacheMixing": true, "cacheDecay": 0.985 },
                "metrics": [
                  { "corpus": "csharp", "bpb": 0.42, "ratio": 19.04, "deterministic": true },
                  { "corpus": "json", "bpb": 0.38, "ratio": 21.05, "deterministic": true },
                  { "corpus": "markdown", "bpb": 0.65, "ratio": 12.30, "deterministic": true }
                ]
              }
            }
            """;

        string proseSample = """
            Prediction is mathematically equivalent to lossless compression: given any causal next-token probability
            distribution P(x_t | x_<t), an arithmetic or range coder encodes each symbol in approximately -log2 P(x_t | x_<t)
            bits. By pairing a frozen quantized neural language model with a deterministic fixed-point CDF quantizer and
            lightweight online cache adaptation, Glacier achieves dramatically lower bits-per-byte than classical LZ77 codecs.
            """;

        var samples = new (string Name, string Text)[]
        {
            ("C# Code", csharpSample),
            ("JSON", jsonSample),
            ("Prose", proseSample)
        };

        var configs = new (string Name, OnlineAdaptationOptions Opts)[]
        {
            ("Frozen", OnlineAdaptationOptions.Disabled),
            ("TempOnly", new OnlineAdaptationOptions { EnableTemperatureCalibration = true, EnableCacheMixing = false }),
            ("CacheOnly", new OnlineAdaptationOptions { EnableTemperatureCalibration = false, EnableCacheMixing = true }),
            ("Combined", OnlineAdaptationOptions.Default)
        };

        foreach (var (sampleName, text) in samples)
        {
            int bytes = Encoding.UTF8.GetByteCount(text);
            int[] toks = session.Tokenizer.Encode(text);
            _output.WriteLine($"--- Sample: {sampleName} ({bytes} bytes, {toks.Length} tokens) ---");
            foreach (var (cfgName, opts) in configs)
            {
                var scorer = new TokenSurprisalScorer(session, precisionBits, opts);
                var res = scorer.ScoreTokens(toks, bytes, useBosToken: true);
                _output.WriteLine(
                    $"  [{cfgName,-9}] Exact={res.ExactBitsPerByte:F3} bpb | Quant={res.QuantizedBitsPerByte:F3} bpb | " +
                    $"Ratio={res.CompressionRatio:F2}x | Overhead={res.QuantizationOverheadBitsPerToken:F4} b/tok | " +
                    $"Speed={res.TokensPerSecond:F1} tok/s ({res.Elapsed.TotalMilliseconds:F0} ms)");
                Assert.True(res.QuantizedBitsPerByte < 3.5, $"Expected strong neural compression on {sampleName}, got {res.QuantizedBitsPerByte:F3} bpb");
            }
        }
    }

    private static string? FindLocalModelPath(string fileName)
    {
        string dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8; i++)
        {
            string candidate1 = Path.Combine(dir, "models", fileName);
            if (File.Exists(candidate1)) return candidate1;
            string candidate2 = Path.Combine(dir, "Glacier.Inference", "models", fileName);
            if (File.Exists(candidate2)) return candidate2;
            string? parent = Directory.GetParent(dir)?.FullName;
            if (parent == null) break;
            dir = parent;
        }
        return null;
    }
}
