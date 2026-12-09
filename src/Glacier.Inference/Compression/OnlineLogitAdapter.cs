namespace Glacier.Inference.Compression;

using System;
using System.Collections.Generic;

/// <summary>
/// Configuration for strictly causal, zero-extra-forward-pass online adaptation of neural next-token distributions.
/// All updates depend exclusively on previously observed tokens (<c>tokens[0..t-1]</c>) in fixed deterministic order,
/// ensuring bit-identical encode and decode distributions.
/// </summary>
public sealed class OnlineAdaptationOptions
{
    /// <summary>Enables online inverse-temperature calibration via causal cross-entropy gradient steps.</summary>
    public bool EnableTemperatureCalibration { get; set; } = true;

    /// <summary>Enables online probability-space mixing with recency-decayed local unigram &amp; bigram caches (Grave et al. style).</summary>
    public bool EnableCacheMixing { get; set; } = true;

    /// <summary>Initial softmax temperature before online calibration.</summary>
    public double InitialTemperature { get; set; } = 1.0;

    /// <summary>Minimum allowed calibrated temperature.</summary>
    public double MinTemperature { get; set; } = 0.55;

    /// <summary>Maximum allowed calibrated temperature.</summary>
    public double MaxTemperature { get; set; } = 2.0;

    /// <summary>Online SGD learning rate for inverse-temperature beta = 1 / T.</summary>
    public double TemperatureLearningRate { get; set; } = 0.008;

    /// <summary>Exponential recency decay applied to local cache counts after each observed token.</summary>
    public double CacheDecay { get; set; } = 0.985;

    /// <summary>Initial mixture weight for the recency-decayed local unigram cache.</summary>
    public double InitialUnigramWeight { get; set; } = 0.02;

    /// <summary>Initial mixture weight for the local bigram context cache.</summary>
    public double InitialBigramWeight { get; set; } = 0.03;

    /// <summary>Maximum combined mixture weight allowed for local cache experts (bounds worst-case regret).</summary>
    public double MaxTotalCacheWeight { get; set; } = 0.35;

    /// <summary>Exponentiated-gradient (Hedge) learning rate for adapting (neural, unigram, bigram) expert weights.</summary>
    public double ExpertLearningRate { get; set; } = 0.15;

    /// <summary>Maximum number of distinct tokens tracked in the local unigram cache.</summary>
    public int MaxTrackedTokens { get; set; } = 4096;

    /// <summary>Returns an options instance with all online adaptation disabled (pure frozen model).</summary>
    public static OnlineAdaptationOptions Disabled => new()
    {
        EnableTemperatureCalibration = false,
        EnableCacheMixing = false
    };

    /// <summary>Returns the default causal online adaptation configuration.</summary>
    public static OnlineAdaptationOptions Default => new();

    internal OnlineAdaptationOptions Clone() => new()
    {
        EnableTemperatureCalibration = EnableTemperatureCalibration,
        EnableCacheMixing = EnableCacheMixing,
        InitialTemperature = InitialTemperature,
        MinTemperature = MinTemperature,
        MaxTemperature = MaxTemperature,
        TemperatureLearningRate = TemperatureLearningRate,
        CacheDecay = CacheDecay,
        InitialUnigramWeight = InitialUnigramWeight,
        InitialBigramWeight = InitialBigramWeight,
        MaxTotalCacheWeight = MaxTotalCacheWeight,
        ExpertLearningRate = ExpertLearningRate,
        MaxTrackedTokens = MaxTrackedTokens
    };
}

/// <summary>
/// Strictly causal, bit-deterministic online adapter for neural next-token probability distributions.
/// Combines:
/// 1) Online inverse-temperature calibration (<c>beta = 1/T</c>) via exact cross-entropy gradient <c>E_p[z] - z[y_t]</c>.
/// 2) Recency-decayed local unigram and bigram cache mixing with online Hedge/Bayes expert weight adaptation.
/// Uses deterministic insertion-order iteration so floating-point accumulation is 100% identical across encode and decode.
/// </summary>
public sealed class OnlineLogitAdapter
{
    private readonly int _vocabSize;
    private readonly OnlineAdaptationOptions _options;

    // Temperature state (beta = 1 / T)
    private double _beta;
    private double _minBeta;
    private double _maxBeta;
    private double _lastExpectedLogit;

    // Expert mixture weights: wNeural + wUni + wBi == 1.0
    private double _wNeural;
    private double _wUni;
    private double _wBi;

    // Recency-decayed unigram cache with O(1) lazy global scale and deterministic insertion order
    private readonly List<int> _seenTokens = new(256);
    private readonly Dictionary<int, int> _tokenToIndex = new(256);
    private readonly List<double> _unigramWeights = new(256);
    private double _unigramTotalWeight;
    private double _unigramScale = 1.0;

    // Local bigram cache: prevToken -> deterministic list of (nextToken, weight)
    private readonly Dictionary<int, BigramBucket> _bigrams = new(256);
    private int _prevToken = -1;

    // Cached per-step diagnostics for causal expert update
    private double _lastNeuralProb;
    private double _lastUniProb;
    private double _lastBiProb;
    private bool _hasLastNeuralStep;

    private sealed class BigramBucket
    {
        public readonly List<int> NextTokens = new(4);
        public readonly Dictionary<int, int> NextToIndex = new(4);
        public readonly List<double> Weights = new(4);
        public double TotalWeight;
    }

    public OnlineLogitAdapter(int vocabSize, OnlineAdaptationOptions? options = null)
    {
        if (vocabSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(vocabSize), vocabSize, "Vocabulary size must be positive.");

        _vocabSize = vocabSize;
        _options = (options ?? OnlineAdaptationOptions.Default).Clone();
        ValidateOptions(_options);
        Reset();
    }

    public bool IsEnabled => _options.EnableTemperatureCalibration || _options.EnableCacheMixing;
    public double CurrentTemperature => 1.0 / _beta;
    public double NeuralWeight => _wNeural;
    public double UnigramWeight => _wUni;
    public double BigramWeight => _wBi;
    public int TrackedUnigramCount => _seenTokens.Count;
    public double LastNeuralProbability => _lastNeuralProb;
    public double LastUnigramProbability => _lastUniProb;
    public double LastBigramProbability => _lastBiProb;

    public void Reset()
    {
        _minBeta = 1.0 / _options.MaxTemperature;
        _maxBeta = 1.0 / _options.MinTemperature;
        _beta = Math.Clamp(1.0 / _options.InitialTemperature, _minBeta, _maxBeta);
        _lastExpectedLogit = 0.0;

        if (_options.EnableCacheMixing)
        {
            double u = Math.Clamp(_options.InitialUnigramWeight, 0.0, _options.MaxTotalCacheWeight);
            double b = Math.Clamp(_options.InitialBigramWeight, 0.0, _options.MaxTotalCacheWeight - u);
            _wUni = u;
            _wBi = b;
            _wNeural = 1.0 - u - b;
        }
        else
        {
            _wNeural = 1.0;
            _wUni = 0.0;
            _wBi = 0.0;
        }

        _seenTokens.Clear();
        _tokenToIndex.Clear();
        _unigramWeights.Clear();
        _unigramTotalWeight = 0.0;
        _unigramScale = 1.0;

        _bigrams.Clear();
        _prevToken = -1;

        _lastNeuralProb = 0.0;
        _lastUniProb = 0.0;
        _lastBiProb = 0.0;
        _hasLastNeuralStep = false;
    }

    /// <summary>
    /// Computes the strictly causal adapted next-token probability distribution into <paramref name="probabilitiesOut"/>
    /// using only the current model logits and history <c>tokens[0..t-1]</c>.
    /// </summary>
    public void ComputeAdaptedProbabilities(ReadOnlySpan<float> rawLogits, Span<double> probabilitiesOut)
    {
        if (rawLogits.Length != _vocabSize)
            throw new ArgumentException($"Logits length ({rawLogits.Length}) does not match vocabSize ({_vocabSize}).", nameof(rawLogits));
        if (probabilitiesOut.Length < _vocabSize)
            throw new ArgumentException($"Probability buffer length ({probabilitiesOut.Length}) is smaller than vocabSize ({_vocabSize}).", nameof(probabilitiesOut));

        double temp = _options.EnableTemperatureCalibration ? (1.0 / _beta) : _options.InitialTemperature;
        _lastExpectedLogit = DeterministicCdfQuantizer.ComputeSoftmaxProbabilities(rawLogits, probabilitiesOut, temp);
        _hasLastNeuralStep = true;

        if (!_options.EnableCacheMixing)
            return;

        bool hasUni = _unigramTotalWeight > 0.0 && _wUni > 0.0;
        BigramBucket? biBucket = null;
        bool hasBi = _prevToken >= 0 && _wBi > 0.0 && _bigrams.TryGetValue(_prevToken, out biBucket) && biBucket.TotalWeight > 0.0;

        if (!hasUni && !hasBi)
            return;

        double effUni = hasUni ? _wUni : 0.0;
        double effBi = hasBi ? _wBi : 0.0;
        double effNeural = 1.0 - effUni - effBi;

        for (int i = 0; i < _vocabSize; i++)
        {
            probabilitiesOut[i] *= effNeural;
        }

        if (hasUni)
        {
            double invUniTotal = effUni / _unigramTotalWeight;
            int count = _seenTokens.Count;
            for (int i = 0; i < count; i++)
            {
                int tok = _seenTokens[i];
                probabilitiesOut[tok] += _unigramWeights[i] * invUniTotal;
            }
        }

        if (hasBi && biBucket != null)
        {
            double invBiTotal = effBi / biBucket.TotalWeight;
            int count = biBucket.NextTokens.Count;
            for (int i = 0; i < count; i++)
            {
                int tok = biBucket.NextTokens[i];
                probabilitiesOut[tok] += biBucket.Weights[i] * invBiTotal;
            }
        }
    }

    /// <summary>
    /// Updates causal adapter state AFTER observing <paramref name="observedTokenId"/>.
    /// Must be called with the exact same <paramref name="observedTokenId"/> on both encoder and decoder.
    /// </summary>
    public void ObserveToken(int observedTokenId, ReadOnlySpan<float> rawLogits, ReadOnlySpan<double> neuralProbabilities = default)
    {
        if ((uint)observedTokenId >= (uint)_vocabSize)
            throw new ArgumentOutOfRangeException(nameof(observedTokenId), observedTokenId, $"Must be in [0, {_vocabSize - 1}].");

        // 1. Update expert mixture weights BEFORE inserting observedTokenId into cache (strictly causal)
        if (_options.EnableCacheMixing && _hasLastNeuralStep)
        {
            double pNeural;
            if (neuralProbabilities.Length >= _vocabSize)
            {
                pNeural = neuralProbabilities[observedTokenId];
            }
            else if (rawLogits.Length == _vocabSize)
            {
                double temp = _options.EnableTemperatureCalibration ? (1.0 / _beta) : _options.InitialTemperature;
                double bits = DeterministicCdfQuantizer.ComputeExactSurprisalBits(rawLogits, observedTokenId, temp);
                pNeural = Math.Pow(2.0, -bits);
            }
            else
            {
                pNeural = 1.0 / _vocabSize;
            }

            double pUni = GetUnigramProbability(observedTokenId);
            double pBi = GetBigramProbability(_prevToken, observedTokenId);
            _lastNeuralProb = pNeural;
            _lastUniProb = pUni;
            _lastBiProb = pBi;

            UpdateExpertWeights(pNeural, pUni, pBi);
        }

        // 2. Online inverse-temperature calibration via causal cross-entropy gradient: dL/dbeta = E_p[z] - z[y]
        if (_options.EnableTemperatureCalibration && _hasLastNeuralStep && rawLogits.Length == _vocabSize)
        {
            double targetLogit = DeterministicCdfQuantizer.SanitizeLogit(rawLogits[observedTokenId]);
            double grad = Math.Clamp(_lastExpectedLogit - targetLogit, -10.0, 10.0);
            _beta = Math.Clamp(_beta - _options.TemperatureLearningRate * grad, _minBeta, _maxBeta);
        }

        // 3. Update local unigram & bigram caches
        if (_options.EnableCacheMixing)
        {
            RecordUnigram(observedTokenId);
            if (_prevToken >= 0)
            {
                RecordBigram(_prevToken, observedTokenId);
            }
        }

        _prevToken = observedTokenId;
        _hasLastNeuralStep = false;
    }

    private double GetUnigramProbability(int tokenId)
    {
        if (_unigramTotalWeight <= 0.0)
            return 1.0 / _vocabSize;
        if (_tokenToIndex.TryGetValue(tokenId, out int idx))
            return _unigramWeights[idx] / _unigramTotalWeight;
        return 0.0;
    }

    private double GetBigramProbability(int prevToken, int tokenId)
    {
        if (prevToken < 0 || !_bigrams.TryGetValue(prevToken, out var bucket) || bucket.TotalWeight <= 0.0)
            return 1.0 / _vocabSize;
        if (bucket.NextToIndex.TryGetValue(tokenId, out int idx))
            return bucket.Weights[idx] / bucket.TotalWeight;
        return 0.0;
    }

    private void UpdateExpertWeights(double pNeural, double pUni, double pBi)
    {
        const double eps = 1e-12;
        double lr = _options.ExpertLearningRate;

        // Hedge / exponentiated gradient on log-loss: w_k <- w_k * p_k^lr
        double lnNeural = Math.Log(Math.Max(pNeural, eps));
        double lnUni = Math.Log(Math.Max(pUni, eps));
        double lnBi = Math.Log(Math.Max(pBi, eps));
        double maxLn = Math.Max(lnNeural, Math.Max(lnUni, lnBi));

        double wN = Math.Max(_wNeural, 1e-3) * Math.Exp(lr * (lnNeural - maxLn));
        double wU = (_unigramTotalWeight > 0.0) ? Math.Max(_wUni, 1e-3) * Math.Exp(lr * (lnUni - maxLn)) : _wUni;
        double wB = (_prevToken >= 0 && _bigrams.ContainsKey(_prevToken)) ? Math.Max(_wBi, 1e-3) * Math.Exp(lr * (lnBi - maxLn)) : _wBi;

        double sum = wN + wU + wB;
        if (sum <= 0.0 || !double.IsFinite(sum))
            return;

        wN /= sum;
        wU /= sum;
        wB /= sum;

        // Enforce maximum total cache weight cap to bound worst-case regret on cache misses
        double cacheSum = wU + wB;
        if (cacheSum > _options.MaxTotalCacheWeight && cacheSum > 0.0)
        {
            double scale = _options.MaxTotalCacheWeight / cacheSum;
            wU *= scale;
            wB *= scale;
            wN = 1.0 - wU - wB;
        }

        _wNeural = wN;
        _wUni = wU;
        _wBi = wB;
    }

    private void RecordUnigram(int tokenId)
    {
        // Decay existing counts lazily in O(1)
        _unigramScale *= _options.CacheDecay;
        if (_unigramScale < 1e-100)
        {
            // Deterministic renormalization in insertion order
            double newTotal = 0.0;
            for (int i = 0; i < _unigramWeights.Count; i++)
            {
                double v = _unigramWeights[i] * _unigramScale;
                _unigramWeights[i] = v;
                newTotal += v;
            }
            _unigramTotalWeight = newTotal;
            _unigramScale = 1.0;
        }

        double addWeight = 1.0 / _unigramScale;
        if (_tokenToIndex.TryGetValue(tokenId, out int idx))
        {
            _unigramWeights[idx] += addWeight;
            _unigramTotalWeight += addWeight;
        }
        else if (_seenTokens.Count < _options.MaxTrackedTokens)
        {
            int newIdx = _seenTokens.Count;
            _seenTokens.Add(tokenId);
            _tokenToIndex[tokenId] = newIdx;
            _unigramWeights.Add(addWeight);
            _unigramTotalWeight += addWeight;
        }
    }

    private void RecordBigram(int prevToken, int nextToken)
    {
        if (!_bigrams.TryGetValue(prevToken, out var bucket))
        {
            if (_bigrams.Count >= _options.MaxTrackedTokens)
                return;
            bucket = new BigramBucket();
            _bigrams[prevToken] = bucket;
        }

        if (bucket.NextToIndex.TryGetValue(nextToken, out int idx))
        {
            bucket.Weights[idx] += 1.0;
            bucket.TotalWeight += 1.0;
        }
        else if (bucket.NextTokens.Count < 64)
        {
            int newIdx = bucket.NextTokens.Count;
            bucket.NextTokens.Add(nextToken);
            bucket.NextToIndex[nextToken] = newIdx;
            bucket.Weights.Add(1.0);
            bucket.TotalWeight += 1.0;
        }
    }

    private static void ValidateOptions(OnlineAdaptationOptions opts)
    {
        if (!double.IsFinite(opts.InitialTemperature) || opts.InitialTemperature <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(opts.InitialTemperature));
        if (!double.IsFinite(opts.MinTemperature) || opts.MinTemperature <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(opts.MinTemperature));
        if (!double.IsFinite(opts.MaxTemperature) || opts.MaxTemperature < opts.MinTemperature)
            throw new ArgumentOutOfRangeException(nameof(opts.MaxTemperature));
        if (!double.IsFinite(opts.CacheDecay) || opts.CacheDecay <= 0.0 || opts.CacheDecay > 1.0)
            throw new ArgumentOutOfRangeException(nameof(opts.CacheDecay));
        if (!double.IsFinite(opts.MaxTotalCacheWeight) || opts.MaxTotalCacheWeight < 0.0 || opts.MaxTotalCacheWeight >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(opts.MaxTotalCacheWeight));
        if (opts.MaxTrackedTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(opts.MaxTrackedTokens));
    }
}
