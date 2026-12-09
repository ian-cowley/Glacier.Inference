namespace Glacier.Inference.Compression;

using System;
using Glacier.Inference.Engine;

/// <summary>
/// Stateful, strictly deterministic neural next-token probability &amp; quantized CDF stream provider.
/// Designed to plug directly into <c>Glacier.Codec</c>'s Fixed-Point Range Coder for lossless neural compression:
/// running the exact same sequence of <see cref="Reset"/>, <see cref="ComputeNextCdf"/>, and <see cref="Advance"/>
/// calls on encoder and decoder guarantees bit-identical quantized CDFs at every token position.
/// </summary>
public sealed class NeuralProbabilityProvider
{
    private readonly INextTokenLogitProvider _logitProvider;
    private readonly OnlineLogitAdapter _adapter;
    private readonly float[] _logitsBuffer;
    private readonly double[] _probBuffer;
    private readonly int _precisionBits;
    private readonly double _baseTemperature;
    private readonly bool _autoResetOnMaxSeqLen;

    private int _position;
    private bool _hasModelLogits;
    private bool _probsComputedForCurrentStep;

    /// <summary>
    /// Creates a new deterministic neural probability provider wrapping an <see cref="INextTokenLogitProvider"/>.
    /// </summary>
    public NeuralProbabilityProvider(
        INextTokenLogitProvider logitProvider,
        int? precisionBits = null,
        OnlineAdaptationOptions? adaptationOptions = null,
        bool autoResetOnMaxSeqLen = true)
    {
        _logitProvider = logitProvider ?? throw new ArgumentNullException(nameof(logitProvider));
        if (_logitProvider.VocabSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(logitProvider), "VocabSize must be positive.");

        _precisionBits = precisionBits ?? DeterministicCdfQuantizer.ComputeRecommendedPrecisionBits(_logitProvider.VocabSize);
        if (_precisionBits < DeterministicCdfQuantizer.MinPrecisionBits || _precisionBits > DeterministicCdfQuantizer.MaxPrecisionBits)
            throw new ArgumentOutOfRangeException(nameof(precisionBits), _precisionBits, $"Must be in [{DeterministicCdfQuantizer.MinPrecisionBits}, {DeterministicCdfQuantizer.MaxPrecisionBits}].");
        if ((1UL << _precisionBits) < (ulong)_logitProvider.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(precisionBits), _precisionBits, $"Total mass 2^{_precisionBits} is smaller than VocabSize ({_logitProvider.VocabSize}).");

        var opts = adaptationOptions ?? OnlineAdaptationOptions.Disabled;
        _baseTemperature = opts.InitialTemperature;
        _adapter = new OnlineLogitAdapter(_logitProvider.VocabSize, opts);
        _autoResetOnMaxSeqLen = autoResetOnMaxSeqLen;

        _logitsBuffer = new float[_logitProvider.VocabSize];
        _probBuffer = new double[_logitProvider.VocabSize];
    }

    /// <summary>
    /// Convenience constructor wrapping an <see cref="ISpeculativeTarget"/> (such as <see cref="InferenceSession"/>).
    /// </summary>
    public NeuralProbabilityProvider(
        ISpeculativeTarget target,
        int? precisionBits = null,
        OnlineAdaptationOptions? adaptationOptions = null,
        bool autoResetOnMaxSeqLen = true)
        : this(new InferenceSessionLogitProvider(target), precisionBits, adaptationOptions, autoResetOnMaxSeqLen)
    {
    }

    public int VocabSize => _logitProvider.VocabSize;
    public int MaxSeqLen => _logitProvider.MaxSeqLen;
    public int BosTokenId => _logitProvider.BosTokenId;
    public int PrecisionBits => _precisionBits;
    public uint TotalFrequency => 1u << _precisionBits;
    public int Position => _position;
    public bool HasModelLogits => _hasModelLogits;
    public OnlineLogitAdapter Adapter => _adapter;

    /// <summary>
    /// Resets KV cache, recurrent state, and online adaptation state to start a fresh encode/decode stream.
    /// When <paramref name="useBosToken"/> is true and a valid BOS token ID is available, feeds the BOS token
    /// at position 0 so token 0 receives a real neural prior distribution.
    /// </summary>
    public void Reset(bool useBosToken = true, int? overrideBosTokenId = null)
    {
        _logitProvider.Reset();
        _adapter.Reset();
        _position = 0;
        _hasModelLogits = false;
        _probsComputedForCurrentStep = false;

        if (useBosToken)
        {
            int bos = overrideBosTokenId ?? _logitProvider.BosTokenId;
            if (bos >= 0 && bos < VocabSize && MaxSeqLen > 0)
            {
                _logitProvider.ForwardToken(bos, 0, _logitsBuffer);
                _position = 1;
                _hasModelLogits = true;
            }
        }
    }

    /// <summary>
    /// Computes the current step's strictly deterministic probability distribution into <paramref name="probabilitiesOut"/>.
    /// </summary>
    public void ComputeNextProbabilities(Span<double> probabilitiesOut)
    {
        if (probabilitiesOut.Length < VocabSize)
            throw new ArgumentException($"Destination length ({probabilitiesOut.Length}) is smaller than VocabSize ({VocabSize}).", nameof(probabilitiesOut));

        EnsureCurrentProbabilities();
        _probBuffer.AsSpan(0, VocabSize).CopyTo(probabilitiesOut);
    }

    /// <summary>
    /// Computes the current step's strictly deterministic fixed-point quantized CDF into <paramref name="cdfDestination"/>
    /// (length &gt;= <c>VocabSize + 1</c>), ready to pass directly into a fixed-point Range Coder.
    /// </summary>
    public void ComputeNextCdf(Span<uint> cdfDestination)
    {
        if (!_hasModelLogits)
        {
            DeterministicCdfQuantizer.BuildUniformCdf(VocabSize, cdfDestination, _precisionBits);
            return;
        }

        EnsureCurrentProbabilities();
        DeterministicCdfQuantizer.QuantizeProbabilitiesToCdf(_probBuffer, cdfDestination, _precisionBits);
    }

    /// <summary>
    /// Computes the exact Shannon surprisal in bits (<c>-log2 P(tokenId)</c>) of <paramref name="tokenId"/>
    /// under the current step's (optionally adapted) distribution, BEFORE calling <see cref="Advance"/>.
    /// </summary>
    public double ComputeExactSurprisalBits(int tokenId)
    {
        if ((uint)tokenId >= (uint)VocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId), tokenId, $"Must be in [0, {VocabSize - 1}].");

        if (!_hasModelLogits)
            return Math.Log2(VocabSize);

        EnsureCurrentProbabilities();
        double p = _probBuffer[tokenId];
        if (p <= 0.0 || !double.IsFinite(p))
            return DeterministicCdfQuantizer.ComputeExactSurprisalBits(_logitsBuffer, tokenId, _adapter.IsEnabled ? _adapter.CurrentTemperature : _baseTemperature);

        return Math.Max(0.0, -Math.Log2(p));
    }

    /// <summary>
    /// Advances the causal state by feeding <paramref name="observedTokenId"/> (the just-encoded or just-decoded token)
    /// into the online adapter and the underlying neural model.
    /// </summary>
    public void Advance(int observedTokenId)
    {
        if ((uint)observedTokenId >= (uint)VocabSize)
            throw new ArgumentOutOfRangeException(nameof(observedTokenId), observedTokenId, $"Must be in [0, {VocabSize - 1}].");

        if (_adapter.IsEnabled)
        {
            if (_hasModelLogits)
            {
                EnsureCurrentProbabilities();
                _adapter.ObserveToken(observedTokenId, _logitsBuffer);
            }
            else
            {
                _adapter.ObserveToken(observedTokenId, ReadOnlySpan<float>.Empty);
            }
        }

        if (_position >= MaxSeqLen)
        {
            if (!_autoResetOnMaxSeqLen)
                throw new InvalidOperationException($"Sequence position {_position} reached MaxSeqLen ({MaxSeqLen}).");

            _logitProvider.Reset();
            _position = 0;
        }

        _logitProvider.ForwardToken(observedTokenId, _position, _logitsBuffer);
        _position++;
        _hasModelLogits = true;
        _probsComputedForCurrentStep = false;
    }

    /// <summary>
    /// Provides read-only access to the raw model logits from the most recent <see cref="Advance"/> or BOS step.
    /// </summary>
    public ReadOnlySpan<float> CurrentRawLogits => _hasModelLogits ? _logitsBuffer.AsSpan(0, VocabSize) : ReadOnlySpan<float>.Empty;

    private void EnsureCurrentProbabilities()
    {
        if (_probsComputedForCurrentStep)
            return;

        if (!_hasModelLogits)
        {
            double uniform = 1.0 / VocabSize;
            _probBuffer.AsSpan(0, VocabSize).Fill(uniform);
        }
        else if (_adapter.IsEnabled)
        {
            _adapter.ComputeAdaptedProbabilities(_logitsBuffer, _probBuffer);
        }
        else
        {
            DeterministicCdfQuantizer.ComputeSoftmaxProbabilities(_logitsBuffer, _probBuffer, _baseTemperature);
        }

        _probsComputedForCurrentStep = true;
    }
}
