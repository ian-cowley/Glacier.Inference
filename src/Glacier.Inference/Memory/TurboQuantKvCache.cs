namespace Glacier.Inference.Memory;

using System;
using Glacier.Inference.Quant;

/// <summary>
/// TurboQuant KV cache (RFC #5): keys and values are stored as block-64 Hadamard-rotated 3-bit / 4-bit codes.
/// Attention scores are computed directly in the rotated domain (<c>&lt;q,k&gt; = &lt;Hq,Hk&gt;</c>) and the weighted
/// value sum is accumulated in the rotated domain and inverse-rotated once per query.
/// Rotation is controlled by the conditional policy in <see cref="TurboQuantKernels.ShouldRotate"/>.
/// </summary>
public sealed class TurboQuantKvCache
{
    private readonly int _layers;
    private readonly int _kvHeads;
    private readonly int _headDim;
    private readonly int _maxSeqLen;
    private readonly int _keyBits;
    private readonly int _valueBits;
    private readonly bool _rotate;
    private readonly int _blocksPerVec;
    private readonly int _keyBytesPerVec;
    private readonly int _valueBytesPerVec;

    private readonly byte[] _keyPacked;
    private readonly float[] _keyScales;
    private readonly byte[] _valuePacked;
    private readonly float[] _valueScales;
    private readonly int[] _lengths;

    public TurboQuantKvCache(
        int layers,
        int kvHeads,
        int headDim,
        int maxSeqLen,
        int keyBits = 4,
        int valueBits = 4,
        KvQuantFormat format = KvQuantFormat.Int4B32)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);
        if (headDim <= 0 || headDim % TurboQuantKernels.BlockSize != 0)
            throw new ArgumentException($"headDim ({headDim}) must be a positive multiple of {TurboQuantKernels.BlockSize}.", nameof(headDim));

        _layers = layers;
        _kvHeads = kvHeads;
        _headDim = headDim;
        _maxSeqLen = maxSeqLen;
        _keyBits = keyBits;
        _valueBits = valueBits;
        _rotate = TurboQuantKernels.ShouldRotate(format);
        _blocksPerVec = headDim / TurboQuantKernels.BlockSize;
        _keyBytesPerVec = TurboQuantKernels.PackedBytes(headDim, keyBits);
        _valueBytesPerVec = TurboQuantKernels.PackedBytes(headDim, valueBits);

        long slots = checked((long)layers * kvHeads * maxSeqLen);
        long keyBytes = checked(slots * _keyBytesPerVec);
        long valueBytes = checked(slots * _valueBytesPerVec);
        long scaleCount = checked(slots * _blocksPerVec);
        if (keyBytes > Array.MaxLength || valueBytes > Array.MaxLength || scaleCount > Array.MaxLength)
            throw new ArgumentOutOfRangeException(nameof(maxSeqLen), "KV cache dimensions exceed the maximum managed array length.");

        _keyPacked = new byte[keyBytes];
        _valuePacked = new byte[valueBytes];
        _keyScales = new float[scaleCount];
        _valueScales = new float[scaleCount];
        _lengths = new int[checked(layers * kvHeads)];
    }

    public int HeadDim => _headDim;
    public int MaxSeqLen => _maxSeqLen;
    public bool RotationEnabled => _rotate;

    /// <summary>Total storage in bytes (codes + scales).</summary>
    public long BytesUsed => (long)_keyPacked.Length + _valuePacked.Length + ((long)_keyScales.Length + _valueScales.Length) * sizeof(float);

    /// <summary>Compression ratio versus an FP16 cache of the same shape.</summary>
    public double CompressionRatioVsFp16
    {
        get
        {
            long fp16 = 2L * _layers * _kvHeads * _maxSeqLen * _headDim * 2L;
            return (double)fp16 / BytesUsed;
        }
    }

    /// <summary>Number of cached positions for a layer/head.</summary>
    public int Length(int layer, int head) => _lengths[HeadIndex(layer, head)];

    /// <summary>Clears every layer/head length (storage is overwritten lazily).</summary>
    public void Reset() => Array.Clear(_lengths);

    /// <summary>Quantizes and stores key/value vectors at <paramref name="position"/>.</summary>
    public void Append(int layer, int head, int position, ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        int h = HeadIndex(layer, head);
        if ((uint)position >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(position), position, $"Position must be in [0, {_maxSeqLen}).");
        if (key.Length != _headDim || value.Length != _headDim)
            throw new ArgumentException($"Key/value length must equal headDim ({_headDim}).");

        long slot = (long)h * _maxSeqLen + position;
        TurboQuantKernels.Quantize(
            key,
            _keyPacked.AsSpan(checked((int)(slot * _keyBytesPerVec)), _keyBytesPerVec),
            _keyScales.AsSpan(checked((int)(slot * _blocksPerVec)), _blocksPerVec),
            _keyBits,
            _rotate);
        TurboQuantKernels.Quantize(
            value,
            _valuePacked.AsSpan(checked((int)(slot * _valueBytesPerVec)), _valueBytesPerVec),
            _valueScales.AsSpan(checked((int)(slot * _blocksPerVec)), _blocksPerVec),
            _valueBits,
            _rotate);

        if (position >= _lengths[h]) _lengths[h] = position + 1;
    }

    /// <summary>
    /// Computes <c>scores[t] = scale * &lt;query, key_t&gt;</c> for the first <paramref name="length"/> cached positions.
    /// </summary>
    public void AttentionScores(int layer, int head, ReadOnlySpan<float> query, int length, Span<float> scores, float scale = 1f)
    {
        int h = HeadIndex(layer, head);
        if (query.Length != _headDim)
            throw new ArgumentException($"Query length must equal headDim ({_headDim}).", nameof(query));
        if ((uint)length > (uint)_lengths[h])
            throw new ArgumentOutOfRangeException(nameof(length), length, "Length exceeds cached positions.");
        if (scores.Length < length)
            throw new ArgumentException("Scores buffer too small.", nameof(scores));

        Span<float> q = _headDim <= 1024 ? stackalloc float[_headDim] : new float[_headDim];
        TurboQuantKernels.PrepareQuery(query, q, _rotate);

        for (int t = 0; t < length; t++)
        {
            long slot = (long)h * _maxSeqLen + t;
            scores[t] = scale * TurboQuantKernels.DotRotated(
                q,
                _keyPacked.AsSpan((int)(slot * _keyBytesPerVec), _keyBytesPerVec),
                _keyScales.AsSpan((int)(slot * _blocksPerVec), _blocksPerVec),
                _keyBits);
        }
    }

    /// <summary>Computes <c>output = sum_t weights[t] * value_t</c> in the original (un-rotated) domain.</summary>
    public void WeightedValueSum(int layer, int head, ReadOnlySpan<float> weights, int length, Span<float> output)
    {
        int h = HeadIndex(layer, head);
        if ((uint)length > (uint)_lengths[h])
            throw new ArgumentOutOfRangeException(nameof(length), length, "Length exceeds cached positions.");
        if (weights.Length < length)
            throw new ArgumentException("Weights buffer too small.", nameof(weights));
        if (output.Length < _headDim)
            throw new ArgumentException($"Output must hold {_headDim} elements.", nameof(output));

        Span<float> acc = output.Slice(0, _headDim);
        acc.Clear();
        for (int t = 0; t < length; t++)
        {
            long slot = (long)h * _maxSeqLen + t;
            TurboQuantKernels.AccumulateRotated(
                _valuePacked.AsSpan((int)(slot * _valueBytesPerVec), _valueBytesPerVec),
                _valueScales.AsSpan((int)(slot * _blocksPerVec), _blocksPerVec),
                weights[t],
                acc,
                _valueBits);
        }

        if (_rotate) TurboQuantKernels.HadamardInPlace(acc);
    }

    /// <summary>
    /// Fused single-pass online-softmax TurboQuant attention: computes
    /// <c>output = softmax(scale * Q K^T) V</c> over the first <paramref name="length"/> cached positions,
    /// accumulating directly in the rotated domain and applying a single inverse Walsh-Hadamard transform at the end.
    /// When <paramref name="scale"/> is <see cref="float.NaN"/>, defaults to <c>1 / sqrt(headDim)</c>.
    /// </summary>
    public void AttentionForward(
        int layer,
        int head,
        ReadOnlySpan<float> query,
        int length,
        Span<float> output,
        float scale = float.NaN)
    {
        int h = HeadIndex(layer, head);
        if (query.Length != _headDim)
            throw new ArgumentException($"Query length must equal headDim ({_headDim}).", nameof(query));
        if ((uint)length > (uint)_lengths[h])
            throw new ArgumentOutOfRangeException(nameof(length), length, "Length exceeds cached positions.");
        if (output.Length < _headDim)
            throw new ArgumentException($"Output must hold {_headDim} elements.", nameof(output));
        if (query.Overlaps(output.Slice(0, _headDim)))
            throw new ArgumentException("Query and output spans must not overlap.", nameof(output));

        float effScale = float.IsNaN(scale) ? (1.0f / MathF.Sqrt(_headDim)) : scale;
        if (!float.IsFinite(effScale))
            throw new ArgumentOutOfRangeException(nameof(scale), scale, "Attention scale must be finite (or NaN for default).");

        Span<float> acc = output.Slice(0, _headDim);
        acc.Clear();
        if (length == 0) return;

        Span<float> qRot = _headDim <= 1024 ? stackalloc float[_headDim] : new float[_headDim];
        TurboQuantKernels.PrepareQuery(query, qRot, _rotate);

        float m = float.NegativeInfinity;
        float l = 0f;
        long baseSlot = (long)h * _maxSeqLen;

        for (int t = 0; t < length; t++)
        {
            long slot = baseSlot + t;
            float s = effScale * TurboQuantKernels.DotRotated(
                qRot,
                _keyPacked.AsSpan((int)(slot * _keyBytesPerVec), _keyBytesPerVec),
                _keyScales.AsSpan((int)(slot * _blocksPerVec), _blocksPerVec),
                _keyBits);

            if (!float.IsFinite(s))
                continue;

            float mNew = MathF.Max(m, s);
            float alpha = float.IsNegativeInfinity(m) ? 0f : MathF.Exp(m - mNew);
            float w = MathF.Exp(s - mNew);

            if (alpha != 1f)
            {
                for (int d = 0; d < _headDim; d++) acc[d] *= alpha;
            }
            l = l * alpha + w;
            m = mNew;

            TurboQuantKernels.AccumulateRotated(
                _valuePacked.AsSpan((int)(slot * _valueBytesPerVec), _valueBytesPerVec),
                _valueScales.AsSpan((int)(slot * _blocksPerVec), _blocksPerVec),
                w,
                acc,
                _valueBits);
        }

        if (l > 0f && float.IsFinite(l))
        {
            float invL = 1.0f / l;
            for (int d = 0; d < _headDim; d++) acc[d] *= invL;
            if (_rotate) TurboQuantKernels.HadamardInPlace(acc);
        }
        else
        {
            acc.Clear();
        }
    }

    private int HeadIndex(int layer, int head)
    {
        if ((uint)layer >= (uint)_layers)
            throw new ArgumentOutOfRangeException(nameof(layer), layer, $"Layer must be in [0, {_layers}).");
        if ((uint)head >= (uint)_kvHeads)
            throw new ArgumentOutOfRangeException(nameof(head), head, $"Head must be in [0, {_kvHeads}).");
        return layer * _kvHeads + head;
    }
}
