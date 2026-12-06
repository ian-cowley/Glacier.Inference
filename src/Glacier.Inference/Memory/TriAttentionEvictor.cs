namespace Glacier.Inference.Memory;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

/// <summary>
/// Aggregation rule across KV heads when performing layer-uniform slot eviction on <see cref="KVCache"/>.
/// </summary>
public enum TriAttentionHeadAggregation
{
    /// <summary>Retains any position strongly attended by at least one KV head (safest for multi-head recall).</summary>
    Max = 0,
    /// <summary>Uses the arithmetic mean score across all KV heads in the layer.</summary>
    Mean = 1
}

/// <summary>
/// Options governing TriAttention (arXiv:2604.04921) decode-time KV eviction.
/// Supports full RoPE, partial RoPE (Qwen 3.5/3.6), decoupled MLA (DeepSeek), and pure NoPE layers,
/// while protecting attention sinks, a sliding recent window, and cached prompt prefixes.
/// </summary>
public sealed class TriAttentionEvictionOptions
{
    /// <summary>Number of initial attention-sink tokens at positions [0, SinkTokenCount) always kept.</summary>
    public int SinkTokenCount { get; set; } = 4;

    /// <summary>Number of most recent active tokens always kept from eviction.</summary>
    public int RecentWindowSize { get; set; } = 64;

    /// <summary>
    /// Number of leading prompt-prefix tokens [0, ProtectedPrefixLength) protected so
    /// <c>PromptPrefixCache</c> checkpoints remain valid across turns.
    /// </summary>
    public int ProtectedPrefixLength { get; set; }

    /// <summary>
    /// RoPE dimensionality within each key head (-1 = infer from sidecar or full HeadDim; 0 = pure NoPE norm-only layer).
    /// </summary>
    public int RopeDim { get; set; } = -1;

    /// <summary>
    /// Starting element offset of the RoPE slice inside each key head (0 for standard/partial-RoPE; qkNopeDim for MLA).
    /// </summary>
    public int RopeOffset { get; set; }

    /// <summary>True for NeoX split-half RoPE pairs (i, i + ropeDim/2); false for interleaved pairs (2i, 2i+1).</summary>
    public bool IsNeox { get; set; } = true;

    /// <summary>RoPE base frequency theta_base (e.g. 10000 or 1000000).</summary>
    public float RopeFreqBase { get; set; } = 10000.0f;

    /// <summary>Linear RoPE frequency scale multiplier.</summary>
    public float RopeFreqScale { get; set; } = 1.0f;

    /// <summary>
    /// True when keys in <see cref="KVCache"/> are stored post-RoPE (standard CPU/GPU inference);
    /// false when scoring pre-RoPE keys against relative distance delta = currentPos - keyPos.
    /// </summary>
    public bool KeysArePostRope { get; set; } = true;

    /// <summary>
    /// When true, scales trigonometric blend weight by <c>ropeDim / headDim</c> so partial-RoPE / MLA layers
    /// balance trigonometric alignment with the NoPE key norm backup.
    /// </summary>
    public bool ScaleBlendByRopeFraction { get; set; } = true;

    /// <summary>Optional clamp bounds on the adaptive trigonometric blend weight alpha in [0, 1].</summary>
    public float MinTrigBlendWeight { get; set; }
    public float MaxTrigBlendWeight { get; set; } = 1.0f;

    /// <summary>Head aggregation mode for layer-uniform eviction.</summary>
    public TriAttentionHeadAggregation HeadAggregation { get; set; } = TriAttentionHeadAggregation.Max;

    /// <summary>Optional target active slots per layer when auto-evicting inside <c>KVCache.Store</c>.</summary>
    public int AutoEvictTargetSlots { get; set; }
}

/// <summary>
/// Pure C# SIMD-accelerated TriAttention (arXiv:2604.04921) KV scorer and decode-time evictor.
/// Computes <c>S_trig(k, delta)</c> adaptively blended with <c>||k||_2</c> weighted by Mean Resultant Length <c>R_f</c>.
/// </summary>
public sealed unsafe class TriAttentionEvictor
{
    private readonly TriAttentionSidecar? _sidecar;
    private readonly TriAttentionEvictionOptions _options;
    private readonly float[]? _invFreqTable;

    public TriAttentionSidecar? Sidecar => _sidecar;
    public TriAttentionEvictionOptions Options => _options;

    public TriAttentionEvictor(TriAttentionSidecar? sidecar = null, TriAttentionEvictionOptions? options = null, ReadOnlySpan<float> invFreqTable = default)
    {
        _sidecar = sidecar;
        _options = options ?? new TriAttentionEvictionOptions();
        if (!invFreqTable.IsEmpty)
        {
            _invFreqTable = invFreqTable.ToArray();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int ResolveRopeDim(int headDim)
    {
        if (_options.RopeDim == 0) return 0;
        int ropeDim = _options.RopeDim > 0
            ? _options.RopeDim
            : (_sidecar != null ? _sidecar.RopeDim : headDim);
        if (_sidecar != null && _sidecar.RopeDim > 0)
            ropeDim = Math.Min(ropeDim, _sidecar.RopeDim);
        int maxAllowed = Math.Max(0, headDim - Math.Max(0, _options.RopeOffset));
        ropeDim = Math.Min(ropeDim, maxAllowed);
        return ropeDim & ~1;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float GetInvFreq(int freqIdx, int ropeDim)
    {
        if (_invFreqTable != null && (uint)freqIdx < (uint)_invFreqTable.Length)
            return _invFreqTable[freqIdx];
        float freqBase = _options.RopeFreqBase > 0f ? _options.RopeFreqBase : 10000.0f;
        return (1.0f / MathF.Pow(freqBase, (float)(2 * freqIdx) / ropeDim)) * _options.RopeFreqScale;
    }

    /// <summary>
    /// Computes the TriAttention importance score for a single key vector <paramref name="key"/>
    /// at (<paramref name="layer"/>, <paramref name="headKv"/>, <paramref name="keyPos"/>) relative to <paramref name="currentPos"/>.
    /// Higher scores indicate higher expected future attention mass and are retained during eviction.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float ScoreKey(
        int layer,
        int headKv,
        int currentPos,
        int keyPos,
        ReadOnlySpan<float> key)
    {
        int headDim = key.Length;
        if (headDim <= 0) return 0f;

        fixed (float* pKey = key)
        {
            float keyNorm = MathF.Sqrt(Math.Max(0f, DotF32(pKey, pKey, headDim)));
            int ropeDim = ResolveRopeDim(headDim);
            if (_sidecar == null || ropeDim <= 0 || layer >= _sidecar.NumLayers || headKv >= _sidecar.NumKvHeads)
            {
                return keyNorm;
            }

            int freqCount = ropeDim >> 1;
            int ropeOffset = Math.Clamp(_options.RopeOffset, 0, headDim - ropeDim);
            ReadOnlySpan<float> qCenter = _sidecar.GetQCenter(layer, headKv);
            ReadOnlySpan<float> rFreq = _sidecar.GetRFreq(layer, headKv);
            float meanR = _sidecar.GetMeanResultantLength(layer, headKv);

            float anglePos = _options.KeysArePostRope ? currentPos : Math.Max(0, currentPos - keyPos);
            double trigSum = 0.0;
            double qWeightedNormSq = 0.0;

            float* pRope = pKey + ropeOffset;
            if (_options.IsNeox)
            {
                for (int f = 0; f < freqCount; f++)
                {
                    float rf = rFreq[f];
                    float q0 = qCenter[f];
                    float q1 = qCenter[f + freqCount];
                    qWeightedNormSq += (double)(rf * q0) * (rf * q0) + (double)(rf * q1) * (rf * q1);

                    float theta = anglePos * GetInvFreq(f, ropeDim);
                    float c = MathF.Cos(theta);
                    float s = MathF.Sin(theta);
                    float rq0 = q0 * c - q1 * s;
                    float rq1 = q0 * s + q1 * c;
                    trigSum += rf * ((double)rq0 * pRope[f] + (double)rq1 * pRope[f + freqCount]);
                }
            }
            else
            {
                for (int f = 0; f < freqCount; f++)
                {
                    float rf = rFreq[f];
                    int idx = f << 1;
                    float q0 = qCenter[idx];
                    float q1 = qCenter[idx + 1];
                    qWeightedNormSq += (double)(rf * q0) * (rf * q0) + (double)(rf * q1) * (rf * q1);

                    float theta = anglePos * GetInvFreq(f, ropeDim);
                    float c = MathF.Cos(theta);
                    float s = MathF.Sin(theta);
                    float rq0 = q0 * c - q1 * s;
                    float rq1 = q0 * s + q1 * c;
                    trigSum += rf * ((double)rq0 * pRope[idx] + (double)rq1 * pRope[idx + 1]);
                }
            }

            float qNorm = MathF.Sqrt((float)qWeightedNormSq);
            float normalizedTrig = qNorm > 1e-8f ? (float)(trigSum / qNorm) : 0f;
            float alpha = ComputeBlendWeight(meanR, ropeDim, headDim);
            return alpha * normalizedTrig + (1.0f - alpha) * keyNorm;
        }
    }

    /// <summary>
    /// Scores a list of logical positions for a single (<paramref name="layer"/>, <paramref name="headKv"/>) directly from
    /// <see cref="KVCache"/> across any supported precision (<c>Fp32</c>, <c>Fp16</c>, <c>Fp8</c>, <c>Q8_0</c>, <c>Q4_0</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ScoreHeadPositions(
        KVCache cache,
        int layer,
        int headKv,
        int currentPos,
        ReadOnlySpan<int> positions,
        Span<float> scoresOut)
    {
        ArgumentNullException.ThrowIfNull(cache);
        if (scoresOut.Length < positions.Length)
            throw new ArgumentException("scoresOut is shorter than positions.", nameof(scoresOut));
        if (positions.IsEmpty)
            return;

        int headDim = cache.HeadDim;
        int ropeDim = ResolveRopeDim(headDim);
        bool hasTrig = _sidecar != null && ropeDim > 0 && layer < _sidecar.NumLayers && headKv < _sidecar.NumKvHeads;
        int freqCount = ropeDim >> 1;
        int ropeOffset = hasTrig ? Math.Clamp(_options.RopeOffset, 0, headDim - ropeDim) : 0;

        float[] keyArr = ArrayPool<float>.Shared.Rent(headDim);
        float[]? qRotArr = hasTrig && _options.KeysArePostRope ? ArrayPool<float>.Shared.Rent(ropeDim) : null;

        try
        {
            fixed (float* pKey = keyArr)
            {
                if (!hasTrig)
                {
                    for (int i = 0; i < positions.Length; i++)
                    {
                        cache.ReadKey(layer, headKv, positions[i], pKey);
                        scoresOut[i] = MathF.Sqrt(Math.Max(0f, DotF32(pKey, pKey, headDim)));
                    }
                    return;
                }

                ReadOnlySpan<float> qCenter = _sidecar!.GetQCenter(layer, headKv);
                ReadOnlySpan<float> rFreq = _sidecar.GetRFreq(layer, headKv);
                float meanR = _sidecar.GetMeanResultantLength(layer, headKv);
                float alpha = ComputeBlendWeight(meanR, ropeDim, headDim);

                if (_options.KeysArePostRope && qRotArr != null)
                {
                    // Pre-rotate weighted qCenter ONCE for currentPos, reducing per-key scoring to pure SIMD dot + norm!
                    fixed (float* pQRot = qRotArr)
                    {
                        double qWeightedNormSq = 0.0;
                        if (_options.IsNeox)
                        {
                            for (int f = 0; f < freqCount; f++)
                            {
                                float rf = rFreq[f];
                                float q0 = qCenter[f];
                                float q1 = qCenter[f + freqCount];
                                qWeightedNormSq += (double)(rf * q0) * (rf * q0) + (double)(rf * q1) * (rf * q1);

                                float theta = currentPos * GetInvFreq(f, ropeDim);
                                float c = MathF.Cos(theta);
                                float s = MathF.Sin(theta);
                                pQRot[f] = rf * (q0 * c - q1 * s);
                                pQRot[f + freqCount] = rf * (q0 * s + q1 * c);
                            }
                        }
                        else
                        {
                            for (int f = 0; f < freqCount; f++)
                            {
                                float rf = rFreq[f];
                                int idx = f << 1;
                                float q0 = qCenter[idx];
                                float q1 = qCenter[idx + 1];
                                qWeightedNormSq += (double)(rf * q0) * (rf * q0) + (double)(rf * q1) * (rf * q1);

                                float theta = currentPos * GetInvFreq(f, ropeDim);
                                float c = MathF.Cos(theta);
                                float s = MathF.Sin(theta);
                                pQRot[idx] = rf * (q0 * c - q1 * s);
                                pQRot[idx + 1] = rf * (q0 * s + q1 * c);
                            }
                        }

                        float qNorm = MathF.Sqrt((float)qWeightedNormSq);
                        float invQNorm = qNorm > 1e-8f ? 1.0f / qNorm : 0f;

                        for (int i = 0; i < positions.Length; i++)
                        {
                            cache.ReadKey(layer, headKv, positions[i], pKey);
                            float keyNorm = MathF.Sqrt(Math.Max(0f, DotF32(pKey, pKey, headDim)));
                            float trigDot = invQNorm > 0f ? DotF32(pKey + ropeOffset, pQRot, ropeDim) * invQNorm : 0f;
                            scoresOut[i] = alpha * trigDot + (1.0f - alpha) * keyNorm;
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < positions.Length; i++)
                    {
                        int pos = positions[i];
                        cache.ReadKey(layer, headKv, pos, pKey);
                        scoresOut[i] = ScoreKey(layer, headKv, currentPos, pos, new ReadOnlySpan<float>(pKey, headDim));
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(keyArr);
            if (qRotArr != null) ArrayPool<float>.Shared.Return(qRotArr);
        }
    }

    /// <summary>
    /// Selects up to <paramref name="victimsOut"/>.Length lowest-scoring unprotected positions in
    /// <paramref name="layer"/> to bring the active slot count down to <paramref name="targetActiveSlots"/>.
    /// Protects attention sinks, <see cref="TriAttentionEvictionOptions.ProtectedPrefixLength"/>,
    /// and the most recent <see cref="TriAttentionEvictionOptions.RecentWindowSize"/> active tokens.
    /// </summary>
    public int SelectVictims(
        KVCache cache,
        int layer,
        int currentPos,
        int targetActiveSlots,
        Span<int> victimsOut)
    {
        ArgumentNullException.ThrowIfNull(cache);
        if (targetActiveSlots < 0)
            throw new ArgumentOutOfRangeException(nameof(targetActiveSlots));

        int activeCount = cache.GetActiveSlotCount(layer);
        int toEvict = activeCount - targetActiveSlots;
        if (toEvict <= 0 || victimsOut.IsEmpty)
            return 0;

        int maxVictims = Math.Min(toEvict, victimsOut.Length);
        int[] activePosArr = ArrayPool<int>.Shared.Rent(activeCount);
        float[] aggScoresArr = ArrayPool<float>.Shared.Rent(activeCount);
        float[] headScoresArr = ArrayPool<float>.Shared.Rent(activeCount);

        try
        {
            Span<int> activePos = activePosArr.AsSpan(0, activeCount);
            int actualCount = cache.GetActivePositions(layer, activePos);
            if (actualCount <= targetActiveSlots)
                return 0;

            int minProtectedTailStart = Math.Max(0, actualCount - Math.Max(0, _options.RecentWindowSize));
            int protectedHeadEnd = Math.Max(Math.Max(0, _options.SinkTokenCount), Math.Max(0, _options.ProtectedPrefixLength));

            // Identify evictable subset (strictly outside protected prefix/sinks and recent window)
            int evictableCount = 0;
            for (int i = 0; i < minProtectedTailStart; i++)
            {
                if (activePos[i] >= protectedHeadEnd)
                {
                    evictableCount++;
                }
            }
            if (evictableCount == 0)
                return 0;

            int[] evictPosArr = ArrayPool<int>.Shared.Rent(evictableCount);
            try
            {
                Span<int> evictPos = evictPosArr.AsSpan(0, evictableCount);
                int idx = 0;
                for (int i = 0; i < minProtectedTailStart; i++)
                {
                    if (activePos[i] >= protectedHeadEnd)
                    {
                        evictPos[idx++] = activePos[i];
                    }
                }

                Span<float> aggScores = aggScoresArr.AsSpan(0, evictableCount);
                Span<float> headScores = headScoresArr.AsSpan(0, evictableCount);
                int nHeadsKv = cache.HeadsKv;

                if (_options.HeadAggregation == TriAttentionHeadAggregation.Max)
                {
                    aggScores.Fill(float.NegativeInfinity);
                    for (int h = 0; h < nHeadsKv; h++)
                    {
                        ScoreHeadPositions(cache, layer, h, currentPos, evictPos, headScores);
                        for (int i = 0; i < evictableCount; i++)
                        {
                            if (headScores[i] > aggScores[i]) aggScores[i] = headScores[i];
                        }
                    }
                }
                else
                {
                    aggScores.Clear();
                    for (int h = 0; h < nHeadsKv; h++)
                    {
                        ScoreHeadPositions(cache, layer, h, currentPos, evictPos, headScores);
                        for (int i = 0; i < evictableCount; i++)
                        {
                            aggScores[i] += headScores[i];
                        }
                    }
                    float invH = 1.0f / Math.Max(1, nHeadsKv);
                    for (int i = 0; i < evictableCount; i++) aggScores[i] *= invH;
                }

                // Sort evictable positions by ascending score (lowest score evicted first)
                int[] order = ArrayPool<int>.Shared.Rent(evictableCount);
                try
                {
                    for (int i = 0; i < evictableCount; i++) order[i] = i;
                    Array.Sort(order, 0, evictableCount, new ScoreIndexComparer(aggScoresArr, evictPosArr));

                    int count = Math.Min(maxVictims, evictableCount);
                    for (int i = 0; i < count; i++)
                    {
                        victimsOut[i] = evictPos[order[i]];
                    }
                    return count;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(order);
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(evictPosArr);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(activePosArr);
            ArrayPool<float>.Shared.Return(aggScoresArr);
            ArrayPool<float>.Shared.Return(headScoresArr);
        }
    }

    /// <summary>
    /// Selects and evicts lowest-scoring unprotected KV slots in <paramref name="layer"/> until at most
    /// <paramref name="targetActiveSlots"/> remain (or no evictable slots remain). Returns count evicted.
    /// </summary>
    public int EvictToBudget(KVCache cache, int layer, int currentPos, int targetActiveSlots)
    {
        ArgumentNullException.ThrowIfNull(cache);
        int activeCount = cache.GetActiveSlotCount(layer);
        int need = activeCount - targetActiveSlots;
        if (need <= 0)
            return 0;

        int[] victimArr = ArrayPool<int>.Shared.Rent(need);
        try
        {
            Span<int> victims = victimArr.AsSpan(0, need);
            int selected = SelectVictims(cache, layer, currentPos, targetActiveSlots, victims);
            if (selected <= 0)
                return 0;

            return cache.EvictBatch(layer, victims.Slice(0, selected));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(victimArr);
        }
    }

    /// <summary>
    /// Selects lowest-scoring unprotected positions for a single KV head (<paramref name="layer"/>, <paramref name="headKv"/>)
    /// given <paramref name="candidatePositions"/> (sorted ascending).
    /// </summary>
    public int SelectVictimsPerHead(
        KVCache cache,
        int layer,
        int headKv,
        int currentPos,
        int targetActiveSlots,
        ReadOnlySpan<int> candidatePositions,
        Span<int> victimsOut)
    {
        ArgumentNullException.ThrowIfNull(cache);
        if (candidatePositions.Length <= targetActiveSlots || victimsOut.IsEmpty)
            return 0;

        int protectedHeadEnd = Math.Max(Math.Max(0, _options.SinkTokenCount), Math.Max(0, _options.ProtectedPrefixLength));
        int minProtectedTailStart = Math.Max(0, candidatePositions.Length - Math.Max(0, _options.RecentWindowSize));

        int evictableCount = 0;
        for (int i = 0; i < minProtectedTailStart; i++)
        {
            if (candidatePositions[i] >= protectedHeadEnd)
                evictableCount++;
        }
        if (evictableCount == 0)
            return 0;

        int[] evictPosArr = ArrayPool<int>.Shared.Rent(evictableCount);
        float[] scoreArr = ArrayPool<float>.Shared.Rent(evictableCount);
        int[] order = ArrayPool<int>.Shared.Rent(evictableCount);
        try
        {
            int idx = 0;
            for (int i = 0; i < minProtectedTailStart; i++)
            {
                if (candidatePositions[i] >= protectedHeadEnd)
                    evictPosArr[idx++] = candidatePositions[i];
            }

            ScoreHeadPositions(cache, layer, headKv, currentPos, evictPosArr.AsSpan(0, evictableCount), scoreArr.AsSpan(0, evictableCount));
            for (int i = 0; i < evictableCount; i++) order[i] = i;
            Array.Sort(order, 0, evictableCount, new ScoreIndexComparer(scoreArr, evictPosArr));

            int count = Math.Min(candidatePositions.Length - targetActiveSlots, Math.Min(evictableCount, victimsOut.Length));
            for (int i = 0; i < count; i++)
                victimsOut[i] = evictPosArr[order[i]];
            return count;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(evictPosArr);
            ArrayPool<float>.Shared.Return(scoreArr);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float ComputeBlendWeight(float meanR, int ropeDim, int headDim)
    {
        float raw = _options.ScaleBlendByRopeFraction
            ? meanR * ((float)ropeDim / Math.Max(1, headDim))
            : meanR;
        return Math.Clamp(raw, _options.MinTrigBlendWeight, _options.MaxTrigBlendWeight);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotF32(float* a, float* b, int n)
    {
        int i = 0;
        float sum = 0f;
        if (Vector512.IsHardwareAccelerated && n >= 16)
        {
            var acc = Vector512<float>.Zero;
            for (; i <= n - 16; i += 16)
                acc = Vector512.FusedMultiplyAdd(Vector512.Load(a + i), Vector512.Load(b + i), acc);
            sum = Vector512.Sum(acc);
        }
        else if (Vector256.IsHardwareAccelerated && n >= 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i <= n - 8; i += 8)
            {
                var va = Vector256.Load(a + i);
                var vb = Vector256.Load(b + i);
                acc = Fma.IsSupported ? Fma.MultiplyAdd(va, vb, acc) : acc + va * vb;
            }
            sum = Vector256.Sum(acc);
        }
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    private sealed class ScoreIndexComparer : IComparer<int>
    {
        private readonly float[] _scores;
        private readonly int[] _positions;

        public ScoreIndexComparer(float[] scores, int[] positions)
        {
            _scores = scores;
            _positions = positions;
        }

        public int Compare(int x, int y)
        {
            int c = _scores[x].CompareTo(_scores[y]);
            return c != 0 ? c : _positions[x].CompareTo(_positions[y]);
        }
    }
}
