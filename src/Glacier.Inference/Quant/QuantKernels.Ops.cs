namespace Glacier.Inference.Quant;

using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;

public static unsafe partial class QuantKernels
{
    /// <summary>
    /// Evaluates router gating logits, applies softmax, and selects the top-K active experts.
    /// Renormalizes top-K weights so their sum equals 1.0.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RouterTopK(
        float* x,
        float* gateInpWeight,
        float* gateInpBias,
        int dim,
        int expertCount,
        int topK,
        int* selectedIndices,
        float* selectedWeights,
        bool normTopK = true)
    {
        if (expertCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(expertCount), expertCount, "Expert count must be positive.");
        if (topK <= 0)
            throw new ArgumentOutOfRangeException(nameof(topK), topK, "topK must be positive.");

        const int StackLimit = 256;
        float[]? rented = null;
        Span<float> logits = expertCount <= StackLimit
            ? stackalloc float[expertCount]
            : (rented = System.Buffers.ArrayPool<float>.Shared.Rent(expertCount)).AsSpan(0, expertCount);
        try
        {
            // 1. Compute router logits for all experts
            for (int e = 0; e < expertCount; e++)
            {
                float* row = gateInpWeight + (long)e * dim;
                float z = VecDotF32(row, x, dim);
                if (gateInpBias != null)
                {
                    z += gateInpBias[e];
                }
                logits[e] = z;
            }

            fixed (float* pLogits = logits)
            {
                SoftmaxTopK(pLogits, expertCount, topK, selectedIndices, selectedWeights, normTopK);
            }
        }
        finally
        {
            if (rented != null)
                System.Buffers.ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Computes Softmax across router logits, selects the top-K experts, and optionally renormalizes weights to sum to 1.0.
    /// </summary>
    public static void SoftmaxTopK(
        float* logits,
        int expertCount,
        int topK,
        int* selectedIndices,
        float* selectedWeights,
        bool normTopK = true)
    {
        if (expertCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(expertCount), expertCount, "Expert count must be positive.");
        if (topK <= 0)
            throw new ArgumentOutOfRangeException(nameof(topK), topK, "topK must be positive.");
        if (topK > expertCount)
            topK = expertCount;

        float maxLogit = float.NegativeInfinity;
        for (int e = 0; e < expertCount; e++)
        {
            float v = logits[e];
            if (float.IsFinite(v) && v > maxLogit) maxLogit = v;
        }
        bool allNonFinite = !float.IsFinite(maxLogit);

        // 2. Softmax probabilities over all experts
        const int StackLimit = 256;
        float[]? rented = null;
        Span<float> probs = expertCount <= StackLimit
            ? stackalloc float[expertCount]
            : (rented = System.Buffers.ArrayPool<float>.Shared.Rent(expertCount)).AsSpan(0, expertCount);
        try
        {
            float sumExp = 0f;
            if (!allNonFinite)
            {
                for (int e = 0; e < expertCount; e++)
                {
                    float v = logits[e];
                    float ep = float.IsNaN(v) ? 0f : MathF.Exp(v - maxLogit);
                    if (!float.IsFinite(ep)) ep = 0f;
                    probs[e] = ep;
                    sumExp += ep;
                }
            }

            if (sumExp > 0f && float.IsFinite(sumExp))
            {
                float invSumExp = 1.0f / sumExp;
                for (int e = 0; e < expertCount; e++)
                {
                    probs[e] *= invSumExp;
                }
            }
            else
            {
                float uniform = 1.0f / expertCount;
                probs.Fill(uniform);
            }

            // 3. Select top-K experts with largest probabilities
            for (int k = 0; k < topK; k++)
            {
                float bestVal = -1f;
                int bestIdx = -1;
                for (int e = 0; e < expertCount; e++)
                {
                    if (probs[e] > bestVal)
                    {
                        bestVal = probs[e];
                        bestIdx = e;
                    }
                }

                if (bestIdx < 0)
                {
                    bestIdx = k < expertCount ? k : 0;
                    bestVal = 0f;
                }

                selectedIndices[k] = bestIdx;
                selectedWeights[k] = bestVal;
                probs[bestIdx] = -2f; // Mark as visited
            }

            // 4. Renormalize top-K weights if requested (e.g. Qwen2-MoE, Mixtral)
            if (normTopK)
            {
                float sumWeights = 0f;
                for (int k = 0; k < topK; k++)
                {
                    sumWeights += selectedWeights[k];
                }

                if (sumWeights > 0f && float.IsFinite(sumWeights))
                {
                    float invSum = 1.0f / sumWeights;
                    for (int k = 0; k < topK; k++)
                    {
                        selectedWeights[k] *= invSum;
                    }
                }
                else
                {
                    float uniform = 1.0f / topK;
                    for (int k = 0; k < topK; k++)
                    {
                        selectedWeights[k] = uniform;
                    }
                }
            }
        }
        finally
        {
            if (rented != null)
                System.Buffers.ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Applies normalized within-Top-K MoDES Top-P expert skipping and renormalization (bit-for-bit matched to
    /// <c>moe_router_topk_modes_kernel</c>). Always keeps <c>k = 0</c>, marks pruned tail slots with
    /// <c>indices[k] = -1, weights[k] = 0f</c>, and renormalizes kept weights to preserve original Top-K mass.
    /// Returns the number of kept active experts.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ApplyMoDesTopP(int* indices, float* weights, int topK, float modesTopP)
    {
        if (topK <= 1 || !(modesTopP > 0f && modesTopP < 1f))
            return topK;

        float origMass = 0f;
        for (int k = 0; k < topK; k++)
            origMass += weights[k];

        if (!(origMass > 0f) || !float.IsFinite(origMass))
            return topK;

        float invOrig = 1.0f / origMass;
        float keptMass = weights[0];
        float cumNorm = weights[0] * invOrig;
        int keptCount = 1;

        for (int k = 1; k < topK; k++)
        {
            if (cumNorm >= modesTopP)
            {
                indices[k] = -1;
                weights[k] = 0f;
            }
            else
            {
                keptMass += weights[k];
                cumNorm += weights[k] * invOrig;
                keptCount++;
            }
        }

        if (keptCount < topK && keptMass > 0f && float.IsFinite(keptMass))
        {
            float renorm = origMass / keptMass;
            for (int k = 0; k < topK; k++)
            {
                if (indices[k] >= 0)
                    weights[k] *= renorm;
            }
        }

        return keptCount;
    }

    /// <summary>
    /// Opt-in MoE-Spec verify-only budgeting: caps distinct active experts across a verification batch to the
    /// top <paramref name="budget"/> experts by total routing weight (always preserving each token's top-1
    /// expert <c>k = 0</c>), marks pruned slots with <c>-1 / 0f</c>, and renormalizes each token's kept weights
    /// to preserve its original Top-K mass. Returns the total active slot count remaining.
    /// </summary>
    public static int ApplyMoeSpecBudget(
        int[] batchIndices,
        float[] batchWeights,
        int batchSize,
        int topK,
        int expertCount,
        int budget)
    {
        int totalSlots = batchSize * topK;
        if (budget <= 0 || budget >= expertCount || batchSize <= 0 || topK <= 1 || expertCount <= 0)
            return totalSlots;

        float[]? rentedScores = null;
        bool[]? rentedAllowed = null;
        Span<float> expScores = expertCount <= 256
            ? stackalloc float[expertCount]
            : (rentedScores = System.Buffers.ArrayPool<float>.Shared.Rent(expertCount)).AsSpan(0, expertCount);
        Span<bool> expAllowed = expertCount <= 256
            ? stackalloc bool[expertCount]
            : (rentedAllowed = System.Buffers.ArrayPool<bool>.Shared.Rent(expertCount)).AsSpan(0, expertCount);

        try
        {
            expScores.Clear();
            expAllowed.Clear();

            for (int s = 0; s < totalSlots; s++)
            {
                int e = batchIndices[s];
                float w = batchWeights[s];
                if ((uint)e < (uint)expertCount && w > 0f && float.IsFinite(w))
                {
                    expScores[e] += w;
                }
            }

            // Select top `budget` distinct experts by total batch routing mass (deterministic tie-break by ID)
            for (int b = 0; b < budget; b++)
            {
                int bestE = -1;
                float bestScore = 0f;
                for (int e = 0; e < expertCount; e++)
                {
                    if (!expAllowed[e] && expScores[e] > bestScore)
                    {
                        bestScore = expScores[e];
                        bestE = e;
                    }
                }
                if (bestE < 0)
                    break;
                expAllowed[bestE] = true;
            }

            int activeSlots = 0;
            for (int t = 0; t < batchSize; t++)
            {
                int baseSlot = t * topK;
                float origMass = 0f;
                for (int k = 0; k < topK; k++)
                    origMass += batchWeights[baseSlot + k];

                float keptMass = 0f;
                int keptCount = 0;
                for (int k = 0; k < topK; k++)
                {
                    int slot = baseSlot + k;
                    int e = batchIndices[slot];
                    // Always preserve k == 0 so every verified token keeps at least its top-1 expert
                    bool keep = (k == 0 && e >= 0) || ((uint)e < (uint)expertCount && expAllowed[e]);
                    if (keep)
                    {
                        keptMass += batchWeights[slot];
                        keptCount++;
                    }
                    else
                    {
                        batchIndices[slot] = -1;
                        batchWeights[slot] = 0f;
                    }
                }

                if (keptCount < topK && keptMass > 0f && origMass > 0f && float.IsFinite(keptMass))
                {
                    float renorm = origMass / keptMass;
                    for (int k = 0; k < topK; k++)
                    {
                        int slot = baseSlot + k;
                        if (batchIndices[slot] >= 0)
                            batchWeights[slot] *= renorm;
                    }
                }

                activeSlots += keptCount;
            }

            return activeSlots;
        }
        finally
        {
            if (rentedScores != null) System.Buffers.ArrayPool<float>.Shared.Return(rentedScores);
            if (rentedAllowed != null) System.Buffers.ArrayPool<bool>.Shared.Return(rentedAllowed);
        }
    }


    /// <summary>
    /// Root Mean Square Normalization: dst[i] = (x[i] / sqrt(mean(x^2) + eps)) * (weight != null ? weight[i] : 1.0)
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RMSNorm(float* x, float* weight, float* dst, int size, float eps)
    {
        float sumSq = 0f;
        int i = 0;

        if (Vector256.IsHardwareAccelerated)
        {
            int vecLimit = size - 8;
            var acc = Vector256<float>.Zero;
            for (; i <= vecLimit; i += 8)
            {
                var v = Vector256.Load(x + i);
                acc += v * v;
            }
            sumSq = Vector256.Sum(acc);
        }

        for (; i < size; i++)
        {
            float v = x[i];
            sumSq += v * v;
        }

        float rms = 1.0f / MathF.Sqrt((sumSq / size) + eps);

        i = 0;
        if (weight != null)
        {
            if (Vector256.IsHardwareAccelerated)
            {
                var vRms = Vector256.Create(rms);
                int vecLimit = size - 8;
                for (; i <= vecLimit; i += 8)
                {
                    var vx = Vector256.Load(x + i);
                    var vw = Vector256.Load(weight + i);
                    var vout = vx * vRms * vw;
                    vout.Store(dst + i);
                }
            }

            for (; i < size; i++)
            {
                dst[i] = x[i] * rms * weight[i];
            }
        }
        else
        {
            if (Vector256.IsHardwareAccelerated)
            {
                var vRms = Vector256.Create(rms);
                int vecLimit = size - 8;
                for (; i <= vecLimit; i += 8)
                {
                    var vx = Vector256.Load(x + i);
                    var vout = vx * vRms;
                    vout.Store(dst + i);
                }
            }

            for (; i < size; i++)
            {
                dst[i] = x[i] * rms;
            }
        }
    }

    /// <summary>
    /// Fused Residual Anchor Addition + Root Mean Square Normalization for Looped Transformers:
    /// x[i] += anchor[i]
    /// dst[i] = (x[i] / sqrt(mean(x^2) + eps)) * (weight != null ? weight[i] : 1.0)
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RMSNormWithAnchor(float* x, float* anchor, float* weight, float* dst, int size, float eps)
    {
        float sumSq = 0f;
        int i = 0;

        if (Vector256.IsHardwareAccelerated)
        {
            int vecLimit = size - 8;
            var acc = Vector256<float>.Zero;
            for (; i <= vecLimit; i += 8)
            {
                var vx = Vector256.Load(x + i);
                var va = Vector256.Load(anchor + i);
                var vSum = vx + va;
                vSum.Store(x + i);
                acc += vSum * vSum;
            }
            sumSq = Vector256.Sum(acc);
        }

        for (; i < size; i++)
        {
            x[i] += anchor[i];
            float v = x[i];
            sumSq += v * v;
        }

        float rms = 1.0f / MathF.Sqrt((sumSq / size) + eps);

        i = 0;
        if (weight != null)
        {
            if (Vector256.IsHardwareAccelerated)
            {
                var vRms = Vector256.Create(rms);
                int vecLimit = size - 8;
                for (; i <= vecLimit; i += 8)
                {
                    var vx = Vector256.Load(x + i);
                    var vw = Vector256.Load(weight + i);
                    var vout = vx * vRms * vw;
                    vout.Store(dst + i);
                }
            }

            for (; i < size; i++)
            {
                dst[i] = x[i] * rms * weight[i];
            }
        }
        else
        {
            if (Vector256.IsHardwareAccelerated)
            {
                var vRms = Vector256.Create(rms);
                int vecLimit = size - 8;
                for (; i <= vecLimit; i += 8)
                {
                    var vx = Vector256.Load(x + i);
                    var vout = vx * vRms;
                    vout.Store(dst + i);
                }
            }

            for (; i < size; i++)
            {
                dst[i] = x[i] * rms;
            }
        }
    }

    /// <summary>
    /// Applies Rotary Position Embedding (RoPE NeOX style) in-place to Q and K tensors.
    /// Supports partial RoPE when ropeDim is less than headDim (e.g. Qwen 3.5 / 3.6 where ropeDim=64 and headDim=256).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RoPE(
        float* q, float* k,
        int nHeadsQ, int nHeadsKv,
        int headDim, int pos,
        float freqBase, float freqScale = 1.0f,
        float* ropeFreqs = null,
        int ropeDim = -1,
        float* invFreqTable = null,
        float mscale = 1.0f,
        bool isNeox = true)
    {
        if (ropeDim <= 0 || ropeDim > headDim) ropeDim = headDim;
        int halfDim = ropeDim / 2;

        Span<float> cosTable = halfDim <= 128 ? stackalloc float[halfDim] : new float[halfDim];
        Span<float> sinTable = halfDim <= 128 ? stackalloc float[halfDim] : new float[halfDim];

        for (int i = 0; i < halfDim; i++)
        {
            float freq;
            if (invFreqTable != null)
            {
                freq = invFreqTable[i];
            }
            else
            {
                float baseFreq = 1.0f / MathF.Pow(freqBase, (float)(2 * i) / ropeDim);
                freq = ropeFreqs != null ? (baseFreq / ropeFreqs[i]) : baseFreq;
            }
            float theta = pos * freq * freqScale;
            cosTable[i] = MathF.Cos(theta) * mscale;
            sinTable[i] = MathF.Sin(theta) * mscale;
        }

        fixed (float* pCos = cosTable, pSin = sinTable)
        {
            if (isNeox)
            {
                // Apply to Q heads (split-half NEOX layout)
                for (int h = 0; h < nHeadsQ; h++)
                {
                    float* head = q + h * headDim;
                    for (int i = 0; i < halfDim; i++)
                    {
                        float c = pCos[i];
                        float s = pSin[i];
                        float v0 = head[i];
                        float v1 = head[i + halfDim];

                        head[i] = v0 * c - v1 * s;
                        head[i + halfDim] = v0 * s + v1 * c;
                    }
                }

                // Apply to K heads (split-half NEOX layout)
                for (int h = 0; h < nHeadsKv; h++)
                {
                    float* head = k + h * headDim;
                    for (int i = 0; i < halfDim; i++)
                    {
                        float c = pCos[i];
                        float s = pSin[i];
                        float v0 = head[i];
                        float v1 = head[i + halfDim];

                        head[i] = v0 * c - v1 * s;
                        head[i + halfDim] = v0 * s + v1 * c;
                    }
                }
            }
            else
            {
                // Apply to Q heads (interleaved pairs: LLAMA_ROPE_TYPE_NORM)
                for (int h = 0; h < nHeadsQ; h++)
                {
                    float* head = q + h * headDim;
                    for (int i = 0; i < halfDim; i++)
                    {
                        float c = pCos[i];
                        float s = pSin[i];
                        int idx = 2 * i;
                        float v0 = head[idx];
                        float v1 = head[idx + 1];

                        head[idx] = v0 * c - v1 * s;
                        head[idx + 1] = v0 * s + v1 * c;
                    }
                }

                // Apply to K heads (interleaved pairs: LLAMA_ROPE_TYPE_NORM)
                for (int h = 0; h < nHeadsKv; h++)
                {
                    float* head = k + h * headDim;
                    for (int i = 0; i < halfDim; i++)
                    {
                        float c = pCos[i];
                        float s = pSin[i];
                        int idx = 2 * i;
                        float v0 = head[idx];
                        float v1 = head[idx + 1];

                        head[idx] = v0 * c - v1 * s;
                        head[idx + 1] = v0 * s + v1 * c;
                    }
                }
            }
        }
    }

    /// <summary>
    /// Applies Rotary Position Embedding (RoPE NeOX style with YaRN support) to Multi-Head Latent Attention (MLA) vectors.
    /// In MLA:
    /// - Q has nHeads of dimension (qkNopeDim + qkRopeDim). RoPE is applied ONLY to the trailing qkRopeDim slice.
    /// - kRope has dimension qkRopeDim (shared positional key vector). RoPE is applied to this vector.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RoPEMla(
        float* q, float* kRope,
        int nHeads,
        int qHeadDim,
        int qkNopeDim,
        int qkRopeDim,
        int pos,
        float freqBase,
        float* invFreqTable = null,
        float mscale = 1.0f)
    {
        int halfDim = qkRopeDim / 2;

        Span<float> cosTable = halfDim <= 128 ? stackalloc float[halfDim] : new float[halfDim];
        Span<float> sinTable = halfDim <= 128 ? stackalloc float[halfDim] : new float[halfDim];

        for (int i = 0; i < halfDim; i++)
        {
            float freq = invFreqTable != null ? invFreqTable[i] : 1.0f / MathF.Pow(freqBase, (float)(2 * i) / qkRopeDim);
            float theta = pos * freq;
            cosTable[i] = MathF.Cos(theta) * mscale;
            sinTable[i] = MathF.Sin(theta) * mscale;
        }

        fixed (float* pCos = cosTable, pSin = sinTable)
        {
            Span<float> temp = qkRopeDim <= 128 ? stackalloc float[qkRopeDim] : new float[qkRopeDim];

            // Apply to Q heads (trailing qkRopeDim slice)
            for (int h = 0; h < nHeads; h++)
            {
                float* qPe = q + h * qHeadDim + qkNopeDim;
                for (int i = 0; i < halfDim; i++)
                {
                    float c = pCos[i];
                    float s = pSin[i];
                    float q0 = qPe[2 * i];
                    float q1 = qPe[2 * i + 1];

                    temp[i] = q0 * c - q1 * s;
                    temp[i + halfDim] = q1 * c + q0 * s;
                }
                for (int d = 0; d < qkRopeDim; d++)
                {
                    qPe[d] = temp[d];
                }
            }

            // Apply to single shared K positional vector
            if (kRope != null)
            {
                for (int i = 0; i < halfDim; i++)
                {
                    float c = pCos[i];
                    float s = pSin[i];
                    float k0 = kRope[2 * i];
                    float k1 = kRope[2 * i + 1];

                    temp[i] = k0 * c - k1 * s;
                    temp[i + halfDim] = k1 * c + k0 * s;
                }
                for (int d = 0; d < qkRopeDim; d++)
                {
                    kRope[d] = temp[d];
                }
            }
        }
    }

    /// <summary>
    /// Computes YaRN magnitude scale factor derived from DeepSeek DeepInfer (yarn_get_mscale).
    /// </summary>
    public static float ComputeYarnMscale(
        float scalingFactor,
        float mscale = 1.0f,
        float mscaleAllDim = 0.0f,
        float attnFactor = 1.0f)
    {
        if (scalingFactor <= 1.0f) return 1.0f;
        static float GetMscale(float s, float m) => s <= 1.0f ? 1.0f : (0.1f * m * MathF.Log(s) + 1.0f);
        float num = GetMscale(scalingFactor, mscale);
        float den = GetMscale(scalingFactor, mscaleAllDim);
        return (num / den) * attnFactor;
    }

    /// <summary>
    /// Precomputes YaRN (Yet another RoPE extensioN) inverse frequencies for a given dimension,
    /// ported from DeepSeek DeepInfer (rotary_embedding.py).
    /// </summary>
    public static void PrecomputeYarnFrequencies(
        Span<float> invFreq,
        int dim,
        float freqBase,
        float scalingFactor,
        int originalCtx,
        float betaFast = 32.0f,
        float betaSlow = 1.0f,
        float extrapolationFactor = 1.0f)
    {
        int halfDim = dim / 2;
        float logBase = MathF.Log(freqBase);
        float lowDim = (dim * MathF.Log(originalCtx / (betaFast * 2.0f * MathF.PI))) / (2.0f * logBase);
        float highDim = (dim * MathF.Log(originalCtx / (betaSlow * 2.0f * MathF.PI))) / (2.0f * logBase);

        float low = Math.Max(MathF.Floor(lowDim), 0.0f);
        float high = Math.Min(MathF.Ceiling(highDim), (float)(dim - 1));
        float invRange = (high > low) ? 1.0f / (high - low) : 1.0f;

        for (int i = 0; i < halfDim; i++)
        {
            float posFreq = MathF.Pow(freqBase, (float)(2 * i) / dim);
            float invFreqExtrap = 1.0f / posFreq;
            float invFreqInterp = 1.0f / (scalingFactor * posFreq);

            float ramp = Math.Clamp((i - low) * invRange, 0.0f, 1.0f);
            float invFreqMask = (1.0f - ramp) * extrapolationFactor;
            float yarnFreq = invFreqInterp * (1.0f - invFreqMask) + invFreqExtrap * invFreqMask;
            invFreq[i] = yarnFreq;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> FastExp512(Vector512<float> x)
    {
        // Range-reduced exp(x) = exp(r) * 2^t with degree-5 minimax polynomial on [-ln2/2, ln2/2].
        // Clamped to [-88, 88] to guarantee zero NaN/Inf.
        x = Avx512F.Max(Vector512.Create(-88.0f), Avx512F.Min(Vector512.Create(88.0f), x));
        var log2e = Vector512.Create(1.4426950408889634f);
        var ln2Hi = Vector512.Create(0.693145751953125f);
        var ln2Lo = Vector512.Create(1.428606765330187e-6f);
        var t = Avx512F.RoundScale(x * log2e, 0x08); // _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
        var r = Avx512F.FusedMultiplyAddNegated(t, ln2Hi, x);
        r = Avx512F.FusedMultiplyAddNegated(t, ln2Lo, r);
        var p = Vector512.Create(0.0083333333f);
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(0.0416666667f));
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(0.1666666667f));
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(0.5f));
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(1.0f));
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(1.0f));
        return Avx512F.Scale(p, t);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> FastExp256(Vector256<float> x)
    {
        x = Avx.Max(Vector256.Create(-88.0f), Avx.Min(Vector256.Create(88.0f), x));
        var log2e = Vector256.Create(1.4426950408889634f);
        var ln2Hi = Vector256.Create(0.693145751953125f);
        var ln2Lo = Vector256.Create(1.428606765330187e-6f);
        var t = Avx.RoundToNearestInteger(x * log2e);
        var r = Fma.IsSupported
            ? Fma.MultiplyAddNegated(t, ln2Lo, Fma.MultiplyAddNegated(t, ln2Hi, x))
            : (x - t * ln2Hi) - t * ln2Lo;
        var p = Vector256.Create(0.0083333333f);
        p = Fma.IsSupported ? Fma.MultiplyAdd(p, r, Vector256.Create(0.0416666667f)) : p * r + Vector256.Create(0.0416666667f);
        p = Fma.IsSupported ? Fma.MultiplyAdd(p, r, Vector256.Create(0.1666666667f)) : p * r + Vector256.Create(0.1666666667f);
        p = Fma.IsSupported ? Fma.MultiplyAdd(p, r, Vector256.Create(0.5f)) : p * r + Vector256.Create(0.5f);
        p = Fma.IsSupported ? Fma.MultiplyAdd(p, r, Vector256.Create(1.0f)) : p * r + Vector256.Create(1.0f);
        p = Fma.IsSupported ? Fma.MultiplyAdd(p, r, Vector256.Create(1.0f)) : p * r + Vector256.Create(1.0f);
        // Scale by 2^t via IEEE-754 exponent bias (t in [-127, 127] after clamp [-88, 88])
        var pow2t = Avx2.ShiftLeftLogical(Avx.ConvertToVector256Int32(t) + Vector256.Create(127), 23).AsSingle();
        return p * pow2t;
    }

    /// <summary>
    /// SwiGLU activation function: dst[i] = SiLU(gate[i]) * up[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SwiGLU(float* gate, float* up, float* dst, int size)
    {
        int i = 0;
        if (Avx512F.IsSupported && size >= 16)
        {
            var one = Vector512.Create(1.0f);
            var zero = Vector512<float>.Zero;
            int limit = size - 16;
            for (; i <= limit; i += 16)
            {
                var g = Vector512.Load(gate + i);
                var u = Vector512.Load(up + i);
                var silu = g / (one + FastExp512(zero - g));
                (silu * u).Store(dst + i);
            }
        }
        if (Avx2.IsSupported && i <= size - 8)
        {
            var one = Vector256.Create(1.0f);
            var zero = Vector256<float>.Zero;
            int limit = size - 8;
            for (; i <= limit; i += 8)
            {
                var g = Vector256.Load(gate + i);
                var u = Vector256.Load(up + i);
                var silu = g / (one + FastExp256(zero - g));
                (silu * u).Store(dst + i);
            }
        }
        for (; i < size; i++)
        {
            float g = gate[i];
            float silu = g / (1.0f + MathF.Exp(-g));
            dst[i] = silu * up[i];
        }
    }

    /// <summary>
    /// OpenAI gpt-oss clamped SwiGLU activation:
    /// gate = min(gate, limit); up = clamp(up, -limit, limit);
    /// dst[i] = (gate / (1 + exp(-gate * alpha))) * (1 + up)
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SwiGLUOai(float* gate, float* up, float* dst, int size, float alpha = 1.702f, float limit = 7.0f)
    {
        int i = 0;
        if (Avx512F.IsSupported && size >= 16)
        {
            var one = Vector512.Create(1.0f);
            var vAlpha = Vector512.Create(-alpha);
            var vLimit = Vector512.Create(limit);
            var vNegLimit = Vector512.Create(-limit);
            int vecLimit = size - 16;
            for (; i <= vecLimit; i += 16)
            {
                var g = Avx512F.Min(Vector512.Load(gate + i), vLimit);
                var u = Avx512F.Max(vNegLimit, Avx512F.Min(vLimit, Vector512.Load(up + i)));
                var glu = g / (one + FastExp512(g * vAlpha));
                (glu * (one + u)).Store(dst + i);
            }
        }
        if (Avx2.IsSupported && i <= size - 8)
        {
            var one = Vector256.Create(1.0f);
            var vAlpha = Vector256.Create(-alpha);
            var vLimit = Vector256.Create(limit);
            var vNegLimit = Vector256.Create(-limit);
            int vecLimit = size - 8;
            for (; i <= vecLimit; i += 8)
            {
                var g = Avx.Min(Vector256.Load(gate + i), vLimit);
                var u = Avx.Max(vNegLimit, Avx.Min(vLimit, Vector256.Load(up + i)));
                var glu = g / (one + FastExp256(g * vAlpha));
                (glu * (one + u)).Store(dst + i);
            }
        }
        for (; i < size; i++)
        {
            float g = MathF.Min(gate[i], limit);
            float u = Math.Clamp(up[i], -limit, limit);
            float glu = g / (1.0f + MathF.Exp(-g * alpha));
            dst[i] = glu * (1.0f + u);
        }
    }

    /// <summary>
    /// Computes GeLU approximation: x / (1 + exp(-1.5957691216 * x * (1 + 0.044715 * x^2)))
    /// Mathematically identical to 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) but eliminates transcendental tanh.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Gelu(float x)
    {
        float z = -1.5957691216f * x * (1.0f + 0.044715f * x * x);
        return z > 15.0f ? 0.0f : (z < -15.0f ? x : (x / (1.0f + MathF.Exp(z))));
    }

    /// <summary>
    /// GeLU-GLU activation function used by Gemma: dst[i] = GeLU(gate[i]) * up[i]
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GeluGLU(float* gate, float* up, float* dst, int size)
    {
        for (int i = 0; i < size; i++)
        {
            float g = gate[i];
            float z = -1.5957691216f * g * (1.0f + 0.044715f * g * g);
            float gelu = z > 15.0f ? 0.0f : (z < -15.0f ? g : (g / (1.0f + MathF.Exp(z))));
            dst[i] = gelu * up[i];
        }
    }

    /// <summary>
    /// Scales vector x by a scalar and elementwise multiplies by an optional scale vector: dst[i] = x[i] * scalar * (scaleVec != null ? scaleVec[i] : 1.0f)
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ScaleAndMul(float* x, float* scaleVec, float scalar, float* dst, int size)
    {
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var vScalar = Vector256.Create(scalar);
            int vecLimit = size - 8;
            for (; i <= vecLimit; i += 8)
            {
                var vx = Vector256.Load(x + i);
                var vs = scaleVec != null ? Vector256.Load(scaleVec + i) : Vector256<float>.One;
                (vx * vScalar * vs).Store(dst + i);
            }
        }
        for (; i < size; i++)
        {
            dst[i] = x[i] * scalar * (scaleVec != null ? scaleVec[i] : 1.0f);
        }
    }

    /// <summary>
    /// Applies tanh softcapping to logits: logits[i] = cap * tanh(logits[i] / cap)
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SoftcapLogits(float* logits, int size, float cap)
    {
        if (cap <= 0f) return;
        float invCap = 1.0f / cap;
        for (int i = 0; i < size; i++)
        {
            logits[i] = cap * MathF.Tanh(logits[i] * invCap);
        }
    }

    /// <summary>
    /// In-place numerically stable Softmax over a vector of logits with optional attention sink logit.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Softmax(float* x, int size, float? sinkLogit = null)
    {
        if (size <= 0) return;

        float maxVal = x[0];
        for (int i = 1; i < size; i++)
        {
            if (x[i] > maxVal) maxVal = x[i];
        }
        if (sinkLogit.HasValue && sinkLogit.Value > maxVal)
        {
            maxVal = sinkLogit.Value;
        }

        float sumExp = sinkLogit.HasValue ? MathF.Exp(sinkLogit.Value - maxVal) : 0f;
        for (int i = 0; i < size; i++)
        {
            float expVal = MathF.Exp(x[i] - maxVal);
            x[i] = expVal;
            sumExp += expVal;
        }

        float invSum = 1.0f / sumExp;
        for (int i = 0; i < size; i++)
        {
            x[i] *= invSum;
        }
    }

    /// <summary>
    /// Vectorized fused multiply-add: dst[i] += src[i] * weight using AVX-512 / AVX2 / SIMD.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecAddWeighted(float* src, float* dst, float weight, int size)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated)
        {
            var vW = Vector512.Create(weight);
            int vecLimit = size - 16;
            for (; i <= vecLimit; i += 16)
            {
                var vs = Vector512.Load(src + i);
                var vd = Vector512.Load(dst + i);
                (vd + vs * vW).Store(dst + i);
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            var vW = Vector256.Create(weight);
            int vecLimit = size - 8;
            for (; i <= vecLimit; i += 8)
            {
                var vs = Vector256.Load(src + i);
                var vd = Vector256.Load(dst + i);
                (vd + vs * vW).Store(dst + i);
            }
        }
        for (; i < size; i++)
        {
            dst[i] += src[i] * weight;
        }
    }

    /// <summary>
    /// Vectorized vector addition: dst[i] += src[i] using AVX-512 / AVX2 / SIMD.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void VecAdd(float* src, float* dst, int size)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated)
        {
            int vecLimit = size - 16;
            for (; i <= vecLimit; i += 16)
            {
                var vs = Vector512.Load(src + i);
                var vd = Vector512.Load(dst + i);
                (vd + vs).Store(dst + i);
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            int vecLimit = size - 8;
            for (; i <= vecLimit; i += 8)
            {
                var vs = Vector256.Load(src + i);
                var vd = Vector256.Load(dst + i);
                (vd + vs).Store(dst + i);
            }
        }
        for (; i < size; i++)
        {
            dst[i] += src[i];
        }
    }
}
