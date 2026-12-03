namespace Glacier.Inference.Kronos;

using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Glacier.Inference.Format;

/// <summary>
/// Shared causal Transformer block (RMSNorm + multi-head self-attention with bias &amp; NEOX RoPE + SwiGLU FFN)
/// used by both <see cref="KronosTokenizerModel"/> and <see cref="KronosTransformerModel"/>.
/// Supports batched causal prefill and prefix-shared KV-cached incremental decoding.
/// </summary>
internal sealed class KronosTransformerBlock
{
    public int DModel { get; }
    public int NHeads { get; }
    public int HeadDim { get; }
    public int FfDim { get; }

    private readonly float[] _norm1W;
    private readonly float[] _norm2W;
    private readonly KronosLinear _qProj, _kProj, _vProj, _outProj;
    private readonly KronosLinear _w1, _w2, _w3;
    private readonly float[] _invFreq;

    public KronosTransformerBlock(
        SafetensorsFile sf,
        string prefix,
        int dModel,
        int nHeads,
        int ffDim,
        KronosQuantMode quant)
    {
        DModel = dModel;
        NHeads = nHeads;
        HeadDim = dModel / nHeads;
        FfDim = ffDim;

        _norm1W = KronosSafetensorsHelper.ReadF32(sf, $"{prefix}.norm1.weight");
        _norm2W = KronosSafetensorsHelper.ReadF32(sf, $"{prefix}.norm2.weight");
        _qProj = KronosSafetensorsHelper.LoadLinear(sf, $"{prefix}.self_attn.q_proj", hasBias: true, quant);
        _kProj = KronosSafetensorsHelper.LoadLinear(sf, $"{prefix}.self_attn.k_proj", hasBias: true, quant);
        _vProj = KronosSafetensorsHelper.LoadLinear(sf, $"{prefix}.self_attn.v_proj", hasBias: true, quant);
        _outProj = KronosSafetensorsHelper.LoadLinear(sf, $"{prefix}.self_attn.out_proj", hasBias: true, quant);
        _w1 = KronosSafetensorsHelper.LoadLinear(sf, $"{prefix}.ffn.w1", hasBias: false, quant);
        _w2 = KronosSafetensorsHelper.LoadLinear(sf, $"{prefix}.ffn.w2", hasBias: false, quant);
        _w3 = KronosSafetensorsHelper.LoadLinear(sf, $"{prefix}.ffn.w3", hasBias: false, quant);
        _invFreq = sf.ContainsTensor($"{prefix}.self_attn.rotary.inv_freq")
            ? KronosSafetensorsHelper.ReadF32(sf, $"{prefix}.self_attn.rotary.inv_freq")
            : KronosSafetensorsHelper.ComputeInvFreq(HeadDim);
    }

    /// <summary>
    /// Runs a causal batched pass over <paramref name="seqLen"/> tokens in-place on <paramref name="x"/>,
    /// optionally writing K/V projections (post-RoPE on K) into <paramref name="kOut"/> / <paramref name="vOut"/>.
    /// </summary>
    public void ForwardCausalBatch(Span<float> x, int seqLen, Span<float> kOut = default, Span<float> vOut = default)
    {
        int d = DModel, nh = NHeads, hd = HeadDim, ff = FfDim;
        float scale = 1.0f / MathF.Sqrt(hd);

        var norm = new float[seqLen * d];
        var q = new float[seqLen * d];
        var k = kOut.Length >= seqLen * d ? kOut : new float[seqLen * d];
        var v = vOut.Length >= seqLen * d ? vOut : new float[seqLen * d];
        var attnOut = new float[seqLen * d];
        var projOut = new float[seqLen * d];
        var h1 = new float[seqLen * ff];
        var h3 = new float[seqLen * ff];

        for (int t = 0; t < seqLen; t++)
            KronosSafetensorsHelper.RmsNorm(x.Slice(t * d, d), _norm1W, norm.AsSpan(t * d, d));

        _qProj.ForwardBatch(norm, seqLen, q);
        _kProj.ForwardBatch(norm, seqLen, k);
        _vProj.ForwardBatch(norm, seqLen, v);

        for (int t = 0; t < seqLen; t++)
        {
            KronosSafetensorsHelper.ApplyNeoxRoPE(q.AsSpan(t * d, d), nh, hd, t, _invFreq);
            KronosSafetensorsHelper.ApplyNeoxRoPE(k.Slice(t * d, d), nh, hd, t, _invFreq);
        }

        // Causal SDPA per query token and head
        var scores = new float[seqLen];
        for (int t = 0; t < seqLen; t++)
        {
            for (int h = 0; h < nh; h++)
            {
                int qhOff = t * d + h * hd;
                Span<float> qHead = q.AsSpan(qhOff, hd);
                float maxS = float.NegativeInfinity;
                for (int s = 0; s <= t; s++)
                {
                    float dot = DotSpan(qHead, k.Slice(s * d + h * hd, hd)) * scale;
                    scores[s] = dot;
                    if (dot > maxS) maxS = dot;
                }
                double sum = 0.0;
                for (int s = 0; s <= t; s++)
                {
                    float e = MathF.Exp(scores[s] - maxS);
                    scores[s] = e;
                    sum += e;
                }
                float invSum = (float)(1.0 / sum);
                Span<float> dst = attnOut.AsSpan(t * d + h * hd, hd);
                dst.Clear();
                for (int s = 0; s <= t; s++)
                {
                    float w = scores[s] * invSum;
                    AxpySpan(w, v.Slice(s * d + h * hd, hd), dst);
                }
            }
        }

        _outProj.ForwardBatch(attnOut, seqLen, projOut);
        for (int i = 0; i < seqLen * d; i++) x[i] += projOut[i];

        for (int t = 0; t < seqLen; t++)
            KronosSafetensorsHelper.RmsNorm(x.Slice(t * d, d), _norm2W, norm.AsSpan(t * d, d));

        _w1.ForwardBatch(norm, seqLen, h1);
        _w3.ForwardBatch(norm, seqLen, h3);
        for (int i = 0; i < seqLen * ff; i++)
        {
            float g = h1[i];
            h1[i] = (g / (1.0f + MathF.Exp(-g))) * h3[i];
        }
        _w2.ForwardBatch(h1, seqLen, projOut);
        for (int i = 0; i < seqLen * d; i++) x[i] += projOut[i];
    }

    /// <summary>
    /// Incremental KV-cached single-step forward pass supporting a read-only shared prefix plus mutable path suffix.
    /// </summary>
    public void ForwardStepWithPrefixCache(
        Span<float> x,
        int pos,
        ReadOnlySpan<float> kPrefix,
        ReadOnlySpan<float> vPrefix,
        int prefixLen,
        Span<float> kSuffix,
        Span<float> vSuffix,
        int suffixSlot,
        Span<float> scratch)
    {
        int d = DModel, nh = NHeads, hd = HeadDim, ff = FfDim;
        float scale = 1.0f / MathF.Sqrt(hd);
        int blkCountMax = Math.Max(d, ff) >> 5;

        // Scratch layout: [norm: d][q: d][k: d][v: d][attnOut: d][proj: d][h1: ff][h3: ff][scores: pos+1][qScales: blkMax] + byte scratch
        Span<float> norm = scratch.Slice(0, d);
        Span<float> q = scratch.Slice(d, d);
        Span<float> k = scratch.Slice(2 * d, d);
        Span<float> v = scratch.Slice(3 * d, d);
        Span<float> attnOut = scratch.Slice(4 * d, d);
        Span<float> proj = scratch.Slice(5 * d, d);
        Span<float> h1 = scratch.Slice(6 * d, ff);
        Span<float> h3 = scratch.Slice(6 * d + ff, ff);
        Span<float> scores = scratch.Slice(6 * d + 2 * ff, pos + 1);
        Span<float> qScales = scratch.Slice(6 * d + 2 * ff + pos + 1, blkCountMax);
        Span<sbyte> qBytes = System.Runtime.InteropServices.MemoryMarshal.Cast<float, sbyte>(
            scratch.Slice(6 * d + 2 * ff + pos + 1 + blkCountMax));

        KronosSafetensorsHelper.RmsNorm(x, _norm1W, norm);
        _qProj.ForwardVec(norm, q, qBytes, qScales);
        _kProj.ForwardVec(norm, k, qBytes, qScales);
        _vProj.ForwardVec(norm, v, qBytes, qScales);

        KronosSafetensorsHelper.ApplyNeoxRoPE(q, nh, hd, pos, _invFreq);
        KronosSafetensorsHelper.ApplyNeoxRoPE(k, nh, hd, pos, _invFreq);

        k.CopyTo(kSuffix.Slice(suffixSlot * d, d));
        v.CopyTo(vSuffix.Slice(suffixSlot * d, d));

        for (int h = 0; h < nh; h++)
        {
            int hOff = h * hd;
            Span<float> qHead = q.Slice(hOff, hd);
            float maxS = float.NegativeInfinity;

            int pLim = Math.Min(prefixLen, pos + 1);
            for (int s = 0; s < pLim; s++)
            {
                float dot = DotSpan(qHead, kPrefix.Slice(s * d + hOff, hd)) * scale;
                scores[s] = dot;
                if (dot > maxS) maxS = dot;
            }
            for (int s = pLim; s <= pos; s++)
            {
                int slot = s - prefixLen;
                float dot = DotSpan(qHead, kSuffix.Slice(slot * d + hOff, hd)) * scale;
                scores[s] = dot;
                if (dot > maxS) maxS = dot;
            }

            double sum = 0.0;
            for (int s = 0; s <= pos; s++)
            {
                float e = MathF.Exp(scores[s] - maxS);
                scores[s] = e;
                sum += e;
            }
            float invSum = (float)(1.0 / sum);
            Span<float> dst = attnOut.Slice(hOff, hd);
            dst.Clear();
            for (int s = 0; s < pLim; s++)
                AxpySpan(scores[s] * invSum, vPrefix.Slice(s * d + hOff, hd), dst);
            for (int s = pLim; s <= pos; s++)
                AxpySpan(scores[s] * invSum, vSuffix.Slice((s - prefixLen) * d + hOff, hd), dst);
        }

        _outProj.ForwardVec(attnOut, proj, qBytes, qScales);
        for (int i = 0; i < d; i++) x[i] += proj[i];

        KronosSafetensorsHelper.RmsNorm(x, _norm2W, norm);
        _w1.ForwardVec(norm, h1, qBytes, qScales);
        _w3.ForwardVec(norm, h3, qBytes, qScales);
        for (int i = 0; i < ff; i++)
        {
            float g = h1[i];
            h1[i] = (g / (1.0f + MathF.Exp(-g))) * h3[i];
        }
        _w2.ForwardVec(h1, proj, qBytes, qScales);
        for (int i = 0; i < d; i++) x[i] += proj[i];
    }

    public int RequiredStepScratchFloats(int maxSeqLen)
    {
        int d = DModel, ff = FfDim;
        int maxCols = Math.Max(d, ff);
        return 6 * d + 2 * ff + maxSeqLen + (maxCols >> 5) + ((maxCols + 3) / 4) + 16;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe float DotSpan(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = a.Length;
        fixed (float* pa = a, pb = b)
        {
            int i = 0;
            float sum = 0f;
            if (Avx2.IsSupported && Fma.IsSupported && len >= 16)
            {
                Vector256<float> acc0 = Vector256<float>.Zero;
                Vector256<float> acc1 = Vector256<float>.Zero;
                for (; i + 16 <= len; i += 16)
                {
                    acc0 = Fma.MultiplyAdd(Avx.LoadVector256(pa + i), Avx.LoadVector256(pb + i), acc0);
                    acc1 = Fma.MultiplyAdd(Avx.LoadVector256(pa + i + 8), Avx.LoadVector256(pb + i + 8), acc1);
                }
                acc0 = Avx.Add(acc0, acc1);
                Vector128<float> lo = Avx.Add(acc0.GetLower(), acc0.GetUpper());
                lo = Sse.Add(lo, Sse.MoveHighToLow(lo, lo));
                lo = Sse.AddScalar(lo, Sse.Shuffle(lo, lo, 0x55));
                sum += lo.ToScalar();
            }
            for (; i < len; i++) sum += pa[i] * pb[i];
            return sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe void AxpySpan(float w, ReadOnlySpan<float> src, Span<float> dst)
    {
        int len = src.Length;
        fixed (float* ps = src, pd = dst)
        {
            int i = 0;
            if (Avx2.IsSupported && Fma.IsSupported && len >= 8)
            {
                Vector256<float> vw = Vector256.Create(w);
                for (; i + 8 <= len; i += 8)
                {
                    Vector256<float> cur = Avx.LoadVector256(pd + i);
                    Avx.Store(pd + i, Fma.MultiplyAdd(vw, Avx.LoadVector256(ps + i), cur));
                }
            }
            for (; i < len; i++) pd[i] += w * ps[i];
        }
    }
}

/// <summary>
/// Pure C# <c>KronosTokenizer</c> implementing causal transformer encoder/decoder and BSQ <c>(s1, s2)</c> quantization.
/// </summary>
public sealed class KronosTokenizerModel : IDisposable
{
    public KronosTokenizerConfig Config { get; }
    private readonly KronosLinear _embed;
    private readonly KronosLinear _quantEmbed;
    private readonly KronosLinear _postQuantEmbed;
    private readonly KronosLinear _head;
    private readonly KronosTransformerBlock[] _encoder;
    private readonly KronosTransformerBlock[] _decoder;

    private KronosTokenizerModel(
        KronosTokenizerConfig cfg,
        KronosLinear embed,
        KronosLinear quantEmbed,
        KronosLinear postQuantEmbed,
        KronosLinear head,
        KronosTransformerBlock[] encoder,
        KronosTransformerBlock[] decoder)
    {
        Config = cfg;
        _embed = embed;
        _quantEmbed = quantEmbed;
        _postQuantEmbed = postQuantEmbed;
        _head = head;
        _encoder = encoder;
        _decoder = decoder;
    }

    public static KronosTokenizerModel Load(string tokenizerDir, KronosQuantMode quant = KronosQuantMode.Fp32)
    {
        string cfgPath = Path.Combine(tokenizerDir, "config.json");
        string stPath = Path.Combine(tokenizerDir, "model.safetensors");
        var cfg = KronosTokenizerConfig.Load(cfgPath);
        using var sf = SafetensorsFile.Open(stPath);

        // Input / bottleneck / output dims (6 and 20) stay FP32; internal transformer projections respect quant.
        var embed = KronosSafetensorsHelper.LoadLinear(sf, "embed", hasBias: true, KronosQuantMode.Fp32);
        var quantEmbed = KronosSafetensorsHelper.LoadLinear(sf, "quant_embed", hasBias: true, quant);
        var postQuantEmbed = KronosSafetensorsHelper.LoadLinear(sf, "post_quant_embed", hasBias: true, KronosQuantMode.Fp32);
        var head = KronosSafetensorsHelper.LoadLinear(sf, "head", hasBias: true, quant);

        var encoder = new KronosTransformerBlock[cfg.EncoderBlockCount];
        for (int i = 0; i < encoder.Length; i++)
            encoder[i] = new KronosTransformerBlock(sf, $"encoder.{i}", cfg.DModel, cfg.NHeads, cfg.FfDim, quant);

        var decoder = new KronosTransformerBlock[cfg.DecoderBlockCount];
        for (int i = 0; i < decoder.Length; i++)
            decoder[i] = new KronosTransformerBlock(sf, $"decoder.{i}", cfg.DModel, cfg.NHeads, cfg.FfDim, quant);

        return new KronosTokenizerModel(cfg, embed, quantEmbed, postQuantEmbed, head, encoder, decoder);
    }

    /// <summary>
    /// Encodes normalized <c>[seqLen, DIn]</c> bars into BSQ <c>(s1, s2)</c> index sequences (with <c>half = true</c>).
    /// </summary>
    public void Encode(ReadOnlySpan<float> normalizedX, int seqLen, Span<int> s1Out, Span<int> s2Out)
    {
        int d = Config.DModel;
        int cb = Config.CodebookDim;
        var hidden = new float[seqLen * d];
        _embed.ForwardBatch(normalizedX, seqLen, hidden);
        for (int i = 0; i < _encoder.Length; i++)
            _encoder[i].ForwardCausalBatch(hidden, seqLen);

        var z = new float[seqLen * cb];
        _quantEmbed.ForwardBatch(hidden, seqLen, z);

        int s1Bits = Config.S1Bits;
        int s2Bits = Config.S2Bits;
        for (int t = 0; t < seqLen; t++)
        {
            // Note: since L2 normalize only multiplies by positive norm^-1, bit >= 0 is invariant.
            int off = t * cb;
            double normSq = 0.0;
            for (int k = 0; k < cb; k++) normSq += (double)z[off + k] * z[off + k];
            float invNorm = normSq > 0.0 ? (float)(1.0 / Math.Sqrt(normSq)) : 0f;

            int s1 = 0;
            for (int k = 0; k < s1Bits; k++)
            {
                float v = z[off + k] * invNorm;
                if (v > 0f) s1 |= (1 << k);
            }
            int s2 = 0;
            for (int k = 0; k < s2Bits; k++)
            {
                float v = z[off + s1Bits + k] * invNorm;
                if (v > 0f) s2 |= (1 << k);
            }
            s1Out[t] = s1;
            s2Out[t] = s2;
        }
    }

    /// <summary>
    /// Decodes a prefix sequence with KV caching and returns pre-filled K/V prefix tensors for each decoder layer
    /// so subsequent forecast-step decodes across K Monte Carlo paths share the history computation.
    /// </summary>
    internal DecoderPrefixState PrefillDecoderPrefix(ReadOnlySpan<int> s1Ids, ReadOnlySpan<int> s2Ids, int seqLen)
    {
        int d = Config.DModel;
        var hidden = new float[seqLen * d];
        EmbedHalfBits(s1Ids, s2Ids, seqLen, hidden);

        int nL = _decoder.Length;
        var kPrefix = new float[nL][];
        var vPrefix = new float[nL][];
        for (int l = 0; l < nL; l++)
        {
            kPrefix[l] = new float[seqLen * d];
            vPrefix[l] = new float[seqLen * d];
            _decoder[l].ForwardCausalBatch(hidden, seqLen, kPrefix[l], vPrefix[l]);
        }
        return new DecoderPrefixState(seqLen, d, kPrefix, vPrefix);
    }

    /// <summary>
    /// Incrementally decodes only the <paramref name="predLen"/> forecast tokens appended after a shared prefix.
    /// Mathematically identical to running full causal decoding on <c>[prefix .. prefix+predLen)</c>.
    /// </summary>
    internal void DecodeForecastWithPrefix(
        DecoderPrefixState prefixState,
        ReadOnlySpan<int> predS1,
        ReadOnlySpan<int> predS2,
        int predLen,
        Span<float> outOhlcva)
    {
        int d = Config.DModel;
        int dIn = Config.DIn;
        int nL = _decoder.Length;
        int maxTotal = prefixState.PrefixLen + predLen;
        int maxScratch = 0;
        for (int l = 0; l < nL; l++)
            maxScratch = Math.Max(maxScratch, _decoder[l].RequiredStepScratchFloats(maxTotal));

        var hidden = new float[predLen * d];
        EmbedHalfBits(predS1, predS2, predLen, hidden);

        var kSuffix = new float[nL][];
        var vSuffix = new float[nL][];
        for (int l = 0; l < nL; l++)
        {
            kSuffix[l] = new float[predLen * d];
            vSuffix[l] = new float[predLen * d];
        }
        var scratch = new float[maxScratch];
        Span<float> xStep = stackalloc float[d];

        for (int t = 0; t < predLen; t++)
        {
            int pos = prefixState.PrefixLen + t;
            hidden.AsSpan(t * d, d).CopyTo(xStep);
            for (int l = 0; l < nL; l++)
            {
                _decoder[l].ForwardStepWithPrefixCache(
                    xStep, pos,
                    prefixState.K[l], prefixState.V[l], prefixState.PrefixLen,
                    kSuffix[l], vSuffix[l], t,
                    scratch);
            }
            _head.ForwardVec(xStep, outOhlcva.Slice(t * dIn, dIn));
        }
    }

    /// <summary>
    /// Full uncached causal decode matching PyTorch <c>tokenizer.decode([s1, s2], half=True)</c>.
    /// </summary>
    public void DecodeFull(ReadOnlySpan<int> s1Ids, ReadOnlySpan<int> s2Ids, int seqLen, Span<float> outOhlcva)
    {
        int d = Config.DModel;
        var hidden = new float[seqLen * d];
        EmbedHalfBits(s1Ids, s2Ids, seqLen, hidden);
        for (int l = 0; l < _decoder.Length; l++)
            _decoder[l].ForwardCausalBatch(hidden, seqLen);
        _head.ForwardBatch(hidden, seqLen, outOhlcva);
    }

    private void EmbedHalfBits(ReadOnlySpan<int> s1Ids, ReadOnlySpan<int> s2Ids, int seqLen, Span<float> outHidden)
    {
        int cb = Config.CodebookDim;
        int s1Bits = Config.S1Bits;
        int s2Bits = Config.S2Bits;
        float qScale = 1.0f / MathF.Sqrt(cb);
        var bits = new float[seqLen * cb];
        for (int t = 0; t < seqLen; t++)
        {
            int off = t * cb;
            int id1 = s1Ids[t];
            int id2 = s2Ids[t];
            for (int k = 0; k < s1Bits; k++)
                bits[off + k] = (((id1 >> k) & 1) != 0 ? 1.0f : -1.0f) * qScale;
            for (int k = 0; k < s2Bits; k++)
                bits[off + s1Bits + k] = (((id2 >> k) & 1) != 0 ? 1.0f : -1.0f) * qScale;
        }
        _postQuantEmbed.ForwardBatch(bits, seqLen, outHidden);
    }

    public void Dispose() { }

    internal sealed record DecoderPrefixState(int PrefixLen, int DModel, float[][] K, float[][] V);
}
