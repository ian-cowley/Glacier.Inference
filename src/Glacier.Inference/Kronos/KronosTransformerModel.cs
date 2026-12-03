namespace Glacier.Inference.Kronos;

using System;
using System.IO;
using System.Runtime.CompilerServices;
using Glacier.Inference.Format;

/// <summary>
/// Pure C# <c>Kronos</c> hierarchical financial foundation model (<c>NeoQuasar/Kronos-base</c>)
/// with prefix-shared KV caching and exact <c>DependencyAwareLayer</c> cross-attention.
/// </summary>
public sealed class KronosTransformerModel : IDisposable
{
    public KronosModelConfig Config { get; }

    private readonly float[] _embS1;       // [VocabS1, DModel]
    private readonly float[] _embS2;       // [VocabS2, DModel]
    private readonly float _sqrtDModel;
    private readonly KronosLinear _fusionProj; // [DModel, 2*DModel] + bias

    private readonly float[] _minuteEmb;   // [60, DModel]
    private readonly float[] _hourEmb;     // [24, DModel]
    private readonly float[] _weekdayEmb;  // [7, DModel]
    private readonly float[] _dayEmb;      // [32, DModel]
    private readonly float[] _monthEmb;    // [13, DModel]

    private readonly KronosTransformerBlock[] _blocks;
    private readonly float[] _finalNormW;  // [DModel]
    private readonly KronosLinear _projS1; // [VocabS1, DModel] + bias
    private readonly KronosLinear _projS2; // [VocabS2, DModel] + bias

    // DependencyAwareLayer (cross-attention over context, query = emb_s1(s1) without sqrt(d_model))
    private readonly KronosLinear _depQProj, _depKProj, _depVProj, _depOutProj;
    private readonly float[] _depNormW;

    private KronosTransformerModel(
        KronosModelConfig cfg,
        float[] embS1,
        float[] embS2,
        KronosLinear fusionProj,
        float[] minuteEmb,
        float[] hourEmb,
        float[] weekdayEmb,
        float[] dayEmb,
        float[] monthEmb,
        KronosTransformerBlock[] blocks,
        float[] finalNormW,
        KronosLinear projS1,
        KronosLinear projS2,
        KronosLinear depQProj,
        KronosLinear depKProj,
        KronosLinear depVProj,
        KronosLinear depOutProj,
        float[] depNormW)
    {
        Config = cfg;
        _embS1 = embS1;
        _embS2 = embS2;
        _sqrtDModel = MathF.Sqrt(cfg.DModel);
        _fusionProj = fusionProj;
        _minuteEmb = minuteEmb;
        _hourEmb = hourEmb;
        _weekdayEmb = weekdayEmb;
        _dayEmb = dayEmb;
        _monthEmb = monthEmb;
        _blocks = blocks;
        _finalNormW = finalNormW;
        _projS1 = projS1;
        _projS2 = projS2;
        _depQProj = depQProj;
        _depKProj = depKProj;
        _depVProj = depVProj;
        _depOutProj = depOutProj;
        _depNormW = depNormW;
    }

    public static KronosTransformerModel Load(string modelDir, KronosQuantMode quant = KronosQuantMode.Fp32)
    {
        string cfgPath = Path.Combine(modelDir, "config.json");
        string stPath = Path.Combine(modelDir, "model.safetensors");
        var cfg = KronosModelConfig.Load(cfgPath);
        using var sf = SafetensorsFile.Open(stPath);

        float[] embS1 = KronosSafetensorsHelper.ReadF32(sf, "embedding.emb_s1.weight");
        float[] embS2 = KronosSafetensorsHelper.ReadF32(sf, "embedding.emb_s2.weight");
        var fusionProj = KronosSafetensorsHelper.LoadLinear(sf, "embedding.fusion_proj", hasBias: true, quant);

        float[] minuteEmb = KronosSafetensorsHelper.ReadF32(sf, "time_emb.minute_embed.weight");
        float[] hourEmb = KronosSafetensorsHelper.ReadF32(sf, "time_emb.hour_embed.weight");
        float[] weekdayEmb = KronosSafetensorsHelper.ReadF32(sf, "time_emb.weekday_embed.weight");
        float[] dayEmb = KronosSafetensorsHelper.ReadF32(sf, "time_emb.day_embed.weight");
        float[] monthEmb = KronosSafetensorsHelper.ReadF32(sf, "time_emb.month_embed.weight");

        var blocks = new KronosTransformerBlock[cfg.NLayers];
        for (int i = 0; i < cfg.NLayers; i++)
            blocks[i] = new KronosTransformerBlock(sf, $"transformer.{i}", cfg.DModel, cfg.NHeads, cfg.FfDim, quant);

        float[] finalNormW = KronosSafetensorsHelper.ReadF32(sf, "norm.weight");
        var projS1 = KronosSafetensorsHelper.LoadLinear(sf, "head.proj_s1", hasBias: true, quant);
        var projS2 = KronosSafetensorsHelper.LoadLinear(sf, "head.proj_s2", hasBias: true, quant);

        var depQ = KronosSafetensorsHelper.LoadLinear(sf, "dep_layer.cross_attn.q_proj", hasBias: true, quant);
        var depK = KronosSafetensorsHelper.LoadLinear(sf, "dep_layer.cross_attn.k_proj", hasBias: true, quant);
        var depV = KronosSafetensorsHelper.LoadLinear(sf, "dep_layer.cross_attn.v_proj", hasBias: true, quant);
        var depO = KronosSafetensorsHelper.LoadLinear(sf, "dep_layer.cross_attn.out_proj", hasBias: true, quant);
        float[] depNorm = KronosSafetensorsHelper.ReadF32(sf, "dep_layer.norm.weight");

        return new KronosTransformerModel(
            cfg, embS1, embS2, fusionProj,
            minuteEmb, hourEmb, weekdayEmb, dayEmb, monthEmb,
            blocks, finalNormW, projS1, projS2,
            depQ, depK, depV, depO, depNorm);
    }

    /// <summary>
    /// Prefills the shared historical window once and returns cached transformer K/V states + precomputed cross-attention K/V prefix.
    /// </summary>
    internal PrefixState PrefillPrefix(ReadOnlySpan<int> s1Ids, ReadOnlySpan<int> s2Ids, ReadOnlySpan<KronosTimestamp> stamps, int prefixLen)
    {
        int d = Config.DModel;
        int nL = Config.NLayers;
        var x = new float[prefixLen * d];
        EmbedTokensBatch(s1Ids, s2Ids, stamps, prefixLen, x);

        var kPrefix = new float[nL][];
        var vPrefix = new float[nL][];
        for (int l = 0; l < nL; l++)
        {
            kPrefix[l] = new float[prefixLen * d];
            vPrefix[l] = new float[prefixLen * d];
            _blocks[l].ForwardCausalBatch(x, prefixLen, kPrefix[l], vPrefix[l]);
        }

        // Apply final RMSNorm across all prefix tokens so dep_layer has normalized context[0..prefixLen-1].
        var ctxPrefix = new float[prefixLen * d];
        for (int t = 0; t < prefixLen; t++)
            KronosSafetensorsHelper.RmsNorm(x.AsSpan(t * d, d), _finalNormW, ctxPrefix.AsSpan(t * d, d));

        var crossKPrefix = new float[prefixLen * d];
        var crossVPrefix = new float[prefixLen * d];
        _depKProj.ForwardBatch(ctxPrefix, prefixLen, crossKPrefix);
        _depVProj.ForwardBatch(ctxPrefix, prefixLen, crossVPrefix);

        var lastS1Logits = new float[Config.VocabS1];
        _projS1.ForwardVec(ctxPrefix.AsSpan((prefixLen - 1) * d, d), lastS1Logits);

        return new PrefixState(prefixLen, d, kPrefix, vPrefix, crossKPrefix, crossVPrefix, ctxPrefix, lastS1Logits);
    }

    /// <summary>
    /// Full uncached forward pass (used for reference verification and windows exceeding prefix capacity).
    /// Produces <c>s1Logits</c> and <c>ctx</c> for the last token of the sequence.
    /// </summary>
    public void DecodeS1Full(ReadOnlySpan<int> s1Ids, ReadOnlySpan<int> s2Ids, ReadOnlySpan<KronosTimestamp> stamps, int seqLen, Span<float> s1LogitsOut, Span<float> lastContextOut)
    {
        int d = Config.DModel;
        var x = new float[seqLen * d];
        EmbedTokensBatch(s1Ids, s2Ids, stamps, seqLen, x);
        for (int l = 0; l < _blocks.Length; l++)
            _blocks[l].ForwardCausalBatch(x, seqLen);

        Span<float> normLast = stackalloc float[d];
        KronosSafetensorsHelper.RmsNorm(x.AsSpan((seqLen - 1) * d, d), _finalNormW, normLast);
        normLast.CopyTo(lastContextOut);
        _projS1.ForwardVec(normLast, s1LogitsOut);
    }

    /// <summary>
    /// Advances a forked Monte Carlo path by one token <c>(s1Id, s2Id, stamp)</c> at position <paramref name="pos"/>,
    /// appending its K/V state to <paramref name="path"/> and writing normalized <paramref name="contextOut"/> + <paramref name="s1LogitsOut"/>.
    /// </summary>
    internal void DecodeS1Step(
        PrefixState prefix,
        PathState path,
        int s1Id,
        int s2Id,
        KronosTimestamp stamp,
        int pos,
        int suffixSlot,
        Span<float> contextOut,
        Span<float> s1LogitsOut)
    {
        int d = Config.DModel;
        Span<float> x = stackalloc float[d];
        EmbedTokenSingle(s1Id, s2Id, stamp, x);

        for (int l = 0; l < _blocks.Length; l++)
        {
            _blocks[l].ForwardStepWithPrefixCache(
                x, pos,
                prefix.K[l], prefix.V[l], prefix.PrefixLen,
                path.KSuffix[l], path.VSuffix[l], suffixSlot,
                path.BlockScratch);
        }

        KronosSafetensorsHelper.RmsNorm(x, _finalNormW, contextOut);

        int maxCols = Math.Max(d, Math.Max(Config.FfDim, Math.Max(Config.VocabS1, Config.VocabS2)));
        int blkMax = maxCols >> 5;
        Span<float> qScales = path.ProjScales.AsSpan(0, blkMax);
        Span<sbyte> qBytes = path.ProjBytes.AsSpan(0, maxCols);
        _projS1.ForwardVec(contextOut, s1LogitsOut, qBytes, qScales);

        // Append this step's context -> cross_attn K/V into the path's suffix for dep_layer
        Span<float> ckDst = path.CrossKSuffix.AsSpan(suffixSlot * d, d);
        Span<float> cvDst = path.CrossVSuffix.AsSpan(suffixSlot * d, d);
        _depKProj.ForwardVec(contextOut, ckDst, qBytes, qScales);
        _depVProj.ForwardVec(contextOut, cvDst, qBytes, qScales);
    }

    /// <summary>
    /// Exact <c>DependencyAwareLayer</c> + <c>head.proj_s2</c> cross-attention for <c>q_len = 1</c> at step <paramref name="totalContextLen"/>.
    /// Note: per <c>module.py</c>, when <c>q_len == 1</c> RoPE evaluates at <c>t=0</c> (identity for both Q and K)
    /// and <c>sibling_embed = emb_s1(s1Id)</c> without <c>sqrt(d_model)</c> scaling.
    /// </summary>
    internal void DecodeS2WithPrefix(
        PrefixState prefix,
        PathState? path,
        int totalContextLen,
        ReadOnlySpan<float> lastContext,
        int s1Id,
        Span<float> s2LogitsOut)
    {
        int d = Config.DModel;
        int nHeads = Config.CrossHeads;
        int hd = Config.CrossHeadDim;
        float scale = 1.0f / MathF.Sqrt(hd);

        Span<float> q = stackalloc float[d];
        Span<float> attnOut = stackalloc float[d];
        Span<float> projOut = stackalloc float[d];
        Span<float> x2 = stackalloc float[d];
        Span<float> scores = totalContextLen <= 1024 ? stackalloc float[totalContextLen] : new float[totalContextLen];

        int maxCols = Math.Max(d, Math.Max(Config.VocabS1, Config.VocabS2));
        Span<sbyte> qBytes = path != null ? path.ProjBytes : new sbyte[maxCols];
        Span<float> qScales = path != null ? path.ProjScales : new float[maxCols >> 5];

        ReadOnlySpan<float> sibling = _embS1.AsSpan(s1Id * d, d);
        _depQProj.ForwardVec(sibling, q, qBytes, qScales);

        int pLen = Math.Min(prefix.PrefixLen, totalContextLen);
        int sLen = totalContextLen - pLen;

        for (int h = 0; h < nHeads; h++)
        {
            int hOff = h * hd;
            Span<float> qHead = q.Slice(hOff, hd);
            float maxS = float.NegativeInfinity;

            for (int s = 0; s < pLen; s++)
            {
                float dot = KronosTransformerBlock.DotSpan(qHead, prefix.CrossKPrefix.AsSpan(s * d + hOff, hd)) * scale;
                scores[s] = dot;
                if (dot > maxS) maxS = dot;
            }
            for (int j = 0; j < sLen; j++)
            {
                float dot = KronosTransformerBlock.DotSpan(qHead, path!.CrossKSuffix.AsSpan(j * d + hOff, hd)) * scale;
                scores[pLen + j] = dot;
                if (dot > maxS) maxS = dot;
            }

            double sum = 0.0;
            for (int s = 0; s < totalContextLen; s++)
            {
                float e = MathF.Exp(scores[s] - maxS);
                scores[s] = e;
                sum += e;
            }
            float invSum = (float)(1.0 / sum);
            Span<float> dst = attnOut.Slice(hOff, hd);
            dst.Clear();
            for (int s = 0; s < pLen; s++)
                KronosTransformerBlock.AxpySpan(scores[s] * invSum, prefix.CrossVPrefix.AsSpan(s * d + hOff, hd), dst);
            for (int j = 0; j < sLen; j++)
                KronosTransformerBlock.AxpySpan(scores[pLen + j] * invSum, path!.CrossVSuffix.AsSpan(j * d + hOff, hd), dst);
        }

        _depOutProj.ForwardVec(attnOut, projOut, qBytes, qScales);
        for (int i = 0; i < d; i++) x2[i] = lastContext[i] + projOut[i];

        KronosSafetensorsHelper.RmsNorm(x2, _depNormW, x2);
        _projS2.ForwardVec(x2, s2LogitsOut, qBytes, qScales);
    }

    internal PathState CreatePathState(int maxSuffixSteps, int maxTotalSeqLen)
    {
        int nL = Config.NLayers;
        int d = Config.DModel;
        int maxScratch = 0;
        for (int l = 0; l < nL; l++)
            maxScratch = Math.Max(maxScratch, _blocks[l].RequiredStepScratchFloats(maxTotalSeqLen));
        int maxCols = Math.Max(d, Math.Max(Config.FfDim, Math.Max(Config.VocabS1, Config.VocabS2)));

        var kSuf = new float[nL][];
        var vSuf = new float[nL][];
        for (int l = 0; l < nL; l++)
        {
            kSuf[l] = new float[maxSuffixSteps * d];
            vSuf[l] = new float[maxSuffixSteps * d];
        }
        return new PathState(
            kSuf, vSuf,
            new float[maxSuffixSteps * d], new float[maxSuffixSteps * d],
            new float[maxScratch],
            new sbyte[maxCols],
            new float[maxCols >> 5]);
    }

    private void EmbedTokensBatch(ReadOnlySpan<int> s1Ids, ReadOnlySpan<int> s2Ids, ReadOnlySpan<KronosTimestamp> stamps, int seqLen, Span<float> outX)
    {
        int d = Config.DModel;
        var cat = new float[seqLen * d * 2];
        for (int t = 0; t < seqLen; t++)
        {
            int dstOff = t * 2 * d;
            ReadOnlySpan<float> e1 = _embS1.AsSpan(s1Ids[t] * d, d);
            ReadOnlySpan<float> e2 = _embS2.AsSpan(s2Ids[t] * d, d);
            for (int i = 0; i < d; i++)
            {
                cat[dstOff + i] = e1[i] * _sqrtDModel;
                cat[dstOff + d + i] = e2[i] * _sqrtDModel;
            }
        }
        _fusionProj.ForwardBatch(cat, seqLen, outX);
        for (int t = 0; t < seqLen; t++)
            AddTimeEmbedding(stamps[t], outX.Slice(t * d, d));
    }

    private void EmbedTokenSingle(int s1Id, int s2Id, KronosTimestamp stamp, Span<float> outX)
    {
        int d = Config.DModel;
        Span<float> cat = stackalloc float[2 * d];
        ReadOnlySpan<float> e1 = _embS1.AsSpan(s1Id * d, d);
        ReadOnlySpan<float> e2 = _embS2.AsSpan(s2Id * d, d);
        for (int i = 0; i < d; i++)
        {
            cat[i] = e1[i] * _sqrtDModel;
            cat[d + i] = e2[i] * _sqrtDModel;
        }
        _fusionProj.ForwardVec(cat, outX);
        AddTimeEmbedding(stamp, outX);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void AddTimeEmbedding(in KronosTimestamp st, Span<float> dst)
    {
        int d = Config.DModel;
        ReadOnlySpan<float> m = _minuteEmb.AsSpan(st.Minute * d, d);
        ReadOnlySpan<float> h = _hourEmb.AsSpan(st.Hour * d, d);
        ReadOnlySpan<float> w = _weekdayEmb.AsSpan(st.Weekday * d, d);
        ReadOnlySpan<float> dy = _dayEmb.AsSpan(st.Day * d, d);
        ReadOnlySpan<float> mo = _monthEmb.AsSpan(st.Month * d, d);
        for (int i = 0; i < d; i++)
            dst[i] += m[i] + h[i] + w[i] + dy[i] + mo[i];
    }

    public void Dispose() { }

    internal sealed record PrefixState(
        int PrefixLen,
        int DModel,
        float[][] K,
        float[][] V,
        float[] CrossKPrefix,
        float[] CrossVPrefix,
        float[] ContextPrefix,
        float[] LastS1Logits);

    internal sealed class PathState(
        float[][] kSuffix,
        float[][] vSuffix,
        float[] crossKSuffix,
        float[] crossVSuffix,
        float[] blockScratch,
        sbyte[] projBytes,
        float[] projScales)
    {
        public readonly float[][] KSuffix = kSuffix;
        public readonly float[][] VSuffix = vSuffix;
        public readonly float[] CrossKSuffix = crossKSuffix;
        public readonly float[] CrossVSuffix = crossVSuffix;
        public readonly float[] BlockScratch = blockScratch;
        public readonly sbyte[] ProjBytes = projBytes;
        public readonly float[] ProjScales = projScales;
    }
}

/// <summary>
/// Temporal index triple/quintet matching PyTorch <c>calc_time_stamps</c> (weekday: Mon=0..Sun=6).
/// </summary>
public readonly record struct KronosTimestamp(int Minute, int Hour, int Weekday, int Day, int Month)
{
    public static KronosTimestamp FromDateTime(DateTime dt)
    {
        int pyWeekday = ((int)dt.DayOfWeek + 6) % 7; // DayOfWeek.Monday(1)->0, Sunday(0)->6
        return new KronosTimestamp(dt.Minute, dt.Hour, pyWeekday, dt.Day, dt.Month);
    }

    public static KronosTimestamp FromUnixSeconds(long ts) =>
        FromDateTime(DateTimeOffset.FromUnixTimeSeconds(ts).UtcDateTime);
}
