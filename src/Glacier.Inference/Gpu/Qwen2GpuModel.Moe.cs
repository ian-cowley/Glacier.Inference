namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;

public sealed unsafe partial class Qwen2GpuModel
{
    private const ulong MoeAutoSafetyMarginBytes = 192UL * 1024 * 1024;
    private const ulong MoeCallerReservedGuardBytes = 0UL;

    public int GpuMoeLayerCount { get; private set; }
    public int CpuMoeLayerCount { get; private set; }
    public bool UsesExpertSlabCache => _expertSlabCache != null;
    public int ExpertSlabCacheTotalSlabs => _expertSlabCache?.TotalSlabs ?? 0;
    public int ExpertSlabCacheUsedSlabs => _expertSlabCache?.UsedSlabs ?? 0;
    public ExpertSlabCacheStats GetExpertSlabCacheStats() => _expertSlabCache?.GetStats() ?? default;

    /// <summary>
    /// Attaches FlatQuant orthogonal Kronecker matrices (<c>P_L [m, m]</c>, <c>P_R [n, n]</c>, <c>m * n == EmbeddingLength</c>)
    /// onto GPU VRAM for live online activation rotation (<c>Y = P_L * X * P_R^T</c>) ahead of FlatQuant-absorbed
    /// <c>STRIXE2</c> cold-expert GEMV dispatch.
    /// </summary>
    public void AttachFlatQuantKronecker(int m, int n, ReadOnlySpan<float> pL, ReadOnlySpan<float> pR)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (m <= 0 || n <= 0 || checked(m * n) != _dim || _dim > 8192)
            throw new ArgumentException($"Invalid FlatQuant Kronecker dimensions ({m}x{n}) for model dim={_dim}.");
        if (pL.Length != checked(m * m))
            throw new ArgumentException($"pL must hold {m * m} elements.", nameof(pL));
        if (pR.Length != checked(n * n))
            throw new ArgumentException($"pR must hold {n * n} elements.", nameof(pR));

        _gpu.MakeCurrent();
        if (_dFlatQuantPl != IntPtr.Zero) { _gpu.FreeDevice(_dFlatQuantPl); _dFlatQuantPl = IntPtr.Zero; }
        if (_dFlatQuantPr != IntPtr.Zero) { _gpu.FreeDevice(_dFlatQuantPr); _dFlatQuantPr = IntPtr.Zero; }
        if (_dFlatQuantX == IntPtr.Zero)
            _dFlatQuantX = _gpu.AllocateDevice((nuint)((long)_dim * sizeof(float)));

        _dFlatQuantPl = _gpu.AllocateDevice((nuint)((long)m * m * sizeof(float)));
        _dFlatQuantPr = _gpu.AllocateDevice((nuint)((long)n * n * sizeof(float)));
        fixed (float* pL_ = pL) _gpu.CopyToDevice(_dFlatQuantPl, (IntPtr)pL_, (nuint)((long)m * m * sizeof(float)));
        fixed (float* pR_ = pR) _gpu.CopyToDevice(_dFlatQuantPr, (IntPtr)pR_, (nuint)((long)n * n * sizeof(float)));
        _hFlatQuantPl = pL.ToArray();
        _hFlatQuantPr = pR.ToArray();
        _flatQuantM = m;
        _flatQuantN = n;
    }

    /// <summary>
    /// Attaches per-layer FlatQuant orthogonal Kronecker matrices (<c>P_L [m, m]</c>, <c>P_R [n, n]</c>,
    /// <c>m * n == EmbeddingLength</c>) for <paramref name="modelLayer"/>.
    /// </summary>
    public void AttachFlatQuantKroneckerForLayer(int modelLayer, int m, int n, ReadOnlySpan<float> pL, ReadOnlySpan<float> pR)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int localLayer = modelLayer - StartLayer;
        if ((uint)localLayer >= (uint)LayerCount)
            throw new ArgumentOutOfRangeException(nameof(modelLayer), modelLayer, $"Layer {modelLayer} outside stage [{StartLayer}, {StartLayer + LayerCount}).");
        if (m <= 0 || n <= 0 || checked(m * n) != _dim || _dim > 8192)
            throw new ArgumentException($"Invalid FlatQuant Kronecker dimensions ({m}x{n}) for model dim={_dim}.");
        if (pL.Length != checked(m * m))
            throw new ArgumentException($"pL must hold {m * m} elements.", nameof(pL));
        if (pR.Length != checked(n * n))
            throw new ArgumentException($"pR must hold {n * n} elements.", nameof(pR));
        if (_flatQuantM != 0 && (_flatQuantM != m || _flatQuantN != n))
            throw new InvalidOperationException($"Inconsistent FlatQuant Kronecker dimensions on layer {modelLayer}: got ({m}x{n}), expected ({_flatQuantM}x{_flatQuantN}).");

        _gpu.MakeCurrent();
        _dFlatQuantPlPerLayer ??= new IntPtr[LayerCount];
        _dFlatQuantPrPerLayer ??= new IntPtr[LayerCount];
        _hFlatQuantPlPerLayer ??= new float[LayerCount][];
        _hFlatQuantPrPerLayer ??= new float[LayerCount][];
        if (_dFlatQuantX == IntPtr.Zero)
            _dFlatQuantX = _gpu.AllocateDevice((nuint)((long)_dim * sizeof(float)));

        bool hadLayer = _dFlatQuantPlPerLayer[localLayer] != IntPtr.Zero;
        if (_dFlatQuantPlPerLayer[localLayer] != IntPtr.Zero) { _gpu.FreeDevice(_dFlatQuantPlPerLayer[localLayer]); _dFlatQuantPlPerLayer[localLayer] = IntPtr.Zero; }
        if (_dFlatQuantPrPerLayer[localLayer] != IntPtr.Zero) { _gpu.FreeDevice(_dFlatQuantPrPerLayer[localLayer]); _dFlatQuantPrPerLayer[localLayer] = IntPtr.Zero; }

        IntPtr dPl = _gpu.AllocateDevice((nuint)((long)m * m * sizeof(float)));
        IntPtr dPr = _gpu.AllocateDevice((nuint)((long)n * n * sizeof(float)));
        try
        {
            fixed (float* pL_ = pL) _gpu.CopyToDevice(dPl, (IntPtr)pL_, (nuint)((long)m * m * sizeof(float)));
            fixed (float* pR_ = pR) _gpu.CopyToDevice(dPr, (IntPtr)pR_, (nuint)((long)n * n * sizeof(float)));
        }
        catch
        {
            _gpu.FreeDevice(dPl);
            _gpu.FreeDevice(dPr);
            throw;
        }

        _dFlatQuantPlPerLayer[localLayer] = dPl;
        _dFlatQuantPrPerLayer[localLayer] = dPr;
        _hFlatQuantPlPerLayer[localLayer] = pL.ToArray();
        _hFlatQuantPrPerLayer[localLayer] = pR.ToArray();
        _flatQuantM = m;
        _flatQuantN = n;
        if (!hadLayer)
            _flatQuantPerLayerCount++;
    }

    /// <summary>
    /// Loads per-layer FlatQuant Kronecker factors from a frozen <c>#304</c> <c>flatquant_factors.safetensors</c>
    /// file (<c>blk.{L}.flatquant_ffn_pl.weight</c> and <c>blk.{L}.flatquant_ffn_pr.weight</c>).
    /// Returns the number of layers attached.
    /// </summary>
    public int AttachFlatQuantFactorsSafetensors(string safetensorsPath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(safetensorsPath) || !System.IO.File.Exists(safetensorsPath))
            return 0;

        using var st = SafetensorsFile.Open(safetensorsPath);
        int loaded = 0;
        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            string plName = $"blk.{modelLayer}.flatquant_ffn_pl.weight";
            string prName = $"blk.{modelLayer}.flatquant_ffn_pr.weight";
            if (!st.Tensors.TryGetValue(plName, out var plInfo) || !st.Tensors.TryGetValue(prName, out var prInfo))
                continue;

            if (plInfo.Shape.Length != 2 || plInfo.Shape[0] != plInfo.Shape[1] ||
                prInfo.Shape.Length != 2 || prInfo.Shape[0] != prInfo.Shape[1])
            {
                throw new System.IO.InvalidDataException(
                    $"Invalid FlatQuant Kronecker tensor shapes on layer {modelLayer}: pl=[{string.Join(",", plInfo.Shape)}], pr=[{string.Join(",", prInfo.Shape)}].");
            }

            int m = checked((int)plInfo.Shape[0]);
            int n = checked((int)prInfo.Shape[0]);
            float[] pl = ReadSafetensorsAsFloat32(st, plInfo);
            float[] pr = ReadSafetensorsAsFloat32(st, prInfo);
            AttachFlatQuantKroneckerForLayer(modelLayer, m, n, pl, pr);
            loaded++;
        }

        if (loaded > 0)
        {
            GlacierDiagnostics.LogInformation(
                $"[Qwen2GpuModel] Loaded per-layer FlatQuant Kronecker factors ({_flatQuantM}x{_flatQuantN}) for {loaded}/{LayerCount} layers from '{safetensorsPath}'.");
        }
        return loaded;
    }

    private static float[] ReadSafetensorsAsFloat32(SafetensorsFile st, SafetensorsTensorInfo info)
    {
        int count = checked((int)info.ElementCount);
        byte* ptr = st.GetTensorPointer(info.Name);
        float[] dst = new float[count];
        switch (info.Dtype)
        {
            case "F32":
                new ReadOnlySpan<float>(ptr, count).CopyTo(dst);
                return dst;
            case "F16":
            {
                var src = new ReadOnlySpan<Half>(ptr, count);
                for (int i = 0; i < count; i++) dst[i] = (float)src[i];
                return dst;
            }
            case "BF16":
            {
                var src = new ReadOnlySpan<ushort>(ptr, count);
                for (int i = 0; i < count; i++) dst[i] = BitConverter.Int32BitsToSingle(src[i] << 16);
                return dst;
            }
            default:
                throw new NotSupportedException($"Unsupported FlatQuant safetensors dtype '{info.Dtype}' for tensor '{info.Name}'.");
        }
    }

    private void TryAutoLoadFlatQuantFromGguf()
    {
        try
        {
            _flatQuantConfig = FlatQuantConfig.TryLoad(_weights.Gguf);
            if (_flatQuantConfig == null || _flatQuantConfig.HiddenSize != _dim || _dim > 8192)
                return;

            string? plName = null;
            string? prName = null;
            foreach (string cand in (ReadOnlySpan<string>)["flatquant.kronecker.p_l", "flatquant.pl.weight"])
            {
                if (_weights.Gguf.TryGetTensor(cand, out var tL) && tL != null && tL.Type == GgufType.F32) { plName = cand; break; }
            }
            foreach (string cand in (ReadOnlySpan<string>)["flatquant.kronecker.p_r", "flatquant.pr.weight"])
            {
                if (_weights.Gguf.TryGetTensor(cand, out var tR) && tR != null && tR.Type == GgufType.F32) { prName = cand; break; }
            }

            if (plName != null && prName != null)
            {
                float* pL = (float*)_weights.Gguf.GetTensorPointer(plName);
                float* pR = (float*)_weights.Gguf.GetTensorPointer(prName);
                if (pL != null && pR != null)
                {
                    AttachFlatQuantKronecker(
                        _flatQuantConfig.KronM,
                        _flatQuantConfig.KronN,
                        new ReadOnlySpan<float>(pL, _flatQuantConfig.KronM * _flatQuantConfig.KronM),
                        new ReadOnlySpan<float>(pR, _flatQuantConfig.KronN * _flatQuantConfig.KronN));
                }
            }
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Qwen2GpuModel] FlatQuant GGUF auto-load skipped: {ex.Message}");
        }
    }

    /// <summary>
    /// Attaches a frozen <c>#304</c> <c>STRIXE2</c> cold-expert <c>HTQ2</c> (<c>2.25 bpw</c>) container to
    /// <paramref name="modelLayer"/> inside the active <see cref="CudaExpertSlabCache"/>.
    /// </summary>
    public bool AttachStrixe2ColdLayer(int modelLayer, Strixe2Container container)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(container);
        if (_expertSlabCache == null)
            return false;

        int localLayer = modelLayer - StartLayer;
        if ((uint)localLayer >= (uint)LayerCount)
            return false;
        if ((int)container.Dim != _dim || (int)container.InterDim != _weights.ExpertFeedForwardLength)
            return false;
        if ((_dim & 63) != 0 || (_weights.ExpertFeedForwardLength & 63) != 0)
            return false;
        if (container.IsFlatQuantAbsorbed && !HasFlatQuantForLayer(localLayer))
        {
            throw new InvalidOperationException(
                $"STRIXE2 cold layer {modelLayer} has FlagFlatQuantAbsorbed (flags=0x{container.Flags:X}) set, " +
                $"but no FlatQuant Kronecker factors (blk.{modelLayer}.flatquant_ffn_{{pl,pr}}.weight) are loaded. " +
                $"Ensure flatquant_factors.safetensors is present in --strixe2-dir or attach factors before STRIXE2 layers.");
        }

        _gpu.MakeCurrent();
        if (_dStrixeWhtDim == IntPtr.Zero)
            _dStrixeWhtDim = _gpu.AllocateDevice((nuint)((long)_dim * sizeof(float)));
        if (_dStrixeWhtFfn == IntPtr.Zero)
            _dStrixeWhtFfn = _gpu.AllocateDevice((nuint)((long)_weights.ExpertFeedForwardLength * sizeof(float)));

        return _expertSlabCache.RegisterStrixe2ColdLayer(localLayer, container);
    }

    /// <summary>
    /// Auto-discovers and attaches <c>layer_{ll:D2}_cold.strixe</c> files from <paramref name="directoryPath"/>
    /// (matching Phase C Colab <c>colab_flatquant_htq2_reencode.py</c> output layout).
    /// Returns the number of layers attached.
    /// </summary>
    public int AttachStrixe2ColdDirectory(string directoryPath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(directoryPath) || !System.IO.Directory.Exists(directoryPath) || _expertSlabCache == null)
            return 0;

        // Auto-load per-layer FlatQuant Kronecker factors (flatquant_factors.safetensors) BEFORE attaching
        // FlatQuant-absorbed STRIXE2 cold layers so online activation rotation matches weight absorption.
        string factorsPath = System.IO.Path.Combine(directoryPath, "flatquant_factors.safetensors");
        if (System.IO.File.Exists(factorsPath))
        {
            AttachFlatQuantFactorsSafetensors(factorsPath);
        }

        int attached = 0;
        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            string candidate = System.IO.Path.Combine(directoryPath, $"layer_{modelLayer:D2}_cold.strixe");
            if (!System.IO.File.Exists(candidate))
                continue;
            byte[] raw = System.IO.File.ReadAllBytes(candidate);
            var container = Strixe2Container.Parse(raw);
            if (AttachStrixe2ColdLayer(modelLayer, container))
                attached++;
        }
        return attached;
    }

    private void ExecuteStrixe2ColdExpertCpu(int localLayer, Strixe2Container container, int coldSlot, float* normX, float* accumOut, float weight)
    {
        int expFfn = _weights.ExpertFeedForwardLength;
        float[] xSrc = new float[_dim];
        new ReadOnlySpan<float>(normX, _dim).CopyTo(xSrc);

        float[]? pL = (_hFlatQuantPlPerLayer != null && (uint)localLayer < (uint)_hFlatQuantPlPerLayer.Length)
            ? _hFlatQuantPlPerLayer[localLayer] ?? _hFlatQuantPl
            : _hFlatQuantPl;
        float[]? pR = (_hFlatQuantPrPerLayer != null && (uint)localLayer < (uint)_hFlatQuantPrPerLayer.Length)
            ? _hFlatQuantPrPerLayer[localLayer] ?? _hFlatQuantPr
            : _hFlatQuantPr;

        float[] xRot = xSrc;
        if (container.IsFlatQuantAbsorbed && pL != null && pR != null)
        {
            xRot = new float[_dim];
            FlatQuantConfig.ApplyKroneckerRotationCpu(xSrc, pL, pR, _flatQuantM, _flatQuantN, xRot);
        }

        float[] xWht = new float[_dim];
        Strixe2Container.TransformWht64Cpu(xRot, xWht);

        container.GetColdMatrixPlanes(coldSlot, 0, out var gQ2, out var gSc, out _, out _);
        container.GetColdMatrixPlanes(coldSlot, 1, out var uQ2, out var uSc, out _, out _);
        container.GetColdMatrixPlanes(coldSlot, 2, out var dQ2, out var dSc, out _, out _);

        Span<float> gate = new Span<float>(_cpuMoeGate, expFfn);
        Span<float> up = new Span<float>(_cpuMoeUp, expFfn);
        Span<float> act = new Span<float>(_cpuMoeAct, expFfn);
        Span<float> down = new Span<float>(_cpuMoeDown, _dim);

        Strixe2Container.GemvHtq2Cpu(gQ2, gSc, xWht, gate, expFfn, _dim);
        Strixe2Container.GemvHtq2Cpu(uQ2, uSc, xWht, up, expFfn, _dim);

        if (_isGptOss)
        {
            for (int i = 0; i < expFfn; i++)
            {
                float g = Math.Min(gate[i], 7.0f);
                float u = Math.Clamp(up[i], -7.0f, 7.0f);
                float sig = 1.0f / (1.0f + MathF.Exp(-1.702f * g));
                act[i] = g * sig * (u + 1.0f);
            }
        }
        else
        {
            for (int i = 0; i < expFfn; i++)
            {
                float g = gate[i];
                act[i] = (g / (1.0f + MathF.Exp(-g))) * up[i];
            }
        }

        float[] actWht = new float[expFfn];
        Strixe2Container.TransformWht64Cpu(act, actWht);
        Strixe2Container.GemvHtq2Cpu(dQ2, dSc, actWht, down, _dim, expFfn);

        for (int i = 0; i < _dim; i++)
            accumOut[i] += weight * down[i];
    }

    // GPU MoE scratch buffers
    private IntPtr _dRouterLogits;
    private IntPtr _dRouterLogitsBatch;
    private IntPtr _dSelectedIndices;  // [topK] int for zero-sync device router
    private IntPtr _dSelectedWeights;  // [topK] float for zero-sync device router
    private IntPtr _dMoeActs;          // [topK, expFfnDim] for single-token Q8_1 / MXFP4 reuse across experts
    private IntPtr _dMoeGatherX;       // [MaxBatchSize, dim]
    private IntPtr _dMoeGatherOut;     // [MaxBatchSize, dim]
    private IntPtr _dMoeRowIndices;    // [MaxBatchSize] int
    private IntPtr _dMoeRowWeights;    // [MaxBatchSize] float
    private CudaExpertSlabCache? _expertSlabCache;
    private int _firstMoeLocalLayer = -1;
    private bool _fatePrefetchEnabled = true;

    // Pinned host staging & CPU-SIMD scratch buffers for Tiered MoE
    private IntPtr _hRouterLogits;
    private IntPtr _hRouterLogitsBatch;
    private IntPtr _hSelectedIndices;
    private IntPtr _hSelectedWeights;
    private IntPtr _hMoeNormX;
    private IntPtr _hMoeOut;
    private IntPtr _hMoeNormXBatch;
    private IntPtr _hMoeOutBatch;

    private float* _cpuMoeNormXSums;
    private float* _cpuMoeGate;
    private float* _cpuMoeUp;
    private float* _cpuMoeAct;
    private float* _cpuMoeActSums;
    private float* _cpuMoeDown;
    private float* _cpuMoeBatchX;
    private float* _cpuMoeBatchXSums;
    private float* _cpuMoeBatchGate;
    private float* _cpuMoeBatchUp;
    private float* _cpuMoeBatchAct;
    private float* _cpuMoeBatchActSums;
    private float* _cpuMoeBatchOut;

    private int[]? _moeBatchIndices;
    private float[]? _moeBatchWeights;
    private int[]? _moeSortedSlots;
    private int[]? _moeGroupTokenIds;
    private float[]? _moeGroupWeights;

    /// <summary>
    /// Computes exact byte size of routed expert weight + bias tensors for a single MoE layer.
    /// </summary>
    public static ulong EstimateExpertLayerVramBytes(ModelWeights weights, int modelLayer)
    {
        ArgumentNullException.ThrowIfNull(weights);
        var lw = weights.Layers[modelLayer];
        if (!lw.IsMoe || weights.ExpertCount <= 0)
            return 0UL;

        int dim = weights.EmbeddingLength;
        int expFfn = weights.ExpertFeedForwardLength;
        int experts = weights.ExpertCount;
        ulong bytes = 0UL;

        if (lw.FfnGateExpsWeight != null)
            bytes += (ulong)GgufTypes.GetRowBytes(lw.FfnGateExpsType, dim) * (ulong)expFfn * (ulong)experts;
        if (lw.FfnUpExpsWeight != null)
            bytes += (ulong)GgufTypes.GetRowBytes(lw.FfnUpExpsType, dim) * (ulong)expFfn * (ulong)experts;
        if (lw.FfnDownExpsWeight != null)
            bytes += (ulong)GgufTypes.GetRowBytes(lw.FfnDownExpsType, expFfn) * (ulong)dim * (ulong)experts;

        if (lw.FfnGateExpsBias != null)
            bytes += (ulong)expFfn * (ulong)experts * sizeof(float);
        if (lw.FfnUpExpsBias != null)
            bytes += (ulong)expFfn * (ulong)experts * sizeof(float);
        if (lw.FfnDownExpsBias != null)
            bytes += (ulong)dim * (ulong)experts * sizeof(float);

        return bytes;
    }

    /// <summary>
    /// Computes exact byte size of all always-GPU-resident weights and scratch buffers (excluding routed MoE experts
    /// and excluding KV caches). For dense models this equals total model + scratch VRAM.
    /// </summary>
    public static ulong EstimateNonExpertVramBytes(
        ModelWeights weights,
        int startLayer = 0,
        int layerCount = -1,
        bool isLastStage = true)
    {
        ArgumentNullException.ThrowIfNull(weights);
        int dim = weights.EmbeddingLength;
        int ffnDim = weights.FeedForwardLength;
        int expFfnDim = weights.IsMoe ? Math.Max(weights.ExpertFeedForwardLength, weights.SharedExpertFeedForwardLength) : 0;
        int scratchFfnDim = Math.Max(ffnDim, expFfnDim);
        int qDim = weights.HeadCount * weights.HeadDim;
        int kvDim = weights.HeadCountKv * weights.HeadDim;
        int count = layerCount < 0 ? weights.BlockCount - startLayer : layerCount;

        ulong weightBytes = 0UL;
        if (isLastStage)
        {
            weightBytes += (ulong)dim * sizeof(float);
            weightBytes += (ulong)GgufTypes.GetRowBytes(weights.OutType, dim) * (ulong)weights.VocabSize;
        }

        for (int l = 0; l < count; l++)
        {
            int modelLayer = startLayer + l;
            var lw = weights.Layers[modelLayer];
            weightBytes += (ulong)dim * sizeof(float) * 2UL; // attn_norm + ffn_norm
            weightBytes += (ulong)GgufTypes.GetRowBytes(lw.QType, dim) * (ulong)qDim;
            weightBytes += (ulong)GgufTypes.GetRowBytes(lw.KType, dim) * (ulong)kvDim;
            weightBytes += (ulong)GgufTypes.GetRowBytes(lw.VType, dim) * (ulong)kvDim;
            weightBytes += (ulong)GgufTypes.GetRowBytes(lw.AttnOutType, qDim) * (ulong)dim;

            if (lw.QBias != null) weightBytes += (ulong)qDim * sizeof(float);
            if (lw.KBias != null) weightBytes += (ulong)kvDim * sizeof(float);
            if (lw.VBias != null) weightBytes += (ulong)kvDim * sizeof(float);
            if (lw.AttnOutBias != null) weightBytes += (ulong)dim * sizeof(float);
            if (lw.AttnQNormWeight != null) weightBytes += (ulong)weights.HeadDim * sizeof(float);
            if (lw.AttnKNormWeight != null) weightBytes += (ulong)weights.HeadDim * sizeof(float);
            if (lw.AttnSinksWeight != null) weightBytes += (ulong)weights.HeadCount * sizeof(float);

            if (lw.IsMoe)
            {
                if (lw.FfnGateInpWeight != null)
                    weightBytes += (ulong)dim * (ulong)weights.ExpertCount * sizeof(float);
                if (lw.FfnGateInpBias != null)
                    weightBytes += (ulong)weights.ExpertCount * sizeof(float);

                if (lw.FfnGateShexpWeight != null)
                {
                    int shexpDim = GetSharedExpertFfnDimStatic(weights, modelLayer);
                    weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnGateShexpType, dim) * (ulong)shexpDim;
                    weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnUpShexpType, dim) * (ulong)shexpDim;
                    weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnDownShexpType, shexpDim) * (ulong)dim;
                    if (lw.FfnGateInpShexpWeight != null)
                        weightBytes += (ulong)dim * sizeof(float);
                }
            }
            else
            {
                weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnGateType, dim) * (ulong)ffnDim;
                weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnUpType, dim) * (ulong)ffnDim;
                weightBytes += (ulong)GgufTypes.GetRowBytes(lw.FfnDownType, ffnDim) * (ulong)dim;
            }
        }

        // Exact Qwen2GpuModel single + batch + MoE scratch buffers + embd cache
        int maxAttnOut = Math.Max(dim, qDim);
        int maxQ8K = Math.Max(dim, Math.Max(qDim, scratchFfnDim));
        ulong q8DsBytes = (ulong)((maxQ8K + 31) / 32) * 8UL;
        ulong q8KBlocks = (ulong)((maxQ8K + 255) / 256);

        ulong singleScratch =
            ((ulong)dim * 4UL + (ulong)qDim + (ulong)kvDim * 2UL + (ulong)maxAttnOut + (ulong)scratchFfnDim * 3UL + (ulong)weights.VocabSize) * sizeof(float)
            + (ulong)maxQ8K + q8DsBytes + 4096UL;

        int batchCap = GetEffectiveBatchSize(weights);
        int embdCap = weights.IsMoe ? MoeEmbdCacheCapacity : EmbdCacheCapacity;
        ulong batchFloats = (ulong)batchCap * ((ulong)dim * 4UL + (ulong)qDim + (ulong)kvDim * 2UL + (ulong)maxAttnOut + (ulong)scratchFfnDim * 3UL);
        ulong batchScratch =
            batchFloats * sizeof(float)
            + (ulong)batchCap * ((ulong)maxQ8K + q8DsBytes + q8KBlocks * (sizeof(float) + 8UL * sizeof(short)));

        ulong moeScratch = 0UL;
        if (weights.IsMoe)
        {
            moeScratch =
                (ulong)weights.ExpertCount * sizeof(float) * (1UL + (ulong)batchCap)
                + (ulong)Math.Max(1, weights.ExpertUsedCount) * (ulong)expFfnDim * sizeof(float)
                + (ulong)batchCap * (ulong)dim * 2UL * sizeof(float)
                + (ulong)batchCap * 8UL;
        }

        ulong embdCacheBytes = startLayer == 0 ? (ulong)embdCap * (ulong)dim * sizeof(float) : 0UL;
        return weightBytes + singleScratch + batchScratch + moeScratch + embdCacheBytes;
    }

    private static int GetSharedExpertFfnDimStatic(ModelWeights weights, int modelLayer)
    {
        if (weights.Gguf.TryGetTensor($"blk.{modelLayer}.ffn_gate_shexp.weight", out var tShexp) && tShexp != null)
            return (int)tShexp.Dimensions[1];
        return weights.SharedExpertFeedForwardLength > 0
            ? weights.SharedExpertFeedForwardLength
            : weights.ExpertFeedForwardLength * 2;
    }

    private void AllocateMoeResources()
    {
        int expertCount = Math.Max(1, _weights.ExpertCount);
        int topK = Math.Max(1, _weights.ExpertUsedCount);
        int expFfnDim = Math.Max(1, _weights.ExpertFeedForwardLength);

        int batchCap = _effectiveBatchSize;
        _dRouterLogits = _gpu.AllocateDevice((nuint)(expertCount * sizeof(float)));
        _dRouterLogitsBatch = _gpu.AllocateDevice((nuint)((long)batchCap * expertCount * sizeof(float)));
        _dSelectedIndices = _gpu.AllocateDevice((nuint)(topK * sizeof(int)));
        _dSelectedWeights = _gpu.AllocateDevice((nuint)(topK * sizeof(float)));
        _dMoeActs = _gpu.AllocateDevice((nuint)((long)topK * expFfnDim * sizeof(float)));
        _dMoeGatherX = _gpu.AllocateDevice((nuint)((long)batchCap * _dim * sizeof(float)));
        _dMoeGatherOut = _gpu.AllocateDevice((nuint)((long)batchCap * _dim * sizeof(float)));
        _dMoeRowIndices = _gpu.AllocateDevice((nuint)(batchCap * sizeof(int)));
        _dMoeRowWeights = _gpu.AllocateDevice((nuint)(batchCap * sizeof(float)));

        CuDriver.Check(CuDriver.MemHostAlloc(out _hRouterLogits, (nuint)(expertCount * sizeof(float)), 0), "MemHostAlloc(routerLogits)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hRouterLogitsBatch, (nuint)((long)batchCap * expertCount * sizeof(float)), 0), "MemHostAlloc(routerLogitsBatch)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hSelectedIndices, (nuint)(topK * sizeof(int)), 0), "MemHostAlloc(selectedIndices)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hSelectedWeights, (nuint)(topK * sizeof(float)), 0), "MemHostAlloc(selectedWeights)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hMoeNormX, (nuint)(_dim * sizeof(float)), 0), "MemHostAlloc(moeNormX)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hMoeOut, (nuint)(_dim * sizeof(float)), 0), "MemHostAlloc(moeOut)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hMoeNormXBatch, (nuint)((long)batchCap * _dim * sizeof(float)), 0), "MemHostAlloc(moeNormXBatch)");
        CuDriver.Check(CuDriver.MemHostAlloc(out _hMoeOutBatch, (nuint)((long)batchCap * _dim * sizeof(float)), 0), "MemHostAlloc(moeOutBatch)");

        int normChunks = Math.Max(1, (_dim + 31) / 32);
        int expFfnChunks = Math.Max(1, (expFfnDim + 31) / 32);
        _cpuMoeNormXSums = (float*)NativeMemory.AllocZeroed((nuint)(normChunks * sizeof(float)));
        _cpuMoeGate = (float*)NativeMemory.AllocZeroed((nuint)(expFfnDim * sizeof(float)));
        _cpuMoeUp = (float*)NativeMemory.AllocZeroed((nuint)(expFfnDim * sizeof(float)));
        _cpuMoeAct = (float*)NativeMemory.AllocZeroed((nuint)(expFfnDim * sizeof(float)));
        _cpuMoeActSums = (float*)NativeMemory.AllocZeroed((nuint)(expFfnChunks * sizeof(float)));
        _cpuMoeDown = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));

        _cpuMoeBatchX = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * _dim * sizeof(float)));
        _cpuMoeBatchXSums = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * normChunks * sizeof(float)));
        _cpuMoeBatchGate = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * expFfnDim * sizeof(float)));
        _cpuMoeBatchUp = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * expFfnDim * sizeof(float)));
        _cpuMoeBatchAct = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * expFfnDim * sizeof(float)));
        _cpuMoeBatchActSums = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * expFfnChunks * sizeof(float)));
        _cpuMoeBatchOut = (float*)NativeMemory.AllocZeroed((nuint)((long)batchCap * _dim * sizeof(float)));

        int totalSlots = batchCap * topK;
        _moeBatchIndices = new int[totalSlots];
        _moeBatchWeights = new float[totalSlots];
        _moeSortedSlots = new int[totalSlots];
        _moeGroupTokenIds = new int[batchCap];
        _moeGroupWeights = new float[batchCap];
    }

    private void DisposeMoeResources()
    {
        _expertSlabCache?.Dispose();
        _expertSlabCache = null;

        if (_gpu != null && _gpu.Handle != IntPtr.Zero)
        {
            if (_dRouterLogits != IntPtr.Zero) { _gpu.FreeDevice(_dRouterLogits); _dRouterLogits = IntPtr.Zero; }
            if (_dRouterLogitsBatch != IntPtr.Zero) { _gpu.FreeDevice(_dRouterLogitsBatch); _dRouterLogitsBatch = IntPtr.Zero; }
            if (_dSelectedIndices != IntPtr.Zero) { _gpu.FreeDevice(_dSelectedIndices); _dSelectedIndices = IntPtr.Zero; }
            if (_dSelectedWeights != IntPtr.Zero) { _gpu.FreeDevice(_dSelectedWeights); _dSelectedWeights = IntPtr.Zero; }
            if (_dMoeActs != IntPtr.Zero) { _gpu.FreeDevice(_dMoeActs); _dMoeActs = IntPtr.Zero; }
            if (_dMoeGatherX != IntPtr.Zero) { _gpu.FreeDevice(_dMoeGatherX); _dMoeGatherX = IntPtr.Zero; }
            if (_dMoeGatherOut != IntPtr.Zero) { _gpu.FreeDevice(_dMoeGatherOut); _dMoeGatherOut = IntPtr.Zero; }
            if (_dMoeRowIndices != IntPtr.Zero) { _gpu.FreeDevice(_dMoeRowIndices); _dMoeRowIndices = IntPtr.Zero; }
            if (_dMoeRowWeights != IntPtr.Zero) { _gpu.FreeDevice(_dMoeRowWeights); _dMoeRowWeights = IntPtr.Zero; }
        }

        if (_hRouterLogits != IntPtr.Zero) { CuDriver.MemFreeHost(_hRouterLogits); _hRouterLogits = IntPtr.Zero; }
        if (_hRouterLogitsBatch != IntPtr.Zero) { CuDriver.MemFreeHost(_hRouterLogitsBatch); _hRouterLogitsBatch = IntPtr.Zero; }
        if (_hSelectedIndices != IntPtr.Zero) { CuDriver.MemFreeHost(_hSelectedIndices); _hSelectedIndices = IntPtr.Zero; }
        if (_hSelectedWeights != IntPtr.Zero) { CuDriver.MemFreeHost(_hSelectedWeights); _hSelectedWeights = IntPtr.Zero; }
        if (_hMoeNormX != IntPtr.Zero) { CuDriver.MemFreeHost(_hMoeNormX); _hMoeNormX = IntPtr.Zero; }
        if (_hMoeOut != IntPtr.Zero) { CuDriver.MemFreeHost(_hMoeOut); _hMoeOut = IntPtr.Zero; }
        if (_hMoeNormXBatch != IntPtr.Zero) { CuDriver.MemFreeHost(_hMoeNormXBatch); _hMoeNormXBatch = IntPtr.Zero; }
        if (_hMoeOutBatch != IntPtr.Zero) { CuDriver.MemFreeHost(_hMoeOutBatch); _hMoeOutBatch = IntPtr.Zero; }

        FreeNative(ref _cpuMoeNormXSums);
        FreeNative(ref _cpuMoeGate);
        FreeNative(ref _cpuMoeUp);
        FreeNative(ref _cpuMoeAct);
        FreeNative(ref _cpuMoeActSums);
        FreeNative(ref _cpuMoeDown);
        FreeNative(ref _cpuMoeBatchX);
        FreeNative(ref _cpuMoeBatchXSums);
        FreeNative(ref _cpuMoeBatchGate);
        FreeNative(ref _cpuMoeBatchUp);
        FreeNative(ref _cpuMoeBatchAct);
        FreeNative(ref _cpuMoeBatchActSums);
        FreeNative(ref _cpuMoeBatchOut);
    }

    private static void FreeNative(ref float* ptr)
    {
        if (ptr != null)
        {
            NativeMemory.Free(ptr);
            ptr = null;
        }
    }

    private void UploadTieredMoeExperts(ulong reservedVramBytes)
    {
        int totalMoeLayers = 0;
        _firstMoeLocalLayer = -1;
        for (int l = 0; l < LayerCount; l++)
        {
            if (_weights.Layers[StartLayer + l].IsMoe)
            {
                if (_firstMoeLocalLayer < 0) _firstMoeLocalLayer = l;
                totalMoeLayers++;
            }
        }
        if (totalMoeLayers == 0)
            return;

        int maxAllowedGpuLayers = totalMoeLayers;
        bool hasExplicitOverride = false;
        string? envOverride = Environment.GetEnvironmentVariable("GLACIER_CUDA_GPU_MOE_LAYERS");
        if (!string.IsNullOrWhiteSpace(envOverride) && int.TryParse(envOverride, out int parsedOverride))
        {
            maxAllowedGpuLayers = Math.Clamp(parsedOverride, 0, totalMoeLayers);
            hasExplicitOverride = true;
        }

        // On Windows WDDM, cuMemGetInfo conservatively withholds ~650-800 MiB of physical VRAM below nvidia-smi free.
        // When KV pools are already pre-allocated (reservedVramBytes in (0, 64 MiB]) on >= 10 GiB GPUs, allow a bounded
        // 448 MiB slack so the final MoE layer fits cleanly in physical VRAM without spilling to shared host memory.
        var (freeBytes, totalBytes) = _gpu.GetMemoryInfo();
        ulong safetyMargin = reservedVramBytes > 0UL ? MoeCallerReservedGuardBytes : MoeAutoSafetyMarginBytes;
        ulong wddmPostKvSlack = (OperatingSystem.IsWindows()
            && reservedVramBytes > 0UL
            && reservedVramBytes <= 64UL * 1024 * 1024
            && totalBytes >= 10UL * 1024 * 1024 * 1024)
            ? 448UL * 1024 * 1024
            : 0UL;
        ulong effectiveFree = freeBytes + wddmPostKvSlack;
        ulong usableBudget = effectiveFree > (reservedVramBytes + safetyMargin)
            ? effectiveFree - reservedVramBytes - safetyMargin
            : 0UL;

        ulong totalAllExpertBytes = 0UL;
        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            if (_weights.Layers[modelLayer].IsMoe)
                totalAllExpertBytes += EstimateExpertLayerVramBytes(_weights, modelLayer);
        }

        bool slabDisabled = string.Equals(Environment.GetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_CACHE"), "0", StringComparison.Ordinal);
        _fatePrefetchEnabled = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_CUDA_FATE_PREFETCH"), "0", StringComparison.Ordinal);
        int explicitSlabCount = 0;
        string? envSlabCount = Environment.GetEnvironmentVariable("GLACIER_CUDA_EXPERT_SLAB_COUNT");
        if (!string.IsNullOrWhiteSpace(envSlabCount) && int.TryParse(envSlabCount, out int parsedSlabCount) && parsedSlabCount > 0)
        {
            explicitSlabCount = parsedSlabCount;
        }

        // Strata-style dynamic per-expert LFU+LRU VRAM slab cache activates automatically whenever total routed experts
        // exceed remaining VRAM (or when explicitly requested via GLACIER_CUDA_EXPERT_SLAB_COUNT), while keeping
        // zero-overhead full-GPU whole-layer placement when all layers fit in VRAM (e.g. gpt-oss-20b 24/24 GPU).
        // On Windows WDDM, never apply wddmPostKvSlack to a single giant contiguous slab pool and keep 512 MiB
        // headroom below cuMemGetInfo free so Windows never demotes the slab pool into shared System RAM over PCIe.
        if (!hasExplicitOverride && !slabDisabled && (explicitSlabCount > 0 || totalAllExpertBytes > usableBudget))
        {
            ulong wddmSlabReserve = OperatingSystem.IsWindows() ? 512UL * 1024 * 1024 : 128UL * 1024 * 1024;
            ulong slabUsableBudget = freeBytes > (reservedVramBytes + wddmSlabReserve)
                ? freeBytes - reservedVramBytes - wddmSlabReserve
                : 0UL;
            var slabCache = CudaExpertSlabCache.TryCreate(_gpu, _weights, StartLayer, LayerCount, slabUsableBudget, explicitSlabCount);
            if (slabCache != null)
            {
                _expertSlabCache = slabCache;
                GpuMoeLayerCount = 0;
                CpuMoeLayerCount = 0;
                return;
            }
        }

        int dim = _dim;
        int expFfn = _weights.ExpertFeedForwardLength;
        int experts = _weights.ExpertCount;
        int gpuCount = 0;
        int cpuCount = 0;
        ulong usedExpertBytes = 0UL;

        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            var src = _weights.Layers[modelLayer];
            if (!src.IsMoe) continue;

            ulong layerBytes = EstimateExpertLayerVramBytes(_weights, modelLayer);
            bool canFit = gpuCount < maxAllowedGpuLayers
                && src.FfnGateExpsWeight != null
                && src.FfnUpExpsWeight != null
                && src.FfnDownExpsWeight != null
                && layerBytes > 0UL
                && (hasExplicitOverride || usedExpertBytes + layerBytes <= usableBudget);

            if (!canFit)
            {
                cpuCount++;
                continue;
            }

            long gateSlice = (long)expFfn * GgufTypes.GetRowBytes(src.FfnGateExpsType, dim);
            long upSlice = (long)expFfn * GgufTypes.GetRowBytes(src.FfnUpExpsType, dim);
            long downSlice = (long)dim * GgufTypes.GetRowBytes(src.FfnDownExpsType, expFfn);

            nuint gateTotal = checked((nuint)(gateSlice * experts));
            nuint upTotal = checked((nuint)(upSlice * experts));
            nuint downTotal = checked((nuint)(downSlice * experts));

            IntPtr dGateExps = IntPtr.Zero;
            IntPtr dUpExps = IntPtr.Zero;
            IntPtr dDownExps = IntPtr.Zero;
            IntPtr dGateExpsBias = IntPtr.Zero;
            IntPtr dUpExpsBias = IntPtr.Zero;
            IntPtr dDownExpsBias = IntPtr.Zero;

            try
            {
                dGateExps = _gpu.AllocateDevice(gateTotal);
                _gpu.CopyToDevice(dGateExps, (IntPtr)src.FfnGateExpsWeight, gateTotal);

                dUpExps = _gpu.AllocateDevice(upTotal);
                _gpu.CopyToDevice(dUpExps, (IntPtr)src.FfnUpExpsWeight, upTotal);

                dDownExps = _gpu.AllocateDevice(downTotal);
                _gpu.CopyToDevice(dDownExps, (IntPtr)src.FfnDownExpsWeight, downTotal);

                if (src.FfnGateExpsBias != null)
                {
                    nuint bBytes = (nuint)((long)expFfn * experts * sizeof(float));
                    dGateExpsBias = _gpu.AllocateDevice(bBytes);
                    _gpu.CopyToDevice(dGateExpsBias, (IntPtr)src.FfnGateExpsBias, bBytes);
                }
                if (src.FfnUpExpsBias != null)
                {
                    nuint bBytes = (nuint)((long)expFfn * experts * sizeof(float));
                    dUpExpsBias = _gpu.AllocateDevice(bBytes);
                    _gpu.CopyToDevice(dUpExpsBias, (IntPtr)src.FfnUpExpsBias, bBytes);
                }
                if (src.FfnDownExpsBias != null)
                {
                    nuint bBytes = (nuint)((long)dim * experts * sizeof(float));
                    dDownExpsBias = _gpu.AllocateDevice(bBytes);
                    _gpu.CopyToDevice(dDownExpsBias, (IntPtr)src.FfnDownExpsBias, bBytes);
                }

                var cur = _layerWeights[l];
                _layerWeights[l] = new GpuLayerWeights
                {
                    AttnNormWeight = cur.AttnNormWeight,
                    QWeight = cur.QWeight,
                    QBias = cur.QBias,
                    KWeight = cur.KWeight,
                    KBias = cur.KBias,
                    VWeight = cur.VWeight,
                    VBias = cur.VBias,
                    AttnOutWeight = cur.AttnOutWeight,
                    AttnOutBias = cur.AttnOutBias,
                    AttnQNormWeight = cur.AttnQNormWeight,
                    AttnKNormWeight = cur.AttnKNormWeight,
                    AttnSinksWeight = cur.AttnSinksWeight,
                    IsSwa = cur.IsSwa,
                    SlidingWindow = cur.SlidingWindow,
                    FfnNormWeight = cur.FfnNormWeight,
                    IsMoe = true,
                    MoeOnGpu = true,
                    FfnGateInpWeight = cur.FfnGateInpWeight,
                    FfnGateInpBias = cur.FfnGateInpBias,
                    FfnGateExpsWeight = dGateExps,
                    FfnGateExpsBias = dGateExpsBias,
                    FfnUpExpsWeight = dUpExps,
                    FfnUpExpsBias = dUpExpsBias,
                    FfnDownExpsWeight = dDownExps,
                    FfnDownExpsBias = dDownExpsBias,
                    GateExpertSliceBytes = gateSlice,
                    UpExpertSliceBytes = upSlice,
                    DownExpertSliceBytes = downSlice,
                    FfnGateShexpWeight = cur.FfnGateShexpWeight,
                    FfnUpShexpWeight = cur.FfnUpShexpWeight,
                    FfnDownShexpWeight = cur.FfnDownShexpWeight,
                    FfnGateInpShexpWeight = cur.FfnGateInpShexpWeight,
                    SharedExpertFfnDim = cur.SharedExpertFfnDim,
                    FfnGateShexpType = cur.FfnGateShexpType,
                    FfnUpShexpType = cur.FfnUpShexpType,
                    FfnDownShexpType = cur.FfnDownShexpType,
                    QType = cur.QType,
                    KType = cur.KType,
                    VType = cur.VType,
                    AttnOutType = cur.AttnOutType,
                    FfnGateType = src.FfnGateExpsType,
                    FfnUpType = src.FfnUpExpsType,
                    FfnDownType = src.FfnDownExpsType
                };

                usedExpertBytes += layerBytes;
                gpuCount++;
            }
            catch
            {
                _gpu.FreeDevice(dGateExps);
                _gpu.FreeDevice(dUpExps);
                _gpu.FreeDevice(dDownExps);
                _gpu.FreeDevice(dGateExpsBias);
                _gpu.FreeDevice(dUpExpsBias);
                _gpu.FreeDevice(dDownExpsBias);
                cpuCount++;
            }
        }

        GpuMoeLayerCount = gpuCount;
        CpuMoeLayerCount = cpuCount;
        GlacierDiagnostics.LogInformation(
            $"[CUDA MoE] Placed {gpuCount}/{totalMoeLayers} MoE expert layers in VRAM ({usedExpertBytes / (1024 * 1024)} MB; {cpuCount} CPU-SIMD tiered layers, reserved={reservedVramBytes / (1024 * 1024)} MB).");
    }

    private bool CanCaptureZeroSyncMoeLayer(GpuLayerWeights lw)
    {
        if (!lw.IsMoe) return true;
        if (!lw.MoeOnGpu || lw.FfnGateInpShexpWeight != IntPtr.Zero) return false;
        int expertCount = _weights.ExpertCount;
        int topK = _weights.ExpertUsedCount;
        int expFfnDim = _weights.ExpertFeedForwardLength;
        bool zeroSyncAllowed = expertCount <= 512
            && topK <= 32
            && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_ZEROSYNC_MOE"), "1", StringComparison.Ordinal);
        if (!zeroSyncAllowed) return false;

        bool canZeroSyncMxfp4 = _isGptOss
            && lw.FfnGateType == GgufType.MXFP4
            && lw.FfnUpType == GgufType.MXFP4
            && lw.FfnDownType == GgufType.MXFP4;
        bool canZeroSyncQ4K = !_isGptOss
            && lw.FfnGateType == GgufType.Q4_K
            && lw.FfnUpType == GgufType.Q4_K
            && lw.FfnDownType == GgufType.Q4_K
            && lw.FfnGateExpsBias == IntPtr.Zero
            && lw.FfnUpExpsBias == IntPtr.Zero
            && CanUseQ8Gemv(GgufType.Q4_K, _dim)
            && CanUseQ8Gemv(GgufType.Q4_K, expFfnDim);
        bool canZeroSyncQ8_0 = !_isGptOss
            && lw.FfnGateType == GgufType.Q8_0
            && lw.FfnUpType == GgufType.Q8_0
            && lw.FfnDownType == GgufType.Q8_0
            && CanUseQ8Gemv(GgufType.Q8_0, _dim)
            && CanUseQ8Gemv(GgufType.Q8_0, expFfnDim);
        return canZeroSyncMxfp4 || canZeroSyncQ4K || canZeroSyncQ8_0;
    }

    private void LaunchMoeRouterTopkSoftmax(
        int expertCount,
        int topK,
        bool normTopK,
        float resScale,
        IntPtr hStream = default)
    {
        IntPtr dLogits = _dRouterLogits;
        IntPtr dOutIdx = _dSelectedIndices;
        IntPtr dOutW = _dSelectedWeights;
        int normFlag = normTopK ? 1 : 0;
        float modesTopP = _modesTopP;
        bool hasModes = modesTopP > 0f && modesTopP < 1f;

        // Multi-CTA warp-parallel VOTE+POPC Top-K router (llm.asm-style, 32 CTAs for 256 experts)
        if (expertCount >= 64 && expertCount <= 512 && topK > 0 && topK <= 32 && topK <= expertCount
            && _fnMoeRouterTopkVote != IntPtr.Zero
            && ((!normTopK && !hasModes) || _fnMoeRouterTopkFinalize != IntPtr.Zero))
        {
            uint voteGridX = (uint)((expertCount + 7) / 8);
            int applyResScale = (!normTopK && !hasModes) ? 1 : 0;
            void** pVoteArgs = stackalloc void*[7];
            pVoteArgs[0] = &dLogits;
            pVoteArgs[1] = &expertCount;
            pVoteArgs[2] = &topK;
            pVoteArgs[3] = &resScale;
            pVoteArgs[4] = &applyResScale;
            pVoteArgs[5] = &dOutIdx;
            pVoteArgs[6] = &dOutW;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnMoeRouterTopkVote,
                voteGridX, 1, 1,
                256, 1, 1,
                0, hStream,
                (IntPtr)pVoteArgs,
                IntPtr.Zero), "LaunchKernel(moe_router_topk_vote_kernel)");

            if (applyResScale == 0)
            {
                void** pFinArgs = stackalloc void*[6];
                pFinArgs[0] = &topK;
                pFinArgs[1] = &normFlag;
                pFinArgs[2] = &resScale;
                pFinArgs[3] = &modesTopP;
                pFinArgs[4] = &dOutIdx;
                pFinArgs[5] = &dOutW;

                CuDriver.Check(CuDriver.LaunchKernel(
                    _fnMoeRouterTopkFinalize,
                    1, 1, 1,
                    32, 1, 1,
                    0, hStream,
                    (IntPtr)pFinArgs,
                    IntPtr.Zero), "LaunchKernel(moe_router_topk_finalize_kernel)");
            }
            return;
        }

        if (hasModes)
        {
            void** pModesArgs = stackalloc void*[8];
            pModesArgs[0] = &dLogits;
            pModesArgs[1] = &expertCount;
            pModesArgs[2] = &topK;
            pModesArgs[3] = &normFlag;
            pModesArgs[4] = &resScale;
            pModesArgs[5] = &modesTopP;
            pModesArgs[6] = &dOutIdx;
            pModesArgs[7] = &dOutW;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnMoeRouterTopkModes,
                1, 1, 1,
                32, 1, 1,
                0, hStream,
                (IntPtr)pModesArgs,
                IntPtr.Zero), "LaunchKernel(moe_router_topk_modes_kernel)");
            return;
        }

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dLogits;
        pArgs[1] = &expertCount;
        pArgs[2] = &topK;
        pArgs[3] = &normFlag;
        pArgs[4] = &resScale;
        pArgs[5] = &dOutIdx;
        pArgs[6] = &dOutW;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnMoeRouterTopkSoftmax,
            1, 1, 1,
            32, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(moe_router_topk_softmax_kernel)");
    }

    private void LaunchGemvMxfp4MoeGateUpSwigluOai(
        GpuLayerWeights lw,
        int topK,
        int kCols,
        int mRows,
        float alpha = 1.702f,
        float limit = 7.0f,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint rowsPerBlock = 4; // 4 warps/block x 1 row/warp
        uint gridX = (uint)((mRows + (int)rowsPerBlock - 1) / (int)rowsPerBlock);
        uint gridY = (uint)topK;

        IntPtr dDst = _dMoeActs;
        IntPtr dX = _dNormX;
        IntPtr dWGate = lw.FfnGateExpsWeight;
        IntPtr dWUp = lw.FfnUpExpsWeight;
        IntPtr dBiasGate = lw.FfnGateExpsBias;
        IntPtr dBiasUp = lw.FfnUpExpsBias;
        IntPtr dSelIdx = _dSelectedIndices;
        nuint gateSlice = (nuint)lw.GateExpertSliceBytes;
        nuint upSlice = (nuint)lw.UpExpertSliceBytes;

        void** pArgs = stackalloc void*[13];
        pArgs[0] = &dDst;
        pArgs[1] = &dX;
        pArgs[2] = &dWGate;
        pArgs[3] = &dWUp;
        pArgs[4] = &dBiasGate;
        pArgs[5] = &dBiasUp;
        pArgs[6] = &dSelIdx;
        pArgs[7] = &gateSlice;
        pArgs[8] = &upSlice;
        pArgs[9] = &kCols;
        pArgs[10] = &mRows;
        pArgs[11] = &alpha;
        pArgs[12] = &limit;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvMXFP4MoeGateUpSwigluOai,
            gridX, gridY, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_mxfp4_moe_gate_up_swiglu_oai)");
    }

    private void LaunchGemvMxfp4Q8MoeGateUpSwigluOai(
        IntPtr dWGateBase,
        IntPtr dWUpBase,
        IntPtr dBiasGateBase,
        IntPtr dBiasUpBase,
        long gateStrideBytes,
        long upStrideBytes,
        long biasStrideBytes,
        int numExperts,
        int kCols,
        int mRows,
        float alpha = 1.702f,
        float limit = 7.0f,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        IntPtr dDst = _dMoeActs;
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;
        IntPtr dIdx = _dSelectedIndices;
        nuint gateStride = (nuint)gateStrideBytes;
        nuint upStride = (nuint)upStrideBytes;
        nuint biasStride = (nuint)biasStrideBytes;

        void** pArgs = stackalloc void*[15];
        pArgs[0] = &dDst;
        pArgs[1] = &dQ;
        pArgs[2] = &dDS;
        pArgs[3] = &dWGateBase;
        pArgs[4] = &dWUpBase;
        pArgs[5] = &dBiasGateBase;
        pArgs[6] = &dBiasUpBase;
        pArgs[7] = &dIdx;
        pArgs[8] = &gateStride;
        pArgs[9] = &upStride;
        pArgs[10] = &biasStride;
        pArgs[11] = &kCols;
        pArgs[12] = &mRows;
        pArgs[13] = &alpha;
        pArgs[14] = &limit;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvMXFP4Q8MoeGateUpSwigluOai,
            gridX, (uint)numExperts, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_mxfp4_q8_moe_gate_up_swiglu_oai)");
    }

    private void LaunchGemvMxfp4Q8MoeDownReduce(
        IntPtr dWDownBase,
        IntPtr dBiasDownBase,
        long downStrideBytes,
        long biasStrideBytes,
        int numExperts,
        int kCols,
        int mRows,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        IntPtr dRes = _dX;
        IntPtr dQBatch = _dBatchQ8Q;
        IntPtr dDSBatch = _dBatchQ8DS;
        IntPtr dIdx = _dSelectedIndices;
        IntPtr dW = _dSelectedWeights;
        nuint downStride = (nuint)downStrideBytes;
        nuint biasStride = (nuint)biasStrideBytes;

        void** pArgs = stackalloc void*[12];
        pArgs[0] = &dRes;
        pArgs[1] = &dQBatch;
        pArgs[2] = &dDSBatch;
        pArgs[3] = &dWDownBase;
        pArgs[4] = &dBiasDownBase;
        pArgs[5] = &dIdx;
        pArgs[6] = &dW;
        pArgs[7] = &downStride;
        pArgs[8] = &biasStride;
        pArgs[9] = &kCols;
        pArgs[10] = &mRows;
        pArgs[11] = &numExperts;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvMXFP4Q8MoeDownReduce,
            gridX, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_mxfp4_q8_moe_down_reduce)");
    }

    private void LaunchGemvMxfp4MoeDownReduce(
        GpuLayerWeights lw,
        int topK,
        int kCols,
        int mRows,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        IntPtr dRes = _dX;
        IntPtr dActs = _dMoeActs;
        IntPtr dWDown = lw.FfnDownExpsWeight;
        IntPtr dBiasDown = lw.FfnDownExpsBias;
        IntPtr dSelIdx = _dSelectedIndices;
        IntPtr dSelW = _dSelectedWeights;
        nuint downSlice = (nuint)lw.DownExpertSliceBytes;

        void** pArgs = stackalloc void*[10];
        pArgs[0] = &dRes;
        pArgs[1] = &dActs;
        pArgs[2] = &dWDown;
        pArgs[3] = &dBiasDown;
        pArgs[4] = &dSelIdx;
        pArgs[5] = &dSelW;
        pArgs[6] = &downSlice;
        pArgs[7] = &kCols;
        pArgs[8] = &mRows;
        pArgs[9] = &topK;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvMXFP4MoeDownReduce,
            gridX, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_mxfp4_moe_down_reduce)");
    }

    private void LaunchGemvQ4KQ8MoeSwiglu(
        IntPtr dWGateBase,
        IntPtr dWUpBase,
        long gateStrideBytes,
        long upStrideBytes,
        int numExperts,
        int kCols,
        int mRows,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        IntPtr dDst = _dMoeActs;
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;
        IntPtr dIdx = _dSelectedIndices;
        nuint gateStride = (nuint)gateStrideBytes;
        nuint upStride = (nuint)upStrideBytes;

        void** pArgs = stackalloc void*[10];
        pArgs[0] = &dDst;
        pArgs[1] = &dQ;
        pArgs[2] = &dDS;
        pArgs[3] = &dWGateBase;
        pArgs[4] = &dWUpBase;
        pArgs[5] = &dIdx;
        pArgs[6] = &gateStride;
        pArgs[7] = &upStride;
        pArgs[8] = &kCols;
        pArgs[9] = &mRows;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvQ4KQ8MoeSwiglu,
            gridX, (uint)numExperts, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_q4_k_q8_moe_swiglu)");
    }

    private void LaunchGemvQ4KQ8MoeDownReduce(
        IntPtr dWDownBase,
        IntPtr dBiasDownBase,
        long downStrideBytes,
        long biasStrideBytes,
        int numExperts,
        int kCols,
        int mRows,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        IntPtr dRes = _dX;
        IntPtr dQBatch = _dBatchQ8Q;
        IntPtr dDSBatch = _dBatchQ8DS;
        IntPtr dIdx = _dSelectedIndices;
        IntPtr dW = _dSelectedWeights;
        nuint downStride = (nuint)downStrideBytes;
        nuint biasStride = (nuint)biasStrideBytes;

        void** pArgs = stackalloc void*[12];
        pArgs[0] = &dRes;
        pArgs[1] = &dQBatch;
        pArgs[2] = &dDSBatch;
        pArgs[3] = &dWDownBase;
        pArgs[4] = &dBiasDownBase;
        pArgs[5] = &dIdx;
        pArgs[6] = &dW;
        pArgs[7] = &downStride;
        pArgs[8] = &biasStride;
        pArgs[9] = &kCols;
        pArgs[10] = &mRows;
        pArgs[11] = &numExperts;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvQ4KQ8MoeDownReduce,
            gridX, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_q4_k_q8_moe_down_reduce)");
    }

    private void LaunchGemvQ8_0Q8MoeSwiglu(
        IntPtr dWGateBase,
        IntPtr dWUpBase,
        IntPtr dBiasGateBase,
        IntPtr dBiasUpBase,
        long gateStrideBytes,
        long upStrideBytes,
        long biasStrideBytes,
        int numExperts,
        int kCols,
        int mRows,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        IntPtr dDst = _dMoeActs;
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;
        IntPtr dIdx = _dSelectedIndices;
        nuint gateStride = (nuint)gateStrideBytes;
        nuint upStride = (nuint)upStrideBytes;
        nuint biasStride = (nuint)biasStrideBytes;

        void** pArgs = stackalloc void*[13];
        pArgs[0] = &dDst;
        pArgs[1] = &dQ;
        pArgs[2] = &dDS;
        pArgs[3] = &dWGateBase;
        pArgs[4] = &dWUpBase;
        pArgs[5] = &dBiasGateBase;
        pArgs[6] = &dBiasUpBase;
        pArgs[7] = &dIdx;
        pArgs[8] = &gateStride;
        pArgs[9] = &upStride;
        pArgs[10] = &biasStride;
        pArgs[11] = &kCols;
        pArgs[12] = &mRows;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvQ8_0Q8MoeSwiglu,
            gridX, (uint)numExperts, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_q8_0_q8_moe_swiglu)");
    }

    private void LaunchGemvQ8_0Q8MoeDownReduce(
        IntPtr dWDownBase,
        IntPtr dBiasDownBase,
        long downStrideBytes,
        long biasStrideBytes,
        int numExperts,
        int kCols,
        int mRows,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        IntPtr dRes = _dX;
        IntPtr dQBatch = _dBatchQ8Q;
        IntPtr dDSBatch = _dBatchQ8DS;
        IntPtr dIdx = _dSelectedIndices;
        IntPtr dW = _dSelectedWeights;
        nuint downStride = (nuint)downStrideBytes;
        nuint biasStride = (nuint)biasStrideBytes;

        void** pArgs = stackalloc void*[12];
        pArgs[0] = &dRes;
        pArgs[1] = &dQBatch;
        pArgs[2] = &dDSBatch;
        pArgs[3] = &dWDownBase;
        pArgs[4] = &dBiasDownBase;
        pArgs[5] = &dIdx;
        pArgs[6] = &dW;
        pArgs[7] = &downStride;
        pArgs[8] = &biasStride;
        pArgs[9] = &kCols;
        pArgs[10] = &mRows;
        pArgs[11] = &numExperts;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvQ8_0Q8MoeDownReduce,
            gridX, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_q8_0_q8_moe_down_reduce)");
    }

    private void LaunchGemvMxfp4SwigluOai(
        IntPtr dDst,
        IntPtr dX,
        IntPtr dWGate,
        IntPtr dWUp,
        IntPtr dBiasGate,
        IntPtr dBiasUp,
        int kCols,
        int mRows,
        float alpha = 1.702f,
        float limit = 7.0f,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridSize = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        void** pArgs = stackalloc void*[10];
        pArgs[0] = &dDst;
        pArgs[1] = &dX;
        pArgs[2] = &dWGate;
        pArgs[3] = &dWUp;
        pArgs[4] = &dBiasGate;
        pArgs[5] = &dBiasUp;
        pArgs[6] = &kCols;
        pArgs[7] = &mRows;
        pArgs[8] = &alpha;
        pArgs[9] = &limit;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvMXFP4SwigluOai,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_mxfp4_swiglu_oai)");
    }

    private void LaunchGemvMxfp4WeightedAdd(
        IntPtr dResidual,
        IntPtr dX,
        IntPtr dW,
        IntPtr dBias,
        int kCols,
        int mRows,
        float weight,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridSize = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dResidual;
        pArgs[1] = &dX;
        pArgs[2] = &dW;
        pArgs[3] = &dBias;
        pArgs[4] = &kCols;
        pArgs[5] = &mRows;
        pArgs[6] = &weight;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvMXFP4WeightedAdd,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_mxfp4_weighted_add)");
    }

    private void LaunchSwigluOai(IntPtr dGate, IntPtr dUp, IntPtr dDst, int size, float alpha = 1.702f, float limit = 7.0f, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = (uint)((size + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dGate;
        pArgs[1] = &dUp;
        pArgs[2] = &dDst;
        pArgs[3] = &size;
        pArgs[4] = &alpha;
        pArgs[5] = &limit;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnSwigluOai,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(swiglu_oai)");
    }

    private void LaunchMoeGatherRows(IntPtr dSrc, IntPtr dDst, IntPtr dRowIndices, int dim, int count, IntPtr hStream = default)
    {
        int total = count * dim;
        uint blockSize = 256;
        uint gridSize = (uint)((total + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dRowIndices;
        pArgs[3] = &dim;
        pArgs[4] = &count;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnMoeGatherRows,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(moe_gather_rows)");
    }

    private void LaunchMoeScatterAddRows(IntPtr dSrc, IntPtr dDst, IntPtr dRowIndices, IntPtr dRowWeights, int dim, int count, IntPtr hStream = default)
    {
        int total = count * dim;
        uint blockSize = 256;
        uint gridSize = (uint)((total + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dRowIndices;
        pArgs[3] = &dRowWeights;
        pArgs[4] = &dim;
        pArgs[5] = &count;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnMoeScatterAddRows,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(moe_scatter_add_rows)");
    }

    private void LaunchMoeFfnSingle(int modelLayer, GpuLayerWeights lw, IntPtr stream = default)
    {
        int expertCount = _weights.ExpertCount;
        int topK = _weights.ExpertUsedCount;
        int expFfnDim = _weights.ExpertFeedForwardLength;
        float resScale = _useResidualScale ? _weights.ResidualScale : 1.0f;

        int* selectedIndices = stackalloc int[topK];
        float* selectedWeights = stackalloc float[topK];

        if (lw.MoeOnGpu)
        {
            bool zeroSyncAllowed = expertCount <= 512
                && topK <= 32
                && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_ZEROSYNC_MOE"), "1", StringComparison.Ordinal);

            // Track A: Zero-Sync 3-launch Multi-Expert MXFP4 path (zero router D2H, zero StreamSynchronize!)
            bool canZeroSyncMxfp4 = zeroSyncAllowed
                && _isGptOss
                && lw.FfnGateType == GgufType.MXFP4
                && lw.FfnUpType == GgufType.MXFP4
                && lw.FfnDownType == GgufType.MXFP4;

            // Cross-stack propagation (#230): Zero-Sync Multi-Expert Q4_K / Q8_0 paths!
            bool canZeroSyncQ4K = zeroSyncAllowed
                && !_isGptOss
                && lw.FfnGateType == GgufType.Q4_K
                && lw.FfnUpType == GgufType.Q4_K
                && lw.FfnDownType == GgufType.Q4_K
                && lw.FfnGateExpsBias == IntPtr.Zero
                && lw.FfnUpExpsBias == IntPtr.Zero
                && CanUseQ8Gemv(GgufType.Q4_K, _dim)
                && CanUseQ8Gemv(GgufType.Q4_K, expFfnDim);

            bool canZeroSyncQ8_0 = zeroSyncAllowed
                && !_isGptOss
                && lw.FfnGateType == GgufType.Q8_0
                && lw.FfnUpType == GgufType.Q8_0
                && lw.FfnDownType == GgufType.Q8_0
                && CanUseQ8Gemv(GgufType.Q8_0, _dim)
                && CanUseQ8Gemv(GgufType.Q8_0, expFfnDim);

            if (canZeroSyncMxfp4)
            {
                if (CanUseQ8Gemv(GgufType.MXFP4, _dim) && CanUseQ8Gemv(GgufType.MXFP4, expFfnDim))
                {
                    // Exact-integer 4-lane Q8_1 dp4a zero-sync MXFP4 MoE (11 loop iters, 4x less x bandwidth!)
                    LaunchAttnOrFfnNorm(lw.FfnNormWeight, needQ8: true, stream);
                    LaunchGemv(GgufType.F32, _dRouterLogits, _dNormX, lw.FfnGateInpWeight, _dim, expertCount, lw.FfnGateInpBias, IntPtr.Zero, stream);
                    LaunchMoeRouterTopkSoftmax(expertCount, topK, _weights.NormTopK, resScale, stream);
                    LaunchGemvMxfp4Q8MoeGateUpSwigluOai(
                        lw.FfnGateExpsWeight, lw.FfnUpExpsWeight,
                        lw.FfnGateExpsBias, lw.FfnUpExpsBias,
                        lw.GateExpertSliceBytes, lw.UpExpertSliceBytes,
                        (long)expFfnDim * sizeof(float),
                        topK, _dim, expFfnDim, hStream: stream);
                    LaunchQuantQ8_1Batch(_dMoeActs, expFfnDim, topK, stream);
                    LaunchGemvMxfp4Q8MoeDownReduce(
                        lw.FfnDownExpsWeight, lw.FfnDownExpsBias,
                        lw.DownExpertSliceBytes, (long)_dim * sizeof(float),
                        topK, expFfnDim, _dim, stream);
                }
                else
                {
                    LaunchRmsNorm(_dX, lw.FfnNormWeight, _dNormX, _dim, _weights.RmsNormEps, hStream: stream);
                    LaunchGemv(GgufType.F32, _dRouterLogits, _dNormX, lw.FfnGateInpWeight, _dim, expertCount, lw.FfnGateInpBias, IntPtr.Zero, stream);
                    LaunchMoeRouterTopkSoftmax(expertCount, topK, _weights.NormTopK, resScale, stream);
                    LaunchGemvMxfp4MoeGateUpSwigluOai(lw, topK, _dim, expFfnDim, hStream: stream);
                    LaunchGemvMxfp4MoeDownReduce(lw, topK, expFfnDim, _dim, stream);
                }
            }
            else if (canZeroSyncQ4K)
            {
                LaunchAttnOrFfnNorm(lw.FfnNormWeight, needQ8: true, stream);
                LaunchGemv(GgufType.F32, _dRouterLogits, _dNormX, lw.FfnGateInpWeight, _dim, expertCount, lw.FfnGateInpBias, IntPtr.Zero, stream);
                LaunchMoeRouterTopkSoftmax(expertCount, topK, _weights.NormTopK, resScale, stream);
                LaunchGemvQ4KQ8MoeSwiglu(lw.FfnGateExpsWeight, lw.FfnUpExpsWeight, lw.GateExpertSliceBytes, lw.UpExpertSliceBytes, topK, _dim, expFfnDim, stream);
                LaunchQuantQ8_1Batch(_dMoeActs, expFfnDim, topK, stream);
                LaunchGemvQ4KQ8MoeDownReduce(lw.FfnDownExpsWeight, lw.FfnDownExpsBias, lw.DownExpertSliceBytes, (long)_dim * sizeof(float), topK, expFfnDim, _dim, stream);
            }
            else if (canZeroSyncQ8_0)
            {
                LaunchAttnOrFfnNorm(lw.FfnNormWeight, needQ8: true, stream);
                LaunchGemv(GgufType.F32, _dRouterLogits, _dNormX, lw.FfnGateInpWeight, _dim, expertCount, lw.FfnGateInpBias, IntPtr.Zero, stream);
                LaunchMoeRouterTopkSoftmax(expertCount, topK, _weights.NormTopK, resScale, stream);
                LaunchGemvQ8_0Q8MoeSwiglu(lw.FfnGateExpsWeight, lw.FfnUpExpsWeight, lw.FfnGateExpsBias, lw.FfnUpExpsBias, lw.GateExpertSliceBytes, lw.UpExpertSliceBytes, (long)expFfnDim * sizeof(float), topK, _dim, expFfnDim, stream);
                LaunchQuantQ8_1Batch(_dMoeActs, expFfnDim, topK, stream);
                LaunchGemvQ8_0Q8MoeDownReduce(lw.FfnDownExpsWeight, lw.FfnDownExpsBias, lw.DownExpertSliceBytes, (long)_dim * sizeof(float), topK, expFfnDim, _dim, stream);
            }
            else
            {
                bool canFusedQ4KSwiglu = !_isGptOss
                    && lw.FfnGateType == GgufType.Q4_K
                    && lw.FfnUpType == GgufType.Q4_K
                    && lw.FfnGateExpsBias == IntPtr.Zero
                    && lw.FfnUpExpsBias == IntPtr.Zero
                    && CanUseQ8Gemv(GgufType.Q4_K, _dim);

                LaunchAttnOrFfnNorm(lw.FfnNormWeight, canFusedQ4KSwiglu, stream);

                // Compute router logits on GPU and copy tiny [expertCount] vector to pinned host
                LaunchGemv(GgufType.F32, _dRouterLogits, _dNormX, lw.FfnGateInpWeight, _dim, expertCount, lw.FfnGateInpBias, IntPtr.Zero, stream);
                CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogits, _dRouterLogits, (nuint)(expertCount * sizeof(float)), stream), "MemcpyDtoHAsync(routerLogits)");
                CuDriver.Check(CuDriver.StreamSynchronize(stream), "StreamSynchronize(routerLogits)");

                QuantKernels.SoftmaxTopK((float*)_hRouterLogits, expertCount, topK, selectedIndices, selectedWeights, _weights.NormTopK);
                if (_modesTopP > 0f && _modesTopP < 1f)
                {
                    QuantKernels.ApplyMoDesTopP(selectedIndices, selectedWeights, topK, _modesTopP);
                }

                if (canFusedQ4KSwiglu)
                {
                    // Pass 1: reuse the single cached Q8_1 normX across all topK experts' fused Gate+Up+SwiGLU!
                    for (int k = 0; k < topK; k++)
                    {
                        int e = selectedIndices[k];
                        if (e < 0 || selectedWeights[k] <= 0f) continue;
                        IntPtr dGateE = lw.FfnGateExpsWeight + (nint)(e * lw.GateExpertSliceBytes);
                        IntPtr dUpE = lw.FfnUpExpsWeight + (nint)(e * lw.UpExpertSliceBytes);
                        IntPtr dActK = _dMoeActs + (nint)((long)k * expFfnDim * sizeof(float));
                        LaunchSwigluFusedQ8(dActK, dGateE, dUpE, _dim, expFfnDim, stream);
                    }

                    // Pass 2: Down projection + weighted residual accumulate into _dX
                    bool fusedQ4KDownAdd = lw.FfnDownType == GgufType.Q4_K && CanUseQ8Gemv(GgufType.Q4_K, expFfnDim);
                    for (int k = 0; k < topK; k++)
                    {
                        int e = selectedIndices[k];
                        if (e < 0 || selectedWeights[k] <= 0f) continue;
                        float w = selectedWeights[k] * resScale;
                        IntPtr dActK = _dMoeActs + (nint)((long)k * expFfnDim * sizeof(float));
                        IntPtr dDownE = lw.FfnDownExpsWeight + (nint)(e * lw.DownExpertSliceBytes);
                        IntPtr dDownBiasE = lw.FfnDownExpsBias != IntPtr.Zero
                            ? lw.FfnDownExpsBias + (nint)((long)e * _dim * sizeof(float))
                            : IntPtr.Zero;
                        if (fusedQ4KDownAdd)
                        {
                            LaunchQuantQ8_1(dActK, expFfnDim, stream);
                            LaunchGemvQ4KWeightedAddQ8(_dX, dDownE, dDownBiasE, expFfnDim, _dim, w, stream);
                        }
                        else
                        {
                            LaunchLinearSingle(lw.FfnDownType, _dFfnOut, dActK, dDownE, expFfnDim, _dim, dDownBiasE, IntPtr.Zero, stream);
                            LaunchVecAddWeighted(_dX, _dFfnOut, w, _dim, stream);
                        }
                    }
                }
                else if (_isGptOss && lw.FfnGateType == GgufType.MXFP4 && lw.FfnUpType == GgufType.MXFP4)
                {
                    bool fusedDownMxfp4 = lw.FfnDownType == GgufType.MXFP4;
                    for (int k = 0; k < topK; k++)
                    {
                        int e = selectedIndices[k];
                        if (e < 0 || selectedWeights[k] <= 0f) continue;
                        float w = selectedWeights[k] * resScale;
                        IntPtr dGateE = lw.FfnGateExpsWeight + (nint)(e * lw.GateExpertSliceBytes);
                        IntPtr dUpE = lw.FfnUpExpsWeight + (nint)(e * lw.UpExpertSliceBytes);
                        IntPtr dDownE = lw.FfnDownExpsWeight + (nint)(e * lw.DownExpertSliceBytes);
                        IntPtr dGateBiasE = lw.FfnGateExpsBias != IntPtr.Zero
                            ? lw.FfnGateExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                            : IntPtr.Zero;
                        IntPtr dUpBiasE = lw.FfnUpExpsBias != IntPtr.Zero
                            ? lw.FfnUpExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                            : IntPtr.Zero;
                        IntPtr dDownBiasE = lw.FfnDownExpsBias != IntPtr.Zero
                            ? lw.FfnDownExpsBias + (nint)((long)e * _dim * sizeof(float))
                            : IntPtr.Zero;

                        LaunchGemvMxfp4SwigluOai(_dFfnAct, _dNormX, dGateE, dUpE, dGateBiasE, dUpBiasE, _dim, expFfnDim, hStream: stream);
                        if (fusedDownMxfp4)
                        {
                            LaunchGemvMxfp4WeightedAdd(_dX, _dFfnAct, dDownE, dDownBiasE, expFfnDim, _dim, w, stream);
                        }
                        else
                        {
                            LaunchLinearSingle(lw.FfnDownType, _dFfnOut, _dFfnAct, dDownE, expFfnDim, _dim, dDownBiasE, IntPtr.Zero, stream);
                            LaunchVecAddWeighted(_dX, _dFfnOut, w, _dim, stream);
                        }
                    }
                }
                else
                {
                    for (int k = 0; k < topK; k++)
                    {
                        int e = selectedIndices[k];
                        if (e < 0 || selectedWeights[k] <= 0f) continue;
                        float w = selectedWeights[k] * resScale;
                        IntPtr dGateE = lw.FfnGateExpsWeight + (nint)(e * lw.GateExpertSliceBytes);
                        IntPtr dUpE = lw.FfnUpExpsWeight + (nint)(e * lw.UpExpertSliceBytes);
                        IntPtr dDownE = lw.FfnDownExpsWeight + (nint)(e * lw.DownExpertSliceBytes);
                        IntPtr dGateBiasE = lw.FfnGateExpsBias != IntPtr.Zero
                            ? lw.FfnGateExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                            : IntPtr.Zero;
                        IntPtr dUpBiasE = lw.FfnUpExpsBias != IntPtr.Zero
                            ? lw.FfnUpExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                            : IntPtr.Zero;
                        IntPtr dDownBiasE = lw.FfnDownExpsBias != IntPtr.Zero
                            ? lw.FfnDownExpsBias + (nint)((long)e * _dim * sizeof(float))
                            : IntPtr.Zero;

                        CuDriver.Check(CuDriver.EventRecord(_eventNormDone, stream), "EventRecord(moeNorm)");
                        CuDriver.Check(CuDriver.StreamWaitEvent(_streamK, _eventNormDone, 0), "StreamWaitEvent(moeUp)");

                        LaunchGemv(lw.FfnGateType, _dGate, _dNormX, dGateE, _dim, expFfnDim, dGateBiasE, IntPtr.Zero, stream);
                        LaunchGemv(lw.FfnUpType, _dUp, _dNormX, dUpE, _dim, expFfnDim, dUpBiasE, IntPtr.Zero, _streamK);

                        CuDriver.Check(CuDriver.EventRecord(_eventKDone, _streamK), "EventRecord(moeUpDone)");
                        CuDriver.Check(CuDriver.StreamWaitEvent(stream, _eventKDone, 0), "StreamWaitEvent(moeUpDone)");

                        if (_isGptOss)
                            LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);
                        else
                            LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);

                        LaunchLinearSingle(lw.FfnDownType, _dFfnOut, _dFfnAct, dDownE, expFfnDim, _dim, dDownBiasE, IntPtr.Zero, stream);
                        LaunchVecAddWeighted(_dX, _dFfnOut, w, _dim, stream);
                    }
                }
            }
        }
        else if (_expertSlabCache != null)
        {
            // Track B-CUDA: Strata-style dynamic per-expert LFU+LRU VRAM slab cache
            // Single sync per layer + concurrent GPU-hit / CPU-miss execution + async off-critical-path promotion!
            int localLayer = modelLayer - StartLayer;
            if (localLayer == _firstMoeLocalLayer)
            {
                _expertSlabCache.BeginTokenEpoch(stream);
            }

            var hostLayer = _weights.Layers[modelLayer];
            bool canFusedQ4KSwiglu = !_isGptOss
                && lw.FfnGateType == GgufType.Q4_K
                && lw.FfnUpType == GgufType.Q4_K
                && hostLayer.FfnGateExpsBias == null
                && hostLayer.FfnUpExpsBias == null
                && CanUseQ8Gemv(GgufType.Q4_K, _dim);

            bool canFusedQ8_0Swiglu = !_isGptOss
                && lw.FfnGateType == GgufType.Q8_0
                && lw.FfnUpType == GgufType.Q8_0
                && CanUseQ8Gemv(GgufType.Q8_0, _dim);

            bool canFusedMxfp4Q8 = _isGptOss
                && lw.FfnGateType == GgufType.MXFP4
                && lw.FfnUpType == GgufType.MXFP4
                && lw.FfnDownType == GgufType.MXFP4
                && CanUseQ8Gemv(GgufType.MXFP4, _dim)
                && CanUseQ8Gemv(GgufType.MXFP4, expFfnDim);

            LaunchAttnOrFfnNorm(lw.FfnNormWeight, canFusedQ4KSwiglu || canFusedQ8_0Swiglu || canFusedMxfp4Q8, stream);
            LaunchGemv(GgufType.F32, _dRouterLogits, _dNormX, lw.FfnGateInpWeight, _dim, expertCount, lw.FfnGateInpBias, IntPtr.Zero, stream);
            // Piggyback _dNormX (~8 KB = ~0.6 us PCIe) into the SAME single router sync so CPU misses overlap GPU hits with ZERO 2nd sync!
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogits, _dRouterLogits, (nuint)(expertCount * sizeof(float)), stream), "MemcpyDtoHAsync(slabRouterLogits)");
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hMoeNormX, _dNormX, (nuint)(_dim * sizeof(float)), stream), "MemcpyDtoHAsync(slabNormX)");
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "StreamSynchronize(slabRouterLogits)");

            QuantKernels.SoftmaxTopK((float*)_hRouterLogits, expertCount, topK, selectedIndices, selectedWeights, _weights.NormTopK);
            if (_modesTopP > 0f && _modesTopP < 1f)
            {
                QuantKernels.ApplyMoDesTopP(selectedIndices, selectedWeights, topK, _modesTopP);
            }
            _expertSlabCache.RecordActualExpertsForFateRecall(localLayer, selectedIndices, topK);

            _expertSlabCache.BeginLayerPinEpoch();

            var gpuSlabs = stackalloc ExpertSlabPointers[topK];
            float* gpuWeights = stackalloc float[topK];
            var strixe2Slabs = stackalloc ExpertSlabPointers[topK];
            float* strixe2Weights = stackalloc float[topK];
            int* cpuMissIndices = stackalloc int[topK];
            float* cpuMissWeights = stackalloc float[topK];
            int gpuCount = 0;
            int strixe2Count = 0;
            int cpuMissCount = 0;

            // Partition into native GPU slab hits, STRIXE2 HTQ2 GPU slab hits, and CPU misses (skipping MoDES-pruned slots)
            for (int k = 0; k < topK; k++)
            {
                if (selectedIndices[k] < 0 || selectedWeights[k] <= 0f)
                    continue;
                float w = selectedWeights[k] * resScale;
                if (_expertSlabCache.TryGetHit(localLayer, selectedIndices[k], stream, out var slabPtrs))
                {
                    if (slabPtrs.QuantTag == ExpertSlabQuantTag.Strixe2Htq2)
                    {
                        strixe2Slabs[strixe2Count] = slabPtrs;
                        strixe2Weights[strixe2Count] = w;
                        strixe2Count++;
                    }
                    else
                    {
                        gpuSlabs[gpuCount] = slabPtrs;
                        gpuWeights[gpuCount] = w;
                        gpuCount++;
                    }
                }
                else
                {
                    cpuMissIndices[cpuMissCount] = selectedIndices[k];
                    cpuMissWeights[cpuMissCount] = w;
                    cpuMissCount++;
                }
            }

            // Step 1b: Execute STRIXE2 2.25 bpw HTQ2 cold-expert GPU slab hits (with per-layer FlatQuant rotation strictly when absorbed)
            if (strixe2Count > 0)
            {
                IntPtr xSrcForWht = _dNormX;
                if (_expertSlabCache.IsStrixe2LayerFlatQuantAbsorbed(localLayer) && HasFlatQuantForLayer(localLayer) && _dFlatQuantX != IntPtr.Zero)
                {
                    LaunchFlatQuantKroneckerRotate(_dNormX, _dFlatQuantX, localLayer, batchSize: 1, hStream: stream);
                    xSrcForWht = _dFlatQuantX;
                }

                bool useDp4a = CanUseStrixe2Htq2Dp4a(_dim) && CanUseStrixe2Htq2Dp4a(expFfnDim);
                if (useDp4a)
                {
                    // Single fused WHT-64 + Q8_64 launch reused across all strixe2Count Gate+Up launches!
                    LaunchWht64ToQ8_64(xSrcForWht, _dStrixeWhtDim, _dim, batchSize: 1, hStream: stream);
                    for (int i = 0; i < strixe2Count; i++)
                    {
                        LaunchGemvStrixe2Htq2Dp4a(strixe2Slabs[i].GatePtr, strixe2Slabs[i].GateScalesPtr, _dStrixeWhtDim, _dGate, expFfnDim, _dim, stream);
                        LaunchGemvStrixe2Htq2Dp4a(strixe2Slabs[i].UpPtr, strixe2Slabs[i].UpScalesPtr, _dStrixeWhtDim, _dUp, expFfnDim, _dim, stream);
                        if (_isGptOss)
                            LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);
                        else
                            LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);
                        LaunchWht64ToQ8_64(_dFfnAct, _dStrixeWhtFfn, expFfnDim, batchSize: 1, hStream: stream);
                        LaunchGemvStrixe2Htq2Dp4a(strixe2Slabs[i].DownPtr, strixe2Slabs[i].DownScalesPtr, _dStrixeWhtFfn, _dFfnOut, _dim, expFfnDim, stream);
                        LaunchVecAddWeighted(_dX, _dFfnOut, strixe2Weights[i], _dim, stream);
                    }
                }
                else
                {
                    LaunchWht64Transform(xSrcForWht, _dStrixeWhtDim, _dim, batchSize: 1, hStream: stream);
                    for (int i = 0; i < strixe2Count; i++)
                    {
                        LaunchGemvStrixe2Htq2(strixe2Slabs[i].GatePtr, strixe2Slabs[i].GateScalesPtr, _dStrixeWhtDim, _dGate, expFfnDim, _dim, stream);
                        LaunchGemvStrixe2Htq2(strixe2Slabs[i].UpPtr, strixe2Slabs[i].UpScalesPtr, _dStrixeWhtDim, _dUp, expFfnDim, _dim, stream);
                        if (_isGptOss)
                            LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);
                        else
                            LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);
                        LaunchWht64Transform(_dFfnAct, _dStrixeWhtFfn, expFfnDim, batchSize: 1, hStream: stream);
                        LaunchGemvStrixe2Htq2(strixe2Slabs[i].DownPtr, strixe2Slabs[i].DownScalesPtr, _dStrixeWhtFfn, _dFfnOut, _dim, expFfnDim, stream);
                        LaunchVecAddWeighted(_dX, _dFfnOut, strixe2Weights[i], _dim, stream);
                    }
                }
            }

            // Step 1: Launch ALL GPU-hit experts asynchronously on compute stream FIRST!
            if (gpuCount > 0)
            {
                if (canFusedQ4KSwiglu)
                {
                    int* hIdx = (int*)_hSelectedIndices;
                    float* hW = (float*)_hSelectedWeights;
                    for (int i = 0; i < gpuCount; i++)
                    {
                        hIdx[i] = gpuSlabs[i].SlabIndex;
                        hW[i] = gpuWeights[i];
                    }
                    CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dSelectedIndices, _hSelectedIndices, (nuint)(gpuCount * sizeof(int)), stream), "MemcpyHtoDAsync(slabIdx)");
                    CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dSelectedWeights, _hSelectedWeights, (nuint)(gpuCount * sizeof(float)), stream), "MemcpyHtoDAsync(slabW)");

                    long slabStride = _expertSlabCache.SlabBytes;
                    LaunchGemvQ4KQ8MoeSwiglu(_expertSlabCache.GatePoolBase, _expertSlabCache.UpPoolBase, slabStride, slabStride, gpuCount, _dim, expFfnDim, stream);

                    if (lw.FfnDownType == GgufType.Q4_K && CanUseQ8Gemv(GgufType.Q4_K, expFfnDim))
                    {
                        LaunchQuantQ8_1Batch(_dMoeActs, expFfnDim, gpuCount, stream);
                        LaunchGemvQ4KQ8MoeDownReduce(
                            _expertSlabCache.DownPoolBase,
                            _expertSlabCache.GetDownBiasPoolBase(localLayer),
                            slabStride,
                            slabStride,
                            gpuCount,
                            expFfnDim,
                            _dim,
                            stream);
                    }
                    else
                    {
                        for (int i = 0; i < gpuCount; i++)
                        {
                            IntPtr dActI = _dMoeActs + (nint)((long)i * expFfnDim * sizeof(float));
                            LaunchLinearSingle(lw.FfnDownType, _dFfnOut, dActI, gpuSlabs[i].DownPtr, expFfnDim, _dim, gpuSlabs[i].DownBiasPtr, IntPtr.Zero, stream);
                            LaunchVecAddWeighted(_dX, _dFfnOut, gpuWeights[i], _dim, stream);
                        }
                    }
                }
                else if (canFusedQ8_0Swiglu && lw.FfnDownType == GgufType.Q8_0 && CanUseQ8Gemv(GgufType.Q8_0, expFfnDim))
                {
                    int* hIdx = (int*)_hSelectedIndices;
                    float* hW = (float*)_hSelectedWeights;
                    for (int i = 0; i < gpuCount; i++)
                    {
                        hIdx[i] = gpuSlabs[i].SlabIndex;
                        hW[i] = gpuWeights[i];
                    }
                    CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dSelectedIndices, _hSelectedIndices, (nuint)(gpuCount * sizeof(int)), stream), "MemcpyHtoDAsync(slabIdxQ8)");
                    CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dSelectedWeights, _hSelectedWeights, (nuint)(gpuCount * sizeof(float)), stream), "MemcpyHtoDAsync(slabWQ8)");

                    long slabStride = _expertSlabCache.SlabBytes;
                    LaunchGemvQ8_0Q8MoeSwiglu(
                        _expertSlabCache.GatePoolBase,
                        _expertSlabCache.UpPoolBase,
                        _expertSlabCache.GetGateBiasPoolBase(localLayer),
                        _expertSlabCache.GetUpBiasPoolBase(localLayer),
                        slabStride,
                        slabStride,
                        slabStride,
                        gpuCount,
                        _dim,
                        expFfnDim,
                        stream);
                    LaunchQuantQ8_1Batch(_dMoeActs, expFfnDim, gpuCount, stream);
                    LaunchGemvQ8_0Q8MoeDownReduce(
                        _expertSlabCache.DownPoolBase,
                        _expertSlabCache.GetDownBiasPoolBase(localLayer),
                        slabStride,
                        slabStride,
                        gpuCount,
                        expFfnDim,
                        _dim,
                        stream);
                }
                else if (canFusedMxfp4Q8)
                {
                    int* hIdx = (int*)_hSelectedIndices;
                    float* hW = (float*)_hSelectedWeights;
                    for (int i = 0; i < gpuCount; i++)
                    {
                        hIdx[i] = gpuSlabs[i].SlabIndex;
                        hW[i] = gpuWeights[i];
                    }
                    CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dSelectedIndices, _hSelectedIndices, (nuint)(gpuCount * sizeof(int)), stream), "MemcpyHtoDAsync(slabIdxMx)");
                    CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dSelectedWeights, _hSelectedWeights, (nuint)(gpuCount * sizeof(float)), stream), "MemcpyHtoDAsync(slabWMx)");

                    long slabStride = _expertSlabCache.SlabBytes;
                    LaunchGemvMxfp4Q8MoeGateUpSwigluOai(
                        _expertSlabCache.GatePoolBase,
                        _expertSlabCache.UpPoolBase,
                        _expertSlabCache.GetGateBiasPoolBase(localLayer),
                        _expertSlabCache.GetUpBiasPoolBase(localLayer),
                        slabStride,
                        slabStride,
                        slabStride,
                        gpuCount,
                        _dim,
                        expFfnDim,
                        hStream: stream);
                    LaunchQuantQ8_1Batch(_dMoeActs, expFfnDim, gpuCount, stream);
                    LaunchGemvMxfp4Q8MoeDownReduce(
                        _expertSlabCache.DownPoolBase,
                        _expertSlabCache.GetDownBiasPoolBase(localLayer),
                        slabStride,
                        slabStride,
                        gpuCount,
                        expFfnDim,
                        _dim,
                        stream);
                }
                else if (_isGptOss && lw.FfnGateType == GgufType.MXFP4 && lw.FfnUpType == GgufType.MXFP4)
                {
                    bool fusedDownMxfp4 = lw.FfnDownType == GgufType.MXFP4;
                    for (int i = 0; i < gpuCount; i++)
                    {
                        LaunchGemvMxfp4SwigluOai(_dFfnAct, _dNormX, gpuSlabs[i].GatePtr, gpuSlabs[i].UpPtr, gpuSlabs[i].GateBiasPtr, gpuSlabs[i].UpBiasPtr, _dim, expFfnDim, hStream: stream);
                        if (fusedDownMxfp4)
                        {
                            LaunchGemvMxfp4WeightedAdd(_dX, _dFfnAct, gpuSlabs[i].DownPtr, gpuSlabs[i].DownBiasPtr, expFfnDim, _dim, gpuWeights[i], stream);
                        }
                        else
                        {
                            LaunchLinearSingle(lw.FfnDownType, _dFfnOut, _dFfnAct, gpuSlabs[i].DownPtr, expFfnDim, _dim, gpuSlabs[i].DownBiasPtr, IntPtr.Zero, stream);
                            LaunchVecAddWeighted(_dX, _dFfnOut, gpuWeights[i], _dim, stream);
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < gpuCount; i++)
                    {
                        LaunchGemv(lw.FfnGateType, _dGate, _dNormX, gpuSlabs[i].GatePtr, _dim, expFfnDim, gpuSlabs[i].GateBiasPtr, IntPtr.Zero, stream);
                        LaunchGemv(lw.FfnUpType, _dUp, _dNormX, gpuSlabs[i].UpPtr, _dim, expFfnDim, gpuSlabs[i].UpBiasPtr, IntPtr.Zero, stream);
                        if (_isGptOss)
                            LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);
                        else
                            LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim, hStream: stream);
                        LaunchLinearSingle(lw.FfnDownType, _dFfnOut, _dFfnAct, gpuSlabs[i].DownPtr, expFfnDim, _dim, gpuSlabs[i].DownBiasPtr, IntPtr.Zero, stream);
                        LaunchVecAddWeighted(_dX, _dFfnOut, gpuWeights[i], _dim, stream);
                    }
                }
            }

            // Step 2: Execute CPU-SIMD misses CONCURRENTLY while GPU computes the hit experts!
            if (cpuMissCount > 0)
            {
                // Flush the WDDM user-mode command buffer immediately so GPU-hit experts begin
                // executing on GDDR6 physically in parallel with 8T pinned CPU cold-expert misses!
                if (gpuCount > 0 || strixe2Count > 0)
                {
                    _ = CuDriver.StreamQuery(stream);
                }

                int* nativeMissIdx = stackalloc int[cpuMissCount];
                float* nativeMissW = stackalloc float[cpuMissCount];
                int nativeMissCount = 0;

                float* hMoeOutPtr = (float*)_hMoeOut;
                new Span<float>(hMoeOutPtr, _dim).Clear();

                bool hasHostNativeWeights = hostLayer.FfnGateExpsWeight != null
                    && hostLayer.FfnUpExpsWeight != null
                    && hostLayer.FfnDownExpsWeight != null;

                for (int m = 0; m < cpuMissCount; m++)
                {
                    // Prefer fast multi-threaded AVX2+FMA native host weights on one-time CPU misses when present
                    // (async promotion below still populates VRAM with the compact STRIXE2 2.25 bpw HTQ2 slab!).
                    // Fall back to CPU STRIXE2 HTQ2 execution only when cold experts were stripped from the host GGUF.
                    if (!hasHostNativeWeights
                        && _expertSlabCache.TryGetStrixe2ColdExpert(localLayer, cpuMissIndices[m], out var strixe2, out int coldSlot)
                        && strixe2 != null)
                    {
                        ExecuteStrixe2ColdExpertCpu(localLayer, strixe2, coldSlot, (float*)_hMoeNormX, hMoeOutPtr, cpuMissWeights[m]);
                    }
                    else
                    {
                        nativeMissIdx[nativeMissCount] = cpuMissIndices[m];
                        nativeMissW[nativeMissCount] = cpuMissWeights[m];
                        nativeMissCount++;
                    }
                }

                if (nativeMissCount > 0)
                {
                    float[]? savedStrixeOut = nativeMissCount < cpuMissCount ? new float[_dim] : null;
                    if (savedStrixeOut != null)
                        new ReadOnlySpan<float>(hMoeOutPtr, _dim).CopyTo(savedStrixeOut);

                    QuantKernels.ExecuteMoeExpertsCpuSingle(
                        hostLayer.FfnGateExpsType, hostLayer.FfnGateExpsWeight, hostLayer.FfnGateExpsBias,
                        hostLayer.FfnUpExpsType, hostLayer.FfnUpExpsWeight, hostLayer.FfnUpExpsBias,
                        hostLayer.FfnDownExpsType, hostLayer.FfnDownExpsWeight, hostLayer.FfnDownExpsBias,
                        (float*)_hMoeNormX, _cpuMoeNormXSums, hMoeOutPtr,
                        nativeMissIdx, nativeMissW,
                        nativeMissCount, _dim, expFfnDim, _isGptOss,
                        useDualBusPool: true);

                    if (savedStrixeOut != null)
                    {
                        for (int i = 0; i < _dim; i++) hMoeOutPtr[i] += savedStrixeOut[i];
                    }
                }

                CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dFfnOut, _hMoeOut, (nuint)(_dim * sizeof(float)), stream), "MemcpyHtoDAsync(slabMissOut)");
                LaunchVecAdd(_dX, _dFfnOut, _dim, stream);

                // Step 3: Schedule async background H2D promotions onto dedicated copy stream (overlapped with GPU!)
                for (int m = 0; m < cpuMissCount; m++)
                {
                    _expertSlabCache.TryScheduleAsyncPromoteMiss(localLayer, cpuMissIndices[m], hostLayer, allowEviction: true, accessWeight: 1);
                }
            }

            // Step 4 (I1 Research #3): Fate zero-weight cross-layer MoE gate prefetch!
            // Uses Layer L's already-staged _hMoeNormX with Layer L+1's host router weights on CPU while GPU
            // finishes Layer L MoE + Layer L+1 Attention, prefetching predicted L+1 misses asynchronously on _copyStream.
            int nextLocalLayer = localLayer + 1;
            if (nextLocalLayer < LayerCount && _fatePrefetchEnabled)
            {
                var nextHostLayer = _weights.Layers[StartLayer + nextLocalLayer];
                if (nextHostLayer.IsMoe && nextHostLayer.FfnGateInpWeight != null)
                {
                    int* fatePredIdx = stackalloc int[topK];
                    float* fatePredW = stackalloc float[topK];
                    QuantKernels.RouterTopK(
                        (float*)_hMoeNormX,
                        nextHostLayer.FfnGateInpWeight,
                        nextHostLayer.FfnGateInpBias,
                        _dim,
                        expertCount,
                        topK,
                        fatePredIdx,
                        fatePredW,
                        _weights.NormTopK);

                    _expertSlabCache.RecordFatePredictions(nextLocalLayer, fatePredIdx, topK);
                    for (int k = 0; k < topK; k++)
                    {
                        _expertSlabCache.TryScheduleFatePrefetch(nextLocalLayer, fatePredIdx[k], nextHostLayer);
                    }
                }
            }
        }
        else
        {
            // Tiered CPU-SIMD expert execution (copies only dim*4 bytes to pinned host RAM!)
            LaunchRmsNorm(_dX, lw.FfnNormWeight, _dNormX, _dim, _weights.RmsNormEps, hStream: stream);
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hMoeNormX, _dNormX, (nuint)(_dim * sizeof(float)), stream), "MemcpyDtoHAsync(moeNormX)");
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "StreamSynchronize(moeNormX)");

            float* hNormX = (float*)_hMoeNormX;
            float* hOut = (float*)_hMoeOut;
            var hostLayer = _weights.Layers[modelLayer];

            QuantKernels.RouterTopK(
                hNormX,
                hostLayer.FfnGateInpWeight,
                hostLayer.FfnGateInpBias,
                _dim,
                expertCount,
                topK,
                selectedIndices,
                selectedWeights,
                _weights.NormTopK);

            if (_modesTopP > 0f && _modesTopP < 1f)
            {
                QuantKernels.ApplyMoDesTopP(selectedIndices, selectedWeights, topK, _modesTopP);
            }

            int* activeIndices = stackalloc int[topK];
            float* scaledWeights = stackalloc float[topK];
            int activeCount = 0;
            for (int k = 0; k < topK; k++)
            {
                if (selectedIndices[k] < 0 || selectedWeights[k] <= 0f) continue;
                activeIndices[activeCount] = selectedIndices[k];
                scaledWeights[activeCount] = selectedWeights[k] * resScale;
                activeCount++;
            }

            QuantKernels.ExecuteMoeExpertsCpuSingle(
                hostLayer.FfnGateExpsType, hostLayer.FfnGateExpsWeight, hostLayer.FfnGateExpsBias,
                hostLayer.FfnUpExpsType, hostLayer.FfnUpExpsWeight, hostLayer.FfnUpExpsBias,
                hostLayer.FfnDownExpsType, hostLayer.FfnDownExpsWeight, hostLayer.FfnDownExpsBias,
                hNormX, _cpuMoeNormXSums, hOut,
                activeIndices, scaledWeights,
                activeCount, _dim, expFfnDim, _isGptOss);

            CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dFfnOut, _hMoeOut, (nuint)(_dim * sizeof(float)), stream), "MemcpyHtoDAsync(moeOut)");
            LaunchVecAdd(_dX, _dFfnOut, _dim, stream);
        }

        // Optional shared expert (runs directly on GPU if present)
        if (lw.FfnGateShexpWeight != IntPtr.Zero)
        {
            int shexpDim = lw.SharedExpertFfnDim;
            LaunchLinearSingle(lw.FfnGateShexpType, _dGate, _dNormX, lw.FfnGateShexpWeight, _dim, shexpDim, IntPtr.Zero, IntPtr.Zero, stream);
            LaunchLinearSingle(lw.FfnUpShexpType, _dUp, _dNormX, lw.FfnUpShexpWeight, _dim, shexpDim, IntPtr.Zero, IntPtr.Zero, stream);
            LaunchSwiglu(_dGate, _dUp, _dFfnAct, shexpDim, hStream: stream);
            LaunchLinearSingle(lw.FfnDownShexpType, _dFfnOut, _dFfnAct, lw.FfnDownShexpWeight, shexpDim, _dim, IntPtr.Zero, IntPtr.Zero, stream);

            float shexpScale = resScale;
            if (lw.FfnGateInpShexpWeight != IntPtr.Zero)
            {
                LaunchGemv(GgufType.F32, _dRouterLogits, _dNormX, lw.FfnGateInpShexpWeight, _dim, 1, IntPtr.Zero, IntPtr.Zero, stream);
                CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogits, _dRouterLogits, sizeof(float), stream), "MemcpyDtoHAsync(shexpGate)");
                CuDriver.Check(CuDriver.StreamSynchronize(stream), "StreamSynchronize(shexpGate)");
                float gateVal = *(float*)_hRouterLogits;
                shexpScale *= 1.0f / (1.0f + MathF.Exp(-gateVal));
            }
            LaunchVecAddWeighted(_dX, _dFfnOut, shexpScale, _dim, stream);
        }
    }

    private void LaunchMoeFfnBatch(int modelLayer, GpuLayerWeights lw, int batchSize, bool isSpecVerify = false)
    {
        int expertCount = _weights.ExpertCount;
        int topK = _weights.ExpertUsedCount;
        int expFfnDim = _weights.ExpertFeedForwardLength;
        float resScale = _useResidualScale ? _weights.ResidualScale : 1.0f;

        LaunchRmsNormBatch(_dXBatch, lw.FfnNormWeight, _dNormXBatch, _dim, _weights.RmsNormEps, batchSize);

        int[] batchIndices = _moeBatchIndices!;
        float[] batchWeights = _moeBatchWeights!;
        int[] sortedSlots = _moeSortedSlots!;
        int totalSlots = batchSize * topK;

        if (lw.MoeOnGpu)
        {
            // Router GEMM on GPU -> copy [batchSize * expertCount] floats to pinned host
            LaunchGemmBatch(GgufType.F32, _dRouterLogitsBatch, _dNormXBatch, lw.FfnGateInpWeight, _dim, expertCount, batchSize, lw.FfnGateInpBias);
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogitsBatch, _dRouterLogitsBatch, (nuint)((long)batchSize * expertCount * sizeof(float)), IntPtr.Zero), "MemcpyDtoHAsync(routerLogitsBatch)");
            CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "StreamSynchronize(routerLogitsBatch)");

            float* pRouterBatch = (float*)_hRouterLogitsBatch;
            fixed (int* pIdx = batchIndices)
            fixed (float* pW = batchWeights)
            {
                for (int t = 0; t < batchSize; t++)
                {
                    QuantKernels.SoftmaxTopK(
                        pRouterBatch + (long)t * expertCount,
                        expertCount,
                        topK,
                        pIdx + t * topK,
                        pW + t * topK,
                        _weights.NormTopK);
                }
            }

            if (isSpecVerify && _moeSpecBudget > 0)
            {
                QuantKernels.ApplyMoeSpecBudget(batchIndices, batchWeights, batchSize, topK, expertCount, _moeSpecBudget);
            }

            SortMoESlotsByExpert(batchIndices, sortedSlots, totalSlots);

            int[] groupTok = _moeGroupTokenIds!;
            float[] groupW = _moeGroupWeights!;

            int gStart = 0;
            while (gStart < totalSlots)
            {
                int e = batchIndices[sortedSlots[gStart]];
                int gEnd = gStart + 1;
                while (gEnd < totalSlots && batchIndices[sortedSlots[gEnd]] == e)
                    gEnd++;
                if (e < 0)
                {
                    gStart = gEnd;
                    continue;
                }

                int groupCount = gEnd - gStart;
                IntPtr dGateE = lw.FfnGateExpsWeight + (nint)(e * lw.GateExpertSliceBytes);
                IntPtr dUpE = lw.FfnUpExpsWeight + (nint)(e * lw.UpExpertSliceBytes);
                IntPtr dDownE = lw.FfnDownExpsWeight + (nint)(e * lw.DownExpertSliceBytes);
                IntPtr dGateBiasE = lw.FfnGateExpsBias != IntPtr.Zero
                    ? lw.FfnGateExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                    : IntPtr.Zero;
                IntPtr dUpBiasE = lw.FfnUpExpsBias != IntPtr.Zero
                    ? lw.FfnUpExpsBias + (nint)((long)e * expFfnDim * sizeof(float))
                    : IntPtr.Zero;
                IntPtr dDownBiasE = lw.FfnDownExpsBias != IntPtr.Zero
                    ? lw.FfnDownExpsBias + (nint)((long)e * _dim * sizeof(float))
                    : IntPtr.Zero;

                if (groupCount == 1)
                {
                    int slot = sortedSlots[gStart];
                    int tok = slot / topK;
                    float w = batchWeights[slot] * resScale;
                    IntPtr dNormT = _dNormXBatch + (nint)((long)tok * _dim * sizeof(float));
                    IntPtr dXT = _dXBatch + (nint)((long)tok * _dim * sizeof(float));

                    LaunchLinearSingle(lw.FfnGateType, _dGate, dNormT, dGateE, _dim, expFfnDim, dGateBiasE);
                    LaunchLinearSingle(lw.FfnUpType, _dUp, dNormT, dUpE, _dim, expFfnDim, dUpBiasE);
                    if (_isGptOss)
                        LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim);
                    else
                        LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim);
                    LaunchLinearSingle(lw.FfnDownType, _dFfnOut, _dFfnAct, dDownE, expFfnDim, _dim, dDownBiasE);
                    LaunchVecAddWeighted(dXT, _dFfnOut, w, _dim);
                }
                else
                {
                    for (int j = 0; j < groupCount; j++)
                    {
                        int slot = sortedSlots[gStart + j];
                        groupTok[j] = slot / topK;
                        groupW[j] = batchWeights[slot] * resScale;
                    }

                    fixed (int* pTok = groupTok)
                    fixed (float* pGW = groupW)
                    {
                        _gpu.CopyToDevice(_dMoeRowIndices, (IntPtr)pTok, (nuint)(groupCount * sizeof(int)));
                        _gpu.CopyToDevice(_dMoeRowWeights, (IntPtr)pGW, (nuint)(groupCount * sizeof(float)));
                    }

                    LaunchMoeGatherRows(_dNormXBatch, _dMoeGatherX, _dMoeRowIndices, _dim, groupCount);
                    LaunchGemmBatch(lw.FfnGateType, _dGateBatch, _dMoeGatherX, dGateE, _dim, expFfnDim, groupCount, dGateBiasE);
                    LaunchGemmBatch(lw.FfnUpType, _dUpBatch, _dMoeGatherX, dUpE, _dim, expFfnDim, groupCount, dUpBiasE);
                    if (_isGptOss)
                        LaunchSwigluOai(_dGateBatch, _dUpBatch, _dFfnActBatch, groupCount * expFfnDim);
                    else
                        LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, groupCount * expFfnDim);
                    LaunchGemmBatch(lw.FfnDownType, _dMoeGatherOut, _dFfnActBatch, dDownE, expFfnDim, _dim, groupCount, dDownBiasE);
                    LaunchMoeScatterAddRows(_dMoeGatherOut, _dXBatch, _dMoeRowIndices, _dMoeRowWeights, _dim, groupCount);
                }

                gStart = gEnd;
            }
        }
        else if (_expertSlabCache != null)
        {
            // Track B-CUDA batched prefill: run slab-cached (and free-slab warmed) experts on GPU,
            // and route remaining misses to CPU-SIMD without mid-prefill eviction stalls!
            int localLayer = modelLayer - StartLayer;
            var hostLayer = _weights.Layers[modelLayer];

            LaunchGemmBatch(GgufType.F32, _dRouterLogitsBatch, _dNormXBatch, lw.FfnGateInpWeight, _dim, expertCount, batchSize, lw.FfnGateInpBias);
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogitsBatch, _dRouterLogitsBatch, (nuint)((long)batchSize * expertCount * sizeof(float)), IntPtr.Zero), "MemcpyDtoHAsync(slabRouterBatch)");
            CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "StreamSynchronize(slabRouterBatch)");

            float* pRouterBatch = (float*)_hRouterLogitsBatch;
            fixed (int* pIdx = batchIndices)
            fixed (float* pW = batchWeights)
            {
                for (int t = 0; t < batchSize; t++)
                {
                    QuantKernels.SoftmaxTopK(
                        pRouterBatch + (long)t * expertCount,
                        expertCount,
                        topK,
                        pIdx + t * topK,
                        pW + t * topK,
                        _weights.NormTopK);
                }
            }

            if (isSpecVerify && _moeSpecBudget > 0)
            {
                QuantKernels.ApplyMoeSpecBudget(batchIndices, batchWeights, batchSize, topK, expertCount, _moeSpecBudget);
            }

            SortMoESlotsByExpert(batchIndices, sortedSlots, totalSlots);

            _expertSlabCache.BeginTokenEpoch(IntPtr.Zero);
            _expertSlabCache.BeginLayerPinEpoch();

            int[] groupTok = _moeGroupTokenIds!;
            float[] groupW = _moeGroupWeights!;
            bool copiedNormBatch = false;
            bool anyCpuMiss = false;
            float* hNormBatch = (float*)_hMoeNormXBatch;
            float* hOutBatch = (float*)_hMoeOutBatch;
            int normChunks = Math.Max(1, (_dim + 31) / 32);
            int expFfnChunks = Math.Max(1, (expFfnDim + 31) / 32);
            long gateSlice = (long)expFfnDim * GgufTypes.GetRowBytes(hostLayer.FfnGateExpsType, _dim);
            long upSlice = (long)expFfnDim * GgufTypes.GetRowBytes(hostLayer.FfnUpExpsType, _dim);
            long downSlice = (long)_dim * GgufTypes.GetRowBytes(hostLayer.FfnDownExpsType, expFfnDim);

            int gStart = 0;
            while (gStart < totalSlots)
            {
                int e = batchIndices[sortedSlots[gStart]];
                int gEnd = gStart + 1;
                while (gEnd < totalSlots && batchIndices[sortedSlots[gEnd]] == e)
                    gEnd++;
                if (e < 0)
                {
                    gStart = gEnd;
                    continue;
                }

                int groupCount = gEnd - gStart;
                // Only promote multi-token hot experts (groupCount >= 2) into free slabs during prefill
                // so precious VRAM slabs fill with genuinely frequent experts instead of 1-token cold noise!
                bool onGpu = _expertSlabCache.TryGetHit(localLayer, e, IntPtr.Zero, out var slab)
                    || (groupCount >= 2 && _expertSlabCache.TryPromoteMiss(localLayer, e, hostLayer, allowEviction: false, accessWeight: groupCount, IntPtr.Zero, out slab));

                if (onGpu)
                {
                    if (slab.QuantTag == ExpertSlabQuantTag.Strixe2Htq2)
                    {
                        // STRIXE2 2.25 bpw HTQ2 slab: NEVER feed HTQ2 planes into native Q4_K/Q8_0 GEMM!
                        // Execute exact per-token FlatQuant rotation (when absorbed) + WHT-64 + HTQ2 GEMV.
                        bool applyFq = _expertSlabCache.IsStrixe2LayerFlatQuantAbsorbed(localLayer)
                            && HasFlatQuantForLayer(localLayer)
                            && _dFlatQuantX != IntPtr.Zero;
                        for (int j = 0; j < groupCount; j++)
                        {
                            int slot = sortedSlots[gStart + j];
                            int tok = slot / topK;
                            float w = batchWeights[slot] * resScale;
                            IntPtr dNormT = _dNormXBatch + (nint)((long)tok * _dim * sizeof(float));
                            IntPtr dXT = _dXBatch + (nint)((long)tok * _dim * sizeof(float));

                            IntPtr xSrcForWht = dNormT;
                            if (applyFq)
                            {
                                LaunchFlatQuantKroneckerRotate(dNormT, _dFlatQuantX, localLayer, batchSize: 1);
                                xSrcForWht = _dFlatQuantX;
                            }
                            if (CanUseStrixe2Htq2Dp4a(_dim) && CanUseStrixe2Htq2Dp4a(expFfnDim))
                            {
                                LaunchWht64ToQ8_64(xSrcForWht, _dStrixeWhtDim, _dim, batchSize: 1);
                                LaunchGemvStrixe2Htq2Dp4a(slab.GatePtr, slab.GateScalesPtr, _dStrixeWhtDim, _dGate, expFfnDim, _dim);
                                LaunchGemvStrixe2Htq2Dp4a(slab.UpPtr, slab.UpScalesPtr, _dStrixeWhtDim, _dUp, expFfnDim, _dim);
                                if (_isGptOss)
                                    LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim);
                                else
                                    LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim);
                                LaunchWht64ToQ8_64(_dFfnAct, _dStrixeWhtFfn, expFfnDim, batchSize: 1);
                                LaunchGemvStrixe2Htq2Dp4a(slab.DownPtr, slab.DownScalesPtr, _dStrixeWhtFfn, _dFfnOut, _dim, expFfnDim);
                            }
                            else
                            {
                                LaunchWht64Transform(xSrcForWht, _dStrixeWhtDim, _dim, batchSize: 1);
                                LaunchGemvStrixe2Htq2(slab.GatePtr, slab.GateScalesPtr, _dStrixeWhtDim, _dGate, expFfnDim, _dim);
                                LaunchGemvStrixe2Htq2(slab.UpPtr, slab.UpScalesPtr, _dStrixeWhtDim, _dUp, expFfnDim, _dim);
                                if (_isGptOss)
                                    LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim);
                                else
                                    LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim);
                                LaunchWht64Transform(_dFfnAct, _dStrixeWhtFfn, expFfnDim, batchSize: 1);
                                LaunchGemvStrixe2Htq2(slab.DownPtr, slab.DownScalesPtr, _dStrixeWhtFfn, _dFfnOut, _dim, expFfnDim);
                            }
                            LaunchVecAddWeighted(dXT, _dFfnOut, w, _dim);
                        }
                    }
                    else if (groupCount == 1)
                    {
                        int slot = sortedSlots[gStart];
                        int tok = slot / topK;
                        float w = batchWeights[slot] * resScale;
                        IntPtr dNormT = _dNormXBatch + (nint)((long)tok * _dim * sizeof(float));
                        IntPtr dXT = _dXBatch + (nint)((long)tok * _dim * sizeof(float));

                        LaunchLinearSingle(lw.FfnGateType, _dGate, dNormT, slab.GatePtr, _dim, expFfnDim, slab.GateBiasPtr);
                        LaunchLinearSingle(lw.FfnUpType, _dUp, dNormT, slab.UpPtr, _dim, expFfnDim, slab.UpBiasPtr);
                        if (_isGptOss)
                            LaunchSwigluOai(_dGate, _dUp, _dFfnAct, expFfnDim);
                        else
                            LaunchSwiglu(_dGate, _dUp, _dFfnAct, expFfnDim);
                        LaunchLinearSingle(lw.FfnDownType, _dFfnOut, _dFfnAct, slab.DownPtr, expFfnDim, _dim, slab.DownBiasPtr);
                        LaunchVecAddWeighted(dXT, _dFfnOut, w, _dim);
                    }
                    else
                    {
                        for (int j = 0; j < groupCount; j++)
                        {
                            int slot = sortedSlots[gStart + j];
                            groupTok[j] = slot / topK;
                            groupW[j] = batchWeights[slot] * resScale;
                        }

                        fixed (int* pTok = groupTok)
                        fixed (float* pGW = groupW)
                        {
                            _gpu.CopyToDevice(_dMoeRowIndices, (IntPtr)pTok, (nuint)(groupCount * sizeof(int)));
                            _gpu.CopyToDevice(_dMoeRowWeights, (IntPtr)pGW, (nuint)(groupCount * sizeof(float)));
                        }

                        LaunchMoeGatherRows(_dNormXBatch, _dMoeGatherX, _dMoeRowIndices, _dim, groupCount);
                        LaunchGemmBatch(lw.FfnGateType, _dGateBatch, _dMoeGatherX, slab.GatePtr, _dim, expFfnDim, groupCount, slab.GateBiasPtr);
                        LaunchGemmBatch(lw.FfnUpType, _dUpBatch, _dMoeGatherX, slab.UpPtr, _dim, expFfnDim, groupCount, slab.UpBiasPtr);
                        if (_isGptOss)
                            LaunchSwigluOai(_dGateBatch, _dUpBatch, _dFfnActBatch, groupCount * expFfnDim);
                        else
                            LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, groupCount * expFfnDim);
                        LaunchGemmBatch(lw.FfnDownType, _dMoeGatherOut, _dFfnActBatch, slab.DownPtr, expFfnDim, _dim, groupCount, slab.DownBiasPtr);
                        LaunchMoeScatterAddRows(_dMoeGatherOut, _dXBatch, _dMoeRowIndices, _dMoeRowWeights, _dim, groupCount);
                    }
                }
                else
                {
                    if (!copiedNormBatch)
                    {
                        nuint batchBytes = (nuint)((long)batchSize * _dim * sizeof(float));
                        CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hMoeNormXBatch, _dNormXBatch, batchBytes, IntPtr.Zero), "MemcpyDtoHAsync(slabMissNormBatch)");
                        CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "StreamSynchronize(slabMissNormBatch)");
                        new Span<float>(hOutBatch, batchSize * _dim).Clear();
                        copiedNormBatch = true;
                    }

                    for (int j = 0; j < groupCount; j++)
                    {
                        int tok = sortedSlots[gStart + j] / topK;
                        float* srcRow = hNormBatch + (long)tok * _dim;
                        float* dstRow = _cpuMoeBatchX + (long)j * _dim;
                        Buffer.MemoryCopy(srcRow, dstRow, (ulong)_dim * sizeof(float), (ulong)_dim * sizeof(float));
                        QuantKernels.ComputeBlockSums32(dstRow, _cpuMoeBatchXSums + (long)j * normChunks, _dim);
                    }

                    QuantKernels.MatMulBatch(hostLayer.FfnGateExpsType, hostLayer.FfnGateExpsWeight + e * gateSlice, _cpuMoeBatchX, _cpuMoeBatchGate, _dim, expFfnDim, groupCount, _cpuMoeBatchXSums);
                    QuantKernels.MatMulBatch(hostLayer.FfnUpExpsType, hostLayer.FfnUpExpsWeight + e * upSlice, _cpuMoeBatchX, _cpuMoeBatchUp, _dim, expFfnDim, groupCount, _cpuMoeBatchXSums);

                    for (int j = 0; j < groupCount; j++)
                    {
                        float* g = _cpuMoeBatchGate + (long)j * expFfnDim;
                        float* u = _cpuMoeBatchUp + (long)j * expFfnDim;
                        if (hostLayer.FfnGateExpsBias != null) AddBiasHost(g, hostLayer.FfnGateExpsBias + (long)e * expFfnDim, expFfnDim);
                        if (hostLayer.FfnUpExpsBias != null) AddBiasHost(u, hostLayer.FfnUpExpsBias + (long)e * expFfnDim, expFfnDim);
                        float* act = _cpuMoeBatchAct + (long)j * expFfnDim;
                        if (_isGptOss)
                            QuantKernels.SwiGLUOai(g, u, act, expFfnDim);
                        else
                            QuantKernels.SwiGLU(g, u, act, expFfnDim);
                        QuantKernels.ComputeBlockSums32(act, _cpuMoeBatchActSums + (long)j * expFfnChunks, expFfnDim);
                    }

                    QuantKernels.MatMulBatch(hostLayer.FfnDownExpsType, hostLayer.FfnDownExpsWeight + e * downSlice, _cpuMoeBatchAct, _cpuMoeBatchOut, expFfnDim, _dim, groupCount, _cpuMoeBatchActSums);

                    for (int j = 0; j < groupCount; j++)
                    {
                        int slot = sortedSlots[gStart + j];
                        int tok = slot / topK;
                        float w = batchWeights[slot] * resScale;
                        float* eOut = _cpuMoeBatchOut + (long)j * _dim;
                        if (hostLayer.FfnDownExpsBias != null) AddBiasHost(eOut, hostLayer.FfnDownExpsBias + (long)e * _dim, _dim);
                        QuantKernels.VecAddWeighted(eOut, hOutBatch + (long)tok * _dim, w, _dim);
                    }

                    anyCpuMiss = true;
                }

                gStart = gEnd;
            }

            if (anyCpuMiss)
            {
                nuint batchBytes = (nuint)((long)batchSize * _dim * sizeof(float));
                CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dFfnOutBatch, _hMoeOutBatch, batchBytes, IntPtr.Zero), "MemcpyHtoDAsync(slabMissOutBatch)");
                LaunchVecAddBatch(_dXBatch, _dFfnOutBatch, batchSize * _dim);
            }
        }
        else
        {
            // Tiered CPU-SIMD batched MoE prefill (grouped MatMulBatch across all tokens!)
            nuint batchBytes = (nuint)((long)batchSize * _dim * sizeof(float));
            CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hMoeNormXBatch, _dNormXBatch, batchBytes, IntPtr.Zero), "MemcpyDtoHAsync(moeNormXBatch)");
            CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "StreamSynchronize(moeNormXBatch)");

            float* hNormBatch = (float*)_hMoeNormXBatch;
            float* hOutBatch = (float*)_hMoeOutBatch;
            new Span<float>(hOutBatch, batchSize * _dim).Clear();

            var hostLayer = _weights.Layers[modelLayer];
            int normChunks = Math.Max(1, (_dim + 31) / 32);
            int expFfnChunks = Math.Max(1, (expFfnDim + 31) / 32);

            fixed (int* pIdx = batchIndices)
            fixed (float* pW = batchWeights)
            {
                for (int t = 0; t < batchSize; t++)
                {
                    QuantKernels.RouterTopK(
                        hNormBatch + (long)t * _dim,
                        hostLayer.FfnGateInpWeight,
                        hostLayer.FfnGateInpBias,
                        _dim,
                        expertCount,
                        topK,
                        pIdx + t * topK,
                        pW + t * topK,
                        _weights.NormTopK);
                }
            }

            if (isSpecVerify && _moeSpecBudget > 0)
            {
                QuantKernels.ApplyMoeSpecBudget(batchIndices, batchWeights, batchSize, topK, expertCount, _moeSpecBudget);
            }

            SortMoESlotsByExpert(batchIndices, sortedSlots, totalSlots);

            long gateSlice = (long)expFfnDim * GgufTypes.GetRowBytes(hostLayer.FfnGateExpsType, _dim);
            long upSlice = (long)expFfnDim * GgufTypes.GetRowBytes(hostLayer.FfnUpExpsType, _dim);
            long downSlice = (long)_dim * GgufTypes.GetRowBytes(hostLayer.FfnDownExpsType, expFfnDim);

            int gStart = 0;
            while (gStart < totalSlots)
            {
                int e = batchIndices[sortedSlots[gStart]];
                int gEnd = gStart + 1;
                while (gEnd < totalSlots && batchIndices[sortedSlots[gEnd]] == e)
                    gEnd++;
                if (e < 0)
                {
                    gStart = gEnd;
                    continue;
                }

                int groupCount = gEnd - gStart;
                for (int j = 0; j < groupCount; j++)
                {
                    int tok = sortedSlots[gStart + j] / topK;
                    float* srcRow = hNormBatch + (long)tok * _dim;
                    float* dstRow = _cpuMoeBatchX + (long)j * _dim;
                    Buffer.MemoryCopy(srcRow, dstRow, (ulong)_dim * sizeof(float), (ulong)_dim * sizeof(float));
                    QuantKernels.ComputeBlockSums32(dstRow, _cpuMoeBatchXSums + (long)j * normChunks, _dim);
                }

                QuantKernels.MatMulBatch(hostLayer.FfnGateExpsType, hostLayer.FfnGateExpsWeight + e * gateSlice, _cpuMoeBatchX, _cpuMoeBatchGate, _dim, expFfnDim, groupCount, _cpuMoeBatchXSums);
                QuantKernels.MatMulBatch(hostLayer.FfnUpExpsType, hostLayer.FfnUpExpsWeight + e * upSlice, _cpuMoeBatchX, _cpuMoeBatchUp, _dim, expFfnDim, groupCount, _cpuMoeBatchXSums);

                for (int j = 0; j < groupCount; j++)
                {
                    float* g = _cpuMoeBatchGate + (long)j * expFfnDim;
                    float* u = _cpuMoeBatchUp + (long)j * expFfnDim;
                    if (hostLayer.FfnGateExpsBias != null) AddBiasHost(g, hostLayer.FfnGateExpsBias + (long)e * expFfnDim, expFfnDim);
                    if (hostLayer.FfnUpExpsBias != null) AddBiasHost(u, hostLayer.FfnUpExpsBias + (long)e * expFfnDim, expFfnDim);
                    float* act = _cpuMoeBatchAct + (long)j * expFfnDim;
                    if (_isGptOss)
                        QuantKernels.SwiGLUOai(g, u, act, expFfnDim);
                    else
                        QuantKernels.SwiGLU(g, u, act, expFfnDim);
                    QuantKernels.ComputeBlockSums32(act, _cpuMoeBatchActSums + (long)j * expFfnChunks, expFfnDim);
                }

                QuantKernels.MatMulBatch(hostLayer.FfnDownExpsType, hostLayer.FfnDownExpsWeight + e * downSlice, _cpuMoeBatchAct, _cpuMoeBatchOut, expFfnDim, _dim, groupCount, _cpuMoeBatchActSums);

                for (int j = 0; j < groupCount; j++)
                {
                    int slot = sortedSlots[gStart + j];
                    int tok = slot / topK;
                    float w = batchWeights[slot] * resScale;
                    float* eOut = _cpuMoeBatchOut + (long)j * _dim;
                    if (hostLayer.FfnDownExpsBias != null) AddBiasHost(eOut, hostLayer.FfnDownExpsBias + (long)e * _dim, _dim);
                    QuantKernels.VecAddWeighted(eOut, hOutBatch + (long)tok * _dim, w, _dim);
                }

                gStart = gEnd;
            }

            CuDriver.Check(CuDriver.MemcpyHtoDAsync(_dFfnOutBatch, _hMoeOutBatch, batchBytes, IntPtr.Zero), "MemcpyHtoDAsync(moeOutBatch)");
            LaunchVecAddBatch(_dXBatch, _dFfnOutBatch, batchSize * _dim);
        }

        // Optional shared expert (batched on GPU if present)
        if (lw.FfnGateShexpWeight != IntPtr.Zero)
        {
            int shexpDim = lw.SharedExpertFfnDim;
            LaunchGemmBatch(lw.FfnGateShexpType, _dGateBatch, _dNormXBatch, lw.FfnGateShexpWeight, _dim, shexpDim, batchSize);
            LaunchGemmBatch(lw.FfnUpShexpType, _dUpBatch, _dNormXBatch, lw.FfnUpShexpWeight, _dim, shexpDim, batchSize);
            LaunchSwiglu(_dGateBatch, _dUpBatch, _dFfnActBatch, batchSize * shexpDim);
            LaunchGemmBatch(lw.FfnDownShexpType, _dFfnOutBatch, _dFfnActBatch, lw.FfnDownShexpWeight, shexpDim, _dim, batchSize);

            if (lw.FfnGateInpShexpWeight != IntPtr.Zero)
            {
                LaunchGemmBatch(GgufType.F32, _dRouterLogitsBatch, _dNormXBatch, lw.FfnGateInpShexpWeight, _dim, 1, batchSize);
                CuDriver.Check(CuDriver.MemcpyDtoHAsync(_hRouterLogitsBatch, _dRouterLogitsBatch, (nuint)(batchSize * sizeof(float)), IntPtr.Zero), "MemcpyDtoHAsync(shexpGateBatch)");
                CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "StreamSynchronize(shexpGateBatch)");
                float* pGate = (float*)_hRouterLogitsBatch;
                for (int t = 0; t < batchSize; t++)
                {
                    float g = 1.0f / (1.0f + MathF.Exp(-pGate[t]));
                    IntPtr dXT = _dXBatch + (nint)((long)t * _dim * sizeof(float));
                    IntPtr dOutT = _dFfnOutBatch + (nint)((long)t * _dim * sizeof(float));
                    LaunchVecAddWeighted(dXT, dOutT, g * resScale, _dim);
                }
            }
            else if (_useResidualScale)
            {
                LaunchVecAddWeighted(_dXBatch, _dFfnOutBatch, resScale, batchSize * _dim);
            }
            else
            {
                LaunchVecAddBatch(_dXBatch, _dFfnOutBatch, batchSize * _dim);
            }
        }
    }

    private static void SortMoESlotsByExpert(int[] batchIndices, int[] sortedSlots, int totalSlots)
    {
        for (int i = 0; i < totalSlots; i++)
            sortedSlots[i] = i;

        for (int i = 1; i < totalSlots; i++)
        {
            int keySlot = sortedSlots[i];
            int keyExp = batchIndices[keySlot];
            int j = i - 1;
            while (j >= 0)
            {
                int prevSlot = sortedSlots[j];
                int prevExp = batchIndices[prevSlot];
                if (prevExp < keyExp || (prevExp == keyExp && prevSlot <= keySlot))
                    break;
                sortedSlots[j + 1] = prevSlot;
                j--;
            }
            sortedSlots[j + 1] = keySlot;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddBiasHost(float* dst, float* bias, int size)
    {
        for (int i = 0; i < size; i++)
            dst[i] += bias[i];
    }
}
