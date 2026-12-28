namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

/// <summary>
/// Pure C# Bare-Metal CUDA (<c>nvcuda.dll</c> / <c>libcuda.so.1</c>) inference runner for Qwen 3.5 / 3.6 / 3.8
/// Hybrid Gated DeltaNet + Full-Attention models quantized with NariQ Trellis-Coded Quantization (<c>TRL1..TRL6</c>).
/// All 64 layers + 16-band mixed-bitrate LM head run asynchronously on a single CUDA stream with zero host syncs
/// until logits download.
/// </summary>
public sealed unsafe partial class Qwen35CudaModel : ID3D12Model, IHiddenStateSource, IGpuMtpDraftCapable, IGpuPrefixCacheCapable
{
    private const int HeadDim = 256, StateDim = 128, ConvKernel = 4;

    private sealed class TrellisBandedGpu
    {
        public required TrellisCudaRunner.DeviceMatrix[] Bands;
        public required IntPtr VocabGather;
        public int TotalN;
    }

    private sealed class MatGpu
    {
        public TrellisCudaRunner.DeviceMatrix? Trellis;
        public TrellisBandedGpu? Banded;
        public IntPtr RawPtr;
        public GgufType RawType;
        public int RawK;
        public int RawN;
        public bool PrismHadamard;
        public bool PrismGdnVPerm;
    }

    private sealed class LayerGpu
    {
        public bool IsGdn;
        public IntPtr AttnNorm, FfnNorm;
        // GDN
        public MatGpu? Qkv, Gate, SsmOut;
        public IntPtr QkvBias, AlphaW, BetaW, ConvW, ConvState, AW, DtBias, SsmNorm, RecState;
        public nuint ConvStateBytes, RecStateBytes;
        // Full Attention
        public MatGpu? QW, KW, VW, OW;
        public IntPtr QNorm, KNorm, KCache, VCache, KScale, VScale, QBias, KBias, VBias, OBias;
        // Dense FFN
        public MatGpu? GW, UW, DW;
        public IntPtr UBias;
        public int FfnDim;
    }

    private readonly ModelWeights _w;
    private readonly NativeGpuDriver _ctx;
    private readonly TrellisCudaRunner? _trl;
    private readonly IntPtr _module;
    private readonly IntPtr _stream;
    private readonly IntPtr _stream2;
    private readonly IntPtr _stream3;
    private readonly IntPtr _evFork;
    private readonly IntPtr _evJoin;
    private readonly IntPtr _evJoin3;
    private readonly IntPtr _evAlphaBeta;
    private readonly List<IntPtr> _allocs = new();
    private readonly List<TrellisCudaRunner.DeviceMatrix> _trlMats = new();

    // Kernels from qwen35.cuh + trellis.cuh + gemv.cuh + gemm_batch.cuh
    private readonly IntPtr _fnRms, _fnAddRms, _fnSwiglu, _fnAdd, _fnF32Mv;
    private readonly IntPtr _fnConv, _fnL2, _fnRec, _fnRecVMajor, _fnPrep, _fnDec, _fnPrepQ8, _fnDecQ8;
    private readonly IntPtr _fnBiasBatch, _fnF32Mm, _fnConvB, _fnConvBSnap, _fnL2B, _fnRecB, _fnRecBSnap, _fnRecBVMajor, _fnRecBSnapVMajor, _fnPrepB, _fnPrepBDpos, _fnDecB, _fnDecBDpos, _fnPrepBQ8, _fnPrepBQ8Dpos, _fnDecBQ8, _fnDecBQ8Dpos, _fnCopySlice;
    private readonly IntPtr _fnFlashB, _fnFlashBQ8;
    private readonly IntPtr _fnTrlGather;
    private readonly IntPtr _fnPrismHadamardFwd, _fnSwigluPrismHadamardFwd;
    private readonly IntPtr _fnConcat2Batch, _fnCopyRowDpos, _fnCopyRowsDpos;
    private readonly IntPtr _fnQuantQ8Soa, _fnPrismHadamardFwdQ8, _fnSwigluPrismHadamardFwdQ8;
    private readonly IntPtr _fnQuantQ8_1Vec, _fnQuantQ8_1Batch;
    private readonly IntPtr _fnGemvGgmlQ2_0, _fnGemvGgmlQ2_0Q8, _fnGemvQ4_0, _fnGemvQ4_0Q8, _fnGemvQ8_0, _fnGemvQ4K, _fnGemvQ5K, _fnGemvQ6K, _fnGemvQ3K, _fnGemvQ2K, _fnGemvF16, _fnGemvBf16, _fnGemvF32;
    private readonly IntPtr _fnGemvQ4KQ8, _fnGemvQ5KQ8, _fnGemvQ6KQ8, _fnGemvQ8_0Q8;
    private readonly IntPtr _fnGemmGgmlQ2_0B, _fnGemmGgmlQ2_0Q8B, _fnGemmGgmlQ2_0Q8B5, _fnGemmGgmlQ2_0Q8Small, _fnGemmQ4_0B, _fnGemmQ4_0Q8Small, _fnGemmQ8_0B, _fnGemmQ4KB, _fnGemmQ5KB, _fnGemmQ6KB, _fnGemmQ3KB, _fnGemmQ2KB, _fnGemmF16B, _fnGemmBf16B, _fnGemmF32B;
    private readonly IntPtr _fnGemmGgmlQ2_0Mma, _fnGemmGgmlQ2_0MmaQ8, _fnGemmGgmlQ2_0MmaQ8_128, _fnGemmGgmlQ2_0MmaQ8B16, _fnGemmQ4KMma, _fnGemmQ5KMma, _fnGemmQ6KMma;
    private readonly IntPtr _fnGemmQ4KMmaQ8, _fnGemmQ5KMmaQ8, _fnGemmQ6KMmaQ8, _fnGemmQ8_0MmaQ8;
    private readonly bool _useQ8Kv;
    private readonly bool _hasQ2;
    private readonly bool _useQ2B5Smem = string.Equals(Environment.GetEnvironmentVariable("GLACIER_Q2_B5_SMEM"), "1", StringComparison.Ordinal);
    private readonly bool _useQ8Gemv = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_Q8_GEMV"), "1", StringComparison.Ordinal);
    private readonly bool _useMmaQ8 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_MMA_Q8"), "1", StringComparison.Ordinal);
    private readonly bool _useGdnVMajor;
    private readonly Dictionary<int, IntPtr>? _dPrismSigns;

    /// <summary>True when single-pass LDG.E.128/STG.E.128 V-major GDN recurrence kernels are active.</summary>
    public bool UsesGdnVMajor => _useGdnVMajor;

    // Shared scratch buffers
    private const int BatchMaxHigh = 512, BatchMaxMed = 256, BatchMaxLow = 64;
    private int _batchMax = BatchMaxLow;
    private readonly int _dim, _vocab, _maxSeq, _nH, _nKv, _qDim, _kvDim, _nK, _nV, _ch, _inner, _ffn;
    private readonly float _attnScale;
    private readonly IntPtr _dX, _dNorm, _dProj, _dQkv, _dZ, _dAlpha, _dBeta, _dConvOut, _dY, _dGated;
    private readonly IntPtr _dQFull, _dK, _dV, _dQ, _dGate, _dAttnOut, _dScores;
    private readonly IntPtr _dGateOut, _dUpOut, _dAct;
    private readonly IntPtr _dTrlXRot, _dTrlYRot, _dTrlYScaled, _dTrlBandRaw, _dLogits, _dPos;
    private readonly IntPtr _dTrlXRot2, _dTrlYRot2, _dTrlYScaled2;
    private readonly IntPtr _dTrlXRot3, _dTrlYRot3, _dTrlYScaled3;
    private readonly IntPtr _dPrismRot, _dPrismRot2, _dPrismRot3;
    private readonly IntPtr _dQ8Q, _dQ8D, _dQ8Q2, _dQ8D2, _dQ8Q3, _dQ8D3;
    private readonly IntPtr _q81Q, _q81DS, _q81Q2, _q81DS2, _q81Q3, _q81DS3;
    private readonly TrellisCudaRunner.MmaWorkspace? _ws1, _ws2, _ws3;
    private readonly float[] _hostEmb;
    private IntPtr _hEmbPinned, _hPosPinned;

    // Lazy batched prefill & speculative verification scratch buffers
    private const int MaxVerifySlots = 8;
    private bool _batchAlloc;
    private readonly int _maxLayerK, _maxLayerN;
    private int _maxOutK, _maxOutN;
    private IntPtr _bX, _bNorm, _bProj, _bQkv, _bZ, _bAlpha, _bBeta, _bConvOut, _bY;
    private IntPtr _bQFull, _bK, _bV, _bQ, _bGate, _bAttnOut, _bGateOut, _bUpOut, _bAct;
    private IntPtr _bTrlXRot, _bTrlYRot, _bTrlYScaled, _bPrismRot, _bQ8Q, _bQ8D, _bQ81Q, _bQ81DS;
    private TrellisCudaRunner.MmaWorkspace? _bWs;
    private float[]? _hostEmbBatch;

    private bool _verifyAlloc;
    private bool _verifySnapshotsInVram;
    private int _verifyDeviceSlotCount;
    private IntPtr[][]? _verifyConvDeviceSlots;
    private IntPtr[][]? _verifyRecDeviceSlots;
    private IntPtr[]? _verifyPinnedSlots;
    private long[]? _layerStateOffsets;
    private int _verifyCapturedSteps;
    private IntPtr _bVerifyLogits, _bVerifyBandRaw;
    private IntPtr _bLmXRot, _bLmYRot, _bLmYScaled, _bLmBandOut, _bLmPrismRot;
    private TrellisCudaRunner.MmaWorkspace? _bLmWs;
    private float[]? _hostVerifyLogits;

    private readonly IntPtr _dOutNorm;
    private readonly MatGpu _outMat;
    private readonly LayerGpu[] _layers;
    private IntPtr _graphExecLogits;
    private IntPtr _graphExecNoLogits;
    private IntPtr _verifyGraphExec;
    private int _verifyGraphBatchLen;
    private bool _verifyGraphHasMtp;
    private bool _graphDisabled;
    private CudaDeviceSampler? _deviceSampler;
    private static readonly Sampler s_greedyFallbackSampler = new(0);
    private bool _disposed;

    public string DeviceName => _ctx.DeviceName;
    public string ArchString => _ctx.ArchString;
    public bool IsHip => _ctx.IsHip;
    public KvCachePrecision KvPrecision => _useQ8Kv ? KvCachePrecision.Q8_0 : KvCachePrecision.Fp16;
    public long StateSnapshotBytes { get; }
    public bool SupportsPerStepVerificationSnapshots => StateSnapshotBytes > 0;
    public bool SupportsDeviceVerificationSnapshots => true;
    public int MaxDeviceVerificationBatch => _verifyDeviceSlotCount > 0 ? _verifyDeviceSlotCount : MaxVerifySlots;
    public bool SupportsDeviceSampling => Environment.GetEnvironmentVariable("GLACIER_NO_DEVICE_SAMPLING") != "1";

    internal static bool IsSupportedMatType(GgufType t) =>
        GgufTypes.IsTrellis(t) ||
        t is GgufType.GgmlQ2_0 or GgufType.Q4_0 or GgufType.Q8_0
            or GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q3_K or GgufType.Q2_K
            or GgufType.F16 or GgufType.BF16 or GgufType.F32;

    public static bool IsSupported(ModelWeights w, out string reason) =>
        IsSupported(w, out reason, allowHip: false);

    public static bool IsSupported(ModelWeights w, out string reason, bool allowHip)
    {
        if (!w.IsHybridSsm)
        {
            reason = "Not a Qwen 3.5/3.6/3.8 Hybrid SSM model.";
            return false;
        }
        if (w.IsMoe)
        {
            reason = "Qwen35CudaModel currently supports dense FFN models (not MoE).";
            return false;
        }
        if (allowHip && w.HasTrellisWeights)
        {
            reason = "Trellis NariQ weights require NVIDIA Tensor Core CUDA.";
            return false;
        }
        if (w.HeadDim != HeadDim || w.SsmStateSize != StateDim || w.SsmConvKernel != ConvKernel)
        {
            reason = $"Unsupported Qwen35 dimensions (headDim={w.HeadDim}, stateDim={w.SsmStateSize}, convKernel={w.SsmConvKernel}).";
            return false;
        }
        if (w.PrismHadamard != null)
        {
            if (w.PrismHadamard.BlockSize > 2048)
            {
                reason = $"Unsupported prism.hadamard.block_size {w.PrismHadamard.BlockSize} (> 2048).";
                return false;
            }
            if (w.PrismHadamard.Transform != "normalized-sylvester-walsh-hadamard")
            {
                reason = $"Unsupported prism.hadamard.transform '{w.PrismHadamard.Transform}'.";
                return false;
            }
        }
        if (!IsSupportedMatType(w.OutType))
        {
            reason = $"Unsupported output head weight type {w.OutType}.";
            return false;
        }
        for (int l = 0; l < w.Layers.Length; l++)
        {
            var layer = w.Layers[l];
            if (layer.IsGdn)
            {
                if (!IsSupportedMatType(layer.QkvType) || !IsSupportedMatType(layer.AttnGateType) || !IsSupportedMatType(layer.SsmOutType))
                {
                    reason = $"Unsupported GDN weight type at layer {l}.";
                    return false;
                }
                if (w.PrismHadamard != null &&
                    (w.PrismHadamard.IsForwardRotated($"blk.{l}.ssm_alpha.weight") || w.PrismHadamard.IsForwardRotated($"blk.{l}.ssm_beta.weight")))
                {
                    reason = $"Unsupported prism.hadamard rotation on ssm_alpha/ssm_beta at layer {l}.";
                    return false;
                }
            }
            else
            {
                if (!layer.HasQGate || !IsSupportedMatType(layer.QType) || !IsSupportedMatType(layer.KType) ||
                    !IsSupportedMatType(layer.VType) || !IsSupportedMatType(layer.AttnOutType))
                {
                    reason = $"Unsupported full-attention weight type at layer {l}.";
                    return false;
                }
            }
            if (layer.HasFusedGateUp || layer.FfnGateWeight == null ||
                !IsSupportedMatType(layer.FfnGateType) || !IsSupportedMatType(layer.FfnUpType) || !IsSupportedMatType(layer.FfnDownType))
            {
                reason = $"Unsupported FFN weight type at layer {l}.";
                return false;
            }
        }
#pragma warning disable GLACIER_EXP001
        bool driverOk = allowHip ? HipContext.IsSupported : GpuContext.IsSupported;
#pragma warning restore GLACIER_EXP001
        if (!driverOk)
        {
            reason = allowHip ? "AMD HIP driver not available." : "CUDA driver not available.";
            return false;
        }
        reason = string.Empty;
        return true;
    }

    public Qwen35CudaModel(ModelWeights weights, int maxSeqLen, int deviceOrdinal = 0, KvCachePrecision kvPrecision = KvCachePrecision.Auto, bool useHip = false)
    {
        if (!IsSupported(weights, out string why, allowHip: useHip))
            throw new NotSupportedException($"Qwen35CudaModel cannot execute this model: {why}");

        _w = weights;
        _maxSeq = maxSeqLen;
        _dim = weights.EmbeddingLength;
        _vocab = weights.VocabSize;
        _nH = weights.HeadCount;
        _nKv = weights.HeadCountKv;
        _qDim = _nH * HeadDim;
        _kvDim = _nKv * HeadDim;
        _nK = weights.SsmGroupCount;
        _nV = weights.SsmTimeStepRank;
        _ch = (2 * _nK + _nV) * StateDim;
        _inner = weights.SsmInnerSize;
        _ffn = weights.FeedForwardLength;
        _attnScale = 1f / MathF.Sqrt(HeadDim);
        _hostEmb = new float[_dim];

        _ctx = useHip ? NativeGpuDriver.CreateHip(deviceOrdinal) : NativeGpuDriver.CreateCuda(deviceOrdinal);
        _ctx.MakeCurrent();
        _graphDisabled = _ctx.IsHip && Environment.GetEnvironmentVariable("GLACIER_NO_HIP_GRAPH") == "1";
        _trl = (!_ctx.IsHip && weights.HasTrellisWeights) ? new TrellisCudaRunner(_ctx.CudaContext!, ownsContext: false) : null;

        _ctx.Check(_ctx.StreamCreate(out _stream, 0), "cuStreamCreate");
        _ctx.Check(_ctx.StreamCreate(out _stream2, 0), "cuStreamCreate(2)");
        _ctx.Check(_ctx.StreamCreate(out _stream3, 0), "cuStreamCreate(3)");
        _ctx.Check(_ctx.EventCreate(out _evFork, 2), "cuEventCreate(fork)"); // CU_EVENT_DISABLE_TIMING = 2
        _ctx.Check(_ctx.EventCreate(out _evJoin, 2), "cuEventCreate(join)");
        _ctx.Check(_ctx.EventCreate(out _evJoin3, 2), "cuEventCreate(join3)");
        _ctx.Check(_ctx.EventCreate(out _evAlphaBeta, 2), "cuEventCreate(ab)");

        byte[] cubin = _ctx.IsHip
            ? KernelCompiler.GetHipKernels(_ctx.ArchString)
            : KernelCompiler.GetOrCompileKernels(_ctx.ArchString);
        _ctx.Check(_ctx.ModuleLoadData(out _module, cubin), "cuModuleLoadData(qwen35)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnRms, _module, "q35_rmsnorm"), "get(q35_rmsnorm)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnAddRms, _module, "q35_add_rmsnorm"), "get(q35_add_rmsnorm)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnSwiglu, _module, "q35_swiglu"), "get(q35_swiglu)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnAdd, _module, "q35_add_inplace"), "get(q35_add_inplace)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnF32Mv, _module, "q35_f32_matvec"), "get(q35_f32_matvec)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnConv, _module, "q35_gdn_conv"), "get(q35_gdn_conv)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnL2, _module, "q35_gdn_l2"), "get(q35_gdn_l2)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnRec, _module, "q35_gdn_rec"), "get(q35_gdn_rec)");
        _ctx.ModuleGetFunction(out _fnRecVMajor, _module, "q35_gdn_rec_vmajor");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnPrep, _module, "q35_attn_prep"), "get(q35_attn_prep)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnDec, _module, "q35_attn_decode"), "get(q35_attn_decode)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnPrepQ8, _module, "q35_attn_prep_q8"), "get(q35_attn_prep_q8)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnDecQ8, _module, "q35_attn_decode_q8"), "get(q35_attn_decode_q8)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnBiasBatch, _module, "q35_bias_add_batch"), "get(q35_bias_add_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnF32Mm, _module, "q35_f32_matmat"), "get(q35_f32_matmat)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnConvB, _module, "q35_gdn_conv_batch"), "get(q35_gdn_conv_batch)");
        _ctx.ModuleGetFunction(out _fnConvBSnap, _module, "q35_gdn_conv_batch_snap");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnL2B, _module, "q35_gdn_l2_batch"), "get(q35_gdn_l2_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnRecB, _module, "q35_gdn_rec_batch"), "get(q35_gdn_rec_batch)");
        _ctx.ModuleGetFunction(out _fnRecBSnap, _module, "q35_gdn_rec_batch_snap");
        _ctx.ModuleGetFunction(out _fnRecBVMajor, _module, "q35_gdn_rec_batch_vmajor");
        _ctx.ModuleGetFunction(out _fnRecBSnapVMajor, _module, "q35_gdn_rec_batch_snap_vmajor");
        _useGdnVMajor = _fnRecVMajor != IntPtr.Zero
            && _fnRecBVMajor != IntPtr.Zero
            && _fnRecBSnapVMajor != IntPtr.Zero
            && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_GDN_VMAJOR"), "0", StringComparison.Ordinal);
        _ctx.Check(_ctx.ModuleGetFunction(out _fnPrepB, _module, "q35_attn_prep_batch"), "get(q35_attn_prep_batch)");
        _ctx.ModuleGetFunction(out _fnPrepBDpos, _module, "q35_attn_prep_batch_dpos");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnDecB, _module, "q35_attn_decode_batch"), "get(q35_attn_decode_batch)");
        _ctx.ModuleGetFunction(out _fnDecBDpos, _module, "q35_attn_decode_batch_dpos");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnPrepBQ8, _module, "q35_attn_prep_batch_q8"), "get(q35_attn_prep_batch_q8)");
        _ctx.ModuleGetFunction(out _fnPrepBQ8Dpos, _module, "q35_attn_prep_batch_q8_dpos");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnDecBQ8, _module, "q35_attn_decode_batch_q8"), "get(q35_attn_decode_batch_q8)");
        _ctx.ModuleGetFunction(out _fnDecBQ8Dpos, _module, "q35_attn_decode_batch_q8_dpos");
        _ctx.ModuleGetFunction(out _fnFlashB, _module, "q35_attn_prefill_flash");
        _ctx.ModuleGetFunction(out _fnFlashBQ8, _module, "q35_attn_prefill_flash_q8");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnCopySlice, _module, "q35_copy_slice"), "get(q35_copy_slice)");
        if (!_ctx.IsHip)
        {
            _ctx.Check(_ctx.ModuleGetFunction(out _fnTrlGather, _module, "trellis_gather_f32"), "get(trellis_gather_f32)");
        }
        _ctx.Check(_ctx.ModuleGetFunction(out _fnPrismHadamardFwd, _module, "q35_prism_hadamard_fwd"), "get(q35_prism_hadamard_fwd)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnSwigluPrismHadamardFwd, _module, "q35_swiglu_prism_hadamard_fwd"), "get(q35_swiglu_prism_hadamard_fwd)");
        _ctx.ModuleGetFunction(out _fnConcat2Batch, _module, "q35_concat2_batch");
        _ctx.ModuleGetFunction(out _fnCopyRowDpos, _module, "q35_copy_row_dpos");
        _ctx.ModuleGetFunction(out _fnCopyRowsDpos, _module, "q35_copy_rows_dpos");

        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvGgmlQ2_0, _module, "gemv_ggml_q2_0"), "get(gemv_ggml_q2_0)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvQ4_0, _module, "gemv_q4_0"), "get(gemv_q4_0)");
        _ctx.ModuleGetFunction(out _fnGemvQ4_0Q8, _module, "gemv_q4_0_q8");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvQ8_0, _module, "gemv_q8_0"), "get(gemv_q8_0)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvQ4K, _module, "gemv_q4_k_fast"), "get(gemv_q4_k_fast)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvQ5K, _module, "gemv_q5_k"), "get(gemv_q5_k)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvQ6K, _module, "gemv_q6_k_fast"), "get(gemv_q6_k_fast)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvQ3K, _module, "gemv_q3_k"), "get(gemv_q3_k)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvQ2K, _module, "gemv_q2_k"), "get(gemv_q2_k)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvF16, _module, "gemv_f16"), "get(gemv_f16)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvBf16, _module, "gemv_bf16"), "get(gemv_bf16)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemvF32, _module, "gemv_fp32"), "get(gemv_fp32)");

        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmGgmlQ2_0B, _module, "gemm_ggml_q2_0_batch"), "get(gemm_ggml_q2_0_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmQ4_0B, _module, "gemm_q4_0_batch"), "get(gemm_q4_0_batch)");
        _ctx.ModuleGetFunction(out _fnGemmQ4_0Q8Small, _module, "gemm_q4_0_q8_small");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmQ8_0B, _module, "gemm_q8_0_batch"), "get(gemm_q8_0_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmQ4KB, _module, "gemm_q4_k_batch"), "get(gemm_q4_k_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmQ5KB, _module, "gemm_q5_k_batch"), "get(gemm_q5_k_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmQ6KB, _module, "gemm_q6_k_batch"), "get(gemm_q6_k_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmQ3KB, _module, "gemm_q3_k_batch"), "get(gemm_q3_k_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmQ2KB, _module, "gemm_q2_k_batch"), "get(gemm_q2_k_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmF16B, _module, "gemm_f16_batch"), "get(gemm_f16_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmBf16B, _module, "gemm_bf16_batch"), "get(gemm_bf16_batch)");
        _ctx.Check(_ctx.ModuleGetFunction(out _fnGemmF32B, _module, "gemm_fp32_batch"), "get(gemm_fp32_batch)");
        if (!string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_Q2_Q8"), "1", StringComparison.Ordinal))
        {
            _ctx.ModuleGetFunction(out _fnQuantQ8Soa, _module, "q35_quantize_q8_soa");
            _ctx.ModuleGetFunction(out _fnPrismHadamardFwdQ8, _module, "q35_prism_hadamard_fwd_q8");
            _ctx.ModuleGetFunction(out _fnSwigluPrismHadamardFwdQ8, _module, "q35_swiglu_prism_hadamard_fwd_q8");
            _ctx.ModuleGetFunction(out _fnGemvGgmlQ2_0Q8, _module, "gemv_ggml_q2_0_q8");
            _ctx.ModuleGetFunction(out _fnGemmGgmlQ2_0Q8B, _module, "gemm_ggml_q2_0_q8_batch");
            _ctx.ModuleGetFunction(out _fnGemmGgmlQ2_0Q8B5, _module, "gemm_ggml_q2_0_q8_b5");
            _ctx.ModuleGetFunction(out _fnGemmGgmlQ2_0Q8Small, _module, "gemm_ggml_q2_0_q8_small");
        }
        _ctx.ModuleGetFunction(out _fnQuantQ8_1Vec, _module, "quantize_q8_1_vec");
        _ctx.ModuleGetFunction(out _fnQuantQ8_1Batch, _module, "quantize_q8_1_batch");
        _ctx.ModuleGetFunction(out _fnGemvQ4KQ8, _module, "gemv_q4_k_q8");
        _ctx.ModuleGetFunction(out _fnGemvQ5KQ8, _module, "gemv_q5_k_q8");
        _ctx.ModuleGetFunction(out _fnGemvQ6KQ8, _module, "gemv_q6_k_q8");
        _ctx.ModuleGetFunction(out _fnGemvQ8_0Q8, _module, "gemv_q8_0_q8");
        if (!string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_MMA"), "1", StringComparison.Ordinal))
        {
            _ctx.ModuleGetFunction(out _fnGemmGgmlQ2_0Mma, _module, "gemm_ggml_q2_0_mma");
            _ctx.ModuleGetFunction(out _fnGemmGgmlQ2_0MmaQ8, _module, "gemm_ggml_q2_0_mma_q8");
            if (_ctx.IsHip)
                _ctx.ModuleGetFunction(out _fnGemmGgmlQ2_0MmaQ8_128, _module, "gemm_ggml_q2_0_mma_q8_128");
            if (!_ctx.IsHip && _fnGemmGgmlQ2_0MmaQ8 != IntPtr.Zero && _ctx.CudaContext!.ComputeCapability.Major >= 8)
            {
                CuDriver.Check(CuDriver.FuncSetAttribute(_fnGemmGgmlQ2_0MmaQ8, CuDriver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE, 29184), "FuncSetAttr(q2_0_mma_q8, smem)");
                CuDriver.Check(CuDriver.FuncSetAttribute(_fnGemmGgmlQ2_0MmaQ8, CuDriver.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVE_OUT, 100), "FuncSetAttr(q2_0_mma_q8, carve)");
            }
            _ctx.ModuleGetFunction(out _fnGemmGgmlQ2_0MmaQ8B16, _module, "gemm_ggml_q2_0_mma_q8_b16");
            _ctx.ModuleGetFunction(out _fnGemmQ4KMma, _module, "gemm_q4_k_mma");
            _ctx.ModuleGetFunction(out _fnGemmQ5KMma, _module, "gemm_q5_k_mma");
            _ctx.ModuleGetFunction(out _fnGemmQ6KMma, _module, "gemm_q6_k_mma");
            _ctx.ModuleGetFunction(out _fnGemmQ4KMmaQ8, _module, "gemm_q4_k_mma_q8");
            _ctx.ModuleGetFunction(out _fnGemmQ5KMmaQ8, _module, "gemm_q5_k_mma_q8");
            _ctx.ModuleGetFunction(out _fnGemmQ6KMmaQ8, _module, "gemm_q6_k_mma_q8");
            _ctx.ModuleGetFunction(out _fnGemmQ8_0MmaQ8, _module, "gemm_q8_0_mma_q8");
        }

        try
        {
            // Shared scratch buffers
            _dX = Alloc((long)_dim * 4);
            _dNorm = Alloc((long)_dim * 4);
            _dProj = Alloc((long)_dim * 4);
            _dQkv = Alloc((long)_ch * 4);
            _dZ = Alloc((long)_inner * 4);
            _dAlpha = Alloc((long)_nV * 4);
            _dBeta = Alloc((long)_nV * 4);
            _dConvOut = Alloc((long)_ch * 4);
            _dY = Alloc((long)_inner * 4);
            _dGated = Alloc((long)_inner * 4);
            _dQFull = Alloc(2L * _qDim * 4);
            _dK = Alloc((long)_kvDim * 4);
            _dV = Alloc((long)_kvDim * 4);
            _dQ = Alloc((long)_qDim * 4);
            _dGate = Alloc((long)_qDim * 4);
            _dAttnOut = Alloc((long)_qDim * 4);
            _dScores = Alloc((long)_nH * _maxSeq * 4);
            _dGateOut = Alloc((long)_ffn * 4);
            _dUpOut = Alloc((long)_ffn * 4);
            _dAct = Alloc((long)Math.Max(_ffn, _inner) * 4);

            int trlMax = Math.Max(Math.Max(Math.Max(_dim, _ffn), Math.Max(_ch, 2 * _qDim)), 20480);
            if (_trl != null)
            {
                _dTrlXRot = Alloc((long)trlMax * 4);
                _dTrlYRot = Alloc((long)Math.Max(trlMax, _vocab) * 4);
                _dTrlYScaled = Alloc((long)Math.Max(trlMax, _vocab) * 4);
                _dTrlXRot2 = Alloc((long)trlMax * 4);
                _dTrlYRot2 = Alloc((long)Math.Max(trlMax, _vocab) * 4);
                _dTrlYScaled2 = Alloc((long)Math.Max(trlMax, _vocab) * 4);
                _dTrlXRot3 = Alloc((long)trlMax * 4);
                _dTrlYRot3 = Alloc((long)Math.Max(trlMax, _vocab) * 4);
                _dTrlYScaled3 = Alloc((long)Math.Max(trlMax, _vocab) * 4);
                _dTrlBandRaw = weights.Gguf.TrellisLmHeadBands > 0 ? Alloc((long)_vocab * 4) : IntPtr.Zero;
            }
            if (weights.PrismHadamard != null)
            {
                int prismMaxK = Math.Max(2 * _dim, Math.Max(_ffn, Math.Max(_inner, _qDim)));
                _dPrismRot = Alloc((long)prismMaxK * 4);
                _dPrismRot2 = Alloc((long)prismMaxK * 4);
                _dPrismRot3 = Alloc((long)prismMaxK * 4);
                _dPrismSigns = new Dictionary<int, IntPtr>();
                foreach (var kv in weights.PrismHadamard.SignsByWidth)
                {
                    fixed (float* pS = kv.Value)
                        _dPrismSigns[kv.Key] = UploadF32(pS, kv.Value.Length);
                }
            }
            _dLogits = Alloc((long)_vocab * 4);
            _dPos = AllocZero(16);
            if (_ctx.MemHostAlloc(out _hEmbPinned, (nuint)((long)_dim * 4), 0) != 0) _hEmbPinned = IntPtr.Zero;
            if (_ctx.MemHostAlloc(out _hPosPinned, (nuint)sizeof(int), 0) != 0) _hPosPinned = IntPtr.Zero;

            // Output head
            _dOutNorm = UploadF32(weights.OutNormWeight, _dim);
            _outMat = UploadMat(weights.OutWeight, weights.OutType, _dim, _vocab, "output.weight");

            // Layers
            int nL = weights.BlockCount;
            _layers = new LayerGpu[nL];
            long snapBytes = 0;
            string archLabel = weights.PrismHadamard != null
                ? "Prism Hadamard"
                : (weights.HasTrellisWeights ? "NariQ" : weights.OutType.ToString());
            string gpuLogTag = _ctx.IsHip ? "HIP GPU" : "CUDA GPU";
            for (int l = 0; l < nL; l++)
            {
                if (l % 8 == 0 || l == nL - 1)
                    GlacierDiagnostics.LogInformation($"[{gpuLogTag}] Uploading {weights.Gguf.Architecture} {archLabel} weights: layer {l + 1}/{nL}...");

                var L = weights.Layers[l];
                var lg = new LayerGpu
                {
                    IsGdn = L.IsGdn,
                    AttnNorm = UploadF32(L.AttnNormWeight, _dim),
                    FfnNorm = UploadF32(L.FfnNormWeight, _dim),
                    FfnDim = _ffn,
                };

                if (L.IsGdn)
                {
                    lg.Qkv = UploadMat(L.QkvWeight, L.QkvType, _dim, _ch, $"blk.{l}.attn_qkv.weight", $"blk.{l}.attn_qkv_gate.weight");
                    if (L.QkvBias != null) lg.QkvBias = UploadF32(L.QkvBias, _ch);
                    lg.Gate = UploadMat(L.AttnGateWeight, L.AttnGateType, _dim, _inner, $"blk.{l}.attn_gate.weight", $"blk.{l}.attn_qkv_gate.weight");
                    lg.AlphaW = UploadSmallMatrixAsF32(L.SsmAlphaWeight, L.SsmAlphaType, _dim, _nV);
                    lg.BetaW = UploadSmallMatrixAsF32(L.SsmBetaWeight, L.SsmBetaType, _dim, _nV);
                    lg.ConvW = UploadF32(L.SsmConv1dWeight, (long)_ch * ConvKernel);
                    lg.AW = UploadF32(L.SsmAWeight, _nV);
                    lg.DtBias = UploadF32(L.SsmDtBias, _nV);
                    lg.SsmNorm = UploadF32(L.SsmNormWeight, StateDim);
                    lg.SsmOut = UploadMat(L.SsmOutWeight, L.SsmOutType, _inner, _dim, $"blk.{l}.ssm_out.weight");

                    lg.ConvStateBytes = (nuint)((long)_ch * 3L * 4);
                    lg.RecStateBytes = (nuint)((long)_nV * StateDim * StateDim * 4);
                    lg.ConvState = AllocZero((long)lg.ConvStateBytes);
                    lg.RecState = AllocZero((long)lg.RecStateBytes);
                    snapBytes += (long)lg.ConvStateBytes + (long)lg.RecStateBytes;
                }
                else
                {
                    lg.QW = UploadMat(L.QWeight, L.QType, _dim, 2 * _qDim, $"blk.{l}.attn_q.weight", $"blk.{l}.attn_qkv.weight");
                    lg.KW = UploadMat(L.KWeight, L.KType, _dim, _kvDim, $"blk.{l}.attn_k.weight", $"blk.{l}.attn_qkv.weight");
                    lg.VW = UploadMat(L.VWeight, L.VType, _dim, _kvDim, $"blk.{l}.attn_v.weight", $"blk.{l}.attn_qkv.weight");
                    lg.OW = UploadMat(L.AttnOutWeight, L.AttnOutType, _qDim, _dim, $"blk.{l}.attn_output.weight");
                    lg.QNorm = UploadF32(L.AttnQNormWeight, HeadDim);
                    lg.KNorm = UploadF32(L.AttnKNormWeight, HeadDim);
                    if (L.QBias != null) lg.QBias = UploadF32(L.QBias, 2 * _qDim);
                    if (L.KBias != null) lg.KBias = UploadF32(L.KBias, _kvDim);
                    if (L.VBias != null) lg.VBias = UploadF32(L.VBias, _kvDim);
                    if (L.AttnOutBias != null) lg.OBias = UploadF32(L.AttnOutBias, _dim);
                }

                lg.GW = UploadMat(L.FfnGateWeight, L.FfnGateType, _dim, _ffn, $"blk.{l}.ffn_gate.weight");
                lg.UW = UploadMat(L.FfnUpWeight, L.FfnUpType, _dim, _ffn, $"blk.{l}.ffn_up.weight");
                lg.DW = UploadMat(L.FfnDownWeight, L.FfnDownType, _ffn, _dim, $"blk.{l}.ffn_down.weight");
                if (L.FfnUpBias != null) lg.UBias = UploadF32(L.FfnUpBias, _ffn);

                _layers[l] = lg;
            }
            StateSnapshotBytes = snapBytes;
            int attnLayers = 0;
            foreach (var lg in _layers) if (!lg.IsGdn) attnLayers++;
            long fp16KvTotalBytes = (long)attnLayers * 2L * _nKv * _maxSeq * HeadDim * 2;
            var (freeAfterWeights, _) = _ctx.GetMemoryInfo();
            _useQ8Kv = kvPrecision == KvCachePrecision.Q8_0
                || (kvPrecision == KvCachePrecision.Auto && (ulong)fp16KvTotalBytes + 256UL * 1024 * 1024 > freeAfterWeights);
            long kvElemBytes = _useQ8Kv ? 1L : 2L;
            long kvScaleBytes = (long)_nKv * _maxSeq * 8L * 2L;
            foreach (var lg in _layers)
            {
                if (lg.IsGdn) continue;
                lg.KCache = AllocZero((long)_nKv * _maxSeq * HeadDim * kvElemBytes);
                lg.VCache = AllocZero((long)_nKv * _maxSeq * HeadDim * kvElemBytes);
                if (_useQ8Kv)
                {
                    lg.KScale = AllocZero(kvScaleBytes);
                    lg.VScale = AllocZero(kvScaleBytes);
                }
            }
            _maxLayerK = Math.Max(2 * _dim, Math.Max(_ffn, Math.Max(_inner, _qDim)));
            _maxLayerN = Math.Max(_dim, Math.Max(_ffn, Math.Max(_ch, 2 * _qDim)));
            _hasQ2 = _outMat.RawType == GgufType.GgmlQ2_0 || weights.EmbeddedMtpBlockIndex >= 0;
            if (!_hasQ2)
            {
                foreach (var lg in _layers)
                {
                    if ((lg.Qkv?.RawType == GgufType.GgmlQ2_0) || (lg.Gate?.RawType == GgufType.GgmlQ2_0) || (lg.SsmOut?.RawType == GgufType.GgmlQ2_0) ||
                        (lg.QW?.RawType == GgufType.GgmlQ2_0) || (lg.KW?.RawType == GgufType.GgmlQ2_0) || (lg.VW?.RawType == GgufType.GgmlQ2_0) || (lg.OW?.RawType == GgufType.GgmlQ2_0) ||
                        (lg.GW?.RawType == GgufType.GgmlQ2_0) || (lg.UW?.RawType == GgufType.GgmlQ2_0) || (lg.DW?.RawType == GgufType.GgmlQ2_0))
                    {
                        _hasQ2 = true;
                        break;
                    }
                }
            }
            if (_hasQ2 && _fnGemvGgmlQ2_0Q8 != IntPtr.Zero)
            {
                long q8QBytes = _maxLayerK;
                long q8DBytes = (_maxLayerK >> 5) * 4L;
                _dQ8Q = Alloc(q8QBytes);
                _dQ8D = Alloc(q8DBytes);
                _dQ8Q2 = Alloc(q8QBytes);
                _dQ8D2 = Alloc(q8DBytes);
                _dQ8Q3 = Alloc(q8QBytes);
                _dQ8D3 = Alloc(q8DBytes);
            }
            if (_useQ8Gemv && _fnQuantQ8_1Vec != IntPtr.Zero)
            {
                long q81DsBytes = ((_maxLayerK + 31) >> 5) * 8L;
                _q81Q = Alloc(_maxLayerK);
                _q81DS = Alloc(q81DsBytes);
                _q81Q2 = Alloc(_maxLayerK);
                _q81DS2 = Alloc(q81DsBytes);
                _q81Q3 = Alloc(_maxLayerK);
                _q81DS3 = Alloc(q81DsBytes);
            }
            int maxDecodeK = _maxLayerK;
            int maxDecodeN = Math.Max(_maxLayerN, 20480);
            foreach (var tm in _trlMats)
            {
                if (tm.K > maxDecodeK) maxDecodeK = tm.K;
                if (tm.N > maxDecodeN) maxDecodeN = tm.N;
            }
            _maxOutK = _dim;
            _maxOutN = _vocab;
            if (_outMat.Banded != null)
            {
                int bMaxN = 1;
                foreach (var band in _outMat.Banded.Bands)
                {
                    if (band.N > bMaxN) bMaxN = band.N;
                }
                _maxOutN = bMaxN;
            }
            else if (_outMat.Trellis != null)
            {
                _maxOutK = _outMat.Trellis.K;
                _maxOutN = _outMat.Trellis.N;
            }
            if (_trl is { SupportsTensorCoreMma: true })
            {
                _ws1 = _trl.CreateWorkspace(maxDecodeK, maxDecodeN, maxRows: 1);
                _ws2 = _trl.CreateWorkspace(maxDecodeK, maxDecodeN, maxRows: 1);
                _ws3 = _trl.CreateWorkspace(maxDecodeK, maxDecodeN, maxRows: 1);
            }
            string featureInfo = _trl is { SupportsTensorCoreMma: true }
                ? " | Tensor Core mma16816 + cp.async active"
                : (weights.PrismHadamard != null ? $" | Prism Hadamard B={weights.PrismHadamard.BlockSize} active" : "");
            string runtimeTag = _ctx.IsHip ? "HIP GPU" : "CUDA GPU";
            string memLabel = _ctx.IsHip ? "VRAM" : "GDDR6 VRAM";
            GlacierDiagnostics.LogInformation($"[{runtimeTag}] {archLabel} Qwen35 ready on {_ctx.DeviceName}: {nL} layers loaded in pure {memLabel} (KV: {KvPrecision.ToDisplayName()}{featureInfo}).");
            if (Environment.GetEnvironmentVariable("GLACIER_CUDA_PROFILE") == "1")
            {
                RunCudaProfileBreakdown();
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private IntPtr Alloc(long bytes)
    {
        IntPtr p = _ctx.AllocateDevice((nuint)Math.Max(bytes, 16));
        _allocs.Add(p);
        return p;
    }

    private IntPtr AllocZero(long bytes)
    {
        IntPtr p = Alloc(bytes);
        _ctx.Check(_ctx.MemsetD8(p, 0, (nuint)bytes), "cuMemsetD8");
        return p;
    }

    private IntPtr UploadF32(void* src, long count)
    {
        if (src == null) throw new InvalidOperationException("Missing F32 tensor.");
        nuint bytes = (nuint)(count * 4);
        IntPtr dst = Alloc((long)bytes);
        _ctx.Check(_ctx.MemcpyHtoD(dst, (IntPtr)src, bytes), "HtoD(F32)");
        return dst;
    }

    private IntPtr UploadSmallMatrixAsF32(byte* p, GgufType type, int k, int n)
    {
        if (p == null) throw new InvalidOperationException("Missing small matrix tensor.");
        if (type == GgufType.F32) return UploadF32(p, (long)n * k);
        var rows = new float[(long)n * k];
        fixed (float* dst = rows)
        {
            for (int r = 0; r < n; r++)
                QuantKernels.ExtractEmbedding(type, p, r, dst + (long)r * k, k);
            return UploadF32(dst, rows.Length);
        }
    }

    private MatGpu UploadMat(byte* p, GgufType type, int k, int n, string? primaryName = null, string? fusedFallbackName = null)
    {
        if (p == null) throw new InvalidOperationException($"Missing weight tensor '{primaryName ?? "unknown"}'.");

        if (GgufTypes.IsTrellis(type))
        {
            if (TrellisWeightRegistry.TryGetBanded(p, out var banded) && banded != null)
            {
                var trl = _trl ?? throw new InvalidOperationException("Trellis runner not initialized.");
                var bands = new TrellisCudaRunner.DeviceMatrix[banded.Bands.Length];
                for (int i = 0; i < banded.Bands.Length; i++)
                {
                    bands[i] = trl.Upload(banded.Bands[i]);
                    _trlMats.Add(bands[i]);
                }
                nuint gBytes = (nuint)((long)banded.TotalN * sizeof(int));
                IntPtr dGather = Alloc((long)gBytes);
                _ctx.Check(_ctx.MemcpyHtoD(dGather, (IntPtr)banded.VocabGather, gBytes), "HtoD(vocab_gather)");
                return new MatGpu { Banded = new TrellisBandedGpu { Bands = bands, VocabGather = dGather, TotalN = banded.TotalN } };
            }

            if (!TrellisWeightRegistry.TryGet(p, out var binding) || binding == null)
                throw new InvalidOperationException($"NariQ trellis weight ({type}) not found in TrellisWeightRegistry.");

            var dm = (_trl ?? throw new InvalidOperationException("Trellis runner not initialized.")).Upload(binding);
            _trlMats.Add(dm);
            return new MatGpu { Trellis = dm };
        }

        if (!IsSupportedMatType(type))
            throw new NotSupportedException($"Qwen35CudaModel does not support weight type {type}.");

        long bytes = GgufTypes.GetRowBytes(type, k) * n;
        IntPtr devPtr = Alloc(bytes);
        _ctx.Check(_ctx.MemcpyHtoD(devPtr, (IntPtr)p, (nuint)bytes), $"HtoD({type})");

        bool usePrism = _w.PrismHadamard != null &&
            ((primaryName != null && _w.PrismHadamard.IsForwardRotated(primaryName)) ||
             (fusedFallbackName != null && _w.PrismHadamard.IsForwardRotated(fusedFallbackName)));
        bool gdnVPerm = usePrism && _w.PrismHadamard!.GdnVGrouped &&
            primaryName != null && primaryName.Contains(".ssm_out.", StringComparison.Ordinal);

        return new MatGpu
        {
            RawPtr = devPtr,
            RawType = type,
            RawK = k,
            RawN = n,
            PrismHadamard = usePrism,
            PrismGdnVPerm = gdnVPerm
        };
    }

    public void ResetKvCache()
    {
        _ctx.MakeCurrent();
        foreach (var L in _layers)
        {
            if (L.IsGdn)
            {
                _ctx.Check(_ctx.MemsetD8(L.ConvState, 0, L.ConvStateBytes), "reset(convState)");
                _ctx.Check(_ctx.MemsetD8(L.RecState, 0, L.RecStateBytes), "reset(recState)");
            }
        }
        _lastHiddenDirty = false;
        if (_historyValid != null) Array.Clear(_historyValid);
        ResetGpuMtpState();
    }

    private void RunCudaProfileBreakdown()
    {
        // Time each stage individually across 1 full forward pass using CUDA events (5 reps of full graph vs component breakdown)
        _ctx.Check(_ctx.EventCreate(out IntPtr ev0, 0), "ev0");
        _ctx.Check(_ctx.EventCreate(out IntPtr ev1, 0), "ev1");
        try
        {
            // Warmup graph
            IntPtr g = EnsureGraph(true);
            if (g != IntPtr.Zero)
                _ctx.Check(_ctx.GraphLaunch(g, _stream), "warmup");
            else
                EnqueueForwardPass(true);
            _ctx.Check(_ctx.StreamSynchronize(_stream), "sync");

            _ctx.Check(_ctx.EventRecord(ev0, _stream), "rec0");
            for (int r = 0; r < 5; r++)
            {
                if (g != IntPtr.Zero)
                    _ctx.Check(_ctx.GraphLaunch(g, _stream), "rep");
                else
                    EnqueueForwardPass(true);
            }
            _ctx.Check(_ctx.EventRecord(ev1, _stream), "rec1");
            _ctx.Check(_ctx.EventSynchronize(ev1), "evsync");
            _ctx.Check(_ctx.EventElapsedTime(out float totalGraphMs, ev0, ev1), "elapsed");

            // Time LM head alone
            _ctx.Check(_ctx.EventRecord(ev0, _stream), "rec0");
            for (int r = 0; r < 5; r++) LaunchTrellisMv(_outMat, _dNorm, _dLogits);
            _ctx.Check(_ctx.EventRecord(ev1, _stream), "rec1");
            _ctx.Check(_ctx.EventSynchronize(ev1), "evsync");
            _ctx.Check(_ctx.EventElapsedTime(out float lmHeadMs, ev0, ev1), "elapsed");

            // Time 1 layer of FFN GW (5120x17408), DW (17408x5120), GDN rec, and 1 full GDN layer vs Attn layer
            var L0 = _layers[0]; // GDN
            var L3 = _layers[3]; // Attn
            float TimeMat(MatGpu m, IntPtr x, IntPtr y)
            {
                _ctx.EventRecord(ev0, _stream);
                for (int r = 0; r < 20; r++) LaunchTrellisMv(m, x, y);
                _ctx.EventRecord(ev1, _stream);
                _ctx.EventSynchronize(ev1);
                _ctx.EventElapsedTime(out float ms, ev0, ev1);
                return ms / 20f;
            }

            float gwMs = TimeMat(L0.GW!, _dNorm, _dGateOut);
            float dwMs = TimeMat(L0.DW!, _dAct, _dProj);
            float qkvMs = TimeMat(L0.Qkv!, _dNorm, _dQkv);
            float ssmOutMs = TimeMat(L0.SsmOut!, _dGated, _dProj);
            float qMs = TimeMat(L3.QW!, _dNorm, _dQFull);
            float kMs = TimeMat(L3.KW!, _dNorm, _dK);

            string MatDesc(MatGpu m) => m.Trellis != null ? $"b{m.Trellis.Bits} {m.Trellis.K}x{m.Trellis.N}" : $"{m.RawType} {m.RawK}x{m.RawN}";
            EnsureVerifyBuffers();
            float TimeBatch(int b, Action fn)
            {
                fn();
                _ctx.StreamSynchronize(_stream);
                _ctx.EventRecord(ev0, _stream);
                for (int r = 0; r < 10; r++) fn();
                _ctx.EventRecord(ev1, _stream);
                _ctx.EventSynchronize(ev1);
                _ctx.EventElapsedTime(out float ms, ev0, ev1);
                return ms / 10f;
            }
            float prismQ8B = _bQ8Q != IntPtr.Zero && _fnQuantQ8Soa != IntPtr.Zero
                ? TimeBatch(_batchMax, () =>
                {
                    if (L0.GW!.PrismHadamard && _fnPrismHadamardFwdQ8 != IntPtr.Zero)
                        LaunchPrismHadamardFwdQ8(_bNorm, IntPtr.Zero, _bQ8Q, _bQ8D, L0.GW!, _batchMax, _stream);
                    else
                        LaunchQuantQ8Soa(_bNorm, _bQ8Q, _bQ8D, _dim, _batchMax, _stream);
                })
                : 0f;
            float qkvB = TimeBatch(_batchMax, () => LaunchTrellisBatch(L0.Qkv!, _bNorm, _bQkv, _batchMax));
            float gw128 = TimeBatch(_batchMax, () => LaunchTrellisBatch(L0.GW!, _bNorm, _bGateOut, _batchMax));
            float dw128 = TimeBatch(_batchMax, () => LaunchTrellisSwigluBatch(L0.DW!, _bGateOut, _bUpOut, _bProj, _batchMax));
            float rec128 = 0f;
            if (L0.IsGdn)
            {
                IntPtr* ga = stackalloc IntPtr[12];
                IntPtr co = _bConvOut, al = _bAlpha, be = _bBeta, dt = L0.DtBias, aw = L0.AW, st = L0.RecState, dy = _bY;
                int nK = _nK, nV = _nV, qStride = _ch, yStride = _inner, rows = _batchMax;
                ga[0] = (IntPtr)(&co); ga[1] = (IntPtr)(&al); ga[2] = (IntPtr)(&be); ga[3] = (IntPtr)(&dt);
                ga[4] = (IntPtr)(&aw); ga[5] = (IntPtr)(&st); ga[6] = (IntPtr)(&dy); ga[7] = (IntPtr)(&nK);
                ga[8] = (IntPtr)(&nV); ga[9] = (IntPtr)(&qStride); ga[10] = (IntPtr)(&yStride); ga[11] = (IntPtr)(&rows);
                IntPtr fnRecProf = _useGdnVMajor ? _fnRecBVMajor : _fnRecB;
                uint recProfGridY = _useGdnVMajor ? 32u : 4u;
                _ctx.Check(_ctx.LaunchKernel(fnRecProf, (uint)_nV, recProfGridY, 1, 128, 1, 1, 0, _stream, (IntPtr)ga, IntPtr.Zero), "prof(recB_w)");
                _ctx.StreamSynchronize(_stream);
                _ctx.EventRecord(ev0, _stream);
                for (int r = 0; r < 10; r++)
                    _ctx.Check(_ctx.LaunchKernel(fnRecProf, (uint)_nV, recProfGridY, 1, 128, 1, 1, 0, _stream, (IntPtr)ga, IntPtr.Zero), "prof(recB)");
                _ctx.EventRecord(ev1, _stream);
                _ctx.EventSynchronize(ev1);
                _ctx.EventElapsedTime(out float recMs, ev0, ev1);
                rec128 = recMs / 10f;
            }
            float gw5 = TimeBatch(5, () => LaunchTrellisBatch(L0.GW!, _bNorm, _bGateOut, 5));
            float dw5 = TimeBatch(5, () => LaunchTrellisSwigluBatch(L0.DW!, _bGateOut, _bUpOut, _bProj, 5));
            float lm5 = TimeBatch(5, () => LaunchTrellisLmHeadBatch(_bNorm, _bVerifyLogits, 5));
            float vGraph5 = 0f;
            if (CanUseVerifyGraph(5))
            {
                int posZero = 0;
                _ctx.Check(_ctx.MemcpyHtoD(_dPos, (IntPtr)(&posZero), 4), "HtoD(prof_vpos)");
                IntPtr vg = EnsureVerifyGraph(5);
                if (vg != IntPtr.Zero)
                {
                    _ctx.Check(_ctx.GraphLaunch(vg, _stream), "prof(vg_w)");
                    _ctx.StreamSynchronize(_stream);
                    _ctx.EventRecord(ev0, _stream);
                    for (int r = 0; r < 5; r++)
                        _ctx.Check(_ctx.GraphLaunch(vg, _stream), "prof(vg)");
                    _ctx.EventRecord(ev1, _stream);
                    _ctx.EventSynchronize(ev1);
                    _ctx.EventElapsedTime(out float vgMs, ev0, ev1);
                    vGraph5 = vgMs / 5f;
                }
            }

            GlacierDiagnostics.LogInformation(
                $"[CUDA PROFILE] FullGraph={totalGraphMs / 5f:F2} ms ({5000f / totalGraphMs:F1} tok/s) | LMHead={lmHeadMs / 5f:F2} ms\n" +
                $"  L0.GW({MatDesc(L0.GW!)})={gwMs * 1000:F1} us | " +
                $"L0.DW({MatDesc(L0.DW!)})={dwMs * 1000:F1} us | " +
                $"L0.Qkv({MatDesc(L0.Qkv!)})={qkvMs * 1000:F1} us | " +
                $"L0.SsmOut({MatDesc(L0.SsmOut!)})={ssmOutMs * 1000:F1} us\n" +
                $"  L3.QW({MatDesc(L3.QW!)})={qMs * 1000:F1} us | " +
                $"L3.KW({MatDesc(L3.KW!)})={kMs * 1000:F1} us\n" +
                $"  Batch(b={_batchMax}): L0.PrismQ8={prismQ8B:F2} ms | L0.Qkv={qkvB:F2} ms | L0.GW={gw128:F2} ms | L0.DW_SwiGLU={dw128:F2} ms | L0.GDN_rec={rec128:F2} ms\n" +
                $"  Verify(b=5): L0.GW={gw5 * 1000:F1} us | L0.DW_SwiGLU={dw5 * 1000:F1} us | LMHead={lm5:F2} ms | VerifyGraph={vGraph5:F2} ms");

            ResetKvCache();
        }
        finally
        {
            _ctx.EventDestroy(ev0);
            _ctx.EventDestroy(ev1);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            _ctx.MakeCurrent();
            if (_stream != IntPtr.Zero) _ctx.StreamSynchronize(_stream);
            if (_stream2 != IntPtr.Zero) _ctx.StreamSynchronize(_stream2);
            if (_graphExecLogits != IntPtr.Zero) { _ctx.GraphExecDestroy(_graphExecLogits); _graphExecLogits = IntPtr.Zero; }
            if (_graphExecNoLogits != IntPtr.Zero) { _ctx.GraphExecDestroy(_graphExecNoLogits); _graphExecNoLogits = IntPtr.Zero; }
            if (_verifyGraphExec != IntPtr.Zero) { _ctx.GraphExecDestroy(_verifyGraphExec); _verifyGraphExec = IntPtr.Zero; }
            _ws1?.Dispose();
            _ws2?.Dispose();
            _ws3?.Dispose();
            _bWs?.Dispose();
            _bLmWs?.Dispose();
            if (_verifyPinnedSlots != null)
            {
                foreach (var p in _verifyPinnedSlots)
                {
                    if (p != IntPtr.Zero) _ctx.MemFreeHost(p);
                }
                _verifyPinnedSlots = null;
            }
            foreach (var tm in _trlMats) tm.Dispose();
            _trlMats.Clear();
            DisposeGpuMtp();
            _deviceSampler?.Dispose();
            if (_hEmbPinned != IntPtr.Zero) { _ctx.MemFreeHost(_hEmbPinned); _hEmbPinned = IntPtr.Zero; }
            if (_hPosPinned != IntPtr.Zero) { _ctx.MemFreeHost(_hPosPinned); _hPosPinned = IntPtr.Zero; }
            foreach (var p in _allocs) _ctx.FreeDevice(p);
            _allocs.Clear();
            DisposeGpuPrefixSlots();
            if (_module != IntPtr.Zero) _ctx.ModuleUnload(_module);
            if (_stream != IntPtr.Zero) _ctx.StreamDestroy(_stream);
            if (_stream2 != IntPtr.Zero) _ctx.StreamDestroy(_stream2);
            if (_stream3 != IntPtr.Zero) _ctx.StreamDestroy(_stream3);
            if (_evFork != IntPtr.Zero) _ctx.EventDestroy(_evFork);
            if (_evJoin != IntPtr.Zero) _ctx.EventDestroy(_evJoin);
            if (_evJoin3 != IntPtr.Zero) _ctx.EventDestroy(_evJoin3);
            if (_evAlphaBeta != IntPtr.Zero) _ctx.EventDestroy(_evAlphaBeta);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning($"[Qwen35CudaModel] CUDA event cleanup failed during Dispose: {ex.Message}");
        }
        _trl?.Dispose();
        _ctx.Dispose();
    }
}
