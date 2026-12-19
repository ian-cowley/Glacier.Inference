namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

/// <summary>
/// Vulkan compute inference runner for the Qwen 3.5 / 3.6 / 3.8 (qwen4exp) hybrid family (Gated DeltaNet +
/// interleaved full or QSA sparse attention, optional Hyper-Connections and PLE, dense or MoE FFN).
/// </summary>
public sealed unsafe partial class Qwen35VulkanModel : ID3D12Model, IHiddenStateSource, IGpuMtpDraftCapable, IGpuPrefixCacheCapable
{
    private const int HeadDim = 256, StateDim = 128, ConvKernel = 4, MaxBatchCap = 512;
    private readonly int _batchMax;

    private enum Patch { None, Pos, KvLen, Token }

    private sealed class Op
    {
        public VulkanCompute.Kernel K = null!;
        public IntPtr Set;
        public uint[] Push = Array.Empty<uint>();
        public uint Gx = 1, Gy = 1;
        public Patch Patch;
        public string Name = "";
        public int TieredMoeLayer = -1;
        public int PleLayer = -1;
        public int QsaLayer = -1;
        public Op? QsaDenseOp, QsaSparseOp;
    }

    private sealed class TrellisGpuMat
    {
        public required VulkanCompute.GBuf CodeWords, S16, Pre, Post;
        public VulkanCompute.GBuf? Pin, Pout;
        public int K, N, Bits, RowsKind, RowsBlock, ColsKind, ColsBlock;
        public bool HasPin, HasPout;
    }

    private sealed class TrellisGpuBanded
    {
        public required TrellisGpuMat[] Bands;
        public required VulkanCompute.GBuf VocabGather;
        public int TotalN;
    }

    private sealed record Mat(VulkanCompute.GBuf? Buf, GgufType Type, int K, int N, TrellisGpuMat? Trellis = null, TrellisGpuBanded? Banded = null, bool PrismHadamard = false, bool PrismGdnVPerm = false);

    private sealed class TrellisBatchSets
    {
        public required TrellisGpuMat Mat;
        public IntPtr Pre, Gemm, GemmCm, Post, Pout;
    }

    private sealed class BatchLayerMeta
    {
        public VulkanCompute.GBuf? AttnNorm, FfnNorm;
        public bool IsGdn, IsMoe, UseHc, HasPle, IsQsa, MoeHasShGate, CanBatchMoe, CanTieredBatchMoe;
        public int LayerIdx, QsaSlot, FfnDim, MoeRoutedStart, MoeRoutedCount, MoeSharedFfnDim;
        public HcLayerMats HcMats;
        public Op? QsaDenseOp, QsaSparseOp, MoeCombineProjOp, MoeCombineXOp;
        public Mat? Qkv, Gate, OutW, QW, KW, VW, OW, GW, UW, DW;
        public Mat? MoeSgW, MoeSuW, MoeSdW, MoeGateExps, MoeUpExps, MoeDownExps;
        public long MoeGateSlice, MoeUpSlice, MoeDownSlice;
        public VulkanCompute.GBuf? MoeRouter, MoeShGate;
        public VulkanCompute.GBuf? QkvBias, AlphaW, BetaW, ConvW, ConvState, AW, DtBias, SsmNorm, RecState;
        public VulkanCompute.GBuf? QNorm, KNorm, KCache, VCache, QBias, KBias, VBias, OBias, GBias, UBias;

        // Lazily initialized batched descriptor sets
        public IntPtr BAttnNormSet, BFfnNormSet;
        public IntPtr BHcAttnRmsSet, BHcAttnDownSet, BHcAttnUpSet, BHcAttnInjSet;
        public IntPtr BHcFfnRmsSet, BHcFfnDownSet, BHcFfnUpSet, BHcFfnInjSet;
        public TrellisBatchSets? BHcAttnDownTrl, BHcAttnUpTrl, BHcAttnInjTrl, BHcFfnDownTrl, BHcFfnUpTrl, BHcFfnInjTrl;
        public IntPtr BQkvSet, BQkvBiasSet, BGateSet, BAlphaSet, BBetaSet, BConvSet, BConvChunkSet, BConvChunkSnapSet, BConvTreeSnapSet, BL2Set, BRecSet, BRecChunkSet, BRecChunkWy16Set, BRecChunkSnapSet, BRecRestoreF16Set, BTreeWyVerifySet, BTreeWyCommitSet, BSsmNormSet, BSwiGdnSet, BOutSet;
        public TrellisBatchSets? BQkvTrl, BGateTrl, BOutTrl;
        public IntPtr BQSet, BKSet, BVSet, BQBiasSet, BKBiasSet, BVBiasSet, BPrepSet, BDecSet, BDecFlashSet, BOSet, BOBiasSet;
        public TrellisBatchSets? BQTrl, BKTrl, BVTrl, BOTrl;
        public IntPtr BGSet, BUSet, BGBiasSet, BUBiasSet, BSwiFfnSet, BSwiFfnQ8Set, BDSet;
        public TrellisBatchSets? BGTrl, BUTrl, BDTrl;
        public IntPtr BRouterSet, BSgSet, BSuSet, BSwiShSet, BSwiShQ8Set, BSdSet;
        public IntPtr BMoeTopkSet, BMoeGroupSet, BMoeGateSet, BMoeUpSet, BMoeGuSwiSet, BMoeGuSwiQ8Set, BMoeGuSwiQ8_32Set, BMoeGuSwi32Set, BMoeSwiSet, BMoeSwiQ8Set, BMoeDownSet, BMoeCombSet;
        public TrellisBatchSets? BSgTrl, BSuTrl, BSdTrl;
    }

    private readonly struct StepSegment
    {
        public readonly IntPtr SecondaryCb;
        public readonly Op? SingleOp;
        public StepSegment(IntPtr secondaryCb) { SecondaryCb = secondaryCb; SingleOp = null; }
        public StepSegment(Op singleOp) { SecondaryCb = IntPtr.Zero; SingleOp = singleOp; }
    }

    private readonly ModelWeights _w;
    private readonly VulkanContext _ctx;
    private readonly VulkanCompute _vk;
    private readonly int _maxSeq, _dim, _vocab;
    private readonly List<Op> _embedOps = new(), _layerOps = new(), _finalOps = new(), _finalHeadPrepOps = new(), _finalLmHeadOps = new();
    private readonly bool _enableVkPreRecord = Environment.GetEnvironmentVariable("GLACIER_NO_VK_PRERECORD") != "1";
    private bool _singleSegmentsCompiled;
    private StepSegment[]? _compiledEmbedSegments, _compiledLayerSegments, _compiledFinalSegments, _compiledFinalHeadPrepSegments, _compiledFinalLmHeadSegments;
    private readonly List<BatchLayerMeta> _batchMeta = new();
    private readonly List<(VulkanCompute.GBuf Conv, VulkanCompute.GBuf Rec)> _states = new();
    private readonly VulkanCompute.GBuf _gLogits;
    private VulkanCompute.GBuf _gX = null!, _gNorm = null!, _embdBuf = null!;
    private VulkanCompute.GBuf? _gProj, _gQ, _gGate, _gAttnOut, _gRouterLogits, _gSd, _gDummy;
    private VulkanCompute.GBuf? _gQFull, _gK, _gV, _gScores, _gIdx, _gTw, _gGateOut, _gUpOut, _gAct, _gDownOut, _gSg, _gSu, _gSAct;
    private int _maxFfn, _trlMax, _moeE, _moeF, _moeTopK, _moeSFmax;
    private readonly float[] _lastHidden;
    private float[]? _hiddenHistory;
    private bool[]? _historyValid;
    private bool _historyEnabled;
    private bool _lastHiddenDirty;
    private VulkanDeviceSampler? _deviceSampler;
    private static readonly Sampler s_greedyFallbackSampler = new(0);
    private VulkanCompute.GBuf? _gLmExtremaVals, _gLmExtremaIds, _gLmExtremaResult;
    private IntPtr _lmHeadExtremaS1Set, _lmHeadExtremaS2Set;
    private int[]? _extremaRepScratch;
    private bool _canUseLmHeadExtrema, _logitsBufferStale;
    private bool _disposed;

    // Kernels
    private readonly VulkanCompute.Kernel[] _kMv = new VulkanCompute.Kernel[14], _kMoe = new VulkanCompute.Kernel[14], _kEmbed = new VulkanCompute.Kernel[14];
    private readonly VulkanCompute.Kernel?[] _kMvQ8 = new VulkanCompute.Kernel?[14], _kMvQ8R2 = new VulkanCompute.Kernel?[14], _kMvQ8GuSwigluQ8 = new VulkanCompute.Kernel?[14], _kMmB5Q8 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel?[] _kMoeQ8 = new VulkanCompute.Kernel?[14], _kMoeQ8R2 = new VulkanCompute.Kernel?[14], _kMoeQ8GateUpSwiglu = new VulkanCompute.Kernel?[14], _kMoeQ8GuSwigluQ8 = new VulkanCompute.Kernel?[14], _kMoeQ8GateUpSwigluQ8 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel?[] _kLmHeadExtremaS1 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel? _kLmHeadExtremaS2;
    private readonly VulkanCompute.Kernel?[] _kQmmMoe = new VulkanCompute.Kernel?[14], _kMoeGateUpSwiglu = new VulkanCompute.Kernel?[14], _kQmmMoeWmma = new VulkanCompute.Kernel?[14], _kQmmMoeWmmaQ8 = new VulkanCompute.Kernel?[14], _kQmmMoeWmmaQ8_16 = new VulkanCompute.Kernel?[14], _kQmmMoeDp4a = new VulkanCompute.Kernel?[14], _kQmmMoeDp4a_16 = new VulkanCompute.Kernel?[14], _kQmmMoeDp4aGuSwiglu = new VulkanCompute.Kernel?[14], _kQmmMoeDp4aGuSwigluQ8 = new VulkanCompute.Kernel?[14], _kQmmMoeDp4aGuSwigluQ8_32 = new VulkanCompute.Kernel?[14], _kQmmMoeDp4aGuSwiglu32 = new VulkanCompute.Kernel?[14], _kQmmMoeSparseQ8 = new VulkanCompute.Kernel?[14];
    private readonly Dictionary<IntPtr, IntPtr> _qmmMoeWmmaSets = new(), _qmmMoeWmmaQ8Sets = new(), _qmmMoeWmmaQ8_16Sets = new(), _qmmMoeDp4aSets = new(), _qmmMoeDp4a_16Sets = new(), _qmmMoeSparseQ8Sets = new();
    private readonly VulkanCompute.Kernel _kF32, _kRms, _kSwi, _kAdd, _kConv, _kL2, _kRec, _kTopk, _kComb, _kPrep, _kDec;
    private readonly VulkanCompute.Kernel? _kTopkB, _kMoeGroup, _kCombB, _kQuantQ8_1, _kRmsQ8, _kResRmsQ8, _kSwiQ8;
    private readonly VulkanCompute.Kernel[] _kMm = new VulkanCompute.Kernel[14], _kEmbedB = new VulkanCompute.Kernel[14];
    private readonly VulkanCompute.Kernel?[] _kMmCm = new VulkanCompute.Kernel?[14], _kMmB4 = new VulkanCompute.Kernel?[14], _kMmCmQ8_128 = new VulkanCompute.Kernel?[14], _kMmCmQ8_64 = new VulkanCompute.Kernel?[14], _kMmDp4a_64 = new VulkanCompute.Kernel?[14], _kMmDp4a_64x128 = new VulkanCompute.Kernel?[14], _kMmDp4a_128 = new VulkanCompute.Kernel?[14];
    private readonly bool[] _kMmCmIsI8 = new bool[14];
    private readonly Dictionary<IntPtr, IntPtr> _qmmCmSets = new(), _qmmB4Sets = new(), _qmmB5Q8Sets = new(), _qmmCmQ8_128Sets = new(), _qmmCmQ8_64Sets = new(), _qmmDp4a_64Sets = new(), _qmmDp4a_64x128Sets = new(), _qmmDp4a_128Sets = new();
    private readonly bool _enableWmmaPrefill = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_WMMA_PREFILL"), "1", StringComparison.Ordinal);
    private readonly bool _enableQmmB4 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_QMM_B4"), "1", StringComparison.Ordinal);
    private readonly bool _enableVkQ8Gemv = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_Q8_GEMV"), "1", StringComparison.Ordinal);
    private readonly bool _enableVkQmvR2 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_QMV_R2"), "1", StringComparison.Ordinal);
    private readonly bool _enableVkQ8Gemm = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_Q8_GEMM"), "1", StringComparison.Ordinal);
    private readonly bool _enableVkDp4aGemm = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_DP4A_GEMM"), "1", StringComparison.Ordinal);
    private readonly bool _enableVkDp4a128 = string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_DP4A_128"), "1", StringComparison.Ordinal);
    private readonly bool _enableVkDp4a64x128 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_DP4A_64X128"), "1", StringComparison.Ordinal);
    private readonly int _dp4a64x128MinN = int.TryParse(Environment.GetEnvironmentVariable("GLACIER_VK_DP4A_64X128_MIN_N"), out int mn) && mn > 0 ? mn : 128;
    private readonly bool _enableVkDp4aGuSwigluQ8 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_DP4A_GU_Q8"), "1", StringComparison.Ordinal);
    private readonly bool _enableVkMoeGu32 = string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_MOE_GU32"), "1", StringComparison.Ordinal);
    private readonly bool _enableVkMvAdapt = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_MV_ADAPT"), "0", StringComparison.Ordinal);
    private readonly int _vkMvWgTarget = VulkanRunnerBase.ParseWgTarget();
    private readonly bool _enableVkSharedOverlap = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_SHARED_OVERLAP"), "0", StringComparison.Ordinal);
    private readonly bool _enableVkGdnC16 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_GDN_C16"), "0", StringComparison.Ordinal);
    private readonly bool _enableVkMoeB1Fused = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_MOE_B1_FUSED"), "0", StringComparison.Ordinal);
    private readonly bool _enableVkLmHeadExtrema = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_LMHEAD_EXTREMA"), "0", StringComparison.Ordinal);
    private readonly VulkanCompute.Kernel?[] _kMvR2 = new VulkanCompute.Kernel?[14], _kMvR1 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel?[] _kMvQ8Y2 = new VulkanCompute.Kernel?[14], _kMvQ8Y1 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel?[] _kMvQ8R2_Y2 = new VulkanCompute.Kernel?[14], _kMvQ8R2_Y1 = new VulkanCompute.Kernel?[14], _kMvQ8R1 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel?[] _kMoeR2 = new VulkanCompute.Kernel?[14], _kMoeR1 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel?[] _kMoeQ8Y2 = new VulkanCompute.Kernel?[14], _kMoeQ8Y1 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel?[] _kMoeQ8R2_Y2 = new VulkanCompute.Kernel?[14], _kMoeQ8R2_Y1 = new VulkanCompute.Kernel?[14], _kMoeQ8R1 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel?[] _kMmR2 = new VulkanCompute.Kernel?[14], _kMmR1 = new VulkanCompute.Kernel?[14];
    private readonly VulkanCompute.Kernel?[] _kMmB5Q8Y2 = new VulkanCompute.Kernel?[14], _kMmB5Q8Y1 = new VulkanCompute.Kernel?[14];
    private readonly Dictionary<IntPtr, IntPtr> _qmmR2Sets = new(), _qmmR1Sets = new(), _qmmB5Q8Y2Sets = new(), _qmmB5Q8Y1Sets = new();
    private readonly bool _vkBatchProfile = string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_BATCH_PROFILE"), "1", StringComparison.Ordinal);
    private bool _vkBatchProfileDone;
    private VulkanCompute.GBuf? _gQ8Q, _gQ8D, _gActQ8Q, _gActQ8D, _gMoeQ8Q, _gMoeQ8D, _gPrismQ8Q, _gPrismQ8D, _bQ8Q, _bQ8D, _bPrismQ8Q, _bPrismQ8D, _bMoeActQ8Q, _bMoeActQ8D;
    private IntPtr _bNormQ8Set, _bPrismQ8Set, _bGatedQ8Set, _bAttnOutQ8Set, _bActQ8Set, _bSActQ8Set, _bMoeActQ8Set;
    private bool _mtpFusedGreedyReady;
    private readonly VulkanCompute.Kernel _kF32Mm, _kBiasBatch, _kCopy, _kConvB, _kL2B, _kRecB;
    private readonly VulkanCompute.Kernel? _kConvChunk, _kRecChunk, _kRecChunkWy16, _kConvChunkSnap, _kRecChunkSnap, _kRecChunkSnapF16, _kRecRestoreF16, _kConvTreeSnap, _kTreeWyVerify, _kTreeWyCommit, _kDecFlash;
    private readonly bool _enableVkTreeWy = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_TREE_WY"), "1", StringComparison.Ordinal);
    private VulkanCompute.Kernel? _kTrlPre, _kTrlPre128, _kTrlGemv, _kTrlGemvSplitK, _kTrlGemvPost128, _kTrlGemm, _kTrlGemmCm, _kTrlPost, _kTrlPost128, _kTrlGather;
    private VulkanCompute.GBuf? _gTrlDummyIdx, _gTrlXRot, _gTrlYRot, _gTrlYScaled, _gTrlBandRaw;
    private VulkanCompute.GBuf? _bTrlXRot, _bTrlYRot, _bTrlYScaled;
    private float[]? _hostTrellisEmb, _bHostTrellisEmb;
    private readonly VulkanCompute.Kernel? _kPrismFwd, _kPrismQ8;
    private readonly Dictionary<int, VulkanCompute.GBuf>? _prismSigns;
    private readonly VulkanCompute.GBuf? _gPrismDummySigns;
    private VulkanCompute.GBuf? _gPrismRot, _bPrismRot;
    private readonly Dictionary<IntPtr, IntPtr> _qmmPrismSets = new(), _qmmPrismQ8Sets = new();
    private readonly bool _useInversePrismEmb;
    private bool _batchReady;
    private readonly bool _tieredMoe;
    private readonly bool _useFp16Kv;
    public Glacier.Inference.Memory.KvCachePrecision KvPrecision => _useFp16Kv ? Glacier.Inference.Memory.KvCachePrecision.Fp16 : Glacier.Inference.Memory.KvCachePrecision.Fp32;
    private VulkanCompute.GBuf? _gNormHost, _gIdxHost, _gDownOutHost;
    private float[]? _tieredNormX, _tieredNormXSums, _tieredDownOutBatch;
    private int[]? _tieredTopKIdx;
    private int _tieredTopK, _tieredExpertFfnDim;
    private VulkanCompute.GBuf? _bTokens, _bX, _bNorm, _bProj, _bQkv, _bZ, _bAlpha, _bBeta, _bConvOut, _bY, _bGated;
    private VulkanCompute.GBuf? _bQFull, _bK, _bV, _bQ, _bGate, _bAttnOut, _bScores, _bGateOut, _bUpOut, _bAct;
    private VulkanCompute.GBuf? _bRouterLogits, _bSg, _bSu, _bSAct, _bSd;
    private VulkanCompute.GBuf? _bMoeIdx, _bMoeTw, _bMoeSortedPairs, _bMoeSortedToks, _bMoeGroupExpert, _bMoeGroupStart, _bMoeGroupCount, _bMoeGroupMeta;
    private VulkanCompute.GBuf? _bMoeGateOut, _bMoeUpOut, _bMoeAct, _bMoeDownOut;
    private IntPtr _bEmbedSet, _bAddProjSet, _bCopyBXToGX, _bCopyBNormToGNorm, _bCopyGXToBX, _bCopyBXToBNorm;
    private IntPtr _bCopyBRouterToGRouter, _bCopyBSdToGSd, _bCopyBProjToGProj, _bCopyGProjToBProj, _bZeroGProj;

    private const int MaxVerifySlots = 8;
    private VulkanCompute.GBuf? _outNorm, _outHcNorm;
    private Mat? _outMat, _outHcDown, _outHcUp;
    private bool _verifyReady;
    private int _verifyCapturedSteps;
    private VulkanCompute.GBuf? _bVerifyLogits, _bVerifyBandRaw, _bLmTrlXRot, _bLmTrlYRot, _bLmTrlYScaled, _bLmBandOut;
    private IntPtr _bOutNormSet, _bOutMatQmmSet, _bVerifyGatherSet;
    private IntPtr _bOutHcRmsSet, _bOutHcDownSet, _bOutHcUpSet, _bOutHcGateMeanSet;
    private TrellisBatchSets? _bOutHcDownTrl, _bOutHcUpTrl, _bOutMatTrl;
    private TrellisBatchSets[]? _bLmBandTrl;
    private float[]? _hostVerifyLogits;
    private VulkanCompute.GBuf?[][]? _verifyConvSlots;
    private VulkanCompute.GBuf?[][]? _verifyRecSlots;
    private VulkanCompute.GBuf?[]? _verifyConvPacked;
    private VulkanCompute.GBuf?[]? _verifyRecPacked;
    private VulkanCompute.GBuf?[]? _verifyTreeU, _verifyTreeK, _verifyTreeGamma;
    private bool _lastVerifyUsedPacked, _lastVerifyUsedTreeWy, _verifyRecSnapIsF16;
    private int _pendingTreeWyCommitSteps;
    private VulkanCompute.GBuf[][]? _verifyPleHistSlots;
    private byte[][]? _verifyPlePrevTokenSlots;
    private byte[][][]? _verifyQsaSlots;

    public string DeviceName => _ctx.DeviceName;
    public bool TieredMoe => _tieredMoe;
    public bool SupportsDeviceSampling => Environment.GetEnvironmentVariable("GLACIER_NO_DEVICE_SAMPLING") != "1";

    private static bool IsLayeredOrSoftwareAdapter(string name) =>
        name.Contains("llvmpipe", StringComparison.OrdinalIgnoreCase) ||
        name.Contains("lavapipe", StringComparison.OrdinalIgnoreCase) ||
        name.Contains("software", StringComparison.OrdinalIgnoreCase) ||
        name.Contains("Microsoft Direct3D12", StringComparison.OrdinalIgnoreCase) ||
        name.Contains("Dozen", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Maps a Glacier device name (e.g. "AMD Radeon 890M Graphics") to a Vulkan physical-device ordinal.
    /// Prefers native Vulkan ICD drivers over D3D12/Dozen layered adapters and never selects software rasterizers.
    /// </summary>
    public static int FindVulkanDevice(string glacierDeviceName)
    {
        try
        {
            var devices = VulkanContext.EnumerateDevices();
            int firstNative = -1;
            foreach (var d in devices)
            {
                if (IsLayeredOrSoftwareAdapter(d.Name))
                    continue;
                if (firstNative < 0) firstNative = d.Index;
                if (!string.IsNullOrEmpty(glacierDeviceName) &&
                    (d.Name.Contains(glacierDeviceName, StringComparison.OrdinalIgnoreCase) ||
                     glacierDeviceName.Contains(d.Name, StringComparison.OrdinalIgnoreCase)))
                    return d.Index;
            }
            if (firstNative >= 0)
                return firstNative;

            int firstLayered = -1;
            foreach (var d in devices)
            {
                if (d.Name.Contains("llvmpipe", StringComparison.OrdinalIgnoreCase) ||
                    d.Name.Contains("lavapipe", StringComparison.OrdinalIgnoreCase) ||
                    d.Name.Contains("software", StringComparison.OrdinalIgnoreCase))
                    continue;
                if (firstLayered < 0) firstLayered = d.Index;
                if (!string.IsNullOrEmpty(glacierDeviceName) &&
                    (d.Name.Contains(glacierDeviceName, StringComparison.OrdinalIgnoreCase) ||
                     glacierDeviceName.Contains(d.Name, StringComparison.OrdinalIgnoreCase)))
                    return d.Index;
            }
            return firstLayered;
        }
        catch
        {
            return -1;
        }
    }

    /// <summary>Returns true when the Vulkan runner can execute this model; otherwise <paramref name="reason"/> explains why not.</summary>
    public static bool IsSupported(ModelWeights w, out string reason)
    {
        reason = "";
        if (!w.IsHybridSsm) { reason = "not a hybrid Gated DeltaNet model"; return false; }
        if (w.PrismHadamard != null)
        {
            if (w.PrismHadamard.BlockSize > 2048) { reason = $"Unsupported prism.hadamard.block_size {w.PrismHadamard.BlockSize} (> 2048)."; return false; }
            if (w.PrismHadamard.Transform != "normalized-sylvester-walsh-hadamard") { reason = $"Unsupported prism.hadamard.transform '{w.PrismHadamard.Transform}'."; return false; }
            if (!HasEmbeddedShader("prism_hadamard_fwd")) { reason = "Embedded Vulkan shader 'prism_hadamard_fwd' is missing."; return false; }
            for (int l = 0; l < w.Layers.Length; l++)
            {
                if (w.Layers[l].IsGdn &&
                    (w.PrismHadamard.IsForwardRotated($"blk.{l}.ssm_alpha.weight") ||
                     w.PrismHadamard.IsForwardRotated($"blk.{l}.ssm_beta.weight")))
                {
                    reason = $"Unsupported prism.hadamard rotation on ssm_alpha/ssm_beta at layer {l}.";
                    return false;
                }
            }
        }
        if (w.HeadDim != HeadDim || w.ValueDim != HeadDim) { reason = $"attention head dim {w.HeadDim}/{w.ValueDim} != {HeadDim}"; return false; }
        if (w.SsmStateSize != StateDim || w.SsmConvKernel != ConvKernel) { reason = "unsupported SSM state size or conv kernel"; return false; }
        if (w.SsmTimeStepRank * StateDim != w.SsmInnerSize) { reason = "SSM inner size != heads * state dim"; return false; }
        if (w.HeadCount % w.HeadCountKv != 0) { reason = "head count not divisible by KV head count"; return false; }
        foreach (var l in w.Layers)
        {
            if (!l.IsGdn && !l.HasQGate) { reason = "full-attention layer without Q gate"; return false; }
            if (!l.IsMoe && l.HasFusedGateUp && !IsKernelType(l.FfnUpType)) { reason = $"fused gate/up FFN uses unsupported weight type {l.FfnUpType}"; return false; }

            // Weight matrices must use a quantisation type that has a Vulkan kernel. Checked here, before any GPU memory is
            // allocated, so that unsupported files fail fast and fall back to the CPU engine.
            (string Name, bool Present, GgufType T)[] mats =
            {
                ("attn_qkv", l.QkvWeight != null, l.QkvType), ("attn_gate", l.AttnGateWeight != null, l.AttnGateType), ("ssm_out", l.SsmOutWeight != null, l.SsmOutType),
                ("attn_q", l.QWeight != null, l.QType), ("attn_k", l.KWeight != null, l.KType), ("attn_v", l.VWeight != null, l.VType), ("attn_output", l.AttnOutWeight != null, l.AttnOutType),
                ("ffn_gate", l.FfnGateWeight != null, l.FfnGateType), ("ffn_up", l.FfnUpWeight != null, l.FfnUpType), ("ffn_down", l.FfnDownWeight != null, l.FfnDownType),
                ("ffn_gate_exps", l.FfnGateExpsWeight != null, l.FfnGateExpsType), ("ffn_up_exps", l.FfnUpExpsWeight != null, l.FfnUpExpsType), ("ffn_gate_up_exps", l.FfnGateUpExpsWeight != null, l.FfnGateUpExpsType), ("ffn_down_exps", l.FfnDownExpsWeight != null, l.FfnDownExpsType),
                ("ffn_gate_shexp", l.FfnGateShexpWeight != null, l.FfnGateShexpType), ("ffn_up_shexp", l.FfnUpShexpWeight != null, l.FfnUpShexpType), ("ffn_down_shexp", l.FfnDownShexpWeight != null, l.FfnDownShexpType),
                ("hc_attn_down", l.HcAttnDownWeight != null, l.HcAttnDownType), ("hc_attn_up", l.HcAttnUpWeight != null, l.HcAttnUpType), ("hc_attn_inject", l.HcAttnInjectWeight != null, l.HcAttnInjectType),
                ("hc_ffn_down", l.HcFfnDownWeight != null, l.HcFfnDownType), ("hc_ffn_up", l.HcFfnUpWeight != null, l.HcFfnUpType), ("hc_ffn_inject", l.HcFfnInjectWeight != null, l.HcFfnInjectType),
            };
            foreach (var (name, present, t) in mats)
                if (present && !IsKernelType(t)) { reason = $"tensor '{name}' uses unsupported weight type {t}"; return false; }
            if (l.IsGdn && !(l.SsmAlphaType == GgufType.F32 || IsKernelType(l.SsmAlphaType)) ||
                l.IsGdn && !(l.SsmBetaType == GgufType.F32 || IsKernelType(l.SsmBetaType)))
            { reason = "ssm_alpha / ssm_beta use an unsupported weight type"; return false; }
        }
        if (w.OutputHcDownWeight != null && !IsKernelType(w.OutputHcDownType)) { reason = $"output_hc_down uses unsupported weight type {w.OutputHcDownType}"; return false; }
        if (w.OutputHcUpWeight != null && !IsKernelType(w.OutputHcUpType)) { reason = $"output_hc_up uses unsupported weight type {w.OutputHcUpType}"; return false; }
        if (!IsEmbedKernelType(w.EmbdType)) { reason = $"token embedding uses unsupported weight type {w.EmbdType}"; return false; }
        if (!IsKernelType(w.OutType)) { reason = $"output head uses unsupported weight type {w.OutType}"; return false; }
        return true;
    }

    internal static bool IsEmbedKernelType(GgufType t) => GgufTypes.IsTrellis(t) || t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0 or GgufType.F16 or GgufType.BF16 or GgufType.Q4_0 or GgufType.Q3_K or GgufType.IQ4_NL or GgufType.Q2_K or GgufType.GgmlQ2_0 or GgufType.Q5_0;
    internal static bool IsKernelType(GgufType t) => GgufTypes.IsTrellis(t) || t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0 or GgufType.IQ4_XS or GgufType.MXFP4 or GgufType.Q3_K or GgufType.IQ4_NL or GgufType.Q2_K or GgufType.Q4_0 or GgufType.F16 or GgufType.BF16 or GgufType.GgmlQ2_0 or GgufType.Q5_0;

    internal static int QIdx(GgufType t) => t switch
    {
        GgufType.Q4_K => 0,
        GgufType.Q5_K => 1,
        GgufType.Q6_K => 2,
        GgufType.Q8_0 => 3,
        GgufType.IQ4_XS => 4,
        GgufType.MXFP4 => 5,
        GgufType.Q3_K => 6,
        GgufType.IQ4_NL => 7,
        GgufType.Q2_K => 8,
        GgufType.Q4_0 => 9,
        GgufType.F16 => 10,
        GgufType.BF16 => 11,
        GgufType.GgmlQ2_0 => 12,
        GgufType.Q5_0 => 13,
        _ => throw new NotSupportedException($"Vulkan runner does not support weight type {t}.")
    };

    internal static bool HasEmbeddedShader(string name)
    {
        using Stream? s = typeof(VulkanCompute).Assembly.GetManifestResourceStream($"vkshader.{name}.spv");
        return s != null;
    }

    public Qwen35VulkanModel(ModelWeights weights, int maxSeqLen, int deviceOrdinal = 0, bool? tieredMoe = null, PleIoMode pleIoMode = PleIoMode.Auto, ulong explicitVramReserveBytes = 0)
    {
        if (!IsSupported(weights, out string why))
            throw new NotSupportedException($"Vulkan runner cannot execute this model: {why}.");

        _w = weights;
        _maxSeq = maxSeqLen;
        _dim = weights.EmbeddingLength;
        _vocab = weights.VocabSize;
        _explicitVramReserveBytes = explicitVramReserveBytes;
        long scoreBytesPerTok = Math.Max(1L, (long)weights.HeadCount * Math.Max(1, maxSeqLen) * 4L);
        int capByScores = (int)Math.Clamp((256L * 1024 * 1024) / scoreBytesPerTok, 32, MaxBatchCap);
        int baseBatchMax = weights.IsMoe ? Math.Min(capByScores, Math.Max(32, 4096 / Math.Max(1, weights.ExpertUsedCount))) : capByScores;
        _lastHidden = new float[_dim];
        _ctx = new VulkanContext(deviceOrdinal);
        _vk = new VulkanCompute(_ctx);
        InitQwen4Exp(pleIoMode);

        if (tieredMoe.HasValue)
        {
            _tieredMoe = tieredMoe.Value && weights.IsMoe;
        }
        else if (weights.IsMoe)
        {
            ulong expertBytes = EstimateMoeExpertBytes(weights);
            ulong trunkMargin = 512UL * 1024 * 1024;
            ulong budget = _ctx.DeviceLocalVramBytes;
            _tieredMoe = budget > 0 && (expertBytes + trunkMargin) > budget;
        }
        _batchMax = _tieredMoe ? Math.Min(baseBatchMax, 64) : baseBatchMax;

        if (_tieredMoe)
        {
            GlacierDiagnostics.LogInformation($"[Vulkan TieredMoE] Attention, Router & Shared Experts pinned on GPU ({_ctx.DeviceName}); initializing VRAM Expert Slot Cache + Co-Scheduled Parallel CPU Overflow.");
        }

        try
        {
            // ---- kernels ----
            bool enableWmmaI8 = _ctx.HasCooperativeMatrixInt8Rdna3 && Environment.GetEnvironmentVariable("GLACIER_NO_VK_WMMA_I8") != "1";
            if (HasEmbeddedShader("quantize_q8_1"))
            {
                try { _kQuantQ8_1 = _vk.LoadEmbedded("quantize_q8_1", 3, 8, (1u << 1) | (1u << 2)); }
                catch { _kQuantQ8_1 = null; }
            }
            bool loadQ8Gemv = _enableVkQ8Gemv && _kQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct;
            if (loadQ8Gemv)
            {
                if (HasEmbeddedShader("rmsnorm_q8"))
                {
                    try { _kRmsQ8 = _vk.LoadEmbedded("rmsnorm_q8", 5, 8, (1u << 2) | (1u << 3) | (1u << 4)); }
                    catch { _kRmsQ8 = null; }
                }
                if (HasEmbeddedShader("residual_rmsnorm_q8"))
                {
                    try { _kResRmsQ8 = _vk.LoadEmbedded("residual_rmsnorm_q8", 6, 8, (1u << 0) | (1u << 3) | (1u << 4) | (1u << 5)); }
                    catch { _kResRmsQ8 = null; }
                }
                if (HasEmbeddedShader("swiglu_q8"))
                {
                    try { _kSwiQ8 = _vk.LoadEmbedded("swiglu_q8", 4, 4, (1u << 2) | (1u << 3)); }
                    catch { _kSwiQ8 = null; }
                }
            }
            bool loadQ8Wmma = _enableWmmaPrefill && _enableVkQ8Gemm && _kQuantQ8_1 != null &&
                              _ctx.HasCooperativeMatrixInt8Rdna3;
            bool loadDp4aGemm = _enableWmmaPrefill && _enableVkQ8Gemm && _enableVkDp4aGemm &&
                                _kQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct &&
                                !_ctx.HasCooperativeMatrixInt8Rdna3;
            int loadedQ8Wmma = 0, loadedDp4aGemm = 0, loadedMoeQ8Wmma = 0, loadedMoeDp4a = 0;
            for (int t = 0; t < 14; t++)
            {
                bool loadQmvR2 = loadQ8Gemv && _enableVkQmvR2 && _ctx.SupportsRequiredSubgroupSize32 && _ctx.SupportsSubgroupShuffle;
                if (HasEmbeddedShader($"qmatvec_q{t}")) _kMv[t] = _vk.LoadEmbedded($"qmatvec_q{t}", 3, 8, 1u << 2);
                if (loadQmvR2 && HasEmbeddedShader($"qmatvec_q8_r2_q{t}"))
                {
                    try { _kMvQ8R2[t] = _vk.LoadEmbedded($"qmatvec_q8_r2_q{t}", 4, 8, 1u << 3, requiredSubgroupSize: 32); }
                    catch { _kMvQ8R2[t] = null; }
                }
                if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_q8_q{t}"))
                {
                    try { _kMvQ8[t] = _vk.LoadEmbedded($"qmatvec_q8_q{t}", 4, 8, 1u << 3); }
                    catch { _kMvQ8[t] = null; }
                }
                if (loadQmvR2 && HasEmbeddedShader($"qmatvec_q8_gu_swiglu_q8_q{t}"))
                {
                    try { _kMvQ8GuSwigluQ8[t] = _vk.LoadEmbedded($"qmatvec_q8_gu_swiglu_q8_q{t}", 6, 8, (1u << 4) | (1u << 5), requiredSubgroupSize: 32); }
                    catch { _kMvQ8GuSwigluQ8[t] = null; }
                }
                if (HasEmbeddedShader($"qmatvec_moe_q{t}")) _kMoe[t] = _vk.LoadEmbedded($"qmatvec_moe_q{t}", 4, 16, 1u << 2);
                if (loadQmvR2 && HasEmbeddedShader($"qmatvec_moe_q8_r2_q{t}"))
                {
                    try { _kMoeQ8R2[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_r2_q{t}", 5, 16, 1u << 3, requiredSubgroupSize: 32); }
                    catch { _kMoeQ8R2[t] = null; }
                }
                if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_moe_q8_q{t}"))
                {
                    try { _kMoeQ8[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_q{t}", 5, 16, 1u << 3); }
                    catch { _kMoeQ8[t] = null; }
                }
                if (_enableVkMoeB1Fused && loadQmvR2 && HasEmbeddedShader($"qmatvec_moe_q8_gate_up_swiglu_q8_q{t}"))
                {
                    try { _kMoeQ8GateUpSwigluQ8[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_gate_up_swiglu_q8_q{t}", 7, 12, (1u << 4) | (1u << 5), requiredSubgroupSize: 32); }
                    catch { _kMoeQ8GateUpSwigluQ8[t] = null; }
                }
                if (loadQmvR2 && HasEmbeddedShader($"qmatvec_moe_q8_gu_swiglu_q8_q{t}"))
                {
                    try { _kMoeQ8GuSwigluQ8[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_gu_swiglu_q8_q{t}", 7, 12, (1u << 4) | (1u << 5), requiredSubgroupSize: 32); }
                    catch { _kMoeQ8GuSwigluQ8[t] = null; }
                }
                if (_enableVkLmHeadExtrema && loadQmvR2 && HasEmbeddedShader($"lm_head_extrema_s1_q{t}"))
                {
                    try { _kLmHeadExtremaS1[t] = _vk.LoadEmbedded($"lm_head_extrema_s1_q{t}", 5, 12, (1u << 3) | (1u << 4), requiredSubgroupSize: 32); }
                    catch { _kLmHeadExtremaS1[t] = null; }
                }
                if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_moe_q8_gate_up_swiglu_q{t}"))
                {
                    try { _kMoeQ8GateUpSwiglu[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_gate_up_swiglu_q{t}", 6, 12, 1u << 4); }
                    catch { _kMoeQ8GateUpSwiglu[t] = null; }
                }
                if (HasEmbeddedShader($"embed_q{t}")) _kEmbed[t] = _vk.LoadEmbedded($"embed_q{t}", 2, 8, 1u << 1);
                if (HasEmbeddedShader($"qmatmat_q{t}")) _kMm[t] = _vk.LoadEmbedded($"qmatmat_q{t}", 3, 12, 1u << 2);
                if (_enableQmmB4 && loadQ8Gemv && HasEmbeddedShader($"qmatmat_b5_q8_q{t}") &&
                    (t != 12 || _ctx.SupportsRequiredSubgroupSize32))
                {
                    try { _kMmB5Q8[t] = _vk.LoadEmbedded($"qmatmat_b5_q8_q{t}", 4, 12, 1u << 3, requiredSubgroupSize: t == 12 ? 32u : 0u); }
                    catch { _kMmB5Q8[t] = null; }
                }
                if (_enableQmmB4 && HasEmbeddedShader($"qmatmat_b4_q{t}")) _kMmB4[t] = _vk.LoadEmbedded($"qmatmat_b4_q{t}", 3, 12, 1u << 2);
                if (loadDp4aGemm && _enableVkDp4a64x128 && _ctx.SupportsRequiredSubgroupSize32 &&
                    HasEmbeddedShader($"qmatmat_dp4a_64x128_q{t}"))
                {
                    try
                    {
                        _kMmDp4a_64x128[t] = _vk.LoadEmbedded($"qmatmat_dp4a_64x128_q{t}", 4, 12, 1u << 3, requiredSubgroupSize: 32);
                        loadedDp4aGemm++;
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogInformation($"[Vulkan Q35 DP4A] Failed to load qmatmat_dp4a_64x128_q{t}: {ex.Message}");
                        _kMmDp4a_64x128[t] = null;
                    }
                }
                if (loadDp4aGemm && HasEmbeddedShader($"qmatmat_dp4a_64_q{t}"))
                {
                    try
                    {
                        _kMmDp4a_64[t] = _vk.LoadEmbedded($"qmatmat_dp4a_64_q{t}", 4, 12, 1u << 3, requiredSubgroupSize: 32);
                        loadedDp4aGemm++;
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogInformation($"[Vulkan Q35 DP4A] Failed to load qmatmat_dp4a_64_q{t}: {ex.Message}");
                        _kMmDp4a_64[t] = null;
                    }
                }
                if (loadDp4aGemm && _enableVkDp4a128 && HasEmbeddedShader($"qmatmat_dp4a_128_q{t}"))
                {
                    try
                    {
                        _kMmDp4a_128[t] = _vk.LoadEmbedded($"qmatmat_dp4a_128_q{t}", 4, 12, 1u << 3, requiredSubgroupSize: 32);
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogInformation($"[Vulkan Q35 DP4A128] Failed to load qmatmat_dp4a_128_q{t}: {ex.Message}");
                        _kMmDp4a_128[t] = null;
                    }
                }
                if (loadQ8Wmma && HasEmbeddedShader($"qmatmat_wmma_q8_128_q{t}") && HasEmbeddedShader($"qmatmat_wmma_q8_64_q{t}"))
                {
                    try
                    {
                        _kMmCmQ8_128[t] = _vk.LoadEmbedded($"qmatmat_wmma_q8_128_q{t}", 4, 12, 1u << 3, requiredSubgroupSize: 32);
                        _kMmCmQ8_64[t] = _vk.LoadEmbedded($"qmatmat_wmma_q8_64_q{t}", 4, 12, 1u << 3, requiredSubgroupSize: 32);
                        loadedQ8Wmma++;
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogInformation($"[Vulkan Q35 WMMA] Failed to load qmatmat_wmma_q8_q{t}: {ex.Message}");
                        _kMmCmQ8_128[t] = null; _kMmCmQ8_64[t] = null;
                    }
                }
                if (_enableWmmaPrefill && _ctx.HasCooperativeMatrix && _ctx.SupportsFloat16 &&
                    (_ctx.SubgroupSize == 32 || _ctx.SubgroupSize == 64))
                {
                    if (enableWmmaI8 && HasEmbeddedShader($"qmatmat_wmma_i8_q{t}"))
                    {
                        try { _kMmCm[t] = _vk.LoadEmbedded($"qmatmat_wmma_i8_q{t}", 3, 12, 1u << 2, requiredSubgroupSize: 32); _kMmCmIsI8[t] = true; }
                        catch (Exception ex)
                        {
                            GlacierDiagnostics.LogInformation($"[Vulkan Q35 WMMA] Failed to load qmatmat_wmma_i8_q{t}: {ex.Message}");
                            _kMmCm[t] = null; _kMmCmIsI8[t] = false;
                        }
                    }
                    if (_kMmCm[t] == null && HasEmbeddedShader($"qmatmat_wmma_q{t}"))
                    {
                        try { _kMmCm[t] = _vk.LoadEmbedded($"qmatmat_wmma_q{t}", 3, 12, 1u << 2); _kMmCmIsI8[t] = false; }
                        catch { _kMmCm[t] = null; }
                    }
                }
                if (HasEmbeddedShader($"embed_batch_q{t}")) _kEmbedB[t] = _vk.LoadEmbedded($"embed_batch_q{t}", 3, 8, 1u << 1);
                if (HasEmbeddedShader($"qmatmat_moe_grouped_q{t}")) _kQmmMoe[t] = _vk.LoadEmbedded($"qmatmat_moe_grouped_q{t}", 9, 16, 1u << 2);
                if (loadQ8Gemv && _ctx.SupportsRequiredSubgroupSize32 && HasEmbeddedShader($"qmatmat_moe_sparse_q8_q{t}"))
                {
                    try
                    {
                        _kQmmMoeSparseQ8[t] = _vk.LoadEmbedded($"qmatmat_moe_sparse_q8_q{t}", 10, 16, 1u << 3, requiredSubgroupSize: 32);
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogInformation($"[Vulkan Q35 Sparse] Failed to load qmatmat_moe_sparse_q8_q{t}: {ex.Message}");
                        _kQmmMoeSparseQ8[t] = null;
                    }
                }
                if (loadDp4aGemm && HasEmbeddedShader($"qmatmat_moe_dp4a_q{t}"))
                {
                    try
                    {
                        _kQmmMoeDp4a[t] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_q{t}", 10, 16, 1u << 3, requiredSubgroupSize: 32);
                        if (HasEmbeddedShader($"qmatmat_moe_dp4a_16_q{t}"))
                            _kQmmMoeDp4a_16[t] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_16_q{t}", 10, 16, 1u << 3, requiredSubgroupSize: 32);
                        if (HasEmbeddedShader($"qmatmat_moe_dp4a_gu_swiglu_q{t}"))
                            _kQmmMoeDp4aGuSwiglu[t] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_q{t}", 11, 16, 1u << 4, requiredSubgroupSize: 32);
                        if (_enableVkDp4aGuSwigluQ8 && _ctx.SupportsSubgroupShuffle && HasEmbeddedShader($"qmatmat_moe_dp4a_gu_swiglu_q8_q{t}"))
                        {
                            _kQmmMoeDp4aGuSwigluQ8[t] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_q8_q{t}", 12, 16, (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
                            if (HasEmbeddedShader($"qmatmat_moe_dp4a_gu_swiglu_q8_32_q{t}"))
                                _kQmmMoeDp4aGuSwigluQ8_32[t] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_q8_32_q{t}", 12, 16, (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
                        }
                        if (HasEmbeddedShader($"qmatmat_moe_dp4a_gu_swiglu_32_q{t}"))
                            _kQmmMoeDp4aGuSwiglu32[t] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_32_q{t}", 11, 16, 1u << 4, requiredSubgroupSize: 32);
                        loadedMoeDp4a++;
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogInformation($"[Vulkan Q35 DP4A] Failed to load qmatmat_moe_dp4a_q{t}: {ex.Message}");
                        _kQmmMoeDp4a[t] = null; _kQmmMoeDp4a_16[t] = null; _kQmmMoeDp4aGuSwiglu[t] = null; _kQmmMoeDp4aGuSwigluQ8[t] = null; _kQmmMoeDp4aGuSwigluQ8_32[t] = null; _kQmmMoeDp4aGuSwiglu32[t] = null;
                    }
                }
                if (loadQ8Wmma && HasEmbeddedShader($"qmatmat_moe_wmma_q8_q{t}"))
                {
                    try
                    {
                        _kQmmMoeWmmaQ8[t] = _vk.LoadEmbedded($"qmatmat_moe_wmma_q8_q{t}", 10, 16, 1u << 3, requiredSubgroupSize: 32);
                        if (HasEmbeddedShader($"qmatmat_moe_wmma_q8_16_q{t}"))
                            _kQmmMoeWmmaQ8_16[t] = _vk.LoadEmbedded($"qmatmat_moe_wmma_q8_16_q{t}", 10, 16, 1u << 3, requiredSubgroupSize: 32);
                        loadedMoeQ8Wmma++;
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogInformation($"[Vulkan Q35 WMMA] Failed to load qmatmat_moe_wmma_q8_q{t}: {ex.Message}");
                        _kQmmMoeWmmaQ8[t] = null; _kQmmMoeWmmaQ8_16[t] = null;
                    }
                }
                if (_enableWmmaPrefill && _ctx.HasCooperativeMatrix && _ctx.SupportsFloat16 &&
                    (_ctx.SubgroupSize == 32 || _ctx.SubgroupSize == 64) && HasEmbeddedShader($"qmatmat_moe_wmma_q{t}"))
                {
                    try { _kQmmMoeWmma[t] = _vk.LoadEmbedded($"qmatmat_moe_wmma_q{t}", 9, 16, 1u << 2); }
                    catch { _kQmmMoeWmma[t] = null; }
                }
                if (HasEmbeddedShader($"qmatvec_moe_gate_up_swiglu_q{t}")) _kMoeGateUpSwiglu[t] = _vk.LoadEmbedded($"qmatvec_moe_gate_up_swiglu_q{t}", 5, 12, 1u << 3);
                if (_enableVkMvAdapt)
                {
                    if (HasEmbeddedShader($"qmatvec_r2_q{t}")) _kMvR2[t] = _vk.LoadEmbedded($"qmatvec_r2_q{t}", 3, 8, 1u << 2);
                    if (HasEmbeddedShader($"qmatvec_r1_q{t}")) _kMvR1[t] = _vk.LoadEmbedded($"qmatvec_r1_q{t}", 3, 8, 1u << 2);
                    if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_q8_y2_q{t}")) { try { _kMvQ8Y2[t] = _vk.LoadEmbedded($"qmatvec_q8_y2_q{t}", 4, 8, 1u << 3); } catch { _kMvQ8Y2[t] = null; } }
                    if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_q8_y1_q{t}")) { try { _kMvQ8Y1[t] = _vk.LoadEmbedded($"qmatvec_q8_y1_q{t}", 4, 8, 1u << 3); } catch { _kMvQ8Y1[t] = null; } }
                    if (loadQmvR2 && HasEmbeddedShader($"qmatvec_q8_r2_y2_q{t}")) { try { _kMvQ8R2_Y2[t] = _vk.LoadEmbedded($"qmatvec_q8_r2_y2_q{t}", 4, 8, 1u << 3, requiredSubgroupSize: 32); } catch { _kMvQ8R2_Y2[t] = null; } }
                    if (loadQmvR2 && HasEmbeddedShader($"qmatvec_q8_r2_y1_q{t}")) { try { _kMvQ8R2_Y1[t] = _vk.LoadEmbedded($"qmatvec_q8_r2_y1_q{t}", 4, 8, 1u << 3, requiredSubgroupSize: 32); } catch { _kMvQ8R2_Y1[t] = null; } }
                    if (loadQmvR2 && HasEmbeddedShader($"qmatvec_q8_r1_q{t}")) { try { _kMvQ8R1[t] = _vk.LoadEmbedded($"qmatvec_q8_r1_q{t}", 4, 8, 1u << 3, requiredSubgroupSize: 32); } catch { _kMvQ8R1[t] = null; } }
                    if (HasEmbeddedShader($"qmatvec_moe_r2_q{t}")) _kMoeR2[t] = _vk.LoadEmbedded($"qmatvec_moe_r2_q{t}", 4, 16, 1u << 2);
                    if (HasEmbeddedShader($"qmatvec_moe_r1_q{t}")) _kMoeR1[t] = _vk.LoadEmbedded($"qmatvec_moe_r1_q{t}", 4, 16, 1u << 2);
                    if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_moe_q8_y2_q{t}")) { try { _kMoeQ8Y2[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_y2_q{t}", 5, 16, 1u << 3); } catch { _kMoeQ8Y2[t] = null; } }
                    if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_moe_q8_y1_q{t}")) { try { _kMoeQ8Y1[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_y1_q{t}", 5, 16, 1u << 3); } catch { _kMoeQ8Y1[t] = null; } }
                    if (loadQmvR2 && HasEmbeddedShader($"qmatvec_moe_q8_r2_y2_q{t}")) { try { _kMoeQ8R2_Y2[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_r2_y2_q{t}", 5, 16, 1u << 3, requiredSubgroupSize: 32); } catch { _kMoeQ8R2_Y2[t] = null; } }
                    if (loadQmvR2 && HasEmbeddedShader($"qmatvec_moe_q8_r2_y1_q{t}")) { try { _kMoeQ8R2_Y1[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_r2_y1_q{t}", 5, 16, 1u << 3, requiredSubgroupSize: 32); } catch { _kMoeQ8R2_Y1[t] = null; } }
                    if (loadQmvR2 && HasEmbeddedShader($"qmatvec_moe_q8_r1_q{t}")) { try { _kMoeQ8R1[t] = _vk.LoadEmbedded($"qmatvec_moe_q8_r1_q{t}", 5, 16, 1u << 3, requiredSubgroupSize: 32); } catch { _kMoeQ8R1[t] = null; } }
                    if (HasEmbeddedShader($"qmatmat_r2_q{t}")) _kMmR2[t] = _vk.LoadEmbedded($"qmatmat_r2_q{t}", 3, 12, 1u << 2);
                    if (HasEmbeddedShader($"qmatmat_r1_q{t}")) _kMmR1[t] = _vk.LoadEmbedded($"qmatmat_r1_q{t}", 3, 12, 1u << 2);
                    if (_kMmB5Q8[t] != null)
                    {
                        if (HasEmbeddedShader($"qmatmat_b5_q8_y2_q{t}")) { try { _kMmB5Q8Y2[t] = _vk.LoadEmbedded($"qmatmat_b5_q8_y2_q{t}", 4, 12, 1u << 3, requiredSubgroupSize: t == 12 ? 32u : 0u); } catch { _kMmB5Q8Y2[t] = null; } }
                        if (HasEmbeddedShader($"qmatmat_b5_q8_y1_q{t}")) { try { _kMmB5Q8Y1[t] = _vk.LoadEmbedded($"qmatmat_b5_q8_y1_q{t}", 4, 12, 1u << 3, requiredSubgroupSize: t == 12 ? 32u : 0u); } catch { _kMmB5Q8Y1[t] = null; } }
                    }
                }
            }
            GlacierDiagnostics.LogInformation(
                $"[Vulkan Q35 Batch] {_ctx.DeviceName} | Sg={_ctx.SubgroupSize} ReqSg32={_ctx.SupportsRequiredSubgroupSize32} CoopMatF16={_ctx.HasCooperativeMatrix} CoopMatI8Rdna3={_ctx.HasCooperativeMatrixInt8Rdna3} Q8Wmma={loadedQ8Wmma} Dp4aGemm={loadedDp4aGemm} MoeQ8Wmma={loadedMoeQ8Wmma} MoeDp4a={loadedMoeDp4a}");
            _kF32 = _vk.LoadEmbedded("f32_matvec", 3, 8, 1u << 2);
            _kRms = _vk.LoadEmbedded("rmsnorm", 3, 12, 1u << 2);
            _kSwi = _vk.LoadEmbedded("elementwise_swiglu", 3, 4, 1u << 2);
            _kAdd = _vk.LoadEmbedded("elementwise_add", 3, 4, 1u << 0);
            _kConv = _vk.LoadEmbedded("gdn_conv", 4, 4, (1u << 2) | (1u << 3));
            _kL2 = _vk.LoadEmbedded("gdn_l2", 1, 4, 1u << 0);
            _kRec = _vk.LoadEmbedded("gdn_rec", 7, 8, (1u << 5) | (1u << 6));
            _kTopk = _vk.LoadEmbedded("moe_topk", 3, 12, (1u << 1) | (1u << 2));
            _kComb = _vk.LoadEmbedded("moe_combine", 6, 12, 1u << 0);
            if (HasEmbeddedShader("moe_topk_batch")) _kTopkB = _vk.LoadEmbedded("moe_topk_batch", 3, 12, (1u << 1) | (1u << 2));
            if (HasEmbeddedShader("moe_group_tokens")) _kMoeGroup = _vk.LoadEmbedded("moe_group_tokens", 7, 8, (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6));
            if (HasEmbeddedShader("moe_combine_batch")) _kCombB = _vk.LoadEmbedded("moe_combine_batch", 6, 16, 1u << 0);
            _useFp16Kv = HasEmbeddedShader("attn_prep_f16") && HasEmbeddedShader("attn_decode_f16")
                && (_qsaIndexers == null || HasEmbeddedShader("qsa_sparse_decode_f16"));
            _kPrep = _vk.LoadEmbedded(_useFp16Kv ? "attn_prep_f16" : "attn_prep", 9, 28, (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8));
            _kDec = _useFp16Kv
                ? _vk.LoadEmbedded("attn_decode_f16", 6, 20, (1u << 4) | (1u << 5), requiredSubgroupSize: 32)
                : _vk.LoadEmbedded("attn_decode", 6, 20, (1u << 4) | (1u << 5));
            string flashQgateName = _useFp16Kv ? "attn_flash_qgate_f16" : "attn_flash_qgate";
            if (HeadDim == 256 && _ctx.SupportsRequiredSubgroupSize32 && HasEmbeddedShader(flashQgateName))
            {
                try { _kDecFlash = _vk.LoadEmbedded(flashQgateName, 5, 24, 1u << 4, requiredSubgroupSize: 32); }
                catch { _kDecFlash = null; }
            }
            _kF32Mm = _vk.LoadEmbedded("f32_matmat", 3, 12, 1u << 2, requiredSubgroupSize: 32);
            _kBiasBatch = _vk.LoadEmbedded("bias_add_batch", 2, 8, 1u << 0);
            _kCopy = _vk.LoadEmbedded("copy_f32", 2, 12, 1u << 1);
            _kConvB = _vk.LoadEmbedded("gdn_conv_b", 4, 8, (1u << 2) | (1u << 3));
            _kL2B = _vk.LoadEmbedded("gdn_l2_b", 1, 8, 1u << 0);
            _kRecB = _vk.LoadEmbedded("gdn_rec_b", 7, 16, (1u << 5) | (1u << 6));
            if (HasEmbeddedShader("gdn_conv_chunk")) _kConvChunk = _vk.LoadEmbedded("gdn_conv_chunk", 4, 8, (1u << 2) | (1u << 3));
            if (HasEmbeddedShader("gdn_rec_chunk")) _kRecChunk = _vk.LoadEmbedded("gdn_rec_chunk", 7, 16, (1u << 5) | (1u << 6));
            if (_enableVkGdnC16 &&
                _ctx.HasCooperativeMatrix && _ctx.HasCooperativeMatrixFp16Acc && !_ctx.IsAmdProprietaryDriver &&
                _ctx.SupportsFloat16 && _ctx.SupportsSubgroupArithmetic &&
                (_ctx.SubgroupSize == 32 || _ctx.SupportsRequiredSubgroupSize32) &&
                HasEmbeddedShader("gdn_rec_chunk_wy16"))
            {
                try { _kRecChunkWy16 = _vk.LoadEmbedded("gdn_rec_chunk_wy16", 7, 16, (1u << 5) | (1u << 6), requiredSubgroupSize: 32); }
                catch { _kRecChunkWy16 = null; }
            }
            if (_enableVkLmHeadExtrema && _ctx.SupportsSubgroupArithmetic &&
                (_ctx.SubgroupSize == 32 || _ctx.SupportsRequiredSubgroupSize32) &&
                HasEmbeddedShader("lm_head_extrema_s2"))
            {
                try { _kLmHeadExtremaS2 = _vk.LoadEmbedded("lm_head_extrema_s2", 3, 8, 1u << 2, requiredSubgroupSize: 32); }
                catch { _kLmHeadExtremaS2 = null; }
            }
            if (HasEmbeddedShader("gdn_conv_chunk_snap")) _kConvChunkSnap = _vk.LoadEmbedded("gdn_conv_chunk_snap", 5, 12, (1u << 2) | (1u << 3) | (1u << 4));
            if (HasEmbeddedShader("gdn_rec_chunk_snap")) _kRecChunkSnap = _vk.LoadEmbedded("gdn_rec_chunk_snap", 8, 20, (1u << 5) | (1u << 6) | (1u << 7));
            if (HasEmbeddedShader("gdn_rec_chunk_snap_f16") && HasEmbeddedShader("gdn_rec_restore_f16"))
            {
                try
                {
                    _kRecChunkSnapF16 = _vk.LoadEmbedded("gdn_rec_chunk_snap_f16", 8, 20, (1u << 5) | (1u << 6) | (1u << 7));
                    _kRecRestoreF16 = _vk.LoadEmbedded("gdn_rec_restore_f16", 2, 8, 1u << 1);
                }
                catch { _kRecChunkSnapF16 = null; _kRecRestoreF16 = null; }
            }
            if (_enableVkTreeWy && HasEmbeddedShader("gdn_conv_tree_snap") && HasEmbeddedShader("gdn_tree_wy_verify") && HasEmbeddedShader("gdn_tree_wy_commit"))
            {
                try
                {
                    _kConvTreeSnap = _vk.LoadEmbedded("gdn_conv_tree_snap", 5, 12, (1u << 3) | (1u << 4));
                    _kTreeWyVerify = _vk.LoadEmbedded("gdn_tree_wy_verify", 10, 20, (1u << 6) | (1u << 7) | (1u << 8) | (1u << 9));
                    _kTreeWyCommit = _vk.LoadEmbedded("gdn_tree_wy_commit", 4, 12, 1u << 3);
                }
                catch { _kConvTreeSnap = null; _kTreeWyVerify = null; _kTreeWyCommit = null; }
            }
            LoadQwen4ExpKernels();
            if (weights.PrismHadamard != null)
            {
                _kPrismFwd = _vk.LoadEmbedded("prism_hadamard_fwd", 3, 28, 1u << 2);
                if (HasEmbeddedShader("prism_hadamard_q8") && (weights.PrismHadamard.BlockSize & 31) == 0 && weights.PrismHadamard.BlockSize <= 2048)
                {
                    try { _kPrismQ8 = _vk.LoadEmbedded("prism_hadamard_q8", 4, 28, (1u << 2) | (1u << 3)); }
                    catch { _kPrismQ8 = null; }
                }
                _gPrismDummySigns = _vk.AllocDeviceOnly(16);
                _gPrismDummySigns.Zero();
                if (weights.PrismHadamard.SignsByWidth.Count > 0)
                {
                    _prismSigns = new Dictionary<int, VulkanCompute.GBuf>(weights.PrismHadamard.SignsByWidth.Count);
                    foreach (var kv in weights.PrismHadamard.SignsByWidth)
                    {
                        fixed (float* sp = kv.Value)
                        {
                            _prismSigns[kv.Key] = UploadF32(sp, kv.Value.Length);
                        }
                    }
                }
                _useInversePrismEmb = weights.PrismHadamard.IsInverseRotated("token_embd.weight");
            }
            if (weights.HasTrellisWeights && HasEmbeddedShader("trellis_gemv"))
            {
                _kTrlPre = _vk.LoadEmbedded("trellis_pre_rht", 5, 16, 1u << 3);
                if (_ctx.SupportsSubgroupShuffle && HasEmbeddedShader("trellis_pre_rht_128"))
                    _kTrlPre128 = _vk.LoadEmbedded("trellis_pre_rht_128", 5, 16, 1u << 3);
                string gemvName = _ctx.SupportsIntegerDotProduct && HasEmbeddedShader("trellis_gemv_dp4a")
                    ? "trellis_gemv_dp4a"
                    : "trellis_gemv";
                _kTrlGemv = _vk.LoadEmbedded(gemvName, 3, 12, 1u << 2);
                string splitKName = _ctx.SupportsIntegerDotProduct && HasEmbeddedShader("trellis_gemv_splitk_dp4a")
                    ? "trellis_gemv_splitk_dp4a"
                    : "trellis_gemv_splitk";
                if (HasEmbeddedShader(splitKName))
                    _kTrlGemvSplitK = _vk.LoadEmbedded(splitKName, 3, 12, 1u << 2);
                string gemmName = _ctx.SupportsIntegerDotProduct && HasEmbeddedShader("trellis_gemm_dp4a")
                    ? "trellis_gemm_dp4a"
                    : "trellis_gemm";
                if (HasEmbeddedShader(gemmName))
                    _kTrlGemm = _vk.LoadEmbedded(gemmName, 3, 16, 1u << 2);
                if (_ctx.HasCooperativeMatrixInt8Rdna3 && _ctx.HasCooperativeMatrix && _ctx.SupportsFloat16 && _ctx.SubgroupSize == 64 && HasEmbeddedShader("trellis_gemm_cm"))
                {
                    try
                    {
                        _kTrlGemmCm = _vk.LoadEmbedded("trellis_gemm_cm", 3, 16, 1u << 2);
                    }
                    catch
                    {
                        _kTrlGemmCm = null;
                    }
                }
                _kTrlPost = _vk.LoadEmbedded("trellis_post_rht", 3, 16, 1u << 2);
                if (_ctx.SupportsSubgroupShuffle && HasEmbeddedShader("trellis_post_rht_128"))
                    _kTrlPost128 = _vk.LoadEmbedded("trellis_post_rht_128", 3, 16, 1u << 2);
                string fusedPostName = _ctx.SupportsIntegerDotProduct && HasEmbeddedShader("trellis_gemv_post128_dp4a")
                    ? "trellis_gemv_post128_dp4a"
                    : "trellis_gemv_post128";
                if (_ctx.SupportsSubgroupShuffle && HasEmbeddedShader(fusedPostName))
                    _kTrlGemvPost128 = _vk.LoadEmbedded(fusedPostName, 4, 16, 1u << 3);
                _kTrlGather = _vk.LoadEmbedded("trellis_gather_f32", 3, 4, 1u << 2);
                _gTrlDummyIdx = _vk.Alloc(16);
                _gTrlDummyIdx.Zero();
            }

            _gLogits = _vk.AllocDeviceOnly((long)_vocab * 4);
            Build();
        }
        catch
        {
            DisposeTieredMoe();
            DisposeQwen4Exp();
            _vk.Dispose();
            _ctx.Dispose();
            throw;
        }
    }

    // ------------------------------------------------------------------ plan construction

    private TrellisGpuMat UploadTrellisBinding(TrellisWeightBinding b)
    {
        int bits = GgufTypes.GetTrellisBits(b.Type);
        long codeBytes = (long)b.K * b.N * bits / 8;
        int s16Count = b.K / 16;
        long s16Bytes = Math.Max(4L, ((s16Count + 1) / 2) * 4L);
        VulkanCompute.GBuf s16Buf;
        if ((long)s16Count * sizeof(ushort) == s16Bytes)
        {
            s16Buf = _vk.AllocDeviceFrom(b.S16, s16Bytes);
        }
        else
        {
            ushort[] padded = new ushort[s16Bytes / 2];
            new ReadOnlySpan<ushort>(b.S16, s16Count).CopyTo(padded);
            fixed (ushort* ps = padded) s16Buf = _vk.AllocDeviceFrom(ps, s16Bytes);
        }
        return new TrellisGpuMat
        {
            K = b.K, N = b.N, Bits = bits,
            RowsKind = b.Descriptor[0], RowsBlock = b.Descriptor[1],
            ColsKind = b.Descriptor[3], ColsBlock = b.Descriptor[4],
            HasPin = b.Pin != null, HasPout = b.Pout != null,
            CodeWords = _vk.AllocDeviceFrom(b.CodeData, codeBytes),
            S16 = s16Buf,
            Pre = _vk.AllocDeviceFrom(b.Pre, (long)b.K * 4),
            Post = _vk.AllocDeviceFrom(b.Post, (long)b.N * 4),
            Pin = b.Pin != null ? _vk.AllocDeviceFrom(b.Pin, (long)b.K * 4) : null,
            Pout = b.Pout != null ? _vk.AllocDeviceFrom(b.Pout, (long)b.N * 4) : null,
        };
    }

    private Mat UploadMat(byte* p, GgufType type, int k, int n, string? primaryName = null, string? fusedFallbackName = null)
    {
        if (p == null) throw new InvalidOperationException("Missing weight tensor.");
        if (GgufTypes.IsTrellis(type))
        {
            if (TrellisWeightRegistry.TryGetBanded(p, out var banded) && banded != null)
            {
                var gpuBands = new TrellisGpuMat[banded.Bands.Length];
                for (int i = 0; i < banded.Bands.Length; i++)
                    gpuBands[i] = UploadTrellisBinding(banded.Bands[i]);
                var gatherBuf = _vk.AllocDeviceFrom(banded.VocabGather, (long)banded.TotalN * 4);
                return new Mat(null, type, k, banded.TotalN, Banded: new TrellisGpuBanded
                {
                    Bands = gpuBands,
                    VocabGather = gatherBuf,
                    TotalN = banded.TotalN,
                });
            }
            if (!TrellisWeightRegistry.TryGet(p, out var binding) || binding == null)
                throw new InvalidOperationException($"NariQ trellis weight ({type}) not found in TrellisWeightRegistry.");
            return new Mat(null, type, k, n, Trellis: UploadTrellisBinding(binding));
        }

        QIdx(type);
        long bytes = (long)n * GgufTypes.GetRowBytes(type, k);
        bool usePrism = _w.PrismHadamard != null &&
            ((primaryName != null && _w.PrismHadamard.IsForwardRotated(primaryName)) ||
             (fusedFallbackName != null && _w.PrismHadamard.IsForwardRotated(fusedFallbackName)));
        bool gdnVPerm = usePrism && _w.PrismHadamard!.GdnVGrouped &&
            primaryName != null && primaryName.Contains(".ssm_out.", StringComparison.Ordinal);
        return new Mat(_vk.AllocDeviceFrom(p, bytes), type, k, n, PrismHadamard: usePrism, PrismGdnVPerm: gdnVPerm);
    }

    private VulkanCompute.GBuf UploadF32(void* p, long count)
    {
        if (p == null) throw new InvalidOperationException("Missing F32 tensor.");
        return _vk.AllocDeviceFrom(p, count * 4);
    }

    /// <summary>
    /// Uploads a small [n rows x k cols] matrix as F32. Quantised sources (some files store the tiny ssm_alpha / ssm_beta
    /// projections as Q8_0 or Q4_K) are dequantised row by row on the host.
    /// </summary>
    private VulkanCompute.GBuf UploadSmallMatrixAsF32(byte* p, GgufType type, int k, int n)
    {
        if (p == null) throw new InvalidOperationException("Missing tensor.");
        if (type == GgufType.F32) return UploadF32(p, (long)n * k);
        var rows = new float[(long)n * k];
        fixed (float* dst = rows)
        {
            for (int r = 0; r < n; r++)
                Glacier.Inference.Quant.QuantKernels.ExtractEmbedding(type, p, r, dst + (long)r * k, k);
        }
        fixed (float* src = rows) return _vk.AllocDeviceFrom(src, rows.Length * 4L);
    }

    private void AddTrellisMvOps(List<Op> list, TrellisGpuMat tm, VulkanCompute.GBuf x, VulkanCompute.GBuf y, int outOffset = 0)
    {
        bool usePre128 = tm.ColsKind == 1 && tm.ColsBlock == 128 && _kTrlPre128 != null;
        var kPre = usePre128 ? _kTrlPre128! : _kTrlPre!;
        int kt = tm.K >> 4;
        bool useSplitK = tm.N <= 6144 && kt >= 64 && _kTrlGemvSplitK != null;
        bool useFusedPost128 = _kTrlGemvPost128 != null && tm.RowsKind == 1 && tm.RowsBlock == 128 && (tm.N & 127) == 0 && !useSplitK;
        var kGemv = useSplitK ? _kTrlGemvSplitK! : _kTrlGemv!;
        bool usePost128 = tm.RowsKind == 1 && tm.RowsBlock == 128 && _kTrlPost128 != null;
        var kPost = usePost128 ? _kTrlPost128! : _kTrlPost!;
        var xRot = _gTrlXRot!;
        var yRot = _gTrlYRot!;
        var yTarget = tm.HasPout ? _gTrlYScaled! : y;

        uint preGrid = tm.ColsKind == 1 ? (uint)(tm.K / tm.ColsBlock) : (uint)((tm.K + 255) / 256);
        uint gemvGrid = useSplitK ? (uint)((tm.N + 15) / 16) : (uint)((tm.N + 63) / 64);
        uint postGrid = tm.RowsKind == 1 ? (uint)(tm.N / tm.RowsBlock) : (uint)((tm.N + 255) / 256);

        list.Add(new Op
        {
            Name = usePre128 ? $"trl_pre128 K{tm.K}" : $"trl_pre K{tm.K}",
            K = kPre,
            Set = _vk.MakeSet(kPre, x, tm.Pre, tm.Pin ?? _gTrlDummyIdx!, xRot, tm.S16),
            Push = new uint[] { (uint)tm.K, (uint)tm.ColsKind, (uint)tm.ColsBlock, tm.HasPin ? 1u : 0u },
            Gx = preGrid
        });
        if (useFusedPost128)
        {
            list.Add(new Op
            {
                Name = $"trl_gemv_post128 b{tm.Bits} K{tm.K} N{tm.N}",
                K = _kTrlGemvPost128!,
                Set = _vk.MakeSet(_kTrlGemvPost128!, tm.CodeWords, xRot, tm.Post, yTarget),
                Push = new uint[] { (uint)tm.K, (uint)tm.N, (uint)tm.Bits, (uint)(tm.HasPout ? 0 : outOffset) },
                Gx = (uint)(tm.N / 128)
            });
        }
        else
        {
            list.Add(new Op
            {
                Name = useSplitK ? $"trl_gemv_sk b{tm.Bits} K{tm.K} N{tm.N}" : $"trl_gemv b{tm.Bits} K{tm.K} N{tm.N}",
                K = kGemv,
                Set = _vk.MakeSet(kGemv, tm.CodeWords, xRot, yRot),
                Push = new uint[] { (uint)tm.K, (uint)tm.N, (uint)tm.Bits },
                Gx = gemvGrid
            });
            list.Add(new Op
            {
                Name = usePost128 ? $"trl_post128 N{tm.N}" : $"trl_post N{tm.N}", K = kPost, Set = _vk.MakeSet(kPost, yRot, tm.Post, yTarget),
                Push = new uint[] { (uint)tm.N, (uint)tm.RowsKind, (uint)tm.RowsBlock, (uint)(tm.HasPout ? 0 : outOffset) }, Gx = postGrid
            });
        }
        if (tm.HasPout)
        {
            var kGather = _kTrlGather!;
            list.Add(new Op
            {
                Name = $"trl_pout N{tm.N}", K = kGather, Set = _vk.MakeSet(kGather, yTarget, tm.Pout!, y),
                Push = new uint[] { (uint)tm.N }, Gx = (uint)((tm.N + 255) / 256)
            });
        }
    }

    private static int Q8GemvKAlignMask(GgufType t) =>
        t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K ? 255 :
        t == GgufType.GgmlQ2_0 ? 63 : 31;
    private static int Q8WmmaKAlignMask(GgufType t) => t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K ? 255 : 63;

    private bool CanUseQ8Mv(Mat? m)
    {
        if (m == null || m.Trellis != null || m.Banded != null || _kQuantQ8_1 == null || !_enableVkQ8Gemv)
            return false;
        if (m.PrismHadamard ? (_gPrismQ8Q == null || _gPrismQ8D == null) : (_gQ8Q == null || _gQ8D == null))
            return false;
        int qi = QIdx(m.Type);
        return (uint)qi < (uint)_kMvQ8.Length && (_kMvQ8R2[qi] != null || _kMvQ8[qi] != null) && (m.K & Q8GemvKAlignMask(m.Type)) == 0;
    }

    private bool NeedsNonPrismQ8Mv(Mat? m) => m != null && !m.PrismHadamard && CanUseQ8Mv(m);

    private bool CanUseQ8GuSwigluQ8(Mat? g, Mat? u)
    {
        if (g == null || u == null || g.PrismHadamard || u.PrismHadamard || g.Trellis != null || u.Trellis != null ||
            g.Banded != null || u.Banded != null || g.Type != u.Type || g.K != u.K || g.N != u.N)
            return false;
        if (!_enableVkQ8Gemv || !_enableVkQmvR2 || _kQuantQ8_1 == null || _gQ8Q == null || _gQ8D == null || _gActQ8Q == null || _gActQ8D == null)
            return false;
        int qi = QIdx(g.Type);
        return (uint)qi < (uint)_kMvQ8GuSwigluQ8.Length && _kMvQ8GuSwigluQ8[qi] != null &&
               (g.K & Q8GemvKAlignMask(g.Type)) == 0 && (g.N & 31) == 0;
    }

    private bool CanUseQ8B5(Mat? m)
    {
        if (m == null || m.Trellis != null || m.Banded != null || _kQuantQ8_1 == null || !_enableVkQ8Gemv)
            return false;
        if (m.PrismHadamard ? (_bPrismQ8Q == null || _bPrismQ8D == null) : (_bQ8Q == null || _bQ8D == null))
            return false;
        int qi = QIdx(m.Type);
        return (uint)qi < (uint)_kMmB5Q8.Length && _kMmB5Q8[qi] != null && (m.K & Q8GemvKAlignMask(m.Type)) == 0;
    }

    private bool CanUseQ8Wmma(Mat? m)
    {
        if (m == null || m.PrismHadamard || m.Trellis != null || m.Banded != null || _kQuantQ8_1 == null || !_enableVkQ8Gemm)
            return false;
        int qi = QIdx(m.Type);
        return (uint)qi < (uint)_kMmCmQ8_128.Length && _kMmCmQ8_128[qi] != null && (m.K & Q8WmmaKAlignMask(m.Type)) == 0;
    }

    private bool CanUseQ8Dp4a(Mat? m)
    {
        if (m == null || m.Trellis != null || m.Banded != null || _kQuantQ8_1 == null || !_enableVkQ8Gemm || !_enableVkDp4aGemm)
            return false;
        int qi = QIdx(m.Type);
        return (uint)qi < (uint)_kMmDp4a_64.Length &&
               (_kMmDp4a_64[qi] != null || _kMmDp4a_64x128[qi] != null) &&
               (m.K & Q8WmmaKAlignMask(m.Type)) == 0;
    }

    private bool CanUseMoeQ8Wmma(GgufType t, int k)
    {
        if (_kQuantQ8_1 == null || !_enableVkQ8Gemm)
            return false;
        int qi = QIdx(t);
        return (uint)qi < (uint)_kQmmMoeWmmaQ8.Length && _kQmmMoeWmmaQ8[qi] != null && (k & Q8WmmaKAlignMask(t)) == 0;
    }

    private bool CanUseMoeQ8Dp4a(GgufType t, int k)
    {
        if (_kQuantQ8_1 == null || !_enableVkQ8Gemm || !_enableVkDp4aGemm)
            return false;
        int qi = QIdx(t);
        return (uint)qi < (uint)_kQmmMoeDp4a.Length && _kQmmMoeDp4a[qi] != null && (k & Q8WmmaKAlignMask(t)) == 0;
    }

    private bool ShouldUseMoeQ8Dp4a(GgufType t, int k, uint pCount) =>
        pCount >= 64u && !CanUseMoeQ8Wmma(t, k) && CanUseMoeQ8Dp4a(t, k);

    private bool CanUseMoeQ8Dp4aGuSwiglu(GgufType gateT, GgufType upT, long gateSlice, long upSlice, int k, uint pCount, uint maxGroups) =>
        gateT == upT && gateSlice == upSlice &&
        ShouldUseMoeQ8Dp4a(gateT, k, pCount) &&
        _kQmmMoeDp4aGuSwiglu[QIdx(gateT)] != null;

    private bool CanUseMoeQ8Dp4aGuSwigluQ8(GgufType gateT, GgufType upT, long gateSlice, long upSlice, int k, int n, uint pCount, uint maxGroups) =>
        _enableVkDp4aGuSwigluQ8 && gateT == upT && gateSlice == upSlice &&
        ShouldUseMoeQ8Dp4a(gateT, k, pCount) &&
        _kQmmMoeDp4aGuSwigluQ8[QIdx(gateT)] != null && (n & 31) == 0;

    private bool CanUseMoeQ8Dp4aGuSwiglu32(GgufType gateT, GgufType upT, long gateSlice, long upSlice, int k, uint pCount, uint maxGroups) =>
        _enableVkMoeGu32 && gateT == upT && gateSlice == upSlice && pCount > 20u * Math.Max(1u, maxGroups) &&
        ShouldUseMoeQ8Dp4a(gateT, k, pCount) &&
        _kQmmMoeDp4aGuSwiglu32[QIdx(gateT)] != null;

    private bool CanUseMoeQ8Sparse(GgufType t, int k)
    {
        if (_kQuantQ8_1 == null || !_enableVkQ8Gemv)
            return false;
        int qi = QIdx(t);
        return (uint)qi < (uint)_kQmmMoeSparseQ8.Length && _kQmmMoeSparseQ8[qi] != null && (k & Q8GemvKAlignMask(t)) == 0;
    }

    private bool ShouldUseMoeQ8Sparse(GgufType t, int k, uint pCount) =>
        pCount >= 8u && (pCount <= 64u || !CanUseMoeQ8Wmma(t, k)) && !ShouldUseMoeQ8Dp4a(t, k, pCount) && CanUseMoeQ8Sparse(t, k);

    private bool CanUseMoeQ8(GgufType t, int k, uint pCount) =>
        ShouldUseMoeQ8Sparse(t, k, pCount) || ShouldUseMoeQ8Dp4a(t, k, pCount) || (pCount >= 32u && CanUseMoeQ8Wmma(t, k));

    private bool NeedsQ8Batch(Mat? m, int b) =>
        m != null && !m.PrismHadamard &&
        ((b >= 16 && (CanUseQ8Wmma(m) || CanUseQ8Dp4a(m))) || (b >= 2 && b <= 5 && CanUseQ8B5(m)));

    private bool CanUsePrismQ8Single(Mat? m) =>
        m != null && m.PrismHadamard && m.Trellis == null && m.Banded == null &&
        _kPrismQ8 != null && _gPrismQ8Q != null && _gPrismQ8D != null && CanUseQ8Mv(m) &&
        _w.PrismHadamard is { BlockSize: <= 2048 } cfg && (cfg.BlockSize & 31) == 0;

    private bool ShouldUsePrismQ8Batch(Mat? m, int b) =>
        m != null && m.PrismHadamard && m.Trellis == null && m.Banded == null &&
        _kPrismQ8 != null && _bPrismQ8Q != null && _bPrismQ8D != null &&
        _w.PrismHadamard is { BlockSize: <= 2048 } cfg && (cfg.BlockSize & 31) == 0 &&
        ((b >= 16 && (CanUseQ8Wmma(m) || CanUseQ8Dp4a(m))) || (b >= 2 && b <= 5 && CanUseQ8B5(m)));

    private bool CanReusePrismSingle(Mat? prev, Mat? next) =>
        prev != null && next != null && prev.PrismHadamard && next.PrismHadamard &&
        prev.K == next.K && prev.PrismGdnVPerm == next.PrismGdnVPerm &&
        CanUsePrismQ8Single(prev) == CanUsePrismQ8Single(next) &&
        (!CanUseQ8Mv(next) || CanUseQ8Mv(prev));

    private bool CanReusePrismBatch(Mat? prev, Mat? next, int b) =>
        prev != null && next != null && prev.PrismHadamard && next.PrismHadamard &&
        prev.K == next.K && prev.PrismGdnVPerm == next.PrismGdnVPerm &&
        ShouldUsePrismQ8Batch(prev, b) == ShouldUsePrismQ8Batch(next, b) &&
        (!(b >= 16 && (CanUseQ8Wmma(next) || CanUseQ8Dp4a(next))) || CanUseQ8Wmma(prev) || CanUseQ8Dp4a(prev)) &&
        (!(b >= 2 && b <= 5 && CanUseQ8B5(next)) || CanUseQ8B5(prev));

    private void AddQuantQ8(List<Op> list, VulkanCompute.GBuf x, int k)
    {
        if (_kQuantQ8_1 == null || _gQ8Q == null || _gQ8D == null || (k & 31) != 0)
            return;
        list.Add(new Op
        {
            Name = $"quant_q8_1 K{k}",
            K = _kQuantQ8_1,
            Set = _vk.MakeSet(_kQuantQ8_1, x, _gQ8Q, _gQ8D),
            Push = new uint[] { (uint)k, 1u },
            Gx = (uint)(((k >> 5) + 31) / 32)
        });
    }

    private void DispatchQuantQ8(IntPtr set, int k, int b)
    {
        if (set == IntPtr.Zero || _kQuantQ8_1 == null || (k & 31) != 0)
            return;
        _vk.Dispatch(_kQuantQ8_1, set, new uint[] { (uint)k, (uint)b }, (uint)(((b * (k >> 5)) + 31) / 32));
    }

    private (VulkanCompute.GBuf SignsBuf, uint[] Push, uint Gx) GetPrismParams(Mat m, int rows)
    {
        var cfg = _w.PrismHadamard!;
        int blockSize = cfg.BlockSize;
        int kCols = m.K;
        VulkanCompute.GBuf? signsBuf = null;
        _prismSigns?.TryGetValue(kCols, out signsBuf);
        uint hasSigns = signsBuf != null ? 1u : 0u;
        VulkanCompute.GBuf boundSigns = signsBuf ?? _gPrismDummySigns!;
        int permHd = 0, permNk = 0, permRep = 0;
        if (m.PrismGdnVPerm)
        {
            permNk = _w.SsmGroupCount;
            permRep = _w.SsmTimeStepRank / permNk;
            permHd = kCols / _w.SsmTimeStepRank;
        }
        uint gx = (uint)(kCols / blockSize);
        uint[] push = { (uint)kCols, (uint)blockSize, hasSigns, (uint)permHd, (uint)permNk, (uint)permRep, (uint)rows };
        return (boundSigns, push, gx);
    }

    private void AddMv(List<Op> list, Mat m, VulkanCompute.GBuf x, VulkanCompute.GBuf y, bool useQ8 = false, bool reusePrism = false, VulkanCompute.GBuf? q8Q = null, VulkanCompute.GBuf? q8D = null)
    {
        if (m.Banded != null)
        {
            int offset = 0;
            for (int b = 0; b < m.Banded.Bands.Length; b++)
            {
                var band = m.Banded.Bands[b];
                AddTrellisMvOps(list, band, x, _gTrlBandRaw!, outOffset: offset);
                offset += band.N;
            }
            var kGather = _kTrlGather!;
            list.Add(new Op
            {
                Name = $"trl_vocab_gather N{m.Banded.TotalN}", K = kGather,
                Set = _vk.MakeSet(kGather, _gTrlBandRaw!, m.Banded.VocabGather, y),
                Push = new uint[] { (uint)m.Banded.TotalN }, Gx = (uint)((m.Banded.TotalN + 255) / 256)
            });
            return;
        }
        if (m.Trellis != null)
        {
            AddTrellisMvOps(list, m.Trellis, x, y);
            return;
        }
        if (m.PrismHadamard)
        {
            if (CanUsePrismQ8Single(m))
            {
                if (!reusePrism)
                {
                    var (signsBuf, push, gx) = GetPrismParams(m, 1);
                    list.Add(new Op
                    {
                        Name = $"prism_q8_fused K{m.K}",
                        K = _kPrismQ8!,
                        Set = _vk.MakeSet(_kPrismQ8!, x, signsBuf, _gPrismQ8Q!, _gPrismQ8D!),
                        Push = push,
                        Gx = gx,
                        Gy = 1u
                    });
                }
                int qiPrism = QIdx(m.Type);
                var (kQ8, rowDiv) = SelectAdaptiveQ8MvKernel(qiPrism, m.N);
                int groups = (m.N + rowDiv - 1) / rowDiv;
                list.Add(new Op
                {
                    Name = $"mv_prism_q8_{m.Type} K{m.K} N{m.N}",
                    K = kQ8,
                    Set = _vk.MakeSet(kQ8, RequireBuf(m, nameof(m)), _gPrismQ8Q!, _gPrismQ8D!, y),
                    Push = new uint[] { (uint)m.K, (uint)m.N },
                    Gx = (uint)Math.Min(groups, 32768),
                    Gy = (uint)((groups + 32767) / 32768)
                });
                return;
            }
            if (!reusePrism)
            {
                var (signsBuf, push, gx) = GetPrismParams(m, 1);
                list.Add(new Op
                {
                    Name = $"prism_fwd K{m.K}",
                    K = _kPrismFwd!,
                    Set = _vk.MakeSet(_kPrismFwd!, x, signsBuf, _gPrismRot!),
                    Push = push,
                    Gx = gx,
                    Gy = 1u
                });
            }
            if (CanUseQ8Mv(m))
            {
                if (!reusePrism)
                {
                    list.Add(new Op
                    {
                        Name = $"prism_q8_1 K{m.K}",
                        K = _kQuantQ8_1!,
                        Set = _vk.MakeSet(_kQuantQ8_1!, _gPrismRot!, _gPrismQ8Q!, _gPrismQ8D!),
                        Push = new uint[] { (uint)m.K, 1u },
                        Gx = (uint)(((m.K >> 5) + 31) / 32)
                    });
                }
                int qiPrism2 = QIdx(m.Type);
                var (kQ8, rowDiv) = SelectAdaptiveQ8MvKernel(qiPrism2, m.N);
                int groups = (m.N + rowDiv - 1) / rowDiv;
                list.Add(new Op
                {
                    Name = $"mv_prism_q8_{m.Type} K{m.K} N{m.N}",
                    K = kQ8,
                    Set = _vk.MakeSet(kQ8, RequireBuf(m, nameof(m)), _gPrismQ8Q!, _gPrismQ8D!, y),
                    Push = new uint[] { (uint)m.K, (uint)m.N },
                    Gx = (uint)Math.Min(groups, 32768),
                    Gy = (uint)((groups + 32767) / 32768)
                });
                return;
            }
            list.Add(Mv(m, _gPrismRot!, y, useQ8: false));
            return;
        }
        list.Add(Mv(m, x, y, useQ8, q8Q, q8D));
    }

    private static VulkanCompute.GBuf RequireBuf([NotNull] Mat? mat, string name)
    {
        if (mat == null)
            throw new InvalidOperationException($"Missing required layer matrix '{name}'.");
        return mat.Buf ?? throw new NotSupportedException($"Vulkan matrix '{name}' ({mat.Type}) does not have a linear GPU buffer.");
    }

    private (VulkanCompute.Kernel Kern, int RowsPerWg) SelectAdaptiveQ8MvKernel(int qi, int n)
    {
        if (_kMvQ8R2[qi] is { } kernR2)
        {
            int r = VulkanRunnerBase.SelectAdaptiveRows(n, 8, _vkMvWgTarget, _enableVkMvAdapt);
            return r switch
            {
                1 when _kMvQ8R1[qi] != null => (_kMvQ8R1[qi]!, 1),
                <= 2 when _kMvQ8R2_Y1[qi] != null => (_kMvQ8R2_Y1[qi]!, 2),
                <= 4 when _kMvQ8R2_Y2[qi] != null => (_kMvQ8R2_Y2[qi]!, 4),
                _ => (kernR2, 8)
            };
        }
        int rq8 = VulkanRunnerBase.SelectAdaptiveRows(n, 4, _vkMvWgTarget, _enableVkMvAdapt);
        return rq8 switch
        {
            1 when _kMvQ8Y1[qi] != null => (_kMvQ8Y1[qi]!, 1),
            <= 2 when _kMvQ8Y2[qi] != null => (_kMvQ8Y2[qi]!, 2),
            _ => (_kMvQ8[qi]!, 4)
        };
    }

    private Op Mv(Mat m, VulkanCompute.GBuf x, VulkanCompute.GBuf y, bool useQ8 = false, VulkanCompute.GBuf? q8Q = null, VulkanCompute.GBuf? q8D = null)
    {
        if (useQ8 && CanUseQ8Mv(m))
        {
            int qi = QIdx(m.Type);
            var (kQ8, rowDiv) = SelectAdaptiveQ8MvKernel(qi, m.N);
            int groups = (m.N + rowDiv - 1) / rowDiv;
            return new Op
            {
                Name = $"mv_q8_{m.Type} K{m.K} N{m.N}", K = kQ8,
                Set = _vk.MakeSet(kQ8, RequireBuf(m, nameof(m)), q8Q ?? _gQ8Q!, q8D ?? _gQ8D!, y),
                Push = new uint[] { (uint)m.K, (uint)m.N },
                Gx = (uint)Math.Min(groups, 32768), Gy = (uint)((groups + 32767) / 32768)
            };
        }
        int qiF32 = QIdx(m.Type);
        int rF32 = VulkanRunnerBase.SelectAdaptiveRows(m.N, 4, _vkMvWgTarget, _enableVkMvAdapt);
        var (k, effR) = rF32 switch
        {
            1 when _kMvR1[qiF32] != null => (_kMvR1[qiF32]!, 1),
            <= 2 when _kMvR2[qiF32] != null => (_kMvR2[qiF32]!, 2),
            _ => (_kMv[qiF32], 4)
        };
        int fGroups = (m.N + effR - 1) / effR;
        return new Op
        {
            Name = $"mv_{m.Type} K{m.K} N{m.N}", K = k, Set = _vk.MakeSet(k, RequireBuf(m, nameof(m)), x, y),
            Push = new uint[] { (uint)m.K, (uint)m.N },
            Gx = (uint)Math.Min(fGroups, 32768), Gy = (uint)((fGroups + 32767) / 32768)
        };
    }

    private Op MvF32(VulkanCompute.GBuf w, int k, int n, VulkanCompute.GBuf x, VulkanCompute.GBuf y) => new()
    {
        Name = "mv_F32", K = _kF32, Set = _vk.MakeSet(_kF32, w, x, y), Push = new uint[] { (uint)k, (uint)n }, Gx = (uint)((n + 3) / 4)
    };

    private bool CanUseMoeQ8Single(GgufType t, int k) =>
        _enableVkQ8Gemv && _kQuantQ8_1 != null && _gQ8Q != null && _gQ8D != null &&
        (_kMoeQ8R2[QIdx(t)] != null || _kMoeQ8[QIdx(t)] != null) && (k & Q8GemvKAlignMask(t)) == 0;

    private bool CanUseMoeQ8GuSwigluQ8Single(GgufType gateT, GgufType upT, int k, int n) =>
        _enableVkMoeB1Fused && gateT == upT && _enableVkQ8Gemv && _enableVkQmvR2 && _kQuantQ8_1 != null &&
        _gQ8Q != null && _gQ8D != null && _gMoeQ8Q != null && _gMoeQ8D != null &&
        (_kMoeQ8GateUpSwigluQ8[QIdx(gateT)] != null || _kMoeQ8GuSwigluQ8[QIdx(gateT)] != null) &&
        (k & Q8GemvKAlignMask(gateT)) == 0 && (n & 31) == 0;

    private bool CanUseMoeQ8GateUpSwigluSingle(GgufType gateT, GgufType upT, int k) =>
        gateT == upT && _enableVkQ8Gemv && _kQuantQ8_1 != null && _gQ8Q != null && _gQ8D != null &&
        _kMoeQ8GateUpSwiglu[QIdx(gateT)] != null && (k & Q8GemvKAlignMask(gateT)) == 0;

    private Op MvMoe(Mat expsAsOne, int k, int n, long sliceBytes, int xStride, VulkanCompute.GBuf x, VulkanCompute.GBuf y, VulkanCompute.GBuf idx, int topK, bool useQ8 = false, VulkanCompute.GBuf? q8Q = null, VulkanCompute.GBuf? q8D = null)
    {
        int qi = QIdx(expsAsOne.Type);
        var buf = RequireBuf(expsAsOne, nameof(expsAsOne));
        if (useQ8 && CanUseMoeQ8Single(expsAsOne.Type, k))
        {
            if (_kMoeQ8R2[qi] is { } kernMoeR2)
            {
                int r = VulkanRunnerBase.SelectAdaptiveRows(n, 8, _vkMvWgTarget, _enableVkMvAdapt);
                var (effK, effR) = r switch
                {
                    1 when _kMoeQ8R1[qi] != null => (_kMoeQ8R1[qi]!, 1),
                    <= 2 when _kMoeQ8R2_Y1[qi] != null => (_kMoeQ8R2_Y1[qi]!, 2),
                    <= 4 when _kMoeQ8R2_Y2[qi] != null => (_kMoeQ8R2_Y2[qi]!, 4),
                    _ => (kernMoeR2, 8)
                };
                return new Op
                {
                    Name = $"moe_mv_q8_{expsAsOne.Type} K{k} N{n}", K = effK, Set = _vk.MakeSet(effK, buf, q8Q ?? _gQ8Q!, q8D ?? _gQ8D!, y, idx),
                    Push = new uint[] { (uint)k, (uint)n, (uint)sliceBytes, (uint)xStride },
                    Gx = (uint)((n + effR - 1) / effR), Gy = (uint)topK
                };
            }
            int rq8 = VulkanRunnerBase.SelectAdaptiveRows(n, 4, _vkMvWgTarget, _enableVkMvAdapt);
            var (kernQ8, effRq8) = rq8 switch
            {
                1 when _kMoeQ8Y1[qi] != null => (_kMoeQ8Y1[qi]!, 1),
                <= 2 when _kMoeQ8Y2[qi] != null => (_kMoeQ8Y2[qi]!, 2),
                _ => (_kMoeQ8[qi]!, 4)
            };
            return new Op
            {
                Name = $"moe_mv_q8_{expsAsOne.Type} K{k} N{n}", K = kernQ8, Set = _vk.MakeSet(kernQ8, buf, q8Q ?? _gQ8Q!, q8D ?? _gQ8D!, y, idx),
                Push = new uint[] { (uint)k, (uint)n, (uint)sliceBytes, (uint)xStride },
                Gx = (uint)((n + effRq8 - 1) / effRq8), Gy = (uint)topK
            };
        }
        int rF32 = VulkanRunnerBase.SelectAdaptiveRows(n, 4, _vkMvWgTarget, _enableVkMvAdapt);
        var (kern, effRF32) = rF32 switch
        {
            1 when _kMoeR1[qi] != null => (_kMoeR1[qi]!, 1),
            <= 2 when _kMoeR2[qi] != null => (_kMoeR2[qi]!, 2),
            _ => (_kMoe[qi], 4)
        };
        return new Op
        {
            Name = $"moe_mv_{expsAsOne.Type} K{k} N{n}", K = kern, Set = _vk.MakeSet(kern, buf, x, y, idx),
            Push = new uint[] { (uint)k, (uint)n, (uint)sliceBytes, (uint)xStride },
            Gx = (uint)((n + effRF32 - 1) / effRF32), Gy = (uint)topK
        };
    }

    private Op Rms(VulkanCompute.GBuf x, VulkanCompute.GBuf w, VulkanCompute.GBuf y, int size, int rows) => new()
    {
        Name = "rmsnorm", K = _kRms, Set = _vk.MakeSet(_kRms, x, w, y),
        Push = new uint[] { (uint)size, (uint)rows, VulkanCompute.F(_w.RmsNormEps) }, Gx = (uint)rows
    };

    private Op Swiglu(VulkanCompute.GBuf gate, VulkanCompute.GBuf up, VulkanCompute.GBuf o, int n) => new()
    {
        Name = "swiglu", K = _kSwi, Set = _vk.MakeSet(_kSwi, gate, up, o), Push = new uint[] { (uint)n }, Gx = (uint)((n + 255) / 256)
    };

    private Op Add(VulkanCompute.GBuf a, VulkanCompute.GBuf b, int n) => new()
    {
        Name = "add", K = _kAdd, Set = _vk.MakeSet(_kAdd, a, b, b), Push = new uint[] { (uint)n }, Gx = (uint)((n + 255) / 256)
    };

    public void ResetKvCache()
    {
        _mtpFusedGreedyReady = false;
        _logitsBufferStale = false;
        _pendingTreeWyCommitSteps = 0;
        _lastVerifyUsedTreeWy = false;
        // KV positions are overwritten as new tokens are processed and attention only reads [0, pos],
        // so only the recurrent / convolution states need clearing. Batch all clears into one submit.
        if (_states.Count > 0)
        {
            _vk.Begin();
            foreach (var (conv, rec) in _states)
            {
                conv.Zero();
                rec.Zero();
            }
            _vk.SubmitAndWait();
        }
        Array.Clear(_lastHidden);
        _lastHiddenDirty = false;
        if (_historyValid != null) Array.Clear(_historyValid);
        ResetGpuMtpState();
        ResetQwen4ExpState();
    }

    /// <summary>
    /// Estimates GPU time per token by kernel category, as a text table. Every op of the plan is replayed <paramref name="reps"/> times
    /// back-to-back in one command buffer and the results are grouped by kernel name. Replays reuse the same pages, so
    /// bandwidth-bound kernels look faster than they do in a real token (cold weights); use the table to see relative
    /// cost, not absolute speed. Call <see cref="Forward"/> at least once first (the MoE ops need valid expert indices).
    /// Recurrent state is reset afterwards.
    /// </summary>
    public string ProfileReport(int reps = 20)
    {
        var totals = new Dictionary<string, (int Count, double Ms)>();
        int pos = Math.Min(16, _maxSeq - 1);
        foreach (var list in new[] { _embedOps, _layerOps, _finalOps })
        {
            foreach (var op in list)
            {
                if (op.TieredMoeLayer >= 0)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    ExecuteTieredCpuMoe(op.TieredMoeLayer);
                    sw.Stop();
                    totals.TryGetValue(op.Name, out var ct);
                    totals[op.Name] = (ct.Count + 1, ct.Ms + sw.Elapsed.TotalMilliseconds);
                    continue;
                }
                if (op.PleLayer >= 0 || op.QsaLayer >= 0)
                {
                    continue;
                }
                switch (op.Patch)
                {
                    case Patch.Pos: op.Push[0] = (uint)pos; break;
                    case Patch.KvLen: op.Push[0] = (uint)(pos + 1); break;
                    case Patch.Token: op.Push[1] = 1; break;
                }
                _vk.Begin();
                for (int r = 0; r < reps; r++) _vk.Dispatch(op.K, op.Set, op.Push, op.Gx, op.Gy);
                double ms = _vk.SubmitAndWait() / reps;
                totals.TryGetValue(op.Name, out var t);
                totals[op.Name] = (t.Count + 1, t.Ms + ms);
            }
        }
        ResetKvCache();

        var sb = new System.Text.StringBuilder();
        double grand = 0;
        foreach (var kv in totals) grand += kv.Value.Ms;
        sb.AppendLine($"{"kernel",-18}{"calls",7}{"avg us",10}{"total ms",11}{"share",8}");
        foreach (var kv in System.Linq.Enumerable.OrderByDescending(totals, k => k.Value.Ms))
            sb.AppendLine($"{kv.Key,-18}{kv.Value.Count,7}{kv.Value.Ms / kv.Value.Count * 1000,10:F1}{kv.Value.Ms,11:F2}{kv.Value.Ms / grand * 100,7:F1}%");
        sb.AppendLine($"{"TOTAL",-18}{"",7}{"",10}{grand,11:F2}   (estimated ms/token => {1000.0 / grand:F1} tok/s)");
        return sb.ToString();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _deviceSampler?.Dispose();
        DisposeTieredMoe();
        DisposeGpuMtp();
        DisposeQwen4Exp();
        DisposeGpuPrefixSlots();
        _vk.Dispose();
        _ctx.Dispose();
    }
}
