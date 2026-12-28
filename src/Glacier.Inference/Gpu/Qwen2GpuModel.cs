namespace Glacier.Inference.Gpu;

using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;

/// <summary>
/// High-performance bare-metal GPU transformer runtime for Qwen2 / Qwen2.5 models.
/// Executes directly on NVIDIA hardware via nvcuda.dll with zero external C++ DLL dependencies.
/// </summary>
public sealed unsafe partial class Qwen2GpuModel : IDisposable
{
    private readonly GpuContext _gpu;
    private readonly ModelWeights _weights;
    private readonly int _dim;
    private readonly int _ffnDim;
    private readonly int _scratchFfnDim;
    private readonly int _headDim;
    private readonly int _nHeads;
    private readonly int _nHeadsKv;
    private readonly int _groupSize;
    private readonly float _attnScale;
    private readonly bool _isNeoxRope;
    private readonly bool _isGptOss;
    private readonly float _yarnMscale;
    private IntPtr _dYarnInvFreq;
    private readonly bool _useEmbeddingScale;
    private readonly bool _useResidualScale;
    private readonly bool _useLogitScale;
    private readonly bool _useQ8Gemv;
    private readonly bool _useMmaQ8;
    private readonly bool _useMmaQ8K;
    private readonly bool _useFusedQkvQ8;
    private readonly bool _useFusedQkvQ8_0;
    private readonly bool _useDequantF16Mma;
    private readonly bool _useF16MmaFast;
    private readonly bool _useFlashAttnPrefill;
    private readonly bool _useFlashAttnMma;
    private readonly bool _useGemv2r;
    private readonly int _maxSeqLen;

    private IntPtr _module;
    private IntPtr _fnQuantQ8_1;
    private IntPtr _fnQuantQ8_1Batch;
    private IntPtr _fnRmsNormQ8_1;
    private IntPtr _fnGemvQ4KQ8;
    private IntPtr _fnGemvQ4KQ8_2r;
    private IntPtr _fnGemvQkvQ4KQ8;
    private IntPtr _fnGemvQkvQ4KQ6KQ8;
    private IntPtr _fnGemvQ4KQ8Swiglu;
    private IntPtr _fnGemvQ4KQ8WeightedAdd;
    private IntPtr _fnGemvQ4KQ8MoeSwiglu;
    private IntPtr _fnGemvQ4KQ8MoeDownReduce;
    private IntPtr _fnGemvQ5KQ8;
    private IntPtr _fnGemvQ6KQ8;
    private IntPtr _fnGemvQ6KQ8_2r;
    private IntPtr _fnGemvQ8_0Q8;
    private IntPtr _fnGemvQ8_0Q8_2r;
    private IntPtr _fnGemvQkvQ8_0Q8;
    private IntPtr _fnGemvQ8_0Q8MoeSwiglu;
    private IntPtr _fnGemvQ8_0Q8MoeDownReduce;
    private IntPtr _fnGemvQ4K;
    private IntPtr _fnGemvQ5K;
    private IntPtr _fnGemvQ3K;
    private IntPtr _fnGemvQ6K;
    private IntPtr _fnGemvQ8_0;
    private IntPtr _fnGemvQ2_K;
    private IntPtr _fnGemvQ4_0;
    private IntPtr _fnGemvQ5_0;
    private IntPtr _fnGemvIQ2_XXS;
    private IntPtr _fnGemvIQ2_XS;
    private IntPtr _fnGemvIQ2_S;
    private IntPtr _fnGemvIQ3_XXS;
    private IntPtr _fnGemvIQ3_S;
    private IntPtr _fnGemvIQ4_NL;
    private IntPtr _fnGemvIQ4_XS;
    private IntPtr _fnGemvMXFP4;
    private IntPtr _fnGemvMXFP4Q8;
    private IntPtr _fnGemvMXFP4Q8MoeGateUpSwigluOai;
    private IntPtr _fnGemvMXFP4Q8MoeDownReduce;
    private IntPtr _fnGemvMXFP4SwigluOai;
    private IntPtr _fnGemvMXFP4WeightedAdd;
    private IntPtr _fnGemvMXFP4MoeGateUpSwigluOai;
    private IntPtr _fnGemvMXFP4MoeDownReduce;
    private IntPtr _fnMoeRouterTopkSoftmax;
    private IntPtr _fnMoeRouterTopkModes;
    private IntPtr _fnMoeRouterTopkVote;
    private IntPtr _fnMoeRouterTopkFinalize;
    private IntPtr _fnGemvF16;
    private IntPtr _fnGemvBf16;
    private IntPtr _fnGemvFp32;
    private IntPtr _fnSwigluFused;
    private IntPtr _fnRmsNorm;
    private IntPtr _fnSwiglu;
    private IntPtr _fnSwigluOai;
    private IntPtr _fnMoeGatherRows;
    private IntPtr _fnMoeScatterAddRows;
    private IntPtr _fnAddBias;
    private IntPtr _fnVecAdd;
    private IntPtr _fnVecAddWeighted;
    private IntPtr _fnVecScale;
    private IntPtr _fnRope;
    private IntPtr _fnRopeDpos;
    private IntPtr _fnRopeInvFreq;
    private IntPtr _fnRopeInvFreqDpos;
    private IntPtr _fnRopeInvFreqBatch;
    private IntPtr _fnKvCacheStore;
    private IntPtr _fnKvCacheStoreDpos;
    private IntPtr _fnKvCacheStoreF16;
    private IntPtr _fnKvCacheStoreF16Dpos;
    private IntPtr _fnKvCacheStoreFp8;
    private IntPtr _fnKvCacheStoreFp8Dpos;
    private IntPtr _fnAttentionGqa;
    private IntPtr _fnAttentionGqaDpos;
    private IntPtr _fnAttentionGqaF16;
    private IntPtr _fnAttentionGqaF16Dpos;
    private IntPtr _fnAttentionGqaFp8;
    private IntPtr _fnAttentionGqaFp8Dpos;
    private IntPtr _fnRmsNormHeads;

    // Batched Prefill Kernels & Buffers (batchSize <= _effectiveBatchSize)
    public const int MaxBatchSize = 512;
    public const int MoeMaxBatchSize = 128;
    private readonly int _effectiveBatchSize;
    private readonly int _embdCacheCapacity;
    private readonly int[] _pagedFullLayerIndex;
    private readonly int[] _pagedSwaLayerIndex;
    public int EffectiveBatchSize => _effectiveBatchSize;
    public int FullAttentionLayerCount { get; }
    public int SwaLayerCount { get; }
    private IntPtr _fnGemmQ4KMma;
    private IntPtr _fnGemmQ5KMma;
    private IntPtr _fnGemmQ6KMma;
    private IntPtr _fnGemmQ4KMmaQ8;
    private IntPtr _fnGemmQ5KMmaQ8;
    private IntPtr _fnGemmQ6KMmaQ8;
    private IntPtr _fnGemmQ8_0MmaQ8;
    private IntPtr _fnQuantQ8_KBatch;
    private IntPtr _fnRmsNormQ8_KBatch;
    private IntPtr _fnSwigluQ8_KBatch;
    private IntPtr _fnGemmQ4KMmaQ8K;
    private IntPtr _fnGemmQ5KMmaQ8K;
    private IntPtr _fnGemmQ6KMmaQ8K;
    private IntPtr _fnF32ToF16Batch;
    private IntPtr _fnDequantQ4KToF16;
    private IntPtr _fnDequantQ5KToF16;
    private IntPtr _fnDequantQ6KToF16;
    private IntPtr _fnDequantQ8_0ToF16;
    private IntPtr _fnGemmF16MmaAsync;
    private IntPtr _fnGemmQ4KF16MmaFast;
    private IntPtr _fnGemmQ5KF16MmaFast;
    private IntPtr _fnGemmQ6KF16MmaFast;
    private IntPtr _fnGemmQ8_0F16MmaFast;
    private IntPtr _fnGemmQ4KBatch;
    private IntPtr _fnGemmQ5KBatch;
    private IntPtr _fnGemmQ3KBatch;
    private IntPtr _fnGemmQ2KBatch;
    private IntPtr _fnGemmQ6KBatch;
    private IntPtr _fnGemmQ8_0Batch;
    private IntPtr _fnGemmQ4_0Batch;
    private IntPtr _fnGemmMxfp4Batch;
    private IntPtr _fnGemmF16Batch;
    private IntPtr _fnGemmBf16Batch;
    private IntPtr _fnGemmFp32Batch;
    private IntPtr _fnGemmSwigluBatch;
    private IntPtr _fnRmsNormBatch;
    private IntPtr _fnRmsNormBatchHeads;
    private IntPtr _fnAddBiasBatch;
    private IntPtr _fnVecAddBatch;
    private IntPtr _fnRopeBatch;
    private IntPtr _fnKvCacheStoreBatch;
    private IntPtr _fnKvCacheStoreBatchF16;
    private IntPtr _fnKvCacheStoreBatchFp8;
    private IntPtr _fnKvCacheStoreBatchQ4_0;
    private IntPtr _fnAttentionGqaBatch;
    private IntPtr _fnAttentionGqaBatchF16;
    private IntPtr _fnAttentionGqaBatchF16Flash;
    private IntPtr _fnAttentionGqaBatchF16Mma;
    private IntPtr _fnAttentionGqaBatchFp8;
    private IntPtr _fnAttentionGqaBatchQ4_0;
    private IntPtr _fnAttentionGqaExt;
    private IntPtr _fnAttentionGqaExtDpos;
    private IntPtr _fnAttentionGqaF16Ext;
    private IntPtr _fnAttentionGqaF16ExtDpos;
    private IntPtr _fnAttentionGqaBatchExt;
    private IntPtr _fnAttentionGqaBatchF16Ext;
    private IntPtr _fnKvCacheStoreQ4_0;
    private IntPtr _fnKvCacheStoreQ4_0Dpos;
    private IntPtr _fnAttentionGqaQ4_0;
    private IntPtr _fnAttentionGqaQ4_0Dpos;
    private IntPtr _fnPagedKvStoreF16;
    private IntPtr _fnPagedKvStoreF16Dpos;
    private IntPtr _fnPagedKvStoreBatchF16;
    private IntPtr _fnPagedAttnGqaF16;
    private IntPtr _fnPagedAttnGqaBatchF16;
    private IntPtr _fnPagedAttnGqaF16Ext;
    private IntPtr _fnPagedAttnGqaF16ExtDpos;
    private IntPtr _fnPagedAttnGqaBatchF16Ext;
    private IntPtr _fnPagedAttnGqaBatchF16Flash;
    private IntPtr _fnPagedAttnGqaBatchF16Mma;
    private IntPtr _fnPagedKvStoreQ4_0;
    private IntPtr _fnPagedKvStoreQ4_0Dpos;
    private IntPtr _fnPagedKvStoreBatchQ4_0;
    private IntPtr _fnPagedAttnGqaQ4_0;
    private IntPtr _fnPagedAttnGqaBatchQ4_0;
    private IntPtr _fnPagedAttnGqaQ4_0Ext;
    private IntPtr _fnPagedAttnGqaQ4_0ExtDpos;
    private IntPtr _fnPagedAttnGqaBatchQ4_0Ext;
    private IntPtr _fnPagedKvStoreQ8_0;
    private IntPtr _fnPagedKvStoreQ8_0Dpos;
    private IntPtr _fnPagedKvStoreBatchQ8_0;
    private IntPtr _fnPagedAttnGqaQ8_0;
    private IntPtr _fnPagedAttnGqaBatchQ8_0;
    private IntPtr _fnPagedAttnGqaQ8_0Ext;
    private IntPtr _fnPagedAttnGqaQ8_0ExtDpos;
    private IntPtr _fnPagedAttnGqaBatchQ8_0Ext;
    private IntPtr _fnPagedAttnGqaBatchQ8_0Flash;
    private IntPtr _fnPagedAttnGqaBatchQ8_0Mma;
    private IntPtr _fnKvCacheStoreTq3;
    private IntPtr _fnKvCacheStoreTq3Dpos;
    private IntPtr _fnKvCacheStoreBatchTq3;
    private IntPtr _fnAttentionGqaTq3;
    private IntPtr _fnAttentionGqaTq3Dpos;
    private IntPtr _fnAttentionGqaBatchTq3;
    private IntPtr _fnPagedKvStoreTq3;
    private IntPtr _fnPagedKvStoreTq3Dpos;
    private IntPtr _fnPagedKvStoreBatchTq3;
    private IntPtr _fnPagedAttnTq3Single;
    private IntPtr _fnPagedAttnTq3SingleDpos;
    private IntPtr _fnPagedAttnTq3StreamK;
    private IntPtr _fnPagedAttnTq3StreamKDpos;
    private IntPtr _fnPagedAttnBatchTq3;
    private IntPtr _fnPagedAttnLeanStreamKF16;
    private IntPtr _fnPagedAttnLeanStreamKF16Dpos;
    private IntPtr _fnPagedAttnLeanStreamKQ8_0;
    private IntPtr _fnPagedAttnLeanStreamKQ8_0Dpos;
    private IntPtr _fnPagedAttnLeanMerge;
    private IntPtr _fnSageSmoothKvMeans;
    private IntPtr _fnSageQuantQ;
    private IntPtr _fnSageSmoothQuantK;
    private IntPtr _fnSagePrefillDp4a;
    private IntPtr _fnFlatQuantKroneckerRotate;
    private IntPtr _fnWht64Transform;
    private IntPtr _fnWht64ToQ8_64;
    private IntPtr _fnGemvStrixe2Htq2;
    private IntPtr _fnGemvStrixe2Htq2Dp4a;

    // Lazy GPU scratch for SageAttention2++ prefill (zero host round-trip!)
    private IntPtr _dSageQPacked;
    private IntPtr _dSageQScales;
    private IntPtr _dSageKPacked;
    private IntPtr _dSageKScales;
    private IntPtr _dSageMuK;
    private IntPtr _dSageMuV;
    private IntPtr _dSageVCentered;
    private int _sageScratchBatchCap;

    // FlatQuant Kronecker online rotation + STRIXE2 WHT-64 scratch
    private FlatQuantConfig? _flatQuantConfig;
    private int _flatQuantM;
    private int _flatQuantN;
    private IntPtr _dFlatQuantPl;
    private IntPtr _dFlatQuantPr;
    private IntPtr[]? _dFlatQuantPlPerLayer;
    private IntPtr[]? _dFlatQuantPrPerLayer;
    private IntPtr _dFlatQuantX;
    private float[]? _hFlatQuantPl;
    private float[]? _hFlatQuantPr;
    private float[]?[]? _hFlatQuantPlPerLayer;
    private float[]?[]? _hFlatQuantPrPerLayer;
    private int _flatQuantPerLayerCount;
    private IntPtr _dStrixeWhtDim;
    private IntPtr _dStrixeWhtFfn;

    /// <summary>Underlying CUDA context owned by this model (sharable with sidecars such as <see cref="CudaEagle3DraftHead"/>).</summary>
    public GpuContext Gpu => _gpu;

    /// <summary>
    /// Active prompt prefill attention precision (<see cref="PrefillAttentionPrecision.Auto"/>,
    /// <see cref="PrefillAttentionPrecision.Fp16"/>, or <see cref="PrefillAttentionPrecision.Sage2"/>).
    /// </summary>
    public PrefillAttentionPrecision PrefillPrecision { get; set; }

    /// <summary>True when global or per-layer FlatQuant orthogonal Kronecker matrices (<c>P_L</c>, <c>P_R</c>) are attached on GPU.</summary>
    public bool IsFlatQuantEnabled => (_dFlatQuantPl != IntPtr.Zero && _dFlatQuantPr != IntPtr.Zero) || _flatQuantPerLayerCount > 0;
    public int FlatQuantPerLayerCount => _flatQuantPerLayerCount;
    public int FlatQuantKronM => _flatQuantM;
    public int FlatQuantKronN => _flatQuantN;
    public FlatQuantConfig? FlatQuantConfiguration => _flatQuantConfig;

    /// <summary>Returns true when <paramref name="localLayer"/> has either per-layer or global FlatQuant Kronecker factors attached.</summary>
    public bool HasFlatQuantForLayer(int localLayer)
    {
        if ((uint)localLayer < (uint)LayerCount
            && _dFlatQuantPlPerLayer != null
            && _dFlatQuantPrPerLayer != null
            && _dFlatQuantPlPerLayer[localLayer] != IntPtr.Zero
            && _dFlatQuantPrPerLayer[localLayer] != IntPtr.Zero)
        {
            return true;
        }
        return _dFlatQuantPl != IntPtr.Zero && _dFlatQuantPr != IntPtr.Zero;
    }
    private IntPtr _fnArgmax;
    private IntPtr _fnRepetitionPenalty;

    private const int LeanMaxSplits = 16;
    private readonly bool _useLeanAttnStreamK;
    private readonly int _leanAttnMinSeq;
    private IntPtr _dLeanPartialM;
    private IntPtr _dLeanPartialL;
    private IntPtr _dLeanPartialO;
    private IntPtr _dLeanTaskCounts;
    private long _leanAttnStreamKDispatches;

    public bool LeanAttnStreamKEnabled => _useLeanAttnStreamK;
    public int LeanAttnMinSeq => _leanAttnMinSeq;
    public long LeanAttnStreamKDispatches => System.Threading.Interlocked.Read(ref _leanAttnStreamKDispatches);

    private float _modesTopP;
    private int _moeSpecBudget;
    private long _pagedDecodeGraphLaunches;

    /// <summary>
    /// Optional normalized within-Top-K MoDES Top-P expert skipping threshold in <c>(0, 1)</c>
    /// (0 = disabled, lossless full Top-K). Applies to both zero-sync GPU MoE and <see cref="CudaExpertSlabCache"/>.
    /// </summary>
    public float ModesTopP
    {
        get => _modesTopP;
        set => _modesTopP = (float.IsFinite(value) && value > 0f && value < 1f) ? value : 0f;
    }

    /// <summary>
    /// Optional opt-in MoE-Spec verify-only distinct expert budget per layer (0 = disabled).
    /// Caps distinct active experts during batched speculative verification while always keeping each token's top-1 expert.
    /// </summary>
    public int MoeSpecBudget
    {
        get => _moeSpecBudget;
        set => _moeSpecBudget = value > 0 ? value : 0;
    }

    /// <summary>Total single-token PagedAttention decode steps executed via captured CUDA Graphs.</summary>
    public long PagedDecodeGraphLaunches => System.Threading.Interlocked.Read(ref _pagedDecodeGraphLaunches);

    private readonly record struct PagedGraphKey(
        IntPtr DKPool,
        IntPtr DVPool,
        IntPtr DBlockTable,
        IntPtr DSwaKPool,
        IntPtr DSwaVPool,
        IntPtr DSwaBlockTable,
        int BlockSize,
        KvCachePrecision Precision,
        bool ComputeLogits,
        bool UseStreamKFull,
        int StreamKTile,
        int StreamKCtas,
        int ModesTopPBits);

    private const int MaxCachedPagedGraphs = 32;
    private readonly System.Collections.Generic.Dictionary<PagedGraphKey, IntPtr> _pagedDecodeGraphs = new();

    public KvCachePrecision KvPrecision { get; }
    private readonly bool _allocateContiguousKvCache;
    private readonly nuint _kvBytesPerLayer;

    public bool HasContiguousKvCache => _allocateContiguousKvCache;
    public long KvCacheBytesPerLayer => (long)_kvBytesPerLayer;
    public long TotalKvCacheBytes => (long)_kvBytesPerLayer * 2L * LayerCount;

    // CUDA Streams, Events, and Graph Capture State for Single-Token Decode
    private IntPtr _streamMain;
    private IntPtr _streamK;
    private IntPtr _streamV;
    private IntPtr _eventNormDone;
    private IntPtr _eventKDone;
    private IntPtr _eventVDone;
    private IntPtr _dPos;
    private IntPtr _hPosPinned;
    private IntPtr _hBestTokenPinned;
    private bool _fusedArgmaxReady;
    private CudaDeviceSampler? _deviceSampler;
    private IntPtr _graphExecLogits;
    private IntPtr _graphExecNoLogits;
    private bool _graphDisabled;

    // GPU VRAM Weights
    private IntPtr _dOutNormWeight;
    private IntPtr _dOutWeight;
    private readonly GpuLayerWeights[] _layerWeights;

    // GPU VRAM Intermediate Buffers
    private IntPtr _dX;
    private IntPtr _dNormX;
    private IntPtr _dQ;
    private IntPtr _dK;
    private IntPtr _dV;
    private IntPtr _dAttnOut;
    private IntPtr _dAttnProj;
    private IntPtr _dGate;
    private IntPtr _dUp;
    private IntPtr _dFfnAct;
    private IntPtr _dFfnOut;
    private IntPtr _dQ8Q;
    private IntPtr _dQ8DS;
    private IntPtr _dLogits;
    private IntPtr _dBestToken;
    private IntPtr _dBestLogit;
    private IntPtr _dRecentTokens;
    private float[]? _hostLogits;
    private readonly Sampling.Sampler _sampler = new();

    // GPU VRAM Batch Scratch Buffers
    private IntPtr _dXBatch;
    private IntPtr _dNormXBatch;
    private IntPtr _dQBatch;
    private IntPtr _dKBatch;
    private IntPtr _dVBatch;
    private IntPtr _dAttnOutBatch;
    private IntPtr _dAttnProjBatch;
    private IntPtr _dGateBatch;
    private IntPtr _dUpBatch;
    private IntPtr _dFfnActBatch;
    private IntPtr _dFfnOutBatch;
    private IntPtr _dBatchQ8Q;
    private IntPtr _dBatchQ8DS;
    private IntPtr _dBatchQ8KD;
    private IntPtr _dBatchQ8KBsum;
    private IntPtr _dTmpWF16;
    private IntPtr _dTmpXF16;
    private nuint _tmpWF16Bytes;
    private nuint _tmpXF16Bytes;
    private bool _tmpF16Disabled;
    private float[] _hXBatch;

    // GPU VRAM KV Cache
    private readonly IntPtr[] _dKeyCache;
    private readonly IntPtr[] _dValCache;

    // Host buffer for input embedding
    private float[] _hX;

    // VRAM Token Embedding Cache (eliminates host-to-device PCIe copy per token)
    private const int EmbdCacheCapacity = 4096;
    private const int MoeEmbdCacheCapacity = 512;
    private IntPtr _dEmbdCache = IntPtr.Zero;
    private int[]? _embdCacheTokens;
    private int _embdCacheHead = 0;
    private System.Collections.Generic.Dictionary<int, int>? _embdTokenToSlot;
    private IntPtr _hXPinned = IntPtr.Zero;

    private bool _disposed;

    public GpuContext Context => _gpu;
    public ModelWeights Weights => _weights;
    public int StartLayer { get; }
    public int LayerCount { get; }
    public bool IsLastStage { get; }

    public void ResetKvCache()
    {
        if (_disposed || !_allocateContiguousKvCache || _kvBytesPerLayer == 0) return;
        _gpu.MakeCurrent();
        for (int l = 0; l < LayerCount; l++)
        {
            if (_dKeyCache[l] != IntPtr.Zero)
                CuDriver.Check(CuDriver.MemsetD8(_dKeyCache[l], 0, _kvBytesPerLayer), "MemsetD8(KeyCache)");
            if (_dValCache[l] != IntPtr.Zero)
                CuDriver.Check(CuDriver.MemsetD8(_dValCache[l], 0, _kvBytesPerLayer), "MemsetD8(ValCache)");
        }
    }

    public static bool IsTurboQuant3HeadDimSupported(int headDim) => headDim is 64 or 128 or 256 or 512;

    public static long GetTurboQuant3SlotBytes(int headDim)
    {
        if (!IsTurboQuant3HeadDimSupported(headDim))
            throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}} (got {headDim}).");
        return (1L + 3L * (headDim >> 5)) * sizeof(uint);
    }

    public static long GetPagedKvSlotBytes(int dim, KvCachePrecision precision)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);
        return precision switch
        {
            KvCachePrecision.Auto or KvCachePrecision.Fp16 => (long)dim * sizeof(ushort),
            KvCachePrecision.Q8_0 => (long)((dim + 31) / 32) * sizeof(BlockQ8_0),
            KvCachePrecision.Q4_0 => (long)((dim + 31) / 32) * sizeof(BlockQ4_0),
            KvCachePrecision.TurboQuant3 => GetTurboQuant3SlotBytes(dim),
            KvCachePrecision.Fp32 => (long)dim * sizeof(float),
            KvCachePrecision.Fp8 => dim,
            _ => throw new NotSupportedException($"Unsupported paged KV cache precision: {precision}.")
        };
    }

    public static (nuint PoolBytesK, nuint PoolBytesV) GetPagedPoolByteSizes(
        int totalBlocks,
        int layers,
        int headsKv,
        int headDim,
        int vHeadDim,
        int blockSize,
        KvCachePrecision precision)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(totalBlocks);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headsKv);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);

        int resolvedVHeadDim = vHeadDim > 0 ? vHeadDim : headDim;
        long slots = checked((long)totalBlocks * layers * headsKv * blockSize);
        nuint bytesK = checked((nuint)(slots * GetPagedKvSlotBytes(headDim, precision)));
        nuint bytesV = checked((nuint)(slots * GetPagedKvSlotBytes(resolvedVHeadDim, precision)));
        return (bytesK, bytesV);
    }

    public static int GetEffectiveBatchSize(ModelWeights weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        return weights.IsMoe ? MoeMaxBatchSize : MaxBatchSize;
    }

    public static int CountFullAttentionLayers(ModelWeights weights, int startLayer = 0, int layerCount = -1)
    {
        ArgumentNullException.ThrowIfNull(weights);
        int count = layerCount < 0 ? weights.BlockCount - startLayer : layerCount;
        int full = 0;
        for (int l = 0; l < count; l++)
        {
            var lw = weights.Layers[startLayer + l];
            if (!(weights.SlidingWindow > 0 && lw.IsSwa))
                full++;
        }
        return full;
    }

    public static int CountSwaLayers(ModelWeights weights, int startLayer = 0, int layerCount = -1)
    {
        ArgumentNullException.ThrowIfNull(weights);
        int count = layerCount < 0 ? weights.BlockCount - startLayer : layerCount;
        int swa = 0;
        for (int l = 0; l < count; l++)
        {
            var lw = weights.Layers[startLayer + l];
            if (weights.SlidingWindow > 0 && lw.IsSwa)
                swa++;
        }
        return swa;
    }

    /// <summary>
    /// Computes the exact minimum ring-buffer physical block count per sequence needed for SWA layers
    /// so batched prefill chunks never alias tokens still inside the active sliding window.
    /// </summary>
    public static int GetSwaRingBlocksPerSequence(ModelWeights weights, int blockSize)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        if (weights.SlidingWindow <= 0)
            return 0;
        int batchCap = GetEffectiveBatchSize(weights);
        int spanTokens = weights.SlidingWindow + batchCap - 1;
        return (spanTokens + blockSize - 1) / blockSize + 1;
    }

    public Qwen2GpuModel(
        GpuContext gpu,
        ModelWeights weights,
        int maxSeqLen = 4096,
        KvCachePrecision kvPrecision = KvCachePrecision.Auto,
        int startLayer = 0,
        int layerCount = -1,
        bool isLastStage = true,
        bool allocateContiguousKvCache = true,
        ulong reservedVramBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(gpu);
        ArgumentNullException.ThrowIfNull(weights);

        _gpu = gpu;
        _weights = weights;
        StartLayer = startLayer;
        LayerCount = layerCount < 0 ? weights.BlockCount - startLayer : layerCount;
        IsLastStage = isLastStage;
        _allocateContiguousKvCache = allocateContiguousKvCache;
        _effectiveBatchSize = GetEffectiveBatchSize(weights);
        _embdCacheCapacity = weights.IsMoe ? MoeEmbdCacheCapacity : EmbdCacheCapacity;
        _pagedFullLayerIndex = new int[LayerCount];
        _pagedSwaLayerIndex = new int[LayerCount];
        int fullIdx = 0;
        int swaIdx = 0;
        for (int l = 0; l < LayerCount; l++)
        {
            var lwMeta = weights.Layers[StartLayer + l];
            if (weights.SlidingWindow > 0 && lwMeta.IsSwa)
            {
                _pagedFullLayerIndex[l] = -1;
                _pagedSwaLayerIndex[l] = swaIdx++;
            }
            else
            {
                _pagedFullLayerIndex[l] = fullIdx++;
                _pagedSwaLayerIndex[l] = -1;
            }
        }
        FullAttentionLayerCount = fullIdx;
        SwaLayerCount = swaIdx;
        _dim = weights.EmbeddingLength;
        _ffnDim = weights.FeedForwardLength;
        _scratchFfnDim = Math.Max(_ffnDim, weights.IsMoe ? Math.Max(weights.ExpertFeedForwardLength, weights.SharedExpertFeedForwardLength) : 0);
        for (int l = 0; l < LayerCount; l++)
        {
            int modelLayer = StartLayer + l;
            if ((uint)modelLayer < (uint)weights.Layers.Length && weights.Layers[modelLayer].FfnGateShexpWeight != null)
            {
                int shexpDim = GetSharedExpertFfnDimStatic(weights, modelLayer);
                if (shexpDim > _scratchFfnDim) _scratchFfnDim = shexpDim;
            }
        }
        _headDim = weights.HeadDim;
        _isGptOss = weights.IsGptOss;
        _isNeoxRope = _isGptOss || (weights.ArchitectureFamily is UniversalArchitecture.Qwen or UniversalArchitecture.HybridSsm);
        if (weights.ValueDim != _headDim)
        {
            throw new NotSupportedException(
                $"Qwen2GpuModel requires symmetric K/V head dimensions (HeadDim={_headDim}, ValueDim={weights.ValueDim}).");
        }

        _nHeads = weights.HeadCount;
        _nHeadsKv = weights.HeadCountKv;
        _groupSize = _nHeads / _nHeadsKv;
        _attnScale = weights.AttentionScale > 0f ? weights.AttentionScale : (1.0f / MathF.Sqrt(_headDim));
        _yarnMscale = 1.0f;
        _useEmbeddingScale = weights.EmbeddingScale is > 0f and not 1f;
        _useResidualScale = weights.ResidualScale is > 0f and not 1f;
        _useLogitScale = weights.LogitScale is > 0f and not 1f;
        _useQ8Gemv = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_Q8_GEMV"), "1", StringComparison.Ordinal);
        _useMmaQ8 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_MMA_Q8"), "1", StringComparison.Ordinal);
        _useMmaQ8K = _gpu.ComputeCapability.Major >= 8
            && _useMmaQ8
            && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_MMA_Q8K"), "1", StringComparison.Ordinal);
        _useFusedQkvQ8 = string.Equals(Environment.GetEnvironmentVariable("GLACIER_CUDA_FUSED_QKV"), "1", StringComparison.Ordinal);
        _useFusedQkvQ8_0 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_FUSED_QKV_Q8"), "1", StringComparison.Ordinal);
        _useDequantF16Mma = _gpu.ComputeCapability.Major >= 8
            && string.Equals(Environment.GetEnvironmentVariable("GLACIER_CUDA_DEQUANT_F16_MMA"), "1", StringComparison.Ordinal);
        _useF16MmaFast = _gpu.ComputeCapability.Major >= 8
            && string.Equals(Environment.GetEnvironmentVariable("GLACIER_CUDA_F16_MMA_FAST"), "1", StringComparison.Ordinal);
        _useFlashAttnPrefill = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_FLASH_ATTN"), "1", StringComparison.Ordinal);
        _useFlashAttnMma = _gpu.ComputeCapability.Major >= 8
            && _useFlashAttnPrefill
            && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_FLASH_ATTN_MMA"), "1", StringComparison.Ordinal);
        _useGemv2r = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_CUDA_GEMV_1R"), "1", StringComparison.Ordinal);
        _useLeanAttnStreamK = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_CUDA_LEAN_ATTN"), "0", StringComparison.Ordinal);
        _leanAttnMinSeq = int.TryParse(Environment.GetEnvironmentVariable("GLACIER_CUDA_LEAN_ATTN_MIN_SEQ"), out int parsedLeanMin) && parsedLeanMin > 0
            ? parsedLeanMin
            : 512;
        string? envPrefillPrec = Environment.GetEnvironmentVariable("GLACIER_PREFILL_PRECISION");
        PrefillPrecision = !string.IsNullOrWhiteSpace(envPrefillPrec) && PrefillAttentionPrecisionExtensions.TryParse(envPrefillPrec, out var parsedPrefill)
            ? parsedPrefill
            : PrefillAttentionPrecision.Auto;
        _maxSeqLen = maxSeqLen;

        if (kvPrecision == KvCachePrecision.Auto)
        {
            // Adaptive resolution based on sequence length and 8GB laptop VRAM limits:
            // Paged mode defaults to FP16; contiguous mode uses FP16 <= 4096 and FP8 > 4096.
            KvPrecision = !_allocateContiguousKvCache
                ? KvCachePrecision.Fp16
                : (maxSeqLen <= 4096 ? KvCachePrecision.Fp16 : KvCachePrecision.Fp8);
        }
        else
        {
            KvPrecision = kvPrecision;
        }

        nuint kvBytes = 0;
        if (_allocateContiguousKvCache)
        {
            if (KvPrecision == KvCachePrecision.Q8_0)
            {
                throw new NotSupportedException(
                    "Qwen2GpuModel contiguous KV cache does not support KvCachePrecision.Q8_0; use paged KV mode (allocateContiguousKvCache: false) or Fp16/Fp8/Q4_0/Fp32.");
            }
            if (KvPrecision == KvCachePrecision.Q4_0)
            {
                long blocksPerHead = (_headDim + 31) / 32;
                kvBytes = (nuint)((long)_nHeadsKv * _maxSeqLen * blocksPerHead * 18L);
            }
            else if (KvPrecision == KvCachePrecision.TurboQuant3)
            {
                long slotBytes = GetTurboQuant3SlotBytes(_headDim);
                kvBytes = checked((nuint)((long)_nHeadsKv * _maxSeqLen * slotBytes));
            }
            else
            {
                int elementBytes = KvPrecision switch
                {
                    KvCachePrecision.Fp8 => 1,
                    KvCachePrecision.Fp16 => 2,
                    _ => 4
                };
                kvBytes = (nuint)((long)_nHeadsKv * _maxSeqLen * _headDim * elementBytes);
            }
        }
        _kvBytesPerLayer = kvBytes;

        _hX = new float[_dim];
        _hXBatch = new float[_effectiveBatchSize * _dim];
        _dKeyCache = new IntPtr[LayerCount];
        _dValCache = new IntPtr[LayerCount];
        _layerWeights = new GpuLayerWeights[LayerCount];

        try
        {
            _gpu.MakeCurrent();

            // 1. Load compiled CUBIN kernel module for target GPU architecture
            byte[] cubin = KernelCompiler.GetOrCompileKernels(_gpu.ArchString);
            CuDriver.Check(CuDriver.ModuleLoadData(out _module, cubin), $"cuModuleLoadData(kernels.cubin, {_gpu.ArchString})");

            // 2. Retrieve kernel function handles (using fast vectorized + Q8_1 dp4a kernels)
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnQuantQ8_1, _module, "quantize_q8_1_vec"), "ModuleGetFunction(quantize_q8_1_vec)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnQuantQ8_1Batch, _module, "quantize_q8_1_batch"), "ModuleGetFunction(quantize_q8_1_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRmsNormQ8_1, _module, "rms_norm_q8_1_kernel"), "ModuleGetFunction(rms_norm_q8_1_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ4KQ8, _module, "gemv_q4_k_q8"), "ModuleGetFunction(gemv_q4_k_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ4KQ8_2r, _module, "gemv_q4_k_q8_2r"), "ModuleGetFunction(gemv_q4_k_q8_2r)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQkvQ4KQ8, _module, "gemv_qkv_q4_k_q8"), "ModuleGetFunction(gemv_qkv_q4_k_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQkvQ4KQ6KQ8, _module, "gemv_qkv_q4k_q6k_q8"), "ModuleGetFunction(gemv_qkv_q4k_q6k_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ4KQ8Swiglu, _module, "gemv_q4_k_q8_swiglu"), "ModuleGetFunction(gemv_q4_k_q8_swiglu)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ4KQ8WeightedAdd, _module, "gemv_q4_k_q8_weighted_add"), "ModuleGetFunction(gemv_q4_k_q8_weighted_add)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ4KQ8MoeSwiglu, _module, "gemv_q4_k_q8_moe_swiglu"), "ModuleGetFunction(gemv_q4_k_q8_moe_swiglu)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ4KQ8MoeDownReduce, _module, "gemv_q4_k_q8_moe_down_reduce"), "ModuleGetFunction(gemv_q4_k_q8_moe_down_reduce)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ5KQ8, _module, "gemv_q5_k_q8"), "ModuleGetFunction(gemv_q5_k_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ6KQ8, _module, "gemv_q6_k_q8"), "ModuleGetFunction(gemv_q6_k_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ6KQ8_2r, _module, "gemv_q6_k_q8_2r"), "ModuleGetFunction(gemv_q6_k_q8_2r)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ8_0Q8, _module, "gemv_q8_0_q8"), "ModuleGetFunction(gemv_q8_0_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ8_0Q8_2r, _module, "gemv_q8_0_q8_2r"), "ModuleGetFunction(gemv_q8_0_q8_2r)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQkvQ8_0Q8, _module, "gemv_qkv_q8_0_q8"), "ModuleGetFunction(gemv_qkv_q8_0_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ8_0Q8MoeSwiglu, _module, "gemv_q8_0_q8_moe_swiglu"), "ModuleGetFunction(gemv_q8_0_q8_moe_swiglu)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ8_0Q8MoeDownReduce, _module, "gemv_q8_0_q8_moe_down_reduce"), "ModuleGetFunction(gemv_q8_0_q8_moe_down_reduce)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ4K, _module, "gemv_q4_k_fast"), "ModuleGetFunction(gemv_q4_k_fast)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ5K, _module, "gemv_q5_k"), "ModuleGetFunction(gemv_q5_k)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ3K, _module, "gemv_q3_k"), "ModuleGetFunction(gemv_q3_k)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ6K, _module, "gemv_q6_k_fast"), "ModuleGetFunction(gemv_q6_k_fast)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ8_0, _module, "gemv_q8_0"), "ModuleGetFunction(gemv_q8_0)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ2_K, _module, "gemv_q2_k"), "ModuleGetFunction(gemv_q2_k)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ4_0, _module, "gemv_q4_0"), "ModuleGetFunction(gemv_q4_0)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvQ5_0, _module, "gemv_q5_0"), "ModuleGetFunction(gemv_q5_0)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvIQ2_XXS, _module, "gemv_iq2_xxs"), "ModuleGetFunction(gemv_iq2_xxs)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvIQ2_XS, _module, "gemv_iq2_xs"), "ModuleGetFunction(gemv_iq2_xs)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvIQ2_S, _module, "gemv_iq2_s"), "ModuleGetFunction(gemv_iq2_s)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvIQ3_XXS, _module, "gemv_iq3_xxs"), "ModuleGetFunction(gemv_iq3_xxs)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvIQ3_S, _module, "gemv_iq3_s"), "ModuleGetFunction(gemv_iq3_s)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvIQ4_NL, _module, "gemv_iq4_nl"), "ModuleGetFunction(gemv_iq4_nl)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvIQ4_XS, _module, "gemv_iq4_xs"), "ModuleGetFunction(gemv_iq4_xs)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvMXFP4, _module, "gemv_mxfp4"), "ModuleGetFunction(gemv_mxfp4)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvMXFP4Q8, _module, "gemv_mxfp4_q8"), "ModuleGetFunction(gemv_mxfp4_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvMXFP4Q8MoeGateUpSwigluOai, _module, "gemv_mxfp4_q8_moe_gate_up_swiglu_oai"), "ModuleGetFunction(gemv_mxfp4_q8_moe_gate_up_swiglu_oai)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvMXFP4Q8MoeDownReduce, _module, "gemv_mxfp4_q8_moe_down_reduce"), "ModuleGetFunction(gemv_mxfp4_q8_moe_down_reduce)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvMXFP4SwigluOai, _module, "gemv_mxfp4_swiglu_oai"), "ModuleGetFunction(gemv_mxfp4_swiglu_oai)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvMXFP4WeightedAdd, _module, "gemv_mxfp4_weighted_add"), "ModuleGetFunction(gemv_mxfp4_weighted_add)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvMXFP4MoeGateUpSwigluOai, _module, "gemv_mxfp4_moe_gate_up_swiglu_oai"), "ModuleGetFunction(gemv_mxfp4_moe_gate_up_swiglu_oai)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvMXFP4MoeDownReduce, _module, "gemv_mxfp4_moe_down_reduce"), "ModuleGetFunction(gemv_mxfp4_moe_down_reduce)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnMoeRouterTopkSoftmax, _module, "moe_router_topk_softmax_kernel"), "ModuleGetFunction(moe_router_topk_softmax_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnMoeRouterTopkModes, _module, "moe_router_topk_modes_kernel"), "ModuleGetFunction(moe_router_topk_modes_kernel)");
            _ = CuDriver.ModuleGetFunction(out _fnMoeRouterTopkVote, _module, "moe_router_topk_vote_kernel");
            _ = CuDriver.ModuleGetFunction(out _fnMoeRouterTopkFinalize, _module, "moe_router_topk_finalize_kernel");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvF16, _module, "gemv_f16"), "ModuleGetFunction(gemv_f16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvBf16, _module, "gemv_bf16"), "ModuleGetFunction(gemv_bf16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvFp32, _module, "gemv_fp32"), "ModuleGetFunction(gemv_fp32)");

            // Upload shared IQ2 lattice codebooks into module device globals
            UploadModuleGlobalUlongArray(_module, "g_iq2xxs_grid", QuantKernels.Iq2xxsGrid);
            UploadModuleGlobalUlongArray(_module, "g_iq2xs_grid", QuantKernels.Iq2xsGrid);
            UploadModuleGlobalUlongArray(_module, "g_iq2s_grid", QuantKernels.Iq2sGrid);
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSwigluFused, _module, "gemv_q4_k_swiglu_fused"), "ModuleGetFunction(gemv_q4_k_swiglu_fused)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRmsNorm, _module, "rms_norm_kernel"), "ModuleGetFunction(rms_norm_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSwiglu, _module, "swiglu_kernel"), "ModuleGetFunction(swiglu_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSwigluOai, _module, "swiglu_oai_kernel"), "ModuleGetFunction(swiglu_oai_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnMoeGatherRows, _module, "moe_gather_rows_kernel"), "ModuleGetFunction(moe_gather_rows_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnMoeScatterAddRows, _module, "moe_scatter_add_rows_kernel"), "ModuleGetFunction(moe_scatter_add_rows_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAddBias, _module, "add_bias_kernel"), "ModuleGetFunction(add_bias_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnVecAdd, _module, "vec_add_kernel"), "ModuleGetFunction(vec_add_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnVecAddWeighted, _module, "vec_add_weighted_kernel"), "ModuleGetFunction(vec_add_weighted_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnVecScale, _module, "vec_scale_kernel"), "ModuleGetFunction(vec_scale_kernel)");
            string ropeName = _isNeoxRope ? "rope_kernel" : "rope_kernel_interleaved";
            string ropeDposName = _isNeoxRope ? "rope_kernel_dpos" : "rope_kernel_dpos_interleaved";
            string ropeBatchName = _isNeoxRope ? "rope_batch" : "rope_batch_interleaved";
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRope, _module, ropeName), $"ModuleGetFunction({ropeName})");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRopeDpos, _module, ropeDposName), $"ModuleGetFunction({ropeDposName})");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRopeInvFreq, _module, "rope_inv_freq_kernel"), "ModuleGetFunction(rope_inv_freq_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRopeInvFreqDpos, _module, "rope_inv_freq_dpos"), "ModuleGetFunction(rope_inv_freq_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRopeInvFreqBatch, _module, "rope_inv_freq_batch"), "ModuleGetFunction(rope_inv_freq_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStore, _module, "kv_cache_store_kernel"), "ModuleGetFunction(kv_cache_store_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreDpos, _module, "kv_cache_store_dpos"), "ModuleGetFunction(kv_cache_store_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreF16, _module, "kv_cache_store_f16"), "ModuleGetFunction(kv_cache_store_f16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreF16Dpos, _module, "kv_cache_store_f16_dpos"), "ModuleGetFunction(kv_cache_store_f16_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreFp8, _module, "kv_cache_store_fp8"), "ModuleGetFunction(kv_cache_store_fp8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreFp8Dpos, _module, "kv_cache_store_fp8_dpos"), "ModuleGetFunction(kv_cache_store_fp8_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreQ4_0, _module, "kv_cache_store_q4_0"), "ModuleGetFunction(kv_cache_store_q4_0)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreQ4_0Dpos, _module, "kv_cache_store_q4_0_dpos"), "ModuleGetFunction(kv_cache_store_q4_0_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqa, _module, "attention_gqa_kernel"), "ModuleGetFunction(attention_gqa_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaDpos, _module, "attention_gqa_dpos"), "ModuleGetFunction(attention_gqa_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaF16, _module, "attention_gqa_f16"), "ModuleGetFunction(attention_gqa_f16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaF16Dpos, _module, "attention_gqa_f16_dpos"), "ModuleGetFunction(attention_gqa_f16_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaFp8, _module, "attention_gqa_fp8"), "ModuleGetFunction(attention_gqa_fp8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaFp8Dpos, _module, "attention_gqa_fp8_dpos"), "ModuleGetFunction(attention_gqa_fp8_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaQ4_0, _module, "attention_gqa_q4_0"), "ModuleGetFunction(attention_gqa_q4_0)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaQ4_0Dpos, _module, "attention_gqa_q4_0_dpos"), "ModuleGetFunction(attention_gqa_q4_0_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRmsNormHeads, _module, "rms_norm_heads_kernel"), "ModuleGetFunction(rms_norm_heads_kernel)");

            // 2b. Retrieve batched prefill kernels
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ4KMma, _module, "gemm_q4_k_mma"), "ModuleGetFunction(gemm_q4_k_mma)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ5KMma, _module, "gemm_q5_k_mma"), "ModuleGetFunction(gemm_q5_k_mma)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ6KMma, _module, "gemm_q6_k_mma"), "ModuleGetFunction(gemm_q6_k_mma)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ4KMmaQ8, _module, "gemm_q4_k_mma_q8"), "ModuleGetFunction(gemm_q4_k_mma_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ5KMmaQ8, _module, "gemm_q5_k_mma_q8"), "ModuleGetFunction(gemm_q5_k_mma_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ6KMmaQ8, _module, "gemm_q6_k_mma_q8"), "ModuleGetFunction(gemm_q6_k_mma_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ8_0MmaQ8, _module, "gemm_q8_0_mma_q8"), "ModuleGetFunction(gemm_q8_0_mma_q8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnQuantQ8_KBatch, _module, "quantize_q8_k_batch"), "ModuleGetFunction(quantize_q8_k_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRmsNormQ8_KBatch, _module, "rms_norm_q8_k_batch"), "ModuleGetFunction(rms_norm_q8_k_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSwigluQ8_KBatch, _module, "swiglu_q8_k_batch"), "ModuleGetFunction(swiglu_q8_k_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ4KMmaQ8K, _module, "gemm_q4_k_mma_q8k"), "ModuleGetFunction(gemm_q4_k_mma_q8k)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ5KMmaQ8K, _module, "gemm_q5_k_mma_q8k"), "ModuleGetFunction(gemm_q5_k_mma_q8k)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ6KMmaQ8K, _module, "gemm_q6_k_mma_q8k"), "ModuleGetFunction(gemm_q6_k_mma_q8k)");
            if (_gpu.ComputeCapability.Major >= 8)
            {
                CuDriver.Check(CuDriver.FuncSetAttribute(_fnGemmQ4KMmaQ8K, CuDriver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE, 36352), "FuncSetAttr(q4k_q8k, smem)");
                CuDriver.Check(CuDriver.FuncSetAttribute(_fnGemmQ4KMmaQ8K, CuDriver.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVE_OUT, 100), "FuncSetAttr(q4k_q8k, carve)");
                CuDriver.Check(CuDriver.FuncSetAttribute(_fnGemmQ5KMmaQ8K, CuDriver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE, 36352), "FuncSetAttr(q5k_q8k, smem)");
                CuDriver.Check(CuDriver.FuncSetAttribute(_fnGemmQ5KMmaQ8K, CuDriver.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVE_OUT, 100), "FuncSetAttr(q5k_q8k, carve)");
                CuDriver.Check(CuDriver.FuncSetAttribute(_fnGemmQ6KMmaQ8K, CuDriver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE, 33280), "FuncSetAttr(q6k_q8k, smem)");
                CuDriver.Check(CuDriver.FuncSetAttribute(_fnGemmQ6KMmaQ8K, CuDriver.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVE_OUT, 100), "FuncSetAttr(q6k_q8k, carve)");
            }
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnF32ToF16Batch, _module, "f32_to_f16_batch"), "ModuleGetFunction(f32_to_f16_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnDequantQ4KToF16, _module, "dequant_q4_k_to_f16"), "ModuleGetFunction(dequant_q4_k_to_f16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnDequantQ5KToF16, _module, "dequant_q5_k_to_f16"), "ModuleGetFunction(dequant_q5_k_to_f16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnDequantQ6KToF16, _module, "dequant_q6_k_to_f16"), "ModuleGetFunction(dequant_q6_k_to_f16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnDequantQ8_0ToF16, _module, "dequant_q8_0_to_f16"), "ModuleGetFunction(dequant_q8_0_to_f16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmF16MmaAsync, _module, "gemm_f16_mma_async"), "ModuleGetFunction(gemm_f16_mma_async)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ4KF16MmaFast, _module, "gemm_q4_k_f16_mma_fast"), "ModuleGetFunction(gemm_q4_k_f16_mma_fast)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ5KF16MmaFast, _module, "gemm_q5_k_f16_mma_fast"), "ModuleGetFunction(gemm_q5_k_f16_mma_fast)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ6KF16MmaFast, _module, "gemm_q6_k_f16_mma_fast"), "ModuleGetFunction(gemm_q6_k_f16_mma_fast)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ8_0F16MmaFast, _module, "gemm_q8_0_f16_mma_fast"), "ModuleGetFunction(gemm_q8_0_f16_mma_fast)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ4KBatch, _module, "gemm_q4_k_batch"), "ModuleGetFunction(gemm_q4_k_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ5KBatch, _module, "gemm_q5_k_batch"), "ModuleGetFunction(gemm_q5_k_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ3KBatch, _module, "gemm_q3_k_batch"), "ModuleGetFunction(gemm_q3_k_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ2KBatch, _module, "gemm_q2_k_batch"), "ModuleGetFunction(gemm_q2_k_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ6KBatch, _module, "gemm_q6_k_batch"), "ModuleGetFunction(gemm_q6_k_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ8_0Batch, _module, "gemm_q8_0_batch"), "ModuleGetFunction(gemm_q8_0_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmQ4_0Batch, _module, "gemm_q4_0_batch"), "ModuleGetFunction(gemm_q4_0_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmMxfp4Batch, _module, "gemm_mxfp4_batch"), "ModuleGetFunction(gemm_mxfp4_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmF16Batch, _module, "gemm_f16_batch"), "ModuleGetFunction(gemm_f16_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmBf16Batch, _module, "gemm_bf16_batch"), "ModuleGetFunction(gemm_bf16_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmFp32Batch, _module, "gemm_fp32_batch"), "ModuleGetFunction(gemm_fp32_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemmSwigluBatch, _module, "gemm_q4_k_swiglu_batch"), "ModuleGetFunction(gemm_q4_k_swiglu_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRmsNormBatch, _module, "rms_norm_batch"), "ModuleGetFunction(rms_norm_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRmsNormBatchHeads, _module, "rms_norm_batch_heads_kernel"), "ModuleGetFunction(rms_norm_batch_heads_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAddBiasBatch, _module, "add_bias_batch"), "ModuleGetFunction(add_bias_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnVecAddBatch, _module, "vec_add_batch"), "ModuleGetFunction(vec_add_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRopeBatch, _module, ropeBatchName), $"ModuleGetFunction({ropeBatchName})");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreBatch, _module, "kv_cache_store_batch"), "ModuleGetFunction(kv_cache_store_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreBatchF16, _module, "kv_cache_store_batch_f16"), "ModuleGetFunction(kv_cache_store_batch_f16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreBatchFp8, _module, "kv_cache_store_batch_fp8"), "ModuleGetFunction(kv_cache_store_batch_fp8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreBatchQ4_0, _module, "kv_cache_store_batch_q4_0"), "ModuleGetFunction(kv_cache_store_batch_q4_0)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaBatch, _module, "attention_gqa_batch"), "ModuleGetFunction(attention_gqa_batch)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaBatchF16, _module, "attention_gqa_batch_f16"), "ModuleGetFunction(attention_gqa_batch_f16)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaBatchF16Flash, _module, "attention_gqa_batch_f16_flash"), "ModuleGetFunction(attention_gqa_batch_f16_flash)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaBatchF16Mma, _module, "attention_gqa_batch_f16_mma"), "ModuleGetFunction(attention_gqa_batch_f16_mma)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaBatchFp8, _module, "attention_gqa_batch_fp8"), "ModuleGetFunction(attention_gqa_batch_fp8)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaBatchQ4_0, _module, "attention_gqa_batch_q4_0"), "ModuleGetFunction(attention_gqa_batch_q4_0)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaExt, _module, "attention_gqa_ext_kernel"), "ModuleGetFunction(attention_gqa_ext_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaExtDpos, _module, "attention_gqa_ext_dpos"), "ModuleGetFunction(attention_gqa_ext_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaF16Ext, _module, "attention_gqa_f16_ext"), "ModuleGetFunction(attention_gqa_f16_ext)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaF16ExtDpos, _module, "attention_gqa_f16_ext_dpos"), "ModuleGetFunction(attention_gqa_f16_ext_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaBatchExt, _module, "attention_gqa_batch_ext"), "ModuleGetFunction(attention_gqa_batch_ext)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaBatchF16Ext, _module, "attention_gqa_batch_f16_ext"), "ModuleGetFunction(attention_gqa_batch_f16_ext)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreF16, _module, "paged_kv_cache_store_f16_kernel"), "ModuleGetFunction(paged_kv_cache_store_f16_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreF16Dpos, _module, "paged_kv_cache_store_f16_dpos"), "ModuleGetFunction(paged_kv_cache_store_f16_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreBatchF16, _module, "paged_kv_cache_store_batch_f16_kernel"), "ModuleGetFunction(paged_kv_cache_store_batch_f16_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaF16, _module, "paged_attention_gqa_f16_kernel"), "ModuleGetFunction(paged_attention_gqa_f16_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchF16, _module, "paged_attention_gqa_batch_f16_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_f16_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaF16Ext, _module, "paged_attention_gqa_f16_ext_kernel"), "ModuleGetFunction(paged_attention_gqa_f16_ext_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaF16ExtDpos, _module, "paged_attention_gqa_f16_ext_dpos"), "ModuleGetFunction(paged_attention_gqa_f16_ext_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchF16Ext, _module, "paged_attention_gqa_batch_f16_ext_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_f16_ext_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchF16Flash, _module, "paged_attention_gqa_batch_f16_flash_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_f16_flash_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchF16Mma, _module, "paged_attention_gqa_batch_f16_mma_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_f16_mma_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreQ4_0, _module, "paged_kv_cache_store_q4_0_kernel"), "ModuleGetFunction(paged_kv_cache_store_q4_0_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreQ4_0Dpos, _module, "paged_kv_cache_store_q4_0_dpos"), "ModuleGetFunction(paged_kv_cache_store_q4_0_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreBatchQ4_0, _module, "paged_kv_cache_store_batch_q4_0_kernel"), "ModuleGetFunction(paged_kv_cache_store_batch_q4_0_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaQ4_0, _module, "paged_attention_gqa_q4_0_kernel"), "ModuleGetFunction(paged_attention_gqa_q4_0_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchQ4_0, _module, "paged_attention_gqa_batch_q4_0_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_q4_0_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaQ4_0Ext, _module, "paged_attention_gqa_q4_0_ext_kernel"), "ModuleGetFunction(paged_attention_gqa_q4_0_ext_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaQ4_0ExtDpos, _module, "paged_attention_gqa_q4_0_ext_dpos"), "ModuleGetFunction(paged_attention_gqa_q4_0_ext_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchQ4_0Ext, _module, "paged_attention_gqa_batch_q4_0_ext_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_q4_0_ext_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreQ8_0, _module, "paged_kv_cache_store_q8_0_kernel"), "ModuleGetFunction(paged_kv_cache_store_q8_0_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreQ8_0Dpos, _module, "paged_kv_cache_store_q8_0_dpos"), "ModuleGetFunction(paged_kv_cache_store_q8_0_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreBatchQ8_0, _module, "paged_kv_cache_store_batch_q8_0_kernel"), "ModuleGetFunction(paged_kv_cache_store_batch_q8_0_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaQ8_0, _module, "paged_attention_gqa_q8_0_kernel"), "ModuleGetFunction(paged_attention_gqa_q8_0_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchQ8_0, _module, "paged_attention_gqa_batch_q8_0_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_q8_0_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaQ8_0Ext, _module, "paged_attention_gqa_q8_0_ext_kernel"), "ModuleGetFunction(paged_attention_gqa_q8_0_ext_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaQ8_0ExtDpos, _module, "paged_attention_gqa_q8_0_ext_dpos"), "ModuleGetFunction(paged_attention_gqa_q8_0_ext_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchQ8_0Ext, _module, "paged_attention_gqa_batch_q8_0_ext_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_q8_0_ext_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchQ8_0Flash, _module, "paged_attention_gqa_batch_q8_0_flash_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_q8_0_flash_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnGqaBatchQ8_0Mma, _module, "paged_attention_gqa_batch_q8_0_mma_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_q8_0_mma_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreTq3, _module, "kv_cache_store_tq3_kernel"), "ModuleGetFunction(kv_cache_store_tq3_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreTq3Dpos, _module, "kv_cache_store_tq3_dpos"), "ModuleGetFunction(kv_cache_store_tq3_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKvCacheStoreBatchTq3, _module, "kv_cache_store_batch_tq3_kernel"), "ModuleGetFunction(kv_cache_store_batch_tq3_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaTq3, _module, "attention_gqa_tq3_kernel"), "ModuleGetFunction(attention_gqa_tq3_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaTq3Dpos, _module, "attention_gqa_tq3_dpos"), "ModuleGetFunction(attention_gqa_tq3_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnAttentionGqaBatchTq3, _module, "attention_gqa_batch_tq3_kernel"), "ModuleGetFunction(attention_gqa_batch_tq3_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreTq3, _module, "paged_kv_cache_store_tq3_kernel"), "ModuleGetFunction(paged_kv_cache_store_tq3_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreTq3Dpos, _module, "paged_kv_cache_store_tq3_dpos"), "ModuleGetFunction(paged_kv_cache_store_tq3_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedKvStoreBatchTq3, _module, "paged_kv_cache_store_batch_tq3_kernel"), "ModuleGetFunction(paged_kv_cache_store_batch_tq3_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnTq3Single, _module, "paged_attention_tq3_single_kernel"), "ModuleGetFunction(paged_attention_tq3_single_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnTq3SingleDpos, _module, "paged_attention_tq3_single_dpos"), "ModuleGetFunction(paged_attention_tq3_single_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnTq3StreamK, _module, "paged_attention_tq3_streamk_kernel"), "ModuleGetFunction(paged_attention_tq3_streamk_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnTq3StreamKDpos, _module, "paged_attention_tq3_streamk_dpos"), "ModuleGetFunction(paged_attention_tq3_streamk_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnBatchTq3, _module, "paged_attention_gqa_batch_tq3_kernel"), "ModuleGetFunction(paged_attention_gqa_batch_tq3_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnLeanStreamKF16, _module, "paged_attention_lean_streamk_f16_kernel"), "ModuleGetFunction(paged_attention_lean_streamk_f16_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnLeanStreamKF16Dpos, _module, "paged_attention_lean_streamk_f16_dpos"), "ModuleGetFunction(paged_attention_lean_streamk_f16_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnLeanStreamKQ8_0, _module, "paged_attention_lean_streamk_q8_0_kernel"), "ModuleGetFunction(paged_attention_lean_streamk_q8_0_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnLeanStreamKQ8_0Dpos, _module, "paged_attention_lean_streamk_q8_0_dpos"), "ModuleGetFunction(paged_attention_lean_streamk_q8_0_dpos)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPagedAttnLeanMerge, _module, "paged_attention_lean_merge_kernel"), "ModuleGetFunction(paged_attention_lean_merge_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSageSmoothKvMeans, _module, "sage_attn2_smooth_kv_means_kernel"), "ModuleGetFunction(sage_attn2_smooth_kv_means_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSageQuantQ, _module, "sage_attn2_quant_q_int8_kernel"), "ModuleGetFunction(sage_attn2_quant_q_int8_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSageSmoothQuantK, _module, "sage_attn2_smooth_quant_k_int8_kernel"), "ModuleGetFunction(sage_attn2_smooth_quant_k_int8_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSagePrefillDp4a, _module, "sage_attn2_prefill_int8_dp4a_kernel"), "ModuleGetFunction(sage_attn2_prefill_int8_dp4a_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnFlatQuantKroneckerRotate, _module, "flatquant_kronecker_rotate_kernel"), "ModuleGetFunction(flatquant_kronecker_rotate_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnWht64Transform, _module, "wht64_transform_f32_kernel"), "ModuleGetFunction(wht64_transform_f32_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvStrixe2Htq2, _module, "gemv_strixe2_htq2_kernel"), "ModuleGetFunction(gemv_strixe2_htq2_kernel)");
            if (CuDriver.ModuleGetFunction(out _fnWht64ToQ8_64, _module, "wht64_to_q8_64_kernel") != 0)
                _fnWht64ToQ8_64 = IntPtr.Zero;
            if (CuDriver.ModuleGetFunction(out _fnGemvStrixe2Htq2Dp4a, _module, "gemv_strixe2_htq2_dp4a_kernel") != 0)
                _fnGemvStrixe2Htq2Dp4a = IntPtr.Zero;
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnArgmax, _module, "argmax_kernel"), "ModuleGetFunction(argmax_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnRepetitionPenalty, _module, "apply_repetition_penalty_kernel"), "ModuleGetFunction(apply_repetition_penalty_kernel)");

            // 2c. Create streams and events for concurrent Q/K/V projections + CUDA Graph capture
            // _streamMain uses flags=0 (default-stream-synchronized) so legacy default-stream callers
            // (SampleGreedy, CopyLogitsToHost, ForwardBatch, ResetKvCache) order cleanly after GraphLaunch.
            CuDriver.Check(CuDriver.StreamCreate(out _streamMain, 0), "StreamCreate(streamMain)");
            CuDriver.Check(CuDriver.StreamCreate(out _streamK, 1), "StreamCreate(streamK)");
            CuDriver.Check(CuDriver.StreamCreate(out _streamV, 1), "StreamCreate(streamV)");
            CuDriver.Check(CuDriver.EventCreate(out _eventNormDone, 2), "EventCreate(eventNormDone)");
            CuDriver.Check(CuDriver.EventCreate(out _eventKDone, 2), "EventCreate(eventKDone)");
            CuDriver.Check(CuDriver.EventCreate(out _eventVDone, 2), "EventCreate(eventVDone)");
            _graphDisabled = Environment.GetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH") == "1"
                || Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_GRAPH") == "1";

            // Optional YaRN or custom rope_freqs inv_freq table upload
            bool isYarn = weights.Gguf.RopeScalingType.Equals("yarn", StringComparison.OrdinalIgnoreCase) || weights.Gguf.RopeScalingFactor > 1.0f;
            if (isYarn || weights.RopeFreqsWeight != null)
            {
                int halfDim = _headDim / 2;
                float[] invFreqHost = new float[halfDim];
                if (isYarn)
                {
                    float factor = weights.Gguf.RopeScalingFactor > 0 ? weights.Gguf.RopeScalingFactor : 1.0f;
                    int origCtx = weights.Gguf.RopeScalingOriginalContextLength > 0 ? weights.Gguf.RopeScalingOriginalContextLength : 4096;
                    QuantKernels.PrecomputeYarnFrequencies(invFreqHost, _headDim, weights.RopeFreqBase, factor, origCtx);
                    bool hasExplicitLogMul = weights.Gguf.Metadata.ContainsKey($"{weights.Gguf.Architecture}.rope.scaling.yarn_log_multiplier");
                    float mscaleAllDim = hasExplicitLogMul ? (weights.Gguf.RopeScalingYarnLogMultiplier / 0.1f) : 0.0f;
                    _yarnMscale = QuantKernels.ComputeYarnMscale(factor, mscale: 1.0f, mscaleAllDim: mscaleAllDim);
                }
                else
                {
                    for (int i = 0; i < halfDim; i++)
                    {
                        float baseFreq = 1.0f / MathF.Pow(weights.RopeFreqBase, (float)(2 * i) / _headDim);
                        invFreqHost[i] = baseFreq / weights.RopeFreqsWeight![i];
                    }
                    _yarnMscale = 1.0f;
                }
                _dYarnInvFreq = _gpu.AllocateDevice((nuint)(halfDim * sizeof(float)));
                fixed (float* pInv = invFreqHost)
                {
                    _gpu.CopyToDevice(_dYarnInvFreq, (IntPtr)pInv, (nuint)(halfDim * sizeof(float)));
                }
            }

            // 3. Allocate GPU VRAM scratch buffers (single token)
            int maxAttnOut = Math.Max(_dim, _nHeads * _headDim);
            _dPos = _gpu.AllocateDevice(16);
            CuDriver.Check(CuDriver.MemsetD8(_dPos, 0, 16), "MemsetD8(dPos)");
            _dX = _gpu.AllocateDevice((nuint)(_dim * sizeof(float)));
            _dNormX = _gpu.AllocateDevice((nuint)(_dim * sizeof(float)));
            _dQ = _gpu.AllocateDevice((nuint)(_nHeads * _headDim * sizeof(float)));
            _dK = _gpu.AllocateDevice((nuint)(_nHeadsKv * _headDim * sizeof(float)));
            _dV = _gpu.AllocateDevice((nuint)(_nHeadsKv * _headDim * sizeof(float)));
            _dAttnOut = _gpu.AllocateDevice((nuint)(maxAttnOut * sizeof(float)));
            _dAttnProj = _gpu.AllocateDevice((nuint)(_dim * sizeof(float)));
            _dGate = _gpu.AllocateDevice((nuint)(_scratchFfnDim * sizeof(float)));
            _dUp = _gpu.AllocateDevice((nuint)(_scratchFfnDim * sizeof(float)));
            _dFfnAct = _gpu.AllocateDevice((nuint)(_scratchFfnDim * sizeof(float)));
            _dFfnOut = _gpu.AllocateDevice((nuint)(_dim * sizeof(float)));
            int maxQ8K = Math.Max(_dim, Math.Max(_nHeads * _headDim, _scratchFfnDim));
            _dQ8Q = _gpu.AllocateDevice((nuint)maxQ8K);
            _dQ8DS = _gpu.AllocateDevice((nuint)(((maxQ8K + 31) / 32) * 8));
            _dLogits = _gpu.AllocateDevice((nuint)(_weights.VocabSize * sizeof(float)));
            _dBestToken = _gpu.AllocateDevice((nuint)sizeof(int));
            _dBestLogit = _gpu.AllocateDevice((nuint)sizeof(float));
            _dRecentTokens = _gpu.AllocateDevice((nuint)(1024 * sizeof(int)));

            // 3b. Allocate GPU VRAM batch scratch buffers (prefill batch <= _effectiveBatchSize)
            _dXBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _dim * sizeof(float)));
            _dNormXBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _dim * sizeof(float)));
            _dQBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _nHeads * _headDim * sizeof(float)));
            _dKBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _nHeadsKv * _headDim * sizeof(float)));
            _dVBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _nHeadsKv * _headDim * sizeof(float)));
            _dAttnOutBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * maxAttnOut * sizeof(float)));
            _dAttnProjBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _dim * sizeof(float)));
            _dGateBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _scratchFfnDim * sizeof(float)));
            _dUpBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _scratchFfnDim * sizeof(float)));
            _dFfnActBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _scratchFfnDim * sizeof(float)));
            _dFfnOutBatch = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * _dim * sizeof(float)));
            _dBatchQ8Q = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * maxQ8K));
            _dBatchQ8DS = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * ((maxQ8K + 31) / 32) * 8));
            int maxQ8KBlocks = (maxQ8K + 255) / 256;
            _dBatchQ8KD = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * maxQ8KBlocks * sizeof(float)));
            _dBatchQ8KBsum = _gpu.AllocateDevice((nuint)(_effectiveBatchSize * maxQ8KBlocks * 8 * sizeof(short)));

            if (_weights.IsMoe)
            {
                AllocateMoeResources();
            }

            // 4. Allocate GPU VRAM KV Cache per layer with precision-specific byte footprint (skipped in PagedAttention pool mode)
            if (_allocateContiguousKvCache)
            {
                for (int l = 0; l < LayerCount; l++)
                {
                    _dKeyCache[l] = _gpu.AllocateDevice(kvBytes);
                    _dValCache[l] = _gpu.AllocateDevice(kvBytes);
                }
            }

            // Allocate VRAM token embedding cache (_embdCacheCapacity tokens * dim * 4 bytes)
            if (StartLayer == 0)
            {
                nuint cacheBytes = (nuint)(_embdCacheCapacity * _dim * sizeof(float));
                if (CuDriver.MemAlloc(out _dEmbdCache, cacheBytes) == 0)
                {
                    _embdCacheTokens = new int[_embdCacheCapacity];
                    Array.Fill(_embdCacheTokens, -1);
                    _embdTokenToSlot = new System.Collections.Generic.Dictionary<int, int>(_embdCacheCapacity);
                }
                CuDriver.MemHostAlloc(out _hXPinned, (nuint)(_dim * sizeof(float)), 0);
            }
            CuDriver.MemHostAlloc(out _hPosPinned, (nuint)sizeof(int), 0);
            CuDriver.MemHostAlloc(out _hBestTokenPinned, (nuint)sizeof(int), 0);

            // 5. Upload model weights into GPU VRAM
            double modelGb = (double)new FileInfo(weights.Gguf.FilePath).Length / (1024 * 1024 * 1024);
            GlacierDiagnostics.LogInformation($">> Uploading {modelGb:F2} GB model weights into {gpu.DeviceName} VRAM (Layers {StartLayer}..{StartLayer + LayerCount - 1})...");
            var sw = Stopwatch.StartNew();

            if (IsLastStage)
            {
                _dOutNormWeight = _gpu.AllocateDevice((nuint)(_dim * sizeof(float)));
                _gpu.CopyToDevice(_dOutNormWeight, (IntPtr)_weights.OutNormWeight, (nuint)(_dim * sizeof(float)));

                nuint outBytes = (nuint)GgufTypes.GetRowBytes(_weights.OutType, _dim) * (nuint)_weights.VocabSize;
                _dOutWeight = _gpu.AllocateDevice(outBytes);
                _gpu.CopyToDevice(_dOutWeight, (IntPtr)_weights.OutWeight, outBytes);
            }

            for (int l = 0; l < LayerCount; l++)
            {
                int modelLayer = StartLayer + l;
                var lw = _weights.Layers[modelLayer];

                nuint qDim = (nuint)(_nHeads * _headDim);
                nuint kvDim = (nuint)(_nHeadsKv * _headDim);

                nuint qBytes = (nuint)GgufTypes.GetRowBytes(lw.QType, _dim) * qDim;
                nuint kBytes = (nuint)GgufTypes.GetRowBytes(lw.KType, _dim) * kvDim;
                nuint vBytes = (nuint)GgufTypes.GetRowBytes(lw.VType, _dim) * kvDim;
                nuint attnOutBytes = (nuint)GgufTypes.GetRowBytes(lw.AttnOutType, (int)qDim) * (nuint)_dim;

                IntPtr dAttnNorm = IntPtr.Zero;
                IntPtr dQ = IntPtr.Zero;
                IntPtr dQBias = IntPtr.Zero;
                IntPtr dK = IntPtr.Zero;
                IntPtr dKBias = IntPtr.Zero;
                IntPtr dV = IntPtr.Zero;
                IntPtr dVBias = IntPtr.Zero;
                IntPtr dAttnQNorm = IntPtr.Zero;
                IntPtr dAttnKNorm = IntPtr.Zero;
                IntPtr dAttnSinks = IntPtr.Zero;
                IntPtr dAttnOut = IntPtr.Zero;
                IntPtr dAttnOutBias = IntPtr.Zero;
                IntPtr dFfnNorm = IntPtr.Zero;
                IntPtr dFfnGate = IntPtr.Zero;
                IntPtr dFfnUp = IntPtr.Zero;
                IntPtr dFfnDown = IntPtr.Zero;
                IntPtr dFfnGateInp = IntPtr.Zero;
                IntPtr dFfnGateInpBias = IntPtr.Zero;
                IntPtr dFfnGateShexp = IntPtr.Zero;
                IntPtr dFfnUpShexp = IntPtr.Zero;
                IntPtr dFfnDownShexp = IntPtr.Zero;
                IntPtr dFfnGateInpShexp = IntPtr.Zero;
                int shexpFfnDim = 0;

                try
                {
                    dAttnNorm = _gpu.AllocateDevice((nuint)(_dim * sizeof(float)));
                    _gpu.CopyToDevice(dAttnNorm, (IntPtr)lw.AttnNormWeight, (nuint)(_dim * sizeof(float)));

                    dQ = _gpu.AllocateDevice(qBytes);
                    _gpu.CopyToDevice(dQ, (IntPtr)lw.QWeight, qBytes);
                    if (lw.QBias != null)
                    {
                        dQBias = _gpu.AllocateDevice(qDim * sizeof(float));
                        _gpu.CopyToDevice(dQBias, (IntPtr)lw.QBias, qDim * sizeof(float));
                    }

                    dK = _gpu.AllocateDevice(kBytes);
                    _gpu.CopyToDevice(dK, (IntPtr)lw.KWeight, kBytes);
                    if (lw.KBias != null)
                    {
                        dKBias = _gpu.AllocateDevice(kvDim * sizeof(float));
                        _gpu.CopyToDevice(dKBias, (IntPtr)lw.KBias, kvDim * sizeof(float));
                    }

                    dV = _gpu.AllocateDevice(vBytes);
                    _gpu.CopyToDevice(dV, (IntPtr)lw.VWeight, vBytes);
                    if (lw.VBias != null)
                    {
                        dVBias = _gpu.AllocateDevice(kvDim * sizeof(float));
                        _gpu.CopyToDevice(dVBias, (IntPtr)lw.VBias, kvDim * sizeof(float));
                    }

                    if (lw.AttnQNormWeight != null)
                    {
                        nuint qNormBytes = (nuint)(_headDim * sizeof(float));
                        dAttnQNorm = _gpu.AllocateDevice(qNormBytes);
                        _gpu.CopyToDevice(dAttnQNorm, (IntPtr)lw.AttnQNormWeight, qNormBytes);
                    }

                    if (lw.AttnKNormWeight != null)
                    {
                        nuint kNormBytes = (nuint)(_headDim * sizeof(float));
                        dAttnKNorm = _gpu.AllocateDevice(kNormBytes);
                        _gpu.CopyToDevice(dAttnKNorm, (IntPtr)lw.AttnKNormWeight, kNormBytes);
                    }

                    if (lw.AttnSinksWeight != null)
                    {
                        nuint sinksBytes = (nuint)(_nHeads * sizeof(float));
                        dAttnSinks = _gpu.AllocateDevice(sinksBytes);
                        _gpu.CopyToDevice(dAttnSinks, (IntPtr)lw.AttnSinksWeight, sinksBytes);
                    }

                    dAttnOut = _gpu.AllocateDevice(attnOutBytes);
                    _gpu.CopyToDevice(dAttnOut, (IntPtr)lw.AttnOutWeight, attnOutBytes);
                    if (lw.AttnOutBias != null)
                    {
                        nuint aoBiasBytes = (nuint)(_dim * sizeof(float));
                        dAttnOutBias = _gpu.AllocateDevice(aoBiasBytes);
                        _gpu.CopyToDevice(dAttnOutBias, (IntPtr)lw.AttnOutBias, aoBiasBytes);
                    }

                    dFfnNorm = _gpu.AllocateDevice((nuint)(_dim * sizeof(float)));
                    _gpu.CopyToDevice(dFfnNorm, (IntPtr)lw.FfnNormWeight, (nuint)(_dim * sizeof(float)));

                    if (lw.IsMoe)
                    {
                        if (lw.FfnGateInpWeight != null)
                        {
                            nuint rBytes = (nuint)((long)_dim * _weights.ExpertCount * sizeof(float));
                            dFfnGateInp = _gpu.AllocateDevice(rBytes);
                            _gpu.CopyToDevice(dFfnGateInp, (IntPtr)lw.FfnGateInpWeight, rBytes);
                        }
                        if (lw.FfnGateInpBias != null)
                        {
                            nuint rbBytes = (nuint)(_weights.ExpertCount * sizeof(float));
                            dFfnGateInpBias = _gpu.AllocateDevice(rbBytes);
                            _gpu.CopyToDevice(dFfnGateInpBias, (IntPtr)lw.FfnGateInpBias, rbBytes);
                        }
                        if (lw.FfnGateShexpWeight != null)
                        {
                            shexpFfnDim = GetSharedExpertFfnDimStatic(_weights, modelLayer);
                            nuint sgBytes = (nuint)GgufTypes.GetRowBytes(lw.FfnGateShexpType, _dim) * (nuint)shexpFfnDim;
                            nuint suBytes = (nuint)GgufTypes.GetRowBytes(lw.FfnUpShexpType, _dim) * (nuint)shexpFfnDim;
                            nuint sdBytes = (nuint)GgufTypes.GetRowBytes(lw.FfnDownShexpType, shexpFfnDim) * (nuint)_dim;
                            dFfnGateShexp = _gpu.AllocateDevice(sgBytes);
                            _gpu.CopyToDevice(dFfnGateShexp, (IntPtr)lw.FfnGateShexpWeight, sgBytes);
                            dFfnUpShexp = _gpu.AllocateDevice(suBytes);
                            _gpu.CopyToDevice(dFfnUpShexp, (IntPtr)lw.FfnUpShexpWeight, suBytes);
                            dFfnDownShexp = _gpu.AllocateDevice(sdBytes);
                            _gpu.CopyToDevice(dFfnDownShexp, (IntPtr)lw.FfnDownShexpWeight, sdBytes);
                            if (lw.FfnGateInpShexpWeight != null)
                            {
                                dFfnGateInpShexp = _gpu.AllocateDevice((nuint)(_dim * sizeof(float)));
                                _gpu.CopyToDevice(dFfnGateInpShexp, (IntPtr)lw.FfnGateInpShexpWeight, (nuint)(_dim * sizeof(float)));
                            }
                        }
                    }
                    else
                    {
                        nuint ffnGateBytes = (nuint)GgufTypes.GetRowBytes(lw.FfnGateType, _dim) * (nuint)_ffnDim;
                        nuint ffnUpBytes = (nuint)GgufTypes.GetRowBytes(lw.FfnUpType, _dim) * (nuint)_ffnDim;
                        nuint ffnDownBytes = (nuint)GgufTypes.GetRowBytes(lw.FfnDownType, _ffnDim) * (nuint)_dim;

                        dFfnGate = _gpu.AllocateDevice(ffnGateBytes);
                        _gpu.CopyToDevice(dFfnGate, (IntPtr)lw.FfnGateWeight, ffnGateBytes);

                        dFfnUp = _gpu.AllocateDevice(ffnUpBytes);
                        _gpu.CopyToDevice(dFfnUp, (IntPtr)lw.FfnUpWeight, ffnUpBytes);

                        dFfnDown = _gpu.AllocateDevice(ffnDownBytes);
                        _gpu.CopyToDevice(dFfnDown, (IntPtr)lw.FfnDownWeight, ffnDownBytes);
                    }

                    int layerSlidingWindow = (_weights.SlidingWindow > 0 && lw.IsSwa) ? _weights.SlidingWindow : 0;

                    _layerWeights[l] = new GpuLayerWeights
                    {
                        AttnNormWeight = dAttnNorm,
                        QWeight = dQ,
                        QBias = dQBias,
                        KWeight = dK,
                        KBias = dKBias,
                        VWeight = dV,
                        VBias = dVBias,
                        AttnOutWeight = dAttnOut,
                        AttnOutBias = dAttnOutBias,
                        AttnQNormWeight = dAttnQNorm,
                        AttnKNormWeight = dAttnKNorm,
                        AttnSinksWeight = dAttnSinks,
                        IsSwa = lw.IsSwa,
                        SlidingWindow = layerSlidingWindow,
                        FfnNormWeight = dFfnNorm,
                        FfnGateWeight = dFfnGate,
                        FfnUpWeight = dFfnUp,
                        FfnDownWeight = dFfnDown,
                        IsMoe = lw.IsMoe,
                        MoeOnGpu = false,
                        FfnGateInpWeight = dFfnGateInp,
                        FfnGateInpBias = dFfnGateInpBias,
                        FfnGateShexpWeight = dFfnGateShexp,
                        FfnUpShexpWeight = dFfnUpShexp,
                        FfnDownShexpWeight = dFfnDownShexp,
                        FfnGateInpShexpWeight = dFfnGateInpShexp,
                        SharedExpertFfnDim = shexpFfnDim,
                        FfnGateShexpType = lw.FfnGateShexpType,
                        FfnUpShexpType = lw.FfnUpShexpType,
                        FfnDownShexpType = lw.FfnDownShexpType,
                        QType = lw.QType,
                        KType = lw.KType,
                        VType = lw.VType,
                        AttnOutType = lw.AttnOutType,
                        FfnGateType = lw.IsMoe ? lw.FfnGateExpsType : lw.FfnGateType,
                        FfnUpType = lw.IsMoe ? lw.FfnUpExpsType : lw.FfnUpType,
                        FfnDownType = lw.IsMoe ? lw.FfnDownExpsType : lw.FfnDownType
                    };
                }
                catch
                {
                    _gpu.FreeDevice(dAttnNorm);
                    _gpu.FreeDevice(dQ);
                    _gpu.FreeDevice(dQBias);
                    _gpu.FreeDevice(dK);
                    _gpu.FreeDevice(dKBias);
                    _gpu.FreeDevice(dV);
                    _gpu.FreeDevice(dVBias);
                    _gpu.FreeDevice(dAttnQNorm);
                    _gpu.FreeDevice(dAttnKNorm);
                    _gpu.FreeDevice(dAttnSinks);
                    _gpu.FreeDevice(dAttnOut);
                    _gpu.FreeDevice(dAttnOutBias);
                    _gpu.FreeDevice(dFfnNorm);
                    _gpu.FreeDevice(dFfnGate);
                    _gpu.FreeDevice(dFfnUp);
                    _gpu.FreeDevice(dFfnDown);
                    _gpu.FreeDevice(dFfnGateInp);
                    _gpu.FreeDevice(dFfnGateInpBias);
                    _gpu.FreeDevice(dFfnGateShexp);
                    _gpu.FreeDevice(dFfnUpShexp);
                    _gpu.FreeDevice(dFfnDownShexp);
                    _gpu.FreeDevice(dFfnGateInpShexp);
                    throw;
                }
            }

            if (_weights.IsMoe)
            {
                UploadTieredMoeExperts(reservedVramBytes);
            }

            TryAutoLoadFlatQuantFromGguf();

            sw.Stop();
            GlacierDiagnostics.LogInformation($"   Weights uploaded to GPU VRAM in {sw.ElapsedMilliseconds} ms ({sw.Elapsed.TotalSeconds:F2} s)!");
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

    public void Dispose()
    {
        if (_disposed) return;
        if (_gpu != null || _module != IntPtr.Zero || _hXPinned != IntPtr.Zero ||
            _hPosPinned != IntPtr.Zero || _hBestTokenPinned != IntPtr.Zero || _deviceSampler != null ||
            _eventNormDone != IntPtr.Zero || _eventKDone != IntPtr.Zero || _eventVDone != IntPtr.Zero ||
            _streamMain != IntPtr.Zero || _streamK != IntPtr.Zero || _streamV != IntPtr.Zero ||
            _graphExecLogits != IntPtr.Zero || _graphExecNoLogits != IntPtr.Zero)
        {
            DisposeCudaResources();
        }
        _disposed = true;
        GC.SuppressFinalize(this);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void DisposeCudaResources()
    {
        if (_gpu != null && _gpu.Handle != IntPtr.Zero)
        {
            CuDriver.CtxSetCurrent(_gpu.Handle);
        }

            if (_streamMain != IntPtr.Zero) { CuDriver.StreamSynchronize(_streamMain); }
            if (_graphExecLogits != IntPtr.Zero) { CuDriver.GraphExecDestroy(_graphExecLogits); _graphExecLogits = IntPtr.Zero; }
            if (_graphExecNoLogits != IntPtr.Zero) { CuDriver.GraphExecDestroy(_graphExecNoLogits); _graphExecNoLogits = IntPtr.Zero; }
            DisposePagedDecodeGraphs();
            if (_eventNormDone != IntPtr.Zero) { CuDriver.EventDestroy(_eventNormDone); _eventNormDone = IntPtr.Zero; }
            if (_eventKDone != IntPtr.Zero) { CuDriver.EventDestroy(_eventKDone); _eventKDone = IntPtr.Zero; }
            if (_eventVDone != IntPtr.Zero) { CuDriver.EventDestroy(_eventVDone); _eventVDone = IntPtr.Zero; }
            if (_streamMain != IntPtr.Zero) { CuDriver.StreamDestroy(_streamMain); _streamMain = IntPtr.Zero; }
            if (_streamK != IntPtr.Zero) { CuDriver.StreamDestroy(_streamK); _streamK = IntPtr.Zero; }
            if (_streamV != IntPtr.Zero) { CuDriver.StreamDestroy(_streamV); _streamV = IntPtr.Zero; }

            if (_gpu != null && _gpu.Handle != IntPtr.Zero)
            {
                if (_dYarnInvFreq != IntPtr.Zero) { _gpu.FreeDevice(_dYarnInvFreq); _dYarnInvFreq = IntPtr.Zero; }
                DisposeSageAndFlatQuantResources();
                DisposeMoeResources();
                _gpu.FreeDevice(_dPos); _dPos = IntPtr.Zero;
                _gpu.FreeDevice(_dX); _dX = IntPtr.Zero;
                _gpu.FreeDevice(_dNormX); _dNormX = IntPtr.Zero;
                _gpu.FreeDevice(_dQ); _dQ = IntPtr.Zero;
                _gpu.FreeDevice(_dK); _dK = IntPtr.Zero;
                _gpu.FreeDevice(_dV); _dV = IntPtr.Zero;
                _gpu.FreeDevice(_dAttnOut); _dAttnOut = IntPtr.Zero;
                _gpu.FreeDevice(_dAttnProj); _dAttnProj = IntPtr.Zero;
                _gpu.FreeDevice(_dGate); _dGate = IntPtr.Zero;
                _gpu.FreeDevice(_dUp); _dUp = IntPtr.Zero;
                _gpu.FreeDevice(_dFfnAct); _dFfnAct = IntPtr.Zero;
                _gpu.FreeDevice(_dFfnOut); _dFfnOut = IntPtr.Zero;
                _gpu.FreeDevice(_dQ8Q); _dQ8Q = IntPtr.Zero;
                _gpu.FreeDevice(_dQ8DS); _dQ8DS = IntPtr.Zero;
                _gpu.FreeDevice(_dLogits); _dLogits = IntPtr.Zero;
                _gpu.FreeDevice(_dBestToken); _dBestToken = IntPtr.Zero;
                _gpu.FreeDevice(_dBestLogit); _dBestLogit = IntPtr.Zero;
                _gpu.FreeDevice(_dRecentTokens); _dRecentTokens = IntPtr.Zero;
                _gpu.FreeDevice(_dOutNormWeight); _dOutNormWeight = IntPtr.Zero;
                _gpu.FreeDevice(_dOutWeight); _dOutWeight = IntPtr.Zero;

                _gpu.FreeDevice(_dXBatch); _dXBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dNormXBatch); _dNormXBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dQBatch); _dQBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dKBatch); _dKBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dVBatch); _dVBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dAttnOutBatch); _dAttnOutBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dAttnProjBatch); _dAttnProjBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dGateBatch); _dGateBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dUpBatch); _dUpBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dFfnActBatch); _dFfnActBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dFfnOutBatch); _dFfnOutBatch = IntPtr.Zero;
                _gpu.FreeDevice(_dBatchQ8Q); _dBatchQ8Q = IntPtr.Zero;
                _gpu.FreeDevice(_dBatchQ8DS); _dBatchQ8DS = IntPtr.Zero;
                _gpu.FreeDevice(_dBatchQ8KD); _dBatchQ8KD = IntPtr.Zero;
                _gpu.FreeDevice(_dBatchQ8KBsum); _dBatchQ8KBsum = IntPtr.Zero;
                _gpu.FreeDevice(_dTmpWF16); _dTmpWF16 = IntPtr.Zero; _tmpWF16Bytes = 0;
                _gpu.FreeDevice(_dTmpXF16); _dTmpXF16 = IntPtr.Zero; _tmpXF16Bytes = 0;
                if (_dLeanPartialM != IntPtr.Zero) { _gpu.FreeDevice(_dLeanPartialM); _dLeanPartialM = IntPtr.Zero; }
                if (_dLeanPartialL != IntPtr.Zero) { _gpu.FreeDevice(_dLeanPartialL); _dLeanPartialL = IntPtr.Zero; }
                if (_dLeanPartialO != IntPtr.Zero) { _gpu.FreeDevice(_dLeanPartialO); _dLeanPartialO = IntPtr.Zero; }
                if (_dLeanTaskCounts != IntPtr.Zero) { _gpu.FreeDevice(_dLeanTaskCounts); _dLeanTaskCounts = IntPtr.Zero; }

                if (_dEmbdCache != IntPtr.Zero)
                {
                    _gpu.FreeDevice(_dEmbdCache);
                    _dEmbdCache = IntPtr.Zero;
                }

                DisposeGpuPrefixSlots();

                if (_dKeyCache != null)
                {
                    for (int l = 0; l < _dKeyCache.Length; l++)
                    {
                        if (_dKeyCache[l] != IntPtr.Zero) { _gpu.FreeDevice(_dKeyCache[l]); _dKeyCache[l] = IntPtr.Zero; }
                        if (_dValCache[l] != IntPtr.Zero) { _gpu.FreeDevice(_dValCache[l]); _dValCache[l] = IntPtr.Zero; }
                    }
                }

                if (_layerWeights != null)
                {
                    for (int l = 0; l < _layerWeights.Length; l++)
                    {
                        var lw = _layerWeights[l];
                        if (lw != null)
                        {
                            _gpu.FreeDevice(lw.AttnNormWeight);
                            _gpu.FreeDevice(lw.QWeight);
                            if (lw.QBias != IntPtr.Zero) _gpu.FreeDevice(lw.QBias);
                            _gpu.FreeDevice(lw.KWeight);
                            if (lw.KBias != IntPtr.Zero) _gpu.FreeDevice(lw.KBias);
                            _gpu.FreeDevice(lw.VWeight);
                            if (lw.VBias != IntPtr.Zero) _gpu.FreeDevice(lw.VBias);
                            _gpu.FreeDevice(lw.AttnOutWeight);
                            if (lw.AttnOutBias != IntPtr.Zero) _gpu.FreeDevice(lw.AttnOutBias);
                            if (lw.AttnQNormWeight != IntPtr.Zero) _gpu.FreeDevice(lw.AttnQNormWeight);
                            if (lw.AttnKNormWeight != IntPtr.Zero) _gpu.FreeDevice(lw.AttnKNormWeight);
                            if (lw.AttnSinksWeight != IntPtr.Zero) _gpu.FreeDevice(lw.AttnSinksWeight);
                            _gpu.FreeDevice(lw.FfnNormWeight);
                            if (lw.FfnGateWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnGateWeight);
                            if (lw.FfnUpWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnUpWeight);
                            if (lw.FfnDownWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnDownWeight);
                            if (lw.FfnGateInpWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnGateInpWeight);
                            if (lw.FfnGateInpBias != IntPtr.Zero) _gpu.FreeDevice(lw.FfnGateInpBias);
                            if (lw.FfnGateExpsWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnGateExpsWeight);
                            if (lw.FfnGateExpsBias != IntPtr.Zero) _gpu.FreeDevice(lw.FfnGateExpsBias);
                            if (lw.FfnUpExpsWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnUpExpsWeight);
                            if (lw.FfnUpExpsBias != IntPtr.Zero) _gpu.FreeDevice(lw.FfnUpExpsBias);
                            if (lw.FfnDownExpsWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnDownExpsWeight);
                            if (lw.FfnDownExpsBias != IntPtr.Zero) _gpu.FreeDevice(lw.FfnDownExpsBias);
                            if (lw.FfnGateShexpWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnGateShexpWeight);
                            if (lw.FfnUpShexpWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnUpShexpWeight);
                            if (lw.FfnDownShexpWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnDownShexpWeight);
                            if (lw.FfnGateInpShexpWeight != IntPtr.Zero) _gpu.FreeDevice(lw.FfnGateInpShexpWeight);
                            _layerWeights[l] = null!;
                        }
                    }
                }
            }

            if (_hXPinned != IntPtr.Zero)
            {
                CuDriver.MemFreeHost(_hXPinned);
                _hXPinned = IntPtr.Zero;
            }
            if (_hPosPinned != IntPtr.Zero)
            {
                CuDriver.MemFreeHost(_hPosPinned);
                _hPosPinned = IntPtr.Zero;
            }
            if (_hBestTokenPinned != IntPtr.Zero)
            {
                CuDriver.MemFreeHost(_hBestTokenPinned);
                _hBestTokenPinned = IntPtr.Zero;
            }
            _deviceSampler?.Dispose();
            _deviceSampler = null;

            if (_module != IntPtr.Zero)
            {
                CuDriver.ModuleUnload(_module);
                _module = IntPtr.Zero;
            }
    }

    ~Qwen2GpuModel()
    {
        Dispose();
    }
}
