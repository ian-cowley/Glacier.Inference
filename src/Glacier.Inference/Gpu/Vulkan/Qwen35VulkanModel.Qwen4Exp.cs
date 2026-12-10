namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;

public sealed unsafe partial class Qwen35VulkanModel
{
    private bool _useSigmoidGdnGate;
    private bool _hasHc;
    private int _hcCount;
    private int _hcLowRank;
    private int _hcDim;

    private VulkanCompute.Kernel? _kSigMul;
    private VulkanCompute.Kernel? _kHcBroadcast, _kHcStreamRms, _kHcScaleSilu, _kHcGateMean, _kHcWrite;
    private VulkanCompute.Kernel? _kQsaDecode;
    private VulkanCompute.Kernel? _kPleGateNorm, _kPleConvUpdate;

    private VulkanCompute.GBuf? _gHcR, _gHcXn, _gHcLo, _gHcUp, _gHcInject, _gDummyHcNorm, _gZeroDim;
    private VulkanCompute.GBuf? _gSelectedIds;
    private VulkanCompute.GBuf? _gPleEmb, _gPleKey, _gPleVal, _gPleGated, _gPleNormOut, _gPleDummy16;
    private VulkanCompute.GBuf? _bPleEmbGpu, _bPleKey, _bPleVal, _bPleGated, _bPleNormOut;

    private sealed class PleGpuLayer
    {
        public Mat KeyMat = null!, ValMat = null!;
        public VulkanCompute.GBuf NormKey = null!, NormQuery = null!, NormConv = null!, ConvW = null!, Hist = null!;
        public uint Flags, HasConvW;
        public IntPtr BKeySet, BValSet, BGateNormSet, BConvUpdateSet;
        public TrellisBatchSets? BKeyTrl, BValTrl;
    }

    private PleGpuLayer[]? _pleGpuLayers;

    private int[]? _qsaLayerSlots;
    private int _qsaCount;
    private VulkanCompute.GBuf? _gQsaSavedNorm;
    private IntPtr _gQsaCopySet;
    private float[]? _qsaSavedNormHost;
    private readonly List<(int LayerIdx, int QsaSlot, int Pos)> _pendingQsaDecodeSlots = new();

    private VulkanCompute.GBuf? _bHcR, _bHcXn, _bHcLo, _bHcUp, _bHcInject, _bQsaSavedNorm;
    private IntPtr _bHcBroadcastSet, _bHcScaleSiluSet, _bHcGateMeanSet, _bHcWriteSet, _bCopyBHcRToGHcR;
    private IntPtr _bQsaCopySet, _bCopyBQToGQ, _bCopyBGateToGGate, _bCopyGAttnOutToBAttnOut;
    private float[]? _bPleHostR, _bQsaSavedNormHost, _bQsaNormSingleHost;
    private PleChunkPrefetcher? _plePrefetcher;
    private bool _hostPlePreparedForChunk;
    private int _hostPlePreparedCount;
    private readonly List<(int LayerIdx, int QsaSlot, int StartPos, int Count)> _pendingBatchQsaSlots = new();

    private PleLayerProcessor? _pleProcessor;
    private DirectIoNgramTable? _pleTable;
    private int[]? _pleSlotMap;
    private int _pleEmbDim;
    private float* _pleEmbBuf;
    private float[]? _pleHostR;
    private PleLookupTicket _activePleTicket;
    private bool _pleEmbReadyForToken;
    private readonly bool _enableAsyncPle = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_PLE_ASYNC"), "0", StringComparison.Ordinal);

    private QsaSparseAttentionIndexer?[]? _qsaIndexers;
    private float[]? _qsaNormX;
    private uint[]? _qsaSelectedUints;

    private readonly struct HcLayerMats
    {
        public VulkanCompute.GBuf? AttnNorm { get; init; }
        public VulkanCompute.GBuf? FfnNorm { get; init; }
        public Mat? AttnDown { get; init; }
        public Mat? AttnUp { get; init; }
        public Mat? AttnInject { get; init; }
        public Mat? FfnDown { get; init; }
        public Mat? FfnUp { get; init; }
        public Mat? FfnInject { get; init; }
    }

    private void InitQwen4Exp(PleIoMode pleIoMode)
    {
        _useSigmoidGdnGate = string.Equals(_w.Gguf.Architecture, "qwen4exp", StringComparison.OrdinalIgnoreCase)
            || _w.HyperConnectionCount > 0
            || _w.PleHashConfig != null;
        _hcCount = Math.Max(0, _w.HyperConnectionCount);
        _hcLowRank = _w.HyperConnectionLowRank;
        _hasHc = _hcCount > 0 && _hcLowRank > 0;
        _hcDim = _hasHc ? _hcCount * _dim : _dim;

        int pleLayerCount = 0;
        for (int i = 0; i < _w.BlockCount; i++)
        {
            var layer = _w.Layers[i];
            if (layer == null) continue;
            if (layer.HasPle) pleLayerCount++;
            if (layer.IsQsa)
            {
                if (_qsaIndexers == null)
                {
                    _qsaIndexers = new QsaSparseAttentionIndexer?[_w.BlockCount];
                    _qsaLayerSlots = new int[_w.BlockCount];
                    Array.Fill(_qsaLayerSlots, -1);
                }
                _qsaLayerSlots![i] = _qsaCount++;
                int idxBlock = layer.IndexerCompressRatio > 0 ? layer.IndexerCompressRatio : 4;
                _qsaIndexers[i] = new QsaSparseAttentionIndexer(
                    _dim,
                    _w.IndexerHeadCount > 0 ? _w.IndexerHeadCount : 4,
                    _w.IndexerKeyLength > 0 ? _w.IndexerKeyLength : 128,
                    idxBlock,
                    _w.IndexerTopK > 0 ? _w.IndexerTopK : 2048,
                    _w.RopeDimensionCount,
                    _w.RopeFreqBase,
                    _w.RmsNormEps,
                    _maxSeq);
            }
        }

        if (pleLayerCount > 0 && _w.PleHashConfig != null)
        {
            _pleSlotMap = new int[_w.BlockCount];
            Array.Fill(_pleSlotMap, -1);
            int slot = 0;
            for (int i = 0; i < _w.BlockCount; i++)
            {
                if (_w.Layers[i]?.HasPle == true)
                {
                    _pleSlotMap[i] = slot++;
                }
            }

            _pleProcessor = new PleLayerProcessor(
                pleLayerCount,
                Math.Max(1, _hcCount),
                _dim,
                _w.PleHashConfig,
                _w.RmsNormEps);
            _pleEmbDim = _w.PleHashConfig.EmbeddingDim;
            _pleEmbBuf = (float*)NativeMemory.AllocZeroed((nuint)(_pleEmbDim * sizeof(float)));
            _pleHostR = new float[_hcDim];

            if (_w.Gguf.PleTableFilePath != null &&
                _w.Gguf.TryGetTensor("per_layer_token_embd.weight", out var pleTensor) &&
                pleTensor != null)
            {
                PleIoMode effectivePleIo = pleIoMode;
                if (effectivePleIo == PleIoMode.Auto)
                {
                    var snap = HardwareRuntimeProfiler.CaptureSnapshot();
                    effectivePleIo = HardwareRuntimeProfiler.RecommendPolicy(snap, _w).RecommendedPleIoMode;
                }

                if (effectivePleIo == PleIoMode.DirectIo)
                {
                    _w.Gguf.DetachExclusivePleShardMapping();
                }

                long totalRows = pleTensor.Dimensions.Length >= 2 ? (long)pleTensor.Dimensions[1] : _w.PleHashConfig.TotalRows;
                int rowDim = pleTensor.Dimensions.Length >= 1 ? (int)pleTensor.Dimensions[0] : _w.PleHashConfig.HeadDim;
                _pleTable = new DirectIoNgramTable(
                    _w.Gguf.PleTableFilePath,
                    _w.Gguf.PleTableByteOffset,
                    totalRows,
                    rowDim,
                    DirectIoNgramTable.FromGgufType(pleTensor.Type),
                    effectivePleIo,
                    hashConfig: _w.PleHashConfig);
            }
        }
    }

    private void LoadQwen4ExpKernels()
    {
        if (_useSigmoidGdnGate)
        {
            _kSigMul = _vk.LoadEmbedded("elementwise_sigmul", 3, 4, 1u << 2);
        }

        if (_hasHc)
        {
            _kHcBroadcast = _vk.LoadEmbedded("hc_broadcast", 2, 8, 1u << 1);
            _kHcStreamRms = _vk.LoadEmbedded("hc_stream_rmsnorm", 3, 16, 1u << 2);
            _kHcScaleSilu = _vk.LoadEmbedded("hc_scale_silu", 1, 8, 1u << 0);
            _kHcGateMean = _vk.LoadEmbedded("hc_gate_mean", 3, 12, 1u << 2);
            _kHcWrite = _vk.LoadEmbedded("hc_write", 3, 12, 1u << 0);
        }

        if (_qsaIndexers != null)
        {
            bool canWave32 = _ctx.SubgroupSize == 32 || _ctx.SupportsRequiredSubgroupSize32;
            string flashName = _useFp16Kv ? "qsa_flash_attn_f16" : "qsa_flash_attn";
            bool useQsaFlash = HeadDim == 256
                && _ctx.SupportsSubgroupArithmetic
                && canWave32
                && Environment.GetEnvironmentVariable("GLACIER_NO_VK_QSA_FLASH") != "1"
                && HasEmbeddedShader(flashName);
            string qsaShader = useQsaFlash
                ? flashName
                : ((_useFp16Kv && HasEmbeddedShader("qsa_sparse_decode_f16"))
                    ? "qsa_sparse_decode_f16"
                    : "qsa_sparse_decode");
            uint reqSg = useQsaFlash && _ctx.SubgroupSize != 32 ? 32u : 0u;
            _kQsaDecode = _vk.LoadEmbedded(qsaShader, 6, 20, 1u << 5, reqSg);
        }

        if (_pleProcessor != null && HasEmbeddedShader("ple_gate_norm") && HasEmbeddedShader("ple_conv_update"))
        {
            _kPleGateNorm = _vk.LoadEmbedded("ple_gate_norm", 8, 16, (1u << 6) | (1u << 7));
            _kPleConvUpdate = _vk.LoadEmbedded("ple_conv_update", 5, 28, (1u << 0) | (1u << 4));
        }
    }

    private void AllocateQwen4ExpBuffers()
    {
        if (_hasHc)
        {
            _gHcR = _vk.Alloc((long)_hcDim * 4);
            _gHcXn = _vk.AllocDeviceOnly((long)_hcDim * 4);
            _gHcLo = _vk.AllocDeviceOnly((long)_hcLowRank * 4);
            _gHcUp = _vk.AllocDeviceOnly((long)_hcDim * 4);
            _gHcInject = _vk.AllocDeviceOnly((long)_hcCount * 4);
            _gDummyHcNorm = _vk.AllocDeviceOnly(16);
            _gZeroDim = _vk.Alloc((long)_dim * 4);
            _gZeroDim.Zero();
        }

        if (_pleProcessor != null && _kPleGateNorm != null && _kPleConvUpdate != null)
        {
            int pleHc = Math.Max(1, _hcCount);
            int pleHcDim = pleHc * _dim;
            _gPleEmb = _vk.Alloc((long)_pleEmbDim * 4);
            _gPleKey = _vk.AllocDeviceOnly((long)pleHcDim * 4);
            _gPleVal = _vk.AllocDeviceOnly((long)_dim * 4);
            _gPleGated = _vk.AllocDeviceOnly((long)pleHcDim * 4);
            _gPleNormOut = _vk.AllocDeviceOnly((long)pleHcDim * 4);
            _gPleDummy16 = _vk.Alloc(16);
            _gPleDummy16.Zero();
            _pleGpuLayers = new PleGpuLayer[_pleProcessor.PleLayerCount];
        }

        if (_qsaIndexers != null)
        {
            int cap = Math.Max(64, _maxSeq);
            _gSelectedIds = _vk.Alloc((long)cap * 4);
            _qsaSelectedUints = new uint[cap];
            _qsaNormX = new float[_dim];
            _gQsaSavedNorm = _vk.Alloc((long)_qsaCount * _dim * 4L);
            _gQsaCopySet = _vk.MakeSet(_kCopy, _gNorm, _gQsaSavedNorm);
            _qsaSavedNormHost = new float[_qsaCount * _dim];
        }
    }

    private void AllocateQwen4ExpBatchBuffers()
    {
        if (_hasHc)
        {
            _bHcR = _vk.Alloc((long)_batchMax * _hcDim * 4L);
            _bHcXn = _vk.AllocDeviceOnly((long)_batchMax * _hcDim * 4L);
            _bHcLo = _vk.AllocDeviceOnly((long)_batchMax * _hcLowRank * 4L);
            _bHcUp = _vk.AllocDeviceOnly((long)_batchMax * _hcDim * 4L);
            _bHcInject = _vk.AllocDeviceOnly((long)_batchMax * _hcCount * 4L);
            _bHcBroadcastSet = _vk.MakeSet(_kHcBroadcast!, _bX!, _bHcR);
            _bHcScaleSiluSet = _vk.MakeSet(_kHcScaleSilu!, _bHcLo);
            _bHcGateMeanSet = _vk.MakeSet(_kHcGateMean!, _bHcXn, _bHcUp, _bNorm!);
            _bHcWriteSet = _vk.MakeSet(_kHcWrite!, _bHcR, _bProj!, _bHcInject);
            _bCopyBHcRToGHcR = _vk.MakeSet(_kCopy, _bHcR, _gHcR!);
        }

        if (_pleProcessor != null)
        {
            int count = _hasHc ? _hcDim : _dim;
            _bPleHostR = new float[_batchMax * count];
            _plePrefetcher = new PleChunkPrefetcher(_batchMax, _pleEmbDim, _enableAsyncPle);
            if (_pleGpuLayers != null)
            {
                int pleHc = Math.Max(1, _hcCount);
                int pleHcDim = pleHc * _dim;
                _bPleEmbGpu = _vk.Alloc((long)_batchMax * _pleEmbDim * 4L);
                _bPleKey = _vk.AllocDeviceOnly((long)_batchMax * pleHcDim * 4L);
                _bPleVal = _vk.AllocDeviceOnly((long)_batchMax * _dim * 4L);
                _bPleGated = _vk.AllocDeviceOnly((long)_batchMax * pleHcDim * 4L);
                _bPleNormOut = _vk.AllocDeviceOnly((long)_batchMax * pleHcDim * 4L);
            }
        }

        if (_qsaIndexers != null)
        {
            _bQsaSavedNorm = _vk.Alloc((long)_qsaCount * _batchMax * _dim * 4L);
            _bQsaCopySet = _vk.MakeSet(_kCopy, _bNorm!, _bQsaSavedNorm);
            _bQsaSavedNormHost = new float[_qsaCount * _batchMax * _dim];
            _bQsaNormSingleHost = new float[_batchMax * _dim];
            _bCopyBQToGQ = _vk.MakeSet(_kCopy, _bQ!, _gQ!);
            _bCopyBGateToGGate = _vk.MakeSet(_kCopy, _bGate!, _gGate!);
            _bCopyGAttnOutToBAttnOut = _vk.MakeSet(_kCopy, _gAttnOut!, _bAttnOut!);
        }
    }

    private Op Sigmul(VulkanCompute.GBuf gate, VulkanCompute.GBuf up, VulkanCompute.GBuf o, int n) => new()
    {
        Name = "sigmul",
        K = _kSigMul!,
        Set = _vk.MakeSet(_kSigMul!, gate, up, o),
        Push = new uint[] { (uint)n },
        Gx = (uint)((n + 255) / 256)
    };

    private Op Copy(VulkanCompute.GBuf src, VulkanCompute.GBuf dst, int count, int srcOff = 0, int dstOff = 0) => new()
    {
        Name = "copy",
        K = _kCopy,
        Set = _vk.MakeSet(_kCopy, src, dst),
        Push = new uint[] { (uint)count, (uint)srcOff, (uint)dstOff },
        Gx = (uint)((count + 255) / 256)
    };

    private void AddHcBroadcast(List<Op> list, VulkanCompute.GBuf srcX)
    {
        list.Add(new Op
        {
            Name = "hc_bcast",
            K = _kHcBroadcast!,
            Set = _vk.MakeSet(_kHcBroadcast!, srcX, _gHcR!),
            Push = new uint[] { (uint)_hcCount, (uint)_dim },
            Gx = (uint)((_hcDim + 255) / 256)
        });
    }

    private void AddHcReadOps(
        List<Op> list,
        VulkanCompute.GBuf? normW,
        Mat downW,
        Mat upW,
        Mat? injectW,
        VulkanCompute.GBuf mixedOut)
    {
        float invHc = 1.0f / _hcCount;
        list.Add(new Op
        {
            Name = "hc_rms",
            K = _kHcStreamRms!,
            Set = _vk.MakeSet(_kHcStreamRms!, _gHcR!, normW ?? _gDummyHcNorm!, _gHcXn!),
            Push = new uint[] { (uint)_dim, (uint)_hcCount, VulkanCompute.F(_w.RmsNormEps), normW != null ? 1u : 0u },
            Gx = (uint)_hcCount
        });
        AddMv(list, downW, _gHcXn!, _gHcLo!);
        list.Add(new Op
        {
            Name = "hc_silu",
            K = _kHcScaleSilu!,
            Set = _vk.MakeSet(_kHcScaleSilu!, _gHcLo!),
            Push = new uint[] { (uint)_hcLowRank, VulkanCompute.F(invHc) },
            Gx = (uint)((_hcLowRank + 255) / 256)
        });
        AddMv(list, upW, _gHcLo!, _gHcUp!);
        list.Add(new Op
        {
            Name = "hc_mean",
            K = _kHcGateMean!,
            Set = _vk.MakeSet(_kHcGateMean!, _gHcXn!, _gHcUp!, mixedOut),
            Push = new uint[] { (uint)_hcCount, (uint)_dim, VulkanCompute.F(invHc) },
            Gx = (uint)((_dim + 255) / 256)
        });
        if (injectW != null)
        {
            AddMv(list, injectW, _gHcXn!, _gHcInject!);
        }
    }

    private Op HcWrite(VulkanCompute.GBuf subOut) => new()
    {
        Name = "hc_write",
        K = _kHcWrite!,
        Set = _vk.MakeSet(_kHcWrite!, _gHcR!, subOut, _gHcInject!),
        Push = new uint[] { (uint)_hcCount, (uint)_dim, VulkanCompute.F(1.0f / _hcCount) },
        Gx = (uint)((_dim + 255) / 256)
    };

    private HcLayerMats UploadHcLayerMats(LayerWeights l)
    {
        if (!_hasHc || !l.HasHyperConnections)
        {
            return new HcLayerMats
            {
                AttnNorm = null,
                FfnNorm = null,
                AttnDown = null,
                AttnUp = null,
                AttnInject = null,
                FfnDown = null,
                FfnUp = null,
                FfnInject = null
            };
        }

        return new HcLayerMats
        {
            AttnNorm = l.HcAttnNormWeight != null ? UploadF32(l.HcAttnNormWeight, _hcDim) : null,
            FfnNorm = l.HcFfnNormWeight != null ? UploadF32(l.HcFfnNormWeight, _hcDim) : null,
            AttnDown = UploadMat(l.HcAttnDownWeight, l.HcAttnDownType, _hcDim, _hcLowRank),
            AttnUp = UploadMat(l.HcAttnUpWeight, l.HcAttnUpType, _hcLowRank, _hcDim),
            AttnInject = l.HcAttnInjectWeight != null ? UploadMat(l.HcAttnInjectWeight, l.HcAttnInjectType, _hcDim, _hcCount) : null,
            FfnDown = UploadMat(l.HcFfnDownWeight, l.HcFfnDownType, _hcDim, _hcLowRank),
            FfnUp = UploadMat(l.HcFfnUpWeight, l.HcFfnUpType, _hcLowRank, _hcDim),
            FfnInject = l.HcFfnInjectWeight != null ? UploadMat(l.HcFfnInjectWeight, l.HcFfnInjectType, _hcDim, _hcCount) : null,
        };
    }

    private Mat UploadPleMat(byte* p, GgufType type, int k, int n)
    {
        if (GgufTypes.IsTrellis(type) || IsKernelType(type))
        {
            return UploadMat(p, type, k, n);
        }
        return new Mat(UploadSmallMatrixAsF32(p, type, k, n), GgufType.F32, k, n);
    }

    private void AddPleLayerOps(int layerIdx, List<Op> list)
    {
        if (_pleProcessor == null || _pleSlotMap == null) return;
        int slot = _pleSlotMap[layerIdx];
        if (slot < 0) return;

        if (_pleGpuLayers == null)
        {
            list.Add(new Op { Name = "ple_host", PleLayer = layerIdx });
            return;
        }

        var l = _w.Layers[layerIdx];
        int pleHc = Math.Max(1, _hcCount);
        int pleHcDim = pleHc * _dim;
        var keyMat = UploadPleMat(l.PleKeyWeight, l.PleKeyType, _pleEmbDim, pleHcDim);
        var valMat = UploadPleMat(l.PleValueWeight, l.PleValueType, _pleEmbDim, _dim);
        uint flags = 0u;
        var normKey = _gPleDummy16!;
        if (l.PleNormKeyWeight != null) { normKey = UploadF32(l.PleNormKeyWeight, pleHcDim); flags |= 1u; }
        var normQuery = _gPleDummy16!;
        if (l.PleNormQueryWeight != null) { normQuery = UploadF32(l.PleNormQueryWeight, pleHcDim); flags |= 2u; }
        var normConv = _gPleDummy16!;
        if (l.PleNormConvWeight != null) { normConv = UploadF32(l.PleNormConvWeight, pleHcDim); flags |= 4u; }

        int convKernel = _w.PleHashConfig != null ? Math.Max(1, _w.PleHashConfig.ConvKernel) : 4;
        int ngramSize = _w.PleHashConfig != null ? Math.Max(1, _w.PleHashConfig.NgramSize) : 1;
        int histSlots = _pleProcessor.HistorySlots;
        uint hasConvW = 0u;
        var convW = _gPleDummy16!;
        if (l.PleConv1dWeight != null)
        {
            convW = UploadF32(l.PleConv1dWeight, (long)pleHcDim * convKernel);
            hasConvW = 1u;
        }
        var hist = _vk.Alloc(Math.Max(1L, (long)histSlots * pleHcDim) * 4L);
        hist.Zero();

        _pleGpuLayers[slot] = new PleGpuLayer
        {
            KeyMat = keyMat,
            ValMat = valMat,
            NormKey = normKey,
            NormQuery = normQuery,
            NormConv = normConv,
            ConvW = convW,
            Hist = hist,
            Flags = flags,
            HasConvW = hasConvW
        };

        if (keyMat.Type == GgufType.F32 && keyMat.Trellis == null)
            list.Add(MvF32(keyMat.Buf!, keyMat.K, keyMat.N, _gPleEmb!, _gPleKey!));
        else
            AddMv(list, keyMat, _gPleEmb!, _gPleKey!);

        if (valMat.Type == GgufType.F32 && valMat.Trellis == null)
            list.Add(MvF32(valMat.Buf!, valMat.K, valMat.N, _gPleEmb!, _gPleVal!));
        else
            AddMv(list, valMat, _gPleEmb!, _gPleVal!);

        var rBuf = _hasHc ? _gHcR! : _gX;
        list.Add(new Op
        {
            Name = "ple_gate_norm",
            K = _kPleGateNorm!,
            Set = _vk.MakeSet(_kPleGateNorm!, rBuf, _gPleKey!, _gPleVal!, normKey, normQuery, normConv, _gPleGated!, _gPleNormOut!),
            Push = new uint[] { (uint)_dim, (uint)pleHc, VulkanCompute.F(_w.RmsNormEps), flags },
            Gx = (uint)pleHc,
            Gy = 1u
        });
        list.Add(new Op
        {
            Name = "ple_conv_update",
            K = _kPleConvUpdate!,
            Set = _vk.MakeSet(_kPleConvUpdate!, rBuf, _gPleGated!, _gPleNormOut!, convW, hist),
            Push = new uint[] { (uint)pleHcDim, 1u, (uint)convKernel, (uint)ngramSize, (uint)histSlots, hasConvW, 0u },
            Gx = (uint)((pleHcDim + 255) / 256)
        });
    }

    private void MakePleBatchSets(int layerIdx)
    {
        if (_pleGpuLayers == null || _pleSlotMap == null) return;
        int slot = _pleSlotMap[layerIdx];
        if (slot < 0) return;

        var pl = _pleGpuLayers[slot];
        if (pl.KeyMat.Type == GgufType.F32 && pl.KeyMat.Trellis == null)
            pl.BKeySet = _vk.MakeSet(_kF32Mm, pl.KeyMat.Buf!, _bPleEmbGpu!, _bPleKey!);
        else
            MakeBatchMatSets(pl.KeyMat, _bPleEmbGpu!, _bPleKey!, out pl.BKeySet, out pl.BKeyTrl);

        if (pl.ValMat.Type == GgufType.F32 && pl.ValMat.Trellis == null)
            pl.BValSet = _vk.MakeSet(_kF32Mm, pl.ValMat.Buf!, _bPleEmbGpu!, _bPleVal!);
        else
            MakeBatchMatSets(pl.ValMat, _bPleEmbGpu!, _bPleVal!, out pl.BValSet, out pl.BValTrl);

        var bRBuf = _hasHc ? _bHcR! : _bX!;
        pl.BGateNormSet = _vk.MakeSet(_kPleGateNorm!, bRBuf, _bPleKey!, _bPleVal!, pl.NormKey, pl.NormQuery, pl.NormConv, _bPleGated!, _bPleNormOut!);
        pl.BConvUpdateSet = _vk.MakeSet(_kPleConvUpdate!, bRBuf, _bPleGated!, _bPleNormOut!, pl.ConvW, pl.Hist);
    }

    private void PreparePleGpuEmbeddingForToken()
    {
        if (_pleGpuLayers == null || _pleProcessor == null) return;
        if (_activePleTicket.IsValid && _pleTable != null)
        {
            _pleTable.Collect(_activePleTicket, new Span<float>(_pleEmbBuf, _pleEmbDim));
            _activePleTicket = default;
            _pleEmbReadyForToken = true;
        }
        else if (!_pleEmbReadyForToken)
        {
            new Span<float>(_pleEmbBuf, _pleEmbDim).Clear();
            _pleEmbReadyForToken = true;
        }
        _gPleEmb!.UploadFrom(_pleEmbBuf, (long)_pleEmbDim * sizeof(float));
    }

    internal void BeginPleBatchPrefill() => InvalidateAndDrainPlePrefetch();

    internal void EndPleBatchPrefill() => InvalidateAndDrainPlePrefetch();

    private void InvalidateAndDrainPlePrefetch()
    {
        _plePrefetcher?.InvalidateAndDrain();
        _hostPlePreparedForChunk = false;
        _hostPlePreparedCount = 0;
    }

    private void PreparePleGpuBatchEmbeddings(ReadOnlySpan<int> chunkTokens)
        => PreparePleGpuBatchEmbeddings(chunkTokens, ReadOnlySpan<int>.Empty);

    internal void PreparePleGpuBatchEmbeddings(ReadOnlySpan<int> chunkTokens, ReadOnlySpan<int> nextChunkTokens)
    {
        if (_pleProcessor == null || _plePrefetcher == null) return;
        int b = chunkTokens.Length;
        _plePrefetcher.PrepareChunk(_pleTable, _pleProcessor.PreviousTokens, chunkTokens, nextChunkTokens);
        _hostPlePreparedForChunk = true;
        _hostPlePreparedCount = b;
        if (_pleGpuLayers != null && b > 0)
        {
            _bPleEmbGpu!.UploadFrom(_plePrefetcher.ActiveBuffer, (long)b * _pleEmbDim * sizeof(float));
        }
    }

    private void DispatchPleGpuBatchStep(int layerIdx, int b, bool captureVerifySnaps = false, bool captureLastSlot = false)
    {
        if (_pleGpuLayers == null || _pleProcessor == null || _pleSlotMap == null) return;
        int slot = _pleSlotMap[layerIdx];
        if (slot < 0) return;

        var pl = _pleGpuLayers[slot];
        int pleHc = Math.Max(1, _hcCount);
        int pleHcDim = pleHc * _dim;
        int convKernel = _w.PleHashConfig != null ? Math.Max(1, _w.PleHashConfig.ConvKernel) : 4;
        int ngramSize = _w.PleHashConfig != null ? Math.Max(1, _w.PleHashConfig.NgramSize) : 1;
        int histSlots = _pleProcessor.HistorySlots;
        uint gyB16 = (uint)((b + 15) / 16);

        if (pl.KeyMat.Type == GgufType.F32 && pl.KeyMat.Trellis == null)
            _vk.Dispatch(_kF32Mm, pl.BKeySet, new uint[] { (uint)pl.KeyMat.K, (uint)pl.KeyMat.N, (uint)b }, (uint)((pl.KeyMat.N + 3) / 4), gyB16);
        else
            DispatchMatBatch(pl.KeyMat, pl.BKeySet, pl.BKeyTrl, b);

        if (pl.ValMat.Type == GgufType.F32 && pl.ValMat.Trellis == null)
            _vk.Dispatch(_kF32Mm, pl.BValSet, new uint[] { (uint)pl.ValMat.K, (uint)pl.ValMat.N, (uint)b }, (uint)((pl.ValMat.N + 3) / 4), gyB16);
        else
            DispatchMatBatch(pl.ValMat, pl.BValSet, pl.BValTrl, b);

        _vk.Dispatch(_kPleGateNorm!, pl.BGateNormSet, new uint[] { (uint)_dim, (uint)pleHc, VulkanCompute.F(_w.RmsNormEps), pl.Flags }, (uint)pleHc, (uint)b);
        if (captureVerifySnaps && b > 1 && _verifyPleHistSlots != null)
        {
            for (int t = 0; t < b; t++)
            {
                _vk.Dispatch(_kPleConvUpdate!, pl.BConvUpdateSet, new uint[] { (uint)pleHcDim, 1u, (uint)convKernel, (uint)ngramSize, (uint)histSlots, pl.HasConvW, (uint)t }, (uint)((pleHcDim + 255) / 256));
                if (t < b - 1 || captureLastSlot)
                {
                    _vk.CopyBuffer(pl.Hist, _verifyPleHistSlots[t][slot]);
                }
            }
        }
        else
        {
            _vk.Dispatch(_kPleConvUpdate!, pl.BConvUpdateSet, new uint[] { (uint)pleHcDim, (uint)b, (uint)convKernel, (uint)ngramSize, (uint)histSlots, pl.HasConvW, 0u }, (uint)((pleHcDim + 255) / 256));
        }
    }

    private void BeginPleForToken(int token)
    {
        _pleEmbReadyForToken = false;
        if (_pleProcessor == null)
        {
            _activePleTicket = default;
            return;
        }
        _activePleTicket = _pleTable != null
            ? _pleTable.IssueToken(token, _pleProcessor.PreviousTokens)
            : default;
    }

    private void EndPleForToken(int token)
    {
        _pleProcessor?.PushToken(token);
        _activePleTicket = default;
        _pleEmbReadyForToken = false;
    }

    private void ExecutePleHostStep(int layerIdx)
    {
        if (_pleProcessor == null || _pleSlotMap == null) return;
        int slot = _pleSlotMap[layerIdx];
        if (slot < 0) return;

        var resBuf = _hasHc ? _gHcR! : _gX;
        int count = _hasHc ? _hcDim : _dim;
        long bytes = (long)count * sizeof(float);

        fixed (float* pR = _pleHostR!)
        {
            resBuf.DownloadTo(pR, bytes);
            if (_activePleTicket.IsValid && _pleTable != null)
            {
                _pleTable.Collect(_activePleTicket, new Span<float>(_pleEmbBuf, _pleEmbDim));
                _activePleTicket = default;
                _pleEmbReadyForToken = true;
            }
            else if (!_pleEmbReadyForToken)
            {
                new Span<float>(_pleEmbBuf, _pleEmbDim).Clear();
                _pleEmbReadyForToken = true;
            }

            var layer = _w.Layers[layerIdx];
            var pleWeights = new PleLayerWeights
            {
                PleKeyType = layer.PleKeyType,
                PleKeyWeight = layer.PleKeyWeight,
                PleValueType = layer.PleValueType,
                PleValueWeight = layer.PleValueWeight,
                PleNormKey = layer.PleNormKeyWeight,
                PleNormQuery = layer.PleNormQueryWeight,
                PleNormConv = layer.PleNormConvWeight,
                PleConv1dWeight = layer.PleConv1dWeight
            };
            _pleProcessor.ExecuteToken(slot, pR, _pleEmbBuf, pleWeights);
            resBuf.UploadFrom(pR, bytes);
        }
    }

    private void ExecutePleHostBatchStep(int layerIdx, ReadOnlySpan<int> chunkTokens, ref bool pleEmbsPrepared)
    {
        if (_pleProcessor == null || _pleSlotMap == null || _plePrefetcher == null) return;
        int slot = _pleSlotMap[layerIdx];
        if (slot < 0) return;

        int b = chunkTokens.Length;
        if (!pleEmbsPrepared)
        {
            pleEmbsPrepared = true;
            if (!(_hostPlePreparedForChunk && _hostPlePreparedCount == b))
            {
                _plePrefetcher.PrepareChunk(_pleTable, _pleProcessor.PreviousTokens, chunkTokens, ReadOnlySpan<int>.Empty);
                _hostPlePreparedForChunk = true;
                _hostPlePreparedCount = b;
            }
        }

        float* embBase = _plePrefetcher.ActiveBuffer;
        var resBuf = _hasHc ? _bHcR! : _bX!;
        int count = _hasHc ? _hcDim : _dim;
        long bytes = (long)b * count * sizeof(float);
        var layer = _w.Layers[layerIdx];
        var pleWeights = new PleLayerWeights
        {
            PleKeyType = layer.PleKeyType,
            PleKeyWeight = layer.PleKeyWeight,
            PleValueType = layer.PleValueType,
            PleValueWeight = layer.PleValueWeight,
            PleNormKey = layer.PleNormKeyWeight,
            PleNormQuery = layer.PleNormQueryWeight,
            PleNormConv = layer.PleNormConvWeight,
            PleConv1dWeight = layer.PleConv1dWeight
        };

        fixed (float* pR = _bPleHostR!)
        {
            resBuf.DownloadTo(pR, bytes);
            for (int t = 0; t < b; t++)
            {
                _pleProcessor.ExecuteToken(slot, pR + (long)t * count, embBase + (long)t * _pleEmbDim, pleWeights);
            }
            resBuf.UploadFrom(pR, bytes);
        }
    }

    private void CapturePlePrevTokenSnapshotsAndPush(ReadOnlySpan<int> chunkTokens, bool captureVerifySnaps, bool captureLastSlot)
    {
        _hostPlePreparedForChunk = false;
        _hostPlePreparedCount = 0;
        if (_pleProcessor == null) return;
        for (int t = 0; t < chunkTokens.Length; t++)
        {
            _pleProcessor.PushToken(chunkTokens[t]);
            if (captureVerifySnaps && _verifyPlePrevTokenSlots != null && (t < chunkTokens.Length - 1 || captureLastSlot))
            {
                _pleProcessor.SavePreviousTokens(_verifyPlePrevTokenSlots[t]);
            }
        }
    }

    private void PushPleBatchTokens(ReadOnlySpan<int> chunkTokens)
        => CapturePlePrevTokenSnapshotsAndPush(chunkTokens, captureVerifySnaps: false, captureLastSlot: false);

    private bool TryEnqueueDeferredQsa(int layerIdx, int pos, Op denseOp)
    {
        var qsa = _qsaIndexers?[layerIdx];
        if (qsa == null || (pos + 1) > qsa.MaxSelectionWidth)
        {
            return false;
        }

        int qSlot = _qsaLayerSlots![layerIdx];
        _vk.Dispatch(_kCopy, _gQsaCopySet, new uint[] { (uint)_dim, 0u, (uint)(qSlot * _dim) }, (uint)((_dim + 255) / 256));
        _pendingQsaDecodeSlots.Add((layerIdx, qSlot, pos));
        denseOp.Push[0] = (uint)(pos + 1);
        _vk.Dispatch(denseOp.K, denseOp.Set, denseOp.Push, denseOp.Gx, denseOp.Gy);
        return true;
    }

    private void FlushDeferredQsaKeys()
    {
        if (_pendingQsaDecodeSlots.Count == 0 || _qsaIndexers == null || _gQsaSavedNorm == null) return;

        fixed (float* pSaved = _qsaSavedNormHost!)
        {
            _gQsaSavedNorm.DownloadTo(pSaved, (long)_qsaCount * _dim * sizeof(float));
            for (int i = 0; i < _pendingQsaDecodeSlots.Count; i++)
            {
                var (layerIdx, qSlot, pos) = _pendingQsaDecodeSlots[i];
                var qsa = _qsaIndexers[layerIdx]!;
                var l = _w.Layers[layerIdx];
                var qsaWeights = new QsaIndexerWeights
                {
                    QProjType = l.IndexerQProjType,
                    QProjWeight = l.IndexerQProjWeight,
                    KProjType = l.IndexerKProjType,
                    KProjWeight = l.IndexerKProjWeight,
                    QNormWeight = l.IndexerQNormWeight,
                    KNormWeight = l.IndexerKNormWeight
                };
                qsa.RecordKeyAndSelect(pos, pSaved + (long)qSlot * _dim, in qsaWeights, out _, out _);
            }
        }
        _pendingQsaDecodeSlots.Clear();
    }

    private void FlushDeferredBatchQsaKeys(bool captureVerifySnaps = false, bool captureLastSlot = false)
    {
        if (_pendingBatchQsaSlots.Count == 0 || _qsaIndexers == null || _bQsaSavedNorm == null) return;

        fixed (float* pSaved = _bQsaSavedNormHost!)
        {
            _bQsaSavedNorm.DownloadTo(pSaved, (long)_qsaCount * _batchMax * _dim * sizeof(float));
            for (int i = 0; i < _pendingBatchQsaSlots.Count; i++)
            {
                var (layerIdx, qSlot, startPos, count) = _pendingBatchQsaSlots[i];
                var qsa = _qsaIndexers[layerIdx]!;
                var l = _w.Layers[layerIdx];
                var qsaWeights = new QsaIndexerWeights
                {
                    QProjType = l.IndexerQProjType,
                    QProjWeight = l.IndexerQProjWeight,
                    KProjType = l.IndexerKProjType,
                    KProjWeight = l.IndexerKProjWeight,
                    QNormWeight = l.IndexerQNormWeight,
                    KNormWeight = l.IndexerKNormWeight
                };
                float* slotBase = pSaved + (long)qSlot * _batchMax * _dim;
                for (int t = 0; t < count; t++)
                {
                    qsa.RecordKeyAndSelect(startPos + t, slotBase + (long)t * _dim, in qsaWeights, out _, out _);
                    if (captureVerifySnaps && _verifyQsaSlots != null && (t < count - 1 || captureLastSlot))
                    {
                        qsa.SaveState(_verifyQsaSlots[t][qSlot]);
                    }
                }
            }
        }
        _pendingBatchQsaSlots.Clear();
    }

    private Op SelectQsaDecodeOp(int layerIdx, int pos, Op denseOp, Op sparseOp)
    {
        var qsa = _qsaIndexers?[layerIdx];
        if (qsa == null)
        {
            denseOp.Push[0] = (uint)(pos + 1);
            return denseOp;
        }

        fixed (float* pNorm = _qsaNormX!)
        {
            _gNorm.DownloadTo(pNorm, (long)_dim * sizeof(float));
            return SelectQsaDecodeFromHostNorm(layerIdx, pos, pNorm, denseOp, sparseOp);
        }
    }

    private Op SelectQsaDecodeFromHostNorm(int layerIdx, int pos, float* pNorm, Op denseOp, Op sparseOp)
    {
        var qsa = _qsaIndexers?[layerIdx];
        if (qsa == null)
        {
            denseOp.Push[0] = (uint)(pos + 1);
            return denseOp;
        }

        var l = _w.Layers[layerIdx];
        var qsaWeights = new QsaIndexerWeights
        {
            QProjType = l.IndexerQProjType,
            QProjWeight = l.IndexerQProjWeight,
            KProjType = l.IndexerKProjType,
            KProjWeight = l.IndexerKProjWeight,
            QNormWeight = l.IndexerQNormWeight,
            KNormWeight = l.IndexerKNormWeight
        };

        qsa.RecordKeyAndSelect(pos, pNorm, in qsaWeights, out int* selectedIds, out int kvCount);

        if (kvCount <= 0 || kvCount == pos + 1)
        {
            denseOp.Push[0] = (uint)(pos + 1);
            return denseOp;
        }

        int copyCount = Math.Min(kvCount, _qsaSelectedUints!.Length);
        for (int i = 0; i < copyCount; i++)
        {
            _qsaSelectedUints[i] = (uint)selectedIds[i];
        }
        fixed (uint* pSel = _qsaSelectedUints)
        {
            _gSelectedIds!.UploadFrom(pSel, (long)copyCount * sizeof(uint));
        }
        sparseOp.Push[0] = (uint)copyCount;
        return sparseOp;
    }

    private void ResetQwen4ExpState()
    {
        InvalidateAndDrainPlePrefetch();
        _pleProcessor?.Reset();
        if (_pleGpuLayers != null)
        {
            for (int i = 0; i < _pleGpuLayers.Length; i++)
            {
                _pleGpuLayers[i]?.Hist.Zero();
            }
        }
        if (_qsaIndexers != null)
        {
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                _qsaIndexers[i]?.Reset();
            }
        }
        _activePleTicket = default;
        _pleEmbReadyForToken = false;
        _pendingQsaDecodeSlots.Clear();
        _pendingBatchQsaSlots.Clear();
    }

    private void DisposeQwen4Exp()
    {
        _plePrefetcher?.Dispose();
        _plePrefetcher = null;
        _pleTable?.Dispose();
        _pleTable = null;
        _pleProcessor?.Dispose();
        _pleProcessor = null;
        if (_pleEmbBuf != null)
        {
            NativeMemory.Free(_pleEmbBuf);
            _pleEmbBuf = null;
        }
        if (_qsaIndexers != null)
        {
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                _qsaIndexers[i]?.Dispose();
                _qsaIndexers[i] = null;
            }
        }
    }
}

/// <summary>
/// Double-buffered asynchronous PLE Engram table prefetcher that overlaps the next prefill
/// chunk's <see cref="DirectIoNgramTable"/> gather into a secondary host buffer while the GPU
/// executes the current chunk, with deterministic predecessor state tracking and rollback invalidation.
/// </summary>
internal sealed unsafe class PleChunkPrefetcher : IDisposable
{
    private readonly int _maxBatch;
    private readonly int _pleEmbDim;
    private readonly bool _asyncEnabled;
    private float* _activeBuf;
    private float* _prefetchBuf;

    private Task? _prefetchTask;
    private int[] _prefetchTokens = Array.Empty<int>();
    private int _prefetchTokenCount;
    private int[] _prefetchExpectedPrev = Array.Empty<int>();
    private int _prefetchPrevCount;
    private bool _prefetchReady;
    private int[]? _syncRolling;
    private int[]? _asyncRolling;
    private PleLookupTicket[]? _syncTickets;
    private PleLookupTicket[]? _asyncTickets;
    private bool _disposed;

    public PleChunkPrefetcher(int maxBatch, int pleEmbDim, bool? asyncEnabledOverride = null)
    {
        if (maxBatch <= 0) throw new ArgumentOutOfRangeException(nameof(maxBatch));
        if (pleEmbDim <= 0) throw new ArgumentOutOfRangeException(nameof(pleEmbDim));

        _maxBatch = maxBatch;
        _pleEmbDim = pleEmbDim;
        _asyncEnabled = asyncEnabledOverride
            ?? !string.Equals(Environment.GetEnvironmentVariable("GLACIER_PLE_ASYNC"), "0", StringComparison.Ordinal);

        nuint bytes = (nuint)((long)maxBatch * pleEmbDim * sizeof(float));
        _activeBuf = (float*)NativeMemory.AllocZeroed(bytes);
        _prefetchBuf = (float*)NativeMemory.AllocZeroed(bytes);
    }

    public float* ActiveBuffer => _activeBuf;
    public float* PrefetchBuffer => _prefetchBuf;
    public bool AsyncEnabled => _asyncEnabled;
    public long PrefetchHits { get; private set; }
    public long PrefetchMisses { get; private set; }

    public void PrepareChunk(
        DirectIoNgramTable? table,
        ReadOnlySpan<int> currentPrevTokens,
        ReadOnlySpan<int> chunkTokens,
        ReadOnlySpan<int> nextChunkTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (chunkTokens.Length > _maxBatch)
            throw new ArgumentOutOfRangeException(nameof(chunkTokens), $"Chunk length {chunkTokens.Length} exceeds maxBatch {_maxBatch}.");
        if (nextChunkTokens.Length > _maxBatch)
            throw new ArgumentOutOfRangeException(nameof(nextChunkTokens), $"Next chunk length {nextChunkTokens.Length} exceeds maxBatch {_maxBatch}.");

        DrainTask();

        bool hit = _prefetchReady
            && _prefetchTokenCount == chunkTokens.Length
            && _prefetchPrevCount == currentPrevTokens.Length
            && _prefetchTokens.AsSpan(0, chunkTokens.Length).SequenceEqual(chunkTokens)
            && _prefetchExpectedPrev.AsSpan(0, _prefetchPrevCount).SequenceEqual(currentPrevTokens);

        if (hit)
        {
            float* tmp = _activeBuf;
            _activeBuf = _prefetchBuf;
            _prefetchBuf = tmp;
            _prefetchReady = false;
            _prefetchTokenCount = 0;
            _prefetchPrevCount = 0;
            PrefetchHits++;
        }
        else
        {
            _prefetchReady = false;
            _prefetchTokenCount = 0;
            _prefetchPrevCount = 0;
            PrefetchMisses++;
            ComputeChunkEmbeddings(table, currentPrevTokens, chunkTokens, _activeBuf, _pleEmbDim, ref _syncRolling, ref _syncTickets);
        }

        if (_asyncEnabled && table != null && !nextChunkTokens.IsEmpty)
        {
            int prevLen = currentPrevTokens.Length;
            if (_prefetchExpectedPrev.Length < prevLen)
                _prefetchExpectedPrev = new int[prevLen];
            PleLayerProcessor.ComputePrevWindowAfterSteps(
                currentPrevTokens,
                chunkTokens,
                chunkTokens.Length,
                _prefetchExpectedPrev.AsSpan(0, prevLen));
            _prefetchPrevCount = prevLen;

            int nextLen = nextChunkTokens.Length;
            if (_prefetchTokens.Length < nextLen)
                _prefetchTokens = new int[nextLen];
            nextChunkTokens.CopyTo(_prefetchTokens);
            _prefetchTokenCount = nextLen;

            nint dstAddr = (nint)_prefetchBuf;
            int embDim = _pleEmbDim;
            _prefetchReady = true;
            _prefetchTask = Task.Run(() =>
            {
                ComputeChunkEmbeddings(
                    table,
                    _prefetchExpectedPrev.AsSpan(0, prevLen),
                    _prefetchTokens.AsSpan(0, nextLen),
                    (float*)dstAddr,
                    embDim,
                    ref _asyncRolling,
                    ref _asyncTickets);
            });
        }
    }

    public void InvalidateAndDrain()
    {
        try
        {
            DrainTask();
        }
        finally
        {
            _prefetchReady = false;
            _prefetchTokenCount = 0;
            _prefetchPrevCount = 0;
        }
    }

    public static void ComputeChunkEmbeddings(
        DirectIoNgramTable? table,
        ReadOnlySpan<int> initialPrevTokens,
        ReadOnlySpan<int> chunkTokens,
        float* destination,
        int pleEmbDim,
        ref int[]? rollingScratch,
        ref PleLookupTicket[]? ticketScratch)
    {
        int b = chunkTokens.Length;
        if (b == 0) return;

        if (table == null)
        {
            new Span<float>(destination, checked(b * pleEmbDim)).Clear();
            return;
        }

        int prevCount = initialPrevTokens.Length;
        int neededRolling = prevCount + b;
        if (rollingScratch == null || rollingScratch.Length < neededRolling)
            rollingScratch = new int[neededRolling];

        initialPrevTokens.CopyTo(rollingScratch);
        chunkTokens.CopyTo(rollingScratch.AsSpan(prevCount));

        const int WaveSize = 32;
        if (ticketScratch == null || ticketScratch.Length < WaveSize)
            ticketScratch = new PleLookupTicket[WaveSize];

        for (int baseT = 0; baseT < b; baseT += WaveSize)
        {
            int waveCount = Math.Min(WaveSize, b - baseT);
            for (int i = 0; i < waveCount; i++)
            {
                int t = baseT + i;
                ticketScratch[i] = table.IssueToken(chunkTokens[t], rollingScratch.AsSpan(t, prevCount));
            }
            for (int i = 0; i < waveCount; i++)
            {
                int t = baseT + i;
                table.Collect(ticketScratch[i], new Span<float>(destination + (long)t * pleEmbDim, pleEmbDim));
                ticketScratch[i] = default;
            }
        }
    }

    private void DrainTask()
    {
        if (_prefetchTask != null)
        {
            try
            {
                _prefetchTask.GetAwaiter().GetResult();
            }
            finally
            {
                _prefetchTask = null;
            }
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            InvalidateAndDrain();
        }
        catch
        {
            // Ensure native buffers are released even if an in-flight prefetch faulted.
        }
        if (_activeBuf != null)
        {
            NativeMemory.Free(_activeBuf);
            _activeBuf = null;
        }
        if (_prefetchBuf != null)
        {
            NativeMemory.Free(_prefetchBuf);
            _prefetchBuf = null;
        }
    }
}
