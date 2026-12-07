#if !ANDROID
namespace Glacier.Inference.Gpu.D3D12;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Hardware;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Scheduling;
using Vortice.Direct3D12;

public sealed unsafe partial class Qwen3HybridD3D12Model : ID3D12Model, IHiddenStateSource
{
    private const ulong HostedSegmentTargetBytes = 64UL * 1024 * 1024;
    private const ulong HostedBatchReserveBytes = 128UL * 1024 * 1024;
    private const ulong SlotSubAlignmentBytes = 256UL;

    // ── qwen4exp Feature Flags & Dimensions ─────────────────────────────
    private bool _useSigmoidGdnGate;
    private bool _hasHc;
    private int _hcCount;
    private int _hcLowRank;
    private int _hcDim;

    // ── qwen4exp HLSL Root Signatures & PSOs ─────────────────────────────
    private ID3D12RootSignature? _sigHcBroadcastInit;
    private ID3D12PipelineState? _psoHcBroadcastInit;
    private ID3D12RootSignature? _sigHcStreamRmsNorm;
    private ID3D12PipelineState? _psoHcStreamRmsNorm;
    private ID3D12RootSignature? _sigHcScaleSilu;
    private ID3D12PipelineState? _psoHcScaleSilu;
    private ID3D12RootSignature? _sigHcGateMean;
    private ID3D12PipelineState? _psoHcGateMean;
    private ID3D12RootSignature? _sigHcWrite;
    private ID3D12PipelineState? _psoHcWrite;
    private ID3D12RootSignature? _sigSparseAttn;
    private ID3D12PipelineState? _psoSparseAttn;

    // ── Hyper-Connection Single & Batched Device/Staging Buffers ─────────
    private ID3D12Resource? _dHcR;
    private ID3D12Resource? _dHcXn;
    private ID3D12Resource? _dHcLo;
    private ID3D12Resource? _dHcUp;
    private ID3D12Resource? _dHcInject;
    private ID3D12Resource? _uploadHcR;
    private float* _pUploadHcR;
    private ID3D12Resource? _readbackHcR;
    private float* _pReadbackHcR;

    private ID3D12Resource? _dHcRBatch;
    private ID3D12Resource? _dHcXnBatch;
    private ID3D12Resource? _dHcLoBatch;
    private ID3D12Resource? _dHcUpBatch;
    private ID3D12Resource? _dHcInjectBatch;
    private ID3D12Resource? _uploadHcRBatch;
    private float* _pUploadHcRBatch;
    private ID3D12Resource? _readbackHcRBatch;
    private float* _pReadbackHcRBatch;
    private ID3D12Resource? _readbackNormXBatch;
    private float* _pReadbackNormXBatch;

    private ID3D12Resource? _dOutputHcNormWeight;
    private ID3D12Resource? _dOutputHcDownWeight;
    private GgufType _outputHcDownType;
    private ID3D12Resource? _dOutputHcUpWeight;
    private GgufType _outputHcUpType;

    // ── PLE (Per-Layer Embedding) Components ─────────────────────────────
    private PleLayerProcessor? _pleProcessor;
    private DirectIoNgramTable? _pleTable;
    private int[]? _pleSlotMap;
    private int _pleEmbDim;
    private float* _pleEmbBuf;
    private float* _pleEmbBatch;

    // ── QSA Sparse Attention Indexers ────────────────────────────────────
    private QsaSparseAttentionIndexer?[]? _qsaIndexers;
    private int[]? _qsaSnapshotOffsets;
    private ID3D12Resource? _dSelectedIds;
    private ID3D12Resource? _uploadSelectedIds;
    private uint* _pUploadSelectedIds;
    private int _selectedIdsCapacity;

    // ── Hosted MoE Segmented VRAM Pool & Co-Scheduling ───────────────────
    private readonly List<ID3D12Resource> _expertSegments = new();
    private int _slotsPerSegment;
    private int _hostedSlotCapacity;
    private int _hostedActiveSlots;
    private GpuResidentSlotManager? _slotManager;
    private ExpertRoutingProfile? _routingProfile;
    private BandwidthCoScheduler? _coScheduler;
    private ulong _maxAlignedSlotBytes;
    private ulong[]? _layerGateAlignedBytes;
    private ulong[]? _layerUpAlignedBytes;
    private ulong[]? _layerDownAlignedBytes;
    private GgufType[]? _layerGateGpuType;
    private GgufType[]? _layerUpGpuType;
    private GgufType[]? _layerDownGpuType;
    private bool[]? _layerHasFusedExps;
    private bool[]? _layerHasExpertBiases;
    private ID3D12Resource? _uploadExpertStaging;
    private byte* _pUploadExpertStaging;
    private int _stagingSlotCapacity;
    private ID3D12Resource? _readbackTopK;
    private byte* _pReadbackTopK;
    private long _gpuExpertHitCount;
    private long _gpuExpertTransferCount;
    private long _cpuExpertOverflowCount;
    private long _hostedMoeBatchSyncCount;

    // ── Chunk-Grouped Hosted MoE Pipelines, Buffers, & Scratch ──────────
    private ID3D12RootSignature? _sigMoeZeroBuffer;
    private ID3D12PipelineState? _psoMoeZeroBuffer;
    private ID3D12RootSignature? _sigMoeGatherTokens;
    private ID3D12PipelineState? _psoMoeGatherTokens;
    private ID3D12RootSignature? _sigMoeScatterAddTokens;
    private ID3D12PipelineState? _psoMoeScatterAddTokens;
    private ID3D12RootSignature? _sigMoeShexpGateScaleBatch;
    private ID3D12PipelineState? _psoMoeShexpGateScaleBatch;

    private ID3D12Resource? _dExpertInBatch;
    private ID3D12Resource? _dExpertGateBatch;
    private ID3D12Resource? _dExpertUpBatch;
    private ID3D12Resource? _dExpertActBatch;
    private ID3D12Resource? _dExpertDownOutBatch;
    private ID3D12Resource? _dShexpGateBatch;
    private ID3D12Resource? _dShexpUpBatch;
    private ID3D12Resource? _dShexpActBatch;
    private ID3D12Resource? _dMoeTokenPairs;
    private ID3D12Resource? _uploadMoeTokenPairs;
    private uint* _pUploadMoeTokenPairs;
    private ID3D12Resource? _uploadMlpOutBatch;
    private float* _pUploadMlpOutBatch;

    private int _hostedMoeBatchScratchCapacity;
    private float* _cpuMoeXBatch;
    private float* _cpuMoeXSumsBatch;
    private float* _cpuMoeAllNormXSums;
    private float* _cpuMoeGateBatch;
    private float* _cpuMoeUpBatch;
    private float* _cpuMoeActBatch;
    private float* _cpuMoeActSumsBatch;
    private float* _cpuMoeDownBatch;
    private float* _cpuMoeSingleOuts;
    private int[]? _moeBatchExpToGroup;
    private HostedMoeUniqueGroup[]? _moeBatchGroups;
    private HostedMoeTokenWeight[]? _moeBatchOccPairs;
    private int[]? _moeBatchMissGroupOrder;
    private int[]? _moeBatchProtectedExperts;

    private struct HostedMoeUniqueGroup
    {
        public int ExpertIdx;
        public int SlotIdx;
        public int PairStart;
        public int PairCount;
        public float TotalWeight;
        public double ProfileScore;
        public byte Disposition; // 0 = VramHit, 1 = PcieTransfer, 2 = CpuExecute
    }

    private struct HostedMoeTokenWeight
    {
        public int TokenIdx;
        public float Weight;
    }

    // ── Hidden State History, Recurrent Snapshots, & Batched Verify ──────
    private float* _lastHidden;
    private float* _hiddenHistory;
    private float* _lastHcHidden;
    private float* _hcHiddenHistory;
    private byte[][]? _activePerStepSnapshots;
    private int _activeSnapshotOffset;
    private int _activeSnapshotLimit;
    private ID3D12Resource? _readbackHidden;
    private float* _pReadbackHidden;
    private ID3D12Resource? _readbackHiddenBatch;
    private float* _pReadbackHiddenBatch;
    private ID3D12Resource? _dLogitsBatch;
    private ID3D12Resource? _readbackLogitsBatch;
    private float* _pReadbackLogitsBatch;
    private int _allocatedVerifyLogitsCapacity;

    private long _ssmSnapshotBytes;
    private long[]? _ssmLayerSnapshotOffsets;
    private ID3D12Resource? _uploadSsmSnapshot;
    private byte* _pUploadSsmSnapshot;
    private ID3D12Resource? _readbackSsmSnapshot;
    private byte* _pReadbackSsmSnapshot;
    private ID3D12Resource? _readbackStepSsmSnapshot;
    private byte* _pReadbackStepSsmSnapshot;
    private int _stepSnapshotCapacity;

    public DirectIoNgramTable? PleTable => _pleTable;
    public int HostedMoeSlotCapacity => _hostedSlotCapacity;
    public int ActiveHostedMoeSlots => _hostedActiveSlots;
    public GpuResidentSlotManager? HostedMoeSlotManager => _slotManager;
    public ExpertRoutingProfile? HostedMoeRoutingProfile => _routingProfile;
    public long GpuExpertHitCount => Interlocked.Read(ref _gpuExpertHitCount);
    public long GpuExpertTransferCount => Interlocked.Read(ref _gpuExpertTransferCount);
    public long CpuExpertOverflowCount => Interlocked.Read(ref _cpuExpertOverflowCount);
    public long HostedMoeBatchSyncCount => Interlocked.Read(ref _hostedMoeBatchSyncCount);

    public void ConfigureHostedMoePeerOwnershipGuard(Func<int, int, bool>? peerHoldsExpert)
    {
        _slotManager?.ConfigurePeerOwnershipGuard(peerHoldsExpert);
    }
    public double GpuExpertExecutionRatio
    {
        get
        {
            long gpu = GpuExpertHitCount + GpuExpertTransferCount;
            long total = gpu + CpuExpertOverflowCount;
            return total > 0 ? (double)gpu / total : (_weights.IsMoe ? 1.0 : 0.0);
        }
    }

    public bool SupportsPerStepVerificationSnapshots => true;

    public int HiddenDim => _dim;
    public int MultiStreamHiddenDim => _hasHc ? _dim * _hcCount : _dim;

    public long StateSnapshotBytes
    {
        get
        {
            long total = _ssmSnapshotBytes;
            if (_pleProcessor != null) total += _pleProcessor.StateSnapshotBytes;
            if (_qsaIndexers != null)
            {
                for (int i = 0; i < _qsaIndexers.Length; i++)
                {
                    if (_qsaIndexers[i] != null) total += _qsaIndexers[i]!.StateSnapshotBytes;
                }
            }
            return total;
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Initialization Helpers
    // ═══════════════════════════════════════════════════════════════════════

    private void InitQwen4ExpFeatures(PleIoMode pleIoMode)
    {
        string arch = _weights.Gguf.Architecture ?? string.Empty;
        _useSigmoidGdnGate =
            string.Equals(arch, "qwen4exp", StringComparison.OrdinalIgnoreCase) ||
            _weights.HyperConnectionCount > 0 ||
            _weights.PleHashConfig != null;

        _hcCount = _weights.HyperConnectionCount;
        _hcLowRank = _weights.HyperConnectionLowRank;
        _hasHc = _hcCount > 0 && _hcLowRank > 0;
        _hcDim = _hasHc ? _hcCount * _dim : _dim;

        // Compute SSM snapshot offsets for Save/RestoreRecurrentState & speculative verification
        ulong convBytes = (ulong)_gdnConvChannels * 3UL * sizeof(float);
        ulong ssmBytes = (ulong)_ssmHeads * (ulong)_ssmStateDim * (ulong)_ssmStateDim * sizeof(float);
        _ssmLayerSnapshotOffsets = new long[LayerCount];
        long offset = 0;
        for (int l = 0; l < LayerCount; l++)
        {
            var lw = _weights.Layers[StartLayer + l];
            if (lw.IsGdn)
            {
                _ssmLayerSnapshotOffsets[l] = offset;
                offset += checked((long)(convBytes + ssmBytes));
            }
            else
            {
                _ssmLayerSnapshotOffsets[l] = -1;
            }
        }
        _ssmSnapshotBytes = offset;

        // QSA sparse attention indexers + PLE layers
        int pleLayerCount = 0;
        for (int i = 0; i < _weights.BlockCount; i++)
        {
            var layer = _weights.Layers[i];
            if (layer == null) continue;
            if (layer.HasPle) pleLayerCount++;
            if (layer.IsQsa && i >= StartLayer && i < StartLayer + LayerCount)
            {
                _qsaIndexers ??= new QsaSparseAttentionIndexer?[_weights.BlockCount];
                int idxBlock = layer.IndexerCompressRatio > 0 ? layer.IndexerCompressRatio : 4;
                _qsaIndexers[i] = new QsaSparseAttentionIndexer(
                    _dim,
                    _weights.IndexerHeadCount > 0 ? _weights.IndexerHeadCount : 4,
                    _weights.IndexerKeyLength > 0 ? _weights.IndexerKeyLength : 128,
                    idxBlock,
                    _weights.IndexerTopK > 0 ? _weights.IndexerTopK : 2048,
                    _ropeDim,
                    _weights.RopeFreqBase,
                    _weights.RmsNormEps,
                    _maxSeqLen);
            }
        }

        if (pleLayerCount > 0 && _weights.PleHashConfig != null)
        {
            _pleSlotMap = new int[_weights.BlockCount];
            Array.Fill(_pleSlotMap, -1);
            int slot = 0;
            for (int i = 0; i < _weights.BlockCount; i++)
            {
                if (_weights.Layers[i]?.HasPle == true)
                {
                    _pleSlotMap[i] = slot++;
                }
            }

            _pleProcessor = new PleLayerProcessor(
                pleLayerCount,
                Math.Max(1, _hcCount),
                _dim,
                _weights.PleHashConfig,
                _weights.RmsNormEps);
            _pleEmbDim = _weights.PleHashConfig.EmbeddingDim;
            _pleEmbBuf = (float*)NativeMemory.AllocZeroed((nuint)(_pleEmbDim * sizeof(float)));
            _pleEmbBatch = (float*)NativeMemory.AllocZeroed((nuint)(32L * _pleEmbDim * sizeof(float)));

            if (_weights.Gguf.PleTableFilePath != null &&
                _weights.Gguf.TryGetTensor("per_layer_token_embd.weight", out var pleTensor) &&
                pleTensor != null)
            {
                PleIoMode effectivePleIo = pleIoMode;
                if (effectivePleIo == PleIoMode.Auto)
                {
                    var snap = HardwareRuntimeProfiler.CaptureSnapshot();
                    effectivePleIo = HardwareRuntimeProfiler.RecommendPolicy(snap, _weights).RecommendedPleIoMode;
                }

                if (effectivePleIo == PleIoMode.DirectIo)
                {
                    _weights.Gguf.DetachExclusivePleShardMapping();
                }

                long totalRows = pleTensor.Dimensions.Length >= 2 ? (long)pleTensor.Dimensions[1] : _weights.PleHashConfig.TotalRows;
                int rowDim = pleTensor.Dimensions.Length >= 1 ? (int)pleTensor.Dimensions[0] : _weights.PleHashConfig.HeadDim;
                _pleTable = new DirectIoNgramTable(
                    _weights.Gguf.PleTableFilePath,
                    _weights.Gguf.PleTableByteOffset,
                    totalRows,
                    rowDim,
                    DirectIoNgramTable.FromGgufType(pleTensor.Type),
                    effectivePleIo,
                    hashConfig: _weights.PleHashConfig);
            }
        }

        if (_qsaIndexers != null)
        {
            _qsaSnapshotOffsets = new int[_qsaIndexers.Length];
            int qsaOff = checked((int)_ssmSnapshotBytes) + (_pleProcessor != null ? checked((int)_pleProcessor.StateSnapshotBytes) : 0);
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                if (_qsaIndexers[i] != null)
                {
                    _qsaSnapshotOffsets[i] = qsaOff;
                    qsaOff += checked((int)_qsaIndexers[i]!.StateSnapshotBytes);
                }
            }
        }
    }

    private void InitQwen4ExpPipelines()
    {
        if (_hasHc)
        {
            // BroadcastInit: b0(3 uints), u0(x), u1(r)
            var bcastParams = new RootParameter[]
            {
                new(new RootConstants(0, 0, 3), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
            };
            _sigHcBroadcastInit = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, bcastParams));
            _psoHcBroadcastInit = _ctx.CreatePipelineState(_sigHcBroadcastInit, _ctx.CompileShader(D3D12Shaders.Qwen4HcBroadcastInit));

            // StreamRmsNorm: b0(4 uints), t0(weight), u0(r), u1(xn)
            var streamNormParams = new RootParameter[]
            {
                new(new RootConstants(0, 0, 4), ShaderVisibility.All),
                new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
            };
            _sigHcStreamRmsNorm = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, streamNormParams));
            _psoHcStreamRmsNorm = _ctx.CreatePipelineState(_sigHcStreamRmsNorm, _ctx.CompileShader(D3D12Shaders.Qwen4HcStreamRmsNorm));

            // ScaleSilu: b0(2 uints), u0(lo)
            var scaleSiluParams = new RootParameter[]
            {
                new(new RootConstants(0, 0, 2), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
            };
            _sigHcScaleSilu = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, scaleSiluParams));
            _psoHcScaleSilu = _ctx.CreatePipelineState(_sigHcScaleSilu, _ctx.CompileShader(D3D12Shaders.Qwen4HcScaleSilu));

            // GateMean: b0(4 uints), u0(xn), u1(up), u2(mixed_out)
            var gateMeanParams = new RootParameter[]
            {
                new(new RootConstants(0, 0, 4), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All)
            };
            _sigHcGateMean = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, gateMeanParams));
            _psoHcGateMean = _ctx.CreatePipelineState(_sigHcGateMean, _ctx.CompileShader(D3D12Shaders.Qwen4HcGateMean));

            // Write: b0(4 uints), u0(r), u1(sub_out), u2(inject)
            var writeParams = new RootParameter[]
            {
                new(new RootConstants(0, 0, 4), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All)
            };
            _sigHcWrite = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, writeParams));
            _psoHcWrite = _ctx.CreatePipelineState(_sigHcWrite, _ctx.CompileShader(D3D12Shaders.Qwen4HcWrite));
        }

        if (_qsaIndexers != null)
        {
            // Qwen3SparseAttention: b0(6 uints), t0(selected_ids), u0(q), u1(k_cache), u2(v_cache), u3(attn_out)
            var qsaParams = new RootParameter[]
            {
                new(new RootConstants(0, 0, 6), ShaderVisibility.All),
                new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
            };
            string sparseShader = GetHybridSparseAttentionShaderSource();
            _sigSparseAttn = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, qsaParams));
            _psoSparseAttn = _ctx.CreatePipelineState(_sigSparseAttn, _ctx.CompileShader(sparseShader));
        }

        if (_weights.IsMoe && _tieredMoe)
        {
            const string moeZeroHlsl = @"
cbuffer Params : register(b0) { uint total_len; };
RWStructuredBuffer<float> dst : register(u0);
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < total_len) dst[id.x] = 0.0f;
}";
            _sigMoeZeroBuffer = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None,
            [
                new(new RootConstants(0, 0, 1), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
            ]));
            _psoMoeZeroBuffer = _ctx.CreatePipelineState(_sigMoeZeroBuffer, _ctx.CompileShader(moeZeroHlsl));

            const string moeGatherHlsl = @"
cbuffer Params : register(b0)
{
    uint pair_start;
    uint count;
    uint dim;
};
StructuredBuffer<uint2> pairs : register(t0);
RWStructuredBuffer<float> src_batch : register(u0);
RWStructuredBuffer<float> dst_compact : register(u1);
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint total = count * dim;
    if (id.x >= total) return;
    uint j = id.x / dim;
    uint d = id.x % dim;
    uint tok = pairs[pair_start + j].x;
    dst_compact[id.x] = src_batch[tok * dim + d];
}";
            _sigMoeGatherTokens = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None,
            [
                new(new RootConstants(0, 0, 3), ShaderVisibility.All),
                new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
            ]));
            _psoMoeGatherTokens = _ctx.CreatePipelineState(_sigMoeGatherTokens, _ctx.CompileShader(moeGatherHlsl));

            const string moeScatterHlsl = @"
cbuffer Params : register(b0)
{
    uint pair_start;
    uint count;
    uint dim;
};
StructuredBuffer<uint2> pairs : register(t0);
RWStructuredBuffer<float> src_compact : register(u0);
RWStructuredBuffer<float> dst_batch : register(u1);
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint total = count * dim;
    if (id.x >= total) return;
    uint j = id.x / dim;
    uint d = id.x % dim;
    uint2 p = pairs[pair_start + j];
    uint tok = p.x;
    float w = asfloat(p.y);
    dst_batch[tok * dim + d] += w * src_compact[id.x];
}";
            _sigMoeScatterAddTokens = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None,
            [
                new(new RootConstants(0, 0, 3), ShaderVisibility.All),
                new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
            ]));
            _psoMoeScatterAddTokens = _ctx.CreatePipelineState(_sigMoeScatterAddTokens, _ctx.CompileShader(moeScatterHlsl));

            const string moeShexpGateScaleHlsl = @"
cbuffer Params : register(b0)
{
    uint dim;
    uint batch_size;
};
RWStructuredBuffer<float> weight : register(u0);
RWStructuredBuffer<float> x_batch : register(u1);
RWStructuredBuffer<float> out_batch : register(u2);
groupshared float s_dot[256];
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint t = gid.x;
    if (t >= batch_size) return;
    uint tid = gtid.x;
    uint base_off = t * dim;

    float local_sum = 0.0f;
    for (uint i = tid; i < dim; i += 256u)
    {
        local_sum += x_batch[base_off + i] * weight[i];
    }
    s_dot[tid] = local_sum;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1)
    {
        if (tid < s) s_dot[tid] += s_dot[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }

    float g = 1.0f / (1.0f + exp(-s_dot[0]));
    for (uint j = tid; j < dim; j += 256u)
    {
        out_batch[base_off + j] *= g;
    }
}";
            _sigMoeShexpGateScaleBatch = _ctx.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None,
            [
                new(new RootConstants(0, 0, 2), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
                new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All)
            ]));
            _psoMoeShexpGateScaleBatch = _ctx.CreatePipelineState(_sigMoeShexpGateScaleBatch, _ctx.CompileShader(moeShexpGateScaleHlsl));
        }
    }

    private void AllocateQwen4ExpBuffers()
    {
        if (_hasHc)
        {
            _dHcR = _ctx.CreateDeviceBuffer((ulong)(_hcDim * sizeof(float)));
            _dHcXn = _ctx.CreateDeviceBuffer((ulong)(_hcDim * sizeof(float)));
            _dHcLo = _ctx.CreateDeviceBuffer((ulong)(_hcLowRank * sizeof(float)));
            _dHcUp = _ctx.CreateDeviceBuffer((ulong)(_hcDim * sizeof(float)));
            _dHcInject = _ctx.CreateDeviceBuffer((ulong)(_hcCount * sizeof(float)));

            _uploadHcR = _ctx.CreateUploadBuffer((ulong)(_hcDim * sizeof(float)));
            void* pUpHc = null;
            _uploadHcR.Map(0, null, &pUpHc);
            _pUploadHcR = (float*)pUpHc;

            _readbackHcR = _ctx.CreateReadbackBuffer((ulong)(_hcDim * sizeof(float)));
            void* pRbHc = null;
            _readbackHcR.Map(0, null, &pRbHc);
            _pReadbackHcR = (float*)pRbHc;
        }
        else if (_pleProcessor != null)
        {
            // Non-HC with PLE still needs host <-> GPU residual transfer on PLE layers
            _uploadHcR = _ctx.CreateUploadBuffer((ulong)(_dim * sizeof(float)));
            void* pUpHc = null;
            _uploadHcR.Map(0, null, &pUpHc);
            _pUploadHcR = (float*)pUpHc;

            _readbackHcR = _ctx.CreateReadbackBuffer((ulong)(_dim * sizeof(float)));
            void* pRbHc = null;
            _readbackHcR.Map(0, null, &pRbHc);
            _pReadbackHcR = (float*)pRbHc;
        }

        if (_qsaIndexers != null)
        {
            _selectedIdsCapacity = Math.Max(64, _maxSeqLen);
            ulong bytes = (ulong)_selectedIdsCapacity * sizeof(uint);
            _dSelectedIds = _ctx.CreateDeviceBuffer(bytes);
            _uploadSelectedIds = _ctx.CreateUploadBuffer(bytes);
            void* pSel = null;
            _uploadSelectedIds.Map(0, null, &pSel);
            _pUploadSelectedIds = (uint*)pSel;

            if (_readbackNormX == null)
            {
                _readbackNormX = _ctx.CreateReadbackBuffer((ulong)(_dim * sizeof(float)));
                void* pRbNorm = null;
                _readbackNormX.Map(0, null, &pRbNorm);
                _pReadbackNormX = (float*)pRbNorm;
            }
        }

        _lastHidden = (float*)NativeMemory.AllocZeroed((nuint)(_dim * sizeof(float)));
        _readbackHidden = _ctx.CreateReadbackBuffer((ulong)(_dim * sizeof(float)));
        void* pRbHid = null;
        _readbackHidden.Map(0, null, &pRbHid);
        _pReadbackHidden = (float*)pRbHid;

        if (_hasHc)
        {
            _lastHcHidden = (float*)NativeMemory.AllocZeroed((nuint)(_hcDim * sizeof(float)));
        }

        if (_weights.IsMoe && _tieredMoe)
        {
            int maxTopK = Math.Max(1, _weights.ExpertUsedCount);
            ulong topKBytes = 32UL * (ulong)maxTopK * (sizeof(uint) + sizeof(float));
            _readbackTopK = _ctx.CreateReadbackBuffer(topKBytes);
            void* pRbTopK = null;
            _readbackTopK.Map(0, null, &pRbTopK);
            _pReadbackTopK = (byte*)pRbTopK;
        }
    }

    private void UploadOutputHcWeights()
    {
        if (!IsLastStage || !_hasHc) return;

        if (_weights.OutputHcNormWeight != null)
        {
            _dOutputHcNormWeight = _ctx.CreateDeviceBuffer((ulong)(_hcDim * sizeof(float)));
            _ctx.CopyToDevice(_dOutputHcNormWeight, (IntPtr)_weights.OutputHcNormWeight, (ulong)(_hcDim * sizeof(float)));
        }

        if (_weights.OutputHcDownWeight != null)
        {
            _outputHcDownType = NormalizeHybridGpuType(_weights.OutputHcDownType, _hcDim);
            _dOutputHcDownWeight = UploadHybridTensor(_weights.OutputHcDownType, (IntPtr)_weights.OutputHcDownWeight, _hcLowRank, _hcDim);
        }

        if (_weights.OutputHcUpWeight != null)
        {
            _outputHcUpType = NormalizeHybridGpuType(_weights.OutputHcUpType, _hcLowRank);
            _dOutputHcUpWeight = UploadHybridTensor(_weights.OutputHcUpType, (IntPtr)_weights.OutputHcUpWeight, _hcDim, _hcLowRank);
        }
    }

    private void EnsureQwen4ExpBatchBuffers(int chunkCapacity)
    {
        if (_hasHc)
        {
            _dHcRBatch?.Dispose();
            _dHcXnBatch?.Dispose();
            _dHcLoBatch?.Dispose();
            _dHcUpBatch?.Dispose();
            _dHcInjectBatch?.Dispose();
            if (_uploadHcRBatch != null) { _uploadHcRBatch.Unmap(0); _uploadHcRBatch.Dispose(); }
            if (_readbackHcRBatch != null) { _readbackHcRBatch.Unmap(0); _readbackHcRBatch.Dispose(); }

            _dHcRBatch = _ctx.CreateDeviceBuffer((ulong)(chunkCapacity * _hcDim * sizeof(float)));
            _dHcXnBatch = _ctx.CreateDeviceBuffer((ulong)(chunkCapacity * _hcDim * sizeof(float)));
            _dHcLoBatch = _ctx.CreateDeviceBuffer((ulong)(chunkCapacity * _hcLowRank * sizeof(float)));
            _dHcUpBatch = _ctx.CreateDeviceBuffer((ulong)(chunkCapacity * _hcDim * sizeof(float)));
            _dHcInjectBatch = _ctx.CreateDeviceBuffer((ulong)(chunkCapacity * _hcCount * sizeof(float)));

            _uploadHcRBatch = _ctx.CreateUploadBuffer((ulong)(chunkCapacity * _hcDim * sizeof(float)));
            void* pUp = null;
            _uploadHcRBatch.Map(0, null, &pUp);
            _pUploadHcRBatch = (float*)pUp;

            _readbackHcRBatch = _ctx.CreateReadbackBuffer((ulong)(chunkCapacity * _hcDim * sizeof(float)));
            void* pRb = null;
            _readbackHcRBatch.Map(0, null, &pRb);
            _pReadbackHcRBatch = (float*)pRb;
        }
        else if (_pleProcessor != null)
        {
            if (_uploadHcRBatch != null) { _uploadHcRBatch.Unmap(0); _uploadHcRBatch.Dispose(); }
            if (_readbackHcRBatch != null) { _readbackHcRBatch.Unmap(0); _readbackHcRBatch.Dispose(); }

            _uploadHcRBatch = _ctx.CreateUploadBuffer((ulong)(chunkCapacity * _dim * sizeof(float)));
            void* pUp = null;
            _uploadHcRBatch.Map(0, null, &pUp);
            _pUploadHcRBatch = (float*)pUp;

            _readbackHcRBatch = _ctx.CreateReadbackBuffer((ulong)(chunkCapacity * _dim * sizeof(float)));
            void* pRb = null;
            _readbackHcRBatch.Map(0, null, &pRb);
            _pReadbackHcRBatch = (float*)pRb;
        }

        if (_qsaIndexers != null || (_weights.IsMoe && _tieredMoe))
        {
            if (_readbackNormXBatch != null) { _readbackNormXBatch.Unmap(0); _readbackNormXBatch.Dispose(); }
            _readbackNormXBatch = _ctx.CreateReadbackBuffer((ulong)(chunkCapacity * _dim * sizeof(float)));
            void* pRbNorm = null;
            _readbackNormXBatch.Map(0, null, &pRbNorm);
            _pReadbackNormXBatch = (float*)pRbNorm;

            if (_weights.IsMoe && _tieredMoe)
            {
                if (chunkCapacity > 32)
                {
                    if (_readbackTopK != null) { _readbackTopK.Unmap(0); _readbackTopK.Dispose(); }
                    ulong topKBytes = (ulong)chunkCapacity * (ulong)Math.Max(1, _weights.ExpertUsedCount) * (sizeof(uint) + sizeof(float));
                    _readbackTopK = _ctx.CreateReadbackBuffer(topKBytes);
                    void* pRbTopK = null;
                    _readbackTopK.Map(0, null, &pRbTopK);
                    _pReadbackTopK = (byte*)pRbTopK;
                }

                EnsureHostedMoeBatchScratchBuffers(chunkCapacity);
            }
        }

        if (_readbackHiddenBatch != null) { _readbackHiddenBatch.Unmap(0); _readbackHiddenBatch.Dispose(); }
        _readbackHiddenBatch = _ctx.CreateReadbackBuffer((ulong)(chunkCapacity * _dim * sizeof(float)));
        void* pRbHid = null;
        _readbackHiddenBatch.Map(0, null, &pRbHid);
        _pReadbackHiddenBatch = (float*)pRbHid;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Compact BF16 / F16 & Split Fused MoE Helpers
    // ═══════════════════════════════════════════════════════════════════════

    private static GgufType NormalizeHybridGpuType(GgufType t, int cols)
    {
        if (t == GgufType.F16) return GgufType.F32;
        if (t == GgufType.BF16) return (cols & 1) == 0 ? GgufType.BF16 : GgufType.F32;
        return t;
    }

    private ID3D12Resource UploadHybridTensor(GgufType type, IntPtr hostPtr, int rows, int cols)
    {
        if (type == GgufType.BF16 && (cols & 1) == 0)
        {
            return D3D12TensorAlign.UploadCompactBf16Tensor(_ctx, hostPtr, rows, cols);
        }
        return D3D12TensorAlign.UploadAlignedTensor(_ctx, type, hostPtr, rows, cols);
    }

    private static ulong GetHybridAlignedBytes(GgufType type, int rows, int cols)
    {
        if (type == GgufType.BF16 && (cols & 1) == 0)
        {
            return (ulong)rows * (ulong)cols * 2UL;
        }
        return D3D12TensorAlign.GetAlignedTensorBytes(type, rows, cols);
    }

    private static ulong AlignHybridTensorToBuffer(GgufType type, byte* srcRaw, byte* dstAligned, int rows, int cols)
    {
        if (type == GgufType.BF16 && (cols & 1) == 0)
        {
            ulong bytes = (ulong)rows * (ulong)cols * 2UL;
            Buffer.MemoryCopy(srcRaw, dstAligned, bytes, bytes);
            return bytes;
        }
        return D3D12TensorAlign.AlignTensorToBuffer(type, srcRaw, dstAligned, rows, cols);
    }

    private void UploadSplitFusedExperts(
        LayerWeights lw,
        int numExperts,
        int expertFfnDim,
        out ID3D12Resource dGateExps,
        out ID3D12Resource dUpExps,
        out GgufType gateGpuType,
        out GgufType upGpuType)
    {
        gateGpuType = NormalizeHybridGpuType(lw.FfnGateUpExpsType, _dim);
        upGpuType = gateGpuType;

        long gateRowBytes = GgufTypes.GetRowBytes(lw.FfnGateUpExpsType, _dim);
        long halfExpertBytes = (long)expertFfnDim * gateRowBytes;
        long fusedSliceBytes = halfExpertBytes * 2L;

        ulong gateSliceAligned = GetHybridAlignedBytes(lw.FfnGateUpExpsType, expertFfnDim, _dim);
        ulong totalGateAligned = gateSliceAligned * (ulong)numExperts;

        byte[] gateAlignedBuf = GC.AllocateUninitializedArray<byte>(checked((int)totalGateAligned));
        byte[] upAlignedBuf = GC.AllocateUninitializedArray<byte>(checked((int)totalGateAligned));

        fixed (byte* pGateDst = gateAlignedBuf, pUpDst = upAlignedBuf)
        {
            for (int e = 0; e < numExperts; e++)
            {
                byte* expertSrc = lw.FfnGateUpExpsWeight + (long)e * fusedSliceBytes;
                AlignHybridTensorToBuffer(lw.FfnGateUpExpsType, expertSrc, pGateDst + (ulong)e * gateSliceAligned, expertFfnDim, _dim);
                AlignHybridTensorToBuffer(lw.FfnGateUpExpsType, expertSrc + halfExpertBytes, pUpDst + (ulong)e * gateSliceAligned, expertFfnDim, _dim);
            }
        }

        dGateExps = _ctx.CreateDeviceBuffer(totalGateAligned);
        _ctx.CopyToDevice(dGateExps, gateAlignedBuf);

        dUpExps = _ctx.CreateDeviceBuffer(totalGateAligned);
        _ctx.CopyToDevice(dUpExps, upAlignedBuf);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Hyper-Connections & QSA Dispatch
    // ═══════════════════════════════════════════════════════════════════════

    private void DispatchHcBroadcastInit(ID3D12GraphicsCommandList cmd, int batchSize, ID3D12Resource xBuf, ID3D12Resource rBuf)
    {
        cmd.SetComputeRootSignature(_sigHcBroadcastInit!);
        cmd.SetPipelineState(_psoHcBroadcastInit!);

        uint* c = stackalloc uint[3];
        c[0] = (uint)batchSize;
        c[1] = (uint)_hcCount;
        c[2] = (uint)_dim;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)c, 0);
        cmd.SetComputeRootUnorderedAccessView(1, xBuf.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, rBuf.GPUVirtualAddress);

        uint total = (uint)(batchSize * _hcDim);
        cmd.Dispatch((total + 255) / 256, 1, 1);
        cmd.ResourceBarrierUnorderedAccessView(rBuf);
    }

    private void DispatchHcRead(
        ID3D12GraphicsCommandList cmd,
        int batchSize,
        ID3D12Resource rBuf,
        ID3D12Resource xnBuf,
        ID3D12Resource loBuf,
        ID3D12Resource upBuf,
        ID3D12Resource? injectBuf,
        ID3D12Resource? wNorm,
        GgufType wDownType,
        ID3D12Resource wDown,
        GgufType wUpType,
        ID3D12Resource wUp,
        GgufType wInjectType,
        ID3D12Resource? wInject,
        ID3D12Resource mixedOutBuf)
    {
        float invHc = 1.0f / _hcCount;

        // 1. Per-stream RMSNorm
        cmd.SetComputeRootSignature(_sigHcStreamRmsNorm!);
        cmd.SetPipelineState(_psoHcStreamRmsNorm!);
        uint* normC = stackalloc uint[4];
        normC[0] = (uint)_dim;
        normC[1] = (uint)_hcCount;
        *(float*)&normC[2] = _weights.RmsNormEps;
        normC[3] = wNorm != null ? 1u : 0u;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)normC, 0);
        cmd.SetComputeRootShaderResourceView(1, wNorm?.GPUVirtualAddress ?? _ctx.DummyBuffer.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, rBuf.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, xnBuf.GPUVirtualAddress);
        cmd.Dispatch((uint)(batchSize * _hcCount), 1, 1);
        cmd.ResourceBarrierUnorderedAccessView(xnBuf);

        // 2. Low-rank bottleneck: lo = silu((xn @ wDown) / hc)
        if (batchSize == 1)
            DispatchGemv(cmd, wDownType, loBuf, xnBuf, wDown.GPUVirtualAddress, _hcDim, _hcLowRank);
        else
            DispatchGemmBatch(cmd, wDownType, loBuf, xnBuf, wDown.GPUVirtualAddress, _hcDim, _hcLowRank, batchSize);
        cmd.ResourceBarrierUnorderedAccessView(loBuf);

        cmd.SetComputeRootSignature(_sigHcScaleSilu!);
        cmd.SetPipelineState(_psoHcScaleSilu!);
        uint* siluC = stackalloc uint[2];
        uint totalLo = (uint)(batchSize * _hcLowRank);
        siluC[0] = totalLo;
        *(float*)&siluC[1] = invHc;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)siluC, 0);
        cmd.SetComputeRootUnorderedAccessView(1, loBuf.GPUVirtualAddress);
        cmd.Dispatch((totalLo + 255) / 256, 1, 1);
        cmd.ResourceBarrierUnorderedAccessView(loBuf);

        // 3. Up projection & gated stream mean -> mixedOutBuf
        if (batchSize == 1)
            DispatchGemv(cmd, wUpType, upBuf, loBuf, wUp.GPUVirtualAddress, _hcLowRank, _hcDim);
        else
            DispatchGemmBatch(cmd, wUpType, upBuf, loBuf, wUp.GPUVirtualAddress, _hcLowRank, _hcDim, batchSize);
        cmd.ResourceBarrierUnorderedAccessView(upBuf);

        cmd.SetComputeRootSignature(_sigHcGateMean!);
        cmd.SetPipelineState(_psoHcGateMean!);
        uint* meanC = stackalloc uint[4];
        meanC[0] = (uint)batchSize;
        meanC[1] = (uint)_hcCount;
        meanC[2] = (uint)_dim;
        *(float*)&meanC[3] = invHc;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)meanC, 0);
        cmd.SetComputeRootUnorderedAccessView(1, xnBuf.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, upBuf.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, mixedOutBuf.GPUVirtualAddress);
        cmd.Dispatch(((uint)(batchSize * _dim) + 255) / 256, 1, 1);
        cmd.ResourceBarrierUnorderedAccessView(mixedOutBuf);

        // 4. Optional write-back injection logits
        if (wInject != null && injectBuf != null)
        {
            if (batchSize == 1)
                DispatchGemv(cmd, wInjectType, injectBuf, xnBuf, wInject.GPUVirtualAddress, _hcDim, _hcCount);
            else
                DispatchGemmBatch(cmd, wInjectType, injectBuf, xnBuf, wInject.GPUVirtualAddress, _hcDim, _hcCount, batchSize);
            cmd.ResourceBarrierUnorderedAccessView(injectBuf);
        }
    }

    private void DispatchHcWrite(
        ID3D12GraphicsCommandList cmd,
        int batchSize,
        ID3D12Resource rBuf,
        ID3D12Resource subOutBuf,
        ID3D12Resource injectBuf)
    {
        cmd.SetComputeRootSignature(_sigHcWrite!);
        cmd.SetPipelineState(_psoHcWrite!);
        uint* c = stackalloc uint[4];
        c[0] = (uint)batchSize;
        c[1] = (uint)_hcCount;
        c[2] = (uint)_dim;
        *(float*)&c[3] = 1.0f / _hcCount;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)c, 0);
        cmd.SetComputeRootUnorderedAccessView(1, rBuf.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, subOutBuf.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, injectBuf.GPUVirtualAddress);
        cmd.Dispatch(((uint)(batchSize * _dim) + 255) / 256, 1, 1);
        cmd.ResourceBarrierUnorderedAccessView(rBuf);
    }

    private void CopyFirstHcStreamToX(ID3D12GraphicsCommandList cmd, int batchSize, ID3D12Resource rBuf, ID3D12Resource xBuf)
    {
        ulong vecBytes = (ulong)_dim * sizeof(float);
        cmd.ResourceBarrierTransition(rBuf, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
        cmd.ResourceBarrierTransition(xBuf, ResourceStates.UnorderedAccess, ResourceStates.CopyDest);
        for (int t = 0; t < batchSize; t++)
        {
            cmd.CopyBufferRegion(xBuf, (ulong)t * vecBytes, rBuf, (ulong)(t * _hcDim) * sizeof(float), vecBytes);
        }
        cmd.ResourceBarrierTransition(xBuf, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
        cmd.ResourceBarrierTransition(rBuf, ResourceStates.CopySource, ResourceStates.UnorderedAccess);
    }

    private void ApplyOutputHcAndExtractHidden(ID3D12GraphicsCommandList cmd, int batchSize, ID3D12Resource xBuf)
    {
        if (!_hasHc) return;

        ID3D12Resource rBuf = batchSize == 1 ? _dHcR! : _dHcRBatch!;
        if (_dOutputHcDownWeight != null && _dOutputHcUpWeight != null)
        {
            DispatchHcRead(
                cmd,
                batchSize,
                rBuf,
                batchSize == 1 ? _dHcXn! : _dHcXnBatch!,
                batchSize == 1 ? _dHcLo! : _dHcLoBatch!,
                batchSize == 1 ? _dHcUp! : _dHcUpBatch!,
                injectBuf: null,
                _dOutputHcNormWeight,
                _outputHcDownType,
                _dOutputHcDownWeight,
                _outputHcUpType,
                _dOutputHcUpWeight,
                GgufType.F32,
                wInject: null,
                xBuf);
        }
        else
        {
            CopyFirstHcStreamToX(cmd, batchSize, rBuf, xBuf);
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // PLE Host-Side N-gram Integration
    // ═══════════════════════════════════════════════════════════════════════

    private PleLookupTicket BeginPleTokenOverlap(int token)
    {
        if (StartLayer != 0 || _pleProcessor == null)
            return default;

        return _pleTable != null
            ? _pleTable.IssueToken(token, _pleProcessor.PreviousTokens)
            : default;
    }

    private void ExecutePleLayerOnHostBuffer(
        int modelLayer,
        ref PleLookupTicket ticket,
        float* rHostPtr,
        float* pleEmbPtr)
    {
        if (_pleProcessor == null || _pleSlotMap == null) return;
        int slot = _pleSlotMap[modelLayer];
        if (slot < 0) return;

        if (ticket.IsValid && _pleTable != null)
        {
            _pleTable.Collect(ticket, new Span<float>(pleEmbPtr, _pleEmbDim));
            ticket = default;
        }
        else
        {
            new Span<float>(pleEmbPtr, _pleEmbDim).Clear();
        }

        var layer = _weights.Layers[modelLayer];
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
        _pleProcessor.ExecuteToken(slot, rHostPtr, pleEmbPtr, pleWeights);
    }

    private void DispatchSparseOrFlashAttention(
        ID3D12GraphicsCommandList cmd,
        int stageLayer,
        int pos,
        ulong qGpuVa,
        ulong outGpuVa,
        QsaSparseAttentionIndexer? qsa,
        float* normXHostPtr,
        in QsaIndexerWeights qsaWeights,
        bool syncSelectedIds)
    {
        if (qsa == null)
        {
            DispatchFlashAttentionKernel(cmd, stageLayer, pos, qGpuVa, outGpuVa);
            return;
        }

        qsa.RecordKeyAndSelect(pos, normXHostPtr, in qsaWeights, out int* selectedIds, out int kvCount);
        if (kvCount <= 0)
        {
            // Zero output on empty selection
            DispatchVecAddWeighted(cmd, _dAttnOut, _dAttnOut, 0f, _nHeads * _headDim, accumulate: 0);
            return;
        }

        if (kvCount == pos + 1)
        {
            DispatchFlashAttentionKernel(cmd, stageLayer, pos, qGpuVa, outGpuVa);
            return;
        }

        // Upload selected KV cell indices and execute QSA sparse attention shader
        int copyCount = Math.Min(kvCount, _selectedIdsCapacity);
        for (int i = 0; i < copyCount; i++)
        {
            _pUploadSelectedIds[i] = (uint)selectedIds[i];
        }

        ulong copyBytes = (ulong)copyCount * sizeof(uint);
        cmd.ResourceBarrierTransition(
            _dSelectedIds!,
            syncSelectedIds ? ResourceStates.NonPixelShaderResource : ResourceStates.Common,
            ResourceStates.CopyDest);
        cmd.CopyBufferRegion(_dSelectedIds!, 0, _uploadSelectedIds!, 0, copyBytes);
        cmd.ResourceBarrierTransition(_dSelectedIds!, ResourceStates.CopyDest, ResourceStates.NonPixelShaderResource);

        cmd.SetComputeRootSignature(_sigSparseAttn!);
        cmd.SetPipelineState(_psoSparseAttn!);
        uint* saConsts = stackalloc uint[6];
        saConsts[0] = (uint)_nHeads;
        saConsts[1] = (uint)_headsKv;
        saConsts[2] = (uint)_headDim;
        saConsts[3] = (uint)_maxSeqLen;
        saConsts[4] = (uint)copyCount;
        *(float*)&saConsts[5] = 1.0f / MathF.Sqrt(_headDim);
        cmd.SetComputeRoot32BitConstants(0, 6, (IntPtr)saConsts, 0);
        cmd.SetComputeRootShaderResourceView(1, _dSelectedIds!.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, qGpuVa);
        cmd.SetComputeRootUnorderedAccessView(3, _dKeyCache[stageLayer].GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, _dValCache[stageLayer].GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(5, outGpuVa);
        cmd.Dispatch((uint)_nHeads, 1, 1);
    }

    private void DispatchFlashAttentionKernel(
        ID3D12GraphicsCommandList cmd,
        int stageLayer,
        int pos,
        ulong qGpuVa,
        ulong outGpuVa)
    {
        cmd.SetComputeRootSignature(_sigFlashAttn);
        cmd.SetPipelineState(_psoFlashAttn);
        uint* faConsts = stackalloc uint[6];
        faConsts[0] = (uint)_nHeads;
        faConsts[1] = (uint)_headsKv;
        faConsts[2] = (uint)_headDim;
        faConsts[3] = (uint)_maxSeqLen;
        faConsts[4] = (uint)pos;
        *(float*)&faConsts[5] = 1.0f / MathF.Sqrt(_headDim);
        cmd.SetComputeRoot32BitConstants(0, 6, (IntPtr)faConsts, 0);
        cmd.SetComputeRootUnorderedAccessView(1, qGpuVa);
        cmd.SetComputeRootUnorderedAccessView(2, _dKeyCache[stageLayer].GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, _dValCache[stageLayer].GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, outGpuVa);
        cmd.Dispatch((uint)_nHeads, 1, 1);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Hosted MoE Segmented VRAM Pool & Concurrent CPU+GPU Execution
    // ═══════════════════════════════════════════════════════════════════════

    private static ulong AlignUp256(ulong bytes) =>
        (bytes + SlotSubAlignmentBytes - 1UL) & ~(SlotSubAlignmentBytes - 1UL);

    private void InitHostedMoeSlotPool()
    {
        if (!_tieredMoe || !_weights.IsMoe) return;

        int expertFfnDim = _weights.ExpertFeedForwardLength;
        int numExperts = _weights.ExpertCount;
        int topK = Math.Max(1, _weights.ExpertUsedCount);

        _layerGateAlignedBytes = new ulong[_weights.BlockCount];
        _layerUpAlignedBytes = new ulong[_weights.BlockCount];
        _layerDownAlignedBytes = new ulong[_weights.BlockCount];
        _layerGateGpuType = new GgufType[_weights.BlockCount];
        _layerUpGpuType = new GgufType[_weights.BlockCount];
        _layerDownGpuType = new GgufType[_weights.BlockCount];
        _layerHasFusedExps = new bool[_weights.BlockCount];
        _layerHasExpertBiases = new bool[_weights.BlockCount];

        int totalMoeLayers = 0;
        ulong maxSlotBytes = 0;

        for (int l = 0; l < LayerCount; l++)
        {
            int ml = StartLayer + l;
            var lw = _weights.Layers[ml];
            if (lw == null || !lw.IsMoe) continue;

            totalMoeLayers++;
            bool fused = lw.FfnGateUpExpsWeight != null && lw.FfnGateExpsWeight == null;
            _layerHasFusedExps[ml] = fused;
            _layerHasExpertBiases[ml] = lw.FfnGateExpsBias != null || lw.FfnUpExpsBias != null || lw.FfnDownExpsBias != null;

            GgufType rawGateType = fused ? lw.FfnGateUpExpsType : lw.FfnGateExpsType;
            GgufType rawUpType = fused ? lw.FfnGateUpExpsType : lw.FfnUpExpsType;
            GgufType rawDownType = lw.FfnDownExpsType;

            _layerGateGpuType[ml] = NormalizeHybridGpuType(rawGateType, _dim);
            _layerUpGpuType[ml] = NormalizeHybridGpuType(rawUpType, _dim);
            _layerDownGpuType[ml] = NormalizeHybridGpuType(rawDownType, expertFfnDim);

            ulong gateAligned = AlignUp256(GetHybridAlignedBytes(rawGateType, expertFfnDim, _dim));
            ulong upAligned = AlignUp256(GetHybridAlignedBytes(rawUpType, expertFfnDim, _dim));
            ulong downAligned = AlignUp256(GetHybridAlignedBytes(rawDownType, _dim, expertFfnDim));

            _layerGateAlignedBytes[ml] = gateAligned;
            _layerUpAlignedBytes[ml] = upAligned;
            _layerDownAlignedBytes[ml] = downAligned;

            ulong layerSlot = gateAligned + upAligned + downAligned;
            if (layerSlot > maxSlotBytes) maxSlotBytes = layerSlot;
        }

        _maxAlignedSlotBytes = maxSlotBytes;
        if (totalMoeLayers == 0 || _maxAlignedSlotBytes == 0)
        {
            _hostedSlotCapacity = 0;
            return;
        }

        // Upgrade expert workspaces so topK / chunk single-occurrence CPU experts can execute in parallel
        int desiredWorkspaces = Math.Max(topK, Environment.ProcessorCount);
        if (_expertWorkspaces == null || _expertWorkspaces.Length < desiredWorkspaces)
        {
            _expertWorkspaces = new ExpertCpuWorkspace[desiredWorkspaces];
            for (int i = 0; i < desiredWorkspaces; i++)
            {
                _expertWorkspaces[i] = new ExpertCpuWorkspace(expertFfnDim, _dim);
            }
        }

        var snapshot = HardwareRuntimeProfiler.CaptureSnapshot();
        _coScheduler = HardwareRuntimeProfiler.CreateCalibratedCoScheduler(snapshot);

        ExpertRoutingProfile? loadedProfile = null;
        string? ggufPath = _weights.Gguf.FilePath;
        if (!string.IsNullOrWhiteSpace(ggufPath))
        {
            ExpertRoutingProfile.TryLoad(ggufPath + ".gmoe.profile", _weights.BlockCount, numExperts, out loadedProfile);
        }
        _routingProfile = loadedProfile ?? new ExpertRoutingProfile(_weights.BlockCount, numExperts);

        VramHeadroomSnapshot vramSnap = _ctx.QueryVramHeadroom(_explicitVramReserveBytes);
        ulong usableVram = vramSnap.SafeAvailableBytes;
        ulong fallbackReserve = _explicitVramReserveBytes ?? (512UL * 1024 * 1024);
        if (usableVram == 0 && _ctx.TotalAccessibleMemory > vramSnap.CurrentUsageBytes + fallbackReserve)
        {
            usableVram = _ctx.TotalAccessibleMemory - vramSnap.CurrentUsageBytes - fallbackReserve;
        }

        ulong headroomAfterBatch = usableVram > HostedBatchReserveBytes ? usableVram - HostedBatchReserveBytes : 0UL;
        var poolSnapshot = new VramHeadroomSnapshot(
            vramSnap.DedicatedVramBytes,
            vramSnap.OsBudgetBytes,
            vramSnap.CurrentUsageBytes,
            vramSnap.SafetyReserveBytes,
            headroomAfterBatch,
            vramSnap.IsAtCliffRisk);

        int maxSlots = checked(totalMoeLayers * numExperts);
        _hostedSlotCapacity = WddmVramGuard.ComputeRecommendedSlotCount(
            poolSnapshot,
            _maxAlignedSlotBytes,
            currentActiveSlots: 0,
            maxSlotCapacity: maxSlots,
            minSlotFloor: 0);

        if (_hostedSlotCapacity == 0)
        {
            GlacierDiagnostics.LogInformation("[Hosted MoE] Insufficient post-trunk VRAM headroom for expert slots; routing experts via CPU HostRamExpertArena.");
            return;
        }

        _slotsPerSegment = Math.Max(1, (int)(HostedSegmentTargetBytes / _maxAlignedSlotBytes));
        int segmentCount = (_hostedSlotCapacity + _slotsPerSegment - 1) / _slotsPerSegment;
        int remainingSlots = _hostedSlotCapacity;
        for (int s = 0; s < segmentCount; s++)
        {
            int segSlots = Math.Min(_slotsPerSegment, remainingSlots);
            _expertSegments.Add(_ctx.CreateDeviceBuffer((ulong)segSlots * _maxAlignedSlotBytes));
            remainingSlots -= segSlots;
        }

        _slotManager = new GpuResidentSlotManager(
            _hostedSlotCapacity,
            (nuint)_maxAlignedSlotBytes,
            allocateVram: false,
            SlotEvictionPolicy.DecayedFrequency,
            _routingProfile);

        _stagingSlotCapacity = Math.Max(topK, Math.Min(32, _hostedSlotCapacity));
        _uploadExpertStaging = _ctx.CreateUploadBuffer((ulong)_stagingSlotCapacity * _maxAlignedSlotBytes);
        void* pStg = null;
        _uploadExpertStaging.Map(0, null, &pStg);
        _pUploadExpertStaging = (byte*)pStg;

        PrewarmHostedMoeSlots(numExperts, expertFfnDim);

        double residentGiB = ((ulong)_hostedActiveSlots * _maxAlignedSlotBytes) / (1024.0 * 1024 * 1024);
        GlacierDiagnostics.LogInformation(
            $"[Hosted MoE] Initialized {_hostedActiveSlots}/{_hostedSlotCapacity} VRAM expert slots across {_expertSegments.Count} segments ({residentGiB:F2} GiB, slot={_maxAlignedSlotBytes / 1024.0:F0} KB, safeVRAM={headroomAfterBatch / (1024.0 * 1024 * 1024):F2} GiB{(loadedProfile != null ? ", profile-warmed" : "")}).");
    }

    /// <summary>
    /// Re-seeds the Hosted MoE VRAM slot pool using empirical routing scores from <paramref name="profile"/>
    /// with round-robin fallback for any remaining slot capacity.
    /// </summary>
    public int WarmHostedMoeFromProfile(ExpertRoutingProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (!_tieredMoe || !_weights.IsMoe || _slotManager == null || _hostedSlotCapacity <= 0)
            return 0;

        _routingProfile = profile;
        _slotManager.ConfigurePolicy(SlotEvictionPolicy.DecayedFrequency, profile);
        _slotManager.ClearNonPinned();
        _hostedActiveSlots = 0;

        PrewarmHostedMoeSlots(_weights.ExpertCount, _weights.ExpertFeedForwardLength);
        return _hostedActiveSlots;
    }

    private void PrewarmHostedMoeSlots(int numExperts, int expertFfnDim)
    {
        if (_slotManager == null || _pUploadExpertStaging == null || _hostedSlotCapacity <= 0)
            return;

        int targetSlots = Math.Min(_hostedSlotCapacity, _slotManager.ActiveSlotCount);
        if (targetSlots <= 0)
            return;

        int filled = 0;
        var batch = new List<(int SegmentIdx, ulong SegOffset, ulong StagingOffset, ulong CopyBytes)>(_stagingSlotCapacity);

        void FlushPrewarmBatch()
        {
            if (batch.Count == 0) return;

            _ctx.BeginCommands();
            var cmd = _ctx.CommandList;
            Span<bool> segTouched = _expertSegments.Count <= 256 ? stackalloc bool[_expertSegments.Count] : new bool[_expertSegments.Count];

            for (int i = 0; i < batch.Count; i++)
            {
                int seg = batch[i].SegmentIdx;
                if (!segTouched[seg])
                {
                    cmd.ResourceBarrierTransition(_expertSegments[seg], ResourceStates.Common, ResourceStates.CopyDest);
                    segTouched[seg] = true;
                }
                cmd.CopyBufferRegion(_expertSegments[seg], batch[i].SegOffset, _uploadExpertStaging!, batch[i].StagingOffset, batch[i].CopyBytes);
            }

            for (int seg = 0; seg < segTouched.Length; seg++)
            {
                if (segTouched[seg])
                {
                    cmd.ResourceBarrierTransition(_expertSegments[seg], ResourceStates.CopyDest, ResourceStates.Common);
                }
            }

            _ctx.EndCommandsAndExecute();
            _ctx.Synchronize();
            batch.Clear();
        }

        void EnqueueSlotPrewarm(LayerWeights lw, int ml, int exp, int slotIdx)
        {
            int stagingSlot = batch.Count;
            ulong stagingOffset = (ulong)stagingSlot * _maxAlignedSlotBytes;
            ulong slotBytes = StageExpertIntoHostBuffer(lw, ml, exp, expertFfnDim, _pUploadExpertStaging + stagingOffset);

            int segIdx = slotIdx / _slotsPerSegment;
            int localIdx = slotIdx % _slotsPerSegment;
            batch.Add((segIdx, (ulong)localIdx * _maxAlignedSlotBytes, stagingOffset, slotBytes));
            filled++;

            if (batch.Count >= _stagingSlotCapacity)
            {
                FlushPrewarmBatch();
            }
        }

        // 1. Profile-guided prewarming: load top-ranked (layer, expert) pairs first
        if (_routingProfile != null && _routingProfile.StepCount > 0)
        {
            int totalPossible = _routingProfile.NumLayers * _routingProfile.NumExperts;
            var pairs = new (int LayerIndex, int ExpertIndex, double Score)[totalPossible];
            int pairCount = _routingProfile.GetTopLayerExpertPairs(pairs, includeZeroScores: false);

            for (int i = 0; i < pairCount && filled < targetSlots; i++)
            {
                var (ml, exp, _) = pairs[i];
                if (ml < StartLayer || ml >= StartLayer + LayerCount) continue;
                if ((uint)exp >= (uint)numExperts) continue;

                var lw = _weights.Layers[ml];
                if (lw == null || !lw.IsMoe || _layerHasExpertBiases![ml]) continue;
                if (_slotManager.ContainsSlot(ml, exp) || _slotManager.IsPeerOwned(ml, exp)) continue;

                _slotManager.AllocateOrEvictSlot(ml, exp, ReadOnlySpan<int>.Empty, out int slotIdx, out _, out _, out _);
                if (slotIdx >= 0)
                {
                    EnqueueSlotPrewarm(lw, ml, exp, slotIdx);
                }
            }
        }

        // 2. Round-robin fallback for remaining slot capacity
        for (int exp = 0; exp < numExperts && filled < targetSlots; exp++)
        {
            for (int l = 0; l < LayerCount && filled < targetSlots; l++)
            {
                int ml = StartLayer + l;
                var lw = _weights.Layers[ml];
                if (lw == null || !lw.IsMoe || _layerHasExpertBiases![ml]) continue;
                if (_slotManager.ContainsSlot(ml, exp) || _slotManager.IsPeerOwned(ml, exp)) continue;

                _slotManager.AllocateOrEvictSlot(ml, exp, ReadOnlySpan<int>.Empty, out int slotIdx, out _, out _, out _);
                if (slotIdx >= 0)
                {
                    EnqueueSlotPrewarm(lw, ml, exp, slotIdx);
                }
            }
        }

        FlushPrewarmBatch();
        _hostedActiveSlots = Math.Max(_hostedActiveSlots, _slotManager.OccupiedSlotCount);
    }

    private void EnsureHostedMoeBatchScratchBuffers(int chunkCapacity)
    {
        if (!_weights.IsMoe || !_tieredMoe || chunkCapacity <= _hostedMoeBatchScratchCapacity)
            return;

        FreeHostedMoeBatchScratchBuffers();

        int expertFfnDim = Math.Max(1, _weights.ExpertFeedForwardLength);
        int numExperts = Math.Max(1, _weights.ExpertCount);
        int topK = Math.Max(1, _weights.ExpertUsedCount);
        int maxPairs = checked(chunkCapacity * topK);

        int maxShexpDim = expertFfnDim * 2;
        bool anyShexp = false;
        for (int l = 0; l < LayerCount; l++)
        {
            var mlw = _weights.Layers[StartLayer + l];
            if (mlw?.FfnGateShexpWeight != null)
            {
                anyShexp = true;
                maxShexpDim = Math.Max(maxShexpDim, ResolveSharedExpertFfnDim(StartLayer + l, expertFfnDim));
            }
        }

        _dExpertInBatch = _ctx.CreateDeviceBuffer((ulong)chunkCapacity * (ulong)_dim * sizeof(float));
        _dExpertGateBatch = _ctx.CreateDeviceBuffer((ulong)chunkCapacity * (ulong)expertFfnDim * sizeof(float));
        _dExpertUpBatch = _ctx.CreateDeviceBuffer((ulong)chunkCapacity * (ulong)expertFfnDim * sizeof(float));
        _dExpertActBatch = _ctx.CreateDeviceBuffer((ulong)chunkCapacity * (ulong)expertFfnDim * sizeof(float));
        _dExpertDownOutBatch = _ctx.CreateDeviceBuffer((ulong)chunkCapacity * (ulong)_dim * sizeof(float));

        if (anyShexp)
        {
            _dShexpGateBatch = _ctx.CreateDeviceBuffer((ulong)chunkCapacity * (ulong)maxShexpDim * sizeof(float));
            _dShexpUpBatch = _ctx.CreateDeviceBuffer((ulong)chunkCapacity * (ulong)maxShexpDim * sizeof(float));
            _dShexpActBatch = _ctx.CreateDeviceBuffer((ulong)chunkCapacity * (ulong)maxShexpDim * sizeof(float));
        }

        ulong pairBytes = (ulong)maxPairs * 2UL * sizeof(uint);
        _dMoeTokenPairs = _ctx.CreateDeviceBuffer(pairBytes);
        _uploadMoeTokenPairs = _ctx.CreateUploadBuffer(pairBytes);
        void* pUpPairs = null;
        _uploadMoeTokenPairs.Map(0, null, &pUpPairs);
        _pUploadMoeTokenPairs = (uint*)pUpPairs;

        ulong mlpBatchBytes = (ulong)chunkCapacity * (ulong)_dim * sizeof(float);
        _uploadMlpOutBatch = _ctx.CreateUploadBuffer(mlpBatchBytes);
        void* pUpMlp = null;
        _uploadMlpOutBatch.Map(0, null, &pUpMlp);
        _pUploadMlpOutBatch = (float*)pUpMlp;

        int normSumCols = Math.Max(1, (_dim + 31) / 32);
        int actSumCols = Math.Max(1, (expertFfnDim + 31) / 32);

        _cpuMoeXBatch = (float*)NativeMemory.AlignedAlloc((nuint)((ulong)chunkCapacity * (ulong)_dim * sizeof(float)), 64);
        _cpuMoeXSumsBatch = (float*)NativeMemory.AlignedAlloc((nuint)((ulong)chunkCapacity * (ulong)normSumCols * sizeof(float)), 64);
        _cpuMoeAllNormXSums = (float*)NativeMemory.AlignedAlloc((nuint)((ulong)chunkCapacity * (ulong)normSumCols * sizeof(float)), 64);
        _cpuMoeGateBatch = (float*)NativeMemory.AlignedAlloc((nuint)((ulong)chunkCapacity * (ulong)expertFfnDim * sizeof(float)), 64);
        _cpuMoeUpBatch = (float*)NativeMemory.AlignedAlloc((nuint)((ulong)chunkCapacity * (ulong)expertFfnDim * sizeof(float)), 64);
        _cpuMoeActBatch = (float*)NativeMemory.AlignedAlloc((nuint)((ulong)chunkCapacity * (ulong)expertFfnDim * sizeof(float)), 64);
        _cpuMoeActSumsBatch = (float*)NativeMemory.AlignedAlloc((nuint)((ulong)chunkCapacity * (ulong)actSumCols * sizeof(float)), 64);
        _cpuMoeDownBatch = (float*)NativeMemory.AlignedAlloc((nuint)((ulong)chunkCapacity * (ulong)_dim * sizeof(float)), 64);
        _cpuMoeSingleOuts = (float*)NativeMemory.AlignedAlloc((nuint)((ulong)maxPairs * (ulong)_dim * sizeof(float)), 64);

        _moeBatchExpToGroup = new int[numExperts];
        Array.Fill(_moeBatchExpToGroup, -1);
        _moeBatchGroups = new HostedMoeUniqueGroup[maxPairs];
        _moeBatchOccPairs = new HostedMoeTokenWeight[maxPairs];
        _moeBatchMissGroupOrder = new int[maxPairs];
        _moeBatchProtectedExperts = new int[maxPairs];

        _hostedMoeBatchScratchCapacity = chunkCapacity;
    }

    private void FreeHostedMoeBatchScratchBuffers()
    {
        _dExpertInBatch?.Dispose(); _dExpertInBatch = null;
        _dExpertGateBatch?.Dispose(); _dExpertGateBatch = null;
        _dExpertUpBatch?.Dispose(); _dExpertUpBatch = null;
        _dExpertActBatch?.Dispose(); _dExpertActBatch = null;
        _dExpertDownOutBatch?.Dispose(); _dExpertDownOutBatch = null;
        _dShexpGateBatch?.Dispose(); _dShexpGateBatch = null;
        _dShexpUpBatch?.Dispose(); _dShexpUpBatch = null;
        _dShexpActBatch?.Dispose(); _dShexpActBatch = null;
        _dMoeTokenPairs?.Dispose(); _dMoeTokenPairs = null;

        if (_uploadMoeTokenPairs != null) { _uploadMoeTokenPairs.Unmap(0); _uploadMoeTokenPairs.Dispose(); _uploadMoeTokenPairs = null; _pUploadMoeTokenPairs = null; }
        if (_uploadMlpOutBatch != null) { _uploadMlpOutBatch.Unmap(0); _uploadMlpOutBatch.Dispose(); _uploadMlpOutBatch = null; _pUploadMlpOutBatch = null; }

        if (_cpuMoeXBatch != null) { NativeMemory.AlignedFree(_cpuMoeXBatch); _cpuMoeXBatch = null; }
        if (_cpuMoeXSumsBatch != null) { NativeMemory.AlignedFree(_cpuMoeXSumsBatch); _cpuMoeXSumsBatch = null; }
        if (_cpuMoeAllNormXSums != null) { NativeMemory.AlignedFree(_cpuMoeAllNormXSums); _cpuMoeAllNormXSums = null; }
        if (_cpuMoeGateBatch != null) { NativeMemory.AlignedFree(_cpuMoeGateBatch); _cpuMoeGateBatch = null; }
        if (_cpuMoeUpBatch != null) { NativeMemory.AlignedFree(_cpuMoeUpBatch); _cpuMoeUpBatch = null; }
        if (_cpuMoeActBatch != null) { NativeMemory.AlignedFree(_cpuMoeActBatch); _cpuMoeActBatch = null; }
        if (_cpuMoeActSumsBatch != null) { NativeMemory.AlignedFree(_cpuMoeActSumsBatch); _cpuMoeActSumsBatch = null; }
        if (_cpuMoeDownBatch != null) { NativeMemory.AlignedFree(_cpuMoeDownBatch); _cpuMoeDownBatch = null; }
        if (_cpuMoeSingleOuts != null) { NativeMemory.AlignedFree(_cpuMoeSingleOuts); _cpuMoeSingleOuts = null; }

        _hostedMoeBatchScratchCapacity = 0;
    }

    private ulong StageExpertIntoHostBuffer(LayerWeights lw, int modelLayer, int expertIdx, int expertFfnDim, byte* dstSlotPtr)
    {
        bool fused = _layerHasFusedExps![modelLayer];
        ulong gateAligned = _layerGateAlignedBytes![modelLayer];
        ulong upAligned = _layerUpAlignedBytes![modelLayer];
        ulong downAligned = _layerDownAlignedBytes![modelLayer];

        byte* srcGate;
        byte* srcUp;
        GgufType rawGateType;
        GgufType rawUpType;

        if (fused)
        {
            rawGateType = lw.FfnGateUpExpsType;
            rawUpType = lw.FfnGateUpExpsType;
            long rowBytes = GgufTypes.GetRowBytes(rawGateType, _dim);
            long halfBytes = (long)expertFfnDim * rowBytes;
            srcGate = lw.FfnGateUpExpsWeight + (long)expertIdx * (halfBytes * 2L);
            srcUp = srcGate + halfBytes;
        }
        else
        {
            rawGateType = lw.FfnGateExpsType;
            rawUpType = lw.FfnUpExpsType;
            long gateBytes = (long)expertFfnDim * GgufTypes.GetRowBytes(rawGateType, _dim);
            long upBytes = (long)expertFfnDim * GgufTypes.GetRowBytes(rawUpType, _dim);
            srcGate = lw.FfnGateExpsWeight + (long)expertIdx * gateBytes;
            srcUp = lw.FfnUpExpsWeight + (long)expertIdx * upBytes;
        }

        long downBytes = (long)_dim * GgufTypes.GetRowBytes(lw.FfnDownExpsType, expertFfnDim);
        byte* srcDown = lw.FfnDownExpsWeight + (long)expertIdx * downBytes;

        AlignHybridTensorToBuffer(rawGateType, srcGate, dstSlotPtr, expertFfnDim, _dim);
        AlignHybridTensorToBuffer(rawUpType, srcUp, dstSlotPtr + gateAligned, expertFfnDim, _dim);
        AlignHybridTensorToBuffer(lw.FfnDownExpsType, srcDown, dstSlotPtr + gateAligned + upAligned, _dim, expertFfnDim);

        return gateAligned + upAligned + downAligned;
    }

    private ulong GetHostedSlotGpuAddress(int slotIdx)
    {
        int segIdx = slotIdx / _slotsPerSegment;
        int localIdx = slotIdx % _slotsPerSegment;
        return _expertSegments[segIdx].GPUVirtualAddress + (ulong)localIdx * _maxAlignedSlotBytes;
    }

    private bool RecordSharedExpertIntoFfnOut(
        ID3D12GraphicsCommandList cmd,
        D3D12LayerWeights lw,
        LayerWeights lwHost,
        int modelLayer,
        int expertFfnDim,
        bool hasShexp,
        bool hasShexpGate)
    {
        if (!hasShexp) return false;

        int shexpFfnDim = ResolveSharedExpertFfnDim(modelLayer, expertFfnDim);
        DispatchGemv(cmd, lw.FfnGateShexpType, _dShexpGate!, _dMlpNorm, lw.FfnGateShexpWeight!.GPUVirtualAddress, _dim, shexpFfnDim);
        DispatchGemv(cmd, lw.FfnUpShexpType, _dShexpUp!, _dMlpNorm, lw.FfnUpShexpWeight!.GPUVirtualAddress, _dim, shexpFfnDim);
        cmd.ResourceBarrierUnorderedAccessView(null!);

        DispatchSwiGLU(cmd, _dShexpGate!, _dShexpUp!, _dShexpAct!, shexpFfnDim);
        cmd.ResourceBarrierUnorderedAccessView(null!);

        DispatchGemv(cmd, lw.FfnDownShexpType, _dExpertDownOut!, _dShexpAct!, lw.FfnDownShexpWeight!.GPUVirtualAddress, shexpFfnDim, _dim);
        cmd.ResourceBarrierUnorderedAccessView(null!);

        if (hasShexpGate)
        {
            if (_dShexpGateScalar == null) _dShexpGateScalar = _ctx.CreateDeviceBuffer(sizeof(float));
            var dShexpGateW = GetOrCreateShexpGateWeight(modelLayer, lwHost.FfnGateInpShexpWeight);
            _ctx.DispatchMoeSharedExpertGate(cmd, _dMlpNorm, dShexpGateW, _dShexpGateScalar, _dim);
            cmd.ResourceBarrierUnorderedAccessView(_dShexpGateScalar);
            _ctx.DispatchVecAddWeightedFromBuffer(cmd, _dFfnOut!, _dExpertDownOut!, _dShexpGateScalar, 0, _dim, accumulate: 0);
        }
        else
        {
            DispatchVecAddWeighted(cmd, _dExpertDownOut!, _dFfnOut!, 1.0f, _dim, accumulate: 0);
        }
        cmd.ResourceBarrierUnorderedAccessView(_dFfnOut!);
        return true;
    }

    /// <summary>
    /// Executes one token's MoE layer using Hosted MoE (VRAM hits + dynamic PCIe promotions +
    /// concurrent CPU SIMD overflow from <see cref="HostRamExpertArena"/>).
    /// Expects <c>_dMlpNorm</c> populated in active command list, and leaves caller
    /// ready in a newly opened command list with <c>_dFfnOut</c> populated.
    /// </summary>
    private void ExecuteHostedMoeSingleToken(
        D3D12LayerWeights lw,
        int modelLayer,
        int expertFfnDim,
        int numExperts,
        int topK,
        bool hasShexp,
        bool hasShexpGate)
    {
        var lwHost = _weights.Layers[modelLayer];
        var cmd = _ctx.CommandList;

        // 1. Router GEMV + GPU Softmax TopK + Shared Expert inside Phase 1 GPU command list
        DispatchGemvBias(cmd, GgufType.F32, _dRouterLogits!, _dMlpNorm, lw.FfnGateInpWeight!.GPUVirtualAddress, _dim, numExperts, lw.FfnGateInpBias);
        cmd.ResourceBarrierUnorderedAccessView(_dRouterLogits!);

        _dTopKIndices ??= _ctx.CreateDeviceBuffer((ulong)(topK * sizeof(uint)));
        _dTopKWeights ??= _ctx.CreateDeviceBuffer((ulong)(topK * sizeof(float)));
        _ctx.DispatchMoeRouterSoftmaxTopK(cmd, _dRouterLogits!, _dTopKIndices, _dTopKWeights, numExperts, topK, _weights.NormTopK);
        cmd.ResourceBarrierUnorderedAccessView(_dTopKIndices);
        cmd.ResourceBarrierUnorderedAccessView(_dTopKWeights);

        bool ffnOutInitialized = RecordSharedExpertIntoFfnOut(cmd, lw, lwHost, modelLayer, expertFfnDim, hasShexp, hasShexpGate);

        // Copy TopK indices, TopK weights, and normalized input activation back for Phase 2 scheduling
        ulong idxBytes = (ulong)(topK * sizeof(uint));
        ulong wBytes = (ulong)(topK * sizeof(float));
        cmd.ResourceBarrierTransition(_dTopKIndices, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
        cmd.ResourceBarrierTransition(_dTopKWeights, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
        cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.UnorderedAccess, ResourceStates.CopySource);

        cmd.CopyBufferRegion(_readbackTopK!, 0, _dTopKIndices, 0, idxBytes);
        cmd.CopyBufferRegion(_readbackTopK!, idxBytes, _dTopKWeights, 0, wBytes);
        cmd.CopyBufferRegion(_readbackNormX!, 0, _dMlpNorm, 0, (ulong)(_dim * sizeof(float)));

        cmd.ResourceBarrierTransition(_dTopKIndices, ResourceStates.CopySource, ResourceStates.Common);
        cmd.ResourceBarrierTransition(_dTopKWeights, ResourceStates.CopySource, ResourceStates.Common);
        cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.CopySource, ResourceStates.Common);

        _ctx.EndCommandsAndExecute();
        _ctx.Synchronize();

        int* topIndices = (int*)_pReadbackTopK;
        float* topWeights = (float*)(_pReadbackTopK + idxBytes);
        ExecuteHostedMoeCoScheduledStep(
            lw,
            lwHost,
            modelLayer,
            expertFfnDim,
            topK,
            topIndices,
            topWeights,
            _pReadbackNormX,
            ffnOutInitialized,
            normBatchSourceOffsetBytes: null,
            deferredShexp: false,
            deferredHasShexpGate: false);
    }

    private static bool SupportsGemmBatch(GgufType type) => type is not (GgufType.MXFP4 or GgufType.NVFP4);

    /// <summary>
    /// Executes Hosted MoE across <paramref name="chunkSize"/> tokens using chunk-level expert grouping:
    /// deduplicates routed experts across all tokens in the chunk, runs batched GPU GEMM
    /// (<see cref="DispatchGemmBatch"/>) per unique GPU expert and batched CPU SIMD
    /// (<see cref="QuantKernels.MatMulBatch"/>) per unique CPU expert concurrently, synchronizing once per layer.
    /// Leaves a newly opened command list with <c>_dMlpOutBatch</c> populated in <see cref="ResourceStates.UnorderedAccess"/>.
    /// </summary>
    private void ExecuteHostedMoeBatchChunk(
        D3D12LayerWeights lw,
        int modelLayer,
        int expertFfnDim,
        int numExperts,
        int topK,
        int chunkSize,
        bool hasShexp,
        bool hasShexpGate)
    {
        EnsureHostedMoeBatchScratchBuffers(chunkSize);
        var lwHost = _weights.Layers[modelLayer];
        var cmd = _ctx.CommandList;

        // 1. Batched Router GEMM + Batched GPU Softmax TopK
        DispatchGemmBatch(cmd, GgufType.F32, _dRouterLogitsBatch!, _dMlpNormBatch!, lw.FfnGateInpWeight!.GPUVirtualAddress, _dim, numExperts, chunkSize, lw.FfnGateInpBias);
        cmd.ResourceBarrierUnorderedAccessView(_dRouterLogitsBatch!);

        _ctx.DispatchMoeRouterSoftmaxTopK(cmd, _dRouterLogitsBatch!, _dTopKIndicesBatch!, _dTopKWeightsBatch!, numExperts, topK, _weights.NormTopK, chunkSize);
        cmd.ResourceBarrierUnorderedAccessView(_dTopKIndicesBatch!);
        cmd.ResourceBarrierUnorderedAccessView(_dTopKWeightsBatch!);

        ulong allIdxBytes = (ulong)(chunkSize * topK * sizeof(uint));
        ulong allWBytes = (ulong)(chunkSize * topK * sizeof(float));
        ulong allNormBytes = (ulong)(chunkSize * _dim * sizeof(float));

        cmd.ResourceBarrierTransition(_dTopKIndicesBatch!, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
        cmd.ResourceBarrierTransition(_dTopKWeightsBatch!, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
        cmd.ResourceBarrierTransition(_dMlpNormBatch!, ResourceStates.UnorderedAccess, ResourceStates.CopySource);

        cmd.CopyBufferRegion(_readbackTopK!, 0, _dTopKIndicesBatch!, 0, allIdxBytes);
        cmd.CopyBufferRegion(_readbackTopK!, allIdxBytes, _dTopKWeightsBatch!, 0, allWBytes);
        cmd.CopyBufferRegion(_readbackNormXBatch!, 0, _dMlpNormBatch!, 0, allNormBytes);

        cmd.ResourceBarrierTransition(_dTopKIndicesBatch!, ResourceStates.CopySource, ResourceStates.Common);
        cmd.ResourceBarrierTransition(_dTopKWeightsBatch!, ResourceStates.CopySource, ResourceStates.Common);
        cmd.ResourceBarrierTransition(_dMlpNormBatch!, ResourceStates.CopySource, ResourceStates.Common);

        _ctx.EndCommandsAndExecute();
        _ctx.Synchronize();
        Interlocked.Increment(ref _hostedMoeBatchSyncCount);

        int* allIndices = (int*)_pReadbackTopK;
        float* allWeights = (float*)(_pReadbackTopK + allIdxBytes);

        // 2. Chunk-level expert deduplication & grouping across all chunkSize * topK routed slots
        int[] expToGroup = _moeBatchExpToGroup!;
        HostedMoeUniqueGroup[] groups = _moeBatchGroups!;
        HostedMoeTokenWeight[] occPairs = _moeBatchOccPairs!;
        int[] missOrder = _moeBatchMissGroupOrder!;
        int[] protectedExperts = _moeBatchProtectedExperts!;

        int uniqueCount = 0;
        int totalPairs = 0;

        for (int t = 0; t < chunkSize; t++)
        {
            int* tokIndices = allIndices + (long)t * topK;
            float* tokWeights = allWeights + (long)t * topK;
            _routingProfile?.RecordActivations(modelLayer, new ReadOnlySpan<int>(tokIndices, topK), new ReadOnlySpan<float>(tokWeights, topK));

            for (int k = 0; k < topK; k++)
            {
                int expIdx = tokIndices[k];
                float w = tokWeights[k];
                if ((uint)expIdx >= (uint)numExperts || w == 0f)
                    continue;

                int g = expToGroup[expIdx];
                if (g < 0)
                {
                    g = uniqueCount++;
                    expToGroup[expIdx] = g;
                    groups[g] = new HostedMoeUniqueGroup
                    {
                        ExpertIdx = expIdx,
                        SlotIdx = -1,
                        PairStart = 0,
                        PairCount = 1,
                        TotalWeight = w,
                        ProfileScore = _routingProfile != null ? _routingProfile.GetScore(modelLayer, expIdx) : 0.0,
                        Disposition = 2
                    };
                }
                else
                {
                    groups[g].PairCount++;
                    groups[g].TotalWeight += w;
                }
            }
        }

        // Compute prefix offsets and compact (tokenIdx, weight) pairs contiguously per unique expert
        // (merging duplicate (expert, token) occurrences if any so GPU scatter-add is strictly race-free)
        int runningStart = 0;
        for (int g = 0; g < uniqueCount; g++)
        {
            groups[g].PairStart = runningStart;
            runningStart += groups[g].PairCount;
            groups[g].PairCount = 0; // Reuse as write cursor
        }

        for (int t = 0; t < chunkSize; t++)
        {
            int* tokIndices = allIndices + (long)t * topK;
            float* tokWeights = allWeights + (long)t * topK;
            for (int k = 0; k < topK; k++)
            {
                int expIdx = tokIndices[k];
                float w = tokWeights[k];
                if ((uint)expIdx >= (uint)numExperts || w == 0f)
                    continue;

                int g = expToGroup[expIdx];
                int start = groups[g].PairStart;
                int cnt = groups[g].PairCount;
                bool merged = false;
                for (int p = 0; p < cnt; p++)
                {
                    if (occPairs[start + p].TokenIdx == t)
                    {
                        occPairs[start + p].Weight += w;
                        merged = true;
                        break;
                    }
                }
                if (!merged)
                {
                    occPairs[start + cnt] = new HostedMoeTokenWeight { TokenIdx = t, Weight = w };
                    groups[g].PairCount = cnt + 1;
                    totalPairs++;
                }
            }
        }

        // Reset expToGroup lookup table cleanly for next layer
        for (int g = 0; g < uniqueCount; g++)
        {
            expToGroup[groups[g].ExpertIdx] = -1;
        }

        // 3. Probe resident slots once per unique expert & classify hits vs peer-owned vs misses
        int protectedCount = 0;
        int gpuHitUnique = 0;
        int gpuHitSlots = 0;
        int activeMissUnique = 0;
        int peerSkippedUnique = 0;
        int peerSkippedSlots = 0;

        bool canPromote = _slotManager != null &&
                          _hostedSlotCapacity > 0 &&
                          !_layerHasExpertBiases![modelLayer] &&
                          _pUploadExpertStaging != null;

        for (int g = 0; g < uniqueCount; g++)
        {
            int expIdx = groups[g].ExpertIdx;
            if (_slotManager != null && _hostedSlotCapacity > 0 && !_layerHasExpertBiases![modelLayer] &&
                _slotManager.TryGetSlot(modelLayer, expIdx, out int slotIdx, out _))
            {
                groups[g].Disposition = 0;
                groups[g].SlotIdx = slotIdx;
                protectedExperts[protectedCount++] = expIdx;
                gpuHitUnique++;
                gpuHitSlots += groups[g].PairCount;
            }
            else if (_slotManager != null && _slotManager.IsPeerOwned(modelLayer, expIdx))
            {
                groups[g].Disposition = 2;
                groups[g].SlotIdx = -1;
                peerSkippedUnique++;
                peerSkippedSlots += groups[g].PairCount;
            }
            else
            {
                missOrder[activeMissUnique++] = g;
            }
        }

        Interlocked.Add(ref _gpuExpertHitCount, gpuHitSlots);

        // Sort active misses descending by ProfileScore, PairCount (chunk reuse), TotalWeight, ascending ExpertIdx
        for (int i = 1; i < activeMissUnique; i++)
        {
            int keyG = missOrder[i];
            ref readonly var key = ref groups[keyG];
            int j = i - 1;
            while (j >= 0)
            {
                ref readonly var prev = ref groups[missOrder[j]];
                bool higher = key.ProfileScore > prev.ProfileScore + 1e-9 ||
                              (Math.Abs(key.ProfileScore - prev.ProfileScore) <= 1e-9 &&
                               (key.PairCount > prev.PairCount ||
                                (key.PairCount == prev.PairCount &&
                                 (key.TotalWeight > prev.TotalWeight + 1e-6f ||
                                  (MathF.Abs(key.TotalWeight - prev.TotalWeight) <= 1e-6f && key.ExpertIdx < prev.ExpertIdx)))));
                if (!higher) break;
                missOrder[j + 1] = missOrder[j];
                j--;
            }
            missOrder[j + 1] = keyG;
        }

        int qStar = 0;
        if (canPromote && activeMissUnique > 0)
        {
            int optimalQ = _coScheduler!.CalculateOptimalGpuExpertCount(activeMissUnique, gpuHitUnique);
            int availSlots = _slotManager!.GetAvailableTransferSlots(modelLayer, new ReadOnlySpan<int>(protectedExperts, 0, protectedCount));
            qStar = Math.Min(optimalQ, Math.Min(availSlots, Math.Min(activeMissUnique, _stagingSlotCapacity)));
        }

        Span<int> xferSegIndices = qStar <= 64 ? stackalloc int[qStar] : new int[qStar];
        Span<ulong> xferSegOffsets = qStar <= 64 ? stackalloc ulong[qStar] : new ulong[qStar];
        Span<ulong> xferCopyBytes = qStar <= 64 ? stackalloc ulong[qStar] : new ulong[qStar];

        var pcieSw = qStar > 0 ? Stopwatch.StartNew() : null;
        int promotedActual = 0;
        int promotedSlots = 0;
        for (int m = 0; m < qStar; m++)
        {
            int g = missOrder[m];
            int expIdx = groups[g].ExpertIdx;
            _slotManager!.AllocateOrEvictSlot(
                modelLayer,
                expIdx,
                new ReadOnlySpan<int>(protectedExperts, 0, protectedCount),
                out int dstSlot,
                out _,
                out _,
                out _);
            if (dstSlot < 0)
            {
                groups[g].Disposition = 2;
                continue;
            }

            protectedExperts[protectedCount++] = expIdx;
            groups[g].Disposition = 1;
            groups[g].SlotIdx = dstSlot;

            ulong stagingOff = (ulong)promotedActual * _maxAlignedSlotBytes;
            ulong slotBytes = StageExpertIntoHostBuffer(lwHost, modelLayer, expIdx, expertFfnDim, _pUploadExpertStaging + stagingOff);

            xferSegIndices[promotedActual] = dstSlot / _slotsPerSegment;
            xferSegOffsets[promotedActual] = (ulong)(dstSlot % _slotsPerSegment) * _maxAlignedSlotBytes;
            xferCopyBytes[promotedActual] = slotBytes;
            promotedActual++;
            promotedSlots += groups[g].PairCount;
            _hostedActiveSlots = Math.Max(_hostedActiveSlots, _slotManager.OccupiedSlotCount);
        }
        pcieSw?.Stop();
        Interlocked.Add(ref _gpuExpertTransferCount, promotedSlots);

        int cpuUniqueCount = 0;
        int cpuRoutedSlots = 0;
        for (int g = 0; g < uniqueCount; g++)
        {
            if (groups[g].Disposition == 2)
            {
                cpuUniqueCount++;
                cpuRoutedSlots += groups[g].PairCount;
            }
        }
        Interlocked.Add(ref _cpuExpertOverflowCount, cpuRoutedSlots);

        // Pack GPU unique experts' (TokenIdx, Weight) pairs contiguously into _pUploadMoeTokenPairs
        int gpuGroupCount = gpuHitUnique + promotedActual;
        int gpuPairUploadCursor = 0;
        Span<int> gpuGroupUploadStarts = gpuGroupCount <= 256 ? stackalloc int[gpuGroupCount] : new int[gpuGroupCount];
        Span<int> gpuGroupIndices = gpuGroupCount <= 256 ? stackalloc int[gpuGroupCount] : new int[gpuGroupCount];
        int gpuFill = 0;

        for (int g = 0; g < uniqueCount; g++)
        {
            if (groups[g].Disposition <= 1)
            {
                int cnt = groups[g].PairCount;
                int srcStart = groups[g].PairStart;
                gpuGroupIndices[gpuFill] = g;
                gpuGroupUploadStarts[gpuFill] = gpuPairUploadCursor;
                for (int p = 0; p < cnt; p++)
                {
                    int off = (gpuPairUploadCursor + p) * 2;
                    _pUploadMoeTokenPairs![off] = (uint)occPairs[srcStart + p].TokenIdx;
                    _pUploadMoeTokenPairs![off + 1] = BitConverter.SingleToUInt32Bits(occPairs[srcStart + p].Weight);
                }
                gpuPairUploadCursor += cnt;
                gpuFill++;
            }
        }

        // 4. Submit single batched GPU command list BEFORE launching batched CPU SIMD overflow
        bool needGpuCommand = hasShexp || gpuGroupCount > 0;
        Stopwatch? gpuSw = null;
        if (needGpuCommand)
        {
            gpuSw = Stopwatch.StartNew();
            _ctx.BeginCommands();
            cmd = _ctx.CommandList;

            if (promotedActual > 0)
            {
                Span<bool> segTouched = _expertSegments.Count <= 256 ? stackalloc bool[_expertSegments.Count] : new bool[_expertSegments.Count];
                for (int m = 0; m < promotedActual; m++)
                {
                    int seg = xferSegIndices[m];
                    if (!segTouched[seg])
                    {
                        cmd.ResourceBarrierTransition(_expertSegments[seg], ResourceStates.Common, ResourceStates.CopyDest);
                        segTouched[seg] = true;
                    }
                    cmd.CopyBufferRegion(
                        _expertSegments[seg],
                        xferSegOffsets[m],
                        _uploadExpertStaging!,
                        (ulong)m * _maxAlignedSlotBytes,
                        xferCopyBytes[m]);
                }
                for (int s = 0; s < segTouched.Length; s++)
                {
                    if (segTouched[s])
                    {
                        cmd.ResourceBarrierTransition(_expertSegments[s], ResourceStates.CopyDest, ResourceStates.Common);
                    }
                }
            }

            if (gpuPairUploadCursor > 0)
            {
                ulong pairCopyBytes = (ulong)gpuPairUploadCursor * 2UL * sizeof(uint);
                cmd.ResourceBarrierTransition(_dMoeTokenPairs!, ResourceStates.Common, ResourceStates.CopyDest);
                cmd.CopyBufferRegion(_dMoeTokenPairs!, 0, _uploadMoeTokenPairs!, 0, pairCopyBytes);
                cmd.ResourceBarrierTransition(_dMoeTokenPairs!, ResourceStates.CopyDest, ResourceStates.NonPixelShaderResource);
            }

            if (hasShexp)
            {
                int shexpFfnDim = ResolveSharedExpertFfnDim(modelLayer, expertFfnDim);
                if (SupportsGemmBatch(lw.FfnGateShexpType) && SupportsGemmBatch(lw.FfnUpShexpType) && SupportsGemmBatch(lw.FfnDownShexpType))
                {
                    DispatchGemmBatch(cmd, lw.FfnGateShexpType, _dShexpGateBatch!, _dMlpNormBatch!, lw.FfnGateShexpWeight!.GPUVirtualAddress, _dim, shexpFfnDim, chunkSize);
                    DispatchGemmBatch(cmd, lw.FfnUpShexpType, _dShexpUpBatch!, _dMlpNormBatch!, lw.FfnUpShexpWeight!.GPUVirtualAddress, _dim, shexpFfnDim, chunkSize);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    DispatchSwiGLU(cmd, _dShexpGateBatch!, _dShexpUpBatch!, _dShexpActBatch!, chunkSize * shexpFfnDim);
                    cmd.ResourceBarrierUnorderedAccessView(null!);

                    DispatchGemmBatch(cmd, lw.FfnDownShexpType, _dMlpOutBatch!, _dShexpActBatch!, lw.FfnDownShexpWeight!.GPUVirtualAddress, shexpFfnDim, _dim, chunkSize);
                    cmd.ResourceBarrierUnorderedAccessView(_dMlpOutBatch!);

                    if (hasShexpGate)
                    {
                        var dShexpGateW = GetOrCreateShexpGateWeight(modelLayer, lwHost.FfnGateInpShexpWeight);
                        cmd.SetComputeRootSignature(_sigMoeShexpGateScaleBatch!);
                        cmd.SetPipelineState(_psoMoeShexpGateScaleBatch!);
                        uint* sgConsts = stackalloc uint[2];
                        sgConsts[0] = (uint)_dim;
                        sgConsts[1] = (uint)chunkSize;
                        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)sgConsts, 0);
                        cmd.SetComputeRootUnorderedAccessView(1, dShexpGateW.GPUVirtualAddress);
                        cmd.SetComputeRootUnorderedAccessView(2, _dMlpNormBatch!.GPUVirtualAddress);
                        cmd.SetComputeRootUnorderedAccessView(3, _dMlpOutBatch!.GPUVirtualAddress);
                        cmd.Dispatch((uint)chunkSize, 1, 1);
                        cmd.ResourceBarrierUnorderedAccessView(_dMlpOutBatch!);
                    }
                }
                else
                {
                    // Fallback per-token shared expert for MXFP4 inside the same single command list
                    ulong vecBytes = (ulong)_dim * sizeof(float);
                    cmd.ResourceBarrierTransition(_dMlpOutBatch!, ResourceStates.Common, ResourceStates.CopyDest);
                    for (int t = 0; t < chunkSize; t++)
                    {
                        ulong off = (ulong)t * vecBytes;
                        cmd.ResourceBarrierTransition(_dMlpNorm, t == 0 ? ResourceStates.Common : ResourceStates.UnorderedAccess, ResourceStates.CopyDest);
                        cmd.CopyBufferRegion(_dMlpNorm, 0, _dMlpNormBatch!, off, vecBytes);
                        cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);

                        RecordSharedExpertIntoFfnOut(cmd, lw, lwHost, modelLayer, expertFfnDim, hasShexp: true, hasShexpGate);

                        cmd.ResourceBarrierTransition(_dFfnOut!, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                        cmd.CopyBufferRegion(_dMlpOutBatch!, off, _dFfnOut!, 0, vecBytes);
                        cmd.ResourceBarrierTransition(_dFfnOut!, ResourceStates.CopySource, ResourceStates.UnorderedAccess);
                    }
                    cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.UnorderedAccess, ResourceStates.Common);
                    cmd.ResourceBarrierTransition(_dMlpOutBatch!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                }
            }
            else
            {
                cmd.SetComputeRootSignature(_sigMoeZeroBuffer!);
                cmd.SetPipelineState(_psoMoeZeroBuffer!);
                uint totalZero = (uint)(chunkSize * _dim);
                cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&totalZero), 0);
                cmd.SetComputeRootUnorderedAccessView(1, _dMlpOutBatch!.GPUVirtualAddress);
                cmd.Dispatch((totalZero + 255) / 256, 1, 1);
                cmd.ResourceBarrierUnorderedAccessView(_dMlpOutBatch!);
            }

            if (gpuGroupCount > 0)
            {
                GgufType gateType = _layerGateGpuType![modelLayer];
                GgufType upType = _layerUpGpuType![modelLayer];
                GgufType downType = _layerDownGpuType![modelLayer];
                ulong gateAligned = _layerGateAlignedBytes![modelLayer];
                ulong upAligned = _layerUpAlignedBytes![modelLayer];
                bool batchable = SupportsGemmBatch(gateType) && SupportsGemmBatch(upType) && SupportsGemmBatch(downType);

                uint* gConsts = stackalloc uint[3];
                for (int gi = 0; gi < gpuGroupCount; gi++)
                {
                    int g = gpuGroupIndices[gi];
                    int pairStart = gpuGroupUploadStarts[gi];
                    int mU = groups[g].PairCount;
                    ulong slotVa = GetHostedSlotGpuAddress(groups[g].SlotIdx);

                    // Gather mU token vectors from _dMlpNormBatch into _dExpertInBatch
                    cmd.SetComputeRootSignature(_sigMoeGatherTokens!);
                    cmd.SetPipelineState(_psoMoeGatherTokens!);
                    gConsts[0] = (uint)pairStart;
                    gConsts[1] = (uint)mU;
                    gConsts[2] = (uint)_dim;
                    cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)gConsts, 0);
                    cmd.SetComputeRootShaderResourceView(1, _dMoeTokenPairs!.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(2, _dMlpNormBatch!.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(3, _dExpertInBatch!.GPUVirtualAddress);
                    cmd.Dispatch(((uint)(mU * _dim) + 255) / 256, 1, 1);
                    cmd.ResourceBarrierUnorderedAccessView(_dExpertInBatch!);

                    if (mU == 1)
                    {
                        DispatchGemv(cmd, gateType, _dExpertGateBatch!, _dExpertInBatch!, slotVa, _dim, expertFfnDim);
                        DispatchGemv(cmd, upType, _dExpertUpBatch!, _dExpertInBatch!, slotVa + gateAligned, _dim, expertFfnDim);
                        cmd.ResourceBarrierUnorderedAccessView(null!);

                        DispatchSwiGLU(cmd, _dExpertGateBatch!, _dExpertUpBatch!, _dExpertActBatch!, expertFfnDim);
                        cmd.ResourceBarrierUnorderedAccessView(null!);

                        DispatchGemv(cmd, downType, _dExpertDownOutBatch!, _dExpertActBatch!, slotVa + gateAligned + upAligned, expertFfnDim, _dim);
                        cmd.ResourceBarrierUnorderedAccessView(null!);
                    }
                    else if (batchable)
                    {
                        DispatchGemmBatch(cmd, gateType, _dExpertGateBatch!, _dExpertInBatch!, slotVa, _dim, expertFfnDim, mU);
                        DispatchGemmBatch(cmd, upType, _dExpertUpBatch!, _dExpertInBatch!, slotVa + gateAligned, _dim, expertFfnDim, mU);
                        cmd.ResourceBarrierUnorderedAccessView(null!);

                        DispatchSwiGLU(cmd, _dExpertGateBatch!, _dExpertUpBatch!, _dExpertActBatch!, mU * expertFfnDim);
                        cmd.ResourceBarrierUnorderedAccessView(null!);

                        DispatchGemmBatch(cmd, downType, _dExpertDownOutBatch!, _dExpertActBatch!, slotVa + gateAligned + upAligned, expertFfnDim, _dim, mU);
                        cmd.ResourceBarrierUnorderedAccessView(null!);
                    }
                    else
                    {
                        // MXFP4/NVFP4 multi-token fallback via per-token GEMV inside the same command list
                        ulong vecBytes = (ulong)_dim * sizeof(float);
                        for (int j = 0; j < mU; j++)
                        {
                            cmd.ResourceBarrierTransition(_dMlpNorm, j == 0 ? ResourceStates.Common : ResourceStates.UnorderedAccess, ResourceStates.CopyDest);
                            cmd.ResourceBarrierTransition(_dExpertInBatch!, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                            cmd.CopyBufferRegion(_dMlpNorm, 0, _dExpertInBatch!, (ulong)j * vecBytes, vecBytes);
                            cmd.ResourceBarrierTransition(_dExpertInBatch!, ResourceStates.CopySource, ResourceStates.UnorderedAccess);
                            cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);

                            DispatchGemv(cmd, gateType, _dExpertGate!, _dMlpNorm, slotVa, _dim, expertFfnDim);
                            DispatchGemv(cmd, upType, _dExpertUp!, _dMlpNorm, slotVa + gateAligned, _dim, expertFfnDim);
                            cmd.ResourceBarrierUnorderedAccessView(null!);
                            DispatchSwiGLU(cmd, _dExpertGate!, _dExpertUp!, _dExpertAct!, expertFfnDim);
                            cmd.ResourceBarrierUnorderedAccessView(null!);
                            DispatchGemv(cmd, downType, _dExpertDownOut!, _dExpertAct!, slotVa + gateAligned + upAligned, expertFfnDim, _dim);
                            cmd.ResourceBarrierUnorderedAccessView(null!);

                            cmd.ResourceBarrierTransition(_dExpertDownOut!, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                            cmd.ResourceBarrierTransition(_dExpertDownOutBatch!, ResourceStates.UnorderedAccess, ResourceStates.CopyDest);
                            cmd.CopyBufferRegion(_dExpertDownOutBatch!, (ulong)j * vecBytes, _dExpertDownOut!, 0, vecBytes);
                            cmd.ResourceBarrierTransition(_dExpertDownOutBatch!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                            cmd.ResourceBarrierTransition(_dExpertDownOut!, ResourceStates.CopySource, ResourceStates.UnorderedAccess);
                        }
                        cmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.UnorderedAccess, ResourceStates.Common);
                    }

                    // Weighted scatter-add into _dMlpOutBatch (race-free: token indices per group are unique + UAV barrier)
                    cmd.SetComputeRootSignature(_sigMoeScatterAddTokens!);
                    cmd.SetPipelineState(_psoMoeScatterAddTokens!);
                    cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)gConsts, 0);
                    cmd.SetComputeRootShaderResourceView(1, _dMoeTokenPairs!.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(2, _dExpertDownOutBatch!.GPUVirtualAddress);
                    cmd.SetComputeRootUnorderedAccessView(3, _dMlpOutBatch!.GPUVirtualAddress);
                    cmd.Dispatch(((uint)(mU * _dim) + 255) / 256, 1, 1);
                    cmd.ResourceBarrierUnorderedAccessView(_dMlpOutBatch!);
                }

                cmd.ResourceBarrierTransition(_dExpertDownOutBatch!, ResourceStates.UnorderedAccess, ResourceStates.Common);
            }

            if (gpuPairUploadCursor > 0)
            {
                cmd.ResourceBarrierTransition(_dMoeTokenPairs!, ResourceStates.NonPixelShaderResource, ResourceStates.Common);
            }

            _ctx.EndCommandsAndExecute();
        }

        // 5. Concurrently execute remaining CPU unique experts using batched SIMD (MatMulBatch) + parallel single-token workers
        Stopwatch? cpuSw = null;
        if (cpuUniqueCount > 0)
        {
            cpuSw = Stopwatch.StartNew();
            ExecuteHostedMoeCpuChunkGrouped(lwHost, modelLayer, expertFfnDim, chunkSize, groups, uniqueCount, occPairs);
            cpuSw.Stop();
        }

        // 6. Single sync per layer joining GPU batch + CPU batch, then merge CPU output into _dMlpOutBatch
        if (gpuSw != null)
        {
            _ctx.Synchronize();
            Interlocked.Increment(ref _hostedMoeBatchSyncCount);
            gpuSw.Stop();

            long singleSlotBytes = checked((long)_maxAlignedSlotBytes);
            if (promotedActual > 0 && pcieSw != null)
            {
                _coScheduler?.RecordPcieTransfer(promotedActual * singleSlotBytes, Math.Max(0.01, pcieSw.Elapsed.TotalMilliseconds));
            }
            if (gpuGroupCount > 0)
            {
                _coScheduler?.RecordGpuExecution(gpuGroupCount * singleSlotBytes, Math.Max(0.01, gpuSw.Elapsed.TotalMilliseconds));
            }
        }

        if (cpuUniqueCount > 0 && cpuSw != null)
        {
            _coScheduler?.RecordCpuExecution(cpuUniqueCount * (long)_maxAlignedSlotBytes, Math.Max(0.01, cpuSw.Elapsed.TotalMilliseconds));
        }

        _ctx.BeginCommands();
        var finalCmd = _ctx.CommandList;

        if (cpuUniqueCount > 0)
        {
            ulong totalMlpBytes = (ulong)(chunkSize * _dim * sizeof(float));
            finalCmd.ResourceBarrierTransition(_dExpertDownOutBatch!, ResourceStates.Common, ResourceStates.CopyDest);
            finalCmd.CopyBufferRegion(_dExpertDownOutBatch!, 0, _uploadMlpOutBatch!, 0, totalMlpBytes);
            finalCmd.ResourceBarrierTransition(_dExpertDownOutBatch!, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);

            if (needGpuCommand)
            {
                DispatchVecAdd(finalCmd, _dExpertDownOutBatch!, _dMlpOutBatch!, chunkSize * _dim);
            }
            else
            {
                DispatchVecAddWeighted(finalCmd, _dExpertDownOutBatch!, _dMlpOutBatch!, 1.0f, chunkSize * _dim, accumulate: 0);
            }
            finalCmd.ResourceBarrierUnorderedAccessView(_dMlpOutBatch!);
            finalCmd.ResourceBarrierTransition(_dExpertDownOutBatch!, ResourceStates.UnorderedAccess, ResourceStates.Common);
        }
        else if (!needGpuCommand)
        {
            finalCmd.SetComputeRootSignature(_sigMoeZeroBuffer!);
            finalCmd.SetPipelineState(_psoMoeZeroBuffer!);
            uint totalZero = (uint)(chunkSize * _dim);
            finalCmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&totalZero), 0);
            finalCmd.SetComputeRootUnorderedAccessView(1, _dMlpOutBatch!.GPUVirtualAddress);
            finalCmd.Dispatch((totalZero + 255) / 256, 1, 1);
            finalCmd.ResourceBarrierUnorderedAccessView(_dMlpOutBatch!);
        }
    }

    private void ExecuteHostedMoeCpuChunkGrouped(
        LayerWeights lwHost,
        int modelLayer,
        int expertFfnDim,
        int chunkSize,
        HostedMoeUniqueGroup[] groups,
        int uniqueCount,
        HostedMoeTokenWeight[] occPairs)
    {
        bool fused = _layerHasFusedExps![modelLayer];
        GgufType gateType = fused ? lwHost.FfnGateUpExpsType : lwHost.FfnGateExpsType;
        GgufType upType = fused ? lwHost.FfnGateUpExpsType : lwHost.FfnUpExpsType;
        GgufType downType = lwHost.FfnDownExpsType;

        long gateRowBytes = GgufTypes.GetRowBytes(gateType, _dim);
        long halfFusedBytes = (long)expertFfnDim * gateRowBytes;
        long fusedSliceBytes = halfFusedBytes * 2L;
        long gateSliceBytes = (long)expertFfnDim * gateRowBytes;
        long upSliceBytes = (long)expertFfnDim * GgufTypes.GetRowBytes(upType, _dim);
        long downSliceBytes = (long)_dim * GgufTypes.GetRowBytes(downType, expertFfnDim);

        int dim = _dim;
        int normSumsStride = Math.Max(1, (dim + 31) / 32);
        int actSumsStride = Math.Max(1, (expertFfnDim + 31) / 32);

        new Span<float>(_pUploadMlpOutBatch, chunkSize * dim).Clear();

        if (dim >= 32)
        {
            for (int t = 0; t < chunkSize; t++)
            {
                QuantKernels.ComputeBlockSums32(_pReadbackNormXBatch + (long)t * dim, _cpuMoeAllNormXSums + (long)t * normSumsStride, dim);
            }
        }

        // Partition CPU unique experts into multi-token batched (m_u >= 2 -> QuantKernels.MatMulBatch)
        // and single-token occurrences (m_u == 1 -> Parallel.For across experts)
        int singleCount = 0;
        Span<int> singleGroups = uniqueCount <= 256 ? stackalloc int[uniqueCount] : new int[uniqueCount];

        for (int g = 0; g < uniqueCount; g++)
        {
            if (groups[g].Disposition != 2) continue;

            int mU = groups[g].PairCount;
            if (mU == 1)
            {
                singleGroups[singleCount++] = g;
                continue;
            }

            int expIdx = groups[g].ExpertIdx;
            int pairStart = groups[g].PairStart;
            byte* expGate = fused
                ? lwHost.FfnGateUpExpsWeight + (long)expIdx * fusedSliceBytes
                : lwHost.FfnGateExpsWeight + (long)expIdx * gateSliceBytes;
            byte* expUp = fused
                ? expGate + halfFusedBytes
                : lwHost.FfnUpExpsWeight + (long)expIdx * upSliceBytes;
            byte* expDown = lwHost.FfnDownExpsWeight + (long)expIdx * downSliceBytes;

            for (int j = 0; j < mU; j++)
            {
                int tok = occPairs[pairStart + j].TokenIdx;
                Buffer.MemoryCopy(_pReadbackNormXBatch + (long)tok * dim, _cpuMoeXBatch + (long)j * dim, (ulong)dim * sizeof(float), (ulong)dim * sizeof(float));
                if (dim >= 32)
                {
                    Buffer.MemoryCopy(_cpuMoeAllNormXSums + (long)tok * normSumsStride, _cpuMoeXSumsBatch + (long)j * normSumsStride, (ulong)normSumsStride * sizeof(float), (ulong)normSumsStride * sizeof(float));
                }
            }

            float* gateSumsPtr = dim >= 32 ? _cpuMoeXSumsBatch : null;
            QuantKernels.MatMulBatch(gateType, expGate, _cpuMoeXBatch, _cpuMoeGateBatch, dim, expertFfnDim, mU, gateSumsPtr);
            if (lwHost.FfnGateExpsBias != null)
            {
                float* bGate = lwHost.FfnGateExpsBias + (long)expIdx * expertFfnDim;
                for (int j = 0; j < mU; j++)
                {
                    QuantKernels.VecAdd(bGate, _cpuMoeGateBatch + (long)j * expertFfnDim, expertFfnDim);
                }
            }

            QuantKernels.MatMulBatch(upType, expUp, _cpuMoeXBatch, _cpuMoeUpBatch, dim, expertFfnDim, mU, gateSumsPtr);
            if (lwHost.FfnUpExpsBias != null)
            {
                float* bUp = lwHost.FfnUpExpsBias + (long)expIdx * expertFfnDim;
                for (int j = 0; j < mU; j++)
                {
                    QuantKernels.VecAdd(bUp, _cpuMoeUpBatch + (long)j * expertFfnDim, expertFfnDim);
                }
            }

            QuantKernels.SwiGLU(_cpuMoeGateBatch, _cpuMoeUpBatch, _cpuMoeActBatch, mU * expertFfnDim);

            float* downSumsPtr = null;
            if (downType == GgufType.Q4_K && expertFfnDim >= 32)
            {
                for (int j = 0; j < mU; j++)
                {
                    QuantKernels.ComputeBlockSums32(_cpuMoeActBatch + (long)j * expertFfnDim, _cpuMoeActSumsBatch + (long)j * actSumsStride, expertFfnDim);
                }
                downSumsPtr = _cpuMoeActSumsBatch;
            }

            QuantKernels.MatMulBatch(downType, expDown, _cpuMoeActBatch, _cpuMoeDownBatch, expertFfnDim, dim, mU, downSumsPtr);
            if (lwHost.FfnDownExpsBias != null)
            {
                float* bDown = lwHost.FfnDownExpsBias + (long)expIdx * dim;
                for (int j = 0; j < mU; j++)
                {
                    QuantKernels.VecAdd(bDown, _cpuMoeDownBatch + (long)j * dim, dim);
                }
            }

            for (int j = 0; j < mU; j++)
            {
                int tok = occPairs[pairStart + j].TokenIdx;
                float w = occPairs[pairStart + j].Weight;
                QuantKernels.VecAddWeighted(_cpuMoeDownBatch + (long)j * dim, _pUploadMlpOutBatch + (long)tok * dim, w, dim);
            }
        }

        if (singleCount > 0)
        {
            int[] sExpArr = new int[singleCount];
            int[] sTokArr = new int[singleCount];
            float[] sWtArr = new float[singleCount];
            for (int i = 0; i < singleCount; i++)
            {
                int g = singleGroups[i];
                sExpArr[i] = groups[g].ExpertIdx;
                int pStart = groups[g].PairStart;
                sTokArr[i] = occPairs[pStart].TokenIdx;
                sWtArr[i] = occPairs[pStart].Weight;
            }

            nint normBasePtr = (nint)_pReadbackNormXBatch;
            nint normSumsBasePtr = (nint)_cpuMoeAllNormXSums;
            nint singleOutsBasePtr = (nint)_cpuMoeSingleOuts;
            int workerCap = Math.Min(singleCount, _expertWorkspaces!.Length);

            void RunWorker(int workerId)
            {
                var ws = _expertWorkspaces![workerId];
                fixed (float* pGate = ws.Gate, pUp = ws.Up, pAct = ws.Act, pActSums = ws.ActSums)
                {
                    for (int i = workerId; i < singleCount; i += workerCap)
                    {
                        int expIdx = sExpArr[i];
                        int tok = sTokArr[i];
                        float* normX = (float*)normBasePtr + (long)tok * dim;
                        float* normSums = dim >= 32 ? ((float*)normSumsBasePtr + (long)tok * normSumsStride) : null;
                        float* dstDown = (float*)singleOutsBasePtr + (long)i * dim;

                        byte* expGate = fused
                            ? lwHost.FfnGateUpExpsWeight + (long)expIdx * fusedSliceBytes
                            : lwHost.FfnGateExpsWeight + (long)expIdx * gateSliceBytes;
                        byte* expUp = fused
                            ? expGate + halfFusedBytes
                            : lwHost.FfnUpExpsWeight + (long)expIdx * upSliceBytes;
                        byte* expDown = lwHost.FfnDownExpsWeight + (long)expIdx * downSliceBytes;

                        QuantKernels.MatVecMul(gateType, expGate, normX, pGate, dim, expertFfnDim, normSums);
                        if (lwHost.FfnGateExpsBias != null)
                            QuantKernels.VecAdd(lwHost.FfnGateExpsBias + (long)expIdx * expertFfnDim, pGate, expertFfnDim);

                        QuantKernels.MatVecMul(upType, expUp, normX, pUp, dim, expertFfnDim, normSums);
                        if (lwHost.FfnUpExpsBias != null)
                            QuantKernels.VecAdd(lwHost.FfnUpExpsBias + (long)expIdx * expertFfnDim, pUp, expertFfnDim);

                        QuantKernels.SwiGLU(pGate, pUp, pAct, expertFfnDim);
                        QuantKernels.ComputeBlockSums32(pAct, pActSums, expertFfnDim);

                        QuantKernels.MatVecMul(downType, expDown, pAct, dstDown, expertFfnDim, dim, pActSums);
                        if (lwHost.FfnDownExpsBias != null)
                            QuantKernels.VecAdd(lwHost.FfnDownExpsBias + (long)expIdx * dim, dstDown, dim);
                    }
                }
            }

            if (workerCap == 1)
            {
                RunWorker(0);
            }
            else
            {
                Parallel.For(0, workerCap, RunWorker);
            }

            for (int i = 0; i < singleCount; i++)
            {
                QuantKernels.VecAddWeighted(_cpuMoeSingleOuts + (long)i * dim, _pUploadMlpOutBatch + (long)sTokArr[i] * dim, sWtArr[i], dim);
            }
        }
    }

    private void ExecuteHostedMoeCoScheduledStep(
        D3D12LayerWeights lw,
        LayerWeights lwHost,
        int modelLayer,
        int expertFfnDim,
        int topK,
        int* topIndices,
        float* topWeights,
        float* normXHostPtr,
        bool ffnOutInitialized,
        ulong? normBatchSourceOffsetBytes,
        bool deferredShexp,
        bool deferredHasShexpGate)
    {
        _routingProfile?.RecordActivations(modelLayer, new ReadOnlySpan<int>(topIndices, topK), new ReadOnlySpan<float>(topWeights, topK));

        Span<int> gpuSlotList = stackalloc int[topK];
        Span<float> gpuWeightList = stackalloc float[topK];
        int gpuHitCount = 0;

        Span<int> protectedExperts = stackalloc int[topK];
        int protectedCount = 0;

        Span<int> missIndices = stackalloc int[topK];
        Span<float> missWeights = stackalloc float[topK];
        int missCount = 0;

        for (int k = 0; k < topK; k++)
        {
            int expIdx = topIndices[k];
            float w = topWeights[k];
            if (_slotManager != null && _hostedSlotCapacity > 0 && _slotManager.TryGetSlot(modelLayer, expIdx, out int slotIdx, out _))
            {
                gpuSlotList[gpuHitCount] = slotIdx;
                gpuWeightList[gpuHitCount] = w;
                gpuHitCount++;
                protectedExperts[protectedCount++] = expIdx;
                Interlocked.Increment(ref _gpuExpertHitCount);
            }
            else if (_slotManager != null && _slotManager.IsPeerOwned(modelLayer, expIdx))
            {
                // Peer GPU owns this expert: keep on CPU overflow without duplicating local VRAM
                missIndices[missCount] = expIdx;
                missWeights[missCount] = w;
                missCount++;
            }
            else
            {
                missIndices[missCount] = expIdx;
                missWeights[missCount] = w;
                missCount++;
            }
        }

        int qStar = 0;
        bool canPromote = _slotManager != null && _hostedSlotCapacity > 0 && !_layerHasExpertBiases![modelLayer] && _pUploadExpertStaging != null;
        if (canPromote && missCount > 0)
        {
            int promotableCount = 0;
            for (int m = 0; m < missCount; m++)
            {
                if (!_slotManager!.IsPeerOwned(modelLayer, missIndices[m]))
                    promotableCount++;
            }

            if (promotableCount > 0)
            {
                // Move promotable misses to front of missIndices/missWeights so qStar slices cleanly
                int writePos = 0;
                for (int m = 0; m < missCount; m++)
                {
                    if (!_slotManager!.IsPeerOwned(modelLayer, missIndices[m]))
                    {
                        if (m != writePos)
                        {
                            (missIndices[writePos], missIndices[m]) = (missIndices[m], missIndices[writePos]);
                            (missWeights[writePos], missWeights[m]) = (missWeights[m], missWeights[writePos]);
                        }
                        writePos++;
                    }
                }

                int optimalQ = _coScheduler!.CalculateOptimalGpuExpertCount(promotableCount, gpuHitCount);
                int availSlots = _slotManager!.GetAvailableTransferSlots(modelLayer, protectedExperts.Slice(0, protectedCount));
                qStar = Math.Min(optimalQ, Math.Min(availSlots, Math.Min(promotableCount, _stagingSlotCapacity)));
            }
        }

        Span<int> xferSlots = stackalloc int[qStar];
        Span<ulong> xferSegOffsets = stackalloc ulong[qStar];
        Span<int> xferSegIndices = stackalloc int[qStar];
        Span<ulong> xferCopyBytes = stackalloc ulong[qStar];
        Span<float> xferWeights = stackalloc float[qStar];

        var pcieSw = qStar > 0 ? Stopwatch.StartNew() : null;
        for (int m = 0; m < qStar; m++)
        {
            int expIdx = missIndices[m];
            _slotManager!.AllocateOrEvictSlot(
                modelLayer,
                expIdx,
                protectedExperts.Slice(0, protectedCount),
                out int dstSlot,
                out _,
                out _,
                out _);
            protectedExperts[protectedCount++] = expIdx;

            ulong stagingOff = (ulong)m * _maxAlignedSlotBytes;
            ulong slotBytes = StageExpertIntoHostBuffer(lwHost, modelLayer, expIdx, expertFfnDim, _pUploadExpertStaging + stagingOff);

            xferSlots[m] = dstSlot;
            xferSegIndices[m] = dstSlot / _slotsPerSegment;
            xferSegOffsets[m] = (ulong)(dstSlot % _slotsPerSegment) * _maxAlignedSlotBytes;
            xferCopyBytes[m] = slotBytes;
            xferWeights[m] = missWeights[m];
            _hostedActiveSlots = Math.Max(_hostedActiveSlots, _slotManager.OccupiedSlotCount);
            Interlocked.Increment(ref _gpuExpertTransferCount);
        }
        pcieSw?.Stop();

        int cpuCount = missCount - qStar;
        Interlocked.Add(ref _cpuExpertOverflowCount, cpuCount);

        bool normCopied = false;
        void EnsureMlpNormForToken(ID3D12GraphicsCommandList activeCmd)
        {
            if (normCopied || !normBatchSourceOffsetBytes.HasValue) return;
            activeCmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.Common, ResourceStates.CopyDest);
            activeCmd.CopyBufferRegion(_dMlpNorm, 0, _dMlpNormBatch!, normBatchSourceOffsetBytes.Value, (ulong)(_dim * sizeof(float)));
            activeCmd.ResourceBarrierTransition(_dMlpNorm, ResourceStates.CopyDest, ResourceStates.Common);
            normCopied = true;
        }

        // 3. Submit GPU work asynchronously BEFORE launching CPU SIMD
        int totalGpuExperts = gpuHitCount + qStar;
        bool needGpuCommand = totalGpuExperts > 0;
        Stopwatch? gpuSw = null;
        if (needGpuCommand)
        {
            gpuSw = Stopwatch.StartNew();
            _ctx.BeginCommands();
            var cmd = _ctx.CommandList;

            if (totalGpuExperts > 0 || deferredShexp)
            {
                EnsureMlpNormForToken(cmd);
            }

            if (deferredShexp)
            {
                ffnOutInitialized = RecordSharedExpertIntoFfnOut(cmd, lw, lwHost, modelLayer, expertFfnDim, hasShexp: true, deferredHasShexpGate);
            }

            if (qStar > 0)
            {
                Span<bool> segTouched = _expertSegments.Count <= 256 ? stackalloc bool[_expertSegments.Count] : new bool[_expertSegments.Count];
                for (int m = 0; m < qStar; m++)
                {
                    int seg = xferSegIndices[m];
                    if (!segTouched[seg])
                    {
                        cmd.ResourceBarrierTransition(_expertSegments[seg], ResourceStates.Common, ResourceStates.CopyDest);
                        segTouched[seg] = true;
                    }
                    cmd.CopyBufferRegion(
                        _expertSegments[seg],
                        xferSegOffsets[m],
                        _uploadExpertStaging!,
                        (ulong)m * _maxAlignedSlotBytes,
                        xferCopyBytes[m]);
                }
                for (int s = 0; s < segTouched.Length; s++)
                {
                    if (segTouched[s])
                    {
                        cmd.ResourceBarrierTransition(_expertSegments[s], ResourceStates.CopyDest, ResourceStates.Common);
                    }
                }
            }

            GgufType gateType = _layerGateGpuType![modelLayer];
            GgufType upType = _layerUpGpuType![modelLayer];
            GgufType downType = _layerDownGpuType![modelLayer];
            ulong gateAligned = _layerGateAlignedBytes![modelLayer];
            ulong upAligned = _layerUpAlignedBytes![modelLayer];

            void RecordSlotGemv(int slotIdx, float weight)
            {
                ulong slotVa = GetHostedSlotGpuAddress(slotIdx);
                DispatchGemv(cmd, gateType, _dExpertGate!, _dMlpNorm, slotVa, _dim, expertFfnDim);
                DispatchGemv(cmd, upType, _dExpertUp!, _dMlpNorm, slotVa + gateAligned, _dim, expertFfnDim);
                cmd.ResourceBarrierUnorderedAccessView(null!);

                DispatchSwiGLU(cmd, _dExpertGate!, _dExpertUp!, _dExpertAct!, expertFfnDim);
                cmd.ResourceBarrierUnorderedAccessView(null!);

                DispatchGemv(cmd, downType, _dExpertDownOut!, _dExpertAct!, slotVa + gateAligned + upAligned, expertFfnDim, _dim);
                cmd.ResourceBarrierUnorderedAccessView(null!);

                DispatchVecAddWeighted(cmd, _dExpertDownOut!, _dFfnOut!, weight, _dim, ffnOutInitialized ? 1u : 0u);
                cmd.ResourceBarrierUnorderedAccessView(_dFfnOut!);
                ffnOutInitialized = true;
            }

            for (int h = 0; h < gpuHitCount; h++)
            {
                RecordSlotGemv(gpuSlotList[h], gpuWeightList[h]);
            }
            for (int m = 0; m < qStar; m++)
            {
                RecordSlotGemv(xferSlots[m], xferWeights[m]);
            }

            _ctx.EndCommandsAndExecute();
        }

        // 4. Concurrently execute remaining overflow experts on CPU SIMD
        Stopwatch? cpuSw = null;
        if (cpuCount > 0)
        {
            cpuSw = Stopwatch.StartNew();
            ExecuteCpuOverflowExperts(lwHost, modelLayer, expertFfnDim, normXHostPtr, missIndices.Slice(qStar, cpuCount), missWeights.Slice(qStar, cpuCount));
            cpuSw.Stop();
        }

        // 5. Join GPU & merge CPU output into _dFfnOut, leaving a newly opened command list
        if (gpuSw != null)
        {
            _ctx.Synchronize();
            gpuSw.Stop();

            long singleSlotBytes = checked((long)_maxAlignedSlotBytes);
            if (qStar > 0 && pcieSw != null)
            {
                double xferMs = Math.Max(0.01, pcieSw.Elapsed.TotalMilliseconds);
                _coScheduler?.RecordPcieTransfer(qStar * singleSlotBytes, xferMs);
            }
            _coScheduler?.RecordGpuExecution(totalGpuExperts * singleSlotBytes, Math.Max(0.01, gpuSw.Elapsed.TotalMilliseconds));
        }

        if (cpuCount > 0 && cpuSw != null)
        {
            _coScheduler?.RecordCpuExecution(cpuCount * (long)_maxAlignedSlotBytes, Math.Max(0.01, cpuSw.Elapsed.TotalMilliseconds));
        }

        _ctx.BeginCommands();
        var finalCmd = _ctx.CommandList;

        if (!needGpuCommand && deferredShexp)
        {
            EnsureMlpNormForToken(finalCmd);
            ffnOutInitialized = RecordSharedExpertIntoFfnOut(finalCmd, lw, lwHost, modelLayer, expertFfnDim, hasShexp: true, deferredHasShexpGate);
        }

        if (cpuCount > 0)
        {
            ulong vecBytes = (ulong)_dim * sizeof(float);
            finalCmd.ResourceBarrierTransition(_dExpertDownOut!, ResourceStates.Common, ResourceStates.CopyDest);
            finalCmd.CopyBufferRegion(_dExpertDownOut!, 0, _uploadExpertOut!, 0, vecBytes);
            finalCmd.ResourceBarrierTransition(_dExpertDownOut!, ResourceStates.CopyDest, ResourceStates.Common);

            DispatchVecAddWeighted(finalCmd, _dExpertDownOut!, _dFfnOut!, 1.0f, _dim, ffnOutInitialized ? 1u : 0u);
            finalCmd.ResourceBarrierUnorderedAccessView(_dFfnOut!);
        }
        else if (!ffnOutInitialized)
        {
            DispatchVecAddWeighted(finalCmd, _dFfnOut!, _dFfnOut!, 0f, _dim, accumulate: 0);
            finalCmd.ResourceBarrierUnorderedAccessView(_dFfnOut!);
        }
    }

    private void ExecuteCpuOverflowExperts(
        LayerWeights lwHost,
        int modelLayer,
        int expertFfnDim,
        float* normXHostPtr,
        ReadOnlySpan<int> cpuIndices,
        ReadOnlySpan<float> cpuWeights)
    {
        int count = cpuIndices.Length;
        if (count == 0) return;

        bool fused = _layerHasFusedExps![modelLayer];
        GgufType gateType = fused ? lwHost.FfnGateUpExpsType : lwHost.FfnGateExpsType;
        GgufType upType = fused ? lwHost.FfnGateUpExpsType : lwHost.FfnUpExpsType;
        GgufType downType = lwHost.FfnDownExpsType;

        long gateRowBytes = GgufTypes.GetRowBytes(gateType, _dim);
        long halfFusedBytes = (long)expertFfnDim * gateRowBytes;
        long fusedSliceBytes = halfFusedBytes * 2L;
        long gateSliceBytes = (long)expertFfnDim * gateRowBytes;
        long upSliceBytes = (long)expertFfnDim * GgufTypes.GetRowBytes(upType, _dim);
        long downSliceBytes = (long)_dim * GgufTypes.GetRowBytes(downType, expertFfnDim);

        fixed (float* pNormXSums = _normXSums)
        {
            QuantKernels.ComputeBlockSums32(normXHostPtr, pNormXSums, _dim);
            new Span<float>(_pUploadExpertOut, _dim).Clear();

            int[] idxArr = new int[count];
            float[] wtArr = new float[count];
            cpuIndices.CopyTo(idxArr);
            cpuWeights.CopyTo(wtArr);

            nint normPtr = (nint)normXHostPtr;
            nint normSumsPtr = (nint)pNormXSums;
            int dim = _dim;

            void RunOne(int c)
            {
                int expIdx = idxArr[c];
                var ws = _expertWorkspaces![c];
                float* normX = (float*)normPtr;
                float* normSums = (float*)normSumsPtr;

                fixed (float* pGate = ws.Gate, pUp = ws.Up, pAct = ws.Act, pActSums = ws.ActSums, pDownOut = ws.DownOut)
                {
                    byte* expGate = fused
                        ? lwHost.FfnGateUpExpsWeight + (long)expIdx * fusedSliceBytes
                        : lwHost.FfnGateExpsWeight + (long)expIdx * gateSliceBytes;
                    byte* expUp = fused
                        ? expGate + halfFusedBytes
                        : lwHost.FfnUpExpsWeight + (long)expIdx * upSliceBytes;
                    byte* expDown = lwHost.FfnDownExpsWeight + (long)expIdx * downSliceBytes;

                    QuantKernels.MatVecMul(gateType, expGate, normX, pGate, dim, expertFfnDim, normSums);
                    if (lwHost.FfnGateExpsBias != null)
                        QuantKernels.VecAdd(lwHost.FfnGateExpsBias + (long)expIdx * expertFfnDim, pGate, expertFfnDim);

                    QuantKernels.MatVecMul(upType, expUp, normX, pUp, dim, expertFfnDim, normSums);
                    if (lwHost.FfnUpExpsBias != null)
                        QuantKernels.VecAdd(lwHost.FfnUpExpsBias + (long)expIdx * expertFfnDim, pUp, expertFfnDim);

                    QuantKernels.SwiGLU(pGate, pUp, pAct, expertFfnDim);
                    QuantKernels.ComputeBlockSums32(pAct, pActSums, expertFfnDim);

                    QuantKernels.MatVecMul(downType, expDown, pAct, pDownOut, expertFfnDim, dim, pActSums);
                    if (lwHost.FfnDownExpsBias != null)
                        QuantKernels.VecAdd(lwHost.FfnDownExpsBias + (long)expIdx * dim, pDownOut, dim);
                }
            }

            if (count == 1)
            {
                RunOne(0);
            }
            else
            {
                Parallel.For(0, count, RunOne);
            }

            for (int c = 0; c < count; c++)
            {
                fixed (float* pDownOut = _expertWorkspaces![c].DownOut)
                {
                    QuantKernels.VecAddWeighted(pDownOut, _pUploadExpertOut, wtArr[c], _dim);
                }
            }
        }
    }

    private int ResolveSharedExpertFfnDim(int modelLayer, int expertFfnDim)
    {
        if (_weights.Gguf.TryGetTensor($"blk.{modelLayer}.ffn_gate_shexp.weight", out var tShexp) && tShexp != null)
        {
            return (int)tShexp.Dimensions[1];
        }
        return _weights.SharedExpertFeedForwardLength > 0
            ? _weights.SharedExpertFeedForwardLength
            : expertFfnDim * 2;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // IHiddenStateSource, State Snapshots, & Speculative Batch Verification
    // ═══════════════════════════════════════════════════════════════════════

    public void EnablePositionHistory()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_hiddenHistory == null)
        {
            _hiddenHistory = (float*)NativeMemory.AllocZeroed((nuint)((long)_maxSeqLen * _dim * sizeof(float)));
        }
        if (_hasHc && _hcHiddenHistory == null)
        {
            _hcHiddenHistory = (float*)NativeMemory.AllocZeroed((nuint)((long)_maxSeqLen * _hcDim * sizeof(float)));
        }
    }

    public ReadOnlySpan<float> GetLastHiddenState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new ReadOnlySpan<float>(_lastHidden, _dim);
    }

    public bool TryGetHiddenStateAt(int position, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_hiddenHistory == null || (uint)position >= (uint)_maxSeqLen || destination.Length < _dim)
            return false;

        new ReadOnlySpan<float>(_hiddenHistory + (long)position * _dim, _dim).CopyTo(destination);
        return true;
    }

    public ReadOnlySpan<float> GetLastMultiStreamHiddenState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_hasHc && _lastHcHidden != null)
        {
            return new ReadOnlySpan<float>(_lastHcHidden, _hcDim);
        }
        return GetLastHiddenState();
    }

    public bool TryGetMultiStreamHiddenStateAt(int position, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_hasHc)
        {
            if (_hcHiddenHistory == null || (uint)position >= (uint)_maxSeqLen || destination.Length < _hcDim)
                return false;

            new ReadOnlySpan<float>(_hcHiddenHistory + (long)position * _hcDim, _hcDim).CopyTo(destination);
            return true;
        }
        return TryGetHiddenStateAt(position, destination);
    }

    public void CopyTokenEmbedding(int tokenId, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length < _dim)
            throw new ArgumentException($"Destination length {destination.Length} < hidden dim {_dim}.", nameof(destination));

        fixed (float* pDst = destination)
        {
            QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, tokenId, pDst, _dim);
        }
    }

    private void RecordHiddenStatesAfterSingleStep(int pos)
    {
        ulong vecBytes = (ulong)_dim * sizeof(float);
        Buffer.MemoryCopy(_pReadbackHidden, _lastHidden, vecBytes, vecBytes);
        if (_hiddenHistory != null && (uint)pos < (uint)_maxSeqLen)
        {
            Buffer.MemoryCopy(_pReadbackHidden, _hiddenHistory + (long)pos * _dim, vecBytes, vecBytes);
        }

        if (_hasHc && _lastHcHidden != null && _pReadbackHcR != null)
        {
            ulong hcBytes = (ulong)_hcDim * sizeof(float);
            Buffer.MemoryCopy(_pReadbackHcR, _lastHcHidden, hcBytes, hcBytes);
            if (_hcHiddenHistory != null && (uint)pos < (uint)_maxSeqLen)
            {
                Buffer.MemoryCopy(_pReadbackHcR, _hcHiddenHistory + (long)pos * _hcDim, hcBytes, hcBytes);
            }
        }
    }

    private void RecordHiddenStatesAfterBatchChunk(int chunkStartPos, int chunkSize)
    {
        ulong vecBytes = (ulong)_dim * sizeof(float);
        if (_pReadbackHiddenBatch != null && chunkSize > 0)
        {
            Buffer.MemoryCopy(_pReadbackHiddenBatch + (long)(chunkSize - 1) * _dim, _lastHidden, vecBytes, vecBytes);
            if (_hiddenHistory != null)
            {
                for (int t = 0; t < chunkSize; t++)
                {
                    int pos = chunkStartPos + t;
                    if ((uint)pos < (uint)_maxSeqLen)
                    {
                        Buffer.MemoryCopy(_pReadbackHiddenBatch + (long)t * _dim, _hiddenHistory + (long)pos * _dim, vecBytes, vecBytes);
                    }
                }
            }
        }

        if (_hasHc && _lastHcHidden != null && _pReadbackHcRBatch != null && chunkSize > 0)
        {
            ulong hcBytes = (ulong)_hcDim * sizeof(float);
            Buffer.MemoryCopy(_pReadbackHcRBatch + (long)(chunkSize - 1) * _hcDim, _lastHcHidden, hcBytes, hcBytes);
            if (_hcHiddenHistory != null)
            {
                for (int t = 0; t < chunkSize; t++)
                {
                    int pos = chunkStartPos + t;
                    if ((uint)pos < (uint)_maxSeqLen)
                    {
                        Buffer.MemoryCopy(_pReadbackHcRBatch + (long)t * _hcDim, _hcHiddenHistory + (long)pos * _hcDim, hcBytes, hcBytes);
                    }
                }
            }
        }
    }

    private void EnsureSsmSnapshotStagingBuffers()
    {
        if (_ssmSnapshotBytes <= 0) return;

        ulong bytes = (ulong)_ssmSnapshotBytes;
        if (_readbackSsmSnapshot == null)
        {
            _readbackSsmSnapshot = _ctx.CreateReadbackBuffer(bytes);
            void* pRb = null;
            _readbackSsmSnapshot.Map(0, null, &pRb);
            _pReadbackSsmSnapshot = (byte*)pRb;
        }
        if (_uploadSsmSnapshot == null)
        {
            _uploadSsmSnapshot = _ctx.CreateUploadBuffer(bytes);
            void* pUp = null;
            _uploadSsmSnapshot.Map(0, null, &pUp);
            _pUploadSsmSnapshot = (byte*)pUp;
        }
    }

    private void EnsureStepSsmSnapshotBuffer(int stepCapacity)
    {
        if (_ssmSnapshotBytes <= 0 || stepCapacity <= _stepSnapshotCapacity) return;

        if (_readbackStepSsmSnapshot != null)
        {
            _readbackStepSsmSnapshot.Unmap(0);
            _readbackStepSsmSnapshot.Dispose();
        }
        ulong totalBytes = (ulong)stepCapacity * (ulong)_ssmSnapshotBytes;
        _readbackStepSsmSnapshot = _ctx.CreateReadbackBuffer(totalBytes);
        void* pStep = null;
        _readbackStepSsmSnapshot.Map(0, null, &pStep);
        _pReadbackStepSsmSnapshot = (byte*)pStep;
        _stepSnapshotCapacity = stepCapacity;
    }

    public void SaveRecurrentState(Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        long required = StateSnapshotBytes;
        if (required == 0) return;
        if (destination.Length < required)
            throw new ArgumentException($"Destination snapshot buffer too small ({destination.Length} < {required}).", nameof(destination));

        int offset = 0;
        if (_ssmSnapshotBytes > 0)
        {
            EnsureSsmSnapshotStagingBuffers();
            ulong convBytes = (ulong)_gdnConvChannels * 3UL * sizeof(float);
            ulong ssmBytes = (ulong)_ssmHeads * (ulong)_ssmStateDim * (ulong)_ssmStateDim * sizeof(float);

            _ctx.BeginCommands();
            var cmd = _ctx.CommandList;
            for (int l = 0; l < LayerCount; l++)
            {
                long layerOff = _ssmLayerSnapshotOffsets![l];
                if (layerOff < 0) continue;

                cmd.ResourceBarrierTransition(_dConvState[l], ResourceStates.Common, ResourceStates.CopySource);
                cmd.ResourceBarrierTransition(_dSsmState[l], ResourceStates.Common, ResourceStates.CopySource);
                cmd.CopyBufferRegion(_readbackSsmSnapshot!, (ulong)layerOff, _dConvState[l], 0, convBytes);
                cmd.CopyBufferRegion(_readbackSsmSnapshot!, (ulong)layerOff + convBytes, _dSsmState[l], 0, ssmBytes);
                cmd.ResourceBarrierTransition(_dConvState[l], ResourceStates.CopySource, ResourceStates.Common);
                cmd.ResourceBarrierTransition(_dSsmState[l], ResourceStates.CopySource, ResourceStates.Common);
            }
            _ctx.EndCommandsAndExecute();
            _ctx.Synchronize();

            int ssmLen = checked((int)_ssmSnapshotBytes);
            new ReadOnlySpan<byte>(_pReadbackSsmSnapshot, ssmLen).CopyTo(destination.Slice(0, ssmLen));
            offset += ssmLen;
        }

        if (_pleProcessor != null)
        {
            int pleLen = checked((int)_pleProcessor.StateSnapshotBytes);
            _pleProcessor.SaveState(destination.Slice(offset, pleLen));
            offset += pleLen;
        }

        if (_qsaIndexers != null)
        {
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                var qsa = _qsaIndexers[i];
                if (qsa == null) continue;
                int qsaLen = checked((int)qsa.StateSnapshotBytes);
                qsa.SaveState(destination.Slice(offset, qsaLen));
                offset += qsaLen;
            }
        }
    }

    public void RestoreRecurrentState(ReadOnlySpan<byte> source)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        OnRecurrentStateRestored();
        long required = StateSnapshotBytes;
        if (required == 0) return;
        if (source.Length < required)
            throw new ArgumentException($"Source snapshot buffer too small ({source.Length} < {required}).", nameof(source));

        int offset = 0;
        if (_ssmSnapshotBytes > 0)
        {
            EnsureSsmSnapshotStagingBuffers();
            int ssmLen = checked((int)_ssmSnapshotBytes);
            source.Slice(0, ssmLen).CopyTo(new Span<byte>(_pUploadSsmSnapshot, ssmLen));

            ulong convBytes = (ulong)_gdnConvChannels * 3UL * sizeof(float);
            ulong ssmBytes = (ulong)_ssmHeads * (ulong)_ssmStateDim * (ulong)_ssmStateDim * sizeof(float);

            _ctx.BeginCommands();
            var cmd = _ctx.CommandList;
            for (int l = 0; l < LayerCount; l++)
            {
                long layerOff = _ssmLayerSnapshotOffsets![l];
                if (layerOff < 0) continue;

                cmd.ResourceBarrierTransition(_dConvState[l], ResourceStates.Common, ResourceStates.CopyDest);
                cmd.ResourceBarrierTransition(_dSsmState[l], ResourceStates.Common, ResourceStates.CopyDest);
                cmd.CopyBufferRegion(_dConvState[l], 0, _uploadSsmSnapshot!, (ulong)layerOff, convBytes);
                cmd.CopyBufferRegion(_dSsmState[l], 0, _uploadSsmSnapshot!, (ulong)layerOff + convBytes, ssmBytes);
                cmd.ResourceBarrierTransition(_dConvState[l], ResourceStates.CopyDest, ResourceStates.Common);
                cmd.ResourceBarrierTransition(_dSsmState[l], ResourceStates.CopyDest, ResourceStates.Common);
            }
            _ctx.EndCommandsAndExecute();
            _ctx.Synchronize();
            offset += ssmLen;
        }

        if (_pleProcessor != null)
        {
            int pleLen = checked((int)_pleProcessor.StateSnapshotBytes);
            _pleProcessor.RestoreState(source.Slice(offset, pleLen));
            offset += pleLen;
        }

        if (_qsaIndexers != null)
        {
            for (int i = 0; i < _qsaIndexers.Length; i++)
            {
                var qsa = _qsaIndexers[i];
                if (qsa == null) continue;
                int qsaLen = checked((int)qsa.StateSnapshotBytes);
                qsa.RestoreState(source.Slice(offset, qsaLen));
                offset += qsaLen;
            }
        }
    }

    private void EnsureVerifyLogitsBuffers(int chunkCap)
    {
        if (!IsLastStage || chunkCap <= _allocatedVerifyLogitsCapacity) return;

        _dLogitsBatch?.Dispose();
        if (_readbackLogitsBatch != null)
        {
            _readbackLogitsBatch.Unmap(0);
            _readbackLogitsBatch.Dispose();
        }

        ulong totalBytes = (ulong)chunkCap * (ulong)_vocabSize * sizeof(float);
        _dLogitsBatch = _ctx.CreateDeviceBuffer(totalBytes);
        _readbackLogitsBatch = _ctx.CreateReadbackBuffer(totalBytes);
        void* pRb = null;
        _readbackLogitsBatch.Map(0, null, &pRb);
        _pReadbackLogitsBatch = (float*)pRb;
        _allocatedVerifyLogitsCapacity = chunkCap;
    }

    public void VerifyBatch(
        ReadOnlySpan<int> tokens,
        int startPos,
        Span<int> predictedTokens,
        byte[][]? perStepSnapshots = null)
    {
        if (tokens.IsEmpty) return;
        if (predictedTokens.Length < tokens.Length)
            throw new ArgumentException($"predictedTokens length {predictedTokens.Length} < tokens length {tokens.Length}.", nameof(predictedTokens));

        float[] flatLogits = new float[tokens.Length * _vocabSize];
        VerifyBatchLogits(tokens, startPos, flatLogits, _vocabSize, perStepSnapshots);

        for (int t = 0; t < tokens.Length; t++)
        {
            ReadOnlySpan<float> row = flatLogits.AsSpan(t * _vocabSize, _vocabSize);
            int bestId = 0;
            float bestVal = row[0];
            for (int v = 1; v < row.Length; v++)
            {
                if (row[v] > bestVal)
                {
                    bestVal = row[v];
                    bestId = v;
                }
            }
            predictedTokens[t] = bestId;
        }
    }

    public void VerifyBatchLogits(
        ReadOnlySpan<int> tokens,
        int startPos,
        Span<float> flatLogits,
        int vocabStride,
        byte[][]? perStepSnapshots = null)
    {
        if (tokens.IsEmpty) return;
        if (!IsLastStage)
            throw new InvalidOperationException("VerifyBatchLogits requires IsLastStage == true.");
        if (vocabStride < _vocabSize)
            throw new ArgumentException($"vocabStride ({vocabStride}) must be >= VocabSize ({_vocabSize}).", nameof(vocabStride));
        if (flatLogits.Length < (tokens.Length - 1) * vocabStride + _vocabSize)
            throw new ArgumentException("flatLogits buffer is too small.", nameof(flatLogits));

        // Capture full per-step logits via ForwardBatchStage in verify chunks (max 8 to cap VRAM)
        const int maxVerifyChunk = 8;
        EnsureBatchBuffers(Math.Max(32, maxVerifyChunk));
        EnsureVerifyLogitsBuffers(maxVerifyChunk);
        if (perStepSnapshots != null && perStepSnapshots.Length > 0)
        {
            EnsureStepSsmSnapshotBuffer(maxVerifyChunk);
        }

        _activePerStepSnapshots = perStepSnapshots;
        _activeSnapshotOffset = 0;
        _activeSnapshotLimit = perStepSnapshots?.Length ?? 0;

        try
        {
            int offset = 0;
            while (offset < tokens.Length)
            {
                int chunkSize = Math.Min(maxVerifyChunk, tokens.Length - offset);
                _activeSnapshotOffset = offset;

                ForwardBatchChunkCore(
                    tokens.Slice(offset, chunkSize),
                    startPos + offset,
                    ReadOnlySpan<float>.Empty,
                    Span<float>.Empty,
                    flatLogits.Slice(offset * vocabStride),
                    vocabStride,
                    computeLastLogits: false,
                    computeAllLogits: true);

                offset += chunkSize;
            }
        }
        finally
        {
            _activePerStepSnapshots = null;
            _activeSnapshotOffset = 0;
            _activeSnapshotLimit = 0;
        }
    }

    private void DisposeQwen4Exp()
    {
        foreach (var seg in _expertSegments) seg?.Dispose();
        _expertSegments.Clear();
        _slotManager?.Dispose();

        if (_uploadExpertStaging != null) { _uploadExpertStaging.Unmap(0); _uploadExpertStaging.Dispose(); }
        if (_readbackTopK != null) { _readbackTopK.Unmap(0); _readbackTopK.Dispose(); }

        _dHcR?.Dispose();
        _dHcXn?.Dispose();
        _dHcLo?.Dispose();
        _dHcUp?.Dispose();
        _dHcInject?.Dispose();
        if (_uploadHcR != null) { _uploadHcR.Unmap(0); _uploadHcR.Dispose(); }
        if (_readbackHcR != null) { _readbackHcR.Unmap(0); _readbackHcR.Dispose(); }

        _dHcRBatch?.Dispose();
        _dHcXnBatch?.Dispose();
        _dHcLoBatch?.Dispose();
        _dHcUpBatch?.Dispose();
        _dHcInjectBatch?.Dispose();
        if (_uploadHcRBatch != null) { _uploadHcRBatch.Unmap(0); _uploadHcRBatch.Dispose(); }
        if (_readbackHcRBatch != null) { _readbackHcRBatch.Unmap(0); _readbackHcRBatch.Dispose(); }
        if (_readbackNormXBatch != null) { _readbackNormXBatch.Unmap(0); _readbackNormXBatch.Dispose(); }

        _dOutputHcNormWeight?.Dispose();
        _dOutputHcDownWeight?.Dispose();
        _dOutputHcUpWeight?.Dispose();

        _pleProcessor?.Dispose();
        _pleTable?.Dispose();
        if (_pleEmbBuf != null) { NativeMemory.Free(_pleEmbBuf); _pleEmbBuf = null; }
        if (_pleEmbBatch != null) { NativeMemory.Free(_pleEmbBatch); _pleEmbBatch = null; }

        if (_qsaIndexers != null)
        {
            for (int i = 0; i < _qsaIndexers.Length; i++) _qsaIndexers[i]?.Dispose();
        }
        _dSelectedIds?.Dispose();
        if (_uploadSelectedIds != null) { _uploadSelectedIds.Unmap(0); _uploadSelectedIds.Dispose(); }

        if (_lastHidden != null) { NativeMemory.Free(_lastHidden); _lastHidden = null; }
        if (_hiddenHistory != null) { NativeMemory.Free(_hiddenHistory); _hiddenHistory = null; }
        if (_lastHcHidden != null) { NativeMemory.Free(_lastHcHidden); _lastHcHidden = null; }
        if (_hcHiddenHistory != null) { NativeMemory.Free(_hcHiddenHistory); _hcHiddenHistory = null; }
        if (_readbackHidden != null) { _readbackHidden.Unmap(0); _readbackHidden.Dispose(); }
        if (_readbackHiddenBatch != null) { _readbackHiddenBatch.Unmap(0); _readbackHiddenBatch.Dispose(); }
        _dLogitsBatch?.Dispose();
        if (_readbackLogitsBatch != null) { _readbackLogitsBatch.Unmap(0); _readbackLogitsBatch.Dispose(); }

        if (_uploadSsmSnapshot != null) { _uploadSsmSnapshot.Unmap(0); _uploadSsmSnapshot.Dispose(); }
        if (_readbackSsmSnapshot != null) { _readbackSsmSnapshot.Unmap(0); _readbackSsmSnapshot.Dispose(); }
        if (_readbackStepSsmSnapshot != null) { _readbackStepSsmSnapshot.Unmap(0); _readbackStepSsmSnapshot.Dispose(); }

        _psoHcBroadcastInit?.Dispose();
        _sigHcBroadcastInit?.Dispose();
        _psoHcStreamRmsNorm?.Dispose();
        _sigHcStreamRmsNorm?.Dispose();
        _psoHcScaleSilu?.Dispose();
        _sigHcScaleSilu?.Dispose();
        _psoHcGateMean?.Dispose();
        _sigHcGateMean?.Dispose();
        _psoHcWrite?.Dispose();
        _sigHcWrite?.Dispose();
        _psoSparseAttn?.Dispose();
        _sigSparseAttn?.Dispose();

        FreeHostedMoeBatchScratchBuffers();
        _psoMoeZeroBuffer?.Dispose();
        _sigMoeZeroBuffer?.Dispose();
        _psoMoeGatherTokens?.Dispose();
        _sigMoeGatherTokens?.Dispose();
        _psoMoeScatterAddTokens?.Dispose();
        _sigMoeScatterAddTokens?.Dispose();
        _psoMoeShexpGateScaleBatch?.Dispose();
        _sigMoeShexpGateScaleBatch?.Dispose();
    }
}
#endif
