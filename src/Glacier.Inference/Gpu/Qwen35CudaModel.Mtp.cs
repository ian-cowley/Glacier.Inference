namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

public sealed unsafe partial class Qwen35CudaModel
{
    private float[]? _lastHidden;
    private float[]? _hiddenHistory;
    private bool[]? _historyValid;
    private bool _historyEnabled;
    private bool _lastHiddenDirty;

    private sealed class CudaMtpState
    {
        public required List<IntPtr> OwnedAllocs { get; init; }
        public required List<TrellisCudaRunner.DeviceMatrix> OwnedTrellis { get; init; }
        public required IntPtr HiddenHistory { get; init; }
        public required bool[] HistoryValid { get; init; }
        public required IntPtr Emb { get; init; }
        public required IntPtr PrevHid { get; init; }
        public required IntPtr EmbNorm { get; init; }
        public required IntPtr HidNorm { get; init; }
        public required IntPtr EhConcat { get; init; }
        public required IntPtr Hidden { get; init; }
        public required IntPtr KCache { get; init; }
        public required IntPtr VCache { get; init; }
        public IntPtr KScale { get; init; }
        public IntPtr VScale { get; init; }

        public IntPtr Enorm { get; init; }
        public IntPtr Hnorm { get; init; }
        public MatGpu? EhProj { get; init; }
        public MatGpu? FcEmb { get; init; }
        public MatGpu? FcHidden { get; init; }

        public IntPtr AttnNorm { get; init; }
        public required MatGpu QW { get; init; }
        public required MatGpu KW { get; init; }
        public required MatGpu VW { get; init; }
        public required MatGpu OW { get; init; }
        public required IntPtr QNorm { get; init; }
        public required IntPtr KNorm { get; init; }
        public IntPtr QBias { get; init; }
        public IntPtr KBias { get; init; }
        public IntPtr VBias { get; init; }
        public IntPtr OBias { get; init; }

        public IntPtr FfnNorm { get; init; }
        public required MatGpu GW { get; init; }
        public required MatGpu UW { get; init; }
        public required MatGpu DW { get; init; }
        public IntPtr GBias { get; init; }
        public IntPtr UBias { get; init; }

        public IntPtr SharedHeadNorm { get; init; }
        public required MatGpu SharedHeadMat { get; init; }

        public int NumHeads { get; init; }
        public int NumHeadsKv { get; init; }
        public int FfnDim { get; init; }
        public int RopeDim { get; init; }
        public float RopeFreqBase { get; init; }
        public float RmsNormEps { get; init; }
        public float AttnScale { get; init; }

        public byte* SidecarEmbdPtr { get; init; }
        public GgufType SidecarEmbdType { get; init; }

        public IntPtr DraftGraphFromHist;
        public IntPtr DraftGraphFromPrev;
        public bool DraftGraphDisabled;
        public bool LastStepFusedArgmax;
        public L2PersistingWindowSpec L2WindowSpec;
    }

    private CudaMtpState? _mtpState;

    /// <summary>Gets the active hardware-clamped L2 persisting window covering the CUDA MTP drafter weights (if enabled).</summary>
    internal L2PersistingWindowSpec? MtpL2PersistingWindow => _mtpState?.L2WindowSpec;

    // ------------------------------------------------------------------ IHiddenStateSource

    public int HiddenDim => _dim;
    public int VocabSize => _vocab;

    public ReadOnlySpan<float> GetLastHiddenState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _lastHidden ??= new float[_dim];
        if (_lastHiddenDirty)
        {
            _ctx.MakeCurrent();
            _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(last_hidden)");
            fixed (float* p = _lastHidden)
                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)p, _dX, (nuint)((long)_dim * 4)), "DtoH(last_hidden)");
            _lastHiddenDirty = false;
        }
        return _lastHidden;
    }

    public void CopyTokenEmbedding(int tokenId, Span<float> destination)
    {
        if ((uint)tokenId >= (uint)_vocab)
            throw new ArgumentOutOfRangeException(nameof(tokenId), tokenId, "Token id outside vocabulary.");
        if (destination.Length < _dim)
            throw new ArgumentException($"Destination span length {destination.Length} < HiddenDim ({_dim}).", nameof(destination));

        ExtractAndRotateEmbedding(_w.EmbdType, _w.EmbdWeight, tokenId, destination.Slice(0, _dim), checkInverse: true);
    }

    public void EnablePositionHistory()
    {
        _hiddenHistory ??= new float[(long)_maxSeq * _dim];
        _historyValid ??= new bool[_maxSeq];
        _historyEnabled = true;
    }

    public bool TryGetHiddenStateAt(int position, Span<float> destination)
    {
        if (!_historyEnabled || _hiddenHistory == null || _historyValid == null ||
            (uint)position >= (uint)_maxSeq || !_historyValid[position] || destination.Length < _dim)
        {
            return false;
        }

        _hiddenHistory.AsSpan(position * _dim, _dim).CopyTo(destination.Slice(0, _dim));
        return true;
    }

    // ------------------------------------------------------------------ IGpuMtpDraftCapable

    internal bool IsGpuMtpEnabled => _mtpState != null;

    internal bool TryEnableGpuMtp(GgufFile gguf, int mtpBlockIndex)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_mtpState != null)
            return true;

        _ctx.MakeCurrent();
        string blkPrefix = mtpBlockIndex >= 0 ? $"blk.{mtpBlockIndex}." : string.Empty;
        string nextnPrefix = blkPrefix + "nextn.";
        string layerPrefix = mtpBlockIndex >= 0 ? $"blk.{mtpBlockIndex}." : "mtp.blk.0.";

        if (!TryGetMtpTensor(gguf, out var ehProjT, $"{nextnPrefix}eh_proj.weight", "mtp.eh_proj.weight") &&
            !TryGetMtpTensor(gguf, out _, $"{nextnPrefix}fc_emb.weight", "mtp.fc_emb.weight"))
        {
            return false;
        }

        TryGetMtpTensor(gguf, out var fcEmbT, $"{nextnPrefix}fc_emb.weight", "mtp.fc_emb.weight");
        TryGetMtpTensor(gguf, out var fcHidT, $"{nextnPrefix}fc_hidden.weight", "mtp.fc_hidden.weight");
        if (ehProjT == null && (fcEmbT == null || fcHidT == null))
            return false;

        if (TryGetMtpTensor(gguf, out _, $"{layerPrefix}hc_attn_norm.weight") ||
            TryGetMtpTensor(gguf, out _, $"{layerPrefix}hc_attn_down.weight") ||
            TryGetMtpTensor(gguf, out _, $"{layerPrefix}hc_attn_down_inject.weight") ||
            TryGetMtpTensor(gguf, out _, $"{layerPrefix}indexer.q_proj.weight") ||
            TryGetMtpTensor(gguf, out _, $"{layerPrefix}ffn_gate_inp.weight"))
        {
            return false;
        }

        TryGetMtpTensor(gguf, out var enormT, $"{nextnPrefix}enorm.weight", "mtp.enorm.weight");
        TryGetMtpTensor(gguf, out var hnormT, $"{nextnPrefix}hnorm.weight", "mtp.hnorm.weight");
        TryGetMtpTensor(gguf, out var shNormT, $"{nextnPrefix}shared_head_norm.weight", $"{nextnPrefix}shared_head.norm.weight", "mtp.shared_head_norm.weight");
        TryGetMtpTensor(gguf, out var shHeadT, $"{nextnPrefix}shared_head_head.weight", $"{nextnPrefix}shared_head.head.weight", $"{nextnPrefix}shared_head.weight", "mtp.shared_head_head.weight");

        TryGetMtpTensor(gguf, out var attnNormT, $"{layerPrefix}attn_norm.weight", $"{layerPrefix}input_layernorm.weight");
        TryGetMtpTensor(gguf, out var qT, $"{layerPrefix}attn_q.weight");
        TryGetMtpTensor(gguf, out var qBiasT, $"{layerPrefix}attn_q.bias");
        TryGetMtpTensor(gguf, out var kT, $"{layerPrefix}attn_k.weight");
        TryGetMtpTensor(gguf, out var kBiasT, $"{layerPrefix}attn_k.bias");
        TryGetMtpTensor(gguf, out var vT, $"{layerPrefix}attn_v.weight");
        TryGetMtpTensor(gguf, out var vBiasT, $"{layerPrefix}attn_v.bias");
        TryGetMtpTensor(gguf, out var outT, $"{layerPrefix}attn_output.weight");
        TryGetMtpTensor(gguf, out var outBiasT, $"{layerPrefix}attn_output.bias");
        TryGetMtpTensor(gguf, out var qNormT, $"{layerPrefix}attn_q_norm.weight");
        TryGetMtpTensor(gguf, out var kNormT, $"{layerPrefix}attn_k_norm.weight");

        TryGetMtpTensor(gguf, out var ffnNormT, $"{layerPrefix}ffn_norm.weight", $"{layerPrefix}post_attention_norm.weight");
        TryGetMtpTensor(gguf, out var ffnGateT, $"{layerPrefix}ffn_gate.weight");
        TryGetMtpTensor(gguf, out var ffnUpT, $"{layerPrefix}ffn_up.weight");
        TryGetMtpTensor(gguf, out var ffnUpBiasT, $"{layerPrefix}ffn_up.bias");
        TryGetMtpTensor(gguf, out var ffnDownT, $"{layerPrefix}ffn_down.weight");

        if (qT == null || kT == null || vT == null || outT == null || qNormT == null || kNormT == null ||
            ffnUpT == null || ffnDownT == null)
        {
            return false;
        }

        int headDim = qNormT.Dimensions.Length > 0 ? (int)qNormT.Dimensions[0] : HeadDim;
        if (headDim != HeadDim)
            return false;

        int nH = outT.Dimensions.Length >= 1 ? Math.Max(1, (int)outT.Dimensions[0] / HeadDim) : _nH;
        int nKv = kT.Dimensions.Length >= 2 ? Math.Max(1, (int)kT.Dimensions[1] / HeadDim) : _nKv;
        int qDim = nH * HeadDim;
        int kvDim = nKv * HeadDim;
        bool hasQGate = qT.Dimensions.Length >= 2 && (int)qT.Dimensions[1] == 2 * qDim;
        if (!hasQGate || nH != _nH || nKv != _nKv)
            return false;

        bool SupportsMat(GgufTensorInfo? t) => t == null || IsSupportedMatType(t.Type);
        if (!SupportsMat(ehProjT) || !SupportsMat(fcEmbT) || !SupportsMat(fcHidT) ||
            !SupportsMat(qT) || !SupportsMat(kT) || !SupportsMat(vT) || !SupportsMat(outT) ||
            !SupportsMat(ffnGateT) || !SupportsMat(ffnUpT) || !SupportsMat(ffnDownT) ||
            ffnGateT == null)
        {
            return false;
        }

        bool reuseTrunkHead = shHeadT == null || (ReferenceEquals(gguf, _w.Gguf) && shHeadT.Name == "output.weight");
        if (!reuseTrunkHead && !SupportsMat(shHeadT))
            return false;

        bool isSidecar = !ReferenceEquals(gguf, _w.Gguf);
        byte* sideEmbdPtr = null;
        GgufType sideEmbdType = _w.EmbdType;
        if (isSidecar && gguf.TryGetTensor("token_embd.weight", out var sideEmbdT) && sideEmbdT != null)
        {
            sideEmbdPtr = gguf.GetTensorPointer(sideEmbdT);
            sideEmbdType = sideEmbdT.Type;
        }

        var ownedAllocs = new List<IntPtr>();
        var ownedTrl = new List<TrellisCudaRunner.DeviceMatrix>();
        try
        {
            IntPtr AllocMtp(long bytes)
            {
                IntPtr p = _ctx.AllocateDevice((nuint)bytes);
                ownedAllocs.Add(p);
                return p;
            }
            IntPtr UploadMtpF32(GgufTensorInfo? t, int count)
            {
                if (t == null) return IntPtr.Zero;
                if (ReferenceEquals(gguf, _w.Gguf))
                {
                    float* fp = _w.LoadFloat32Pointer(t);
                    IntPtr dst = AllocMtp((long)count * 4);
                    _ctx.Check(_ctx.MemcpyHtoD(dst, (IntPtr)fp, (nuint)((long)count * 4)), "HtoD(mtp_f32)");
                    return dst;
                }
                var tmp = new float[count];
                byte* raw = gguf.GetTensorPointer(t);
                fixed (float* pDst = tmp)
                {
                    if (t.Type == GgufType.F32)
                        Buffer.MemoryCopy(raw, pDst, (ulong)count * 4, (ulong)count * 4);
                    else
                        QuantKernels.ExtractEmbedding(t.Type, raw, 0, pDst, count);
                    IntPtr dst = AllocMtp((long)count * 4);
                    _ctx.Check(_ctx.MemcpyHtoD(dst, (IntPtr)pDst, (nuint)((long)count * 4)), "HtoD(mtp_side_f32)");
                    return dst;
                }
            }
            // Pre-size a single contiguous 256B-aligned arena for all raw (non-Trellis) MTP drafter matrices
            // so hardware L2 persisting cache pinning (<= MaxPersistingL2Bytes, e.g. 22 MiB on RTX 4060)
            // covers the entire small drafter weight slab in a single CUaccessPolicyWindow!
            static long Align256(long v) => (v + 255L) & ~255L;
            static long RawMatBytes(GgufTensorInfo? t)
            {
                if (t == null || GgufTypes.IsTrellis(t.Type)) return 0;
                int k = t.Dimensions.Length >= 1 ? (int)t.Dimensions[0] : 0;
                int n = t.Dimensions.Length >= 2 ? (int)t.Dimensions[1] : 1;
                return Align256(GgufTypes.GetRowBytes(t.Type, k) * n);
            }

            long rawArenaTotal = RawMatBytes(ehProjT) + RawMatBytes(fcEmbT) + RawMatBytes(fcHidT)
                + RawMatBytes(qT) + RawMatBytes(kT) + RawMatBytes(vT) + RawMatBytes(outT)
                + RawMatBytes(ffnGateT) + RawMatBytes(ffnUpT) + RawMatBytes(ffnDownT);
            IntPtr mtpWeightArena = rawArenaTotal > 0 ? AllocMtp(rawArenaTotal) : IntPtr.Zero;
            long mtpArenaCursor = 0;

            MatGpu UploadMtpMat(GgufTensorInfo t, bool pinInArena = true)
            {
                if (GgufTypes.IsTrellis(t.Type))
                {
                    byte* p = gguf.GetTensorPointer(t);
                    if (!TrellisWeightRegistry.TryGet(p, out var binding) || binding == null)
                        throw new InvalidOperationException($"Missing Trellis binding for '{t.Name}'.");
                    var dm = (_trl ?? throw new InvalidOperationException("Trellis runner not initialized.")).Upload(binding);
                    ownedTrl.Add(dm);
                    return new MatGpu { Trellis = dm };
                }

                int k = t.Dimensions.Length >= 1 ? (int)t.Dimensions[0] : 0;
                int n = t.Dimensions.Length >= 2 ? (int)t.Dimensions[1] : 1;
                long bytes = GgufTypes.GetRowBytes(t.Type, k) * n;
                IntPtr dev;
                if (pinInArena && mtpWeightArena != IntPtr.Zero && mtpArenaCursor + Align256(bytes) <= rawArenaTotal)
                {
                    dev = mtpWeightArena + (nint)mtpArenaCursor;
                    mtpArenaCursor += Align256(bytes);
                }
                else
                {
                    dev = AllocMtp(bytes);
                }
                _ctx.Check(_ctx.MemcpyHtoD(dev, (IntPtr)gguf.GetTensorPointer(t), (nuint)bytes), $"HtoD(mtp_{t.Type})");
                bool usePrism = ReferenceEquals(gguf, _w.Gguf) && (_w.PrismHadamard?.IsForwardRotated(t.Name) ?? false);
                return new MatGpu
                {
                    RawPtr = dev,
                    RawType = t.Type,
                    RawK = k,
                    RawN = n,
                    PrismHadamard = usePrism,
                    PrismGdnVPerm = false
                };
            }

            long histBytes = (long)_maxSeq * _dim * 4L;
            IntPtr hiddenHistory = AllocMtp(histBytes);
            IntPtr emb = AllocMtp((long)_dim * 4L);
            IntPtr prevHid = AllocMtp((long)_dim * 4L);
            IntPtr embNorm = AllocMtp((long)_dim * 4L);
            IntPtr hidNorm = AllocMtp((long)_dim * 4L);
            IntPtr ehConcat = AllocMtp(2L * _dim * 4L);
            IntPtr hidden = AllocMtp((long)_dim * 4L);

            IntPtr kCache = AllocMtp((long)nKv * _maxSeq * HeadDim * (_useQ8Kv ? 1L : 2L));
            IntPtr vCache = AllocMtp((long)nKv * _maxSeq * HeadDim * (_useQ8Kv ? 1L : 2L));
            IntPtr kScale = _useQ8Kv ? AllocMtp((long)nKv * _maxSeq * 8L * 2L) : IntPtr.Zero;
            IntPtr vScale = _useQ8Kv ? AllocMtp((long)nKv * _maxSeq * 8L * 2L) : IntPtr.Zero;

            IntPtr ffnGateBias = IntPtr.Zero;
            IntPtr ffnUpBias = IntPtr.Zero;
            int mtpFfnDim = (int)ffnDownT.Dimensions[0];
            if (ffnUpBiasT != null && ReferenceEquals(gguf, _w.Gguf))
            {
                float* pBias = _w.LoadFloat32Pointer(ffnUpBiasT);
                ffnGateBias = AllocMtp((long)mtpFfnDim * 4);
                ffnUpBias = AllocMtp((long)mtpFfnDim * 4);
                _ctx.Check(_ctx.MemcpyHtoD(ffnGateBias, (IntPtr)pBias, (nuint)((long)mtpFfnDim * 4)), "HtoD(mtp_gbias)");
                _ctx.Check(_ctx.MemcpyHtoD(ffnUpBias, (IntPtr)(pBias + mtpFfnDim), (nuint)((long)mtpFfnDim * 4)), "HtoD(mtp_ubias)");
            }

            float mtpEps = gguf.Metadata.ContainsKey($"{gguf.Architecture}.attention.layer_norm_rms_epsilon")
                ? gguf.RmsNormEps : _w.RmsNormEps;
            int ropeDim = gguf.RopeDimensionCount > 0 ? gguf.RopeDimensionCount : (_w.RopeDimensionCount > 0 ? _w.RopeDimensionCount : HeadDim);
            float ropeFreq = gguf.Metadata.ContainsKey($"{gguf.Architecture}.rope.freq_base") ? gguf.RopeFreqBase : _w.RopeFreqBase;

            _mtpState = new CudaMtpState
            {
                OwnedAllocs = ownedAllocs,
                OwnedTrellis = ownedTrl,
                HiddenHistory = hiddenHistory,
                HistoryValid = new bool[_maxSeq],
                Emb = emb,
                PrevHid = prevHid,
                EmbNorm = embNorm,
                HidNorm = hidNorm,
                EhConcat = ehConcat,
                Hidden = hidden,
                KCache = kCache,
                VCache = vCache,
                KScale = kScale,
                VScale = vScale,
                Enorm = UploadMtpF32(enormT, _dim),
                Hnorm = UploadMtpF32(hnormT, _dim),
                EhProj = ehProjT != null ? UploadMtpMat(ehProjT) : null,
                FcEmb = fcEmbT != null ? UploadMtpMat(fcEmbT) : null,
                FcHidden = fcHidT != null ? UploadMtpMat(fcHidT) : null,
                AttnNorm = UploadMtpF32(attnNormT, _dim),
                QW = UploadMtpMat(qT),
                KW = UploadMtpMat(kT),
                VW = UploadMtpMat(vT),
                OW = UploadMtpMat(outT),
                QNorm = UploadMtpF32(qNormT, HeadDim),
                KNorm = UploadMtpF32(kNormT, HeadDim),
                QBias = UploadMtpF32(qBiasT, 2 * qDim),
                KBias = UploadMtpF32(kBiasT, kvDim),
                VBias = UploadMtpF32(vBiasT, kvDim),
                OBias = UploadMtpF32(outBiasT, _dim),
                FfnNorm = UploadMtpF32(ffnNormT, _dim),
                GW = UploadMtpMat(ffnGateT),
                UW = UploadMtpMat(ffnUpT),
                DW = UploadMtpMat(ffnDownT),
                GBias = ffnGateBias,
                UBias = ffnUpBias,
                SharedHeadNorm = shNormT != null ? UploadMtpF32(shNormT, _dim) : _dOutNorm,
                SharedHeadMat = reuseTrunkHead ? _outMat : UploadMtpMat(shHeadT!, pinInArena: false),
                NumHeads = nH,
                NumHeadsKv = nKv,
                FfnDim = mtpFfnDim,
                RopeDim = ropeDim,
                RopeFreqBase = ropeFreq,
                RmsNormEps = mtpEps,
                AttnScale = 1.0f / MathF.Sqrt(HeadDim),
                SidecarEmbdPtr = sideEmbdPtr,
                SidecarEmbdType = sideEmbdType,
                L2WindowSpec = (mtpWeightArena != IntPtr.Zero && rawArenaTotal > 0)
                    ? _ctx.ConfigureL2PersistingWindow(_stream, mtpWeightArena, rawArenaTotal, requestedHitRatio: 1.0f, clampMode: L2ClampMode.TruncateWindow)
                    : default
            };
            return true;
        }
        catch
        {
            foreach (var tm in ownedTrl) tm.Dispose();
            foreach (var p in ownedAllocs) _ctx.FreeDevice(p);
            return false;
        }
    }

    private static bool TryGetMtpTensor(GgufFile gguf, out GgufTensorInfo? info, params string[] names)
    {
        for (int i = 0; i < names.Length; i++)
        {
            if (gguf.TryGetTensor(names[i], out info) && info != null)
                return true;
        }
        info = null;
        return false;
    }

    private void RecordCudaHiddenHistorySingle(int pos)
    {
        if (_mtpState == null || (uint)pos >= (uint)_maxSeq)
            return;
        IntPtr dst = _mtpState.HiddenHistory + (nint)((long)pos * _dim * 4);
        _ctx.Check(_ctx.MemcpyDtoDAsync(dst, _dX, (nuint)((long)_dim * 4), _stream), "DtoD(hist_single)");
        _mtpState.HistoryValid[pos] = true;
    }

    private void RecordCudaHiddenHistoryBatch(int startPos, int count)
    {
        if (_mtpState == null || _bX == IntPtr.Zero || count <= 0 || startPos < 0 || startPos + count > _maxSeq)
            return;
        IntPtr dst = _mtpState.HiddenHistory + (nint)((long)startPos * _dim * 4);
        _ctx.Check(_ctx.MemcpyDtoDAsync(dst, _bX, (nuint)((long)count * _dim * 4), _stream), "DtoD(hist_batch)");
        _mtpState.HistoryValid.AsSpan(startPos, count).Fill(true);
    }

    internal void ResetGpuMtpState()
    {
        if (_mtpState == null)
            return;
        Array.Clear(_mtpState.HistoryValid);
    }

    private void LaunchMtpNormOrCopy(IntPtr src, IntPtr wNorm, IntPtr dst, int size, int rows, float eps)
    {
        if (wNorm != IntPtr.Zero)
        {
            IntPtr* rArgs = stackalloc IntPtr[6];
            rArgs[0] = (IntPtr)(&src); rArgs[1] = (IntPtr)(&wNorm); rArgs[2] = (IntPtr)(&dst);
            rArgs[3] = (IntPtr)(&size); rArgs[4] = (IntPtr)(&rows); rArgs[5] = (IntPtr)(&eps);
            _ctx.Check(_ctx.LaunchKernel(_fnRms, (uint)rows, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)rArgs, IntPtr.Zero), "q35_rmsnorm(mtp)");
        }
        else
        {
            _ctx.Check(_ctx.MemcpyDtoDAsync(dst, src, (nuint)((long)rows * size * 4L), _stream), "DtoD(mtp_copy)");
        }
    }

    internal void DraftMtpSyncPrefix(ReadOnlySpan<int> tokens, int startPairPos, int endPairPos)
    {
        if (startPairPos >= endPairPos) return;
        var st = _mtpState ?? throw new InvalidOperationException("CUDA GPU MTP state is not initialized.");
        _ctx.MakeCurrent();

        int maxPair = Math.Min(endPairPos, _maxSeq);
        if (_fnConcat2Batch != IntPtr.Zero && st.NumHeads <= _nH && st.NumHeadsKv <= _nKv && 2 * _qDim >= 2 * _dim)
        {
            EnsureBatchBuffers();
            IntPtr* a = stackalloc IntPtr[18];
            for (int p = startPairPos; p < maxPair;)
            {
                int count = Math.Min(_batchMax, maxPair - p);
                if (count == 1)
                {
                    DraftMtpSyncKvSingle(st, p, tokens[p + 1]);
                    p += 1;
                    continue;
                }

                for (int t = 0; t < count; t++)
                {
                    int nextTok = tokens[p + t + 1];
                    if (st.SidecarEmbdPtr != null)
                        ExtractAndRotateEmbedding(st.SidecarEmbdType, st.SidecarEmbdPtr, nextTok, _hostEmbBatch!.AsSpan(t * _dim, _dim), checkInverse: false);
                    else
                        ExtractAndRotateEmbedding(_w.EmbdType, _w.EmbdWeight, nextTok, _hostEmbBatch!.AsSpan(t * _dim, _dim), checkInverse: true);
                }
                fixed (float* pEmbAll = _hostEmbBatch)
                    _ctx.Check(_ctx.MemcpyHtoDAsync(_bX, (IntPtr)pEmbAll, (nuint)((long)count * _dim * 4L), _stream), "HtoD(mtp_sync_emb)");

                IntPtr prevHidSrc = st.HiddenHistory + (nint)((long)p * _dim * 4L);
                LaunchMtpNormOrCopy(_bX, st.Enorm, _bNorm, _dim, count, st.RmsNormEps);
                LaunchMtpNormOrCopy(prevHidSrc, st.Hnorm, _bProj, _dim, count, st.RmsNormEps);

                if (st.EhProj != null)
                {
                    IntPtr dstEh = _bQFull;
                    int dimLocal = _dim, rowsLocal = count;
                    IntPtr nb = _bNorm, pr = _bProj;
                    a[0] = (IntPtr)(&nb); a[1] = (IntPtr)(&pr); a[2] = (IntPtr)(&dstEh);
                    a[3] = (IntPtr)(&dimLocal); a[4] = (IntPtr)(&rowsLocal);
                    _ctx.Check(_ctx.LaunchKernel(_fnConcat2Batch, (uint)((_dim + 255) / 256), (uint)count, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_concat2_batch(mtp)");
                    if (count >= 2 && count <= 8 && _fnGemmQ4_0Q8Small != IntPtr.Zero && CanUseQ4_0Q8(st.EhProj) && _bQ8Q != IntPtr.Zero)
                    {
                        LaunchQuantQ8Soa(dstEh, _bQ8Q, _bQ8D, st.EhProj.RawK, count, _stream);
                        LaunchRawQ4_0Q8Small(st.EhProj, _bQ8Q, _bQ8D, _bX, count);
                    }
                    else
                    {
                        LaunchTrellisBatch(st.EhProj, dstEh, _bX, count);
                    }
                }
                else
                {
                    LaunchTrellisBatch(st.FcEmb!, _bNorm, _bX, count);
                    LaunchTrellisBatch(st.FcHidden!, _bProj, _bAct, count);
                    LaunchAdd(_bX, _bAct, count * _dim);
                }

                LaunchMtpNormOrCopy(_bX, st.AttnNorm, _bNorm, _dim, count, st.RmsNormEps);
                if (count >= 2 && count <= 8 && _fnGemmQ4_0Q8Small != IntPtr.Zero && CanUseQ4_0Q8(st.KW) && CanUseQ4_0Q8(st.VW) && _bQ8Q != IntPtr.Zero)
                {
                    LaunchQuantQ8Soa(_bNorm, _bQ8Q, _bQ8D, _dim, count, _stream);
                    LaunchRawQ4_0Q8Small(st.KW, _bQ8Q, _bQ8D, _bK, count);
                    LaunchRawQ4_0Q8Small(st.VW, _bQ8Q, _bQ8D, _bV, count);
                }
                else
                {
                    LaunchTrellisBatchDual(st.KW, st.VW, _bNorm, _bK, _bV, count);
                }
                if (st.KBias != IntPtr.Zero) LaunchBiasBatch(_bK, st.KBias, st.NumHeadsKv * HeadDim, count);
                if (st.VBias != IntPtr.Zero) LaunchBiasBatch(_bV, st.VBias, st.NumHeadsKv * HeadDim, count);

                int sp = p, nQ = st.NumHeads, nKv = st.NumHeadsKv, maxS = _maxSeq, rDim = st.RopeDim;
                float fEps = st.RmsNormEps, fBase = st.RopeFreqBase;
                IntPtr qf = _bQFull, kr = _bK, vr = _bV, qn = st.QNorm, kn = st.KNorm, qo = _bQ, go = _bGate, kc = st.KCache, vc = st.VCache;
                if (_useQ8Kv)
                {
                    IntPtr ks = st.KScale, vs = st.VScale;
                    a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
                    a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
                    a[8] = (IntPtr)(&ks); a[9] = (IntPtr)(&vc); a[10] = (IntPtr)(&vs); a[11] = (IntPtr)(&sp);
                    a[12] = (IntPtr)(&nQ); a[13] = (IntPtr)(&nKv); a[14] = (IntPtr)(&maxS); a[15] = (IntPtr)(&rDim);
                    a[16] = (IntPtr)(&fEps); a[17] = (IntPtr)(&fBase);
                    _ctx.Check(_ctx.LaunchKernel(_fnPrepBQ8, (uint)(nQ + 2 * nKv), (uint)count, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep_batch_q8(mtp)");
                }
                else
                {
                    a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
                    a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
                    a[8] = (IntPtr)(&vc); a[9] = (IntPtr)(&sp); a[10] = (IntPtr)(&nQ); a[11] = (IntPtr)(&nKv);
                    a[12] = (IntPtr)(&maxS); a[13] = (IntPtr)(&rDim); a[14] = (IntPtr)(&fEps); a[15] = (IntPtr)(&fBase);
                    _ctx.Check(_ctx.LaunchKernel(_fnPrepB, (uint)(nQ + 2 * nKv), (uint)count, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep_batch(mtp)");
                }
                p += count;
            }
            return;
        }

        for (int p = startPairPos; p < maxPair; p++)
        {
            DraftMtpSyncKvSingle(st, p, tokens[p + 1]);
        }
    }

    private void DraftMtpSyncKvSingle(CudaMtpState st, int pairPos, int nextTokenId)
    {
        if (st.SidecarEmbdPtr != null)
            ExtractAndRotateEmbedding(st.SidecarEmbdType, st.SidecarEmbdPtr, nextTokenId, _hostEmb.AsSpan(0, _dim), checkInverse: false);
        else
            ExtractAndRotateEmbedding(_w.EmbdType, _w.EmbdWeight, nextTokenId, _hostEmb.AsSpan(0, _dim), checkInverse: true);
        fixed (float* pEmb = _hostEmb)
            _ctx.Check(_ctx.MemcpyHtoDAsync(st.Emb, (IntPtr)pEmb, (nuint)((long)_dim * 4), _stream), "HtoD(mtp_emb_kv)");

        int posLocal = pairPos;
        _ctx.Check(_ctx.MemcpyHtoDAsync(_dPos, (IntPtr)(&posLocal), 4, _stream), "HtoD(mtp_pos_kv)");

        IntPtr srcHid = ((uint)pairPos < (uint)_maxSeq && st.HistoryValid[pairPos])
            ? (st.HiddenHistory + (nint)((long)pairPos * _dim * 4))
            : _dX;
        LaunchMtpNormOrCopy(st.Emb, st.Enorm, st.EmbNorm, _dim, 1, st.RmsNormEps);
        LaunchMtpNormOrCopy(srcHid, st.Hnorm, st.HidNorm, _dim, 1, st.RmsNormEps);

        if (st.EhProj != null)
        {
            _ctx.Check(_ctx.MemcpyDtoDAsync(st.EhConcat, st.EmbNorm, (nuint)((long)_dim * 4), _stream), "DtoD(eh_emb_kv)");
            _ctx.Check(_ctx.MemcpyDtoDAsync(st.EhConcat + (nint)((long)_dim * 4), st.HidNorm, (nuint)((long)_dim * 4), _stream), "DtoD(eh_hid_kv)");
            LaunchTrellisMv(st.EhProj, st.EhConcat, st.Hidden);
        }
        else
        {
            LaunchTrellisMv(st.FcEmb!, st.EmbNorm, st.Hidden);
            LaunchTrellisMv(st.FcHidden!, st.HidNorm, _dProj);
            LaunchAdd(st.Hidden, _dProj, _dim);
        }

        LaunchMtpNormOrCopy(st.Hidden, st.AttnNorm, _dNorm, _dim, 1, st.RmsNormEps);
        if (CanUseQ4_0Q8(st.KW) && CanUseQ4_0Q8(st.VW))
        {
            LaunchQuantQ8Soa(_dNorm, _dQ8Q, _dQ8D, _dim, 1, _stream);
            LaunchTrellisMv(st.KW, _dNorm, _dK, alreadyQ8: true);
            LaunchTrellisMv(st.VW, _dNorm, _dV, alreadyQ8: true);
        }
        else
        {
            LaunchTrellisMv(st.KW, _dNorm, _dK);
            LaunchTrellisMv(st.VW, _dNorm, _dV);
        }
        if (st.KBias != IntPtr.Zero) LaunchAdd(_dK, st.KBias, st.NumHeadsKv * HeadDim);
        if (st.VBias != IntPtr.Zero) LaunchAdd(_dV, st.VBias, st.NumHeadsKv * HeadDim);

        IntPtr* a = stackalloc IntPtr[18];
        IntPtr qf = _dQFull, kr = _dK, vr = _dV, qn = st.QNorm, kn = st.KNorm, qo = _dQ, go = _dGate, kc = st.KCache, vc = st.VCache, dPos = _dPos;
        int nQ = st.NumHeads, nKv = st.NumHeadsKv, maxS = _maxSeq, rDim = st.RopeDim;
        float fEps = st.RmsNormEps, fBase = st.RopeFreqBase;
        if (_useQ8Kv)
        {
            IntPtr ks = st.KScale, vs = st.VScale;
            a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
            a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
            a[8] = (IntPtr)(&ks); a[9] = (IntPtr)(&vc); a[10] = (IntPtr)(&vs); a[11] = (IntPtr)(&dPos);
            a[12] = (IntPtr)(&nQ); a[13] = (IntPtr)(&nKv); a[14] = (IntPtr)(&maxS); a[15] = (IntPtr)(&rDim);
            a[16] = (IntPtr)(&fEps); a[17] = (IntPtr)(&fBase);
            _ctx.Check(_ctx.LaunchKernel(_fnPrepQ8, (uint)(nQ + 2 * nKv), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep_q8(mtp_kv)");
        }
        else
        {
            a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
            a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
            a[8] = (IntPtr)(&vc); a[9] = (IntPtr)(&dPos); a[10] = (IntPtr)(&nQ); a[11] = (IntPtr)(&nKv);
            a[12] = (IntPtr)(&maxS); a[13] = (IntPtr)(&rDim); a[14] = (IntPtr)(&fEps); a[15] = (IntPtr)(&fBase);
            _ctx.Check(_ctx.LaunchKernel(_fnPrep, (uint)(nQ + 2 * nKv), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep(mtp_kv)");
        }
    }

    private IntPtr EnsureDraftGraph(CudaMtpState st, bool usePrevDraftHidden)
    {
        if (_graphDisabled || st.DraftGraphDisabled) return IntPtr.Zero;
        IntPtr existing = usePrevDraftHidden ? st.DraftGraphFromPrev : st.DraftGraphFromHist;
        if (existing != IntPtr.Zero) return existing;

        try
        {
            if (SupportsDeviceSampling)
                _deviceSampler ??= new CudaDeviceSampler(_ctx, _module, _stream);
            _ctx.Check(_ctx.StreamSynchronize(_stream), "pre-dcapture sync");
            _ctx.Check(_ctx.StreamBeginCapture(_stream, 0), "cuStreamBeginCapture(draft)");
            IntPtr exec = IntPtr.Zero;
            try
            {
                EnqueueMtpStepCore(st, pairPos: 0, usePrevDraftHidden: usePrevDraftHidden, computeLogits: true, fuseGreedyArgmax: true);
            }
            finally
            {
                _ctx.StreamEndCapture(_stream, out IntPtr capturedGraph);
                if (capturedGraph != IntPtr.Zero)
                {
                    try
                    {
                        _ctx.Check(_ctx.GraphInstantiateWithFlags(out exec, capturedGraph, 0), "cuGraphInstantiate(draft)");
                    }
                    finally
                    {
                        _ctx.GraphDestroy(capturedGraph);
                    }
                }
            }
            if (exec == IntPtr.Zero)
                throw new InvalidOperationException("CUDA/HIP draft stream capture returned a null graph.");
            if (usePrevDraftHidden) st.DraftGraphFromPrev = exec;
            else st.DraftGraphFromHist = exec;
            return exec;
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[CUDA GPU] MTP Draft Graph capture unavailable ({ex.Message}); using direct launch.");
            st.DraftGraphDisabled = true;
            return IntPtr.Zero;
        }
    }

    private void EnqueueMtpStepCore(CudaMtpState st, int pairPos, bool usePrevDraftHidden, bool computeLogits, bool fuseGreedyArgmax)
    {
        if (usePrevDraftHidden)
        {
            _ctx.Check(_ctx.MemcpyDtoDAsync(st.PrevHid, st.Hidden, (nuint)((long)_dim * 4), _stream), "DtoD(mtp_prev_hid)");
        }
        else if (_fnCopyRowDpos != IntPtr.Zero && ((uint)pairPos < (uint)_maxSeq && st.HistoryValid[pairPos]))
        {
            IntPtr* cArgs = stackalloc IntPtr[4];
            IntPtr histPtr = st.HiddenHistory, dPosPtr = _dPos, dstPtr = st.PrevHid;
            int dimLocal = _dim;
            cArgs[0] = (IntPtr)(&histPtr); cArgs[1] = (IntPtr)(&dPosPtr); cArgs[2] = (IntPtr)(&dstPtr); cArgs[3] = (IntPtr)(&dimLocal);
            _ctx.Check(_ctx.LaunchKernel(_fnCopyRowDpos, (uint)((_dim + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)cArgs, IntPtr.Zero), "q35_copy_row_dpos");
        }
        else
        {
            IntPtr srcHid = ((uint)pairPos < (uint)_maxSeq && st.HistoryValid[pairPos])
                ? (st.HiddenHistory + (nint)((long)pairPos * _dim * 4))
                : _dX;
            _ctx.Check(_ctx.MemcpyDtoDAsync(st.PrevHid, srcHid, (nuint)((long)_dim * 4), _stream), "DtoD(mtp_prev_hid)");
        }

        LaunchMtpNormOrCopy(st.Emb, st.Enorm, st.EmbNorm, _dim, 1, st.RmsNormEps);
        LaunchMtpNormOrCopy(st.PrevHid, st.Hnorm, st.HidNorm, _dim, 1, st.RmsNormEps);

        if (st.EhProj != null)
        {
            if (_fnConcat2Batch != IntPtr.Zero)
            {
                IntPtr* ca = stackalloc IntPtr[5];
                IntPtr pA = st.EmbNorm, pB = st.HidNorm, pD = st.EhConcat;
                int dimLocal = _dim, rowsOne = 1;
                ca[0] = (IntPtr)(&pA); ca[1] = (IntPtr)(&pB); ca[2] = (IntPtr)(&pD);
                ca[3] = (IntPtr)(&dimLocal); ca[4] = (IntPtr)(&rowsOne);
                _ctx.Check(_ctx.LaunchKernel(_fnConcat2Batch, (uint)((_dim + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)ca, IntPtr.Zero), "q35_concat2_batch(mtp_step)");
            }
            else
            {
                _ctx.Check(_ctx.MemcpyDtoDAsync(st.EhConcat, st.EmbNorm, (nuint)((long)_dim * 4), _stream), "DtoD(eh_emb)");
                _ctx.Check(_ctx.MemcpyDtoDAsync(st.EhConcat + (nint)((long)_dim * 4), st.HidNorm, (nuint)((long)_dim * 4), _stream), "DtoD(eh_hid)");
            }
            LaunchTrellisMv(st.EhProj, st.EhConcat, st.Hidden);
        }
        else
        {
            LaunchTrellisMv(st.FcEmb!, st.EmbNorm, st.Hidden);
            LaunchTrellisMv(st.FcHidden!, st.HidNorm, _dProj);
            LaunchAdd(st.Hidden, _dProj, _dim);
        }

        // Attention sub-block
        LaunchMtpNormOrCopy(st.Hidden, st.AttnNorm, _dNorm, _dim, 1, st.RmsNormEps);
        if (CanUseQ4_0Q8(st.QW) && CanUseQ4_0Q8(st.KW) && CanUseQ4_0Q8(st.VW))
        {
            LaunchQuantQ8Soa(_dNorm, _dQ8Q, _dQ8D, _dim, 1, _stream);
            LaunchTrellisMv(st.QW, _dNorm, _dQFull, alreadyQ8: true);
            LaunchTrellisMv(st.KW, _dNorm, _dK, alreadyQ8: true);
            LaunchTrellisMv(st.VW, _dNorm, _dV, alreadyQ8: true);
        }
        else
        {
            LaunchTrellisMv(st.QW, _dNorm, _dQFull);
            LaunchTrellisMv(st.KW, _dNorm, _dK);
            LaunchTrellisMv(st.VW, _dNorm, _dV);
        }
        if (st.QBias != IntPtr.Zero) LaunchAdd(_dQFull, st.QBias, 2 * st.NumHeads * HeadDim);
        if (st.KBias != IntPtr.Zero) LaunchAdd(_dK, st.KBias, st.NumHeadsKv * HeadDim);
        if (st.VBias != IntPtr.Zero) LaunchAdd(_dV, st.VBias, st.NumHeadsKv * HeadDim);

        IntPtr* a = stackalloc IntPtr[18];
        if (_useQ8Kv)
        {
            IntPtr qf = _dQFull, kr = _dK, vr = _dV, qn = st.QNorm, kn = st.KNorm, qo = _dQ, go = _dGate;
            IntPtr kc = st.KCache, ks = st.KScale, vc = st.VCache, vs = st.VScale, dPos = _dPos;
            int nQ = st.NumHeads, nKv = st.NumHeadsKv, maxS = _maxSeq, rDim = st.RopeDim;
            float fEps = st.RmsNormEps, fBase = st.RopeFreqBase;
            a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
            a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
            a[8] = (IntPtr)(&ks); a[9] = (IntPtr)(&vc); a[10] = (IntPtr)(&vs); a[11] = (IntPtr)(&dPos);
            a[12] = (IntPtr)(&nQ); a[13] = (IntPtr)(&nKv); a[14] = (IntPtr)(&maxS); a[15] = (IntPtr)(&rDim);
            a[16] = (IntPtr)(&fEps); a[17] = (IntPtr)(&fBase);
            _ctx.Check(_ctx.LaunchKernel(_fnPrepQ8, (uint)(nQ + 2 * nKv), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep_q8(mtp)");

            IntPtr sc = _dScores, ao = _dAttnOut;
            float scale = st.AttnScale;
            a[0] = (IntPtr)(&qo); a[1] = (IntPtr)(&go); a[2] = (IntPtr)(&kc); a[3] = (IntPtr)(&ks);
            a[4] = (IntPtr)(&vc); a[5] = (IntPtr)(&vs); a[6] = (IntPtr)(&sc); a[7] = (IntPtr)(&ao);
            a[8] = (IntPtr)(&dPos); a[9] = (IntPtr)(&nQ); a[10] = (IntPtr)(&nKv); a[11] = (IntPtr)(&maxS);
            a[12] = (IntPtr)(&scale);
            _ctx.Check(_ctx.LaunchKernel(_fnDecQ8, (uint)nQ, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_decode_q8(mtp)");
        }
        else
        {
            IntPtr qf = _dQFull, kr = _dK, vr = _dV, qn = st.QNorm, kn = st.KNorm, qo = _dQ, go = _dGate;
            IntPtr kc = st.KCache, vc = st.VCache, dPos = _dPos;
            int nQ = st.NumHeads, nKv = st.NumHeadsKv, maxS = _maxSeq, rDim = st.RopeDim;
            float fEps = st.RmsNormEps, fBase = st.RopeFreqBase;
            a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
            a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
            a[8] = (IntPtr)(&vc); a[9] = (IntPtr)(&dPos); a[10] = (IntPtr)(&nQ); a[11] = (IntPtr)(&nKv);
            a[12] = (IntPtr)(&maxS); a[13] = (IntPtr)(&rDim); a[14] = (IntPtr)(&fEps); a[15] = (IntPtr)(&fBase);
            _ctx.Check(_ctx.LaunchKernel(_fnPrep, (uint)(nQ + 2 * nKv), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep(mtp)");

            IntPtr sc = _dScores, ao = _dAttnOut;
            float scale = st.AttnScale;
            a[0] = (IntPtr)(&qo); a[1] = (IntPtr)(&go); a[2] = (IntPtr)(&kc); a[3] = (IntPtr)(&vc);
            a[4] = (IntPtr)(&sc); a[5] = (IntPtr)(&ao); a[6] = (IntPtr)(&dPos); a[7] = (IntPtr)(&nQ);
            a[8] = (IntPtr)(&nKv); a[9] = (IntPtr)(&maxS); a[10] = (IntPtr)(&scale);
            _ctx.Check(_ctx.LaunchKernel(_fnDec, (uint)nQ, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_decode(mtp)");
        }

        LaunchTrellisMv(st.OW, _dAttnOut, _dProj);
        if (st.OBias != IntPtr.Zero) LaunchAdd(_dProj, st.OBias, _dim);
        LaunchAdd(st.Hidden, _dProj, _dim);

        // Dense SwiGLU FFN sub-block
        LaunchMtpNormOrCopy(st.Hidden, st.FfnNorm, _dNorm, _dim, 1, st.RmsNormEps);
        if (CanUseQ4_0Q8(st.GW) && CanUseQ4_0Q8(st.UW))
        {
            LaunchQuantQ8Soa(_dNorm, _dQ8Q, _dQ8D, _dim, 1, _stream);
            LaunchTrellisMv(st.GW, _dNorm, _dGateOut, alreadyQ8: true);
            LaunchTrellisMv(st.UW, _dNorm, _dUpOut, alreadyQ8: true);
        }
        else
        {
            LaunchTrellisMv(st.GW, _dNorm, _dGateOut);
            LaunchTrellisMv(st.UW, _dNorm, _dUpOut);
        }
        if (st.GBias != IntPtr.Zero) LaunchAdd(_dGateOut, st.GBias, st.FfnDim);
        if (st.UBias != IntPtr.Zero) LaunchAdd(_dUpOut, st.UBias, st.FfnDim);
        if (CanUseQ4_0Q8(st.DW))
        {
            LaunchSwiglu(_dGateOut, _dUpOut, _dAct, st.FfnDim);
            LaunchQuantQ8Soa(_dAct, _dQ8Q, _dQ8D, st.FfnDim, 1, _stream);
            LaunchRawQ4_0Q8Mv(st.DW, _dQ8Q, _dQ8D, _dProj, _stream);
        }
        else
        {
            LaunchTrellisSwigluMv(st.DW, _dGateOut, _dUpOut, _dProj);
        }
        LaunchAdd(st.Hidden, _dProj, _dim);

        if (computeLogits)
        {
            LaunchMtpNormOrCopy(st.Hidden, st.SharedHeadNorm, _dNorm, _dim, 1, st.RmsNormEps);
            LaunchTrellisMv(st.SharedHeadMat, _dNorm, _dLogits);
            if (fuseGreedyArgmax)
            {
                _deviceSampler ??= new CudaDeviceSampler(_ctx, _module, _stream);
                _deviceSampler.EnqueueArgMax(_dLogits, _vocab);
            }
        }
    }

    internal void DraftMtpStep(int pairPos, int nextTokenId, bool usePrevDraftHidden, bool computeLogits)
    {
        var st = _mtpState ?? throw new InvalidOperationException("CUDA GPU MTP state is not initialized.");
        _ctx.MakeCurrent();
        st.LastStepFusedArgmax = false;

        if (st.SidecarEmbdPtr != null)
            ExtractAndRotateEmbedding(st.SidecarEmbdType, st.SidecarEmbdPtr, nextTokenId, _hostEmb.AsSpan(0, _dim), checkInverse: false);
        else
            ExtractAndRotateEmbedding(_w.EmbdType, _w.EmbdWeight, nextTokenId, _hostEmb.AsSpan(0, _dim), checkInverse: true);
        fixed (float* pEmb = _hostEmb)
            _ctx.Check(_ctx.MemcpyHtoDAsync(st.Emb, (IntPtr)pEmb, (nuint)((long)_dim * 4), _stream), "HtoD(mtp_emb)");

        int posLocal = pairPos;
        _ctx.Check(_ctx.MemcpyHtoDAsync(_dPos, (IntPtr)(&posLocal), 4, _stream), "HtoD(mtp_pos)");

        bool canGraph = computeLogits && !_graphDisabled && !st.DraftGraphDisabled &&
                        SupportsDeviceSampling && _fnCopyRowDpos != IntPtr.Zero && _fnConcat2Batch != IntPtr.Zero &&
                        (usePrevDraftHidden || ((uint)pairPos < (uint)_maxSeq && st.HistoryValid[pairPos]));
        if (canGraph)
        {
            IntPtr g = EnsureDraftGraph(st, usePrevDraftHidden);
            if (g != IntPtr.Zero)
            {
                _ctx.Check(_ctx.GraphLaunch(g, _stream), "cuGraphLaunch(draft)");
                st.LastStepFusedArgmax = true;
                return;
            }
        }

        EnqueueMtpStepCore(st, pairPos, usePrevDraftHidden, computeLogits, fuseGreedyArgmax: false);
    }

    internal int SampleGpuMtpGreedyToken()
    {
        if (_mtpState is { LastStepFusedArgmax: true } st && _deviceSampler != null)
        {
            st.LastStepFusedArgmax = false;
            return _deviceSampler.ReadArgMaxResult();
        }
        return SampleDeviceToken(SamplingOptions.Greedy, ReadOnlySpan<int>.Empty, s_greedyFallbackSampler);
    }

    internal void CopyGpuMtpLogitsToHost(Span<float> destination)
    {
        if (_mtpState != null) _mtpState.LastStepFusedArgmax = false;
        CopyDeviceLogitsToHost(destination);
    }

    private void DisposeGpuMtp()
    {
        if (_mtpState == null)
            return;
        try
        {
            _ctx.MakeCurrent();
            if (_mtpState.L2WindowSpec.Enabled)
            {
                _ctx.ResetL2PersistingWindow(_stream, resetContextLimit: true);
            }
            if (_mtpState.DraftGraphFromHist != IntPtr.Zero) _ctx.GraphExecDestroy(_mtpState.DraftGraphFromHist);
            if (_mtpState.DraftGraphFromPrev != IntPtr.Zero) _ctx.GraphExecDestroy(_mtpState.DraftGraphFromPrev);
        }
        catch { }
        foreach (var tm in _mtpState.OwnedTrellis) tm.Dispose();
        foreach (var p in _mtpState.OwnedAllocs) _ctx.FreeDevice(p);
        _mtpState = null;
    }

    // Explicit internal interface implementation
    bool IGpuMtpDraftCapable.IsGpuMtpEnabled => IsGpuMtpEnabled;
    bool IGpuMtpDraftCapable.TryEnableGpuMtp(GgufFile gguf, int mtpBlockIndex) => TryEnableGpuMtp(gguf, mtpBlockIndex);
    void IGpuMtpDraftCapable.ResetGpuMtpState() => ResetGpuMtpState();
    void IGpuMtpDraftCapable.DraftMtpSyncPrefix(ReadOnlySpan<int> tokens, int startPairPos, int endPairPos) => DraftMtpSyncPrefix(tokens, startPairPos, endPairPos);
    void IGpuMtpDraftCapable.DraftMtpStep(int pairPos, int nextTokenId, bool usePrevDraftHidden, bool computeLogits) => DraftMtpStep(pairPos, nextTokenId, usePrevDraftHidden, computeLogits);
    int IGpuMtpDraftCapable.SampleGpuMtpGreedyToken() => SampleGpuMtpGreedyToken();
    void IGpuMtpDraftCapable.CopyGpuMtpLogitsToHost(Span<float> destination) => CopyGpuMtpLogitsToHost(destination);
}
