namespace Glacier.Inference.Gpu;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

public sealed unsafe partial class Qwen35CudaModel
{
    // ------------------------------------------------------------------ Forward

    private void EnqueueForwardPass(bool wantLogits)
    {
        int ropeDim = _w.RopeDimensionCount;
        float eps = _w.RmsNormEps;
        float freqBase = _w.RopeFreqBase;
        IntPtr* a = stackalloc IntPtr[18];

        if (_layers.Length > 0)
            LaunchRms(_dX, _layers[0].AttnNorm, _dNorm, _dim, 1);

        for (int l = 0; l < _layers.Length; l++)
        {
            var L = _layers[l];

            if (L.IsGdn)
            {
                bool shareGdnRot = L.Qkv!.PrismHadamard && L.Gate!.PrismHadamard && !L.Qkv.PrismGdnVPerm && !L.Gate.PrismGdnVPerm;
                bool shareGdnQ8 = _dQ8Q != IntPtr.Zero && CanUseQ2Q8(L.Qkv!) && CanUseQ2Q8(L.Gate!) &&
                                  L.Qkv!.PrismHadamard == L.Gate!.PrismHadamard &&
                                  (!L.Qkv.PrismHadamard || shareGdnRot);
                if (shareGdnQ8)
                {
                    if (L.Qkv!.PrismHadamard)
                        LaunchPrismHadamardFwdQ8(_dNorm, IntPtr.Zero, _dQ8Q, _dQ8D, L.Qkv, 1, _stream);
                    else
                        LaunchQuantQ8Soa(_dNorm, _dQ8Q, _dQ8D, _dim, 1, _stream);
                }
                else if (shareGdnRot)
                {
                    LaunchPrismHadamardFwd(_dNorm, _dPrismRot, L.Qkv, 1, _stream);
                }
                // Overlap Qkv + Conv + L2 (_stream) || AlphaW + BetaW + Gate (_stream2) inside the CUDA Graph!
                // AlphaW & BetaW finish during Qkv, hiding 96 F32 matvecs behind Qkv!
                _ctx.Check(_ctx.EventRecord(_evFork, _stream), "fork(gdn)");
                _ctx.Check(_ctx.StreamWaitEvent(_stream2, _evFork, 0), "wait(gdn)");
                LaunchTrellisMv(L.Qkv!, (!shareGdnQ8 && shareGdnRot) ? _dPrismRot : _dNorm, _dQkv, streamIdx: 0, skipRotate: !shareGdnQ8 && shareGdnRot, alreadyQ8: shareGdnQ8);
                LaunchF32Mv(L.AlphaW, _dNorm, _dAlpha, _dim, _nV, _stream2);
                LaunchF32Mv(L.BetaW, _dNorm, _dBeta, _dim, _nV, _stream2);
                _ctx.Check(_ctx.EventRecord(_evAlphaBeta, _stream2), "rec(ab)");
                LaunchTrellisMv(L.Gate!, (!shareGdnQ8 && shareGdnRot) ? _dPrismRot : _dNorm, _dZ, streamIdx: 1, skipRotate: !shareGdnQ8 && shareGdnRot, alreadyQ8: shareGdnQ8);
                if (L.QkvBias != IntPtr.Zero) LaunchAdd(_dQkv, L.QkvBias, _ch);

                // gdn_conv
                {
                    IntPtr qkv = _dQkv, cw = L.ConvW, cs = L.ConvState, co = _dConvOut;
                    int ch = _ch;
                    a[0] = (IntPtr)(&qkv); a[1] = (IntPtr)(&cw); a[2] = (IntPtr)(&cs); a[3] = (IntPtr)(&co); a[4] = (IntPtr)(&ch);
                    _ctx.Check(_ctx.LaunchKernel(_fnConv, (uint)((ch + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_conv");
                }
                // gdn_l2
                {
                    IntPtr co = _dConvOut;
                    int nK = _nK;
                    a[0] = (IntPtr)(&co); a[1] = (IntPtr)(&nK);
                    _ctx.Check(_ctx.LaunchKernel(_fnL2, (uint)nK, 1, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_l2");
                }
                // Ensure Alpha & Beta are ready before gdn_rec (already completed during Qkv!)
                _ctx.Check(_ctx.StreamWaitEvent(_stream, _evAlphaBeta, 0), "wait(ab)");
                // gdn_rec (llm.asm single-pass LDG.E.128/STG.E.128 V-major when available)
                {
                    IntPtr co = _dConvOut, al = _dAlpha, be = _dBeta, dt = L.DtBias, aw = L.AW, st = L.RecState, dy = _dY;
                    int nK = _nK, nV = _nV;
                    a[0] = (IntPtr)(&co); a[1] = (IntPtr)(&al); a[2] = (IntPtr)(&be); a[3] = (IntPtr)(&dt);
                    a[4] = (IntPtr)(&aw); a[5] = (IntPtr)(&st); a[6] = (IntPtr)(&dy); a[7] = (IntPtr)(&nK); a[8] = (IntPtr)(&nV);
                    if (_useGdnVMajor)
                        _ctx.Check(_ctx.LaunchKernel(_fnRecVMajor, (uint)(nV * 32), 1, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_rec_vmajor");
                    else
                        _ctx.Check(_ctx.LaunchKernel(_fnRec, (uint)nV, 1, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_rec");
                }

                LaunchRms(_dY, L.SsmNorm, _dY, StateDim, _nV);
                _ctx.Check(_ctx.EventRecord(_evJoin, _stream2), "join(gdn)");
                _ctx.Check(_ctx.StreamWaitEvent(_stream, _evJoin, 0), "waitjoin(gdn)");
                // Fused SwiGLU(_dZ, _dY) + Pre-RHT + GEMV + Post-RHT for SsmOut!
                LaunchTrellisSwigluMv(L.SsmOut!, _dZ, _dY, _dProj);
                // Fused Residual Add + FfnNorm!
                LaunchAddRms(_dX, _dProj, L.FfnNorm, _dNorm, _dim);
            }
            else
            {
                bool shareAttnRot = L.QW!.PrismHadamard && L.KW!.PrismHadamard && L.VW!.PrismHadamard;
                bool shareAttnQ8 = _dQ8Q != IntPtr.Zero && CanUseQ2Q8(L.QW!) && CanUseQ2Q8(L.KW!) && CanUseQ2Q8(L.VW!) &&
                                   L.QW!.PrismHadamard == L.KW!.PrismHadamard && L.QW!.PrismHadamard == L.VW!.PrismHadamard;
                if (shareAttnQ8)
                {
                    if (L.QW!.PrismHadamard)
                        LaunchPrismHadamardFwdQ8(_dNorm, IntPtr.Zero, _dQ8Q, _dQ8D, L.QW, 1, _stream);
                    else
                        LaunchQuantQ8Soa(_dNorm, _dQ8Q, _dQ8D, _dim, 1, _stream);
                }
                else if (shareAttnRot)
                {
                    LaunchPrismHadamardFwd(_dNorm, _dPrismRot, L.QW, 1, _stream);
                }
                // 3-way parallel QW (_stream) || KW (_stream2) || VW (_stream3) inside the CUDA Graph!
                _ctx.Check(_ctx.EventRecord(_evFork, _stream), "fork(attn)");
                _ctx.Check(_ctx.StreamWaitEvent(_stream2, _evFork, 0), "wait(attn2)");
                _ctx.Check(_ctx.StreamWaitEvent(_stream3, _evFork, 0), "wait(attn3)");
                LaunchTrellisMv(L.QW!, (!shareAttnQ8 && shareAttnRot) ? _dPrismRot : _dNorm, _dQFull, streamIdx: 0, skipRotate: !shareAttnQ8 && shareAttnRot, alreadyQ8: shareAttnQ8);
                LaunchTrellisMv(L.KW!, (!shareAttnQ8 && shareAttnRot) ? _dPrismRot : _dNorm, _dK, streamIdx: 1, skipRotate: !shareAttnQ8 && shareAttnRot, alreadyQ8: shareAttnQ8);
                LaunchTrellisMv(L.VW!, (!shareAttnQ8 && shareAttnRot) ? _dPrismRot : _dNorm, _dV, streamIdx: 2, skipRotate: !shareAttnQ8 && shareAttnRot, alreadyQ8: shareAttnQ8);
                _ctx.Check(_ctx.EventRecord(_evJoin, _stream2), "join(attn2)");
                _ctx.Check(_ctx.EventRecord(_evJoin3, _stream3), "join(attn3)");
                _ctx.Check(_ctx.StreamWaitEvent(_stream, _evJoin, 0), "waitjoin(attn2)");
                _ctx.Check(_ctx.StreamWaitEvent(_stream, _evJoin3, 0), "waitjoin(attn3)");
                if (L.QBias != IntPtr.Zero) LaunchAdd(_dQFull, L.QBias, 2 * _qDim);
                if (L.KBias != IntPtr.Zero) LaunchAdd(_dK, L.KBias, _kvDim);
                if (L.VBias != IntPtr.Zero) LaunchAdd(_dV, L.VBias, _kvDim);

                // attn_prep (reads pos from _dPos)
                if (_useQ8Kv)
                {
                    IntPtr qf = _dQFull, kr = _dK, vr = _dV, qn = L.QNorm, kn = L.KNorm, qo = _dQ, go = _dGate;
                    IntPtr kc = L.KCache, ks = L.KScale, vc = L.VCache, vs = L.VScale, dPos = _dPos;
                    int nQ = _nH, nKv = _nKv, maxS = _maxSeq, rDim = ropeDim;
                    float fEps = eps, fBase = freqBase;
                    a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
                    a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
                    a[8] = (IntPtr)(&ks); a[9] = (IntPtr)(&vc); a[10] = (IntPtr)(&vs); a[11] = (IntPtr)(&dPos);
                    a[12] = (IntPtr)(&nQ); a[13] = (IntPtr)(&nKv); a[14] = (IntPtr)(&maxS); a[15] = (IntPtr)(&rDim);
                    a[16] = (IntPtr)(&fEps); a[17] = (IntPtr)(&fBase);
                    _ctx.Check(_ctx.LaunchKernel(_fnPrepQ8, (uint)(_nH + 2 * _nKv), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep_q8");

                    IntPtr sc = _dScores, ao = _dAttnOut;
                    float scale = _attnScale;
                    a[0] = (IntPtr)(&qo); a[1] = (IntPtr)(&go); a[2] = (IntPtr)(&kc); a[3] = (IntPtr)(&ks);
                    a[4] = (IntPtr)(&vc); a[5] = (IntPtr)(&vs); a[6] = (IntPtr)(&sc); a[7] = (IntPtr)(&ao);
                    a[8] = (IntPtr)(&dPos); a[9] = (IntPtr)(&nQ); a[10] = (IntPtr)(&nKv); a[11] = (IntPtr)(&maxS);
                    a[12] = (IntPtr)(&scale);
                    _ctx.Check(_ctx.LaunchKernel(_fnDecQ8, (uint)_nH, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_decode_q8");
                }
                else
                {
                    {
                        IntPtr qf = _dQFull, kr = _dK, vr = _dV, qn = L.QNorm, kn = L.KNorm, qo = _dQ, go = _dGate, kc = L.KCache, vc = L.VCache, dPos = _dPos;
                        int nQ = _nH, nKv = _nKv, maxS = _maxSeq, rDim = ropeDim;
                        float fEps = eps, fBase = freqBase;
                        a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
                        a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
                        a[8] = (IntPtr)(&vc); a[9] = (IntPtr)(&dPos); a[10] = (IntPtr)(&nQ); a[11] = (IntPtr)(&nKv);
                        a[12] = (IntPtr)(&maxS); a[13] = (IntPtr)(&rDim); a[14] = (IntPtr)(&fEps); a[15] = (IntPtr)(&fBase);
                        _ctx.Check(_ctx.LaunchKernel(_fnPrep, (uint)(_nH + 2 * _nKv), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep");
                    }
                    {
                        IntPtr qo = _dQ, go = _dGate, kc = L.KCache, vc = L.VCache, sc = _dScores, ao = _dAttnOut, dPos = _dPos;
                        int nQ = _nH, nKv = _nKv, maxS = _maxSeq;
                        float scale = _attnScale;
                        a[0] = (IntPtr)(&qo); a[1] = (IntPtr)(&go); a[2] = (IntPtr)(&kc); a[3] = (IntPtr)(&vc);
                        a[4] = (IntPtr)(&sc); a[5] = (IntPtr)(&ao); a[6] = (IntPtr)(&dPos); a[7] = (IntPtr)(&nQ);
                        a[8] = (IntPtr)(&nKv); a[9] = (IntPtr)(&maxS); a[10] = (IntPtr)(&scale);
                        _ctx.Check(_ctx.LaunchKernel(_fnDec, (uint)_nH, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_decode");
                    }
                }

                LaunchTrellisMv(L.OW!, _dAttnOut, _dProj);
                if (L.OBias != IntPtr.Zero) LaunchAdd(_dProj, L.OBias, _dim);
                // Fused Residual Add + FfnNorm!
                LaunchAddRms(_dX, _dProj, L.FfnNorm, _dNorm, _dim);
            }

            bool shareFfnRot = L.GW!.PrismHadamard && L.UW!.PrismHadamard;
            bool shareFfnQ8 = _dQ8Q != IntPtr.Zero && CanUseQ2Q8(L.GW!) && CanUseQ2Q8(L.UW!) &&
                              L.GW!.PrismHadamard == L.UW!.PrismHadamard;
            if (shareFfnQ8)
            {
                if (L.GW!.PrismHadamard)
                    LaunchPrismHadamardFwdQ8(_dNorm, IntPtr.Zero, _dQ8Q, _dQ8D, L.GW, 1, _stream);
                else
                    LaunchQuantQ8Soa(_dNorm, _dQ8Q, _dQ8D, _dim, 1, _stream);
            }
            else if (shareFfnRot)
            {
                LaunchPrismHadamardFwd(_dNorm, _dPrismRot, L.GW, 1, _stream);
            }
            // Dense SwiGLU FFN: overlap GW (_stream) || UW (_stream2) inside the CUDA Graph
            _ctx.Check(_ctx.EventRecord(_evFork, _stream), "fork(ffn)");
            _ctx.Check(_ctx.StreamWaitEvent(_stream2, _evFork, 0), "wait(ffn)");
            LaunchTrellisMv(L.GW!, (!shareFfnQ8 && shareFfnRot) ? _dPrismRot : _dNorm, _dGateOut, streamIdx: 0, skipRotate: !shareFfnQ8 && shareFfnRot, alreadyQ8: shareFfnQ8);
            LaunchTrellisMv(L.UW!, (!shareFfnQ8 && shareFfnRot) ? _dPrismRot : _dNorm, _dUpOut, streamIdx: 1, skipRotate: !shareFfnQ8 && shareFfnRot, alreadyQ8: shareFfnQ8);
            _ctx.Check(_ctx.EventRecord(_evJoin, _stream2), "join(ffn)");
            _ctx.Check(_ctx.StreamWaitEvent(_stream, _evJoin, 0), "waitjoin(ffn)");
            if (L.UBias != IntPtr.Zero) LaunchAdd(_dUpOut, L.UBias, _ffn);
            // Fused SwiGLU(_dGateOut, _dUpOut) + Pre-RHT + GEMV + Post-RHT for DW!
            LaunchTrellisSwigluMv(L.DW!, _dGateOut, _dUpOut, _dProj);

            // Fused Residual Add + next layer AttnNorm (or final OutNorm)!
            if (l + 1 < _layers.Length)
                LaunchAddRms(_dX, _dProj, _layers[l + 1].AttnNorm, _dNorm, _dim);
            else if (wantLogits)
                LaunchAddRms(_dX, _dProj, _dOutNorm, _dNorm, _dim);
            else
                LaunchAdd(_dX, _dProj, _dim);
        }

        if (wantLogits)
        {
            if (_layers.Length == 0)
                LaunchRms(_dX, _dOutNorm, _dNorm, _dim, 1);
            LaunchTrellisMv(_outMat, _dNorm, _dLogits);
        }
    }

    private IntPtr EnsureGraph(bool wantLogits)
    {
        if (_graphDisabled) return IntPtr.Zero;
        ref IntPtr exec = ref (wantLogits ? ref _graphExecLogits : ref _graphExecNoLogits);
        if (exec != IntPtr.Zero) return exec;

        try
        {
            _ctx.Check(_ctx.StreamSynchronize(_stream), "pre-capture sync");
            _ctx.Check(_ctx.StreamSynchronize(_stream2), "pre-capture sync2");
            _ctx.Check(_ctx.StreamSynchronize(_stream3), "pre-capture sync3");
            _ctx.Check(_ctx.StreamBeginCapture(_stream, 0), "cuStreamBeginCapture");
            EnqueueForwardPass(wantLogits);
            _ctx.Check(_ctx.StreamEndCapture(_stream, out IntPtr graph), "cuStreamEndCapture");
            try
            {
                _ctx.Check(_ctx.GraphInstantiateWithFlags(out exec, graph, 0), "cuGraphInstantiate");
            }
            finally
            {
                _ctx.GraphDestroy(graph);
            }
            return exec;
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[CUDA GPU] CUDA Graph capture unavailable ({ex.Message}); using direct stream launch.");
            _graphDisabled = true;
            return IntPtr.Zero;
        }
    }

    public void ForwardDeviceOnly(int token, int pos, bool computeLogits = true)
        => ForwardCore(token, pos, Span<float>.Empty, computeLogits, downloadLogits: false);

    public void Forward(int token, int pos, Span<float> logits, bool computeLogits = true)
    {
        bool wantLogits = computeLogits && logits.Length >= _vocab;
        ForwardCore(token, pos, logits, wantLogits, downloadLogits: wantLogits);
    }

    private void ForwardCore(int token, int pos, Span<float> logits, bool computeLogits, bool downloadLogits)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)pos >= (uint)_maxSeq) throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position exceeds MaxSeqLen ({_maxSeq}).");
        if ((uint)token >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(token), token, "Token id outside vocabulary.");

        _ctx.MakeCurrent();

        // 1. Decode 1 embedding row on CPU (<0.05 ms) and async-upload 20 KB + 4-byte pos
        if (_hEmbPinned != IntPtr.Zero)
        {
            ExtractAndRotateEmbedding(_w.EmbdType, _w.EmbdWeight, token, new Span<float>((float*)_hEmbPinned, _dim), checkInverse: true);
            _ctx.Check(_ctx.MemcpyHtoDAsync(_dX, _hEmbPinned, (nuint)((long)_dim * 4), _stream), "HtoD(emb)");
        }
        else
        {
            ExtractAndRotateEmbedding(_w.EmbdType, _w.EmbdWeight, token, _hostEmb.AsSpan(0, _dim), checkInverse: true);
            fixed (float* pEmb = _hostEmb)
                _ctx.Check(_ctx.MemcpyHtoDAsync(_dX, (IntPtr)pEmb, (nuint)((long)_dim * 4), _stream), "HtoD(emb)");
        }
        if (_hPosPinned != IntPtr.Zero)
        {
            *(int*)_hPosPinned = pos;
            _ctx.Check(_ctx.MemcpyHtoDAsync(_dPos, _hPosPinned, 4, _stream), "HtoD(pos)");
        }
        else
        {
            int posLocal = pos;
            _ctx.Check(_ctx.MemcpyHtoDAsync(_dPos, (IntPtr)(&posLocal), 4, _stream), "HtoD(pos)");
        }

        // 2. Execute all layers (+ LM head) in ONE single CUDA Graph launch (zero WDDM launch overhead!)
        IntPtr graphExec = EnsureGraph(computeLogits);
        if (graphExec != IntPtr.Zero)
        {
            _ctx.Check(_ctx.GraphLaunch(graphExec, _stream), "cuGraphLaunch");
        }
        else
        {
            EnqueueForwardPass(computeLogits);
        }

        // 3. Record device hidden state (if enabled) & synchronize
        RecordCudaHiddenHistorySingle(pos);
        _ctx.Check(_ctx.StreamSynchronize(_stream), "cuStreamSynchronize");
        _lastHiddenDirty = true;
        if (_historyEnabled && _hiddenHistory != null && _historyValid != null && (uint)pos < (uint)_maxSeq)
        {
            fixed (float* pHid = _lastHidden)
                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)pHid, _dX, (nuint)((long)_dim * 4)), "DtoH(last_hid)");
            _lastHiddenDirty = false;
            _lastHidden.AsSpan().CopyTo(_hiddenHistory.AsSpan(pos * _dim, _dim));
            _historyValid[pos] = true;
        }
        if (downloadLogits && computeLogits && logits.Length >= _vocab)
        {
            fixed (float* pLog = logits)
                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)pLog, _dLogits, (nuint)((long)_vocab * 4)), "DtoH(logits)");
        }
    }

    public int SampleDeviceToken(SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _deviceSampler ??= new CudaDeviceSampler(_ctx, _module, _stream);
        return _deviceSampler.SampleToken(_dLogits, _vocab, options, recentTokens, fallbackSampler);
    }

    public void CopyDeviceLogitsToHost(Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length < _vocab)
            throw new ArgumentException($"Destination length {destination.Length} < VocabSize ({_vocab}).", nameof(destination));
        _ctx.MakeCurrent();
        _ctx.Check(_ctx.StreamSynchronize(_stream), "sync(copy_logits)");
        fixed (float* p = destination)
            _ctx.Check(_ctx.MemcpyDtoH((IntPtr)p, _dLogits, (nuint)((long)_vocab * 4)), "DtoH(copy_logits)");
    }

    private void EnsureBatchBuffers()
    {
        if (_batchAlloc) return;
        _batchAlloc = true;
        _ctx.MakeCurrent();
        int trlSz = Math.Max(_maxLayerK, _maxLayerN);
        long q8PerTokBytes = _hasQ2 && _fnGemvGgmlQ2_0Q8 != IntPtr.Zero ? (_maxLayerK + (_maxLayerK >> 5) * 4L) : 0L;
        long q81PerTokBytes = _useMmaQ8 && _fnGemmQ4KMmaQ8 != IntPtr.Zero ? (_maxLayerK + ((_maxLayerK + 31) >> 5) * 8L) : 0L;
        long perTokBytes = (long)(_dim * 3 + _ch * 2 + _inner * 2 + _nV * 2 + 2 * _qDim + _kvDim * 2 + _qDim * 3 + _ffn * 2 + trlSz * 3) * 4L + q8PerTokBytes + q81PerTokBytes;
        var (freeBytes, _) = _ctx.GetMemoryInfo();
        _batchMax = freeBytes >= (ulong)(BatchMaxHigh * perTokBytes) + 256UL * 1024 * 1024
            ? BatchMaxHigh
            : (freeBytes >= (ulong)(BatchMaxMed * perTokBytes) + 140UL * 1024 * 1024 ? BatchMaxMed : BatchMaxLow);
        GlacierDiagnostics.LogInformation($"[CUDA Batch] Allocated prefill batch buffers: BatchMax={_batchMax} (free={freeBytes / (1024.0 * 1024.0):F1} MiB).");

        _bX = Alloc((long)_batchMax * _dim * 4);
        _bNorm = Alloc((long)_batchMax * _dim * 4);
        _bProj = Alloc((long)_batchMax * _dim * 4);
        _bQkv = Alloc((long)_batchMax * _ch * 4);
        _bZ = Alloc((long)_batchMax * _inner * 4);
        _bAlpha = Alloc((long)_batchMax * _nV * 4);
        _bBeta = Alloc((long)_batchMax * _nV * 4);
        _bConvOut = Alloc((long)_batchMax * _ch * 4);
        _bY = Alloc((long)_batchMax * _inner * 4);
        _bQFull = Alloc((long)_batchMax * 2 * _qDim * 4);
        _bK = Alloc((long)_batchMax * _kvDim * 4);
        _bV = Alloc((long)_batchMax * _kvDim * 4);
        _bQ = Alloc((long)_batchMax * _qDim * 4);
        _bGate = Alloc((long)_batchMax * _qDim * 4);
        _bAttnOut = Alloc((long)_batchMax * _qDim * 4);
        _bGateOut = Alloc((long)_batchMax * _ffn * 4);
        _bUpOut = Alloc((long)_batchMax * _ffn * 4);
        _bAct = Alloc((long)_batchMax * Math.Max(_ffn, _inner) * 4);
        if (_trl != null)
        {
            _bTrlXRot = Alloc((long)_batchMax * trlSz * 4);
            _bTrlYRot = Alloc((long)_batchMax * trlSz * 4);
            _bTrlYScaled = Alloc((long)_batchMax * trlSz * 4);
            if (_trl.SupportsTensorCoreMma)
                _bWs = _trl.CreateWorkspace(_maxLayerK, _maxLayerN, _batchMax, dual: true);
        }
        if (_w.PrismHadamard != null)
            _bPrismRot = Alloc((long)_batchMax * _maxLayerK * 4);
        if (q8PerTokBytes > 0)
        {
            _bQ8Q = Alloc((long)_batchMax * _maxLayerK);
            _bQ8D = Alloc((long)_batchMax * (_maxLayerK >> 5) * 4);
        }
        if (q81PerTokBytes > 0)
        {
            _bQ81Q = Alloc((long)_batchMax * _maxLayerK);
            _bQ81DS = Alloc((long)_batchMax * ((_maxLayerK + 31) >> 5) * 8L);
        }
        _hostEmbBatch = GC.AllocateArray<float>((int)((long)_batchMax * _dim), pinned: true);
    }

    private void EnsureVerifyBuffers()
    {
        if (_verifyAlloc) return;
        _verifyAlloc = true;
        _ctx.MakeCurrent();
        EnsureBatchBuffers();

        _bVerifyLogits = Alloc((long)MaxVerifySlots * _vocab * 4);
        if (_outMat.Banded != null)
        {
            _bVerifyBandRaw = Alloc((long)MaxVerifySlots * _outMat.Banded.TotalN * 4);
        }
        if (_trl != null)
        {
            _bLmXRot = Alloc((long)MaxVerifySlots * _maxOutK * 4);
            _bLmYRot = Alloc((long)MaxVerifySlots * _maxOutN * 4);
            _bLmYScaled = Alloc((long)MaxVerifySlots * _maxOutN * 4);
            _bLmBandOut = Alloc((long)MaxVerifySlots * _maxOutN * 4);
            if (_trl.SupportsTensorCoreMma)
            {
                _bLmWs = _trl.CreateWorkspace(_maxOutK, _maxOutN, MaxVerifySlots);
            }
        }
        if (_w.PrismHadamard != null)
            _bLmPrismRot = Alloc((long)MaxVerifySlots * _dim * 4);
        _hostVerifyLogits = new float[(long)MaxVerifySlots * _vocab];

        long snapBytes = StateSnapshotBytes;
        if (snapBytes > 0)
        {
            _layerStateOffsets = new long[_layers.Length];
            long off = 0;
            for (int l = 0; l < _layers.Length; l++)
            {
                if (!_layers[l].IsGdn) continue;
                _layerStateOffsets[l] = off;
                off += (long)_layers[l].ConvStateBytes + (long)_layers[l].RecStateBytes;
            }

            (int Slots, ulong HeadroomBytes)[] candidates =
            [
                (MaxVerifySlots, 256UL * 1024 * 1024),
                (5, 96UL * 1024 * 1024),
                (4, 64UL * 1024 * 1024),
            ];
            int chosenSlots = 0;
            ulong chosenBytes = 0;
            var (freeBytes, _) = _ctx.GetMemoryInfo();
            foreach (var (cand, headroom) in candidates)
            {
                if (cand > MaxVerifySlots) continue;
                ulong candBytes = (ulong)cand * (ulong)snapBytes;
                if (freeBytes >= candBytes + headroom)
                {
                    chosenSlots = cand;
                    chosenBytes = candBytes;
                    break;
                }
            }

            if (chosenSlots > 0)
            {
                _verifySnapshotsInVram = true;
                _verifyDeviceSlotCount = chosenSlots;
                _verifyConvDeviceSlots = new IntPtr[chosenSlots][];
                _verifyRecDeviceSlots = new IntPtr[chosenSlots][];
                for (int s = 0; s < chosenSlots; s++)
                {
                    _verifyConvDeviceSlots[s] = new IntPtr[_layers.Length];
                    _verifyRecDeviceSlots[s] = new IntPtr[_layers.Length];
                    for (int l = 0; l < _layers.Length; l++)
                    {
                        if (!_layers[l].IsGdn) continue;
                        _verifyConvDeviceSlots[s][l] = Alloc((long)_layers[l].ConvStateBytes);
                        _verifyRecDeviceSlots[s][l] = Alloc((long)_layers[l].RecStateBytes);
                    }
                }
                GlacierDiagnostics.LogInformation($"[CUDA SpecVerify] Allocated {chosenSlots} device VRAM snapshot slots ({chosenBytes / (1024.0 * 1024.0):F1} MiB; free={freeBytes / (1024.0 * 1024.0):F1} MiB).");
            }
            else
            {
                ulong neededBytes = (ulong)MaxVerifySlots * (ulong)snapBytes;
                _verifySnapshotsInVram = false;
                _verifyDeviceSlotCount = 0;
                _verifyPinnedSlots = new IntPtr[MaxVerifySlots];
                for (int s = 0; s < MaxVerifySlots; s++)
                {
                    _ctx.Check(_ctx.MemHostAlloc(out _verifyPinnedSlots[s], (nuint)snapBytes, 0), "cuMemHostAlloc(verify_snap)");
                }
                GlacierDiagnostics.LogInformation($"[CUDA SpecVerify] Free VRAM {freeBytes / (1024.0 * 1024.0):F1} MiB < needed {((ulong)4 * (ulong)snapBytes) / (1024.0 * 1024.0):F1} MiB + 64 MiB headroom; using {MaxVerifySlots} page-locked host DMA slots (8-slot target={neededBytes / (1024.0 * 1024.0):F1} MiB).");
            }
        }
    }

    public void ForwardBatchDeviceOnly(ReadOnlySpan<int> tokens, int startPos, bool computeLogits = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        if (startPos < 0 || startPos + tokens.Length > _maxSeq)
            throw new ArgumentOutOfRangeException(nameof(startPos), $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeq}).");

        if (tokens.Length == 1)
        {
            ForwardDeviceOnly(tokens[0], startPos, computeLogits);
            return;
        }

        ExecuteBatchCore(tokens, startPos, Span<float>.Empty, vocabStride: _vocab, computeLastLogitOnly: computeLogits, computeAllTokenLogits: false, captureDeviceSnapshots: false, perStepSnapshots: null, downloadLogits: false);
    }

    public void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty) return;
        if (startPos < 0 || startPos + tokens.Length > _maxSeq)
            throw new ArgumentOutOfRangeException(nameof(startPos), $"Sequence range [{startPos}, {startPos + tokens.Length}) exceeds MaxSeqLen ({_maxSeq}).");

        if (tokens.Length == 1)
        {
            Forward(tokens[0], startPos, logits, computeLogits);
            return;
        }

        bool wantLogits = computeLogits && logits.Length >= _vocab;
        ExecuteBatchCore(tokens, startPos, logits, vocabStride: _vocab, computeLastLogitOnly: wantLogits, computeAllTokenLogits: false, captureDeviceSnapshots: false, perStepSnapshots: null, downloadLogits: wantLogits);
    }

    private bool CanUseVerifyGraph(int b) =>
        b >= 2 && b <= _verifyDeviceSlotCount && StateSnapshotBytes > 0 && _verifySnapshotsInVram &&
        _fnConvBSnap != IntPtr.Zero && _fnRecBSnap != IntPtr.Zero &&
        (_useQ8Kv
            ? (_fnPrepBQ8Dpos != IntPtr.Zero && _fnDecBQ8Dpos != IntPtr.Zero)
            : (_fnPrepBDpos != IntPtr.Zero && _fnDecBDpos != IntPtr.Zero));

    private IntPtr EnsureVerifyGraph(int b)
    {
        if (_graphDisabled) return IntPtr.Zero;
        bool hasMtp = _mtpState != null;
        if (_verifyGraphExec != IntPtr.Zero)
        {
            if (_verifyGraphBatchLen == b && _verifyGraphHasMtp == hasMtp) return _verifyGraphExec;
            _ctx.GraphExecDestroy(_verifyGraphExec);
            _verifyGraphExec = IntPtr.Zero;
            _verifyGraphBatchLen = 0;
        }

        try
        {
            if (SupportsDeviceSampling)
                _deviceSampler ??= new CudaDeviceSampler(_ctx, _module, _stream);
            _ctx.Check(_ctx.StreamSynchronize(_stream), "pre-vcapture sync");
            _ctx.Check(_ctx.StreamSynchronize(_stream2), "pre-vcapture sync2");
            _ctx.Check(_ctx.StreamSynchronize(_stream3), "pre-vcapture sync3");
            _ctx.Check(_ctx.StreamBeginCapture(_stream, 0), "cuStreamBeginCapture(verify)");
            try
            {
                EnqueueVerifyPass(b, fuseArgmax: true);
            }
            finally
            {
                _ctx.StreamEndCapture(_stream, out IntPtr capturedGraph);
                if (capturedGraph != IntPtr.Zero)
                {
                    try
                    {
                        _ctx.Check(_ctx.GraphInstantiateWithFlags(out _verifyGraphExec, capturedGraph, 0), "cuGraphInstantiate(verify)");
                        _verifyGraphBatchLen = b;
                        _verifyGraphHasMtp = hasMtp;
                    }
                    finally
                    {
                        _ctx.GraphDestroy(capturedGraph);
                    }
                }
            }
            if (_verifyGraphExec != IntPtr.Zero)
                return _verifyGraphExec;
            throw new InvalidOperationException("CUDA/HIP verify stream capture returned a null graph.");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[CUDA GPU] Verify CUDA Graph capture unavailable ({ex.Message}); using direct stream launch.");
            _graphDisabled = true;
            return IntPtr.Zero;
        }
    }

    private void EnqueueVerifyPass(int b, bool fuseArgmax = false)
    {
        if (_layers.Length > 0)
            LaunchRms(_bX, _layers[0].AttnNorm, _bNorm, _dim, b);
        EnqueueBatchLayers(b, chunkPos: 0, useDeviceStartPos: true, captureAnySnap: true, perStepSnapshots: null);
        if (_mtpState != null && _fnCopyRowsDpos != IntPtr.Zero)
        {
            IntPtr* ca = stackalloc IntPtr[5];
            IntPtr src = _bX, hist = _mtpState.HiddenHistory, dPosPtr = _dPos;
            int dimLocal = _dim, rowsLocal = b;
            ca[0] = (IntPtr)(&src); ca[1] = (IntPtr)(&hist); ca[2] = (IntPtr)(&dPosPtr);
            ca[3] = (IntPtr)(&dimLocal); ca[4] = (IntPtr)(&rowsLocal);
            _ctx.Check(_ctx.LaunchKernel(_fnCopyRowsDpos, (uint)((_dim + 255) / 256), (uint)b, 1, 256, 1, 1, 0, _stream, (IntPtr)ca, IntPtr.Zero), "q35_copy_rows_dpos");
        }
        LaunchRms(_bX, _dOutNorm, _bNorm, _dim, b);
        LaunchTrellisLmHeadBatch(_bNorm, _bVerifyLogits, b);
        if (fuseArgmax && SupportsDeviceSampling)
        {
            _deviceSampler ??= new CudaDeviceSampler(_ctx, _module, _stream);
            _deviceSampler.EnqueueArgMaxBatch(_bVerifyLogits, b, _vocab);
        }
    }

    private void EnqueueBatchLayers(int b, int chunkPos, bool useDeviceStartPos, bool captureAnySnap, byte[][]? perStepSnapshots)
    {
        int ropeDim = _w.RopeDimensionCount;
        float eps = _w.RmsNormEps;
        float freqBase = _w.RopeFreqBase;
        IntPtr* a = stackalloc IntPtr[19];

        bool canFusedSnap = captureAnySnap && _verifySnapshotsInVram && b > 1 && b <= _verifyDeviceSlotCount &&
                            _fnConvBSnap != IntPtr.Zero && _fnRecBSnap != IntPtr.Zero &&
                            (perStepSnapshots == null || perStepSnapshots.Length <= 7 || perStepSnapshots[7] == null);

        for (int l = 0; l < _layers.Length; l++)
        {
            var L = _layers[l];

            if (L.IsGdn)
            {
                _ctx.Check(_ctx.EventRecord(_evFork, _stream), "fork(gdn_b)");
                _ctx.Check(_ctx.StreamWaitEvent(_stream2, _evFork, 0), "wait(gdn_b)");
                LaunchF32MatMat(L.AlphaW, _bNorm, _bAlpha, _dim, _nV, b, _stream2);
                LaunchF32MatMat(L.BetaW, _bNorm, _bBeta, _dim, _nV, b, _stream2);
                _ctx.Check(_ctx.EventRecord(_evAlphaBeta, _stream2), "rec(ab_b)");
                LaunchTrellisBatchDual(L.Qkv!, L.Gate!, _bNorm, _bQkv, _bZ, b);
                if (L.QkvBias != IntPtr.Zero) LaunchBiasBatch(_bQkv, L.QkvBias, _ch, b);

                if (canFusedSnap)
                {
                    IntPtr cs0 = (_verifyDeviceSlotCount > 0 && (perStepSnapshots != null ? (0 < perStepSnapshots.Length && perStepSnapshots[0] != null) : 0 < b - 1)) ? _verifyConvDeviceSlots![0][l] : IntPtr.Zero;
                    IntPtr cs1 = (_verifyDeviceSlotCount > 1 && (perStepSnapshots != null ? (1 < perStepSnapshots.Length && perStepSnapshots[1] != null) : 1 < b - 1)) ? _verifyConvDeviceSlots![1][l] : IntPtr.Zero;
                    IntPtr cs2 = (_verifyDeviceSlotCount > 2 && (perStepSnapshots != null ? (2 < perStepSnapshots.Length && perStepSnapshots[2] != null) : 2 < b - 1)) ? _verifyConvDeviceSlots![2][l] : IntPtr.Zero;
                    IntPtr cs3 = (_verifyDeviceSlotCount > 3 && (perStepSnapshots != null ? (3 < perStepSnapshots.Length && perStepSnapshots[3] != null) : 3 < b - 1)) ? _verifyConvDeviceSlots![3][l] : IntPtr.Zero;
                    IntPtr cs4 = (_verifyDeviceSlotCount > 4 && (perStepSnapshots != null ? (4 < perStepSnapshots.Length && perStepSnapshots[4] != null) : 4 < b - 1)) ? _verifyConvDeviceSlots![4][l] : IntPtr.Zero;
                    IntPtr cs5 = (_verifyDeviceSlotCount > 5 && (perStepSnapshots != null ? (5 < perStepSnapshots.Length && perStepSnapshots[5] != null) : 5 < b - 1)) ? _verifyConvDeviceSlots![5][l] : IntPtr.Zero;
                    IntPtr cs6 = (_verifyDeviceSlotCount > 6 && (perStepSnapshots != null ? (6 < perStepSnapshots.Length && perStepSnapshots[6] != null) : 6 < b - 1)) ? _verifyConvDeviceSlots![6][l] : IntPtr.Zero;
                    {
                        IntPtr qkv = _bQkv, cw = L.ConvW, cs = L.ConvState, co = _bConvOut;
                        int ch = _ch, rows = b;
                        a[0] = (IntPtr)(&qkv); a[1] = (IntPtr)(&cw); a[2] = (IntPtr)(&cs);
                        a[3] = (IntPtr)(&co); a[4] = (IntPtr)(&ch); a[5] = (IntPtr)(&rows);
                        a[6] = (IntPtr)(&cs0); a[7] = (IntPtr)(&cs1); a[8] = (IntPtr)(&cs2);
                        a[9] = (IntPtr)(&cs3); a[10] = (IntPtr)(&cs4); a[11] = (IntPtr)(&cs5); a[12] = (IntPtr)(&cs6);
                        _ctx.Check(_ctx.LaunchKernel(_fnConvBSnap, (uint)((ch + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_conv_batch_snap");
                    }
                    {
                        IntPtr co = _bConvOut;
                        int nK = _nK, stride = _ch, rows = b;
                        a[0] = (IntPtr)(&co); a[1] = (IntPtr)(&nK); a[2] = (IntPtr)(&stride); a[3] = (IntPtr)(&rows);
                        _ctx.Check(_ctx.LaunchKernel(_fnL2B, (uint)nK, (uint)b, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_l2_batch");
                    }
                    _ctx.Check(_ctx.StreamWaitEvent(_stream, _evAlphaBeta, 0), "wait(ab_b)");
                    {
                        IntPtr rs0 = cs0 != IntPtr.Zero ? _verifyRecDeviceSlots![0][l] : IntPtr.Zero;
                        IntPtr rs1 = cs1 != IntPtr.Zero ? _verifyRecDeviceSlots![1][l] : IntPtr.Zero;
                        IntPtr rs2 = cs2 != IntPtr.Zero ? _verifyRecDeviceSlots![2][l] : IntPtr.Zero;
                        IntPtr rs3 = cs3 != IntPtr.Zero ? _verifyRecDeviceSlots![3][l] : IntPtr.Zero;
                        IntPtr rs4 = cs4 != IntPtr.Zero ? _verifyRecDeviceSlots![4][l] : IntPtr.Zero;
                        IntPtr rs5 = cs5 != IntPtr.Zero ? _verifyRecDeviceSlots![5][l] : IntPtr.Zero;
                        IntPtr rs6 = cs6 != IntPtr.Zero ? _verifyRecDeviceSlots![6][l] : IntPtr.Zero;
                        IntPtr co = _bConvOut, al = _bAlpha, be = _bBeta, dt = L.DtBias, aw = L.AW, st = L.RecState, dy = _bY;
                        int nK = _nK, nV = _nV, qStride = _ch, yStride = _inner, rows = b;
                        a[0] = (IntPtr)(&co); a[1] = (IntPtr)(&al); a[2] = (IntPtr)(&be); a[3] = (IntPtr)(&dt);
                        a[4] = (IntPtr)(&aw); a[5] = (IntPtr)(&st); a[6] = (IntPtr)(&dy); a[7] = (IntPtr)(&nK);
                        a[8] = (IntPtr)(&nV); a[9] = (IntPtr)(&qStride); a[10] = (IntPtr)(&yStride); a[11] = (IntPtr)(&rows);
                        a[12] = (IntPtr)(&rs0); a[13] = (IntPtr)(&rs1); a[14] = (IntPtr)(&rs2);
                        a[15] = (IntPtr)(&rs3); a[16] = (IntPtr)(&rs4); a[17] = (IntPtr)(&rs5); a[18] = (IntPtr)(&rs6);
                        if (_useGdnVMajor)
                            _ctx.Check(_ctx.LaunchKernel(_fnRecBSnapVMajor, (uint)nV, 32, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_rec_batch_snap_vmajor");
                        else
                            _ctx.Check(_ctx.LaunchKernel(_fnRecBSnap, (uint)nV, 4, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_rec_batch_snap");
                    }
                }
                else if (captureAnySnap && b > 1)
                {
                    bool copiedAsyncOnS2 = false;
                    for (int t = 0; t < b; t++)
                    {
                        if (copiedAsyncOnS2)
                        {
                            _ctx.Check(_ctx.StreamWaitEvent(_stream, _evJoin, 0), "wait(snap_s2)");
                            copiedAsyncOnS2 = false;
                        }

                        IntPtr qkvT = _bQkv + (nint)((long)t * _ch * 4);
                        IntPtr convOutT = _bConvOut + (nint)((long)t * _ch * 4);
                        IntPtr alphaT = _bAlpha + (nint)((long)t * _nV * 4);
                        IntPtr betaT = _bBeta + (nint)((long)t * _nV * 4);
                        IntPtr yT = _bY + (nint)((long)t * _inner * 4);

                        {
                            IntPtr cw = L.ConvW, cs = L.ConvState;
                            int ch = _ch;
                            a[0] = (IntPtr)(&qkvT); a[1] = (IntPtr)(&cw); a[2] = (IntPtr)(&cs); a[3] = (IntPtr)(&convOutT); a[4] = (IntPtr)(&ch);
                            _ctx.Check(_ctx.LaunchKernel(_fnConv, (uint)((ch + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_conv_step");
                        }
                        {
                            int nK = _nK;
                            a[0] = (IntPtr)(&convOutT); a[1] = (IntPtr)(&nK);
                            _ctx.Check(_ctx.LaunchKernel(_fnL2, (uint)nK, 1, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_l2_step");
                        }
                        if (t == 0)
                        {
                            _ctx.Check(_ctx.StreamWaitEvent(_stream, _evAlphaBeta, 0), "wait(ab_b)");
                        }
                        {
                            IntPtr dt = L.DtBias, aw = L.AW, st = L.RecState;
                            int nK = _nK, nV = _nV;
                            a[0] = (IntPtr)(&convOutT); a[1] = (IntPtr)(&alphaT); a[2] = (IntPtr)(&betaT); a[3] = (IntPtr)(&dt);
                            a[4] = (IntPtr)(&aw); a[5] = (IntPtr)(&st); a[6] = (IntPtr)(&yT); a[7] = (IntPtr)(&nK); a[8] = (IntPtr)(&nV);
                            if (_useGdnVMajor)
                                _ctx.Check(_ctx.LaunchKernel(_fnRecVMajor, (uint)(nV * 32), 1, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_rec_step_vmajor");
                            else
                                _ctx.Check(_ctx.LaunchKernel(_fnRec, (uint)nV, 1, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_rec_step");
                        }

                        bool needSnapT = perStepSnapshots != null ? (t < perStepSnapshots.Length && perStepSnapshots[t] != null) : (t < b - 1);
                        if (needSnapT)
                        {
                            if (_verifySnapshotsInVram)
                            {
                                _ctx.Check(_ctx.MemcpyDtoDAsync(_verifyConvDeviceSlots![t][l], L.ConvState, L.ConvStateBytes, _stream), "DtoD(snap_conv)");
                                _ctx.Check(_ctx.MemcpyDtoDAsync(_verifyRecDeviceSlots![t][l], L.RecState, L.RecStateBytes, _stream), "DtoD(snap_rec)");
                            }
                            else
                            {
                                _ctx.Check(_ctx.EventRecord(_evFork, _stream), "fork(snap)");
                                _ctx.Check(_ctx.StreamWaitEvent(_stream2, _evFork, 0), "wait(snap)");
                                _ctx.Check(_ctx.MemcpyDtoHAsync(_verifyPinnedSlots![t] + (nint)_layerStateOffsets![l], L.ConvState, L.ConvStateBytes, _stream2), "DtoHAsync(snap_conv)");
                                _ctx.Check(_ctx.MemcpyDtoHAsync(_verifyPinnedSlots![t] + (nint)(_layerStateOffsets![l] + (long)L.ConvStateBytes), L.RecState, L.RecStateBytes, _stream2), "DtoHAsync(snap_rec)");
                                _ctx.Check(_ctx.EventRecord(_evJoin, _stream2), "join(snap)");
                                copiedAsyncOnS2 = true;
                            }
                        }
                    }
                    if (copiedAsyncOnS2)
                    {
                        _ctx.Check(_ctx.StreamWaitEvent(_stream, _evJoin, 0), "wait(snap_s2_end)");
                    }
                }
                else
                {
                    {
                        IntPtr qkv = _bQkv, cw = L.ConvW, cs = L.ConvState, co = _bConvOut;
                        int ch = _ch, rows = b;
                        a[0] = (IntPtr)(&qkv); a[1] = (IntPtr)(&cw); a[2] = (IntPtr)(&cs);
                        a[3] = (IntPtr)(&co); a[4] = (IntPtr)(&ch); a[5] = (IntPtr)(&rows);
                        _ctx.Check(_ctx.LaunchKernel(_fnConvB, (uint)((ch + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_conv_batch");
                    }
                    {
                        IntPtr co = _bConvOut;
                        int nK = _nK, stride = _ch, rows = b;
                        a[0] = (IntPtr)(&co); a[1] = (IntPtr)(&nK); a[2] = (IntPtr)(&stride); a[3] = (IntPtr)(&rows);
                        _ctx.Check(_ctx.LaunchKernel(_fnL2B, (uint)nK, (uint)b, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_l2_batch");
                    }
                    _ctx.Check(_ctx.StreamWaitEvent(_stream, _evAlphaBeta, 0), "wait(ab_b)");
                    {
                        IntPtr co = _bConvOut, al = _bAlpha, be = _bBeta, dt = L.DtBias, aw = L.AW, st = L.RecState, dy = _bY;
                        int nK = _nK, nV = _nV, qStride = _ch, yStride = _inner, rows = b;
                        a[0] = (IntPtr)(&co); a[1] = (IntPtr)(&al); a[2] = (IntPtr)(&be); a[3] = (IntPtr)(&dt);
                        a[4] = (IntPtr)(&aw); a[5] = (IntPtr)(&st); a[6] = (IntPtr)(&dy); a[7] = (IntPtr)(&nK);
                        a[8] = (IntPtr)(&nV); a[9] = (IntPtr)(&qStride); a[10] = (IntPtr)(&yStride); a[11] = (IntPtr)(&rows);
                        if (_useGdnVMajor)
                            _ctx.Check(_ctx.LaunchKernel(_fnRecBVMajor, (uint)nV, 32, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_rec_batch_vmajor");
                        else
                            _ctx.Check(_ctx.LaunchKernel(_fnRecB, (uint)nV, 4, 1, 128, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_gdn_rec_batch");
                    }
                }

                LaunchRms(_bY, L.SsmNorm, _bY, StateDim, b * _nV);
                LaunchTrellisSwigluBatch(L.SsmOut!, _bZ, _bY, _bProj, b);
                LaunchAddRms(_bX, _bProj, L.FfnNorm, _bNorm, _dim, b);
            }
            else
            {
                if (_bQ8Q != IntPtr.Zero && CanUseQ2Q8(L.QW!) && CanUseQ2Q8(L.KW!) && CanUseQ2Q8(L.VW!) &&
                    L.QW!.PrismHadamard == L.KW!.PrismHadamard && L.QW!.PrismHadamard == L.VW!.PrismHadamard &&
                    ((b >= 16 && _fnGemmGgmlQ2_0MmaQ8 != IntPtr.Zero) || _fnGemmGgmlQ2_0Q8B != IntPtr.Zero))
                {
                    if (L.QW!.PrismHadamard)
                        LaunchPrismHadamardFwdQ8(_bNorm, IntPtr.Zero, _bQ8Q, _bQ8D, L.QW, b, _stream);
                    else
                        LaunchQuantQ8Soa(_bNorm, _bQ8Q, _bQ8D, _dim, b, _stream);
                    LaunchRawQ2Q8Batch(L.QW!, _bQ8Q, _bQ8D, _bQFull, b);
                    LaunchRawQ2Q8Batch(L.KW!, _bQ8Q, _bQ8D, _bK, b);
                    LaunchRawQ2Q8Batch(L.VW!, _bQ8Q, _bQ8D, _bV, b);
                }
                else
                {
                    LaunchTrellisBatch(L.QW!, _bNorm, _bQFull, b);
                    LaunchTrellisBatchDual(L.KW!, L.VW!, _bNorm, _bK, _bV, b);
                }
                if (L.QBias != IntPtr.Zero) LaunchBiasBatch(_bQFull, L.QBias, 2 * _qDim, b);
                if (L.KBias != IntPtr.Zero) LaunchBiasBatch(_bK, L.KBias, _kvDim, b);
                if (L.VBias != IntPtr.Zero) LaunchBiasBatch(_bV, L.VBias, _kvDim, b);

                if (_useQ8Kv)
                {
                    IntPtr qf = _bQFull, kr = _bK, vr = _bV, qn = L.QNorm, kn = L.KNorm;
                    IntPtr qo = _bQ, go = _bGate, kc = L.KCache, ks = L.KScale, vc = L.VCache, vs = L.VScale;
                    int sp = chunkPos, nQ = _nH, nKv = _nKv, maxS = _maxSeq, rDim = ropeDim;
                    IntPtr dPosPtr = _dPos;
                    float fEps = eps, fBase = freqBase;
                    a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
                    a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
                    a[8] = (IntPtr)(&ks); a[9] = (IntPtr)(&vc); a[10] = (IntPtr)(&vs);
                    a[11] = useDeviceStartPos ? (IntPtr)(&dPosPtr) : (IntPtr)(&sp);
                    a[12] = (IntPtr)(&nQ); a[13] = (IntPtr)(&nKv); a[14] = (IntPtr)(&maxS); a[15] = (IntPtr)(&rDim);
                    a[16] = (IntPtr)(&fEps); a[17] = (IntPtr)(&fBase);
                    _ctx.Check(_ctx.LaunchKernel(useDeviceStartPos ? _fnPrepBQ8Dpos : _fnPrepBQ8, (uint)(_nH + 2 * _nKv), (uint)b, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep_batch_q8");

                    IntPtr ao = _bAttnOut;
                    float scale = _attnScale;
                    if (!useDeviceStartPos && b >= 16 && _fnFlashBQ8 != IntPtr.Zero)
                    {
                        int rowsLocal = b;
                        a[0] = (IntPtr)(&qo); a[1] = (IntPtr)(&go); a[2] = (IntPtr)(&kc); a[3] = (IntPtr)(&ks);
                        a[4] = (IntPtr)(&vc); a[5] = (IntPtr)(&vs); a[6] = (IntPtr)(&ao); a[7] = (IntPtr)(&sp);
                        a[8] = (IntPtr)(&rowsLocal); a[9] = (IntPtr)(&nQ); a[10] = (IntPtr)(&nKv); a[11] = (IntPtr)(&maxS); a[12] = (IntPtr)(&scale);
                        _ctx.Check(_ctx.LaunchKernel(_fnFlashBQ8, (uint)_nH, (uint)((b + 7) / 8), 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prefill_flash_q8");
                    }
                    else
                    {
                        a[0] = (IntPtr)(&qo); a[1] = (IntPtr)(&go); a[2] = (IntPtr)(&kc); a[3] = (IntPtr)(&ks);
                        a[4] = (IntPtr)(&vc); a[5] = (IntPtr)(&vs); a[6] = (IntPtr)(&ao);
                        a[7] = useDeviceStartPos ? (IntPtr)(&dPosPtr) : (IntPtr)(&sp);
                        a[8] = (IntPtr)(&nQ); a[9] = (IntPtr)(&nKv); a[10] = (IntPtr)(&maxS); a[11] = (IntPtr)(&scale);
                        _ctx.Check(_ctx.LaunchKernel(useDeviceStartPos ? _fnDecBQ8Dpos : _fnDecBQ8, (uint)_nH, (uint)b, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_decode_batch_q8");
                    }
                }
                else
                {
                    {
                        IntPtr qf = _bQFull, kr = _bK, vr = _bV, qn = L.QNorm, kn = L.KNorm;
                        IntPtr qo = _bQ, go = _bGate, kc = L.KCache, vc = L.VCache;
                        int sp = chunkPos, nQ = _nH, nKv = _nKv, maxS = _maxSeq, rDim = ropeDim;
                        IntPtr dPosPtr = _dPos;
                        float fEps = eps, fBase = freqBase;
                        a[0] = (IntPtr)(&qf); a[1] = (IntPtr)(&kr); a[2] = (IntPtr)(&vr); a[3] = (IntPtr)(&qn);
                        a[4] = (IntPtr)(&kn); a[5] = (IntPtr)(&qo); a[6] = (IntPtr)(&go); a[7] = (IntPtr)(&kc);
                        a[8] = (IntPtr)(&vc);
                        a[9] = useDeviceStartPos ? (IntPtr)(&dPosPtr) : (IntPtr)(&sp);
                        a[10] = (IntPtr)(&nQ); a[11] = (IntPtr)(&nKv);
                        a[12] = (IntPtr)(&maxS); a[13] = (IntPtr)(&rDim); a[14] = (IntPtr)(&fEps); a[15] = (IntPtr)(&fBase);
                        _ctx.Check(_ctx.LaunchKernel(useDeviceStartPos ? _fnPrepBDpos : _fnPrepB, (uint)(_nH + 2 * _nKv), (uint)b, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prep_batch");
                    }
                    {
                        IntPtr qo = _bQ, go = _bGate, kc = L.KCache, vc = L.VCache, ao = _bAttnOut;
                        int sp = chunkPos, nQ = _nH, nKv = _nKv, maxS = _maxSeq;
                        IntPtr dPosPtr = _dPos;
                        float scale = _attnScale;
                        if (!useDeviceStartPos && b >= 16 && _fnFlashB != IntPtr.Zero)
                        {
                            int rowsLocal = b;
                            a[0] = (IntPtr)(&qo); a[1] = (IntPtr)(&go); a[2] = (IntPtr)(&kc); a[3] = (IntPtr)(&vc);
                            a[4] = (IntPtr)(&ao); a[5] = (IntPtr)(&sp); a[6] = (IntPtr)(&rowsLocal); a[7] = (IntPtr)(&nQ);
                            a[8] = (IntPtr)(&nKv); a[9] = (IntPtr)(&maxS); a[10] = (IntPtr)(&scale);
                            _ctx.Check(_ctx.LaunchKernel(_fnFlashB, (uint)_nH, (uint)((b + 7) / 8), 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_prefill_flash");
                        }
                        else
                        {
                            a[0] = (IntPtr)(&qo); a[1] = (IntPtr)(&go); a[2] = (IntPtr)(&kc); a[3] = (IntPtr)(&vc);
                            a[4] = (IntPtr)(&ao);
                            a[5] = useDeviceStartPos ? (IntPtr)(&dPosPtr) : (IntPtr)(&sp);
                            a[6] = (IntPtr)(&nQ); a[7] = (IntPtr)(&nKv);
                            a[8] = (IntPtr)(&maxS); a[9] = (IntPtr)(&scale);
                            _ctx.Check(_ctx.LaunchKernel(useDeviceStartPos ? _fnDecBDpos : _fnDecB, (uint)_nH, (uint)b, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_attn_decode_batch");
                        }
                    }
                }

                LaunchTrellisBatch(L.OW!, _bAttnOut, _bProj, b);
                if (L.OBias != IntPtr.Zero) LaunchBiasBatch(_bProj, L.OBias, _dim, b);
                LaunchAddRms(_bX, _bProj, L.FfnNorm, _bNorm, _dim, b);
            }

            LaunchTrellisBatchDual(L.GW!, L.UW!, _bNorm, _bGateOut, _bUpOut, b);
            if (L.UBias != IntPtr.Zero) LaunchBiasBatch(_bUpOut, L.UBias, _ffn, b);
            LaunchTrellisSwigluBatch(L.DW!, _bGateOut, _bUpOut, _bProj, b);

            if (l + 1 < _layers.Length)
                LaunchAddRms(_bX, _bProj, _layers[l + 1].AttnNorm, _bNorm, _dim, b);
            else
                LaunchAdd(_bX, _bProj, b * _dim);
        }
    }

    private void PrepareBatchEmbeddings(ReadOnlySpan<int> tokens)
    {
        int b = tokens.Length;
        for (int t = 0; t < b; t++)
        {
            if ((uint)tokens[t] >= (uint)_vocab)
                throw new ArgumentOutOfRangeException(nameof(tokens), "Token id outside vocabulary.");
        }
        if (b >= 8 && GgufTypes.IsTrellis(_w.EmbdType))
        {
            int[] tokArr = ArrayPool<int>.Shared.Rent(b);
            tokens.CopyTo(tokArr);
            Parallel.For(0, b, t =>
            {
                ExtractAndRotateEmbedding(_w.EmbdType, _w.EmbdWeight, tokArr[t], _hostEmbBatch!.AsSpan(t * _dim, _dim), checkInverse: true);
            });
            ArrayPool<int>.Shared.Return(tokArr);
        }
        else
        {
            for (int t = 0; t < b; t++)
                ExtractAndRotateEmbedding(_w.EmbdType, _w.EmbdWeight, tokens[t], _hostEmbBatch!.AsSpan(t * _dim, _dim), checkInverse: true);
        }
    }

    private void ExecuteBatchCore(
        ReadOnlySpan<int> tokens,
        int startPos,
        Span<float> logitsOut,
        int vocabStride,
        bool computeLastLogitOnly,
        bool computeAllTokenLogits,
        bool captureDeviceSnapshots,
        byte[][]? perStepSnapshots,
        bool downloadLogits = true,
        Span<int> verifyArgmaxOut = default)
    {
        _ctx.MakeCurrent();
        bool computeAllDeviceLogits = computeAllTokenLogits || !verifyArgmaxOut.IsEmpty;
        if (computeAllDeviceLogits || captureDeviceSnapshots || perStepSnapshots != null)
            EnsureVerifyBuffers();
        else
            EnsureBatchBuffers();

        bool captureAnySnap = (captureDeviceSnapshots || perStepSnapshots != null) && StateSnapshotBytes > 0;
        int maxSnapSlots = _verifySnapshotsInVram ? _verifyDeviceSlotCount : MaxVerifySlots;
        if (captureAnySnap && tokens.Length > maxSnapSlots)
            throw new ArgumentOutOfRangeException(nameof(tokens), tokens.Length, $"Snapshot-capturing batch length exceeds maxSnapSlots ({maxSnapSlots}).");

        IntPtr* a = stackalloc IntPtr[4];

        for (int offset = 0; offset < tokens.Length;)
        {
            int b = Math.Min(_batchMax, tokens.Length - offset);
            int chunkPos = startPos + offset;
            bool isLastChunk = (offset + b) == tokens.Length;
            var chunkTokens = tokens.Slice(offset, b);

            PrepareBatchEmbeddings(chunkTokens);
            fixed (float* pEmbAll = _hostEmbBatch)
                _ctx.Check(_ctx.MemcpyHtoDAsync(_bX, (IntPtr)pEmbAll, (nuint)((long)b * _dim * 4), _stream), "HtoD(emb_batch)");

            if (_layers.Length > 0)
                LaunchRms(_bX, _layers[0].AttnNorm, _bNorm, _dim, b);

            EnqueueBatchLayers(b, chunkPos, useDeviceStartPos: false, captureAnySnap: captureAnySnap, perStepSnapshots: perStepSnapshots);

            RecordCudaHiddenHistoryBatch(chunkPos, b);

            if (isLastChunk && computeAllDeviceLogits)
            {
                LaunchRms(_bX, _dOutNorm, _bNorm, _dim, b);
                LaunchTrellisLmHeadBatch(_bNorm, _bVerifyLogits, b);
            }
            else if (isLastChunk && computeLastLogitOnly)
            {
                IntPtr lastSrc = _bX + (nint)((long)(b - 1) * _dim * 4);
                IntPtr dst = _dX;
                int cnt = _dim;
                a[0] = (IntPtr)(&lastSrc); a[1] = (IntPtr)(&dst); a[2] = (IntPtr)(&cnt);
                _ctx.Check(_ctx.LaunchKernel(_fnCopySlice, (uint)((_dim + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, IntPtr.Zero), "q35_copy_slice");
                LaunchRms(_dX, _dOutNorm, _dNorm, _dim, 1);
                LaunchTrellisMv(_outMat, _dNorm, _dLogits);
            }

            offset += b;
        }

        _ctx.Check(_ctx.StreamSynchronize(_stream), "cuStreamSynchronize(batch)");
        if (captureAnySnap)
        {
            _verifyCapturedSteps = tokens.Length;
            if (perStepSnapshots != null)
            {
                for (int t = 0; t < tokens.Length; t++)
                {
                    if (t >= perStepSnapshots.Length || perStepSnapshots[t] == null) continue;
                    if (_verifySnapshotsInVram)
                    {
                        fixed (byte* pSnap = perStepSnapshots[t])
                        {
                            for (int l = 0; l < _layers.Length; l++)
                            {
                                var L = _layers[l];
                                if (!L.IsGdn) continue;
                                long off = _layerStateOffsets![l];
                                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)(pSnap + off), _verifyConvDeviceSlots![t][l], L.ConvStateBytes), "DtoH(verify_conv)");
                                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)(pSnap + off + (long)L.ConvStateBytes), _verifyRecDeviceSlots![t][l], L.RecStateBytes), "DtoH(verify_rec)");
                            }
                        }
                    }
                    else
                    {
                        fixed (byte* pSnap = perStepSnapshots[t])
                        {
                            Buffer.MemoryCopy((void*)_verifyPinnedSlots![t], pSnap, perStepSnapshots[t].Length, StateSnapshotBytes);
                        }
                    }
                }
            }
        }

        if (!verifyArgmaxOut.IsEmpty)
        {
            _deviceSampler ??= new CudaDeviceSampler(_ctx, _module, _stream);
            _deviceSampler.ArgMaxBatch(_bVerifyLogits, tokens.Length, _vocab, verifyArgmaxOut);
        }
        else if (computeAllTokenLogits)
        {
            fixed (float* pHost = _hostVerifyLogits)
                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)pHost, _bVerifyLogits, (nuint)((long)tokens.Length * _vocab * 4)), "DtoH(verify_logits)");
            for (int t = 0; t < tokens.Length; t++)
            {
                _hostVerifyLogits.AsSpan(t * _vocab, _vocab).CopyTo(logitsOut.Slice(t * vocabStride, _vocab));
            }
        }
        else if (computeLastLogitOnly && downloadLogits)
        {
            fixed (float* pLog = logitsOut)
                _ctx.Check(_ctx.MemcpyDtoH((IntPtr)pLog, _dLogits, (nuint)((long)_vocab * 4)), "DtoH(logits)");
        }
    }

}
