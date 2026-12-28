namespace Glacier.Inference.Gpu;

using System;
using Glacier.Inference.Engine;

/// <summary>
/// Milestone I3 (Research #6): Bare-metal CUDA GPU <c>P-EAGLE</c> / <c>Eagle3FusionDraftHead</c> runner.
/// <para>
/// Keeps the <c>[H, 3H]</c> low/mid/high feature-fusion matrix, optional bias, and <c>[V, H]</c> LM head resident in VRAM,
/// executing both single-step and parallel multi-step (<c>K</c>-batch P-EAGLE) feature fusion + RMSNorm + vocabulary
/// projection in 2 GPU kernel launches with zero intermediate host round-trips.
/// </para>
/// </summary>
public sealed unsafe class CudaEagle3DraftHead : IDisposable
{
    private readonly GpuContext _gpu;
    private readonly int _hidden;
    private readonly int _vocab;
    private readonly float _rmsEps;

    private IntPtr _module;
    private IntPtr _fnFuseRmsNorm;
    private IntPtr _fnLmHeadLogits;

    private IntPtr _dFusionWeight;
    private IntPtr _dFusionBias;
    private IntPtr _dLmHead;
    private IntPtr _dLow;
    private IntPtr _dMid;
    private IntPtr _dHigh;
    private IntPtr _dFused;
    private IntPtr _dLogits;
    private int _scratchBatchCap;
    private L2PersistingWindowSpec _activeL2Window;
    private bool _disposed;

    public int HiddenSize => _hidden;
    public int VocabSize => _vocab;

    /// <summary>Hardware-clamped persisting L2 window active for this drafter's fusion weights (if supported by GPU).</summary>
    public L2PersistingWindowSpec ActiveL2Window => _activeL2Window;

    public CudaEagle3DraftHead(
        GpuContext gpu,
        int hiddenSize,
        int vocabSize,
        ReadOnlySpan<float> fusionWeight,
        ReadOnlySpan<float> lmHead,
        ReadOnlySpan<float> fusionBias = default,
        float rmsEps = 1e-6f,
        int initialBatchCapacity = 8,
        bool enableL2Persistence = true)
    {
        ArgumentNullException.ThrowIfNull(gpu);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        if (!float.IsFinite(rmsEps) || rmsEps <= 0f)
            throw new ArgumentOutOfRangeException(nameof(rmsEps), rmsEps, "rmsEps must be finite and positive.");

        long fusionCount = checked(3L * hiddenSize * hiddenSize);
        long headCount = checked((long)vocabSize * hiddenSize);
        if (fusionWeight.Length != fusionCount)
            throw new ArgumentException($"fusionWeight must hold 3*H*H = {fusionCount} elements.", nameof(fusionWeight));
        if (lmHead.Length != headCount)
            throw new ArgumentException($"lmHead must hold V*H = {headCount} elements.", nameof(lmHead));
        if (!fusionBias.IsEmpty && fusionBias.Length != hiddenSize)
            throw new ArgumentException($"fusionBias must hold {hiddenSize} elements.", nameof(fusionBias));

        _gpu = gpu;
        _hidden = hiddenSize;
        _vocab = vocabSize;
        _rmsEps = rmsEps;

        _gpu.MakeCurrent();
        try
        {
            byte[] cubin = KernelCompiler.GetOrCompileKernels(_gpu.ArchString);
            CuDriver.Check(CuDriver.ModuleLoadData(out _module, cubin), "ModuleLoadData(CudaEagle3DraftHead)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnFuseRmsNorm, _module, "eagle3_fuse_rmsnorm_kernel"), "ModuleGetFunction(eagle3_fuse_rmsnorm_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnLmHeadLogits, _module, "eagle3_lmhead_logits_kernel"), "ModuleGetFunction(eagle3_lmhead_logits_kernel)");

            _dFusionWeight = _gpu.AllocateDevice((nuint)(fusionCount * sizeof(float)));
            fixed (float* pW = fusionWeight)
                _gpu.CopyToDevice(_dFusionWeight, (IntPtr)pW, (nuint)(fusionCount * sizeof(float)));

            if (enableL2Persistence)
            {
                _activeL2Window = _gpu.ConfigureL2PersistingWindow(
                    IntPtr.Zero,
                    _dFusionWeight,
                    fusionCount * sizeof(float),
                    requestedHitRatio: 1.0f,
                    clampMode: L2ClampMode.TruncateWindow);
            }

            if (!fusionBias.IsEmpty)
            {
                _dFusionBias = _gpu.AllocateDevice((nuint)((long)hiddenSize * sizeof(float)));
                fixed (float* pB = fusionBias)
                    _gpu.CopyToDevice(_dFusionBias, (IntPtr)pB, (nuint)((long)hiddenSize * sizeof(float)));
            }

            _dLmHead = _gpu.AllocateDevice((nuint)(headCount * sizeof(float)));
            fixed (float* pH = lmHead)
                _gpu.CopyToDevice(_dLmHead, (IntPtr)pH, (nuint)(headCount * sizeof(float)));

            EnsureBatchCapacity(Math.Max(1, initialBatchCapacity));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private void EnsureBatchCapacity(int batchK)
    {
        if (batchK <= _scratchBatchCap) return;
        FreeScratch();
        nuint hiddenBytes = checked((nuint)((long)batchK * _hidden * sizeof(float)));
        nuint logitsBytes = checked((nuint)((long)batchK * _vocab * sizeof(float)));
        _dLow = _gpu.AllocateDevice(hiddenBytes);
        _dMid = _gpu.AllocateDevice(hiddenBytes);
        _dHigh = _gpu.AllocateDevice(hiddenBytes);
        _dFused = _gpu.AllocateDevice(hiddenBytes);
        _dLogits = _gpu.AllocateDevice(logitsBytes);
        _scratchBatchCap = batchK;
    }

    /// <summary>
    /// Runs single-step or P-EAGLE parallel <paramref name="batchK"/>-step fusion (<c>3H -> H + RMSNorm</c>) and
    /// LM-head vocabulary projection directly on GPU.
    /// </summary>
    public void FuseAndProjectParallel(
        ReadOnlySpan<float> lowBatch,
        ReadOnlySpan<float> midBatch,
        ReadOnlySpan<float> highBatch,
        int batchK,
        Span<float> logitsOut,
        Span<float> fusedOut = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchK);

        int hiddenCount = checked(batchK * _hidden);
        int logitsCount = checked(batchK * _vocab);
        if (lowBatch.Length < hiddenCount || midBatch.Length < hiddenCount || highBatch.Length < hiddenCount)
            throw new ArgumentException($"Hidden batches must hold {hiddenCount} elements.");
        if (logitsOut.Length < logitsCount)
            throw new ArgumentException($"logitsOut must hold {logitsCount} elements.", nameof(logitsOut));
        if (!fusedOut.IsEmpty && fusedOut.Length < hiddenCount)
            throw new ArgumentException($"fusedOut must hold {hiddenCount} elements.", nameof(fusedOut));

        _gpu.MakeCurrent();
        EnsureBatchCapacity(batchK);

        nuint hiddenBytes = (nuint)((long)hiddenCount * sizeof(float));
        fixed (float* pLo = lowBatch) _gpu.CopyToDevice(_dLow, (IntPtr)pLo, hiddenBytes);
        fixed (float* pMi = midBatch) _gpu.CopyToDevice(_dMid, (IntPtr)pMi, hiddenBytes);
        fixed (float* pHi = highBatch) _gpu.CopyToDevice(_dHigh, (IntPtr)pHi, hiddenBytes);

        IntPtr dLo = _dLow, dMi = _dMid, dHi = _dHigh, dFw = _dFusionWeight, dFb = _dFusionBias, dFused = _dFused;
        int h = _hidden;
        float eps = _rmsEps;

        void** pFuseArgs = stackalloc void*[9];
        pFuseArgs[0] = &dLo;
        pFuseArgs[1] = &dMi;
        pFuseArgs[2] = &dHi;
        pFuseArgs[3] = &dFw;
        pFuseArgs[4] = &dFb;
        pFuseArgs[5] = &dFused;
        pFuseArgs[6] = &h;
        pFuseArgs[7] = &batchK;
        pFuseArgs[8] = &eps;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnFuseRmsNorm, (uint)batchK, 1, 1, 256u, 1, 1, 0, IntPtr.Zero, (IntPtr)pFuseArgs, IntPtr.Zero),
            "LaunchKernel(eagle3_fuse_rmsnorm_kernel)");

        IntPtr dLm = _dLmHead, dLog = _dLogits;
        int v = _vocab;
        void** pLmArgs = stackalloc void*[6];
        pLmArgs[0] = &dFused;
        pLmArgs[1] = &dLm;
        pLmArgs[2] = &dLog;
        pLmArgs[3] = &h;
        pLmArgs[4] = &v;
        pLmArgs[5] = &batchK;

        uint gridX = (uint)((v + 3) / 4);
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnLmHeadLogits, gridX, (uint)batchK, 1, 128u, 1, 1, 0, IntPtr.Zero, (IntPtr)pLmArgs, IntPtr.Zero),
            "LaunchKernel(eagle3_lmhead_logits_kernel)");

        _gpu.Synchronize();

        fixed (float* pOut = logitsOut)
            _gpu.CopyToHost((IntPtr)pOut, _dLogits, (nuint)((long)logitsCount * sizeof(float)));

        if (!fusedOut.IsEmpty)
        {
            fixed (float* pFused = fusedOut)
                _gpu.CopyToHost((IntPtr)pFused, _dFused, hiddenBytes);
        }
    }

    private void FreeScratch()
    {
        if (_dLow != IntPtr.Zero) { _gpu.FreeDevice(_dLow); _dLow = IntPtr.Zero; }
        if (_dMid != IntPtr.Zero) { _gpu.FreeDevice(_dMid); _dMid = IntPtr.Zero; }
        if (_dHigh != IntPtr.Zero) { _gpu.FreeDevice(_dHigh); _dHigh = IntPtr.Zero; }
        if (_dFused != IntPtr.Zero) { _gpu.FreeDevice(_dFused); _dFused = IntPtr.Zero; }
        if (_dLogits != IntPtr.Zero) { _gpu.FreeDevice(_dLogits); _dLogits = IntPtr.Zero; }
        _scratchBatchCap = 0;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _gpu.MakeCurrent();
        if (_activeL2Window.Enabled)
        {
            _gpu.ResetL2PersistingWindow(IntPtr.Zero, resetContextLimit: true);
            _activeL2Window = default;
        }
        FreeScratch();
        if (_dFusionWeight != IntPtr.Zero) { _gpu.FreeDevice(_dFusionWeight); _dFusionWeight = IntPtr.Zero; }
        if (_dFusionBias != IntPtr.Zero) { _gpu.FreeDevice(_dFusionBias); _dFusionBias = IntPtr.Zero; }
        if (_dLmHead != IntPtr.Zero) { _gpu.FreeDevice(_dLmHead); _dLmHead = IntPtr.Zero; }
        if (_module != IntPtr.Zero) { CuDriver.ModuleUnload(_module); _module = IntPtr.Zero; }
    }
}
