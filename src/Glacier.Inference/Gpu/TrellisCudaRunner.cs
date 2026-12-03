namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;

/// <summary>
/// Pure C# CUDA Driver API (<c>nvcuda.dll</c>) runner for NariQ Trellis-Coded Quantization
/// (<c>GGML_TYPE_TRL1..TRL6</c>, <c>nariq/FORMAT.md</c> v1).
/// Executes <c>trellis_pre_rht</c>, <c>trellis_gemv</c> (256 threads per 16x16 output tile row),
/// <c>trellis_post_rht</c>, and <c>trellis_gather_f32</c> directly from embedded <c>kernels.cubin</c>.
/// </summary>
public sealed unsafe class TrellisCudaRunner : IDisposable
{
    private readonly GpuContext _ctx;
    private readonly bool _ownsContext;
    private IntPtr _module;
    private IntPtr _fnPreRht;
    private IntPtr _fnPreRhtSwiglu;
    private IntPtr _fnGemv;
    private IntPtr _fnGemvSplitK;
    private IntPtr _fnGemvSplitK8;
    private IntPtr _fnPostRht;
    private IntPtr _fnGather;
    private bool _hasMma;
    private IntPtr _fnMmaPrep;
    private IntPtr _fnMmaPrepSwiglu;
    private IntPtr _fnMmaPrepDual;
    private IntPtr _fnMmaQuantXRot;
    // [bitsIdx: 0=2b, 1=3b, 2=4b][groupIdx: 0=r1, 1=g1(2..8), 2=g2(9..16), 3=g4(17..32), 4=g8(33..64)]
    private readonly IntPtr[,] _fnMmaGemv = new IntPtr[3, 5];
    private readonly int[,] _mmaSmemBytes = new int[3, 5];
    private bool _disposed;

    public string DeviceName => _ctx.DeviceName;
    public bool SupportsTensorCoreMma => _hasMma;

    public sealed class MmaWorkspace : IDisposable
    {
        private readonly GpuContext _ctx;
        public IntPtr Counters, Xf, Xs, Part;
        public IntPtr Counters2, Xf2, Xs2;
        public int MaxCounters, MaxK, MaxN, MaxRows;
        private bool _disposed;

        internal MmaWorkspace(GpuContext ctx) => _ctx = ctx;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _ctx.FreeDevice(Counters); Counters = IntPtr.Zero;
            _ctx.FreeDevice(Xf); Xf = IntPtr.Zero;
            _ctx.FreeDevice(Xs); Xs = IntPtr.Zero;
            _ctx.FreeDevice(Counters2); Counters2 = IntPtr.Zero;
            _ctx.FreeDevice(Xf2); Xf2 = IntPtr.Zero;
            _ctx.FreeDevice(Xs2); Xs2 = IntPtr.Zero;
            _ctx.FreeDevice(Part); Part = IntPtr.Zero;
        }
    }

    public sealed class DeviceMatrix : IDisposable
    {
        private readonly GpuContext _ctx;
        public IntPtr CodeWords, S16, Pre, Post, Pin, Pout;
        public int K, N, Bits;
        public int RowsKind, RowsBlock, ColsKind, ColsBlock;
        public bool HasPin, HasPout;

        internal DeviceMatrix(GpuContext ctx) => _ctx = ctx;

        public void Dispose()
        {
            _ctx.FreeDevice(CodeWords); CodeWords = IntPtr.Zero;
            _ctx.FreeDevice(S16); S16 = IntPtr.Zero;
            _ctx.FreeDevice(Pre); Pre = IntPtr.Zero;
            _ctx.FreeDevice(Post); Post = IntPtr.Zero;
            _ctx.FreeDevice(Pin); Pin = IntPtr.Zero;
            _ctx.FreeDevice(Pout); Pout = IntPtr.Zero;
        }
    }

    public TrellisCudaRunner(int deviceOrdinal = 0) : this(new GpuContext(deviceOrdinal), ownsContext: true) { }

    public TrellisCudaRunner(GpuContext ctx, bool ownsContext = false)
    {
        _ctx = ctx;
        _ownsContext = ownsContext;
        _ctx.MakeCurrent();

        byte[] cubin = KernelCompiler.GetOrCompileKernels(_ctx.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out _module, cubin), "cuModuleLoadData(trellis)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPreRht, _module, "trellis_pre_rht"), "cuModuleGetFunction(trellis_pre_rht)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPreRhtSwiglu, _module, "trellis_pre_rht_swiglu"), "cuModuleGetFunction(trellis_pre_rht_swiglu)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemv, _module, "trellis_gemv"), "cuModuleGetFunction(trellis_gemv)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvSplitK, _module, "trellis_gemv_splitk"), "cuModuleGetFunction(trellis_gemv_splitk)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvSplitK8, _module, "trellis_gemv_splitk8"), "cuModuleGetFunction(trellis_gemv_splitk8)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnPostRht, _module, "trellis_post_rht"), "cuModuleGetFunction(trellis_post_rht)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGather, _module, "trellis_gather_f32"), "cuModuleGetFunction(trellis_gather_f32)");

        if (_ctx.ComputeCapability.Major >= 8 &&
            CuDriver.ModuleGetFunction(out _fnMmaPrep, _module, "trellis_mma_prepare_f32") == 0)
        {
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnMmaPrepSwiglu, _module, "trellis_mma_prepare_swiglu_f32"), "cuModuleGetFunction(trellis_mma_prepare_swiglu_f32)");
            CuDriver.ModuleGetFunction(out _fnMmaPrepDual, _module, "trellis_mma_prepare_dual_f32");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnMmaQuantXRot, _module, "trellis_mma_quantize_xrot_f32"), "cuModuleGetFunction(trellis_mma_quantize_xrot_f32)");

            int[] rms = { 1, 1, 2, 4, 8 };
            string[] suffixes = { "r1", "g1", "g2", "g4", "g8" };
            for (int bi = 0; bi < 3; bi++)
            {
                int bits = bi + 2;
                for (int gi = 0; gi < 5; gi++)
                {
                    bool single = gi == 0;
                    string name = $"trellis_mma_gemv_b{bits}_{suffixes[gi]}";
                    CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fn, _module, name), $"cuModuleGetFunction({name})");
                    int smem = GetMmaSmemBytes(bits, rms[gi], single);
                    if (smem > 48 * 1024)
                    {
                        CuDriver.Check(CuDriver.FuncSetAttribute(fn, CuDriver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE, smem), $"cuFuncSetAttribute(MAX_SMEM,{name})");
                    }
                    CuDriver.Check(CuDriver.FuncSetAttribute(fn, CuDriver.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVE_OUT, 100), $"cuFuncSetAttribute(CARVEOUT,{name})");
                    _fnMmaGemv[bi, gi] = fn;
                    _mmaSmemBytes[bi, gi] = smem;
                }
            }
            _hasMma = true;
        }
    }

    private static long Align256(long bytes) => (bytes + 255L) & ~255L;

    private static int GetMmaSmemBytes(int bits, int rm, bool single)
    {
        int stageWords = 8 * 8 * (8 * bits) + rm * (8 * (single ? 8 : 64) + 16);
        int stageBytes = stageWords * 4;
        int ctas = rm >= 4 ? 2 : 0;
        if (ctas == 0)
        {
            for (int s = 4; s >= 2; s--)
            {
                int b = ((s * stageBytes + 16 + 255) / 256) * 256 + 1024;
                if (4 * b <= 102400) { ctas = 4; break; }
            }
            if (ctas == 0)
            {
                for (int s = 4; s >= 2; s--)
                {
                    int b = ((s * stageBytes + 16 + 255) / 256) * 256 + 1024;
                    if (3 * b <= 102400) { ctas = 3; break; }
                }
            }
            if (ctas == 0) ctas = 2;
        }
        int stages = 2;
        for (int s = 4; s >= 2; s--)
        {
            int b = ((s * stageBytes + 16 + 255) / 256) * 256 + 1024;
            if (ctas * b <= 102400) { stages = s; break; }
        }
        return stages * stageBytes;
    }

    public MmaWorkspace CreateWorkspace(int maxK, int maxN, int maxRows, bool dual = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _ctx.MakeCurrent();
        int groups = (maxRows + 7) / 8;
        int cbs = (maxN + 127) / 128;
        int kt = maxK / 16;
        int outDim = ((maxN + 15) / 16) * 16;
        int maxSplits = Math.Max(4, 16 / groups);
        int boundSplits = Math.Max((kt + 127) / 128, maxSplits);

        long counterBytes = Align256((long)Math.Max(cbs, 1) * sizeof(int));
        long xfBytes = Align256((long)(maxK / 128) * groups * 2048);
        long xsBytes = Align256((long)(maxK / 128) * 16 * groups * sizeof(float));
        long partBytes = Align256((long)boundSplits * maxRows * outDim * sizeof(float));

        IntPtr dCounters = _ctx.AllocateDevice((nuint)counterBytes);
        CuDriver.Check(CuDriver.MemsetD8(dCounters, 0, (nuint)counterBytes), "zero(mma_counters)");
        IntPtr dCounters2 = IntPtr.Zero, dXf2 = IntPtr.Zero, dXs2 = IntPtr.Zero;
        if (dual)
        {
            dCounters2 = _ctx.AllocateDevice((nuint)counterBytes);
            CuDriver.Check(CuDriver.MemsetD8(dCounters2, 0, (nuint)counterBytes), "zero(mma_counters2)");
            dXf2 = _ctx.AllocateDevice((nuint)xfBytes);
            dXs2 = _ctx.AllocateDevice((nuint)xsBytes);
        }
        return new MmaWorkspace(_ctx)
        {
            MaxCounters = cbs,
            MaxK = maxK,
            MaxN = maxN,
            MaxRows = maxRows,
            Counters = dCounters,
            Xf = _ctx.AllocateDevice((nuint)xfBytes),
            Xs = _ctx.AllocateDevice((nuint)xsBytes),
            Counters2 = dCounters2,
            Xf2 = dXf2,
            Xs2 = dXs2,
            Part = _ctx.AllocateDevice((nuint)partBytes),
        };
    }

    private bool CanUseMma(DeviceMatrix m, int rows, MmaWorkspace? ws) =>
        _hasMma && ws != null && rows >= 1 && rows <= Math.Min(64, ws.MaxRows) &&
        m.Bits >= 2 && m.Bits <= 4 &&
        (m.K & 127) == 0 && (m.N & 15) == 0 &&
        m.K <= ws.MaxK && m.N <= ws.MaxN;

    private void ComputeSplitKb(int kt, int nt, int rows, out int kb, out int splits)
    {
        int groups = (rows + 7) / 8;
        int cbs = (nt + 7) / 8;
        int maxSplits = cbs < _ctx.MultiprocessorCount ? Math.Max(4, 16 / groups) : Math.Max(2, 16 / groups);
        if (rows == 1)
        {
            // Matrix already spans >= 8 CTAs/SM without split-K (e.g. LM head): avoid atomic reduction + Part DRAM overhead.
            if (cbs >= 8 * _ctx.MultiprocessorCount)
            {
                kb = kt;
                splits = 1;
                return;
            }
            // Pack CTAs across all 4*SM concurrent slots per SM (TrlOcc<BITS, 1, true>::CTAS == 4).
            int slots = Math.Max(1, 4 * _ctx.MultiprocessorCount);
            int bestKb = kt;
            int bestSplits = 1;
            double bestCost = double.MaxValue;
            for (int s = 1; s <= maxSplits; s++)
            {
                int candKb = ((kt + s - 1) / s + 7) & ~7;
                if (candKb < 8) continue;
                int candSplits = (kt + candKb - 1) / candKb;
                if (candSplits > maxSplits) continue;
                int waves = (cbs * candSplits + slots - 1) / slots;
                double cost = (double)waves * candKb + (candSplits > 1 ? 6.0 * candSplits : 0.0);
                if (cost < bestCost)
                {
                    bestCost = cost;
                    bestKb = candKb;
                    bestSplits = candSplits;
                }
            }
            kb = bestKb;
            splits = bestSplits;
            return;
        }
        int target = 2 * _ctx.MultiprocessorCount;
        if (cbs >= target || kt <= 8)
        {
            splits = 1;
            kb = kt;
            return;
        }
        int targetSplits = Math.Min(maxSplits, (target + cbs - 1) / cbs);
        kb = Math.Clamp((kt + targetSplits - 1) / targetSplits, 8, Math.Min(kt, 128));
        kb = (kb + 7) & ~7;
        if (kb > kt) kb = kt;
        splits = (kt + kb - 1) / kb;
        if (splits > maxSplits)
        {
            kb = ((kt + maxSplits - 1) / maxSplits + 7) & ~7;
            if (kb > kt) kb = kt;
            splits = (kt + kb - 1) / kb;
        }
    }

    public DeviceMatrix Upload(TrellisWeightBinding b)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _ctx.MakeCurrent();

        int bits = GgufTypes.GetTrellisBits(b.Type);
        nuint codeBytes = (nuint)((long)b.K * b.N * bits / 8);
        nuint s16Bytes = (nuint)((b.K / 16) * sizeof(ushort));
        nuint preBytes = (nuint)((long)b.K * sizeof(float));
        nuint postBytes = (nuint)((long)b.N * sizeof(float));

        var m = new DeviceMatrix(_ctx)
        {
            K = b.K,
            N = b.N,
            Bits = bits,
            RowsKind = b.Descriptor[0],
            RowsBlock = b.Descriptor[1],
            ColsKind = b.Descriptor[3],
            ColsBlock = b.Descriptor[4],
            HasPin = b.Pin != null,
            HasPout = b.Pout != null,
            CodeWords = _ctx.AllocateDevice(codeBytes),
            S16 = _ctx.AllocateDevice(s16Bytes),
            Pre = _ctx.AllocateDevice(preBytes),
            Post = _ctx.AllocateDevice(postBytes),
            Pin = b.Pin != null ? _ctx.AllocateDevice((nuint)((long)b.K * sizeof(int))) : IntPtr.Zero,
            Pout = b.Pout != null ? _ctx.AllocateDevice((nuint)((long)b.N * sizeof(int))) : IntPtr.Zero,
        };

        CuDriver.Check(CuDriver.MemcpyHtoD(m.CodeWords, (IntPtr)b.CodeData, codeBytes), "HtoD(code)");
        CuDriver.Check(CuDriver.MemcpyHtoD(m.S16, (IntPtr)b.S16, s16Bytes), "HtoD(s16)");
        CuDriver.Check(CuDriver.MemcpyHtoD(m.Pre, (IntPtr)b.Pre, preBytes), "HtoD(pre)");
        CuDriver.Check(CuDriver.MemcpyHtoD(m.Post, (IntPtr)b.Post, postBytes), "HtoD(post)");
        if (b.Pin != null) CuDriver.Check(CuDriver.MemcpyHtoD(m.Pin, (IntPtr)b.Pin, (nuint)((long)b.K * sizeof(int))), "HtoD(pin)");
        if (b.Pout != null) CuDriver.Check(CuDriver.MemcpyHtoD(m.Pout, (IntPtr)b.Pout, (nuint)((long)b.N * sizeof(int))), "HtoD(pout)");
        return m;
    }

    /// <summary>
    /// Executes <c>y = gather_pout(post * T_rows^T(W_rotated * T_cols(pre * gather_pin(x))))</c> on CUDA.
    /// </summary>
    public void MatVecMul(DeviceMatrix m, ReadOnlySpan<float> xHost, Span<float> yHost)
        => MatMulBatch(m, xHost, yHost, rows: 1);

    public void MatMulBatch(DeviceMatrix m, ReadOnlySpan<float> xHost, Span<float> yHost, int rows, MmaWorkspace? ws = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (rows < 1) throw new ArgumentOutOfRangeException(nameof(rows));
        if (m.ColsKind > 1 || m.RowsKind > 1)
            throw new NotSupportedException($"CUDA kernel currently supports kind=0 (identity) and kind=1 (block RHT <= 2048); got cols={m.ColsKind}, rows={m.RowsKind}.");

        _ctx.MakeCurrent();
        nuint xBytes = (nuint)((long)rows * m.K * sizeof(float));
        nuint yBytes = (nuint)((long)rows * m.N * sizeof(float));

        IntPtr dX = _ctx.AllocateDevice(xBytes);
        IntPtr dXRot = _ctx.AllocateDevice(xBytes);
        IntPtr dYRot = _ctx.AllocateDevice(yBytes);
        IntPtr dYScaled = _ctx.AllocateDevice(yBytes);
        IntPtr dYFinal = m.HasPout ? _ctx.AllocateDevice(yBytes) : dYScaled;
        MmaWorkspace? ownedWs = null;
        if (ws == null && _hasMma && m.Bits >= 2 && m.Bits <= 4 && (m.K & 127) == 0 && (m.N & 15) == 0 && rows <= 64)
        {
            ownedWs = CreateWorkspace(m.K, m.N, rows);
            ws = ownedWs;
        }

        try
        {
            fixed (float* px = xHost)
                CuDriver.Check(CuDriver.MemcpyHtoD(dX, (IntPtr)px, xBytes), "HtoD(x)");

            DispatchDevice(m, dX, dXRot, dYRot, dYScaled, dYFinal, outOffset: 0, stream: default, rows: rows, mmaWs: ws);
            CuDriver.Check(CuDriver.CtxSynchronize(), "cuCtxSynchronize");

            fixed (float* py = yHost)
                CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)py, dYFinal, yBytes), "DtoH(y)");
        }
        finally
        {
            ownedWs?.Dispose();
            _ctx.FreeDevice(dX);
            _ctx.FreeDevice(dXRot);
            _ctx.FreeDevice(dYRot);
            _ctx.FreeDevice(dYScaled);
            if (m.HasPout) _ctx.FreeDevice(dYFinal);
        }
    }

    /// <summary>
    /// Benchmarks pure device-side <see cref="DispatchDevice"/> execution (excluding HtoD/DtoH/alloc)
    /// over <paramref name="reps"/> iterations and returns average milliseconds per call.
    /// </summary>
    public double BenchmarkDevice(DeviceMatrix m, ReadOnlySpan<float> xHost, int reps = 20)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _ctx.MakeCurrent();
        nuint xBytes = (nuint)((long)m.K * sizeof(float));
        nuint yBytes = (nuint)((long)m.N * sizeof(float));

        IntPtr dX = _ctx.AllocateDevice(xBytes);
        IntPtr dXRot = _ctx.AllocateDevice(xBytes);
        IntPtr dYRot = _ctx.AllocateDevice(yBytes);
        IntPtr dYScaled = _ctx.AllocateDevice(yBytes);
        IntPtr dYFinal = m.HasPout ? _ctx.AllocateDevice(yBytes) : dYScaled;
        try
        {
            fixed (float* px = xHost)
                CuDriver.Check(CuDriver.MemcpyHtoD(dX, (IntPtr)px, xBytes), "HtoD(x)");
            DispatchDevice(m, dX, dXRot, dYRot, dYScaled, dYFinal);
            CuDriver.Check(CuDriver.CtxSynchronize(), "warmup");
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int r = 0; r < reps; r++)
                DispatchDevice(m, dX, dXRot, dYRot, dYScaled, dYFinal);
            CuDriver.Check(CuDriver.CtxSynchronize(), "bench");
            sw.Stop();
            return sw.Elapsed.TotalMilliseconds / reps;
        }
        finally
        {
            _ctx.FreeDevice(dX);
            _ctx.FreeDevice(dXRot);
            _ctx.FreeDevice(dYRot);
            _ctx.FreeDevice(dYScaled);
            if (m.HasPout) _ctx.FreeDevice(dYFinal);
        }
    }

    public void DispatchDevice(
        DeviceMatrix m, IntPtr dX, IntPtr dXRot, IntPtr dYRot, IntPtr dYScaled, IntPtr dYFinal,
        int outOffset = 0, IntPtr stream = default, int rows = 1, MmaWorkspace? mmaWs = null)
    {
        if (mmaWs != null && outOffset == 0)
        {
            int maxChunk = Math.Min(64, mmaWs.MaxRows);
            if (rows >= 1 && rows <= maxChunk && CanUseMma(m, rows, mmaWs))
            {
                DispatchMmaCore(m, isSwiglu: false, dX, IntPtr.Zero, dXRot, dYRot, dYScaled, dYFinal, 0, stream, rows, mmaWs);
                return;
            }
            if (rows > maxChunk && CanUseMma(m, maxChunk, mmaWs))
            {
                for (int r0 = 0; r0 < rows; r0 += maxChunk)
                {
                    int chunk = Math.Min(maxChunk, rows - r0);
                    DispatchMmaCore(
                        m, isSwiglu: false,
                        dX + (nint)r0 * m.K * sizeof(float), IntPtr.Zero,
                        dXRot, dYRot, dYScaled,
                        dYFinal + (nint)r0 * m.N * sizeof(float),
                        0, stream, chunk, mmaWs);
                }
                return;
            }
        }
        else if (CanUseMma(m, rows, mmaWs))
        {
            DispatchMmaCore(m, isSwiglu: false, dX, IntPtr.Zero, dXRot, dYRot, dYScaled, dYFinal, outOffset, stream, rows, mmaWs!);
            return;
        }

        // Fallback FP32 path (sm_75, bits in {1,5,6}, or K % 128 != 0)
        IntPtr pX = dX, pPre = m.Pre, pPin = m.Pin, pS16 = m.S16, pXRot = dXRot;
        int k = m.K, cKind = m.ColsKind, cBlock = m.ColsBlock, hasPin = m.HasPin ? 1 : 0;
        uint preGrid = cKind == 1 ? (uint)(k / cBlock) : (uint)((k + 255) / 256);
        uint preBlock = (cKind == 1 && cBlock == 128) ? 128u : 256u;
        uint preSmem = cKind == 1 ? (uint)(cBlock * sizeof(float)) : 0u;
        IntPtr* preArgs = stackalloc IntPtr[9];
        preArgs[0] = (IntPtr)(&pX);
        preArgs[1] = (IntPtr)(&pPre);
        preArgs[2] = (IntPtr)(&pPin);
        preArgs[3] = (IntPtr)(&pS16);
        preArgs[4] = (IntPtr)(&pXRot);
        preArgs[5] = (IntPtr)(&k);
        preArgs[6] = (IntPtr)(&cKind);
        preArgs[7] = (IntPtr)(&cBlock);
        preArgs[8] = (IntPtr)(&hasPin);
        CuDriver.Check(CuDriver.LaunchKernel(_fnPreRht, preGrid, (uint)rows, 1, preBlock, 1, 1, preSmem, stream, (IntPtr)preArgs, IntPtr.Zero), "launch(trellis_pre_rht)");

        for (int r = 0; r < rows; r++)
        {
            DispatchGemvAndPost(
                m,
                dXRot + r * k * sizeof(float),
                dYRot + r * m.N * sizeof(float),
                dYScaled + r * m.N * sizeof(float),
                dYFinal + r * m.N * sizeof(float),
                r == 0 ? outOffset : 0,
                stream);
        }
    }

    public void DispatchDeviceSwiglu(
        DeviceMatrix m, IntPtr dGate, IntPtr dUp, IntPtr dXRot, IntPtr dYRot, IntPtr dYScaled, IntPtr dYFinal,
        int outOffset = 0, IntPtr stream = default, int rows = 1, MmaWorkspace? mmaWs = null)
    {
        if (mmaWs != null && outOffset == 0)
        {
            int maxChunk = Math.Min(64, mmaWs.MaxRows);
            if (rows >= 1 && rows <= maxChunk && CanUseMma(m, rows, mmaWs))
            {
                DispatchMmaCore(m, isSwiglu: true, dGate, dUp, dXRot, dYRot, dYScaled, dYFinal, 0, stream, rows, mmaWs);
                return;
            }
            if (rows > maxChunk && CanUseMma(m, maxChunk, mmaWs))
            {
                for (int r0 = 0; r0 < rows; r0 += maxChunk)
                {
                    int chunk = Math.Min(maxChunk, rows - r0);
                    nint inOff = (nint)r0 * m.K * sizeof(float);
                    DispatchMmaCore(
                        m, isSwiglu: true,
                        dGate + inOff, dUp + inOff,
                        dXRot, dYRot, dYScaled,
                        dYFinal + (nint)r0 * m.N * sizeof(float),
                        0, stream, chunk, mmaWs);
                }
                return;
            }
        }
        else if (CanUseMma(m, rows, mmaWs))
        {
            DispatchMmaCore(m, isSwiglu: true, dGate, dUp, dXRot, dYRot, dYScaled, dYFinal, outOffset, stream, rows, mmaWs!);
            return;
        }

        // Fallback FP32 fused SwiGLU + Pre-RHT
        IntPtr pGate = dGate, pUp = dUp, pPre = m.Pre, pPin = m.Pin, pS16 = m.S16, pXRot = dXRot;
        int k = m.K, cKind = m.ColsKind, cBlock = m.ColsBlock, hasPin = m.HasPin ? 1 : 0;
        uint preGrid = cKind == 1 ? (uint)(k / cBlock) : (uint)((k + 255) / 256);
        uint preBlock = (cKind == 1 && cBlock == 128) ? 128u : 256u;
        uint preSmem = cKind == 1 ? (uint)(cBlock * sizeof(float)) : 0u;
        IntPtr* preArgs = stackalloc IntPtr[10];
        preArgs[0] = (IntPtr)(&pGate);
        preArgs[1] = (IntPtr)(&pUp);
        preArgs[2] = (IntPtr)(&pPre);
        preArgs[3] = (IntPtr)(&pPin);
        preArgs[4] = (IntPtr)(&pS16);
        preArgs[5] = (IntPtr)(&pXRot);
        preArgs[6] = (IntPtr)(&k);
        preArgs[7] = (IntPtr)(&cKind);
        preArgs[8] = (IntPtr)(&cBlock);
        preArgs[9] = (IntPtr)(&hasPin);
        CuDriver.Check(CuDriver.LaunchKernel(_fnPreRhtSwiglu, preGrid, (uint)rows, 1, preBlock, 1, 1, preSmem, stream, (IntPtr)preArgs, IntPtr.Zero), "launch(trellis_pre_rht_swiglu)");

        for (int r = 0; r < rows; r++)
        {
            DispatchGemvAndPost(
                m,
                dXRot + r * k * sizeof(float),
                dYRot + r * m.N * sizeof(float),
                dYScaled + r * m.N * sizeof(float),
                dYFinal + r * m.N * sizeof(float),
                r == 0 ? outOffset : 0,
                stream);
        }
    }

    private void DispatchMmaCore(
        DeviceMatrix m, bool isSwiglu, IntPtr dIn0, IntPtr dIn1,
        IntPtr dXRot, IntPtr dYRot, IntPtr dYScaled, IntPtr dYFinal,
        int outOffset, IntPtr stream, int rows, MmaWorkspace ws)
    {
        int k = m.K, n = m.N, kt = k >> 4, nt = n >> 4;
        int cbs = (nt + 7) / 8;
        int nb = k >> 7;

        // 1. Prepare / quantize activations into m16n8k16 B-fragment layout + zero split counters
        uint prepWarps = (uint)(rows * nb);
        uint prepGrid = Math.Max(1u, (prepWarps + 7u) / 8u);
        IntPtr pXf = ws.Xf, pXs = ws.Xs, pCnt = ws.Counters;

        if (m.ColsKind == 1 && m.ColsBlock != 128)
        {
            IntPtr pPre = m.Pre, pPin = m.Pin, pS16 = m.S16, pXRot = dXRot;
            int cKind = m.ColsKind, cBlock = m.ColsBlock, hasPin = m.HasPin ? 1 : 0;
            uint preGrid = (uint)(k / cBlock);
            uint preSmem = (uint)(cBlock * sizeof(float));
            if (isSwiglu)
            {
                IntPtr* preArgs = stackalloc IntPtr[10];
                preArgs[0] = (IntPtr)(&dIn0); preArgs[1] = (IntPtr)(&dIn1); preArgs[2] = (IntPtr)(&pPre);
                preArgs[3] = (IntPtr)(&pPin); preArgs[4] = (IntPtr)(&pS16); preArgs[5] = (IntPtr)(&pXRot);
                preArgs[6] = (IntPtr)(&k); preArgs[7] = (IntPtr)(&cKind); preArgs[8] = (IntPtr)(&cBlock); preArgs[9] = (IntPtr)(&hasPin);
                CuDriver.Check(CuDriver.LaunchKernel(_fnPreRhtSwiglu, preGrid, (uint)rows, 1, 256, 1, 1, preSmem, stream, (IntPtr)preArgs, IntPtr.Zero), "launch(trellis_pre_rht_swiglu)");
            }
            else
            {
                IntPtr* preArgs = stackalloc IntPtr[9];
                preArgs[0] = (IntPtr)(&dIn0); preArgs[1] = (IntPtr)(&pPre); preArgs[2] = (IntPtr)(&pPin);
                preArgs[3] = (IntPtr)(&pS16); preArgs[4] = (IntPtr)(&pXRot);
                preArgs[5] = (IntPtr)(&k); preArgs[6] = (IntPtr)(&cKind); preArgs[7] = (IntPtr)(&cBlock); preArgs[8] = (IntPtr)(&hasPin);
                CuDriver.Check(CuDriver.LaunchKernel(_fnPreRht, preGrid, (uint)rows, 1, 256, 1, 1, preSmem, stream, (IntPtr)preArgs, IntPtr.Zero), "launch(trellis_pre_rht)");
            }

            IntPtr* qArgs = stackalloc IntPtr[7];
            qArgs[0] = (IntPtr)(&pXRot); qArgs[1] = (IntPtr)(&pXf); qArgs[2] = (IntPtr)(&pXs);
            qArgs[3] = (IntPtr)(&pCnt); qArgs[4] = (IntPtr)(&cbs); qArgs[5] = (IntPtr)(&rows); qArgs[6] = (IntPtr)(&k);
            CuDriver.Check(CuDriver.LaunchKernel(_fnMmaQuantXRot, prepGrid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)qArgs, IntPtr.Zero), "launch(trellis_mma_quantize_xrot)");
        }
        else
        {
            int had128 = (m.ColsKind == 1 && m.ColsBlock == 128) ? 1 : 0;
            int hasPin = m.HasPin ? 1 : 0;
            IntPtr pPin = m.Pin, pPre = m.Pre, pS16 = m.S16;
            if (isSwiglu)
            {
                IntPtr* pArgs = stackalloc IntPtr[13];
                pArgs[0] = (IntPtr)(&dIn0); pArgs[1] = (IntPtr)(&dIn1); pArgs[2] = (IntPtr)(&pPin);
                pArgs[3] = (IntPtr)(&pPre); pArgs[4] = (IntPtr)(&pS16); pArgs[5] = (IntPtr)(&pXf);
                pArgs[6] = (IntPtr)(&pXs); pArgs[7] = (IntPtr)(&pCnt); pArgs[8] = (IntPtr)(&cbs);
                pArgs[9] = (IntPtr)(&rows); pArgs[10] = (IntPtr)(&k); pArgs[11] = (IntPtr)(&had128); pArgs[12] = (IntPtr)(&hasPin);
                CuDriver.Check(CuDriver.LaunchKernel(_fnMmaPrepSwiglu, prepGrid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)pArgs, IntPtr.Zero), "launch(trellis_mma_prepare_swiglu)");
            }
            else
            {
                IntPtr* pArgs = stackalloc IntPtr[12];
                pArgs[0] = (IntPtr)(&dIn0); pArgs[1] = (IntPtr)(&pPin); pArgs[2] = (IntPtr)(&pPre);
                pArgs[3] = (IntPtr)(&pS16); pArgs[4] = (IntPtr)(&pXf); pArgs[5] = (IntPtr)(&pXs);
                pArgs[6] = (IntPtr)(&pCnt); pArgs[7] = (IntPtr)(&cbs);
                pArgs[8] = (IntPtr)(&rows); pArgs[9] = (IntPtr)(&k); pArgs[10] = (IntPtr)(&had128); pArgs[11] = (IntPtr)(&hasPin);
                CuDriver.Check(CuDriver.LaunchKernel(_fnMmaPrep, prepGrid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)pArgs, IntPtr.Zero), "launch(trellis_mma_prepare)");
            }
        }

        // 2. Tensor Core MMA GEMV/GEMM with fused epilogue + optional Post-RHT + optional Gather
        LaunchMmaGemvAndEpilogue(m, pXf, pXs, pCnt, cbs, dYRot, dYScaled, dYFinal, outOffset, stream, rows, ws);
    }

    public void DispatchDeviceDual(
        DeviceMatrix mA, DeviceMatrix mB,
        IntPtr dX, IntPtr dXRot, IntPtr dYRot, IntPtr dYScaled, IntPtr dYFinalA, IntPtr dYFinalB,
        IntPtr stream = default, int rows = 1, MmaWorkspace? mmaWs = null)
    {
        int maxChunk = mmaWs != null ? Math.Min(64, mmaWs.MaxRows) : 0;
        int probeRows = maxChunk > 0 ? Math.Min(rows, maxChunk) : rows;
        if (_fnMmaPrepDual != IntPtr.Zero &&
            mA.K == mB.K &&
            probeRows >= 1 &&
            CanUseMma(mA, probeRows, mmaWs) &&
            CanUseMma(mB, probeRows, mmaWs) &&
            mmaWs!.Xf2 != IntPtr.Zero &&
            !(mA.ColsKind == 1 && mA.ColsBlock != 128) &&
            !(mB.ColsKind == 1 && mB.ColsBlock != 128))
        {
            int k = mA.K, nb = k >> 7;
            int cbsA = ((mA.N >> 4) + 7) / 8;
            int cbsB = ((mB.N >> 4) + 7) / 8;

            IntPtr pPinA = mA.Pin, pPreA = mA.Pre, pS16A = mA.S16, pXfA = mmaWs.Xf, pXsA = mmaWs.Xs, pCntA = mmaWs.Counters;
            IntPtr pPinB = mB.Pin, pPreB = mB.Pre, pS16B = mB.S16, pXfB = mmaWs.Xf2, pXsB = mmaWs.Xs2, pCntB = mmaWs.Counters2;
            int had128A = (mA.ColsKind == 1 && mA.ColsBlock == 128) ? 1 : 0, hasPinA = mA.HasPin ? 1 : 0;
            int had128B = (mB.ColsKind == 1 && mB.ColsBlock == 128) ? 1 : 0, hasPinB = mB.HasPin ? 1 : 0;
            IntPtr* pArgs = stackalloc IntPtr[21];

            for (int r0 = 0; r0 < rows; r0 += maxChunk)
            {
                int chunk = Math.Min(maxChunk, rows - r0);
                uint prepWarps = (uint)(chunk * nb);
                uint prepGrid = Math.Max(1u, (prepWarps + 7u) / 8u);
                IntPtr dXChunk = dX + (nint)r0 * k * sizeof(float);
                IntPtr dYFinalAChunk = dYFinalA + (nint)r0 * mA.N * sizeof(float);
                IntPtr dYFinalBChunk = dYFinalB + (nint)r0 * mB.N * sizeof(float);

                pArgs[0] = (IntPtr)(&dXChunk);
                pArgs[1] = (IntPtr)(&pPinA); pArgs[2] = (IntPtr)(&pPreA); pArgs[3] = (IntPtr)(&pS16A);
                pArgs[4] = (IntPtr)(&pXfA); pArgs[5] = (IntPtr)(&pXsA); pArgs[6] = (IntPtr)(&pCntA);
                pArgs[7] = (IntPtr)(&cbsA); pArgs[8] = (IntPtr)(&had128A); pArgs[9] = (IntPtr)(&hasPinA);
                pArgs[10] = (IntPtr)(&pPinB); pArgs[11] = (IntPtr)(&pPreB); pArgs[12] = (IntPtr)(&pS16B);
                pArgs[13] = (IntPtr)(&pXfB); pArgs[14] = (IntPtr)(&pXsB); pArgs[15] = (IntPtr)(&pCntB);
                pArgs[16] = (IntPtr)(&cbsB); pArgs[17] = (IntPtr)(&had128B); pArgs[18] = (IntPtr)(&hasPinB);
                pArgs[19] = (IntPtr)(&chunk); pArgs[20] = (IntPtr)(&k);
                CuDriver.Check(CuDriver.LaunchKernel(_fnMmaPrepDual, prepGrid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)pArgs, IntPtr.Zero), "launch(trellis_mma_prepare_dual)");

                LaunchMmaGemvAndEpilogue(mA, pXfA, pXsA, pCntA, cbsA, dYRot, dYScaled, dYFinalAChunk, outOffset: 0, stream, chunk, mmaWs);
                LaunchMmaGemvAndEpilogue(mB, pXfB, pXsB, pCntB, cbsB, dYRot, dYScaled, dYFinalBChunk, outOffset: 0, stream, chunk, mmaWs);
            }
            return;
        }

        DispatchDevice(mA, dX, dXRot, dYRot, dYScaled, dYFinalA, outOffset: 0, stream, rows, mmaWs);
        DispatchDevice(mB, dX, dXRot, dYRot, dYScaled, dYFinalB, outOffset: 0, stream, rows, mmaWs);
    }

    private void LaunchMmaGemvAndEpilogue(
        DeviceMatrix m, IntPtr pXf, IntPtr pXs, IntPtr pCnt, int cbs,
        IntPtr dYRot, IntPtr dYScaled, IntPtr dYFinal,
        int outOffset, IntPtr stream, int rows, MmaWorkspace ws)
    {
        int k = m.K, n = m.N, kt = k >> 4, nt = n >> 4;
        bool fusedEpilogue = m.RowsKind == 0 || (m.RowsKind == 1 && m.RowsBlock == 128);
        int hadOut = (fusedEpilogue && m.RowsKind == 1) ? 1 : 0;
        IntPtr pPost = fusedEpilogue ? m.Post : IntPtr.Zero;
        IntPtr pOut = fusedEpilogue ? (m.HasPout ? dYScaled : dYFinal) : dYRot;
        int outStride = n;
        int outOff = (fusedEpilogue && !m.HasPout) ? outOffset : 0;

        ComputeSplitKb(kt, nt, rows, out int kb, out int splits);
        int bi = m.Bits - 2;
        int gi = rows == 1 ? 0 : (rows <= 8 ? 1 : (rows <= 16 ? 2 : (rows <= 32 ? 3 : 4)));
        IntPtr fnGemv = _fnMmaGemv[bi, gi];
        uint smemBytes = (uint)_mmaSmemBytes[bi, gi];

        IntPtr pCode = m.CodeWords, pPart = ws.Part;
        IntPtr* gArgs = stackalloc IntPtr[15];
        gArgs[0] = (IntPtr)(&pCode); gArgs[1] = (IntPtr)(&pXf); gArgs[2] = (IntPtr)(&pXs);
        gArgs[3] = (IntPtr)(&pPart); gArgs[4] = (IntPtr)(&pCnt); gArgs[5] = (IntPtr)(&pPost);
        gArgs[6] = (IntPtr)(&pOut); gArgs[7] = (IntPtr)(&k); gArgs[8] = (IntPtr)(&n);
        gArgs[9] = (IntPtr)(&rows); gArgs[10] = (IntPtr)(&kb); gArgs[11] = (IntPtr)(&splits);
        gArgs[12] = (IntPtr)(&hadOut); gArgs[13] = (IntPtr)(&outStride); gArgs[14] = (IntPtr)(&outOff);
        CuDriver.Check(CuDriver.LaunchKernel(fnGemv, (uint)cbs, (uint)splits, 1, 256, 1, 1, smemBytes, stream, (IntPtr)gArgs, IntPtr.Zero), "launch(trellis_mma_gemv)");

        if (!fusedEpilogue)
        {
            IntPtr pMPost = m.Post, pYScaled = m.HasPout ? dYScaled : dYFinal;
            int rKind = m.RowsKind, rBlock = m.RowsBlock;
            int off = m.HasPout ? 0 : outOffset;
            uint postGrid = (uint)(n / rBlock);
            uint postSmem = (uint)(rBlock * sizeof(float));
            IntPtr* postArgs = stackalloc IntPtr[7];
            postArgs[0] = (IntPtr)(&dYRot); postArgs[1] = (IntPtr)(&pMPost); postArgs[2] = (IntPtr)(&pYScaled);
            postArgs[3] = (IntPtr)(&n); postArgs[4] = (IntPtr)(&rKind); postArgs[5] = (IntPtr)(&rBlock); postArgs[6] = (IntPtr)(&off);
            CuDriver.Check(CuDriver.LaunchKernel(_fnPostRht, postGrid, (uint)rows, 1, 256, 1, 1, postSmem, stream, (IntPtr)postArgs, IntPtr.Zero), "launch(trellis_post_rht)");
        }

        if (m.HasPout)
        {
            IntPtr pPout = m.Pout;
            uint gGrid = (uint)((n + 255) / 256);
            IntPtr* gatherArgs = stackalloc IntPtr[4];
            gatherArgs[0] = (IntPtr)(&dYScaled); gatherArgs[1] = (IntPtr)(&pPout);
            gatherArgs[2] = (IntPtr)(&dYFinal); gatherArgs[3] = (IntPtr)(&n);
            CuDriver.Check(CuDriver.LaunchKernel(_fnGather, gGrid, (uint)rows, 1, 256, 1, 1, 0, stream, (IntPtr)gatherArgs, IntPtr.Zero), "launch(trellis_gather_f32)");
        }
    }

    private void DispatchGemvAndPost(DeviceMatrix m, IntPtr dXRot, IntPtr dYRot, IntPtr dYScaled, IntPtr dYFinal, int outOffset, IntPtr stream)
    {
        // 2. 16x16 Tile GEMV:
        //    - N <= 2048 & kt >= 64: 8-warp Split-K (256T/block) for full SM saturation on KW/VW
        //    - N <= 6144 & kt >= 64: 4-warp Split-K (128T/block) for DW/SsmOut/OW
        //    - N > 6144: 4 warps = 64 output rows/block (128T/block) for GW/UW/Qkv/QW/LM head
        IntPtr pCode = m.CodeWords, pXRot = dXRot, pYRot = dYRot;
        int k = m.K, n = m.N, bits = m.Bits;
        IntPtr* gemvArgs = stackalloc IntPtr[6];
        gemvArgs[0] = (IntPtr)(&pCode);
        gemvArgs[1] = (IntPtr)(&pXRot);
        gemvArgs[2] = (IntPtr)(&pYRot);
        gemvArgs[3] = (IntPtr)(&k);
        gemvArgs[4] = (IntPtr)(&n);
        gemvArgs[5] = (IntPtr)(&bits);
        if (n <= 2048 && (k >> 4) >= 64)
        {
            uint splitGrid = (uint)(n / 16);
            CuDriver.Check(CuDriver.LaunchKernel(_fnGemvSplitK8, splitGrid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)gemvArgs, IntPtr.Zero), "launch(trellis_gemv_splitk8)");
        }
        else if (n <= 6144 && (k >> 4) >= 64)
        {
            uint splitGrid = (uint)(n / 16);
            CuDriver.Check(CuDriver.LaunchKernel(_fnGemvSplitK, splitGrid, 1, 1, 128, 1, 1, 0, stream, (IntPtr)gemvArgs, IntPtr.Zero), "launch(trellis_gemv_splitk)");
        }
        else
        {
            uint gemvGrid = (uint)((n + 63) / 64);
            CuDriver.Check(CuDriver.LaunchKernel(_fnGemv, gemvGrid, 1, 1, 128, 1, 1, 0, stream, (IntPtr)gemvArgs, IntPtr.Zero), "launch(trellis_gemv)");
        }

        // 3. Post-RHT with dynamic SMEM + warp-shuffle FWHT
        IntPtr pPost = m.Post, pYScaled = m.HasPout ? dYScaled : dYFinal;
        int rKind = m.RowsKind, rBlock = m.RowsBlock;
        int off = m.HasPout ? 0 : outOffset;
        uint postGrid = rKind == 1 ? (uint)(n / rBlock) : (uint)((n + 255) / 256);
        uint postBlock = (rKind == 1 && rBlock == 128) ? 128u : 256u;
        uint postSmem = rKind == 1 ? (uint)(rBlock * sizeof(float)) : 0u;
        IntPtr* postArgs = stackalloc IntPtr[7];
        postArgs[0] = (IntPtr)(&pYRot);
        postArgs[1] = (IntPtr)(&pPost);
        postArgs[2] = (IntPtr)(&pYScaled);
        postArgs[3] = (IntPtr)(&n);
        postArgs[4] = (IntPtr)(&rKind);
        postArgs[5] = (IntPtr)(&rBlock);
        postArgs[6] = (IntPtr)(&off);
        CuDriver.Check(CuDriver.LaunchKernel(_fnPostRht, postGrid, 1, 1, postBlock, 1, 1, postSmem, stream, (IntPtr)postArgs, IntPtr.Zero), "launch(trellis_post_rht)");

        // 4. Optional output gather
        if (m.HasPout)
        {
            IntPtr pPout = m.Pout, pYFin = dYFinal;
            uint gGrid = (uint)((n + 255) / 256);
            IntPtr* gArgs = stackalloc IntPtr[4];
            gArgs[0] = (IntPtr)(&pYScaled);
            gArgs[1] = (IntPtr)(&pPout);
            gArgs[2] = (IntPtr)(&pYFin);
            gArgs[3] = (IntPtr)(&n);
            CuDriver.Check(CuDriver.LaunchKernel(_fnGather, gGrid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)gArgs, IntPtr.Zero), "launch(trellis_gather_f32)");
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_module != IntPtr.Zero)
        {
            _ctx.MakeCurrent();
            CuDriver.ModuleUnload(_module);
            _module = IntPtr.Zero;
        }
        if (_ownsContext) _ctx.Dispose();
    }
}
