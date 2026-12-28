namespace Glacier.Inference.Quant;

using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;

public static unsafe partial class QuantKernels
{
    /// <summary>
    /// Multiplies a quantized matrix W [nRows, nCols] by vector x [nCols] producing y [nRows].
    /// Automatically multithreads row calculations across all available CPU cores.
    /// </summary>
    public static void MatVecMul(GgufType type, byte* weightData, float* x, float* y, int nCols, int nRows)
        => MatVecMul(type, weightData, x, y, nCols, nRows, null);

    /// <summary>
    /// Multiplies a quantized matrix W [nRows, nCols] by vector x [nCols] producing y [nRows] using precomputed block sums.
    /// </summary>
    public static void MatVecMul(GgufType type, byte* weightData, float* x, float* y, int nCols, int nRows, float* xSums)
    {
        if (GgufTypes.IsTrellis(type))
        {
            if (TrellisWeightRegistry.TryGetBanded(weightData, out var banded) && banded != null)
            {
                TrellisKernels.MatVecMulBanded(banded, x, y);
                return;
            }
            if (!TrellisWeightRegistry.TryGet(weightData, out var trellis) || trellis == null)
                throw new InvalidOperationException($"NariQ trellis weight ({type}) was not registered in TrellisWeightRegistry.");
            TrellisKernels.MatVecMul(trellis, x, y);
            return;
        }
        if (RepackedWeightRegistry.HasEntries && RepackedWeightRegistry.TryGet(weightData, out var repacked) && repacked != null)
        {
            RepackedWeightKernels.MatVecMul(repacked, x, y);
            return;
        }

        Debug.Assert(nCols > 0 && (type is GgufType.F32 or GgufType.F16 or GgufType.BF16 || nCols % 32 == 0), $"Matrix columns ({nCols}) must be a positive multiple of 32 for quantized SIMD dispatch.");
        int rowBytes = (int)GgufTypes.GetRowBytes(type, nCols);

        if (CanUseQ8Vnni(type, nCols))
        {
            int nb64 = nCols >> 6;
            BlockQ8Act64* qxStack = stackalloc BlockQ8Act64[nCols <= 16384 ? nb64 : 0];
            BlockQ8Act64* qx = nCols <= 16384
                ? qxStack
                : (BlockQ8Act64*)NativeMemory.AlignedAlloc((nuint)((long)nb64 * sizeof(BlockQ8Act64)), 64);
            try
            {
                QuantizeQ8Act64(x, qx, nCols);
                var ctxQ8 = new MatVecQ8Ctx
                {
                    Type = type,
                    WeightData = weightData,
                    Qx = qx,
                    Y = y,
                    RowBytes = rowBytes,
                    NCols = nCols
                };
                GlacierCpuPool.ParallelFor(nRows, &MatVecQ8Worker, (nint)(&ctxQ8), minItemsPerWorker: 4);
            }
            finally
            {
                if (nCols > 16384)
                    NativeMemory.AlignedFree(qx);
            }
            return;
        }

        float[]? rentedSums = null;
        System.Buffers.MemoryHandle sumsPin = default;
        if (type == GgufType.Q4_K && xSums == null && nCols >= 32)
        {
            int nChunks = nCols / 32;
            if (nChunks <= 256)
            {
                float* localSums = stackalloc float[nChunks];
                ComputeBlockSums32(x, localSums, nCols);
                xSums = localSums;
                var ctxStack = new MatVecCtx
                {
                    Type = type,
                    WeightData = weightData,
                    X = x,
                    XSums = xSums,
                    Y = y,
                    RowBytes = rowBytes,
                    NCols = nCols
                };
                GlacierCpuPool.ParallelFor(nRows, &MatVecWorker, (nint)(&ctxStack), minItemsPerWorker: 4);
                return;
            }

            rentedSums = System.Buffers.ArrayPool<float>.Shared.Rent(nChunks);
            try
            {
                fixed (float* pSums = rentedSums)
                {
                    ComputeBlockSums32(x, pSums, nCols);
                    var ctxPooled = new MatVecCtx
                    {
                        Type = type,
                        WeightData = weightData,
                        X = x,
                        XSums = pSums,
                        Y = y,
                        RowBytes = rowBytes,
                        NCols = nCols
                    };
                    GlacierCpuPool.ParallelFor(nRows, &MatVecWorker, (nint)(&ctxPooled), minItemsPerWorker: 4);
                }
            }
            finally
            {
                System.Buffers.ArrayPool<float>.Shared.Return(rentedSums);
            }
            return;
        }
        _ = rentedSums;
        _ = sumsPin;

        var ctx = new MatVecCtx
        {
            Type = type,
            WeightData = weightData,
            X = x,
            XSums = xSums,
            Y = y,
            RowBytes = rowBytes,
            NCols = nCols
        };
        GlacierCpuPool.ParallelFor(nRows, &MatVecWorker, (nint)(&ctx), minItemsPerWorker: 4);
    }

    private struct MatVecQ8Ctx
    {
        public GgufType Type;
        public byte* WeightData;
        public BlockQ8Act64* Qx;
        public float* Y;
        public int RowBytes;
        public int NCols;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MatVecQ8Worker(int startRow, int endRow, nint ctxPtr)
    {
        var ctx = *(MatVecQ8Ctx*)ctxPtr;
        int r = startRow;
        for (; r <= endRow - 4; r += 4)
        {
            byte* basePtr = ctx.WeightData + (long)r * ctx.RowBytes;
            ComputeDot4RowsQ8(
                ctx.Type,
                basePtr,
                basePtr + ctx.RowBytes,
                basePtr + (long)2 * ctx.RowBytes,
                basePtr + (long)3 * ctx.RowBytes,
                ctx.Qx,
                ctx.NCols,
                out ctx.Y[r],
                out ctx.Y[r + 1],
                out ctx.Y[r + 2],
                out ctx.Y[r + 3]);
        }
        for (; r < endRow; r++)
        {
            byte* rowPtr = ctx.WeightData + (long)r * ctx.RowBytes;
            ctx.Y[r] = ComputeDotQ8(ctx.Type, rowPtr, ctx.Qx, ctx.NCols);
        }
    }

    private struct MatVecCtx
    {
        public GgufType Type;
        public byte* WeightData;
        public float* X;
        public float* XSums;
        public float* Y;
        public int RowBytes;
        public int NCols;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MatVecWorker(int startRow, int endRow, nint ctxPtr)
    {
        var ctx = *(MatVecCtx*)ctxPtr;
        for (int i = startRow; i < endRow; i++)
        {
            byte* rowPtr = ctx.WeightData + (long)i * ctx.RowBytes;
            ctx.Y[i] = ComputeDot(ctx.Type, rowPtr, ctx.X, ctx.XSums, ctx.NCols);
        }
    }

    private struct MoeCpuGateUpCtx
    {
        public GgufType GateType;
        public GgufType UpType;
        public byte* GateWeights;
        public byte* UpWeights;
        public float* GateBias;
        public float* UpBias;
        public long GateSliceBytes;
        public long UpSliceBytes;
        public int GateRowBytes;
        public int UpRowBytes;
        public float* X;
        public float* XSums;
        public BlockQ8Act64* Qx;
        public float* Acts;
        public int* SelectedIndices;
        public int Dim;
        public int ExpFfnDim;
        public bool IsGptOss;
        public bool UseQ8;
    }

    private struct MoeCpuDownCtx
    {
        public GgufType DownType;
        public byte* DownWeights;
        public float* DownBias;
        public long DownSliceBytes;
        public int DownRowBytes;
        public float* Acts;
        public float* ActSums;
        public BlockQ8Act64* QxActs;
        public float* Out;
        public int* SelectedIndices;
        public float* ScaledWeights;
        public int TopK;
        public int ExpFfnDim;
        public int Dim;
        public int Nb64Act;
        public int ActSumsStride;
        public bool UseQ8;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float EvalMoeAct(float g, float u, bool isGptOss)
    {
        if (isGptOss)
        {
            const float alpha = 1.702f;
            const float limit = 7.0f;
            if (g > limit) g = limit;
            if (u > limit) u = limit;
            else if (u < -limit) u = -limit;
            float glu = g / (1.0f + MathF.Exp(-alpha * g));
            return glu * (u + 1.0f);
        }
        return (g / (1.0f + MathF.Exp(-g))) * u;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void EvalMoeAct4(
        float g0, float g1, float g2, float g3,
        float u0, float u1, float u2, float u3,
        bool isGptOss, float* dst)
    {
        if (Avx2.IsSupported)
        {
            var vg = Vector256.Create(g0, g1, g2, g3, 0f, 0f, 0f, 0f);
            var vu = Vector256.Create(u0, u1, u2, u3, 0f, 0f, 0f, 0f);
            var one = Vector256.Create(1.0f);
            Vector256<float> res;
            if (isGptOss)
            {
                var lim = Vector256.Create(7.0f);
                var nlim = Vector256.Create(-7.0f);
                vg = Avx.Min(vg, lim);
                vu = Avx.Max(nlim, Avx.Min(lim, vu));
                var glu = vg / (one + FastExp256(vg * Vector256.Create(-1.702f)));
                res = glu * (vu + one);
            }
            else
            {
                res = (vg / (one + FastExp256(Vector256<float>.Zero - vg))) * vu;
            }
            res.GetLower().Store(dst);
            return;
        }
        dst[0] = EvalMoeAct(g0, u0, isGptOss);
        dst[1] = EvalMoeAct(g1, u1, isGptOss);
        dst[2] = EvalMoeAct(g2, u2, isGptOss);
        dst[3] = EvalMoeAct(g3, u3, isGptOss);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MoeCpuGateUpWorker(int startIdx, int endIdx, nint ctxPtr)
    {
        var c = *(MoeCpuGateUpCtx*)ctxPtr;
        int expFfn = c.ExpFfnDim;
        int idx = startIdx;

        while (idx < endIdx)
        {
            int k = idx / expFfn;
            int r = idx - k * expFfn;
            int expEnd = Math.Min(endIdx, (k + 1) * expFfn);
            int e = c.SelectedIndices[k];

            byte* gateBase = c.GateWeights + e * c.GateSliceBytes;
            byte* upBase = c.UpWeights + e * c.UpSliceBytes;
            float* gateBias = c.GateBias != null ? c.GateBias + (long)e * expFfn : null;
            float* upBias = c.UpBias != null ? c.UpBias + (long)e * expFfn : null;
            float* dstAct = c.Acts + (long)k * expFfn;

            if (c.UseQ8)
            {
                while (idx <= expEnd - 4)
                {
                    byte* gRow = gateBase + (long)r * c.GateRowBytes;
                    byte* uRow = upBase + (long)r * c.UpRowBytes;
                    ComputeDot4RowsQ8(c.GateType, gRow, gRow + c.GateRowBytes, gRow + (long)2 * c.GateRowBytes, gRow + (long)3 * c.GateRowBytes, c.Qx, c.Dim, out float g0, out float g1, out float g2, out float g3);
                    ComputeDot4RowsQ8(c.UpType, uRow, uRow + c.UpRowBytes, uRow + (long)2 * c.UpRowBytes, uRow + (long)3 * c.UpRowBytes, c.Qx, c.Dim, out float u0, out float u1, out float u2, out float u3);
                    if (gateBias != null) { g0 += gateBias[r]; g1 += gateBias[r + 1]; g2 += gateBias[r + 2]; g3 += gateBias[r + 3]; }
                    if (upBias != null) { u0 += upBias[r]; u1 += upBias[r + 1]; u2 += upBias[r + 2]; u3 += upBias[r + 3]; }
                    EvalMoeAct4(g0, g1, g2, g3, u0, u1, u2, u3, c.IsGptOss, dstAct + r);
                    r += 4;
                    idx += 4;
                }
                while (idx < expEnd)
                {
                    float g = ComputeDotQ8(c.GateType, gateBase + (long)r * c.GateRowBytes, c.Qx, c.Dim);
                    float u = ComputeDotQ8(c.UpType, upBase + (long)r * c.UpRowBytes, c.Qx, c.Dim);
                    if (gateBias != null) g += gateBias[r];
                    if (upBias != null) u += upBias[r];
                    dstAct[r] = EvalMoeAct(g, u, c.IsGptOss);
                    r++;
                    idx++;
                }
            }
            else
            {
                while (idx < expEnd)
                {
                    float g = ComputeDot(c.GateType, gateBase + (long)r * c.GateRowBytes, c.X, c.XSums, c.Dim);
                    float u = ComputeDot(c.UpType, upBase + (long)r * c.UpRowBytes, c.X, c.XSums, c.Dim);
                    if (gateBias != null) g += gateBias[r];
                    if (upBias != null) u += upBias[r];
                    dstAct[r] = EvalMoeAct(g, u, c.IsGptOss);
                    r++;
                    idx++;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MoeCpuDownWorker(int startRow, int endRow, nint ctxPtr)
    {
        var c = *(MoeCpuDownCtx*)ctxPtr;
        int r = startRow;

        if (c.UseQ8)
        {
            for (; r <= endRow - 4; r += 4)
            {
                float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
                for (int k = 0; k < c.TopK; k++)
                {
                    int e = c.SelectedIndices[k];
                    float w = c.ScaledWeights[k];
                    byte* dRow = c.DownWeights + e * c.DownSliceBytes + (long)r * c.DownRowBytes;
                    BlockQ8Act64* qx = c.QxActs + (long)k * c.Nb64Act;
                    ComputeDot4RowsQ8(c.DownType, dRow, dRow + c.DownRowBytes, dRow + (long)2 * c.DownRowBytes, dRow + (long)3 * c.DownRowBytes, qx, c.ExpFfnDim, out float y0, out float y1, out float y2, out float y3);
                    if (c.DownBias != null)
                    {
                        float* db = c.DownBias + (long)e * c.Dim + r;
                        y0 += db[0]; y1 += db[1]; y2 += db[2]; y3 += db[3];
                    }
                    s0 += w * y0; s1 += w * y1; s2 += w * y2; s3 += w * y3;
                }
                c.Out[r] = s0;
                c.Out[r + 1] = s1;
                c.Out[r + 2] = s2;
                c.Out[r + 3] = s3;
            }
            for (; r < endRow; r++)
            {
                float s = 0f;
                for (int k = 0; k < c.TopK; k++)
                {
                    int e = c.SelectedIndices[k];
                    byte* dRow = c.DownWeights + e * c.DownSliceBytes + (long)r * c.DownRowBytes;
                    float y = ComputeDotQ8(c.DownType, dRow, c.QxActs + (long)k * c.Nb64Act, c.ExpFfnDim);
                    if (c.DownBias != null) y += c.DownBias[(long)e * c.Dim + r];
                    s += c.ScaledWeights[k] * y;
                }
                c.Out[r] = s;
            }
        }
        else
        {
            for (; r < endRow; r++)
            {
                float s = 0f;
                for (int k = 0; k < c.TopK; k++)
                {
                    int e = c.SelectedIndices[k];
                    byte* dRow = c.DownWeights + e * c.DownSliceBytes + (long)r * c.DownRowBytes;
                    float* actK = c.Acts + (long)k * c.ExpFfnDim;
                    float* actSumK = c.ActSums != null ? c.ActSums + (long)k * c.ActSumsStride : null;
                    float y = ComputeDot(c.DownType, dRow, actK, actSumK, c.ExpFfnDim);
                    if (c.DownBias != null) y += c.DownBias[(long)e * c.Dim + r];
                    s += c.ScaledWeights[k] * y;
                }
                c.Out[r] = s;
            }
        }
    }

    [ThreadStatic]
    private static byte* s_moeCpuScratch;
    [ThreadStatic]
    private static nuint s_moeCpuScratchBytes;

    /// <summary>
    /// Fused multi-expert single-token CPU MoE execution: quantizes normX once and runs all top-K
    /// experts in 2 GlacierCpuPool dispatches (Gate+Up+SwiGLU across topK*expFfnDim, then Down+accumulate across dim).
    /// Zero per-call OS heap allocations via thread-local 64B-aligned scratch slab!
    /// </summary>
    internal static void ExecuteMoeExpertsCpuSingle(
        GgufType gateType, byte* gateWeights, float* gateBias,
        GgufType upType, byte* upWeights, float* upBias,
        GgufType downType, byte* downWeights, float* downBias,
        float* hNormX, float* hNormXSums, float* hOut,
        int* selectedIndices, float* scaledWeights,
        int topK, int dim, int expFfnDim, bool isGptOss,
        bool useDualBusPool = false,
        int dualBusMaxThreads = 0)
    {
        int gateRowBytes = (int)GgufTypes.GetRowBytes(gateType, dim);
        int upRowBytes = (int)GgufTypes.GetRowBytes(upType, dim);
        int downRowBytes = (int)GgufTypes.GetRowBytes(downType, expFfnDim);
        long gateSliceBytes = (long)expFfnDim * gateRowBytes;
        long upSliceBytes = (long)expFfnDim * upRowBytes;
        long downSliceBytes = (long)dim * downRowBytes;

        bool useQ8GateUp = CanUseQ8Vnni(gateType, dim) && CanUseQ8Vnni(upType, dim);
        bool useQ8Down = CanUseQ8Vnni(downType, expFfnDim);

        int nb64Norm = dim >> 6;
        int nb64Act = expFfnDim >> 6;
        int totalActs = topK * expFfnDim;
        int actSumsStride = Math.Max(1, (expFfnDim + 31) / 32);

        static nuint Align64(nuint v) => (v + 63u) & ~(nuint)63u;
        nuint actsBytes = Align64((nuint)((long)totalActs * sizeof(float)));
        nuint qxNormBytes = useQ8GateUp ? Align64((nuint)((long)nb64Norm * sizeof(BlockQ8Act64))) : 0u;
        nuint qxActsBytes = useQ8Down ? Align64((nuint)((long)topK * nb64Act * sizeof(BlockQ8Act64))) : 0u;
        nuint actSumsBytes = (!useQ8Down && downType == GgufType.Q4_K)
            ? Align64((nuint)((long)topK * actSumsStride * sizeof(float)))
            : 0u;
        nuint needBytes = actsBytes + qxNormBytes + qxActsBytes + actSumsBytes;

        if (needBytes > s_moeCpuScratchBytes)
        {
            byte* newBuf = (byte*)NativeMemory.AlignedAlloc(needBytes, 64);
            if (s_moeCpuScratch != null) NativeMemory.AlignedFree(s_moeCpuScratch);
            s_moeCpuScratch = newBuf;
            s_moeCpuScratchBytes = needBytes;
        }

        byte* p = s_moeCpuScratch;
        float* acts = (float*)p; p += actsBytes;
        BlockQ8Act64* qxNorm = qxNormBytes > 0 ? (BlockQ8Act64*)p : null; p += qxNormBytes;
        BlockQ8Act64* qxActs = qxActsBytes > 0 ? (BlockQ8Act64*)p : null; p += qxActsBytes;
        float* actSums = actSumsBytes > 0 ? (float*)p : null;

        if (useQ8GateUp)
        {
            QuantizeQ8Act64(hNormX, qxNorm, dim);
        }
        else if ((gateType == GgufType.Q4_K || upType == GgufType.Q4_K) && hNormXSums != null)
        {
            ComputeBlockSums32(hNormX, hNormXSums, dim);
        }

        var guCtx = new MoeCpuGateUpCtx
        {
            GateType = gateType,
            UpType = upType,
            GateWeights = gateWeights,
            UpWeights = upWeights,
            GateBias = gateBias,
            UpBias = upBias,
            GateSliceBytes = gateSliceBytes,
            UpSliceBytes = upSliceBytes,
            GateRowBytes = gateRowBytes,
            UpRowBytes = upRowBytes,
            X = hNormX,
            XSums = hNormXSums,
            Qx = qxNorm,
            Acts = acts,
            SelectedIndices = selectedIndices,
            Dim = dim,
            ExpFfnDim = expFfnDim,
            IsGptOss = isGptOss,
            UseQ8 = useQ8GateUp
        };
        if (useDualBusPool)
            DualBusCpuMoePool.ParallelFor(totalActs, &MoeCpuGateUpWorker, (nint)(&guCtx), minItemsPerWorker: 16, maxWorkers: dualBusMaxThreads);
        else
            GlacierCpuPool.ParallelFor(totalActs, &MoeCpuGateUpWorker, (nint)(&guCtx), minItemsPerWorker: 16);

        if (useQ8Down)
        {
            for (int k = 0; k < topK; k++)
            {
                QuantizeQ8Act64(acts + (long)k * expFfnDim, qxActs + (long)k * nb64Act, expFfnDim);
            }
        }
        else if (actSums != null)
        {
            for (int k = 0; k < topK; k++)
            {
                ComputeBlockSums32(acts + (long)k * expFfnDim, actSums + (long)k * actSumsStride, expFfnDim);
            }
        }

        var downCtx = new MoeCpuDownCtx
        {
            DownType = downType,
            DownWeights = downWeights,
            DownBias = downBias,
            DownSliceBytes = downSliceBytes,
            DownRowBytes = downRowBytes,
            Acts = acts,
            ActSums = actSums,
            QxActs = qxActs,
            Out = hOut,
            SelectedIndices = selectedIndices,
            ScaledWeights = scaledWeights,
            TopK = topK,
            ExpFfnDim = expFfnDim,
            Dim = dim,
            Nb64Act = nb64Act,
            ActSumsStride = actSumsStride,
            UseQ8 = useQ8Down
        };
        if (useDualBusPool)
            DualBusCpuMoePool.ParallelFor(dim, &MoeCpuDownWorker, (nint)(&downCtx), minItemsPerWorker: 16, maxWorkers: dualBusMaxThreads);
        else
            GlacierCpuPool.ParallelFor(dim, &MoeCpuDownWorker, (nint)(&downCtx), minItemsPerWorker: 16);
    }

    /// <summary>
    /// Multiplies a quantized matrix W [nRows, nCols] by a batch of vectors xBatch [batchSize, nCols]
    /// producing yBatch [batchSize, nRows].
    /// Weights are streamed from memory once and reused across all vectors in the batch.
    /// </summary>
    public static void MatMulBatch(
        GgufType type,
        byte* weightData,
        float* xBatch,
        float* yBatch,
        int nCols,
        int nRows,
        int batchSize,
        float* xSumsBatch = null)
    {
        if (GgufTypes.IsTrellis(type))
        {
            if (TrellisWeightRegistry.TryGetBanded(weightData, out var banded) && banded != null)
            {
                TrellisKernels.MatMulBatchBanded(banded, xBatch, yBatch, batchSize);
                return;
            }
            if (!TrellisWeightRegistry.TryGet(weightData, out var trellis) || trellis == null)
                throw new InvalidOperationException($"NariQ trellis weight ({type}) was not registered in TrellisWeightRegistry.");
            TrellisKernels.MatMulBatch(trellis, xBatch, yBatch, batchSize);
            return;
        }
        if (RepackedWeightRegistry.HasEntries && RepackedWeightRegistry.TryGet(weightData, out var repacked) && repacked != null)
        {
            RepackedWeightKernels.MatMulBatch(repacked, xBatch, yBatch, batchSize);
            return;
        }

        Debug.Assert(nCols > 0 && (type is GgufType.F32 or GgufType.F16 or GgufType.BF16 || nCols % 32 == 0), $"Matrix columns ({nCols}) must be a positive multiple of 32 for quantized SIMD dispatch.");
        if (batchSize <= 0)
            return;
        if (batchSize == 1)
        {
            MatVecMul(type, weightData, xBatch, yBatch, nCols, nRows, xSumsBatch);
            return;
        }

        int rowBytes = (int)GgufTypes.GetRowBytes(type, nCols);

        if (CanUseQ8Vnni(type, nCols))
        {
            int nb64 = nCols >> 6;
            long totalQBlocks = (long)batchSize * nb64;
            BlockQ8Act64* qxBatch = (BlockQ8Act64*)NativeMemory.AlignedAlloc((nuint)(totalQBlocks * sizeof(BlockQ8Act64)), 64);
            try
            {
                var qCtx = new QuantizeBatchCtx
                {
                    XBatch = xBatch,
                    QxBatch = qxBatch,
                    NCols = nCols,
                    Nb64 = nb64
                };
                GlacierCpuPool.ParallelFor(batchSize, &QuantizeBatchWorker, (nint)(&qCtx), minItemsPerWorker: 2);

                var mCtx = new MatMulBatchQ8Ctx
                {
                    Type = type,
                    WeightData = weightData,
                    QxBatch = qxBatch,
                    YBatch = yBatch,
                    RowBytes = rowBytes,
                    NCols = nCols,
                    NRows = nRows,
                    BatchSize = batchSize,
                    Nb64 = nb64
                };
                GlacierCpuPool.ParallelFor(nRows, &MatMulBatchQ8Worker, (nint)(&mCtx), minItemsPerWorker: 4);
            }
            finally
            {
                NativeMemory.AlignedFree(qxBatch);
            }
            return;
        }

        int sumsStride = nCols / 32;
        bool allocatedSums = false;
        if (type == GgufType.Q4_K && xSumsBatch == null && nCols >= 32)
        {
            xSumsBatch = (float*)NativeMemory.AlignedAlloc((nuint)((long)batchSize * sumsStride * sizeof(float)), 64);
            allocatedSums = true;
            for (int b = 0; b < batchSize; b++)
            {
                ComputeBlockSums32(xBatch + (long)b * nCols, xSumsBatch + (long)b * sumsStride, nCols);
            }
        }

        try
        {
            var mCtx = new MatMulBatchFpCtx
            {
                Type = type,
                WeightData = weightData,
                XBatch = xBatch,
                YBatch = yBatch,
                XSumsBatch = xSumsBatch,
                RowBytes = rowBytes,
                NCols = nCols,
                NRows = nRows,
                BatchSize = batchSize,
                SumsStride = sumsStride
            };
            GlacierCpuPool.ParallelFor(nRows, &MatMulBatchFpWorker, (nint)(&mCtx), minItemsPerWorker: 4);
        }
        finally
        {
            if (allocatedSums && xSumsBatch != null)
            {
                NativeMemory.AlignedFree(xSumsBatch);
            }
        }
    }

    private struct QuantizeBatchCtx
    {
        public float* XBatch;
        public BlockQ8Act64* QxBatch;
        public int NCols;
        public int Nb64;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeBatchWorker(int startTok, int endTok, nint ctxPtr)
    {
        var ctx = *(QuantizeBatchCtx*)ctxPtr;
        for (int b = startTok; b < endTok; b++)
        {
            QuantizeQ8Act64(ctx.XBatch + (long)b * ctx.NCols, ctx.QxBatch + (long)b * ctx.Nb64, ctx.NCols);
        }
    }

    private struct MatMulBatchQ8Ctx
    {
        public GgufType Type;
        public byte* WeightData;
        public BlockQ8Act64* QxBatch;
        public float* YBatch;
        public int RowBytes;
        public int NCols;
        public int NRows;
        public int BatchSize;
        public int Nb64;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MatMulBatchQ8Worker(int startRow, int endRow, nint ctxPtr)
    {
        var ctx = *(MatMulBatchQ8Ctx*)ctxPtr;
        int nCols = ctx.NCols;
        int nRows = ctx.NRows;
        int batchSize = ctx.BatchSize;
        int nb64 = ctx.Nb64;

        for (int r = startRow; r < endRow; r++)
        {
            byte* rowPtr = ctx.WeightData + (long)r * ctx.RowBytes;
            int b = 0;
            for (; b <= batchSize - 4; b += 4)
            {
                ComputeDot4BatchQ8(
                    ctx.Type,
                    rowPtr,
                    ctx.QxBatch + (long)(b + 0) * nb64,
                    ctx.QxBatch + (long)(b + 1) * nb64,
                    ctx.QxBatch + (long)(b + 2) * nb64,
                    ctx.QxBatch + (long)(b + 3) * nb64,
                    nCols,
                    out float y0, out float y1, out float y2, out float y3);

                ctx.YBatch[(long)(b + 0) * nRows + r] = y0;
                ctx.YBatch[(long)(b + 1) * nRows + r] = y1;
                ctx.YBatch[(long)(b + 2) * nRows + r] = y2;
                ctx.YBatch[(long)(b + 3) * nRows + r] = y3;
            }
            for (; b < batchSize; b++)
            {
                ctx.YBatch[(long)b * nRows + r] = ComputeDotQ8(ctx.Type, rowPtr, ctx.QxBatch + (long)b * nb64, nCols);
            }
        }
    }

    private struct MatMulBatchFpCtx
    {
        public GgufType Type;
        public byte* WeightData;
        public float* XBatch;
        public float* YBatch;
        public float* XSumsBatch;
        public int RowBytes;
        public int NCols;
        public int NRows;
        public int BatchSize;
        public int SumsStride;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MatMulBatchFpWorker(int startRow, int endRow, nint ctxPtr)
    {
        var ctx = *(MatMulBatchFpCtx*)ctxPtr;
        MatMulBatchRowRange(
            ctx.Type,
            ctx.WeightData,
            ctx.XBatch,
            ctx.YBatch,
            ctx.XSumsBatch,
            ctx.RowBytes,
            ctx.NCols,
            ctx.NRows,
            ctx.BatchSize,
            ctx.SumsStride,
            startRow,
            endRow);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MatMulBatchRowRange(
        GgufType type,
        byte* weightData,
        float* xBatch,
        float* yBatch,
        float* xSumsBatch,
        int rowBytes,
        int nCols,
        int nRows,
        int batchSize,
        int sumsStride,
        int startRow,
        int endRow)
    {
        for (int r = startRow; r < endRow; r++)
        {
            byte* rowPtr = weightData + (long)r * rowBytes;
            int b = 0;

            if (batchSize >= 4 && SupportsTiled4(type))
            {
                for (; b <= batchSize - 4; b += 4)
                {
                    float* x0 = xBatch + (long)(b + 0) * nCols;
                    float* x1 = xBatch + (long)(b + 1) * nCols;
                    float* x2 = xBatch + (long)(b + 2) * nCols;
                    float* x3 = xBatch + (long)(b + 3) * nCols;
                    float* s0 = xSumsBatch != null ? xSumsBatch + (long)(b + 0) * sumsStride : null;
                    float* s1 = xSumsBatch != null ? xSumsBatch + (long)(b + 1) * sumsStride : null;
                    float* s2 = xSumsBatch != null ? xSumsBatch + (long)(b + 2) * sumsStride : null;
                    float* s3 = xSumsBatch != null ? xSumsBatch + (long)(b + 3) * sumsStride : null;

                    ComputeDot4(
                        type, rowPtr, x0, x1, x2, x3, s0, s1, s2, s3, nCols,
                        out float y0, out float y1, out float y2, out float y3);

                    yBatch[(long)(b + 0) * nRows + r] = y0;
                    yBatch[(long)(b + 1) * nRows + r] = y1;
                    yBatch[(long)(b + 2) * nRows + r] = y2;
                    yBatch[(long)(b + 3) * nRows + r] = y3;
                }
            }

            for (; b < batchSize; b++)
            {
                float* x = xBatch + (long)b * nCols;
                float* xSums = xSumsBatch != null ? xSumsBatch + (long)b * sumsStride : null;
                yBatch[(long)b * nRows + r] = ComputeDot(type, rowPtr, x, xSums, nCols);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool SupportsTiled4(GgufType type) =>
        type is GgufType.Q4_K or GgufType.Q6_K or GgufType.Q8_0 or GgufType.Q4_0 or GgufType.Q2_0 or GgufType.GgmlQ2_0 or GgufType.F16 or GgufType.F32;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ComputeDot4(
        GgufType type,
        byte* rowPtr,
        float* x0, float* x1, float* x2, float* x3,
        float* s0, float* s1, float* s2, float* s3,
        int nCols,
        out float y0, out float y1, out float y2, out float y3)
    {
        switch (type)
        {
            case GgufType.Q4_K:
                VecDot4Q4_K((BlockQ4_K*)rowPtr, x0, x1, x2, x3, s0, s1, s2, s3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q6_K:
                VecDot4Q6_K((BlockQ6_K*)rowPtr, x0, x1, x2, x3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q8_0:
                VecDot4Q8_0((BlockQ8_0*)rowPtr, x0, x1, x2, x3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q4_0:
                VecDot4Q4_0((BlockQ4_0*)rowPtr, x0, x1, x2, x3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.Q2_0:
                VecDot4Q2_0((BlockQ2_0*)rowPtr, x0, x1, x2, x3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.GgmlQ2_0:
                VecDot4GgmlQ2_0((BlockGgmlQ2_0*)rowPtr, x0, x1, x2, x3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.F16:
                VecDot4F16((Half*)rowPtr, x0, x1, x2, x3, nCols, out y0, out y1, out y2, out y3);
                break;
            case GgufType.F32:
                VecDot4F32((float*)rowPtr, x0, x1, x2, x3, nCols, out y0, out y1, out y2, out y3);
                break;
            default:
                y0 = ComputeDot(type, rowPtr, x0, s0, nCols);
                y1 = ComputeDot(type, rowPtr, x1, s1, nCols);
                y2 = ComputeDot(type, rowPtr, x2, s2, nCols);
                y3 = ComputeDot(type, rowPtr, x3, s3, nCols);
                break;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VecDot4F32(
        float* w, float* x0, float* x1, float* x2, float* x3, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        int c = 0;
        float r0 = 0f, r1 = 0f, r2 = 0f, r3 = 0f;
        if (Vector512.IsHardwareAccelerated)
        {
            var a0 = Vector512<float>.Zero;
            var a1 = Vector512<float>.Zero;
            var a2 = Vector512<float>.Zero;
            var a3 = Vector512<float>.Zero;
            for (; c <= k - 16; c += 16)
            {
                var vw = Vector512.Load(w + c);
                a0 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(x0 + c), a0);
                a1 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(x1 + c), a1);
                a2 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(x2 + c), a2);
                a3 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(x3 + c), a3);
            }
            r0 = Vector512.Sum(a0);
            r1 = Vector512.Sum(a1);
            r2 = Vector512.Sum(a2);
            r3 = Vector512.Sum(a3);
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            var a0 = Vector256<float>.Zero;
            var a1 = Vector256<float>.Zero;
            var a2 = Vector256<float>.Zero;
            var a3 = Vector256<float>.Zero;
            for (; c <= k - 8; c += 8)
            {
                var vw = Vector256.Load(w + c);
                a0 += vw * Vector256.Load(x0 + c);
                a1 += vw * Vector256.Load(x1 + c);
                a2 += vw * Vector256.Load(x2 + c);
                a3 += vw * Vector256.Load(x3 + c);
            }
            r0 = Vector256.Sum(a0);
            r1 = Vector256.Sum(a1);
            r2 = Vector256.Sum(a2);
            r3 = Vector256.Sum(a3);
        }
        for (; c < k; c++)
        {
            float wv = w[c];
            r0 += wv * x0[c];
            r1 += wv * x1[c];
            r2 += wv * x2[c];
            r3 += wv * x3[c];
        }
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VecDot4F16(
        Half* w, float* x0, float* x1, float* x2, float* x3, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        int c = 0;
        float r0 = 0f, r1 = 0f, r2 = 0f, r3 = 0f;
        if (Vector256.IsHardwareAccelerated)
        {
            var a0 = Vector256<float>.Zero;
            var a1 = Vector256<float>.Zero;
            var a2 = Vector256<float>.Zero;
            var a3 = Vector256<float>.Zero;
            for (; c <= k - 8; c += 8)
            {
                var vw = Vector256.Create(
                    (float)w[c + 0], (float)w[c + 1], (float)w[c + 2], (float)w[c + 3],
                    (float)w[c + 4], (float)w[c + 5], (float)w[c + 6], (float)w[c + 7]);
                a0 = Fma.IsSupported ? Fma.MultiplyAdd(vw, Vector256.Load(x0 + c), a0) : a0 + vw * Vector256.Load(x0 + c);
                a1 = Fma.IsSupported ? Fma.MultiplyAdd(vw, Vector256.Load(x1 + c), a1) : a1 + vw * Vector256.Load(x1 + c);
                a2 = Fma.IsSupported ? Fma.MultiplyAdd(vw, Vector256.Load(x2 + c), a2) : a2 + vw * Vector256.Load(x2 + c);
                a3 = Fma.IsSupported ? Fma.MultiplyAdd(vw, Vector256.Load(x3 + c), a3) : a3 + vw * Vector256.Load(x3 + c);
            }
            r0 = Vector256.Sum(a0);
            r1 = Vector256.Sum(a1);
            r2 = Vector256.Sum(a2);
            r3 = Vector256.Sum(a3);
        }
        for (; c < k; c++)
        {
            float wv = (float)w[c];
            r0 += wv * x0[c];
            r1 += wv * x1[c];
            r2 += wv * x2[c];
            r3 += wv * x3[c];
        }
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VecDot4Q8_0(
        BlockQ8_0* row, float* x0, float* x1, float* x2, float* x3, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        int nb = k / QK8_0;
        float r0 = 0f, r1 = 0f, r2 = 0f, r3 = 0f;
        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            sbyte* q = row[i].Qs;
            float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

            if (Vector512.IsHardwareAccelerated)
            {
                var q32 = Vector256.Load(q);
                var vq0 = WidenSByteToFloat512(q32.GetLower());
                var vq1 = WidenSByteToFloat512(q32.GetUpper());
                b0 = Vector512.Sum(Vector512.FusedMultiplyAdd(vq0, Vector512.Load(x0), vq1 * Vector512.Load(x0 + 16)));
                b1 = Vector512.Sum(Vector512.FusedMultiplyAdd(vq0, Vector512.Load(x1), vq1 * Vector512.Load(x1 + 16)));
                b2 = Vector512.Sum(Vector512.FusedMultiplyAdd(vq0, Vector512.Load(x2), vq1 * Vector512.Load(x2 + 16)));
                b3 = Vector512.Sum(Vector512.FusedMultiplyAdd(vq0, Vector512.Load(x3), vq1 * Vector512.Load(x3 + 16)));
            }
            else if (Avx2.IsSupported)
            {
                var a0 = Vector256<float>.Zero;
                var a1 = Vector256<float>.Zero;
                var a2 = Vector256<float>.Zero;
                var a3 = Vector256<float>.Zero;
                for (int l = 0; l < 32; l += 8)
                {
                    var vq = Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(Vector128.CreateScalar(*(ulong*)(q + l)).As<ulong, sbyte>()));
                    a0 = Fma.IsSupported ? Fma.MultiplyAdd(vq, Vector256.Load(x0 + l), a0) : a0 + vq * Vector256.Load(x0 + l);
                    a1 = Fma.IsSupported ? Fma.MultiplyAdd(vq, Vector256.Load(x1 + l), a1) : a1 + vq * Vector256.Load(x1 + l);
                    a2 = Fma.IsSupported ? Fma.MultiplyAdd(vq, Vector256.Load(x2 + l), a2) : a2 + vq * Vector256.Load(x2 + l);
                    a3 = Fma.IsSupported ? Fma.MultiplyAdd(vq, Vector256.Load(x3 + l), a3) : a3 + vq * Vector256.Load(x3 + l);
                }
                b0 = Vector256.Sum(a0);
                b1 = Vector256.Sum(a1);
                b2 = Vector256.Sum(a2);
                b3 = Vector256.Sum(a3);
            }
            else
            {
                for (int l = 0; l < 32; l++)
                {
                    float qv = q[l];
                    b0 += qv * x0[l];
                    b1 += qv * x1[l];
                    b2 += qv * x2[l];
                    b3 += qv * x3[l];
                }
            }

            r0 += d * b0;
            r1 += d * b1;
            r2 += d * b2;
            r3 += d * b3;
            x0 += 32; x1 += 32; x2 += 32; x3 += 32;
        }
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VecDot4Q4_0(
        BlockQ4_0* row, float* x0, float* x1, float* x2, float* x3, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        int nb = k / QK4_0;
        float r0 = 0f, r1 = 0f, r2 = 0f, r3 = 0f;
        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            byte* q = row[i].Qs;
            float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

            if (Vector512.IsHardwareAccelerated)
            {
                var raw = Vector128.Load(q);
                var mask0F = Vector128.Create((byte)0x0F);
                var v8 = Vector512.Create(8.0f);
                var vqLo = WidenUInt8ToFloat512(raw & mask0F) - v8;
                var vqHi = WidenUInt8ToFloat512(Vector128.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask0F) - v8;

                b0 = Vector512.Sum(Vector512.FusedMultiplyAdd(vqLo, Vector512.Load(x0), vqHi * Vector512.Load(x0 + 16)));
                b1 = Vector512.Sum(Vector512.FusedMultiplyAdd(vqLo, Vector512.Load(x1), vqHi * Vector512.Load(x1 + 16)));
                b2 = Vector512.Sum(Vector512.FusedMultiplyAdd(vqLo, Vector512.Load(x2), vqHi * Vector512.Load(x2 + 16)));
                b3 = Vector512.Sum(Vector512.FusedMultiplyAdd(vqLo, Vector512.Load(x3), vqHi * Vector512.Load(x3 + 16)));
            }
            else
            {
                for (int l = 0; l < 16; l++)
                {
                    float qLo = (q[l] & 0x0F) - 8;
                    float qHi = (q[l] >> 4) - 8;
                    b0 += qLo * x0[l] + qHi * x0[l + 16];
                    b1 += qLo * x1[l] + qHi * x1[l + 16];
                    b2 += qLo * x2[l] + qHi * x2[l + 16];
                    b3 += qLo * x3[l] + qHi * x3[l + 16];
                }
            }

            r0 += d * b0;
            r1 += d * b1;
            r2 += d * b2;
            r3 += d * b3;
            x0 += 32; x1 += 32; x2 += 32; x3 += 32;
        }
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VecDot4Q2_0(
        BlockQ2_0* row, float* x0, float* x1, float* x2, float* x3, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        int nb = k / QK2_0;
        float r0 = 0f, r1 = 0f, r2 = 0f, r3 = 0f;
        var mask03 = Vector128.Create((byte)0x03);
        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            float m = (float)row[i].Min;
            if (Vector512.IsHardwareAccelerated)
            {
                var raw = Vector128.Load(row[i].Qs);
                var q0 = WidenUInt8ToFloat512(raw & mask03);
                var q1 = WidenUInt8ToFloat512(Vector128.ShiftRightLogical(raw.AsUInt16(), 2).AsByte() & mask03);
                var q2 = WidenUInt8ToFloat512(Vector128.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask03);
                var q3 = WidenUInt8ToFloat512(Vector128.ShiftRightLogical(raw.AsUInt16(), 6).AsByte() & mask03);

                var vx00 = Vector512.Load(x0 + 0); var vx01 = Vector512.Load(x0 + 16); var vx02 = Vector512.Load(x0 + 32); var vx03 = Vector512.Load(x0 + 48);
                var vx10 = Vector512.Load(x1 + 0); var vx11 = Vector512.Load(x1 + 16); var vx12 = Vector512.Load(x1 + 32); var vx13 = Vector512.Load(x1 + 48);
                var vx20 = Vector512.Load(x2 + 0); var vx21 = Vector512.Load(x2 + 16); var vx22 = Vector512.Load(x2 + 32); var vx23 = Vector512.Load(x2 + 48);
                var vx30 = Vector512.Load(x3 + 0); var vx31 = Vector512.Load(x3 + 16); var vx32 = Vector512.Load(x3 + 32); var vx33 = Vector512.Load(x3 + 48);

                r0 += d * Vector512.Sum(Vector512.FusedMultiplyAdd(vx00, q0, Vector512.FusedMultiplyAdd(vx01, q1, Vector512.FusedMultiplyAdd(vx02, q2, vx03 * q3)))) + m * Vector512.Sum((vx00 + vx01) + (vx02 + vx03));
                r1 += d * Vector512.Sum(Vector512.FusedMultiplyAdd(vx10, q0, Vector512.FusedMultiplyAdd(vx11, q1, Vector512.FusedMultiplyAdd(vx12, q2, vx13 * q3)))) + m * Vector512.Sum((vx10 + vx11) + (vx12 + vx13));
                r2 += d * Vector512.Sum(Vector512.FusedMultiplyAdd(vx20, q0, Vector512.FusedMultiplyAdd(vx21, q1, Vector512.FusedMultiplyAdd(vx22, q2, vx23 * q3)))) + m * Vector512.Sum((vx20 + vx21) + (vx22 + vx23));
                r3 += d * Vector512.Sum(Vector512.FusedMultiplyAdd(vx30, q0, Vector512.FusedMultiplyAdd(vx31, q1, Vector512.FusedMultiplyAdd(vx32, q2, vx33 * q3)))) + m * Vector512.Sum((vx30 + vx31) + (vx32 + vx33));
            }
            else
            {
                r0 += VecDotQ2_0(row + i, x0, QK2_0);
                r1 += VecDotQ2_0(row + i, x1, QK2_0);
                r2 += VecDotQ2_0(row + i, x2, QK2_0);
                r3 += VecDotQ2_0(row + i, x3, QK2_0);
            }
            x0 += QK2_0; x1 += QK2_0; x2 += QK2_0; x3 += QK2_0;
        }
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VecDot4GgmlQ2_0(
        BlockGgmlQ2_0* row, float* x0, float* x1, float* x2, float* x3, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        int nb = k / QK2_0;
        float r0 = 0f, r1 = 0f, r2 = 0f, r3 = 0f;
        var mask03 = Vector128.Create((byte)0x03);
        var vOne = Vector512.Create(1.0f);
        for (int i = 0; i < nb; i++)
        {
            if (Vector512.IsHardwareAccelerated && Sse2.IsSupported)
            {
                float d = (float)row[i].Delta;
                var raw = Vector128.Load(row[i].Qs);
                var c0 = raw & mask03;
                var c1 = Vector128.ShiftRightLogical(raw.AsUInt16(), 2).AsByte() & mask03;
                var c2 = Vector128.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask03;
                var c3 = Vector128.ShiftRightLogical(raw.AsUInt16(), 6).AsByte() & mask03;
                var d01Lo = Sse2.UnpackLow(c0, c1).AsUInt16();
                var d23Lo = Sse2.UnpackLow(c2, c3).AsUInt16();
                var d01Hi = Sse2.UnpackHigh(c0, c1).AsUInt16();
                var d23Hi = Sse2.UnpackHigh(c2, c3).AsUInt16();

                var q0 = WidenUInt8ToFloat512(Sse2.UnpackLow(d01Lo, d23Lo).AsByte()) - vOne;
                var q1 = WidenUInt8ToFloat512(Sse2.UnpackHigh(d01Lo, d23Lo).AsByte()) - vOne;
                var q2 = WidenUInt8ToFloat512(Sse2.UnpackLow(d01Hi, d23Hi).AsByte()) - vOne;
                var q3 = WidenUInt8ToFloat512(Sse2.UnpackHigh(d01Hi, d23Hi).AsByte()) - vOne;

                r0 += d * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x0 + 0), q0, Vector512.FusedMultiplyAdd(Vector512.Load(x0 + 16), q1, Vector512.FusedMultiplyAdd(Vector512.Load(x0 + 32), q2, Vector512.Load(x0 + 48) * q3))));
                r1 += d * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x1 + 0), q0, Vector512.FusedMultiplyAdd(Vector512.Load(x1 + 16), q1, Vector512.FusedMultiplyAdd(Vector512.Load(x1 + 32), q2, Vector512.Load(x1 + 48) * q3))));
                r2 += d * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x2 + 0), q0, Vector512.FusedMultiplyAdd(Vector512.Load(x2 + 16), q1, Vector512.FusedMultiplyAdd(Vector512.Load(x2 + 32), q2, Vector512.Load(x2 + 48) * q3))));
                r3 += d * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x3 + 0), q0, Vector512.FusedMultiplyAdd(Vector512.Load(x3 + 16), q1, Vector512.FusedMultiplyAdd(Vector512.Load(x3 + 32), q2, Vector512.Load(x3 + 48) * q3))));
            }
            else
            {
                r0 += VecDotGgmlQ2_0(row + i, x0, QK2_0);
                r1 += VecDotGgmlQ2_0(row + i, x1, QK2_0);
                r2 += VecDotGgmlQ2_0(row + i, x2, QK2_0);
                r3 += VecDotGgmlQ2_0(row + i, x3, QK2_0);
            }
            x0 += QK2_0; x1 += QK2_0; x2 += QK2_0; x3 += QK2_0;
        }
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VecDot4Q4_K(
        BlockQ4_K* row,
        float* x0, float* x1, float* x2, float* x3,
        float* xSums0, float* xSums1, float* xSums2, float* xSums3,
        int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        int nb = k / QK_K;
        float r0 = 0f, r1 = 0f, r2 = 0f, r3 = 0f;
        int sumIdx = 0;

        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            float min = (float)row[i].DeltaMin;
            byte* scales = row[i].Scales;
            byte* q = row[i].Qs;

            int isIdx = 0;
            for (int j = 0; j < QK_K; j += 64)
            {
                byte sc0, m0, sc1, m1Val;
                if (isIdx < 4)
                {
                    sc0 = (byte)(scales[isIdx] & 63);
                    m0 = (byte)(scales[isIdx + 4] & 63);
                    sc1 = (byte)(scales[isIdx + 1] & 63);
                    m1Val = (byte)(scales[isIdx + 5] & 63);
                }
                else
                {
                    sc0 = (byte)((scales[isIdx + 4] & 0x0F) | ((scales[isIdx - 4] >> 6) << 4));
                    m0 = (byte)((scales[isIdx + 4] >> 4) | ((scales[isIdx] >> 6) << 4));
                    sc1 = (byte)((scales[isIdx + 5] & 0x0F) | ((scales[isIdx - 3] >> 6) << 4));
                    m1Val = (byte)((scales[isIdx + 5] >> 4) | ((scales[isIdx + 1] >> 6) << 4));
                }

                float d1 = d * sc0;
                float m1 = min * m0;
                float d2 = d * sc1;
                float m2 = min * m1Val;

                if (Vector512.IsHardwareAccelerated)
                {
                    var raw32 = Vector256.Load(q);
                    var mask15 = Vector256.Create((byte)0x0F);
                    var lo32 = raw32 & mask15;
                    var hi32 = Vector256.ShiftRightLogical(raw32.AsUInt16(), 4).AsByte() & mask15;

                    var vqLo0 = WidenUInt8ToFloat512(lo32.GetLower());
                    var vqLo1 = WidenUInt8ToFloat512(lo32.GetUpper());
                    int sLo = sumIdx++;
                    r0 += d1 * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x0), vqLo0, Vector512.Load(x0 + 16) * vqLo1)) - m1 * (xSums0 != null ? xSums0[sLo] : ComputeChunk32Sum(x0));
                    r1 += d1 * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x1), vqLo0, Vector512.Load(x1 + 16) * vqLo1)) - m1 * (xSums1 != null ? xSums1[sLo] : ComputeChunk32Sum(x1));
                    r2 += d1 * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x2), vqLo0, Vector512.Load(x2 + 16) * vqLo1)) - m1 * (xSums2 != null ? xSums2[sLo] : ComputeChunk32Sum(x2));
                    r3 += d1 * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x3), vqLo0, Vector512.Load(x3 + 16) * vqLo1)) - m1 * (xSums3 != null ? xSums3[sLo] : ComputeChunk32Sum(x3));
                    x0 += 32; x1 += 32; x2 += 32; x3 += 32;

                    var vqHi0 = WidenUInt8ToFloat512(hi32.GetLower());
                    var vqHi1 = WidenUInt8ToFloat512(hi32.GetUpper());
                    int sHi = sumIdx++;
                    r0 += d2 * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x0), vqHi0, Vector512.Load(x0 + 16) * vqHi1)) - m2 * (xSums0 != null ? xSums0[sHi] : ComputeChunk32Sum(x0));
                    r1 += d2 * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x1), vqHi0, Vector512.Load(x1 + 16) * vqHi1)) - m2 * (xSums1 != null ? xSums1[sHi] : ComputeChunk32Sum(x1));
                    r2 += d2 * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x2), vqHi0, Vector512.Load(x2 + 16) * vqHi1)) - m2 * (xSums2 != null ? xSums2[sHi] : ComputeChunk32Sum(x2));
                    r3 += d2 * Vector512.Sum(Vector512.FusedMultiplyAdd(Vector512.Load(x3), vqHi0, Vector512.Load(x3 + 16) * vqHi1)) - m2 * (xSums3 != null ? xSums3[sHi] : ComputeChunk32Sum(x3));
                    x0 += 32; x1 += 32; x2 += 32; x3 += 32;
                }
                else
                {
                    float ss0 = 0f, ss1 = 0f, ss2 = 0f, ss3 = 0f;
                    for (int l = 0; l < 32; l++)
                    {
                        float qv = q[l] & 0x0F;
                        ss0 += qv * x0[l];
                        ss1 += qv * x1[l];
                        ss2 += qv * x2[l];
                        ss3 += qv * x3[l];
                    }
                    int sLo = sumIdx++;
                    r0 += d1 * ss0 - m1 * (xSums0 != null ? xSums0[sLo] : ComputeChunk32Sum(x0));
                    r1 += d1 * ss1 - m1 * (xSums1 != null ? xSums1[sLo] : ComputeChunk32Sum(x1));
                    r2 += d1 * ss2 - m1 * (xSums2 != null ? xSums2[sLo] : ComputeChunk32Sum(x2));
                    r3 += d1 * ss3 - m1 * (xSums3 != null ? xSums3[sLo] : ComputeChunk32Sum(x3));
                    x0 += 32; x1 += 32; x2 += 32; x3 += 32;

                    ss0 = 0f; ss1 = 0f; ss2 = 0f; ss3 = 0f;
                    for (int l = 0; l < 32; l++)
                    {
                        float qv = q[l] >> 4;
                        ss0 += qv * x0[l];
                        ss1 += qv * x1[l];
                        ss2 += qv * x2[l];
                        ss3 += qv * x3[l];
                    }
                    int sHi = sumIdx++;
                    r0 += d2 * ss0 - m2 * (xSums0 != null ? xSums0[sHi] : ComputeChunk32Sum(x0));
                    r1 += d2 * ss1 - m2 * (xSums1 != null ? xSums1[sHi] : ComputeChunk32Sum(x1));
                    r2 += d2 * ss2 - m2 * (xSums2 != null ? xSums2[sHi] : ComputeChunk32Sum(x2));
                    r3 += d2 * ss3 - m2 * (xSums3 != null ? xSums3[sHi] : ComputeChunk32Sum(x3));
                    x0 += 32; x1 += 32; x2 += 32; x3 += 32;
                }

                q += 32;
                isIdx += 2;
            }
        }
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VecDot4Q6_K(
        BlockQ6_K* row, float* x0, float* x1, float* x2, float* x3, int k,
        out float y0, out float y1, out float y2, out float y3)
    {
        int nb = k / QK_K;
        float r0 = 0f, r1 = 0f, r2 = 0f, r3 = 0f;

        for (int i = 0; i < nb; i++)
        {
            float d = (float)row[i].Delta;
            byte* ql = row[i].Ql;
            byte* qh = row[i].Qh;
            sbyte* sc = row[i].Scales;

            for (int n = 0; n < QK_K; n += 128)
            {
                if (Vector512.IsHardwareAccelerated)
                {
                    var ql0 = Vector256.Load(ql);
                    var ql1 = Vector256.Load(ql + 32);
                    var qh0 = Vector256.Load(qh);
                    var mask0F = Vector256.Create((byte)0x0F);
                    var mask03 = Vector256.Create((byte)0x03);
                    var v32 = Vector512.Create(32.0f);

                    var q1Bytes = (ql0 & mask0F) | ((qh0 & mask03) << 4);
                    var q2Bytes = (ql1 & mask0F) | ((Vector256.ShiftRightLogical(qh0.AsUInt16(), 2).AsByte() & mask03) << 4);
                    var q3Bytes = (Vector256.ShiftRightLogical(ql0.AsUInt16(), 4).AsByte() & mask0F) | ((Vector256.ShiftRightLogical(qh0.AsUInt16(), 4).AsByte() & mask03) << 4);
                    var q4Bytes = (Vector256.ShiftRightLogical(ql1.AsUInt16(), 4).AsByte() & mask0F) | ((Vector256.ShiftRightLogical(qh0.AsUInt16(), 6).AsByte() & mask03) << 4);

                    var vq1a = WidenUInt8ToFloat512(q1Bytes.GetLower()) - v32;
                    var vq1b = WidenUInt8ToFloat512(q1Bytes.GetUpper()) - v32;
                    var vq2a = WidenUInt8ToFloat512(q2Bytes.GetLower()) - v32;
                    var vq2b = WidenUInt8ToFloat512(q2Bytes.GetUpper()) - v32;
                    var vq3a = WidenUInt8ToFloat512(q3Bytes.GetLower()) - v32;
                    var vq3b = WidenUInt8ToFloat512(q3Bytes.GetUpper()) - v32;
                    var vq4a = WidenUInt8ToFloat512(q4Bytes.GetLower()) - v32;
                    var vq4b = WidenUInt8ToFloat512(q4Bytes.GetUpper()) - v32;

                    float ds0 = d * sc[0], ds1 = d * sc[1], ds2 = d * sc[2], ds3 = d * sc[3];
                    float ds4 = d * sc[4], ds5 = d * sc[5], ds6 = d * sc[6], ds7 = d * sc[7];

                    r0 += ds0 * Vector512.Sum(Vector512.Load(x0 + 0) * vq1a) + ds1 * Vector512.Sum(Vector512.Load(x0 + 16) * vq1b)
                        + ds2 * Vector512.Sum(Vector512.Load(x0 + 32) * vq2a) + ds3 * Vector512.Sum(Vector512.Load(x0 + 48) * vq2b)
                        + ds4 * Vector512.Sum(Vector512.Load(x0 + 64) * vq3a) + ds5 * Vector512.Sum(Vector512.Load(x0 + 80) * vq3b)
                        + ds6 * Vector512.Sum(Vector512.Load(x0 + 96) * vq4a) + ds7 * Vector512.Sum(Vector512.Load(x0 + 112) * vq4b);

                    r1 += ds0 * Vector512.Sum(Vector512.Load(x1 + 0) * vq1a) + ds1 * Vector512.Sum(Vector512.Load(x1 + 16) * vq1b)
                        + ds2 * Vector512.Sum(Vector512.Load(x1 + 32) * vq2a) + ds3 * Vector512.Sum(Vector512.Load(x1 + 48) * vq2b)
                        + ds4 * Vector512.Sum(Vector512.Load(x1 + 64) * vq3a) + ds5 * Vector512.Sum(Vector512.Load(x1 + 80) * vq3b)
                        + ds6 * Vector512.Sum(Vector512.Load(x1 + 96) * vq4a) + ds7 * Vector512.Sum(Vector512.Load(x1 + 112) * vq4b);

                    r2 += ds0 * Vector512.Sum(Vector512.Load(x2 + 0) * vq1a) + ds1 * Vector512.Sum(Vector512.Load(x2 + 16) * vq1b)
                        + ds2 * Vector512.Sum(Vector512.Load(x2 + 32) * vq2a) + ds3 * Vector512.Sum(Vector512.Load(x2 + 48) * vq2b)
                        + ds4 * Vector512.Sum(Vector512.Load(x2 + 64) * vq3a) + ds5 * Vector512.Sum(Vector512.Load(x2 + 80) * vq3b)
                        + ds6 * Vector512.Sum(Vector512.Load(x2 + 96) * vq4a) + ds7 * Vector512.Sum(Vector512.Load(x2 + 112) * vq4b);

                    r3 += ds0 * Vector512.Sum(Vector512.Load(x3 + 0) * vq1a) + ds1 * Vector512.Sum(Vector512.Load(x3 + 16) * vq1b)
                        + ds2 * Vector512.Sum(Vector512.Load(x3 + 32) * vq2a) + ds3 * Vector512.Sum(Vector512.Load(x3 + 48) * vq2b)
                        + ds4 * Vector512.Sum(Vector512.Load(x3 + 64) * vq3a) + ds5 * Vector512.Sum(Vector512.Load(x3 + 80) * vq3b)
                        + ds6 * Vector512.Sum(Vector512.Load(x3 + 96) * vq4a) + ds7 * Vector512.Sum(Vector512.Load(x3 + 112) * vq4b);
                }
                else
                {
                    float s0a = 0f, s0b = 0f, s0c = 0f, s0d = 0f, s0e = 0f, s0f = 0f, s0g = 0f, s0h = 0f;
                    float s1a = 0f, s1b = 0f, s1c = 0f, s1d = 0f, s1e = 0f, s1f = 0f, s1g = 0f, s1h = 0f;
                    float s2a = 0f, s2b = 0f, s2c = 0f, s2d = 0f, s2e = 0f, s2f = 0f, s2g = 0f, s2h = 0f;
                    float s3a = 0f, s3b = 0f, s3c = 0f, s3d = 0f, s3e = 0f, s3f = 0f, s3g = 0f, s3h = 0f;
                    for (int l = 0; l < 16; l++)
                    {
                        float q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        float q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        float q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        float q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        float q1b = ((ql[l + 16] & 0x0F) | (((qh[l + 16] >> 0) & 3) << 4)) - 32;
                        float q2b = ((ql[l + 48] & 0x0F) | (((qh[l + 16] >> 2) & 3) << 4)) - 32;
                        float q3b = ((ql[l + 16] >> 4) | (((qh[l + 16] >> 4) & 3) << 4)) - 32;
                        float q4b = ((ql[l + 48] >> 4) | (((qh[l + 16] >> 6) & 3) << 4)) - 32;

                        s0a += q1 * x0[l]; s0b += q1b * x0[l + 16]; s0c += q2 * x0[l + 32]; s0d += q2b * x0[l + 48];
                        s0e += q3 * x0[l + 64]; s0f += q3b * x0[l + 80]; s0g += q4 * x0[l + 96]; s0h += q4b * x0[l + 112];

                        s1a += q1 * x1[l]; s1b += q1b * x1[l + 16]; s1c += q2 * x1[l + 32]; s1d += q2b * x1[l + 48];
                        s1e += q3 * x1[l + 64]; s1f += q3b * x1[l + 80]; s1g += q4 * x1[l + 96]; s1h += q4b * x1[l + 112];

                        s2a += q1 * x2[l]; s2b += q1b * x2[l + 16]; s2c += q2 * x2[l + 32]; s2d += q2b * x2[l + 48];
                        s2e += q3 * x2[l + 64]; s2f += q3b * x2[l + 80]; s2g += q4 * x2[l + 96]; s2h += q4b * x2[l + 112];

                        s3a += q1 * x3[l]; s3b += q1b * x3[l + 16]; s3c += q2 * x3[l + 32]; s3d += q2b * x3[l + 48];
                        s3e += q3 * x3[l + 64]; s3f += q3b * x3[l + 80]; s3g += q4 * x3[l + 96]; s3h += q4b * x3[l + 112];
                    }
                    r0 += d * (sc[0] * s0a + sc[1] * s0b + sc[2] * s0c + sc[3] * s0d + sc[4] * s0e + sc[5] * s0f + sc[6] * s0g + sc[7] * s0h);
                    r1 += d * (sc[0] * s1a + sc[1] * s1b + sc[2] * s1c + sc[3] * s1d + sc[4] * s1e + sc[5] * s1f + sc[6] * s1g + sc[7] * s1h);
                    r2 += d * (sc[0] * s2a + sc[1] * s2b + sc[2] * s2c + sc[3] * s2d + sc[4] * s2e + sc[5] * s2f + sc[6] * s2g + sc[7] * s2h);
                    r3 += d * (sc[0] * s3a + sc[1] * s3b + sc[2] * s3c + sc[3] * s3d + sc[4] * s3e + sc[5] * s3f + sc[6] * s3g + sc[7] * s3h);
                }

                x0 += 128; x1 += 128; x2 += 128; x3 += 128;
                ql += 64; qh += 32; sc += 8;
            }
        }
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float ComputeDot(GgufType type, byte* rowPtr, float* x, float* xSums, int nCols)
    {
        return type switch
        {
            GgufType.Q4_K => VecDotQ4_K((BlockQ4_K*)rowPtr, x, xSums, nCols),
            GgufType.Q6_K => VecDotQ6_K((BlockQ6_K*)rowPtr, x, nCols),
            GgufType.Q8_0 => VecDotQ8_0((BlockQ8_0*)rowPtr, x, nCols),
            GgufType.Q4_0 => VecDotQ4_0((BlockQ4_0*)rowPtr, x, nCols),
            GgufType.Q5_0 => VecDotQ5_0((BlockQ5_0*)rowPtr, x, nCols),
            GgufType.Q5_1 => VecDotQ5_1((BlockQ5_1*)rowPtr, x, nCols),
            GgufType.Q5_K => VecDotQ5_K((BlockQ5_K*)rowPtr, x, nCols),
            GgufType.Q3_K => VecDotQ3_K((BlockQ3_K*)rowPtr, x, nCols),
            GgufType.Q2_K => VecDotQ2_K((BlockQ2_K*)rowPtr, x, nCols),
            GgufType.Q2_0 => VecDotQ2_0((BlockQ2_0*)rowPtr, x, nCols),
            GgufType.MXFP4 => VecDotMXFP4((BlockMXFP4*)rowPtr, x, nCols),
            GgufType.NVFP4 => VecDotNVFP4((BlockNVFP4*)rowPtr, x, nCols),
            GgufType.GgmlQ2_0 => VecDotGgmlQ2_0((BlockGgmlQ2_0*)rowPtr, x, nCols),
            GgufType.IQ4_XS => VecDotIQ4_XS((BlockIQ4_XS*)rowPtr, x, nCols),
            GgufType.IQ4_NL => VecDotIQ4_NL((BlockIQ4_NL*)rowPtr, x, nCols),
            GgufType.IQ3_S => VecDotIQ3_S((BlockIQ3_S*)rowPtr, x, nCols),
            GgufType.IQ3_XXS => VecDotIQ3_XXS((BlockIQ3_XXS*)rowPtr, x, nCols),
            GgufType.IQ2_XXS => VecDotIQ2_XXS((BlockIQ2_XXS*)rowPtr, x, nCols),
            GgufType.IQ2_XS => VecDotIQ2_XS((BlockIQ2_XS*)rowPtr, x, nCols),
            GgufType.IQ2_S => VecDotIQ2_S((BlockIQ2_S*)rowPtr, x, nCols),
            GgufType.BF16 => VecDotBF16((ushort*)rowPtr, x, nCols),
            GgufType.F16 => VecDotF16((Half*)rowPtr, x, nCols),
            GgufType.F32 => VecDotF32((float*)rowPtr, x, nCols),
            _ => throw new NotSupportedException($"Quantization type {type} is not supported in hardware GEMV kernels.")
        };
    }

    // =========================================================================
    // Cache-Blocked AVX-512 (8x16 FMA) / AVX2 (8x8 FMA) / Scalar FP32 SGEMM NT
    // Computes C[M, N] = A[M, K] * B^T[N, K] (+ bias), with optional accumulate
    // =========================================================================

    [ThreadStatic]
    private static float[]? t_sgemmPackB;

    private static float[] GetSgemmPackB(int minElements)
    {
        var buf = t_sgemmPackB;
        if (buf == null || buf.Length < minElements)
        {
            buf = new float[minElements];
            t_sgemmPackB = buf;
        }
        return buf;
    }

    private struct SgemmNtCtx
    {
        public float* A;
        public float* B;
        public float* C;
        public float* Bias;
        public int M;
        public int N;
        public int K;
        public int Mc;
        public int Nc;
        public int Kc;
        public int NumMTiles;
        public int NumNTiles;
        public bool Accumulate;
    }

    /// <summary>
    /// Cache-blocked FP32 matrix multiplication: <c>C[M, N] = A[M, K] * B^T[N, K] (+ bias)</c>.
    /// Dispatches AVX-512 (8x16 FMA), AVX2 (8x8 FMA), Vector128 (4x4 FMA), or scalar fallback
    /// and parallelizes across <see cref="GlacierCpuPool"/> with zero steady-state heap allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SgemmNT(
        float* a,
        float* b,
        float* c,
        int m,
        int n,
        int k,
        float* bias = null,
        bool accumulate = false)
    {
        if (m <= 0 || n <= 0)
            return;

        if (k <= 0)
        {
            for (int i = 0; i < m; i++)
            {
                float* cRow = c + (nint)i * n;
                if (!accumulate)
                {
                    if (bias != null)
                        Buffer.MemoryCopy(bias, cRow, (long)n * sizeof(float), (long)n * sizeof(float));
                    else
                        new Span<float>(cRow, n).Clear();
                }
                else if (bias != null)
                {
                    for (int j = 0; j < n; j++)
                        cRow[j] += bias[j];
                }
            }
            return;
        }

        int nr = Vector512.IsHardwareAccelerated ? 16 : (Vector256.IsHardwareAccelerated ? 8 : 4);
        int workers = GlacierCpuPool.WorkerCount;
        long totalOps = (long)m * n * k;

        int mc = 64;
        int nc = (Vector512.IsHardwareAccelerated && n >= 256) ? 128 : 64;
        int kc = (k >= 256) ? 128 : Math.Max(16, k);

        // Adapt tile granularity on mid-sized matrices so all workers stay saturated.
        if (totalOps >= 65_536 && workers > 1)
        {
            int curTiles = ((m + mc - 1) / mc) * ((n + nc - 1) / nc);
            if (curTiles < workers)
            {
                if (n >= m && n > nr)
                {
                    int targetNc = ((n + workers - 1) / workers + nr - 1) & ~(nr - 1);
                    nc = Math.Clamp(targetNc, nr, nc);
                }
                curTiles = ((m + mc - 1) / mc) * ((n + nc - 1) / nc);
                if (curTiles < workers && m > 8)
                {
                    int nTiles = (n + nc - 1) / nc;
                    int wantMTiles = (workers + nTiles - 1) / nTiles;
                    int targetMc = ((m + wantMTiles - 1) / wantMTiles + 7) & ~7;
                    mc = Math.Clamp(targetMc, 8, mc);
                }
            }
        }

        int numMTiles = (m + mc - 1) / mc;
        int numNTiles = (n + nc - 1) / nc;
        int totalTiles = numMTiles * numNTiles;

        var ctx = new SgemmNtCtx
        {
            A = a,
            B = b,
            C = c,
            Bias = bias,
            M = m,
            N = n,
            K = k,
            Mc = mc,
            Nc = nc,
            Kc = kc,
            NumMTiles = numMTiles,
            NumNTiles = numNTiles,
            Accumulate = accumulate
        };

        if (totalTiles <= 1 || totalOps < 32_768 || workers <= 1)
        {
            SgemmNtTileWorker(0, totalTiles, (nint)(&ctx));
        }
        else
        {
            GlacierCpuPool.ParallelFor(totalTiles, &SgemmNtTileWorker, (nint)(&ctx), minItemsPerWorker: 1);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SgemmNtTileWorker(int startTile, int endTile, nint ctxPtr)
    {
        var ctx = *(SgemmNtCtx*)ctxPtr;
        int m = ctx.M;
        int n = ctx.N;
        int k = ctx.K;
        int mc = ctx.Mc;
        int nc = ctx.Nc;
        int kc = ctx.Kc;
        int numNTiles = ctx.NumNTiles;
        bool useAvx512 = Vector512.IsHardwareAccelerated;
        bool useAvx2 = !useAvx512 && Vector256.IsHardwareAccelerated;
        bool useVec128 = !useAvx512 && !useAvx2 && Vector128.IsHardwareAccelerated;
        int nr = useAvx512 ? 16 : (useAvx2 ? 8 : (useVec128 ? 4 : 4));

        int ncPadded = ((nc + nr - 1) / nr) * nr;
        float[] packBArr = GetSgemmPackB(kc * ncPadded);

        fixed (float* packB = packBArr)
        {
            for (int tileIdx = startTile; tileIdx < endTile; tileIdx++)
            {
                int mTile = tileIdx / numNTiles;
                int nTile = tileIdx % numNTiles;

                int i0 = mTile * mc;
                int mLen = Math.Min(mc, m - i0);
                int j0 = nTile * nc;
                int nLen = Math.Min(nc, n - j0);

                for (int p0 = 0; p0 < k; p0 += kc)
                {
                    int kLen = Math.Min(kc, k - p0);
                    bool firstK = (p0 == 0);
                    bool loadC = !firstK || ctx.Accumulate;
                    float* biasForPass = firstK ? ctx.Bias : null;

                    // Pack B[j0..j0+nLen, p0..p0+kLen] into contiguous [kLen, nr] micro-panels.
                    PackBTile(ctx.B, packB, j0, nLen, p0, kLen, k, nr);

                    int panelOffset = 0;
                    for (int jr = 0; jr < nLen; jr += nr)
                    {
                        int cols = Math.Min(nr, nLen - jr);
                        float* pBPanel = packB + panelOffset;
                        float* pBiasCol = biasForPass != null ? biasForPass + j0 + jr : null;

                        if (useAvx512)
                        {
                            ExecuteMicroPanels512(
                                ctx.A + (nint)i0 * k + p0,
                                pBPanel,
                                ctx.C + (nint)i0 * n + j0 + jr,
                                pBiasCol,
                                mLen, kLen, cols, k, n, loadC);
                        }
                        else if (useAvx2)
                        {
                            ExecuteMicroPanels256(
                                ctx.A + (nint)i0 * k + p0,
                                pBPanel,
                                ctx.C + (nint)i0 * n + j0 + jr,
                                pBiasCol,
                                mLen, kLen, cols, k, n, loadC);
                        }
                        else if (useVec128)
                        {
                            ExecuteMicroPanels128(
                                ctx.A + (nint)i0 * k + p0,
                                pBPanel,
                                ctx.C + (nint)i0 * n + j0 + jr,
                                pBiasCol,
                                mLen, kLen, cols, k, n, loadC);
                        }
                        else
                        {
                            ExecuteMicroPanelsScalar(
                                ctx.A + (nint)i0 * k + p0,
                                pBPanel,
                                ctx.C + (nint)i0 * n + j0 + jr,
                                pBiasCol,
                                mLen, kLen, cols, k, n, loadC, nr);
                        }

                        panelOffset += kLen * nr;
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackBTile(
        float* b,
        float* packB,
        int j0,
        int nLen,
        int p0,
        int kLen,
        int ldb,
        int nr)
    {
        float* dst = packB;
        for (int jr = 0; jr < nLen; jr += nr)
        {
            int cols = Math.Min(nr, nLen - jr);
            if (cols == nr)
            {
                float* bBase = b + (nint)(j0 + jr) * ldb + p0;
                for (int p = 0; p < kLen; p++)
                {
                    float* dRow = dst + (nint)p * nr;
                    for (int r = 0; r < nr; r++)
                    {
                        dRow[r] = bBase[(nint)r * ldb + p];
                    }
                }
            }
            else
            {
                float* bBase = b + (nint)(j0 + jr) * ldb + p0;
                for (int p = 0; p < kLen; p++)
                {
                    float* dRow = dst + (nint)p * nr;
                    int r = 0;
                    for (; r < cols; r++)
                    {
                        dRow[r] = bBase[(nint)r * ldb + p];
                    }
                    for (; r < nr; r++)
                    {
                        dRow[r] = 0f;
                    }
                }
            }
            dst += kLen * nr;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExecuteMicroPanels512(
        float* aBase,
        float* bPanel,
        float* cBase,
        float* biasCol,
        int mLen,
        int kLen,
        int cols,
        int lda,
        int ldc,
        bool loadC)
    {
        Vector512<float> vBias = Vector512<float>.Zero;
        if (biasCol != null)
        {
            if (cols == 16)
            {
                vBias = Vector512.Load(biasCol);
            }
            else
            {
                float* tmp = stackalloc float[16];
                for (int r = 0; r < cols; r++) tmp[r] = biasCol[r];
                for (int r = cols; r < 16; r++) tmp[r] = 0f;
                vBias = Vector512.Load(tmp);
            }
        }

        int i = 0;
        for (; i <= mLen - 8; i += 8)
        {
            float* a0 = aBase + (nint)(i + 0) * lda;
            float* a1 = a0 + lda;
            float* a2 = a1 + lda;
            float* a3 = a2 + lda;
            float* a4 = a3 + lda;
            float* a5 = a4 + lda;
            float* a6 = a5 + lda;
            float* a7 = a6 + lda;

            float* c0Ptr = cBase + (nint)(i + 0) * ldc;
            float* c1Ptr = c0Ptr + ldc;
            float* c2Ptr = c1Ptr + ldc;
            float* c3Ptr = c2Ptr + ldc;
            float* c4Ptr = c3Ptr + ldc;
            float* c5Ptr = c4Ptr + ldc;
            float* c6Ptr = c5Ptr + ldc;
            float* c7Ptr = c6Ptr + ldc;

            Vector512<float> c0, c1, c2, c3, c4, c5, c6, c7;
            if (loadC)
            {
                c0 = LoadPartial512(c0Ptr, cols) + vBias;
                c1 = LoadPartial512(c1Ptr, cols) + vBias;
                c2 = LoadPartial512(c2Ptr, cols) + vBias;
                c3 = LoadPartial512(c3Ptr, cols) + vBias;
                c4 = LoadPartial512(c4Ptr, cols) + vBias;
                c5 = LoadPartial512(c5Ptr, cols) + vBias;
                c6 = LoadPartial512(c6Ptr, cols) + vBias;
                c7 = LoadPartial512(c7Ptr, cols) + vBias;
            }
            else
            {
                c0 = vBias; c1 = vBias; c2 = vBias; c3 = vBias;
                c4 = vBias; c5 = vBias; c6 = vBias; c7 = vBias;
            }

            float* pB = bPanel;
            int p = 0;
            for (; p <= kLen - 4; p += 4)
            {
                var vb0 = Vector512.Load(pB);
                c0 = Vector512.FusedMultiplyAdd(Vector512.Create(a0[p]), vb0, c0);
                c1 = Vector512.FusedMultiplyAdd(Vector512.Create(a1[p]), vb0, c1);
                c2 = Vector512.FusedMultiplyAdd(Vector512.Create(a2[p]), vb0, c2);
                c3 = Vector512.FusedMultiplyAdd(Vector512.Create(a3[p]), vb0, c3);
                c4 = Vector512.FusedMultiplyAdd(Vector512.Create(a4[p]), vb0, c4);
                c5 = Vector512.FusedMultiplyAdd(Vector512.Create(a5[p]), vb0, c5);
                c6 = Vector512.FusedMultiplyAdd(Vector512.Create(a6[p]), vb0, c6);
                c7 = Vector512.FusedMultiplyAdd(Vector512.Create(a7[p]), vb0, c7);

                var vb1 = Vector512.Load(pB + 16);
                c0 = Vector512.FusedMultiplyAdd(Vector512.Create(a0[p + 1]), vb1, c0);
                c1 = Vector512.FusedMultiplyAdd(Vector512.Create(a1[p + 1]), vb1, c1);
                c2 = Vector512.FusedMultiplyAdd(Vector512.Create(a2[p + 1]), vb1, c2);
                c3 = Vector512.FusedMultiplyAdd(Vector512.Create(a3[p + 1]), vb1, c3);
                c4 = Vector512.FusedMultiplyAdd(Vector512.Create(a4[p + 1]), vb1, c4);
                c5 = Vector512.FusedMultiplyAdd(Vector512.Create(a5[p + 1]), vb1, c5);
                c6 = Vector512.FusedMultiplyAdd(Vector512.Create(a6[p + 1]), vb1, c6);
                c7 = Vector512.FusedMultiplyAdd(Vector512.Create(a7[p + 1]), vb1, c7);

                var vb2 = Vector512.Load(pB + 32);
                c0 = Vector512.FusedMultiplyAdd(Vector512.Create(a0[p + 2]), vb2, c0);
                c1 = Vector512.FusedMultiplyAdd(Vector512.Create(a1[p + 2]), vb2, c1);
                c2 = Vector512.FusedMultiplyAdd(Vector512.Create(a2[p + 2]), vb2, c2);
                c3 = Vector512.FusedMultiplyAdd(Vector512.Create(a3[p + 2]), vb2, c3);
                c4 = Vector512.FusedMultiplyAdd(Vector512.Create(a4[p + 2]), vb2, c4);
                c5 = Vector512.FusedMultiplyAdd(Vector512.Create(a5[p + 2]), vb2, c5);
                c6 = Vector512.FusedMultiplyAdd(Vector512.Create(a6[p + 2]), vb2, c6);
                c7 = Vector512.FusedMultiplyAdd(Vector512.Create(a7[p + 2]), vb2, c7);

                var vb3 = Vector512.Load(pB + 48);
                c0 = Vector512.FusedMultiplyAdd(Vector512.Create(a0[p + 3]), vb3, c0);
                c1 = Vector512.FusedMultiplyAdd(Vector512.Create(a1[p + 3]), vb3, c1);
                c2 = Vector512.FusedMultiplyAdd(Vector512.Create(a2[p + 3]), vb3, c2);
                c3 = Vector512.FusedMultiplyAdd(Vector512.Create(a3[p + 3]), vb3, c3);
                c4 = Vector512.FusedMultiplyAdd(Vector512.Create(a4[p + 3]), vb3, c4);
                c5 = Vector512.FusedMultiplyAdd(Vector512.Create(a5[p + 3]), vb3, c5);
                c6 = Vector512.FusedMultiplyAdd(Vector512.Create(a6[p + 3]), vb3, c6);
                c7 = Vector512.FusedMultiplyAdd(Vector512.Create(a7[p + 3]), vb3, c7);

                pB += 64;
            }
            for (; p < kLen; p++)
            {
                var vb = Vector512.Load(pB);
                c0 = Vector512.FusedMultiplyAdd(Vector512.Create(a0[p]), vb, c0);
                c1 = Vector512.FusedMultiplyAdd(Vector512.Create(a1[p]), vb, c1);
                c2 = Vector512.FusedMultiplyAdd(Vector512.Create(a2[p]), vb, c2);
                c3 = Vector512.FusedMultiplyAdd(Vector512.Create(a3[p]), vb, c3);
                c4 = Vector512.FusedMultiplyAdd(Vector512.Create(a4[p]), vb, c4);
                c5 = Vector512.FusedMultiplyAdd(Vector512.Create(a5[p]), vb, c5);
                c6 = Vector512.FusedMultiplyAdd(Vector512.Create(a6[p]), vb, c6);
                c7 = Vector512.FusedMultiplyAdd(Vector512.Create(a7[p]), vb, c7);
                pB += 16;
            }

            StorePartial512(c0Ptr, c0, cols);
            StorePartial512(c1Ptr, c1, cols);
            StorePartial512(c2Ptr, c2, cols);
            StorePartial512(c3Ptr, c3, cols);
            StorePartial512(c4Ptr, c4, cols);
            StorePartial512(c5Ptr, c5, cols);
            StorePartial512(c6Ptr, c6, cols);
            StorePartial512(c7Ptr, c7, cols);
        }

        for (; i <= mLen - 4; i += 4)
        {
            float* a0 = aBase + (nint)(i + 0) * lda;
            float* a1 = a0 + lda;
            float* a2 = a1 + lda;
            float* a3 = a2 + lda;

            float* c0Ptr = cBase + (nint)(i + 0) * ldc;
            float* c1Ptr = c0Ptr + ldc;
            float* c2Ptr = c1Ptr + ldc;
            float* c3Ptr = c2Ptr + ldc;

            Vector512<float> c0 = loadC ? LoadPartial512(c0Ptr, cols) + vBias : vBias;
            Vector512<float> c1 = loadC ? LoadPartial512(c1Ptr, cols) + vBias : vBias;
            Vector512<float> c2 = loadC ? LoadPartial512(c2Ptr, cols) + vBias : vBias;
            Vector512<float> c3 = loadC ? LoadPartial512(c3Ptr, cols) + vBias : vBias;

            float* pB = bPanel;
            for (int p = 0; p < kLen; p++)
            {
                var vb = Vector512.Load(pB);
                c0 = Vector512.FusedMultiplyAdd(Vector512.Create(a0[p]), vb, c0);
                c1 = Vector512.FusedMultiplyAdd(Vector512.Create(a1[p]), vb, c1);
                c2 = Vector512.FusedMultiplyAdd(Vector512.Create(a2[p]), vb, c2);
                c3 = Vector512.FusedMultiplyAdd(Vector512.Create(a3[p]), vb, c3);
                pB += 16;
            }

            StorePartial512(c0Ptr, c0, cols);
            StorePartial512(c1Ptr, c1, cols);
            StorePartial512(c2Ptr, c2, cols);
            StorePartial512(c3Ptr, c3, cols);
        }

        for (; i < mLen; i++)
        {
            float* a0 = aBase + (nint)i * lda;
            float* c0Ptr = cBase + (nint)i * ldc;
            Vector512<float> c0 = loadC ? LoadPartial512(c0Ptr, cols) + vBias : vBias;

            float* pB = bPanel;
            for (int p = 0; p < kLen; p++)
            {
                c0 = Vector512.FusedMultiplyAdd(Vector512.Create(a0[p]), Vector512.Load(pB), c0);
                pB += 16;
            }

            StorePartial512(c0Ptr, c0, cols);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> LoadPartial512(float* ptr, int cols)
    {
        if (cols == 16) return Vector512.Load(ptr);
        float* tmp = stackalloc float[16];
        for (int r = 0; r < cols; r++) tmp[r] = ptr[r];
        for (int r = cols; r < 16; r++) tmp[r] = 0f;
        return Vector512.Load(tmp);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StorePartial512(float* ptr, Vector512<float> v, int cols)
    {
        if (cols == 16)
        {
            v.Store(ptr);
            return;
        }
        float* tmp = stackalloc float[16];
        v.Store(tmp);
        for (int r = 0; r < cols; r++) ptr[r] = tmp[r];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExecuteMicroPanels256(
        float* aBase,
        float* bPanel,
        float* cBase,
        float* biasCol,
        int mLen,
        int kLen,
        int cols,
        int lda,
        int ldc,
        bool loadC)
    {
        Vector256<float> vBias = Vector256<float>.Zero;
        if (biasCol != null)
        {
            if (cols == 8)
            {
                vBias = Vector256.Load(biasCol);
            }
            else
            {
                float* tmp = stackalloc float[8];
                for (int r = 0; r < cols; r++) tmp[r] = biasCol[r];
                for (int r = cols; r < 8; r++) tmp[r] = 0f;
                vBias = Vector256.Load(tmp);
            }
        }

        int i = 0;
        for (; i <= mLen - 8; i += 8)
        {
            float* a0 = aBase + (nint)(i + 0) * lda;
            float* a1 = a0 + lda;
            float* a2 = a1 + lda;
            float* a3 = a2 + lda;
            float* a4 = a3 + lda;
            float* a5 = a4 + lda;
            float* a6 = a5 + lda;
            float* a7 = a6 + lda;

            float* c0Ptr = cBase + (nint)(i + 0) * ldc;
            float* c1Ptr = c0Ptr + ldc;
            float* c2Ptr = c1Ptr + ldc;
            float* c3Ptr = c2Ptr + ldc;
            float* c4Ptr = c3Ptr + ldc;
            float* c5Ptr = c4Ptr + ldc;
            float* c6Ptr = c5Ptr + ldc;
            float* c7Ptr = c6Ptr + ldc;

            Vector256<float> c0, c1, c2, c3, c4, c5, c6, c7;
            if (loadC)
            {
                c0 = LoadPartial256(c0Ptr, cols) + vBias;
                c1 = LoadPartial256(c1Ptr, cols) + vBias;
                c2 = LoadPartial256(c2Ptr, cols) + vBias;
                c3 = LoadPartial256(c3Ptr, cols) + vBias;
                c4 = LoadPartial256(c4Ptr, cols) + vBias;
                c5 = LoadPartial256(c5Ptr, cols) + vBias;
                c6 = LoadPartial256(c6Ptr, cols) + vBias;
                c7 = LoadPartial256(c7Ptr, cols) + vBias;
            }
            else
            {
                c0 = vBias; c1 = vBias; c2 = vBias; c3 = vBias;
                c4 = vBias; c5 = vBias; c6 = vBias; c7 = vBias;
            }

            float* pB = bPanel;
            for (int p = 0; p < kLen; p++)
            {
                var vb = Vector256.Load(pB);
                c0 = Vector256.FusedMultiplyAdd(Vector256.Create(a0[p]), vb, c0);
                c1 = Vector256.FusedMultiplyAdd(Vector256.Create(a1[p]), vb, c1);
                c2 = Vector256.FusedMultiplyAdd(Vector256.Create(a2[p]), vb, c2);
                c3 = Vector256.FusedMultiplyAdd(Vector256.Create(a3[p]), vb, c3);
                c4 = Vector256.FusedMultiplyAdd(Vector256.Create(a4[p]), vb, c4);
                c5 = Vector256.FusedMultiplyAdd(Vector256.Create(a5[p]), vb, c5);
                c6 = Vector256.FusedMultiplyAdd(Vector256.Create(a6[p]), vb, c6);
                c7 = Vector256.FusedMultiplyAdd(Vector256.Create(a7[p]), vb, c7);
                pB += 8;
            }

            StorePartial256(c0Ptr, c0, cols);
            StorePartial256(c1Ptr, c1, cols);
            StorePartial256(c2Ptr, c2, cols);
            StorePartial256(c3Ptr, c3, cols);
            StorePartial256(c4Ptr, c4, cols);
            StorePartial256(c5Ptr, c5, cols);
            StorePartial256(c6Ptr, c6, cols);
            StorePartial256(c7Ptr, c7, cols);
        }

        for (; i < mLen; i++)
        {
            float* a0 = aBase + (nint)i * lda;
            float* c0Ptr = cBase + (nint)i * ldc;
            Vector256<float> c0 = loadC ? LoadPartial256(c0Ptr, cols) + vBias : vBias;

            float* pB = bPanel;
            for (int p = 0; p < kLen; p++)
            {
                c0 = Vector256.FusedMultiplyAdd(Vector256.Create(a0[p]), Vector256.Load(pB), c0);
                pB += 8;
            }

            StorePartial256(c0Ptr, c0, cols);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> LoadPartial256(float* ptr, int cols)
    {
        if (cols == 8) return Vector256.Load(ptr);
        float* tmp = stackalloc float[8];
        for (int r = 0; r < cols; r++) tmp[r] = ptr[r];
        for (int r = cols; r < 8; r++) tmp[r] = 0f;
        return Vector256.Load(tmp);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StorePartial256(float* ptr, Vector256<float> v, int cols)
    {
        if (cols == 8)
        {
            v.Store(ptr);
            return;
        }
        float* tmp = stackalloc float[8];
        v.Store(tmp);
        for (int r = 0; r < cols; r++) ptr[r] = tmp[r];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExecuteMicroPanels128(
        float* aBase,
        float* bPanel,
        float* cBase,
        float* biasCol,
        int mLen,
        int kLen,
        int cols,
        int lda,
        int ldc,
        bool loadC)
    {
        Vector128<float> vBias = Vector128<float>.Zero;
        if (biasCol != null)
        {
            if (cols == 4)
            {
                vBias = Vector128.Load(biasCol);
            }
            else
            {
                float* tmp = stackalloc float[4];
                for (int r = 0; r < cols; r++) tmp[r] = biasCol[r];
                for (int r = cols; r < 4; r++) tmp[r] = 0f;
                vBias = Vector128.Load(tmp);
            }
        }

        int i = 0;
        for (; i <= mLen - 4; i += 4)
        {
            float* a0 = aBase + (nint)(i + 0) * lda;
            float* a1 = a0 + lda;
            float* a2 = a1 + lda;
            float* a3 = a2 + lda;

            float* c0Ptr = cBase + (nint)(i + 0) * ldc;
            float* c1Ptr = c0Ptr + ldc;
            float* c2Ptr = c1Ptr + ldc;
            float* c3Ptr = c2Ptr + ldc;

            Vector128<float> c0 = loadC ? LoadPartial128(c0Ptr, cols) + vBias : vBias;
            Vector128<float> c1 = loadC ? LoadPartial128(c1Ptr, cols) + vBias : vBias;
            Vector128<float> c2 = loadC ? LoadPartial128(c2Ptr, cols) + vBias : vBias;
            Vector128<float> c3 = loadC ? LoadPartial128(c3Ptr, cols) + vBias : vBias;

            float* pB = bPanel;
            for (int p = 0; p < kLen; p++)
            {
                var vb = Vector128.Load(pB);
                c0 = Vector128.FusedMultiplyAdd(Vector128.Create(a0[p]), vb, c0);
                c1 = Vector128.FusedMultiplyAdd(Vector128.Create(a1[p]), vb, c1);
                c2 = Vector128.FusedMultiplyAdd(Vector128.Create(a2[p]), vb, c2);
                c3 = Vector128.FusedMultiplyAdd(Vector128.Create(a3[p]), vb, c3);
                pB += 4;
            }

            StorePartial128(c0Ptr, c0, cols);
            StorePartial128(c1Ptr, c1, cols);
            StorePartial128(c2Ptr, c2, cols);
            StorePartial128(c3Ptr, c3, cols);
        }

        for (; i < mLen; i++)
        {
            float* a0 = aBase + (nint)i * lda;
            float* c0Ptr = cBase + (nint)i * ldc;
            Vector128<float> c0 = loadC ? LoadPartial128(c0Ptr, cols) + vBias : vBias;

            float* pB = bPanel;
            for (int p = 0; p < kLen; p++)
            {
                c0 = Vector128.FusedMultiplyAdd(Vector128.Create(a0[p]), Vector128.Load(pB), c0);
                pB += 4;
            }

            StorePartial128(c0Ptr, c0, cols);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> LoadPartial128(float* ptr, int cols)
    {
        if (cols == 4) return Vector128.Load(ptr);
        float* tmp = stackalloc float[4];
        for (int r = 0; r < cols; r++) tmp[r] = ptr[r];
        for (int r = cols; r < 4; r++) tmp[r] = 0f;
        return Vector128.Load(tmp);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StorePartial128(float* ptr, Vector128<float> v, int cols)
    {
        if (cols == 4)
        {
            v.Store(ptr);
            return;
        }
        float* tmp = stackalloc float[4];
        v.Store(tmp);
        for (int r = 0; r < cols; r++) ptr[r] = tmp[r];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExecuteMicroPanelsScalar(
        float* aBase,
        float* bPanel,
        float* cBase,
        float* biasCol,
        int mLen,
        int kLen,
        int cols,
        int lda,
        int ldc,
        bool loadC,
        int nr)
    {
        for (int i = 0; i < mLen; i++)
        {
            float* aRow = aBase + (nint)i * lda;
            float* cRow = cBase + (nint)i * ldc;
            for (int r = 0; r < cols; r++)
            {
                float acc = (loadC ? cRow[r] : 0f) + (biasCol != null ? biasCol[r] : 0f);
                for (int p = 0; p < kLen; p++)
                {
                    acc += aRow[p] * bPanel[(nint)p * nr + r];
                }
                cRow[r] = acc;
            }
        }
    }

}
