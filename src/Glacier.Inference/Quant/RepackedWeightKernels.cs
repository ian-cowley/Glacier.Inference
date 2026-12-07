namespace Glacier.Inference.Quant;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading;
using Glacier.Inference.Gguf;

/// <summary>
/// Owns a 64-byte-aligned, 4-row-interleaved (<c>R4</c>) native weight buffer derived from a
/// standard GGUF quantized matrix (<see cref="GgufType.Q8_0"/> or <see cref="GgufType.Q4_K"/>).
/// </summary>
public sealed unsafe class RepackedWeightBuffer : IDisposable
{
    public GgufType SourceType { get; }
    public byte* SourceKey { get; }
    public byte* Data { get; private set; }
    public int K { get; }
    public int N { get; }
    public long ByteLength { get; }
    internal long QStripBytes { get; }
    internal long StripBytes { get; }
    internal int TileCount { get; }

    private int _disposed;

    internal RepackedWeightBuffer(
        GgufType sourceType,
        byte* sourceKey,
        byte* data,
        int k,
        int n,
        long byteLength,
        long qStripBytes,
        long stripBytes,
        int tileCount)
    {
        SourceType = sourceType;
        SourceKey = sourceKey;
        Data = data;
        K = k;
        N = n;
        ByteLength = byteLength;
        QStripBytes = qStripBytes;
        StripBytes = stripBytes;
        TileCount = tileCount;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        RepackedWeightRegistry.Unregister(SourceKey, this);
        if (Data != null)
        {
            NativeMemory.AlignedFree(Data);
            Data = null;
        }
        GC.SuppressFinalize(this);
    }

    ~RepackedWeightBuffer()
    {
        if (Data != null)
        {
            RepackedWeightRegistry.Unregister(SourceKey, this);
            NativeMemory.AlignedFree(Data);
            Data = null;
        }
    }
}

/// <summary>
/// Process-wide pointer registry mapping raw GGUF weight pointers (<c>byte*</c>) to their
/// 64B-aligned <see cref="RepackedWeightBuffer"/>. Uses a fast <see cref="HasEntries"/> flag
/// so <see cref="QuantKernels"/> pays a single branch-predicted check when unused.
/// </summary>
public static unsafe class RepackedWeightRegistry
{
    private static readonly ConcurrentDictionary<nint, RepackedWeightBuffer> _entries = new();
    private static volatile int _count;

    public static bool HasEntries => _count > 0;

    public static void Register(RepackedWeightBuffer buffer)
    {
        ArgumentNullException.ThrowIfNull(buffer);
        if (_entries.TryAdd((nint)buffer.SourceKey, buffer))
        {
            Interlocked.Increment(ref _count);
            return;
        }
        _entries[(nint)buffer.SourceKey] = buffer;
    }

    public static bool TryGet(byte* weightData, out RepackedWeightBuffer? buffer) =>
        _entries.TryGetValue((nint)weightData, out buffer);

    public static void Unregister(byte* weightData, RepackedWeightBuffer? expected = null)
    {
        if (expected != null)
        {
            if (_entries.TryRemove(new KeyValuePair<nint, RepackedWeightBuffer>((nint)weightData, expected)))
                Interlocked.Decrement(ref _count);
            return;
        }

        if (_entries.TryRemove((nint)weightData, out _))
            Interlocked.Decrement(ref _count);
    }

    public static void Clear()
    {
        _entries.Clear();
        _count = 0;
    }
}

/// <summary>
/// 64-byte-aligned 4-row-interleaved (<c>R4</c>) CPU GEMV/GEMM kernels for <c>Q8_0</c> and <c>Q4_K</c>.
/// Eliminates GGUF unaligned block straddling, <c>0x80</c> XOR / sub-scale bit-unpacking, and
/// 4-way row-stride pointer chasing by streaming one contiguous 64B-aligned tile strip per 4 rows.
/// </summary>
public static unsafe class RepackedWeightKernels
{
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    private struct Q4KR4RowMeta
    {
        public Half D;
        public Half DMin;
        public fixed byte Sc[8];
        public fixed byte M[8];
    }

    public static bool IsSupported(GgufType type, int nCols) => type switch
    {
        GgufType.Q8_0 => AvxVnni.IsSupported && Avx2.IsSupported && nCols > 0 && (nCols & 63) == 0,
        GgufType.Q4_K => Avx512BW.IsSupported && nCols > 0 && (nCols & 255) == 0,
        _ => false
    };

    /// <summary>
    /// Repacks <paramref name="srcWeightData"/> into a 64B-aligned 4-row-interleaved buffer and
    /// optionally registers it in <see cref="RepackedWeightRegistry"/>. Returns <c>null</c> if
    /// the tensor format, column count, or host ISA is unsupported.
    /// </summary>
    public static RepackedWeightBuffer? TryRepack(
        GgufType type,
        byte* srcWeightData,
        int nCols,
        int nRows,
        bool register = true)
    {
        if (srcWeightData == null || nRows <= 0 || !IsSupported(type, nCols))
            return null;

        RepackedWeightBuffer buffer = type switch
        {
            GgufType.Q8_0 => RepackQ8_0((BlockQ8_0*)srcWeightData, srcWeightData, nCols, nRows),
            GgufType.Q4_K => RepackQ4_K((BlockQ4_K*)srcWeightData, srcWeightData, nCols, nRows),
            _ => throw new NotSupportedException($"Unsupported repack type: {type}")
        };

        if (register)
            RepackedWeightRegistry.Register(buffer);

        return buffer;
    }

    private static RepackedWeightBuffer RepackQ8_0(BlockQ8_0* src, byte* key, int nCols, int nRows)
    {
        int nb32 = nCols >> 5;
        int nb64 = nCols >> 6;
        long qStripBytes = (long)nb64 * 256;
        long sStripBytes = (long)nb64 * 16;
        long stripBytes = (qStripBytes + sStripBytes + 63L) & ~63L;
        int nTiles = (nRows + 3) >> 2;
        long totalBytes = checked(stripBytes * nTiles);

        byte* dst = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(64L, totalBytes), 64);
        var vXor = Vector256.Create((byte)0x80);

        for (int t = 0; t < nTiles; t++)
        {
            byte* tileDst = dst + (long)t * stripBytes;
            byte* qDst = tileDst;
            Half* sDst = (Half*)(tileDst + qStripBytes);
            int rBase = t << 2;

            for (int i = 0; i < nb64; i++)
            {
                int bIdx = i << 1;
                for (int rr = 0; rr < 4; rr++)
                {
                    int r = rBase + rr;
                    byte* qr = qDst + (long)i * 256 + rr * 64;
                    if (r < nRows)
                    {
                        BlockQ8_0* bLo = src + (long)r * nb32 + bIdx;
                        BlockQ8_0* bHi = bLo + 1;
                        (Vector256.Load((byte*)bLo->Qs) ^ vXor).Store(qr);
                        (Vector256.Load((byte*)bHi->Qs) ^ vXor).Store(qr + 32);
                        sDst[i * 8 + rr * 2 + 0] = bLo->Delta;
                        sDst[i * 8 + rr * 2 + 1] = bHi->Delta;
                    }
                    else
                    {
                        new Span<byte>(qr, 64).Fill(0x80);
                        sDst[i * 8 + rr * 2 + 0] = (Half)0f;
                        sDst[i * 8 + rr * 2 + 1] = (Half)0f;
                    }
                }
            }
        }

        return new RepackedWeightBuffer(GgufType.Q8_0, key, dst, nCols, nRows, totalBytes, qStripBytes, stripBytes, nTiles);
    }

    private static void DecodeQ4K8(byte* scales, byte* scOut, byte* mOut)
    {
        for (int j = 0; j < 4; j++)
        {
            scOut[j] = (byte)(scales[j] & 63);
            mOut[j] = (byte)(scales[j + 4] & 63);
        }
        for (int j = 4; j < 8; j++)
        {
            scOut[j] = (byte)((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4));
            mOut[j] = (byte)((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
        }
    }

    private static RepackedWeightBuffer RepackQ4_K(BlockQ4_K* src, byte* key, int nCols, int nRows)
    {
        int nb = nCols / 256;
        long qStripBytes = (long)nb * 512;
        long mStripBytes = (long)nb * sizeof(Q4KR4RowMeta) * 4;
        long stripBytes = (qStripBytes + mStripBytes + 63L) & ~63L;
        int nTiles = (nRows + 3) >> 2;
        long totalBytes = checked(stripBytes * nTiles);

        byte* dst = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(64L, totalBytes), 64);

        for (int t = 0; t < nTiles; t++)
        {
            byte* tile = dst + (long)t * stripBytes;
            byte* qDst = tile;
            Q4KR4RowMeta* mDst = (Q4KR4RowMeta*)(tile + qStripBytes);
            int rBase = t << 2;

            for (int i = 0; i < nb; i++)
            {
                for (int rr = 0; rr < 4; rr++)
                {
                    int r = rBase + rr;
                    Q4KR4RowMeta* meta = mDst + i * 4 + rr;
                    if (r < nRows)
                    {
                        BlockQ4_K* blk = src + (long)r * nb + i;
                        meta->D = blk->Delta;
                        meta->DMin = blk->DeltaMin;
                        DecodeQ4K8(blk->Scales, meta->Sc, meta->M);
                        for (int g = 0; g < 4; g++)
                        {
                            Vector256.Load(blk->Qs + g * 32).Store(qDst + (long)(i * 4 + g) * 128 + rr * 32);
                        }
                    }
                    else
                    {
                        *meta = default;
                        for (int g = 0; g < 4; g++)
                            new Span<byte>(qDst + (long)(i * 4 + g) * 128 + rr * 32, 32).Clear();
                    }
                }
            }
        }

        return new RepackedWeightBuffer(GgufType.Q4_K, key, dst, nCols, nRows, totalBytes, qStripBytes, stripBytes, nTiles);
    }

    public static void MatVecMul(RepackedWeightBuffer buf, float* x, float* y)
    {
        int nCols = buf.K;
        int nb64 = nCols >> 6;
        BlockQ8Act64* qxStack = stackalloc BlockQ8Act64[nCols <= 16384 ? nb64 : 0];
        BlockQ8Act64* qx = nCols <= 16384
            ? qxStack
            : (BlockQ8Act64*)NativeMemory.AlignedAlloc((nuint)((long)nb64 * sizeof(BlockQ8Act64)), 64);
        try
        {
            QuantKernels.QuantizeQ8Act64(x, qx, nCols);
            var ctx = new MatVecR4Ctx
            {
                W = buf.Data,
                Qx = qx,
                Y = y,
                K = nCols,
                NRows = buf.N,
                QStripBytes = buf.QStripBytes,
                StripBytes = buf.StripBytes
            };
            if (buf.SourceType == GgufType.Q8_0)
                GlacierCpuPool.ParallelFor(buf.TileCount, &Q8R4Worker, (nint)(&ctx), minItemsPerWorker: 1);
            else
                GlacierCpuPool.ParallelFor(buf.TileCount, &Q4KR4Worker, (nint)(&ctx), minItemsPerWorker: 1);
        }
        finally
        {
            if (nCols > 16384)
                NativeMemory.AlignedFree(qx);
        }
    }

    public static void MatMulBatch(RepackedWeightBuffer buf, float* xBatch, float* yBatch, int batchSize)
    {
        if (batchSize <= 0) return;
        if (batchSize == 1)
        {
            MatVecMul(buf, xBatch, yBatch);
            return;
        }

        int nCols = buf.K;
        int nRows = buf.N;
        int nb64 = nCols >> 6;
        long totalQBlocks = (long)batchSize * nb64;
        BlockQ8Act64* qxBatch = (BlockQ8Act64*)NativeMemory.AlignedAlloc((nuint)(totalQBlocks * sizeof(BlockQ8Act64)), 64);
        try
        {
            var qCtx = new QuantizeBatchR4Ctx { XBatch = xBatch, QxBatch = qxBatch, NCols = nCols, Nb64 = nb64 };
            GlacierCpuPool.ParallelFor(batchSize, &QuantizeBatchR4Worker, (nint)(&qCtx), minItemsPerWorker: 2);

            var mCtx = new MatMulBatchR4Ctx
            {
                SourceType = buf.SourceType,
                W = buf.Data,
                QxBatch = qxBatch,
                YBatch = yBatch,
                K = nCols,
                NRows = nRows,
                BatchSize = batchSize,
                Nb64 = nb64,
                QStripBytes = buf.QStripBytes,
                StripBytes = buf.StripBytes
            };
            GlacierCpuPool.ParallelFor(buf.TileCount, &MatMulBatchR4Worker, (nint)(&mCtx), minItemsPerWorker: 1);
        }
        finally
        {
            NativeMemory.AlignedFree(qxBatch);
        }
    }

    private struct MatVecR4Ctx
    {
        public byte* W;
        public BlockQ8Act64* Qx;
        public float* Y;
        public int K;
        public int NRows;
        public long QStripBytes;
        public long StripBytes;
    }

    private struct QuantizeBatchR4Ctx
    {
        public float* XBatch;
        public BlockQ8Act64* QxBatch;
        public int NCols;
        public int Nb64;
    }

    private struct MatMulBatchR4Ctx
    {
        public GgufType SourceType;
        public byte* W;
        public BlockQ8Act64* QxBatch;
        public float* YBatch;
        public int K;
        public int NRows;
        public int BatchSize;
        public int Nb64;
        public long QStripBytes;
        public long StripBytes;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeBatchR4Worker(int startB, int endB, nint ctxPtr)
    {
        var c = *(QuantizeBatchR4Ctx*)ctxPtr;
        for (int b = startB; b < endB; b++)
            QuantKernels.QuantizeQ8Act64(c.XBatch + (long)b * c.NCols, c.QxBatch + (long)b * c.Nb64, c.NCols);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q8R4Worker(int startTile, int endTile, nint ctxPtr)
    {
        var c = *(MatVecR4Ctx*)ctxPtr;
        int nb64 = c.K >> 6;
        for (int t = startTile; t < endTile; t++)
        {
            byte* tile = c.W + (long)t * c.StripBytes;
            byte* qBase = tile;
            Half* sBase = (Half*)(tile + c.QStripBytes);

            var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
            var a2 = Vector256<float>.Zero; var a3 = Vector256<float>.Zero;
            float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;

            for (int i = 0; i < nb64; i++)
            {
                BlockQ8Act64* qb = c.Qx + i;
                var qxLo = Vector256.Load(qb->Qs);
                var qxHi = Vector256.Load(qb->Qs + 32);
                float scLo = qb->ScaleLo, scHi = qb->ScaleHi;
                int sumLo = qb->SumQLo32, sumHi = qb->SumQHi32;

                byte* qp = qBase + (long)i * 256;
                Half* sp = sBase + i * 8;

                float u0L = (float)sp[0] * scLo, u0H = (float)sp[1] * scHi;
                var d0Lo = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadAligned(qp + 0), qxLo);
                var d0Hi = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadAligned(qp + 32), qxHi);
                a0 = Fma.MultiplyAdd(Vector256.ConvertToSingle(d0Lo), Vector256.Create(u0L), a0);
                a0 = Fma.MultiplyAdd(Vector256.ConvertToSingle(d0Hi), Vector256.Create(u0H), a0);
                b0 += u0L * sumLo + u0H * sumHi;

                float u1L = (float)sp[2] * scLo, u1H = (float)sp[3] * scHi;
                var d1Lo = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadAligned(qp + 64), qxLo);
                var d1Hi = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadAligned(qp + 96), qxHi);
                a1 = Fma.MultiplyAdd(Vector256.ConvertToSingle(d1Lo), Vector256.Create(u1L), a1);
                a1 = Fma.MultiplyAdd(Vector256.ConvertToSingle(d1Hi), Vector256.Create(u1H), a1);
                b1 += u1L * sumLo + u1H * sumHi;

                float u2L = (float)sp[4] * scLo, u2H = (float)sp[5] * scHi;
                var d2Lo = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadAligned(qp + 128), qxLo);
                var d2Hi = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadAligned(qp + 160), qxHi);
                a2 = Fma.MultiplyAdd(Vector256.ConvertToSingle(d2Lo), Vector256.Create(u2L), a2);
                a2 = Fma.MultiplyAdd(Vector256.ConvertToSingle(d2Hi), Vector256.Create(u2H), a2);
                b2 += u2L * sumLo + u2H * sumHi;

                float u3L = (float)sp[6] * scLo, u3H = (float)sp[7] * scHi;
                var d3Lo = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadAligned(qp + 192), qxLo);
                var d3Hi = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadAligned(qp + 224), qxHi);
                a3 = Fma.MultiplyAdd(Vector256.ConvertToSingle(d3Lo), Vector256.Create(u3L), a3);
                a3 = Fma.MultiplyAdd(Vector256.ConvertToSingle(d3Hi), Vector256.Create(u3H), a3);
                b3 += u3L * sumLo + u3H * sumHi;
            }

            int r = t << 2;
            c.Y[r + 0] = Vector256.Sum(a0) - 128.0f * b0;
            if (r + 1 < c.NRows) c.Y[r + 1] = Vector256.Sum(a1) - 128.0f * b1;
            if (r + 2 < c.NRows) c.Y[r + 2] = Vector256.Sum(a2) - 128.0f * b2;
            if (r + 3 < c.NRows) c.Y[r + 3] = Vector256.Sum(a3) - 128.0f * b3;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q4KR4Worker(int startTile, int endTile, nint ctxPtr)
    {
        var c = *(MatVecR4Ctx*)ctxPtr;
        int nb = c.K / 256;
        var mask0F = Vector256.Create((byte)0x0F);
        var ones16 = Vector512.Create((short)1);

        for (int t = startTile; t < endTile; t++)
        {
            byte* tile = c.W + (long)t * c.StripBytes;
            byte* qBase = tile;
            Q4KR4RowMeta* mBase = (Q4KR4RowMeta*)(tile + c.QStripBytes);

            var a0 = Vector512<float>.Zero; var a1 = Vector512<float>.Zero;
            var a2 = Vector512<float>.Zero; var a3 = Vector512<float>.Zero;
            float min0 = 0f, min1 = 0f, min2 = 0f, min3 = 0f;

            for (int i = 0; i < nb; i++)
            {
                Q4KR4RowMeta* pm = mBase + i * 4;
                float d0 = (float)pm[0].D, dn0 = (float)pm[0].DMin;
                float d1 = (float)pm[1].D, dn1 = (float)pm[1].DMin;
                float d2 = (float)pm[2].D, dn2 = (float)pm[2].DMin;
                float d3 = (float)pm[3].D, dn3 = (float)pm[3].DMin;
                BlockQ8Act64* qBlk = c.Qx + (i << 2);

                for (int g = 0; g < 4; g++)
                {
                    BlockQ8Act64* qb = qBlk + g;
                    var vQx = Vector512.Load(qb->Qs);
                    float sLo = qb->ScaleLo, sHi = qb->ScaleHi;
                    float xLo = qb->SumXLo, xHi = qb->SumXHi;
                    byte* qp = qBase + (long)(i * 4 + g) * 128;
                    int idx0 = g * 2;

                    {
                        var raw = Vector256.LoadAligned(qp + 0);
                        var w = Vector512.Create(raw & mask0F, Vector256.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask0F);
                        var dot = Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(w, vQx), ones16);
                        a0 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dot), Vector512.Create(Vector256.Create(d0 * pm[0].Sc[idx0] * sLo), Vector256.Create(d0 * pm[0].Sc[idx0 + 1] * sHi)), a0);
                        min0 += dn0 * (pm[0].M[idx0] * xLo + pm[0].M[idx0 + 1] * xHi);
                    }
                    {
                        var raw = Vector256.LoadAligned(qp + 32);
                        var w = Vector512.Create(raw & mask0F, Vector256.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask0F);
                        var dot = Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(w, vQx), ones16);
                        a1 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dot), Vector512.Create(Vector256.Create(d1 * pm[1].Sc[idx0] * sLo), Vector256.Create(d1 * pm[1].Sc[idx0 + 1] * sHi)), a1);
                        min1 += dn1 * (pm[1].M[idx0] * xLo + pm[1].M[idx0 + 1] * xHi);
                    }
                    {
                        var raw = Vector256.LoadAligned(qp + 64);
                        var w = Vector512.Create(raw & mask0F, Vector256.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask0F);
                        var dot = Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(w, vQx), ones16);
                        a2 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dot), Vector512.Create(Vector256.Create(d2 * pm[2].Sc[idx0] * sLo), Vector256.Create(d2 * pm[2].Sc[idx0 + 1] * sHi)), a2);
                        min2 += dn2 * (pm[2].M[idx0] * xLo + pm[2].M[idx0 + 1] * xHi);
                    }
                    {
                        var raw = Vector256.LoadAligned(qp + 96);
                        var w = Vector512.Create(raw & mask0F, Vector256.ShiftRightLogical(raw.AsUInt16(), 4).AsByte() & mask0F);
                        var dot = Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(w, vQx), ones16);
                        a3 = Avx512F.FusedMultiplyAdd(Vector512.ConvertToSingle(dot), Vector512.Create(Vector256.Create(d3 * pm[3].Sc[idx0] * sLo), Vector256.Create(d3 * pm[3].Sc[idx0 + 1] * sHi)), a3);
                        min3 += dn3 * (pm[3].M[idx0] * xLo + pm[3].M[idx0 + 1] * xHi);
                    }
                }
            }

            int r = t << 2;
            c.Y[r + 0] = Vector512.Sum(a0) - min0;
            if (r + 1 < c.NRows) c.Y[r + 1] = Vector512.Sum(a1) - min1;
            if (r + 2 < c.NRows) c.Y[r + 2] = Vector512.Sum(a2) - min2;
            if (r + 3 < c.NRows) c.Y[r + 3] = Vector512.Sum(a3) - min3;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MatMulBatchR4Worker(int startTile, int endTile, nint ctxPtr)
    {
        var c = *(MatMulBatchR4Ctx*)ctxPtr;
        for (int t = startTile; t < endTile; t++)
        {
            for (int b = 0; b < c.BatchSize; b++)
            {
                BlockQ8Act64* qx = c.QxBatch + (long)b * c.Nb64;
                float* yRow = c.YBatch + (long)b * c.NRows;
                var single = new MatVecR4Ctx
                {
                    W = c.W,
                    Qx = qx,
                    Y = yRow,
                    K = c.K,
                    NRows = c.NRows,
                    QStripBytes = c.QStripBytes,
                    StripBytes = c.StripBytes
                };
                if (c.SourceType == GgufType.Q8_0)
                    Q8R4Worker(t, t + 1, (nint)(&single));
                else
                    Q4KR4Worker(t, t + 1, (nint)(&single));
            }
        }
    }
}
