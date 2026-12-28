namespace Glacier.Inference.Model;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

/// <summary>
/// Milestone I3 (Research #8): Canonical v1 <c>flatquant.kronecker.*</c> GGUF metadata configuration
/// (contract <c>#304</c>: orthogonal Kronecker rotation <c>Y = P_L * X * P_R^T</c> for <c>x in R^(m*n)</c>).
/// </summary>
public sealed class FlatQuantConfig
{
    public const string CanonicalTransform = "orthogonal-kronecker-pl-pr";

    public required int Version { get; init; }
    public required string Transform { get; init; }
    public required int KronM { get; init; }
    public required int KronN { get; init; }
    public required IReadOnlySet<string> WeightNames { get; init; }
    public required IReadOnlySet<string> InverseWeightNames { get; init; }

    public int HiddenSize => checked(KronM * KronN);
    public bool IsRotatedWeight(string tensorName) => !string.IsNullOrEmpty(tensorName) && WeightNames.Contains(tensorName);
    public bool IsInverseRotatedWeight(string tensorName) => !string.IsNullOrEmpty(tensorName) && InverseWeightNames.Contains(tensorName);

    /// <summary>
    /// Parses <c>flatquant.kronecker.*</c> metadata from <paramref name="gguf"/> if present; returns <c>null</c> otherwise.
    /// </summary>
    public static FlatQuantConfig? TryLoad(GgufFile gguf)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        if (!gguf.Metadata.TryGetValue("flatquant.kronecker.version", out object? verObj))
            return null;

        int version = Convert.ToInt32(verObj);
        if (version != 1)
            throw new NotSupportedException($"Unsupported flatquant.kronecker.version: {version}.");

        string transform = gguf.GetMetadataString("flatquant.kronecker.transform");
        if (!string.Equals(transform, CanonicalTransform, StringComparison.Ordinal))
            throw new NotSupportedException($"Unsupported flatquant.kronecker.transform: '{transform}'.");

        int m = (int)gguf.GetMetadataUInt32("flatquant.kronecker.kron_m", 0);
        int n = (int)gguf.GetMetadataUInt32("flatquant.kronecker.kron_n", 0);
        if (m <= 0 || n <= 0)
            throw new InvalidOperationException($"Invalid flatquant.kronecker dimensions: m={m}, n={n}.");

        var weightNames = new HashSet<string>(StringComparer.Ordinal);
        if (gguf.Metadata.TryGetValue("flatquant.kronecker.weight_names", out object? wnObj) && wnObj is List<object> wnList)
        {
            foreach (object item in wnList)
                if (item is string s && s.Length > 0) weightNames.Add(s);
        }

        var inverseNames = new HashSet<string>(StringComparer.Ordinal);
        if (gguf.Metadata.TryGetValue("flatquant.kronecker.inverse_weight_names", out object? invObj) && invObj is List<object> invList)
        {
            foreach (object item in invList)
                if (item is string s && s.Length > 0) inverseNames.Add(s);
        }

        return new FlatQuantConfig
        {
            Version = version,
            Transform = transform,
            KronM = m,
            KronN = n,
            WeightNames = weightNames,
            InverseWeightNames = inverseNames
        };
    }

    /// <summary>
    /// Exact CPU reference Kronecker rotation: reshapes <paramref name="x"/> (length <c>m*n</c>) row-major to
    /// <c>X[m, n]</c>, computes <c>Y = P_L * X * P_R^T</c>, and writes row-major into <paramref name="y"/>.
    /// Satisfies <c>(W * (P_L ⊗ P_R)^T) * ((P_L ⊗ P_R) * x) == W * x</c>.
    /// </summary>
    public static void ApplyKroneckerRotationCpu(
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> pL,
        ReadOnlySpan<float> pR,
        int m,
        int n,
        Span<float> y)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(m);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(n);
        int mn = checked(m * n);
        if (x.Length < mn) throw new ArgumentException("x too small.", nameof(x));
        if (y.Length < mn) throw new ArgumentException("y too small.", nameof(y));
        if (pL.Length < checked(m * m)) throw new ArgumentException("pL too small.", nameof(pL));
        if (pR.Length < checked(n * n)) throw new ArgumentException("pR too small.", nameof(pR));

        Span<float> tmp = mn <= 8192 ? stackalloc float[mn] : new float[mn];
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<float> plRow = pL.Slice(i * m, m);
            for (int j = 0; j < n; j++)
            {
                float acc = 0f;
                for (int k = 0; k < m; k++) acc = MathF.FusedMultiplyAdd(plRow[k], x[k * n + j], acc);
                tmp[i * n + j] = acc;
            }
        }
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<float> tRow = tmp.Slice(i * n, n);
            for (int j = 0; j < n; j++)
            {
                ReadOnlySpan<float> prRow = pR.Slice(j * n, n);
                float acc = 0f;
                for (int l = 0; l < n; l++) acc = MathF.FusedMultiplyAdd(tRow[l], prRow[l], acc);
                y[i * n + j] = acc;
            }
        }
    }
}

/// <summary>
/// Milestone I3 (Research #8): Binary parser and decoder for the frozen <c>#304</c> <c>STRIXE2</c> cold-expert
/// SoA HTQ2 (<c>2.25 bpw</c>, WHT-64 Beta-2 Lloyd-Max) container format.
/// </summary>
public sealed class Strixe2Container
{
    public const int HeaderPageBytes = 4096;
    public const ulong FlagHasExpertIdMap = 0x1UL;
    public const ulong FlagFlatQuantAbsorbed = 0x2UL;
    public const float CodebookLo = 0.4527800f;
    public const float CodebookHi = 1.5104176f;
    public const float QuantThreshold = 0.9815988f;

    public uint Version { get; }
    public uint LayerId { get; }
    public uint Dim { get; }
    public uint InterDim { get; }
    public uint TotalExperts { get; }
    public uint HotExperts { get; }
    public uint ColdExperts { get; }
    public uint ExpertStrideBytes { get; }
    public ulong HotDataOffset { get; }
    public ulong ColdDataOffset { get; }
    public ulong Flags { get; }
    public bool HasExpertIdMap => (Flags & FlagHasExpertIdMap) != 0;
    public bool IsFlatQuantAbsorbed => (Flags & FlagFlatQuantAbsorbed) != 0;
    public IReadOnlyList<uint> ColdExpertIds => _coldExpertIds;

    private readonly uint[] _coldExpertIds;
    private readonly byte[] _raw;

    private Strixe2Container(
        uint version, uint layerId, uint dim, uint interDim,
        uint totalExperts, uint hotExperts, uint coldExperts, uint expertStrideBytes,
        ulong hotDataOffset, ulong coldDataOffset, ulong flags,
        uint[] coldExpertIds, byte[] raw)
    {
        Version = version;
        LayerId = layerId;
        Dim = dim;
        InterDim = interDim;
        TotalExperts = totalExperts;
        HotExperts = hotExperts;
        ColdExperts = coldExperts;
        ExpertStrideBytes = expertStrideBytes;
        HotDataOffset = hotDataOffset;
        ColdDataOffset = coldDataOffset;
        Flags = flags;
        _coldExpertIds = coldExpertIds;
        _raw = raw;
    }

    public static int ComputeMatrixPayloadBytes(int rows, int kCols)
    {
        if (rows <= 0 || kCols <= 0 || (kCols & 63) != 0)
            throw new ArgumentException($"Invalid HTQ2 matrix shape [{rows}, {kCols}] (K must be multiple of 64).");
        int q2Bytes = checked(rows * (kCols >> 2));
        int scaleBytes = checked(rows * (kCols >> 6) * sizeof(ushort));
        return checked(q2Bytes + scaleBytes);
    }

    public static int ComputeExpertStrideBytes(int dim, int interDim) =>
        checked(2 * ComputeMatrixPayloadBytes(interDim, dim) + ComputeMatrixPayloadBytes(dim, interDim));

    public static Strixe2Container Parse(byte[] buffer)
    {
        ArgumentNullException.ThrowIfNull(buffer);
        if (buffer.Length < HeaderPageBytes)
            throw new InvalidDataException($"STRIXE2 buffer too small ({buffer.Length} < {HeaderPageBytes}).");

        if (Encoding.ASCII.GetString(buffer, 0, 8) != "STRIXE2\0")
            throw new InvalidDataException("Invalid STRIXE2 magic header.");

        using var ms = new MemoryStream(buffer, writable: false);
        using var br = new BinaryReader(ms, Encoding.ASCII, leaveOpen: true);
        br.ReadBytes(8);
        uint version = br.ReadUInt32();
        uint layerId = br.ReadUInt32();
        uint dim = br.ReadUInt32();
        uint interDim = br.ReadUInt32();
        uint nTotal = br.ReadUInt32();
        uint nHot = br.ReadUInt32();
        uint nCold = br.ReadUInt32();
        uint stride = br.ReadUInt32();
        ulong hotOff = br.ReadUInt64();
        ulong coldOff = br.ReadUInt64();
        ulong flags = br.ReadUInt64();

        if (version != 2)
            throw new NotSupportedException($"Unsupported STRIXE2 version: {version}.");
        if (dim == 0 || (dim & 63u) != 0 || interDim == 0 || (interDim & 63u) != 0)
            throw new InvalidDataException($"STRIXE2 dim ({dim}) and inter_dim ({interDim}) must be positive multiples of 64.");

        var ids = new uint[nCold];
        if ((flags & FlagHasExpertIdMap) != 0)
        {
            if (nCold > (HeaderPageBytes - 64) / 4)
                throw new InvalidDataException($"STRIXE2 n_cold_experts ({nCold}) exceeds header ID map capacity.");
            for (int i = 0; i < nCold; i++) ids[i] = br.ReadUInt32();
        }
        else
        {
            for (uint i = 0; i < nCold; i++) ids[i] = i;
        }

        ulong dataBase = coldOff != 0 ? coldOff : hotOff;
        if (dataBase < HeaderPageBytes || dataBase + (ulong)nCold * stride > (ulong)buffer.Length)
            throw new InvalidDataException("STRIXE2 payload extends beyond buffer length.");

        return new Strixe2Container(version, layerId, dim, interDim, nTotal, nHot, nCold, stride, hotOff, coldOff, flags, ids, buffer);
    }

    /// <summary>
    /// Looks up the cold-expert slot index for <paramref name="expertId"/>, returning <c>true</c> if present.
    /// </summary>
    public bool TryFindColdSlot(int expertId, out int coldSlot)
    {
        if (expertId >= 0)
        {
            uint target = (uint)expertId;
            for (int i = 0; i < _coldExpertIds.Length; i++)
            {
                if (_coldExpertIds[i] == target)
                {
                    coldSlot = i;
                    return true;
                }
            }
        }
        coldSlot = -1;
        return false;
    }

    /// <summary>
    /// Normalized block-64 Walsh-Hadamard Transform (<c>H_64 / sqrt(64)</c>) matching the GPU
    /// <c>wht64_transform_f32_kernel</c> and <c>STRIXE2</c> HTQ2 encoding contract.
    /// Supports both in-place (<paramref name="src"/> == <paramref name="dst"/>) and out-of-place execution.
    /// </summary>
    public static void TransformWht64Cpu(ReadOnlySpan<float> src, Span<float> dst)
    {
        if (src.IsEmpty || (src.Length & 63) != 0)
            throw new ArgumentException($"WHT-64 vector length ({src.Length}) must be a positive multiple of 64.", nameof(src));
        if (dst.Length < src.Length)
            throw new ArgumentException($"Destination span too small ({dst.Length} < {src.Length}).", nameof(dst));

        Span<float> buf = stackalloc float[64];
        for (int offset = 0; offset < src.Length; offset += 64)
        {
            src.Slice(offset, 64).CopyTo(buf);
            for (int stride = 1; stride < 64; stride <<= 1)
            {
                int step = stride << 1;
                for (int i = 0; i < 64; i += step)
                {
                    for (int j = 0; j < stride; j++)
                    {
                        float u = buf[i + j];
                        float v = buf[i + j + stride];
                        buf[i + j] = u + v;
                        buf[i + j + stride] = u - v;
                    }
                }
            }
            for (int i = 0; i < 64; i++)
                dst[offset + i] = buf[i] * 0.125f;
        }
    }

    /// <summary>Gets the contiguous raw read-only span for an entire cold expert (Gate + Up + Down SoA HTQ2 planes).</summary>
    public ReadOnlySpan<byte> GetColdExpertSpan(int coldSlot)
    {
        if ((uint)coldSlot >= ColdExperts)
            throw new ArgumentOutOfRangeException(nameof(coldSlot));

        long dataBase = checked((long)(ColdDataOffset != 0 ? ColdDataOffset : HotDataOffset));
        long expertBase = checked(dataBase + (long)coldSlot * ExpertStrideBytes);
        return _raw.AsSpan(checked((int)expertBase), checked((int)ExpertStrideBytes));
    }

    /// <summary>Gets raw read-only spans for a cold slot's Gate, Up, or Down SoA HTQ2 planes.</summary>
    public void GetColdMatrixPlanes(
        int coldSlot,
        int matrixIndex,
        out ReadOnlySpan<byte> q2Plane,
        out ReadOnlySpan<ushort> scalesPlane,
        out int rows,
        out int kCols)
    {
        if ((uint)coldSlot >= ColdExperts)
            throw new ArgumentOutOfRangeException(nameof(coldSlot));
        if ((uint)matrixIndex > 2u)
            throw new ArgumentOutOfRangeException(nameof(matrixIndex), "matrixIndex must be 0 (gate), 1 (up), or 2 (down).");

        long dataBase = checked((long)(ColdDataOffset != 0 ? ColdDataOffset : HotDataOffset));
        long expertBase = checked(dataBase + (long)coldSlot * ExpertStrideBytes);

        int gateBytes = ComputeMatrixPayloadBytes((int)InterDim, (int)Dim);
        long matBase = matrixIndex switch
        {
            0 => expertBase,
            1 => checked(expertBase + gateBytes),
            _ => checked(expertBase + 2L * gateBytes)
        };
        rows = matrixIndex == 2 ? (int)Dim : (int)InterDim;
        kCols = matrixIndex == 2 ? (int)InterDim : (int)Dim;

        int q2Len = checked(rows * (kCols >> 2));
        int scLenBytes = checked(rows * (kCols >> 6) * sizeof(ushort));
        q2Plane = _raw.AsSpan(checked((int)matBase), q2Len);
        scalesPlane = MemoryMarshal.Cast<byte, ushort>(_raw.AsSpan(checked((int)(matBase + q2Len)), scLenBytes));
    }

    /// <summary>Packs a FP32 matrix (already WHT-64 transformed per 64-elem block) into STRIXE2 SoA HTQ2 planes.</summary>
    public static void PackHtq2Matrix(ReadOnlySpan<float> wWht64, int rows, int kCols, Span<byte> q2Out, Span<ushort> scalesOut)
    {
        if (rows <= 0 || kCols <= 0 || (kCols & 63) != 0)
            throw new ArgumentException("rows > 0 and kCols % 64 == 0 required.");
        int numBlk = kCols >> 6;
        int q2RowBytes = kCols >> 2;
        q2Out.Slice(0, checked(rows * q2RowBytes)).Clear();

        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<float> srcRow = wWht64.Slice(r * kCols, kCols);
            Span<byte> dstQ2 = q2Out.Slice(r * q2RowBytes, q2RowBytes);
            Span<ushort> dstSc = scalesOut.Slice(r * numBlk, numBlk);

            for (int b = 0; b < numBlk; b++)
            {
                int kBase = b << 6;
                float sumSq = 0f;
                for (int i = 0; i < 64; i++)
                {
                    float v = srcRow[kBase + i];
                    sumSq += v * v;
                }
                float rms = MathF.Sqrt(sumSq / 64.0f);
                Half hScale = (Half)Math.Clamp(rms, 0f, 65504.0f);
                float sc = (float)hScale;
                dstSc[b] = BitConverter.HalfToUInt16Bits(hScale);
                float invSc = sc > 1e-12f ? (1.0f / sc) : 0f;

                int byteBase = b << 4;
                for (int i = 0; i < 64; i++)
                {
                    float norm = srcRow[kBase + i] * invSc;
                    uint q = norm < 0f
                        ? (norm < -QuantThreshold ? 0u : 1u)
                        : (norm >= QuantThreshold ? 3u : 2u);
                    dstQ2[byteBase + (i >> 2)] |= (byte)(q << ((i & 3) * 2));
                }
            }
        }
    }

    /// <summary>Exact CPU reference GEMV over STRIXE2 SoA HTQ2 planes.</summary>
    public static void GemvHtq2Cpu(
        ReadOnlySpan<byte> q2Plane,
        ReadOnlySpan<ushort> scalesPlane,
        ReadOnlySpan<float> xWht64,
        Span<float> yOut,
        int rows,
        int kCols)
    {
        int numBlk = kCols >> 6;
        int q2RowBytes = kCols >> 2;
        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<byte> rq = q2Plane.Slice(r * q2RowBytes, q2RowBytes);
            ReadOnlySpan<ushort> rs = scalesPlane.Slice(r * numBlk, numBlk);
            float sum = 0f;
            for (int b = 0; b < numBlk; b++)
            {
                float sc = (float)BitConverter.UInt16BitsToHalf(rs[b]);
                int kBase = b << 6;
                int byteBase = b << 4;
                float blkDot = 0f;
                for (int i = 0; i < 64; i++)
                {
                    int q = (rq[byteBase + (i >> 2)] >> ((i & 3) * 2)) & 3;
                    float c = ((q == 1 || q == 2) ? CodebookLo : CodebookHi) * (q >= 2 ? 1f : -1f);
                    blkDot = MathF.FusedMultiplyAdd(c, xWht64[kBase + i], blkDot);
                }
                sum = MathF.FusedMultiplyAdd(sc, blkDot, sum);
            }
            yOut[r] = sum;
        }
    }
}

/// <summary>
/// Bare-metal CUDA executor for <c>FlatQuant</c> Kronecker rotation (<c>P_L ⊗ P_R</c>) and
/// <c>STRIXE2</c> SoA HTQ2 (<c>2.25 bpw</c>) cold-expert GEMV kernels.
/// </summary>
public sealed unsafe class CudaFlatQuantAndStrixe2 : IDisposable
{
    private readonly GpuContext _gpu;
    private IntPtr _module;
    private IntPtr _fnKroneckerRotate;
    private IntPtr _fnWht64Transform;
    private IntPtr _fnWht64ToQ8_64;
    private IntPtr _fnQuantF32ToQ8_64;
    private IntPtr _fnGemvStrixe2Htq2;
    private IntPtr _fnGemvStrixe2Htq2Dp4a;
    private bool _disposed;

    public bool SupportsHtq2Dp4a =>
        _fnWht64ToQ8_64 != IntPtr.Zero && _fnQuantF32ToQ8_64 != IntPtr.Zero && _fnGemvStrixe2Htq2Dp4a != IntPtr.Zero;

    public CudaFlatQuantAndStrixe2(GpuContext gpu)
    {
        ArgumentNullException.ThrowIfNull(gpu);
        _gpu = gpu;
        _gpu.MakeCurrent();
        byte[] cubin = KernelCompiler.GetOrCompileKernels(_gpu.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out _module, cubin), "ModuleLoadData(CudaFlatQuantAndStrixe2)");
        try
        {
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnKroneckerRotate, _module, "flatquant_kronecker_rotate_kernel"), "ModuleGetFunction(flatquant_kronecker_rotate_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnWht64Transform, _module, "wht64_transform_f32_kernel"), "ModuleGetFunction(wht64_transform_f32_kernel)");
            CuDriver.Check(CuDriver.ModuleGetFunction(out _fnGemvStrixe2Htq2, _module, "gemv_strixe2_htq2_kernel"), "ModuleGetFunction(gemv_strixe2_htq2_kernel)");
            if (CuDriver.ModuleGetFunction(out _fnWht64ToQ8_64, _module, "wht64_to_q8_64_kernel") != 0)
                _fnWht64ToQ8_64 = IntPtr.Zero;
            if (CuDriver.ModuleGetFunction(out _fnQuantF32ToQ8_64, _module, "quant_f32_to_q8_64_kernel") != 0)
                _fnQuantF32ToQ8_64 = IntPtr.Zero;
            if (CuDriver.ModuleGetFunction(out _fnGemvStrixe2Htq2Dp4a, _module, "gemv_strixe2_htq2_dp4a_kernel") != 0)
                _fnGemvStrixe2Htq2Dp4a = IntPtr.Zero;
        }
        catch
        {
            if (_module != IntPtr.Zero) { CuDriver.ModuleUnload(_module); _module = IntPtr.Zero; }
            throw;
        }
    }

    /// <summary>
    /// Runs normalized block-64 Walsh-Hadamard Transform on GPU across <paramref name="batchSize"/> vectors of length <paramref name="kCols"/>.
    /// </summary>
    public void TransformWht64(ReadOnlySpan<float> xBatch, Span<float> yBatch, int kCols, int batchSize = 1)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        if (kCols <= 0 || (kCols & 63) != 0)
            throw new ArgumentException($"kCols ({kCols}) must be a positive multiple of 64.", nameof(kCols));
        int total = checked(batchSize * kCols);
        if (xBatch.Length < total) throw new ArgumentException($"xBatch too small ({xBatch.Length} < {total}).", nameof(xBatch));
        if (yBatch.Length < total) throw new ArgumentException($"yBatch too small ({yBatch.Length} < {total}).", nameof(yBatch));

        _gpu.MakeCurrent();
        IntPtr dX = IntPtr.Zero, dY = IntPtr.Zero;
        try
        {
            nuint bytes = (nuint)((long)total * sizeof(float));
            dX = _gpu.AllocateDevice(bytes);
            dY = _gpu.AllocateDevice(bytes);
            fixed (float* pX = xBatch) _gpu.CopyToDevice(dX, (IntPtr)pX, bytes);

            void** pArgs = stackalloc void*[4];
            pArgs[0] = &dX;
            pArgs[1] = &dY;
            pArgs[2] = &kCols;
            pArgs[3] = &batchSize;

            uint gridX = (uint)(kCols >> 6);
            CuDriver.Check(CuDriver.LaunchKernel(
                _fnWht64Transform, gridX, (uint)batchSize, 1, 32u, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero),
                "LaunchKernel(wht64_transform_f32_kernel)");
            _gpu.Synchronize();

            fixed (float* pY = yBatch) _gpu.CopyToHost((IntPtr)pY, dY, bytes);
        }
        finally
        {
            if (dX != IntPtr.Zero) _gpu.FreeDevice(dX);
            if (dY != IntPtr.Zero) _gpu.FreeDevice(dY);
        }
    }

    public void RotateKronecker(
        ReadOnlySpan<float> xBatch,
        ReadOnlySpan<float> pL,
        ReadOnlySpan<float> pR,
        int m,
        int n,
        int batchSize,
        Span<float> yBatch)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(m);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(n);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        int mn = checked(m * n);
        if (mn > 8192)
            throw new ArgumentOutOfRangeException(nameof(m), $"Kronecker hidden size m*n={mn} must be in [1, 8192].");
        int total = checked(batchSize * mn);
        if (xBatch.Length < total) throw new ArgumentException($"xBatch too small ({xBatch.Length} < {total}).", nameof(xBatch));
        if (yBatch.Length < total) throw new ArgumentException($"yBatch too small ({yBatch.Length} < {total}).", nameof(yBatch));
        if (pL.Length < checked(m * m)) throw new ArgumentException($"pL too small ({pL.Length} < {m * m}).", nameof(pL));
        if (pR.Length < checked(n * n)) throw new ArgumentException($"pR too small ({pR.Length} < {n * n}).", nameof(pR));

        _gpu.MakeCurrent();
        IntPtr dX = IntPtr.Zero, dPl = IntPtr.Zero, dPr = IntPtr.Zero, dY = IntPtr.Zero;
        try
        {
            dX = _gpu.AllocateDevice((nuint)((long)total * sizeof(float)));
            dPl = _gpu.AllocateDevice((nuint)((long)m * m * sizeof(float)));
            dPr = _gpu.AllocateDevice((nuint)((long)n * n * sizeof(float)));
            dY = _gpu.AllocateDevice((nuint)((long)total * sizeof(float)));

            fixed (float* pX = xBatch) _gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)((long)total * sizeof(float)));
            fixed (float* pL_ = pL) _gpu.CopyToDevice(dPl, (IntPtr)pL_, (nuint)((long)m * m * sizeof(float)));
            fixed (float* pR_ = pR) _gpu.CopyToDevice(dPr, (IntPtr)pR_, (nuint)((long)n * n * sizeof(float)));

            void** pArgs = stackalloc void*[7];
            pArgs[0] = &dX;
            pArgs[1] = &dPl;
            pArgs[2] = &dPr;
            pArgs[3] = &dY;
            pArgs[4] = &m;
            pArgs[5] = &n;
            pArgs[6] = &batchSize;

            uint sharedBytes = checked((uint)(mn * sizeof(float)));
            CuDriver.Check(CuDriver.LaunchKernel(
                _fnKroneckerRotate, (uint)batchSize, 1, 1, 256u, 1, 1, sharedBytes, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero),
                "LaunchKernel(flatquant_kronecker_rotate_kernel)");
            _gpu.Synchronize();

            fixed (float* pY = yBatch) _gpu.CopyToHost((IntPtr)pY, dY, (nuint)((long)total * sizeof(float)));
        }
        finally
        {
            if (dX != IntPtr.Zero) _gpu.FreeDevice(dX);
            if (dPl != IntPtr.Zero) _gpu.FreeDevice(dPl);
            if (dPr != IntPtr.Zero) _gpu.FreeDevice(dPr);
            if (dY != IntPtr.Zero) _gpu.FreeDevice(dY);
        }
    }

    public void GemvStrixe2Htq2(
        ReadOnlySpan<byte> q2Plane,
        ReadOnlySpan<ushort> scalesPlane,
        ReadOnlySpan<float> xWht64,
        Span<float> yOut,
        int rows,
        int kCols)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (rows <= 0 || kCols <= 0 || (kCols & 63) != 0)
            throw new ArgumentException("rows > 0 and kCols % 64 == 0 required.");
        int q2Len = checked(rows * (kCols >> 2));
        int scCount = checked(rows * (kCols >> 6));
        if (q2Plane.Length < q2Len) throw new ArgumentException($"q2Plane too small ({q2Plane.Length} < {q2Len}).", nameof(q2Plane));
        if (scalesPlane.Length < scCount) throw new ArgumentException($"scalesPlane too small ({scalesPlane.Length} < {scCount}).", nameof(scalesPlane));
        if (xWht64.Length < kCols) throw new ArgumentException($"xWht64 too small ({xWht64.Length} < {kCols}).", nameof(xWht64));
        if (yOut.Length < rows) throw new ArgumentException($"yOut too small ({yOut.Length} < {rows}).", nameof(yOut));

        _gpu.MakeCurrent();
        IntPtr dQ2 = IntPtr.Zero, dSc = IntPtr.Zero, dX = IntPtr.Zero, dY = IntPtr.Zero;
        try
        {
            nuint q2Bytes = (nuint)checked((long)rows * (kCols >> 2));
            nuint scBytes = (nuint)checked((long)rows * (kCols >> 6) * sizeof(ushort));
            dQ2 = _gpu.AllocateDevice(q2Bytes);
            dSc = _gpu.AllocateDevice(scBytes);
            dX = _gpu.AllocateDevice((nuint)((long)kCols * sizeof(float)));
            dY = _gpu.AllocateDevice((nuint)((long)rows * sizeof(float)));

            fixed (byte* pQ2 = q2Plane) _gpu.CopyToDevice(dQ2, (IntPtr)pQ2, q2Bytes);
            fixed (ushort* pSc = scalesPlane) _gpu.CopyToDevice(dSc, (IntPtr)pSc, scBytes);
            fixed (float* pX = xWht64) _gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)((long)kCols * sizeof(float)));

            void** pArgs = stackalloc void*[6];
            pArgs[0] = &dQ2;
            pArgs[1] = &dSc;
            pArgs[2] = &dX;
            pArgs[3] = &dY;
            pArgs[4] = &rows;
            pArgs[5] = &kCols;

            uint gridX = (uint)((rows + 3) / 4);
            CuDriver.Check(CuDriver.LaunchKernel(
                _fnGemvStrixe2Htq2, gridX, 1, 1, 128u, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero),
                "LaunchKernel(gemv_strixe2_htq2_kernel)");
            _gpu.Synchronize();

            fixed (float* pY = yOut) _gpu.CopyToHost((IntPtr)pY, dY, (nuint)((long)rows * sizeof(float)));
        }
        finally
        {
            if (dQ2 != IntPtr.Zero) _gpu.FreeDevice(dQ2);
            if (dSc != IntPtr.Zero) _gpu.FreeDevice(dSc);
            if (dX != IntPtr.Zero) _gpu.FreeDevice(dX);
            if (dY != IntPtr.Zero) _gpu.FreeDevice(dY);
        }
    }

    /// <summary>
    /// Executes the high-throughput <c>HTQ2-LUT256-DP4A</c> (<c>1 KiB</c> SMEM LUT + <c>LDG.E.128</c> + <c>IDP4A</c>
    /// + Zero-<c>I2F</c>) GEMV kernel over the frozen <c>#304 STRIXE2</c> SoA payload.
    /// When <paramref name="inputAlreadyWht64"/> is <c>false</c>, runs fused <c>wht64_to_q8_64_kernel</c> in one launch.
    /// </summary>
    public void GemvStrixe2Htq2Dp4a(
        ReadOnlySpan<byte> q2Plane,
        ReadOnlySpan<ushort> scalesPlane,
        ReadOnlySpan<float> xInput,
        Span<float> yOut,
        int rows,
        int kCols,
        bool inputAlreadyWht64 = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!SupportsHtq2Dp4a)
            throw new NotSupportedException("Loaded CUBIN does not export gemv_strixe2_htq2_dp4a_kernel.");
        if (rows <= 0 || kCols <= 0 || (kCols & 63) != 0)
            throw new ArgumentException("rows > 0 and kCols % 64 == 0 required.");
        int q2Len = checked(rows * (kCols >> 2));
        int scCount = checked(rows * (kCols >> 6));
        if (q2Plane.Length < q2Len) throw new ArgumentException($"q2Plane too small ({q2Plane.Length} < {q2Len}).", nameof(q2Plane));
        if (scalesPlane.Length < scCount) throw new ArgumentException($"scalesPlane too small ({scalesPlane.Length} < {scCount}).", nameof(scalesPlane));
        if (xInput.Length < kCols) throw new ArgumentException($"xInput too small ({xInput.Length} < {kCols}).", nameof(xInput));
        if (yOut.Length < rows) throw new ArgumentException($"yOut too small ({yOut.Length} < {rows}).", nameof(yOut));

        _gpu.MakeCurrent();
        IntPtr dQ2 = IntPtr.Zero, dSc = IntPtr.Zero, dX = IntPtr.Zero, dXQ8 = IntPtr.Zero, dXSc = IntPtr.Zero, dY = IntPtr.Zero;
        try
        {
            nuint q2Bytes = (nuint)checked((long)rows * (kCols >> 2));
            nuint scBytes = (nuint)checked((long)rows * (kCols >> 6) * sizeof(ushort));
            dQ2 = _gpu.AllocateDevice(q2Bytes);
            dSc = _gpu.AllocateDevice(scBytes);
            dX = _gpu.AllocateDevice((nuint)((long)kCols * sizeof(float)));
            dXQ8 = _gpu.AllocateDevice((nuint)kCols);
            dXSc = _gpu.AllocateDevice((nuint)((long)(kCols >> 6) * sizeof(float)));
            dY = _gpu.AllocateDevice((nuint)((long)rows * sizeof(float)));

            fixed (byte* pQ2 = q2Plane) _gpu.CopyToDevice(dQ2, (IntPtr)pQ2, q2Bytes);
            fixed (ushort* pSc = scalesPlane) _gpu.CopyToDevice(dSc, (IntPtr)pSc, scBytes);
            fixed (float* pX = xInput) _gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)((long)kCols * sizeof(float)));

            int batch1 = 1;
            void** pQuantArgs = stackalloc void*[5];
            pQuantArgs[0] = &dX;
            pQuantArgs[1] = &dXQ8;
            pQuantArgs[2] = &dXSc;
            pQuantArgs[3] = &kCols;
            pQuantArgs[4] = &batch1;
            IntPtr fnQuant = inputAlreadyWht64 ? _fnQuantF32ToQ8_64 : _fnWht64ToQ8_64;
            CuDriver.Check(CuDriver.LaunchKernel(
                fnQuant, (uint)(kCols >> 6), 1, 1, 32u, 1, 1, 0, IntPtr.Zero, (IntPtr)pQuantArgs, IntPtr.Zero),
                "LaunchKernel(htq2_q8_64_quant)");

            void** pGemvArgs = stackalloc void*[7];
            pGemvArgs[0] = &dQ2;
            pGemvArgs[1] = &dSc;
            pGemvArgs[2] = &dXQ8;
            pGemvArgs[3] = &dXSc;
            pGemvArgs[4] = &dY;
            pGemvArgs[5] = &rows;
            pGemvArgs[6] = &kCols;
            uint gridX = (uint)((rows + 7) / 8);
            CuDriver.Check(CuDriver.LaunchKernel(
                _fnGemvStrixe2Htq2Dp4a, gridX, 1, 1, 128u, 1, 1, 0, IntPtr.Zero, (IntPtr)pGemvArgs, IntPtr.Zero),
                "LaunchKernel(gemv_strixe2_htq2_dp4a_kernel)");
            _gpu.Synchronize();

            fixed (float* pY = yOut) _gpu.CopyToHost((IntPtr)pY, dY, (nuint)((long)rows * sizeof(float)));
        }
        finally
        {
            if (dQ2 != IntPtr.Zero) _gpu.FreeDevice(dQ2);
            if (dSc != IntPtr.Zero) _gpu.FreeDevice(dSc);
            if (dX != IntPtr.Zero) _gpu.FreeDevice(dX);
            if (dXQ8 != IntPtr.Zero) _gpu.FreeDevice(dXQ8);
            if (dXSc != IntPtr.Zero) _gpu.FreeDevice(dXSc);
            if (dY != IntPtr.Zero) _gpu.FreeDevice(dY);
        }
    }

    /// <summary>
    /// Runs an on-GPU CUDA-event-timed cold-DRAM comparison between legacy FP32
    /// <c>gemv_strixe2_htq2_kernel</c> and <c>gemv_strixe2_htq2_dp4a_kernel</c> (including L2 flush),
    /// returning latency, physical GB/s, Q4-equivalent GB/s, and FP32-vs-DP4A parity metrics.
    /// </summary>
    public (double LegacyUs, double Dp4aUs, double Speedup, double Dp4aPhysGBs, double CosSim, float MaxAbsErr, bool HasNonFinite)
        BenchmarkHtq2LegacyVsDp4a(
            ReadOnlySpan<byte> q2Plane,
            ReadOnlySpan<ushort> scalesPlane,
            ReadOnlySpan<float> xWht64,
            int rows,
            int kCols,
            int warmupIters = 5,
            int measureIters = 30)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!SupportsHtq2Dp4a)
            throw new NotSupportedException("Loaded CUBIN does not export gemv_strixe2_htq2_dp4a_kernel.");

        _gpu.MakeCurrent();
        nuint q2Bytes = (nuint)checked((long)rows * (kCols >> 2));
        nuint scBytes = (nuint)checked((long)rows * (kCols >> 6) * sizeof(ushort));
        nuint payloadBytes = q2Bytes + scBytes;
        // Multi-slot weight ring (> 64 MiB >> 32 MiB RTX 4060 L2 & 2.25 MiB RTX 3060 L2) ensures
        // every iteration streams from cold DRAM without WDDM per-iteration synchronize overhead.
        int slots = Math.Max(2, (int)((64UL * 1024 * 1024) / Math.Max(1UL, (ulong)payloadBytes)) + 1);

        IntPtr[] dQ2s = new IntPtr[slots];
        IntPtr[] dScs = new IntPtr[slots];
        IntPtr dX = IntPtr.Zero, dXQ8 = IntPtr.Zero, dXSc = IntPtr.Zero;
        IntPtr dYLeg = IntPtr.Zero, dYDp = IntPtr.Zero;
        IntPtr ev0 = IntPtr.Zero, ev1 = IntPtr.Zero;
        try
        {
            for (int sl = 0; sl < slots; sl++)
            {
                dQ2s[sl] = _gpu.AllocateDevice(q2Bytes);
                dScs[sl] = _gpu.AllocateDevice(scBytes);
                fixed (byte* pQ2 = q2Plane) _gpu.CopyToDevice(dQ2s[sl], (IntPtr)pQ2, q2Bytes);
                fixed (ushort* pSc = scalesPlane) _gpu.CopyToDevice(dScs[sl], (IntPtr)pSc, scBytes);
            }
            dX = _gpu.AllocateDevice((nuint)((long)kCols * sizeof(float)));
            dXQ8 = _gpu.AllocateDevice((nuint)kCols);
            dXSc = _gpu.AllocateDevice((nuint)((long)(kCols >> 6) * sizeof(float)));
            dYLeg = _gpu.AllocateDevice((nuint)((long)rows * sizeof(float)));
            dYDp = _gpu.AllocateDevice((nuint)((long)rows * sizeof(float)));
            CuDriver.Check(CuDriver.EventCreate(out ev0, 0), "EventCreate(0)");
            CuDriver.Check(CuDriver.EventCreate(out ev1, 0), "EventCreate(1)");

            fixed (float* pX = xWht64) _gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)((long)kCols * sizeof(float)));

            int batch1 = 1;
            void** pQ = stackalloc void*[5];
            pQ[0] = &dX; pQ[1] = &dXQ8; pQ[2] = &dXSc; pQ[3] = &kCols; pQ[4] = &batch1;
            CuDriver.Check(CuDriver.LaunchKernel(_fnQuantF32ToQ8_64, (uint)(kCols >> 6), 1, 1, 32u, 1, 1, 0, IntPtr.Zero, (IntPtr)pQ, IntPtr.Zero), "QuantQ8_64");

            IntPtr curQ2 = IntPtr.Zero, curSc = IntPtr.Zero;
            void** pLeg = stackalloc void*[6];
            pLeg[0] = &curQ2; pLeg[1] = &curSc; pLeg[2] = &dX; pLeg[3] = &dYLeg; pLeg[4] = &rows; pLeg[5] = &kCols;

            void** pDp = stackalloc void*[7];
            pDp[0] = &curQ2; pDp[1] = &curSc; pDp[2] = &dXQ8; pDp[3] = &dXSc; pDp[4] = &dYDp; pDp[5] = &rows; pDp[6] = &kCols;

            uint gridLeg = (uint)((rows + 3) / 4);
            uint gridDp = (uint)((rows + 7) / 8);
            for (int i = 0; i < warmupIters; i++)
            {
                curQ2 = dQ2s[i % slots]; curSc = dScs[i % slots];
                CuDriver.Check(CuDriver.LaunchKernel(_fnGemvStrixe2Htq2, gridLeg, 1, 1, 128u, 1, 1, 0, IntPtr.Zero, (IntPtr)pLeg, IntPtr.Zero), "WarmLeg");
                CuDriver.Check(CuDriver.LaunchKernel(_fnGemvStrixe2Htq2Dp4a, gridDp, 1, 1, 128u, 1, 1, 0, IntPtr.Zero, (IntPtr)pDp, IntPtr.Zero), "WarmDp");
            }
            _gpu.Synchronize();

            CuDriver.Check(CuDriver.EventRecord(ev0, IntPtr.Zero), "Rec0");
            for (int i = 0; i < measureIters; i++)
            {
                curQ2 = dQ2s[i % slots]; curSc = dScs[i % slots];
                CuDriver.Check(CuDriver.LaunchKernel(_fnGemvStrixe2Htq2, gridLeg, 1, 1, 128u, 1, 1, 0, IntPtr.Zero, (IntPtr)pLeg, IntPtr.Zero), "Leg");
            }
            CuDriver.Check(CuDriver.EventRecord(ev1, IntPtr.Zero), "Rec1");
            CuDriver.Check(CuDriver.EventSynchronize(ev1), "Sync1");
            CuDriver.Check(CuDriver.EventElapsedTime(out float sumLegMs, ev0, ev1), "ElapLeg");

            CuDriver.Check(CuDriver.EventRecord(ev0, IntPtr.Zero), "Rec0d");
            for (int i = 0; i < measureIters; i++)
            {
                curQ2 = dQ2s[i % slots]; curSc = dScs[i % slots];
                CuDriver.Check(CuDriver.LaunchKernel(_fnGemvStrixe2Htq2Dp4a, gridDp, 1, 1, 128u, 1, 1, 0, IntPtr.Zero, (IntPtr)pDp, IntPtr.Zero), "Dp");
            }
            CuDriver.Check(CuDriver.EventRecord(ev1, IntPtr.Zero), "Rec1d");
            CuDriver.Check(CuDriver.EventSynchronize(ev1), "Sync1d");
            CuDriver.Check(CuDriver.EventElapsedTime(out float sumDpMs, ev0, ev1), "ElapDp");

            float[] hLeg = new float[rows];
            float[] hDp = new float[rows];
            fixed (float* pL = hLeg) _gpu.CopyToHost((IntPtr)pL, dYLeg, (nuint)((long)rows * sizeof(float)));
            fixed (float* pD = hDp) _gpu.CopyToHost((IntPtr)pD, dYDp, (nuint)((long)rows * sizeof(float)));

            double dot = 0, nL = 0, nD = 0;
            float maxAbs = 0f;
            bool nonFin = false;
            for (int r = 0; r < rows; r++)
            {
                float a = hLeg[r], b = hDp[r];
                if (!float.IsFinite(a) || !float.IsFinite(b)) { nonFin = true; continue; }
                dot += (double)a * b;
                nL += (double)a * a;
                nD += (double)b * b;
                float diff = MathF.Abs(a - b);
                if (diff > maxAbs) maxAbs = diff;
            }
            double cos = dot / (Math.Sqrt(nL * nD) + 1e-30);
            double legUs = (sumLegMs * 1000.0) / measureIters;
            double dpUs = (sumDpMs * 1000.0) / measureIters;
            double physGbs = ((double)payloadBytes / (dpUs * 1e-6)) / 1e9;
            return (legUs, dpUs, legUs / dpUs, physGbs, cos, maxAbs, nonFin);
        }
        finally
        {
            if (ev0 != IntPtr.Zero) CuDriver.EventDestroy(ev0);
            if (ev1 != IntPtr.Zero) CuDriver.EventDestroy(ev1);
            for (int sl = 0; sl < slots; sl++)
            {
                if (dQ2s[sl] != IntPtr.Zero) _gpu.FreeDevice(dQ2s[sl]);
                if (dScs[sl] != IntPtr.Zero) _gpu.FreeDevice(dScs[sl]);
            }
            if (dX != IntPtr.Zero) _gpu.FreeDevice(dX);
            if (dXQ8 != IntPtr.Zero) _gpu.FreeDevice(dXQ8);
            if (dXSc != IntPtr.Zero) _gpu.FreeDevice(dXSc);
            if (dYLeg != IntPtr.Zero) _gpu.FreeDevice(dYLeg);
            if (dYDp != IntPtr.Zero) _gpu.FreeDevice(dYDp);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_module != IntPtr.Zero)
        {
            _gpu.MakeCurrent();
            CuDriver.ModuleUnload(_module);
            _module = IntPtr.Zero;
        }
    }
}
