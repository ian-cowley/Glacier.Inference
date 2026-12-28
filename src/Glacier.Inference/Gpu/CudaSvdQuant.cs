namespace Glacier.Inference.Gpu;

using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;

/// <summary>
/// Packed SVDQuant (<c>Nunchaku</c>) weight matrix: symmetric per-group signed INT4 main branch
/// (<c>W_s4 [M, K/8]</c>, <c>W_sc [M, K/G]</c>) plus optional FP16 low-rank residual branch
/// (<c>L1 [M, R]</c>, <c>L2 [R, K]</c>) and optional FP32 bias (<c>Bias [M]</c>).
/// </summary>
public sealed class SvdQuantPackedMatrix
{
    public required int M { get; init; }
    public required int K { get; init; }
    public required int GroupSize { get; init; }
    public required int Rank { get; init; }
    public required uint[] WS4 { get; init; }
    public required ushort[] WScFp16 { get; init; }
    public ushort[]? L1Fp16 { get; init; }
    public ushort[]? L2Fp16 { get; init; }
    public float[]? Bias { get; init; }

    public bool HasLora => Rank == 32 && L1Fp16 != null && L2Fp16 != null;
    public long PackedBytes =>
        (long)WS4.Length * sizeof(uint) +
        (long)WScFp16.Length * sizeof(ushort) +
        (L1Fp16 != null ? (long)L1Fp16.Length * sizeof(ushort) : 0L) +
        (L2Fp16 != null ? (long)L2Fp16.Length * sizeof(ushort) : 0L) +
        (Bias != null ? (long)Bias.Length * sizeof(float) : 0L);
}

/// <summary>
/// Pure-C# SVDQuant (<c>Nunchaku</c>) packer and randomized subspace-iteration Rank-32 residual extractor.
/// Zero Python or external native dependencies; Native AOT compatible.
/// </summary>
public static unsafe class SvdQuantizer
{
    public const int DefaultGroupSize = 128;
    public const int SupportedLoraRank = 32;

    public static long EstimatePackedBytes(int mRows, int kCols, int groupSize = DefaultGroupSize, int rank = SupportedLoraRank)
    {
        long wBytes = (long)mRows * (kCols / 2);
        long scBytes = (long)mRows * (kCols / groupSize) * sizeof(ushort);
        long loraBytes = rank > 0 ? (long)(mRows + kCols) * rank * sizeof(ushort) : 0L;
        return wBytes + scBytes + loraBytes;
    }

    public static double EstimateVramReductionFactor(int mRows, int kCols, int groupSize = DefaultGroupSize, int rank = SupportedLoraRank)
    {
        double fp16Bytes = (double)mRows * kCols * sizeof(ushort);
        double packedBytes = EstimatePackedBytes(mRows, kCols, groupSize, rank);
        return packedBytes > 0 ? fp16Bytes / packedBytes : 0.0;
    }

    public static SvdQuantPackedMatrix PackPlainW4(float* weightsF32, int mRows, int kCols, int groupSize = DefaultGroupSize, float[]? bias = null)
    {
        ValidateShape(mRows, kCols, groupSize, rank: 0, bias);
        QuantizeMatrixS4(weightsF32, mRows, kCols, groupSize, out uint[] wS4, out ushort[] wSc);
        return new SvdQuantPackedMatrix
        {
            M = mRows,
            K = kCols,
            GroupSize = groupSize,
            Rank = 0,
            WS4 = wS4,
            WScFp16 = wSc,
            Bias = bias != null ? (float[])bias.Clone() : null
        };
    }

    /// <summary>
    /// Extracts a Rank-32 FP16 low-rank branch (<c>L1 [M, 32]</c>, <c>L2 [32, K]</c>) via orthonormal
    /// subspace iteration on <paramref name="weightsF32"/>, then quantizes the smoothed residual
    /// <c>W - L1 * L2</c> into symmetric per-group signed INT4 (<c>groupSize</c> = 64 or 128).
    /// </summary>
    public static SvdQuantPackedMatrix PackWithResidualRank32(
        float* weightsF32,
        int mRows,
        int kCols,
        int groupSize = DefaultGroupSize,
        int powerIters = 4,
        float[]? bias = null,
        int seed = 1337)
    {
        ValidateShape(mRows, kCols, groupSize, SupportedLoraRank, bias);
        if (powerIters < 1) powerIters = 1;

        const int R = SupportedLoraRank;
        // Orthonormal basis Q [M, R] via randomized range finder: Y = W * Omega, Q = orth(Y),
        // alternating Z = W^T * Q, Y = W * Z, Q = orth(Y), then B = Q^T * W => W ≈ Q * B.
        float[] q = new float[(long)mRows * R];
        float[] z = new float[(long)kCols * R];
        var rng = new Random(seed);
        for (long i = 0; i < z.Length; i++)
            z[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        OrthonormalizeColumns(z, kCols, R);

        float[] wArr = new float[(long)mRows * kCols];
        fixed (float* pW = wArr)
            Buffer.MemoryCopy(weightsF32, pW, (ulong)(wArr.Length * sizeof(float)), (ulong)(wArr.Length * sizeof(float)));

        for (int it = 0; it < powerIters; it++)
        {
            // Q = W * Z  [M, R]
            Parallel.For(0, mRows, m =>
            {
                int wOff = m * kCols;
                int qOff = m * R;
                for (int r = 0; r < R; r++) q[qOff + r] = 0f;
                for (int k = 0; k < kCols; k++)
                {
                    float wv = wArr[wOff + k];
                    int zOff = k * R;
                    for (int r = 0; r < R; r++) q[qOff + r] += wv * z[zOff + r];
                }
            });
            OrthonormalizeColumns(q, mRows, R);

            // Z = W^T * Q  [K, R]
            Array.Clear(z);
            Parallel.For(0, kCols, k =>
            {
                int zOff = k * R;
                for (int m = 0; m < mRows; m++)
                {
                    float wv = wArr[m * kCols + k];
                    int qOff = m * R;
                    for (int r = 0; r < R; r++) z[zOff + r] += wv * q[qOff + r];
                }
            });
            if (it + 1 < powerIters)
                OrthonormalizeColumns(z, kCols, R);
        }

        // Convert L1 = Q [M, R] and L2 = Z^T [R, K] to FP16, then subtract FP16-rounded L1 * L2 from W before INT4 quant.
        ushort[] l1Fp16 = new ushort[(long)mRows * R];
        ushort[] l2Fp16 = new ushort[(long)R * kCols];
        float[] residual = new float[(long)mRows * kCols];

        for (int m = 0; m < mRows; m++)
            for (int r = 0; r < R; r++)
                l1Fp16[m * R + r] = BitConverter.HalfToUInt16Bits((Half)q[m * R + r]);

        for (int r = 0; r < R; r++)
            for (int k = 0; k < kCols; k++)
                l2Fp16[r * kCols + k] = BitConverter.HalfToUInt16Bits((Half)z[k * R + r]);

        Parallel.For(0, mRows, m =>
        {
            int wOff = m * kCols;
            int l1Off = m * R;
            for (int k = 0; k < kCols; k++)
            {
                double lr = 0.0;
                for (int r = 0; r < R; r++)
                {
                    float a = (float)BitConverter.UInt16BitsToHalf(l1Fp16[l1Off + r]);
                    float b = (float)BitConverter.UInt16BitsToHalf(l2Fp16[r * kCols + k]);
                    lr += (double)a * b;
                }
                residual[wOff + k] = wArr[wOff + k] - (float)lr;
            }
        });

        uint[] wS4;
        ushort[] wSc;
        fixed (float* pRes = residual)
            QuantizeMatrixS4(pRes, mRows, kCols, groupSize, out wS4, out wSc);

        return new SvdQuantPackedMatrix
        {
            M = mRows,
            K = kCols,
            GroupSize = groupSize,
            Rank = R,
            WS4 = wS4,
            WScFp16 = wSc,
            L1Fp16 = l1Fp16,
            L2Fp16 = l2Fp16,
            Bias = bias != null ? (float[])bias.Clone() : null
        };
    }

    public static void DequantizeToFloat(SvdQuantPackedMatrix mat, Span<float> dst)
    {
        ArgumentNullException.ThrowIfNull(mat);
        int mRows = mat.M, kCols = mat.K, gSize = mat.GroupSize;
        if (dst.Length < mRows * kCols)
            throw new ArgumentException($"Destination too short: need {mRows * kCols}, got {dst.Length}.", nameof(dst));

        int kU32 = kCols >> 3;
        int nGroups = kCols / gSize;
        int uPerG = gSize >> 3;

        for (int m = 0; m < mRows; m++)
        {
            for (int g = 0; g < nGroups; g++)
            {
                float sw = (float)BitConverter.UInt16BitsToHalf(mat.WScFp16[m * nGroups + g]);
                for (int u = 0; u < uPerG; u++)
                {
                    uint packed = mat.WS4[m * kU32 + g * uPerG + u];
                    int kBase = g * gSize + (u << 3);
                    for (int j = 0; j < 8; j++)
                    {
                        int q = ((int)(packed << (28 - j * 4))) >> 28;
                        double val = (double)q * sw;
                        if (mat.HasLora)
                        {
                            for (int r = 0; r < 32; r++)
                            {
                                float l1 = (float)BitConverter.UInt16BitsToHalf(mat.L1Fp16![m * 32 + r]);
                                float l2 = (float)BitConverter.UInt16BitsToHalf(mat.L2Fp16![r * kCols + kBase + j]);
                                val += (double)l1 * l2;
                            }
                        }
                        dst[m * kCols + kBase + j] = (float)val;
                    }
                }
            }
        }
    }

    private static void ValidateShape(int mRows, int kCols, int groupSize, int rank, float[]? bias)
    {
        if (mRows <= 0 || kCols <= 0)
            throw new ArgumentOutOfRangeException(nameof(mRows), $"Matrix dimensions must be positive (M={mRows}, K={kCols}).");
        if (groupSize is not (64 or 128))
            throw new ArgumentException($"SVDQuant groupSize must be 64 or 128 (got {groupSize}).", nameof(groupSize));
        if ((kCols % groupSize) != 0)
            throw new ArgumentException($"K={kCols} must be divisible by groupSize={groupSize}.", nameof(kCols));
        if (rank is not (0 or SupportedLoraRank))
            throw new ArgumentException($"SVDQuant rank must be 0 or 32 (got {rank}).", nameof(rank));
        if (bias != null && bias.Length < mRows)
            throw new ArgumentException($"Bias length {bias.Length} < M={mRows}.", nameof(bias));
    }

    private static void QuantizeMatrixS4(float* src, int mRows, int kCols, int groupSize, out uint[] wS4, out ushort[] wSc)
    {
        int kU32 = kCols >> 3;
        int nGroups = kCols / groupSize;
        int uPerG = groupSize >> 3;
        wS4 = new uint[(long)mRows * kU32];
        wSc = new ushort[(long)mRows * nGroups];

        for (int r = 0; r < mRows; r++)
        {
            float* row = src + (long)r * kCols;
            for (int g = 0; g < nGroups; g++)
            {
                float* gp = row + g * groupSize;
                float amax = 0f;
                for (int i = 0; i < groupSize; i++)
                {
                    float a = MathF.Abs(gp[i]);
                    if (a > amax) amax = a;
                }
                float sc = amax / 7.0f;
                Half scHalf = (Half)sc;
                float scQ = (float)scHalf;
                float inv = scQ > 1e-8f ? 1.0f / scQ : 0f;
                wSc[r * nGroups + g] = BitConverter.HalfToUInt16Bits(scHalf);

                for (int u = 0; u < uPerG; u++)
                {
                    uint packed = 0;
                    for (int j = 0; j < 8; j++)
                    {
                        int q = Math.Clamp((int)MathF.Round(gp[u * 8 + j] * inv), -7, 7);
                        packed |= ((uint)(q & 0xF)) << (j * 4);
                    }
                    wS4[r * kU32 + g * uPerG + u] = packed;
                }
            }
        }
    }

    private static void OrthonormalizeColumns(float[] mat, int rows, int cols)
    {
        // Modified Gram-Schmidt (2 passes for numerical orthogonality).
        for (int pass = 0; pass < 2; pass++)
        {
            for (int c = 0; c < cols; c++)
            {
                for (int p = 0; p < c; p++)
                {
                    double dot = 0.0;
                    for (int r = 0; r < rows; r++)
                        dot += (double)mat[r * cols + p] * mat[r * cols + c];
                    float d = (float)dot;
                    for (int r = 0; r < rows; r++)
                        mat[r * cols + c] -= d * mat[r * cols + p];
                }
                double n2 = 0.0;
                for (int r = 0; r < rows; r++)
                {
                    float v = mat[r * cols + c];
                    n2 += (double)v * v;
                }
                float norm = (float)Math.Sqrt(n2);
                if (norm > 1e-12f)
                {
                    float inv = 1.0f / norm;
                    for (int r = 0; r < rows; r++)
                        mat[r * cols + c] *= inv;
                }
            }
        }
    }
}

/// <summary>
/// Pure C# CUDA Driver API (<c>nvcuda.dll</c> / <c>libcuda.so.1</c>) runner for fused SVDQuant
/// (<c>W4A4</c> INT4 Tensor Core + in-register FP16 Rank-32 epilogue + optional FP32 bias).
/// Zero cuBLAS or external DLL dependencies; uses embedded <c>kernels.cubin</c>.
/// Fast path runs on SM80/SM86/SM89/SM90; graceful portable fallback on SM75.
/// </summary>
public sealed unsafe class CudaSvdQuantRunner : IDisposable
{
    private readonly GpuContext _ctx;
    private readonly bool _ownsContext;
    private IntPtr _module;
    private IntPtr _fnQuantF16G64;
    private IntPtr _fnQuantF16G128;
    private IntPtr _fnQuantF32G64;
    private IntPtr _fnQuantF32G128;
    private IntPtr _fnLoraDown;
    private IntPtr _fnFusedG64;
    private IntPtr _fnFusedG128;
    private IntPtr _fnSepG64;
    private IntPtr _fnSepG128;

    private IntPtr _dXs4;
    private nuint _capXs4;
    private IntPtr _dXsc;
    private nuint _capXsc;
    private IntPtr _dXf16;
    private nuint _capXf16;
    private IntPtr _dH;
    private nuint _capH;
    private bool _disposed;

    public string DeviceName => _ctx.DeviceName;
    public bool UsesTensorCoreMma => _ctx.ComputeCapability.Major >= 8;

    public sealed class DeviceLayer : IDisposable
    {
        private readonly GpuContext _ctx;
        public IntPtr WS4, WSc, L1, L2, Bias;
        public int M, K, GroupSize, Rank;
        public bool HasLora => Rank == 32 && L1 != IntPtr.Zero && L2 != IntPtr.Zero;

        internal DeviceLayer(GpuContext ctx) => _ctx = ctx;

        public void Dispose()
        {
            _ctx.FreeDevice(WS4); WS4 = IntPtr.Zero;
            _ctx.FreeDevice(WSc); WSc = IntPtr.Zero;
            _ctx.FreeDevice(L1); L1 = IntPtr.Zero;
            _ctx.FreeDevice(L2); L2 = IntPtr.Zero;
            _ctx.FreeDevice(Bias); Bias = IntPtr.Zero;
        }
    }

    public CudaSvdQuantRunner(int deviceOrdinal = 0) : this(new GpuContext(deviceOrdinal), ownsContext: true) { }

    public CudaSvdQuantRunner(GpuContext ctx, bool ownsContext = false)
    {
        _ctx = ctx;
        _ownsContext = ownsContext;
        _ctx.MakeCurrent();

        byte[] cubin = KernelCompiler.GetOrCompileKernels(_ctx.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out _module, cubin), "cuModuleLoadData(svdquant)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnQuantF16G64, _module, "svdquant_quant_fp16_to_s4_g64_kernel"), "get(svdquant_quant_fp16_to_s4_g64_kernel)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnQuantF16G128, _module, "svdquant_quant_fp16_to_s4_g128_kernel"), "get(svdquant_quant_fp16_to_s4_g128_kernel)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnQuantF32G64, _module, "svdquant_quant_fp32_to_s4_f16_g64_kernel"), "get(svdquant_quant_fp32_to_s4_f16_g64_kernel)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnQuantF32G128, _module, "svdquant_quant_fp32_to_s4_f16_g128_kernel"), "get(svdquant_quant_fp32_to_s4_f16_g128_kernel)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnLoraDown, _module, "svdquant_lora_down_f16_kernel"), "get(svdquant_lora_down_f16_kernel)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnFusedG64, _module, "svdquant_w4a4_mma_s4_g64_fused_kernel"), "get(svdquant_w4a4_mma_s4_g64_fused_kernel)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnFusedG128, _module, "svdquant_w4a4_mma_s4_g128_fused_kernel"), "get(svdquant_w4a4_mma_s4_g128_fused_kernel)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSepG64, _module, "svdquant_w4a4_mma_s4_g64_sep_kernel"), "get(svdquant_w4a4_mma_s4_g64_sep_kernel)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnSepG128, _module, "svdquant_w4a4_mma_s4_g128_sep_kernel"), "get(svdquant_w4a4_mma_s4_g128_sep_kernel)");
    }

    public DeviceLayer Upload(SvdQuantPackedMatrix mat)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(mat);
        if (mat.M <= 0 || mat.K <= 0)
            throw new ArgumentOutOfRangeException(nameof(mat), $"Matrix dimensions must be positive (M={mat.M}, K={mat.K}).");
        if (mat.GroupSize is not (64 or 128) || (mat.K % mat.GroupSize) != 0)
            throw new ArgumentException($"Invalid GroupSize={mat.GroupSize} for K={mat.K} (must be 64 or 128 and divide K).", nameof(mat));
        if (mat.Rank is not (0 or SvdQuantizer.SupportedLoraRank))
            throw new ArgumentException($"Unsupported Rank={mat.Rank} (must be 0 or 32).", nameof(mat));

        long expectedWs4 = (long)mat.M * (mat.K >> 3);
        long expectedWsc = (long)mat.M * (mat.K / mat.GroupSize);
        if (mat.WS4 == null || mat.WS4.Length < expectedWs4)
            throw new ArgumentException($"WS4 length {mat.WS4?.Length ?? 0} < required {expectedWs4}.", nameof(mat));
        if (mat.WScFp16 == null || mat.WScFp16.Length < expectedWsc)
            throw new ArgumentException($"WScFp16 length {mat.WScFp16?.Length ?? 0} < required {expectedWsc}.", nameof(mat));
        if (mat.HasLora)
        {
            long expectedL1 = (long)mat.M * SvdQuantizer.SupportedLoraRank;
            long expectedL2 = (long)SvdQuantizer.SupportedLoraRank * mat.K;
            if (mat.L1Fp16!.Length < expectedL1)
                throw new ArgumentException($"L1Fp16 length {mat.L1Fp16.Length} < required {expectedL1}.", nameof(mat));
            if (mat.L2Fp16!.Length < expectedL2)
                throw new ArgumentException($"L2Fp16 length {mat.L2Fp16.Length} < required {expectedL2}.", nameof(mat));
        }
        if (mat.Bias != null && mat.Bias.Length < mat.M)
            throw new ArgumentException($"Bias length {mat.Bias.Length} < required {mat.M}.", nameof(mat));

        _ctx.MakeCurrent();

        var layer = new DeviceLayer(_ctx) { M = mat.M, K = mat.K, GroupSize = mat.GroupSize, Rank = mat.Rank };
        try
        {
            nuint ws4Bytes = checked((nuint)(expectedWs4 * sizeof(uint)));
            nuint wscBytes = checked((nuint)(expectedWsc * sizeof(ushort)));
            layer.WS4 = _ctx.AllocateDevice(ws4Bytes);
            layer.WSc = _ctx.AllocateDevice(wscBytes);
            fixed (uint* pW = mat.WS4) _ctx.CopyToDevice(layer.WS4, (IntPtr)pW, ws4Bytes);
            fixed (ushort* pS = mat.WScFp16) _ctx.CopyToDevice(layer.WSc, (IntPtr)pS, wscBytes);

            if (mat.HasLora)
            {
                nuint l1Bytes = checked((nuint)((long)mat.M * SvdQuantizer.SupportedLoraRank * sizeof(ushort)));
                nuint l2Bytes = checked((nuint)((long)SvdQuantizer.SupportedLoraRank * mat.K * sizeof(ushort)));
                layer.L1 = _ctx.AllocateDevice(l1Bytes);
                layer.L2 = _ctx.AllocateDevice(l2Bytes);
                fixed (ushort* p1 = mat.L1Fp16) _ctx.CopyToDevice(layer.L1, (IntPtr)p1, l1Bytes);
                fixed (ushort* p2 = mat.L2Fp16) _ctx.CopyToDevice(layer.L2, (IntPtr)p2, l2Bytes);
            }
            if (mat.Bias != null)
            {
                nuint bBytes = checked((nuint)((long)mat.M * sizeof(float)));
                layer.Bias = _ctx.AllocateDevice(bBytes);
                fixed (float* pB = mat.Bias) _ctx.CopyToDevice(layer.Bias, (IntPtr)pB, bBytes);
            }
            return layer;
        }
        catch
        {
            layer.Dispose();
            throw;
        }
    }

    private void EnsureWorkspace(int batchSize, int k, int groupSize, bool needXf16, bool needLora)
    {
        nuint xs4Bytes = checked((nuint)((long)batchSize * (k >> 3) * sizeof(uint)));
        nuint xscBytes = checked((nuint)((long)batchSize * (k / groupSize) * sizeof(ushort)));
        if (xs4Bytes > _capXs4)
        {
            _ctx.FreeDevice(_dXs4); _dXs4 = IntPtr.Zero; _capXs4 = 0;
            _dXs4 = _ctx.AllocateDevice(xs4Bytes); _capXs4 = xs4Bytes;
        }
        if (xscBytes > _capXsc)
        {
            _ctx.FreeDevice(_dXsc); _dXsc = IntPtr.Zero; _capXsc = 0;
            _dXsc = _ctx.AllocateDevice(xscBytes); _capXsc = xscBytes;
        }
        if (needXf16)
        {
            nuint xfBytes = checked((nuint)((long)batchSize * k * sizeof(ushort)));
            if (xfBytes > _capXf16)
            {
                _ctx.FreeDevice(_dXf16); _dXf16 = IntPtr.Zero; _capXf16 = 0;
                _dXf16 = _ctx.AllocateDevice(xfBytes); _capXf16 = xfBytes;
            }
        }
        if (needLora)
        {
            nuint hBytes = checked((nuint)((long)batchSize * 32 * sizeof(ushort)));
            if (hBytes > _capH)
            {
                _ctx.FreeDevice(_dH); _dH = IntPtr.Zero; _capH = 0;
                _dH = _ctx.AllocateDevice(hBytes); _capH = hBytes;
            }
        }
    }

    public void ForwardFp16(DeviceLayer layer, IntPtr dXFp16, IntPtr dYFp32, int batchSize, IntPtr stream = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(layer);
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize));
        _ctx.MakeCurrent();

        bool g128 = layer.GroupSize == 128;
        EnsureWorkspace(batchSize, layer.K, layer.GroupSize, needXf16: false, needLora: layer.HasLora);

        IntPtr fnQ = g128 ? _fnQuantF16G128 : _fnQuantF16G64;
        IntPtr pX = dXFp16, pXs4 = _dXs4, pXsc = _dXsc;
        int k = layer.K, m = layer.M, b = batchSize;
        IntPtr* qArgs = stackalloc IntPtr[4];
        qArgs[0] = (IntPtr)(&pX);
        qArgs[1] = (IntPtr)(&pXs4);
        qArgs[2] = (IntPtr)(&pXsc);
        qArgs[3] = (IntPtr)(&k);
        CuDriver.Check(CuDriver.LaunchKernel(fnQ, (uint)(k / layer.GroupSize), (uint)b, 1, 32, 1, 1, 0, stream, (IntPtr)qArgs, IntPtr.Zero), "launch(svdquant_quant_fp16)");

        LaunchCore(layer, dXFp16, dYFp32, b, m, k, g128, stream);
    }

    /// <summary>
    /// Single-pass FP32 input entry point matching <c>FluxDiT.Gpu.cs</c> (<c>dX_fp32 -&gt; dY_fp32</c>).
    /// </summary>
    public void ForwardFp32(DeviceLayer layer, IntPtr dXFp32, IntPtr dYFp32, int batchSize, IntPtr stream = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(layer);
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize));
        _ctx.MakeCurrent();

        bool g128 = layer.GroupSize == 128;
        EnsureWorkspace(batchSize, layer.K, layer.GroupSize, needXf16: layer.HasLora, needLora: layer.HasLora);

        IntPtr fnQ = g128 ? _fnQuantF32G128 : _fnQuantF32G64;
        IntPtr pX = dXFp32, pXf16 = layer.HasLora ? _dXf16 : IntPtr.Zero, pXs4 = _dXs4, pXsc = _dXsc;
        int k = layer.K, m = layer.M, b = batchSize;
        IntPtr* qArgs = stackalloc IntPtr[5];
        qArgs[0] = (IntPtr)(&pX);
        qArgs[1] = (IntPtr)(&pXf16);
        qArgs[2] = (IntPtr)(&pXs4);
        qArgs[3] = (IntPtr)(&pXsc);
        qArgs[4] = (IntPtr)(&k);
        CuDriver.Check(CuDriver.LaunchKernel(fnQ, (uint)(k / layer.GroupSize), (uint)b, 1, 32, 1, 1, 0, stream, (IntPtr)qArgs, IntPtr.Zero), "launch(svdquant_quant_fp32)");

        LaunchCore(layer, _dXf16, dYFp32, b, m, k, g128, stream);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void LaunchCore(DeviceLayer layer, IntPtr dXFp16, IntPtr dYFp32, int b, int m, int k, bool g128, IntPtr stream)
    {
        uint gx = (uint)((m + 63) / 64);
        uint gy = (uint)((b + 63) / 64);
        IntPtr pXs4 = _dXs4, pXsc = _dXsc, pWs4 = layer.WS4, pWsc = layer.WSc, pBias = layer.Bias, pY = dYFp32;

        if (layer.HasLora)
        {
            IntPtr pXf16 = dXFp16, pL2 = layer.L2, pH = _dH, pL1 = layer.L1;
            IntPtr* dArgs = stackalloc IntPtr[5];
            dArgs[0] = (IntPtr)(&pXf16);
            dArgs[1] = (IntPtr)(&pL2);
            dArgs[2] = (IntPtr)(&pH);
            dArgs[3] = (IntPtr)(&b);
            dArgs[4] = (IntPtr)(&k);
            CuDriver.Check(CuDriver.LaunchKernel(_fnLoraDown, (uint)((b + 63) / 64), 1, 1, 128, 1, 1, 0, stream, (IntPtr)dArgs, IntPtr.Zero), "launch(svdquant_lora_down)");

            IntPtr fnMma = g128 ? _fnFusedG128 : _fnFusedG64;
            IntPtr* mArgs = stackalloc IntPtr[11];
            mArgs[0] = (IntPtr)(&pXs4);
            mArgs[1] = (IntPtr)(&pXsc);
            mArgs[2] = (IntPtr)(&pWs4);
            mArgs[3] = (IntPtr)(&pWsc);
            mArgs[4] = (IntPtr)(&pH);
            mArgs[5] = (IntPtr)(&pL1);
            mArgs[6] = (IntPtr)(&pBias);
            mArgs[7] = (IntPtr)(&pY);
            mArgs[8] = (IntPtr)(&b);
            mArgs[9] = (IntPtr)(&m);
            mArgs[10] = (IntPtr)(&k);
            CuDriver.Check(CuDriver.LaunchKernel(fnMma, gx, gy, 1, 128, 1, 1, 0, stream, (IntPtr)mArgs, IntPtr.Zero), "launch(svdquant_w4a4_fused)");
        }
        else
        {
            IntPtr fnMma = g128 ? _fnSepG128 : _fnSepG64;
            IntPtr* mArgs = stackalloc IntPtr[9];
            mArgs[0] = (IntPtr)(&pXs4);
            mArgs[1] = (IntPtr)(&pXsc);
            mArgs[2] = (IntPtr)(&pWs4);
            mArgs[3] = (IntPtr)(&pWsc);
            mArgs[4] = (IntPtr)(&pBias);
            mArgs[5] = (IntPtr)(&pY);
            mArgs[6] = (IntPtr)(&b);
            mArgs[7] = (IntPtr)(&m);
            mArgs[8] = (IntPtr)(&k);
            CuDriver.Check(CuDriver.LaunchKernel(fnMma, gx, gy, 1, 128, 1, 1, 0, stream, (IntPtr)mArgs, IntPtr.Zero), "launch(svdquant_w4a4_sep)");
        }
    }

    public void ForwardHostFp16(DeviceLayer layer, ReadOnlySpan<ushort> xHostFp16, Span<float> yHostFp32, int batchSize)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        nuint xBytes = checked((nuint)((long)batchSize * layer.K * sizeof(ushort)));
        nuint yBytes = checked((nuint)((long)batchSize * layer.M * sizeof(float)));
        IntPtr dX = _ctx.AllocateDevice(xBytes);
        IntPtr dY = _ctx.AllocateDevice(yBytes);
        try
        {
            fixed (ushort* px = xHostFp16) _ctx.CopyToDevice(dX, (IntPtr)px, xBytes);
            ForwardFp16(layer, dX, dY, batchSize);
            _ctx.Synchronize();
            fixed (float* py = yHostFp32) _ctx.CopyToHost((IntPtr)py, dY, yBytes);
        }
        finally
        {
            _ctx.FreeDevice(dY);
            _ctx.FreeDevice(dX);
        }
    }

    public void ForwardHostFp32(DeviceLayer layer, ReadOnlySpan<float> xHostFp32, Span<float> yHostFp32, int batchSize)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        nuint xBytes = checked((nuint)((long)batchSize * layer.K * sizeof(float)));
        nuint yBytes = checked((nuint)((long)batchSize * layer.M * sizeof(float)));
        IntPtr dX = _ctx.AllocateDevice(xBytes);
        IntPtr dY = _ctx.AllocateDevice(yBytes);
        try
        {
            fixed (float* px = xHostFp32) _ctx.CopyToDevice(dX, (IntPtr)px, xBytes);
            ForwardFp32(layer, dX, dY, batchSize);
            _ctx.Synchronize();
            fixed (float* py = yHostFp32) _ctx.CopyToHost((IntPtr)py, dY, yBytes);
        }
        finally
        {
            _ctx.FreeDevice(dY);
            _ctx.FreeDevice(dX);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _ctx.MakeCurrent();
        _ctx.FreeDevice(_dXs4); _dXs4 = IntPtr.Zero;
        _ctx.FreeDevice(_dXsc); _dXsc = IntPtr.Zero;
        _ctx.FreeDevice(_dXf16); _dXf16 = IntPtr.Zero;
        _ctx.FreeDevice(_dH); _dH = IntPtr.Zero;
        if (_module != IntPtr.Zero)
        {
            CuDriver.ModuleUnload(_module);
            _module = IntPtr.Zero;
        }
        if (_ownsContext) _ctx.Dispose();
    }
}
