namespace Glacier.Inference.Quant;

using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;

/// <summary>
/// Binding of a NariQ trellis-coded weight tensor (<c>GGML_TYPE_TRL1..TRL6</c>) to its
/// side tensors (<c>trellis_s16</c>, <c>trellis_pre</c>, <c>trellis_post</c>, optional
/// <c>trellis_pin</c>/<c>trellis_pout</c>) and descriptor metadata (<c>trellis.desc.&lt;w&gt;</c>).
/// </summary>
public sealed unsafe class TrellisWeightBinding
{
    public required GgufType Type { get; init; }
    public required byte* CodeData { get; init; }
    public required int K { get; init; }
    public required int N { get; init; }
    public required ushort* S16 { get; init; }      // F16 [K/16]
    public required float* Pre { get; init; }       // F32 [K]
    public required float* Post { get; init; }      // F32 [N]
    public int* Pin { get; init; }                  // I32 [K], optional
    public int* Pout { get; init; }                 // I32 [N], optional
    public required int[] Descriptor { get; init; } // [rows_kind, rows_block, rows_shards, cols_kind, cols_block, cols_shards, nparts, part_0..]
}

/// <summary>
/// Frequency-banded NariQ trellis linear layer (e.g., <c>output.band00..band15.weight</c>
/// + <c>output.vocab_gather</c>), allowing mixed bitrates across token frequency bands.
/// </summary>
public sealed unsafe class TrellisBandedWeight
{
    public required TrellisWeightBinding[] Bands { get; init; }
    public required int* VocabGather { get; init; } // I32 [TotalN]: bandRow = VocabGather[vocabId]
    public required int K { get; init; }
    public required int TotalN { get; init; }
}

/// <summary>
/// Process-wide pointer registry mapping raw GGUF weight pointers (<c>byte*</c>) to their
/// <see cref="TrellisWeightBinding"/> or <see cref="TrellisBandedWeight"/> so <c>QuantKernels.MatVecMul</c>
/// and <c>QuantKernels.MatMulBatch</c> dispatch NariQ trellis tensors seamlessly without
/// changing model runner call sites.
/// </summary>
public static unsafe class TrellisWeightRegistry
{
    private static readonly ConcurrentDictionary<nint, TrellisWeightBinding> _bindings = new();
    private static readonly ConcurrentDictionary<nint, TrellisBandedWeight> _banded = new();

    public static void Register(TrellisWeightBinding binding)
    {
        ArgumentNullException.ThrowIfNull(binding);
        _bindings[(nint)binding.CodeData] = binding;
    }

    public static void RegisterBanded(byte* keyPtr, TrellisBandedWeight banded)
    {
        ArgumentNullException.ThrowIfNull(banded);
        _banded[(nint)keyPtr] = banded;
    }

    public static bool TryGet(byte* weightData, out TrellisWeightBinding? binding) =>
        _bindings.TryGetValue((nint)weightData, out binding);

    public static bool TryGetBanded(byte* weightData, out TrellisBandedWeight? banded) =>
        _banded.TryGetValue((nint)weightData, out banded);

    public static void Unregister(byte* weightData)
    {
        _bindings.TryRemove((nint)weightData, out _);
        _banded.TryRemove((nint)weightData, out _);
    }

    public static void Clear()
    {
        _bindings.Clear();
        _banded.Clear();
    }
}

/// <summary>
/// Bit-exact NariQ Trellis-Coded Quantization kernels (<c>GGML_TYPE_TRL1..TRL6</c>,
/// <c>nariq/FORMAT.md</c> v1):
/// <list type="bullet">
///   <item>16x16 output-tile-major circular bitstream decode (<c>0x83DCD12Du</c> INT8 grid in [-126, 126]).</item>
///   <item>Normalized block Sylvester FWHT (<c>kind=1</c>) and whole-slice Paley Hadamard (<c>kind=2</c>, m in {1, 12, 20, 68}).</item>
///   <item>Coded linear forward pass: <c>y = gather_pout(post * T_rows^T(W_rotated * T_cols(pre * gather_pin(x))))</c>.</item>
///   <item>Full dense dequantization (<see cref="DequantizeMatrix"/>) and single-row embedding decode (<see cref="DecodeEmbeddingRow"/>).</item>
/// </list>
/// </summary>
public static unsafe class TrellisKernels
{
    public const int MaxParts = 8;

    /// <summary>
    /// Builds the 64 KB packed signed-int8 lookup table (16,384 uint32 words, 4 int8 values per word)
    /// mapping every 16-bit trellis state (0..65535) to its exact integer grid value in [-126, +126].
    /// </summary>
    public static uint[] BuildInt8LutPacked()
    {
        var lut = new uint[16384];
        for (uint s = 0; s < 65536; s++)
        {
            uint xv = s * 0x83DCD12Du;
            int v = (int)(((xv >> 2) & 63u) + ((xv >> 10) & 63u) + ((xv >> 18) & 63u) + ((xv >> 26) & 63u)) - 126;
            lut[s >> 2] |= (uint)(byte)(sbyte)v << (int)((s & 3u) << 3);
        }
        return lut;
    }

    private static readonly sbyte[] PaleyH12 = MakePaley(12);
    private static readonly sbyte[] PaleyH20 = MakePaley(20);
    private static readonly sbyte[] PaleyH68 = MakePaley(68);

    private static int Chi(int d, int q)
    {
        d = ((d % q) + q) % q;
        if (d == 0) return 0;
        for (int i = 1; i < q; i++)
        {
            if ((i * i) % q == d) return 1;
        }
        return -1;
    }

    private static sbyte[] MakePaley(int m)
    {
        var h = new sbyte[m * m];
        int q = m - 1;
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < m; j++)
            {
                int s = i == 0 ? (j > 0 ? 1 : 0) : (j == 0 ? -1 : Chi(j - i, q));
                h[i * m + j] = (sbyte)(s + (i == j ? 1 : 0));
            }
        }
        return h;
    }

    private static sbyte[] GetPaley(int m) => m switch
    {
        12 => PaleyH12,
        20 => PaleyH20,
        68 => PaleyH68,
        _ => throw new ArgumentOutOfRangeException(nameof(m), m, "Unsupported Paley Hadamard factor.")
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsPow2(int v) => v > 0 && (v & (v - 1)) == 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float InvSqrt(int n) => (float)Math.Pow(n, -0.5);

    public static int GetHadFullM(int len)
    {
        if (len >= 1 && IsPow2(len)) return 1;
        if (len >= 12 && (len % 12) == 0 && IsPow2(len / 12)) return 12;
        if (len >= 20 && (len % 20) == 0 && IsPow2(len / 20)) return 20;
        if (len >= 68 && (len % 68) == 0 && IsPow2(len / 68)) return 68;
        return 0;
    }

    private struct PartsLayout
    {
        public int Count;
        public fixed int Start[MaxParts];
        public fixed int Shard[MaxParts];
        public fixed int Cum[MaxParts + 1];
    }

    private static bool TryMakeParts(out PartsLayout p, int n, ReadOnlySpan<int> parts, int shards)
    {
        p = default;
        if (shards < 1 || (!parts.IsEmpty && (parts.Length < 1 || parts.Length > MaxParts)))
            return false;

        p.Count = parts.IsEmpty ? 1 : parts.Length;
        int start = 0, cum = 0;
        for (int i = 0; i < p.Count; i++)
        {
            int size = parts.IsEmpty ? n : parts[i];
            if (size <= 0 || (size % shards) != 0)
                return false;
            p.Start[i] = start;
            p.Shard[i] = size / shards;
            p.Cum[i] = cum;
            start += size;
            cum += size / shards;
        }
        p.Cum[p.Count] = cum;
        return start == n;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int StoredIndex(in PartsLayout p, int r, int l)
    {
        int i = 0;
        while (i + 1 < p.Count && l >= p.Cum[i + 1])
            i++;
        return p.Start[i] + r * p.Shard[i] + (l - p.Cum[i]);
    }

    /// <summary>
    /// Validates a NariQ trellis descriptor against matrix dimensions <paramref name="k"/> (in) and <paramref name="n"/> (out).
    /// </summary>
    public static bool IsDescriptorSupported(int k, int n, ReadOnlySpan<int> desc)
    {
        if (desc.Length < 7 || desc[6] < 0 || desc[6] > MaxParts || desc.Length != 7 + desc[6] || (k % 16) != 0 || (n % 16) != 0)
            return false;

        static bool SideOk(int len, int kind, int block, int shards, ReadOnlySpan<int> parts) => kind switch
        {
            0 => true,
            1 => IsPow2(block) && block >= 2 && (len % block) == 0,
            2 => TryMakeParts(out _, len, parts, shards) && GetHadFullM(len / shards) != 0,
            _ => false
        };

        ReadOnlySpan<int> rowParts = desc[6] > 0 ? desc.Slice(7, desc[6]) : ReadOnlySpan<int>.Empty;
        return SideOk(n, desc[0], desc[1], desc[2], rowParts) &&
               SideOk(k, desc[3], desc[4], desc[5], ReadOnlySpan<int>.Empty);
    }

    /// <summary>
    /// Normalized Sylvester FWHT butterflies on <paramref name="block"/> entries in FP32, then scale by <paramref name="c"/>.
    /// Bit-identical to <c>libtrellis tq_rht</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Fwht(float* u, int block, float c)
    {
        for (int h = 1; h < block; h <<= 1)
        {
            int step = h << 1;
            if (Vector512.IsHardwareAccelerated && h >= 16)
            {
                for (int i = 0; i < block; i += step)
                {
                    float* u0 = u + i;
                    float* u1 = u0 + h;
                    for (int j = 0; j < h; j += 16)
                    {
                        var va = Vector512.Load(u0 + j);
                        var vb = Vector512.Load(u1 + j);
                        (va + vb).Store(u0 + j);
                        (va - vb).Store(u1 + j);
                    }
                }
            }
            else if (Vector256.IsHardwareAccelerated && h >= 8)
            {
                for (int i = 0; i < block; i += step)
                {
                    float* u0 = u + i;
                    float* u1 = u0 + h;
                    for (int j = 0; j < h; j += 8)
                    {
                        var va = Vector256.Load(u0 + j);
                        var vb = Vector256.Load(u1 + j);
                        (va + vb).Store(u0 + j);
                        (va - vb).Store(u1 + j);
                    }
                }
            }
            else
            {
                for (int i = 0; i < block; i += step)
                {
                    for (int j = i; j < i + h; j++)
                    {
                        float a = u[j];
                        float b = u[j + h];
                        u[j] = a + b;
                        u[j + h] = a - b;
                    }
                }
            }
        }

        int k = 0;
        if (Vector512.IsHardwareAccelerated && block >= 16)
        {
            var vc = Vector512.Create(c);
            for (; k <= block - 16; k += 16)
                (Vector512.Load(u + k) * vc).Store(u + k);
        }
        if (Vector256.IsHardwareAccelerated && (block - k) >= 8)
        {
            var vc = Vector256.Create(c);
            for (; k <= block - 8; k += 8)
                (Vector256.Load(u + k) * vc).Store(u + k);
        }
        for (; k < block; k++)
            u[k] *= c;
    }

    /// <summary>
    /// Normalized blockwise Sylvester Hadamard transform of <paramref name="n"/> floats in place.
    /// </summary>
    public static void Rht(float* v, int n, int block)
    {
        if (!IsPow2(block) || (n % block) != 0)
            throw new ArgumentException($"Invalid RHT parameters: n={n}, block={block}");
        float c = InvSqrt(block);
        for (int b0 = 0; b0 < n; b0 += block)
            Fwht(v + b0, block, c);
    }

    private static void CrossPaley(float* input, float* output, int m, int run, bool transpose, float c)
    {
        sbyte[] h = GetPaley(m);
        for (int a = 0; a < m; a++)
        {
            float* o = output + a * run;
            new Span<float>(o, run).Clear();
            for (int b = 0; b < m; b++)
            {
                int s = transpose ? h[b * m + a] : h[a * m + b];
                float* x = input + b * run;
                if (s > 0)
                {
                    for (int j = 0; j < run; j++) o[j] += x[j];
                }
                else
                {
                    for (int j = 0; j < run; j++) o[j] -= x[j];
                }
            }
            for (int j = 0; j < run; j++) o[j] *= c;
        }
    }

    public static bool HadFullSlice(
        float* v, int n, ReadOnlySpan<int> parts, int shards, int r, bool inverse,
        float* pre, float* post, float* tmp)
    {
        if (!TryMakeParts(out PartsLayout p, n, parts, shards) || r < 0 || r >= shards)
            return false;

        int len = n / shards;
        int m = GetHadFullM(len);
        if (m == 0) return false;

        int run = len / m;
        float cRun = InvSqrt(run);
        float cM = InvSqrt(m);

        float* a = tmp;
        float* b = tmp + len;
        for (int l = 0; l < len; l++)
        {
            int idx = StoredIndex(in p, r, l);
            a[l] = pre != null ? v[idx] * pre[idx] : v[idx];
        }

        float* res = a;
        if (m == 1)
        {
            Fwht(a, len, cRun);
        }
        else if (!inverse)
        {
            for (int i = 0; i < m; i++)
                Fwht(a + i * run, run, cRun);
            CrossPaley(a, b, m, run, transpose: false, cM);
            res = b;
        }
        else
        {
            CrossPaley(a, b, m, run, transpose: true, cM);
            for (int i = 0; i < m; i++)
                Fwht(b + i * run, run, cRun);
            res = b;
        }

        for (int l = 0; l < len; l++)
        {
            int idx = StoredIndex(in p, r, l);
            v[idx] = post != null ? res[l] * post[idx] : res[l];
        }
        return true;
    }

    private static bool ApplySide(
        float* v, int n, int kind, int block, int shards, ReadOnlySpan<int> parts, bool inverse, float* tmp)
    {
        if (kind == 0) return true;
        if (kind == 1)
        {
            Rht(v, n, block);
            return true;
        }
        if (kind == 2)
        {
            for (int r = 0; r < shards; r++)
            {
                if (!HadFullSlice(v, n, parts, shards, r, inverse, null, null, tmp))
                    return false;
            }
            return true;
        }
        return false;
    }

    /// <summary>
    /// Decodes <paramref name="nRows"/> rows (multiple of 16) starting at <paramref name="n0"/> (multiple of 16)
    /// of a <c>GGML_TYPE_TRL1..TRL6</c> weight matrix into <paramref name="output"/> (<c>[nRows, k]</c> FP32),
    /// multiplying each 16-column tile by its FP16 <paramref name="s16"/> scale.
    /// </summary>
    public static void DecodeRows(
        GgufType type, byte* data, int k, int n0, int nRows, ushort* s16, float* output)
    {
        if (!GgufTypes.IsTrellis(type))
            throw new ArgumentException($"Not a trellis type: {type}", nameof(type));
        if ((k % 16) != 0 || (n0 % 16) != 0 || (nRows % 16) != 0)
            throw new ArgumentException($"Trellis dimensions must be multiples of 16 (k={k}, n0={n0}, nRows={nRows}).");

        int bits = GgufTypes.GetTrellisBits(type);
        int nw = 8 * bits;
        int total = 256 * bits;
        int kt = k / 16;
        uint* words = (uint*)data;

        int jStart = n0 / 16;
        int jEnd = (n0 + nRows) / 16;

        for (int j = jStart; j < jEnd; j++)
        {
            for (int i = 0; i < kt; i++)
            {
                uint* t = words + ((long)j * kt + i) * nw;
                float s = s16 != null ? (float)BitConverter.UInt16BitsToHalf(s16[i]) : 1.0f;
                int baseRow = 16 * j - n0;
                int baseCol = 16 * i;

                for (int p = 0; p < 256; p++)
                {
                    int start = ((p + 1) * bits - 16 + total) % total;
                    int w = start >> 5;
                    int o = start & 31;
                    ulong pair = ((ulong)t[w] << 32) | t[(w + 1) % nw];
                    uint state = (uint)(pair >> (48 - o)) & 0xFFFFu;
                    uint x = unchecked(state * 0x83DCD12Du);
                    int v = (int)(((x >> 2) & 63u) + ((x >> 10) & 63u) + ((x >> 18) & 63u) + ((x >> 26) & 63u)) - 126;

                    int a = p >> 3;
                    int jj = p & 7;
                    int row = (a >> 2) + 8 * ((jj >> 2) & 1);
                    int col = 2 * (a & 3) + (jj & 1) + 8 * ((jj >> 1) & 1);

                    output[(baseRow + row) * k + baseCol + col] = v * s;
                }
            }
        }
    }

    private static readonly bool UseScalarTrellis =
        Environment.GetEnvironmentVariable("GLACIER_TRELLIS_SCALAR") == "1";

    private sealed unsafe class TrellisDecodeTables
    {
        // Row-major [row * 16 + col] and col-major [col * 16 + row] 256-entry uint32 arrays.
        // Layout in each allocated block (5 * 256 = 1280 uints):
        // [0..255]: W0 (int32)
        // [256..511]: W1 (int32)
        // [512..767]: ShiftR0 (uint32)
        // [768..1023]: ShiftL0 (uint32)
        // [1024..1279]: ShiftR1 (uint32)
        public readonly uint* RowBase;
        public readonly uint* ColBase;

        private TrellisDecodeTables(int bits)
        {
            RowBase = (uint*)NativeMemory.AlignedAlloc(5 * 256 * sizeof(uint), 64);
            ColBase = (uint*)NativeMemory.AlignedAlloc(5 * 256 * sizeof(uint), 64);

            int nw = 8 * bits;
            int total = 256 * bits;

            for (int p = 0; p < 256; p++)
            {
                int start = ((p + 1) * bits - 16 + total) % total;
                int w = start >> 5;
                int o = start & 31;

                int a = p >> 3;
                int jj = p & 7;
                int row = (a >> 2) + 8 * ((jj >> 2) & 1);
                int col = 2 * (a & 3) + (jj & 1) + 8 * ((jj >> 1) & 1);

                uint w0 = (uint)w;
                uint w1 = (uint)((w + 1) % nw);
                uint sr0 = o <= 16 ? (uint)(16 - o) : 0u;
                uint sl0 = o > 16 ? (uint)(o - 16) : 0u;
                uint sr1 = o > 16 ? (uint)(48 - o) : 32u;

                int rIdx = row * 16 + col;
                RowBase[0 * 256 + rIdx] = w0;
                RowBase[1 * 256 + rIdx] = w1;
                RowBase[2 * 256 + rIdx] = sr0;
                RowBase[3 * 256 + rIdx] = sl0;
                RowBase[4 * 256 + rIdx] = sr1;

                int cIdx = col * 16 + row;
                ColBase[0 * 256 + cIdx] = w0;
                ColBase[1 * 256 + cIdx] = w1;
                ColBase[2 * 256 + cIdx] = sr0;
                ColBase[3 * 256 + cIdx] = sl0;
                ColBase[4 * 256 + cIdx] = sr1;
            }
        }

        public static readonly TrellisDecodeTables[] ByBits = CreateAll();

        private static TrellisDecodeTables[] CreateAll()
        {
            var arr = new TrellisDecodeTables[7];
            for (int b = 1; b <= 6; b++)
                arr[b] = new TrellisDecodeTables(b);
            return arr;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleArrayPair(float* src, float* dst, float* scale, int n)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && n >= 16)
        {
            for (; i <= n - 16; i += 16)
                (Vector512.Load(src + i) * Vector512.Load(scale + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && (n - i) >= 8)
        {
            for (; i <= n - 8; i += 8)
                (Vector256.Load(src + i) * Vector256.Load(scale + i)).Store(dst + i);
        }
        for (; i < n; i++)
            dst[i] = src[i] * scale[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleByS16(float* xRot, ushort* s16, int kt)
    {
        if (s16 == null) return;
        for (int i = 0; i < kt; i++)
        {
            float s = (float)BitConverter.UInt16BitsToHalf(s16[i]);
            float* p = xRot + 16 * i;
            if (Vector512.IsHardwareAccelerated)
                (Vector512.Load(p) * Vector512.Create(s)).Store(p);
            else if (Vector256.IsHardwareAccelerated)
            {
                var vs = Vector256.Create(s);
                (Vector256.Load(p) * vs).Store(p);
                (Vector256.Load(p + 8) * vs).Store(p + 8);
            }
            else
            {
                for (int c = 0; c < 16; c++) p[c] *= s;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> FinishSlice16Avx512(
        Vector512<uint> u0, Vector512<uint> u1, uint* tblBase, int off)
    {
        var p0 = Avx512F.ShiftLeftLogicalVariable(
            Avx512F.ShiftRightLogicalVariable(u0, Vector512.Load(tblBase + 2 * 256 + off)),
            Vector512.Load(tblBase + 3 * 256 + off));
        var p1 = Avx512F.ShiftRightLogicalVariable(u1, Vector512.Load(tblBase + 4 * 256 + off));
        var state = (p0 | p1) & Vector512.Create(0xFFFFu);
        var xv = Avx512F.MultiplyLow(state, Vector512.Create(0x83DCD12Du));
        var m63 = Vector512.Create(63u);
        var sum4 = ((xv >> 2) & m63) + ((xv >> 10) & m63) + ((xv >> 18) & m63) + ((xv >> 26) & m63);
        return Vector512.ConvertToSingle(sum4.AsInt32() - Vector512.Create(126));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> DecodeSlice16Avx512Reg1(Vector512<uint> t0, uint* tblBase, int sliceIdx)
    {
        int off = sliceIdx * 16;
        var u0 = Avx512F.PermuteVar16x32(t0, Vector512.Load(tblBase + 0 * 256 + off));
        var u1 = Avx512F.PermuteVar16x32(t0, Vector512.Load(tblBase + 1 * 256 + off));
        return FinishSlice16Avx512(u0, u1, tblBase, off);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> DecodeSlice16Avx512Reg2(Vector512<uint> t0, Vector512<uint> t1, uint* tblBase, int sliceIdx)
    {
        int off = sliceIdx * 16;
        var u0 = Avx512F.PermuteVar16x32x2(t0, Vector512.Load(tblBase + 0 * 256 + off), t1);
        var u1 = Avx512F.PermuteVar16x32x2(t0, Vector512.Load(tblBase + 1 * 256 + off), t1);
        return FinishSlice16Avx512(u0, u1, tblBase, off);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> DecodeSlice16Avx512Gather(uint* tileWords, uint* tblBase, int sliceIdx)
    {
        int off = sliceIdx * 16;
        var u0Lo = Avx2.GatherVector256((int*)tileWords, Vector256.Load((int*)(tblBase + 0 * 256 + off)), 4).AsUInt32();
        var u0Hi = Avx2.GatherVector256((int*)tileWords, Vector256.Load((int*)(tblBase + 0 * 256 + off + 8)), 4).AsUInt32();
        var u1Lo = Avx2.GatherVector256((int*)tileWords, Vector256.Load((int*)(tblBase + 1 * 256 + off)), 4).AsUInt32();
        var u1Hi = Avx2.GatherVector256((int*)tileWords, Vector256.Load((int*)(tblBase + 1 * 256 + off + 8)), 4).AsUInt32();
        return FinishSlice16Avx512(Vector512.Create(u0Lo, u0Hi), Vector512.Create(u1Lo, u1Hi), tblBase, off);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LoadTileWords512(uint* t, int bits, out Vector512<uint> t0, out Vector512<uint> t1)
    {
        if (bits == 1)
        {
            t0 = Vector512.Create(Vector256.Load(t), Vector256<uint>.Zero);
            t1 = default;
        }
        else if (bits == 2)
        {
            t0 = Vector512.Load(t);
            t1 = default;
        }
        else if (bits == 3)
        {
            t0 = Vector512.Load(t);
            t1 = Vector512.Create(Vector256.Load(t + 16), Vector256<uint>.Zero);
        }
        else
        {
            t0 = Vector512.Load(t);
            t1 = Vector512.Load(t + 16);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> DecodeSlice16Avx512(uint* tileWords, Vector512<uint> t0, Vector512<uint> t1, int bits, uint* tblBase, int sliceIdx)
    {
        if (bits <= 2) return DecodeSlice16Avx512Reg1(t0, tblBase, sliceIdx);
        if (bits <= 4) return DecodeSlice16Avx512Reg2(t0, t1, tblBase, sliceIdx);
        return DecodeSlice16Avx512Gather(tileWords, tblBase, sliceIdx);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (Vector256<float> Lo, Vector256<float> Hi) DecodeSlice16Avx2(uint* tileWords, uint* tblBase, int sliceIdx)
    {
        int off0 = sliceIdx * 16;
        int off1 = off0 + 8;
        var mFFFF = Vector256.Create(0xFFFFu);
        var mHash = Vector256.Create(0x83DCD12Du);
        var m63 = Vector256.Create(63u);
        var v126 = Vector256.Create(126);

        var u0a = Avx2.GatherVector256((int*)tileWords, Vector256.Load((int*)(tblBase + 0 * 256 + off0)), 4).AsUInt32();
        var u1a = Avx2.GatherVector256((int*)tileWords, Vector256.Load((int*)(tblBase + 1 * 256 + off0)), 4).AsUInt32();
        var p0a = Avx2.ShiftLeftLogicalVariable(Avx2.ShiftRightLogicalVariable(u0a, Vector256.Load(tblBase + 2 * 256 + off0)), Vector256.Load(tblBase + 3 * 256 + off0));
        var p1a = Avx2.ShiftRightLogicalVariable(u1a, Vector256.Load(tblBase + 4 * 256 + off0));
        var xva = Avx2.MultiplyLow((p0a | p1a) & mFFFF, mHash);
        var va = ((xva >> 2) & m63) + ((xva >> 10) & m63) + ((xva >> 18) & m63) + ((xva >> 26) & m63);
        var lo = Vector256.ConvertToSingle(va.AsInt32() - v126);

        var u0b = Avx2.GatherVector256((int*)tileWords, Vector256.Load((int*)(tblBase + 0 * 256 + off1)), 4).AsUInt32();
        var u1b = Avx2.GatherVector256((int*)tileWords, Vector256.Load((int*)(tblBase + 1 * 256 + off1)), 4).AsUInt32();
        var p0b = Avx2.ShiftLeftLogicalVariable(Avx2.ShiftRightLogicalVariable(u0b, Vector256.Load(tblBase + 2 * 256 + off1)), Vector256.Load(tblBase + 3 * 256 + off1));
        var p1b = Avx2.ShiftRightLogicalVariable(u1b, Vector256.Load(tblBase + 4 * 256 + off1));
        var xvb = Avx2.MultiplyLow((p0b | p1b) & mFFFF, mHash);
        var vb = ((xvb >> 2) & m63) + ((xvb >> 10) & m63) + ((xvb >> 18) & m63) + ((xvb >> 26) & m63);
        var hi = Vector256.ConvertToSingle(vb.AsInt32() - v126);
        return (lo, hi);
    }

    private struct TrellisMatVecCtx
    {
        public uint* Words;
        public uint* RowTbl;
        public float* XRot;
        public float* YRot;
        public int Kt;
        public int Nw;
        public int Bits;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TrellisMatVecWorker(int jStart, int jEnd, nint ctxPtr)
    {
        var ctx = *(TrellisMatVecCtx*)ctxPtr;
        uint* words = ctx.Words;
        uint* rowTbl = ctx.RowTbl;
        float* xRot = ctx.XRot;
        float* yRot = ctx.YRot;
        int kt = ctx.Kt;
        int nw = ctx.Nw;
        int bits = ctx.Bits;

        if (!UseScalarTrellis && Avx512F.IsSupported && rowTbl != null)
        {
            for (int j = jStart; j < jEnd; j++)
            {
                Vector512<float> a0 = default, a1 = default, a2 = default, a3 = default;
                Vector512<float> a4 = default, a5 = default, a6 = default, a7 = default;
                Vector512<float> a8 = default, a9 = default, a10 = default, a11 = default;
                Vector512<float> a12 = default, a13 = default, a14 = default, a15 = default;

                uint* rowWords = words + (long)j * kt * nw;
                for (int i = 0; i < kt; i++)
                {
                    uint* t = rowWords + (long)i * nw;
                    Vector512<uint> t0 = default, t1 = default;
                    if (bits <= 4) LoadTileWords512(t, bits, out t0, out t1);
                    var vx = Vector512.Load(xRot + 16 * i);
                    a0 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 0), vx, a0);
                    a1 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 1), vx, a1);
                    a2 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 2), vx, a2);
                    a3 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 3), vx, a3);
                    a4 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 4), vx, a4);
                    a5 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 5), vx, a5);
                    a6 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 6), vx, a6);
                    a7 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 7), vx, a7);
                    a8 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 8), vx, a8);
                    a9 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 9), vx, a9);
                    a10 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 10), vx, a10);
                    a11 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 11), vx, a11);
                    a12 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 12), vx, a12);
                    a13 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 13), vx, a13);
                    a14 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 14), vx, a14);
                    a15 = Vector512.FusedMultiplyAdd(DecodeSlice16Avx512(t, t0, t1, bits, rowTbl, 15), vx, a15);
                }

                float* outP = yRot + 16 * j;
                outP[0] = Vector512.Sum(a0); outP[1] = Vector512.Sum(a1);
                outP[2] = Vector512.Sum(a2); outP[3] = Vector512.Sum(a3);
                outP[4] = Vector512.Sum(a4); outP[5] = Vector512.Sum(a5);
                outP[6] = Vector512.Sum(a6); outP[7] = Vector512.Sum(a7);
                outP[8] = Vector512.Sum(a8); outP[9] = Vector512.Sum(a9);
                outP[10] = Vector512.Sum(a10); outP[11] = Vector512.Sum(a11);
                outP[12] = Vector512.Sum(a12); outP[13] = Vector512.Sum(a13);
                outP[14] = Vector512.Sum(a14); outP[15] = Vector512.Sum(a15);
            }
            return;
        }

        if (!UseScalarTrellis && Avx2.IsSupported && rowTbl != null)
        {
            for (int j = jStart; j < jEnd; j++)
            {
                Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
                Vector256<float> a4 = default, a5 = default, a6 = default, a7 = default;
                Vector256<float> a8 = default, a9 = default, a10 = default, a11 = default;
                Vector256<float> a12 = default, a13 = default, a14 = default, a15 = default;

                uint* rowWords = words + (long)j * kt * nw;
                for (int i = 0; i < kt; i++)
                {
                    uint* t = rowWords + (long)i * nw;
                    var vx0 = Vector256.Load(xRot + 16 * i);
                    var vx1 = Vector256.Load(xRot + 16 * i + 8);
                    var (lo0, hi0) = DecodeSlice16Avx2(t, rowTbl, 0); a0 = Fma.IsSupported ? Fma.MultiplyAdd(hi0, vx1, Fma.MultiplyAdd(lo0, vx0, a0)) : a0 + lo0 * vx0 + hi0 * vx1;
                    var (lo1, hi1) = DecodeSlice16Avx2(t, rowTbl, 1); a1 = Fma.IsSupported ? Fma.MultiplyAdd(hi1, vx1, Fma.MultiplyAdd(lo1, vx0, a1)) : a1 + lo1 * vx0 + hi1 * vx1;
                    var (lo2, hi2) = DecodeSlice16Avx2(t, rowTbl, 2); a2 = Fma.IsSupported ? Fma.MultiplyAdd(hi2, vx1, Fma.MultiplyAdd(lo2, vx0, a2)) : a2 + lo2 * vx0 + hi2 * vx1;
                    var (lo3, hi3) = DecodeSlice16Avx2(t, rowTbl, 3); a3 = Fma.IsSupported ? Fma.MultiplyAdd(hi3, vx1, Fma.MultiplyAdd(lo3, vx0, a3)) : a3 + lo3 * vx0 + hi3 * vx1;
                    var (lo4, hi4) = DecodeSlice16Avx2(t, rowTbl, 4); a4 = Fma.IsSupported ? Fma.MultiplyAdd(hi4, vx1, Fma.MultiplyAdd(lo4, vx0, a4)) : a4 + lo4 * vx0 + hi4 * vx1;
                    var (lo5, hi5) = DecodeSlice16Avx2(t, rowTbl, 5); a5 = Fma.IsSupported ? Fma.MultiplyAdd(hi5, vx1, Fma.MultiplyAdd(lo5, vx0, a5)) : a5 + lo5 * vx0 + hi5 * vx1;
                    var (lo6, hi6) = DecodeSlice16Avx2(t, rowTbl, 6); a6 = Fma.IsSupported ? Fma.MultiplyAdd(hi6, vx1, Fma.MultiplyAdd(lo6, vx0, a6)) : a6 + lo6 * vx0 + hi6 * vx1;
                    var (lo7, hi7) = DecodeSlice16Avx2(t, rowTbl, 7); a7 = Fma.IsSupported ? Fma.MultiplyAdd(hi7, vx1, Fma.MultiplyAdd(lo7, vx0, a7)) : a7 + lo7 * vx0 + hi7 * vx1;
                    var (lo8, hi8) = DecodeSlice16Avx2(t, rowTbl, 8); a8 = Fma.IsSupported ? Fma.MultiplyAdd(hi8, vx1, Fma.MultiplyAdd(lo8, vx0, a8)) : a8 + lo8 * vx0 + hi8 * vx1;
                    var (lo9, hi9) = DecodeSlice16Avx2(t, rowTbl, 9); a9 = Fma.IsSupported ? Fma.MultiplyAdd(hi9, vx1, Fma.MultiplyAdd(lo9, vx0, a9)) : a9 + lo9 * vx0 + hi9 * vx1;
                    var (lo10, hi10) = DecodeSlice16Avx2(t, rowTbl, 10); a10 = Fma.IsSupported ? Fma.MultiplyAdd(hi10, vx1, Fma.MultiplyAdd(lo10, vx0, a10)) : a10 + lo10 * vx0 + hi10 * vx1;
                    var (lo11, hi11) = DecodeSlice16Avx2(t, rowTbl, 11); a11 = Fma.IsSupported ? Fma.MultiplyAdd(hi11, vx1, Fma.MultiplyAdd(lo11, vx0, a11)) : a11 + lo11 * vx0 + hi11 * vx1;
                    var (lo12, hi12) = DecodeSlice16Avx2(t, rowTbl, 12); a12 = Fma.IsSupported ? Fma.MultiplyAdd(hi12, vx1, Fma.MultiplyAdd(lo12, vx0, a12)) : a12 + lo12 * vx0 + hi12 * vx1;
                    var (lo13, hi13) = DecodeSlice16Avx2(t, rowTbl, 13); a13 = Fma.IsSupported ? Fma.MultiplyAdd(hi13, vx1, Fma.MultiplyAdd(lo13, vx0, a13)) : a13 + lo13 * vx0 + hi13 * vx1;
                    var (lo14, hi14) = DecodeSlice16Avx2(t, rowTbl, 14); a14 = Fma.IsSupported ? Fma.MultiplyAdd(hi14, vx1, Fma.MultiplyAdd(lo14, vx0, a14)) : a14 + lo14 * vx0 + hi14 * vx1;
                    var (lo15, hi15) = DecodeSlice16Avx2(t, rowTbl, 15); a15 = Fma.IsSupported ? Fma.MultiplyAdd(hi15, vx1, Fma.MultiplyAdd(lo15, vx0, a15)) : a15 + lo15 * vx0 + hi15 * vx1;
                }

                float* outP = yRot + 16 * j;
                outP[0] = Vector256.Sum(a0); outP[1] = Vector256.Sum(a1);
                outP[2] = Vector256.Sum(a2); outP[3] = Vector256.Sum(a3);
                outP[4] = Vector256.Sum(a4); outP[5] = Vector256.Sum(a5);
                outP[6] = Vector256.Sum(a6); outP[7] = Vector256.Sum(a7);
                outP[8] = Vector256.Sum(a8); outP[9] = Vector256.Sum(a9);
                outP[10] = Vector256.Sum(a10); outP[11] = Vector256.Sum(a11);
                outP[12] = Vector256.Sum(a12); outP[13] = Vector256.Sum(a13);
                outP[14] = Vector256.Sum(a14); outP[15] = Vector256.Sum(a15);
            }
            return;
        }

        // Scalar fallback (also used when GLACIER_TRELLIS_SCALAR=1)
        int total = 256 * bits;
        float* acc = stackalloc float[16];
        for (int j = jStart; j < jEnd; j++)
        {
            for (int r = 0; r < 16; r++) acc[r] = 0f;
            for (int i = 0; i < kt; i++)
            {
                uint* t = words + ((long)j * kt + i) * nw;
                float* xTile = xRot + 16 * i;
                for (int p = 0; p < 256; p++)
                {
                    int start = ((p + 1) * bits - 16 + total) % total;
                    int w = start >> 5;
                    int o = start & 31;
                    ulong pair = ((ulong)t[w] << 32) | t[(w + 1) % nw];
                    uint state = (uint)(pair >> (48 - o)) & 0xFFFFu;
                    uint xv = unchecked(state * 0x83DCD12Du);
                    int v = (int)(((xv >> 2) & 63u) + ((xv >> 10) & 63u) + ((xv >> 18) & 63u) + ((xv >> 26) & 63u)) - 126;

                    int a = p >> 3;
                    int jj = p & 7;
                    int row = (a >> 2) + 8 * ((jj >> 2) & 1);
                    int col = 2 * (a & 3) + (jj & 1) + 8 * ((jj >> 1) & 1);
                    acc[row] += v * xTile[col];
                }
            }
            float* outP = yRot + 16 * j;
            for (int r = 0; r < 16; r++) outP[r] = acc[r];
        }
    }

    /// <summary>
    /// Computes <c>y = gather_pout(post * T_rows^T(W_rotated * T_cols(pre * gather_pin(x))))</c>
    /// for a single vector <paramref name="x"/> (<c>[K]</c>) producing <paramref name="y"/> (<c>[N]</c>).
    /// Streams 16x16 tiles directly without materializing the dense <c>[N, K]</c> matrix.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatVecMul(TrellisWeightBinding b, float* x, float* y)
    {
        int k = b.K;
        int n = b.N;
        int[] desc = b.Descriptor;
        int bits = GgufTypes.GetTrellisBits(b.Type);
        int nw = 8 * bits;
        int kt = k / 16;
        int nt = n / 16;

        float[] xRotArr = ArrayPool<float>.Shared.Rent(k);
        float[] yRotArr = ArrayPool<float>.Shared.Rent(n);
        float[] tmpArr = ArrayPool<float>.Shared.Rent(2 * Math.Max(k, n));

        try
        {
            fixed (float* xRot = xRotArr)
            fixed (float* yRot = yRotArr)
            fixed (float* tmp = tmpArr)
            {
                // 1. x_rot = s16 * T_cols(pre * gather_pin(x))
                if (b.Pin != null)
                {
                    for (int i = 0; i < k; i++)
                        xRot[i] = x[b.Pin[i]] * b.Pre[i];
                }
                else
                {
                    ScaleArrayPair(x, xRot, b.Pre, k);
                }

                if (!ApplySide(xRot, k, desc[3], desc[4], desc[5], ReadOnlySpan<int>.Empty, inverse: false, tmp))
                    throw new InvalidOperationException("Unsupported NariQ column transform in descriptor.");

                ScaleByS16(xRot, b.S16, kt);

                // 2. y_rot = W_rotated * x_rot (parallelized across 16-row output tiles via GlacierCpuPool)
                var ctx = new TrellisMatVecCtx
                {
                    Words = (uint*)b.CodeData,
                    RowTbl = (uint)bits is >= 1 and <= 6 ? TrellisDecodeTables.ByBits[bits].RowBase : null,
                    XRot = xRot,
                    YRot = yRot,
                    Kt = kt,
                    Nw = nw,
                    Bits = bits
                };
                GlacierCpuPool.ParallelFor(nt, &TrellisMatVecWorker, (nint)(&ctx), minItemsPerWorker: 2);

                // 3. y = gather_pout(post * T_rows^T(y_rot))
                ReadOnlySpan<int> rowParts = desc[6] > 0 ? desc.AsSpan(7, desc[6]) : ReadOnlySpan<int>.Empty;
                if (!ApplySide(yRot, n, desc[0], desc[1], desc[2], rowParts, inverse: true, tmp))
                    throw new InvalidOperationException("Unsupported NariQ row transform in descriptor.");

                if (b.Pout != null)
                {
                    ScaleArrayPair(yRot, yRot, b.Post, n);
                    for (int i = 0; i < n; i++)
                        y[i] = yRot[b.Pout[i]];
                }
                else
                {
                    ScaleArrayPair(yRot, y, b.Post, n);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xRotArr);
            ArrayPool<float>.Shared.Return(yRotArr);
            ArrayPool<float>.Shared.Return(tmpArr);
        }
    }

    private struct TrellisMatMulBatchCtx
    {
        public uint* Words;
        public uint* ColTbl;
        public float* XRotBatch; // [batchSize, K]
        public float* YRotBatch; // [batchSize, N]
        public int K;
        public int N;
        public int Kt;
        public int Nw;
        public int Bits;
        public int BatchSize;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TrellisMatMulBatchWorker(int jStart, int jEnd, nint ctxPtr)
    {
        var ctx = *(TrellisMatMulBatchCtx*)ctxPtr;
        uint* words = ctx.Words;
        uint* colTbl = ctx.ColTbl;
        float* xRotBatch = ctx.XRotBatch;
        float* yRotBatch = ctx.YRotBatch;
        int k = ctx.K;
        int n = ctx.N;
        int kt = ctx.Kt;
        int nw = ctx.Nw;
        int bits = ctx.Bits;
        int batchSize = ctx.BatchSize;

        // Scratch L1 buffer for current 16-row tile across all batch tokens: [batchSize * 16]
        float* yTileStack = stackalloc float[batchSize <= 64 ? batchSize * 16 : 0];
        float* yTile = batchSize <= 64
            ? yTileStack
            : (float*)NativeMemory.Alloc((nuint)((long)batchSize * 16 * sizeof(float)));
        float* wCols = stackalloc float[256]; // 16 columns x 16 rows (1 KB in L1)

        try
        {
            if (!UseScalarTrellis && Avx512F.IsSupported && colTbl != null)
            {
                for (int j = jStart; j < jEnd; j++)
                {
                    new Span<float>(yTile, batchSize * 16).Clear();
                    uint* rowWords = words + (long)j * kt * nw;

                    for (int i = 0; i < kt; i++)
                    {
                        uint* t = rowWords + (long)i * nw;
                        Vector512<uint> t0 = default, t1 = default;
                        if (bits <= 4) LoadTileWords512(t, bits, out t0, out t1);
                        for (int c = 0; c < 16; c++)
                            DecodeSlice16Avx512(t, t0, t1, bits, colTbl, c).Store(wCols + c * 16);

                        int colBase = 16 * i;
                        int tok = 0;
                        for (; tok <= batchSize - 4; tok += 4)
                        {
                            float* xp0 = xRotBatch + (long)(tok + 0) * k + colBase;
                            float* xp1 = xRotBatch + (long)(tok + 1) * k + colBase;
                            float* xp2 = xRotBatch + (long)(tok + 2) * k + colBase;
                            float* xp3 = xRotBatch + (long)(tok + 3) * k + colBase;

                            var y0 = Vector512.Load(yTile + (tok + 0) * 16);
                            var y1 = Vector512.Load(yTile + (tok + 1) * 16);
                            var y2 = Vector512.Load(yTile + (tok + 2) * 16);
                            var y3 = Vector512.Load(yTile + (tok + 3) * 16);

                            for (int c = 0; c < 16; c++)
                            {
                                var wc = Vector512.Load(wCols + c * 16);
                                y0 = Vector512.FusedMultiplyAdd(wc, Vector512.Create(xp0[c]), y0);
                                y1 = Vector512.FusedMultiplyAdd(wc, Vector512.Create(xp1[c]), y1);
                                y2 = Vector512.FusedMultiplyAdd(wc, Vector512.Create(xp2[c]), y2);
                                y3 = Vector512.FusedMultiplyAdd(wc, Vector512.Create(xp3[c]), y3);
                            }

                            y0.Store(yTile + (tok + 0) * 16);
                            y1.Store(yTile + (tok + 1) * 16);
                            y2.Store(yTile + (tok + 2) * 16);
                            y3.Store(yTile + (tok + 3) * 16);
                        }
                        for (; tok < batchSize; tok++)
                        {
                            float* xp = xRotBatch + (long)tok * k + colBase;
                            var yv = Vector512.Load(yTile + tok * 16);
                            for (int c = 0; c < 16; c++)
                                yv = Vector512.FusedMultiplyAdd(Vector512.Load(wCols + c * 16), Vector512.Create(xp[c]), yv);
                            yv.Store(yTile + tok * 16);
                        }
                    }

                    int rowOut = 16 * j;
                    for (int tok = 0; tok < batchSize; tok++)
                        Vector512.Load(yTile + tok * 16).Store(yRotBatch + (long)tok * n + rowOut);
                }
            }
            else if (!UseScalarTrellis && Avx2.IsSupported && colTbl != null)
            {
                for (int j = jStart; j < jEnd; j++)
                {
                    new Span<float>(yTile, batchSize * 16).Clear();
                    uint* rowWords = words + (long)j * kt * nw;

                    for (int i = 0; i < kt; i++)
                    {
                        uint* t = rowWords + (long)i * nw;
                        for (int c = 0; c < 16; c++)
                        {
                            var (lo, hi) = DecodeSlice16Avx2(t, colTbl, c);
                            lo.Store(wCols + c * 16);
                            hi.Store(wCols + c * 16 + 8);
                        }

                        int colBase = 16 * i;
                        int tok = 0;
                        for (; tok <= batchSize - 2; tok += 2)
                        {
                            float* xp0 = xRotBatch + (long)(tok + 0) * k + colBase;
                            float* xp1 = xRotBatch + (long)(tok + 1) * k + colBase;

                            var y0a = Vector256.Load(yTile + (tok + 0) * 16);
                            var y0b = Vector256.Load(yTile + (tok + 0) * 16 + 8);
                            var y1a = Vector256.Load(yTile + (tok + 1) * 16);
                            var y1b = Vector256.Load(yTile + (tok + 1) * 16 + 8);

                            for (int c = 0; c < 16; c++)
                            {
                                var wca = Vector256.Load(wCols + c * 16);
                                var wcb = Vector256.Load(wCols + c * 16 + 8);
                                var vx0 = Vector256.Create(xp0[c]);
                                var vx1 = Vector256.Create(xp1[c]);
                                if (Fma.IsSupported)
                                {
                                    y0a = Fma.MultiplyAdd(wca, vx0, y0a);
                                    y0b = Fma.MultiplyAdd(wcb, vx0, y0b);
                                    y1a = Fma.MultiplyAdd(wca, vx1, y1a);
                                    y1b = Fma.MultiplyAdd(wcb, vx1, y1b);
                                }
                                else
                                {
                                    y0a += wca * vx0; y0b += wcb * vx0;
                                    y1a += wca * vx1; y1b += wcb * vx1;
                                }
                            }

                            y0a.Store(yTile + (tok + 0) * 16);
                            y0b.Store(yTile + (tok + 0) * 16 + 8);
                            y1a.Store(yTile + (tok + 1) * 16);
                            y1b.Store(yTile + (tok + 1) * 16 + 8);
                        }
                        for (; tok < batchSize; tok++)
                        {
                            float* xp = xRotBatch + (long)tok * k + colBase;
                            var ya = Vector256.Load(yTile + tok * 16);
                            var yb = Vector256.Load(yTile + tok * 16 + 8);
                            for (int c = 0; c < 16; c++)
                            {
                                var vx = Vector256.Create(xp[c]);
                                ya += Vector256.Load(wCols + c * 16) * vx;
                                yb += Vector256.Load(wCols + c * 16 + 8) * vx;
                            }
                            ya.Store(yTile + tok * 16);
                            yb.Store(yTile + tok * 16 + 8);
                        }
                    }

                    int rowOut = 16 * j;
                    for (int tok = 0; tok < batchSize; tok++)
                        Buffer.MemoryCopy(yTile + tok * 16, yRotBatch + (long)tok * n + rowOut, 16 * sizeof(float), 16 * sizeof(float));
                }
            }
            else
            {
                int total = 256 * bits;
                for (int j = jStart; j < jEnd; j++)
                {
                    new Span<float>(yTile, batchSize * 16).Clear();
                    for (int i = 0; i < kt; i++)
                    {
                        uint* t = words + ((long)j * kt + i) * nw;
                        for (int p = 0; p < 256; p++)
                        {
                            int start = ((p + 1) * bits - 16 + total) % total;
                            int w = start >> 5;
                            int o = start & 31;
                            ulong pair = ((ulong)t[w] << 32) | t[(w + 1) % nw];
                            uint state = (uint)(pair >> (48 - o)) & 0xFFFFu;
                            uint xv = unchecked(state * 0x83DCD12Du);
                            int v = (int)(((xv >> 2) & 63u) + ((xv >> 10) & 63u) + ((xv >> 18) & 63u) + ((xv >> 26) & 63u)) - 126;

                            int a = p >> 3;
                            int jj = p & 7;
                            int row = (a >> 2) + 8 * ((jj >> 2) & 1);
                            int col = 2 * (a & 3) + (jj & 1) + 8 * ((jj >> 1) & 1);
                            wCols[row * 16 + col] = v;
                        }

                        int colBase = 16 * i;
                        for (int tok = 0; tok < batchSize; tok++)
                        {
                            float* xp = xRotBatch + (long)tok * k + colBase;
                            float* yt = yTile + tok * 16;
                            for (int r = 0; r < 16; r++)
                            {
                                float acc = yt[r];
                                float* wr = wCols + r * 16;
                                for (int c = 0; c < 16; c++) acc += wr[c] * xp[c];
                                yt[r] = acc;
                            }
                        }
                    }

                    int rowOut = 16 * j;
                    for (int tok = 0; tok < batchSize; tok++)
                        Buffer.MemoryCopy(yTile + tok * 16, yRotBatch + (long)tok * n + rowOut, 16 * sizeof(float), 16 * sizeof(float));
                }
            }
        }
        finally
        {
            if (batchSize > 64)
                NativeMemory.Free(yTile);
        }
    }

    /// <summary>
    /// Computes <c>y[b] = gather_pout(post * T_rows^T(W_rotated * T_cols(pre * gather_pin(x[b]))))</c>
    /// across <paramref name="batchSize"/> vectors in a single pass over the trellis code weights.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatMulBatch(TrellisWeightBinding b, float* xBatch, float* yBatch, int batchSize, int yStride = -1)
    {
        if (batchSize <= 0)
            return;
        if (batchSize == 1 && (yStride < 0 || yStride == b.N))
        {
            MatVecMul(b, xBatch, yBatch);
            return;
        }

        int k = b.K;
        int n = b.N;
        int outStride = yStride > 0 ? yStride : n;
        int[] desc = b.Descriptor;
        int bits = GgufTypes.GetTrellisBits(b.Type);
        int nw = 8 * bits;
        int kt = k / 16;
        int nt = n / 16;

        float[] xRotArr = ArrayPool<float>.Shared.Rent(batchSize * k);
        float[] yRotArr = ArrayPool<float>.Shared.Rent(batchSize * n);
        float[] tmpArr = ArrayPool<float>.Shared.Rent(2 * Math.Max(k, n));

        try
        {
            fixed (float* xRotBatch = xRotArr)
            fixed (float* yRotBatch = yRotArr)
            fixed (float* tmp = tmpArr)
            {
                // 1. Transform inputs: x_rot[tok] = s16 * T_cols(pre * gather_pin(x[tok]))
                for (int tok = 0; tok < batchSize; tok++)
                {
                    float* xt = xBatch + (long)tok * k;
                    float* xr = xRotBatch + (long)tok * k;
                    if (b.Pin != null)
                    {
                        for (int i = 0; i < k; i++)
                            xr[i] = xt[b.Pin[i]] * b.Pre[i];
                    }
                    else
                    {
                        ScaleArrayPair(xt, xr, b.Pre, k);
                    }
                    if (!ApplySide(xr, k, desc[3], desc[4], desc[5], ReadOnlySpan<int>.Empty, inverse: false, tmp))
                        throw new InvalidOperationException("Unsupported NariQ column transform in descriptor.");
                    ScaleByS16(xr, b.S16, kt);
                }

                // 2. Batched tile GEMM: decode each 16x16 tile ONCE for all batchSize tokens
                var ctx = new TrellisMatMulBatchCtx
                {
                    Words = (uint*)b.CodeData,
                    ColTbl = (uint)bits is >= 1 and <= 6 ? TrellisDecodeTables.ByBits[bits].ColBase : null,
                    XRotBatch = xRotBatch,
                    YRotBatch = yRotBatch,
                    K = k,
                    N = n,
                    Kt = kt,
                    Nw = nw,
                    Bits = bits,
                    BatchSize = batchSize
                };
                GlacierCpuPool.ParallelFor(nt, &TrellisMatMulBatchWorker, (nint)(&ctx), minItemsPerWorker: 1);

                // 3. Transform outputs: y[tok] = gather_pout(post * T_rows^T(y_rot[tok]))
                ReadOnlySpan<int> rowParts = desc[6] > 0 ? desc.AsSpan(7, desc[6]) : ReadOnlySpan<int>.Empty;
                for (int tok = 0; tok < batchSize; tok++)
                {
                    float* yr = yRotBatch + (long)tok * n;
                    float* yt = yBatch + (long)tok * outStride;
                    if (!ApplySide(yr, n, desc[0], desc[1], desc[2], rowParts, inverse: true, tmp))
                        throw new InvalidOperationException("Unsupported NariQ row transform in descriptor.");
                    if (b.Pout != null)
                    {
                        ScaleArrayPair(yr, yr, b.Post, n);
                        for (int i = 0; i < n; i++)
                            yt[i] = yr[b.Pout[i]];
                    }
                    else
                    {
                        ScaleArrayPair(yr, yt, b.Post, n);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xRotArr);
            ArrayPool<float>.Shared.Return(yRotArr);
            ArrayPool<float>.Shared.Return(tmpArr);
        }
    }

    /// <summary>
    /// Computes a batched frequency-banded NariQ linear projection across <paramref name="batchSize"/> vectors.
    /// </summary>
    public static void MatMulBatchBanded(TrellisBandedWeight banded, float* xBatch, float* yBatch, int batchSize)
    {
        if (batchSize <= 0)
            return;
        if (batchSize == 1)
        {
            MatVecMulBanded(banded, xBatch, yBatch);
            return;
        }

        int totalN = banded.TotalN;
        float[] rawArr = ArrayPool<float>.Shared.Rent(batchSize * totalN);
        try
        {
            fixed (float* rawBatch = rawArr)
            {
                int offset = 0;
                for (int i = 0; i < banded.Bands.Length; i++)
                {
                    var band = banded.Bands[i];
                    MatMulBatch(band, xBatch, rawBatch + offset, batchSize, yStride: totalN);
                    offset += band.N;
                }

                int* gather = banded.VocabGather;
                for (int tok = 0; tok < batchSize; tok++)
                {
                    float* src = rawBatch + (long)tok * totalN;
                    float* dst = yBatch + (long)tok * totalN;
                    for (int v = 0; v < totalN; v++)
                        dst[v] = src[gather[v]];
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rawArr);
        }
    }

    /// <summary>
    /// Full dense dequantization into <paramref name="output"/> (<c>[N, K]</c> row-major FP32),
    /// bit-equivalent to <c>ggml_trellis_dequantize</c>. Used for parity verification and
    /// small/reference materialization.
    /// </summary>
    public static bool DequantizeMatrix(TrellisWeightBinding b, float* output)
    {
        int k = b.K;
        int n = b.N;
        int[] desc = b.Descriptor;
        if (!GgufTypes.IsTrellis(b.Type) || !IsDescriptorSupported(k, n, desc) || b.Pre == null || b.Post == null)
            return false;

        if (b.Pin != null)
        {
            for (int j = 0; j < k; j++)
                if (b.Pin[j] < 0 || b.Pin[j] >= k) return false;
        }
        if (b.Pout != null)
        {
            for (int i = 0; i < n; i++)
                if (b.Pout[i] < 0 || b.Pout[i] >= n) return false;
        }

        DecodeRows(b.Type, b.CodeData, k, 0, n, b.S16, output);

        int nMax = Math.Max(k, n);
        float[] tmpArr = ArrayPool<float>.Shared.Rent(2 * nMax);
        float[] rowArr = ArrayPool<float>.Shared.Rent(k);
        float[] colsArr = ArrayPool<float>.Shared.Rent(16 * n);
        try
        {
            fixed (float* tmp = tmpArr)
            fixed (float* row = rowArr)
            fixed (float* cols = colsArr)
            {
                for (int r = 0; r < n; r++)
                {
                    float* w = output + (long)r * k;
                    if (!ApplySide(w, k, desc[3], desc[4], desc[5], ReadOnlySpan<int>.Empty, inverse: true, tmp))
                        return false;
                    for (int j = 0; j < k; j++)
                        w[j] *= b.Pre[j];
                    if (b.Pin != null)
                    {
                        new Span<float>(row, k).Clear();
                        for (int j = 0; j < k; j++)
                            row[b.Pin[j]] += w[j];
                        Buffer.MemoryCopy(row, w, (long)k * sizeof(float), (long)k * sizeof(float));
                    }
                }

                ReadOnlySpan<int> rowParts = desc[6] > 0 ? desc.AsSpan(7, desc[6]) : ReadOnlySpan<int>.Empty;
                for (int c0 = 0; c0 < k; c0 += 16)
                {
                    for (int r = 0; r < n; r++)
                        for (int c = 0; c < 16; c++)
                            cols[c * n + r] = output[(long)r * k + c0 + c];

                    for (int c = 0; c < 16; c++)
                    {
                        if (!ApplySide(cols + c * n, n, desc[0], desc[1], desc[2], rowParts, inverse: true, tmp))
                            return false;
                    }

                    for (int r = 0; r < n; r++)
                        for (int c = 0; c < 16; c++)
                            output[(long)r * k + c0 + c] = cols[c * n + r] * b.Post[r];
                }

                if (b.Pout != null)
                {
                    float[] rowsCopy = new float[(long)n * k];
                    fixed (float* dst = rowsCopy)
                    {
                        for (int i = 0; i < n; i++)
                            Buffer.MemoryCopy(output + (long)b.Pout[i] * k, dst + (long)i * k, (long)k * sizeof(float), (long)k * sizeof(float));
                        Buffer.MemoryCopy(dst, output, (long)n * k * sizeof(float), (long)n * k * sizeof(float));
                    }
                }
            }
            return true;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(tmpArr);
            ArrayPool<float>.Shared.Return(rowArr);
            ArrayPool<float>.Shared.Return(colsArr);
        }
    }

    /// <summary>
    /// Computes a frequency-banded NariQ linear projection (e.g., 16-band mixed-bitrate LM head)
    /// and scatters/gathers outputs back into vocabulary order via <c>VocabGather</c>.
    /// </summary>
    public static void MatVecMulBanded(TrellisBandedWeight banded, float* x, float* y)
    {
        int totalN = banded.TotalN;
        float[] rawArr = ArrayPool<float>.Shared.Rent(totalN);
        try
        {
            fixed (float* raw = rawArr)
            {
                int offset = 0;
                for (int i = 0; i < banded.Bands.Length; i++)
                {
                    var band = banded.Bands[i];
                    MatVecMul(band, x, raw + offset);
                    offset += band.N;
                }

                int* gather = banded.VocabGather;
                for (int v = 0; v < totalN; v++)
                {
                    y[v] = raw[gather[v]];
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rawArr);
        }
    }

    /// <summary>
    /// Decodes a single embedding row <paramref name="rowIndex"/> from a NariQ trellis embedding
    /// (with no row transform, <c>rows_kind == 0</c>) into <paramref name="dest"/> (<c>[K]</c>).
    /// </summary>
    public static void DecodeEmbeddingRow(TrellisWeightBinding b, int rowIndex, float* dest)
    {
        int k = b.K;
        int[] desc = b.Descriptor;
        int codedRow = b.Pout != null ? b.Pout[rowIndex] : rowIndex;
        int tileRow0 = (codedRow / 16) * 16;
        int localRow = codedRow - tileRow0;

        float[] rowArr = ArrayPool<float>.Shared.Rent(k);
        float[] tmpArr = ArrayPool<float>.Shared.Rent(2 * k);
        try
        {
            fixed (float* w = rowArr)
            fixed (float* tmp = tmpArr)
            {
                int bits = GgufTypes.GetTrellisBits(b.Type);
                int nw = 8 * bits;
                int total = 256 * bits;
                int kt = k / 16;
                uint* words = (uint*)b.CodeData;
                int j = tileRow0 / 16;
                int rowLow = localRow & 7;
                int rowHi = (localRow >> 3) & 1;

                for (int i = 0; i < kt; i++)
                {
                    uint* t = words + ((long)j * kt + i) * nw;
                    float s = b.S16 != null ? (float)BitConverter.UInt16BitsToHalf(b.S16[i]) : 1.0f;
                    int baseCol = 16 * i;

                    for (int q = 0; q < 4; q++)
                    {
                        int a = (rowLow << 2) | q;
                        for (int r = 0; r < 4; r++)
                        {
                            int jj = (rowHi << 2) | r;
                            int p = (a << 3) | jj;
                            int start = ((p + 1) * bits - 16 + total) % total;
                            int wIdx = start >> 5;
                            int o = start & 31;
                            ulong pair = ((ulong)t[wIdx] << 32) | t[(wIdx + 1) % nw];
                            uint state = (uint)(pair >> (48 - o)) & 0xFFFFu;
                            uint x = unchecked(state * 0x83DCD12Du);
                            int v = (int)(((x >> 2) & 63u) + ((x >> 10) & 63u) + ((x >> 18) & 63u) + ((x >> 26) & 63u)) - 126;
                            int col = (q << 1) + (r & 1) + ((r & 2) << 2);
                            w[baseCol + col] = v * s;
                        }
                    }
                }

                ApplySide(w, k, desc[3], desc[4], desc[5], ReadOnlySpan<int>.Empty, inverse: true, tmp);
                float postScale = b.Post[codedRow];

                if (b.Pin != null)
                {
                    new Span<float>(dest, k).Clear();
                    for (int i = 0; i < k; i++)
                        dest[b.Pin[i]] += w[i] * b.Pre[i] * postScale;
                }
                else
                {
                    for (int i = 0; i < k; i++)
                        dest[i] = w[i] * b.Pre[i] * postScale;
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rowArr);
            ArrayPool<float>.Shared.Return(tmpArr);
        }
    }
}
