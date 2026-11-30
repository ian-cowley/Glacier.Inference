using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;

namespace Glacier.Inference.Gpu;

/// <summary>
/// Shared base for Vulkan 1.1 compute inference runners (op graph recording, buffer upload,
/// quantized matvec / MoE helpers, and recurrent-state reset).
/// </summary>
public abstract unsafe class VulkanRunnerBase : ID3D12Model
{
    private protected enum Patch { None, Pos, KvLen, Token, DsaSel }

    private protected sealed class Op
    {
        public VulkanCompute.Kernel K = null!;
        public IntPtr Set;
        public uint[] Push = Array.Empty<uint>();
        public uint Gx = 1, Gy = 1;
        public Patch Patch;
    }

    protected readonly ModelWeights _w;
    private protected readonly VulkanContext _ctx;
    private protected readonly VulkanCompute _vk;
    protected readonly int _maxSeqLen, _vocab;

    private protected readonly List<Op> _embedOps = new();
    private protected readonly List<Op> _layerOps = new();
    private protected readonly List<Op> _finalOps = new();
    private protected readonly List<VulkanCompute.GBuf> _recurrentStates = new();

    private protected VulkanCompute.GBuf _dLogits = null!;
    private protected VulkanCompute.Kernel _pRmsNorm = null!, _pAdd = null!;
    private protected VulkanCompute.Kernel? _pCopyF32, _pBiasAddBatch;
    private protected readonly VulkanCompute.Kernel[] _pEmbed = new VulkanCompute.Kernel[15];
    private protected readonly VulkanCompute.Kernel?[] _pEmbedBatch = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel[] _pQmv = new VulkanCompute.Kernel[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmvQ8 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmm = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmWmma = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmWmmaQ8_128 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmWmmaQ8_64 = new VulkanCompute.Kernel?[15];
    private protected readonly bool[] _pQmmWmmaIsI8 = new bool[15];
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmWmmaSets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmWmmaQ8_128Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmWmmaQ8_64Sets = new();
    private protected VulkanCompute.Kernel? _pQuantQ8_1;
    private protected readonly bool _enableWmmaPrefill = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_WMMA_PREFILL"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkQ8Gemv = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_Q8_GEMV"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkQ8Gemm = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_Q8_GEMM"), "1", StringComparison.Ordinal);
    private protected readonly VulkanCompute.Kernel[] _pMoe = new VulkanCompute.Kernel[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoe = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeWmma = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeWmmaQ8 = new VulkanCompute.Kernel?[15];
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmMoeWmmaSets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmMoeWmmaQ8Sets = new();
    private VulkanDeviceSampler? _deviceSampler;

    public string DeviceName => _ctx.DeviceName;
    public int MaxSeqLen => _maxSeqLen;
    public virtual Glacier.Inference.Memory.KvCachePrecision KvPrecision => Glacier.Inference.Memory.KvCachePrecision.Fp32;
    public bool SupportsDeviceSampling => Environment.GetEnvironmentVariable("GLACIER_NO_DEVICE_SAMPLING") != "1";

    protected VulkanRunnerBase(ModelWeights weights, int maxSeqLen, int deviceOrdinal)
    {
        _w = weights;
        _maxSeqLen = maxSeqLen;
        _vocab = weights.VocabSize;
        _ctx = new VulkanContext(deviceOrdinal);
        _vk = new VulkanCompute(_ctx);
    }

    protected void LoadBaseKernels(bool loadMoe)
    {
        _pRmsNorm = _vk.LoadEmbedded("rmsnorm", 3, 12, writeBindingMask: 1u << 2);
        _pAdd = _vk.LoadEmbedded("elementwise_add", 3, 4, writeBindingMask: 1u << 0);
        if (HasEmbeddedShader("quantize_q8_1"))
        {
            try { _pQuantQ8_1 ??= _vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2)); }
            catch { _pQuantQ8_1 = null; }
        }
        bool loadQ8Gemv = _enableVkQ8Gemv && _pQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct;
        for (int q = 0; q < 15; q++)
        {
            if (HasEmbeddedShader($"embed_q{q}")) _pEmbed[q] = _vk.LoadEmbedded($"embed_q{q}", 2, 8, writeBindingMask: 1u << 1);
            if (HasEmbeddedShader($"qmatvec_q{q}")) _pQmv[q] = _vk.LoadEmbedded($"qmatvec_q{q}", 3, 8, writeBindingMask: 1u << 2);
            if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_q8_q{q}"))
            {
                try { _pQmvQ8[q] = _vk.LoadEmbedded($"qmatvec_q8_q{q}", 4, 8, writeBindingMask: 1u << 3); }
                catch { _pQmvQ8[q] = null; }
            }
            if (loadMoe && HasEmbeddedShader($"qmatvec_moe_q{q}")) _pMoe[q] = _vk.LoadEmbedded($"qmatvec_moe_q{q}", 4, 16, writeBindingMask: 1u << 2);
        }
    }

    protected void LoadBatchKernels(bool loadMoe)
    {
        _pCopyF32 ??= _vk.LoadEmbedded("copy_f32", 2, 12, writeBindingMask: 1u << 1);
        _pBiasAddBatch ??= _vk.LoadEmbedded("bias_add_batch", 2, 8, writeBindingMask: 1u << 0);
        if (_pQuantQ8_1 == null && HasEmbeddedShader("quantize_q8_1"))
        {
            try { _pQuantQ8_1 = _vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2)); }
            catch { _pQuantQ8_1 = null; }
        }
        bool enableWmmaI8 = _ctx.HasCooperativeMatrixInt8Rdna3 && Environment.GetEnvironmentVariable("GLACIER_NO_VK_WMMA_I8") != "1";
        bool enableQ8Wmma = _enableWmmaPrefill && _enableVkQ8Gemm && _pQuantQ8_1 != null &&
                            _ctx.HasCooperativeMatrixInt8Rdna3;
        int loadedQ8Wmma = 0, loadedMoeQ8Wmma = 0;
        for (int q = 0; q < 15; q++)
        {
            if (_pEmbedBatch[q] == null && HasEmbeddedShader($"embed_batch_q{q}"))
                _pEmbedBatch[q] = _vk.LoadEmbedded($"embed_batch_q{q}", 3, 8, writeBindingMask: 1u << 1);
            if (_pQmm[q] == null && HasEmbeddedShader($"qmatmat_q{q}"))
                _pQmm[q] = _vk.LoadEmbedded($"qmatmat_q{q}", 3, 12, writeBindingMask: 1u << 2);
            if (enableQ8Wmma && _pQmmWmmaQ8_128[q] == null &&
                HasEmbeddedShader($"qmatmat_wmma_q8_128_q{q}") && HasEmbeddedShader($"qmatmat_wmma_q8_64_q{q}"))
            {
                try
                {
                    _pQmmWmmaQ8_128[q] = _vk.LoadEmbedded($"qmatmat_wmma_q8_128_q{q}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                    _pQmmWmmaQ8_64[q] = _vk.LoadEmbedded($"qmatmat_wmma_q8_64_q{q}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                    loadedQ8Wmma++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan WMMA] Failed to load qmatmat_wmma_q8_q{q}: {ex.Message}");
                    _pQmmWmmaQ8_128[q] = null;
                    _pQmmWmmaQ8_64[q] = null;
                }
            }
            if (_pQmmWmma[q] == null && _enableWmmaPrefill && _ctx.HasCooperativeMatrix && _ctx.SupportsFloat16 &&
                (_ctx.SubgroupSize == 32 || _ctx.SubgroupSize == 64))
            {
                string? i8Name = enableWmmaI8 && HasEmbeddedShader($"qmatmat_wmma_i8_q{q}") ? $"qmatmat_wmma_i8_q{q}" : null;
                string? fp16Name = HasEmbeddedShader($"qmatmat_wmma_q{q}") ? $"qmatmat_wmma_q{q}" : null;
                if (i8Name != null)
                {
                    try { _pQmmWmma[q] = _vk.LoadEmbedded(i8Name, 3, 12, writeBindingMask: 1u << 2, requiredSubgroupSize: 32); _pQmmWmmaIsI8[q] = true; }
                    catch (Exception ex)
                    {
                        Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan WMMA] Failed to load {i8Name}: {ex.Message}");
                        _pQmmWmma[q] = null; _pQmmWmmaIsI8[q] = false;
                    }
                }
                if (_pQmmWmma[q] == null && fp16Name != null)
                {
                    try { _pQmmWmma[q] = _vk.LoadEmbedded(fp16Name, 3, 12, writeBindingMask: 1u << 2); _pQmmWmmaIsI8[q] = false; }
                    catch { _pQmmWmma[q] = null; }
                }
            }
            if (loadMoe && _pQmmMoe[q] == null && HasEmbeddedShader($"qmatmat_moe_grouped_q{q}"))
                _pQmmMoe[q] = _vk.LoadEmbedded($"qmatmat_moe_grouped_q{q}", 9, 16, writeBindingMask: 1u << 2);
            if (loadMoe && enableQ8Wmma && _pQmmMoeWmmaQ8[q] == null && HasEmbeddedShader($"qmatmat_moe_wmma_q8_q{q}"))
            {
                try
                {
                    _pQmmMoeWmmaQ8[q] = _vk.LoadEmbedded($"qmatmat_moe_wmma_q8_q{q}", 10, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                    loadedMoeQ8Wmma++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan WMMA] Failed to load qmatmat_moe_wmma_q8_q{q}: {ex.Message}");
                    _pQmmMoeWmmaQ8[q] = null;
                }
            }
            if (loadMoe && _pQmmMoeWmma[q] == null && _enableWmmaPrefill && _ctx.HasCooperativeMatrix &&
                _ctx.SupportsFloat16 && (_ctx.SubgroupSize == 32 || _ctx.SubgroupSize == 64) && HasEmbeddedShader($"qmatmat_moe_wmma_q{q}"))
            {
                try { _pQmmMoeWmma[q] = _vk.LoadEmbedded($"qmatmat_moe_wmma_q{q}", 9, 16, writeBindingMask: 1u << 2); }
                catch { _pQmmMoeWmma[q] = null; }
            }
        }
        Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation(
            $"[Vulkan Batch] {_ctx.DeviceName} | Sg={_ctx.SubgroupSize} ReqSg32={_ctx.SupportsRequiredSubgroupSize32} CoopMatF16={_ctx.HasCooperativeMatrix} CoopMatI8Rdna3={_ctx.HasCooperativeMatrixInt8Rdna3} Q8Wmma={loadedQ8Wmma} MoeQ8Wmma={loadedMoeQ8Wmma}");
    }

    private protected static bool HasEmbeddedShader(string name)
    {
        using Stream? s = typeof(VulkanCompute).Assembly.GetManifestResourceStream($"vkshader.{name}.spv");
        return s != null;
    }

    protected static bool IsEmbedKernelType(GgufType t) => t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0 or GgufType.F16 or GgufType.BF16 or GgufType.Q4_0 or GgufType.Q3_K or GgufType.IQ4_NL or GgufType.Q2_K or GgufType.GgmlQ2_0 or GgufType.Q5_0 or GgufType.Q5_1;
    protected static bool IsKernelType(GgufType t) => t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0 or GgufType.IQ4_XS or GgufType.MXFP4 or GgufType.Q3_K or GgufType.IQ4_NL or GgufType.Q2_K or GgufType.Q4_0 or GgufType.F16 or GgufType.BF16 or GgufType.GgmlQ2_0 or GgufType.Q5_0 or GgufType.Q5_1;

    protected static int QIdx(GgufType t) => t switch
    {
        GgufType.Q4_K => 0, GgufType.Q5_K => 1, GgufType.Q6_K => 2, GgufType.Q8_0 => 3,
        GgufType.IQ4_XS => 4, GgufType.MXFP4 => 5, GgufType.Q3_K => 6, GgufType.IQ4_NL => 7,
        GgufType.Q2_K => 8, GgufType.Q4_0 => 9, GgufType.F16 => 10, GgufType.BF16 => 11,
        GgufType.GgmlQ2_0 => 12, GgufType.Q5_0 => 13, GgufType.Q5_1 => 14,
        _ => throw new NotSupportedException($"Unsupported Vulkan quant type {t}"),
    };

    protected static uint FBits(float f) => BitConverter.SingleToUInt32Bits(f);

    protected static long GgufTypeSize(GgufType t, long elements) => t switch
    {
        GgufType.Q4_K => (elements / 256) * 144,
        GgufType.Q5_K => (elements / 256) * 176,
        GgufType.Q6_K => (elements / 256) * 210,
        GgufType.Q8_0 => (elements / 32) * 34,
        GgufType.IQ4_XS => (elements / 256) * 136,
        GgufType.MXFP4 => (elements / 32) * 17,
        GgufType.Q3_K => (elements / 256) * 110,
        GgufType.IQ4_NL => (elements / 32) * 18,
        GgufType.Q2_K => (elements / 256) * 84,
        GgufType.Q4_0 => (elements / 32) * 18,
        GgufType.GgmlQ2_0 => (elements / 64) * 18,
        GgufType.Q5_0 => (elements / 32) * 22,
        GgufType.Q5_1 => (elements / 32) * 24,
        GgufType.F16 => elements * 2,
        GgufType.BF16 => elements * 2,
        _ => throw new NotSupportedException($"Unsupported Vulkan quant type {t}"),
    };

    private protected VulkanCompute.GBuf UploadBytes(byte* ptr, long bytes) => _vk.AllocDeviceFrom(ptr, bytes);
    private protected VulkanCompute.GBuf UploadFloats(float* ptr, int count) => _vk.AllocDeviceFrom(ptr, (long)count * 4);
    private protected VulkanCompute.GBuf AllocDeviceZero(long bytes)
    {
        var b = _vk.AllocDeviceOnly(bytes);
        b.Zero();
        return b;
    }
    private protected VulkanCompute.GBuf AllocStateZero(long bytes) { var b = _vk.Alloc(bytes); b.Zero(); _recurrentStates.Add(b); return b; }

    private protected void AddRmsNorm(List<Op> list, VulkanCompute.GBuf x, VulkanCompute.GBuf w, VulkanCompute.GBuf o, int n, float eps) =>
        list.Add(new Op { K = _pRmsNorm, Set = _vk.MakeSet(_pRmsNorm, x, w, o), Push = [(uint)n, 1u, FBits(eps)], Gx = 1 });

    private protected static int Q8GemvKAlignMask(GgufType t) => t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K ? 255 : 31;
    private protected static int Q8WmmaKAlignMask(GgufType t) => t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K ? 255 : 63;

    private protected bool CanUseQ8Gemv(GgufType t, int k) =>
        _enableVkQ8Gemv && _pQuantQ8_1 != null && _pQmvQ8[QIdx(t)] != null && (k & Q8GemvKAlignMask(t)) == 0;

    private protected bool CanUseQ8Wmma(GgufType t, int k) =>
        _enableVkQ8Gemm && _pQmmWmmaQ8_128[QIdx(t)] != null && (k & Q8WmmaKAlignMask(t)) == 0;

    private protected bool CanUseMoeQ8Wmma(GgufType t, int k) =>
        _enableVkQ8Gemm && _pQmmMoeWmmaQ8[QIdx(t)] != null && (k & Q8WmmaKAlignMask(t)) == 0;

    private protected (VulkanCompute.GBuf XQ, VulkanCompute.GBuf XDS) AllocQ8Pair(long maxElements)
    {
        long padded = Math.Max(32L, (maxElements + 31L) & ~31L);
        return (_vk.AllocDeviceOnly(padded), _vk.AllocDeviceOnly((padded >> 5) * 8L));
    }

    private protected void AddQuantQ8(List<Op> list, VulkanCompute.GBuf x, VulkanCompute.GBuf xQ, VulkanCompute.GBuf xDS, int k)
    {
        if (_pQuantQ8_1 == null || (k & 31) != 0) return;
        list.Add(new Op
        {
            K = _pQuantQ8_1,
            Set = _vk.MakeSet(_pQuantQ8_1, x, xQ, xDS),
            Push = [(uint)k, 1u],
            Gx = (uint)(((k >> 5) + 31) / 32),
        });
    }

    private protected void AddQmv(List<Op> list, GgufType t, VulkanCompute.GBuf w, VulkanCompute.GBuf x, VulkanCompute.GBuf y, int k, int m,
        VulkanCompute.GBuf? xQ = null, VulkanCompute.GBuf? xDS = null)
    {
        int qi = QIdx(t);
        int groups = (m + 3) / 4;
        if (xQ != null && xDS != null && CanUseQ8Gemv(t, k))
        {
            var kernQ8 = _pQmvQ8[qi]!;
            list.Add(new Op { K = kernQ8, Set = _vk.MakeSet(kernQ8, w, xQ, xDS, y), Push = [(uint)k, (uint)m], Gx = (uint)Math.Min(groups, 32768), Gy = (uint)((groups + 32767) / 32768) });
            return;
        }
        var kern = _pQmv[qi];
        list.Add(new Op { K = kern, Set = _vk.MakeSet(kern, w, x, y), Push = [(uint)k, (uint)m], Gx = (uint)Math.Min(groups, 32768), Gy = (uint)((groups + 32767) / 32768) });
    }

    private protected void AddVec(List<Op> list, VulkanCompute.Kernel kern, VulkanCompute.GBuf a, VulkanCompute.GBuf b, VulkanCompute.GBuf o, int n) =>
        list.Add(new Op { K = kern, Set = _vk.MakeSet(kern, a, b, o), Push = [(uint)n], Gx = (uint)((n + 255) / 256) });

    private protected void AddMoeMv(List<Op> list, GgufType t, VulkanCompute.GBuf w, VulkanCompute.GBuf idx, VulkanCompute.GBuf x, VulkanCompute.GBuf y, int k, int m, long sliceBytes, int xStride, int topK)
    {
        var kern = _pMoe[QIdx(t)];
        int groups = (m + 3) / 4;
        list.Add(new Op { K = kern, Set = _vk.MakeSet(kern, w, x, y, idx), Push = [(uint)k, (uint)m, (uint)sliceBytes, (uint)xStride], Gx = (uint)Math.Min(groups, 32768), Gy = (uint)topK });
    }

    private protected void DispatchQuantQ8(IntPtr set, int k, int b)
    {
        if (set == IntPtr.Zero || _pQuantQ8_1 == null || (k & 31) != 0) return;
        _vk.Dispatch(_pQuantQ8_1, set, [(uint)k, (uint)b], (uint)(((b * (k >> 5)) + 31) / 32));
    }

    private protected IntPtr MakeQmmSet(GgufType t, VulkanCompute.GBuf w, VulkanCompute.GBuf x, VulkanCompute.GBuf y,
        VulkanCompute.GBuf? xQ = null, VulkanCompute.GBuf? xDS = null)
    {
        int qi = QIdx(t);
        IntPtr set = _vk.MakeSet(_pQmm[qi]!, w, x, y);
        if (_pQmmWmma[qi] != null)
            _qmmWmmaSets[set] = _vk.MakeSet(_pQmmWmma[qi]!, w, x, y);
        if (xQ != null && xDS != null)
        {
            if (_pQmmWmmaQ8_128[qi] != null)
                _qmmWmmaQ8_128Sets[set] = _vk.MakeSet(_pQmmWmmaQ8_128[qi]!, w, xQ, xDS, y);
            if (_pQmmWmmaQ8_64[qi] != null)
                _qmmWmmaQ8_64Sets[set] = _vk.MakeSet(_pQmmWmmaQ8_64[qi]!, w, xQ, xDS, y);
        }
        return set;
    }

    private protected void DispatchQmm(GgufType t, IntPtr set, int k, int n, int b)
    {
        int qi = QIdx(t);
        if (b >= 16 && CanUseQ8Wmma(t, k))
        {
            if (b <= 64 && _pQmmWmmaQ8_64[qi] != null && _qmmWmmaQ8_64Sets.TryGetValue(set, out IntPtr q8Set64))
            {
                _vk.Dispatch(_pQmmWmmaQ8_64[qi]!, q8Set64, [(uint)k, (uint)n, (uint)b], (uint)((b + 63) / 64), (uint)((n + 127) / 128), 1u);
                return;
            }
            if (_pQmmWmmaQ8_128[qi] != null && _qmmWmmaQ8_128Sets.TryGetValue(set, out IntPtr q8Set128))
            {
                _vk.Dispatch(_pQmmWmmaQ8_128[qi]!, q8Set128, [(uint)k, (uint)n, (uint)b], (uint)((b + 127) / 128), (uint)((n + 127) / 128), 1u);
                return;
            }
        }
        int kAlignMask = _pQmmWmmaIsI8[qi] ? 63 : 31;
        if (b >= 16 && (k & kAlignMask) == 0 && _pQmmWmma[qi] != null && _qmmWmmaSets.TryGetValue(set, out IntPtr wmmaSet))
        {
            _vk.Dispatch(_pQmmWmma[qi]!, wmmaSet, [(uint)k, (uint)n, (uint)b], (uint)((b + 63) / 64), (uint)((n + 63) / 64), 1u);
            return;
        }
        var kern = _pQmm[qi]!;
        int groups = (n + 3) / 4;
        _vk.Dispatch(kern, set, [(uint)k, (uint)n, (uint)b], (uint)Math.Min(groups, 32768), (uint)((b + 7) / 8), (uint)((groups + 32767) / 32768));
    }

    private protected IntPtr MakeMoeGroupedSet(GgufType t, params VulkanCompute.GBuf[] bufs)
    {
        int qi = QIdx(t);
        IntPtr set = _vk.MakeSet(_pQmmMoe[qi]!, bufs);
        if (_pQmmMoeWmma[qi] != null)
            _qmmMoeWmmaSets[set] = _vk.MakeSet(_pQmmMoeWmma[qi]!, bufs);
        return set;
    }

    private protected IntPtr MakeMoeGroupedQ8Set(GgufType t, VulkanCompute.GBuf? xQ, VulkanCompute.GBuf? xDS, params VulkanCompute.GBuf[] bufs)
    {
        IntPtr set = MakeMoeGroupedSet(t, bufs);
        int qi = QIdx(t);
        if (xQ != null && xDS != null && _pQmmMoeWmmaQ8[qi] != null && bufs.Length == 9)
        {
            _qmmMoeWmmaQ8Sets[set] = _vk.MakeSet(_pQmmMoeWmmaQ8[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
        }
        return set;
    }

    private protected void DispatchMoeGrouped(GgufType t, IntPtr set, int k, int n, uint sliceBytes, uint inputMode, uint maxGroups, uint pairCount = 0)
    {
        int qi = QIdx(t);
        if (pairCount >= 32u && CanUseMoeQ8Wmma(t, k) && _qmmMoeWmmaQ8Sets.TryGetValue(set, out IntPtr q8Set))
        {
            _vk.Dispatch(_pQmmMoeWmmaQ8[qi]!, q8Set, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 63) / 64), maxGroups, 1u);
            return;
        }
        if (pairCount >= 32u && (k & 31) == 0 && _pQmmMoeWmma[qi] != null && _qmmMoeWmmaSets.TryGetValue(set, out IntPtr wmmaSet))
        {
            _vk.Dispatch(_pQmmMoeWmma[qi]!, wmmaSet, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 63) / 64), maxGroups, 1u);
            return;
        }
        var kern = _pQmmMoe[qi]!;
        int groups = (n + 3) / 4;
        _vk.Dispatch(kern, set, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)Math.Min(groups, 32768), maxGroups, (uint)((groups + 32767) / 32768));
    }

    private protected void DispatchBiasBatch(IntPtr set, int len, int b) =>
        _vk.Dispatch(_pBiasAddBatch!, set, [(uint)len, (uint)b], (uint)((len * b + 255) / 256));

    private protected void RunFinalOps(int pos) => Run(_finalOps, 0, pos);

    public void ResetKvCache()
    {
        foreach (var buf in _recurrentStates) buf.Zero();
    }

    public virtual void ForwardBatch(ReadOnlySpan<int> tokens, int startPos, Span<float> logits, bool computeLogits = true)
    {
        bool wantLogits = computeLogits && logits.Length >= _vocab;
        ForwardBatchDeviceOnly(tokens, startPos, wantLogits);
        if (wantLogits)
        {
            CopyDeviceLogitsToHost(logits);
        }
    }

    public virtual void ForwardBatchDeviceOnly(ReadOnlySpan<int> tokens, int startPos, bool computeLogits = true)
    {
        for (int i = 0; i < tokens.Length; i++)
        {
            bool last = i == tokens.Length - 1;
            ForwardDeviceOnly(tokens[i], startPos + i, last && computeLogits);
        }
    }

    public void ForwardDeviceOnly(int token, int pos, bool computeLogits = true)
    {
        if ((uint)pos >= (uint)_maxSeqLen) throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position exceeds MaxSeqLen ({_maxSeqLen}).");
        if ((uint)token >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(token), token, "Token id outside vocabulary.");

        _vk.Begin();
        Run(_embedOps, token, pos);
        Run(_layerOps, token, pos);
        if (computeLogits) Run(_finalOps, token, pos);
        _vk.SubmitAndWait();
    }

    public void Forward(int token, int pos, Span<float> logits, bool computeLogits = true)
    {
        bool wantLogits = computeLogits && logits.Length >= _vocab;
        ForwardDeviceOnly(token, pos, wantLogits);
        if (wantLogits)
        {
            CopyDeviceLogitsToHost(logits);
        }
    }

    public int SampleDeviceToken(SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
    {
        _deviceSampler ??= new VulkanDeviceSampler(_vk);
        return _deviceSampler.SampleToken(_dLogits, _vocab, options, recentTokens, fallbackSampler);
    }

    public void CopyDeviceLogitsToHost(Span<float> destination)
    {
        if (destination.Length < _vocab)
            throw new ArgumentException($"Destination length {destination.Length} < VocabSize ({_vocab}).", nameof(destination));
        fixed (float* p = destination) _vk.DownloadDeviceBuffer(_dLogits, p, (long)_vocab * sizeof(float));
    }

    private void Run(List<Op> ops, int token, int pos)
    {
        foreach (var op in ops)
        {
            switch (op.Patch)
            {
                case Patch.Pos: op.Push[0] = (uint)pos; break;
                case Patch.KvLen: op.Push[0] = (uint)(pos + 1); break;
                case Patch.Token: op.Push[1] = (uint)token; break;
                case Patch.DsaSel: op.Push[0] = (uint)Math.Min(pos + 1, _w.DsaTopK); break;
            }
            _vk.Dispatch(op.K, op.Set, op.Push, op.Gx, op.Gy);
        }
    }

    public void Dispose() { _deviceSampler?.Dispose(); _vk.Dispose(); _ctx.Dispose(); }
}
