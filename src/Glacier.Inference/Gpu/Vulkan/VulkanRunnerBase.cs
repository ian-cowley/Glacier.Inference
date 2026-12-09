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
        public string? Name;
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
    private protected readonly VulkanCompute.Kernel?[] _pQmvQ8R2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmvQ8GuSwigluQ8 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmm = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmWmma = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmWmmaQ8_128 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmWmmaQ8_64 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmDp4a_128 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmDp4a_64 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmDp4a_64x128 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmDp4a64GuSwigluQ8 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmB5Q8 = new VulkanCompute.Kernel?[15];
    private protected readonly bool[] _pQmmWmmaIsI8 = new bool[15];
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmWmmaSets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmWmmaQ8_128Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmWmmaQ8_64Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmDp4a_128Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmDp4a_64Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmDp4a_64x128Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmB5Q8Sets = new();
    private protected VulkanCompute.Kernel? _pQuantQ8_1, _pRmsNormQ8, _pResRmsNormQ8, _pSwiGluQ8;
    private protected readonly bool _enableWmmaPrefill = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_WMMA_PREFILL"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkQ8Gemv = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_Q8_GEMV"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkQ8Gemm = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_Q8_GEMM"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkDp4aGemm = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_DP4A_GEMM"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkQmvR2 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_QMV_R2"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkGuSwigluQ8 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_GU_SWIGLU_Q8"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkDp4a128 = string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_DP4A_128"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkDp4a64x128 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_DP4A_64X128"), "1", StringComparison.Ordinal);
    private protected readonly int _dp4a64x128MinN = int.TryParse(Environment.GetEnvironmentVariable("GLACIER_VK_DP4A_64X128_MIN_N"), out int mn) && mn > 0 ? mn : 128;
    private protected readonly bool _enableVkDp4aGuSwigluQ8 = string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_DP4A_GU_Q8"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkMoeGuSwigluQ8 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_VK_MOE_GU_Q8"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkMoeGu32 = string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_MOE_GU32"), "1", StringComparison.Ordinal);
    private protected readonly bool _enableVkMvAdapt = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_MV_ADAPT"), "0", StringComparison.Ordinal);
    private protected readonly int _vkMvWgTarget = ParseWgTarget();
    private protected readonly VulkanCompute.Kernel?[] _pQmvR2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmvR1 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmvQ8Y2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmvQ8Y1 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmvQ8R2_Y2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmvQ8R2_Y1 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmvQ8R1 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeR2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeR1 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeQ8Y2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeQ8Y1 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeQ8R2_Y2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeQ8R2_Y1 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeQ8R1 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmR2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmR1 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmB5Q8Y2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmB5Q8Y1 = new VulkanCompute.Kernel?[15];
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmR2Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmR1Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmB5Q8Y2Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmB5Q8Y1Sets = new();
    private protected readonly bool _vkProfile = string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_PROFILE"), "1", StringComparison.Ordinal);
    private protected readonly bool _vkBatchProfile = string.Equals(Environment.GetEnvironmentVariable("GLACIER_VK_BATCH_PROFILE"), "1", StringComparison.Ordinal);
    private protected bool _vkProfileDone, _vkBatchProfileDone;
    private protected readonly VulkanCompute.Kernel[] _pMoe = new VulkanCompute.Kernel[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeQ8 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeQ8R2 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeQ8GateUpSwiglu = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pMoeQ8GuSwigluQ8 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoe = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeWmma = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeWmmaQ8 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeDp4a = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeDp4a16 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeDp4aGuSwiglu = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeDp4aGuSwigluQ8 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeDp4aGuSwigluQ8_32 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeDp4aGuSwiglu32 = new VulkanCompute.Kernel?[15];
    private protected readonly VulkanCompute.Kernel?[] _pQmmMoeSparseQ8 = new VulkanCompute.Kernel?[15];
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmMoeWmmaSets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmMoeWmmaQ8Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmMoeDp4aSets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmMoeDp4a16Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmMoeDp4aGuSwigluQ8_32Sets = new();
    private protected readonly Dictionary<IntPtr, IntPtr> _qmmMoeSparseQ8Sets = new();
    private VulkanDeviceSampler? _deviceSampler;

    public string DeviceName => _ctx.DeviceName;
    public int MaxSeqLen => _maxSeqLen;
    public virtual Glacier.Inference.Memory.KvCachePrecision KvPrecision => Glacier.Inference.Memory.KvCachePrecision.Fp32;
    public bool SupportsDeviceSampling => Environment.GetEnvironmentVariable("GLACIER_NO_DEVICE_SAMPLING") != "1";

    internal static int ParseWgTarget(string? rawPrimary = null, string? rawFallback = null)
    {
        string? raw = rawPrimary ?? Environment.GetEnvironmentVariable("GLACIER_VK_MV_WG_TARGET");
        if (string.IsNullOrWhiteSpace(raw))
            raw = rawFallback ?? Environment.GetEnvironmentVariable("WG_TARGET");
        return int.TryParse(raw, out int v) && v > 0 ? v : 1024;
    }

    internal static int SelectAdaptiveRows(int n, int baseRows, int wgTarget, bool adaptEnabled)
    {
        if (!adaptEnabled || wgTarget <= 0 || baseRows <= 1 || n <= 0)
            return baseRows;
        int r = baseRows;
        while (r > 1 && (n / r) < wgTarget)
            r >>= 1;
        return r;
    }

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
        if (loadQ8Gemv && _ctx.SupportsSubgroupShuffle)
        {
            if (HasEmbeddedShader("rmsnorm_q8"))
            {
                try { _pRmsNormQ8 ??= _vk.LoadEmbedded("rmsnorm_q8", 5, 8, writeBindingMask: (1u << 2) | (1u << 3) | (1u << 4)); }
                catch { _pRmsNormQ8 = null; }
            }
            if (HasEmbeddedShader("residual_rmsnorm_q8"))
            {
                try { _pResRmsNormQ8 ??= _vk.LoadEmbedded("residual_rmsnorm_q8", 6, 8, writeBindingMask: (1u << 0) | (1u << 3) | (1u << 4) | (1u << 5)); }
                catch { _pResRmsNormQ8 = null; }
            }
            if (HasEmbeddedShader("swiglu_q8"))
            {
                try { _pSwiGluQ8 ??= _vk.LoadEmbedded("swiglu_q8", 4, 4, writeBindingMask: (1u << 2) | (1u << 3)); }
                catch { _pSwiGluQ8 = null; }
            }
        }
        bool loadQ8R2 = loadQ8Gemv && _enableVkQmvR2 && _ctx.SupportsRequiredSubgroupSize32 && _ctx.SupportsSubgroupShuffle;
        for (int q = 0; q < 15; q++)
        {
            if (HasEmbeddedShader($"embed_q{q}")) _pEmbed[q] = _vk.LoadEmbedded($"embed_q{q}", 2, 8, writeBindingMask: 1u << 1);
            if (HasEmbeddedShader($"qmatvec_q{q}")) _pQmv[q] = _vk.LoadEmbedded($"qmatvec_q{q}", 3, 8, writeBindingMask: 1u << 2);
            if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_q8_q{q}"))
            {
                try { _pQmvQ8[q] = _vk.LoadEmbedded($"qmatvec_q8_q{q}", 4, 8, writeBindingMask: 1u << 3); }
                catch { _pQmvQ8[q] = null; }
            }
            if (loadQ8R2 && HasEmbeddedShader($"qmatvec_q8_r2_q{q}"))
            {
                try { _pQmvQ8R2[q] = _vk.LoadEmbedded($"qmatvec_q8_r2_q{q}", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32); }
                catch { _pQmvQ8R2[q] = null; }
            }
            if (loadQ8R2 && HasEmbeddedShader($"qmatvec_q8_gu_swiglu_q8_q{q}"))
            {
                try { _pQmvQ8GuSwigluQ8[q] = _vk.LoadEmbedded($"qmatvec_q8_gu_swiglu_q8_q{q}", 6, 8, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32); }
                catch { _pQmvQ8GuSwigluQ8[q] = null; }
            }
            if (loadMoe && HasEmbeddedShader($"qmatvec_moe_q{q}")) _pMoe[q] = _vk.LoadEmbedded($"qmatvec_moe_q{q}", 4, 16, writeBindingMask: 1u << 2);
            if (loadMoe && loadQ8Gemv && HasEmbeddedShader($"qmatvec_moe_q8_q{q}"))
            {
                try { _pMoeQ8[q] = _vk.LoadEmbedded($"qmatvec_moe_q8_q{q}", 5, 16, writeBindingMask: 1u << 3); }
                catch { _pMoeQ8[q] = null; }
            }
            if (loadMoe && loadQ8R2 && HasEmbeddedShader($"qmatvec_moe_q8_r2_q{q}"))
            {
                try { _pMoeQ8R2[q] = _vk.LoadEmbedded($"qmatvec_moe_q8_r2_q{q}", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32); }
                catch { _pMoeQ8R2[q] = null; }
            }
            if (loadMoe && loadQ8Gemv && HasEmbeddedShader($"qmatvec_moe_q8_gate_up_swiglu_q{q}"))
            {
                try { _pMoeQ8GateUpSwiglu[q] = _vk.LoadEmbedded($"qmatvec_moe_q8_gate_up_swiglu_q{q}", 6, 12, writeBindingMask: 1u << 4); }
                catch { _pMoeQ8GateUpSwiglu[q] = null; }
            }
            if (loadMoe && loadQ8R2 && HasEmbeddedShader($"qmatvec_moe_q8_gu_swiglu_q8_q{q}"))
            {
                try { _pMoeQ8GuSwigluQ8[q] = _vk.LoadEmbedded($"qmatvec_moe_q8_gu_swiglu_q8_q{q}", 7, 12, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32); }
                catch { _pMoeQ8GuSwigluQ8[q] = null; }
            }
            if (_enableVkMvAdapt)
            {
                if (HasEmbeddedShader($"qmatvec_r2_q{q}")) _pQmvR2[q] = _vk.LoadEmbedded($"qmatvec_r2_q{q}", 3, 8, writeBindingMask: 1u << 2);
                if (HasEmbeddedShader($"qmatvec_r1_q{q}")) _pQmvR1[q] = _vk.LoadEmbedded($"qmatvec_r1_q{q}", 3, 8, writeBindingMask: 1u << 2);
                if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_q8_y2_q{q}"))
                {
                    try { _pQmvQ8Y2[q] = _vk.LoadEmbedded($"qmatvec_q8_y2_q{q}", 4, 8, writeBindingMask: 1u << 3); } catch { _pQmvQ8Y2[q] = null; }
                }
                if (loadQ8Gemv && HasEmbeddedShader($"qmatvec_q8_y1_q{q}"))
                {
                    try { _pQmvQ8Y1[q] = _vk.LoadEmbedded($"qmatvec_q8_y1_q{q}", 4, 8, writeBindingMask: 1u << 3); } catch { _pQmvQ8Y1[q] = null; }
                }
                if (loadQ8R2 && HasEmbeddedShader($"qmatvec_q8_r2_y2_q{q}"))
                {
                    try { _pQmvQ8R2_Y2[q] = _vk.LoadEmbedded($"qmatvec_q8_r2_y2_q{q}", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32); } catch { _pQmvQ8R2_Y2[q] = null; }
                }
                if (loadQ8R2 && HasEmbeddedShader($"qmatvec_q8_r2_y1_q{q}"))
                {
                    try { _pQmvQ8R2_Y1[q] = _vk.LoadEmbedded($"qmatvec_q8_r2_y1_q{q}", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32); } catch { _pQmvQ8R2_Y1[q] = null; }
                }
                if (loadQ8R2 && HasEmbeddedShader($"qmatvec_q8_r1_q{q}"))
                {
                    try { _pQmvQ8R1[q] = _vk.LoadEmbedded($"qmatvec_q8_r1_q{q}", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32); } catch { _pQmvQ8R1[q] = null; }
                }
                if (loadMoe && HasEmbeddedShader($"qmatvec_moe_r2_q{q}")) _pMoeR2[q] = _vk.LoadEmbedded($"qmatvec_moe_r2_q{q}", 4, 16, writeBindingMask: 1u << 2);
                if (loadMoe && HasEmbeddedShader($"qmatvec_moe_r1_q{q}")) _pMoeR1[q] = _vk.LoadEmbedded($"qmatvec_moe_r1_q{q}", 4, 16, writeBindingMask: 1u << 2);
                if (loadMoe && loadQ8Gemv && HasEmbeddedShader($"qmatvec_moe_q8_y2_q{q}"))
                {
                    try { _pMoeQ8Y2[q] = _vk.LoadEmbedded($"qmatvec_moe_q8_y2_q{q}", 5, 16, writeBindingMask: 1u << 3); } catch { _pMoeQ8Y2[q] = null; }
                }
                if (loadMoe && loadQ8Gemv && HasEmbeddedShader($"qmatvec_moe_q8_y1_q{q}"))
                {
                    try { _pMoeQ8Y1[q] = _vk.LoadEmbedded($"qmatvec_moe_q8_y1_q{q}", 5, 16, writeBindingMask: 1u << 3); } catch { _pMoeQ8Y1[q] = null; }
                }
                if (loadMoe && loadQ8R2 && HasEmbeddedShader($"qmatvec_moe_q8_r2_y2_q{q}"))
                {
                    try { _pMoeQ8R2_Y2[q] = _vk.LoadEmbedded($"qmatvec_moe_q8_r2_y2_q{q}", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32); } catch { _pMoeQ8R2_Y2[q] = null; }
                }
                if (loadMoe && loadQ8R2 && HasEmbeddedShader($"qmatvec_moe_q8_r2_y1_q{q}"))
                {
                    try { _pMoeQ8R2_Y1[q] = _vk.LoadEmbedded($"qmatvec_moe_q8_r2_y1_q{q}", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32); } catch { _pMoeQ8R2_Y1[q] = null; }
                }
                if (loadMoe && loadQ8R2 && HasEmbeddedShader($"qmatvec_moe_q8_r1_q{q}"))
                {
                    try { _pMoeQ8R1[q] = _vk.LoadEmbedded($"qmatvec_moe_q8_r1_q{q}", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32); } catch { _pMoeQ8R1[q] = null; }
                }
            }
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
        bool enableDp4aGemm = _enableWmmaPrefill && _enableVkQ8Gemm && _enableVkDp4aGemm &&
                              _pQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct &&
                              !_ctx.HasCooperativeMatrixInt8Rdna3;
        bool enableMoeQ8Sparse = _enableVkQ8Gemv && _pQuantQ8_1 != null &&
                                  _ctx.SupportsIntegerDotProduct && _ctx.SupportsRequiredSubgroupSize32;
        bool enableB5Q8 = _enableVkQ8Gemv && _pQuantQ8_1 != null && _ctx.SupportsIntegerDotProduct;
        int loadedQ8Wmma = 0, loadedDp4aGemm = 0, loadedMoeQ8Wmma = 0, loadedMoeDp4a = 0;
        for (int q = 0; q < 15; q++)
        {
            if (_pEmbedBatch[q] == null && HasEmbeddedShader($"embed_batch_q{q}"))
                _pEmbedBatch[q] = _vk.LoadEmbedded($"embed_batch_q{q}", 3, 8, writeBindingMask: 1u << 1);
            if (_pQmm[q] == null && HasEmbeddedShader($"qmatmat_q{q}"))
                _pQmm[q] = _vk.LoadEmbedded($"qmatmat_q{q}", 3, 12, writeBindingMask: 1u << 2);
            if (_enableVkMvAdapt)
            {
                if (_pQmmR2[q] == null && HasEmbeddedShader($"qmatmat_r2_q{q}"))
                    _pQmmR2[q] = _vk.LoadEmbedded($"qmatmat_r2_q{q}", 3, 12, writeBindingMask: 1u << 2);
                if (_pQmmR1[q] == null && HasEmbeddedShader($"qmatmat_r1_q{q}"))
                    _pQmmR1[q] = _vk.LoadEmbedded($"qmatmat_r1_q{q}", 3, 12, writeBindingMask: 1u << 2);
            }
            if (enableB5Q8 && _pQmmB5Q8[q] == null && HasEmbeddedShader($"qmatmat_b5_q8_q{q}") &&
                (q != 12 || _ctx.SupportsRequiredSubgroupSize32))
            {
                try { _pQmmB5Q8[q] = _vk.LoadEmbedded($"qmatmat_b5_q8_q{q}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: q == 12 ? 32u : 0u); }
                catch { _pQmmB5Q8[q] = null; }
                if (_enableVkMvAdapt && _pQmmB5Q8[q] != null)
                {
                    if (_pQmmB5Q8Y2[q] == null && HasEmbeddedShader($"qmatmat_b5_q8_y2_q{q}"))
                    {
                        try { _pQmmB5Q8Y2[q] = _vk.LoadEmbedded($"qmatmat_b5_q8_y2_q{q}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: q == 12 ? 32u : 0u); } catch { _pQmmB5Q8Y2[q] = null; }
                    }
                    if (_pQmmB5Q8Y1[q] == null && HasEmbeddedShader($"qmatmat_b5_q8_y1_q{q}"))
                    {
                        try { _pQmmB5Q8Y1[q] = _vk.LoadEmbedded($"qmatmat_b5_q8_y1_q{q}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: q == 12 ? 32u : 0u); } catch { _pQmmB5Q8Y1[q] = null; }
                    }
                }
            }
            if (enableDp4aGemm && _enableVkDp4a128 && _pQmmDp4a_128[q] == null && HasEmbeddedShader($"qmatmat_dp4a_128_q{q}"))
            {
                try
                {
                    _pQmmDp4a_128[q] = _vk.LoadEmbedded($"qmatmat_dp4a_128_q{q}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                    loadedDp4aGemm++;
                }
                catch { _pQmmDp4a_128[q] = null; }
            }
            if (enableDp4aGemm && _enableVkDp4a64x128 && _ctx.SupportsRequiredSubgroupSize32 &&
                _pQmmDp4a_64x128[q] == null && HasEmbeddedShader($"qmatmat_dp4a_64x128_q{q}"))
            {
                try
                {
                    _pQmmDp4a_64x128[q] = _vk.LoadEmbedded($"qmatmat_dp4a_64x128_q{q}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                    loadedDp4aGemm++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan DP4A] Failed to load qmatmat_dp4a_64x128_q{q}: {ex.Message}");
                    _pQmmDp4a_64x128[q] = null;
                }
            }
            if (enableDp4aGemm && _pQmmDp4a_64[q] == null && HasEmbeddedShader($"qmatmat_dp4a_64_q{q}"))
            {
                try
                {
                    _pQmmDp4a_64[q] = _vk.LoadEmbedded($"qmatmat_dp4a_64_q{q}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                    loadedDp4aGemm++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan DP4A] Failed to load qmatmat_dp4a_64_q{q}: {ex.Message}");
                    _pQmmDp4a_64[q] = null;
                }
            }
            if (enableDp4aGemm && _enableVkDp4aGuSwigluQ8 && _ctx.SupportsRequiredSubgroupSize32 && _ctx.SupportsSubgroupShuffle &&
                _pQmmDp4a64GuSwigluQ8[q] == null && HasEmbeddedShader($"qmatmat_dp4a_64_gu_swiglu_q8_q{q}"))
            {
                try
                {
                    _pQmmDp4a64GuSwigluQ8[q] = _vk.LoadEmbedded($"qmatmat_dp4a_64_gu_swiglu_q8_q{q}", 6, 12, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
                    loadedDp4aGemm++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan DP4A] Failed to load qmatmat_dp4a_64_gu_swiglu_q8_q{q}: {ex.Message}");
                    _pQmmDp4a64GuSwigluQ8[q] = null;
                }
            }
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
            if (loadMoe && enableMoeQ8Sparse && _pQmmMoeSparseQ8[q] == null && HasEmbeddedShader($"qmatmat_moe_sparse_q8_q{q}"))
            {
                try { _pQmmMoeSparseQ8[q] = _vk.LoadEmbedded($"qmatmat_moe_sparse_q8_q{q}", 10, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32); }
                catch { _pQmmMoeSparseQ8[q] = null; }
            }
            if (loadMoe && enableDp4aGemm && _pQmmMoeDp4a[q] == null && HasEmbeddedShader($"qmatmat_moe_dp4a_q{q}"))
            {
                try
                {
                    _pQmmMoeDp4a[q] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_q{q}", 10, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                    loadedMoeDp4a++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan DP4A] Failed to load qmatmat_moe_dp4a_q{q}: {ex.Message}");
                    _pQmmMoeDp4a[q] = null;
                }
            }
            if (loadMoe && enableDp4aGemm && _pQmmMoeDp4a16[q] == null && HasEmbeddedShader($"qmatmat_moe_dp4a_16_q{q}"))
            {
                try
                {
                    _pQmmMoeDp4a16[q] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_16_q{q}", 10, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                    loadedMoeDp4a++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan DP4A] Failed to load qmatmat_moe_dp4a_16_q{q}: {ex.Message}");
                    _pQmmMoeDp4a16[q] = null;
                }
            }
            if (loadMoe && enableDp4aGemm && _pQmmMoeDp4aGuSwiglu[q] == null && HasEmbeddedShader($"qmatmat_moe_dp4a_gu_swiglu_q{q}"))
            {
                try
                {
                    _pQmmMoeDp4aGuSwiglu[q] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_q{q}", 11, 16, writeBindingMask: 1u << 4, requiredSubgroupSize: 32);
                    loadedMoeDp4a++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan DP4A] Failed to load qmatmat_moe_dp4a_gu_swiglu_q{q}: {ex.Message}");
                    _pQmmMoeDp4aGuSwiglu[q] = null;
                }
            }
            if (loadMoe && enableDp4aGemm && _enableVkMoeGuSwigluQ8 && _ctx.SupportsRequiredSubgroupSize32 && _ctx.SupportsSubgroupShuffle &&
                _pQmmMoeDp4aGuSwigluQ8[q] == null && HasEmbeddedShader($"qmatmat_moe_dp4a_gu_swiglu_q8_q{q}"))
            {
                try
                {
                    _pQmmMoeDp4aGuSwigluQ8[q] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_q8_q{q}", 12, 16, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
                    loadedMoeDp4a++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan DP4A] Failed to load qmatmat_moe_dp4a_gu_swiglu_q8_q{q}: {ex.Message}");
                    _pQmmMoeDp4aGuSwigluQ8[q] = null;
                }
            }
            if (loadMoe && enableDp4aGemm && _enableVkMoeGuSwigluQ8 && _ctx.SupportsRequiredSubgroupSize32 && _ctx.SupportsSubgroupShuffle &&
                _pQmmMoeDp4aGuSwigluQ8_32[q] == null && HasEmbeddedShader($"qmatmat_moe_dp4a_gu_swiglu_q8_32_q{q}"))
            {
                try
                {
                    _pQmmMoeDp4aGuSwigluQ8_32[q] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_q8_32_q{q}", 12, 16, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
                    loadedMoeDp4a++;
                }
                catch (Exception ex)
                {
                    Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation($"[Vulkan DP4A] Failed to load qmatmat_moe_dp4a_gu_swiglu_q8_32_q{q}: {ex.Message}");
                    _pQmmMoeDp4aGuSwigluQ8_32[q] = null;
                }
            }
            if (loadMoe && enableDp4aGemm && _pQmmMoeDp4aGuSwiglu32[q] == null && HasEmbeddedShader($"qmatmat_moe_dp4a_gu_swiglu_32_q{q}"))
            {
                try
                {
                    _pQmmMoeDp4aGuSwiglu32[q] = _vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_32_q{q}", 11, 16, writeBindingMask: 1u << 4, requiredSubgroupSize: 32);
                    loadedMoeDp4a++;
                }
                catch { _pQmmMoeDp4aGuSwiglu32[q] = null; }
            }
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
            $"[Vulkan Batch] {_ctx.DeviceName} | Sg={_ctx.SubgroupSize} ReqSg32={_ctx.SupportsRequiredSubgroupSize32} CoopMatF16={_ctx.HasCooperativeMatrix} CoopMatI8Rdna3={_ctx.HasCooperativeMatrixInt8Rdna3} Q8Wmma={loadedQ8Wmma} Dp4aGemm={loadedDp4aGemm} MoeQ8Wmma={loadedMoeQ8Wmma} MoeDp4a={loadedMoeDp4a}");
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

    private protected static int Q8GemvKAlignMask(GgufType t) =>
        t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K ? 255 :
        t == GgufType.GgmlQ2_0 ? 63 : 31;
    private protected static int Q8WmmaKAlignMask(GgufType t) => t is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K ? 255 : 63;

    private protected bool CanUseQ8Gemv(GgufType t, int k) =>
        _enableVkQ8Gemv && _pQuantQ8_1 != null && (_pQmvQ8R2[QIdx(t)] != null || _pQmvQ8[QIdx(t)] != null) && (k & Q8GemvKAlignMask(t)) == 0;

    private protected bool CanUseQ8GuSwigluQ8(GgufType gateT, GgufType upT, int k, int n) =>
        gateT == upT && _enableVkQ8Gemv && _enableVkQmvR2 && _enableVkGuSwigluQ8 && _pQuantQ8_1 != null &&
        _pQmvQ8GuSwigluQ8[QIdx(gateT)] != null && (k & Q8GemvKAlignMask(gateT)) == 0 && (n & 31) == 0;

    private protected bool CanUseQ8Wmma(GgufType t, int k) =>
        _enableVkQ8Gemm && _pQmmWmmaQ8_128[QIdx(t)] != null && (k & Q8WmmaKAlignMask(t)) == 0;

    private protected bool CanUseQ8Dp4a(GgufType t, int k) =>
        _enableVkQ8Gemm && _enableVkDp4aGemm && (_pQmmDp4a_64[QIdx(t)] != null || _pQmmDp4a_64x128[QIdx(t)] != null || _pQmmDp4a_128[QIdx(t)] != null) && (k & Q8WmmaKAlignMask(t)) == 0;

    private protected bool CanUseQ8Dp4aGuSwigluQ8(GgufType gateT, GgufType upT, int k, int n) =>
        _enableVkDp4aGuSwigluQ8 && gateT == upT && !CanUseQ8Wmma(gateT, k) && _enableVkQ8Gemm && _enableVkDp4aGemm &&
        _pQmmDp4a64GuSwigluQ8[QIdx(gateT)] != null && (k & Q8WmmaKAlignMask(gateT)) == 0 && (n & 31) == 0;

    private protected bool CanUseQ8B5(GgufType t, int k) =>
        _enableVkQ8Gemv && _pQuantQ8_1 != null && _pQmmB5Q8[QIdx(t)] != null && (k & Q8GemvKAlignMask(t)) == 0;

    private protected bool CanUseQ8BatchGemm(GgufType t, int k) =>
        CanUseQ8Wmma(t, k) || CanUseQ8Dp4a(t, k);

    private protected bool NeedsQ8Batch(GgufType t, int k, int b) =>
        (b >= 16 && CanUseQ8BatchGemm(t, k)) || (b >= 2 && b <= 5 && CanUseQ8B5(t, k));

    private protected bool CanUseMoeQ8(GgufType t, int k) =>
        _enableVkQ8Gemv && _pQuantQ8_1 != null && (_pMoeQ8R2[QIdx(t)] != null || _pMoeQ8[QIdx(t)] != null) && (k & Q8GemvKAlignMask(t)) == 0;

    private protected bool CanUseMoeQ8GateUpSwiglu(GgufType gateT, GgufType upT, int k) =>
        gateT == upT && _enableVkQ8Gemv && _pQuantQ8_1 != null && _pMoeQ8GateUpSwiglu[QIdx(gateT)] != null && (k & Q8GemvKAlignMask(gateT)) == 0;

    private protected bool CanUseMoeQ8GuSwigluQ8(GgufType gateT, GgufType upT, int k, int n) =>
        gateT == upT && _enableVkQ8Gemv && _enableVkQmvR2 && _enableVkGuSwigluQ8 && _pQuantQ8_1 != null &&
        _pMoeQ8GuSwigluQ8[QIdx(gateT)] != null && (k & Q8GemvKAlignMask(gateT)) == 0 && (n & 31) == 0;

    private protected bool CanUseMoeQ8Wmma(GgufType t, int k) =>
        _enableVkQ8Gemm && _pQmmMoeWmmaQ8[QIdx(t)] != null && (k & Q8WmmaKAlignMask(t)) == 0;

    private protected bool CanUseMoeQ8Dp4a(GgufType t, int k) =>
        _enableVkQ8Gemm && _enableVkDp4aGemm && _pQmmMoeDp4a[QIdx(t)] != null && (k & Q8WmmaKAlignMask(t)) == 0;

    private protected bool CanUseMoeQ8Dp4aGuSwiglu(GgufType gateT, GgufType upT, int gateSlice, int upSlice, int k, uint pairCount, uint nExp, uint maxGroups) =>
        gateT == upT && gateSlice == upSlice && pairCount >= 32u &&
        (nExp == 0u || pairCount >= 2u * nExp) &&
        !CanUseMoeQ8Wmma(gateT, k) && _enableVkQ8Gemm && _enableVkDp4aGemm &&
        _pQmmMoeDp4aGuSwiglu[QIdx(gateT)] != null && (k & Q8WmmaKAlignMask(gateT)) == 0;

    private protected bool CanUseMoeQ8Dp4aGuSwigluQ8(GgufType gateT, GgufType upT, int gateSlice, int upSlice, int k, int n, uint pairCount, uint nExp, uint maxGroups) =>
        _enableVkMoeGuSwigluQ8 && gateT == upT && gateSlice == upSlice && pairCount >= 32u &&
        (nExp == 0u || pairCount >= 2u * nExp) &&
        !CanUseMoeQ8Wmma(gateT, k) && _enableVkQ8Gemm && _enableVkDp4aGemm &&
        _pQmmMoeDp4aGuSwigluQ8[QIdx(gateT)] != null && (k & Q8WmmaKAlignMask(gateT)) == 0 && (n & 31) == 0;

    private protected bool CanUseMoeQ8Dp4aGuSwiglu32(GgufType gateT, GgufType upT, int gateSlice, int upSlice, int k, uint pairCount, uint nExp, uint maxGroups) =>
        _enableVkMoeGu32 && gateT == upT && gateSlice == upSlice && pairCount >= 32u && pairCount > 20u * Math.Max(1u, maxGroups) &&
        (nExp == 0u || pairCount >= 2u * nExp) &&
        !CanUseMoeQ8Wmma(gateT, k) && _enableVkQ8Gemm && _enableVkDp4aGemm &&
        _pQmmMoeDp4aGuSwiglu32[QIdx(gateT)] != null && (k & Q8WmmaKAlignMask(gateT)) == 0;

    private protected bool CanUseMoeQ8Sparse(GgufType t, int k) =>
        _enableVkQ8Gemv && _pQuantQ8_1 != null && _pQmmMoeSparseQ8[QIdx(t)] != null && (k & Q8GemvKAlignMask(t)) == 0;

    private protected bool CanUseMoeQ8Batch(GgufType t, int k) =>
        CanUseMoeQ8Wmma(t, k) || CanUseMoeQ8Dp4a(t, k) || CanUseMoeQ8Sparse(t, k);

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
        if (xQ != null && xDS != null && CanUseQ8Gemv(t, k))
        {
            if (_pQmvQ8R2[qi] is { } kernR2)
            {
                int r = SelectAdaptiveRows(m, 8, _vkMvWgTarget, _enableVkMvAdapt);
                var (effK, effR) = r switch
                {
                    1 when _pQmvQ8R1[qi] != null => (_pQmvQ8R1[qi]!, 1),
                    <= 2 when _pQmvQ8R2_Y1[qi] != null => (_pQmvQ8R2_Y1[qi]!, 2),
                    <= 4 when _pQmvQ8R2_Y2[qi] != null => (_pQmvQ8R2_Y2[qi]!, 4),
                    _ => (kernR2, 8)
                };
                int groupsR2 = (m + effR - 1) / effR;
                list.Add(new Op { K = effK, Set = _vk.MakeSet(effK, w, xQ, xDS, y), Push = [(uint)k, (uint)m], Gx = (uint)Math.Min(groupsR2, 32768), Gy = (uint)((groupsR2 + 32767) / 32768) });
                return;
            }
            int rq8 = SelectAdaptiveRows(m, 4, _vkMvWgTarget, _enableVkMvAdapt);
            var (kernQ8, effRq8) = rq8 switch
            {
                1 when _pQmvQ8Y1[qi] != null => (_pQmvQ8Y1[qi]!, 1),
                <= 2 when _pQmvQ8Y2[qi] != null => (_pQmvQ8Y2[qi]!, 2),
                _ => (_pQmvQ8[qi]!, 4)
            };
            int groupsQ8 = (m + effRq8 - 1) / effRq8;
            list.Add(new Op { K = kernQ8, Set = _vk.MakeSet(kernQ8, w, xQ, xDS, y), Push = [(uint)k, (uint)m], Gx = (uint)Math.Min(groupsQ8, 32768), Gy = (uint)((groupsQ8 + 32767) / 32768) });
            return;
        }
        int rF32 = SelectAdaptiveRows(m, 4, _vkMvWgTarget, _enableVkMvAdapt);
        var (kern, effRF32) = rF32 switch
        {
            1 when _pQmvR1[qi] != null => (_pQmvR1[qi]!, 1),
            <= 2 when _pQmvR2[qi] != null => (_pQmvR2[qi]!, 2),
            _ => (_pQmv[qi], 4)
        };
        int groups = (m + effRF32 - 1) / effRF32;
        list.Add(new Op { K = kern, Set = _vk.MakeSet(kern, w, x, y), Push = [(uint)k, (uint)m], Gx = (uint)Math.Min(groups, 32768), Gy = (uint)((groups + 32767) / 32768) });
    }

    private protected void AddVec(List<Op> list, VulkanCompute.Kernel kern, VulkanCompute.GBuf a, VulkanCompute.GBuf b, VulkanCompute.GBuf o, int n) =>
        list.Add(new Op { K = kern, Set = _vk.MakeSet(kern, a, b, o), Push = [(uint)n], Gx = (uint)((n + 255) / 256) });

    private protected void AddMoeMv(List<Op> list, GgufType t, VulkanCompute.GBuf w, VulkanCompute.GBuf idx, VulkanCompute.GBuf x, VulkanCompute.GBuf y, int k, int m, long sliceBytes, int xStride, int topK,
        VulkanCompute.GBuf? xQ = null, VulkanCompute.GBuf? xDS = null)
    {
        int qi = QIdx(t);
        if (xQ != null && xDS != null && CanUseMoeQ8(t, k))
        {
            if (_pMoeQ8R2[qi] is { } kernMoeR2)
            {
                int r = SelectAdaptiveRows(m, 8, _vkMvWgTarget, _enableVkMvAdapt);
                var (effK, effR) = r switch
                {
                    1 when _pMoeQ8R1[qi] != null => (_pMoeQ8R1[qi]!, 1),
                    <= 2 when _pMoeQ8R2_Y1[qi] != null => (_pMoeQ8R2_Y1[qi]!, 2),
                    <= 4 when _pMoeQ8R2_Y2[qi] != null => (_pMoeQ8R2_Y2[qi]!, 4),
                    _ => (kernMoeR2, 8)
                };
                int groupsR2 = (m + effR - 1) / effR;
                list.Add(new Op { K = effK, Set = _vk.MakeSet(effK, w, xQ, xDS, y, idx), Push = [(uint)k, (uint)m, (uint)sliceBytes, (uint)xStride], Gx = (uint)Math.Min(groupsR2, 32768), Gy = (uint)topK });
                return;
            }
            int rq8 = SelectAdaptiveRows(m, 4, _vkMvWgTarget, _enableVkMvAdapt);
            var (kernQ8, effRq8) = rq8 switch
            {
                1 when _pMoeQ8Y1[qi] != null => (_pMoeQ8Y1[qi]!, 1),
                <= 2 when _pMoeQ8Y2[qi] != null => (_pMoeQ8Y2[qi]!, 2),
                _ => (_pMoeQ8[qi]!, 4)
            };
            int groupsQ8 = (m + effRq8 - 1) / effRq8;
            list.Add(new Op { K = kernQ8, Set = _vk.MakeSet(kernQ8, w, xQ, xDS, y, idx), Push = [(uint)k, (uint)m, (uint)sliceBytes, (uint)xStride], Gx = (uint)Math.Min(groupsQ8, 32768), Gy = (uint)topK });
            return;
        }
        int rF32 = SelectAdaptiveRows(m, 4, _vkMvWgTarget, _enableVkMvAdapt);
        var (kern, effRF32) = rF32 switch
        {
            1 when _pMoeR1[qi] != null => (_pMoeR1[qi]!, 1),
            <= 2 when _pMoeR2[qi] != null => (_pMoeR2[qi]!, 2),
            _ => (_pMoe[qi], 4)
        };
        int groups = (m + effRF32 - 1) / effRF32;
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
        if (_enableVkMvAdapt)
        {
            if (_pQmmR2[qi] != null) _qmmR2Sets[set] = _vk.MakeSet(_pQmmR2[qi]!, w, x, y);
            if (_pQmmR1[qi] != null) _qmmR1Sets[set] = _vk.MakeSet(_pQmmR1[qi]!, w, x, y);
        }
        if (_pQmmWmma[qi] != null)
            _qmmWmmaSets[set] = _vk.MakeSet(_pQmmWmma[qi]!, w, x, y);
        if (xQ != null && xDS != null)
        {
            if (_pQmmWmmaQ8_128[qi] != null)
                _qmmWmmaQ8_128Sets[set] = _vk.MakeSet(_pQmmWmmaQ8_128[qi]!, w, xQ, xDS, y);
            if (_pQmmWmmaQ8_64[qi] != null)
                _qmmWmmaQ8_64Sets[set] = _vk.MakeSet(_pQmmWmmaQ8_64[qi]!, w, xQ, xDS, y);
            if (_pQmmDp4a_128[qi] != null)
                _qmmDp4a_128Sets[set] = _vk.MakeSet(_pQmmDp4a_128[qi]!, w, xQ, xDS, y);
            if (_pQmmDp4a_64x128[qi] != null)
                _qmmDp4a_64x128Sets[set] = _vk.MakeSet(_pQmmDp4a_64x128[qi]!, w, xQ, xDS, y);
            if (_pQmmDp4a_64[qi] != null)
                _qmmDp4a_64Sets[set] = _vk.MakeSet(_pQmmDp4a_64[qi]!, w, xQ, xDS, y);
            if (_pQmmB5Q8[qi] != null)
            {
                _qmmB5Q8Sets[set] = _vk.MakeSet(_pQmmB5Q8[qi]!, w, xQ, xDS, y);
                if (_enableVkMvAdapt)
                {
                    if (_pQmmB5Q8Y2[qi] != null) _qmmB5Q8Y2Sets[set] = _vk.MakeSet(_pQmmB5Q8Y2[qi]!, w, xQ, xDS, y);
                    if (_pQmmB5Q8Y1[qi] != null) _qmmB5Q8Y1Sets[set] = _vk.MakeSet(_pQmmB5Q8Y1[qi]!, w, xQ, xDS, y);
                }
            }
        }
        return set;
    }

    private protected void DispatchQmm(GgufType t, IntPtr set, int k, int n, int b)
    {
        int qi = QIdx(t);
        if (b >= 2 && b <= 5 && CanUseQ8B5(t, k) && _qmmB5Q8Sets.TryGetValue(set, out IntPtr b5Set))
        {
            int r = SelectAdaptiveRows(n, 4, _vkMvWgTarget, _enableVkMvAdapt);
            if (r == 1 && _pQmmB5Q8Y1[qi] != null && _qmmB5Q8Y1Sets.TryGetValue(set, out IntPtr b5Y1Set))
            {
                int g1 = n;
                _vk.Dispatch(_pQmmB5Q8Y1[qi]!, b5Y1Set, [(uint)k, (uint)n, (uint)b], (uint)Math.Min(g1, 32768), 1u, (uint)((g1 + 32767) / 32768));
                return;
            }
            if (r <= 2 && _pQmmB5Q8Y2[qi] != null && _qmmB5Q8Y2Sets.TryGetValue(set, out IntPtr b5Y2Set))
            {
                int g2 = (n + 1) / 2;
                _vk.Dispatch(_pQmmB5Q8Y2[qi]!, b5Y2Set, [(uint)k, (uint)n, (uint)b], (uint)Math.Min(g2, 32768), 1u, (uint)((g2 + 32767) / 32768));
                return;
            }
            int g = (n + 3) / 4;
            _vk.Dispatch(_pQmmB5Q8[qi]!, b5Set, [(uint)k, (uint)n, (uint)b], (uint)Math.Min(g, 32768), 1u, (uint)((g + 32767) / 32768));
            return;
        }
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
        if (b >= 16 && CanUseQ8Dp4a(t, k))
        {
            if (b >= 128 && _pQmmDp4a_128[qi] != null && _qmmDp4a_128Sets.TryGetValue(set, out IntPtr dp4aSet128))
            {
                _vk.Dispatch(_pQmmDp4a_128[qi]!, dp4aSet128, [(uint)k, (uint)n, (uint)b], (uint)((b + 127) / 128), (uint)((n + 63) / 64), 1u);
                return;
            }
            if (n >= _dp4a64x128MinN && _pQmmDp4a_64x128[qi] != null && _qmmDp4a_64x128Sets.TryGetValue(set, out IntPtr dp4aSet64x128))
            {
                _vk.Dispatch(_pQmmDp4a_64x128[qi]!, dp4aSet64x128, [(uint)k, (uint)n, (uint)b], (uint)((b + 63) / 64), (uint)((n + 127) / 128), 1u);
                return;
            }
            if (_pQmmDp4a_64[qi] != null && _qmmDp4a_64Sets.TryGetValue(set, out IntPtr dp4aSet64))
            {
                _vk.Dispatch(_pQmmDp4a_64[qi]!, dp4aSet64, [(uint)k, (uint)n, (uint)b], (uint)((b + 63) / 64), (uint)((n + 63) / 64), 1u);
                return;
            }
        }
        int kAlignMask = _pQmmWmmaIsI8[qi] ? 63 : 31;
        if (b >= 16 && (k & kAlignMask) == 0 && _pQmmWmma[qi] != null && _qmmWmmaSets.TryGetValue(set, out IntPtr wmmaSet))
        {
            _vk.Dispatch(_pQmmWmma[qi]!, wmmaSet, [(uint)k, (uint)n, (uint)b], (uint)((b + 63) / 64), (uint)((n + 63) / 64), 1u);
            return;
        }
        int rQmm = SelectAdaptiveRows(n, 4, _vkMvWgTarget, _enableVkMvAdapt);
        if (rQmm == 1 && _pQmmR1[qi] != null && _qmmR1Sets.TryGetValue(set, out IntPtr r1Set))
        {
            _vk.Dispatch(_pQmmR1[qi]!, r1Set, [(uint)k, (uint)n, (uint)b], (uint)Math.Min(n, 32768), (uint)((b + 7) / 8), (uint)((n + 32767) / 32768));
            return;
        }
        if (rQmm <= 2 && _pQmmR2[qi] != null && _qmmR2Sets.TryGetValue(set, out IntPtr r2Set))
        {
            int g2 = (n + 1) / 2;
            _vk.Dispatch(_pQmmR2[qi]!, r2Set, [(uint)k, (uint)n, (uint)b], (uint)Math.Min(g2, 32768), (uint)((b + 7) / 8), (uint)((g2 + 32767) / 32768));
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
        if (xQ != null && xDS != null && bufs.Length == 9)
        {
            if (_pQmmMoeWmmaQ8[qi] != null)
                _qmmMoeWmmaQ8Sets[set] = _vk.MakeSet(_pQmmMoeWmmaQ8[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
            if (_pQmmMoeDp4a[qi] != null)
                _qmmMoeDp4aSets[set] = _vk.MakeSet(_pQmmMoeDp4a[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
            if (_pQmmMoeDp4a16[qi] != null)
                _qmmMoeDp4a16Sets[set] = _vk.MakeSet(_pQmmMoeDp4a16[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
            if (_pQmmMoeSparseQ8[qi] != null)
                _qmmMoeSparseQ8Sets[set] = _vk.MakeSet(_pQmmMoeSparseQ8[qi]!, bufs[0], xQ, xDS, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8]);
        }
        return set;
    }

    private protected IntPtr MakeMoeGuSwigluSet(GgufType t, VulkanCompute.GBuf wGate, VulkanCompute.GBuf wUp,
        VulkanCompute.GBuf? xQ, VulkanCompute.GBuf? xDS, VulkanCompute.GBuf y,
        VulkanCompute.GBuf sp, VulkanCompute.GBuf st, VulkanCompute.GBuf ge, VulkanCompute.GBuf gs, VulkanCompute.GBuf gc, VulkanCompute.GBuf gm)
    {
        int qi = QIdx(t);
        if (xQ == null || xDS == null || _pQmmMoeDp4aGuSwiglu[qi] == null) return IntPtr.Zero;
        return _vk.MakeSet(_pQmmMoeDp4aGuSwiglu[qi]!, wGate, wUp, xQ, xDS, y, sp, st, ge, gs, gc, gm);
    }

    private protected IntPtr MakeMoeGuSwigluQ8Set(GgufType t, VulkanCompute.GBuf wGate, VulkanCompute.GBuf wUp,
        VulkanCompute.GBuf? xQ, VulkanCompute.GBuf? xDS, VulkanCompute.GBuf? outQ, VulkanCompute.GBuf? outDS,
        VulkanCompute.GBuf sp, VulkanCompute.GBuf st, VulkanCompute.GBuf ge, VulkanCompute.GBuf gs, VulkanCompute.GBuf gc, VulkanCompute.GBuf gm)
    {
        int qi = QIdx(t);
        if (xQ == null || xDS == null || outQ == null || outDS == null || _pQmmMoeDp4aGuSwigluQ8[qi] == null) return IntPtr.Zero;
        IntPtr set = _vk.MakeSet(_pQmmMoeDp4aGuSwigluQ8[qi]!, wGate, wUp, xQ, xDS, outQ, outDS, sp, st, ge, gs, gc, gm);
        if (_pQmmMoeDp4aGuSwigluQ8_32[qi] != null)
            _qmmMoeDp4aGuSwigluQ8_32Sets[set] = _vk.MakeSet(_pQmmMoeDp4aGuSwigluQ8_32[qi]!, wGate, wUp, xQ, xDS, outQ, outDS, sp, st, ge, gs, gc, gm);
        return set;
    }

    private protected void DispatchMoeGuSwigluQ8(GgufType t, IntPtr set, int k, int n, uint sliceBytes, uint inputMode, uint maxGroups, uint pairCount = 0)
    {
        int qi = QIdx(t);
        if (pairCount > 20u * Math.Max(1u, maxGroups) && _pQmmMoeDp4aGuSwigluQ8_32[qi] != null &&
            _qmmMoeDp4aGuSwigluQ8_32Sets.TryGetValue(set, out IntPtr set32))
        {
            _vk.Dispatch(_pQmmMoeDp4aGuSwigluQ8_32[qi]!, set32, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 63) / 64), maxGroups, 1u);
            return;
        }
        _vk.Dispatch(_pQmmMoeDp4aGuSwigluQ8[qi]!, set, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 63) / 64), maxGroups, 1u);
    }

    private protected IntPtr MakeMoeGuSwiglu32Set(GgufType t, VulkanCompute.GBuf wGate, VulkanCompute.GBuf wUp,
        VulkanCompute.GBuf? xQ, VulkanCompute.GBuf? xDS, VulkanCompute.GBuf y,
        VulkanCompute.GBuf sp, VulkanCompute.GBuf st, VulkanCompute.GBuf ge, VulkanCompute.GBuf gs, VulkanCompute.GBuf gc, VulkanCompute.GBuf gm)
    {
        int qi = QIdx(t);
        if (xQ == null || xDS == null || _pQmmMoeDp4aGuSwiglu32[qi] == null) return IntPtr.Zero;
        return _vk.MakeSet(_pQmmMoeDp4aGuSwiglu32[qi]!, wGate, wUp, xQ, xDS, y, sp, st, ge, gs, gc, gm);
    }

    private protected void DispatchMoeGuSwiglu32(GgufType t, IntPtr set, int k, int n, uint sliceBytes, uint inputMode, uint maxGroups)
    {
        int qi = QIdx(t);
        _vk.Dispatch(_pQmmMoeDp4aGuSwiglu32[qi]!, set, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 63) / 64), maxGroups, 1u);
    }

    private protected void DispatchMoeGuSwiglu(GgufType t, IntPtr set, int k, int n, uint sliceBytes, uint inputMode, uint maxGroups)
    {
        int qi = QIdx(t);
        _vk.Dispatch(_pQmmMoeDp4aGuSwiglu[qi]!, set, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 63) / 64), maxGroups, 1u);
    }

    private protected void DispatchMoeGrouped(GgufType t, IntPtr set, int k, int n, uint sliceBytes, uint inputMode, uint maxGroups, uint pairCount = 0, uint nExp = 0)
    {
        int qi = QIdx(t);
        if (pairCount >= 32u && CanUseMoeQ8Wmma(t, k) && _qmmMoeWmmaQ8Sets.TryGetValue(set, out IntPtr q8Set))
        {
            _vk.Dispatch(_pQmmMoeWmmaQ8[qi]!, q8Set, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 63) / 64), maxGroups, 1u);
            return;
        }
        if (pairCount >= 32u && (nExp == 0u || pairCount >= 2u * nExp) && CanUseMoeQ8Dp4a(t, k))
        {
            if (pairCount <= 20u * Math.Max(1u, maxGroups) && _pQmmMoeDp4a16[qi] != null && _qmmMoeDp4a16Sets.TryGetValue(set, out IntPtr dp4a16Set))
            {
                _vk.Dispatch(_pQmmMoeDp4a16[qi]!, dp4a16Set, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 127) / 128), maxGroups, 1u);
                return;
            }
            if (_qmmMoeDp4aSets.TryGetValue(set, out IntPtr dp4aSet))
            {
                _vk.Dispatch(_pQmmMoeDp4a[qi]!, dp4aSet, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 63) / 64), maxGroups, 1u);
                return;
            }
        }
        if (pairCount >= 8u && CanUseMoeQ8Sparse(t, k) && _qmmMoeSparseQ8Sets.TryGetValue(set, out IntPtr spSet))
        {
            _vk.Dispatch(_pQmmMoeSparseQ8[qi]!, spSet, [(uint)k, (uint)n, sliceBytes, inputMode], (uint)((n + 3) / 4), maxGroups, 1u);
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

    protected virtual void OnAfterSingleTokenLayers(int pos) { }
    protected virtual void OnResetKvCache() { }
    protected virtual void OnDispose() { }

    private protected void EnqueueDeviceGreedyArgMax()
    {
        _deviceSampler ??= new VulkanDeviceSampler(_vk);
        _deviceSampler.EnqueueGreedyArgMax(_dLogits, _vocab);
    }

    private protected int ReadDeviceGreedyArgMaxResult() => _deviceSampler!.ReadGreedyArgMaxResult();

    public void ResetKvCache()
    {
        if (_recurrentStates.Count > 0)
        {
            _vk.Begin();
            foreach (var buf in _recurrentStates) buf.Zero();
            _vk.SubmitAndWait();
        }
        OnResetKvCache();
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

        if (_vkProfile && !_vkProfileDone && pos >= 1)
        {
            RunProfiledSingleToken(token, pos, computeLogits, sampleOps: null);
            return;
        }

        _vk.Begin();
        Run(_embedOps, token, pos);
        Run(_layerOps, token, pos);
        OnAfterSingleTokenLayers(pos);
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

    public int ForwardAndSampleDevice(int token, int pos, SamplingOptions options, ReadOnlySpan<int> recentTokens, Sampler fallbackSampler)
    {
        if ((uint)pos >= (uint)_maxSeqLen) throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position exceeds MaxSeqLen ({_maxSeqLen}).");
        if ((uint)token >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(token), token, "Token id outside vocabulary.");
        _deviceSampler ??= new VulkanDeviceSampler(_vk);
        _deviceSampler.PrepareSampleHostBuffers(_vocab, options, recentTokens, out bool isGreedy);

        if (_vkProfile && !_vkProfileDone && pos >= 1)
        {
            RunProfiledSingleToken(token, pos, computeLogits: true, () => _deviceSampler.EnqueueSampleDispatches(_dLogits, _vocab, options, isGreedy));
            return _deviceSampler.ReadSampleResult(_dLogits, _vocab, options, fallbackSampler, isGreedy);
        }

        _vk.Begin();
        Run(_embedOps, token, pos);
        Run(_layerOps, token, pos);
        OnAfterSingleTokenLayers(pos);
        Run(_finalOps, token, pos);
        _deviceSampler.EnqueueSampleDispatches(_dLogits, _vocab, options, isGreedy);
        _vk.SubmitAndWait();
        return _deviceSampler.ReadSampleResult(_dLogits, _vocab, options, fallbackSampler, isGreedy);
    }

    private void RunProfiledSingleToken(int token, int pos, bool computeLogits, Action? sampleOps)
    {
        _vkProfileDone = true;
        var stats = new Dictionary<string, (int Calls, double Ms)>(StringComparer.Ordinal);
        void RunTimed(List<Op> ops)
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
                _vk.Begin();
                _vk.Dispatch(op.K, op.Set, op.Push, op.Gx, op.Gy);
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                _vk.SubmitAndWait();
                double ms = (System.Diagnostics.Stopwatch.GetTimestamp() - t0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                string key = op.Name ?? (op.Push.Length >= 2 ? $"{op.K.Name} K{op.Push[0]} N{op.Push[1]}" : op.K.Name);
                stats.TryGetValue(key, out var cur);
                stats[key] = (cur.Calls + 1, cur.Ms + ms);
            }
        }
        RunTimed(_embedOps);
        RunTimed(_layerOps);
        _vk.Begin();
        OnAfterSingleTokenLayers(pos);
        _vk.SubmitAndWait();
        if (computeLogits) RunTimed(_finalOps);
        if (sampleOps != null)
        {
            _vk.Begin();
            sampleOps();
            _vk.SubmitAndWait();
        }
        double tot = 0;
        var rows = new List<(string Name, int Calls, double Ms)>(stats.Count);
        foreach (var kv in stats) { tot += kv.Value.Ms; rows.Add((kv.Key, kv.Value.Calls, kv.Value.Ms)); }
        rows.Sort((a, b) => b.Ms.CompareTo(a.Ms));
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"[Vulkan GPU] ProfileReport (pos={pos}, dispatches={_embedOps.Count + _layerOps.Count + _finalOps.Count}, total={tot:F2}ms):");
        for (int i = 0; i < Math.Min(15, rows.Count); i++)
            sb.AppendLine($"  {rows[i].Name,-34} calls={rows[i].Calls,4} avg={rows[i].Ms / rows[i].Calls * 1000.0,6:F1}us total={rows[i].Ms,6:F2}ms ({rows[i].Ms * 100.0 / Math.Max(0.001, tot),4:F1}%)");
        Glacier.Inference.Diagnostics.GlacierDiagnostics.LogInformation(sb.ToString());
    }

    public void CopyDeviceLogitsToHost(Span<float> destination)
    {
        if (destination.Length < _vocab)
            throw new ArgumentException($"Destination length {destination.Length} < VocabSize ({_vocab}).", nameof(destination));
        fixed (float* p = destination) _vk.DownloadDeviceBuffer(_dLogits, p, (long)_vocab * sizeof(float));
    }

    private protected void Run(List<Op> ops, int token, int pos)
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

    public void Dispose() { OnDispose(); _deviceSampler?.Dispose(); _vk.Dispose(); _ctx.Dispose(); }
}
