namespace Glacier.Inference.Tests;

using System;
using System.IO;
using System.Linq;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Quant;
using Xunit;

/// <summary>Skips Vulkan tests when no hardware Vulkan device is available (software rasterisers such as llvmpipe are ignored).</summary>
public sealed class VulkanFactAttribute : FactAttribute
{
    public static int DeviceOrdinal => Qwen35VulkanModel.FindVulkanDevice("");

    public VulkanFactAttribute()
    {
        if (!VulkanContext.IsSupported) Skip = "Vulkan loader is not available in this environment.";
        else if (DeviceOrdinal < 0) Skip = "No hardware Vulkan device found (software rasterisers are ignored).";
    }
}

/// <summary>
/// Validates each building block of the Vulkan Qwen 3.5/3.6 runner against the managed / CPU reference implementations,
/// using the real embedded SPIR-V kernels at small sizes: quantised mat-vecs, the Gated DeltaNet token step,
/// full attention (QK-norm, partial RoPE, KV cache, Q gate) and the MoE FFN chain.
/// </summary>
[Collection("SequentialGpu")]
public unsafe class VulkanKernelTests
{
    // ---------- helpers ----------
    private static float Gauss(Random rng)
    {
        double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
        return (float)(Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
    }

    private static float[] Rand(Random rng, int n, float scale = 1f, float offset = 0f)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = offset + scale * Gauss(rng);
        return a;
    }

    /// <summary>Random quantised blocks with valid (small) fp16 scales written at <paramref name="halfOffsets"/> of every block.</summary>
    private static byte[] RandQuant(Random rng, long blocks, int blockBytes, int[] halfOffsets, float lo, float hi)
    {
        var w = new byte[blocks * blockBytes];
        rng.NextBytes(w);
        for (long b = 0; b < blocks; b++)
            foreach (int ho in halfOffsets)
                BitConverter.TryWriteBytes(w.AsSpan((int)(b * blockBytes + ho), 2), (Half)(lo + (float)rng.NextDouble() * (hi - lo)));
        return w;
    }

    private static VulkanCompute.GBuf Up(VulkanCompute vk, byte[] data)
    {
        var g = vk.Alloc(data.Length);
        fixed (byte* p = data) g.UploadFrom(p, data.Length);
        return g;
    }

    private static VulkanCompute.GBuf Up(VulkanCompute vk, float[] data)
    {
        var g = vk.Alloc(data.Length * 4L);
        g.Upload(data);
        return g;
    }

    private static float[] Down(VulkanCompute.GBuf g, int count)
    {
        var r = new float[count];
        fixed (float* p = r) g.DownloadTo(p, count * 4L);
        return r;
    }

    private static void AssertClose(float[] expected, float[] actual, double absTol, double relTol, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        int bad = 0; double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double e = Math.Abs(actual[i] - expected[i]);
            worst = Math.Max(worst, e);
            if (!(e <= absTol + relTol * Math.Abs(expected[i]))) bad++;   // also catches NaN
        }
        Assert.True(bad == 0, $"{what}: {bad}/{expected.Length} values outside tolerance (max abs error {worst:E2}).");
    }

    private static void CpuMatVecFp32(GgufType type, byte* weightData, float* x, float* y, int nCols, int nRows)
    {
        long rowBytes = GgufTypes.GetRowBytes(type, nCols);
        for (int r = 0; r < nRows; r++)
        {
            byte* row = weightData + r * rowBytes;
            y[r] = type switch
            {
                GgufType.Q4_K => QuantKernels.VecDotQ4_K((BlockQ4_K*)row, x, nCols),
                GgufType.Q5_K => QuantKernels.VecDotQ5_K((BlockQ5_K*)row, x, nCols),
                GgufType.Q6_K => QuantKernels.VecDotQ6_K((BlockQ6_K*)row, x, nCols),
                GgufType.Q8_0 => QuantKernels.VecDotQ8_0((BlockQ8_0*)row, x, nCols),
                _ => throw new NotSupportedException($"CpuMatVecFp32 unsupported type {type}"),
            };
        }
    }

    private static void AssertQ8Parity(float[] expected, float[] actual, double maxRelL2, float maxAbsErr, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double errSq = 0, refSq = 0;
        float worst = 0, maxRef = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"{what}: non-finite value at {i}: {actual[i]}");
            double d = actual[i] - expected[i];
            errSq += d * d;
            refSq += (double)expected[i] * expected[i];
            worst = Math.Max(worst, (float)Math.Abs(d));
            maxRef = Math.Max(maxRef, Math.Abs(expected[i]));
        }
        double relL2 = Math.Sqrt(errSq) / Math.Max(1e-6, Math.Sqrt(refSq));
        float effMaxAbs = Math.Max(maxAbsErr, 0.025f * maxRef);
        Assert.True(relL2 <= maxRelL2 && worst <= effMaxAbs,
            $"{what}: relL2={relL2:E3} (limit {maxRelL2:E2}), maxAbs={worst:E3} (limit {effMaxAbs:E2}, maxRef={maxRef:E2})");
    }

    // ---------- device selection ----------
    [Fact]
    public void FindVulkanDevice_NeverSelectsSoftwareRasteriser()
    {
        int idx = Qwen35VulkanModel.FindVulkanDevice("");
        if (!VulkanContext.IsSupported) { Assert.Equal(-1, idx); return; }
        if (idx < 0) return;
        var dev = VulkanContext.EnumerateDevices().First(d => d.Index == idx);
        Assert.DoesNotContain("llvmpipe", dev.Name, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void VulkanQwen4Exp_TypeAndShaderCoverage_IncludesGgmlQ2_0Q5_0AndQwen4ExpShaders()
    {
        Assert.True(Qwen35VulkanModel.IsKernelType(GgufType.GgmlQ2_0));
        Assert.True(Qwen35VulkanModel.IsKernelType(GgufType.Q5_0));
        Assert.True(Qwen35VulkanModel.IsEmbedKernelType(GgufType.GgmlQ2_0));
        Assert.True(Qwen35VulkanModel.IsEmbedKernelType(GgufType.Q5_0));
        Assert.Equal(12, Qwen35VulkanModel.QIdx(GgufType.GgmlQ2_0));
        Assert.Equal(13, Qwen35VulkanModel.QIdx(GgufType.Q5_0));

        string[] requiredShaders =
        {
            "qmatvec_q12", "qmatvec_q13",
            "qmatvec_moe_q12", "qmatvec_moe_q13",
            "qmatmat_q12", "qmatmat_q13",
            "embed_q12", "embed_q13",
            "embed_batch_q12", "embed_batch_q13",
            "elementwise_sigmul",
            "hc_broadcast", "hc_stream_rmsnorm", "hc_scale_silu", "hc_gate_mean", "hc_write",
            "qsa_sparse_decode",
            "moe_topk",
            "moe_topk_batch",
            "moe_group_tokens",
            "moe_combine_batch",
            "qmatmat_moe_grouped_q12",
            "qmatmat_moe_grouped_q13",
            "qmatvec_moe_gate_up_swiglu_q12",
            "qmatvec_moe_gate_up_swiglu_q13",
            "trellis_gemm",
            "trellis_gemm_dp4a",
            "trellis_gemm_cm",
            "trellis_gemv_post128",
            "trellis_gemv_post128_dp4a",
            "ple_gate_norm",
            "ple_conv_update",
            "attn_prep_f16",
            "attn_decode_f16",
            "qsa_sparse_decode_f16"
        };

        foreach (string shader in requiredShaders)
        {
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader(shader), $"Missing embedded Vulkan SPIR-V shader '{shader}'.");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void TrellisGemm_MatchesTrellisGemv_AcrossBatchSizesAndBitWidths()
    {
        const int K = 256, N = 80;
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(77);

        string gemvName = ctx.SupportsIntegerDotProduct && Qwen35VulkanModel.HasEmbeddedShader("trellis_gemv_dp4a")
            ? "trellis_gemv_dp4a" : "trellis_gemv";
        string gemmName = ctx.SupportsIntegerDotProduct && Qwen35VulkanModel.HasEmbeddedShader("trellis_gemm_dp4a")
            ? "trellis_gemm_dp4a" : "trellis_gemm";

        var kGemv = vk.LoadEmbedded(gemvName, 3, 12, 1u << 2);
        var kGemm = vk.LoadEmbedded(gemmName, 3, 16, 1u << 2);

        foreach (int bits in new[] { 2, 3, 4 })
        {
            long codeBytes = (long)K * N * bits / 8;
            byte[] codeBytesArr = new byte[codeBytes];
            rng.NextBytes(codeBytesArr);
            var gCode = Up(vk, codeBytesArr);

            foreach (int B in new[] { 1, 5, 11 })
            {
                float[] xBatch = Rand(rng, B * K, 0.25f);
                float[] yExpected = new float[B * N];

                var gXSingle = vk.Alloc(K * 4L);
                var gYSingle = vk.Alloc(N * 4L);
                var sGemv = vk.MakeSet(kGemv, gCode, gXSingle, gYSingle);
                for (int b = 0; b < B; b++)
                {
                    gXSingle.Upload(xBatch.AsSpan(b * K, K).ToArray());
                    vk.Begin();
                    vk.Dispatch(kGemv, sGemv, new uint[] { K, N, (uint)bits }, (N + 63u) / 64u);
                    vk.SubmitAndWait();
                    Down(gYSingle, N).CopyTo(yExpected, b * N);
                }

                var gXBatch = Up(vk, xBatch);
                var gYBatch = vk.Alloc((long)B * N * 4L);
                var sGemm = vk.MakeSet(kGemm, gCode, gXBatch, gYBatch);
                vk.Begin();
                vk.Dispatch(kGemm, sGemm, new uint[] { K, N, (uint)bits, (uint)B }, (N + 63u) / 64u, (uint)((B + 7) / 8));
                vk.SubmitAndWait();

                AssertClose(yExpected, Down(gYBatch, B * N), 1e-4, 1e-4, $"trellis_gemm bits={bits} B={B}");
            }
        }
    }

    // ---------- quantised mat-vec ----------
    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void QuantizedMatVec_MatchesCpuReference_ForAllSupportedTypes()
    {
        const int K = 1024, N = 300;     // N deliberately not a multiple of the workgroup size
        var cases = new (string Kernel, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatvec_q0", GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatvec_q1", GgufType.Q5_K, 256, 176, new[] { 0, 2 }),
            ("qmatvec_q2", GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatvec_q3", GgufType.Q8_0, 32, 34, new[] { 0 }),
        };
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(11);
        float[] x = Rand(rng, K);

        foreach (var c in cases)
        {
            byte[] w = RandQuant(rng, (long)N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            var yCpu = new float[N];
            fixed (byte* pw = w) fixed (float* px = x) fixed (float* py = yCpu)
                CpuMatVecFp32(c.Type, pw, px, py, K, N);

            var kern = vk.LoadEmbedded(c.Kernel, 3, 8);
            var gW = Up(vk, w); var gX = Up(vk, x); var gY = vk.Alloc(N * 4L);
            var set = vk.MakeSet(kern, gW, gX, gY);
            vk.Begin();
            vk.Dispatch(kern, set, new uint[] { K, N }, (N + 3u) / 4u);
            vk.SubmitAndWait();
            AssertClose(yCpu, Down(gY, N), 1e-3, 1e-3, $"mat-vec {c.Type}");
        }
    }

    // ---------- Mixture-of-Experts FFN ----------
    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void MoeFfn_RouterExpertsAndSharedExpert_MatchCpuReference()
    {
        const int DIM = 512, E = 16, TOPK = 4, F = 256;
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(21);

        long gateSlice = (long)F * (DIM / 256) * 144;   // Q4_K  rows=F   K=DIM
        long downSlice = (long)DIM * (F / 256) * 176;   // Q5_K  rows=DIM K=F
        byte[] gateW = RandQuant(rng, (long)E * F * (DIM / 256), 144, new[] { 0, 2 }, 0.0002f, 0.0006f);
        byte[] upW = RandQuant(rng, (long)E * F * (DIM / 256), 144, new[] { 0, 2 }, 0.0002f, 0.0006f);
        byte[] downW = RandQuant(rng, (long)E * DIM * (F / 256), 176, new[] { 0, 2 }, 0.0002f, 0.0006f);
        byte[] sgW = RandQuant(rng, (long)F * (DIM / 32), 34, new[] { 0 }, 0.0005f, 0.002f);
        byte[] suW = RandQuant(rng, (long)F * (DIM / 32), 34, new[] { 0 }, 0.0005f, 0.002f);
        byte[] sdW = RandQuant(rng, (long)DIM * (F / 32), 34, new[] { 0 }, 0.0005f, 0.002f);
        float[] routerW = Rand(rng, E * DIM, 0.1f), shexpGate = Rand(rng, DIM, 0.05f);
        float[] normX = Rand(rng, DIM), xRes = Rand(rng, DIM);

        // CPU reference (mirrors CpuModelBase.ForwardFfn, MoE branch with shared expert + sigmoid gate)
        var expect = (float[])xRes.Clone();
        int* idx = stackalloc int[TOPK]; float* wts = stackalloc float[TOPK];
        var gate = new float[F]; var up = new float[F]; var act = new float[F]; var down = new float[DIM]; var ffnOut = new float[DIM];
        fixed (float* pn = normX) fixed (float* pr = routerW) fixed (byte* pg = gateW) fixed (byte* pu = upW) fixed (byte* pd = downW)
        fixed (float* pgate = gate) fixed (float* pup = up) fixed (float* pact = act) fixed (float* pdown = down)
        {
            QuantKernels.RouterTopK(pn, pr, null, DIM, E, TOPK, idx, wts, true);
            for (int k = 0; k < TOPK; k++)
            {
                int e = idx[k];
                CpuMatVecFp32(GgufType.Q4_K, pg + e * gateSlice, pn, pgate, DIM, F);
                CpuMatVecFp32(GgufType.Q4_K, pu + e * gateSlice, pn, pup, DIM, F);
                QuantKernels.SwiGLU(pgate, pup, pact, F);
                CpuMatVecFp32(GgufType.Q5_K, pd + e * downSlice, pact, pdown, F, DIM);
                for (int d = 0; d < DIM; d++) ffnOut[d] += wts[k] * down[d];
            }
        }
        var sg = new float[F]; var su = new float[F]; var sact = new float[F]; var sd = new float[DIM];
        fixed (byte* a = sgW) fixed (byte* b = suW) fixed (byte* c = sdW) fixed (float* pn = normX)
        fixed (float* psg = sg) fixed (float* psu = su) fixed (float* psa = sact) fixed (float* psd = sd)
        {
            CpuMatVecFp32(GgufType.Q8_0, a, pn, psg, DIM, F);
            CpuMatVecFp32(GgufType.Q8_0, b, pn, psu, DIM, F);
            QuantKernels.SwiGLU(psg, psu, psa, F);
            CpuMatVecFp32(GgufType.Q8_0, c, psa, psd, F, DIM);
        }
        float dot = 0; for (int i = 0; i < DIM; i++) dot += normX[i] * shexpGate[i];
        float sgate = 1f / (1f + MathF.Exp(-dot));
        for (int d = 0; d < DIM; d++) expect[d] += ffnOut[d] + sd[d] * sgate;
        int[] expectIdx = new int[TOPK]; for (int k = 0; k < TOPK; k++) expectIdx[k] = idx[k];

        // GPU
        var kRouter = vk.LoadEmbedded("f32_matvec", 3, 8);
        var kTopk = vk.LoadEmbedded("moe_topk", 3, 12);
        var kMoe4 = vk.LoadEmbedded("qmatvec_moe_q0", 4, 16);
        var kMoe5 = vk.LoadEmbedded("qmatvec_moe_q1", 4, 16);
        var kQ8 = vk.LoadEmbedded("qmatvec_q3", 3, 8);
        var kSwi = vk.LoadEmbedded("elementwise_swiglu", 3, 4);
        var kComb = vk.LoadEmbedded("moe_combine", 6, 12);

        var gNorm = Up(vk, normX); var gX = Up(vk, xRes); var gRouter = Up(vk, routerW); var gShGate = Up(vk, shexpGate);
        var gGateW = Up(vk, gateW); var gUpW = Up(vk, upW); var gDownW = Up(vk, downW);
        var gSgW = Up(vk, sgW); var gSuW = Up(vk, suW); var gSdW = Up(vk, sdW);
        var gLogits = vk.Alloc(E * 4L); var gIdx = vk.Alloc(TOPK * 4L); var gTw = vk.Alloc(TOPK * 4L);
        var gGateOut = vk.Alloc(TOPK * F * 4L); var gUpOut = vk.Alloc(TOPK * F * 4L); var gAct = vk.Alloc(TOPK * F * 4L);
        var gDownOut = vk.Alloc(TOPK * DIM * 4L);
        var gSg = vk.Alloc(F * 4L); var gSu = vk.Alloc(F * 4L); var gSAct = vk.Alloc(F * 4L); var gSd = vk.Alloc(DIM * 4L);

        vk.Begin();
        vk.Dispatch(kRouter, vk.MakeSet(kRouter, gRouter, gNorm, gLogits), new uint[] { DIM, E }, (uint)((E + 3) / 4));
        vk.Dispatch(kTopk, vk.MakeSet(kTopk, gLogits, gIdx, gTw), new uint[] { E, TOPK, 1 }, 1);
        vk.Dispatch(kMoe4, vk.MakeSet(kMoe4, gGateW, gNorm, gGateOut, gIdx), new uint[] { DIM, F, (uint)gateSlice, 0 }, (uint)((F + 3) / 4), TOPK);
        vk.Dispatch(kMoe4, vk.MakeSet(kMoe4, gUpW, gNorm, gUpOut, gIdx), new uint[] { DIM, F, (uint)gateSlice, 0 }, (uint)((F + 3) / 4), TOPK);
        vk.Dispatch(kSwi, vk.MakeSet(kSwi, gGateOut, gUpOut, gAct), new uint[] { TOPK * F }, (TOPK * F + 255) / 256);
        vk.Dispatch(kMoe5, vk.MakeSet(kMoe5, gDownW, gAct, gDownOut, gIdx), new uint[] { F, DIM, (uint)downSlice, F }, (uint)((DIM + 3) / 4), TOPK);
        vk.Dispatch(kQ8, vk.MakeSet(kQ8, gSgW, gNorm, gSg), new uint[] { DIM, F }, (uint)((F + 3) / 4));
        vk.Dispatch(kQ8, vk.MakeSet(kQ8, gSuW, gNorm, gSu), new uint[] { DIM, F }, (uint)((F + 3) / 4));
        vk.Dispatch(kSwi, vk.MakeSet(kSwi, gSg, gSu, gSAct), new uint[] { F }, (F + 255) / 256);
        vk.Dispatch(kQ8, vk.MakeSet(kQ8, gSdW, gSAct, gSd), new uint[] { F, DIM }, (uint)((DIM + 3) / 4));
        vk.Dispatch(kComb, vk.MakeSet(kComb, gX, gNorm, gShGate, gDownOut, gTw, gSd), new uint[] { DIM, TOPK, 1 }, 1);
        vk.SubmitAndWait();

        var gpuIdxRaw = new int[TOPK];
        fixed (int* p = gpuIdxRaw) gIdx.DownloadTo(p, TOPK * 4L);
        Assert.Equal(expectIdx, gpuIdxRaw);
        AssertClose(expect, Down(gX, DIM), 2e-2, 2e-3, "MoE FFN output");
    }

    // ---------- Gated DeltaNet ----------
    private const int GdnD = 128, GdnConvKernel = 4;

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void GatedDeltaNet_TokenStep_MatchesReference_AndUsesTiledHeadMapping()
    {
        // nV / nK = 2 so grouped (h / 2) and tiled (h % nK) V-head -> Q/K-head mappings differ; llama.cpp tiles.
        const int NK = 2, NV = 4, CH = (NK * 2 + NV) * GdnD, INNER = NV * GdnD, TOKENS = 5;
        const float eps = 1e-6f;
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(31);

        float[] convW = Rand(rng, CH * GdnConvKernel, 0.4f), dtBias = Rand(rng, NV, 0.3f, 0.5f), normW = Rand(rng, GdnD, 0.1f, 1f);
        float[] aW = new float[NV]; for (int h = 0; h < NV; h++) aW[h] = -(0.02f + (float)rng.NextDouble() * 1.5f);

        var kConv = vk.LoadEmbedded("gdn_conv", 4, 4); var kL2 = vk.LoadEmbedded("gdn_l2", 1, 4);
        var kRec = vk.LoadEmbedded("gdn_rec", 7, 8); var kNorm = vk.LoadEmbedded("rmsnorm", 3, 12);
        var kSwi = vk.LoadEmbedded("elementwise_swiglu", 3, 4);

        var gQkv = vk.Alloc(CH * 4L); var gZ = vk.Alloc(INNER * 4L); var gA = vk.Alloc(NV * 4L); var gB = vk.Alloc(NV * 4L);
        var gConvW = Up(vk, convW); var gConvS = vk.Alloc(CH * 3L * 4); gConvS.Zero(); var gConvOut = vk.Alloc(CH * 4L);
        var gDt = Up(vk, dtBias); var gAW = Up(vk, aW); var gState = vk.Alloc((long)NV * GdnD * GdnD * 4); gState.Zero();
        var gY = vk.Alloc(INNER * 4L); var gNormW = Up(vk, normW); var gOut = vk.Alloc(INNER * 4L);
        var sConv = vk.MakeSet(kConv, gQkv, gConvW, gConvS, gConvOut);
        var sL2 = vk.MakeSet(kL2, gConvOut);
        var sRec = vk.MakeSet(kRec, gConvOut, gA, gB, gDt, gAW, gState, gY);
        var sNorm = vk.MakeSet(kNorm, gY, gNormW, gY);
        var sSwi = vk.MakeSet(kSwi, gZ, gY, gOut);

        var refConv = new float[CH * 3];
        var refS = new float[NV][]; for (int h = 0; h < NV; h++) refS[h] = new float[GdnD * GdnD];

        for (int t = 0; t < TOKENS; t++)
        {
            float[] qkv = Rand(rng, CH), z = Rand(rng, INNER), alpha = Rand(rng, NV), beta = Rand(rng, NV);
            float[] expect = GdnReference(NK, NV, qkv, z, alpha, beta, convW, dtBias, aW, normW, eps, refConv, refS);

            gQkv.Upload(qkv); gZ.Upload(z); gA.Upload(alpha); gB.Upload(beta);
            vk.Begin();
            vk.Dispatch(kConv, sConv, new uint[] { CH }, (CH + 255) / 256);
            vk.Dispatch(kL2, sL2, new uint[] { NK }, NK);
            vk.Dispatch(kRec, sRec, new uint[] { NK, NV }, NV);
            vk.Dispatch(kNorm, sNorm, new uint[] { GdnD, NV, VulkanCompute.F(eps) }, NV);
            vk.Dispatch(kSwi, sSwi, new uint[] { INNER }, (INNER + 255) / 256);
            vk.SubmitAndWait();
            AssertClose(expect, Down(gOut, INNER), 1e-3, 1e-3, $"GDN token {t}");
        }
    }

    // Managed mirror of Qwen3HybridModel.ForwardGdnLayerWithNorm (conv+SiLU, L2 norm, delta-rule update, head RMSNorm, SiLU(z) gate).
    private static float[] GdnReference(int nK, int nV, float[] qkv, float[] z, float[] alpha, float[] betaIn, float[] convW, float[] dtBias,
                                        float[] aW, float[] normW, float eps, float[] convState, float[][] S)
    {
        int ch = (nK * 2 + nV) * GdnD, inner = nV * GdnD, qLen = nK * GdnD;
        var conv = new float[ch];
        for (int c = 0; c < ch; c++)
        {
            float acc = convState[c * 3] * convW[c * 4] + convState[c * 3 + 1] * convW[c * 4 + 1] +
                        convState[c * 3 + 2] * convW[c * 4 + 2] + qkv[c] * convW[c * 4 + 3];
            convState[c * 3] = convState[c * 3 + 1]; convState[c * 3 + 1] = convState[c * 3 + 2]; convState[c * 3 + 2] = qkv[c];
            conv[c] = acc / (1f + MathF.Exp(-acc));
        }
        float qkScale = 1f / MathF.Sqrt(GdnD);
        for (int g = 0; g < nK; g++)
        {
            float sq = 0, sk = 0;
            for (int d = 0; d < GdnD; d++) { sq += conv[g * GdnD + d] * conv[g * GdnD + d]; sk += conv[qLen + g * GdnD + d] * conv[qLen + g * GdnD + d]; }
            float iq = sq > 1e-12f ? (1f / MathF.Sqrt(sq + 1e-6f)) * qkScale : 0f;
            float ik = sk > 1e-12f ? 1f / MathF.Sqrt(sk + 1e-6f) : 0f;
            for (int d = 0; d < GdnD; d++) { conv[g * GdnD + d] *= iq; conv[qLen + g * GdnD + d] *= ik; }
        }
        var y = new float[inner]; var delta = new float[GdnD];
        for (int h = 0; h < nV; h++)
        {
            int g = h % nK;                                  // tiled mapping (llama.cpp: iq1 = iv1 % nK)
            int qo = g * GdnD, ko = qLen + g * GdnD, vo = 2 * qLen + h * GdnD;
            float a = alpha[h] + dtBias[h];
            float dt = a > 20f ? a : MathF.Log(1f + MathF.Exp(a));
            float decay = MathF.Exp(aW[h] * dt);
            float beta = 1f / (1f + MathF.Exp(-betaIn[h]));
            var s = S[h];
            for (int i = 0; i < GdnD; i++)
            {
                float kv = 0;
                for (int j = 0; j < GdnD; j++) { float dc = s[i * GdnD + j] * decay; s[i * GdnD + j] = dc; kv += dc * conv[ko + j]; }
                delta[i] = (conv[vo + i] - kv) * beta;
            }
            for (int i = 0; i < GdnD; i++)
            {
                float dot = 0;
                for (int j = 0; j < GdnD; j++) { float u = s[i * GdnD + j] + delta[i] * conv[ko + j]; s[i * GdnD + j] = u; dot += u * conv[qo + j]; }
                y[h * GdnD + i] = dot;
            }
            float ss = 0; for (int i = 0; i < GdnD; i++) ss += y[h * GdnD + i] * y[h * GdnD + i];
            float r = 1f / MathF.Sqrt(ss / GdnD + eps);
            for (int i = 0; i < GdnD; i++) y[h * GdnD + i] = y[h * GdnD + i] * r * normW[i];
        }
        var o = new float[inner];
        for (int i = 0; i < inner; i++) o[i] = y[i] * (z[i] / (1f + MathF.Exp(-z[i])));
        return o;
    }

    // ---------- Full attention ----------
    private const int AttD = 256, AttRope = 64;

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void FullAttention_QkNormRopeKvCacheAndGate_MatchReference()
    {
        const int NQ = 4, NKV = 2, MAXSEQ = 16, TOKENS = 6;
        const float eps = 1e-6f, freqBase = 10000000f;
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(41);

        float[] qNorm = Rand(rng, AttD, 0.1f, 1f), kNorm = Rand(rng, AttD, 0.1f, 1f);
        var kPrep = vk.LoadEmbedded("attn_prep", 9, 28); var kDec = vk.LoadEmbedded("attn_decode", 6, 20);
        var gQF = vk.Alloc(NQ * 512L * 4); var gKR = vk.Alloc(NKV * AttD * 4L); var gVR = vk.Alloc(NKV * AttD * 4L);
        var gQN = Up(vk, qNorm); var gKN = Up(vk, kNorm);
        var gQ = vk.Alloc(NQ * AttD * 4L); var gGate = vk.Alloc(NQ * AttD * 4L);
        var gKC = vk.Alloc((long)NKV * MAXSEQ * AttD * 4); var gVC = vk.Alloc((long)NKV * MAXSEQ * AttD * 4); gKC.Zero(); gVC.Zero();
        var gSc = vk.Alloc((long)NQ * MAXSEQ * 4); var gOut = vk.Alloc(NQ * AttD * 4L);
        var sPrep = vk.MakeSet(kPrep, gQF, gKR, gVR, gQN, gKN, gQ, gGate, gKC, gVC);
        var sDec = vk.MakeSet(kDec, gQ, gGate, gKC, gVC, gSc, gOut);

        var refK = new float[NKV][]; var refV = new float[NKV][];
        for (int i = 0; i < NKV; i++) { refK[i] = new float[MAXSEQ * AttD]; refV[i] = new float[MAXSEQ * AttD]; }

        for (int pos = 0; pos < TOKENS; pos++)
        {
            float[] qf = Rand(rng, NQ * 512), kr = Rand(rng, NKV * AttD), vr = Rand(rng, NKV * AttD);
            float[] expect = AttentionReference(NQ, NKV, qf, kr, vr, qNorm, kNorm, pos, eps, freqBase, refK, refV);
            gQF.Upload(qf); gKR.Upload(kr); gVR.Upload(vr);
            vk.Begin();
            vk.Dispatch(kPrep, sPrep, new uint[] { (uint)pos, NQ, NKV, MAXSEQ, AttRope, VulkanCompute.F(eps), VulkanCompute.F(freqBase) }, NQ + 2 * NKV);
            vk.Dispatch(kDec, sDec, new uint[] { (uint)(pos + 1), NQ, NKV, MAXSEQ, VulkanCompute.F(1f / MathF.Sqrt(AttD)) }, NQ);
            vk.SubmitAndWait();
            AssertClose(expect, Down(gOut, NQ * AttD), 2e-3, 2e-3, $"attention pos {pos}");
        }
    }

    private static void RmsInPlace(float[] x, int off, float[] w, float eps)
    {
        float ss = 0; for (int i = 0; i < AttD; i++) ss += x[off + i] * x[off + i];
        float r = 1f / MathF.Sqrt(ss / AttD + eps);
        for (int i = 0; i < AttD; i++) x[off + i] = x[off + i] * r * w[i];
    }

    private static void RopeNeox(float[] x, int off, int pos, float freqBase)
    {
        int half = AttRope / 2;
        for (int i = 0; i < half; i++)
        {
            float freq = 1f / MathF.Pow(freqBase, (float)(2 * i) / AttRope);
            float theta = pos * freq, c = MathF.Cos(theta), s = MathF.Sin(theta);
            float a = x[off + i], b = x[off + i + half];
            x[off + i] = a * c - b * s; x[off + i + half] = a * s + b * c;
        }
    }

    // Managed mirror of Qwen3HybridModel.ForwardStandardAttentionLayer after the Q/K/V projections.
    private static float[] AttentionReference(int nQ, int nKv, float[] qFull, float[] kRaw, float[] vRaw, float[] qNorm, float[] kNorm,
                                              int pos, float eps, float freqBase, float[][] kc, float[][] vc)
    {
        var q = new float[nQ * AttD]; var gate = new float[nQ * AttD];
        for (int h = 0; h < nQ; h++)
        {
            Array.Copy(qFull, h * 512, q, h * AttD, AttD);
            Array.Copy(qFull, h * 512 + AttD, gate, h * AttD, AttD);
            RmsInPlace(q, h * AttD, qNorm, eps); RopeNeox(q, h * AttD, pos, freqBase);
        }
        var k = (float[])kRaw.Clone();
        for (int h = 0; h < nKv; h++)
        {
            RmsInPlace(k, h * AttD, kNorm, eps); RopeNeox(k, h * AttD, pos, freqBase);
            Array.Copy(k, h * AttD, kc[h], pos * AttD, AttD);
            Array.Copy(vRaw, h * AttD, vc[h], pos * AttD, AttD);
        }
        var o = new float[nQ * AttD];
        int groupSize = nQ / nKv; float scale = 1f / MathF.Sqrt(AttD);
        for (int h = 0; h < nQ; h++)
        {
            int kvh = h / groupSize;
            var sc = new float[pos + 1]; float mx = float.MinValue;
            for (int t = 0; t <= pos; t++)
            {
                float dot = 0; for (int d = 0; d < AttD; d++) dot += q[h * AttD + d] * kc[kvh][t * AttD + d];
                sc[t] = dot * scale; mx = MathF.Max(mx, sc[t]);
            }
            float sum = 0; for (int t = 0; t <= pos; t++) { sc[t] = MathF.Exp(sc[t] - mx); sum += sc[t]; }
            for (int d = 0; d < AttD; d++)
            {
                float acc = 0; for (int t = 0; t <= pos; t++) acc += sc[t] / sum * vc[kvh][t * AttD + d];
                float g = gate[h * AttD + d];
                o[h * AttD + d] = acc * (1f / (1f + MathF.Exp(-g)));
            }
        }
        return o;
    }

    private static float[] RandF(Random rng, int n, float scale)
    {
        var r = new float[n];
        for (int i = 0; i < n; i++) r[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return r;
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Iq4Xs_And_Mxfp4_MatVec_MatchCpuReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(42);

        // 1. IQ4_XS: K=256, M=4 -> 136 bytes/row
        int[] iq4nl = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        int kIq = 256, mIq = 4;
        byte[] wIq = new byte[mIq * 136];
        rng.NextBytes(wIq);
        for (int r = 0; r < mIq; r++)
        {
            Half h = (Half)(0.05f * (r + 1));
            BitConverter.TryWriteBytes(wIq.AsSpan(r * 136, 2), h);
        }
        var xIq = RandF(rng, kIq, 0.5f);
        var refIq = new float[mIq];
        for (int r = 0; r < mIq; r++)
        {
            int bo = r * 136;
            float d = (float)BitConverter.ToHalf(wIq, bo);
            ushort sh = BitConverter.ToUInt16(wIq, bo + 2);
            uint sl = BitConverter.ToUInt32(wIq, bo + 4);
            float sum = 0;
            for (int sub = 0; sub < 8; sub++)
            {
                int ls = (int)(((sl >> (4 * sub)) & 0xFu) | (((sh >> (2 * sub)) & 3u) << 4));
                float dl = d * (ls - 32);
                for (int j = 0; j < 16; j++)
                {
                    byte q = wIq[bo + 8 + sub * 16 + j];
                    sum += dl * (iq4nl[q & 0xF] * xIq[sub * 32 + j] + iq4nl[q >> 4] * xIq[sub * 32 + 16 + j]);
                }
            }
            refIq[r] = sum;
        }
        var kQ4 = vk.LoadEmbedded("qmatvec_q4", 3, 8);
        var gWIq = Up(vk, wIq); var gXIq = Up(vk, xIq); var gYIq = vk.Alloc(mIq * 4L);
        vk.Begin();
        vk.Dispatch(kQ4, vk.MakeSet(kQ4, gWIq, gXIq, gYIq), new uint[] { (uint)kIq, (uint)mIq }, (uint)((mIq + 3) / 4));
        vk.SubmitAndWait();
        AssertClose(refIq, Down(gYIq, mIq), 1e-3, 1e-4, "IQ4_XS matvec");

        // 2. MXFP4: K=64 (2 blocks), M=4 -> 34 bytes/row
        float[] mxfp4 = { 0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0f, -0.5f, -1, -1.5f, -2, -3, -4, -6 };
        int kMx = 64, mMx = 4;
        byte[] wMx = new byte[mMx * 2 * 17];
        rng.NextBytes(wMx);
        for (int r = 0; r < mMx; r++)
            for (int b = 0; b < 2; b++)
                wMx[(r * 2 + b) * 17] = (byte)(126 + (r + b) % 4);
        var xMx = RandF(rng, kMx, 0.5f);
        var refMx = new float[mMx];
        for (int r = 0; r < mMx; r++)
        {
            float sum = 0;
            for (int b = 0; b < 2; b++)
            {
                int bo = (r * 2 + b) * 17;
                byte e = wMx[bo];
                float d = e == 0 ? 0f : BitConverter.UInt32BitsToSingle((uint)e << 23) * 0.5f;
                for (int j = 0; j < 16; j++)
                {
                    byte q = wMx[bo + 1 + j];
                    sum += d * (mxfp4[q & 0xF] * xMx[b * 32 + j] + mxfp4[q >> 4] * xMx[b * 32 + 16 + j]);
                }
            }
            refMx[r] = sum;
        }
        var kQ5 = vk.LoadEmbedded("qmatvec_q5", 3, 8);
        var gWMx = Up(vk, wMx); var gXMx = Up(vk, xMx); var gYMx = vk.Alloc(mMx * 4L);
        vk.Begin();
        vk.Dispatch(kQ5, vk.MakeSet(kQ5, gWMx, gXMx, gYMx), new uint[] { (uint)kMx, (uint)mMx }, (uint)((mMx + 3) / 4));
        vk.SubmitAndWait();
        AssertClose(refMx, Down(gYMx, mMx), 1e-3, 1e-4, "MXFP4 matvec");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void StandardGqa_And_GeGlu_MatchReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(7);

        int nQ = 4, nKv = 2, hd = 64, maxSeq = 8;
        var qRaw = RandF(rng, nQ * hd, 0.5f);
        var kRaw = RandF(rng, nKv * hd, 0.5f);
        var vRaw = RandF(rng, nKv * hd, 0.5f);
        var dummy = new float[hd];

        var kPrep = vk.LoadEmbedded("gqa_prep", 8, 40);
        var kDec = vk.LoadEmbedded("gqa_decode", 4, 24);
        var kGe = vk.LoadEmbedded("elementwise_geglu", 3, 4);
        var kSc = vk.LoadEmbedded("gemma4_scale", 2, 12);

        var gQ = Up(vk, qRaw); var gK = Up(vk, kRaw); var gV = Up(vk, vRaw); var gDum = Up(vk, dummy);
        var gQO = vk.Alloc(nQ * hd * 4L);
        var gKC = vk.Alloc(nKv * maxSeq * hd * 4L);
        var gVC = vk.Alloc(nKv * maxSeq * hd * 4L);
        var gAO = vk.Alloc(nQ * hd * 4L);

        vk.Begin();
        vk.Dispatch(kPrep, vk.MakeSet(kPrep, gQ, gK, gV, gDum, gDum, gQO, gKC, gVC),
            new uint[] { 0u, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, (uint)hd, 0u, 1u, VulkanCompute.F(1e-6f), VulkanCompute.F(10000f) },
            (uint)(nQ + 2 * nKv));
        vk.Dispatch(kDec, vk.MakeSet(kDec, gQO, gKC, gVC, gAO),
            new uint[] { 1u, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, VulkanCompute.F(1f / MathF.Sqrt(hd)) },
            (uint)nQ);
        vk.SubmitAndWait();

        // At pos=0 (seqLen=1), softmax weight is 1.0 so output == vRaw for each KV group
        var outCpu = Down(gAO, nQ * hd);
        for (int h = 0; h < nQ; h++)
        {
            int kh = h / (nQ / nKv);
            for (int d = 0; d < hd; d++)
                Assert.True(MathF.Abs(outCpu[h * hd + d] - vRaw[kh * hd + d]) < 1e-4f);
        }

        // GeGLU + gemma4_scale softcap
        var ga = RandF(rng, 64, 1.0f); var gb = RandF(rng, 64, 1.0f);
        var gGa = Up(vk, ga); var gGb = Up(vk, gb); var gGo = vk.Alloc(64 * 4L);
        vk.Begin();
        vk.Dispatch(kGe, vk.MakeSet(kGe, gGa, gGb, gGo), new uint[] { 64u }, 1);
        vk.Dispatch(kSc, vk.MakeSet(kSc, gGo, gGo), new uint[] { 64u, 1u, VulkanCompute.F(30f) }, 1);
        vk.SubmitAndWait();
        var refGe = new float[64];
        for (int i = 0; i < 64; i++)
        {
            float x = ga[i];
            float g = 0.5f * x * (1f + MathF.Tanh(0.7978845608f * (x + 0.044715f * x * x * x))) * gb[i];
            refGe[i] = 30f * MathF.Tanh(g / 30f);
        }
        AssertClose(refGe, Down(gGo, 64), 1e-4, 1e-5, "GeGLU + softcap");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Mamba2_Conv_And_Recurrence_MatchReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(19);

        int nH = 4, hd = 16, sd = 8, nG = 2, dIn = nH * hd, kern = 4;
        int convDim = dIn + 2 * nG * sd;
        var xbc = RandF(rng, convDim, 0.5f);
        var convW = RandF(rng, convDim * kern, 0.3f);
        var convB = RandF(rng, convDim, 0.1f);
        var convSt = new float[convDim * (kern - 1)];
        var z = RandF(rng, dIn, 0.5f);
        var dtIn = RandF(rng, nH, 0.5f);
        var A = new float[nH]; for (int i = 0; i < nH; i++) A[i] = -0.5f - 0.1f * i;
        var D = RandF(rng, nH, 0.5f);
        var dtB = RandF(rng, nH, 0.1f);
        var st = new float[nH * hd * sd];

        var kConv = vk.LoadEmbedded("mamba2_conv", 5, 12);
        var kRec = vk.LoadEmbedded("mamba2_rec", 8, 28);
        var gXbc = Up(vk, xbc); var gCW = Up(vk, convW); var gCB = Up(vk, convB);
        var gCSt = Up(vk, convSt); var gXbcO = vk.Alloc(convDim * 4L);
        var gZ = Up(vk, z); var gDt = Up(vk, dtIn); var gA = Up(vk, A); var gD = Up(vk, D);
        var gDtB = Up(vk, dtB); var gSt = Up(vk, st); var gY = vk.Alloc(dIn * 4L);

        vk.Begin();
        vk.Dispatch(kConv, vk.MakeSet(kConv, gXbc, gCW, gCB, gCSt, gXbcO), new uint[] { (uint)convDim, (uint)kern, 0u }, (uint)((convDim + 255) / 256));
        vk.Dispatch(kRec, vk.MakeSet(kRec, gXbcO, gZ, gDt, gA, gD, gDtB, gSt, gY), new uint[] { (uint)nH, (uint)hd, (uint)sd, (uint)nG, (uint)dIn, 0u, 0u }, (uint)nH);
        vk.SubmitAndWait();

        var xbcRef = new float[convDim];
        for (int c = 0; c < convDim; c++)
        {
            float s = convB[c] + xbc[c] * convW[c * kern + kern - 1];
            xbcRef[c] = s / (1f + MathF.Exp(-s));
        }
        var yRef = new float[dIn];
        for (int h = 0; h < nH; h++)
        {
            int g = h / (nH / nG);
            float dtRaw = dtIn[h] + dtB[h];
            float dt = dtRaw > 20f ? dtRaw : MathF.Log(1f + MathF.Exp(dtRaw));
            for (int d = 0; d < hd; d++)
            {
                float xv = xbcRef[h * hd + d];
                float acc = D[h] * xv;
                for (int s = 0; s < sd; s++)
                {
                    float sv = dt * xbcRef[dIn + g * sd + s] * xv;
                    acc += sv * xbcRef[dIn + (nG + g) * sd + s];
                }
                float zv = z[h * hd + d];
                yRef[h * hd + d] = acc * (zv / (1f + MathF.Exp(-zv)));
            }
        }
        AssertClose(yRef, Down(gY, dIn), 1e-4, 1e-5, "Mamba-2 conv+rec");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Mla_And_DsaTopk_MatchReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(99);

        int nQ = 2, maxSeq = 4, qkNope = 32, qkRope = 16, vDim = 32, kvRank = 16;
        int kDim = qkNope + qkRope;
        var qFull = RandF(rng, nQ * kDim, 0.5f);
        var kvB = RandF(rng, nQ * (qkNope + vDim), 0.5f);
        var kvA = RandF(rng, kvRank + qkRope, 0.5f);

        var kPrep = vk.LoadEmbedded("mla_prep", 6, 36);
        var kDec = vk.LoadEmbedded("mla_decode", 4, 24);
        var kTop = vk.LoadEmbedded("dsa_topk", 5, 16);
        var kSp = vk.LoadEmbedded("mla_sparse_decode", 5, 24);

        var gQF = Up(vk, qFull); var gKvB = Up(vk, kvB); var gKvA = Up(vk, kvA);
        var gQO = vk.Alloc(nQ * kDim * 4L);
        var gKC = vk.Alloc(nQ * maxSeq * kDim * 4L);
        var gVC = vk.Alloc(nQ * maxSeq * vDim * 4L);
        var gAO = vk.Alloc(nQ * vDim * 4L);

        vk.Begin();
        vk.Dispatch(kPrep, vk.MakeSet(kPrep, gQF, gKvB, gKvA, gQO, gKC, gVC),
            new uint[] { 0u, (uint)nQ, (uint)maxSeq, (uint)qkNope, (uint)qkRope, (uint)vDim, (uint)kvRank, 1u, VulkanCompute.F(10000f) }, (uint)nQ);
        vk.Dispatch(kDec, vk.MakeSet(kDec, gQO, gKC, gVC, gAO),
            new uint[] { 1u, (uint)nQ, (uint)maxSeq, (uint)kDim, (uint)vDim, VulkanCompute.F(1f / MathF.Sqrt(kDim)) }, (uint)nQ);
        vk.SubmitAndWait();
        var denseOut = Down(gAO, nQ * vDim);

        // Verify DSA topk + mla_sparse_decode at seqLen=1 matches denseOut
        var gIQ = Up(vk, RandF(rng, 2 * 8, 0.5f)); var gIK = vk.Alloc(maxSeq * 8 * 4L); var gIKCur = Up(vk, RandF(rng, 8, 0.5f));
        var gIW = Up(vk, RandF(rng, 2, 0.5f)); var gTopIdx = vk.Alloc(4L); var gSpO = vk.Alloc(nQ * vDim * 4L);
        vk.Begin();
        vk.Dispatch(kTop, vk.MakeSet(kTop, gIQ, gIK, gIW, gTopIdx, gIKCur), new uint[] { 1u, 2u, 8u, 1u }, 1);
        vk.Dispatch(kSp, vk.MakeSet(kSp, gQO, gKC, gVC, gTopIdx, gSpO),
            new uint[] { 1u, (uint)nQ, (uint)maxSeq, (uint)kDim, (uint)vDim, VulkanCompute.F(1f / MathF.Sqrt(kDim)) }, (uint)nQ);
        vk.SubmitAndWait();
        AssertClose(denseOut, Down(gSpO, nQ * vDim), 1e-5, 1e-6, "MLA sparse vs dense");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Mamba2_PackedOffsets_And_MultiStep_MatchReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(123);

        int nH = 4, hd = 8, sd = 6, nG = 2, dIn = nH * hd, kern = 4;
        int convDim = dIn + 2 * nG * sd;
        int projDim = dIn + convDim + nH;
        uint zOff = 0u, inOff = (uint)dIn, dtOff = (uint)(dIn + convDim);

        var convW = RandF(rng, convDim * kern, 0.3f);
        var convB = RandF(rng, convDim, 0.1f);
        var convSt = new float[convDim * (kern - 1)];
        var A = new float[nH]; for (int i = 0; i < nH; i++) A[i] = -0.4f - 0.15f * i;
        var D = RandF(rng, nH, 0.5f);
        var dtB = RandF(rng, nH, 0.1f);
        var st = new float[nH * hd * sd];

        var kConv = vk.LoadEmbedded("mamba2_conv", 5, 12);
        var kRec = vk.LoadEmbedded("mamba2_rec", 8, 28);
        var gProj = vk.Alloc(projDim * 4L);
        var gCW = Up(vk, convW); var gCB = Up(vk, convB);
        var gCSt = vk.Alloc(convSt.Length * 4L); gCSt.Zero();
        var gXbcO = vk.Alloc(convDim * 4L);
        var gA = Up(vk, A); var gD = Up(vk, D); var gDtB = Up(vk, dtB);
        var gSt = vk.Alloc(st.Length * 4L); gSt.Zero();
        var gY = vk.Alloc(dIn * 4L);

        var convSet = vk.MakeSet(kConv, gProj, gCW, gCB, gCSt, gXbcO);
        var recSet = vk.MakeSet(kRec, gXbcO, gProj, gProj, gA, gD, gDtB, gSt, gY);

        for (int step = 0; step < 3; step++)
        {
            var proj = RandF(rng, projDim, 0.5f);
            fixed (float* pProj = proj) gProj.UploadFrom(pProj, proj.Length * 4L);

            vk.Begin();
            vk.Dispatch(kConv, convSet, new uint[] { (uint)convDim, (uint)kern, inOff }, (uint)((convDim + 255) / 256));
            vk.Dispatch(kRec, recSet, new uint[] { (uint)nH, (uint)hd, (uint)sd, (uint)nG, (uint)dIn, zOff, dtOff }, (uint)nH);
            vk.SubmitAndWait();

            int k1 = kern - 1;
            var xbcRef = new float[convDim];
            for (int c = 0; c < convDim; c++)
            {
                float sum = convB[c];
                for (int j = 0; j < k1; j++) sum += convSt[c * k1 + j] * convW[c * kern + j];
                float cur = proj[inOff + c];
                sum += cur * convW[c * kern + k1];
                for (int j = 0; j + 1 < k1; j++) convSt[c * k1 + j] = convSt[c * k1 + j + 1];
                convSt[c * k1 + k1 - 1] = cur;
                xbcRef[c] = sum / (1f + MathF.Exp(-sum));
            }

            var yRef = new float[dIn];
            for (int h = 0; h < nH; h++)
            {
                int g = h / (nH / nG);
                float dtRaw = proj[dtOff + h] + dtB[h];
                float dt = dtRaw > 20f ? dtRaw : MathF.Log(1f + MathF.Exp(dtRaw));
                float dA = MathF.Exp(dt * A[h]);
                for (int d = 0; d < hd; d++)
                {
                    float xv = xbcRef[h * hd + d];
                    float acc = D[h] * xv;
                    int stBase = (h * hd + d) * sd;
                    for (int s = 0; s < sd; s++)
                    {
                        float sv = st[stBase + s] * dA + dt * xbcRef[dIn + g * sd + s] * xv;
                        st[stBase + s] = sv;
                        acc += sv * xbcRef[dIn + (nG + g) * sd + s];
                    }
                    float zv = proj[zOff + h * hd + d];
                    yRef[h * hd + d] = acc * (zv / (1f + MathF.Exp(-zv)));
                }
            }

            AssertClose(yRef, Down(gY, dIn), 1e-4, 1e-5, $"Mamba-2 packed multi-step {step}");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void DsaTopk_MultiStep_CacheAppend_MatchReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(456);

        int maxSeq = 6, nIdxH = 2, idxD = 8, topK = 2;
        var kTop = vk.LoadEmbedded("dsa_topk", 5, 16);
        var gIQ = vk.Alloc(nIdxH * idxD * 4L);
        var gIKCache = vk.Alloc(maxSeq * idxD * 4L); gIKCache.Zero();
        var gIW = vk.Alloc(nIdxH * 4L);
        var gTopIdx = vk.Alloc(topK * 4L);
        var gIKCur = vk.Alloc(idxD * 4L);
        var topSet = vk.MakeSet(kTop, gIQ, gIKCache, gIW, gTopIdx, gIKCur);

        var kCacheRef = new float[maxSeq * idxD];
        for (int seqLen = 1; seqLen <= 4; seqLen++)
        {
            var q = RandF(rng, nIdxH * idxD, 0.5f);
            var w = RandF(rng, nIdxH, 0.5f);
            var kCur = RandF(rng, idxD, 0.5f);
            Array.Copy(kCur, 0, kCacheRef, (seqLen - 1) * idxD, idxD);

            fixed (float* pQ = q) gIQ.UploadFrom(pQ, q.Length * 4L);
            fixed (float* pW = w) gIW.UploadFrom(pW, w.Length * 4L);
            fixed (float* pK = kCur) gIKCur.UploadFrom(pK, kCur.Length * 4L);

            vk.Begin();
            vk.Dispatch(kTop, topSet, new uint[] { (uint)seqLen, (uint)nIdxH, (uint)idxD, (uint)topK }, 1);
            vk.SubmitAndWait();

            int k = Math.Min(topK, seqLen);
            var gpuTop = new uint[k];
            fixed (uint* pTop = gpuTop) gTopIdx.DownloadTo(pTop, gpuTop.Length * 4L);

            var scores = new float[seqLen];
            for (int pos = 0; pos < seqLen; pos++)
            {
                float s = 0f;
                for (int h = 0; h < nIdxH; h++)
                {
                    float dot = 0f;
                    for (int d = 0; d < idxD; d++) dot += q[h * idxD + d] * kCacheRef[pos * idxD + d];
                    s += MathF.Max(dot, 0f) * w[h];
                }
                scores[pos] = s;
            }

            for (int i = 0; i < k; i++)
            {
                float best = -1e30f;
                uint bestIdx = 0;
                for (uint pos = 0; pos < (uint)seqLen; pos++)
                {
                    if (scores[pos] > best) { best = scores[pos]; bestIdx = pos; }
                }
                Assert.Equal(bestIdx, gpuTop[i]);
                scores[bestIdx] = -1e30f;
            }
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void QMatVec_Q3K_And_IQ4NL_MatchReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(789);

        int K = 512, N = 16;
        var x = RandF(rng, K, 0.5f);
        var gX = Up(vk, x);

        // 1. Q3_K (256 elements = 110 bytes)
        int nb3 = K / 256;
        var q3Bytes = new byte[N * nb3 * 110];
        rng.NextBytes(q3Bytes);
        for (int i = 0; i < N * nb3; i++)
        {
            Half h = (Half)(0.02f * ((i % 7) + 1));
            BitConverter.TryWriteBytes(q3Bytes.AsSpan(i * 110 + 108, 2), h);
        }
        var y3Ref = new float[N];
        var deq = new float[K];
        fixed (byte* pQ3 = q3Bytes)
        fixed (float* pDeq = deq)
        {
            for (int r = 0; r < N; r++)
            {
                QuantKernels.DequantizeQ3_K((Quant.BlockQ3_K*)(pQ3 + r * nb3 * 110), pDeq, K);
                float sum = 0f;
                for (int c = 0; c < K; c++) sum += deq[c] * x[c];
                y3Ref[r] = sum;
            }
            var gW3 = vk.AllocFrom(pQ3, q3Bytes.Length);
            var gY3 = vk.Alloc(N * 4L);
            var k3 = vk.LoadEmbedded("qmatvec_q6", 3, 8);
            vk.Begin();
            vk.Dispatch(k3, vk.MakeSet(k3, gW3, gX, gY3), new uint[] { (uint)K, (uint)N }, (uint)((N + 3) / 4));
            vk.SubmitAndWait();
            AssertClose(y3Ref, Down(gY3, N), 1e-3, 1e-4, "Q3_K qmatvec");
        }

        // 2. IQ4_NL (32 elements = 18 bytes)
        int nb4 = K / 32;
        var iq4Src = RandF(rng, N * K, 0.5f);
        var iq4Bytes = new byte[N * nb4 * 18];
        var y4Ref = new float[N];
        fixed (float* pSrc = iq4Src)
        fixed (float* pX = x)
        fixed (byte* pIq4 = iq4Bytes)
        {
            for (int r = 0; r < N; r++)
            {
                var rowDst = (Quant.BlockIQ4_NL*)(pIq4 + r * nb4 * 18);
                QuantKernels.QuantizeIQ4_NL(pSrc + r * K, rowDst, K);
                y4Ref[r] = QuantKernels.VecDotIQ4_NL(rowDst, pX, K);
            }
            var gW4 = vk.AllocFrom(pIq4, iq4Bytes.Length);
            var gY4 = vk.Alloc(N * 4L);
            var k4 = vk.LoadEmbedded("qmatvec_q7", 3, 8);
            vk.Begin();
            vk.Dispatch(k4, vk.MakeSet(k4, gW4, gX, gY4), new uint[] { (uint)K, (uint)N }, (uint)((N + 3) / 4));
            vk.SubmitAndWait();
            AssertClose(y4Ref, Down(gY4, N), 1e-3, 1e-4, "IQ4_NL qmatvec");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public unsafe void BatchedPrefillKernels_MatchReference_AndHazardCoalescingSkipsIndependentBarriers()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(99);

        const int K = 256, N = 67, B = 11; // non-multiple of 4 rows AND spans TILE_B=8 boundary (8 + 3)
        float[] xBatch = RandF(rng, B * K, 0.5f);
        var gXBatch = Up(vk, xBatch);

        var cases = new (string Kernel, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatmat_q0", GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatmat_q1", GgufType.Q5_K, 256, 176, new[] { 0, 2 }),
            ("qmatmat_q2", GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatmat_q3", GgufType.Q8_0, 32, 34, new[] { 0 }),
        };

        foreach (var c in cases)
        {
            byte[] w = RandQuant(rng, (long)N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            float[] yCpu = new float[B * N];
            fixed (byte* pw = w) fixed (float* px = xBatch) fixed (float* py = yCpu)
            {
                for (int b = 0; b < B; b++)
                    CpuMatVecFp32(c.Type, pw, px + b * K, py + b * N, K, N);
            }

            var kern = vk.LoadEmbedded(c.Kernel, 3, 12, 1u << 2);
            var gW = Up(vk, w);
            var gY = vk.Alloc((long)B * N * 4L);
            vk.Begin();
            vk.Dispatch(kern, vk.MakeSet(kern, gW, gXBatch, gY), new uint[] { K, N, B }, (uint)((N + 3) / 4), (uint)((B + 7) / 8), 1);
            vk.SubmitAndWait();
            AssertClose(yCpu, Down(gY, B * N), 2e-3, 2e-3, $"batched matmul {c.Type}");
        }

        // f32_matmat + bias_add_batch + hazard coalescing check
        float[] fW = RandF(rng, N * K, 0.25f);
        float[] bias = RandF(rng, N, 0.5f);
        float[] yF32Ref = new float[B * N];
        for (int b = 0; b < B; b++)
            for (int r = 0; r < N; r++)
            {
                float s = bias[r];
                for (int i = 0; i < K; i++) s += fW[r * K + i] * xBatch[b * K + i];
                yF32Ref[b * N + r] = s;
            }

        var kF32Mm = vk.LoadEmbedded("f32_matmat", 3, 12, 1u << 2, requiredSubgroupSize: 32);
        var kBias = vk.LoadEmbedded("bias_add_batch", 2, 8, 1u << 0);
        var gFW = Up(vk, fW); var gBias = Up(vk, bias);
        var gOut1 = vk.Alloc((long)B * N * 4L);
        var gOut2 = vk.Alloc((long)B * N * 4L);
        var gOut3 = vk.Alloc((long)B * N * 4L);

        // 3 independent projections reading shared gXBatch (0 barriers between them) + 1 bias_add on gOut1 (1 barrier) + 1 final host barrier
        vk.Begin();
        vk.Dispatch(kF32Mm, vk.MakeSet(kF32Mm, gFW, gXBatch, gOut1), new uint[] { K, N, B }, (uint)((N + 3) / 4), (uint)((B + 15) / 16));
        vk.Dispatch(kF32Mm, vk.MakeSet(kF32Mm, gFW, gXBatch, gOut2), new uint[] { K, N, B }, (uint)((N + 3) / 4), (uint)((B + 15) / 16));
        vk.Dispatch(kF32Mm, vk.MakeSet(kF32Mm, gFW, gXBatch, gOut3), new uint[] { K, N, B }, (uint)((N + 3) / 4), (uint)((B + 15) / 16));
        vk.Dispatch(kBias, vk.MakeSet(kBias, gOut1, gBias), new uint[] { N, B }, (uint)((B * N + 255) / 256));
        vk.SubmitAndWait();
        Assert.Equal(4, vk.LastDispatchCount);
        Assert.Equal(2, vk.LastBarrierCount);
        AssertClose(yF32Ref, Down(gOut1, B * N), 2e-3, 1e-3, "f32_matmat + bias_add_batch");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void BatchedPrefill_GdnAndFullAttention_MatchSequentialReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(123);

        // 1. Batched GDN
        const int NK = 2, NV = 4, CH = (NK * 2 + NV) * GdnD, INNER = NV * GdnD, B = 6;
        const float eps = 1e-6f;
        float[] convW = Rand(rng, CH * GdnConvKernel, 0.4f), dtBias = Rand(rng, NV, 0.3f, 0.5f), normW = Rand(rng, GdnD, 0.1f, 1f);
        float[] aW = new float[NV]; for (int h = 0; h < NV; h++) aW[h] = -(0.02f + (float)rng.NextDouble() * 1.5f);

        float[] qkvB = Rand(rng, B * CH), zB = Rand(rng, B * INNER), aB = Rand(rng, B * NV), bB = Rand(rng, B * NV);
        var refConv = new float[CH * 3];
        var refS = new float[NV][]; for (int h = 0; h < NV; h++) refS[h] = new float[GdnD * GdnD];
        float[] gdnExpected = new float[B * INNER];
        for (int t = 0; t < B; t++)
        {
            float[] stepOut = GdnReference(NK, NV,
                qkvB.AsSpan(t * CH, CH).ToArray(),
                zB.AsSpan(t * INNER, INNER).ToArray(),
                aB.AsSpan(t * NV, NV).ToArray(),
                bB.AsSpan(t * NV, NV).ToArray(),
                convW, dtBias, aW, normW, eps, refConv, refS);
            stepOut.CopyTo(gdnExpected, t * INNER);
        }

        var kConvB = vk.LoadEmbedded("gdn_conv_b", 4, 8, (1u << 2) | (1u << 3));
        var kL2B = vk.LoadEmbedded("gdn_l2_b", 1, 8, 1u << 0);
        var kRecB = vk.LoadEmbedded("gdn_rec_b", 7, 16, (1u << 5) | (1u << 6));
        var kNorm = vk.LoadEmbedded("rmsnorm", 3, 12, 1u << 2);
        var kSwi = vk.LoadEmbedded("elementwise_swiglu", 3, 4, 1u << 2);

        var gQkv = Up(vk, qkvB); var gZ = Up(vk, zB); var gA = Up(vk, aB); var gB = Up(vk, bB);
        var gConvW = Up(vk, convW); var gConvS = vk.Alloc(CH * 3L * 4); gConvS.Zero(); var gConvOut = vk.Alloc(B * CH * 4L);
        var gDt = Up(vk, dtBias); var gAW = Up(vk, aW); var gState = vk.Alloc((long)NV * GdnD * GdnD * 4); gState.Zero();
        var gY = vk.Alloc(B * INNER * 4L); var gNormW = Up(vk, normW); var gOut = vk.Alloc(B * INNER * 4L);

        var sConv = vk.MakeSet(kConvB, gQkv, gConvW, gConvS, gConvOut);
        var sL2 = vk.MakeSet(kL2B, gConvOut);
        var sRec = vk.MakeSet(kRecB, gConvOut, gA, gB, gDt, gAW, gState, gY);
        var sNorm = vk.MakeSet(kNorm, gY, gNormW, gY);
        var sSwi = vk.MakeSet(kSwi, gZ, gY, gOut);

        vk.Begin();
        for (int t = 0; t < B; t++) vk.Dispatch(kConvB, sConv, new uint[] { CH, (uint)t }, (CH + 255) / 256);
        vk.Dispatch(kL2B, sL2, new uint[] { NK, CH }, NK, B);
        for (int t = 0; t < B; t++) vk.Dispatch(kRecB, sRec, new uint[] { NK, NV, CH, (uint)t }, NV);
        vk.Dispatch(kNorm, sNorm, new uint[] { GdnD, B * NV, VulkanCompute.F(eps) }, B * NV);
        vk.Dispatch(kSwi, sSwi, new uint[] { B * INNER }, (B * INNER + 255) / 256);
        vk.SubmitAndWait();
        AssertClose(gdnExpected, Down(gOut, B * INNER), 1e-3, 1e-3, "batched GDN");

        // 2. Batched Full Attention prep + decode (Gy = B causal self-attention)
        const int NQ = 4, NKV = 2, MAXSEQ = 16;
        const float freqBase = 10000000f;
        float[] qNormW = Rand(rng, AttD, 0.1f, 1f), kNormW = Rand(rng, AttD, 0.1f, 1f);
        float[] qfB = Rand(rng, B * NQ * 512), krB = Rand(rng, B * NKV * AttD), vrB = Rand(rng, B * NKV * AttD);
        var refK = new float[NKV][]; var refV = new float[NKV][];
        for (int i = 0; i < NKV; i++) { refK[i] = new float[MAXSEQ * AttD]; refV[i] = new float[MAXSEQ * AttD]; }
        float[] attnExpected = new float[B * NQ * AttD];
        for (int p = 0; p < B; p++)
        {
            float[] exp = AttentionReference(NQ, NKV,
                qfB.AsSpan(p * NQ * 512, NQ * 512).ToArray(),
                krB.AsSpan(p * NKV * AttD, NKV * AttD).ToArray(),
                vrB.AsSpan(p * NKV * AttD, NKV * AttD).ToArray(),
                qNormW, kNormW, p, eps, freqBase, refK, refV);
            exp.CopyTo(attnExpected, p * NQ * AttD);
        }

        var kPrep = vk.LoadEmbedded("attn_prep", 9, 28, (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8));
        var kDec = vk.LoadEmbedded("attn_decode", 6, 20, (1u << 4) | (1u << 5));
        var gQF = Up(vk, qfB); var gKR = Up(vk, krB); var gVR = Up(vk, vrB);
        var gQN = Up(vk, qNormW); var gKN = Up(vk, kNormW);
        var gQ = vk.Alloc(B * NQ * AttD * 4L); var gGate = vk.Alloc(B * NQ * AttD * 4L);
        var gKC = vk.Alloc((long)NKV * MAXSEQ * AttD * 4); var gVC = vk.Alloc((long)NKV * MAXSEQ * AttD * 4); gKC.Zero(); gVC.Zero();
        var gSc = vk.Alloc((long)B * NQ * MAXSEQ * 4); var gAOut = vk.Alloc(B * NQ * AttD * 4L);

        vk.Begin();
        vk.Dispatch(kPrep, vk.MakeSet(kPrep, gQF, gKR, gVR, gQN, gKN, gQ, gGate, gKC, gVC),
            new uint[] { 0, NQ, NKV, MAXSEQ, AttRope, VulkanCompute.F(eps), VulkanCompute.F(freqBase) }, NQ + 2 * NKV, B);
        vk.Dispatch(kDec, vk.MakeSet(kDec, gQ, gGate, gKC, gVC, gSc, gAOut),
            new uint[] { 1, NQ, NKV, MAXSEQ, VulkanCompute.F(1f / MathF.Sqrt(AttD)) }, NQ, B);
        vk.SubmitAndWait();
        AssertClose(attnExpected, Down(gAOut, B * NQ * AttD), 2e-3, 2e-3, "batched FullAttention");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Fp16Kv_AttnPrepAndDecode_MatchesFp32Reference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(456);
        const int NQ = 4, NKV = 2, MAXSEQ = 16, B = 6;
        const float eps = 1e-6f, freqBase = 10000000f;
        float[] qNormW = Rand(rng, AttD, 0.1f, 1f), kNormW = Rand(rng, AttD, 0.1f, 1f);
        float[] qfB = Rand(rng, B * NQ * 512), krB = Rand(rng, B * NKV * AttD), vrB = Rand(rng, B * NKV * AttD);

        var refK = new float[NKV][]; var refV = new float[NKV][];
        for (int i = 0; i < NKV; i++) { refK[i] = new float[MAXSEQ * AttD]; refV[i] = new float[MAXSEQ * AttD]; }
        float[] attnExpected = new float[B * NQ * AttD];
        for (int p = 0; p < B; p++)
        {
            float[] exp = AttentionReference(NQ, NKV,
                qfB.AsSpan(p * NQ * 512, NQ * 512).ToArray(),
                krB.AsSpan(p * NKV * AttD, NKV * AttD).ToArray(),
                vrB.AsSpan(p * NKV * AttD, NKV * AttD).ToArray(),
                qNormW, kNormW, p, eps, freqBase, refK, refV);
            exp.CopyTo(attnExpected, p * NQ * AttD);
        }

        var kPrepF16 = vk.LoadEmbedded("attn_prep_f16", 9, 28, (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8));
        var kDecF16 = vk.LoadEmbedded("attn_decode_f16", 6, 20, (1u << 4) | (1u << 5));
        var gQF = Up(vk, qfB); var gKR = Up(vk, krB); var gVR = Up(vk, vrB);
        var gQN = Up(vk, qNormW); var gKN = Up(vk, kNormW);
        var gQ = vk.Alloc(B * NQ * AttD * 4L); var gGate = vk.Alloc(B * NQ * AttD * 4L);
        var gKC = vk.Alloc((long)NKV * MAXSEQ * AttD * 2L); var gVC = vk.Alloc((long)NKV * MAXSEQ * AttD * 2L); gKC.Zero(); gVC.Zero();
        var gSc = vk.Alloc((long)B * NQ * MAXSEQ * 4L); var gAOut = vk.Alloc(B * NQ * AttD * 4L);

        vk.Begin();
        vk.Dispatch(kPrepF16, vk.MakeSet(kPrepF16, gQF, gKR, gVR, gQN, gKN, gQ, gGate, gKC, gVC),
            new uint[] { 0, NQ, NKV, MAXSEQ, AttRope, VulkanCompute.F(eps), VulkanCompute.F(freqBase) }, NQ + 2 * NKV, B);
        vk.Dispatch(kDecF16, vk.MakeSet(kDecF16, gQ, gGate, gKC, gVC, gSc, gAOut),
            new uint[] { 1, NQ, NKV, MAXSEQ, VulkanCompute.F(1f / MathF.Sqrt(AttD)) }, NQ, B);
        vk.SubmitAndWait();
        AssertClose(attnExpected, Down(gAOut, B * NQ * AttD), 5e-3, 5e-3, "FP16 KV FullAttention");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void TrellisGemmCoopMat_MatchesTrellisGemv_WhenSupported()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.HasCooperativeMatrix || !ctx.SupportsFloat16 || ctx.SubgroupSize != 64)
            return;

        using var vk = new VulkanCompute(ctx);
        var kGemv = vk.LoadEmbedded(ctx.SupportsIntegerDotProduct ? "trellis_gemv_dp4a" : "trellis_gemv", 3, 12, 1u << 2);
        var kGemmCm = vk.LoadEmbedded("trellis_gemm_cm", 3, 16, 1u << 2);

        const int K = 256, B = 19;
        var rng = new Random(901);
        foreach (int N in new[] { 128, 144 })
        foreach (int bits in new[] { 2, 3, 4, 5 })
        {
            var code = new byte[(long)K * N * bits / 8];
            rng.NextBytes(code);
            float[] xRot = Rand(rng, B * K, scale: 0.25f);
            for (int i = 0; i < xRot.Length; i++) xRot[i] = (float)(Half)xRot[i];

            var gCode = Up(vk, code);
            var gXRot = Up(vk, xRot);
            var gYGemm = vk.Alloc((long)B * N * 4L);
            vk.Begin();
            vk.Dispatch(kGemmCm, vk.MakeSet(kGemmCm, gCode, gXRot, gYGemm), new uint[] { (uint)K, (uint)N, (uint)bits, (uint)B }, (uint)((N + 31) / 32), (uint)((B + 15) / 16));
            vk.SubmitAndWait();
            float[] yCm = Down(gYGemm, B * N);

            for (int t = 0; t < B; t++)
            {
                var gX1 = Up(vk, xRot.AsSpan(t * K, K).ToArray());
                var gY1 = vk.Alloc(N * 4L);
                vk.Begin();
                vk.Dispatch(kGemv, vk.MakeSet(kGemv, gCode, gX1, gY1), new uint[] { (uint)K, (uint)N, (uint)bits }, (uint)((N + 63) / 64));
                vk.SubmitAndWait();
                AssertClose(Down(gY1, N), yCm.AsSpan(t * N, N).ToArray(), 5e-3, 5e-3, $"trellis_gemm_cm N={N} b={bits} tok={t}");
            }
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void MoeFusedGateUpSwiglu_MatchesSeparateMoeMatVecAndSwiglu_Q12()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(733);
        const uint E = 8, K = 256, N = 64, TOPK = 4;
        uint sliceBytes = N * (K / 64) * 18;
        byte[] gateW = RandQuant(rng, (long)E * N * (K / 64), 18, new[] { 0 }, -0.05f, 0.05f);
        byte[] upW = RandQuant(rng, (long)E * N * (K / 64), 18, new[] { 0 }, -0.05f, 0.05f);
        float[] x = Rand(rng, (int)K, 0.5f);
        int[] idxRaw = { 5, 1, 7, 2 };

        var kMoe12 = vk.LoadEmbedded("qmatvec_moe_q12", 4, 16, 1u << 2);
        var kSwi = vk.LoadEmbedded("elementwise_swiglu", 3, 4, 1u << 2);
        var kFused = vk.LoadEmbedded("qmatvec_moe_gate_up_swiglu_q12", 5, 12, 1u << 3);

        var gGateW = Up(vk, gateW);
        var gUpW = Up(vk, upW);
        var gX = Up(vk, x);
        var gIdx = vk.Alloc(TOPK * 4L);
        fixed (int* p = idxRaw) gIdx.UploadFrom(p, TOPK * 4L);

        var gGateOut = vk.Alloc(TOPK * N * 4L);
        var gUpOut = vk.Alloc(TOPK * N * 4L);
        var gRefOut = vk.Alloc(TOPK * N * 4L);
        var gFusedOut = vk.Alloc(TOPK * N * 4L);

        vk.Begin();
        vk.Dispatch(kMoe12, vk.MakeSet(kMoe12, gGateW, gX, gGateOut, gIdx), new uint[] { K, N, sliceBytes, 0u }, (N + 3) / 4, TOPK);
        vk.Dispatch(kMoe12, vk.MakeSet(kMoe12, gUpW, gX, gUpOut, gIdx), new uint[] { K, N, sliceBytes, 0u }, (N + 3) / 4, TOPK);
        vk.Dispatch(kSwi, vk.MakeSet(kSwi, gGateOut, gUpOut, gRefOut), new uint[] { TOPK * N }, (TOPK * N + 255) / 256);
        vk.Dispatch(kFused, vk.MakeSet(kFused, gGateW, gUpW, gX, gFusedOut, gIdx), new uint[] { K, N, sliceBytes }, (N + 3) / 4, TOPK);
        vk.SubmitAndWait();

        AssertClose(Down(gRefOut, (int)(TOPK * N)), Down(gFusedOut, (int)(TOPK * N)), 1e-4, 1e-4, "fused qmatvec_moe_gate_up_swiglu_q12");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void MoeGroupedBatch_MatchesPerTokenSingleDecode_Q12()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(911);
        const uint B = 10, E = 6, DIM = 256, F = 128, TOPK = 4, P = B * TOPK;
        uint gateSlice = F * (DIM / 64) * 18;
        uint downSlice = DIM * (F / 64) * 18;

        byte[] gateW = RandQuant(rng, (long)E * F * (DIM / 64), 18, new[] { 0 }, -0.04f, 0.04f);
        byte[] upW = RandQuant(rng, (long)E * F * (DIM / 64), 18, new[] { 0 }, -0.04f, 0.04f);
        byte[] downW = RandQuant(rng, (long)E * DIM * (F / 64), 18, new[] { 0 }, -0.04f, 0.04f);
        float[] routerW = Rand(rng, (int)(E * DIM), 0.25f);
        float[] shGate = Rand(rng, (int)DIM, 0.2f);
        float[] normB = Rand(rng, (int)(B * DIM), 0.5f);
        float[] xInitB = Rand(rng, (int)(B * DIM), 0.3f);
        float[] sDownB = Rand(rng, (int)(B * DIM), 0.2f);

        var kRouter = vk.LoadEmbedded("f32_matvec", 3, 8, 1u << 2);
        var kRouterMm = vk.LoadEmbedded("f32_matmat", 3, 12, 1u << 2, requiredSubgroupSize: 32);
        var kTopk = vk.LoadEmbedded("moe_topk", 3, 12, (1u << 1) | (1u << 2));
        var kTopkB = vk.LoadEmbedded("moe_topk_batch", 3, 12, (1u << 1) | (1u << 2));
        var kGroup = vk.LoadEmbedded("moe_group_tokens", 7, 8, (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6));
        var kMoe12 = vk.LoadEmbedded("qmatvec_moe_q12", 4, 16, 1u << 2);
        var kQmmMoe12 = vk.LoadEmbedded("qmatmat_moe_grouped_q12", 9, 16, 1u << 2);
        var kSwi = vk.LoadEmbedded("elementwise_swiglu", 3, 4, 1u << 2);
        var kComb = vk.LoadEmbedded("moe_combine", 6, 12, 1u << 0);
        var kCombB = vk.LoadEmbedded("moe_combine_batch", 6, 16, 1u << 0);

        var gGateW = Up(vk, gateW); var gUpW = Up(vk, upW); var gDownW = Up(vk, downW);
        var gRouterW = Up(vk, routerW); var gShGate = Up(vk, shGate);

        // Per-token single decode reference
        var gNorm1 = vk.Alloc(DIM * 4L); var gX1 = vk.Alloc(DIM * 4L); var gSd1 = vk.Alloc(DIM * 4L);
        var gLogits1 = vk.Alloc(E * 4L); var gIdx1 = vk.Alloc(TOPK * 4L); var gTw1 = vk.Alloc(TOPK * 4L);
        var gGateOut1 = vk.Alloc(TOPK * F * 4L); var gUpOut1 = vk.Alloc(TOPK * F * 4L);
        var gAct1 = vk.Alloc(TOPK * F * 4L); var gDownOut1 = vk.Alloc(TOPK * DIM * 4L);
        var refOut = new float[B * DIM];
        for (int t = 0; t < (int)B; t++)
        {
            gNorm1.Upload(normB.AsSpan(t * (int)DIM, (int)DIM).ToArray());
            gX1.Upload(xInitB.AsSpan(t * (int)DIM, (int)DIM).ToArray());
            gSd1.Upload(sDownB.AsSpan(t * (int)DIM, (int)DIM).ToArray());
            vk.Begin();
            vk.Dispatch(kRouter, vk.MakeSet(kRouter, gRouterW, gNorm1, gLogits1), new uint[] { DIM, E }, (E + 3) / 4);
            vk.Dispatch(kTopk, vk.MakeSet(kTopk, gLogits1, gIdx1, gTw1), new uint[] { E, TOPK, 1u }, 1u);
            vk.Dispatch(kMoe12, vk.MakeSet(kMoe12, gGateW, gNorm1, gGateOut1, gIdx1), new uint[] { DIM, F, gateSlice, 0u }, (F + 3) / 4, TOPK);
            vk.Dispatch(kMoe12, vk.MakeSet(kMoe12, gUpW, gNorm1, gUpOut1, gIdx1), new uint[] { DIM, F, gateSlice, 0u }, (F + 3) / 4, TOPK);
            vk.Dispatch(kSwi, vk.MakeSet(kSwi, gGateOut1, gUpOut1, gAct1), new uint[] { TOPK * F }, (TOPK * F + 255) / 256);
            vk.Dispatch(kMoe12, vk.MakeSet(kMoe12, gDownW, gAct1, gDownOut1, gIdx1), new uint[] { F, DIM, downSlice, F }, (DIM + 3) / 4, TOPK);
            vk.Dispatch(kComb, vk.MakeSet(kComb, gX1, gNorm1, gShGate, gDownOut1, gTw1, gSd1), new uint[] { DIM, TOPK, 1u }, 1u);
            vk.SubmitAndWait();
            Down(gX1, (int)DIM).CopyTo(refOut, t * (int)DIM);
        }

        // Batched grouped MoE forward (both overwrite=0 residual and overwrite=1 HC proj)
        var gNormB = Up(vk, normB); var gXB = Up(vk, xInitB); var gSdB = Up(vk, sDownB);
        var gLogitsB = vk.Alloc(B * E * 4L); var gIdxB = vk.Alloc(P * 4L); var gTwB = vk.Alloc(P * 4L);
        var gSp = vk.Alloc(P * 4L); var gSt = vk.Alloc(P * 4L); var gGe = vk.Alloc(P * 4L);
        var gGs = vk.Alloc(P * 4L); var gGc = vk.Alloc(P * 4L); var gGm = vk.Alloc(16L);
        var gGateOutB = vk.Alloc(P * F * 4L); var gUpOutB = vk.Alloc(P * F * 4L);
        var gActB = vk.Alloc(P * F * 4L); var gDownOutB = vk.Alloc(P * DIM * 4L);
        var gProjB = vk.Alloc(B * DIM * 4L);

        vk.Begin();
        vk.Dispatch(kRouterMm, vk.MakeSet(kRouterMm, gRouterW, gNormB, gLogitsB), new uint[] { DIM, E, B }, (E + 3) / 4, (B + 15) / 16);
        vk.Dispatch(kTopkB, vk.MakeSet(kTopkB, gLogitsB, gIdxB, gTwB), new uint[] { E, TOPK, 1u }, B);
        vk.Dispatch(kGroup, vk.MakeSet(kGroup, gIdxB, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { P, TOPK }, 1u);
        vk.Dispatch(kQmmMoe12, vk.MakeSet(kQmmMoe12, gGateW, gNormB, gGateOutB, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { DIM, F, gateSlice, 0u }, (F + 3) / 4, P);
        vk.Dispatch(kQmmMoe12, vk.MakeSet(kQmmMoe12, gUpW, gNormB, gUpOutB, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { DIM, F, gateSlice, 0u }, (F + 3) / 4, P);
        vk.Dispatch(kSwi, vk.MakeSet(kSwi, gGateOutB, gUpOutB, gActB), new uint[] { P * F }, (P * F + 255) / 256);
        vk.Dispatch(kQmmMoe12, vk.MakeSet(kQmmMoe12, gDownW, gActB, gDownOutB, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { F, DIM, downSlice, 1u }, (DIM + 3) / 4, P);
        vk.Dispatch(kCombB, vk.MakeSet(kCombB, gXB, gNormB, gShGate, gDownOutB, gTwB, gSdB), new uint[] { DIM, TOPK, 1u, 0u }, (DIM + 255) / 256, B);
        vk.Dispatch(kCombB, vk.MakeSet(kCombB, gProjB, gNormB, gShGate, gDownOutB, gTwB, gSdB), new uint[] { DIM, TOPK, 1u, 1u }, (DIM + 255) / 256, B);
        vk.SubmitAndWait();

        AssertClose(refOut, Down(gXB, (int)(B * DIM)), 1e-4, 1e-4, "grouped MoE batch residual");
        float[] deltaActual = Down(gProjB, (int)(B * DIM));
        float[] deltaExpect = new float[B * DIM];
        for (int i = 0; i < deltaExpect.Length; i++) deltaExpect[i] = refOut[i] - xInitB[i];
        AssertClose(deltaExpect, deltaActual, 1e-4, 1e-4, "grouped MoE batch overwrite=1");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void TrellisGemvPost128_MatchesSeparateGemvAndPostRht()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsSubgroupShuffle)
            return;

        using var vk = new VulkanCompute(ctx);
        var kGemv = vk.LoadEmbedded(ctx.SupportsIntegerDotProduct ? "trellis_gemv_dp4a" : "trellis_gemv", 3, 12, 1u << 2);
        var kPost = vk.LoadEmbedded("trellis_post_rht_128", 3, 16, 1u << 2);
        var kFused = vk.LoadEmbedded(ctx.SupportsIntegerDotProduct ? "trellis_gemv_post128_dp4a" : "trellis_gemv_post128", 4, 16, 1u << 3);

        const int K = 256, N = 256, outOff = 16;
        var rng = new Random(1207);
        foreach (int bits in new[] { 2, 3, 4, 5 })
        {
            var code = new byte[(long)K * N * bits / 8];
            rng.NextBytes(code);
            float[] xRot = Rand(rng, K, scale: 0.25f);
            float[] post = Rand(rng, N, scale: 0.5f, offset: 0.5f);

            var gCode = Up(vk, code);
            var gXRot = Up(vk, xRot);
            var gPost = Up(vk, post);
            var gYRot = vk.Alloc(N * 4L);
            var gYRef = vk.Alloc((outOff + N) * 4L);
            var gYFused = vk.Alloc((outOff + N) * 4L);
            gYRef.Zero();
            gYFused.Zero();

            vk.Begin();
            vk.Dispatch(kGemv, vk.MakeSet(kGemv, gCode, gXRot, gYRot), new uint[] { (uint)K, (uint)N, (uint)bits }, (uint)((N + 63) / 64));
            vk.Dispatch(kPost, vk.MakeSet(kPost, gYRot, gPost, gYRef), new uint[] { (uint)N, 1u, 128u, (uint)outOff }, (uint)(N / 128));
            vk.Dispatch(kFused, vk.MakeSet(kFused, gCode, gXRot, gPost, gYFused), new uint[] { (uint)K, (uint)N, (uint)bits, (uint)outOff }, (uint)(N / 128));
            vk.SubmitAndWait();

            AssertClose(Down(gYRef, outOff + N), Down(gYFused, outOff + N), 1e-4, 1e-4, $"trellis_gemv_post128 b={bits}");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void PleGpuFold_MatchesCpuPleLayerProcessor()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        const int hcCount = 2, dim = 64, hcDim = hcCount * dim, B = 5;
        const float eps = 1e-6f;
        var hashCfg = new Glacier.Inference.Memory.PleHashConfig();
        int pleDim = hashCfg.EmbeddingDim;
        using var cpuPle = new Glacier.Inference.Model.PleLayerProcessor(1, hcCount, dim, hashCfg, eps);

        var rng = new Random(1309);
        float[] keyW = Rand(rng, hcDim * pleDim, 0.2f);
        float[] valW = Rand(rng, dim * pleDim, 0.2f);
        float[] normK = Rand(rng, hcDim, 0.2f, 1f);
        float[] normQ = Rand(rng, hcDim, 0.2f, 1f);
        float[] normC = Rand(rng, hcDim, 0.2f, 1f);
        float[] convW = Rand(rng, hcDim * 4, 0.3f);
        float[] embB = Rand(rng, B * pleDim, 0.5f);
        float[] rInitB = Rand(rng, B * hcDim, 0.4f);

        float[] rCpu = (float[])rInitB.Clone();
        fixed (float* pKw = keyW, pVw = valW, pNk = normK, pNq = normQ, pNc = normC, pCw = convW, pEmb = embB, pRCpu = rCpu)
        {
            var pw = new Glacier.Inference.Model.PleLayerWeights
            {
                PleKeyType = GgufType.F32,
                PleKeyWeight = (byte*)pKw,
                PleValueType = GgufType.F32,
                PleValueWeight = (byte*)pVw,
                PleNormKey = pNk,
                PleNormQuery = pNq,
                PleNormConv = pNc,
                PleConv1dWeight = pCw
            };
            for (int t = 0; t < B; t++)
            {
                cpuPle.ExecuteToken(0, pRCpu + t * hcDim, pEmb + t * pleDim, in pw);
            }
        }
        byte[] cpuSnap = new byte[cpuPle.StateSnapshotBytes];
        cpuPle.SaveState(cpuSnap);
        int prevBytes = cpuPle.PreviousTokens.Length * sizeof(int);
        float[] histExpect = new float[(cpuSnap.Length - prevBytes) / 4];
        Buffer.BlockCopy(cpuSnap, prevBytes, histExpect, 0, cpuSnap.Length - prevBytes);

        var kMm = vk.LoadEmbedded("f32_matmat", 3, 12, 1u << 2, requiredSubgroupSize: 32);
        var kGateNorm = vk.LoadEmbedded("ple_gate_norm", 8, 16, (1u << 6) | (1u << 7));
        var kConvUpd = vk.LoadEmbedded("ple_conv_update", 5, 28, (1u << 0) | (1u << 4));

        var gKw = Up(vk, keyW); var gVw = Up(vk, valW);
        var gNk = Up(vk, normK); var gNq = Up(vk, normQ); var gNc = Up(vk, normC); var gCw = Up(vk, convW);
        var gEmb = Up(vk, embB); var gR = Up(vk, rInitB);
        var gK = vk.Alloc(B * hcDim * 4L); var gV = vk.Alloc(B * dim * 4L);
        var gGated = vk.Alloc(B * hcDim * 4L); var gNorm = vk.Alloc(B * hcDim * 4L);
        var gHist = vk.Alloc(Math.Max(1L, cpuPle.LayerHistoryBytes));
        gHist.Zero();

        uint gyB16 = (B + 15u) / 16u;
        vk.Begin();
        vk.Dispatch(kMm, vk.MakeSet(kMm, gKw, gEmb, gK), new uint[] { (uint)pleDim, (uint)hcDim, B }, (uint)((hcDim + 3) / 4), gyB16);
        vk.Dispatch(kMm, vk.MakeSet(kMm, gVw, gEmb, gV), new uint[] { (uint)pleDim, (uint)dim, B }, (uint)((dim + 3) / 4), gyB16);
        vk.Dispatch(kGateNorm, vk.MakeSet(kGateNorm, gR, gK, gV, gNk, gNq, gNc, gGated, gNorm),
            new uint[] { dim, hcCount, VulkanCompute.F(eps), 7u }, hcCount, B);
        vk.Dispatch(kConvUpd, vk.MakeSet(kConvUpd, gR, gGated, gNorm, gCw, gHist),
            new uint[] { hcDim, B, (uint)Math.Max(1, hashCfg.ConvKernel), (uint)Math.Max(1, hashCfg.NgramSize), (uint)cpuPle.HistorySlots, 1u, 0u },
            (uint)((hcDim + 255) / 256));
        vk.SubmitAndWait();

        AssertClose(rCpu, Down(gR, B * hcDim), 1e-4, 1e-4, "GPU PLE residual");
        AssertClose(histExpect, Down(gHist, histExpect.Length), 1e-4, 1e-4, "GPU PLE conv history");
    }

    [VulkanFact]
    public void PleConvUpdateStepAndCopyBufferSnapshot_MatchBatch()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        const int hcDim = 128, B = 5, convKernel = 4, ngramSize = 1, histSlots = 3;
        var rng = new Random(2029);
        float[] rInit = Rand(rng, B * hcDim, 0.4f);
        float[] gated = Rand(rng, B * hcDim, 0.5f);
        float[] norm = Rand(rng, B * hcDim, 0.5f);
        float[] convW = Rand(rng, hcDim * convKernel, 0.3f);

        var kConvUpd = vk.LoadEmbedded("ple_conv_update", 5, 28, (1u << 0) | (1u << 4));
        var gRInit = Up(vk, rInit);
        var gRBatch = Up(vk, rInit);
        var gRStep = Up(vk, rInit);
        var gGated = Up(vk, gated);
        var gNorm = Up(vk, norm);
        var gCw = Up(vk, convW);
        var gHistBatch = vk.Alloc(histSlots * hcDim * 4L);
        var gHistStep = vk.Alloc(histSlots * hcDim * 4L);
        var gHistSnap = vk.Alloc(histSlots * hcDim * 4L);
        gHistBatch.Zero();
        gHistStep.Zero();
        gHistSnap.Zero();

        uint gx = (uint)((hcDim + 255) / 256);
        vk.Begin();
        vk.Dispatch(kConvUpd, vk.MakeSet(kConvUpd, gRBatch, gGated, gNorm, gCw, gHistBatch),
            new uint[] { hcDim, B, convKernel, ngramSize, histSlots, 1u, 0u }, gx);
        var stepSet = vk.MakeSet(kConvUpd, gRStep, gGated, gNorm, gCw, gHistStep);
        for (int t = 0; t < B; t++)
        {
            vk.Dispatch(kConvUpd, stepSet,
                new uint[] { hcDim, 1u, convKernel, ngramSize, histSlots, 1u, (uint)t }, gx);
            if (t == 2)
            {
                vk.CopyBuffer(gHistStep, gHistSnap);
            }
        }
        vk.SubmitAndWait();

        float[] expectedR = Down(gRBatch, B * hcDim);
        float[] actualR = Down(gRStep, B * hcDim);
        AssertClose(expectedR, actualR, 1e-5, 1e-5, "stepwise startTok residual");
        AssertClose(Down(gHistBatch, histSlots * hcDim), Down(gHistStep, histSlots * hcDim), 1e-5, 1e-5, "stepwise startTok hist");

        // Verify CopyBuffer rollback + replay of t=3..4 reproduces final state
        float[] savedSnap = Down(gHistSnap, histSlots * hcDim);
        vk.Begin();
        vk.CopyBuffer(gHistSnap, gHistStep);
        vk.CopyBuffer(gRInit, gRStep, 3UL * hcDim * 4UL, 3UL * hcDim * 4UL, 2UL * hcDim * 4UL);
        vk.Dispatch(kConvUpd, stepSet, new uint[] { hcDim, 1u, convKernel, ngramSize, histSlots, 1u, 3u }, gx);
        vk.Dispatch(kConvUpd, stepSet, new uint[] { hcDim, 1u, convKernel, ngramSize, histSlots, 1u, 4u }, gx);
        vk.SubmitAndWait();

        AssertClose(expectedR, Down(gRStep, B * hcDim), 1e-5, 1e-5, "CopyBuffer rollback+replay residual");
        AssertClose(Down(gHistBatch, histSlots * hcDim), Down(gHistStep, histSlots * hcDim), 1e-5, 1e-5, "CopyBuffer rollback+replay hist");
        Assert.NotEqual(savedSnap, Down(gHistStep, histSlots * hcDim));
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Q8WmmaAndMoeWmma_MatchFp32Reference()
    {
        int devOrd = -1;
        var devs = VulkanContext.EnumerateDevices();
        for (int i = 0; i < Math.Min(4, devs.Count); i++)
        {
            try
            {
                using var probe = new VulkanContext(i);
                if (probe.HasCooperativeMatrixInt8Rdna3) { devOrd = i; break; }
            }
            catch { }
        }
        if (devOrd < 0) return;

        using var ctx = new VulkanContext(devOrd);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(2031);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        // Dense WMMA Q8 (BM=64 and BM=128) across Q4_K and Q6_K.
        // Windows AMDVLK LLPC crashes inside vkCreateComputePipelines on 3D-accumulator qmatmat_wmma_q8; Linux Mesa RADV runs both.
        const int K = 512, N = 131;
        if (OperatingSystem.IsLinux())
        {
            var denseCases = new (string K64, string K128, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
            {
                ("qmatmat_wmma_q8_64_q0", "qmatmat_wmma_q8_128_q0", GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
                ("qmatmat_wmma_q8_64_q2", "qmatmat_wmma_q8_128_q2", GgufType.Q6_K, 256, 210, new[] { 208 }),
            };
            foreach (int b in new[] { 19, 135 })
            {
                float[] x = Rand(rng, b * K, 0.5f);
                var gX = Up(vk, x);
                var gXQ = vk.Alloc((long)b * K);
                var gXDS = vk.Alloc((long)b * (K >> 5) * 8L);

                foreach (var c in denseCases)
                {
                    byte[] w = RandQuant(rng, (long)N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
                    float[] yCpu = new float[b * N];
                    fixed (byte* pw = w) fixed (float* px = x) fixed (float* py = yCpu)
                        for (int t = 0; t < b; t++)
                            CpuMatVecFp32(c.Type, pw, px + t * K, py + t * N, K, N);

                    var gW = Up(vk, w);
                    var gY = vk.Alloc((long)b * N * 4L);
                    bool use64 = b <= 64;
                    var kern = vk.LoadEmbedded(use64 ? c.K64 : c.K128, 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

                    vk.Begin();
                    vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)b }, (uint)((b * (K >> 5) + 31) / 32));
                    vk.Dispatch(kern, vk.MakeSet(kern, gW, gXQ, gXDS, gY), new uint[] { (uint)K, (uint)N, (uint)b },
                        (uint)((b + (use64 ? 63 : 127)) / (use64 ? 64 : 128)), (uint)((N + 127) / 128), 1u);
                    vk.SubmitAndWait();

                    AssertQ8Parity(yCpu, Down(gY, b * N), 2e-2, 0.15f, $"wmma_q8 B={b} {c.Type}");
                }
            }
        }

        // Grouped MoE Q8 kernels: verify both qmatmat_moe_wmma_q8 (BM=32, covering cnt <= 16 and cnt = 24 > 16)
        // and qmatmat_moe_sparse_q8 (zero-LDS Wave32, covering bCnt <= 8 and multi-chunk cnt = 9, 24).
        const int E = 6;
        int[] expCounts = [1, 3, 7, 9, 24];
        int totalPairs = expCounts.Sum(); // 44 tokens -> 44 pairs (topK = 1)
        var sortedPairs = new int[totalPairs];
        var sortedToks = new int[totalPairs];
        var groupExpert = new int[expCounts.Length];
        var groupStart = new int[expCounts.Length];
        var groupCount = new int[expCounts.Length];
        var groupMeta = new[] { expCounts.Length, 0, 0, 0 };
        int pos = 0;
        for (int g = 0; g < expCounts.Length; g++)
        {
            groupExpert[g] = g;
            groupStart[g] = pos;
            groupCount[g] = expCounts[g];
            for (int k = 0; k < expCounts[g]; k++)
            {
                sortedPairs[pos] = pos;
                sortedToks[pos] = pos;
                pos++;
            }
        }

        float[] xMoe = Rand(rng, totalPairs * K, 0.5f);
        var gXMoe = Up(vk, xMoe);
        var gXQMoe = vk.Alloc((long)totalPairs * K);
        var gXDSMoe = vk.Alloc((long)totalPairs * (K >> 5) * 8L);
        static VulkanCompute.GBuf UpI32(VulkanCompute v, int[] d)
        {
            var g = v.Alloc(d.Length * 4L);
            fixed (int* p = d) g.UploadFrom(p, d.Length * 4L);
            return g;
        }
        var gSp = UpI32(vk, sortedPairs);
        var gSt = UpI32(vk, sortedToks);
        var gGe = UpI32(vk, groupExpert);
        var gGs = UpI32(vk, groupStart);
        var gGc = UpI32(vk, groupCount);
        var gGm = UpI32(vk, groupMeta);

        var moeCases = new (string Kernel, bool IsSparse, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatmat_moe_wmma_q8_q0", false, GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatmat_moe_wmma_q8_q2", false, GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatmat_moe_wmma_q8_q3", false, GgufType.Q8_0, 32, 34, new[] { 0 }),
            ("qmatmat_moe_wmma_q8_16_q0", false, GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatmat_moe_wmma_q8_16_q2", false, GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatmat_moe_wmma_q8_16_q3", false, GgufType.Q8_0, 32, 34, new[] { 0 }),
            ("qmatmat_moe_sparse_q8_q0", true, GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatmat_moe_sparse_q8_q2", true, GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatmat_moe_sparse_q8_q3", true, GgufType.Q8_0, 32, 34, new[] { 0 }),
        };
        foreach (var mc in moeCases)
        {
            long sliceBytes = (long)N * (K / mc.BlockElems) * mc.BlockBytes;
            byte[] w = RandQuant(rng, (long)E * N * (K / mc.BlockElems), mc.BlockBytes, mc.Halves, 0.002f, 0.006f);
            float[] yCpu = new float[totalPairs * N];
            fixed (byte* pw = w) fixed (float* px = xMoe) fixed (float* py = yCpu)
            {
                for (int p = 0; p < totalPairs; p++)
                {
                    int ex = 0;
                    for (int g = 0; g < expCounts.Length; g++)
                        if (p >= groupStart[g] && p < groupStart[g] + groupCount[g]) { ex = groupExpert[g]; break; }
                    CpuMatVecFp32(mc.Type, pw + ex * sliceBytes, px + p * K, py + p * N, K, N);
                }
            }

            var gW = Up(vk, w);
            var gY = vk.Alloc((long)totalPairs * N * 4L);
            var kern = vk.LoadEmbedded(mc.Kernel, 10, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            uint gx = (uint)(mc.IsSparse ? (N + 3) / 4 : (N + 63) / 64);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gXMoe, gXQMoe, gXDSMoe), new uint[] { (uint)K, (uint)totalPairs }, (uint)((totalPairs * (K >> 5) + 31) / 32));
            vk.Dispatch(kern, vk.MakeSet(kern, gW, gXQMoe, gXDSMoe, gY, gSp, gSt, gGe, gGs, gGc, gGm),
                new uint[] { (uint)K, (uint)N, (uint)sliceBytes, 0u }, gx, (uint)expCounts.Length, 1u);
            vk.SubmitAndWait();

            AssertQ8Parity(yCpu, Down(gY, totalPairs * N), 2e-2, 0.15f, $"{mc.Kernel} {mc.Type}");
        }
    }
}
