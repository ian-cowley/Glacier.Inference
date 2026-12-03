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
                GgufType.Q4_0 => QuantKernels.VecDotQ4_0((BlockQ4_0*)row, x, nCols),
                GgufType.GgmlQ2_0 => QuantKernels.VecDotGgmlQ2_0((BlockGgmlQ2_0*)row, x, nCols),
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
                vk.Dispatch(kGemm, sGemm, new uint[] { K, N, (uint)bits, (uint)B }, (N + 63u) / 64u, (uint)((B + 15) / 16));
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

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Dp4aGemm_MatchesFp32Reference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4091);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        const int K = 512, N = 132;
        var cases = new (string K64, string K128, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatmat_dp4a_64_q0", "qmatmat_dp4a_128_q0", GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatmat_dp4a_64_q1", "qmatmat_dp4a_128_q1", GgufType.Q5_K, 256, 176, new[] { 0, 2 }),
            ("qmatmat_dp4a_64_q2", "qmatmat_dp4a_128_q2", GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatmat_dp4a_64_q3", "qmatmat_dp4a_128_q3", GgufType.Q8_0, 32, 34, new[] { 0 }),
            ("qmatmat_dp4a_64_q9", "qmatmat_dp4a_128_q9", GgufType.Q4_0, 32, 18, new[] { 0 }),
            ("qmatmat_dp4a_64_q12", "qmatmat_dp4a_128_q12", GgufType.GgmlQ2_0, 64, 18, new[] { 0 }),
        };

        foreach (int b in new[] { 37, 137 })
        {
            float[] x = Rand(rng, b * K, 0.5f);
            var gX = Up(vk, x);
            var gXQ = vk.Alloc((long)b * K);
            var gXDS = vk.Alloc((long)b * (K >> 5) * 8L);

            foreach (var c in cases)
            {
                byte[] w = RandQuant(rng, (long)N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
                float[] yCpu = new float[b * N];
                fixed (byte* pw = w) fixed (float* px = x) fixed (float* py = yCpu)
                    for (int t = 0; t < b; t++)
                        CpuMatVecFp32(c.Type, pw, px + t * K, py + t * N, K, N);

                var gW = Up(vk, w);
                var gY = vk.Alloc((long)b * N * 4L);
                int bm = b <= 64 ? 64 : 128;
                string kernName = bm == 64 ? c.K64 : c.K128;
                var kern = vk.LoadEmbedded(kernName, 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

                vk.Begin();
                vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)b }, (uint)((b * (K >> 5) + 31) / 32));
                vk.Dispatch(kern, vk.MakeSet(kern, gW, gXQ, gXDS, gY), new uint[] { (uint)K, (uint)N, (uint)b },
                    (uint)((b + bm - 1) / bm), (uint)((N + 63) / 64), 1u);
                vk.SubmitAndWait();

                AssertQ8Parity(yCpu, Down(gY, b * N), 2e-2, 0.15f, $"dp4a_{bm} B={b} {c.Type}");
            }
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void MoeDp4aGemm_MatchesFp32Reference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4096);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        const int K = 512, N = 132, E = 4, totalToks = 25, topK = 2;
        int[] expCounts = new[] { 37, 5, 8 }; // totalPairs = 50 (spans 32-token BMOE tile boundary + small groups)
        int totalPairs = 50;
        int[] sortedPairs = new int[totalPairs];
        int[] sortedToks = new int[totalPairs];
        int[] groupExpert = new[] { 3, 0, 2 };
        int[] groupStart = new int[3];
        int[] groupCount = new int[3];
        int[] groupMeta = new[] { 3, 0, 0, 0 };
        int pos = 0;
        for (int g = 0; g < expCounts.Length; g++)
        {
            groupStart[g] = pos;
            groupCount[g] = expCounts[g];
            for (int i = 0; i < expCounts[g]; i++)
            {
                sortedPairs[pos] = pos;
                sortedToks[pos] = (pos * 7 + 3) % totalToks;
                pos++;
            }
        }

        float[] x = Rand(rng, totalPairs * K, 0.5f);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc((long)totalPairs * K);
        var gXDS = vk.Alloc((long)totalPairs * (K >> 5) * 8L);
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

        var cases = new (string Kernel, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatmat_moe_dp4a_q0", GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatmat_moe_dp4a_q2", GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatmat_moe_dp4a_q3", GgufType.Q8_0, 32, 34, new[] { 0 }),
        };

        foreach (uint inputMode in new[] { 0u, 1u })
        {
            foreach (var c in cases)
            {
                long sliceBytes = (long)N * (K / c.BlockElems) * c.BlockBytes;
                byte[] w = RandQuant(rng, (long)E * N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
                float[] yCpu = new float[totalPairs * N];
                fixed (byte* pw = w) fixed (float* px = x) fixed (float* py = yCpu)
                {
                    for (int g = 0; g < expCounts.Length; g++)
                    {
                        int ex = groupExpert[g];
                        for (int i = 0; i < expCounts[g]; i++)
                        {
                            int si = groupStart[g] + i;
                            int p = sortedPairs[si];
                            int srcTok = inputMode == 0u ? sortedToks[si] : p;
                            CpuMatVecFp32(c.Type, pw + ex * sliceBytes, px + srcTok * K, py + p * N, K, N);
                        }
                    }
                }

                var gW = Up(vk, w);
                var gY = vk.Alloc((long)totalPairs * N * 4L);
                var kern = vk.LoadEmbedded(c.Kernel, 10, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

                vk.Begin();
                vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)totalPairs }, (uint)((totalPairs * (K >> 5) + 31) / 32));
                vk.Dispatch(kern, vk.MakeSet(kern, gW, gXQ, gXDS, gY, gSp, gSt, gGe, gGs, gGc, gGm),
                    new uint[] { (uint)K, (uint)N, (uint)sliceBytes, inputMode }, (uint)((N + 63) / 64), (uint)expCounts.Length, 1u);
                vk.SubmitAndWait();

                AssertQ8Parity(yCpu, Down(gY, totalPairs * N), 2e-2, 0.15f, $"{c.Kernel} mode={inputMode} (topK={topK})");
            }
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void FusedResidualRmsNormQ8_And_SwiGluQ8_MatchUnfusedReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4092);

        const int size = 1536;
        const float eps = 1e-6f;
        float[] xInit = Rand(rng, size, 0.8f);
        float[] proj = Rand(rng, size, 0.5f);
        float[] wt = Rand(rng, size, 0.5f, 1.0f);

        var kAdd = vk.LoadEmbedded("elementwise_add", 3, 4, writeBindingMask: 1u << 0);
        var kRms = vk.LoadEmbedded("rmsnorm", 3, 12, writeBindingMask: 1u << 2);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kResRmsQ8 = vk.LoadEmbedded("residual_rmsnorm_q8", 6, 8, writeBindingMask: (1u << 0) | (1u << 3) | (1u << 4) | (1u << 5));
        var kRmsQ8 = vk.LoadEmbedded("rmsnorm_q8", 5, 8, writeBindingMask: (1u << 2) | (1u << 3) | (1u << 4));

        var gXRef = Up(vk, xInit);
        var gProj = Up(vk, proj);
        var gWt = Up(vk, wt);
        var gYRef = vk.Alloc(size * 4L);
        var gXQRef = vk.Alloc(size);
        var gXDSRef = vk.Alloc((size >> 5) * 8L);

        var gXFused = Up(vk, xInit);
        var gYFused = vk.Alloc(size * 4L);
        var gXQFused = vk.Alloc(size);
        var gXDSFused = vk.Alloc((size >> 5) * 8L);

        uint epsBits = BitConverter.SingleToUInt32Bits(eps);
        uint qx = (uint)(((size >> 5) + 31) / 32);
        vk.Begin();
        vk.Dispatch(kAdd, vk.MakeSet(kAdd, gXRef, gProj, gXRef), new uint[] { (uint)size }, (uint)((size + 255) / 256));
        vk.Dispatch(kRms, vk.MakeSet(kRms, gXRef, gWt, gYRef), new uint[] { (uint)size, 1u, epsBits }, 1u);
        vk.Dispatch(kQuant, vk.MakeSet(kQuant, gYRef, gXQRef, gXDSRef), new uint[] { (uint)size, 1u }, qx);
        vk.Dispatch(kResRmsQ8, vk.MakeSet(kResRmsQ8, gXFused, gProj, gWt, gYFused, gXQFused, gXDSFused), new uint[] { (uint)size, epsBits }, 1u);
        vk.SubmitAndWait();

        AssertClose(Down(gXRef, size), Down(gXFused, size), 1e-5, 1e-5, "residual_rmsnorm_q8 X");
        AssertClose(Down(gYRef, size), Down(gYFused, size), 1e-4, 1e-4, "residual_rmsnorm_q8 Y");
        byte[] qRef = new byte[size], qFused = new byte[size];
        fixed (byte* pRef = qRef) gXQRef.DownloadTo(pRef, size);
        fixed (byte* pFus = qFused) gXQFused.DownloadTo(pFus, size);
        for (int i = 0; i < size; i++)
            Assert.InRange(Math.Abs((sbyte)qRef[i] - (sbyte)qFused[i]), 0, 1);
        AssertClose(Down(gXDSRef, (size >> 5) * 2), Down(gXDSFused, (size >> 5) * 2), 1e-4, 1e-4, "residual_rmsnorm_q8 DS");

        // Also check rmsnorm_q8 against reference rmsnorm + quantize_q8_1
        var gYRmsOnly = vk.Alloc(size * 4L);
        var gXQRmsOnly = vk.Alloc(size);
        var gXDSRmsOnly = vk.Alloc((size >> 5) * 8L);
        vk.Begin();
        vk.Dispatch(kRmsQ8, vk.MakeSet(kRmsQ8, gXRef, gWt, gYRmsOnly, gXQRmsOnly, gXDSRmsOnly), new uint[] { (uint)size, epsBits }, 1u);
        vk.SubmitAndWait();
        AssertClose(Down(gYRef, size), Down(gYRmsOnly, size), 1e-4, 1e-4, "rmsnorm_q8 Y");
        AssertClose(Down(gXDSRef, (size >> 5) * 2), Down(gXDSRmsOnly, (size >> 5) * 2), 1e-4, 1e-4, "rmsnorm_q8 DS");

        // Check swiglu_q8 against elementwise_swiglu + quantize_q8_1
        const int ffn = 2048;
        float[] gate = Rand(rng, ffn, 0.7f);
        float[] up = Rand(rng, ffn, 0.7f);
        var gGate = Up(vk, gate);
        var gUp = Up(vk, up);
        var gSwiAct = vk.Alloc(ffn * 4L);
        var gSwiXQRef = vk.Alloc(ffn);
        var gSwiXDSRef = vk.Alloc((ffn >> 5) * 8L);
        var gSwiXQFus = vk.Alloc(ffn);
        var gSwiXDSFus = vk.Alloc((ffn >> 5) * 8L);
        var kSwi = vk.LoadEmbedded("elementwise_swiglu", 3, 4, writeBindingMask: 1u << 2);
        var kSwiQ8 = vk.LoadEmbedded("swiglu_q8", 4, 4, writeBindingMask: (1u << 2) | (1u << 3));

        vk.Begin();
        vk.Dispatch(kSwi, vk.MakeSet(kSwi, gGate, gUp, gSwiAct), new uint[] { (uint)ffn }, (uint)((ffn + 255) / 256));
        vk.Dispatch(kQuant, vk.MakeSet(kQuant, gSwiAct, gSwiXQRef, gSwiXDSRef), new uint[] { (uint)ffn, 1u }, (uint)(((ffn >> 5) + 31) / 32));
        vk.Dispatch(kSwiQ8, vk.MakeSet(kSwiQ8, gGate, gUp, gSwiXQFus, gSwiXDSFus), new uint[] { (uint)ffn }, (uint)(((ffn >> 5) + 31) / 32));
        vk.SubmitAndWait();

        byte[] swiQRef = new byte[ffn], swiQFus = new byte[ffn];
        fixed (byte* pRef = swiQRef) gSwiXQRef.DownloadTo(pRef, ffn);
        fixed (byte* pFus = swiQFus) gSwiXQFus.DownloadTo(pFus, ffn);
        for (int i = 0; i < ffn; i++)
            Assert.InRange(Math.Abs((sbyte)swiQRef[i] - (sbyte)swiQFus[i]), 0, 1);
        AssertClose(Down(gSwiXDSRef, (ffn >> 5) * 2), Down(gSwiXDSFus, (ffn >> 5) * 2), 1e-4, 1e-4, "swiglu_q8 DS");

        // Check multi-row batch mode (Gx = 17) for rmsnorm_q8 and residual_rmsnorm_q8
        const int batchB = 17;
        int batchElems = batchB * size;
        float[] bxInit = Rand(rng, batchElems, 0.8f);
        float[] bProj = Rand(rng, batchElems, 0.5f);
        var gbXRef = Up(vk, bxInit);
        var gbProj = Up(vk, bProj);
        var gbYRef = vk.Alloc(batchElems * 4L);
        var gbXQRef = vk.Alloc(batchElems);
        var gbXDSRef = vk.Alloc((long)batchB * (size >> 5) * 8L);
        var gbXFus = Up(vk, bxInit);
        var gbYFus = vk.Alloc(batchElems * 4L);
        var gbXQFus = vk.Alloc(batchElems);
        var gbXDSFus = vk.Alloc((long)batchB * (size >> 5) * 8L);
        var gbYRms = vk.Alloc(batchElems * 4L);
        var gbXQRms = vk.Alloc(batchElems);
        var gbXDSRms = vk.Alloc((long)batchB * (size >> 5) * 8L);

        vk.Begin();
        vk.Dispatch(kAdd, vk.MakeSet(kAdd, gbXRef, gbProj, gbXRef), new uint[] { (uint)batchElems }, (uint)((batchElems + 255) / 256));
        vk.Dispatch(kRms, vk.MakeSet(kRms, gbXRef, gWt, gbYRef), new uint[] { (uint)size, (uint)batchB, epsBits }, (uint)batchB);
        vk.Dispatch(kQuant, vk.MakeSet(kQuant, gbYRef, gbXQRef, gbXDSRef), new uint[] { (uint)size, (uint)batchB }, (uint)(((batchB * (size >> 5)) + 31) / 32));
        vk.Dispatch(kResRmsQ8, vk.MakeSet(kResRmsQ8, gbXFus, gbProj, gWt, gbYFus, gbXQFus, gbXDSFus), new uint[] { (uint)size, epsBits }, (uint)batchB);
        vk.Dispatch(kRmsQ8, vk.MakeSet(kRmsQ8, gbXRef, gWt, gbYRms, gbXQRms, gbXDSRms), new uint[] { (uint)size, epsBits }, (uint)batchB);
        vk.SubmitAndWait();

        AssertClose(Down(gbXRef, batchElems), Down(gbXFus, batchElems), 1e-5, 1e-5, "batch residual_rmsnorm_q8 X");
        AssertClose(Down(gbYRef, batchElems), Down(gbYFus, batchElems), 1e-4, 1e-4, "batch residual_rmsnorm_q8 Y");
        AssertClose(Down(gbXDSRef, batchB * (size >> 5) * 2), Down(gbXDSFus, batchB * (size >> 5) * 2), 1e-4, 1e-4, "batch residual_rmsnorm_q8 DS");
        AssertClose(Down(gbYRef, batchElems), Down(gbYRms, batchElems), 1e-4, 1e-4, "batch rmsnorm_q8 Y");
        AssertClose(Down(gbXDSRef, batchB * (size >> 5) * 2), Down(gbXDSRms, batchB * (size >> 5) * 2), 1e-4, 1e-4, "batch rmsnorm_q8 DS");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void MoeQ8Decode_And_FusedGateUpSwiglu_MatchFp32Reference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4093);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        const int E = 6, topK = 3, K = 512, F = 256;
        int[] idxArr = new[] { 4, 1, 5 };
        float[] x = Rand(rng, K, 0.5f);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc(K);
        var gXDS = vk.Alloc((K >> 5) * 8L);
        var gIdx = vk.Alloc(topK * 4L);
        fixed (int* pIdx = idxArr) gIdx.UploadFrom(pIdx, topK * 4L);

        var cases = new (string GuSwi, string MoeMv, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatvec_moe_q8_gate_up_swiglu_q0", "qmatvec_moe_q8_q0", GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatvec_moe_q8_gate_up_swiglu_q2", "qmatvec_moe_q8_q2", GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatvec_moe_q8_gate_up_swiglu_q3", "qmatvec_moe_q8_q3", GgufType.Q8_0, 32, 34, new[] { 0 }),
        };

        foreach (var c in cases)
        {
            long sliceF = (long)F * (K / c.BlockElems) * c.BlockBytes;
            byte[] wg = RandQuant(rng, (long)E * F * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            byte[] wu = RandQuant(rng, (long)E * F * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            byte[] wd = RandQuant(rng, (long)E * K * (F / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            long downSlice = (long)K * (F / c.BlockElems) * c.BlockBytes;

            float[] refAct = new float[topK * F];
            float[] refDown = new float[topK * K];
            float[] tmpG = new float[F], tmpU = new float[F];
            fixed (byte* pwg = wg) fixed (byte* pwu = wu) fixed (byte* pwd = wd)
            fixed (float* px = x) fixed (float* pAct = refAct) fixed (float* pDown = refDown)
            fixed (float* ptg = tmpG) fixed (float* ptu = tmpU)
            {
                for (int s = 0; s < topK; s++)
                {
                    int ex = idxArr[s];
                    CpuMatVecFp32(c.Type, pwg + ex * sliceF, px, ptg, K, F);
                    CpuMatVecFp32(c.Type, pwu + ex * sliceF, px, ptu, K, F);
                    for (int r = 0; r < F; r++)
                    {
                        float g = tmpG[r];
                        refAct[s * F + r] = (g / (1.0f + MathF.Exp(-g))) * tmpU[r];
                    }
                    CpuMatVecFp32(c.Type, pwd + ex * downSlice, pAct + s * F, pDown + s * K, F, K);
                }
            }

            var gWg = Up(vk, wg);
            var gWu = Up(vk, wu);
            var gWd = Up(vk, wd);
            var gAct = vk.Alloc((long)topK * F * 4L);
            var gActQ = vk.Alloc((long)topK * F);
            var gActDS = vk.Alloc((long)topK * (F >> 5) * 8L);
            var gDown = vk.Alloc((long)topK * K * 4L);
            var kGuSwi = vk.LoadEmbedded(c.GuSwi, 6, 12, writeBindingMask: 1u << 4);
            var kMoeMv = vk.LoadEmbedded(c.MoeMv, 5, 16, writeBindingMask: 1u << 3);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, 1u }, (uint)(((K >> 5) + 31) / 32));
            vk.Dispatch(kGuSwi, vk.MakeSet(kGuSwi, gWg, gWu, gXQ, gXDS, gAct, gIdx), new uint[] { (uint)K, (uint)F, (uint)sliceF }, (uint)((F + 3) / 4), (uint)topK);
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gAct, gActQ, gActDS), new uint[] { (uint)F, (uint)topK }, (uint)(((topK * (F >> 5)) + 31) / 32));
            vk.Dispatch(kMoeMv, vk.MakeSet(kMoeMv, gWd, gActQ, gActDS, gDown, gIdx), new uint[] { (uint)F, (uint)K, (uint)downSlice, (uint)F }, (uint)((K + 3) / 4), (uint)topK);
            vk.SubmitAndWait();

            AssertQ8Parity(refAct, Down(gAct, topK * F), 2e-2, 0.15f, $"{c.GuSwi} {c.Type}");
            AssertQ8Parity(refDown, Down(gDown, topK * K), 3e-2, 0.25f, $"{c.MoeMv} {c.Type}");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void GqaFlashPrefillF16_MatchesGqaDecodeBatchF16()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsFloat16) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4094);

        const int B = 37, startPos = 19, nQ = 8, nKv = 2, maxSeq = 80, headDim = 128;
        float scale = 1f / MathF.Sqrt(headDim);
        uint scaleBits = BitConverter.SingleToUInt32Bits(scale);

        float[] q = Rand(rng, B * nQ * headDim, 0.5f);
        int kvElems = nKv * maxSeq * headDim;
        float[] kF = Rand(rng, kvElems, 0.5f);
        float[] vF = Rand(rng, kvElems, 0.5f);
        ushort[] kH = new ushort[kvElems];
        ushort[] vH = new ushort[kvElems];
        for (int i = 0; i < kvElems; i++)
        {
            kH[i] = BitConverter.HalfToUInt16Bits((Half)kF[i]);
            vH[i] = BitConverter.HalfToUInt16Bits((Half)vF[i]);
        }

        var gQ = Up(vk, q);
        var gK = vk.Alloc(kvElems * 2L);
        var gV = vk.Alloc(kvElems * 2L);
        fixed (ushort* pk = kH) gK.UploadFrom(pk, kvElems * 2L);
        fixed (ushort* pv = vH) gV.UploadFrom(pv, kvElems * 2L);
        var gOutRef = vk.Alloc(q.Length * 4L);
        var gOutFlash = vk.Alloc(q.Length * 4L);

        var kDec = vk.LoadEmbedded("gqa_decode_batch_f16", 4, 28, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
        var kFlash = vk.LoadEmbedded("gqa_flash_prefill_f16", 4, 28, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

        vk.Begin();
        vk.Dispatch(kDec, vk.MakeSet(kDec, gQ, gK, gV, gOutRef),
            new uint[] { (uint)startPos, (uint)B, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)headDim, scaleBits },
            (uint)nQ, (uint)((B + 3) / 4));
        vk.Dispatch(kFlash, vk.MakeSet(kFlash, gQ, gK, gV, gOutFlash),
            new uint[] { (uint)startPos, (uint)B, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)headDim, scaleBits },
            (uint)nQ, (uint)((B + 15) / 16));
        vk.SubmitAndWait();

        AssertClose(Down(gOutRef, q.Length), Down(gOutFlash, q.Length), 1e-4, 1e-4, "gqa_flash_prefill_f16");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void GgmlQ2_0_Q8Gemv_And_B5Q8_MatchFp32Reference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4095);

        const int K = 256, N = 73, B = 5, blockElems = 64, blockBytes = 18;
        byte[] w = RandQuant(rng, (long)N * (K / blockElems), blockBytes, new[] { 0 }, 0.005f, 0.02f);
        float[] x = Rand(rng, B * K, 0.5f);
        float[] yRef = new float[B * N];
        fixed (byte* pw = w) fixed (float* px = x) fixed (float* py = yRef)
        {
            for (int b = 0; b < B; b++)
                CpuMatVecFp32(GgufType.GgmlQ2_0, pw, px + b * K, py + b * N, K, N);
        }

        var gW = Up(vk, w);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc(B * K);
        var gXDS = vk.Alloc(B * (K >> 5) * 8L);
        var gY1 = vk.Alloc(N * 4L);
        var gY5 = vk.Alloc(B * N * 4L);

        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kMv = vk.LoadEmbedded("qmatvec_q8_q12", 4, 8, writeBindingMask: 1u << 3);
        var kB5 = vk.LoadEmbedded("qmatmat_b5_q8_q12", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

        vk.Begin();
        vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)B }, (uint)(((B * (K >> 5)) + 31) / 32));
        vk.Dispatch(kMv, vk.MakeSet(kMv, gW, gXQ, gXDS, gY1), new uint[] { (uint)K, (uint)N }, (uint)((N + 3) / 4));
        int groups = (N + 3) / 4;
        vk.Dispatch(kB5, vk.MakeSet(kB5, gW, gXQ, gXDS, gY5), new uint[] { (uint)K, (uint)N, (uint)B }, (uint)Math.Min(groups, 32768), 1u, (uint)((groups + 32767) / 32768));
        vk.SubmitAndWait();

        float[] y1Ref = new float[N];
        Array.Copy(yRef, 0, y1Ref, 0, N);
        AssertQ8Parity(y1Ref, Down(gY1, N), 3e-2, 0.25f, "qmatvec_q8_q12");
        AssertQ8Parity(yRef, Down(gY5, B * N), 3e-2, 0.25f, "qmatmat_b5_q8_q12");

        if (ctx.SupportsRequiredSubgroupSize32 && ctx.SupportsSubgroupShuffle)
        {
            const int K2 = 640, B2 = 3;
            byte[] w2 = RandQuant(rng, (long)N * (K2 / blockElems), blockBytes, new[] { 0 }, 0.005f, 0.02f);
            float[] x2 = Rand(rng, B2 * K2, 0.5f);
            float[] y2Ref = new float[B2 * N];
            fixed (byte* pw2 = w2) fixed (float* px2 = x2) fixed (float* py2 = y2Ref)
            {
                for (int b = 0; b < B2; b++)
                    CpuMatVecFp32(GgufType.GgmlQ2_0, pw2, px2 + b * K2, py2 + b * N, K2, N);
            }
            var gW2 = Up(vk, w2);
            var gX2 = Up(vk, x2);
            var gX2Q = vk.Alloc(B2 * K2);
            var gX2DS = vk.Alloc(B2 * (K2 >> 5) * 8L);
            var gY2R2 = vk.Alloc(N * 4L);
            var gY2B3 = vk.Alloc(B2 * N * 4L);
            var kR2 = vk.LoadEmbedded("qmatvec_q8_r2_q12", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX2, gX2Q, gX2DS), new uint[] { (uint)K2, (uint)B2 }, (uint)(((B2 * (K2 >> 5)) + 31) / 32));
            vk.Dispatch(kR2, vk.MakeSet(kR2, gW2, gX2Q, gX2DS, gY2R2), new uint[] { (uint)K2, (uint)N }, (uint)((N + 7) / 8));
            vk.Dispatch(kB5, vk.MakeSet(kB5, gW2, gX2Q, gX2DS, gY2B3), new uint[] { (uint)K2, (uint)N, (uint)B2 }, (uint)((N + 3) / 4));
            vk.SubmitAndWait();

            float[] y2SingleRef = new float[N];
            Array.Copy(y2Ref, 0, y2SingleRef, 0, N);
            AssertQ8Parity(y2SingleRef, Down(gY2R2, N), 3e-2, 0.25f, "qmatvec_q8_r2_q12 K640");
            AssertQ8Parity(y2Ref, Down(gY2B3, B2 * N), 3e-2, 0.25f, "qmatmat_b5_q8_q12 K640 B3");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void MoeDp4a16_And_GuSwiglu_MatchFp32Reference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4097);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        const int K = 512, N = 132, E = 4, totalToks = 22;
        int[] expCounts = new[] { 19, 5, 16 }; // totalPairs = 40 (matches BMOE=16 tile boundaries)
        int totalPairs = 40;
        int[] sortedPairs = new int[totalPairs];
        int[] sortedToks = new int[totalPairs];
        int[] groupExpert = new[] { 2, 0, 3 };
        int[] groupStart = new int[3];
        int[] groupCount = new int[3];
        int[] groupMeta = new[] { 3, 0, 0, 0 };
        int pos = 0;
        for (int g = 0; g < expCounts.Length; g++)
        {
            groupStart[g] = pos;
            groupCount[g] = expCounts[g];
            for (int i = 0; i < expCounts[g]; i++)
            {
                sortedPairs[pos] = pos;
                sortedToks[pos] = (pos * 5 + 1) % totalToks;
                pos++;
            }
        }

        static VulkanCompute.GBuf UpI32(VulkanCompute v, int[] d)
        {
            var g = v.Alloc(d.Length * 4L);
            fixed (int* p = d) g.UploadFrom(p, d.Length * 4L);
            return g;
        }
        float[] x = Rand(rng, totalPairs * K, 0.5f);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc((long)totalPairs * K);
        var gXDS = vk.Alloc((long)totalPairs * (K >> 5) * 8L);
        var gSp = UpI32(vk, sortedPairs);
        var gSt = UpI32(vk, sortedToks);
        var gGe = UpI32(vk, groupExpert);
        var gGs = UpI32(vk, groupStart);
        var gGc = UpI32(vk, groupCount);
        var gGm = UpI32(vk, groupMeta);

        var cases = new (string K16, string KGu, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatmat_moe_dp4a_16_q0", "qmatmat_moe_dp4a_gu_swiglu_q0", GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatmat_moe_dp4a_16_q2", "qmatmat_moe_dp4a_gu_swiglu_q2", GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatmat_moe_dp4a_16_q3", "qmatmat_moe_dp4a_gu_swiglu_q3", GgufType.Q8_0, 32, 34, new[] { 0 }),
        };

        foreach (var c in cases)
        {
            long sliceBytes = (long)N * (K / c.BlockElems) * c.BlockBytes;
            byte[] wg = RandQuant(rng, (long)E * N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            byte[] wu = RandQuant(rng, (long)E * N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            float[] yCpu16 = new float[totalPairs * N];
            float[] yCpuGu = new float[totalPairs * N];
            float[] upTmp = new float[N];
            fixed (byte* pwg = wg, pwu = wu) fixed (float* px = x, py16 = yCpu16, pyGu = yCpuGu, pUp = upTmp)
            {
                for (int g = 0; g < expCounts.Length; g++)
                {
                    int ex = groupExpert[g];
                    for (int i = 0; i < expCounts[g]; i++)
                    {
                        int si = groupStart[g] + i;
                        int p = sortedPairs[si];
                        int srcTok = sortedToks[si];
                        CpuMatVecFp32(c.Type, pwg + ex * sliceBytes, px + srcTok * K, py16 + p * N, K, N);
                        CpuMatVecFp32(c.Type, pwu + ex * sliceBytes, px + srcTok * K, pUp, K, N);
                        for (int r = 0; r < N; r++)
                        {
                            float gv = py16[p * N + r];
                            float silu = gv / (1f + MathF.Exp(-gv));
                            pyGu[p * N + r] = silu * pUp[r];
                        }
                    }
                }
            }

            var gWg = Up(vk, wg);
            var gWu = Up(vk, wu);
            var gY16 = vk.Alloc((long)totalPairs * N * 4L);
            var gYGu = vk.Alloc((long)totalPairs * N * 4L);
            var k16 = vk.LoadEmbedded(c.K16, 10, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            var kGu = vk.LoadEmbedded(c.KGu, 11, 16, writeBindingMask: 1u << 4, requiredSubgroupSize: 32);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)totalPairs }, (uint)((totalPairs * (K >> 5) + 31) / 32));
            vk.Dispatch(k16, vk.MakeSet(k16, gWg, gXQ, gXDS, gY16, gSp, gSt, gGe, gGs, gGc, gGm),
                new uint[] { (uint)K, (uint)N, (uint)sliceBytes, 0u }, (uint)((N + 127) / 128), (uint)expCounts.Length, 1u);
            vk.Dispatch(kGu, vk.MakeSet(kGu, gWg, gWu, gXQ, gXDS, gYGu, gSp, gSt, gGe, gGs, gGc, gGm),
                new uint[] { (uint)K, (uint)N, (uint)sliceBytes, 0u }, (uint)((N + 63) / 64), (uint)expCounts.Length, 1u);
            vk.SubmitAndWait();

            AssertQ8Parity(yCpu16, Down(gY16, totalPairs * N), 2e-2, 0.15f, c.K16);
            AssertQ8Parity(yCpuGu, Down(gYGu, totalPairs * N), 3e-2, 0.25f, c.KGu);
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void QMatMatB5Q8_Q5K_Q40_MatchFp32Reference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4098);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        var cases = new (string Kernel, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatmat_b5_q8_q1", GgufType.Q5_K, 256, 176, new[] { 0, 2 }),
            ("qmatmat_b5_q8_q9", GgufType.Q4_0, 32, 18, new[] { 0 }),
        };

        const int K = 512, N = 97, B = 5;
        float[] x = Rand(rng, B * K, 0.5f);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc(B * K);
        var gXDS = vk.Alloc(B * (K >> 5) * 8L);

        foreach (var c in cases)
        {
            byte[] w = RandQuant(rng, (long)N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.004f, 0.015f);
            float[] yRef = new float[B * N];
            fixed (byte* pw = w) fixed (float* px = x, py = yRef)
            {
                for (int b = 0; b < B; b++)
                    CpuMatVecFp32(c.Type, pw, px + b * K, py + b * N, K, N);
            }
            var gW = Up(vk, w);
            var gY = vk.Alloc((long)B * N * 4L);
            var kern = vk.LoadEmbedded(c.Kernel, 4, 12, writeBindingMask: 1u << 3);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)B }, (uint)(((B * (K >> 5)) + 31) / 32));
            int groups = (N + 3) / 4;
            vk.Dispatch(kern, vk.MakeSet(kern, gW, gXQ, gXDS, gY), new uint[] { (uint)K, (uint)N, (uint)B },
                (uint)Math.Min(groups, 32768), 1u, (uint)((groups + 32767) / 32768));
            vk.SubmitAndWait();

            AssertQ8Parity(yRef, Down(gY, B * N), 2e-2, 0.15f, c.Kernel);
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void PrismHadamardQ8_MatchesSeparatePrismAndQuant()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4099);

        const int K = 1024, blkSize = 512, rows = 4;
        float[] x = Rand(rng, rows * K, 1.0f);
        float[] signs = new float[K];
        for (int i = 0; i < K; i++) signs[i] = (rng.Next(2) == 0) ? -1f : 1f;

        var gX = Up(vk, x);
        var gS = Up(vk, signs);
        var gRot = vk.Alloc(rows * K * 4L);
        var gQRef = vk.Alloc(rows * K);
        var gDSRef = vk.Alloc(rows * (K >> 5) * 8L);
        var gQFused = vk.Alloc(rows * K);
        var gDSFused = vk.Alloc(rows * (K >> 5) * 8L);

        var kPrism = vk.LoadEmbedded("prism_hadamard_fwd", 3, 28, writeBindingMask: 1u << 2);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kFused = vk.LoadEmbedded("prism_hadamard_q8", 4, 28, writeBindingMask: (1u << 2) | (1u << 3));

        foreach (uint permRep in new[] { 1u, 2u })
        {
            uint permHd = permRep > 1u ? 128u : 0u;
            uint permNk = permRep > 1u ? 4u : 0u;
            uint[] push = { (uint)K, (uint)blkSize, 1u, permHd, permNk, permRep, (uint)rows };

            vk.Begin();
            vk.Dispatch(kPrism, vk.MakeSet(kPrism, gX, gS, gRot), push, (uint)(K / blkSize), (uint)rows);
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gRot, gQRef, gDSRef), new uint[] { (uint)K, (uint)rows }, (uint)(((rows * (K >> 5)) + 31) / 32));
            vk.Dispatch(kFused, vk.MakeSet(kFused, gX, gS, gQFused, gDSFused), push, (uint)(K / blkSize), (uint)rows);
            vk.SubmitAndWait();

            byte[] qRef = new byte[rows * K], qFused = new byte[rows * K];
            fixed (byte* p0 = qRef, p1 = qFused)
            {
                vk.DownloadDeviceBuffer(gQRef, p0, qRef.Length);
                vk.DownloadDeviceBuffer(gQFused, p1, qFused.Length);
            }
            for (int i = 0; i < qRef.Length; i++)
            {
                int diff = Math.Abs((sbyte)qRef[i] - (sbyte)qFused[i]);
                Assert.True(diff <= 1, $"prism_hadamard_q8 byte {i} (permRep={permRep}) mismatch: ref={(sbyte)qRef[i]} fused={(sbyte)qFused[i]}");
            }
            AssertClose(Down(gDSRef, rows * (K >> 5) * 2), Down(gDSFused, rows * (K >> 5) * 2), 1e-4, 1e-4, $"prism_hadamard_q8 DS permRep={permRep}");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void AttnFlashQGate_MatchesAttnDecodeReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4100);

        const int B = 24, startPos = 17, nHeads = 8, nKv = 2, maxSeq = 64, hd = 256;
        float scale = 1f / MathF.Sqrt(hd);
        uint scaleBits = BitConverter.SingleToUInt32Bits(scale);

        float[] q = Rand(rng, B * nHeads * hd, 0.4f);
        float[] gate = Rand(rng, B * nHeads * hd, 0.8f);
        int kvElems = nKv * maxSeq * hd;
        float[] kF = Rand(rng, kvElems, 0.4f);
        float[] vF = Rand(rng, kvElems, 0.4f);
        ushort[] kH = new ushort[kvElems];
        ushort[] vH = new ushort[kvElems];
        for (int i = 0; i < kvElems; i++)
        {
            kH[i] = BitConverter.HalfToUInt16Bits((Half)kF[i]);
            vH[i] = BitConverter.HalfToUInt16Bits((Half)vF[i]);
        }

        var gQ = Up(vk, q);
        var gG = Up(vk, gate);
        var gKF32 = Up(vk, kF);
        var gVF32 = Up(vk, vF);
        var gKF16 = vk.Alloc(kvElems * 2L);
        var gVF16 = vk.Alloc(kvElems * 2L);
        fixed (ushort* pk = kH) gKF16.UploadFrom(pk, kvElems * 2L);
        fixed (ushort* pv = vH) gVF16.UploadFrom(pv, kvElems * 2L);
        var gScores = vk.Alloc((long)B * nHeads * maxSeq * 4L);
        var gOutRef32 = vk.Alloc(q.Length * 4L);
        var gOutFlash32 = vk.Alloc(q.Length * 4L);
        var gOutRef16 = vk.Alloc(q.Length * 4L);
        var gOutFlash16 = vk.Alloc(q.Length * 4L);

        var kDec32 = vk.LoadEmbedded("attn_decode", 6, 20, writeBindingMask: (1u << 4) | (1u << 5));
        var kFlash32 = vk.LoadEmbedded("attn_flash_qgate", 5, 24, writeBindingMask: 1u << 4, requiredSubgroupSize: 32);
        var kDec16 = vk.LoadEmbedded("attn_decode_f16", 6, 20, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
        var kFlash16 = vk.LoadEmbedded("attn_flash_qgate_f16", 5, 24, writeBindingMask: 1u << 4, requiredSubgroupSize: 32);

        vk.Begin();
        vk.Dispatch(kDec32, vk.MakeSet(kDec32, gQ, gG, gKF32, gVF32, gScores, gOutRef32),
            new uint[] { (uint)(startPos + 1), (uint)nHeads, (uint)nKv, (uint)maxSeq, scaleBits }, (uint)nHeads, (uint)B);
        vk.Dispatch(kFlash32, vk.MakeSet(kFlash32, gQ, gG, gKF32, gVF32, gOutFlash32),
            new uint[] { (uint)(startPos + 1), (uint)B, (uint)nHeads, (uint)nKv, (uint)maxSeq, scaleBits }, (uint)nHeads, (uint)((B + 7) / 8));
        vk.Dispatch(kDec16, vk.MakeSet(kDec16, gQ, gG, gKF16, gVF16, gScores, gOutRef16),
            new uint[] { (uint)(startPos + 1), (uint)nHeads, (uint)nKv, (uint)maxSeq, scaleBits }, (uint)nHeads, (uint)B);
        vk.Dispatch(kFlash16, vk.MakeSet(kFlash16, gQ, gG, gKF16, gVF16, gOutFlash16),
            new uint[] { (uint)(startPos + 1), (uint)B, (uint)nHeads, (uint)nKv, (uint)maxSeq, scaleBits }, (uint)nHeads, (uint)((B + 7) / 8));
        vk.SubmitAndWait();

        AssertClose(Down(gOutRef32, q.Length), Down(gOutFlash32, q.Length), 1e-4, 1e-4, "attn_flash_qgate_f32");
        AssertClose(Down(gOutRef16, q.Length), Down(gOutFlash16, q.Length), 1e-4, 1e-4, "attn_flash_qgate_f16");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void GdnRecChunkSnapF16_RoundTripMatchesFp32()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4101);

        const int nK = 4, nV = 8, ch = (2 * nK + nV) * 128, B = 5, snapCount = 4;
        float[] qkv = Rand(rng, B * ch, 0.25f);
        float[] alpha = Rand(rng, B * nV, 0.2f);
        float[] beta = Rand(rng, B * nV, 0.5f);
        float[] dtBias = Rand(rng, nV, 0.2f);
        float[] aW = Rand(rng, nV, 0.1f, -0.05f);
        float[] initSt = Rand(rng, nV * 128 * 128, 0.5f);

        var gQkv = Up(vk, qkv);
        var gAl = Up(vk, alpha);
        var gBe = Up(vk, beta);
        var gDt = Up(vk, dtBias);
        var gAw = Up(vk, aW);

        var gSt32 = Up(vk, initSt);
        var gY32 = vk.Alloc(B * nV * 128 * 4L);
        var gSnap32 = vk.Alloc(snapCount * nV * 128 * 128 * 4L);

        var gSt16 = Up(vk, initSt);
        var gY16 = vk.Alloc(B * nV * 128 * 4L);
        var gSnap16 = vk.Alloc(snapCount * nV * 64 * 128 * 4L);
        var gStRestored = vk.Alloc(nV * 128 * 128 * 4L);

        var kSnap32 = vk.LoadEmbedded("gdn_rec_chunk_snap", 8, 20, writeBindingMask: (1u << 5) | (1u << 6) | (1u << 7));
        var kSnap16 = vk.LoadEmbedded("gdn_rec_chunk_snap_f16", 8, 20, writeBindingMask: (1u << 5) | (1u << 6) | (1u << 7));
        var kRestore16 = vk.LoadEmbedded("gdn_rec_restore_f16", 2, 8, writeBindingMask: 1u << 1);

        vk.Begin();
        vk.Dispatch(kSnap32, vk.MakeSet(kSnap32, gQkv, gAl, gBe, gDt, gAw, gSt32, gY32, gSnap32),
            new uint[] { (uint)nK, (uint)nV, (uint)ch, (uint)B, (uint)snapCount }, (uint)nV, 4u);
        vk.Dispatch(kSnap16, vk.MakeSet(kSnap16, gQkv, gAl, gBe, gDt, gAw, gSt16, gY16, gSnap16),
            new uint[] { (uint)nK, (uint)nV, (uint)ch, (uint)B, (uint)snapCount }, (uint)nV, 4u);
        vk.Dispatch(kRestore16, vk.MakeSet(kRestore16, gSnap16, gStRestored),
            new uint[] { (uint)nV, 2u }, (uint)((nV * 64 * 128 + 255) / 256));
        vk.SubmitAndWait();

        AssertClose(Down(gY32, B * nV * 128), Down(gY16, B * nV * 128), 1e-6, 1e-6, "gdn_rec_chunk_snap_f16 y");
        AssertClose(Down(gSt32, initSt.Length), Down(gSt16, initSt.Length), 1e-6, 1e-6, "gdn_rec_chunk_snap_f16 st");
        float[] snap32All = Down(gSnap32, snapCount * initSt.Length);
        float[] snapSlot2 = new float[initSt.Length];
        Array.Copy(snap32All, 2 * initSt.Length, snapSlot2, 0, initSt.Length);
        AssertClose(snapSlot2, Down(gStRestored, initSt.Length), 5e-3, 5e-3, "gdn_rec_restore_f16 slot=2");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void GqaQ8Kv_MatchesFp16KvWithinQuantTolerance()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(4102);

        const int B = 20, startPos = 12, nQ = 8, nKv = 2, maxSeq = 48, hd = 128;
        float scale = 1f / MathF.Sqrt(hd);
        float eps = 1e-5f, freqBase = 10000f;
        uint epsBits = BitConverter.SingleToUInt32Bits(eps);
        uint freqBits = BitConverter.SingleToUInt32Bits(freqBase);
        uint scaleBits = BitConverter.SingleToUInt32Bits(scale);

        int histB = startPos;
        float[] qHist = Rand(rng, histB * nQ * hd, 0.5f);
        float[] kHist = Rand(rng, histB * nKv * hd, 0.5f);
        float[] vHist = Rand(rng, histB * nKv * hd, 0.5f);
        float[] qCur = Rand(rng, B * nQ * hd, 0.5f);
        float[] kCur = Rand(rng, B * nKv * hd, 0.5f);
        float[] vCur = Rand(rng, B * nKv * hd, 0.5f);
        float[] qNorm = Rand(rng, hd, 0.3f, 1.0f);
        float[] kNorm = Rand(rng, hd, 0.3f, 1.0f);

        var gQNorm = Up(vk, qNorm); var gKNorm = Up(vk, kNorm);
        var gKF16 = vk.Alloc((long)nKv * maxSeq * hd * 2L);
        var gVF16 = vk.Alloc((long)nKv * maxSeq * hd * 2L);
        var gKQ8 = vk.Alloc((long)nKv * maxSeq * (hd / 32) * 36L);
        var gVQ8 = vk.Alloc((long)nKv * maxSeq * (hd / 32) * 36L);

        var kPrep16 = vk.LoadEmbedded("gqa_prep_batch_f16", 8, 44, writeBindingMask: (1u << 5) | (1u << 6) | (1u << 7));
        var kDec16 = vk.LoadEmbedded("gqa_decode_batch_f16", 4, 28, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
        var kPrep8 = vk.LoadEmbedded("gqa_prep_batch_q8", 8, 44, writeBindingMask: (1u << 5) | (1u << 6) | (1u << 7));
        var kDec8 = vk.LoadEmbedded("gqa_decode_batch_q8", 4, 28, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
        var kFlash8 = vk.LoadEmbedded("gqa_flash_prefill_q8", 4, 28, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

        var gQOut16 = vk.Alloc(B * nQ * hd * 4L);
        var gQOut8 = vk.Alloc(B * nQ * hd * 4L);
        var gOut16 = vk.Alloc(B * nQ * hd * 4L);
        var gOutDec8 = vk.Alloc(B * nQ * hd * 4L);
        var gOutFlash8 = vk.Alloc(B * nQ * hd * 4L);
        var gHistQOut = vk.Alloc(histB * nQ * hd * 4L);

        vk.Begin();
        vk.Dispatch(kPrep16, vk.MakeSet(kPrep16, Up(vk, qHist), Up(vk, kHist), Up(vk, vHist), gQNorm, gKNorm, gHistQOut, gKF16, gVF16),
            new uint[] { 0u, (uint)histB, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, (uint)hd, 1u, 1u, epsBits, freqBits },
            (uint)(nQ + 2 * nKv), (uint)histB);
        vk.Dispatch(kPrep8, vk.MakeSet(kPrep8, Up(vk, qHist), Up(vk, kHist), Up(vk, vHist), gQNorm, gKNorm, gHistQOut, gKQ8, gVQ8),
            new uint[] { 0u, (uint)histB, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, (uint)hd, 1u, 1u, epsBits, freqBits },
            (uint)(nQ + 2 * nKv), (uint)histB);

        var gQC = Up(vk, qCur); var gKC = Up(vk, kCur); var gVC = Up(vk, vCur);
        vk.Dispatch(kPrep16, vk.MakeSet(kPrep16, gQC, gKC, gVC, gQNorm, gKNorm, gQOut16, gKF16, gVF16),
            new uint[] { (uint)startPos, (uint)B, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, (uint)hd, 1u, 1u, epsBits, freqBits },
            (uint)(nQ + 2 * nKv), (uint)B);
        vk.Dispatch(kPrep8, vk.MakeSet(kPrep8, gQC, gKC, gVC, gQNorm, gKNorm, gQOut8, gKQ8, gVQ8),
            new uint[] { (uint)startPos, (uint)B, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, (uint)hd, 1u, 1u, epsBits, freqBits },
            (uint)(nQ + 2 * nKv), (uint)B);

        vk.Dispatch(kDec16, vk.MakeSet(kDec16, gQOut16, gKF16, gVF16, gOut16),
            new uint[] { (uint)startPos, (uint)B, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, scaleBits }, (uint)nQ, (uint)((B + 3) / 4));
        vk.Dispatch(kDec8, vk.MakeSet(kDec8, gQOut8, gKQ8, gVQ8, gOutDec8),
            new uint[] { (uint)startPos, (uint)B, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, scaleBits }, (uint)nQ, (uint)((B + 3) / 4));
        vk.Dispatch(kFlash8, vk.MakeSet(kFlash8, gQOut8, gKQ8, gVQ8, gOutFlash8),
            new uint[] { (uint)startPos, (uint)B, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, scaleBits }, (uint)nQ, (uint)((B + 15) / 16));
        vk.SubmitAndWait();

        float[] refOut = Down(gOut16, B * nQ * hd);
        float[] dec8Out = Down(gOutDec8, B * nQ * hd);
        float[] flash8Out = Down(gOutFlash8, B * nQ * hd);
        AssertClose(refOut, dec8Out, 3e-2, 3e-2, "gqa_decode_batch_q8 vs f16");
        AssertClose(dec8Out, flash8Out, 1e-4, 1e-4, "gqa_flash_prefill_q8 vs gqa_decode_batch_q8");

        // Also verify single-token gqa_prep_q8 + gqa_decode_q8 against slot 0 of batch
        int singlePos = startPos + B;
        float[] q1 = Rand(rng, nQ * hd, 0.5f);
        float[] k1 = Rand(rng, nKv * hd, 0.5f);
        float[] v1 = Rand(rng, nKv * hd, 0.5f);
        var kPrepSingle16 = vk.LoadEmbedded("gqa_prep_f16", 8, 40, writeBindingMask: (1u << 5) | (1u << 6) | (1u << 7));
        var kDecSingle16 = vk.LoadEmbedded("gqa_decode_f16", 4, 24, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
        var kPrepSingle8 = vk.LoadEmbedded("gqa_prep_q8", 8, 40, writeBindingMask: (1u << 5) | (1u << 6) | (1u << 7));
        var kDecSingle8 = vk.LoadEmbedded("gqa_decode_q8", 4, 24, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
        var gQ1Out16 = vk.Alloc(nQ * hd * 4L); var gQ1Out8 = vk.Alloc(nQ * hd * 4L);
        var gOut1_16 = vk.Alloc(nQ * hd * 4L); var gOut1_8 = vk.Alloc(nQ * hd * 4L);
        var gQ1 = Up(vk, q1); var gK1 = Up(vk, k1); var gV1 = Up(vk, v1);

        vk.Begin();
        vk.Dispatch(kPrepSingle16, vk.MakeSet(kPrepSingle16, gQ1, gK1, gV1, gQNorm, gKNorm, gQ1Out16, gKF16, gVF16),
            new uint[] { (uint)singlePos, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, (uint)hd, 1u, 1u, epsBits, freqBits }, (uint)(nQ + 2 * nKv));
        vk.Dispatch(kPrepSingle8, vk.MakeSet(kPrepSingle8, gQ1, gK1, gV1, gQNorm, gKNorm, gQ1Out8, gKQ8, gVQ8),
            new uint[] { (uint)singlePos, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, (uint)hd, 1u, 1u, epsBits, freqBits }, (uint)(nQ + 2 * nKv));
        vk.Dispatch(kDecSingle16, vk.MakeSet(kDecSingle16, gQ1Out16, gKF16, gVF16, gOut1_16),
            new uint[] { (uint)(singlePos + 1), (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, scaleBits }, (uint)nQ);
        vk.Dispatch(kDecSingle8, vk.MakeSet(kDecSingle8, gQ1Out8, gKQ8, gVQ8, gOut1_8),
            new uint[] { (uint)(singlePos + 1), (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, scaleBits }, (uint)nQ);
        vk.SubmitAndWait();

        AssertClose(Down(gOut1_16, nQ * hd), Down(gOut1_8, nQ * hd), 3e-2, 3e-2, "gqa_decode_q8 vs f16");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Wave5_QmvR2_DenseAndMoe_MatchCpuReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(5101);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        const int K = 512, N = 132; // N=132 exercises both full 8-row tiles and partial 4-row tail
        float[] x = Rand(rng, K, 0.5f);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc(K);
        var gXDS = vk.Alloc((K >> 5) * 8L);

        var denseCases = new (string Kern, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatvec_q8_r2_q0", GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatvec_q8_r2_q1", GgufType.Q5_K, 256, 176, new[] { 0, 2 }),
            ("qmatvec_q8_r2_q2", GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatvec_q8_r2_q3", GgufType.Q8_0, 32, 34, new[] { 0 }),
            ("qmatvec_q8_r2_q9", GgufType.Q4_0, 32, 18, new[] { 0 }),
            ("qmatvec_q8_r2_q12", GgufType.GgmlQ2_0, 64, 18, new[] { 0 }),
        };

        foreach (var c in denseCases)
        {
            byte[] w = RandQuant(rng, (long)N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            float[] yCpu = new float[N];
            fixed (byte* pw = w) fixed (float* px = x, py = yCpu)
                CpuMatVecFp32(c.Type, pw, px, py, K, N);

            var kR2 = vk.LoadEmbedded(c.Kern, 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            var gW = Up(vk, w);
            var gY = vk.Alloc(N * 4L);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, 1u }, (uint)(((K >> 5) + 31) / 32));
            vk.Dispatch(kR2, vk.MakeSet(kR2, gW, gXQ, gXDS, gY), new uint[] { (uint)K, (uint)N }, (uint)((N + 7) / 8));
            vk.SubmitAndWait();

            AssertQ8Parity(yCpu, Down(gY, N), 2e-2, 0.15f, c.Kern);
        }

        const int E = 4, topK = 3;
        int[] expIdx = new[] { 2, 0, 3 };
        var gIdx = vk.Alloc(topK * 4L);
        fixed (int* pIdx = expIdx) gIdx.UploadFrom(pIdx, topK * 4L);

        foreach (int xStride in new[] { 0, K })
        {
            int xCount = xStride == 0 ? K : topK * K;
            float[] xMoe = Rand(rng, xCount, 0.5f);
            var gXMoe = Up(vk, xMoe);
            var gXQMoe = vk.Alloc(xCount);
            var gXDSMoe = vk.Alloc((xCount >> 5) * 8L);

            foreach (var mc in new[] { denseCases[0], denseCases[2], denseCases[3] })
            {
                string moeKern = mc.Kern.Replace("qmatvec_q8_r2", "qmatvec_moe_q8_r2", StringComparison.Ordinal);
                long sliceBytes = (long)N * (K / mc.BlockElems) * mc.BlockBytes;
                byte[] w = RandQuant(rng, (long)E * N * (K / mc.BlockElems), mc.BlockBytes, mc.Halves, 0.002f, 0.006f);
                float[] yCpu = new float[topK * N];
                fixed (byte* pw = w) fixed (float* px = xMoe, py = yCpu)
                    for (int k = 0; k < topK; k++)
                        CpuMatVecFp32(mc.Type, pw + expIdx[k] * sliceBytes, px + k * xStride, py + k * N, K, N);

                var kMoeR2 = vk.LoadEmbedded(moeKern, 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                var gW = Up(vk, w);
                var gY = vk.Alloc((long)topK * N * 4L);

                vk.Begin();
                vk.Dispatch(kQuant, vk.MakeSet(kQuant, gXMoe, gXQMoe, gXDSMoe), new uint[] { (uint)K, (uint)(xStride == 0 ? 1 : topK) }, (uint)(((xCount >> 5) + 31) / 32));
                vk.Dispatch(kMoeR2, vk.MakeSet(kMoeR2, gW, gXQMoe, gXDSMoe, gY, gIdx),
                    new uint[] { (uint)K, (uint)N, (uint)sliceBytes, (uint)xStride }, (uint)((N + 7) / 8), (uint)topK);
                vk.SubmitAndWait();

                AssertQ8Parity(yCpu, Down(gY, topK * N), 2e-2, 0.15f, $"{moeKern} xStride={xStride}");
            }
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Wave5_QmvGuSwigluQ8_DenseAndMoe_MatchReferencePipeline()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(5102);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kSwiQ8 = vk.LoadEmbedded("swiglu_q8", 4, 4, writeBindingMask: (1u << 2) | (1u << 3));

        const int K = 512, N = 128, OutN = 96;
        float[] x = Rand(rng, K, 0.5f);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc(K);
        var gXDS = vk.Alloc((K >> 5) * 8L);

        var denseCases = new (int Qi, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            (0, GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            (1, GgufType.Q5_K, 256, 176, new[] { 0, 2 }),
            (2, GgufType.Q6_K, 256, 210, new[] { 208 }),
            (3, GgufType.Q8_0, 32, 34, new[] { 0 }),
        };

        foreach (var c in denseCases)
        {
            byte[] wg = RandQuant(rng, (long)N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            byte[] wu = RandQuant(rng, (long)N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            byte[] wd = RandQuant(rng, (long)OutN * (N / 32), 34, new[] { 0 }, 0.002f, 0.006f);

            var kR2 = vk.LoadEmbedded($"qmatvec_q8_r2_q{c.Qi}", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            var kGuQ8 = vk.LoadEmbedded($"qmatvec_q8_gu_swiglu_q8_q{c.Qi}", 6, 8, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
            var kDown = vk.LoadEmbedded("qmatvec_q8_r2_q3", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

            var gWg = Up(vk, wg); var gWu = Up(vk, wu); var gWd = Up(vk, wd);
            var gGate = vk.Alloc(N * 4L); var gUp = vk.Alloc(N * 4L);
            var gActRefQ = vk.Alloc(N); var gActRefDS = vk.Alloc((N >> 5) * 8L);
            var gActFusedQ = vk.Alloc(N); var gActFusedDS = vk.Alloc((N >> 5) * 8L);
            var gYRef = vk.Alloc(OutN * 4L); var gYFused = vk.Alloc(OutN * 4L);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, 1u }, (uint)(((K >> 5) + 31) / 32));
            vk.Dispatch(kR2, vk.MakeSet(kR2, gWg, gXQ, gXDS, gGate), new uint[] { (uint)K, (uint)N }, (uint)(N / 8));
            vk.Dispatch(kR2, vk.MakeSet(kR2, gWu, gXQ, gXDS, gUp), new uint[] { (uint)K, (uint)N }, (uint)(N / 8));
            vk.Dispatch(kSwiQ8, vk.MakeSet(kSwiQ8, gGate, gUp, gActRefQ, gActRefDS), new uint[] { (uint)N }, (uint)(((N >> 5) + 31) / 32));
            vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gActRefQ, gActRefDS, gYRef), new uint[] { (uint)N, (uint)OutN }, (uint)(OutN / 8));

            vk.Dispatch(kGuQ8, vk.MakeSet(kGuQ8, gWg, gWu, gXQ, gXDS, gActFusedQ, gActFusedDS), new uint[] { (uint)K, (uint)N }, (uint)(N / 32));
            vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gActFusedQ, gActFusedDS, gYFused), new uint[] { (uint)N, (uint)OutN }, (uint)(OutN / 8));
            vk.SubmitAndWait();

            AssertClose(Down(gYRef, OutN), Down(gYFused, OutN), 5e-3, 1e-2, $"qmatvec_q8_gu_swiglu_q8_q{c.Qi}");
        }

        const int E = 4, topK = 3;
        int[] expIdx = new[] { 1, 3, 0 };
        var gIdx = vk.Alloc(topK * 4L);
        fixed (int* pIdx = expIdx) gIdx.UploadFrom(pIdx, topK * 4L);
        var kSwiF32 = vk.LoadEmbedded("elementwise_swiglu", 3, 4, writeBindingMask: 1u << 2);

        foreach (int qi in new[] { 0, 2, 3 })
        {
            var mc = denseCases[qi];
            long guSlice = (long)N * (K / mc.BlockElems) * mc.BlockBytes;
            long dnSlice = (long)OutN * (N / 32) * 34L;
            byte[] wg = RandQuant(rng, (long)E * N * (K / mc.BlockElems), mc.BlockBytes, mc.Halves, 0.002f, 0.006f);
            byte[] wu = RandQuant(rng, (long)E * N * (K / mc.BlockElems), mc.BlockBytes, mc.Halves, 0.002f, 0.006f);
            byte[] wd = RandQuant(rng, (long)E * OutN * (N / 32), 34, new[] { 0 }, 0.002f, 0.006f);

            var kMoeR2 = vk.LoadEmbedded($"qmatvec_moe_q8_r2_q{qi}", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            var kMoeGuQ8 = vk.LoadEmbedded($"qmatvec_moe_q8_gu_swiglu_q8_q{qi}", 7, 12, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
            var kMoeDown = vk.LoadEmbedded("qmatvec_moe_q8_r2_q3", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

            var gWg = Up(vk, wg); var gWu = Up(vk, wu); var gWd = Up(vk, wd);
            var gGate = vk.Alloc((long)topK * N * 4L); var gUp = vk.Alloc((long)topK * N * 4L); var gAct = vk.Alloc((long)topK * N * 4L);
            var gActRefQ = vk.Alloc((long)topK * N); var gActRefDS = vk.Alloc((long)topK * (N >> 5) * 8L);
            var gActFusedQ = vk.Alloc((long)topK * N); var gActFusedDS = vk.Alloc((long)topK * (N >> 5) * 8L);
            var gYRef = vk.Alloc((long)topK * OutN * 4L); var gYFused = vk.Alloc((long)topK * OutN * 4L);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, 1u }, (uint)(((K >> 5) + 31) / 32));
            vk.Dispatch(kMoeR2, vk.MakeSet(kMoeR2, gWg, gXQ, gXDS, gGate, gIdx), new uint[] { (uint)K, (uint)N, (uint)guSlice, 0u }, (uint)(N / 8), (uint)topK);
            vk.Dispatch(kMoeR2, vk.MakeSet(kMoeR2, gWu, gXQ, gXDS, gUp, gIdx), new uint[] { (uint)K, (uint)N, (uint)guSlice, 0u }, (uint)(N / 8), (uint)topK);
            vk.Dispatch(kSwiF32, vk.MakeSet(kSwiF32, gGate, gUp, gAct), new uint[] { (uint)(topK * N) }, (uint)((topK * N + 255) / 256));
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gAct, gActRefQ, gActRefDS), new uint[] { (uint)N, (uint)topK }, (uint)(((topK * (N >> 5)) + 31) / 32));
            vk.Dispatch(kMoeDown, vk.MakeSet(kMoeDown, gWd, gActRefQ, gActRefDS, gYRef, gIdx), new uint[] { (uint)N, (uint)OutN, (uint)dnSlice, (uint)N }, (uint)(OutN / 8), (uint)topK);

            vk.Dispatch(kMoeGuQ8, vk.MakeSet(kMoeGuQ8, gWg, gWu, gXQ, gXDS, gActFusedQ, gActFusedDS, gIdx), new uint[] { (uint)K, (uint)N, (uint)guSlice }, (uint)(N / 32), (uint)topK);
            vk.Dispatch(kMoeDown, vk.MakeSet(kMoeDown, gWd, gActFusedQ, gActFusedDS, gYFused, gIdx), new uint[] { (uint)N, (uint)OutN, (uint)dnSlice, (uint)N }, (uint)(OutN / 8), (uint)topK);
            vk.SubmitAndWait();

            AssertClose(Down(gYRef, topK * OutN), Down(gYFused, topK * OutN), 5e-3, 1e-2, $"qmatvec_moe_q8_gu_swiglu_q8_q{qi}");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Wave5_MoeDp4aGuSwiglu32_And_SubgroupTopkCombine_MatchReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(5103);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        // 1. qmatmat_moe_dp4a_gu_swiglu_32 (BMOE=32 across >20 pairs/group)
        const int K = 512, N = 132, E = 4, totalToks = 36;
        int[] expCounts = new[] { 37, 29, 34 }; // totalPairs = 100, crosses 32-pair tile boundary
        int totalPairs = 100;
        int[] sortedPairs = new int[totalPairs], sortedToks = new int[totalPairs];
        int[] groupExpert = new[] { 2, 0, 3 }, groupStart = new int[3], groupCount = new int[3], groupMeta = new[] { 3, 0, 0, 0 };
        int pos = 0;
        for (int g = 0; g < expCounts.Length; g++)
        {
            groupStart[g] = pos;
            groupCount[g] = expCounts[g];
            for (int i = 0; i < expCounts[g]; i++)
            {
                sortedPairs[pos] = pos;
                sortedToks[pos] = (pos * 7 + 3) % totalToks;
                pos++;
            }
        }
        static VulkanCompute.GBuf UpI32(VulkanCompute v, int[] d)
        {
            var g = v.Alloc(d.Length * 4L);
            fixed (int* p = d) g.UploadFrom(p, d.Length * 4L);
            return g;
        }
        float[] x = Rand(rng, totalToks * K, 0.5f);
        var gX = Up(vk, x); var gXQ = vk.Alloc((long)totalToks * K); var gXDS = vk.Alloc((long)totalToks * (K >> 5) * 8L);
        var gSp = UpI32(vk, sortedPairs); var gSt = UpI32(vk, sortedToks);
        var gGe = UpI32(vk, groupExpert); var gGs = UpI32(vk, groupStart); var gGc = UpI32(vk, groupCount); var gGm = UpI32(vk, groupMeta);

        foreach (var c in new (string Kern, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            ("qmatmat_moe_dp4a_gu_swiglu_32_q0", GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            ("qmatmat_moe_dp4a_gu_swiglu_32_q2", GgufType.Q6_K, 256, 210, new[] { 208 }),
            ("qmatmat_moe_dp4a_gu_swiglu_32_q3", GgufType.Q8_0, 32, 34, new[] { 0 }),
        })
        {
            long sliceBytes = (long)N * (K / c.BlockElems) * c.BlockBytes;
            byte[] wg = RandQuant(rng, (long)E * N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            byte[] wu = RandQuant(rng, (long)E * N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            float[] yCpu = new float[totalPairs * N], gateTmp = new float[N], upTmp = new float[N];
            fixed (byte* pwg = wg, pwu = wu) fixed (float* px = x, py = yCpu, pg = gateTmp, pu = upTmp)
            {
                for (int g = 0; g < expCounts.Length; g++)
                {
                    int ex = groupExpert[g];
                    for (int i = 0; i < expCounts[g]; i++)
                    {
                        int si = groupStart[g] + i, p = sortedPairs[si], srcTok = sortedToks[si];
                        CpuMatVecFp32(c.Type, pwg + ex * sliceBytes, px + srcTok * K, pg, K, N);
                        CpuMatVecFp32(c.Type, pwu + ex * sliceBytes, px + srcTok * K, pu, K, N);
                        for (int r = 0; r < N; r++)
                        {
                            float gv = pg[r];
                            py[p * N + r] = (gv / (1f + MathF.Exp(-gv))) * pu[r];
                        }
                    }
                }
            }

            var kGu32 = vk.LoadEmbedded(c.Kern, 11, 16, writeBindingMask: 1u << 4, requiredSubgroupSize: 32);
            var gY = vk.Alloc((long)totalPairs * N * 4L);
            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)totalToks }, (uint)(((totalToks * (K >> 5)) + 31) / 32));
            vk.Dispatch(kGu32, vk.MakeSet(kGu32, Up(vk, wg), Up(vk, wu), gXQ, gXDS, gY, gSp, gSt, gGe, gGs, gGc, gGm),
                new uint[] { (uint)K, (uint)N, (uint)sliceBytes, 0u }, (uint)((N + 63) / 64), (uint)expCounts.Length, 1u);
            vk.SubmitAndWait();
            AssertQ8Parity(yCpu, Down(gY, totalPairs * N), 3e-2, 0.25f, c.Kern);
        }

        // 2. Subgroup moe_topk + multi-WG / subgroup moe_combine
        var kTopk = vk.LoadEmbedded("moe_topk", 3, 12, writeBindingMask: (1u << 1) | (1u << 2));
        var kComb = vk.LoadEmbedded("moe_combine", 6, 12, writeBindingMask: 1u << 0);
        const int numExp = 128, topK = 8, dim = 640;
        float[] logits = Rand(rng, numExp, 1.5f);
        for (int normFlag = 0; normFlag <= 1; normFlag++)
        {
            double maxLog = logits.Max();
            double[] probs = new double[numExp];
            double sumP = 0;
            for (int i = 0; i < numExp; i++) { probs[i] = Math.Exp(logits[i] - maxLog); sumP += probs[i]; }
            for (int i = 0; i < numExp; i++) probs[i] /= sumP;
            var order = Enumerable.Range(0, numExp).OrderByDescending(i => probs[i]).Take(topK).ToArray();
            float[] twCpu = order.Select(i => (float)probs[i]).ToArray();
            if (normFlag != 0)
            {
                float twSum = twCpu.Sum();
                for (int k = 0; k < topK; k++) twCpu[k] /= twSum;
            }

            var gIdx = vk.Alloc(topK * 4L);
            var gTw = vk.Alloc(topK * 4L);
            vk.Begin();
            vk.Dispatch(kTopk, vk.MakeSet(kTopk, Up(vk, logits), gIdx, gTw), new uint[] { (uint)numExp, (uint)topK, (uint)normFlag }, 1u);
            vk.SubmitAndWait();

            int[] idxGpu = new int[topK];
            fixed (int* p = idxGpu) gIdx.DownloadTo(p, topK * 4L);
            Assert.Equal(order, idxGpu);
            AssertClose(twCpu, Down(gTw, topK), 1e-5, 1e-4, $"moe_topk norm={normFlag}");
        }

        foreach (int hasGate in new[] { 0, 1 })
        {
            float[] xInit = Rand(rng, dim, 0.5f), nx = Rand(rng, dim, 0.5f), gw = Rand(rng, dim, 0.2f);
            float[] down = Rand(rng, topK * dim, 0.5f), tw = Rand(rng, topK, 0.3f, 0.5f), sdown = Rand(rng, dim, 0.5f);
            float[] xCpu = (float[])xInit.Clone();
            float gate = 1f;
            if (hasGate != 0)
            {
                double dot = 0;
                for (int i = 0; i < dim; i++) dot += nx[i] * gw[i];
                gate = (float)(1.0 / (1.0 + Math.Exp(-dot)));
            }
            for (int d = 0; d < dim; d++)
            {
                float acc = gate * sdown[d];
                for (int k = 0; k < topK; k++) acc += tw[k] * down[k * dim + d];
                xCpu[d] += acc;
            }

            var gXComb = Up(vk, xInit);
            uint gx = hasGate != 0 ? 1u : (uint)((dim + 255) / 256);
            vk.Begin();
            vk.Dispatch(kComb, vk.MakeSet(kComb, gXComb, Up(vk, nx), Up(vk, gw), Up(vk, down), Up(vk, tw), Up(vk, sdown)),
                new uint[] { (uint)dim, (uint)topK, (uint)hasGate }, gx);
            vk.SubmitAndWait();

            AssertClose(xCpu, Down(gXComb, dim), 1e-4, 1e-4, $"moe_combine hasGate={hasGate}");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Wave8_QmvR2AndGuSwigluQ8_NonMultipleOf4Blocks_MatchReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(8101);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kSwiQ8 = vk.LoadEmbedded("swiglu_q8", 4, 4, writeBindingMask: (1u << 2) | (1u << 3));

        const int K = 2560, N = 128, OutN = 96; // nb=10 superblocks (non-multiple-of-4)
        float[] x = Rand(rng, K, 0.4f);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc(K);
        var gXDS = vk.Alloc((K >> 5) * 8L);

        var cases = new (int Qi, GgufType Type, int BlockBytes)[]
        {
            (0, GgufType.Q4_K, 144),
            (1, GgufType.Q5_K, 176),
        };

        foreach (var c in cases)
        {
            byte[] wg = RandQuant(rng, (long)N * (K / 256), c.BlockBytes, new[] { 0, 2 }, 0.002f, 0.006f);
            byte[] wu = RandQuant(rng, (long)N * (K / 256), c.BlockBytes, new[] { 0, 2 }, 0.002f, 0.006f);
            byte[] wd = RandQuant(rng, (long)OutN * (N / 32), 34, new[] { 0 }, 0.002f, 0.006f);

            float[] gateCpu = new float[N];
            fixed (byte* pwg = wg) fixed (float* px = x, pg = gateCpu)
                CpuMatVecFp32(c.Type, pwg, px, pg, K, N);

            var kR2 = vk.LoadEmbedded($"qmatvec_q8_r2_q{c.Qi}", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            var kGuQ8 = vk.LoadEmbedded($"qmatvec_q8_gu_swiglu_q8_q{c.Qi}", 6, 8, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
            var kDown = vk.LoadEmbedded("qmatvec_q8_r2_q3", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

            var gWg = Up(vk, wg); var gWu = Up(vk, wu); var gWd = Up(vk, wd);
            var gGate = vk.Alloc(N * 4L); var gUp = vk.Alloc(N * 4L);
            var gActRefQ = vk.Alloc(N); var gActRefDS = vk.Alloc((N >> 5) * 8L);
            var gActFusedQ = vk.Alloc(N); var gActFusedDS = vk.Alloc((N >> 5) * 8L);
            var gYRef = vk.Alloc(OutN * 4L); var gYFused = vk.Alloc(OutN * 4L);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, 1u }, (uint)(((K >> 5) + 31) / 32));
            vk.Dispatch(kR2, vk.MakeSet(kR2, gWg, gXQ, gXDS, gGate), new uint[] { (uint)K, (uint)N }, (uint)(N / 8));
            vk.Dispatch(kR2, vk.MakeSet(kR2, gWu, gXQ, gXDS, gUp), new uint[] { (uint)K, (uint)N }, (uint)(N / 8));
            vk.Dispatch(kSwiQ8, vk.MakeSet(kSwiQ8, gGate, gUp, gActRefQ, gActRefDS), new uint[] { (uint)N }, (uint)(((N >> 5) + 31) / 32));
            vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gActRefQ, gActRefDS, gYRef), new uint[] { (uint)N, (uint)OutN }, (uint)(OutN / 8));

            vk.Dispatch(kGuQ8, vk.MakeSet(kGuQ8, gWg, gWu, gXQ, gXDS, gActFusedQ, gActFusedDS), new uint[] { (uint)K, (uint)N }, (uint)(N / 32));
            vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gActFusedQ, gActFusedDS, gYFused), new uint[] { (uint)N, (uint)OutN }, (uint)(OutN / 8));
            vk.SubmitAndWait();

            AssertQ8Parity(gateCpu, Down(gGate, N), 2e-2, 0.25f, $"wave8 r2 K=2560 q{c.Qi}");
            AssertClose(Down(gYRef, OutN), Down(gYFused, OutN), 5e-3, 1e-2, $"wave8 gu_swiglu_q8 K=2560 q{c.Qi}");
        }

        const int E = 4, topK = 3;
        int[] expIdx = new[] { 2, 1, 3 };
        var gIdx = vk.Alloc(topK * 4L);
        fixed (int* pIdx = expIdx) gIdx.UploadFrom(pIdx, topK * 4L);
        var kSwiF32 = vk.LoadEmbedded("elementwise_swiglu", 3, 4, writeBindingMask: 1u << 2);

        foreach (var c in cases)
        {
            long guSlice = (long)N * (K / 256) * c.BlockBytes;
            long dnSlice = (long)OutN * (N / 32) * 34L;
            byte[] wg = RandQuant(rng, (long)E * N * (K / 256), c.BlockBytes, new[] { 0, 2 }, 0.002f, 0.006f);
            byte[] wu = RandQuant(rng, (long)E * N * (K / 256), c.BlockBytes, new[] { 0, 2 }, 0.002f, 0.006f);
            byte[] wd = RandQuant(rng, (long)E * OutN * (N / 32), 34, new[] { 0 }, 0.002f, 0.006f);

            var kMoeR2 = vk.LoadEmbedded($"qmatvec_moe_q8_r2_q{c.Qi}", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            var kMoeGuQ8 = vk.LoadEmbedded($"qmatvec_moe_q8_gu_swiglu_q8_q{c.Qi}", 7, 12, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
            var kMoeDown = vk.LoadEmbedded("qmatvec_moe_q8_r2_q3", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

            var gWg = Up(vk, wg); var gWu = Up(vk, wu); var gWd = Up(vk, wd);
            var gGate = vk.Alloc((long)topK * N * 4L); var gUp = vk.Alloc((long)topK * N * 4L); var gAct = vk.Alloc((long)topK * N * 4L);
            var gActRefQ = vk.Alloc((long)topK * N); var gActRefDS = vk.Alloc((long)topK * (N >> 5) * 8L);
            var gActFusedQ = vk.Alloc((long)topK * N); var gActFusedDS = vk.Alloc((long)topK * (N >> 5) * 8L);
            var gYRef = vk.Alloc((long)topK * OutN * 4L); var gYFused = vk.Alloc((long)topK * OutN * 4L);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, 1u }, (uint)(((K >> 5) + 31) / 32));
            vk.Dispatch(kMoeR2, vk.MakeSet(kMoeR2, gWg, gXQ, gXDS, gGate, gIdx), new uint[] { (uint)K, (uint)N, (uint)guSlice, 0u }, (uint)(N / 8), (uint)topK);
            vk.Dispatch(kMoeR2, vk.MakeSet(kMoeR2, gWu, gXQ, gXDS, gUp, gIdx), new uint[] { (uint)K, (uint)N, (uint)guSlice, 0u }, (uint)(N / 8), (uint)topK);
            vk.Dispatch(kSwiF32, vk.MakeSet(kSwiF32, gGate, gUp, gAct), new uint[] { (uint)(topK * N) }, (uint)((topK * N + 255) / 256));
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gAct, gActRefQ, gActRefDS), new uint[] { (uint)N, (uint)topK }, (uint)(((topK * (N >> 5)) + 31) / 32));
            vk.Dispatch(kMoeDown, vk.MakeSet(kMoeDown, gWd, gActRefQ, gActRefDS, gYRef, gIdx), new uint[] { (uint)N, (uint)OutN, (uint)dnSlice, (uint)N }, (uint)(OutN / 8), (uint)topK);

            vk.Dispatch(kMoeGuQ8, vk.MakeSet(kMoeGuQ8, gWg, gWu, gXQ, gXDS, gActFusedQ, gActFusedDS, gIdx), new uint[] { (uint)K, (uint)N, (uint)guSlice }, (uint)(N / 32), (uint)topK);
            vk.Dispatch(kMoeDown, vk.MakeSet(kMoeDown, gWd, gActFusedQ, gActFusedDS, gYFused, gIdx), new uint[] { (uint)N, (uint)OutN, (uint)dnSlice, (uint)N }, (uint)(OutN / 8), (uint)topK);
            vk.SubmitAndWait();

            AssertClose(Down(gYRef, topK * OutN), Down(gYFused, topK * OutN), 5e-3, 1e-2, $"wave8 moe gu_swiglu_q8 K=2560 q{c.Qi}");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Wave8_GqaDecodeF16Q8_MatchesUnfusedGqaPlusQuantQ8()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(8102);

        const int nQ = 32, nKv = 8, hd = 128, seqLen = 73, maxSeq = 128, E = 256;
        int qDim = nQ * hd;
        float[] qOut = Rand(rng, qDim, 0.6f);
        float[] kRaw = Rand(rng, nKv * maxSeq * hd, 0.4f);
        float[] vRaw = Rand(rng, nKv * maxSeq * hd, 0.4f);
        Half[] kF16 = kRaw.Select(f => (Half)f).ToArray();
        Half[] vF16 = vRaw.Select(f => (Half)f).ToArray();
        byte[] wd = RandQuant(rng, (long)E * (qDim / 32), 34, new[] { 0 }, 0.002f, 0.006f);

        var kDecF16 = vk.LoadEmbedded("gqa_decode_f16", 4, 24, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kDecF16Q8 = vk.LoadEmbedded("gqa_decode_f16_q8", 5, 24, writeBindingMask: (1u << 3) | (1u << 4), requiredSubgroupSize: 32);
        var kDecF16Q8_4h = vk.LoadEmbedded("gqa_decode_f16_q8_4h", 5, 24, writeBindingMask: (1u << 3) | (1u << 4), requiredSubgroupSize: 32);
        var kR2 = vk.LoadEmbedded("qmatvec_q8_r2_q3", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

        var gQOut = Up(vk, qOut);
        var gKF16 = vk.Alloc(kF16.Length * 2L);
        var gVF16 = vk.Alloc(vF16.Length * 2L);
        fixed (Half* pk = kF16, pv = vF16)
        {
            gKF16.UploadFrom(pk, kF16.Length * 2L);
            gVF16.UploadFrom(pv, vF16.Length * 2L);
        }
        var gWd = Up(vk, wd);
        var gAttnOut = vk.Alloc(qDim * 4L);
        var gRefQ = vk.Alloc(qDim); var gRefDS = vk.Alloc((qDim >> 5) * 8L);
        var gFusedQ = vk.Alloc(qDim); var gFusedDS = vk.Alloc((qDim >> 5) * 8L);
        var gFused4Q = vk.Alloc(qDim); var gFused4DS = vk.Alloc((qDim >> 5) * 8L);
        var gYRef = vk.Alloc(E * 4L); var gYFused = vk.Alloc(E * 4L); var gYFused4 = vk.Alloc(E * 4L);

        uint scaleBits = VulkanCompute.F(1.0f / MathF.Sqrt(hd));
        vk.Begin();
        vk.Dispatch(kDecF16, vk.MakeSet(kDecF16, gQOut, gKF16, gVF16, gAttnOut),
            new uint[] { (uint)seqLen, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, scaleBits }, (uint)nQ);
        vk.Dispatch(kQuant, vk.MakeSet(kQuant, gAttnOut, gRefQ, gRefDS), new uint[] { (uint)qDim, 1u }, (uint)(((qDim >> 5) + 31) / 32));
        vk.Dispatch(kR2, vk.MakeSet(kR2, gWd, gRefQ, gRefDS, gYRef), new uint[] { (uint)qDim, (uint)E }, (uint)(E / 8));

        vk.Dispatch(kDecF16Q8, vk.MakeSet(kDecF16Q8, gQOut, gKF16, gVF16, gFusedQ, gFusedDS),
            new uint[] { (uint)seqLen, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, scaleBits }, (uint)(nQ / 2));
        vk.Dispatch(kR2, vk.MakeSet(kR2, gWd, gFusedQ, gFusedDS, gYFused), new uint[] { (uint)qDim, (uint)E }, (uint)(E / 8));

        vk.Dispatch(kDecF16Q8_4h, vk.MakeSet(kDecF16Q8_4h, gQOut, gKF16, gVF16, gFused4Q, gFused4DS),
            new uint[] { (uint)seqLen, (uint)nQ, (uint)nKv, (uint)maxSeq, (uint)hd, scaleBits }, (uint)(nQ / 4));
        vk.Dispatch(kR2, vk.MakeSet(kR2, gWd, gFused4Q, gFused4DS, gYFused4), new uint[] { (uint)qDim, (uint)E }, (uint)(E / 8));
        vk.SubmitAndWait();

        var expectedY = Down(gYRef, E);
        AssertClose(expectedY, Down(gYFused, E), 1e-3, 1e-3, "gqa_decode_f16_q8");
        AssertClose(expectedY, Down(gYFused4, E), 1e-3, 1e-3, "gqa_decode_f16_q8_4h");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Wave11_MoeCombineRmsNormQ8_MatchesUnfusedReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        using var vk = new VulkanCompute(ctx);
        const int dim = 2048;
        const int topK = 8;
        var rng = new Random(1101);

        var xInit = Rand(rng, dim, 0.5f);
        var down = Rand(rng, topK * dim, 0.4f);
        var sdown = Rand(rng, dim, 0.3f);
        var wt = Rand(rng, dim, 1.0f);
        var tw = new float[topK];
        float twSum = 0f;
        for (int i = 0; i < topK; i++)
        {
            tw[i] = 0.05f + (float)rng.NextDouble();
            twSum += tw[i];
        }
        for (int i = 0; i < topK; i++) tw[i] /= twSum;

        var gXRef = Up(vk, xInit);
        var gXFus = Up(vk, xInit);
        var gZero = Up(vk, new float[dim]);
        var gD = Up(vk, down);
        var gTW = Up(vk, tw);
        var gSD = Up(vk, sdown);
        var gWt = Up(vk, wt);
        var gYRef = vk.Alloc(dim * 4L);
        var gYFus = vk.Alloc(dim * 4L);
        var gQRef = vk.Alloc(dim);
        var gQFus = vk.Alloc(dim);
        var gDSRef = vk.Alloc((dim >> 5) * 8L);
        var gDSFus = vk.Alloc((dim >> 5) * 8L);

        var kComb = vk.LoadEmbedded("moe_combine", 6, 12, writeBindingMask: 1u << 0);
        var kRms = vk.LoadEmbedded("rmsnorm", 3, 12, writeBindingMask: 1u << 2);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kFused = vk.LoadEmbedded("moe_combine_rmsnorm_q8", 8, 12, writeBindingMask: (1u << 0) | (1u << 5) | (1u << 6) | (1u << 7));

        uint epsBits = VulkanCompute.F(1e-5f);
        vk.Begin();
        vk.Dispatch(kComb, vk.MakeSet(kComb, gXRef, gZero, gZero, gD, gTW, gSD),
            new uint[] { (uint)dim, (uint)topK, 0u }, (uint)((dim + 255) / 256));
        vk.Dispatch(kRms, vk.MakeSet(kRms, gXRef, gWt, gYRef),
            new uint[] { (uint)dim, 1u, epsBits }, 1u);
        vk.Dispatch(kQuant, vk.MakeSet(kQuant, gYRef, gQRef, gDSRef),
            new uint[] { (uint)dim, 1u }, (uint)(((dim >> 5) + 31) / 32));

        vk.Dispatch(kFused, vk.MakeSet(kFused, gXFus, gD, gTW, gSD, gWt, gYFus, gQFus, gDSFus),
            new uint[] { (uint)dim, (uint)topK, epsBits }, 1u);
        vk.SubmitAndWait();

        AssertClose(Down(gXRef, dim), Down(gXFus, dim), 1e-5, 1e-5, "moe_combine_rmsnorm_q8 X");
        AssertClose(Down(gYRef, dim), Down(gYFus, dim), 1e-4, 1e-4, "moe_combine_rmsnorm_q8 Y");
        AssertClose(Down(gDSRef, (dim >> 5) * 2), Down(gDSFus, (dim >> 5) * 2), 1e-4, 1e-4, "moe_combine_rmsnorm_q8 DS");
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Wave8_DenseDp4aGuSwigluQ8_And_MoeDp4aGuSwigluQ8_MatchUnfusedReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(8103);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kSwiQ8 = vk.LoadEmbedded("swiglu_q8", 4, 4, writeBindingMask: (1u << 2) | (1u << 3));

        const int B = 67, K = 512, N = 128, OutN = 96;
        float[] x = Rand(rng, B * K, 0.4f);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc((long)B * K);
        var gXDS = vk.Alloc((long)B * (K >> 5) * 8L);

        var cases = new (int Qi, GgufType Type, int BlockBytes, int[] Halves)[]
        {
            (0, GgufType.Q4_K, 144, new[] { 0, 2 }),
            (1, GgufType.Q5_K, 176, new[] { 0, 2 }),
            (2, GgufType.Q6_K, 210, new[] { 208 }),
        };

        // 1. Dense qmatmat_dp4a_64 (vectorized load) + qmatmat_dp4a_64_gu_swiglu_q8
        foreach (var c in cases)
        {
            byte[] wg = RandQuant(rng, (long)N * (K / 256), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            byte[] wu = RandQuant(rng, (long)N * (K / 256), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            byte[] wd = RandQuant(rng, (long)OutN * (N / 32), 34, new[] { 0 }, 0.002f, 0.006f);

            var kMm = vk.LoadEmbedded($"qmatmat_dp4a_64_q{c.Qi}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            var kGuQ8 = vk.LoadEmbedded($"qmatmat_dp4a_64_gu_swiglu_q8_q{c.Qi}", 6, 12, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
            var kDown = vk.LoadEmbedded("qmatmat_dp4a_64_q3", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

            var gWg = Up(vk, wg); var gWu = Up(vk, wu); var gWd = Up(vk, wd);
            var gGate = vk.Alloc((long)B * N * 4L); var gUp = vk.Alloc((long)B * N * 4L);
            var gActRefQ = vk.Alloc((long)B * N); var gActRefDS = vk.Alloc((long)B * (N >> 5) * 8L);
            var gActFusedQ = vk.Alloc((long)B * N); var gActFusedDS = vk.Alloc((long)B * (N >> 5) * 8L);
            var gYRef = vk.Alloc((long)B * OutN * 4L); var gYFused = vk.Alloc((long)B * OutN * 4L);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)B }, (uint)(((B * (K >> 5)) + 31) / 32));
            vk.Dispatch(kMm, vk.MakeSet(kMm, gWg, gXQ, gXDS, gGate), new uint[] { (uint)K, (uint)N, (uint)B }, (uint)((B + 63) / 64), (uint)((N + 63) / 64));
            vk.Dispatch(kMm, vk.MakeSet(kMm, gWu, gXQ, gXDS, gUp), new uint[] { (uint)K, (uint)N, (uint)B }, (uint)((B + 63) / 64), (uint)((N + 63) / 64));
            vk.Dispatch(kSwiQ8, vk.MakeSet(kSwiQ8, gGate, gUp, gActRefQ, gActRefDS), new uint[] { (uint)(B * N) }, (uint)(((B * (N >> 5)) + 31) / 32));
            vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gActRefQ, gActRefDS, gYRef), new uint[] { (uint)N, (uint)OutN, (uint)B }, (uint)((B + 63) / 64), (uint)((OutN + 63) / 64));

            vk.Dispatch(kGuQ8, vk.MakeSet(kGuQ8, gWg, gWu, gXQ, gXDS, gActFusedQ, gActFusedDS), new uint[] { (uint)K, (uint)N, (uint)B }, (uint)((B + 63) / 64), (uint)(N / 32));
            vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gActFusedQ, gActFusedDS, gYFused), new uint[] { (uint)N, (uint)OutN, (uint)B }, (uint)((B + 63) / 64), (uint)((OutN + 63) / 64));
            vk.SubmitAndWait();

            float[] gateCpu = new float[B * N];
            fixed (byte* pwg = wg) fixed (float* px = x, pg = gateCpu)
                for (int b = 0; b < B; b++)
                    CpuMatVecFp32(c.Type, pwg, px + b * K, pg + b * N, K, N);
            AssertQ8Parity(gateCpu, Down(gGate, B * N), 2e-2, 0.25f, $"wave8 dp4a_64 q{c.Qi}");
            AssertClose(Down(gYRef, B * OutN), Down(gYFused, B * OutN), 5e-3, 1e-2, $"wave8 dense dp4a_gu_swiglu_q8 q{c.Qi}");
        }

        // 2. MoE qmatmat_moe_dp4a_gu_swiglu_q8 + q8_32 (exercises >32 tok expert tile + tail)
        const int E = 4, totalPairs = 73;
        int[] expCounts = new[] { 35, 19, 19 };
        int[] sortedPairs = new int[totalPairs], sortedToks = new int[totalPairs];
        int[] groupExpert = new[] { 3, 0, 2 }, groupStart = new int[3], groupCount = new int[3], groupMeta = new[] { 3, 0, 0, 0 };
        int pos = 0;
        for (int g = 0; g < expCounts.Length; g++)
        {
            groupStart[g] = pos;
            groupCount[g] = expCounts[g];
            for (int i = 0; i < expCounts[g]; i++)
            {
                sortedPairs[pos] = pos;
                sortedToks[pos] = (pos * 5 + 2) % B;
                pos++;
            }
        }
        static VulkanCompute.GBuf UpI32M(VulkanCompute v, int[] d)
        {
            var g = v.Alloc(d.Length * 4L);
            fixed (int* p = d) g.UploadFrom(p, d.Length * 4L);
            return g;
        }
        var gSp = UpI32M(vk, sortedPairs); var gSt = UpI32M(vk, sortedToks);
        var gGe = UpI32M(vk, groupExpert); var gGs = UpI32M(vk, groupStart); var gGc = UpI32M(vk, groupCount); var gGm = UpI32M(vk, groupMeta);

        foreach (var mc in new (int Qi, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            (0, 256, 144, new[] { 0, 2 }),
            (2, 256, 210, new[] { 208 }),
            (3, 32, 34, new[] { 0 }),
        })
        {
            long guSlice = (long)N * (K / mc.BlockElems) * mc.BlockBytes;
            long dnSlice = (long)OutN * (N / 32) * 34L;
            byte[] wg = RandQuant(rng, (long)E * N * (K / mc.BlockElems), mc.BlockBytes, mc.Halves, 0.002f, 0.006f);
            byte[] wu = RandQuant(rng, (long)E * N * (K / mc.BlockElems), mc.BlockBytes, mc.Halves, 0.002f, 0.006f);
            byte[] wd = RandQuant(rng, (long)E * OutN * (N / 32), 34, new[] { 0 }, 0.002f, 0.006f);

            var kMoeDp4a = vk.LoadEmbedded($"qmatmat_moe_dp4a_q{mc.Qi}", 10, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            var kMoeGuQ8 = vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_q8_q{mc.Qi}", 12, 16, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
            var kMoeGuQ8_32 = vk.LoadEmbedded($"qmatmat_moe_dp4a_gu_swiglu_q8_32_q{mc.Qi}", 12, 16, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
            var kMoeDown = vk.LoadEmbedded("qmatmat_moe_dp4a_q3", 10, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

            var gWg = Up(vk, wg); var gWu = Up(vk, wu); var gWd = Up(vk, wd);
            var gGate = vk.Alloc((long)totalPairs * N * 4L); var gUp = vk.Alloc((long)totalPairs * N * 4L);
            var gActRefQ = vk.Alloc((long)totalPairs * N); var gActRefDS = vk.Alloc((long)totalPairs * (N >> 5) * 8L);
            var gActFusedQ = vk.Alloc((long)totalPairs * N); var gActFusedDS = vk.Alloc((long)totalPairs * (N >> 5) * 8L);
            var gActFusedQ32 = vk.Alloc((long)totalPairs * N); var gActFusedDS32 = vk.Alloc((long)totalPairs * (N >> 5) * 8L);
            var gYRef = vk.Alloc((long)totalPairs * OutN * 4L); var gYFused = vk.Alloc((long)totalPairs * OutN * 4L); var gYFused32 = vk.Alloc((long)totalPairs * OutN * 4L);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)B }, (uint)(((B * (K >> 5)) + 31) / 32));
            vk.Dispatch(kMoeDp4a, vk.MakeSet(kMoeDp4a, gWg, gXQ, gXDS, gGate, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { (uint)K, (uint)N, (uint)guSlice, 0u }, (uint)((N + 63) / 64), (uint)expCounts.Length);
            vk.Dispatch(kMoeDp4a, vk.MakeSet(kMoeDp4a, gWu, gXQ, gXDS, gUp, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { (uint)K, (uint)N, (uint)guSlice, 0u }, (uint)((N + 63) / 64), (uint)expCounts.Length);
            vk.Dispatch(kSwiQ8, vk.MakeSet(kSwiQ8, gGate, gUp, gActRefQ, gActRefDS), new uint[] { (uint)(totalPairs * N) }, (uint)(((totalPairs * (N >> 5)) + 31) / 32));
            vk.Dispatch(kMoeDown, vk.MakeSet(kMoeDown, gWd, gActRefQ, gActRefDS, gYRef, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { (uint)N, (uint)OutN, (uint)dnSlice, 1u }, (uint)((OutN + 63) / 64), (uint)expCounts.Length);

            vk.Dispatch(kMoeGuQ8, vk.MakeSet(kMoeGuQ8, gWg, gWu, gXQ, gXDS, gActFusedQ, gActFusedDS, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { (uint)K, (uint)N, (uint)guSlice, 0u }, (uint)((N + 63) / 64), (uint)expCounts.Length);
            vk.Dispatch(kMoeDown, vk.MakeSet(kMoeDown, gWd, gActFusedQ, gActFusedDS, gYFused, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { (uint)N, (uint)OutN, (uint)dnSlice, 1u }, (uint)((OutN + 63) / 64), (uint)expCounts.Length);

            vk.Dispatch(kMoeGuQ8_32, vk.MakeSet(kMoeGuQ8_32, gWg, gWu, gXQ, gXDS, gActFusedQ32, gActFusedDS32, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { (uint)K, (uint)N, (uint)guSlice, 0u }, (uint)((N + 63) / 64), (uint)expCounts.Length);
            vk.Dispatch(kMoeDown, vk.MakeSet(kMoeDown, gWd, gActFusedQ32, gActFusedDS32, gYFused32, gSp, gSt, gGe, gGs, gGc, gGm), new uint[] { (uint)N, (uint)OutN, (uint)dnSlice, 1u }, (uint)((OutN + 63) / 64), (uint)expCounts.Length);
            vk.SubmitAndWait();

            AssertClose(Down(gYRef, totalPairs * OutN), Down(gYFused, totalPairs * OutN), 5e-3, 1e-2, $"wave8 moe dp4a_gu_swiglu_q8 q{mc.Qi}");
            AssertClose(Down(gYRef, totalPairs * OutN), Down(gYFused32, totalPairs * OutN), 5e-3, 1e-2, $"wave10 moe dp4a_gu_swiglu_q8_32 q{mc.Qi}");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Wave9_Dp4a64x128_MatchesCpuReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(9101);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        const int B = 67, K = 512, N = 260; // tests 2 full 128-row tiles + 4-row tail and BM=64 + 3-tok tail
        float[] x = Rand(rng, B * K, 0.4f);
        var gX = Up(vk, x);
        var gXQ = vk.Alloc((long)B * K);
        var gXDS = vk.Alloc((long)B * (K >> 5) * 8L);

        var cases = new (int Qi, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            (0, GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            (1, GgufType.Q5_K, 256, 176, new[] { 0, 2 }),
            (2, GgufType.Q6_K, 256, 210, new[] { 208 }),
            (3, GgufType.Q8_0, 32, 34, new[] { 0 }),
            (12, GgufType.GgmlQ2_0, 64, 18, new[] { 0 }),
        };

        foreach (var c in cases)
        {
            byte[] w = RandQuant(rng, (long)N * (K / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
            float[] yCpu = new float[B * N];
            fixed (byte* pw = w) fixed (float* px = x, py = yCpu)
                for (int b = 0; b < B; b++)
                    CpuMatVecFp32(c.Type, pw, px + b * K, py + b * N, K, N);

            var kMm64x128 = vk.LoadEmbedded($"qmatmat_dp4a_64x128_q{c.Qi}", 4, 12, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
            var gW = Up(vk, w);
            var gY = vk.Alloc((long)B * N * 4L);

            vk.Begin();
            vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, (uint)B }, (uint)(((B * (K >> 5)) + 31) / 32));
            vk.Dispatch(kMm64x128, vk.MakeSet(kMm64x128, gW, gXQ, gXDS, gY),
                new uint[] { (uint)K, (uint)N, (uint)B }, (uint)((B + 63) / 64), (uint)((N + 127) / 128));
            vk.SubmitAndWait();

            AssertQ8Parity(yCpu, Down(gY, B * N), 2e-2, 0.25f, $"wave9 dp4a_64x128 q{c.Qi}");
        }
    }

    [VulkanFact]
    [Trait("Hardware", "Gpu")]
    public void Wave13_Q4K_Rem2HalfWavePairing_MatchesCpuReference()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle) return;
        using var vk = new VulkanCompute(ctx);
        var rng = new Random(1301);

        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kR2 = vk.LoadEmbedded("qmatvec_q8_r2_q0", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
        var kGuQ8 = vk.LoadEmbedded("qmatvec_q8_gu_swiglu_q8_q0", 6, 8, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
        var kSwiQ8 = vk.LoadEmbedded("swiglu_q8", 4, 4, writeBindingMask: (1u << 2) | (1u << 3));
        var kDown = vk.LoadEmbedded("qmatvec_q8_r2_q3", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

        // K = 2560 => nb = 10, rem = 2 (exercises rem==2 half-wave pairing + N=67 odd tail)
        const int K = 2560, N = 67, GuN = 64, OutN = 32;
        float[] x = Rand(rng, K, 0.4f);
        byte[] wR2 = RandQuant(rng, (long)N * (K / 256), 144, new[] { 0, 2 }, 0.002f, 0.006f);
        float[] yCpu = new float[N];
        fixed (byte* pw = wR2) fixed (float* px = x, py = yCpu)
            CpuMatVecFp32(GgufType.Q4_K, pw, px, py, K, N);

        var gX = Up(vk, x);
        var gXQ = vk.Alloc(K);
        var gXDS = vk.Alloc((K >> 5) * 8L);
        var gWR2 = Up(vk, wR2);
        var gYR2 = vk.Alloc(N * 4L);

        byte[] wg = RandQuant(rng, (long)GuN * (K / 256), 144, new[] { 0, 2 }, 0.002f, 0.006f);
        byte[] wu = RandQuant(rng, (long)GuN * (K / 256), 144, new[] { 0, 2 }, 0.002f, 0.006f);
        byte[] wd = RandQuant(rng, (long)OutN * (GuN / 32), 34, new[] { 0 }, 0.002f, 0.006f);
        var gWg = Up(vk, wg); var gWu = Up(vk, wu); var gWd = Up(vk, wd);
        var gGate = vk.Alloc(GuN * 4L); var gUp = vk.Alloc(GuN * 4L);
        var gActRefQ = vk.Alloc(GuN); var gActRefDS = vk.Alloc((GuN >> 5) * 8L);
        var gActFusQ = vk.Alloc(GuN); var gActFusDS = vk.Alloc((GuN >> 5) * 8L);
        var gYRef = vk.Alloc(OutN * 4L); var gYFus = vk.Alloc(OutN * 4L);

        // Also test K = 768 => nb = 3, rem = 3 (exercises non-2 remainder tail)
        const int K3 = 768, N3 = 33;
        float[] x3 = Rand(rng, K3, 0.4f);
        byte[] w3 = RandQuant(rng, (long)N3 * (K3 / 256), 144, new[] { 0, 2 }, 0.002f, 0.006f);
        float[] y3Cpu = new float[N3];
        fixed (byte* pw3 = w3) fixed (float* px3 = x3, py3 = y3Cpu)
            CpuMatVecFp32(GgufType.Q4_K, pw3, px3, py3, K3, N3);
        var gX3 = Up(vk, x3); var gX3Q = vk.Alloc(K3); var gX3DS = vk.Alloc((K3 >> 5) * 8L);
        var gW3 = Up(vk, w3); var gY3 = vk.Alloc(N3 * 4L);

        vk.Begin();
        vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)K, 1u }, (uint)(((K >> 5) + 31) / 32));
        vk.Dispatch(kR2, vk.MakeSet(kR2, gWR2, gXQ, gXDS, gYR2), new uint[] { (uint)K, (uint)N }, (uint)((N + 7) / 8));
        vk.Dispatch(kR2, vk.MakeSet(kR2, gWg, gXQ, gXDS, gGate), new uint[] { (uint)K, (uint)GuN }, (uint)(GuN / 8));
        vk.Dispatch(kR2, vk.MakeSet(kR2, gWu, gXQ, gXDS, gUp), new uint[] { (uint)K, (uint)GuN }, (uint)(GuN / 8));
        vk.Dispatch(kSwiQ8, vk.MakeSet(kSwiQ8, gGate, gUp, gActRefQ, gActRefDS), new uint[] { (uint)GuN }, (uint)(((GuN >> 5) + 31) / 32));
        vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gActRefQ, gActRefDS, gYRef), new uint[] { (uint)GuN, (uint)OutN }, (uint)(OutN / 8));
        vk.Dispatch(kGuQ8, vk.MakeSet(kGuQ8, gWg, gWu, gXQ, gXDS, gActFusQ, gActFusDS), new uint[] { (uint)K, (uint)GuN }, (uint)(GuN / 32));
        vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gActFusQ, gActFusDS, gYFus), new uint[] { (uint)GuN, (uint)OutN }, (uint)(OutN / 8));

        vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX3, gX3Q, gX3DS), new uint[] { (uint)K3, 1u }, (uint)(((K3 >> 5) + 31) / 32));
        vk.Dispatch(kR2, vk.MakeSet(kR2, gW3, gX3Q, gX3DS, gY3), new uint[] { (uint)K3, (uint)N3 }, (uint)((N3 + 7) / 8));
        vk.SubmitAndWait();

        AssertQ8Parity(yCpu, Down(gYR2, N), 2e-2, 0.15f, "qmatvec_q8_r2_q0 K2560 rem=2");
        AssertQ8Parity(y3Cpu, Down(gY3, N3), 2e-2, 0.15f, "qmatvec_q8_r2_q0 K768 rem=3");
        AssertClose(Down(gYRef, OutN), Down(gYFus, OutN), 1e-3, 1e-3, "qmatvec_q8_gu_swiglu_q8_q0 K2560 rem=2");
    }
}
