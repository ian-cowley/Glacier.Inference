namespace Glacier.Inference.Tests.VulkanE2E;

using System;
using System.IO;
using System.Reflection;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Tests.VulkanE2E.Fixtures;
using Xunit;

[Trait("Hardware", "Gpu")]
[Collection("SequentialGpu")]
public unsafe class VulkanStrixPortsTests
{
    private static byte[] LoadEmbeddedSpirv(string name)
    {
        using Stream? s = typeof(Qwen35VulkanModel).Assembly.GetManifestResourceStream($"vkshader.{name}.spv");
        Assert.NotNull(s);
        using var ms = new MemoryStream();
        s!.CopyTo(ms);
        return ms.ToArray();
    }

    private static float Gauss(Random rng)
    {
        double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    private static float[] Rand(Random rng, int n, float scale = 1f, float offset = 0f)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = offset + scale * Gauss(rng);
        return a;
    }

    private static byte[] RandQuant(Random rng, long blocks, int blockBytes, int[] halfOffsets, float lo, float hi)
    {
        var w = new byte[blocks * blockBytes];
        rng.NextBytes(w);
        for (long b = 0; b < blocks; b++)
        {
            foreach (int ho in halfOffsets)
            {
                Half val = (Half)(lo + (float)rng.NextDouble() * (hi - lo));
                BitConverter.TryWriteBytes(w.AsSpan((int)(b * blockBytes + ho), 2), val);
            }
        }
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
        int bad = 0;
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double diff = Math.Abs(expected[i] - actual[i]);
            double lim = absTol + relTol * Math.Abs(expected[i]);
            if (diff > lim)
            {
                bad++;
                if (diff > worst) worst = diff;
            }
        }
        Assert.True(bad == 0, $"{what}: {bad}/{expected.Length} mismatched (worst={worst:E3})");
    }

    [Fact]
    [Trait("Hardware", "Cpu")]
    public void StrixPortShaders_AreEmbeddedAndValidSpirv()
    {
        Assert.True(Qwen35VulkanModel.HasEmbeddedShader("gdn_rec_chunk_wy16"));
        Assert.True(VulkanE2ETestFixtures.SpirvInspector.IsValidSpirv(LoadEmbeddedSpirv("gdn_rec_chunk_wy16")));

        Assert.True(Qwen35VulkanModel.HasEmbeddedShader("lm_head_extrema_s2"));
        Assert.True(VulkanE2ETestFixtures.SpirvInspector.IsValidSpirv(LoadEmbeddedSpirv("lm_head_extrema_s2")));

        foreach (int qt in new[] { 0, 1, 2, 3 })
        {
            string moeName = $"qmatvec_moe_q8_gate_up_swiglu_q8_q{qt}";
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader(moeName), $"Missing {moeName}");
            Assert.True(VulkanE2ETestFixtures.SpirvInspector.IsValidSpirv(LoadEmbeddedSpirv(moeName)));

            string lmName = $"lm_head_extrema_s1_q{qt}";
            Assert.True(Qwen35VulkanModel.HasEmbeddedShader(lmName), $"Missing {lmName}");
            Assert.True(VulkanE2ETestFixtures.SpirvInspector.IsValidSpirv(LoadEmbeddedSpirv(lmName)));
        }
    }

    [VulkanFact]
    public void GdnRecChunkWy16_MatchesSequentialGdnRecChunk_ExactStateAndOutputs()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.HasCooperativeMatrix || !ctx.SupportsFloat16 || !ctx.SupportsSubgroupArithmetic ||
            (ctx.SubgroupSize != 32 && !ctx.SupportsRequiredSubgroupSize32))
            return;

        using var vk = new VulkanCompute(ctx);
        var kConv = vk.LoadEmbedded("gdn_conv_chunk", 4, 8, (1u << 2) | (1u << 3));
        var kL2 = vk.LoadEmbedded("gdn_l2_b", 1, 8, 1u << 0);
        var kRecRef = vk.LoadEmbedded("gdn_rec_chunk", 7, 16, (1u << 5) | (1u << 6));
        var kRecWy16 = vk.LoadEmbedded("gdn_rec_chunk_wy16", 7, 16, (1u << 5) | (1u << 6), requiredSubgroupSize: 32);

        var rng = new Random(7711);
        foreach (var (nK, nV, batch) in new[] { (16, 32, 16), (16, 32, 23), (16, 32, 32), (8, 16, 19) })
        {
            const int stateDim = 128;
            int ch = (2 * nK + nV) * stateDim;
            int inner = nV * stateDim;

            float[] qkv = Rand(rng, batch * ch, 0.35f);
            float[] convW = Rand(rng, ch * 4, 0.25f);
            float[] initConv = Rand(rng, ch * 3, 0.2f);
            float[] alpha = Rand(rng, batch * nV, 0.4f);
            float[] beta = Rand(rng, batch * nV, 0.5f);
            float[] dtBias = Rand(rng, nV, 0.3f, 0.4f);
            float[] aW = new float[nV];
            for (int h = 0; h < nV; h++) aW[h] = -(0.05f + (float)rng.NextDouble() * 1.2f);
            float[] initSt = Rand(rng, nV * stateDim * stateDim, 0.1f);

            var gQkv = Up(vk, qkv);
            var gConvW = Up(vk, convW);
            var gConvStRef = Up(vk, initConv);
            var gConvStWy = Up(vk, initConv);
            var gConvOutRef = vk.Alloc((long)batch * ch * 4L);
            var gConvOutWy = vk.Alloc((long)batch * ch * 4L);
            var gAlpha = Up(vk, alpha);
            var gBeta = Up(vk, beta);
            var gDt = Up(vk, dtBias);
            var gAw = Up(vk, aW);
            var gStRef = Up(vk, initSt);
            var gStWy = Up(vk, initSt);
            var gYRef = vk.Alloc((long)batch * inner * 4L);
            var gYWy = vk.Alloc((long)batch * inner * 4L);

            vk.Begin();
            vk.Dispatch(kConv, vk.MakeSet(kConv, gQkv, gConvW, gConvStRef, gConvOutRef), new uint[] { (uint)ch, (uint)batch }, (uint)((ch + 255) / 256));
            vk.Dispatch(kL2, vk.MakeSet(kL2, gConvOutRef), new uint[] { (uint)nK, (uint)ch }, (uint)nK, (uint)batch);
            vk.Dispatch(kRecRef, vk.MakeSet(kRecRef, gConvOutRef, gAlpha, gBeta, gDt, gAw, gStRef, gYRef),
                new uint[] { (uint)nK, (uint)nV, (uint)ch, (uint)batch }, (uint)nV, 4u);

            vk.Dispatch(kConv, vk.MakeSet(kConv, gQkv, gConvW, gConvStWy, gConvOutWy), new uint[] { (uint)ch, (uint)batch }, (uint)((ch + 255) / 256));
            vk.Dispatch(kL2, vk.MakeSet(kL2, gConvOutWy), new uint[] { (uint)nK, (uint)ch }, (uint)nK, (uint)batch);
            vk.Dispatch(kRecWy16, vk.MakeSet(kRecWy16, gConvOutWy, gAlpha, gBeta, gDt, gAw, gStWy, gYWy),
                new uint[] { (uint)nK, (uint)nV, (uint)ch, (uint)batch }, (uint)(2 * nV), 1u);
            vk.SubmitAndWait();

            AssertClose(Down(gYRef, batch * inner), Down(gYWy, batch * inner), 5e-3, 1e-2, $"gdn_rec_chunk_wy16 y (nK={nK},nV={nV},B={batch})");
            AssertClose(Down(gStRef, initSt.Length), Down(gStWy, initSt.Length), 5e-3, 1e-2, $"gdn_rec_chunk_wy16 st (nK={nK},nV={nV},B={batch})");
        }
    }

    [VulkanFact]
    public void MoeB1FusedQ8_MatchesSeparateGateUpSwigluAndQuantize_AllQuantTypes()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupShuffle)
            return;

        using var vk = new VulkanCompute(ctx);
        var rng = new Random(8821);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));

        var configs = new (int Qt, GgufType Type, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            (0, GgufType.Q4_K, 256, 144, new[] { 0, 2 }),
            (1, GgufType.Q5_K, 256, 176, new[] { 0, 2 }),
            (2, GgufType.Q6_K, 256, 210, new[] { 208 }),
            (3, GgufType.Q8_0, 32, 34, new[] { 0 }),
        };

        foreach (var (kDim, nDim, eCnt, topK) in new[] { (2048, 512, 10, 8), (512, 256, 6, 4) })
        {
            int[] idxArr = new int[topK];
            for (int i = 0; i < topK; i++) idxArr[i] = (i * 3 + 1) % eCnt;
            float[] x = Rand(rng, kDim, 0.5f);
            var gX = Up(vk, x);
            var gXQ = vk.Alloc(kDim);
            var gXDS = vk.Alloc((kDim >> 5) * 8L);
            var gIdx = vk.Alloc(topK * 4L);
            fixed (int* pIdx = idxArr) gIdx.UploadFrom(pIdx, topK * 4L);

            foreach (var c in configs)
            {
                long sliceBytes = (long)nDim * (kDim / c.BlockElems) * c.BlockBytes;
                byte[] wg = RandQuant(rng, (long)eCnt * nDim * (kDim / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
                byte[] wu = RandQuant(rng, (long)eCnt * nDim * (kDim / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.006f);
                byte[] wd = RandQuant(rng, (long)eCnt * kDim * (nDim / 32), 34, new[] { 0 }, 0.002f, 0.006f);
                long dnSlice = (long)kDim * (nDim / 32) * 34L;

                var gWg = Up(vk, wg);
                var gWu = Up(vk, wu);
                var gWd = Up(vk, wd);

                var kMoeMv = vk.LoadEmbedded($"qmatvec_moe_q8_r2_q{c.Qt}", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                var kSwiQ8 = vk.LoadEmbedded("swiglu_q8", 4, 4, writeBindingMask: (1u << 2) | (1u << 3));
                var kFused = vk.LoadEmbedded($"qmatvec_moe_q8_gate_up_swiglu_q8_q{c.Qt}", 7, 12, writeBindingMask: (1u << 4) | (1u << 5), requiredSubgroupSize: 32);
                var kDown = vk.LoadEmbedded("qmatvec_moe_q8_r2_q3", 5, 16, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);

                var gGate = vk.Alloc((long)topK * nDim * 4L);
                var gUp = vk.Alloc((long)topK * nDim * 4L);
                var gRefQ = vk.Alloc((long)topK * nDim);
                var gRefDS = vk.Alloc((long)topK * (nDim >> 5) * 8L);
                var gFusedQ = vk.Alloc((long)topK * nDim);
                var gFusedDS = vk.Alloc((long)topK * (nDim >> 5) * 8L);
                var gYRef = vk.Alloc((long)topK * kDim * 4L);
                var gYFused = vk.Alloc((long)topK * kDim * 4L);

                vk.Begin();
                vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)kDim, 1u }, (uint)(((kDim >> 5) + 31) / 32));
                vk.Dispatch(kMoeMv, vk.MakeSet(kMoeMv, gWg, gXQ, gXDS, gGate, gIdx), new uint[] { (uint)kDim, (uint)nDim, (uint)sliceBytes, 0u }, (uint)(nDim / 8), (uint)topK);
                vk.Dispatch(kMoeMv, vk.MakeSet(kMoeMv, gWu, gXQ, gXDS, gUp, gIdx), new uint[] { (uint)kDim, (uint)nDim, (uint)sliceBytes, 0u }, (uint)(nDim / 8), (uint)topK);
                vk.Dispatch(kSwiQ8, vk.MakeSet(kSwiQ8, gGate, gUp, gRefQ, gRefDS), new uint[] { (uint)(topK * nDim) }, (uint)(((topK * (nDim >> 5)) + 31) / 32));
                vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gRefQ, gRefDS, gYRef, gIdx), new uint[] { (uint)nDim, (uint)kDim, (uint)dnSlice, (uint)nDim }, (uint)(kDim / 8), (uint)topK);

                vk.Dispatch(kFused, vk.MakeSet(kFused, gWg, gWu, gXQ, gXDS, gFusedQ, gFusedDS, gIdx),
                    new uint[] { (uint)kDim, (uint)nDim, (uint)sliceBytes }, (uint)(nDim >> 5), (uint)topK);
                vk.Dispatch(kDown, vk.MakeSet(kDown, gWd, gFusedQ, gFusedDS, gYFused, gIdx), new uint[] { (uint)nDim, (uint)kDim, (uint)dnSlice, (uint)nDim }, (uint)(kDim / 8), (uint)topK);
                vk.SubmitAndWait();

                AssertClose(Down(gYRef, topK * kDim), Down(gYFused, topK * kDim), 5e-3, 1e-2, $"qmatvec_moe_q8_gate_up_swiglu_q8_q{c.Qt} (K={kDim},N={nDim})");
            }
        }
    }

    [VulkanFact]
    public void LmHeadExtrema_MatchesFullLogitsArgMax_AllQuantTypes()
    {
        using var ctx = new VulkanContext(VulkanFactAttribute.DeviceOrdinal);
        if (!ctx.SupportsIntegerDotProduct || !ctx.SupportsRequiredSubgroupSize32 || !ctx.SupportsSubgroupArithmetic)
            return;

        using var vk = new VulkanCompute(ctx);
        var rng = new Random(9917);
        var kQuant = vk.LoadEmbedded("quantize_q8_1", 3, 8, writeBindingMask: (1u << 1) | (1u << 2));
        var kP1 = vk.LoadEmbedded("sample_argmax_p1", 2, 8, writeBindingMask: 1u << 1);
        var kP2 = vk.LoadEmbedded("sample_argmax_p2", 2, 8, writeBindingMask: 1u << 1);
        var kS2 = vk.LoadEmbedded("lm_head_extrema_s2", 3, 8, writeBindingMask: 1u << 2, requiredSubgroupSize: 32);

        var configs = new (int Qt, int BlockElems, int BlockBytes, int[] Halves)[]
        {
            (0, 256, 144, new[] { 0, 2 }),
            (1, 256, 176, new[] { 0, 2 }),
            (2, 256, 210, new[] { 208 }),
            (3, 32, 34, new[] { 0 }),
        };

        uint* refOut = stackalloc uint[2];
        uint* extOut = stackalloc uint[2];

        const int kDim = 2048;
        foreach (int vocab in new[] { 205, 4099 })
        {
            int nChunks = (vocab + 63) / 64;
            uint p1Groups = (uint)Math.Clamp((vocab + 255) / 256, 1, 256);

            float[] x = Rand(rng, kDim, 0.5f);
            var gX = Up(vk, x);
            var gXQ = vk.Alloc(kDim);
            var gXDS = vk.Alloc((kDim >> 5) * 8L);

            var gLogits = vk.AllocDeviceOnly((long)vocab * 4L);
            var gPart = vk.AllocDeviceOnly(256 * 8L);
            var gRefRes = vk.Alloc(8L);

            var gCVal = vk.AllocDeviceOnly(nChunks * 4L);
            var gCIdx = vk.AllocDeviceOnly(nChunks * 4L);
            var gExtRes = vk.Alloc(8L);

            foreach (var c in configs)
            {
                byte[] w = RandQuant(rng, (long)vocab * (kDim / c.BlockElems), c.BlockBytes, c.Halves, 0.002f, 0.008f);
                var gW = Up(vk, w);
                var kMv = vk.LoadEmbedded($"qmatvec_q8_r2_q{c.Qt}", 4, 8, writeBindingMask: 1u << 3, requiredSubgroupSize: 32);
                var kS1 = vk.LoadEmbedded($"lm_head_extrema_s1_q{c.Qt}", 5, 12, writeBindingMask: (1u << 3) | (1u << 4), requiredSubgroupSize: 32);

                vk.Begin();
                vk.Dispatch(kQuant, vk.MakeSet(kQuant, gX, gXQ, gXDS), new uint[] { (uint)kDim, 1u }, (uint)(((kDim >> 5) + 31) / 32));
                vk.Dispatch(kMv, vk.MakeSet(kMv, gW, gXQ, gXDS, gLogits), new uint[] { (uint)kDim, (uint)vocab }, (uint)((vocab + 7) / 8));
                vk.Dispatch(kP1, vk.MakeSet(kP1, gLogits, gPart), new uint[] { (uint)vocab, 0u }, p1Groups);
                vk.Dispatch(kP2, vk.MakeSet(kP2, gPart, gRefRes), new uint[] { p1Groups, 0u }, 1u);

                vk.Dispatch(kS1, vk.MakeSet(kS1, gW, gXQ, gXDS, gCVal, gCIdx), new uint[] { (uint)kDim, (uint)vocab, (uint)nChunks }, (uint)nChunks);
                vk.Dispatch(kS2, vk.MakeSet(kS2, gCVal, gCIdx, gExtRes), new uint[] { (uint)nChunks, 0u }, 1u);
                vk.SubmitAndWait();

                gRefRes.DownloadTo(refOut, 8L);
                gExtRes.DownloadTo(extOut, 8L);

                Assert.Equal((int)refOut[0], (int)extOut[0]);
            }
        }
    }
}
