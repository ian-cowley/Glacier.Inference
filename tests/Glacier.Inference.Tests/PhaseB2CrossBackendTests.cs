using System;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Gpu;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Model;
using Vortice.D3DCompiler;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Inference.Tests;

public sealed class PhaseB2CrossBackendTests
{
    private readonly ITestOutputHelper _output;

    public PhaseB2CrossBackendTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void D3D12_TurboQuant3_And_LeanAttentionStreamK_Shaders_Compile_Cleanly_Cs50()
    {
        if (!OperatingSystem.IsWindows()) return;

        string[] names =
        [
            nameof(D3D12Shaders.TurboQuant3KvStore),
            nameof(D3D12Shaders.TurboQuant3LeanAttentionStreamK),
            nameof(D3D12Shaders.LeanAttentionStreamKMerge)
        ];
        string[] sources =
        [
            D3D12Shaders.TurboQuant3KvStore,
            D3D12Shaders.TurboQuant3LeanAttentionStreamK,
            D3D12Shaders.LeanAttentionStreamKMerge
        ];

        for (int i = 0; i < sources.Length; i++)
        {
            var result = Compiler.Compile(sources[i], "main", names[i], "cs_5_0", out var bytecode, out var errorBlob);
            string err = errorBlob != null && errorBlob.BufferSize > 0
                ? errorBlob.AsString()
                : string.Empty;
            Assert.True(result.Success, $"{names[i]} failed D3DCompiler cs_5_0 compilation: {err}");
            Assert.NotNull(bytecode);
            Assert.True(bytecode.BufferSize > 0);
            _output.WriteLine($"D3D12 cs_5_0 compiled {names[i]}: {bytecode.BufferSize} bytes");
            bytecode.Dispose();
            errorBlob?.Dispose();
        }
    }

    [Fact]
    public void Vulkan_Embedded_TurboQuant3_And_LeanAttention_Spirv_AreValid()
    {
        Assembly asm = typeof(Qwen2GpuModel).Assembly;
        string[] resources =
        [
            "vkshader.tq3_kv_store.spv",
            "vkshader.tq3_lean_attn_streamk.spv",
            "vkshader.lean_attn_merge.spv"
        ];

        foreach (string res in resources)
        {
            using Stream? s = asm.GetManifestResourceStream(res);
            Assert.NotNull(s);
            byte[] bytes = new byte[s!.Length];
            int read = s.Read(bytes, 0, bytes.Length);
            Assert.Equal(bytes.Length, read);
            Assert.True(bytes.Length >= 20 && (bytes.Length & 3) == 0);
            uint magic = BitConverter.ToUInt32(bytes, 0);
            Assert.Equal(0x07230203u, magic); // SPIR-V magic
            _output.WriteLine($"Vulkan SPIR-V embedded resource {res}: {bytes.Length} bytes (magic=0x{magic:X8})");
        }
    }

    [Fact]
    public void Metal4_TurboQuant3_And_LeanAttention_MslSource_MeetsAppleSiliconInvariants()
    {
        string msl = MetalInferenceKernels.MslSource;
        Assert.Contains("kernel void kv_cache_store_tq3_f32", msl, StringComparison.Ordinal);
        Assert.Contains("kernel void gqa_decode_tq3_lean_streamk", msl, StringComparison.Ordinal);
        Assert.Contains("kernel void lean_attn_streamk_merge_f32", msl, StringComparison.Ordinal);

        // Verify zero FP64 (`double`) code declarations in executable MSL (ignoring `//` comments).
        string codeOnly = string.Join('\n', msl.Split('\n').Select(line =>
        {
            int idx = line.IndexOf("//", StringComparison.Ordinal);
            return idx >= 0 ? line[..idx] : line;
        }));
        Assert.DoesNotContain("double ", codeOnly, StringComparison.Ordinal);
    }

    [Fact]
    public void DynamicExpertSlabManager_CrossBackend_Strata_Fate_And_Strixe2_Lifecycle()
    {
        int uploadCount = 0;
        int waitCount = 0;
        int strixeUploads = 0;

        using var transport = new DelegateExpertSlabTransport(
            backendName: "Vulkan",
            totalSlabs: 3,
            slabBytes: 4096,
            uploadAction: (layer, exp, slab, tag, container, coldSlot, isAsync) =>
            {
                uploadCount++;
                if (tag == ExpertSlabQuantTag.Strixe2Htq2 && container != null && coldSlot >= 0)
                    strixeUploads++;
            },
            waitAction: () => waitCount++);

        using var mgr = new DynamicExpertSlabManager(transport, layerCount: 2, expertCount: 4, topK: 2);
        Assert.Equal("Vulkan", mgr.BackendName);
        Assert.Equal(3, mgr.TotalSlabs);

        // Register a STRIXE2 cold container on layer 1 for experts [2, 3]
        var strixe2 = Strixe2Container.Parse(BuildMinimalStrixe2(layerId: 1, dim: 64, interDim: 64, nTotal: 4, coldIds: [2u, 3u]));
        Assert.Equal((int)strixe2.ExpertStrideBytes, strixe2.GetColdExpertSpan(0).Length);
        Assert.True(mgr.RegisterStrixe2ColdLayer(1, strixe2));
        Assert.True(mgr.IsStrixe2LayerFlatQuantAbsorbed(1));
        Assert.False(mgr.IsStrixe2LayerFlatQuantAbsorbed(0));

        // Token 1: Layer 0 misses -> async promotes expert 0; duplicate in-flight miss in same epoch must NOT orphan a second slab
        mgr.BeginTokenEpoch();
        mgr.BeginLayerPinEpoch();
        Assert.False(mgr.TryGetHit(0, 0, out _, out _));
        Assert.True(mgr.TryScheduleAsyncPromoteMiss(0, 0, allowEviction: true));
        Assert.False(mgr.TryScheduleAsyncPromoteMiss(0, 0, allowEviction: true));
        Assert.Equal(1, uploadCount);
        mgr.RecordFatePredictions(1, [2, 3]);
        Assert.True(mgr.TryScheduleFatePrefetch(1, 2));

        // Token 2: Wait barrier fires, Layer 0 expert 0 is a native hit, Layer 1 expert 2 is a Fate + STRIXE2 hit!
        mgr.BeginTokenEpoch();
        Assert.Equal(1, waitCount);
        mgr.BeginLayerPinEpoch();
        Assert.True(mgr.TryGetHit(0, 0, out int s0, out var tag0));
        Assert.Equal(ExpertSlabQuantTag.NativeGguf, tag0);
        Assert.True(s0 >= 0);

        mgr.BeginLayerPinEpoch();
        mgr.RecordActualExpertsForFateRecall(1, [2, 0]);
        Assert.True(mgr.TryGetHit(1, 2, out int s1, out var tag1));
        Assert.Equal(ExpertSlabQuantTag.Strixe2Htq2, tag1);
        Assert.True(s1 >= 0);

        var stats = mgr.GetStats();
        _output.WriteLine($"DynamicExpertSlabManager(Vulkan): hits={stats.Hits}, misses={stats.Misses}, fateIssued={stats.FatePrefetchesIssued}, fateHits={stats.FatePrefetchHits}, fateRecall={stats.FateRecallPercent:F1}%, strixe2Hits={stats.Strixe2Htq2SlabHits}");
        Assert.Equal(2, stats.Hits);
        Assert.Equal(2, stats.Misses);
        Assert.Equal(2, stats.UsedSlabs);
        Assert.Equal(2, stats.Promotions);
        Assert.Equal(1, stats.FatePrefetchesIssued);
        Assert.Equal(1, stats.FatePrefetchHits);
        Assert.Equal(50.0, stats.FateRecallPercent, precision: 2);
        Assert.Equal(1, stats.Strixe2ColdLayersRegistered);
        Assert.Equal(1, stats.Strixe2Htq2SlabHits);
        Assert.Equal(2, uploadCount);
        Assert.Equal(1, strixeUploads);
    }

    private static byte[] BuildMinimalStrixe2(uint layerId, int dim, int interDim, uint nTotal, uint[] coldIds)
    {
        int stride = Strixe2Container.ComputeExpertStrideBytes(dim, interDim);
        byte[] buf = new byte[Strixe2Container.HeaderPageBytes + coldIds.Length * stride];
        using var ms = new MemoryStream(buf, writable: true);
        using var bw = new BinaryWriter(ms, Encoding.ASCII, leaveOpen: true);
        bw.Write(Encoding.ASCII.GetBytes("STRIXE2\0"));
        bw.Write(2u);
        bw.Write(layerId);
        bw.Write((uint)dim);
        bw.Write((uint)interDim);
        bw.Write(nTotal);
        bw.Write(nTotal - (uint)coldIds.Length);
        bw.Write((uint)coldIds.Length);
        bw.Write((uint)stride);
        bw.Write((ulong)Strixe2Container.HeaderPageBytes);
        bw.Write((ulong)Strixe2Container.HeaderPageBytes);
        bw.Write(Strixe2Container.FlagHasExpertIdMap | Strixe2Container.FlagFlatQuantAbsorbed);
        foreach (uint id in coldIds) bw.Write(id);
        return buf;
    }
}
