namespace Glacier.Inference.Tests;

using System;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Cli;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Quant;
using Xunit;

[Trait("Category", "Smoke")]
public sealed unsafe class Wave1ARemediationTests
{
    [Fact]
    public void D3D12TensorAlign_RejectsShortSourceAndNegativeOrOverflowCounts()
    {
        byte[] shortBuf = new byte[10];
        Assert.Throws<ArgumentException>(() => D3D12TensorAlign.AlignQ3K(shortBuf, 1));
        Assert.Throws<ArgumentException>(() => D3D12TensorAlign.AlignQ6K(shortBuf, 1));
        Assert.Throws<ArgumentException>(() => D3D12TensorAlign.AlignQ8_0(shortBuf, 1));
        Assert.Throws<ArgumentException>(() => D3D12TensorAlign.AlignIQ2_XXS(shortBuf, 1));
        Assert.Throws<ArgumentException>(() => D3D12TensorAlign.AlignIQ4_NL(shortBuf, 1));
        Assert.Throws<ArgumentException>(() => D3D12TensorAlign.AlignIQ3_S(shortBuf, 1));

        Assert.Throws<ArgumentOutOfRangeException>(() => D3D12TensorAlign.AlignQ3K(shortBuf, -1));
        Assert.Throws<ArgumentException>(() => D3D12TensorAlign.AlignQ3K(shortBuf, int.MaxValue));
        Assert.Equal((ulong)int.MaxValue * (ulong)int.MaxValue * sizeof(float),
            D3D12TensorAlign.GetAlignedTensorBytes(GgufType.BF16, int.MaxValue, int.MaxValue));
        Assert.Throws<ArgumentOutOfRangeException>(() => D3D12TensorAlign.GetAlignedTensorBytes(GgufType.Q3_K, -1, 256));
        Assert.Throws<ArgumentOutOfRangeException>(() => D3D12TensorAlign.GetAlignedTensorBytes(GgufType.Q3_K, 1, -256));
    }

    [Fact]
    public void MmapWeightBank_RejectsCorruptGmoeHeader()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"gmoe_corrupt_{Guid.NewGuid():N}.gmoe");
        try
        {
            var hdr = new MmapWeightBank.GmoeHeader
            {
                Magic = MmapWeightBank.GmoeMagic,
                Version = MmapWeightBank.CurrentVersion,
                NumLayers = 1,
                NumExperts = 1,
                ExpertRawBytes = 4096,
                PageAlignment = 3000, // not power of 2
                ExpertStrideBytes = 4096,
                HeaderSize = 64
            };
            byte[] buf = new byte[8192];
            MemoryMarshal.Write(buf, in hdr);
            File.WriteAllBytes(tmp, buf);

            Assert.Throws<InvalidDataException>(() => new MmapWeightBank(tmp));

            // Valid alignment but dimensions exceed file size (overflow attempt)
            hdr.PageAlignment = 4096;
            hdr.NumLayers = 1000;
            hdr.NumExperts = 1000;
            hdr.ExpertStrideBytes = long.MaxValue / 4;
            MemoryMarshal.Write(buf, in hdr);
            File.WriteAllBytes(tmp, buf);

            Assert.ThrowsAny<Exception>(() => new MmapWeightBank(tmp));
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public void MmapWeightBank_RejectsNegativeOrUnalignedNonGmoe()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"gmoe_raw_{Guid.NewGuid():N}.bin");
        try
        {
            File.WriteAllBytes(tmp, new byte[4096]);
            Assert.Throws<ArgumentException>(() => new MmapWeightBank(tmp, 1, 1, 4096, pageAlignment: 3000));
            Assert.Throws<InvalidDataException>(() => new MmapWeightBank(tmp, 2, 1, 4096, pageAlignment: 4096));
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public void KernelCompiler_RejectsPathTraversalTargetArch()
    {
        Assert.Throws<ArgumentException>(() => KernelCompiler.GetOrCompileKernels("../evil"));
        Assert.Throws<ArgumentException>(() => KernelCompiler.GetHipKernels("../../etc/passwd"));
        Assert.Throws<ArgumentException>(() => KernelCompiler.GetHipKernels("gfx1150;rm -rf /"));
    }

    [Fact]
    public void CommonCuh_GetScaleK3_UsesMemcpyInsteadOfMisalignedCast()
    {
        string path = Path.GetFullPath(Path.Combine(
            AppContext.BaseDirectory, "..", "..", "..", "..", "..",
            "src", "Glacier.Inference", "Gpu", "Kernels", "common.cuh"));
        if (!File.Exists(path)) return;
        string text = File.ReadAllText(path);
        int idx = text.IndexOf("get_scale_k3(", StringComparison.Ordinal);
        Assert.True(idx >= 0);
        string body = text.Substring(idx, Math.Min(400, text.Length - idx));
        Assert.DoesNotContain("*(const uint32_t*)(scales)", body);
        Assert.Contains("memcpy(&raw_aux0, scales", body);
    }

    [Fact]
    public void QuantizeQ4_0_ExtremeFiniteFloat_DoesNotInvertSign()
    {
        float[] src = new float[32];
        src[0] = 1e20f;
        src[1] = -1e20f;
        BlockQ4_0 blk;
        fixed (float* pSrc = src)
        {
            QuantKernels.QuantizeQ4_0(pSrc, &blk, 32);
        }
        int q0 = blk.Qs[0] & 0x0F;
        int q1 = blk.Qs[1] & 0x0F;
        Assert.Equal(15, q0);
        Assert.Equal(0, q1);
    }

    [Fact]
    public void SoftmaxTopK_AllNaNAndLargeExpertCount_AreSafe()
    {
        const int experts = 512;
        float[] logits = new float[experts];
        Array.Fill(logits, float.NaN);
        int[] idx = new int[4];
        float[] weights = new float[4];
        fixed (float* pLogits = logits, pW = weights)
        fixed (int* pIdx = idx)
        {
            QuantKernels.SoftmaxTopK(pLogits, experts, 4, pIdx, pW, normTopK: true);
        }
        for (int k = 0; k < 4; k++)
        {
            Assert.InRange(idx[k], 0, experts - 1);
            Assert.True(float.IsFinite(weights[k]) && weights[k] >= 0f);
        }

        float[] one = [1.0f];
        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            fixed (float* pL = one, pW = weights)
            fixed (int* pI = idx)
                QuantKernels.SoftmaxTopK(pL, 1, 0, pI, pW);
        });
    }

    [Fact]
    public void ProgramBounce_EndpointAndLoopbackHelpers()
    {
        Assert.True(Program.IsValidHttpEndpoint("http://127.0.0.1:18080"));
        Assert.True(Program.IsValidHttpEndpoint("https://example.com/v1"));
        Assert.False(Program.IsValidHttpEndpoint("file:///etc/passwd"));
        Assert.False(Program.IsValidHttpEndpoint("ftp://example.com"));
        Assert.True(Program.IsLoopbackHost("127.0.0.1"));
        Assert.True(Program.IsLoopbackHost("localhost"));
        Assert.True(Program.IsLoopbackHost("::1"));
        Assert.False(Program.IsLoopbackHost("0.0.0.0"));
    }

    [Fact]
    public void GgufTensorInfo_CheckedOverflowThrows()
    {
        var t = new GgufTensorInfo
        {
            Name = "overflow",
            DimensionsCount = 2,
            Dimensions = [ulong.MaxValue / 2 + 1, 4],
            Type = GgufType.F32,
            Offset = 0
        };
        Assert.Throws<OverflowException>(() => t.GetByteSize());
    }

    [Fact]
    public void NeuralZipArchive_RejectsInvalidPrecisionBits()
    {
        byte[] bad = new byte[48];
        bad[0] = (byte)'G'; bad[1] = (byte)'N'; bad[2] = (byte)'Z'; bad[3] = (byte)'1';
        bad[12] = 0; // invalid precisionBits
        Assert.Throws<InvalidDataException>(() => NeuralZipArchive.Decompress(
            bad,
            (_, _) => throw new InvalidOperationException("should not reach"),
            _ => []));
    }
}
