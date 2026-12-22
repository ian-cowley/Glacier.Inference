namespace Glacier.Inference.Tests;

using System;
using System.Buffers.Binary;
using System.Threading;
using Glacier.Inference.Gpu;
using Glacier.Inference.Gpu.Strix;
using Glacier.Inference.Quant;
using Xunit;

public sealed unsafe class Wave0HardeningTests
{
    private static byte[] MakeMinimalValidSpirv()
    {
        byte[] bytes = new byte[20];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, VulkanComputePipeline.SpirvMagicNumber);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4), 0x00010300u);
        return bytes;
    }

    [Fact]
    [Trait("Category", "Smoke")]
    public void VulkanComputePipeline_RejectsInvalidArgumentsBeforeNativeCalls()
    {
        byte[] valid = MakeMinimalValidSpirv();

        Assert.Throws<ArgumentException>(() =>
            VulkanComputePipeline.CreateShaderModule(IntPtr.Zero, valid));
        Assert.Throws<ArgumentException>(() =>
            VulkanComputePipeline.CreatePipeline(IntPtr.Zero, valid, 1, 0, out _, out _, out _));

        Assert.Throws<ArgumentException>(() =>
            VulkanComputePipeline.ValidateSpirvBytecode(new byte[16]));
        Assert.Throws<ArgumentException>(() =>
            VulkanComputePipeline.ValidateSpirvBytecode(new byte[21]));

        byte[] badMagic = MakeMinimalValidSpirv();
        BinaryPrimitives.WriteUInt32LittleEndian(badMagic, 0xDEADBEEFu);
        Assert.Throws<ArgumentException>(() =>
            VulkanComputePipeline.ValidateSpirvBytecode(badMagic));

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanComputePipeline.ValidatePipelineArguments(new IntPtr(1), valid, VulkanComputePipeline.MaxStorageBufferBindings + 1, 0));

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanComputePipeline.ValidatePipelineArguments(new IntPtr(1), valid, 2, 24));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanComputePipeline.ValidatePipelineArguments(new IntPtr(1), valid, 2, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanComputePipeline.ValidatePipelineArguments(new IntPtr(1), valid, 2, 256));

        VulkanComputePipeline.ValidatePipelineArguments(new IntPtr(1), valid, 64, 32);
    }

    [Fact]
    [Trait("Category", "Smoke")]
    public void Qwen4StrixNativeModel_ValidatesLogitsBufferBounds()
    {
        Qwen4StrixNativeModel.ValidateLogitsBuffer(128, 128, computeLogits: true);
        Qwen4StrixNativeModel.ValidateLogitsBuffer(128, 256, computeLogits: true);
        Qwen4StrixNativeModel.ValidateLogitsBuffer(128, 0, computeLogits: true);
        Qwen4StrixNativeModel.ValidateLogitsBuffer(128, 16, computeLogits: false);

        Assert.Throws<ArgumentException>(() =>
            Qwen4StrixNativeModel.ValidateLogitsBuffer(128, 64, computeLogits: true));
    }

    [Fact]
    [Trait("Category", "Smoke")]
    public void Qwen4StrixNativeModel_TrampolineCapturesManagedExceptionAndStopsNativeLoop()
    {
        byte[] piece = "tok\0"u8.ToArray();
        Exception? captured = Qwen4StrixNativeModel.InvokeNativeTokenTrampolineForTest(
            (id, text) => throw new InvalidOperationException($"boom:{id}:{text}"),
            42,
            piece,
            out int rc);

        Assert.Equal(1, rc);
        InvalidOperationException ioe = Assert.IsType<InvalidOperationException>(captured);
        Assert.Equal("boom:42:tok", ioe.Message);

        Exception? none = Qwen4StrixNativeModel.InvokeNativeTokenTrampolineForTest(
            (id, text) => id == 7 && text == "tok",
            7,
            piece,
            out int okRc);
        Assert.Null(none);
        Assert.Equal(0, okRc);
    }

    private static int s_poolHits;

    private static void ThrowOnCaller(int start, int end, nint ctx)
    {
        if (start == 0)
            throw new InvalidOperationException("caller-chunk-boom");
        Thread.Sleep(25);
        Interlocked.Add(ref s_poolHits, end - start);
    }

    private static void ThrowOnWorker(int start, int end, nint ctx)
    {
        if (start > 0)
            throw new InvalidOperationException("worker-chunk-boom");
        Interlocked.Add(ref s_poolHits, end - start);
    }

    private static void AccumulateItems(int start, int end, nint ctx)
    {
        Interlocked.Add(ref s_poolHits, end - start);
    }

    private static void ReentrantCallerThrowOuter(int start, int end, nint ctx)
    {
        if (start == 0)
            GlacierCpuPool.ParallelFor(64, &ThrowOnCaller, 0);
    }

    private static void ReentrantWorkerThrowOuter(int start, int end, nint ctx)
    {
        if (start == 0)
            GlacierCpuPool.ParallelFor(64, &ThrowOnWorker, 0);
    }

    [Fact]
    [Trait("Category", "Smoke")]
    public void GlacierCpuPool_DrainsOnCallerAndWorkerExceptionsAndRemainsReusable()
    {
        if (GlacierCpuPool.WorkerCount <= 1 || GlacierCpuPool.UseLegacyParallelFor)
            return;

        int active = Math.Min(GlacierCpuPool.WorkerCount, 64);
        int end0 = Math.Min((64 + active - 1) / active, 64);
        int expectedWorkerItems = 64 - end0;

        Interlocked.Exchange(ref s_poolHits, 0);
        InvalidOperationException callerEx = Assert.Throws<InvalidOperationException>(() =>
            GlacierCpuPool.ParallelFor(64, &ThrowOnCaller, 0));
        Assert.Equal("caller-chunk-boom", callerEx.Message);
        Assert.Equal(expectedWorkerItems, Volatile.Read(ref s_poolHits));

        Interlocked.Exchange(ref s_poolHits, 0);
        InvalidOperationException workerEx = Assert.Throws<InvalidOperationException>(() =>
            GlacierCpuPool.ParallelFor(64, &ThrowOnWorker, 0));
        Assert.Equal("worker-chunk-boom", workerEx.Message);
        Assert.Equal(end0, Volatile.Read(ref s_poolHits));

        Interlocked.Exchange(ref s_poolHits, 0);
        GlacierCpuPool.ParallelFor(64, &AccumulateItems, 0);
        Assert.Equal(64, Volatile.Read(ref s_poolHits));
    }

    [Fact]
    [Trait("Category", "Smoke")]
    public void GlacierCpuPool_ReentrantFallbackPropagatesUnwrappedExceptionsAndDrains()
    {
        if (GlacierCpuPool.WorkerCount <= 1)
            return;

        int active = Math.Min(GlacierCpuPool.WorkerCount, 64);
        int end0 = Math.Min((64 + active - 1) / active, 64);
        int expectedWorkerItems = 64 - end0;

        Interlocked.Exchange(ref s_poolHits, 0);
        InvalidOperationException callerEx = Assert.Throws<InvalidOperationException>(() =>
            GlacierCpuPool.ParallelFor(64, &ReentrantCallerThrowOuter, 0));
        Assert.Equal("caller-chunk-boom", callerEx.Message);
        Assert.Equal(expectedWorkerItems, Volatile.Read(ref s_poolHits));

        Interlocked.Exchange(ref s_poolHits, 0);
        InvalidOperationException workerEx = Assert.Throws<InvalidOperationException>(() =>
            GlacierCpuPool.ParallelFor(64, &ReentrantWorkerThrowOuter, 0));
        Assert.Equal("worker-chunk-boom", workerEx.Message);
        Assert.Equal(end0, Volatile.Read(ref s_poolHits));

        Interlocked.Exchange(ref s_poolHits, 0);
        GlacierCpuPool.ParallelFor(64, &AccumulateItems, 0);
        Assert.Equal(64, Volatile.Read(ref s_poolHits));
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void VulkanContext_InitializesAllHardwareDevicesAndGatesAmdProprietaryCoopMat()
    {
        var devices = VulkanContext.EnumerateDevices();
        if (devices.Count == 0)
            return;

        foreach (var dev in devices)
        {
            using var ctx = new VulkanContext(dev.Index);
            if (ctx.IsAmdProprietaryDriver)
            {
                Assert.False(ctx.HasCooperativeMatrixInt8Rdna3);
            }
        }

        int selected = Qwen35VulkanModel.FindVulkanDevice("AMD Radeon");
        Assert.InRange(selected, 0, devices.Count - 1);
    }
}
