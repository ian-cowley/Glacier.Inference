namespace Glacier.Inference.Tests;

using System;
using System.Diagnostics;
using Glacier.Inference.Gpu;
using Xunit;
using Xunit.Abstractions;

public sealed unsafe class FlashBidirectionalAttentionCudaTests
{
    private readonly ITestOutputHelper _output;

    public FlashBidirectionalAttentionCudaTests(ITestOutputHelper output) => _output = output;

    [CudaFact(requireModel: false)]
    public void FlashBidirectionalAndCrossAttention_MatchReferenceAndSpeedUp()
    {
        using var driver = NativeGpuDriver.CreateCuda(0);
        byte[] cubin = KernelCompiler.GetOrCompileKernels(driver.ArchString);
        driver.MakeCurrent();
        driver.Check(driver.ModuleLoadData(out IntPtr module, cubin), "cuModuleLoadData");
        try
        {
            driver.Check(driver.ModuleGetFunction(out IntPtr fnRefBi, module, "attention_bidirectional_batch"), "GetFunction(refBi)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnFlashBi, module, "attention_bidirectional_flash_batch"), "GetFunction(flashBi)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnRefCross, module, "attention_cross_batch"), "GetFunction(refCross)");
            driver.Check(driver.ModuleGetFunction(out IntPtr fnFlashCross, module, "attention_cross_flash_batch"), "GetFunction(flashCross)");

            RunBidirectionalCase(driver, fnRefBi, fnFlashBi, heads: 32, headDim: 128, tokens: 1120);
            RunCrossCase(driver, fnRefCross, fnFlashCross, heads: 32, headDim: 64, qTokens: 1120, kvTokens: 128);
            RunCrossCase(driver, fnRefCross, fnFlashCross, heads: 16, headDim: 128, qTokens: 37, kvTokens: 29); // non-multiple edge case
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }

    private void RunBidirectionalCase(NativeGpuDriver driver, IntPtr fnRef, IntPtr fnFlash, int heads, int headDim, int tokens)
    {
        int dim = heads * headDim;
        var rng = new Random(101);
        var q = MakeRand(rng, tokens * dim);
        var k = MakeRand(rng, tokens * dim);
        var v = MakeRand(rng, tokens * dim);
        var outRef = new float[tokens * dim];
        var outFlash = new float[tokens * dim];
        float scale = 1f / MathF.Sqrt(headDim);

        nuint bytes = (nuint)(q.Length * sizeof(float));
        IntPtr dQ = driver.AllocateDevice(bytes);
        IntPtr dK = driver.AllocateDevice(bytes);
        IntPtr dV = driver.AllocateDevice(bytes);
        IntPtr dOR = driver.AllocateDevice(bytes);
        IntPtr dOF = driver.AllocateDevice(bytes);
        try
        {
            fixed (float* pQ = q) fixed (float* pK = k) fixed (float* pV = v)
            fixed (float* pOR = outRef) fixed (float* pOF = outFlash)
            {
                driver.CopyToDevice(dQ, (IntPtr)pQ, bytes);
                driver.CopyToDevice(dK, (IntPtr)pK, bytes);
                driver.CopyToDevice(dV, (IntPtr)pV, bytes);

                int lh = heads, lhd = headDim, lt = tokens;
                float ls = scale;

                void** aRef = stackalloc void*[8];
                aRef[0] = &dQ; aRef[1] = &dK; aRef[2] = &dV; aRef[3] = &dOR;
                aRef[4] = &lh; aRef[5] = &lhd; aRef[6] = &lt; aRef[7] = &ls;

                void** aFl = stackalloc void*[8];
                aFl[0] = &dQ; aFl[1] = &dK; aFl[2] = &dV; aFl[3] = &dOF;
                aFl[4] = &lh; aFl[5] = &lhd; aFl[6] = &lt; aFl[7] = &ls;

                uint flashGridY = (uint)((tokens + 31) / 32);

                // Warmup
                driver.Check(driver.LaunchKernel(fnRef, (uint)heads, (uint)tokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aRef, IntPtr.Zero), "ref warmup");
                driver.Check(driver.LaunchKernel(fnFlash, (uint)heads, flashGridY, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aFl, IntPtr.Zero), "flash warmup");
                driver.Synchronize();

                var sw = Stopwatch.StartNew();
                for (int i = 0; i < 3; i++)
                    driver.Check(driver.LaunchKernel(fnRef, (uint)heads, (uint)tokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aRef, IntPtr.Zero), "ref");
                driver.Synchronize();
                double refMs = sw.Elapsed.TotalMilliseconds / 3.0;

                sw.Restart();
                for (int i = 0; i < 3; i++)
                    driver.Check(driver.LaunchKernel(fnFlash, (uint)heads, flashGridY, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aFl, IntPtr.Zero), "flash");
                driver.Synchronize();
                double flashMs = sw.Elapsed.TotalMilliseconds / 3.0;

                driver.CopyToHost((IntPtr)pOR, dOR, bytes);
                driver.CopyToHost((IntPtr)pOF, dOF, bytes);

                float maxDiff = MaxAbsDiff(outRef, outFlash);
                _output.WriteLine($"[FlashBi {heads}x{headDim} N={tokens}] ref={refMs:F2} ms | flash={flashMs:F2} ms | speedup={refMs / Math.Max(1e-6, flashMs):F2}x | maxDiff={maxDiff:E3}");
                Assert.InRange(maxDiff, 0f, 1e-4f);
            }
        }
        finally
        {
            driver.FreeDevice(dQ); driver.FreeDevice(dK); driver.FreeDevice(dV);
            driver.FreeDevice(dOR); driver.FreeDevice(dOF);
        }
    }

    private void RunCrossCase(NativeGpuDriver driver, IntPtr fnRef, IntPtr fnFlash, int heads, int headDim, int qTokens, int kvTokens)
    {
        int dim = heads * headDim;
        var rng = new Random(202 + qTokens);
        var q = MakeRand(rng, qTokens * dim);
        var k = MakeRand(rng, kvTokens * dim);
        var v = MakeRand(rng, kvTokens * dim);
        var outRef = new float[qTokens * dim];
        var outFlash = new float[qTokens * dim];
        float scale = 1f / MathF.Sqrt(headDim);

        nuint qBytes = (nuint)(q.Length * sizeof(float));
        nuint kvBytes = (nuint)(k.Length * sizeof(float));
        IntPtr dQ = driver.AllocateDevice(qBytes);
        IntPtr dK = driver.AllocateDevice(kvBytes);
        IntPtr dV = driver.AllocateDevice(kvBytes);
        IntPtr dOR = driver.AllocateDevice(qBytes);
        IntPtr dOF = driver.AllocateDevice(qBytes);
        try
        {
            fixed (float* pQ = q) fixed (float* pK = k) fixed (float* pV = v)
            fixed (float* pOR = outRef) fixed (float* pOF = outFlash)
            {
                driver.CopyToDevice(dQ, (IntPtr)pQ, qBytes);
                driver.CopyToDevice(dK, (IntPtr)pK, kvBytes);
                driver.CopyToDevice(dV, (IntPtr)pV, kvBytes);

                int lh = heads, lhd = headDim, lqt = qTokens, lkt = kvTokens;
                float ls = scale;

                void** aRef = stackalloc void*[9];
                aRef[0] = &dQ; aRef[1] = &dK; aRef[2] = &dV; aRef[3] = &dOR;
                aRef[4] = &lh; aRef[5] = &lhd; aRef[6] = &lqt; aRef[7] = &lkt; aRef[8] = &ls;

                void** aFl = stackalloc void*[9];
                aFl[0] = &dQ; aFl[1] = &dK; aFl[2] = &dV; aFl[3] = &dOF;
                aFl[4] = &lh; aFl[5] = &lhd; aFl[6] = &lqt; aFl[7] = &lkt; aFl[8] = &ls;

                uint flashGridY = (uint)((qTokens + 31) / 32);

                driver.Check(driver.LaunchKernel(fnRef, (uint)heads, (uint)qTokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aRef, IntPtr.Zero), "refCross");
                driver.Check(driver.LaunchKernel(fnFlash, (uint)heads, flashGridY, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aFl, IntPtr.Zero), "flashCross");
                driver.Synchronize();

                driver.CopyToHost((IntPtr)pOR, dOR, qBytes);
                driver.CopyToHost((IntPtr)pOF, dOF, qBytes);

                float maxDiff = MaxAbsDiff(outRef, outFlash);
                _output.WriteLine($"[FlashCross {heads}x{headDim} Q={qTokens} KV={kvTokens}] maxDiff={maxDiff:E3}");
                Assert.InRange(maxDiff, 0f, 1e-4f);
            }
        }
        finally
        {
            driver.FreeDevice(dQ); driver.FreeDevice(dK); driver.FreeDevice(dV);
            driver.FreeDevice(dOR); driver.FreeDevice(dOF);
        }
    }

    private static float[] MakeRand(Random rng, int count)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i++)
            arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return arr;
    }

    private static float MaxAbsDiff(float[] a, float[] b)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++)
            m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }
}
