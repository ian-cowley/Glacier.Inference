namespace Glacier.Inference.Tests;

using System;
using Glacier.Inference.Gpu;
using Xunit;

public sealed unsafe class RopeSplitCudaTests
{
    [CudaFact(requireModel: false)]
    public void RopeSplitInVram_MatchesCpu_ForVideo128AndAudio64()
    {
        using var driver = NativeGpuDriver.CreateCuda(0);
        byte[] cubin = KernelCompiler.GetOrCompileKernels(driver.ArchString);
        driver.MakeCurrent();
        driver.Check(driver.ModuleLoadData(out IntPtr module, cubin), "cuModuleLoadData");
        try
        {
            driver.Check(driver.ModuleGetFunction(out IntPtr fn, module, "rope_split_in_vram"), "cuModuleGetFunction(rope_split_in_vram)");
            VerifyCase(driver, fn, tokens: 12, heads: 8, headDim: 128);
            VerifyCase(driver, fn, tokens: 16, heads: 6, headDim: 64);

            driver.Check(driver.ModuleGetFunction(out IntPtr fnHb, module, "rope_split_headband_in_vram"), "cuModuleGetFunction(rope_split_headband_in_vram)");
            VerifyHeadBandCase(driver, fnHb, tokens: 12, heads: 32, headDim: 128);
            VerifyHeadBandCase(driver, fnHb, tokens: 16, heads: 32, headDim: 64);
        }
        finally
        {
            driver.ModuleUnload(module);
        }
    }

    private static void VerifyHeadBandCase(NativeGpuDriver driver, IntPtr fn, int tokens, int heads, int headDim)
    {
        int half = headDim / 2;
        int dim = heads * headDim;
        var rng = new Random(99 + headDim);
        var qkCpu = new float[tokens * dim];
        var qkGpu = new float[tokens * dim];
        var cos = new float[tokens * heads * half];
        var sin = new float[tokens * heads * half];

        for (int i = 0; i < qkCpu.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2.0 - 1.0);
            qkCpu[i] = v;
            qkGpu[i] = v;
        }
        for (int t = 0; t < tokens; t++)
        {
            for (int h = 0; h < heads; h++)
            {
                int cb = (t * heads + h) * half;
                for (int i = 0; i < half; i++)
                {
                    double ang = (t + 0.5) / Math.Pow(10000.0, (double)(h * half + i) / (heads * half));
                    cos[cb + i] = (float)Math.Cos(ang);
                    sin[cb + i] = (float)Math.Sin(ang);
                }
            }
        }

        for (int t = 0; t < tokens; t++)
        {
            for (int h = 0; h < heads; h++)
            {
                int cb = (t * heads + h) * half;
                int b = (t * heads + h) * headDim;
                for (int i = 0; i < half; i++)
                {
                    float x0 = qkCpu[b + i];
                    float x1 = qkCpu[b + half + i];
                    float c = cos[cb + i];
                    float s = sin[cb + i];
                    qkCpu[b + i] = x0 * c - x1 * s;
                    qkCpu[b + half + i] = x1 * c + x0 * s;
                }
            }
        }

        nuint qkBytes = (nuint)(qkGpu.Length * sizeof(float));
        nuint csBytes = (nuint)(cos.Length * sizeof(float));
        IntPtr dQk = driver.AllocateDevice(qkBytes);
        IntPtr dCos = driver.AllocateDevice(csBytes);
        IntPtr dSin = driver.AllocateDevice(csBytes);
        try
        {
            fixed (float* pQk = qkGpu)
            fixed (float* pCos = cos)
            fixed (float* pSin = sin)
            {
                driver.CopyToDevice(dQk, (IntPtr)pQk, qkBytes);
                driver.CopyToDevice(dCos, (IntPtr)pCos, csBytes);
                driver.CopyToDevice(dSin, (IntPtr)pSin, csBytes);

                int localTokens = tokens;
                int localHeads = heads;
                int localHeadDim = headDim;
                void** args = stackalloc void*[6];
                args[0] = &dQk;
                args[1] = &dCos;
                args[2] = &dSin;
                args[3] = &localTokens;
                args[4] = &localHeads;
                args[5] = &localHeadDim;

                uint blockDim = (uint)Math.Min(64, half);
                driver.Check(
                    driver.LaunchKernel(fn, (uint)tokens, (uint)heads, 1, blockDim, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero),
                    "LaunchKernel(rope_split_headband_in_vram)");
                driver.Synchronize();
                driver.CopyToHost((IntPtr)pQk, dQk, qkBytes);
            }
        }
        finally
        {
            driver.FreeDevice(dQk);
            driver.FreeDevice(dCos);
            driver.FreeDevice(dSin);
        }

        float maxDiff = 0f;
        for (int i = 0; i < qkCpu.Length; i++)
            maxDiff = MathF.Max(maxDiff, MathF.Abs(qkCpu[i] - qkGpu[i]));
        Assert.InRange(maxDiff, 0f, 1e-5f);
    }

    private static void VerifyCase(NativeGpuDriver driver, IntPtr fn, int tokens, int heads, int headDim)
    {
        int half = headDim / 2;
        int dim = heads * headDim;
        var rng = new Random(42 + headDim);
        var qkCpu = new float[tokens * dim];
        var qkGpu = new float[tokens * dim];
        var cos = new float[tokens * half];
        var sin = new float[tokens * half];

        for (int i = 0; i < qkCpu.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2.0 - 1.0);
            qkCpu[i] = v;
            qkGpu[i] = v;
        }
        for (int t = 0; t < tokens; t++)
        {
            for (int i = 0; i < half; i++)
            {
                double ang = (t + 0.5) / Math.Pow(10000.0, (double)i / half);
                cos[t * half + i] = (float)Math.Cos(ang);
                sin[t * half + i] = (float)Math.Sin(ang);
            }
        }

        // Reference CPU split RoPE
        for (int t = 0; t < tokens; t++)
        {
            int cb = t * half;
            for (int h = 0; h < heads; h++)
            {
                int b = t * dim + h * headDim;
                for (int i = 0; i < half; i++)
                {
                    float x0 = qkCpu[b + i];
                    float x1 = qkCpu[b + half + i];
                    float c = cos[cb + i];
                    float s = sin[cb + i];
                    qkCpu[b + i] = x0 * c - x1 * s;
                    qkCpu[b + half + i] = x1 * c + x0 * s;
                }
            }
        }

        nuint qkBytes = (nuint)(qkGpu.Length * sizeof(float));
        nuint csBytes = (nuint)(cos.Length * sizeof(float));
        IntPtr dQk = driver.AllocateDevice(qkBytes);
        IntPtr dCos = driver.AllocateDevice(csBytes);
        IntPtr dSin = driver.AllocateDevice(csBytes);
        try
        {
            fixed (float* pQk = qkGpu)
            fixed (float* pCos = cos)
            fixed (float* pSin = sin)
            {
                driver.CopyToDevice(dQk, (IntPtr)pQk, qkBytes);
                driver.CopyToDevice(dCos, (IntPtr)pCos, csBytes);
                driver.CopyToDevice(dSin, (IntPtr)pSin, csBytes);

                int localTokens = tokens;
                int localHeads = heads;
                int localHeadDim = headDim;
                void** args = stackalloc void*[6];
                args[0] = &dQk;
                args[1] = &dCos;
                args[2] = &dSin;
                args[3] = &localTokens;
                args[4] = &localHeads;
                args[5] = &localHeadDim;

                uint blockDim = (uint)Math.Min(64, half);
                driver.Check(
                    driver.LaunchKernel(fn, (uint)tokens, (uint)heads, 1, blockDim, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero),
                    "LaunchKernel(rope_split_in_vram)");
                driver.Synchronize();
                driver.CopyToHost((IntPtr)pQk, dQk, qkBytes);
            }
        }
        finally
        {
            driver.FreeDevice(dQk);
            driver.FreeDevice(dCos);
            driver.FreeDevice(dSin);
        }

        float maxDiff = 0f;
        for (int i = 0; i < qkCpu.Length; i++)
            maxDiff = MathF.Max(maxDiff, MathF.Abs(qkCpu[i] - qkGpu[i]));
        Assert.InRange(maxDiff, 0f, 1e-5f);
    }
}
