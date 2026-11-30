namespace Glacier.Inference.Tests;

using System;
using System.IO;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;
using Xunit;
using Xunit.Abstractions;

[Trait("Hardware", "Gpu")]
[Collection("SequentialGpu")]
public unsafe class GpuKernelValidationTests
{
    private readonly ITestOutputHelper _output;
    private static readonly string ModelPath = CudaFactAttribute.ModelPath;

    public GpuKernelValidationTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [CudaFact]
    public void InspectLayer0TypesAndCompareCpuVsGpu()
    {
        if (!File.Exists(ModelPath))
        {
            _output.WriteLine("Model file not found, skipping.");
            return;
        }

        using var gguf = GgufFile.Open(ModelPath);
        _output.WriteLine($"Arch: {gguf.Architecture}, layers: {gguf.BlockCount}, dim: {gguf.EmbeddingLength}");

        var qInfo = gguf.Tensors["blk.0.attn_q.weight"];
        var kInfo = gguf.Tensors["blk.0.attn_k.weight"];
        var vInfo = gguf.Tensors["blk.0.attn_v.weight"];
        var outAttnInfo = gguf.Tensors["blk.0.attn_output.weight"];
        var gateInfo = gguf.Tensors["blk.0.ffn_gate.weight"];
        var upInfo = gguf.Tensors["blk.0.ffn_up.weight"];
        var downInfo = gguf.Tensors["blk.0.ffn_down.weight"];
        var lmHeadInfo = gguf.Tensors["output.weight"];

        _output.WriteLine($"Q type: {qInfo.Type}, dims: [{string.Join(", ", qInfo.Dimensions)}]");
        _output.WriteLine($"K type: {kInfo.Type}, dims: [{string.Join(", ", kInfo.Dimensions)}]");
        _output.WriteLine($"V type: {vInfo.Type}, dims: [{string.Join(", ", vInfo.Dimensions)}]");
        _output.WriteLine($"AttnOut type: {outAttnInfo.Type}, dims: [{string.Join(", ", outAttnInfo.Dimensions)}]");
        _output.WriteLine($"Gate type: {gateInfo.Type}, dims: [{string.Join(", ", gateInfo.Dimensions)}]");
        _output.WriteLine($"Up type: {upInfo.Type}, dims: [{string.Join(", ", upInfo.Dimensions)}]");
        _output.WriteLine($"Down type: {downInfo.Type}, dims: [{string.Join(", ", downInfo.Dimensions)}]");
        _output.WriteLine($"LM Head type: {lmHeadInfo.Type}, dims: [{string.Join(", ", lmHeadInfo.Dimensions)}]");

        if (!GpuContext.IsSupported)
        {
            _output.WriteLine("GPU not supported, skipping GPU comparison.");
            return;
        }

        using var gpu = new GpuContext();
        byte[] cubin = KernelCompiler.GetOrCompileKernels("sm_89");
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ4K, module, "gemv_q4_k"), "ModuleGetFunction");

        // Compare first 4 rows of Q matrix
        int dim = (int)qInfo.Dimensions[0]; // 3584
        int mRows = 4;
        float[] x = new float[dim];
        for (int i = 0; i < dim; i++) x[i] = 0.1f * ((i % 7) - 3);

        float[] yCpu = new float[mRows];
        BlockQ4_K* pW = (BlockQ4_K*)gguf.GetTensorPointer(qInfo);
        int nb = dim / 256;

        fixed (float* pX = x)
        {
            for (int r = 0; r < mRows; r++)
            {
                yCpu[r] = QuantKernels.VecDotQ4_K(pW + (nuint)r * (nuint)nb, pX, dim);
            }
        }

        // Run on GPU
        IntPtr dX = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        IntPtr dY = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        nuint wBytes = (nuint)(mRows * nb * sizeof(BlockQ4_K));
        IntPtr dW = gpu.AllocateDevice(wBytes);

        fixed (float* pX = x)
        {
            gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)(dim * sizeof(float)));
            gpu.CopyToDevice(dW, (IntPtr)pW, wBytes);
        }

        // Launch kernel
        void* pDY = &dY;
        void* pDX = &dX;
        void* pDW = &dW;
        int kCols = dim;
        void* pK = &kCols;
        void* pM = &mRows;
        void*[] args = [pDY, pDX, pDW, pK, pM];

        fixed (void** pArgs = args)
        {
            CuDriver.Check(CuDriver.LaunchKernel(
                fnGemvQ4K,
                1, 1, 1,
                128, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pArgs, IntPtr.Zero), "LaunchKernel");
        }

        float[] yGpu = new float[mRows];
        fixed (float* pYGpu = yGpu)
        {
            gpu.CopyToHost((IntPtr)pYGpu, dY, (nuint)(mRows * sizeof(float)));
        }

        for (int r = 0; r < mRows; r++)
        {
            _output.WriteLine($"[Q4_K] Row {r}: CPU = {yCpu[r]:F6}, GPU = {yGpu[r]:F6}, Diff = {Math.Abs(yCpu[r] - yGpu[r]):F6}");
        }

        gpu.FreeDevice(dX);
        gpu.FreeDevice(dY);
        gpu.FreeDevice(dW);

        // Now test Q6_K on V weight
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ6K, module, "gemv_q6_k"), "ModuleGetFunction(gemv_q6_k)");
        BlockQ6_K* pWV = (BlockQ6_K*)gguf.GetTensorPointer(vInfo);
        float[] yCpuV = new float[mRows];
        fixed (float* pX = x)
        {
            for (int r = 0; r < mRows; r++)
            {
                yCpuV[r] = QuantKernels.VecDotQ6_K(pWV + (nuint)r * (nuint)nb, pX, dim);
            }
        }

        dX = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        dY = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        nuint wVBytes = (nuint)(mRows * nb * sizeof(BlockQ6_K));
        dW = gpu.AllocateDevice(wVBytes);

        fixed (float* pX = x)
        {
            gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)(dim * sizeof(float)));
            gpu.CopyToDevice(dW, (IntPtr)pWV, wVBytes);
        }

        pDY = &dY;
        pDX = &dX;
        pDW = &dW;
        pK = &kCols;
        pM = &mRows;
        args = [pDY, pDX, pDW, pK, pM];

        fixed (void** pArgs = args)
        {
            CuDriver.Check(CuDriver.LaunchKernel(
                fnGemvQ6K,
                1, 1, 1,
                128, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pArgs, IntPtr.Zero), "LaunchKernel(gemv_q6_k)");
        }

        float[] yGpuV = new float[mRows];
        fixed (float* pYGpuV = yGpuV)
        {
            gpu.CopyToHost((IntPtr)pYGpuV, dY, (nuint)(mRows * sizeof(float)));
        }

        for (int r = 0; r < mRows; r++)
        {
            _output.WriteLine($"[Q6_K] Row {r}: CPU = {yCpuV[r]:F6}, GPU = {yGpuV[r]:F6}, Diff = {Math.Abs(yCpuV[r] - yGpuV[r]):F6}");
        }

        gpu.FreeDevice(dX);
        gpu.FreeDevice(dY);
        gpu.FreeDevice(dW);

        // Test RMSNorm
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRmsNorm, module, "rms_norm_kernel"), "ModuleGetFunction(rms_norm_kernel)");
        float[] normWeight = new float[dim];
        for (int i = 0; i < dim; i++) normWeight[i] = 1.0f;
        float[] xNormCpu = new float[dim];
        fixed (float* pX = x, pNormW = normWeight, pDst = xNormCpu)
        {
            QuantKernels.RMSNorm(pX, pNormW, pDst, dim, 1e-5f);
        }

        IntPtr dNormIn = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        IntPtr dNormW = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        IntPtr dNormOut = gpu.AllocateDevice((nuint)(dim * sizeof(float)));

        fixed (float* pX = x, pNormW = normWeight)
        {
            gpu.CopyToDevice(dNormIn, (IntPtr)pX, (nuint)(dim * sizeof(float)));
            gpu.CopyToDevice(dNormW, (IntPtr)pNormW, (nuint)(dim * sizeof(float)));
        }

        float eps = 1e-5f;
        void* pDIn = &dNormIn;
        void* pDWn = &dNormW;
        void* pDOut = &dNormOut;
        int nSize = dim;
        void* pSize = &nSize;
        void* pEps = &eps;
        void*[] normArgs = [pDIn, pDWn, pDOut, pSize, pEps];

        fixed (void** pArgs = normArgs)
        {
            CuDriver.Check(CuDriver.LaunchKernel(
                fnRmsNorm,
                1, 1, 1,
                256, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pArgs, IntPtr.Zero), "LaunchKernel(rms_norm)");
        }

        float[] xNormGpu = new float[dim];
        fixed (float* pGpuNorm = xNormGpu)
        {
            gpu.CopyToHost((IntPtr)pGpuNorm, dNormOut, (nuint)(dim * sizeof(float)));
        }

        float maxNormDiff = 0f;
        for (int i = 0; i < dim; i++)
        {
            float d = Math.Abs(xNormCpu[i] - xNormGpu[i]);
            if (d > maxNormDiff) maxNormDiff = d;
        }
        _output.WriteLine($"[RMSNorm] CPU[0]={xNormCpu[0]:F6}, GPU[0]={xNormGpu[0]:F6}, MaxDiff={maxNormDiff:F6}");

        gpu.FreeDevice(dNormIn);
        gpu.FreeDevice(dNormW);
        gpu.FreeDevice(dNormOut);
    }

    [CudaFact]
    public void TestGemvQ4KAligned()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported) return;

        using var gguf = GgufFile.Open(ModelPath);
        var qInfo = gguf.Tensors["blk.0.attn_q.weight"];
        int dim = (int)qInfo.Dimensions[0];
        int mRows = 128; // Test 128 rows
        int nb = dim / 256;

        using var gpu = new GpuContext();
        byte[] cubin = KernelCompiler.GetOrCompileKernels("sm_89");
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ4K, module, "gemv_q4_k"), "ModuleGetFunction");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ4KAligned, module, "gemv_q4_k_aligned"), "ModuleGetFunction");

        BlockQ4_K* pW = (BlockQ4_K*)gguf.GetTensorPointer(qInfo);
        float[] x = new float[dim];
        for (int i = 0; i < dim; i++) x[i] = 0.05f * ((i % 11) - 5);

        // Repack into aligned buffers
        byte[] qsAligned = new byte[mRows * nb * 128];
        Half[] scalesAligned = new Half[mRows * nb * 16]; // 8 half2 = 16 Half per block

        BlockQ4_K* pSrc = pW;
        fixed (byte* pQs = qsAligned)
        fixed (Half* pSc = scalesAligned)
        {
            int totalBlocks = mRows * nb;
            for (int b = 0; b < totalBlocks; b++)
            {
                BlockQ4_K* blk = pSrc + b;
                byte* dstQsBlk = pQs + b * 128;
                Half* dstScBlk = pSc + b * 16;

                // Copy 128 bytes qs
                Buffer.MemoryCopy(blk->Qs, dstQsBlk, 128, 128);

                // Unpack scales & mins into FP16 half2
                float d = (float)blk->Delta;
                float dmin = (float)blk->DeltaMin;
                byte* sc = blk->Scales;

                for (int s = 0; s < 8; s++)
                {
                    byte sc_val, m_val;
                    if (s < 4)
                    {
                        sc_val = (byte)(sc[s] & 63);
                        m_val = (byte)(sc[s + 4] & 63);
                    }
                    else
                    {
                        sc_val = (byte)((sc[s + 4] & 0x0F) | ((sc[s - 4] >> 6) << 4));
                        m_val = (byte)((sc[s + 4] >> 4) | ((sc[s] >> 6) << 4));
                    }

                    dstScBlk[s * 2 + 0] = (Half)(d * sc_val);
                    dstScBlk[s * 2 + 1] = (Half)(dmin * m_val);
                }
            }
        }

        // Upload to GPU
        IntPtr dX = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        IntPtr dYStd = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        IntPtr dYAln = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        IntPtr dWStd = gpu.AllocateDevice((nuint)(mRows * nb * sizeof(BlockQ4_K)));
        IntPtr dWQs = gpu.AllocateDevice((nuint)qsAligned.Length);
        IntPtr dWScales = gpu.AllocateDevice((nuint)(scalesAligned.Length * sizeof(Half)));

        fixed (float* pX = x) gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)(dim * sizeof(float)));
        gpu.CopyToDevice(dWStd, (IntPtr)pW, (nuint)(mRows * nb * sizeof(BlockQ4_K)));
        fixed (byte* pQs = qsAligned) gpu.CopyToDevice(dWQs, (IntPtr)pQs, (nuint)qsAligned.Length);
        fixed (Half* pSc = scalesAligned) gpu.CopyToDevice(dWScales, (IntPtr)pSc, (nuint)(scalesAligned.Length * sizeof(Half)));

        // Launch standard
        uint blockSize = 128;
        uint gridSize = (uint)((mRows + 3) / 4);
        int kCols = dim; int m_rows = mRows;
        void* pDYS = &dYStd; void* pDX = &dX; void* pDWS = &dWStd; void* pK = &kCols; void* pM = &m_rows;
        void*[] argsStd = [pDYS, pDX, pDWS, pK, pM];
        fixed (void** pArgs = argsStd) CuDriver.LaunchKernel(fnGemvQ4K, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        // Launch aligned
        void* pDYA = &dYAln; void* pDWQs = &dWQs; void* pDWSc = &dWScales;
        void*[] argsAln = [pDYA, pDX, pDWQs, pDWSc, pK, pM];
        fixed (void** pArgs = argsAln) CuDriver.LaunchKernel(fnGemvQ4KAligned, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        float[] yStd = new float[mRows];
        float[] yAln = new float[mRows];
        fixed (float* p1 = yStd, p2 = yAln)
        {
            gpu.CopyToHost((IntPtr)p1, dYStd, (nuint)(mRows * sizeof(float)));
            gpu.CopyToHost((IntPtr)p2, dYAln, (nuint)(mRows * sizeof(float)));
        }

        float maxDiff = 0f;
        for (int i = 0; i < mRows; i++)
        {
            float diff = Math.Abs(yStd[i] - yAln[i]);
            if (diff > maxDiff) maxDiff = diff;
        }

        _output.WriteLine($"[TestGemvQ4KAligned] MaxDiff across {mRows} rows: {maxDiff:F6}");
        Assert.True(maxDiff < 0.001f, $"MaxDiff too large: {maxDiff}");

        // Now benchmark 1,000 iterations of both!
        int iters = 1000;
        CuDriver.CtxSynchronize();

        var swStd = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            fixed (void** pArgs = argsStd) CuDriver.LaunchKernel(fnGemvQ4K, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
        }
        CuDriver.CtxSynchronize();
        swStd.Stop();

        var swAln = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            fixed (void** pArgs = argsAln) CuDriver.LaunchKernel(fnGemvQ4KAligned, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
        }
        CuDriver.CtxSynchronize();
        swAln.Stop();

        _output.WriteLine($"[Benchmark 128 rows x 3584 cols]: Standard = {swStd.Elapsed.TotalMilliseconds / iters * 1000.0:F2} µs | Aligned = {swAln.Elapsed.TotalMilliseconds / iters * 1000.0:F2} µs ({swStd.Elapsed.TotalMilliseconds / swAln.Elapsed.TotalMilliseconds:F2}x faster!)");

        gpu.FreeDevice(dX); gpu.FreeDevice(dYStd); gpu.FreeDevice(dYAln);
        gpu.FreeDevice(dWStd); gpu.FreeDevice(dWQs); gpu.FreeDevice(dWScales);
    }

    [CudaFact]
    public void TestGemvFastKernels()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported) return;

        using var gguf = GgufFile.Open(ModelPath);
        var qInfo = gguf.Tensors["blk.0.attn_q.weight"];
        var vInfo = gguf.Tensors["blk.0.attn_v.weight"];
        var gateInfo = gguf.Tensors["blk.0.ffn_gate.weight"];
        var upInfo = gguf.Tensors["blk.0.ffn_up.weight"];

        int dim = (int)qInfo.Dimensions[0];
        int mRows = 128;
        int nb = dim / 256;

        using var gpu = new GpuContext();
        byte[] cubin = KernelCompiler.GetOrCompileKernels("sm_89");
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ4K, module, "gemv_q4_k"), "ModuleGetFunction(gemv_q4_k)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ4KFast, module, "gemv_q4_k_fast"), "ModuleGetFunction(gemv_q4_k_fast)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ6K, module, "gemv_q6_k"), "ModuleGetFunction(gemv_q6_k)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ6KFast, module, "gemv_q6_k_fast"), "ModuleGetFunction(gemv_q6_k_fast)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnSwigluFused, module, "gemv_q4_k_swiglu_fused"), "ModuleGetFunction(gemv_q4_k_swiglu_fused)");

        BlockQ4_K* pW = (BlockQ4_K*)gguf.GetTensorPointer(qInfo);
        BlockQ6_K* pWV = (BlockQ6_K*)gguf.GetTensorPointer(vInfo);
        BlockQ4_K* pGate = (BlockQ4_K*)gguf.GetTensorPointer(gateInfo);
        BlockQ4_K* pUp = (BlockQ4_K*)gguf.GetTensorPointer(upInfo);

        float[] x = new float[dim];
        for (int i = 0; i < dim; i++) x[i] = 0.05f * ((i % 11) - 5);

        // 1. Verify Q4_K Fast vs Standard vs CPU
        IntPtr dX = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        IntPtr dYStd = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        IntPtr dYFast = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        nuint wBytes = (nuint)(mRows * nb * sizeof(BlockQ4_K));
        IntPtr dW = gpu.AllocateDevice(wBytes);

        fixed (float* pX = x) gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)(dim * sizeof(float)));
        gpu.CopyToDevice(dW, (IntPtr)pW, wBytes);

        uint blockSize = 128;
        uint gridSize = (uint)((mRows + 3) / 4);
        IntPtr nullBias = IntPtr.Zero;
        IntPtr nullResidual = IntPtr.Zero;
        void* pNB = &nullBias; void* pNR = &nullResidual;

        int kCols = dim; int m_rows = mRows;
        void* pDYS = &dYStd; void* pDYF = &dYFast; void* pDX = &dX; void* pDW = &dW; void* pK = &kCols; void* pM = &m_rows;
        void*[] argsStd = [pDYS, pDX, pDW, pK, pM];
        void*[] argsFast = [pDYF, pDX, pDW, pK, pM, pNB, pNR];

        fixed (void** pArgs = argsStd) CuDriver.LaunchKernel(fnGemvQ4K, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
        fixed (void** pArgs = argsFast) CuDriver.LaunchKernel(fnGemvQ4KFast, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        float[] yStd = new float[mRows];
        float[] yFast = new float[mRows];
        fixed (float* p1 = yStd, p2 = yFast)
        {
            gpu.CopyToHost((IntPtr)p1, dYStd, (nuint)(mRows * sizeof(float)));
            gpu.CopyToHost((IntPtr)p2, dYFast, (nuint)(mRows * sizeof(float)));
        }

        float maxDiffQ4 = 0f;
        for (int i = 0; i < mRows; i++)
        {
            float diff = Math.Abs(yStd[i] - yFast[i]);
            if (diff > maxDiffQ4) maxDiffQ4 = diff;
        }
        _output.WriteLine($"[TestGemvFastKernels] Q4_K Fast vs Standard MaxDiff: {maxDiffQ4:F6}");
        Assert.True(maxDiffQ4 < 0.001f, $"Q4_K Fast maxDiff too high: {maxDiffQ4}");

        // 2. Verify Q6_K Fast vs Standard
        IntPtr dYVStd = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        IntPtr dYVFast = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        nuint wVBytes = (nuint)(mRows * nb * sizeof(BlockQ6_K));
        IntPtr dWV = gpu.AllocateDevice(wVBytes);
        gpu.CopyToDevice(dWV, (IntPtr)pWV, wVBytes);

        void* pDYVS = &dYVStd; void* pDYVF = &dYVFast; void* pDWV = &dWV;
        void*[] argsVStd = [pDYVS, pDX, pDWV, pK, pM];
        void*[] argsVFast = [pDYVF, pDX, pDWV, pK, pM, pNB, pNR];

        fixed (void** pArgs = argsVStd) CuDriver.LaunchKernel(fnGemvQ6K, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
        fixed (void** pArgs = argsVFast) CuDriver.LaunchKernel(fnGemvQ6KFast, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        float[] yVStd = new float[mRows];
        float[] yVFast = new float[mRows];
        fixed (float* p1 = yVStd, p2 = yVFast)
        {
            gpu.CopyToHost((IntPtr)p1, dYVStd, (nuint)(mRows * sizeof(float)));
            gpu.CopyToHost((IntPtr)p2, dYVFast, (nuint)(mRows * sizeof(float)));
        }

        float maxDiffQ6 = 0f;
        for (int i = 0; i < mRows; i++)
        {
            float diff = Math.Abs(yVStd[i] - yVFast[i]);
            if (diff > maxDiffQ6) maxDiffQ6 = diff;
        }
        _output.WriteLine($"[TestGemvFastKernels] Q6_K Fast vs Standard MaxDiff: {maxDiffQ6:F6}");
        Assert.True(maxDiffQ6 < 0.001f, $"Q6_K Fast maxDiff too high: {maxDiffQ6}");

        // 3. Verify Fused SwiGLU vs Sequential Gate + Up + SwiGLU
        IntPtr dGate = gpu.AllocateDevice(wBytes);
        IntPtr dUp = gpu.AllocateDevice(wBytes);
        IntPtr dYFused = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        gpu.CopyToDevice(dGate, (IntPtr)pGate, wBytes);
        gpu.CopyToDevice(dUp, (IntPtr)pUp, wBytes);

        void* pDYFused = &dYFused; void* pDGate = &dGate; void* pDUp = &dUp;
        void*[] argsFused = [pDYFused, pDX, pDGate, pDUp, pK, pM];
        fixed (void** pArgs = argsFused) CuDriver.LaunchKernel(fnSwigluFused, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        float[] yFused = new float[mRows];
        fixed (float* pF = yFused) gpu.CopyToHost((IntPtr)pF, dYFused, (nuint)(mRows * sizeof(float)));

        // Run Gate + Up separately with Fast GEMV and compute reference SwiGLU on host
        IntPtr dGateOut = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        IntPtr dUpOut = gpu.AllocateDevice((nuint)(mRows * sizeof(float)));
        void* pDGO = &dGateOut; void* pDUO = &dUpOut;
        void*[] argsGO = [pDGO, pDX, pDGate, pK, pM, pNB, pNR];
        void*[] argsUO = [pDUO, pDX, pDUp, pK, pM, pNB, pNR];
        fixed (void** pArgs = argsGO) CuDriver.LaunchKernel(fnGemvQ4KFast, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
        fixed (void** pArgs = argsUO) CuDriver.LaunchKernel(fnGemvQ4KFast, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        float[] gateHost = new float[mRows];
        float[] upHost = new float[mRows];
        fixed (float* pG = gateHost, pU = upHost)
        {
            gpu.CopyToHost((IntPtr)pG, dGateOut, (nuint)(mRows * sizeof(float)));
            gpu.CopyToHost((IntPtr)pU, dUpOut, (nuint)(mRows * sizeof(float)));
        }

        float maxDiffFused = 0f;
        for (int i = 0; i < mRows; i++)
        {
            float g = gateHost[i];
            float silu = g / (1.0f + MathF.Exp(-g));
            float expected = silu * upHost[i];
            float diff = Math.Abs(expected - yFused[i]);
            if (diff > maxDiffFused) maxDiffFused = diff;
        }
        _output.WriteLine($"[TestGemvFastKernels] Fused SwiGLU vs Ref MaxDiff: {maxDiffFused:F6}");
        Assert.True(maxDiffFused < 0.001f, $"Fused SwiGLU diff too high: {maxDiffFused}");

        // 4. Microbenchmark Standard vs Fast (1,000 iterations)
        int iters = 1000;
        CuDriver.CtxSynchronize();

        var swStd = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            fixed (void** pArgs = argsStd) CuDriver.LaunchKernel(fnGemvQ4K, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
        }
        CuDriver.CtxSynchronize();
        swStd.Stop();

        var swFast = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            fixed (void** pArgs = argsFast) CuDriver.LaunchKernel(fnGemvQ4KFast, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
        }
        CuDriver.CtxSynchronize();
        swFast.Stop();

        double usStd = swStd.Elapsed.TotalMilliseconds / iters * 1000.0;
        double usFast = swFast.Elapsed.TotalMilliseconds / iters * 1000.0;
        _output.WriteLine($"[Microbenchmark 128 rows x 3584 cols]: Standard Q4 = {usStd:F2} µs | Fast Q4 = {usFast:F2} µs ({usStd / usFast:F2}x speedup!)");

        gpu.FreeDevice(dX); gpu.FreeDevice(dYStd); gpu.FreeDevice(dYFast); gpu.FreeDevice(dW);
        gpu.FreeDevice(dYVStd); gpu.FreeDevice(dYVFast); gpu.FreeDevice(dWV);
        gpu.FreeDevice(dGate); gpu.FreeDevice(dUp); gpu.FreeDevice(dYFused); gpu.FreeDevice(dGateOut); gpu.FreeDevice(dUpOut);
    }

    [CudaFact]
    public void TestBatchedKernels()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported) return;

        using var gguf = GgufFile.Open(ModelPath);
        var qInfo = gguf.Tensors["blk.0.attn_q.weight"];
        int dim = (int)qInfo.Dimensions[0];
        int mRows = 128;
        int nb = dim / 256;
        int batchSize = 8;

        using var gpu = new GpuContext();
        byte[] cubin = KernelCompiler.GetOrCompileKernels("sm_89");
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ4KFast, module, "gemv_q4_k_fast"), "ModuleGetFunction(gemv_q4_k_fast)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemmBatch, module, "gemm_q4_k_batch"), "ModuleGetFunction(gemm_q4_k_batch)");

        BlockQ4_K* pW = (BlockQ4_K*)gguf.GetTensorPointer(qInfo);
        float[] xBatch = new float[batchSize * dim];
        for (int b = 0; b < batchSize; b++)
        {
            for (int i = 0; i < dim; i++)
            {
                xBatch[b * dim + i] = 0.05f * (((i + b * 3) % 11) - 5);
            }
        }

        IntPtr dXBatch = gpu.AllocateDevice((nuint)(batchSize * dim * sizeof(float)));
        IntPtr dYSeq = gpu.AllocateDevice((nuint)(batchSize * mRows * sizeof(float)));
        IntPtr dYBatch = gpu.AllocateDevice((nuint)(batchSize * mRows * sizeof(float)));
        nuint wBytes = (nuint)(mRows * nb * sizeof(BlockQ4_K));
        IntPtr dW = gpu.AllocateDevice(wBytes);

        fixed (float* pX = xBatch) gpu.CopyToDevice(dXBatch, (IntPtr)pX, (nuint)(batchSize * dim * sizeof(float)));
        gpu.CopyToDevice(dW, (IntPtr)pW, wBytes);

        uint blockSize = 128;
        uint gridSize = (uint)((mRows + 3) / 4);
        int kCols = dim; int m_rows = mRows;

        IntPtr nullBias = IntPtr.Zero;
        IntPtr nullResidual = IntPtr.Zero;
        void* pNB = &nullBias; void* pNR = &nullResidual;

        // 1. Run sequentially (like old prefill)
        for (int b = 0; b < batchSize; b++)
        {
            IntPtr dXSingle = dXBatch + b * dim * sizeof(float);
            IntPtr dYSingle = dYSeq + b * mRows * sizeof(float);
            void* pDY = &dYSingle; void* pDX = &dXSingle; void* pDW = &dW; void* pK = &kCols; void* pM = &m_rows;
            void*[] args = [pDY, pDX, pDW, pK, pM, pNB, pNR];
            fixed (void** pArgs = args) CuDriver.LaunchKernel(fnGemvQ4KFast, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
        }

        // 2. Run batched in a single kernel launch!
        int bSize = batchSize;
        void* pDYB = &dYBatch; void* pDXB = &dXBatch; void* pDWB = &dW; void* pKB = &kCols; void* pMB = &m_rows; void* pBS = &bSize;
        void*[] argsBatch = [pDYB, pDXB, pDWB, pKB, pMB, pBS, pNB, pNR];
        fixed (void** pArgs = argsBatch) CuDriver.LaunchKernel(fnGemmBatch, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        float[] ySeq = new float[batchSize * mRows];
        float[] yBatch = new float[batchSize * mRows];
        fixed (float* p1 = ySeq, p2 = yBatch)
        {
            gpu.CopyToHost((IntPtr)p1, dYSeq, (nuint)(batchSize * mRows * sizeof(float)));
            gpu.CopyToHost((IntPtr)p2, dYBatch, (nuint)(batchSize * mRows * sizeof(float)));
        }

        float maxDiff = 0f;
        for (int i = 0; i < batchSize * mRows; i++)
        {
            float diff = Math.Abs(ySeq[i] - yBatch[i]);
            if (diff > maxDiff) maxDiff = diff;
        }
        _output.WriteLine($"[TestBatchedKernels] Sequential vs Batched (B={batchSize}) MaxDiff: {maxDiff:F6}");
        Assert.True(maxDiff < 0.001f, $"Batched maxDiff too high: {maxDiff}");

        // 3. Benchmark sequential vs batched (500 iterations)
        int iters = 500;
        CuDriver.CtxSynchronize();

        var swSeq = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            for (int b = 0; b < batchSize; b++)
            {
                IntPtr dXSingle = dXBatch + b * dim * sizeof(float);
                IntPtr dYSingle = dYSeq + b * mRows * sizeof(float);
                void* pDY = &dYSingle; void* pDX = &dXSingle; void* pDW = &dW; void* pK = &kCols; void* pM = &m_rows;
                void*[] args = [pDY, pDX, pDW, pK, pM, pNB, pNR];
                fixed (void** pArgs = args) CuDriver.LaunchKernel(fnGemvQ4KFast, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
            }
        }
        CuDriver.CtxSynchronize();
        swSeq.Stop();

        var swBatch = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            fixed (void** pArgs = argsBatch) CuDriver.LaunchKernel(fnGemmBatch, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);
        }
        CuDriver.CtxSynchronize();
        swBatch.Stop();

        double usSeq = swSeq.Elapsed.TotalMilliseconds / iters * 1000.0;
        double usBatch = swBatch.Elapsed.TotalMilliseconds / iters * 1000.0;
        _output.WriteLine($"[Benchmark B={batchSize} x 128 rows]: Sequential = {usSeq:F2} µs | Batched = {usBatch:F2} µs ({usSeq / usBatch:F2}x faster!)");

        gpu.FreeDevice(dXBatch); gpu.FreeDevice(dYSeq); gpu.FreeDevice(dYBatch); gpu.FreeDevice(dW);
    }

    [CudaFact]
    public void ProfileForwardBreakdown()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported) return;

        using var gguf = GgufFile.Open(ModelPath);
        var weights = new ModelWeights(gguf);
        using var gpu = new GpuContext();
        using var gpuModel = new Qwen2GpuModel(gpu, weights);
        using var kv = new KVCache(weights.BlockCount, weights.HeadCountKv, weights.HeadDim, 128);

        float[] logits = new float[weights.VocabSize];

        // Warmup
        gpuModel.Forward(9707, 0, kv, logits);
        CuDriver.CtxSynchronize();

        // Benchmark with and without computeLogits
        var swLayers = System.Diagnostics.Stopwatch.StartNew();
        int iters = 10;
        for (int i = 0; i < iters; i++)
        {
            gpuModel.Forward(9707, i + 1, kv, logits, computeLogits: false);
        }
        CuDriver.CtxSynchronize();
        swLayers.Stop();

        var swAll = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            gpuModel.Forward(9707, i + 1, kv, logits, computeLogits: true);
        }
        CuDriver.CtxSynchronize();
        swAll.Stop();

        double msLayers = swLayers.Elapsed.TotalMilliseconds / iters;
        double msTotal = swAll.Elapsed.TotalMilliseconds / iters;
        double msLmHead = msTotal - msLayers;
        _output.WriteLine($"[Profile] Total: {msTotal:F2} ms ({1000.0/msTotal:F1} t/s) | 28 Layers: {msLayers:F2} ms ({1000.0/msLayers:F1} t/s) | LM Head: {msLmHead:F2} ms");
    }

    [CudaFact]
    public void DiagnoseLayerByLayer()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported) return;

        using var gguf = GgufFile.Open(ModelPath);
        var weights = new ModelWeights(gguf);
        using var gpu = new GpuContext();
        using var cpuModel = new Qwen2Model(weights);
        using var gpuModel = new Qwen2GpuModel(gpu, weights);

        int dim = weights.EmbeddingLength;
        int ffnDim = weights.FeedForwardLength;
        int qDim = weights.HeadCount * weights.HeadDim;
        int kvDim = weights.HeadCountKv * weights.HeadDim;

        int token = 9707;
        float[] hCpuX = new float[dim];
        float[] hCpuAttnNormX = new float[dim];
        float[] hCpuFfnNormX = new float[dim];
        float[] hCpuQ = new float[qDim];
        float[] hCpuK = new float[kvDim];
        float[] hCpuV = new float[kvDim];
        float[] hCpuAttnProj = new float[dim];
        float[] hCpuGate = new float[ffnDim];
        float[] hCpuUp = new float[ffnDim];
        float[] hCpuFfnAct = new float[ffnDim];
        float[] hCpuFfnOut = new float[dim];

        // 1. CPU Step
        fixed (float* pX = hCpuX, pAttnNormX = hCpuAttnNormX, pFfnNormX = hCpuFfnNormX, pQ = hCpuQ, pKey = hCpuK, pV = hCpuV,
                      pAttnProj = hCpuAttnProj, pGate = hCpuGate, pUp = hCpuUp, pAct = hCpuFfnAct, pFfnOut = hCpuFfnOut)
        {
            QuantKernels.ExtractEmbedding(weights.EmbdType, weights.EmbdWeight, token, pX, dim);
            var l0 = weights.Layers[0];

            QuantKernels.RMSNorm(pX, l0.AttnNormWeight, pAttnNormX, dim, weights.RmsNormEps);
            QuantKernels.MatVecMul(l0.QType, l0.QWeight, pAttnNormX, pQ, dim, qDim);
            for (int i = 0; i < qDim; i++) pQ[i] += l0.QBias[i];

            QuantKernels.MatVecMul(l0.KType, l0.KWeight, pAttnNormX, pKey, dim, kvDim);
            for (int i = 0; i < kvDim; i++) pKey[i] += l0.KBias[i];

            QuantKernels.MatVecMul(l0.VType, l0.VWeight, pAttnNormX, pV, dim, kvDim);
            for (int i = 0; i < kvDim; i++) pV[i] += l0.VBias[i];

            // FFN
            QuantKernels.RMSNorm(pX, l0.FfnNormWeight, pFfnNormX, dim, weights.RmsNormEps);
            QuantKernels.MatVecMul(l0.FfnGateType, l0.FfnGateWeight, pFfnNormX, pGate, dim, ffnDim);
            QuantKernels.MatVecMul(l0.FfnUpType, l0.FfnUpWeight, pFfnNormX, pUp, dim, ffnDim);
            QuantKernels.SwiGLU(pGate, pUp, pAct, ffnDim);
            QuantKernels.MatVecMul(l0.FfnDownType, l0.FfnDownWeight, pAct, pFfnOut, ffnDim, dim);
        }

        // 2. GPU Step - run forward on gpuModel but intercept buffers via reflection or test pointers
        byte[] cubin = KernelCompiler.GetOrCompileKernels("sm_89");
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ4K, module, "gemv_q4_k"), "ModuleGetFunction");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnGemvQ6K, module, "gemv_q6_k"), "ModuleGetFunction");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRmsNorm, module, "rms_norm_kernel"), "ModuleGetFunction");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnSwiglu, module, "swiglu_kernel"), "ModuleGetFunction");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnAddBias, module, "add_bias_kernel"), "ModuleGetFunction");
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnVecAdd, module, "vec_add_kernel"), "ModuleGetFunction");

        var lw0 = weights.Layers[0];
        // Allocate device buffers
        IntPtr dX = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        IntPtr dNormX = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        IntPtr dQ = gpu.AllocateDevice((nuint)(qDim * sizeof(float)));
        IntPtr dAttnNorm = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        gpu.CopyToDevice(dAttnNorm, (IntPtr)lw0.AttnNormWeight, (nuint)(dim * sizeof(float)));

        nuint qBytes = (nuint)GgufTypes.GetRowBytes(lw0.QType, dim) * (nuint)qDim;
        IntPtr dQW = gpu.AllocateDevice(qBytes);
        gpu.CopyToDevice(dQW, (IntPtr)lw0.QWeight, qBytes);
        IntPtr dQBias = gpu.AllocateDevice((nuint)(qDim * sizeof(float)));
        gpu.CopyToDevice(dQBias, (IntPtr)lw0.QBias, (nuint)(qDim * sizeof(float)));

        // Copy embedding
        fixed (float* pX = hCpuX) gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)(dim * sizeof(float)));

        // Run RMSNorm
        float eps = weights.RmsNormEps;
        void* pDIn = &dX; void* pDWn = &dAttnNorm; void* pDOut = &dNormX; int nSize = dim; void* pSize = &nSize; void* pEps = &eps;
        void*[] normArgs = [pDIn, pDWn, pDOut, pSize, pEps];
        fixed (void** pArgs = normArgs) CuDriver.LaunchKernel(fnRmsNorm, 1, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        float[] hGpuNormX = new float[dim];
        fixed (float* p = hGpuNormX) gpu.CopyToHost((IntPtr)p, dNormX, (nuint)(dim * sizeof(float)));
        float normDiff = 0f;
        for (int i = 0; i < dim; i++) normDiff = Math.Max(normDiff, Math.Abs(hCpuAttnNormX[i] - hGpuNormX[i]));
        _output.WriteLine($"Step 1 [Attn RMSNorm] MaxDiff: {normDiff:F6}");

        // Run Q GEMV
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridSize = (uint)((qDim + numWarps - 1) / numWarps);
        void* pDY = &dQ; void* pDX = &dNormX; void* pDW = &dQW; int kCols = dim; void* pK = &kCols; int mRows = qDim; void* pM = &mRows;
        void*[] gemvArgs = [pDY, pDX, pDW, pK, pM];
        fixed (void** pArgs = gemvArgs) CuDriver.LaunchKernel(fnGemvQ4K, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        // Run Add Bias
        gridSize = (uint)((qDim + 255) / 256);
        void* pBias = &dQBias;
        void*[] biasArgs = [pDY, pBias, pM];
        fixed (void** pArgs = biasArgs) CuDriver.LaunchKernel(fnAddBias, gridSize, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        float[] hGpuQ = new float[qDim];
        fixed (float* p = hGpuQ) gpu.CopyToHost((IntPtr)p, dQ, (nuint)(qDim * sizeof(float)));
        float qDiff = 0f;
        for (int i = 0; i < qDim; i++) qDiff = Math.Max(qDiff, Math.Abs(hCpuQ[i] - hGpuQ[i]));
        _output.WriteLine($"Step 2 [Q GEMV + Bias] MaxDiff: {qDiff:F6}");

        // Now test FFN SwiGLU + Down
        IntPtr dFfnNorm = gpu.AllocateDevice((nuint)(dim * sizeof(float)));
        gpu.CopyToDevice(dFfnNorm, (IntPtr)lw0.FfnNormWeight, (nuint)(dim * sizeof(float)));
        void* pDFfnNorm = &dFfnNorm;
        void*[] ffnNormArgs = [pDIn, pDFfnNorm, pDOut, pSize, pEps];
        fixed (void** pArgs = ffnNormArgs) CuDriver.LaunchKernel(fnRmsNorm, 1, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        nuint gateBytes = (nuint)GgufTypes.GetRowBytes(lw0.FfnGateType, dim) * (nuint)ffnDim;
        IntPtr dGateW = gpu.AllocateDevice(gateBytes);
        gpu.CopyToDevice(dGateW, (IntPtr)lw0.FfnGateWeight, gateBytes);
        nuint upBytes = (nuint)GgufTypes.GetRowBytes(lw0.FfnUpType, dim) * (nuint)ffnDim;
        IntPtr dUpW = gpu.AllocateDevice(upBytes);
        gpu.CopyToDevice(dUpW, (IntPtr)lw0.FfnUpWeight, upBytes);
        nuint downBytes = (nuint)GgufTypes.GetRowBytes(lw0.FfnDownType, ffnDim) * (nuint)dim;
        IntPtr dDownW = gpu.AllocateDevice(downBytes);
        gpu.CopyToDevice(dDownW, (IntPtr)lw0.FfnDownWeight, downBytes);

        IntPtr dGate = gpu.AllocateDevice((nuint)(ffnDim * sizeof(float)));
        IntPtr dUp = gpu.AllocateDevice((nuint)(ffnDim * sizeof(float)));
        IntPtr dAct = gpu.AllocateDevice((nuint)(ffnDim * sizeof(float)));
        IntPtr dFfnOut = gpu.AllocateDevice((nuint)(dim * sizeof(float)));

        // Gate GEMV
        gridSize = (uint)((ffnDim + numWarps - 1) / numWarps);
        void* pDGate = &dGate; mRows = ffnDim;
        void*[] gateArgs = [pDGate, pDX, &dGateW, pK, pM];
        fixed (void** pArgs = gateArgs) CuDriver.LaunchKernel(fnGemvQ4K, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        // Up GEMV
        void* pDUp = &dUp;
        void*[] upArgs = [pDUp, pDX, &dUpW, pK, pM];
        fixed (void** pArgs = upArgs) CuDriver.LaunchKernel(fnGemvQ4K, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        // SwiGLU
        gridSize = (uint)((ffnDim + 255) / 256);
        void* pDAct = &dAct;
        void*[] swigluArgs = [pDGate, pDUp, pDAct, pM];
        fixed (void** pArgs = swigluArgs) CuDriver.LaunchKernel(fnSwiglu, gridSize, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        // Down GEMV (Q6_K)
        gridSize = (uint)((dim + numWarps - 1) / numWarps);
        void* pDFfnOut = &dFfnOut; int kColsFfn = ffnDim; void* pKFfn = &kColsFfn; int mRowsDim = dim; void* pMDim = &mRowsDim;
        void*[] downArgs = [pDFfnOut, pDAct, &dDownW, pKFfn, pMDim];
        fixed (void** pArgs = downArgs) CuDriver.LaunchKernel(fnGemvQ6K, gridSize, 1, 1, blockSize, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, IntPtr.Zero);

        float[] hGpuFfnOut = new float[dim];
        fixed (float* p = hGpuFfnOut) gpu.CopyToHost((IntPtr)p, dFfnOut, (nuint)(dim * sizeof(float)));
        float ffnDiff = 0f;
        for (int i = 0; i < dim; i++) ffnDiff = Math.Max(ffnDiff, Math.Abs(hCpuFfnOut[i] - hGpuFfnOut[i]));
        _output.WriteLine($"Step 3 [FFN Down GEMV] MaxDiff: {ffnDiff:F6}");
    }

    [CudaFact]
    public void TestForwardPassCpuVsGpu()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported)
        {
            _output.WriteLine("Model or GPU not available, skipping.");
            return;
        }

        using var gguf = GgufFile.Open(ModelPath);
        var weights = new ModelWeights(gguf);
        using var gpu = new GpuContext();
        using var cpuModel = new Qwen2Model(weights);
        using var gpuModel = new Qwen2GpuModel(gpu, weights);

        using var kvCpu = new KVCache(weights.BlockCount, weights.HeadCountKv, weights.HeadDim, 128);
        using var kvGpu = new KVCache(weights.BlockCount, weights.HeadCountKv, weights.HeadDim, 128);

        float[] logitsCpu = new float[weights.VocabSize];
        float[] logitsGpu = new float[weights.VocabSize];

        int token = 9707; // "Hello"

        cpuModel.Forward(token, 0, kvCpu, logitsCpu);
        gpuModel.Forward(token, 0, kvGpu, logitsGpu);

        // Find argmax for CPU
        int bestCpuToken = 0;
        float bestCpuLogit = float.MinValue;
        for (int i = 0; i < weights.VocabSize; i++)
        {
            if (logitsCpu[i] > bestCpuLogit)
            {
                bestCpuLogit = logitsCpu[i];
                bestCpuToken = i;
            }
        }

        // Find argmax for GPU
        int bestGpuToken = 0;
        float bestGpuLogit = float.MinValue;
        for (int i = 0; i < weights.VocabSize; i++)
        {
            if (logitsGpu[i] > bestGpuLogit)
            {
                bestGpuLogit = logitsGpu[i];
                bestGpuToken = i;
            }
        }

        _output.WriteLine($"CPU Best Token: {bestCpuToken} (logit={bestCpuLogit:F4})");
        _output.WriteLine($"GPU Best Token: {bestGpuToken} (logit={bestGpuLogit:F4})");

        float maxDiff = 0f;
        for (int i = 0; i < weights.VocabSize; i++)
        {
            float d = Math.Abs(logitsCpu[i] - logitsGpu[i]);
            if (d > maxDiff) maxDiff = d;
        }
        _output.WriteLine($"Max Logits Diff: {maxDiff:F4}");
    }

    [CudaFact]
    public void TestBatchedPromptPrefillVsSequential()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported)
        {
            _output.WriteLine("Model or GPU not available, skipping.");
            return;
        }

        using var gguf = GgufFile.Open(ModelPath);
        var weights = new ModelWeights(gguf);
        using var gpu = new GpuContext();
        using var kvDummy = new KVCache(weights.BlockCount, weights.HeadCountKv, weights.HeadDim, 128);

        int[] promptTokens = [9707, 11, 1879, 374, 279, 151644, 872, 198, 271, 1059, 318, 555]; // 12 tokens
        float[] logitsSeq = new float[weights.VocabSize];
        float[] logitsBatch = new float[weights.VocabSize];

        // 1. Run Sequential Forward
        using (var gpuModelSeq = new Qwen2GpuModel(gpu, weights))
        {
            var swSeq = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < promptTokens.Length - 1; i++)
            {
                gpuModelSeq.Forward(promptTokens[i], i, kvDummy, Span<float>.Empty, computeLogits: false);
            }
            gpuModelSeq.Forward(promptTokens[^1], promptTokens.Length - 1, kvDummy, logitsSeq, computeLogits: true);
            swSeq.Stop();
            _output.WriteLine($"Sequential Prefill ({promptTokens.Length} tokens): {swSeq.Elapsed.TotalMilliseconds:F2} ms ({(promptTokens.Length / swSeq.Elapsed.TotalSeconds):F1} t/s)");
        }

        // 2. Run Batched Forward
        using (var gpuModelBatch = new Qwen2GpuModel(gpu, weights))
        {
            var swBatch = System.Diagnostics.Stopwatch.StartNew();
            gpuModelBatch.ForwardBatch(promptTokens, 0, logitsBatch, computeLogits: true);
            swBatch.Stop();
            _output.WriteLine($"Batched Prefill    ({promptTokens.Length} tokens): {swBatch.Elapsed.TotalMilliseconds:F2} ms ({(promptTokens.Length / swBatch.Elapsed.TotalSeconds):F1} t/s)");
        }

        // Find argmax for Seq
        int bestSeqToken = 0;
        float bestSeqLogit = float.MinValue;
        for (int i = 0; i < weights.VocabSize; i++)
        {
            if (logitsSeq[i] > bestSeqLogit)
            {
                bestSeqLogit = logitsSeq[i];
                bestSeqToken = i;
            }
        }

        // Find argmax for Batch
        int bestBatchToken = 0;
        float bestBatchLogit = float.MinValue;
        for (int i = 0; i < weights.VocabSize; i++)
        {
            if (logitsBatch[i] > bestBatchLogit)
            {
                bestBatchLogit = logitsBatch[i];
                bestBatchToken = i;
            }
        }

        _output.WriteLine($"Sequential Best Token: {bestSeqToken} (logit={bestSeqLogit:F4})");
        _output.WriteLine($"Batched Best Token:    {bestBatchToken} (logit={bestBatchLogit:F4})");

        float maxDiff = 0f;
        for (int i = 0; i < weights.VocabSize; i++)
        {
            float d = Math.Abs(logitsSeq[i] - logitsBatch[i]);
            if (d > maxDiff) maxDiff = d;
        }
        _output.WriteLine($"Max Logits Diff (Seq vs Batch): {maxDiff:F6}");

        float maxTol = Environment.GetEnvironmentVariable("GLACIER_NO_CUDA_Q8_GEMV") == "1" ? 0.05f : 1.5f;
        Assert.Equal(bestSeqToken, bestBatchToken);
        Assert.True(maxDiff < maxTol, $"Max diff between batched and sequential prefill too high: {maxDiff} (tol={maxTol})");
    }

    [CudaFact]
    public void ProfileForwardPassBreakdown()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported) return;

        using var gguf = GgufFile.Open(ModelPath);
        var weights = new ModelWeights(gguf);
        using var gpu = new GpuContext();
        using var kvDummy = new KVCache(weights.BlockCount, weights.HeadCountKv, weights.HeadDim, 128);
        using var model = new Qwen2GpuModel(gpu, weights);

        float[] logits = new float[weights.VocabSize];

        // Warmup
        model.Forward(9707, 0, kvDummy, logits, computeLogits: true);

        CuDriver.EventCreate(out IntPtr evStart, 0);
        CuDriver.EventCreate(out IntPtr evMid, 0);
        CuDriver.EventCreate(out IntPtr evEnd, 0);

        // Run 10 iterations to get average GPU layer time
        int iters = 10;
        CuDriver.EventRecord(evStart, IntPtr.Zero);
        for (int i = 0; i < iters; i++)
        {
            model.Forward(9707, i + 1, kvDummy, Span<float>.Empty, computeLogits: false);
        }
        CuDriver.EventRecord(evMid, IntPtr.Zero);

        for (int i = 0; i < iters; i++)
        {
            model.Forward(9707, i + 1, kvDummy, logits, computeLogits: true);
        }
        CuDriver.EventRecord(evEnd, IntPtr.Zero);
        CuDriver.EventSynchronize(evEnd);

        CuDriver.EventElapsedTime(out float layersOnlyMs, evStart, evMid);
        CuDriver.EventElapsedTime(out float fullMs, evMid, evEnd);

        float avgLayersMs = layersOnlyMs / iters;
        float avgFullMs = fullMs / iters;
        float avgLmHeadMs = avgFullMs - avgLayersMs;

        _output.WriteLine($"[PROFILE] 28 Transformer Layers: {avgLayersMs:F2} ms ({(1000f / avgLayersMs):F1} t/s)");
        _output.WriteLine($"[PROFILE] LM Head (Vocab 152K):  {avgLmHeadMs:F2} ms");
        _output.WriteLine($"[PROFILE] Full Forward Pass:     {avgFullMs:F2} ms ({(1000f / avgFullMs):F1} t/s)");

        CuDriver.EventDestroy(evStart);
        CuDriver.EventDestroy(evMid);
        CuDriver.EventDestroy(evEnd);
    }

    [CudaFact]
    public void ProfileBatchedPrefill()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported) return;

        using var gguf = GgufFile.Open(ModelPath);
        var weights = new ModelWeights(gguf);
        using var gpu = new GpuContext();
        using var model = new Qwen2GpuModel(gpu, weights);

        float[] logits = new float[weights.VocabSize];

        foreach (int promptLen in new[] { 32, 64, 128 })
        {
            int[] tokens = new int[promptLen];
            for (int i = 0; i < promptLen; i++) tokens[i] = 1000 + i;

            // Warmup
            model.ForwardBatch(tokens, 0, logits, computeLogits: true);
            CuDriver.CtxSynchronize();

            var sw = System.Diagnostics.Stopwatch.StartNew();
            int iters = 5;
            for (int it = 0; it < iters; it++)
            {
                model.ForwardBatch(tokens, 0, logits, computeLogits: true);
            }
            CuDriver.CtxSynchronize();
            sw.Stop();

            double ms = sw.Elapsed.TotalMilliseconds / iters;
            double tps = promptLen / (ms / 1000.0);
            _output.WriteLine($"[BATCH PREFILL] Prompt {promptLen,3} tokens: {ms:F2} ms ({tps:F1} tokens/sec)");
        }
    }

    [CudaFact]
    public void TestEndToEndAutoregressiveGeneration()
    {
        if (!File.Exists(ModelPath) || !GpuContext.IsSupported) return;

        using var session = new InferenceSession(ModelPath, maxSeqLen: 512);
        _output.WriteLine($"Session active device: {session.ActiveDevice}");

        var options = new SamplingOptions { MaxTokens = 30, Temperature = 0.0f }; // Greedy
        var result = session.GenerateAsync(
            "Why is the sky blue?",
            options,
            formatChat: true,
            onToken: t => _output.WriteLine($"[TOKEN EMIT] '{t}'")).GetAwaiter().GetResult();

        _output.WriteLine($"FinishReason: {result.FinishReason}");
        _output.WriteLine($"Generated tokens: {result.Metrics.GeneratedTokens}");
        _output.WriteLine($"Full text: \"{result.Text}\"");

        Assert.Contains("blue", result.Text, StringComparison.OrdinalIgnoreCase);
    }

    [CudaFact]
    public void TestM8KernelsMatchFp32Reference()
    {
        if (!GpuContext.IsSupported) return;

        using var gpu = new GpuContext();
        byte[] cubin = KernelCompiler.GetOrCompileKernels(gpu.ArchString);
        CuDriver.Check(CuDriver.ModuleLoadData(out IntPtr module, cubin), "ModuleLoadData");

        var rng = new Random(1337);
        byte[] MakeBlocks(int blocks, int blkBytes, double maxScale, params int[] halfOffsets)
        {
            var data = new byte[blocks * blkBytes];
            rng.NextBytes(data);
            for (int b = 0; b < blocks; b++)
            {
                foreach (int ho in halfOffsets)
                {
                    float s = (float)((rng.NextDouble() * 2.0 - 1.0) * maxScale);
                    BitConverter.TryWriteBytes(data.AsSpan(b * blkBytes + ho, 2), (Half)s);
                }
            }
            return data;
        }

        float[] MakeFloats(int n, float amp = 0.5f)
        {
            var f = new float[n];
            for (int i = 0; i < n; i++) f[i] = amp * (float)(rng.NextDouble() * 2.0 - 1.0);
            return f;
        }

        void AssertRelClose(string name, float[] expected, float[] actual, double absTol, double relTol)
        {
            double maxAbs = 0, maxRel = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"{name}[{i}] non-finite: {actual[i]}");
                double err = Math.Abs(expected[i] - actual[i]);
                double den = Math.Max(absTol, Math.Abs(expected[i]));
                maxAbs = Math.Max(maxAbs, err);
                maxRel = Math.Max(maxRel, err / den);
                Assert.True(err <= absTol + relTol * Math.Abs(expected[i]),
                    $"{name}[{i}] mismatch: exp={expected[i]:F5}, act={actual[i]:F5}, err={err:F5}");
            }
            _output.WriteLine($"[PARITY OK] {name}: len={expected.Length}, maxAbs={maxAbs:E2}, maxRel={maxRel:P2}");
        }

        try
        {
            const int K = 3584, M_ODD = 129, M_MMA = 71, B_MMA = 37;
            int nb = K / 256, nb32 = K / 32;
            // Exact multiples of 0.001f with block max = 0.127f so Q8_1 quantization error is ~0 (tests exact dp4a math).
            float[] xVec = new float[K];
            for (int blk = 0; blk < nb32; blk++)
            {
                xVec[blk * 32] = (blk % 2 == 0) ? 0.127f : -0.127f;
                for (int j = 1; j < 32; j++) xVec[blk * 32 + j] = (rng.Next(-60, 61)) * 0.001f;
            }
            float[] normW = MakeFloats(K, 1.0f);
            float[] biasVec = MakeFloats(M_ODD, 0.25f);
            float[] resInit = MakeFloats(M_ODD, 0.5f);
            float[] xMat = MakeFloats(B_MMA * K);

            IntPtr dX = gpu.AllocateDevice((nuint)(K * sizeof(float)));
            IntPtr dNW = gpu.AllocateDevice((nuint)(K * sizeof(float)));
            IntPtr dBias = gpu.AllocateDevice((nuint)(M_ODD * sizeof(float)));
            IntPtr dRes1 = gpu.AllocateDevice((nuint)(M_ODD * sizeof(float)));
            IntPtr dRes2 = gpu.AllocateDevice((nuint)(M_ODD * sizeof(float)));
            IntPtr dNorm1 = gpu.AllocateDevice((nuint)(K * sizeof(float)));
            IntPtr dNorm2 = gpu.AllocateDevice((nuint)(K * sizeof(float)));
            IntPtr dQ1 = gpu.AllocateDevice((nuint)K);
            IntPtr dQ2 = gpu.AllocateDevice((nuint)K);
            IntPtr dDS1 = gpu.AllocateDevice((nuint)(nb32 * 8));
            IntPtr dDS2 = gpu.AllocateDevice((nuint)(nb32 * 8));
            IntPtr dY1 = gpu.AllocateDevice((nuint)(M_MMA * Math.Max(B_MMA, 2) * sizeof(float)));
            IntPtr dY2 = gpu.AllocateDevice((nuint)(M_MMA * Math.Max(B_MMA, 2) * sizeof(float)));
            IntPtr dXMat = gpu.AllocateDevice((nuint)(B_MMA * K * sizeof(float)));
            IntPtr dNull = IntPtr.Zero;

            try
            {
                fixed (float* px = xVec, pnw = normW, pxm = xMat, pb = biasVec)
                {
                    gpu.CopyToDevice(dX, (IntPtr)px, (nuint)(K * sizeof(float)));
                    gpu.CopyToDevice(dNW, (IntPtr)pnw, (nuint)(K * sizeof(float)));
                    gpu.CopyToDevice(dBias, (IntPtr)pb, (nuint)(M_ODD * sizeof(float)));
                    gpu.CopyToDevice(dXMat, (IntPtr)pxm, (nuint)(B_MMA * K * sizeof(float)));
                }

                // 1. rms_norm_q8_1_kernel vs rms_norm_kernel + quantize_q8_1_vec at K=3584
                CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRms, module, "rms_norm_kernel"), "rms_norm_kernel");
                CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnQuant, module, "quantize_q8_1_vec"), "quantize_q8_1_vec");
                CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnRmsQ8, module, "rms_norm_q8_1_kernel"), "rms_norm_q8_1_kernel");

                int sz = K; float eps = 1e-5f;
                void** pRms = stackalloc void*[5];
                pRms[0] = &dX; pRms[1] = &dNW; pRms[2] = &dNorm1; pRms[3] = &sz; pRms[4] = &eps;
                CuDriver.Check(CuDriver.LaunchKernel(fnRms, 1, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pRms, IntPtr.Zero), "rms_norm");

                void** pQ1 = stackalloc void*[4];
                pQ1[0] = &dNorm1; pQ1[1] = &dQ1; pQ1[2] = &dDS1; pQ1[3] = &sz;
                CuDriver.Check(CuDriver.LaunchKernel(fnQuant, (uint)((nb32 + 31) / 32), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pQ1, IntPtr.Zero), "quant1");

                void** pRmsQ8 = stackalloc void*[7];
                pRmsQ8[0] = &dX; pRmsQ8[1] = &dNW; pRmsQ8[2] = &dNorm2; pRmsQ8[3] = &dQ2; pRmsQ8[4] = &dDS2; pRmsQ8[5] = &sz; pRmsQ8[6] = &eps;
                CuDriver.Check(CuDriver.LaunchKernel(fnRmsQ8, 1, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pRmsQ8, IntPtr.Zero), "rms_norm_q8_1");

                float[] n1 = new float[K], n2 = new float[K];
                sbyte[] q1 = new sbyte[K], q2 = new sbyte[K];
                float[] ds1 = new float[nb32 * 2], ds2 = new float[nb32 * 2];
                fixed (float* pn1 = n1, pn2 = n2, pds1 = ds1, pds2 = ds2)
                fixed (sbyte* pq1 = q1, pq2 = q2)
                {
                    gpu.CopyToHost((IntPtr)pn1, dNorm1, (nuint)(K * sizeof(float)));
                    gpu.CopyToHost((IntPtr)pn2, dNorm2, (nuint)(K * sizeof(float)));
                    gpu.CopyToHost((IntPtr)pq1, dQ1, (nuint)K);
                    gpu.CopyToHost((IntPtr)pq2, dQ2, (nuint)K);
                    gpu.CopyToHost((IntPtr)pds1, dDS1, (nuint)(nb32 * 8));
                    gpu.CopyToHost((IntPtr)pds2, dDS2, (nuint)(nb32 * 8));
                }
                AssertRelClose("rms_norm_q8_1(dst)", n1, n2, 1e-5, 1e-5);
                AssertRelClose("rms_norm_q8_1(ds)", ds1, ds2, 1e-5, 1e-5);
                for (int i = 0; i < K; i++) Assert.InRange(Math.Abs(q1[i] - q2[i]), 0, 1);

                // Quantize xVec into dQ1, dDS1 for GEMV checks
                void** pQx = stackalloc void*[4];
                pQx[0] = &dX; pQx[1] = &dQ1; pQx[2] = &dDS1; pQx[3] = &sz;
                CuDriver.Check(CuDriver.LaunchKernel(fnQuant, (uint)((nb32 + 31) / 32), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pQx, IntPtr.Zero), "quantX");

                void RunGemvPair(IntPtr pY1, IntPtr pY2, IntPtr pX, IntPtr pQ, IntPtr pDS, IntPtr pBias, IntPtr pR1, IntPtr pR2, string fp32Name, string q8Name, byte[] weightsBytes, int mRows, double tol)
                {
                    IntPtr dW = gpu.AllocateDevice((nuint)weightsBytes.Length);
                    try
                    {
                        fixed (byte* pw = weightsBytes) gpu.CopyToDevice(dW, (IntPtr)pw, (nuint)weightsBytes.Length);
                        if (pR1 != IntPtr.Zero)
                        {
                            fixed (float* pr = resInit)
                            {
                                gpu.CopyToDevice(pR1, (IntPtr)pr, (nuint)(mRows * sizeof(float)));
                                gpu.CopyToDevice(pR2, (IntPtr)pr, (nuint)(mRows * sizeof(float)));
                            }
                        }
                        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnFp32, module, fp32Name), fp32Name);
                        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnQ8, module, q8Name), q8Name);

                        int k = K, m = mRows;
                        void** aFp = stackalloc void*[7];
                        aFp[0] = &pY1; aFp[1] = &pX; aFp[2] = &dW; aFp[3] = &k; aFp[4] = &m; aFp[5] = &pBias; aFp[6] = &pR1;
                        CuDriver.Check(CuDriver.LaunchKernel(fnFp32, (uint)((m + 3) / 4), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aFp, IntPtr.Zero), fp32Name);

                        void** aQ8 = stackalloc void*[8];
                        aQ8[0] = &pY2; aQ8[1] = &pQ; aQ8[2] = &pDS; aQ8[3] = &dW; aQ8[4] = &k; aQ8[5] = &m; aQ8[6] = &pBias; aQ8[7] = &pR2;
                        CuDriver.Check(CuDriver.LaunchKernel(fnQ8, (uint)((m + 3) / 4), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aQ8, IntPtr.Zero), q8Name);

                        float[] y1 = new float[m], y2 = new float[m];
                        fixed (float* py1 = y1, py2 = y2)
                        {
                            gpu.CopyToHost((IntPtr)py1, pY1, (nuint)(m * sizeof(float)));
                            gpu.CopyToHost((IntPtr)py2, pY2, (nuint)(m * sizeof(float)));
                        }
                        AssertRelClose($"{q8Name} vs {fp32Name} (y)", y1, y2, 0.01, tol);
                        if (pR1 != IntPtr.Zero)
                        {
                            fixed (float* py1 = y1, py2 = y2)
                            {
                                gpu.CopyToHost((IntPtr)py1, pR1, (nuint)(m * sizeof(float)));
                                gpu.CopyToHost((IntPtr)py2, pR2, (nuint)(m * sizeof(float)));
                            }
                            AssertRelClose($"{q8Name} vs {fp32Name} (res)", y1, y2, 0.01, tol);
                        }
                    }
                    finally { gpu.FreeDevice(dW); }
                }

                byte[] wQ4K = MakeBlocks(M_ODD * nb, 144, 0.004, 0, 2);
                byte[] wQ4KUp = MakeBlocks(M_ODD * nb, 144, 0.004, 0, 2);
                byte[] wQ5K = MakeBlocks(M_ODD * nb, 176, 0.004, 0, 2);
                byte[] wQ6K = MakeBlocks(M_ODD * nb, 210, 0.001, 208);
                byte[] wQ8_0 = MakeBlocks(M_ODD * nb32, 34, 0.004, 0);

                RunGemvPair(dY1, dY2, dX, dQ1, dDS1, dBias, dRes1, dRes2, "gemv_q4_k_fast", "gemv_q4_k_q8", wQ4K, M_ODD, 0.002);
                RunGemvPair(dY1, dY2, dX, dQ1, dDS1, dBias, dRes1, dRes2, "gemv_q5_k",      "gemv_q5_k_q8", wQ5K, M_ODD, 0.002);
                RunGemvPair(dY1, dY2, dX, dQ1, dDS1, dBias, dRes1, dRes2, "gemv_q6_k_fast", "gemv_q6_k_q8", wQ6K, M_ODD, 0.002);
                RunGemvPair(dY1, dY2, dX, dQ1, dDS1, dBias, dRes1, dRes2, "gemv_q8_0",      "gemv_q8_0_q8", wQ8_0, M_ODD, 0.002);

                // Fused SwiGLU Q8 check
                IntPtr dWg = gpu.AllocateDevice((nuint)(M_ODD * nb * 144));
                IntPtr dWu = gpu.AllocateDevice((nuint)(M_ODD * nb * 144));
                try
                {
                    fixed (byte* pwg = wQ4K, pwu = wQ4KUp)
                    {
                        gpu.CopyToDevice(dWg, (IntPtr)pwg, (nuint)(M_ODD * nb * 144));
                        gpu.CopyToDevice(dWu, (IntPtr)pwu, (nuint)(M_ODD * nb * 144));
                    }
                    CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnSwFp, module, "gemv_q4_k_swiglu_fused"), "sw_fp");
                    CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnSwQ8, module, "gemv_q4_k_q8_swiglu"), "sw_q8");
                    int k = K, m = M_ODD;
                    void** aSwFp = stackalloc void*[6];
                    aSwFp[0] = &dY1; aSwFp[1] = &dX; aSwFp[2] = &dWg; aSwFp[3] = &dWu; aSwFp[4] = &k; aSwFp[5] = &m;
                    CuDriver.Check(CuDriver.LaunchKernel(fnSwFp, (uint)((m + 3) / 4), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aSwFp, IntPtr.Zero), "sw_fp");
                    void** aSwQ8 = stackalloc void*[7];
                    aSwQ8[0] = &dY2; aSwQ8[1] = &dQ1; aSwQ8[2] = &dDS1; aSwQ8[3] = &dWg; aSwQ8[4] = &dWu; aSwQ8[5] = &k; aSwQ8[6] = &m;
                    CuDriver.Check(CuDriver.LaunchKernel(fnSwQ8, (uint)((m + 3) / 4), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aSwQ8, IntPtr.Zero), "sw_q8");
                    float[] s1 = new float[m], s2 = new float[m];
                    fixed (float* ps1 = s1, ps2 = s2)
                    {
                        gpu.CopyToHost((IntPtr)ps1, dY1, (nuint)(m * sizeof(float)));
                        gpu.CopyToHost((IntPtr)ps2, dY2, (nuint)(m * sizeof(float)));
                    }
                    AssertRelClose("gemv_q4_k_q8_swiglu", s1, s2, 0.01, 0.005);
                }
                finally { gpu.FreeDevice(dWg); gpu.FreeDevice(dWu); }

                // Tensor Core MMA batch checks: Q4_K, Q5_K, Q6_K (at K=512, realistic weights)
                const int K_MMA = 512, nbMma = K_MMA / 256;
                void RunMmaPair(IntPtr pY1, IntPtr pY2, IntPtr pXMat, IntPtr pNull, string batchName, string mmaName, byte[] weightsBytes)
                {
                    IntPtr dW = gpu.AllocateDevice((nuint)weightsBytes.Length);
                    try
                    {
                        fixed (byte* pw = weightsBytes) gpu.CopyToDevice(dW, (IntPtr)pw, (nuint)weightsBytes.Length);
                        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnBat, module, batchName), batchName);
                        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnMma, module, mmaName), mmaName);
                        int k = K_MMA, m = M_MMA, b = B_MMA;
                        void** aBat = stackalloc void*[8];
                        aBat[0] = &pY1; aBat[1] = &pXMat; aBat[2] = &dW; aBat[3] = &k; aBat[4] = &m; aBat[5] = &b; aBat[6] = &pNull; aBat[7] = &pNull;
                        CuDriver.Check(CuDriver.LaunchKernel(fnBat, (uint)((m + 3) / 4), (uint)((b + 7) / 8), 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aBat, IntPtr.Zero), batchName);
                        void** aMma = stackalloc void*[8];
                        aMma[0] = &pY2; aMma[1] = &pXMat; aMma[2] = &dW; aMma[3] = &k; aMma[4] = &m; aMma[5] = &b; aMma[6] = &pNull; aMma[7] = &pNull;
                        CuDriver.Check(CuDriver.LaunchKernel(fnMma, (uint)((m + 63) / 64), (uint)((b + 63) / 64), 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aMma, IntPtr.Zero), mmaName);

                        float[] y1 = new float[b * m], y2 = new float[b * m];
                        fixed (float* py1 = y1, py2 = y2)
                        {
                            gpu.CopyToHost((IntPtr)py1, pY1, (nuint)(y1.Length * sizeof(float)));
                            gpu.CopyToHost((IntPtr)py2, pY2, (nuint)(y2.Length * sizeof(float)));
                        }
                        AssertRelClose($"{mmaName} vs {batchName}", y1, y2, 0.01, 0.005);
                    }
                    finally { gpu.FreeDevice(dW); }
                }

                RunMmaPair(dY1, dY2, dXMat, dNull, "gemm_q4_k_batch", "gemm_q4_k_mma", MakeBlocks(M_MMA * nbMma, 144, 0.004, 0, 2));
                RunMmaPair(dY1, dY2, dXMat, dNull, "gemm_q5_k_batch", "gemm_q5_k_mma", MakeBlocks(M_MMA * nbMma, 176, 0.004, 0, 2));
                RunMmaPair(dY1, dY2, dXMat, dNull, "gemm_q6_k_batch", "gemm_q6_k_mma", MakeBlocks(M_MMA * nbMma, 210, 0.001, 208));

                // INT8 Tensor Core MMA_Q8 batch checks (128x64 tiles with tail bounds M=135, B=67)
                const int M_Q8 = 135, B_Q8 = 67;
                int nb32Mma = K_MMA / 32;
                float[] xMatQ8 = new float[B_Q8 * K_MMA];
                for (int tok = 0; tok < B_Q8; tok++)
                {
                    for (int blk = 0; blk < nb32Mma; blk++)
                    {
                        int baseIdx = (tok * K_MMA) + blk * 32;
                        xMatQ8[baseIdx] = ((tok + blk) % 2 == 0) ? 0.127f : -0.127f;
                        for (int j = 1; j < 32; j++) xMatQ8[baseIdx + j] = (rng.Next(-60, 61)) * 0.001f;
                    }
                }
                IntPtr dXMatQ8 = gpu.AllocateDevice((nuint)(xMatQ8.Length * sizeof(float)));
                IntPtr dBatchQ = gpu.AllocateDevice((nuint)(B_Q8 * K_MMA));
                IntPtr dBatchDS = gpu.AllocateDevice((nuint)(B_Q8 * nb32Mma * 8));
                IntPtr dYQ8Bat = gpu.AllocateDevice((nuint)(B_Q8 * M_Q8 * sizeof(float)));
                IntPtr dYQ8Mma = gpu.AllocateDevice((nuint)(B_Q8 * M_Q8 * sizeof(float)));
                try
                {
                    fixed (float* pxq8 = xMatQ8) gpu.CopyToDevice(dXMatQ8, (IntPtr)pxq8, (nuint)(xMatQ8.Length * sizeof(float)));
                    CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnQuantB, module, "quantize_q8_1_batch"), "quantize_q8_1_batch");
                    int kQ8 = K_MMA, bQ8 = B_Q8;
                    void** aQB = stackalloc void*[5];
                    aQB[0] = &dXMatQ8; aQB[1] = &dBatchQ; aQB[2] = &dBatchDS; aQB[3] = &kQ8; aQB[4] = &bQ8;
                    CuDriver.Check(CuDriver.LaunchKernel(fnQuantB, (uint)((nb32Mma + 31) / 32), (uint)bQ8, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)aQB, IntPtr.Zero), "quantize_q8_1_batch");

                    void RunMmaQ8Pair(IntPtr pYBat, IntPtr pYMma, IntPtr pXMat, IntPtr pQ, IntPtr pDS, IntPtr pNull, string batchName, string mmaQ8Name, byte[] weightsBytes)
                    {
                        IntPtr dW = gpu.AllocateDevice((nuint)weightsBytes.Length);
                        try
                        {
                            fixed (byte* pw = weightsBytes) gpu.CopyToDevice(dW, (IntPtr)pw, (nuint)weightsBytes.Length);
                            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnBat, module, batchName), batchName);
                            CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnMma, module, mmaQ8Name), mmaQ8Name);
                            int k = K_MMA, m = M_Q8, b = B_Q8;
                            void** aBat = stackalloc void*[8];
                            aBat[0] = &pYBat; aBat[1] = &pXMat; aBat[2] = &dW; aBat[3] = &k; aBat[4] = &m; aBat[5] = &b; aBat[6] = &pNull; aBat[7] = &pNull;
                            CuDriver.Check(CuDriver.LaunchKernel(fnBat, (uint)((m + 3) / 4), (uint)((b + 7) / 8), 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aBat, IntPtr.Zero), batchName);

                            void** aMma = stackalloc void*[9];
                            aMma[0] = &pYMma; aMma[1] = &pQ; aMma[2] = &pDS; aMma[3] = &dW; aMma[4] = &k; aMma[5] = &m; aMma[6] = &b; aMma[7] = &pNull; aMma[8] = &pNull;
                            CuDriver.Check(CuDriver.LaunchKernel(fnMma, (uint)((m + 127) / 128), (uint)((b + 63) / 64), 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)aMma, IntPtr.Zero), mmaQ8Name);

                            float[] y1 = new float[b * m], y2 = new float[b * m];
                            fixed (float* py1 = y1, py2 = y2)
                            {
                                gpu.CopyToHost((IntPtr)py1, pYBat, (nuint)(y1.Length * sizeof(float)));
                                gpu.CopyToHost((IntPtr)py2, pYMma, (nuint)(y2.Length * sizeof(float)));
                            }
                            AssertRelClose($"{mmaQ8Name} vs {batchName}", y1, y2, 0.025, 0.015);
                        }
                        finally { gpu.FreeDevice(dW); }
                    }

                    RunMmaQ8Pair(dYQ8Bat, dYQ8Mma, dXMatQ8, dBatchQ, dBatchDS, dNull, "gemm_q4_k_batch", "gemm_q4_k_mma_q8", MakeBlocks(M_Q8 * nbMma, 144, 0.004, 0, 2));
                    RunMmaQ8Pair(dYQ8Bat, dYQ8Mma, dXMatQ8, dBatchQ, dBatchDS, dNull, "gemm_q5_k_batch", "gemm_q5_k_mma_q8", MakeBlocks(M_Q8 * nbMma, 176, 0.004, 0, 2));
                    RunMmaQ8Pair(dYQ8Bat, dYQ8Mma, dXMatQ8, dBatchQ, dBatchDS, dNull, "gemm_q6_k_batch", "gemm_q6_k_mma_q8", MakeBlocks(M_Q8 * nbMma, 210, 0.001, 208));
                    RunMmaQ8Pair(dYQ8Bat, dYQ8Mma, dXMatQ8, dBatchQ, dBatchDS, dNull, "gemm_q8_0_batch", "gemm_q8_0_mma_q8", MakeBlocks(M_Q8 * nb32Mma, 34, 0.01, 0));

                    // Fused QKV GEMV Q4_K Q8_1 parity check
                    const int Q_ROWS = 64, KV_ROWS = 32;
                    byte[] wQ = MakeBlocks(Q_ROWS * nb, 144, 0.004, 0, 2);
                    byte[] wK = MakeBlocks(KV_ROWS * nb, 144, 0.004, 0, 2);
                    byte[] wV = MakeBlocks(KV_ROWS * nb, 144, 0.004, 0, 2);
                    IntPtr dWQ = gpu.AllocateDevice((nuint)wQ.Length);
                    IntPtr dWK = gpu.AllocateDevice((nuint)wK.Length);
                    IntPtr dWV = gpu.AllocateDevice((nuint)wV.Length);
                    IntPtr dYq1 = gpu.AllocateDevice((nuint)(Q_ROWS * sizeof(float)));
                    IntPtr dYk1 = gpu.AllocateDevice((nuint)(KV_ROWS * sizeof(float)));
                    IntPtr dYv1 = gpu.AllocateDevice((nuint)(KV_ROWS * sizeof(float)));
                    IntPtr dYq2 = gpu.AllocateDevice((nuint)(Q_ROWS * sizeof(float)));
                    IntPtr dYk2 = gpu.AllocateDevice((nuint)(KV_ROWS * sizeof(float)));
                    IntPtr dYv2 = gpu.AllocateDevice((nuint)(KV_ROWS * sizeof(float)));
                    try
                    {
                        fixed (byte* pwq = wQ, pwk = wK, pwv = wV)
                        {
                            gpu.CopyToDevice(dWQ, (IntPtr)pwq, (nuint)wQ.Length);
                            gpu.CopyToDevice(dWK, (IntPtr)pwk, (nuint)wK.Length);
                            gpu.CopyToDevice(dWV, (IntPtr)pwv, (nuint)wV.Length);
                        }
                        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnQ8Single, module, "gemv_q4_k_q8"), "gemv_q4_k_q8");
                        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fnQkv, module, "gemv_qkv_q4_k_q8"), "gemv_qkv_q4_k_q8");
                        int kV = K, qR = Q_ROWS, kvR = KV_ROWS;
                        void** aS = stackalloc void*[8];
                        aS[0] = &dYq1; aS[1] = &dQ1; aS[2] = &dDS1; aS[3] = &dWQ; aS[4] = &kV; aS[5] = &qR; aS[6] = &dNull; aS[7] = &dNull;
                        CuDriver.Check(CuDriver.LaunchKernel(fnQ8Single, (uint)((Q_ROWS + 3) / 4), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aS, IntPtr.Zero), "q_single");
                        aS[0] = &dYk1; aS[3] = &dWK; aS[5] = &kvR;
                        CuDriver.Check(CuDriver.LaunchKernel(fnQ8Single, (uint)((KV_ROWS + 3) / 4), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aS, IntPtr.Zero), "k_single");
                        aS[0] = &dYv1; aS[3] = &dWV; aS[5] = &kvR;
                        CuDriver.Check(CuDriver.LaunchKernel(fnQ8Single, (uint)((KV_ROWS + 3) / 4), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aS, IntPtr.Zero), "v_single");

                        void** aQkv = stackalloc void*[14];
                        aQkv[0] = &dYq2; aQkv[1] = &dYk2; aQkv[2] = &dYv2;
                        aQkv[3] = &dQ1; aQkv[4] = &dDS1;
                        aQkv[5] = &dWQ; aQkv[6] = &dWK; aQkv[7] = &dWV;
                        aQkv[8] = &dNull; aQkv[9] = &dNull; aQkv[10] = &dNull;
                        aQkv[11] = &kV; aQkv[12] = &qR; aQkv[13] = &kvR;
                        CuDriver.Check(CuDriver.LaunchKernel(fnQkv, (uint)((Q_ROWS + 2 * KV_ROWS + 3) / 4), 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)aQkv, IntPtr.Zero), "gemv_qkv_q4_k_q8");

                        float[] yq1 = new float[Q_ROWS], yq2 = new float[Q_ROWS];
                        float[] yk1 = new float[KV_ROWS], yk2 = new float[KV_ROWS];
                        float[] yv1 = new float[KV_ROWS], yv2 = new float[KV_ROWS];
                        fixed (float* pyq1 = yq1, pyq2 = yq2, pyk1 = yk1, pyk2 = yk2, pyv1 = yv1, pyv2 = yv2)
                        {
                            gpu.CopyToHost((IntPtr)pyq1, dYq1, (nuint)(Q_ROWS * sizeof(float)));
                            gpu.CopyToHost((IntPtr)pyq2, dYq2, (nuint)(Q_ROWS * sizeof(float)));
                            gpu.CopyToHost((IntPtr)pyk1, dYk1, (nuint)(KV_ROWS * sizeof(float)));
                            gpu.CopyToHost((IntPtr)pyk2, dYk2, (nuint)(KV_ROWS * sizeof(float)));
                            gpu.CopyToHost((IntPtr)pyv1, dYv1, (nuint)(KV_ROWS * sizeof(float)));
                            gpu.CopyToHost((IntPtr)pyv2, dYv2, (nuint)(KV_ROWS * sizeof(float)));
                        }
                        AssertRelClose("gemv_qkv_q4_k_q8(Q)", yq1, yq2, 1e-5, 1e-5);
                        AssertRelClose("gemv_qkv_q4_k_q8(K)", yk1, yk2, 1e-5, 1e-5);
                        AssertRelClose("gemv_qkv_q4_k_q8(V)", yv1, yv2, 1e-5, 1e-5);
                    }
                    finally
                    {
                        gpu.FreeDevice(dWQ); gpu.FreeDevice(dWK); gpu.FreeDevice(dWV);
                        gpu.FreeDevice(dYq1); gpu.FreeDevice(dYk1); gpu.FreeDevice(dYv1);
                        gpu.FreeDevice(dYq2); gpu.FreeDevice(dYk2); gpu.FreeDevice(dYv2);
                    }
                }
                finally
                {
                    gpu.FreeDevice(dXMatQ8); gpu.FreeDevice(dBatchQ); gpu.FreeDevice(dBatchDS);
                    gpu.FreeDevice(dYQ8Bat); gpu.FreeDevice(dYQ8Mma);
                }
            }
            finally
            {
                gpu.FreeDevice(dX); gpu.FreeDevice(dNW);
                gpu.FreeDevice(dBias); gpu.FreeDevice(dRes1); gpu.FreeDevice(dRes2);
                gpu.FreeDevice(dNorm1); gpu.FreeDevice(dNorm2);
                gpu.FreeDevice(dQ1); gpu.FreeDevice(dQ2);
                gpu.FreeDevice(dDS1); gpu.FreeDevice(dDS2);
                gpu.FreeDevice(dY1); gpu.FreeDevice(dY2);
                gpu.FreeDevice(dXMat);
            }
        }
        finally
        {
            CuDriver.ModuleUnload(module);
        }
    }
}
