namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Sampling;

public sealed unsafe partial class Qwen35CudaModel
{
    private IntPtr GetGemvFn(GgufType type) => type switch
    {
        GgufType.GgmlQ2_0 => _fnGemvGgmlQ2_0,
        GgufType.Q4_0 => _fnGemvQ4_0,
        GgufType.Q8_0 => _fnGemvQ8_0,
        GgufType.Q4_K => _fnGemvQ4K,
        GgufType.Q5_K => _fnGemvQ5K,
        GgufType.Q6_K => _fnGemvQ6K,
        GgufType.Q3_K => _fnGemvQ3K,
        GgufType.Q2_K => _fnGemvQ2K,
        GgufType.F16 => _fnGemvF16,
        GgufType.BF16 => _fnGemvBf16,
        GgufType.F32 => _fnGemvF32,
        _ => throw new NotSupportedException($"Unsupported CUDA GEMV weight type: {type}.")
    };

    private IntPtr GetGemmBatchFn(GgufType type, out int tokPerTile, out bool gridIs1D)
    {
        switch (type)
        {
            case GgufType.Q4_K:
                tokPerTile = 16; gridIs1D = false; return _fnGemmQ4KB;
            case GgufType.F32:
                tokPerTile = 8; gridIs1D = true; return _fnGemmF32B;
            case GgufType.GgmlQ2_0:
                tokPerTile = 8; gridIs1D = false; return _fnGemmGgmlQ2_0B;
            case GgufType.Q4_0:
                tokPerTile = 16; gridIs1D = false; return _fnGemmQ4_0B;
            case GgufType.Q8_0:
                tokPerTile = 8; gridIs1D = false; return _fnGemmQ8_0B;
            case GgufType.Q5_K:
                tokPerTile = 8; gridIs1D = false; return _fnGemmQ5KB;
            case GgufType.Q6_K:
                tokPerTile = 8; gridIs1D = false; return _fnGemmQ6KB;
            case GgufType.Q3_K:
                tokPerTile = 8; gridIs1D = false; return _fnGemmQ3KB;
            case GgufType.Q2_K:
                tokPerTile = 8; gridIs1D = false; return _fnGemmQ2KB;
            case GgufType.F16:
                tokPerTile = 8; gridIs1D = false; return _fnGemmF16B;
            case GgufType.BF16:
                tokPerTile = 8; gridIs1D = false; return _fnGemmBf16B;
            default:
                throw new NotSupportedException($"Unsupported CUDA batch GEMM weight type: {type}.");
        }
    }

    private void LaunchPrismHadamardFwd(IntPtr x, IntPtr y, MatGpu m, int rows, IntPtr stream)
    {
        var cfg = _w.PrismHadamard!;
        int blockSize = cfg.BlockSize;
        int kCols = m.RawK;
        IntPtr signs = IntPtr.Zero;
        _dPrismSigns?.TryGetValue(kCols, out signs);
        int permHd = 0, permNk = 0, permRep = 0;
        if (m.PrismGdnVPerm)
        {
            permNk = _nK;
            permRep = _nV / _nK;
            permHd = kCols / _nV;
        }
        IntPtr* args = stackalloc IntPtr[8];
        args[0] = (IntPtr)(&x); args[1] = (IntPtr)(&signs); args[2] = (IntPtr)(&y);
        args[3] = (IntPtr)(&kCols); args[4] = (IntPtr)(&blockSize);
        args[5] = (IntPtr)(&permHd); args[6] = (IntPtr)(&permNk); args[7] = (IntPtr)(&permRep);
        _ctx.Check(_ctx.LaunchKernel(_fnPrismHadamardFwd, (uint)(kCols / blockSize), (uint)rows, 1, 512, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero), "q35_prism_hadamard_fwd");
    }

    private void LaunchSwigluPrismHadamardFwd(IntPtr gate, IntPtr up, IntPtr y, MatGpu m, int rows, IntPtr stream)
    {
        var cfg = _w.PrismHadamard!;
        int blockSize = cfg.BlockSize;
        int kCols = m.RawK;
        IntPtr signs = IntPtr.Zero;
        _dPrismSigns?.TryGetValue(kCols, out signs);
        int permHd = 0, permNk = 0, permRep = 0;
        if (m.PrismGdnVPerm)
        {
            permNk = _nK;
            permRep = _nV / _nK;
            permHd = kCols / _nV;
        }
        IntPtr* args = stackalloc IntPtr[9];
        args[0] = (IntPtr)(&gate); args[1] = (IntPtr)(&up); args[2] = (IntPtr)(&signs); args[3] = (IntPtr)(&y);
        args[4] = (IntPtr)(&kCols); args[5] = (IntPtr)(&blockSize);
        args[6] = (IntPtr)(&permHd); args[7] = (IntPtr)(&permNk); args[8] = (IntPtr)(&permRep);
        _ctx.Check(_ctx.LaunchKernel(_fnSwigluPrismHadamardFwd, (uint)(kCols / blockSize), (uint)rows, 1, 512, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero), "q35_swiglu_prism_hadamard_fwd");
    }

    private bool CanUseQ2Q8(MatGpu m) =>
        m.Trellis == null && m.Banded == null && m.RawType == GgufType.GgmlQ2_0 && (m.RawK & 63) == 0 &&
        _fnGemvGgmlQ2_0Q8 != IntPtr.Zero && _fnQuantQ8Soa != IntPtr.Zero &&
        (!m.PrismHadamard || (_fnPrismHadamardFwdQ8 != IntPtr.Zero && _fnSwigluPrismHadamardFwdQ8 != IntPtr.Zero &&
                              _w.PrismHadamard is { } pCfg && pCfg.BlockSize >= 64 && (pCfg.BlockSize & 63) == 0));

    private bool CanUseQ4_0Q8(MatGpu m) =>
        m.Trellis == null && m.Banded == null && m.RawType == GgufType.Q4_0 && !m.PrismHadamard &&
        (m.RawK & 63) == 0 && m.RawK <= _maxLayerK &&
        _fnGemvQ4_0Q8 != IntPtr.Zero && _fnQuantQ8Soa != IntPtr.Zero && _dQ8Q != IntPtr.Zero;

    private bool CanUseQ8_1Gemv(MatGpu m) =>
        _useQ8Gemv && m.Trellis == null && m.Banded == null && !m.PrismHadamard &&
        m.RawK <= _maxLayerK && _fnQuantQ8_1Vec != IntPtr.Zero && _q81Q != IntPtr.Zero &&
        m.RawType switch
        {
            GgufType.Q4_K => (m.RawK & 255) == 0 && _fnGemvQ4KQ8 != IntPtr.Zero,
            GgufType.Q5_K => (m.RawK & 255) == 0 && _fnGemvQ5KQ8 != IntPtr.Zero,
            GgufType.Q6_K => (m.RawK & 255) == 0 && _fnGemvQ6KQ8 != IntPtr.Zero,
            GgufType.Q8_0 => (m.RawK & 31) == 0 && _fnGemvQ8_0Q8 != IntPtr.Zero,
            _ => false
        };

    private bool CanUseQ8_1Mma(MatGpu m, int rows) =>
        _useMmaQ8 && rows >= 16 && m.Trellis == null && m.Banded == null && !m.PrismHadamard &&
        m.RawK <= _maxLayerK && _fnQuantQ8_1Batch != IntPtr.Zero && _bQ81Q != IntPtr.Zero &&
        m.RawType switch
        {
            GgufType.Q4_K => (m.RawK & 255) == 0 && _fnGemmQ4KMmaQ8 != IntPtr.Zero,
            GgufType.Q5_K => (m.RawK & 255) == 0 && _fnGemmQ5KMmaQ8 != IntPtr.Zero,
            GgufType.Q6_K => (m.RawK & 255) == 0 && _fnGemmQ6KMmaQ8 != IntPtr.Zero,
            GgufType.Q8_0 => (m.RawK & 31) == 0 && _fnGemmQ8_0MmaQ8 != IntPtr.Zero,
            _ => false
        };

    private void LaunchQuantQ8_1Vec(IntPtr x, IntPtr q8Q, IntPtr q8DS, int kCols, IntPtr stream)
    {
        IntPtr* args = stackalloc IntPtr[4];
        args[0] = (IntPtr)(&x); args[1] = (IntPtr)(&q8Q); args[2] = (IntPtr)(&q8DS); args[3] = (IntPtr)(&kCols);
        _ctx.Check(_ctx.LaunchKernel(_fnQuantQ8_1Vec, (uint)(((kCols >> 5) + 31) / 32), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero), "quantize_q8_1_vec");
    }

    private void LaunchQuantQ8_1Batch(IntPtr x, int kCols, int rows)
    {
        IntPtr q8Q = _bQ81Q, q8DS = _bQ81DS;
        IntPtr* args = stackalloc IntPtr[5];
        args[0] = (IntPtr)(&x); args[1] = (IntPtr)(&q8Q); args[2] = (IntPtr)(&q8DS);
        args[3] = (IntPtr)(&kCols); args[4] = (IntPtr)(&rows);
        _ctx.Check(_ctx.LaunchKernel(_fnQuantQ8_1Batch, (uint)(((kCols >> 5) + 31) / 32), (uint)rows, 1, 256, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "quantize_q8_1_batch");
    }

    private void LaunchRawQ4_0Q8Mv(MatGpu m, IntPtr xQ, IntPtr xD, IntPtr y, IntPtr stream)
    {
        IntPtr w = m.RawPtr;
        int k = m.RawK, n = m.RawN;
        IntPtr bias = IntPtr.Zero, residual = IntPtr.Zero;
        IntPtr* args = stackalloc IntPtr[8];
        args[0] = (IntPtr)(&y); args[1] = (IntPtr)(&xQ); args[2] = (IntPtr)(&xD); args[3] = (IntPtr)(&w);
        args[4] = (IntPtr)(&k); args[5] = (IntPtr)(&n);
        args[6] = (IntPtr)(&bias); args[7] = (IntPtr)(&residual);
        _ctx.Check(_ctx.LaunchKernel(_fnGemvQ4_0Q8, (uint)((n + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero), "gemv_q4_0_q8");
    }

    private void LaunchRawQ4_0Q8Small(MatGpu m, IntPtr xQ, IntPtr xD, IntPtr y, int rows)
    {
        IntPtr w = m.RawPtr;
        int k = m.RawK, n = m.RawN, r = rows;
        IntPtr bias = IntPtr.Zero, residual = IntPtr.Zero;
        IntPtr* args = stackalloc IntPtr[9];
        args[0] = (IntPtr)(&y); args[1] = (IntPtr)(&xQ); args[2] = (IntPtr)(&xD); args[3] = (IntPtr)(&w);
        args[4] = (IntPtr)(&k); args[5] = (IntPtr)(&n); args[6] = (IntPtr)(&r);
        args[7] = (IntPtr)(&bias); args[8] = (IntPtr)(&residual);
        _ctx.Check(_ctx.LaunchKernel(_fnGemmQ4_0Q8Small, (uint)((n + 7) / 8), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "gemm_q4_0_q8_small");
    }

    private void LaunchQuantQ8Soa(IntPtr x, IntPtr xQ, IntPtr xD, int kCols, int rows, IntPtr stream)
    {
        IntPtr* args = stackalloc IntPtr[5];
        args[0] = (IntPtr)(&x); args[1] = (IntPtr)(&xQ); args[2] = (IntPtr)(&xD);
        args[3] = (IntPtr)(&kCols); args[4] = (IntPtr)(&rows);
        _ctx.Check(_ctx.LaunchKernel(_fnQuantQ8Soa, (uint)(((kCols >> 6) + 3) / 4), (uint)rows, 1, 128, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero), "q35_quantize_q8_soa");
    }

    private void LaunchPrismHadamardFwdQ8(IntPtr x, IntPtr yOpt, IntPtr xQ, IntPtr xD, MatGpu m, int rows, IntPtr stream)
    {
        var cfg = _w.PrismHadamard!;
        int blockSize = cfg.BlockSize;
        int kCols = m.RawK;
        IntPtr signs = IntPtr.Zero;
        _dPrismSigns?.TryGetValue(kCols, out signs);
        int permHd = 0, permNk = 0, permRep = 0;
        if (m.PrismGdnVPerm)
        {
            permNk = _nK;
            permRep = _nV / _nK;
            permHd = kCols / _nV;
        }
        IntPtr* args = stackalloc IntPtr[10];
        args[0] = (IntPtr)(&x); args[1] = (IntPtr)(&signs); args[2] = (IntPtr)(&yOpt);
        args[3] = (IntPtr)(&xQ); args[4] = (IntPtr)(&xD);
        args[5] = (IntPtr)(&kCols); args[6] = (IntPtr)(&blockSize);
        args[7] = (IntPtr)(&permHd); args[8] = (IntPtr)(&permNk); args[9] = (IntPtr)(&permRep);
        _ctx.Check(_ctx.LaunchKernel(_fnPrismHadamardFwdQ8, (uint)(kCols / blockSize), (uint)rows, 1, 512, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero), "q35_prism_hadamard_fwd_q8");
    }

    private void LaunchSwigluPrismHadamardFwdQ8(IntPtr gate, IntPtr up, IntPtr yOpt, IntPtr xQ, IntPtr xD, MatGpu m, int rows, IntPtr stream)
    {
        var cfg = _w.PrismHadamard!;
        int blockSize = cfg.BlockSize;
        int kCols = m.RawK;
        IntPtr signs = IntPtr.Zero;
        _dPrismSigns?.TryGetValue(kCols, out signs);
        int permHd = 0, permNk = 0, permRep = 0;
        if (m.PrismGdnVPerm)
        {
            permNk = _nK;
            permRep = _nV / _nK;
            permHd = kCols / _nV;
        }
        IntPtr* args = stackalloc IntPtr[11];
        args[0] = (IntPtr)(&gate); args[1] = (IntPtr)(&up); args[2] = (IntPtr)(&signs);
        args[3] = (IntPtr)(&yOpt); args[4] = (IntPtr)(&xQ); args[5] = (IntPtr)(&xD);
        args[6] = (IntPtr)(&kCols); args[7] = (IntPtr)(&blockSize);
        args[8] = (IntPtr)(&permHd); args[9] = (IntPtr)(&permNk); args[10] = (IntPtr)(&permRep);
        _ctx.Check(_ctx.LaunchKernel(_fnSwigluPrismHadamardFwdQ8, (uint)(kCols / blockSize), (uint)rows, 1, 512, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero), "q35_swiglu_prism_hadamard_fwd_q8");
    }

    private void LaunchRawQ2Q8Mv(MatGpu m, IntPtr xQ, IntPtr xD, IntPtr y, IntPtr stream)
    {
        IntPtr w = m.RawPtr;
        int k = m.RawK, n = m.RawN;
        IntPtr bias = IntPtr.Zero, residual = IntPtr.Zero;
        IntPtr* args = stackalloc IntPtr[8];
        args[0] = (IntPtr)(&y); args[1] = (IntPtr)(&xQ); args[2] = (IntPtr)(&xD); args[3] = (IntPtr)(&w);
        args[4] = (IntPtr)(&k); args[5] = (IntPtr)(&n);
        args[6] = (IntPtr)(&bias); args[7] = (IntPtr)(&residual);
        _ctx.Check(_ctx.LaunchKernel(_fnGemvGgmlQ2_0Q8, (uint)((n + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero), "gemv_ggml_q2_0_q8");
    }

    private void LaunchRawQ2Q8Batch(MatGpu m, IntPtr xQ, IntPtr xD, IntPtr y, int rows)
    {
        IntPtr w = m.RawPtr;
        int k = m.RawK, n = m.RawN;
        IntPtr bias = IntPtr.Zero, residual = IntPtr.Zero;
        IntPtr* args = stackalloc IntPtr[9];
        args[0] = (IntPtr)(&y); args[1] = (IntPtr)(&xQ); args[2] = (IntPtr)(&xD); args[3] = (IntPtr)(&w);
        args[4] = (IntPtr)(&k); args[5] = (IntPtr)(&n); args[6] = (IntPtr)(&rows);
        args[7] = (IntPtr)(&bias); args[8] = (IntPtr)(&residual);
        if (_ctx.IsHip && rows > 64 && rows <= 128 && _fnGemmGgmlQ2_0MmaQ8_128 != IntPtr.Zero)
        {
            _ctx.Check(_ctx.LaunchKernel(_fnGemmGgmlQ2_0MmaQ8_128, (uint)((n + 127) / 128), (uint)((rows + 127) / 128), 1, 256, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "gemm_ggml_q2_0_mma_q8_128");
            return;
        }
        if (rows >= 16 && _fnGemmGgmlQ2_0MmaQ8 != IntPtr.Zero)
        {
            uint q2MmaSmem = _ctx.IsHip ? 0u : 29184u;
            _ctx.Check(_ctx.LaunchKernel(_fnGemmGgmlQ2_0MmaQ8, (uint)((n + 127) / 128), (uint)((rows + 63) / 64), 1, 256, 1, 1, q2MmaSmem, _stream, (IntPtr)args, IntPtr.Zero), "gemm_ggml_q2_0_mma_q8");
            return;
        }
        if (rows == 5 && !_useQ2B5Smem && _fnGemmGgmlQ2_0Q8B5 != IntPtr.Zero)
        {
            uint gxB5 = _ctx.IsHip ? (uint)((n + 3) / 4) : (uint)((n + 7) / 8);
            _ctx.Check(_ctx.LaunchKernel(_fnGemmGgmlQ2_0Q8B5, gxB5, 1, 1, 128, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "gemm_ggml_q2_0_q8_b5");
            return;
        }
        if (rows >= 2 && rows <= 8 && _fnGemmGgmlQ2_0Q8Small != IntPtr.Zero)
        {
            _ctx.Check(_ctx.LaunchKernel(_fnGemmGgmlQ2_0Q8Small, (uint)((n + 7) / 8), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "gemm_ggml_q2_0_q8_small");
            return;
        }
        if (rows >= 9 && _fnGemmGgmlQ2_0MmaQ8B16 != IntPtr.Zero)
        {
            _ctx.Check(_ctx.LaunchKernel(_fnGemmGgmlQ2_0MmaQ8B16, (uint)((n + 63) / 64), (uint)((rows + 15) / 16), 1, 128, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "gemm_ggml_q2_0_mma_q8_b16");
            return;
        }
        _ctx.Check(_ctx.LaunchKernel(_fnGemmGgmlQ2_0Q8B, (uint)((n + 3) / 4), (uint)((rows + 7) / 8), 1, 128, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "gemm_ggml_q2_0_q8_batch");
    }

    private void LaunchRawMv(MatGpu m, IntPtr x, IntPtr y, IntPtr stream, IntPtr rotBuf, IntPtr q8QBuf, IntPtr q8DBuf, bool skipRotate = false, bool alreadyQ8 = false)
    {
        if (alreadyQ8)
        {
            if (m.RawType == GgufType.Q4_0)
                LaunchRawQ4_0Q8Mv(m, q8QBuf, q8DBuf, y, stream);
            else
                LaunchRawQ2Q8Mv(m, q8QBuf, q8DBuf, y, stream);
            return;
        }
        if (CanUseQ2Q8(m) && q8QBuf != IntPtr.Zero)
        {
            if (m.PrismHadamard && !skipRotate)
                LaunchPrismHadamardFwdQ8(x, IntPtr.Zero, q8QBuf, q8DBuf, m, 1, stream);
            else
                LaunchQuantQ8Soa(x, q8QBuf, q8DBuf, m.RawK, 1, stream);
            LaunchRawQ2Q8Mv(m, q8QBuf, q8DBuf, y, stream);
            return;
        }
        if (CanUseQ4_0Q8(m) && q8QBuf != IntPtr.Zero)
        {
            LaunchQuantQ8Soa(x, q8QBuf, q8DBuf, m.RawK, 1, stream);
            LaunchRawQ4_0Q8Mv(m, q8QBuf, q8DBuf, y, stream);
            return;
        }
        if (CanUseQ8_1Gemv(m))
        {
            IntPtr sQ = stream == _stream3 ? _q81Q3 : (stream == _stream2 ? _q81Q2 : _q81Q);
            IntPtr sDS = stream == _stream3 ? _q81DS3 : (stream == _stream2 ? _q81DS2 : _q81DS);
            LaunchQuantQ8_1Vec(x, sQ, sDS, m.RawK, stream);
            IntPtr fnQ8 = m.RawType switch
            {
                GgufType.Q4_K => _fnGemvQ4KQ8,
                GgufType.Q5_K => _fnGemvQ5KQ8,
                GgufType.Q6_K => _fnGemvQ6KQ8,
                GgufType.Q8_0 => _fnGemvQ8_0Q8,
                _ => throw new NotSupportedException()
            };
            IntPtr wQ8 = m.RawPtr;
            int kQ8 = m.RawK, nQ8 = m.RawN;
            IntPtr bZero = IntPtr.Zero, rZero = IntPtr.Zero;
            IntPtr* argsQ8 = stackalloc IntPtr[8];
            argsQ8[0] = (IntPtr)(&y); argsQ8[1] = (IntPtr)(&sQ); argsQ8[2] = (IntPtr)(&sDS); argsQ8[3] = (IntPtr)(&wQ8);
            argsQ8[4] = (IntPtr)(&kQ8); argsQ8[5] = (IntPtr)(&nQ8); argsQ8[6] = (IntPtr)(&bZero); argsQ8[7] = (IntPtr)(&rZero);
            _ctx.Check(_ctx.LaunchKernel(fnQ8, (uint)((nQ8 + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)argsQ8, IntPtr.Zero), $"gemv_{m.RawType}_q8");
            return;
        }
        IntPtr actIn = x;
        if (m.PrismHadamard && !skipRotate)
        {
            LaunchPrismHadamardFwd(x, rotBuf, m, 1, stream);
            actIn = rotBuf;
        }
        IntPtr fn = GetGemvFn(m.RawType);
        IntPtr w = m.RawPtr;
        int k = m.RawK, n = m.RawN;
        IntPtr bias = IntPtr.Zero, residual = IntPtr.Zero;
        IntPtr* args = stackalloc IntPtr[7];
        args[0] = (IntPtr)(&y); args[1] = (IntPtr)(&actIn); args[2] = (IntPtr)(&w);
        args[3] = (IntPtr)(&k); args[4] = (IntPtr)(&n);
        args[5] = (IntPtr)(&bias); args[6] = (IntPtr)(&residual);
        _ctx.Check(_ctx.LaunchKernel(fn, (uint)((n + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero), $"gemv_{m.RawType}");
    }

    private void LaunchRawBatchMatMul(MatGpu m, IntPtr x, IntPtr y, int rows, IntPtr rotBuf, bool alreadyRotated = false, bool alreadyQ8 = false)
    {
        if (alreadyQ8)
        {
            LaunchRawQ2Q8Batch(m, _bQ8Q, _bQ8D, y, rows);
            return;
        }
        if (CanUseQ2Q8(m) && _bQ8Q != IntPtr.Zero && (rows >= 16 && _fnGemmGgmlQ2_0MmaQ8 != IntPtr.Zero || _fnGemmGgmlQ2_0Q8B != IntPtr.Zero))
        {
            if (m.PrismHadamard && !alreadyRotated)
                LaunchPrismHadamardFwdQ8(x, IntPtr.Zero, _bQ8Q, _bQ8D, m, rows, _stream);
            else
                LaunchQuantQ8Soa(x, _bQ8Q, _bQ8D, m.RawK, rows, _stream);
            LaunchRawQ2Q8Batch(m, _bQ8Q, _bQ8D, y, rows);
            return;
        }
        if (rows >= 2 && rows <= 8 && _fnGemmQ4_0Q8Small != IntPtr.Zero && CanUseQ4_0Q8(m) && _bQ8Q != IntPtr.Zero)
        {
            if (m.PrismHadamard && !alreadyRotated)
                LaunchPrismHadamardFwdQ8(x, IntPtr.Zero, _bQ8Q, _bQ8D, m, rows, _stream);
            else
                LaunchQuantQ8Soa(x, _bQ8Q, _bQ8D, m.RawK, rows, _stream);
            LaunchRawQ4_0Q8Small(m, _bQ8Q, _bQ8D, y, rows);
            return;
        }
        if (CanUseQ8_1Mma(m, rows))
        {
            LaunchQuantQ8_1Batch(x, m.RawK, rows);
            IntPtr fnMmaQ8 = m.RawType switch
            {
                GgufType.Q4_K => _fnGemmQ4KMmaQ8,
                GgufType.Q5_K => _fnGemmQ5KMmaQ8,
                GgufType.Q6_K => _fnGemmQ6KMmaQ8,
                GgufType.Q8_0 => _fnGemmQ8_0MmaQ8,
                _ => throw new NotSupportedException()
            };
            IntPtr q8Q = _bQ81Q, q8DS = _bQ81DS, wQ8 = m.RawPtr;
            int kQ8 = m.RawK, nQ8 = m.RawN, rQ8 = rows;
            IntPtr bZero = IntPtr.Zero, resZero = IntPtr.Zero;
            IntPtr* mmaQ8Args = stackalloc IntPtr[9];
            mmaQ8Args[0] = (IntPtr)(&y); mmaQ8Args[1] = (IntPtr)(&q8Q); mmaQ8Args[2] = (IntPtr)(&q8DS); mmaQ8Args[3] = (IntPtr)(&wQ8);
            mmaQ8Args[4] = (IntPtr)(&kQ8); mmaQ8Args[5] = (IntPtr)(&nQ8); mmaQ8Args[6] = (IntPtr)(&rQ8);
            mmaQ8Args[7] = (IntPtr)(&bZero); mmaQ8Args[8] = (IntPtr)(&resZero);
            _ctx.Check(_ctx.LaunchKernel(fnMmaQ8, (uint)((nQ8 + 127) / 128), (uint)((rQ8 + 63) / 64), 1, 256, 1, 1, 0, _stream, (IntPtr)mmaQ8Args, IntPtr.Zero), $"gemm_{m.RawType}_mma_q8");
            return;
        }
        IntPtr actIn = x;
        if (m.PrismHadamard)
        {
            if (!alreadyRotated)
                LaunchPrismHadamardFwd(x, rotBuf, m, rows, _stream);
            actIn = rotBuf;
        }
        IntPtr w = m.RawPtr;
        int k = m.RawK, n = m.RawN;
        IntPtr bias = IntPtr.Zero, residual = IntPtr.Zero;
        if (rows >= 16)
        {
            IntPtr mmaFn = IntPtr.Zero;
            if (m.RawType == GgufType.GgmlQ2_0 && (k & 63) == 0 && _fnGemmGgmlQ2_0Mma != IntPtr.Zero)
                mmaFn = _fnGemmGgmlQ2_0Mma;
            else if (m.RawType == GgufType.Q4_K && (k & 255) == 0 && _fnGemmQ4KMma != IntPtr.Zero)
                mmaFn = _fnGemmQ4KMma;
            else if (m.RawType == GgufType.Q5_K && (k & 255) == 0 && _fnGemmQ5KMma != IntPtr.Zero)
                mmaFn = _fnGemmQ5KMma;
            else if (m.RawType == GgufType.Q6_K && (k & 255) == 0 && _fnGemmQ6KMma != IntPtr.Zero)
                mmaFn = _fnGemmQ6KMma;
            if (mmaFn != IntPtr.Zero)
            {
                IntPtr* mmaArgs = stackalloc IntPtr[8];
                mmaArgs[0] = (IntPtr)(&y); mmaArgs[1] = (IntPtr)(&actIn); mmaArgs[2] = (IntPtr)(&w);
                mmaArgs[3] = (IntPtr)(&k); mmaArgs[4] = (IntPtr)(&n); mmaArgs[5] = (IntPtr)(&rows);
                mmaArgs[6] = (IntPtr)(&bias); mmaArgs[7] = (IntPtr)(&residual);
                _ctx.Check(_ctx.LaunchKernel(mmaFn, (uint)((n + 63) / 64), (uint)((rows + 63) / 64), 1, 128, 1, 1, 0, _stream, (IntPtr)mmaArgs, IntPtr.Zero), $"gemm_{m.RawType}_mma");
                return;
            }
        }
        IntPtr fn = GetGemmBatchFn(m.RawType, out int tokPerTile, out bool gridIs1D);
        IntPtr* args = stackalloc IntPtr[8];
        args[0] = (IntPtr)(&y); args[1] = (IntPtr)(&actIn); args[2] = (IntPtr)(&w);
        args[3] = (IntPtr)(&k); args[4] = (IntPtr)(&n); args[5] = (IntPtr)(&rows);
        args[6] = (IntPtr)(&bias); args[7] = (IntPtr)(&residual);
        uint gridX = gridIs1D
            ? (uint)((n * ((rows + tokPerTile - 1) / tokPerTile) + 3) / 4)
            : (uint)((n + 3) / 4);
        uint gridY = gridIs1D ? 1u : (uint)((rows + tokPerTile - 1) / tokPerTile);
        _ctx.Check(_ctx.LaunchKernel(fn, gridX, gridY, 1, 128, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), $"gemm_{m.RawType}_batch");
    }

    private void ExtractAndRotateEmbedding(GgufType type, byte* weightPtr, int tokenId, Span<float> dst, bool checkInverse)
    {
        fixed (float* pDst = dst)
            QuantKernels.ExtractEmbedding(type, weightPtr, tokenId, pDst, _dim);
        if (checkInverse && _w.PrismHadamard is { } cfg && cfg.IsInverseRotated("token_embd.weight"))
            PrismHadamardConfig.ApplyInverseEmbedding(dst, cfg);
    }

    // ------------------------------------------------------------------ Kernel Launch Helpers

    private void LaunchRms(IntPtr x, IntPtr w, IntPtr y, int size, int rows)
    {
        float eps = _w.RmsNormEps;
        IntPtr* args = stackalloc IntPtr[6];
        args[0] = (IntPtr)(&x); args[1] = (IntPtr)(&w); args[2] = (IntPtr)(&y);
        args[3] = (IntPtr)(&size); args[4] = (IntPtr)(&rows); args[5] = (IntPtr)(&eps);
        _ctx.Check(_ctx.LaunchKernel(_fnRms, (uint)rows, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "q35_rmsnorm");
    }

    private void LaunchAddRms(IntPtr x, IntPtr residual, IntPtr w, IntPtr y, int size, int rows = 1)
    {
        float eps = _w.RmsNormEps;
        IntPtr* args = stackalloc IntPtr[6];
        args[0] = (IntPtr)(&x); args[1] = (IntPtr)(&residual); args[2] = (IntPtr)(&w);
        args[3] = (IntPtr)(&y); args[4] = (IntPtr)(&size); args[5] = (IntPtr)(&eps);
        _ctx.Check(_ctx.LaunchKernel(_fnAddRms, (uint)rows, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "q35_add_rmsnorm");
    }

    private void LaunchSwiglu(IntPtr gate, IntPtr up, IntPtr output, int n)
    {
        IntPtr* args = stackalloc IntPtr[4];
        args[0] = (IntPtr)(&gate); args[1] = (IntPtr)(&up); args[2] = (IntPtr)(&output); args[3] = (IntPtr)(&n);
        _ctx.Check(_ctx.LaunchKernel(_fnSwiglu, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "q35_swiglu");
    }

    private void LaunchAdd(IntPtr a, IntPtr b, int n)
    {
        IntPtr* args = stackalloc IntPtr[3];
        args[0] = (IntPtr)(&a); args[1] = (IntPtr)(&b); args[2] = (IntPtr)(&n);
        _ctx.Check(_ctx.LaunchKernel(_fnAdd, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "q35_add");
    }

    private void LaunchF32Mv(IntPtr w, IntPtr x, IntPtr y, int k, int n, IntPtr stream = default)
    {
        IntPtr st = stream == IntPtr.Zero ? _stream : stream;
        IntPtr* args = stackalloc IntPtr[5];
        args[0] = (IntPtr)(&w); args[1] = (IntPtr)(&x); args[2] = (IntPtr)(&y);
        args[3] = (IntPtr)(&k); args[4] = (IntPtr)(&n);
        _ctx.Check(_ctx.LaunchKernel(_fnF32Mv, (uint)((n + 3) / 4), 1, 1, 128, 1, 1, 0, st, (IntPtr)args, IntPtr.Zero), "q35_f32_matvec");
    }

    private void LaunchTrellisMv(MatGpu m, IntPtr x, IntPtr y, int streamIdx = 0, bool skipRotate = false, bool alreadyQ8 = false)
    {
        IntPtr st = streamIdx == 2 ? _stream3 : (streamIdx == 1 ? _stream2 : _stream);
        if (m.Trellis == null && m.Banded == null)
        {
            IntPtr pRot = streamIdx == 2 ? _dPrismRot3 : (streamIdx == 1 ? _dPrismRot2 : _dPrismRot);
            IntPtr q8Q = alreadyQ8 ? _dQ8Q : (streamIdx == 2 ? _dQ8Q3 : (streamIdx == 1 ? _dQ8Q2 : _dQ8Q));
            IntPtr q8D = alreadyQ8 ? _dQ8D : (streamIdx == 2 ? _dQ8D3 : (streamIdx == 1 ? _dQ8D2 : _dQ8D));
            LaunchRawMv(m, x, y, st, pRot, q8Q, q8D, skipRotate, alreadyQ8);
            return;
        }

        var trl = _trl ?? throw new InvalidOperationException("Trellis runner not initialized.");
        IntPtr xRot = streamIdx == 2 ? _dTrlXRot3 : (streamIdx == 1 ? _dTrlXRot2 : _dTrlXRot);
        IntPtr yRot = streamIdx == 2 ? _dTrlYRot3 : (streamIdx == 1 ? _dTrlYRot2 : _dTrlYRot);
        IntPtr ySc = streamIdx == 2 ? _dTrlYScaled3 : (streamIdx == 1 ? _dTrlYScaled2 : _dTrlYScaled);
        var ws = streamIdx == 2 ? _ws3 : (streamIdx == 1 ? _ws2 : _ws1);

        if (m.Banded != null)
        {
            // Run 16 LM head bands 3-way concurrently across _stream, _stream2, _stream3 inside the CUDA Graph!
            _ctx.Check(_ctx.EventRecord(_evFork, _stream), "fork(lm)");
            _ctx.Check(_ctx.StreamWaitEvent(_stream2, _evFork, 0), "wait(lm2)");
            _ctx.Check(_ctx.StreamWaitEvent(_stream3, _evFork, 0), "wait(lm3)");
            int offset = 0;
            for (int b = 0; b < m.Banded.Bands.Length; b++)
            {
                var band = m.Banded.Bands[b];
                int si = b % 3;
                IntPtr bs = si == 2 ? _stream3 : (si == 1 ? _stream2 : _stream);
                IntPtr bx = si == 2 ? _dTrlXRot3 : (si == 1 ? _dTrlXRot2 : _dTrlXRot);
                IntPtr by = si == 2 ? _dTrlYRot3 : (si == 1 ? _dTrlYRot2 : _dTrlYRot);
                IntPtr bys = band.HasPout ? (si == 2 ? _dTrlYScaled3 : (si == 1 ? _dTrlYScaled2 : _dTrlYScaled)) : _dTrlBandRaw;
                var bws = si == 2 ? _ws3 : (si == 1 ? _ws2 : _ws1);
                trl.DispatchDevice(band, x, bx, by, bys, _dTrlBandRaw, outOffset: offset, stream: bs, rows: 1, mmaWs: bws);
                offset += band.N;
            }
            _ctx.Check(_ctx.EventRecord(_evJoin, _stream2), "join(lm2)");
            _ctx.Check(_ctx.EventRecord(_evJoin3, _stream3), "join(lm3)");
            _ctx.Check(_ctx.StreamWaitEvent(_stream, _evJoin, 0), "waitjoin(lm2)");
            _ctx.Check(_ctx.StreamWaitEvent(_stream, _evJoin3, 0), "waitjoin(lm3)");

            IntPtr src = _dTrlBandRaw, gather = m.Banded.VocabGather, dst = y;
            int totalN = m.Banded.TotalN;
            IntPtr* gArgs = stackalloc IntPtr[4];
            gArgs[0] = (IntPtr)(&src); gArgs[1] = (IntPtr)(&gather); gArgs[2] = (IntPtr)(&dst); gArgs[3] = (IntPtr)(&totalN);
            _ctx.Check(_ctx.LaunchKernel(_fnTrlGather, (uint)((totalN + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)gArgs, IntPtr.Zero), "trellis_vocab_gather");
            return;
        }

        var tm = m.Trellis!;
        IntPtr ys = tm.HasPout ? ySc : y;
        trl.DispatchDevice(tm, x, xRot, yRot, ys, y, outOffset: 0, stream: st, rows: 1, mmaWs: ws);
    }

    private void LaunchTrellisSwigluMv(MatGpu m, IntPtr gate, IntPtr up, IntPtr y)
    {
        if (m.Trellis == null)
        {
            if (CanUseQ2Q8(m) && _dQ8Q != IntPtr.Zero)
            {
                if (m.PrismHadamard)
                    LaunchSwigluPrismHadamardFwdQ8(gate, up, IntPtr.Zero, _dQ8Q, _dQ8D, m, 1, _stream);
                else
                {
                    LaunchSwiglu(gate, up, _dAct, m.RawK);
                    LaunchQuantQ8Soa(_dAct, _dQ8Q, _dQ8D, m.RawK, 1, _stream);
                }
                LaunchRawQ2Q8Mv(m, _dQ8Q, _dQ8D, y, _stream);
                return;
            }
            if (m.PrismHadamard)
            {
                LaunchSwigluPrismHadamardFwd(gate, up, _dPrismRot, m, 1, _stream);
                LaunchRawMv(m, _dPrismRot, y, _stream, _dPrismRot, IntPtr.Zero, IntPtr.Zero, skipRotate: true);
            }
            else
            {
                LaunchSwiglu(gate, up, _dAct, m.RawK);
                LaunchRawMv(m, _dAct, y, _stream, _dPrismRot, IntPtr.Zero, IntPtr.Zero);
            }
            return;
        }

        var tm = m.Trellis;
        IntPtr ys = tm.HasPout ? _dTrlYScaled : y;
        _trl!.DispatchDeviceSwiglu(tm, gate, up, _dTrlXRot, _dTrlYRot, ys, y, outOffset: 0, stream: _stream, rows: 1, mmaWs: _ws1);
    }

    private void LaunchTrellisBatch(MatGpu m, IntPtr x, IntPtr y, int rows, bool alreadyQ8 = false)
    {
        if (m.Trellis == null)
        {
            LaunchRawBatchMatMul(m, x, y, rows, _bPrismRot, alreadyQ8: alreadyQ8);
            return;
        }

        var tm = m.Trellis;
        IntPtr ys = tm.HasPout ? _bTrlYScaled : y;
        _trl!.DispatchDevice(tm, x, _bTrlXRot, _bTrlYRot, ys, y, outOffset: 0, stream: _stream, rows: rows, mmaWs: _bWs);
    }

    private void LaunchTrellisBatchDual(MatGpu mA, MatGpu mB, IntPtr x, IntPtr yA, IntPtr yB, int rows)
    {
        if (mA.Trellis != null && mB.Trellis != null)
        {
            _trl!.DispatchDeviceDual(mA.Trellis, mB.Trellis, x, _bTrlXRot, _bTrlYRot, _bTrlYScaled, yA, yB, stream: _stream, rows: rows, mmaWs: _bWs);
            return;
        }

        if (_bQ8Q != IntPtr.Zero && CanUseQ2Q8(mA) && CanUseQ2Q8(mB) && mA.PrismHadamard == mB.PrismHadamard &&
            (!mA.PrismHadamard || (!mA.PrismGdnVPerm && !mB.PrismGdnVPerm)) &&
            ((rows >= 16 && _fnGemmGgmlQ2_0MmaQ8 != IntPtr.Zero) || _fnGemmGgmlQ2_0Q8B != IntPtr.Zero))
        {
            if (mA.PrismHadamard)
                LaunchPrismHadamardFwdQ8(x, IntPtr.Zero, _bQ8Q, _bQ8D, mA, rows, _stream);
            else
                LaunchQuantQ8Soa(x, _bQ8Q, _bQ8D, mA.RawK, rows, _stream);
            LaunchRawQ2Q8Batch(mA, _bQ8Q, _bQ8D, yA, rows);
            LaunchRawQ2Q8Batch(mB, _bQ8Q, _bQ8D, yB, rows);
            return;
        }

        LaunchTrellisBatch(mA, x, yA, rows);
        if (mB.Trellis == null && mA.Trellis == null && mA.PrismHadamard && mB.PrismHadamard && !mA.PrismGdnVPerm && !mB.PrismGdnVPerm)
            LaunchRawBatchMatMul(mB, x, yB, rows, _bPrismRot, alreadyRotated: true);
        else
            LaunchTrellisBatch(mB, x, yB, rows);
    }

    private void LaunchTrellisSwigluBatch(MatGpu m, IntPtr gate, IntPtr up, IntPtr y, int rows)
    {
        if (m.Trellis == null)
        {
            if (CanUseQ2Q8(m) && _bQ8Q != IntPtr.Zero && ((rows >= 16 && _fnGemmGgmlQ2_0MmaQ8 != IntPtr.Zero) || _fnGemmGgmlQ2_0Q8B != IntPtr.Zero))
            {
                if (m.PrismHadamard)
                    LaunchSwigluPrismHadamardFwdQ8(gate, up, IntPtr.Zero, _bQ8Q, _bQ8D, m, rows, _stream);
                else
                {
                    LaunchSwiglu(gate, up, _bAct, rows * m.RawK);
                    LaunchQuantQ8Soa(_bAct, _bQ8Q, _bQ8D, m.RawK, rows, _stream);
                }
                LaunchRawQ2Q8Batch(m, _bQ8Q, _bQ8D, y, rows);
                return;
            }
            if (m.PrismHadamard)
            {
                LaunchSwigluPrismHadamardFwd(gate, up, _bPrismRot, m, rows, _stream);
                LaunchRawBatchMatMul(m, _bPrismRot, y, rows, _bPrismRot, alreadyRotated: true);
            }
            else
            {
                LaunchSwiglu(gate, up, _bAct, rows * m.RawK);
                LaunchRawBatchMatMul(m, _bAct, y, rows, _bPrismRot);
            }
            return;
        }

        var tm = m.Trellis;
        IntPtr ys = tm.HasPout ? _bTrlYScaled : y;
        _trl!.DispatchDeviceSwiglu(tm, gate, up, _bTrlXRot, _bTrlYRot, ys, y, outOffset: 0, stream: _stream, rows: rows, mmaWs: _bWs);
    }

    private void LaunchBiasBatch(IntPtr y, IntPtr bias, int dim, int rows)
    {
        IntPtr* args = stackalloc IntPtr[4];
        args[0] = (IntPtr)(&y); args[1] = (IntPtr)(&bias); args[2] = (IntPtr)(&dim); args[3] = (IntPtr)(&rows);
        _ctx.Check(_ctx.LaunchKernel(_fnBiasBatch, (uint)((dim + 255) / 256), (uint)rows, 1, 256, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero), "q35_bias_add_batch");
    }

    private void LaunchF32MatMat(IntPtr w, IntPtr x, IntPtr y, int k, int n, int rows, IntPtr stream = default)
    {
        IntPtr st = stream == IntPtr.Zero ? _stream : stream;
        IntPtr* args = stackalloc IntPtr[6];
        args[0] = (IntPtr)(&w); args[1] = (IntPtr)(&x); args[2] = (IntPtr)(&y);
        args[3] = (IntPtr)(&k); args[4] = (IntPtr)(&n); args[5] = (IntPtr)(&rows);
        _ctx.Check(_ctx.LaunchKernel(_fnF32Mm, (uint)((n + 3) / 4), (uint)rows, 1, 128, 1, 1, 0, st, (IntPtr)args, IntPtr.Zero), "q35_f32_matmat");
    }

    private void LaunchTrellisLmHeadBatch(IntPtr xNorm, IntPtr logitsOut, int rows)
    {
        if (_outMat.Banded == null && _outMat.Trellis == null)
        {
            LaunchRawBatchMatMul(_outMat, xNorm, logitsOut, rows, _bLmPrismRot);
            return;
        }

        var trl = _trl ?? throw new InvalidOperationException("Trellis runner not initialized.");
        if (_outMat.Banded != null)
        {
            int bandOffset = 0;
            int totalN = _outMat.Banded.TotalN;
            for (int bi = 0; bi < _outMat.Banded.Bands.Length; bi++)
            {
                var band = _outMat.Banded.Bands[bi];
                IntPtr ys = band.HasPout ? _bLmYScaled : _bLmBandOut;
                trl.DispatchDevice(band, xNorm, _bLmXRot, _bLmYRot, ys, _bLmBandOut, outOffset: 0, stream: _stream, rows: rows, mmaWs: _bLmWs);
                for (int t = 0; t < rows; t++)
                {
                    IntPtr bandSrc = _bLmBandOut + (nint)((long)t * band.N * 4);
                    IntPtr rowDst = _bVerifyBandRaw + (nint)(((long)t * totalN + bandOffset) * 4);
                    _ctx.Check(_ctx.MemcpyDtoDAsync(rowDst, bandSrc, (nuint)((long)band.N * 4), _stream), "DtoD(lm_band_row)");
                }
                bandOffset += band.N;
            }

            IntPtr rawSrc = _bVerifyBandRaw, gather = _outMat.Banded.VocabGather, dst = logitsOut;
            IntPtr* gArgs = stackalloc IntPtr[4];
            gArgs[0] = (IntPtr)(&rawSrc); gArgs[1] = (IntPtr)(&gather); gArgs[2] = (IntPtr)(&dst); gArgs[3] = (IntPtr)(&totalN);
            _ctx.Check(_ctx.LaunchKernel(_fnTrlGather, (uint)((totalN + 255) / 256), (uint)rows, 1, 256, 1, 1, 0, _stream, (IntPtr)gArgs, IntPtr.Zero), "trellis_vocab_gather_batch");
            return;
        }

        var tm = _outMat.Trellis!;
        IntPtr ySc = tm.HasPout ? _bLmYScaled : logitsOut;
        trl.DispatchDevice(tm, xNorm, _bLmXRot, _bLmYRot, ySc, logitsOut, outOffset: 0, stream: _stream, rows: rows, mmaWs: _bLmWs);
    }

}
